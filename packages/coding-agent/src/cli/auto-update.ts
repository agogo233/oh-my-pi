/**
 * Background self-update worker (`__omp_worker_auto_update`). Installs the newest
 * release exactly as `omp update` would, mirroring progress into a status file and
 * recording the outcome. The worker outlives the session, so quitting mid-download
 * never strands a half-run package manager.
 *
 * One status file (`~/.omp/update/auto-update.json`) connects attempts. Only the worker
 * holding its lock writes it and the OS drops the lock on exit, so "lock held" means a
 * worker is running. A finished attempt at a version holds off the next for
 * {@link RETRY_AFTER_MS}. Running sessions keep their files: binary installs rename the
 * running `omp.exe` aside and natives load from per-version copies under `~/.omp/natives/`.
 */
import * as fs from "node:fs/promises";
import * as path from "node:path";
import type { VersionUpdate } from "../modes/view-model/prompt/welcome";
import {
	APP_NAME,
	compareVersions,
	getUpdateStateDir,
	isEnoent,
	isFileLockHeld,
	isRecord,
	logger,
	tryAcquireFileLock,
	VERSION,
} from "@oh-my-pi/pi-utils";
import {
	runUpdateCommand,
	syncRelayAfterVerifiedUpdate,
	type UpdateOutcome,
	type UpdateProgress,
	verifyInstalledVersion,
} from "./update-cli";

/** Env var carrying the version the spawning launch's check offered. */
const TARGET_ENV = "OMP_AUTO_UPDATE_TARGET";

/** Least time between two progress writes in the same phase. */
const PROGRESS_WRITE_MS = 200;

/** A finished attempt at a version holds off the next attempt at that version this long. */
export const RETRY_AFTER_MS = 6 * 60 * 60_000;

/** Hard stop for a worker; a binary download alone gives up after 15 minutes. */
const WORKER_DEADLINE_MS = 30 * 60_000;

/** Worker phases; `done`, `current`, and `failed` end a run. */
export type AutoUpdatePhase = "checking" | "downloading" | "installing" | "done" | "current" | "failed";

/** Every worker phase, mapped to whether it ends a run. */
const PHASE_IS_FINAL: Record<AutoUpdatePhase, boolean> = {
	checking: false,
	downloading: false,
	installing: false,
	done: true,
	current: true,
	failed: true,
};

/** The worker's status file. */
export interface AutoUpdateState {
	phase: AutoUpdatePhase;
	/** Version the spawning launch's check offered; keys the retry hold-off. */
	target?: string;
	/** Version being installed, or (`done`) the version the PATH launcher now reports. */
	version?: string;
	/** Bytes downloaded so far of `total` (`downloading`). */
	received?: number;
	total?: number;
	/** Why the run failed. */
	error?: string;
	/** `Date.now()` at the write. */
	at: number;
}

/** A status write: everything but the stamp and the target, which the writer adds. */
type StateUpdate = Omit<AutoUpdateState, "at" | "target">;

function statePath(): string {
	return path.join(getUpdateStateDir(), "auto-update.json");
}

function logPath(): string {
	return path.join(getUpdateStateDir(), "auto-update.log");
}

function isPhase(value: unknown): value is AutoUpdatePhase {
	return typeof value === "string" && Object.hasOwn(PHASE_IS_FINAL, value);
}

function optionalString(value: unknown): string | undefined {
	return typeof value === "string" ? value : undefined;
}

function optionalNumber(value: unknown): number | undefined {
	return typeof value === "number" ? value : undefined;
}

/** The status file; undefined when absent, malformed, or unreadable while the worker rewrites it. */
async function readState(file: string): Promise<AutoUpdateState | undefined> {
	let value: unknown;
	try {
		// node:fs rather than Bun.file: on Windows a rejected Bun.file read holds no loop handle (#13470).
		value = JSON.parse(await fs.readFile(file, "utf8"));
	} catch (err) {
		if (!isEnoent(err) && !(err instanceof SyntaxError)) {
			logger.debug("auto-update: status file unreadable", { file, error: String(err) });
		}
		return undefined;
	}
	if (!isRecord(value) || !isPhase(value.phase) || typeof value.at !== "number") return undefined;
	return {
		phase: value.phase,
		target: optionalString(value.target),
		version: optionalString(value.version),
		received: optionalNumber(value.received),
		total: optionalNumber(value.total),
		error: optionalString(value.error),
		at: value.at,
	};
}

/** What the welcome banner shows for a worker's `state`; null when nothing (no update, or no version to name). */
export function describeAutoUpdate(state: AutoUpdateState): VersionUpdate | null {
	const version = state.version ?? state.target;
	if (version === undefined) return null;
	switch (state.phase) {
		case "checking":
		case "installing":
			return { phase: "updating", version };
		case "downloading":
			return {
				phase: "updating",
				version,
				fraction: state.total ? (state.received ?? 0) / state.total : undefined,
			};
		case "done":
			return compareVersions(version, VERSION) > 0 ? { phase: "ready", version } : null;
		case "failed":
			return { phase: "failed", version };
		case "current":
			return null;
	}
}

/**
 * Whether a launch whose check offered `target` starts a worker, given the
 * status `last` left by the previous run: always for a new version, else once
 * that run is {@link RETRY_AFTER_MS} old, however it ended.
 */
export function shouldStartWorker(last: AutoUpdateState | undefined, target: string, now = Date.now()): boolean {
	if (last?.target !== target) return true;
	return now - last.at >= RETRY_AFTER_MS;
}

/** The final status for `outcome`; an install counts once the PATH launcher reports a version newer than this build. */
async function settle(outcome: UpdateOutcome): Promise<StateUpdate> {
	switch (outcome.kind) {
		case "current":
		case "available":
			return { phase: "current" };
		case "unsupported":
			return { phase: "failed", error: outcome.reason };
		case "installed": {
			const { actual, path: launcher } = await verifyInstalledVersion(outcome.version);
			if (actual !== undefined && compareVersions(actual, VERSION) > 0) {
				// The installer already synced an exact verification. The worker also
				// accepts a different newer version (e.g. a concurrent package update).
				if (actual !== outcome.version) await syncRelayAfterVerifiedUpdate(launcher);
				return { phase: "done", version: actual };
			}
			return {
				phase: "failed",
				version: outcome.version,
				error: `${launcher ?? APP_NAME} still reports ${actual ?? "no version"}`,
			};
		}
	}
}

/**
 * Worker entry (`__omp_worker_auto_update`): install the newest release the
 * way `omp update` would, mirroring progress into the status file, and record
 * the outcome. Exits at once when another worker holds the status lock.
 */
export async function runAutoUpdateWorker(): Promise<never> {
	const file = statePath();
	await fs.mkdir(path.dirname(file), { recursive: true });
	const lock = tryAcquireFileLock(file);
	if (!lock) process.exit(0);
	// Launches open the log for appending; the run that owns the lock starts it afresh.
	await fs.truncate(logPath(), 0).catch(() => {});
	const target = process.env[TARGET_ENV] || undefined;
	let queue = Promise.resolve();
	let writtenPhase: AutoUpdatePhase | undefined;
	let writtenAt = 0;
	/** Version the install reported last, kept for a failure that names none. */
	let version: string | undefined;
	/** Serialized status writes; only the lock holder makes them. */
	const put = (update: StateUpdate): Promise<void> => {
		writtenPhase = update.phase;
		writtenAt = Date.now();
		const text = JSON.stringify({ ...update, target, at: writtenAt } satisfies AutoUpdateState);
		queue = queue
			.then(() => Bun.write(file, text))
			.then(
				() => {},
				err => logger.warn("auto-update: status write failed", { error: String(err) }),
			);
		return queue;
	};
	/** Download progress is throttled within a phase, except the completing write. */
	const onProgress = (progress: UpdateProgress): void => {
		version = progress.version;
		const complete = progress.phase === "downloading" && progress.received >= progress.total;
		if (progress.phase === writtenPhase && !complete && Date.now() - writtenAt < PROGRESS_WRITE_MS) return;
		void put(progress);
	};
	const finish = async (update: StateUpdate): Promise<never> => {
		await put(update);
		// stdout is the worker log (`auto-update.log`), after `omp update`'s own output.
		console.log(["auto-update:", update.phase, update.version, update.error].filter(Boolean).join(" "));
		lock.release();
		process.exit(update.phase === "failed" ? 1 : 0);
	};
	const deadline = setTimeout(() => {
		void finish({
			phase: "failed",
			version,
			error: `gave up after ${WORKER_DEADLINE_MS / 60_000} minutes`,
		});
	}, WORKER_DEADLINE_MS);
	await put({ phase: "checking" });
	let final: StateUpdate;
	try {
		final = await settle(await runUpdateCommand({ force: false, check: false, onProgress }));
	} catch (err) {
		final = { phase: "failed", version, error: err instanceof Error ? err.message : String(err) };
	}
	clearTimeout(deadline);
	return finish(final);
}
