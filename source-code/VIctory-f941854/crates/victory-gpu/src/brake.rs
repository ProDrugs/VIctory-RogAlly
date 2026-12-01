//! The memory brake (`VICTORY_MEMORY_BRAKE=1`; off by default).
//!
//! On a PC whose RAM is the card's too (the ROG Xbox Ally X: 16 GB for both),
//! a big load can take the last of it in seconds: in run x173 the host copies
//! of title memory went from 1.6 to 4.1 GB in 30 s, free RAM fell to 49 MB
//! and the device was lost 15 s later. The strict window budget could not
//! help: the new windows were held by lists and slots, not idle.
//!
//! While free physical RAM is under a floor ([`floor`], 700 MB; out again
//! above [`release`], the floor and 300 MB), with the switch on:
//! - **waits**: before a submission is prepared, the thread that submits
//!   waits for the flights in the air to land, at most [`wait_most_us`] in a
//!   frame (80 ms), so that its producers slow down (the title's queue fills
//!   behind it and the title waits there) and what landed lists held can go.
//!   Only with the relay (`VICTORY_RELAY`): its thread lands flights without
//!   the submission lock. A wait that runs out is counted and said. With
//!   `VICTORY_BRAKE_WAIT_SWEEP=1` only when the sweep below is due
//!   ([`wait_at_sweep`]).
//! - **lets go now**, not at the once-a-second sweep: when the floor is
//!   crossed, then every [`SWEEP_MS`] while under it, and only with nothing in
//!   the air (as the sweep itself): every window the strict budget could let
//!   go of, whatever the band and the cap; idle staging buffers; host copies
//!   of textures the title fills idle for [`TEXTURE_IDLE_MS`]; spare scratch
//!   chunks; empty blocks of the pools.
//! - **cuts finer**: a draw's new window on a 64 KiB grid ([`GRID`]); a
//!   slot's keeps its grid (the pass that brings it up to date finds it by it).
//! - **holds textures back**: the texture pass makes no new host copy or
//!   staging buffer (but for a bake); the slots stay due and are served when
//!   the brake lets go (`VICTORY_MEMORY_BRAKE_TEXTURES=0`: not held).
//!
//! Nothing here changes data: what goes is only what nothing names (made
//! again from title memory at its next use), the waits only wait, and a
//! texture held back shows as before it was due.
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

const MIB: u64 = 1 << 20;

/// The grid of a draw's new window while the brake is on.
pub(crate) const GRID: u64 = 64 << 10;

/// While under the floor: the brake's sweep at most this often.
const SWEEP_MS: u64 = 250;

/// While under the floor: host copies of textures the title fills go when
/// idle this long (and four frames). At least the 1 s that protects one
/// handed out and not yet recorded (`crate::host::vram_idle_ms`).
pub(crate) const TEXTURE_IDLE_MS: u64 = 2_000;

/// How often free RAM is asked, at most.
const SAMPLE_MS: u64 = 8;

/// `VICTORY_MEMORY_BRAKE=1`.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_MEMORY_BRAKE").is_some_and(|v| v == "1"))
}

fn env_u64(name: &str) -> Option<u64> {
    std::env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok())
}

/// The floor of free physical RAM, in bytes (`VICTORY_MEMORY_BRAKE_MB`, 700).
fn floor() -> u64 {
    static FLOOR: OnceLock<u64> = OnceLock::new();
    *FLOOR.get_or_init(|| env_u64("VICTORY_MEMORY_BRAKE_MB").filter(|&mb| mb > 0).unwrap_or(700) * MIB)
}

/// Free physical RAM above which the brake lets go, in bytes
/// (`VICTORY_MEMORY_BRAKE_RELEASE_MB`; the floor and 300 MB; never under it).
fn release() -> u64 {
    static RELEASE: OnceLock<u64> = OnceLock::new();
    *RELEASE.get_or_init(|| {
        let floor = floor();
        env_u64("VICTORY_MEMORY_BRAKE_RELEASE_MB").map_or(floor + 300 * MIB, |mb| mb * MIB).max(floor)
    })
}

/// The most the thread that submits waits for landings in one frame, in
/// microseconds (`VICTORY_MEMORY_BRAKE_WAIT_MS`, 80; at most 250; 0: no waits).
fn wait_most_us() -> u64 {
    static MOST: OnceLock<u64> = OnceLock::new();
    *MOST.get_or_init(|| env_u64("VICTORY_MEMORY_BRAKE_WAIT_MS").unwrap_or(80).min(250) * 1000)
}

/// Whether the texture pass is held back while the brake is on
/// (`VICTORY_MEMORY_BRAKE_TEXTURES=0`: not).
fn hold_textures() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_MEMORY_BRAKE_TEXTURES").is_none_or(|v| v != "0"))
}

/// Whether the thread that submits waits for landings only when the brake's
/// sweep is due (`VICTORY_BRAKE_WAIT_SWEEP=1`; off: before every submission
/// prepared while the brake is on). The sweep needs nothing in the air; it
/// runs at most every [`SWEEP_MS`], and the wait that lets it run is kept.
///
/// Why: on the Ally with `VICTORY_MEMORY_BRAKE_GPU_MB=10000` the brake went
/// on in heavy streets and stayed on (runs x236 from 10:32:07, x237 from
/// 10:53:56): 120-160 waits for landings a second, 480-590 ms in all, about
/// 60 ms of each 120 ms frame of the submitting thread, which bounds the
/// frame. Each wait lets everything in the air land before the next
/// submission is prepared, so the card and the thread that submits never
/// work at once; 4 sweeps a second used 4 of those waits. (The frame-rate
/// line counted these waits as "planning steps done on the card".) With
/// the switch the others are left out and counted ("not waited, the sweep
/// not due"). What they did besides: they slowed the producers down, and
/// lists that landed sooner let go of their memory sooner. A/B-able with
/// `VICTORY_AB` in diagnostics builds.
pub(crate) fn wait_at_sweep() -> bool {
    // Over the hard limit (`VICTORY_MEMORY_BRAKE_HARD_MB`; 0 or unset: none)
    // the brake waits before every submission again, whatever the switch:
    // the sweep-only waits let the card's memory climb to 10.8 GB (x241,
    // x243 lost at 10.8 GB), a few hundred MB from where devices were lost.
    if hard_mb() > 0 && over_hard() {
        return false;
    }
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_BRAKE_WAIT_SWEEP") {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_BRAKE_WAIT_SWEEP"))
}

/// Whether the brake is on now (free RAM under the floor, not yet over the
/// release). Never with the switch off.
static ENGAGED: AtomicBool = AtomicBool::new(false);
/// The last sample of free physical RAM, and when it is due again.
static FREE: AtomicU64 = AtomicU64::new(u64::MAX);
static NEXT_SAMPLE: AtomicU64 = AtomicU64::new(0);

/// The card's memory in use at the brake's last look, in bytes.
static GPU_USED: AtomicU64 = AtomicU64::new(0);

/// Whether the brake is on now.
pub(crate) fn engaged() -> bool {
    ENGAGED.load(Relaxed)
}

/// Whether the texture pass makes no new host copy now (but for a bake).
pub(crate) fn holds_textures() -> bool {
    engaged() && hold_textures() && over_hard()
}

/// Whether the card's memory in use is over the hard limit
/// (`VICTORY_MEMORY_BRAKE_HARD_MB`); true when no hard limit is set, so the
/// brake holds textures as before. With a hard limit the texture pass goes on
/// under it: held back while the brake stayed on in busy streets (20,000 passes
/// in x237 and x241), new textures never came and the world showed the
/// neutral grey stand-ins.
fn over_hard() -> bool {
    let hard_mb = hard_mb();
    hard_mb == 0 || GPU_USED.load(Relaxed) > hard_mb * MIB
}

/// `VICTORY_MEMORY_BRAKE_HARD_MB` (0 or unset: none).
fn hard_mb() -> u64 {
    static HARD_MB: OnceLock<u64> = OnceLock::new();
    *HARD_MB.get_or_init(|| env_u64("VICTORY_MEMORY_BRAKE_HARD_MB").unwrap_or(0))
}

/// The brake's state for free RAM `free`, from `was`.
fn next_engaged(was: bool, free: u64, floor: u64, release: u64) -> bool {
    if was { free < release } else { free < floor }
}

/// What [`check`] found.
pub(crate) enum Check {
    /// The brake is not on.
    Calm,
    /// It is; `fresh`: it went on at this look.
    Engaged { fresh: bool },
}

/// Asks the free RAM (at most every [`SAMPLE_MS`]) and moves the brake.
/// Called by the thread that submits, before a submission is prepared.
pub(crate) fn check() -> Check {
    if !on() {
        return Check::Calm;
    }
    let now = crate::host::now_ms();
    let was = engaged();
    if now < NEXT_SAMPLE.load(Relaxed) {
        return if was { Check::Engaged { fresh: false } } else { Check::Calm };
    }
    NEXT_SAMPLE.store(now + SAMPLE_MS, Relaxed);
    // (A failed sample keeps the state.)
    let Some(free) = crate::host::available_physical_ram() else {
        return if was { Check::Engaged { fresh: false } } else { Check::Calm };
    };
    FREE.store(free, Relaxed);
    // The card's memory in use (`VICTORY_MEMORY_BRAKE_GPU_MB`, 11500; 0:
    // not asked): every run that lost the card had 12.3-13.1 GB of it in
    // use at the loss, every one that lived peaked at 11.5-12.6 GB, and free
    // RAM foretold neither (from 26 to 1,149 MB at the last line). On above
    // the limit, off 500 MB under it.
    static GPU_MB: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let gpu_mb = *GPU_MB.get_or_init(|| env_u64("VICTORY_MEMORY_BRAKE_GPU_MB").unwrap_or(11_500));
    let gpu_over = gpu_mb > 0
        && crate::host::host().and_then(|h| h.video_memory()).is_some_and(|[_, used, ..]| {
            // Without the host copies of textures past their fixed limit
            // (`VICTORY_TEXTURE_DEDICATED_MB`): they lie in the card's own
            // memory, and these lines stand for the PC's RAM, which the
            // system counts in with it (both lines were set with 800 MB of
            // such copies and 3.2 GB of the card's own memory in use).
            let used = used.saturating_sub(crate::resource::past_fixed_limit());
            GPU_USED.store(used, Relaxed);
            let limit = gpu_mb * MIB;
            if was { used + 500 * MIB > limit } else { used > limit }
        });
    let is = next_engaged(was, free, floor(), release()) || gpu_over;
    if is != was {
        ENGAGED.store(is, Relaxed);
        if is {
            ENGAGED_AT.store(now, Relaxed);
            STATS[S_ENGAGED].fetch_add(1, Relaxed);
            tracing::warn!(
                "memory brake (VICTORY_MEMORY_BRAKE): on, {} MiB of RAM free under the floor of {} MiB: waiting for landings \
                 (at most {} ms a frame), letting go of what nothing names now, new windows of draws on a {} KiB grid{}",
                free >> 20,
                floor() >> 20,
                wait_most_us() / 1000,
                GRID >> 10,
                if hold_textures() { ", no new host copies of textures but for bakes" } else { "" },
            );
            crate::host::trail(|| format!("memory brake on: {} MiB of RAM free", free >> 20));
        } else {
            tracing::info!(
                "memory brake (VICTORY_MEMORY_BRAKE): off, {} MiB of RAM free over {} MiB, after {} ms on",
                free >> 20,
                release() >> 20,
                now.saturating_sub(ENGAGED_AT.load(Relaxed)),
            );
            crate::host::trail(|| format!("memory brake off: {} MiB of RAM free", free >> 20));
            // The last second's line.
            say(now, true);
        }
        return if is { Check::Engaged { fresh: true } } else { Check::Calm };
    }
    if is { Check::Engaged { fresh: false } } else { Check::Calm }
}

static ENGAGED_AT: AtomicU64 = AtomicU64::new(0);

/// The frame the wait budget is for, and the microseconds waited in it.
static BUDGET: [AtomicU64; 2] = [const { AtomicU64::new(u64::MAX) }, const { AtomicU64::new(0) }];

/// What is left to wait of `most` in `frame`, with `spent` waited in
/// `budget_frame`.
fn left_of(frame: u64, budget_frame: u64, spent: u64, most: u64) -> u64 {
    if frame != budget_frame { most } else { most.saturating_sub(spent) }
}

/// How long the thread that submits may wait for landings now: `None` if
/// this frame's waits are spent (counted).
pub(crate) fn wait_budget() -> Option<std::time::Duration> {
    let frame = crate::frame::current();
    let left = left_of(frame, BUDGET[0].load(Relaxed), BUDGET[1].load(Relaxed), wait_most_us());
    if left == 0 {
        STATS[S_SPENT].fetch_add(1, Relaxed);
        return None;
    }
    Some(std::time::Duration::from_micros(left))
}

/// A wait for landings of `us` ended; `landed`: everything in the air had
/// landed, else it ran out.
pub(crate) fn waited(us: u64, landed: bool) {
    let frame = crate::frame::current();
    if BUDGET[0].swap(frame, Relaxed) != frame {
        BUDGET[1].store(0, Relaxed);
    }
    BUDGET[1].fetch_add(us, Relaxed);
    STATS[S_WAITS].fetch_add(1, Relaxed);
    STATS[S_WAITED_US].fetch_add(us, Relaxed);
    STATS[S_LONGEST_US].fetch_max(us, Relaxed);
    if !landed {
        // Said once a second at most; the line counts them all.
        if STATS[S_TIMEOUTS].fetch_add(1, Relaxed) == 0 {
            tracing::warn!(
                "memory brake: a wait for landings ran out after {:.1} ms with flights still in the air; the submission goes on \
                 (nothing let go behind them)",
                us as f64 / 1000.0
            );
        }
    }
}

/// Flights were in the air and no wait was possible (no relay): counted.
pub(crate) fn no_wait() {
    STATS[S_NO_WAIT].fetch_add(1, Relaxed);
}

static LAST_SWEEP: AtomicU64 = AtomicU64::new(0);

/// Whether a sweep is due at `now` with the last at `last`: at the look that
/// put the brake on, then every [`SWEEP_MS`].
fn due(fresh: bool, now: u64, last: u64) -> bool {
    fresh || now >= last + SWEEP_MS
}

/// Whether the brake's sweep is due: at the look that put the brake on,
/// then every [`SWEEP_MS`].
pub(crate) fn sweep_due(fresh: bool) -> bool {
    let now = crate::host::now_ms();
    if due(fresh, now, LAST_SWEEP.load(Relaxed)) {
        LAST_SWEEP.store(now, Relaxed);
        return true;
    }
    false
}

/// Whether [`sweep_due`] would say so now (it is not taken).
pub(crate) fn sweep_would_be_due(fresh: bool) -> bool {
    due(fresh, crate::host::now_ms(), LAST_SWEEP.load(Relaxed))
}

/// Flights were in the air and the wait was left out, the sweep not due
/// ([`wait_at_sweep`]): counted.
pub(crate) fn not_due() {
    STATS[S_NOT_DUE].fetch_add(1, Relaxed);
}

/// What one sweep of the brake let go, each a count and bytes: windows,
/// staging buffers of textures, host copies of textures, spare scratch
/// chunks; then bytes of empty pool blocks, and the bytes of windows left.
#[derive(Default)]
pub(crate) struct Swept {
    pub(crate) windows: (u64, u64),
    pub(crate) staging: (u64, u64),
    pub(crate) textures: (u64, u64),
    pub(crate) chunks: (u64, u64),
    pub(crate) blocks: u64,
    pub(crate) windows_left: u64,
}

pub(crate) fn swept(what: Swept, us: u64) {
    STATS[S_SWEEPS].fetch_add(1, Relaxed);
    STATS[S_SWEEP_US].fetch_add(us, Relaxed);
    for (i, (n, bytes)) in [what.windows, what.staging, what.textures, what.chunks].into_iter().enumerate() {
        STATS[S_GONE + 2 * i].fetch_add(n, Relaxed);
        STATS[S_GONE + 2 * i + 1].fetch_add(bytes, Relaxed);
    }
    STATS[S_BLOCKS].fetch_add(what.blocks, Relaxed);
    WINDOWS_LEFT.store(what.windows_left, Relaxed);
}

/// The texture pass was held back (counted, once per pass).
pub(crate) fn texture_held() {
    STATS[S_HELD].fetch_add(1, Relaxed);
}

static WINDOWS_LEFT: AtomicU64 = AtomicU64::new(0);

const S_ENGAGED: usize = 0;
const S_WAITS: usize = 1;
const S_WAITED_US: usize = 2;
const S_LONGEST_US: usize = 3;
const S_TIMEOUTS: usize = 4;
const S_SPENT: usize = 5;
const S_NO_WAIT: usize = 6;
const S_SWEEPS: usize = 7;
const S_SWEEP_US: usize = 8;
/// Four pairs (count, bytes): windows, staging, textures, chunks.
const S_GONE: usize = 9;
const S_BLOCKS: usize = 17;
const S_HELD: usize = 18;
const S_NOT_DUE: usize = 19;
/// Since the last line (but [`S_ENGAGED`], since the start).
static STATS: [AtomicU64; 20] = [const { AtomicU64::new(0) }; 20];

static LAST_SAID: AtomicU64 = AtomicU64::new(0);

/// Once a second while the brake is on (and once as it goes off): what it
/// did. Called by the thread that submits.
pub(crate) fn tick() {
    if !on() {
        return;
    }
    let now = crate::host::now_ms();
    if engaged() && now >= LAST_SAID.load(Relaxed) + 1000 {
        say(now, false);
    }
}

fn say(now: u64, last: bool) {
    LAST_SAID.store(now, Relaxed);
    let take = |i: usize| STATS[i].swap(0, Relaxed);
    let mb = |b: u64| b as f64 / MIB as f64;
    let (waits, waited, longest, timeouts, spent, no_wait) =
        (take(S_WAITS), take(S_WAITED_US), take(S_LONGEST_US), take(S_TIMEOUTS), take(S_SPENT), take(S_NO_WAIT));
    let (sweeps, sweep_us) = (take(S_SWEEPS), take(S_SWEEP_US));
    let gone: [u64; 8] = std::array::from_fn(|i| take(S_GONE + i));
    let (blocks, held, not_due) = (take(S_BLOCKS), take(S_HELD), take(S_NOT_DUE));
    let at_sweep = if wait_at_sweep() { "on" } else { "off" };
    tracing::info!(
        "memory brake{}: {} MiB of RAM free (floor {} MiB, off over {} MiB; on {} times since the start); this second: \
         {waits} waits for landings, {:.1} ms in all (longest {:.1} ms; {timeouts} ran out; {spent} not waited, the frame's \
         {} ms spent; {no_wait} not waited, no relay; {not_due} not waited, the sweep not due, VICTORY_BRAKE_WAIT_SWEEP \
         is {at_sweep}); {sweeps} sweeps ({:.1} ms) let go {} windows {:.0} MB, {} staging \
         buffers {:.0} MB, {} host copies of textures {:.0} MB, {} spare scratch chunks {:.0} MB, {:.0} MB of empty pool \
         blocks; texture passes held back: {held}; windows of title memory now {:.0} MB",
        if last { " (going off)" } else { "" },
        FREE.load(Relaxed) >> 20,
        floor() >> 20,
        release() >> 20,
        STATS[S_ENGAGED].load(Relaxed),
        waited as f64 / 1000.0,
        longest as f64 / 1000.0,
        wait_most_us() / 1000,
        sweep_us as f64 / 1000.0,
        gone[0],
        mb(gone[1]),
        gone[2],
        mb(gone[3]),
        gone[4],
        mb(gone[5]),
        gone[6],
        mb(gone[7]),
        mb(blocks),
        mb(WINDOWS_LEFT.load(Relaxed)),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_brake_goes_on_under_the_floor_and_off_over_the_release() {
        let (floor, release) = (700 * MIB, 1000 * MIB);
        assert!(!next_engaged(false, 700 * MIB, floor, release));
        assert!(next_engaged(false, 699 * MIB, floor, release));
        // Between the two it stays as it was.
        assert!(next_engaged(true, 900 * MIB, floor, release));
        assert!(!next_engaged(false, 900 * MIB, floor, release));
        assert!(!next_engaged(true, 1000 * MIB, floor, release));
        assert!(next_engaged(true, 49 * MIB, floor, release));
    }

    #[test]
    fn the_wait_budget_is_per_frame() {
        let most = 80_000;
        // A new frame: all of it.
        assert_eq!(left_of(7, 6, 80_000, most), most);
        assert_eq!(left_of(7, u64::MAX, 0, most), most);
        // The same frame: what is left, never less than nothing.
        assert_eq!(left_of(7, 7, 30_000, most), 50_000);
        assert_eq!(left_of(7, 7, 90_000, most), 0);
    }

    #[test]
    fn off_by_default() {
        // (No test sets the switch.)
        assert!(!on());
        assert!(matches!(check(), Check::Calm));
        assert!(!engaged());
        assert!(!holds_textures());
        assert!(!wait_at_sweep());
    }

    #[test]
    fn the_sweep_is_due_when_fresh_or_after_its_interval() {
        assert!(due(true, 0, 0));
        assert!(due(true, 10, 5));
        assert!(!due(false, 100, 0));
        assert!(!due(false, SWEEP_MS - 1, 0));
        assert!(due(false, SWEEP_MS, 0));
        assert!(due(false, 1000 + SWEEP_MS, 1000));
    }

    #[test]
    fn the_grid_is_one_the_windows_take() {
        assert!(GRID.is_power_of_two());
        assert_eq!(GRID, 64 << 10);
        const { assert!(TEXTURE_IDLE_MS >= 1_000) };
    }
}
