//! Our threads' priorities by where their work stands in the frame
//! (`VICTORY_CHAIN_PRIO=1`, off by default; named in `VICTORY_AB` it changes
//! while the title runs, at the next job or round of each thread).
//!
//! On a ROG Xbox Ally X 17 to 18 of our threads were runnable on 16
//! hardware threads, all at normal priority but the lane's, and the work the
//! lane waited for stood up to a time slice of Windows behind work nothing
//! waited for (heap sync jobs: p99 9.9 ms, the longest 31.6 ms, traces
//! x220 and x221; frame length went with the heap sync's busy time, 0.87).
//! What ended the lane's waits there: the heap sync's rounds and its record
//! helpers, the relay's landings and the land helpers, the late-wait
//! thread, the translators, the card; and the lane itself waited in
//! `work spread over threads` for the wide helpers (25 ms a frame, the
//! wide helper last to finish in 1,361 of 2,384 spreads). What nothing on
//! the chain waits for, mostly: the aside thread's pass over the heap's
//! views and the view helpers it spreads over (a list's close waits for that
//! pass 22 times in 3 s, so a waited pass is raised: [`waited_for_bulk`]),
//! and the title's streaming decode (`dstorage`).
//!
//! A thread says what it is ([`be`]) at each job or round; a pool's helper
//! takes the role of the thread that gave the batch ([`current`]), so the
//! records helpers are raised for the heap sync, the land helpers for the
//! relay, the wide helpers for the lane, and the view helpers lowered for
//! the aside thread. [`Role::Plain`] threads (the translators, the title's
//! own) keep their priority. Off, every thread that was changed goes back to
//! the priority it had when it first came here (the heap sync's own raise,
//! `VICTORY_HEAP_LEAN`, is kept: [`lean`]).
//!
//! `VICTORY_CHAIN_POOLS=1` (off by default): while half the translators
//! or more are translating, a batch of bulk work goes to one helper beside
//! the thread that gave it instead of all ([`helpers_for`]), so that fewer
//! of our threads are runnable than there are hardware threads.
//!
//! In a diagnostics build with either switch named, each job of the pools
//! and each round of the chain's threads is timed: wall time, and time off
//! a processor (wall time less the thread's cycles at the time stamp
//! counter's rate: waiting to run, or blocked), for the frame line
//! ([`log`]) and, if the trace records, an instant for a job 0.5 ms or more
//! off a processor.

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering::Relaxed};

/// Where a thread's work stands.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub(crate) enum Role {
    /// Its own priority (translators, the title's threads).
    Plain = 0,
    /// Something on the frame's chain waits for it: above normal.
    Chain = 1,
    /// Nothing waits for it, mostly: below normal, unless waited for.
    Bulk = 2,
}

/// See the file.
pub(crate) fn on() -> bool {
    #[cfg(all(windows, feature = "diagnostics"))]
    if let Some(on) = crate::ab::pick("VICTORY_CHAIN_PRIO") {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CHAIN_PRIO").is_some_and(|v| v != "0"))
}

/// See the file ([`helpers_for`]).
pub(crate) fn pools_on() -> bool {
    #[cfg(all(windows, feature = "diagnostics"))]
    if let Some(on) = crate::ab::pick("VICTORY_CHAIN_POOLS") {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CHAIN_POOLS").is_some_and(|v| v != "0"))
}

const ABOVE: i32 = 1;
const NORMAL: i32 = 0;
const BELOW: i32 = -1;
/// Not looked at yet.
const UNKNOWN: i32 = i32::MIN;

/// What this thread is and what was done to it.
#[derive(Clone, Copy)]
struct Here {
    role: Role,
    /// Raised for `VICTORY_HEAP_LEAN` ([`lean`]).
    lean: bool,
    /// Its priority is its own (the lane's): never changed here.
    fixed: bool,
    /// Its priority is changed by other threads too ([`waited_for_bulk`]):
    /// set every time, under [`BULK`].
    shared: bool,
    /// The priority it had when it first came here.
    base: i32,
    /// The priority set last.
    applied: i32,
}

thread_local! {
    static HERE: Cell<Here> = const {
        Cell::new(Here { role: Role::Plain, lean: false, fixed: false, shared: false, base: UNKNOWN, applied: UNKNOWN })
    };
}

/// This thread's role: what a batch it gives takes.
pub(crate) fn current() -> Role {
    HERE.try_with(|h| h.get().role).unwrap_or(Role::Plain)
}

/// This thread does work of `role` now; its priority follows.
pub(crate) fn be(role: Role) {
    let _ = HERE.try_with(|h| {
        let mut here = h.get();
        here.role = role;
        h.set(here);
    });
    apply();
}

/// This thread is the lane: its batches are the chain's, and its priority is
/// its own (above normal, set where it starts).
pub(crate) fn lane_here() {
    let _ = HERE.try_with(|h| {
        let mut here = h.get();
        (here.role, here.fixed) = (Role::Chain, true);
        h.set(here);
    });
}

/// This thread raised for the heap sync's own switch (`VICTORY_HEAP_LEAN`),
/// or not.
pub(crate) fn lean(on: bool) {
    let _ = HERE.try_with(|h| {
        let mut here = h.get();
        here.lean = on;
        h.set(here);
    });
    apply();
}

/// Lists waiting for bulk work now ([`waited_for_bulk`]).
static BULK_WAITED: AtomicU32 = AtomicU32::new(0);
/// The bulk thread others raise while they wait for it (a handle; 0: none).
static BULK_THREAD: AtomicUsize = AtomicUsize::new(0);
/// Taken to change [`BULK_THREAD`]'s priority, from it or from others.
static BULK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// The priority a thread like `here` is to have now.
fn wanted(here: &Here) -> i32 {
    let own = if here.lean { ABOVE } else { here.base };
    if !on() {
        return own;
    }
    match here.role {
        Role::Chain => ABOVE,
        Role::Bulk if BULK_WAITED.load(Relaxed) > 0 => ABOVE,
        Role::Bulk => BELOW.min(here.base),
        Role::Plain => own,
    }
}

/// This thread's priority as its role, its switch and the switches say.
pub(crate) fn apply() {
    let _ = HERE.try_with(|h| {
        let mut here = h.get();
        if here.fixed {
            return;
        }
        if here.base == UNKNOWN {
            here.base = own_priority();
            here.applied = here.base;
        }
        let want = wanted(&here);
        if here.shared {
            let _held = BULK.lock().unwrap_or_else(|e| e.into_inner());
            // (Under the lock: what the waiters count is what was set.)
            let want = wanted(&here);
            set_priority(want);
            here.applied = want;
        } else if want != here.applied && set_priority(want) {
            here.applied = want;
        }
        h.set(here);
    });
}

/// This thread is the bulk thread that lists may wait for (the aside
/// thread): those that wait raise it ([`waited_for_bulk`]).
pub(crate) fn bulk_thread_here() {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThreadId, OpenThread, THREAD_QUERY_LIMITED_INFORMATION, THREAD_SET_LIMITED_INFORMATION,
        };
        // SAFETY: a handle to this thread, kept as long as the process is.
        let handle = unsafe { OpenThread(THREAD_SET_LIMITED_INFORMATION | THREAD_QUERY_LIMITED_INFORMATION, 0, GetCurrentThreadId()) };
        BULK_THREAD.store(handle as usize, Relaxed);
    }
    let _ = HERE.try_with(|h| {
        let mut here = h.get();
        here.shared = true;
        h.set(here);
    });
    be(Role::Bulk);
}

/// A list stands waiting for bulk work while this lives: the bulk thread
/// and the bulk batches begun meanwhile are raised.
pub(crate) struct Waited;

pub(crate) fn waited_for_bulk() -> Waited {
    let _held = BULK.lock().unwrap_or_else(|e| e.into_inner());
    if BULK_WAITED.fetch_add(1, Relaxed) == 0 && on() {
        set_thread_priority(BULK_THREAD.load(Relaxed), ABOVE);
    }
    Waited
}

impl Drop for Waited {
    fn drop(&mut self) {
        let _held = BULK.lock().unwrap_or_else(|e| e.into_inner());
        if BULK_WAITED.fetch_sub(1, Relaxed) == 1 {
            set_thread_priority(BULK_THREAD.load(Relaxed), if on() { BELOW } else { NORMAL });
        }
    }
}

fn own_priority() -> i32 {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadPriority};
        // SAFETY: this thread's own priority.
        let p = unsafe { GetThreadPriority(GetCurrentThread()) };
        // (THREAD_PRIORITY_ERROR_RETURN.)
        if p == 0x7fff_ffff { NORMAL } else { p }
    }
    #[cfg(not(windows))]
    NORMAL
}

/// This thread's priority; whether it was set.
fn set_priority(p: i32) -> bool {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority};
        // SAFETY: this thread's own priority.
        unsafe { SetThreadPriority(GetCurrentThread(), p) != 0 }
    }
    #[cfg(not(windows))]
    {
        let _ = p;
        false
    }
}

fn set_thread_priority(handle: usize, p: i32) {
    #[cfg(windows)]
    if handle != 0 {
        use windows_sys::Win32::System::Threading::SetThreadPriority;
        // SAFETY: a thread handle of ours ([`bulk_thread_here`]).
        unsafe { SetThreadPriority(handle as _, p) };
    }
    #[cfg(not(windows))]
    let _ = (handle, p);
}

/// Translators translating now ([`translating`]).
static TRANSLATING: AtomicUsize = AtomicUsize::new(0);
/// Translator threads there are.
static TRANSLATORS: AtomicUsize = AtomicUsize::new(0);

/// A translator thread is there.
pub(crate) fn translator_here() {
    TRANSLATORS.fetch_add(1, Relaxed);
    be(Role::Plain);
}

/// A translator translates while this lives.
pub(crate) struct Translating;

pub(crate) fn translating() -> Translating {
    TRANSLATING.fetch_add(1, Relaxed);
    Translating
}

impl Drop for Translating {
    fn drop(&mut self) {
        TRANSLATING.fetch_sub(1, Relaxed);
    }
}

/// Since the last frame line: batches given fewer helpers, and all batches
/// of bulk work.
static CAPPED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// How many of a pool's `helpers` may take jobs of a batch given by a
/// thread of `role` ([`pools_on`]): one, for bulk work nothing waits for
/// while half the translators or more translate; else all.
pub(crate) fn helpers_for(role: Role, helpers: usize) -> usize {
    if role != Role::Bulk || helpers <= 1 {
        return helpers;
    }
    CAPPED[1].fetch_add(1, Relaxed);
    let translators = TRANSLATORS.load(Relaxed);
    let busy = TRANSLATING.load(Relaxed);
    if !pools_on() || BULK_WAITED.load(Relaxed) > 0 || translators == 0 || busy * 2 < translators {
        return helpers;
    }
    CAPPED[0].fetch_add(1, Relaxed);
    1
}

/// What is timed ([`timer`]).
#[derive(Clone, Copy)]
#[repr(usize)]
pub(crate) enum Pool {
    HeapSync,
    Records,
    Views,
    Land,
    Under,
    Wide,
    Relay,
    LateWait,
    Aside,
    Translate,
}

const POOLS: usize = 10;
const NAMES: [&str; POOLS] =
    ["heap sync rounds", "records jobs", "views jobs", "land jobs", "under jobs", "wide jobs", "relay landings", "late-wait rounds", "aside passes", "translations"];

/// By [`Pool`]: jobs, wall ns, ns off a processor, longest wall ns, most ns
/// off a processor in one job.
static STATS: [[AtomicU64; 5]; POOLS] = [const { [const { AtomicU64::new(0) }; 5] }; POOLS];

/// Whether jobs are timed: a diagnostics build with a switch of this file
/// named (set, or in `VICTORY_AB`'s list).
fn timed() -> bool {
    #[cfg(all(windows, feature = "diagnostics"))]
    {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            ["VICTORY_CHAIN_PRIO", "VICTORY_CHAIN_POOLS"]
                .iter()
                .any(|s| std::env::var_os(s).is_some() || crate::ab::bit(s).is_some())
        })
    }
    #[cfg(not(all(windows, feature = "diagnostics")))]
    false
}

/// The time stamp counter's ticks a second, once a second of them was seen
/// (0 before).
fn tsc_rate() -> u64 {
    static FROM: OnceLock<(std::time::Instant, u64)> = OnceLock::new();
    static RATE: AtomicU64 = AtomicU64::new(0);
    let rate = RATE.load(Relaxed);
    if rate != 0 {
        return rate;
    }
    let (t0, c0) = *FROM.get_or_init(|| (std::time::Instant::now(), tsc()));
    let seconds = t0.elapsed().as_secs_f64();
    if seconds < 1.0 {
        return 0;
    }
    let rate = (tsc().wrapping_sub(c0) as f64 / seconds) as u64;
    RATE.store(rate, Relaxed);
    rate
}

fn tsc() -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: every x86-64 processor has the instruction.
        unsafe { core::arch::x86_64::_rdtsc() }
    }
    #[cfg(not(target_arch = "x86_64"))]
    0
}

/// This thread's cycles so far (0: not known).
fn cycles() -> u64 {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::GetCurrentThread;
        // (In kernel32; the bindings have it under a feature not taken.)
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn QueryThreadCycleTime(thread: windows_sys::Win32::Foundation::HANDLE, cycles: *mut u64) -> i32;
        }
        let mut c = 0u64;
        // SAFETY: this thread's own count, into a local.
        unsafe { QueryThreadCycleTime(GetCurrentThread(), &mut c) };
        c
    }
    #[cfg(not(windows))]
    0
}

/// A job or a round of `Pool`, timed until dropped ([`timed`]).
pub(crate) struct Timer(Option<(Pool, std::time::Instant, u64)>);

pub(crate) fn timer(pool: Pool) -> Timer {
    Timer(timed().then(|| (pool, std::time::Instant::now(), cycles())))
}

impl Drop for Timer {
    fn drop(&mut self) {
        let Some((pool, began, c0)) = self.0 else {
            return;
        };
        let wall = began.elapsed().as_nanos() as u64;
        let rate = tsc_rate();
        let off = if rate == 0 {
            0
        } else {
            let on_cpu = (cycles().saturating_sub(c0) as f64 * 1e9 / rate as f64) as u64;
            wall.saturating_sub(on_cpu)
        };
        let s = &STATS[pool as usize];
        s[0].fetch_add(1, Relaxed);
        s[1].fetch_add(wall, Relaxed);
        s[2].fetch_add(off, Relaxed);
        s[3].fetch_max(wall, Relaxed);
        s[4].fetch_max(off, Relaxed);
        if off >= 500_000 && crate::trace::on() {
            crate::trace::instant(
                "chain: a job off a processor",
                &["pool", "wall_us", "off_us"],
                pool as u64,
                wall / 1000,
                off / 1000,
            );
        }
    }
}

/// For the frame-rate line: the timed jobs per frame, by pool.
pub(crate) fn log(frames: f64) {
    if !timed() || frames <= 0.0 {
        return;
    }
    let mut parts = Vec::new();
    for (i, s) in STATS.iter().enumerate() {
        let [n, wall, off, longest, most_off] = [0, 1, 2, 3, 4].map(|k| s[k].swap(0, Relaxed));
        if n == 0 {
            continue;
        }
        parts.push(format!(
            "{} {:.0} a frame, {:.2} ms, {:.2} ms of it off a processor ({:.0}%), longest {:.2} ms, most off in one {:.2} ms",
            NAMES[i],
            n as f64 / frames,
            wall as f64 / 1e6 / frames,
            off as f64 / 1e6 / frames,
            100.0 * off as f64 / wall.max(1) as f64,
            longest as f64 / 1e6,
            most_off as f64 / 1e6,
        ));
    }
    let [capped, bulk] = [0, 1].map(|k| CAPPED[k].swap(0, Relaxed));
    tracing::info!(
        "our threads by the frame's chain (VICTORY_CHAIN_PRIO={}, VICTORY_CHAIN_POOLS={}; off a processor: waiting to run or blocked): {}; \
         bulk batches {:.1} a frame, {:.1} of them on one helper",
        u8::from(on()),
        u8::from(pools_on()),
        parts.join("; "),
        bulk as f64 / frames,
        capped as f64 / frames,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roles_give_priorities_only_when_on() {
        let base = Here { role: Role::Plain, lean: false, fixed: false, shared: false, base: NORMAL, applied: NORMAL };
        // Off (the default in tests): each thread its own, or the lean raise.
        if !on() {
            assert_eq!(wanted(&Here { role: Role::Chain, ..base }), NORMAL);
            assert_eq!(wanted(&Here { role: Role::Bulk, base: BELOW, ..base }), BELOW);
            assert_eq!(wanted(&Here { role: Role::Plain, lean: true, ..base }), ABOVE);
        }
    }

    #[test]
    fn bulk_batches_keep_their_helpers_unless_capped() {
        assert_eq!(helpers_for(Role::Chain, 3), 3);
        assert_eq!(helpers_for(Role::Plain, 3), 3);
        if !pools_on() {
            assert_eq!(helpers_for(Role::Bulk, 3), 3);
        }
    }

    #[test]
    fn a_waited_bulk_thread_is_counted_while_waited() {
        let before = BULK_WAITED.load(Relaxed);
        {
            let _w = waited_for_bulk();
            assert!(BULK_WAITED.load(Relaxed) > before);
        }
        assert!(BULK_WAITED.load(Relaxed) >= before);
    }
}
