//! Diagnostics: a frame trace of a few seconds, for the critical path of real
//! frames. `VICTORY_TRACE=<file.json>` records from `VICTORY_TRACE_AT`
//! seconds after the process started (30) for `VICTORY_TRACE_SECONDS` (3),
//! then writes a Chrome trace (`chrome://tracing`, Perfetto): one event a
//! line, `ph` X (spans) or i (instants), `ts`/`dur` in microseconds from the
//! window's start, `cat` work, wait, mark or card, and a few `args` each.
//!
//! What is recorded: the title's calls (Submit, Present, Signal, Wait, its
//! polls of fence values and the events it asks for), the line of
//! submissions (`queue::behind`: each step with its kind, each idle with its
//! reason), the host's submit and its phases, the translating threads'
//! pieces (`list::thin`), the heap sync, the relay and the landing threads,
//! every fence we set, the spans of [`crate::timeline::span`]; and the card:
//! when each submission began and ended on it, by its own timestamps,
//! placed on the PC's clock (`GetClockCalibration`), on a thread "card".
//!
//! Each thread writes into a block of a buffer made before the window opens
//! (it takes a block with one atomic addition when it needs one): no
//! allocation and no lock on the way. Off, a hook is one relaxed load.

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicPtr, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};

/// The bits of [`ACTIVE`]: the timeline (`crate::timeline`) records, this
/// trace records.
pub(crate) const TIMELINE: u8 = 1;
pub(crate) const TRACING: u8 = 2;

/// What records now: one load tells a hook whether it has anything to do.
pub(crate) static ACTIVE: AtomicU8 = AtomicU8::new(0);

/// Whether the trace records now.
#[inline(always)]
pub fn on() -> bool {
    ACTIVE.load(Ordering::Relaxed) & TRACING != 0
}

/// What an event is for the reader.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum Cat {
    /// Something done.
    Work,
    /// Standing idle for something.
    Wait,
    /// A moment (an instant).
    Mark,
    /// A submission on the card (its ticks, converted when written).
    Card,
}

#[derive(Clone, Copy)]
struct Ev {
    t0: u64,
    t1: u64,
    a: u64,
    b: u64,
    c: u64,
    name: &'static str,
    /// The names of `a`, `b`, `c` (fewer: those left out are not written; a
    /// name beginning with `&` is written in hex, as a string).
    keys: &'static [&'static str],
    cat: Cat,
}

/// Events in a thread's block.
const BLOCK: usize = 4096;

static EVENTS: AtomicPtr<Ev> = AtomicPtr::new(std::ptr::null_mut());
/// Per block: events written (by its thread alone), and its thread.
static USED: AtomicPtr<AtomicU32> = AtomicPtr::new(std::ptr::null_mut());
static OWNER: AtomicPtr<AtomicU32> = AtomicPtr::new(std::ptr::null_mut());
static BLOCKS: AtomicUsize = AtomicUsize::new(0);
static NEXT_BLOCK: AtomicUsize = AtomicUsize::new(0);
/// Events there was no block for.
static LOST: AtomicU64 = AtomicU64::new(0);

/// The thread id the card's spans are written under.
const CARD_THREAD: u32 = 1;

/// The performance counter: the clock the card's is calibrated against.
#[inline(always)]
pub fn ticks() -> u64 {
    let mut t = 0;
    // SAFETY: a valid out pointer.
    unsafe { windows_sys::Win32::System::Performance::QueryPerformanceCounter(&mut t) };
    t as u64
}

/// [`ticks`] a second.
#[cfg(test)]
pub(crate) fn ticks_per_second() -> u64 {
    frequency()
}

fn frequency() -> u64 {
    static F: OnceLock<u64> = OnceLock::new();
    *F.get_or_init(|| {
        let mut f = 0;
        // SAFETY: a valid out pointer.
        unsafe { windows_sys::Win32::System::Performance::QueryPerformanceFrequency(&mut f) };
        f.max(1) as u64
    })
}

thread_local! {
    /// This thread's block (its number plus one; 0: none yet) and the
    /// events in it.
    static MINE: Cell<(usize, usize)> = const { Cell::new((0, 0)) };
    static TID: Cell<u32> = const { Cell::new(0) };
}

fn tid() -> u32 {
    TID.with(|t| {
        if t.get() == 0 {
            // SAFETY: a plain query.
            t.set(unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() });
        }
        t.get()
    })
}

/// Writes `ev` into this thread's block.
#[inline(never)]
fn put(ev: Ev) {
    let events = EVENTS.load(Ordering::Acquire);
    if events.is_null() {
        return;
    }
    let blocks = BLOCKS.load(Ordering::Relaxed);
    let (mut block, mut used) = MINE.with(Cell::get);
    if block == 0 || used == BLOCK {
        if NEXT_BLOCK.load(Ordering::Relaxed) >= blocks {
            LOST.fetch_add(1, Ordering::Relaxed);
            return;
        }
        let taken = NEXT_BLOCK.fetch_add(1, Ordering::Relaxed);
        if taken >= blocks {
            LOST.fetch_add(1, Ordering::Relaxed);
            return;
        }
        // SAFETY: `blocks` places each, made before the window opened.
        unsafe { (*OWNER.load(Ordering::Acquire).add(taken)).store(tid(), Ordering::Relaxed) };
        (block, used) = (taken + 1, 0);
    }
    // SAFETY: inside the buffer; this place is this thread's alone, and the
    // count is raised only after it is written.
    unsafe {
        events.add((block - 1) * BLOCK + used).write(ev);
        (*USED.load(Ordering::Acquire).add(block - 1)).store(used as u32 + 1, Ordering::Release);
    }
    MINE.with(|m| m.set((block, used + 1)));
}

/// A moment, on this thread.
#[inline(always)]
pub fn instant(name: &'static str, keys: &'static [&'static str], a: u64, b: u64, c: u64) {
    if on() {
        let t = ticks();
        put(Ev { t0: t, t1: t, a, b, c, name, keys, cat: Cat::Mark });
    }
}

/// A span of this thread from `t0` ([`ticks`]) until now. (Nothing if
/// `t0` is 0: it began while the trace was off.)
#[inline(always)]
pub fn since(t0: u64, cat: Cat, name: &'static str, keys: &'static [&'static str], a: u64, b: u64, c: u64) {
    if t0 != 0 && on() {
        put(Ev { t0, t1: ticks(), a, b, c, name, keys, cat });
    }
}

/// [`ticks`] if the trace records, else 0 (for [`since`]).
#[inline(always)]
pub fn now() -> u64 {
    if on() { ticks() } else { 0 }
}

/// A submission ran on the card from `t0` to `t1` (the card's ticks),
/// signalled with `fence` (the host's fence value).
pub(crate) fn card(t0: u64, t1: u64, fence: u64, lists: u64) {
    if !EVENTS.load(Ordering::Acquire).is_null() {
        put(Ev { t0, t1, a: fence, b: lists, c: 0, name: "card: a submission", keys: &["fence", "lists"], cat: Cat::Card });
    }
}

/// The title asked the fence `fence` for its value and got `value`: the
/// same answer again and again is one span ("title polls a fence", a wait),
/// written when the answer changes, if it lasted 50 µs or more.
#[inline(always)]
pub(crate) fn polled(fence: usize, value: u64) {
    if !on() {
        return;
    }
    thread_local! {
        /// The same answer: fence, value, from, to.
        static SAME: Cell<(usize, u64, u64, u64)> = const { Cell::new((0, 0, 0, 0)) };
    }
    let t = ticks();
    SAME.with(|same| {
        let (was_fence, was, from, to) = same.get();
        let gap = t.saturating_sub(to) * 1_000_000 / frequency();
        if (was_fence, was) == (fence, value) && gap < 1000 {
            same.set((fence, value, from, t));
            return;
        }
        if was_fence != 0 && (to - from) * 1_000_000 / frequency() >= 50 {
            put(Ev {
                t0: from,
                t1: to,
                a: was_fence as u64,
                b: was,
                c: value,
                name: "title polls a fence",
                keys: &["&fence", "value", "then"],
                cat: Cat::Wait,
            });
        }
        same.set((fence, value, t, t));
    });
}

/// A span of this thread: from where it is made until it is dropped.
pub struct Span {
    t0: u64,
    cat: Cat,
    name: &'static str,
    keys: &'static [&'static str],
    args: (u64, u64, u64),
}

/// A span of work named `name`, with up to three numbers named by `keys`.
#[inline(always)]
pub fn span(name: &'static str, keys: &'static [&'static str], a: u64, b: u64, c: u64) -> Span {
    Span { t0: now(), cat: Cat::Work, name, keys, args: (a, b, c) }
}

/// A span standing idle, named `name` (its reason).
#[inline(always)]
pub fn wait(name: &'static str, keys: &'static [&'static str], a: u64, b: u64, c: u64) -> Span {
    Span { t0: now(), cat: Cat::Wait, name, keys, args: (a, b, c) }
}

impl Span {
    /// Its numbers, now known.
    #[inline(always)]
    pub fn args(&mut self, a: u64, b: u64, c: u64) {
        self.args = (a, b, c);
    }

    /// Its name, now known.
    #[inline(always)]
    pub fn rename(&mut self, name: &'static str) {
        self.name = name;
    }

    /// The span ends here.
    #[inline(always)]
    pub fn end(self) {}
}

impl Drop for Span {
    #[inline(always)]
    fn drop(&mut self) {
        if self.t0 != 0 {
            let (a, b, c) = self.args;
            since(self.t0, self.cat, self.name, self.keys, a, b, c);
        }
    }
}

/// A span of `crate::timeline::span` (no numbers): a wait if its name says
/// it waits.
pub(crate) fn timeline_span(name: &'static str, t0: u64, t1: u64) {
    let cat = if name.contains("wait") || name.contains("settling") { Cat::Wait } else { Cat::Work };
    put(Ev { t0, t1, a: 0, b: 0, c: 0, name, keys: &[], cat });
}

/// What was asked for.
struct Asked {
    file: std::path::PathBuf,
    at: f64,
    seconds: f64,
    events: usize,
}

fn asked() -> Option<&'static Asked> {
    static ASKED: OnceLock<Option<Asked>> = OnceLock::new();
    ASKED
        .get_or_init(|| {
            let file = std::env::var_os("VICTORY_TRACE").filter(|v| !v.is_empty())?;
            let number = |name: &str| std::env::var(name).ok().and_then(|v| v.trim().parse::<f64>().ok());
            Some(Asked {
                file: file.into(),
                at: number("VICTORY_TRACE_AT").unwrap_or(30.0).max(0.0),
                seconds: number("VICTORY_TRACE_SECONDS").unwrap_or(3.0).clamp(0.1, 60.0),
                events: number("VICTORY_TRACE_EVENTS").map_or(1 << 20, |n| n as usize).clamp(BLOCK * 16, 1 << 24),
            })
        })
        .as_ref()
}

/// Seconds since the process was created.
fn process_age() -> f64 {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::SystemInformation::GetSystemTimeAsFileTime;
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes};
    let zero = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
    let (mut created, mut exited, mut kernel, mut user, mut now) = (zero, zero, zero, zero, zero);
    let value = |f: FILETIME| (u64::from(f.dwHighDateTime) << 32) | u64::from(f.dwLowDateTime);
    // SAFETY: valid out pointers; the pseudo handle of this process.
    unsafe {
        if GetProcessTimes(GetCurrentProcess(), &mut created, &mut exited, &mut kernel, &mut user) == 0 {
            return 0.0;
        }
        GetSystemTimeAsFileTime(&mut now);
    }
    value(now).saturating_sub(value(created)) as f64 / 1e7
}

/// Starts the thread that opens and closes the window, once, if a trace was
/// asked for (at the title's first present: the host is there).
pub(crate) fn arm() {
    static ARMED: std::sync::Once = std::sync::Once::new();
    ARMED.call_once(|| {
        let Some(asked) = asked() else {
            return;
        };
        if std::thread::Builder::new().name("victory-trace".into()).spawn(move || window(asked)).is_err() {
            tracing::warn!("no thread for the trace (VICTORY_TRACE)");
        }
    });
}

/// Calibration of the card's clock: its ticks and the PC's at one moment,
/// and the card's ticks per second.
pub(crate) type Calibration = (u64, u64, u64);

fn window(asked: &'static Asked) {
    // The buffer and the card's lists a little before.
    let ready_at = (asked.at - 1.0).max(0.0);
    let age = process_age();
    if ready_at > age {
        std::thread::sleep(std::time::Duration::from_secs_f64(ready_at - age));
    }
    make_room(asked.events);
    crate::host::trace_card_ready();
    let age = process_age();
    if asked.at > age {
        std::thread::sleep(std::time::Duration::from_secs_f64(asked.at - age));
    }
    let before = crate::host::trace_calibration();
    let began = ticks();
    tracing::info!(file = %asked.file.display(), seconds = asked.seconds, "the trace begins (VICTORY_TRACE)");
    ACTIVE.fetch_or(TRACING, Ordering::SeqCst);
    std::thread::sleep(std::time::Duration::from_secs_f64(asked.seconds));
    ACTIVE.fetch_and(!TRACING, Ordering::SeqCst);
    let ended = ticks();
    // Those writing finish, and the card runs what was sent.
    std::thread::sleep(std::time::Duration::from_millis(400));
    crate::host::trace_card_flush();
    let after = crate::host::trace_calibration();
    let events = gather();
    let lost = LOST.load(Ordering::Relaxed);
    let written = write(&asked.file, &events, began, ended, before, after, lost);
    match written {
        Ok(()) => tracing::info!(file = %asked.file.display(), events = events.len(), lost, "the trace is written"),
        Err(e) => tracing::warn!(error = %e, file = %asked.file.display(), "the trace could not be written"),
    }
}

/// Makes the buffer (kept for good: a thread may be about to write).
fn make_room(events: usize) {
    if !EVENTS.load(Ordering::Acquire).is_null() {
        return;
    }
    fn zeroed<T>(n: usize) -> *mut T {
        let layout = std::alloc::Layout::array::<T>(n).expect("a small number");
        // SAFETY: not of no size.
        unsafe { std::alloc::alloc_zeroed(layout) }.cast()
    }
    let blocks = events.div_ceil(BLOCK);
    let ev: *mut Ev = zeroed(blocks * BLOCK);
    let used: *mut AtomicU32 = zeroed(blocks);
    let owner: *mut AtomicU32 = zeroed(blocks);
    if ev.is_null() || used.is_null() || owner.is_null() {
        tracing::warn!(events, "no room for the trace");
        return;
    }
    USED.store(used, Ordering::Release);
    OWNER.store(owner, Ordering::Release);
    BLOCKS.store(blocks, Ordering::Release);
    EVENTS.store(ev, Ordering::Release);
}

/// The events written, with their threads.
fn gather() -> Vec<(u32, Ev)> {
    let events = EVENTS.load(Ordering::Acquire);
    if events.is_null() {
        return Vec::new();
    }
    let taken = NEXT_BLOCK.load(Ordering::SeqCst).min(BLOCKS.load(Ordering::Relaxed));
    let mut out = Vec::new();
    for block in 0..taken {
        // SAFETY: inside the arrays; a block's first `used` places are written.
        unsafe {
            let used = (*USED.load(Ordering::Acquire).add(block)).load(Ordering::Acquire) as usize;
            let owner = (*OWNER.load(Ordering::Acquire).add(block)).load(Ordering::Relaxed);
            for i in 0..used.min(BLOCK) {
                let ev = events.add(block * BLOCK + i).read();
                out.push((if ev.cat == Cat::Card { CARD_THREAD } else { owner }, ev));
            }
        }
    }
    out.sort_by_key(|(_, e)| e.t0);
    out
}

/// A thread's name, from the system (`SetThreadDescription`, which Rust's
/// named threads have too).
fn thread_name(id: u32) -> String {
    use windows_sys::Win32::Foundation::{CloseHandle, LocalFree};
    use windows_sys::Win32::System::Threading::{GetThreadDescription, OpenThread, THREAD_QUERY_LIMITED_INFORMATION};
    if id == CARD_THREAD {
        return "card".into();
    }
    // SAFETY: a thread of this process (or none: a null handle); the text
    // the system gives is freed with LocalFree.
    unsafe {
        let handle = OpenThread(THREAD_QUERY_LIMITED_INFORMATION, 0, id);
        if handle.is_null() {
            return format!("thread {id} (ended)");
        }
        let mut text: windows_sys::core::PWSTR = std::ptr::null_mut();
        let mut name = String::new();
        if GetThreadDescription(handle, &mut text) >= 0 && !text.is_null() {
            let mut n = 0;
            while *text.add(n) != 0 {
                n += 1;
            }
            name = String::from_utf16_lossy(std::slice::from_raw_parts(text, n));
            LocalFree(text.cast());
        }
        CloseHandle(handle);
        if name.is_empty() { format!("thread {id}") } else { name }
    }
}

fn escaped(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 32 => out.push(' '),
            c => out.push(c),
        }
    }
    out
}

/// How the card's ticks are placed on the PC's clock: `pc = card * rate +
/// offset`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Placing {
    rate: f64,
    offset: f64,
    /// "calibration", or "sends" (see [`card_placing`]).
    pub(crate) how: &'static str,
    /// The calibration's offset less the one used, in ms (0: it was used).
    calibration_off_ms: f64,
}

impl Placing {
    pub(crate) fn place(&self, card: u64) -> u64 {
        (card as f64 * self.rate + self.offset).max(0.0) as u64
    }
}

/// How to place the card's ticks. The rate comes from the calibrations at
/// the window's two ends (or the two frequencies). The offset is the
/// calibration's if it agrees with what was seen: no submission began on
/// the card before the call that sent it (`sends`: fence, PC ticks when the
/// sending began), and none ended after a thread of ours woke at its fence
/// (`woke`: fence value waited for, PC ticks when the wait ended). Some
/// drivers' calibration is off by a constant from the timestamps the queue
/// writes (82.8 s on the Ally's, 2026-11-28); then the offset is the latest
/// that keeps every submission's start after its sending, which is exact to
/// the delay of the card at the least delayed one (some tens of µs when the
/// card was idle when one was sent).
pub(crate) fn card_placing(
    cards: &[(u64, u64, u64)],
    sends: &[(u64, u64)],
    woke: &[(u64, u64)],
    before: Option<Calibration>,
    after: Option<Calibration>,
) -> Option<Placing> {
    let (card0, pc0, card_frequency) = before.or(after)?;
    if card_frequency == 0 {
        return None;
    }
    let rate = match (before, after) {
        (Some((c0, p0, _)), Some((c1, p1, _))) if c1 > c0 + card_frequency / 10 && p1 > p0 => (p1 - p0) as f64 / (c1 - c0) as f64,
        _ => frequency() as f64 / card_frequency as f64,
    };
    let calibration = pc0 as f64 - card0 as f64 * rate;
    let sent: std::collections::HashMap<u64, u64> = sends.iter().copied().collect();
    // The least offset allowed by the sends, the most by the wake-ups.
    let lowest = cards
        .iter()
        .filter_map(|&(from, _, fence)| sent.get(&fence).map(|&s| s as f64 - from as f64 * rate))
        .fold(f64::NEG_INFINITY, f64::max);
    let mut woke: Vec<(u64, u64)> = woke.to_vec();
    woke.sort_unstable();
    // From the highest value down: the earliest wake-up at it or above.
    let mut earliest = vec![u64::MAX; woke.len()];
    let mut so_far = u64::MAX;
    for i in (0..woke.len()).rev() {
        so_far = so_far.min(woke[i].1);
        earliest[i] = so_far;
    }
    let highest = cards
        .iter()
        .filter_map(|&(_, to, fence)| {
            let at = woke.partition_point(|w| w.0 < fence);
            (at < woke.len()).then(|| earliest[at] as f64 - to as f64 * rate)
        })
        .fold(f64::INFINITY, f64::min);
    // (A tenth of a millisecond either way: the calls' own times.) And the
    // least delay from a sending to the card's start no more than 2 ms: in
    // seconds of submissions the card is idle at some of them.
    let ms = frequency() as f64 / 1000.0;
    let agrees = calibration >= lowest - ms / 10.0 && calibration <= highest + ms / 10.0 && calibration - lowest <= 2.0 * ms;
    let (offset, how) = if agrees || lowest == f64::NEG_INFINITY { (calibration, "calibration") } else { (lowest, "sends") };
    Some(Placing {
        rate,
        offset,
        how,
        calibration_off_ms: (calibration - offset) * 1000.0 / frequency() as f64,
    })
}

fn args(out: &mut String, e: &Ev) {
    use std::fmt::Write;
    let values = [e.a, e.b, e.c];
    let mut first = true;
    for (key, value) in e.keys.iter().zip(values) {
        out.push_str(if first { "" } else { "," });
        first = false;
        match key.strip_prefix('&') {
            Some(key) => {
                let _ = write!(out, "\"{key}\":\"{value:#x}\"");
            }
            None => {
                let _ = write!(out, "\"{key}\":{value}");
            }
        }
    }
}

fn write(
    file: &std::path::Path,
    events: &[(u32, Ev)],
    began: u64,
    ended: u64,
    before: Option<Calibration>,
    after: Option<Calibration>,
    lost: u64,
) -> std::io::Result<()> {
    use std::io::Write as _;
    let f = frequency() as f64;
    let us = |t: u64| (t as f64 - began as f64) * 1e6 / f;
    let cards: Vec<(u64, u64, u64)> = events.iter().filter(|(_, e)| e.cat == Cat::Card).map(|(_, e)| (e.t0, e.t1, e.a)).collect();
    let sends: Vec<(u64, u64)> =
        events.iter().filter(|(_, e)| e.name.starts_with("host ExecuteCommandLists")).map(|(_, e)| (e.a, e.t0)).collect();
    let woke: Vec<(u64, u64)> = events
        .iter()
        .filter(|(_, e)| e.cat == Cat::Wait && e.name.ends_with("waits for the card"))
        .map(|(_, e)| (e.a, e.t1))
        .collect();
    let placing = card_placing(&cards, &sends, &woke, before, after);
    let place = placing.map(|p| move |t: u64| p.place(t));
    let mut out = std::io::BufWriter::new(std::fs::File::create(file)?);
    writeln!(out, "{{\"traceEvents\":[")?;
    writeln!(out, "{{\"ph\":\"M\",\"pid\":1,\"tid\":0,\"name\":\"process_name\",\"args\":{{\"name\":\"VIctory\"}}}},")?;
    let mut threads: Vec<u32> = events.iter().map(|e| e.0).collect();
    threads.sort_unstable();
    threads.dedup();
    if !threads.contains(&CARD_THREAD) {
        threads.push(CARD_THREAD);
    }
    for &id in &threads {
        writeln!(
            out,
            "{{\"ph\":\"M\",\"pid\":1,\"tid\":{id},\"name\":\"thread_name\",\"args\":{{\"name\":\"{}\"}}}},",
            escaped(&thread_name(id))
        )?;
    }
    let mut line = String::with_capacity(256);
    for (tid, e) in events {
        line.clear();
        let (t0, t1) = match e.cat {
            Cat::Card => match &place {
                Some(place) => (place(e.t0), place(e.t1)),
                None => continue,
            },
            _ => (e.t0, e.t1),
        };
        let cat = match e.cat {
            Cat::Work => "work",
            Cat::Wait => "wait",
            Cat::Mark => "mark",
            Cat::Card => "card",
        };
        use std::fmt::Write as _;
        if e.cat == Cat::Mark {
            let _ = write!(
                line,
                "{{\"ph\":\"i\",\"s\":\"t\",\"pid\":1,\"tid\":{tid},\"ts\":{:.3},\"cat\":\"{cat}\",\"name\":\"{}\",\"args\":{{",
                us(t0),
                escaped(e.name)
            );
        } else {
            let _ = write!(
                line,
                "{{\"ph\":\"X\",\"pid\":1,\"tid\":{tid},\"ts\":{:.3},\"dur\":{:.3},\"cat\":\"{cat}\",\"name\":\"{}\",\"args\":{{",
                us(t0),
                (us(t1) - us(t0)).max(0.0),
                escaped(e.name)
            );
        }
        args(&mut line, e);
        line.push_str("}},");
        writeln!(out, "{line}")?;
    }
    // The window itself, last (no comma after it).
    writeln!(
        out,
        "{{\"ph\":\"X\",\"pid\":1,\"tid\":0,\"ts\":0,\"dur\":{:.3},\"cat\":\"mark\",\"name\":\"the trace's window\",\"args\":{{\"lost\":{lost},\"card spans\":{},\"card clock\":\"{}\",\"calibration off ms\":{:.3}}}}}",
        us(ended),
        cards.len(),
        placing.map_or("none", |p| p.how),
        placing.map_or(0.0, |p| p.calibration_off_ms)
    )?;
    writeln!(out, "],\"displayTimeUnit\":\"ms\"}}")?;
    out.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cards_clock_is_placed_on_the_pcs() {
        let f = frequency();
        // Card at 1000 ticks a second: one is f / 1000 of the PC's.
        let per = f / 1000;
        let (before, after) = (Some((1000, 50_000, 1000)), Some((2000, 50_000 + 1000 * per, 1000)));
        // A submission sent at the PC's 50_000 + 499 * per that ran from the
        // card's 1500 to 1600, woken at 1700: the calibration agrees.
        let cards = [(1500, 1600, 7)];
        let p = card_placing(&cards, &[(7, 50_000 + 499 * per)], &[(7, 50_000 + 700 * per)], before, after).unwrap();
        assert_eq!((p.how, p.place(1500)), ("calibration", 50_000 + 500 * per));
        // The same with the calibration off by 80 s (the card's ticks 80_000
        // ahead): the sends place it.
        let cards = [(81_500, 81_600, 7), (81_800, 81_900, 8)];
        let sends = [(7, 50_000 + 400 * per), (8, 50_000 + 790 * per)];
        let p = card_placing(&cards, &sends, &[], before, after).unwrap();
        assert_eq!(p.how, "sends");
        // (The second began 10 card ticks after it was sent: the tighter.)
        assert_eq!(p.place(81_800), 50_000 + 790 * per);
        assert!((p.calibration_off_ms - 80_000.0 - 10.0).abs() < 1.0, "{p:?}");
        assert!(card_placing(&cards, &sends, &[], None, None).is_none());
    }

    #[test]
    fn args_are_named_and_addresses_written_in_hex() {
        let e = Ev { t0: 0, t1: 0, a: 255, b: 7, c: 9, name: "x", keys: &["&fence", "value"], cat: Cat::Mark };
        let mut s = String::new();
        args(&mut s, &e);
        assert_eq!(s, "\"fence\":\"0xff\",\"value\":7");
    }

    #[test]
    fn a_trace_is_written_one_event_a_line() {
        let per = frequency() / 1000;
        let ev = |t0: u64, t1: u64, name: &'static str, cat: Cat, a: u64| Ev { t0, t1, a, b: 3, c: 0, name, keys: &["fence", "value"], cat };
        let events = [
            (100, ev(per, 5 * per, "lane: Run", Cat::Work, 7)),
            (100, ev(6 * per, 6 * per, "fence \"set\"", Cat::Mark, 7)),
            (CARD_THREAD, ev(91_000, 91_300, "card: a submission", Cat::Card, 7)),
            (100, ev(2 * per, 3 * per, "host ExecuteCommandLists", Cat::Work, 7)),
        ];
        let dir = tempfile::tempdir().unwrap();
        let file = std::env::var_os("VICTORY_TRACE_TEST_OUT").map_or_else(|| dir.path().join("t.json"), Into::into);
        write(&file, &events, 0, 10 * per, Some((0, 0, 100_000)), None, 0).unwrap();
        let text = std::fs::read_to_string(&file).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines[0], "{\"traceEvents\":[");
        assert!(lines.iter().any(|l| l.contains("\"name\":\"fence \\\"set\\\"\"") && l.contains("\"ph\":\"i\"")));
        // The card's span placed by its sending (2 ms), 3 ms long.
        let card = lines.iter().find(|l| l.contains("card: a submission")).unwrap();
        assert!(card.contains("\"tid\":1,\"ts\":2000.000,\"dur\":3000.000,\"cat\":\"card\""), "{card}");
        assert!(lines[lines.len() - 2].contains("\"card clock\":\"sends\""));
        assert_eq!(lines[lines.len() - 1], "],\"displayTimeUnit\":\"ms\"}");
    }

    #[test]
    fn a_thread_writes_into_its_block_and_the_rest_is_counted_lost() {
        // (The buffer is made once per process: tests share it.)
        make_room(BLOCK * 16);
        let before = NEXT_BLOCK.load(Ordering::SeqCst);
        ACTIVE.fetch_or(TRACING, Ordering::SeqCst);
        instant("a test moment", &["n"], 42, 0, 0);
        {
            let _s = span("a test span", &["n"], 1, 0, 0);
        }
        ACTIVE.fetch_and(!TRACING, Ordering::SeqCst);
        instant("not recorded", &[], 0, 0, 0);
        let all = gather();
        let mine: Vec<_> = all.iter().filter(|(t, e)| *t == tid() && e.name.starts_with("a test")).collect();
        assert_eq!(mine.len(), 2);
        assert!(NEXT_BLOCK.load(Ordering::SeqCst) <= before + 1);
        assert!(!all.iter().any(|(_, e)| e.name == "not recorded"));
    }
}
