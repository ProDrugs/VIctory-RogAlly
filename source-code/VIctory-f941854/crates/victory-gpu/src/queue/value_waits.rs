//! Diagnostics (`VICTORY_VALUE_WAITS=1`, with the `diagnostics` feature):
//! the memory values the thread that sends submissions ([`super::behind`])
//! stands idle at, and who wrote them when they were met.
//!
//! The frame-rate line of the line splits its idle time at waits by what
//! it knows of the writer; "written by nothing known" is everything else.
//! This says which values those are (address, comparison, reference, the
//! value at the start and when met), how long the thread stood idle at each,
//! how the wait was met (memory, a flight's bottom-of-pipe write in the air,
//! the submission it went with), and, met in memory, the last write of ours
//! there (a bottom-of-pipe write applied when its flight landed, a fence set
//! by us, the title's own `Signal` call) with its thread; no write of ours
//! since the wait began means the title's CPU (or a shader). It also tells
//! whether a submission whose lists were still being translated
//! (`VICTORY_THIN`) was in the line meanwhile, when the submission that
//! writes the value came in or was translated, and what the title's
//! submitting threads were doing (outside our calls, in a submit, waiting
//! for room in the line, at a present).
//!
//! Cost without the switch: one load of a flag per hook.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use crate::list::ValueWait;

pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VALUE_WAITS").is_some_and(|v| v == "1"))
}

fn held<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn thread_id() -> u32 {
    // SAFETY: no arguments.
    unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() }
}

/// This thread's name, once per thread ("unnamed": none; the title's
/// threads have none).
fn thread_name() -> &'static str {
    thread_local! {
        static NAME: &'static str = match std::thread::current().name() {
            Some(name) => Box::leak(name.to_owned().into_boxed_str()),
            None => "unnamed",
        };
    }
    NAME.with(|n| *n)
}

/// A write of ours to title memory that a queue may wait for.
struct Write {
    at: usize,
    bytes: usize,
    when: Instant,
    what: &'static str,
    thread: u32,
    name: &'static str,
}

/// The last writes, newest at the back.
static WRITES: Mutex<VecDeque<Write>> = Mutex::new(VecDeque::new());

/// We wrote `bytes` at `at` (`what` says how).
pub(crate) fn wrote(at: usize, bytes: usize, what: &'static str) {
    if !on() {
        return;
    }
    let write = Write { at, bytes, when: Instant::now(), what, thread: thread_id(), name: thread_name() };
    let mut writes = held(&WRITES);
    if writes.len() >= 512 {
        writes.pop_front();
    }
    writes.push_back(write);
}

/// What the title's submitting threads are in, of ours: counts.
static IN_SUBMIT: AtomicU32 = AtomicU32::new(0);
static IN_ROOM: AtomicU32 = AtomicU32::new(0);
static IN_PRESENT: AtomicU32 = AtomicU32::new(0);

/// A title thread is in one of our calls while it is held.
pub(super) struct Inside(&'static AtomicU32);

impl Drop for Inside {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Relaxed);
    }
}

fn inside(count: &'static AtomicU32) -> Option<Inside> {
    if !on() {
        return None;
    }
    count.fetch_add(1, Relaxed);
    Some(Inside(count))
}

pub(super) fn in_submit() -> Option<Inside> {
    inside(&IN_SUBMIT)
}
pub(super) fn in_room() -> Option<Inside> {
    inside(&IN_ROOM)
}
pub(super) fn in_present() -> Option<Inside> {
    inside(&IN_PRESENT)
}

const TITLE_OUTSIDE: usize = 0;
const TITLE_SUBMIT: usize = 1;
const TITLE_ROOM: usize = 2;
const TITLE_PRESENT: usize = 3;

fn title_now() -> usize {
    if IN_ROOM.load(Relaxed) > 0 {
        TITLE_ROOM
    } else if IN_PRESENT.load(Relaxed) > 0 {
        TITLE_PRESENT
    } else if IN_SUBMIT.load(Relaxed) > 0 {
        TITLE_SUBMIT
    } else {
        TITLE_OUTSIDE
    }
}

/// The memory value the line's thread stands idle at, the oldest wait not met.
struct Stand {
    wait: ValueWait,
    since: Instant,
    first: Option<u64>,
    /// Microseconds the thread stood idle at it, of them with a submission
    /// being translated in the line, and by what the title's threads did.
    idle_us: u64,
    folded_us: u64,
    title_us: [u64; 4],
    /// Milliseconds after the start that a submission writing it (a
    /// bottom-of-pipe write) was put in the line, or translated.
    writer_put: Option<f64>,
    writer_translated: Option<f64>,
}

static STAND: Mutex<Option<Stand>> = Mutex::new(None);
static FOLDED: AtomicBool = AtomicBool::new(false);
/// The oldest wait the line stands at is a memory value (not a fence wait).
static AT_VALUE: AtomicBool = AtomicBool::new(false);

/// The line stands at something else than a memory value.
pub(super) fn standing_other() {
    if on() {
        AT_VALUE.store(false, Relaxed);
    }
}

fn same(a: &ValueWait, b: &ValueWait) -> bool {
    a.parts() == b.parts()
}

fn read(wait: &ValueWait) -> Option<u64> {
    let (address, bytes) = wait.place();
    if address == 0 {
        return None;
    }
    let mut raw = [0u8; 8];
    crate::host::read_into(address as *const u8, &mut raw[..bytes]).then(|| u64::from_le_bytes(raw))
}

/// The line found nothing free to run and its oldest wait is `wait`;
/// `folded`: a submission whose lists are being translated is in the line.
pub(super) fn standing(wait: &ValueWait, folded: bool) {
    if !on() {
        return;
    }
    FOLDED.store(folded, Relaxed);
    AT_VALUE.store(true, Relaxed);
    let mut stand = held(&STAND);
    if stand.as_ref().is_some_and(|s| same(&s.wait, wait)) {
        return;
    }
    if let Some(old) = stand.take() {
        finish(old, "it was no longer the oldest wait", None);
    }
    *stand = Some(Stand {
        wait: *wait,
        since: Instant::now(),
        first: read(wait),
        idle_us: 0,
        folded_us: 0,
        title_us: [0; 4],
        writer_put: None,
        writer_translated: None,
    });
}

/// The line's thread stood idle `us` at a wait.
pub(super) fn idle(us: u64) {
    if !on() {
        return;
    }
    if !AT_VALUE.load(Relaxed) {
        return;
    }
    let title = title_now();
    if let Some(stand) = held(&STAND).as_mut() {
        stand.idle_us += us;
        if FOLDED.load(Relaxed) {
            stand.folded_us += us;
        }
        stand.title_us[title] += us;
    }
}

/// The wait stood at now, to look for its writer among what comes in.
pub(super) fn stood_at() -> Option<ValueWait> {
    if !on() {
        return None;
    }
    held(&STAND).as_ref().map(|s| s.wait)
}

/// A submission that writes the value stood at came into the line
/// (`translated`: its lists' translation ended, `VICTORY_THIN`).
pub(super) fn writer_came(translated: bool) {
    if let Some(stand) = held(&STAND).as_mut() {
        let ms = stand.since.elapsed().as_secs_f64() * 1000.0;
        let place = if translated { &mut stand.writer_translated } else { &mut stand.writer_put };
        place.get_or_insert(ms);
    }
}

/// How a value wait was met.
pub(super) const MEMORY: &str = "in memory";

/// A value wait went (or was taken along with a submission): `how`.
pub(super) fn went(wait: &ValueWait, how: impl FnOnce() -> &'static str) {
    if !on() {
        return;
    }
    let mut stand = held(&STAND);
    if !stand.as_ref().is_some_and(|s| same(&s.wait, wait)) {
        return;
    }
    let Some(done) = stand.take() else {
        return;
    };
    drop(stand);
    let how = how();
    let now = read(wait);
    finish(done, how, now);
}

/// For each wait: what was seen of it since the last line.
#[derive(Default)]
struct Seen {
    reference: u64,
    wide: bool,
    stands: u64,
    idle_us: u64,
    wall_us: u64,
    most_us: u64,
    folded_us: u64,
    title_us: [u64; 4],
    first: Option<u64>,
    last: Option<u64>,
    /// How it was met (for "in memory", by whom), and the idle time of those.
    by: Vec<(String, u64, u64)>,
    /// Writer came in / translated: times, and the sum of their
    /// milliseconds after the start.
    put: (u64, f64),
    translated: (u64, f64),
}

static SEEN: Mutex<Option<HashMap<(usize, u32), Seen>>> = Mutex::new(None);

fn finish(stand: Stand, how: &'static str, now: Option<u64>) {
    let (address, _) = stand.wait.place();
    let (_, comparison, reference, wide) = stand.wait.parts();
    let wall = stand.since.elapsed();
    let by = if how == MEMORY {
        // The last write of ours there since it began standing.
        let (from, to) = stand.wait.place();
        let to = from + to;
        let writes = held(&WRITES);
        match writes.iter().rev().find(|w| w.at < to && from < w.at + w.bytes && w.when >= stand.since) {
            Some(w) => format!(
                "in memory, written by {} (thread {} {}) {:.1} ms before the thread saw it",
                w.what,
                w.thread,
                w.name,
                w.when.elapsed().as_secs_f64() * 1000.0
            ),
            None => "in memory, no write of ours since it began (the title's CPU, or a shader)".to_owned(),
        }
    } else {
        how.to_owned()
    };
    let mut seen = held(&SEEN);
    let entry = seen.get_or_insert_with(HashMap::new).entry((address, comparison)).or_default();
    entry.reference = reference;
    entry.wide = wide;
    entry.stands += 1;
    entry.idle_us += stand.idle_us;
    entry.wall_us += wall.as_micros() as u64;
    entry.most_us = entry.most_us.max(stand.idle_us);
    entry.folded_us += stand.folded_us;
    for (sum, t) in entry.title_us.iter_mut().zip(stand.title_us) {
        *sum += t;
    }
    entry.first = stand.first;
    entry.last = now;
    match entry.by.iter_mut().find(|b| b.0 == by) {
        Some(b) => {
            b.1 += 1;
            b.2 += stand.idle_us;
        }
        None => entry.by.push((by, 1, stand.idle_us)),
    }
    if let Some(ms) = stand.writer_put {
        entry.put.0 += 1;
        entry.put.1 += ms;
    }
    if let Some(ms) = stand.writer_translated {
        entry.translated.0 += 1;
        entry.translated.1 += ms;
    }
}

/// For the frame-rate line: the values stood at longest since the last.
pub(super) fn line(frames: f64) {
    if !on() {
        return;
    }
    let Some(seen) = held(&SEEN).take() else {
        tracing::info!("memory values the thread that sends submissions stood idle at (VICTORY_VALUE_WAITS=1): none ended");
        return;
    };
    let mut seen: Vec<_> = seen.into_iter().collect();
    seen.sort_by(|a, b| b.1.idle_us.cmp(&a.1.idle_us));
    let per = |us: u64| us as f64 / 1000.0 / frames;
    let hex = |v: Option<u64>| v.map_or_else(|| "unreadable".to_owned(), |v| format!("{v:#x}"));
    for ((address, comparison), s) in seen.iter().take(4) {
        let mut by: Vec<_> = s.by.iter().collect();
        by.sort_by(|a, b| b.2.cmp(&a.2));
        let by: Vec<String> = by.iter().map(|(how, n, us)| format!("{n} x {how} ({:.1} ms)", per(*us))).collect();
        let avg = |(n, ms): (u64, f64)| if n == 0 { "never".to_owned() } else { format!("{n} times, {:.1} ms after the start", ms / n as f64) };
        tracing::info!(
            "a memory value the thread that sends submissions stood idle at (VICTORY_VALUE_WAITS=1), per frame: {:.1} ms at \
             {address:#x} comparison {comparison} reference {:#x} ({} bits), {:.2} stands, the longest {:.1} ms, {:.1} ms from \
             first standing to going; value {} at the last start, {} when it went; met: {}; a submission being translated in \
             the line for {:.1} ms of it; a submission writing it came into the line {}, was translated {}; the title's \
             submitting threads meanwhile: {:.1} ms outside our calls, {:.1} ms in a submit, {:.1} ms waiting for room in the \
             line, {:.1} ms at a present",
            per(s.idle_us),
            s.reference,
            if s.wide { 64 } else { 32 },
            s.stands as f64 / frames,
            s.most_us as f64 / 1000.0,
            per(s.wall_us),
            hex(s.first),
            hex(s.last),
            by.join(", "),
            per(s.folded_us),
            avg(s.put),
            avg(s.translated),
            per(s.title_us[TITLE_OUTSIDE]),
            per(s.title_us[TITLE_SUBMIT]),
            per(s.title_us[TITLE_ROOM]),
            per(s.title_us[TITLE_PRESENT]),
        );
    }
}
