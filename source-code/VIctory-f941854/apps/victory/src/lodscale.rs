//! `VICTORY_LOD_SCALE`, `VICTORY_LOD_SCALES`, `VICTORY_LOD_FILE`: the title's
//! own distance scales, held at other values than the ones it picks for the
//! console (off unless one of the three is set).
//!
//! What the title has (build b99f876b, read in its code on disk):
//!
//! - One object keeps its level-of-detail scales ([`OBJECT`]). It starts
//!   with 32 of them, one per kind of thing (which kind is which is not
//!   known yet), that a function of the title's writes once at start, with
//!   lower numbers on a Series S than on a Series X ([`SERIES_S`],
//!   [`SERIES_X`]; title+0x5EFEEE0, called with "is a Series S" by
//!   title+0x1DF5040 right after the title reads its `lod.fadedist.*` visual
//!   settings).
//! - Every frame the title works this frame's scales out again from those 32
//!   and from one global scale (title+0x3E571F0; the working copies follow
//!   the 32, one for the main thread and one for the render thread, and the
//!   title's distance tests read those). The global scale comes from the
//!   title's settings block when settings are applied (its float at +0xD4,
//!   title+0x224360A) and is multiplied by what the time of day and the
//!   place ask for.
//!
//! So nothing of the title's code is changed here. A thread of ours looks at
//! the 32 scales and the global one ten times a second and writes the wanted
//! values where the title's own are; the title takes them at its next frame.
//! What the title writes itself (at start, or when it applies settings) is
//! taken as its own again and edited again. Before the first write the
//! places in the code named above are compared with this build's bytes;
//! another build is left alone.
//!
//! The edits, in `VICTORY_LOD_SCALES` (separated by commas) or one a line in
//! the file `VICTORY_LOD_FILE` names (`#` starts a comment; read again when
//! it changes, so distances can be tried while the title runs):
//!
//! ```text
//! global=0.7     the global scale set to 0.7 (the title's is 1)
//! global*0.7     ... or multiplied
//! all*0.8        each of the 32 multiplied
//! console*0.5    the 12 the title itself lowers on a Series S, multiplied
//! 18=0.2         one kind set (0 to 31)
//! fov*0.8        the main camera's field of view multiplied (see below)
//! far*0.5        its far clip multiplied
//! d0*0.5         one of the settings' thirteen detail distances (see below)
//! w110=3         one word of the settings block set to a whole number (see below)
//! fc8=0.5        one word of the settings block set to a float
//! ```
//!
//! `VICTORY_LOD_SCALE=0.7` is `global=0.7`. Results are kept between 0.05
//! and 4. A smaller scale draws less far (less work for us, more pop-in);
//! in some modes the title itself does not let the global scale under 1.
//!
//! `fov*` and `far*` (`VICTORY_FOV_SCALE=0.8`, `VICTORY_FAR_SCALE=0.5`) are
//! another matter: they do change one call of the title's, in
//! `crate::viewscale`, and only with a file named or one of them asked for
//! at start.
//!
//! `d0` to `d12` are thirteen floats of the title's settings block that sit
//! beside the global scale ([`DETAIL_AT`]: +0xD8 to +0x108). The title
//! stores them together when it applies settings ([`DETAILS`]), and its
//! level-of-detail code multiplies distances by them (title+0x4FD0680: the
//! first with every distance, the next three as three steps of one
//! distance, the rest by kind and by level). Held the same way, between
//! 0.01 and 64; the log says what the title wrote. By the title's own
//! names for them (read from its data 11-30, notes/settings-names-1130.md)
//! they are its texture level-of-detail scales, so they move which level of
//! a texture is asked for at a distance, not what is drawn: d0
//! `texLodScale_Global`, d1 to d3 `_Mat_High`, `_Mat_Med`, `_Mat_Low`, d4
//! `_Buildings`, d5 `_Objects`, d6 `_HD`, d7 `_LOD`, d8 to d10 `_SLOD1` to
//! `_SLOD3`, d11 `_OrphanHD`, d12 `_SLOD4`.
//!
//! The log also lists the title's whole settings block ([`BLOCK`]) once it
//! is there, and what the title changes in it later.
//!
//! `w<offset>=<whole number>` and `f<offset>=<float>` hold one word of that
//! block at a value of ours (the offset in hex, as the log lists the block:
//! `+c8:0.8` is edited with `fc8=0.5`; a value may be 0 or negative). It is
//! for finding out what a word does, one at a time. The words have the
//! title's own names (notes/settings-names-1130.md lists them with their
//! offsets and this console's values: `population.pedDensity` is +0x280,
//! `advancedGraphics.grassLod` +0xC8), but which of them the title takes
//! while it runs is not known; nothing keeps a value in a range the title
//! can take, and a wrong one may crash it. What is kept from it: the block's own
//! class and count, its closing word, the text in it, and any word that
//! holds an address of the title's (the classes of its parts). The word is
//! written again when the title writes its own over it, and gets the
//! title's own back when the edit goes from the file.
//!
//! A word that the title copies somewhere else when it applies its settings
//! changes nothing by this until the title applies them again: that is so
//! for the global scale (+0xD4) and the thirteen (+0xD8 to +0x108), which
//! `global` and `d0` to `d12` hold where the title reads them, and for the
//! other offsets title+0x22434A0 reads (notes/lod-1129.md has the list).
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::time::{Duration, SystemTime};

/// A place in the title's code and the bytes this build has there.
struct Site {
    rva: usize,
    bytes: &'static [u8],
}

/// The function that writes the 32 scales the title starts from.
const WRITER: Site = Site {
    rva: 0x5EF_EEE0,
    bytes: &[
        0xC5, 0xFA, 0x10, 0x0D, 0xA4, 0x80, 0x0C, 0x00, 0xC4, 0xE2, 0x7D, 0x18, 0x05, 0xE7, 0x7F,
        0x0C, 0x00, 0xB8, 0x00, 0x00, 0x80, 0x3F, 0x89, 0x05,
    ],
};
/// Its last store (eight scales from the sixth on) and its end: the
/// displacement names the table.
const WRITER_END: Site = Site {
    rva: 0x5EF_EFDD,
    bytes: &[
        0xC5, 0xFC, 0x11, 0x05, 0xAF, 0xF0, 0x25, 0x04, 0xC5, 0xF8, 0x77, 0xC3,
    ],
};
/// Where the title applies its settings: the settings block's float at +0xD4
/// stored as the global scale (the displacement names it).
const APPLY: Site = Site {
    rva: 0x224_360A,
    bytes: &[
        0xC5, 0xFA, 0x10, 0x86, 0xD4, 0x00, 0x00, 0x00, 0xC5, 0xFA, 0x11, 0x05, 0xE6, 0xAB, 0xF1,
        0x07,
    ],
};

/// Where the title applies its settings: eight of the block's floats from
/// +0xD8 on blended together and stored (the displacement names
/// [`DETAILS`]); the other five follow.
const DETAILS_STORE: Site = Site {
    rva: 0x224_368C,
    bytes: &[
        0xC4, 0xE3, 0x7D, 0x0C, 0x86, 0xD8, 0x00, 0x00, 0x00, 0x1F, 0xC5, 0xFC, 0x29, 0x05, 0x82,
        0x07, 0x21, 0x05,
    ],
};
/// Where the title keeps its settings manager: a holder of two words, the
/// second the manager, stored in a global (the displacement names
/// [`HOLDER`]).
const HOLDER_STORE: Site = Site {
    rva: 0x224_0F8D,
    bytes: &[
        0x48, 0x89, 0x78, 0x08, 0x48, 0x89, 0x08, 0x48, 0x89, 0x05, 0x45, 0x2D, 0x89, 0x08,
    ],
};
/// The manager's constructor making the settings block that is applied, at
/// the manager's +0xC98, and the block's constructor giving it its class
/// ([`BLOCK_CLASS`]).
const BLOCK_MADE: Site = Site {
    rva: 0x581_294D,
    bytes: &[
        0x48, 0x8D, 0x8E, 0x98, 0x0C, 0x00, 0x00, 0xE8, 0xC7, 0x00, 0x00, 0x00,
    ],
};
const BLOCK_CLASS_SET: Site = Site {
    rva: 0x581_2A25,
    bytes: &[0x48, 0x8D, 0x05, 0x84, 0x8F, 0xD4, 0x00],
};

/// The object that keeps the scales (offset in the title's image); in it the
/// 32 scales the title starts from, then (not touched here) the two working
/// copies, and the global scale.
const OBJECT: usize = 0xA15_E080;
const GLOBAL: usize = 0x180;
const KINDS: usize = 32;

/// The thirteen detail distances as the title keeps them for its
/// level-of-detail code (offset in its image), and where each is in the
/// settings block.
const DETAILS: usize = 0x745_3E20;
const DETAIL_COUNT: usize = 13;
const DETAIL_AT: [usize; DETAIL_COUNT] = [
    0xD8, 0xDC, 0xE0, 0xE4, 0xE8, 0xEC, 0xF0, 0xF8, 0xFC, 0x100, 0x104, 0xF4, 0x108,
];
/// What the settings block's constructor gives them (title+0x5812C70), in
/// the same order. What the console's settings make of them, a run's log
/// says.
#[cfg(test)]
const DETAIL_START: [f32; DETAIL_COUNT] = [
    1.0, 0.25, 0.5, 1.0, 1.0, 1.0, 1.0, 2.0, 4.0, 8.0, 16.0, 1.0, 32.0,
];
const DETAIL_LEAST: f32 = 0.01;
const DETAIL_MOST: f32 = 64.0;

/// The global that holds the settings manager's holder (offset in the
/// title's image), the settings block in the manager, the block's length up
/// to the next one, and the block's class (offset in the title's image).
const HOLDER: usize = 0xAAD_3CE0;
const BLOCK: usize = 0xC98;
const BLOCK_LEN: usize = 0x2A8;
const BLOCK_CLASS: usize = 0x655_B9B0;
/// How often at most a change of the block is listed.
const BLOCK_SAID_MOST: u32 = 12;
/// The words of the block that an edit may name (`w110=3`, `fc8=0.5`):
/// past the block's own class and count and the class of its first part,
/// before its closing word; and the text in it (the console's name), which
/// none may. The classes of the other parts are known by what they hold
/// ([`holds_address`]).
const WORDS: std::ops::Range<usize> = 0x18..0x2A0;
const TEXT: std::ops::Range<usize> = 0x218..0x228;
/// How often at most a write of ours into the block is said.
const WORDS_SAID_MOST: u32 = 40;

/// What the title's function writes on a Series S and on a Series X. (The
/// second of the 32 is not written by it: 0 here.)
const SERIES_S: [f32; KINDS] = [
    1.0, 0.0, 1.0, 1.0, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.3,
    0.6, 0.4, 0.4, 0.4, 0.8, 1.0, 0.7, 0.5, 0.5, 0.4, 0.4, 0.7, 1.0,
];
const SERIES_X: [f32; KINDS] = [
    1.0, 0.0, 1.0, 1.0, 0.8, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.5,
    0.8, 0.8, 0.8, 0.8, 0.9, 1.0, 0.8, 0.6, 0.5, 0.5, 0.85, 0.8, 1.0,
];

/// The least and the most a scale is set to.
const LEAST: f32 = 0.05;
const MOST: f32 = 4.0;

/// How often the scales are looked at, and the file.
const TICK: Duration = Duration::from_millis(100);
const FILE_EVERY: u32 = 5;

/// The clock most of the title's code reads, in milliseconds (its image's
/// +0xABBEF40; `victory_loader::clock_step` says how it is stepped: by the
/// real time of a frame, at most 1/15 s).
const GAME_CLOCK: usize = 0xABB_EF40;
/// How often [`clock_watch`] says what it saw: every ten seconds.
const CLOCK_EVERY: u32 = 100;

/// `VICTORY_CLOCK_WATCH=1` (off by default; with the thread that holds the
/// scales, so with `VICTORY_LOD_FILE` or `VICTORY_LOD_SCALES`): every ten
/// seconds a line with how far the title's clock moved against real time.
///
/// Why: a frame's step of that clock is capped at 66.7 ms, and a frame on
/// the Ally is longer (83 to 91 ms in the city), so game time should run at
/// about three quarters of real time; the owner's cutscenes have the voice
/// ahead of the mouth. The line measures it, and what
/// `VICTORY_STEP_MOST_MS` changes of it.
fn clock_watch() -> bool {
    std::env::var_os("VICTORY_CLOCK_WATCH").is_some_and(|v| v == "1")
}

/// The share of real time a clock moved: `moved` of its milliseconds in
/// `real_ms`; nothing if no time passed.
fn clock_pace(moved: u32, real_ms: f64) -> f64 {
    if real_ms > 0.0 { f64::from(moved) / real_ms } else { 0.0 }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Op {
    Set(f32),
    Times(f32),
}

impl Op {
    fn on(self, value: f32) -> f32 {
        self.within(value, LEAST, MOST)
    }

    /// The value after the edit, kept between `least` and `most`.
    fn within(self, value: f32, least: f32, most: f32) -> f32 {
        match self {
            Op::Set(to) => to.clamp(least, most),
            // What the title has at 0 is no scale of its own making (the
            // second of the 32): a multiple leaves it as it is.
            Op::Times(_) if value == 0.0 => value,
            Op::Times(by) => (value * by).clamp(least, most),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Target {
    Global,
    All,
    /// The kinds the title's own table lowers on a Series S.
    Console,
    Kind(usize),
    /// The main camera's field of view and far clip (`crate::viewscale`):
    /// factors only.
    Fov,
    Far,
    /// One of the settings' thirteen detail distances ([`DETAILS`]).
    Detail(usize),
}

/// One word of the title's settings block held at a value: `w110=3` (a
/// whole number) or `fc8=0.5` (a float), the offset in hex.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Word {
    at: usize,
    bits: u32,
    float: bool,
}

/// The edits asked for, in the order given (a later one works on what an
/// earlier one left), and the words of the settings block to hold.
#[derive(Debug, Clone, Default, PartialEq)]
struct Edits(Vec<(Target, Op)>, Vec<Word>);

/// One edit of a word of the settings block: `w110=3`, `fc8=0.5`
/// (`w+110`, `w0x110` too; a whole number may be given in hex with `0x`).
/// `None` for anything else, and for a word no edit may name.
fn parse_word(text: &str) -> Option<Word> {
    let (target, value) = text.split_once('=')?;
    let target = target.trim().to_ascii_lowercase();
    let float = match target.chars().next()? {
        'w' => false,
        'f' => true,
        _ => return None,
    };
    let offset = target[1..].trim_start_matches('+');
    let offset = offset.strip_prefix("0x").unwrap_or(offset);
    let at = usize::from_str_radix(offset, 16).ok()?;
    if !at.is_multiple_of(4) || !WORDS.contains(&at) || TEXT.contains(&at) {
        return None;
    }
    let value = value.trim().to_ascii_lowercase();
    let bits = if float {
        value
            .parse::<f32>()
            .ok()
            .filter(|v| v.is_finite())?
            .to_bits()
    } else {
        let whole = match value.strip_prefix("0x") {
            Some(hex) => i64::from_str_radix(hex, 16).ok()?,
            None => value.parse::<i64>().ok()?,
        };
        if !(i64::from(i32::MIN)..=i64::from(u32::MAX)).contains(&whole) {
            return None;
        }
        // (A negative one as the title's 32 bits hold it.)
        whole as u32
    };
    Some(Word { at, bits, float })
}

/// One edit: `global=0.7`, `all*0.8`, `console*0.5`, `18=0.2`.
fn parse_one(text: &str) -> Option<(Target, Op)> {
    let at = text.find(['=', '*'])?;
    let (target, rest) = text.split_at(at);
    let number = rest[1..]
        .trim()
        .parse::<f32>()
        .ok()
        .filter(|n| n.is_finite() && *n > 0.0)?;
    let op = if rest.starts_with('=') {
        Op::Set(number)
    } else {
        Op::Times(number)
    };
    let target = match target.trim().to_ascii_lowercase().as_str() {
        "global" => Target::Global,
        "all" => Target::All,
        "console" => Target::Console,
        "fov" => Target::Fov,
        "far" => Target::Far,
        other => match other.strip_prefix('d') {
            Some(detail) => {
                Target::Detail(detail.parse::<usize>().ok().filter(|&d| d < DETAIL_COUNT)?)
            }
            None => Target::Kind(other.parse::<usize>().ok().filter(|&k| k < KINDS)?),
        },
    };
    // (The camera's values change all the time: only a factor makes sense.)
    if matches!(target, Target::Fov | Target::Far) && !matches!(op, Op::Times(_)) {
        return None;
    }
    Some((target, op))
}

/// The edits in `text`: separated by commas or lines, `#` starting a
/// comment. What does not read as an edit is returned too, to be said.
fn parse(text: &str) -> (Edits, Vec<String>) {
    let (mut edits, mut words, mut bad) = (Vec::new(), Vec::new(), Vec::new());
    for line in text.lines() {
        let line = line.split('#').next().unwrap_or_default();
        for part in line.split(',').map(str::trim).filter(|p| !p.is_empty()) {
            // (No other edit begins with `w`, or with `f` and a hex number
            // before `=`: `fov` and `far` take `*` alone.)
            if let Some(word) = parse_word(part) {
                words.push(word);
            } else if let Some(edit) = parse_one(part) {
                edits.push(edit);
            } else {
                bad.push(part.to_owned());
            }
        }
    }
    (Edits(edits, words), bad)
}

impl Edits {
    fn is_empty(&self) -> bool {
        self.0.is_empty() && self.1.is_empty()
    }

    /// The words of the settings block as wanted, by offset: the last edit
    /// of a word counts.
    fn words(&self) -> BTreeMap<usize, Word> {
        self.1.iter().map(|word| (word.at, *word)).collect()
    }

    /// The title's global scale as wanted.
    fn global(&self, own: f32) -> f32 {
        self.0.iter().fold(own, |v, &(target, op)| {
            if target == Target::Global {
                op.on(v)
            } else {
                v
            }
        })
    }

    /// The factors asked for the main camera's field of view and far clip
    /// (1: none), not yet kept in their ranges (`crate::viewscale::set`).
    fn view(&self) -> (f32, f32) {
        let factor = |of: Target| {
            self.0.iter().fold(1.0, |f, &(target, op)| match op {
                Op::Times(by) if target == of => f * by,
                _ => f,
            })
        };
        (factor(Target::Fov), factor(Target::Far))
    }

    /// Whether any edit is of the main camera's.
    fn asks_view(&self) -> bool {
        self.0
            .iter()
            .any(|(target, _)| matches!(target, Target::Fov | Target::Far))
    }

    /// The title's 32 scales as wanted.
    fn kinds(&self, own: &[f32; KINDS]) -> [f32; KINDS] {
        let mut wanted = *own;
        for &(target, op) in &self.0 {
            for (k, v) in wanted.iter_mut().enumerate() {
                let named = match target {
                    Target::Global | Target::Fov | Target::Far | Target::Detail(_) => false,
                    Target::All => true,
                    Target::Console => SERIES_S[k] != SERIES_X[k],
                    Target::Kind(kind) => kind == k,
                };
                if named {
                    *v = op.on(*v);
                }
            }
        }
        wanted
    }

    /// The settings' thirteen detail distances as wanted.
    fn details(&self, own: &[f32; DETAIL_COUNT]) -> [f32; DETAIL_COUNT] {
        let mut wanted = *own;
        for &(target, op) in &self.0 {
            if let Target::Detail(d) = target {
                wanted[d] = op.within(wanted[d], DETAIL_LEAST, DETAIL_MOST);
            }
        }
        wanted
    }
}

/// What is known of one of the title's values (a table or the global
/// scale): what the title last wrote, and what we last wrote over it.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Held<T> {
    own: T,
    ours: T,
}

/// One look at a value of the title's: `now` is what is there. Returns what
/// to write (`None`: nothing), and whether the title was found to have
/// written it since our last look (for the log). `same` compares by bits.
fn look<T: Copy>(
    held: &mut Option<Held<T>>,
    now: T,
    same: impl Fn(&T, &T) -> bool,
    wanted: impl Fn(&T) -> T,
) -> (Option<T>, bool) {
    let titles = held.is_none_or(|h| !same(&h.ours, &now));
    // Not what we left there: the title wrote it (at start, or again), so it
    // is the title's own.
    let own = if titles {
        now
    } else {
        held.map_or(now, |h| h.own)
    };
    let want = wanted(&own);
    *held = Some(Held { own, ours: want });
    ((!same(&want, &now)).then_some(want), titles)
}

fn same_bits(a: &f32, b: &f32) -> bool {
    a.to_bits() == b.to_bits()
}

fn same_tables<const N: usize>(a: &[f32; N], b: &[f32; N]) -> bool {
    a.iter().zip(b).all(|(a, b)| same_bits(a, b))
}

/// Whether `table` is what the title's function writes for a console
/// (the second of the 32 is not its).
fn is_table_of(table: &[f32; KINDS], console: &[f32; KINDS]) -> bool {
    table
        .iter()
        .zip(console)
        .enumerate()
        .all(|(k, (a, b))| k == 1 || same_bits(a, b))
}

fn listed(table: &[f32]) -> String {
    table
        .iter()
        .enumerate()
        .map(|(k, v)| format!("{k}:{v}"))
        .collect::<Vec<_>>()
        .join(" ")
}

unsafe extern "system" {
    fn GetCurrentProcess() -> isize;
    fn ReadProcessMemory(
        process: isize,
        at: *const u8,
        into: *mut u8,
        size: usize,
        read: *mut usize,
    ) -> i32;
    fn WriteProcessMemory(
        process: isize,
        at: *mut u8,
        from: *const u8,
        size: usize,
        written: *mut usize,
    ) -> i32;
}

/// Writes `from` into this process at `at`, through the system, so that
/// memory that is not there says so instead of faulting.
fn write_memory(at: usize, from: &[u8]) -> bool {
    let mut written = 0usize;
    // SAFETY: the buffer is ours and as long as said; the call writes this
    // process's memory for us and fails for what is not mapped.
    let done = unsafe {
        WriteProcessMemory(
            GetCurrentProcess(),
            at as *mut u8,
            from.as_ptr(),
            from.len(),
            &mut written,
        )
    };
    done != 0 && written == from.len()
}

/// Reads `into.len()` bytes of this process at `at`, through the system, so
/// that memory that is not there says so instead of faulting.
fn read_memory(at: usize, into: &mut [u8]) -> bool {
    let mut read = 0usize;
    // SAFETY: the buffer is ours and as long as said; the call reads this
    // process's memory for us and fails for what is not mapped.
    let done = unsafe {
        ReadProcessMemory(
            GetCurrentProcess(),
            at as *const u8,
            into.as_mut_ptr(),
            into.len(),
            &mut read,
        )
    };
    done != 0 && read == into.len()
}

/// The title's settings block that is applied, if its manager is made:
/// `[[title + HOLDER] + 8] + BLOCK`, known by its class. Where it is, and
/// its bytes.
fn settings_block(base: usize) -> Option<(usize, [u8; BLOCK_LEN])> {
    // SAFETY: a global inside the mapped image (checked in `install`).
    let holder = unsafe { ((base + HOLDER) as *const usize).read_volatile() };
    if holder == 0 {
        return None;
    }
    let mut word = [0u8; 8];
    if !read_memory(holder + 8, &mut word) {
        return None;
    }
    let manager = usize::from_le_bytes(word);
    if manager == 0 {
        return None;
    }
    let mut block = [0u8; BLOCK_LEN];
    if !read_memory(manager + BLOCK, &mut block) {
        return None;
    }
    word.copy_from_slice(&block[..8]);
    (usize::from_le_bytes(word) == base + BLOCK_CLASS).then_some((manager + BLOCK, block))
}

/// Whether the eight bytes of `block` that the word at `at` is part of read
/// as an address inside the title's image (`base`, `size` bytes): the class
/// of one of the block's parts, which must stay as it is.
fn holds_address(block: &[u8], at: usize, base: usize, size: usize) -> bool {
    let first = at & !7;
    let mut word = [0u8; 8];
    word.copy_from_slice(&block[first..first + 8]);
    (base..base + size).contains(&usize::from_le_bytes(word))
}

/// A write that one look at the settings block's edited words asks for: the
/// word at `at` gets `bits`. `own` is what the title has there; `back`:
/// the edit is gone and `bits` is the title's own again.
#[derive(Debug, Clone, Copy, PartialEq)]
struct WordWrite {
    at: usize,
    bits: u32,
    own: u32,
    back: bool,
}

/// One look at the words of the settings block `now` that are edited
/// (`wanted`) or were (`held`): what to write. A word whose edit is gone
/// gets the title's own back and is forgotten; a word `skip` names is not
/// touched.
fn words_look(
    held: &mut BTreeMap<usize, Held<u32>>,
    now: &[u8],
    wanted: &BTreeMap<usize, Word>,
    skip: impl Fn(usize) -> bool,
) -> Vec<WordWrite> {
    let places: BTreeSet<usize> = held.keys().chain(wanted.keys()).copied().collect();
    let mut writes = Vec::new();
    for at in places {
        if skip(at) {
            held.remove(&at);
            continue;
        }
        let edit = wanted.get(&at);
        let mut one = held.get(&at).copied();
        let (write, _) = look(
            &mut one,
            word_at(now, at),
            |a, b| a == b,
            |own| edit.map_or(*own, |word| word.bits),
        );
        let Some(one) = one else {
            continue;
        };
        if let Some(bits) = write {
            writes.push(WordWrite {
                at,
                bits,
                own: one.own,
                back: edit.is_none(),
            });
        }
        if edit.is_some() {
            held.insert(at, one);
        } else {
            // (The title's own is there again, or is with this write.)
            held.remove(&at);
        }
    }
    writes
}

/// The word of `block` at `at`.
fn word_at(block: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([block[at], block[at + 1], block[at + 2], block[at + 3]])
}

/// A word of the block as text: as a float where it reads as a plain one,
/// else as a whole number (hex past 9,999).
fn word_text(word: u32) -> String {
    let float = f32::from_bits(word);
    if word != 0 && float.is_finite() && (1e-4..=1e6).contains(&float.abs()) {
        format!("{float}")
    } else if word <= 9_999 {
        format!("{word}")
    } else {
        format!("{word:#x}")
    }
}

/// The block's words that are not zero, from +0x10 on (its first sixteen
/// bytes are its class and a count): `+d4:1 +dc:0.25 ...`.
fn block_listed(block: &[u8]) -> String {
    (0x10..block.len() / 4 * 4)
        .step_by(4)
        .filter(|&at| word_at(block, at) != 0)
        .map(|at| format!("+{at:x}:{}", word_text(word_at(block, at))))
        .collect::<Vec<_>>()
        .join(" ")
}

/// The words of the block that differ between `before` and `now`:
/// `+d4:1>0.7 ...`.
fn block_changes(before: &[u8], now: &[u8]) -> String {
    (0..before.len().min(now.len()) / 4 * 4)
        .step_by(4)
        .filter(|&at| word_at(before, at) != word_at(now, at))
        .map(|at| {
            format!(
                "+{at:x}:{}>{}",
                word_text(word_at(before, at)),
                word_text(word_at(now, at))
            )
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// The edits from the switches and the file as they are now, with the
/// file's time (to see it change).
fn read_edits(file: Option<&PathBuf>) -> (Edits, Option<SystemTime>) {
    let mut text = String::new();
    if let Ok(scale) = std::env::var("VICTORY_LOD_SCALE") {
        text.push_str(&format!("global={}\n", scale.trim()));
    }
    if let Ok(scales) = std::env::var("VICTORY_LOD_SCALES") {
        text.push_str(&scales);
        text.push('\n');
    }
    for (switch, target) in [("VICTORY_FOV_SCALE", "fov"), ("VICTORY_FAR_SCALE", "far")] {
        if let Ok(factor) = std::env::var(switch) {
            text.push_str(&format!("{target}*{}\n", factor.trim()));
        }
    }
    let mut stamp = None;
    if let Some(path) = file {
        stamp = std::fs::metadata(path).and_then(|m| m.modified()).ok();
        match std::fs::read_to_string(path) {
            Ok(of_file) => text.push_str(&of_file),
            Err(e) => {
                tracing::info!(file = %path.display(), %e, "VICTORY_LOD_FILE: not read; the switches alone")
            }
        }
    }
    let (edits, bad) = parse(&text);
    if !bad.is_empty() {
        tracing::warn!(
            ?bad,
            "distance scales: not understood (global=0.7, all*0.8, console*0.5, 18=0.2, fov*0.8, far*0.5, d0*0.5; words of the settings block: w110=3, fc8=0.5, the offset in hex, a multiple of 4 from 0x18 to 0x29c and not the text at 0x218 to 0x224)"
        );
    }
    tracing::info!(edits = ?edits.0, "distance scales asked for (VICTORY_LOD_SCALE, VICTORY_LOD_SCALES, VICTORY_LOD_FILE)");
    if !edits.1.is_empty() {
        let words: Vec<String> = edits
            .words()
            .values()
            .map(|word| {
                let value = if word.float {
                    format!("{}", f32::from_bits(word.bits))
                } else {
                    format!("{}", word.bits as i32)
                };
                format!("+{:x}={value}", word.at)
            })
            .collect();
        tracing::info!(
            "words of the title's settings block asked for (w<offset>=<whole number>, f<offset>=<float>): {}",
            words.join(" ")
        );
    }
    // (Nothing until the camera's call is ours: `install`.)
    let (fov, far) = edits.view();
    crate::viewscale::set(fov, far);
    (edits, stamp)
}

/// Starts holding the title's distance scales, if a switch asks for it and
/// the title mapped at `base` (`size` bytes) is the build the offsets are of.
pub fn install(base: usize, size: usize) {
    let file = std::env::var_os("VICTORY_LOD_FILE").map(PathBuf::from);
    let asked = file.is_some()
        || [
            "VICTORY_LOD_SCALE",
            "VICTORY_LOD_SCALES",
            "VICTORY_FOV_SCALE",
            "VICTORY_FAR_SCALE",
        ]
        .iter()
        .any(|switch| std::env::var_os(switch).is_some());
    if !asked {
        return;
    }
    let matches = |site: &Site| {
        site.rva + site.bytes.len() <= size
            // SAFETY: inside the mapped image (checked just before).
            && unsafe { std::slice::from_raw_parts((base + site.rva) as *const u8, site.bytes.len()) } == site.bytes
    };
    if OBJECT + GLOBAL + 4 > size || ![&WRITER, &WRITER_END, &APPLY].into_iter().all(matches) {
        tracing::warn!(
            "distance scales (VICTORY_LOD_*): not the build these offsets are for; left alone"
        );
        return;
    }
    // The camera's field of view and far clip need one call of the title's
    // changed, now, before it runs: only if they are asked for at start, or
    // a file may ask later.
    if file.is_some() || read_edits(file.as_ref()).0.asks_view() {
        crate::viewscale::install(base, size);
    }
    // The settings' detail distances and the settings block: each only if
    // the code that names it is this build's too.
    let details = DETAILS + DETAIL_COUNT * 4 <= size && matches(&DETAILS_STORE);
    let block = HOLDER + 8 <= size
        && [&HOLDER_STORE, &BLOCK_MADE, &BLOCK_CLASS_SET].into_iter().all(matches);
    if !details || !block {
        tracing::warn!(
            details,
            block,
            "distance scales (VICTORY_LOD_*): the settings' detail distances or the settings block are not where this build has them; those are left alone"
        );
    }
    let spawned = std::thread::Builder::new()
        .name("victory-lod-scale".into())
        .spawn(move || hold(base, size, file, details, block));
    match spawned {
        Ok(_) => tracing::info!("the title's distance scales are held by us (VICTORY_LOD_*)"),
        Err(e) => tracing::warn!(%e, "distance scales (VICTORY_LOD_*): no thread; left alone"),
    }
}

/// The settings' thirteen detail distances, looked at as the scales are.
struct Details {
    at: *mut [f32; DETAIL_COUNT],
    held: Option<Held<[f32; DETAIL_COUNT]>>,
    before: Option<[f32; DETAIL_COUNT]>,
}

impl Details {
    fn look(&mut self, edits: &Edits) {
        // SAFETY: the title's own data inside its image, mapped for as long
        // as it runs (the offset was checked against its code); plain
        // floats that the title reads and writes without a lock, as we do.
        let now = unsafe { self.at.read_volatile() };
        // Zeros until the title has applied its settings once.
        if now.iter().all(|v| *v == 0.0) {
            return;
        }
        let settled = self.before.is_some_and(|b| same_tables(&b, &now));
        self.before = Some(now);
        if !settled {
            return;
        }
        let (write, titles) = look(&mut self.held, now, same_tables, |own| edits.details(own));
        if titles {
            tracing::info!(
                "the title wrote its thirteen detail distances (d0 to d12; its settings block's +0xD8 to +0x108): {}",
                listed(&now)
            );
        }
        if let Some(wanted) = write {
            // SAFETY: as above.
            unsafe { self.at.write_volatile(wanted) };
            tracing::info!(
                "the title's thirteen detail distances set to: {}",
                listed(&wanted)
            );
        }
    }
}

/// The title's settings block as last listed (with what we wrote into it),
/// how often a change of the title's was, and the words we hold in it.
struct Block {
    base: usize,
    size: usize,
    last: Option<[u8; BLOCK_LEN]>,
    before: Option<[u8; BLOCK_LEN]>,
    said: u32,
    /// The words held at values of ours ([`Word`]): what the title has
    /// there and what we wrote.
    words: BTreeMap<usize, Held<u32>>,
    /// Words asked for that hold an address of the title's: left alone,
    /// each said once.
    left: BTreeSet<usize>,
    /// How often a write of ours was said, and whether one failed.
    wrote: u32,
    failed: bool,
}

impl Block {
    fn new(base: usize, size: usize) -> Block {
        Block {
            base,
            size,
            last: None,
            before: None,
            said: 0,
            words: BTreeMap::new(),
            left: BTreeSet::new(),
            wrote: 0,
            failed: false,
        }
    }

    /// Lists the block when it is first there and what the title changed in
    /// it since, and holds the words `edits` asks for.
    fn look(&mut self, edits: &Edits) {
        let Some((at, mut now)) = settings_block(self.base) else {
            return;
        };
        // (Two looks in a row alike, as for the scales.)
        let settled = self.before.is_some_and(|b| b == now);
        self.before = Some(now);
        if !settled {
            return;
        }
        self.list(&now);
        let wanted = edits.words();
        for &word in wanted.keys() {
            if holds_address(&now, word, self.base, self.size) && self.left.insert(word) {
                tracing::warn!(
                    "the title's settings block: +{word:#x} is left alone: it holds an address of the title's (the class of a part of the block)"
                );
            }
        }
        let left = &self.left;
        for write in words_look(&mut self.words, &now, &wanted, |word| left.contains(&word)) {
            let bytes = write.bits.to_le_bytes();
            if !write_memory(at + write.at, &bytes) {
                if !self.failed {
                    self.failed = true;
                    tracing::warn!(
                        "the title's settings block: +{:#x} could not be written (said once)",
                        write.at
                    );
                }
                continue;
            }
            now[write.at..write.at + 4].copy_from_slice(&bytes);
            self.wrote += 1;
            if self.wrote > WORDS_SAID_MOST {
                continue;
            }
            if write.back {
                tracing::info!(
                    "the title's settings block: +{:#x} has the title's own again: {}",
                    write.at,
                    word_text(write.own)
                );
            } else {
                tracing::info!(
                    "the title's settings block: +{:#x} set to {} (the title's own: {})",
                    write.at,
                    word_text(write.bits),
                    word_text(write.own)
                );
            }
            if self.wrote == WORDS_SAID_MOST {
                tracing::info!("the title's settings block: no more of our writes are said");
            }
        }
        // (With what we wrote: that is no change of the title's, and the
        // next look is not one in the middle of a change.)
        self.last = Some(now);
        self.before = Some(now);
    }

    /// Says the block when it is first there, and what differs from the
    /// last look's (the title's doing: ours are in `last`).
    fn list(&mut self, now: &[u8; BLOCK_LEN]) {
        match &self.last {
            Some(last) if last == now => {}
            Some(_) if self.said > BLOCK_SAID_MOST => {}
            Some(last) => {
                self.said += 1;
                tracing::info!(
                    "the title's settings block changed (before>now; the detail distances are at +0xD8 to +0x108, the global distance scale at +0xD4): {}",
                    block_changes(last, now)
                );
                if self.said > BLOCK_SAID_MOST {
                    tracing::info!("the title's settings block: no more changes are listed");
                }
            }
            None => {
                let at = |d: &usize| f32::from_bits(word_at(now, *d));
                let details: Vec<f32> = DETAIL_AT.iter().map(at).collect();
                tracing::info!(
                    "the title's settings block (its settings manager's +0xC98; words that are not zero, by offset): {}",
                    block_listed(now)
                );
                tracing::info!(
                    "the title's settings block: the global distance scale (+0xD4) {}, the detail distances {}",
                    f32::from_bits(word_at(now, 0xD4)),
                    listed(&details)
                );
            }
        }
    }
}

/// The thread: looks at the title's scales every [`TICK`] for as long as
/// the process lives.
fn hold(base: usize, size: usize, file: Option<PathBuf>, with_details: bool, with_block: bool) {
    let table = (base + OBJECT) as *mut [f32; KINDS];
    let global = (base + OBJECT + GLOBAL) as *mut f32;
    let (mut edits, mut stamp) = read_edits(file.as_ref());
    let (mut kinds, mut one): (Option<Held<[f32; KINDS]>>, Option<Held<f32>>) = (None, None);
    let mut details = with_details.then(|| Details {
        at: (base + DETAILS) as *mut [f32; DETAIL_COUNT],
        held: None,
        before: None,
    });
    let mut block = with_block.then(|| Block::new(base, size));
    // (Said once: words asked for with no block to hold them in.)
    let mut no_block_said = false;
    // What the last look found: a look counts once two in a row agree, so
    // that a table the title is in the middle of writing is not taken for
    // its own.
    let mut before: Option<([f32; KINDS], f32)> = None;
    let mut ticks = 0u32;
    // `VICTORY_CLOCK_WATCH`: when the stretch began, and the title's clock then.
    let clock = (base + GAME_CLOCK) as *const u32;
    // SAFETY: the title's own data in its image, mapped for as long as it
    // runs; a plain word the title writes without a lock.
    let mut watch = clock_watch().then(|| (std::time::Instant::now(), unsafe { clock.read_volatile() }));
    loop {
        std::thread::sleep(TICK);
        ticks = ticks.wrapping_add(1);
        if let Some((since, then)) = watch.as_mut().filter(|_| ticks.is_multiple_of(CLOCK_EVERY)) {
            // SAFETY: as above.
            let now = unsafe { clock.read_volatile() };
            let real = since.elapsed().as_secs_f64() * 1000.0;
            // (Set anew, at a load: the title's clock went back.)
            if now < *then {
                tracing::info!("the title's clock was set anew: {} ms, then {now} (VICTORY_CLOCK_WATCH)", *then);
            } else {
                let moved = now - *then;
                tracing::info!(
                    "the title's clock moved {moved} ms in {real:.0} ms of real time: {:.0}% (VICTORY_CLOCK_WATCH; a frame's step of it is capped at 66.7 ms unless VICTORY_STEP_MOST_MS says more)",
                    clock_pace(moved, real) * 100.0
                );
            }
            (*since, *then) = (std::time::Instant::now(), now);
        }
        if let Some(path) = file.as_ref().filter(|_| ticks.is_multiple_of(FILE_EVERY)) {
            let now = std::fs::metadata(path).and_then(|m| m.modified()).ok();
            if now != stamp {
                (edits, stamp) = read_edits(file.as_ref());
            }
        }
        if let Some(details) = details.as_mut() {
            details.look(&edits);
        }
        // (The block twice a second: it is read through the system.)
        if let Some(block) = block.as_mut().filter(|_| ticks.is_multiple_of(FILE_EVERY)) {
            block.look(&edits);
        }
        if block.is_none() && !edits.1.is_empty() && !no_block_said {
            no_block_said = true;
            tracing::warn!(
                "words of the title's settings block were asked for (w.., f..), but the block is not where this build has it: none is written"
            );
        }
        // SAFETY: the title's own data, mapped for as long as it runs (the
        // offsets were checked against its code); plain floats that the
        // title reads and writes without a lock, as we do.
        let (now_kinds, now_global) = unsafe { (table.read_volatile(), global.read_volatile()) };
        // Zero until the title has written them (the third is 1 from then on).
        if now_kinds[2] == 0.0 {
            continue;
        }
        let settled =
            before.is_some_and(|(k, g)| same_tables(&k, &now_kinds) && same_bits(&g, &now_global));
        before = Some((now_kinds, now_global));
        if !settled {
            continue;
        }
        let (write, titles) = look(&mut kinds, now_kinds, same_tables, |own| edits.kinds(own));
        if titles {
            let console = if is_table_of(&now_kinds, &SERIES_S) {
                "its Series S table"
            } else if is_table_of(&now_kinds, &SERIES_X) {
                "its Series X table"
            } else {
                "neither console's table as read in its code"
            };
            tracing::info!(
                "the title wrote its 32 distance scales ({console}): {}",
                listed(&now_kinds)
            );
        }
        if let Some(wanted) = write {
            // SAFETY: as above.
            unsafe { table.write_volatile(wanted) };
            tracing::info!("the title's 32 distance scales set to: {}", listed(&wanted));
        }
        let (write, titles) = look(&mut one, now_global, same_bits, |own| edits.global(*own));
        if titles {
            tracing::info!("the title wrote its global distance scale: {now_global}");
        }
        if let Some(wanted) = write {
            // SAFETY: as above.
            unsafe { global.write_volatile(wanted) };
            tracing::info!("the title's global distance scale set to {wanted}");
        }
        if edits.is_empty() && file.is_none() {
            // (Nothing to hold and nothing that could ask later.)
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A clock that moves 66.7 ms in each frame of 85 ms runs at 78% of real
    /// time; no time passed, nothing said.
    #[test]
    fn a_clock_capped_below_the_frame_time_runs_slow() {
        assert!((clock_pace(667, 850.0) - 0.7847).abs() < 0.001);
        assert_eq!(clock_pace(100, 0.0), 0.0);
    }

    #[test]
    fn edits_read_as_written() {
        let (edits, bad) = parse(
            "global=0.7, all*0.8\n# a comment\nconsole*0.5 # the title's own cut\n18=0.2,Global * 2",
        );
        assert!(bad.is_empty());
        assert_eq!(
            edits.0,
            [
                (Target::Global, Op::Set(0.7)),
                (Target::All, Op::Times(0.8)),
                (Target::Console, Op::Times(0.5)),
                (Target::Kind(18), Op::Set(0.2)),
                (Target::Global, Op::Times(2.0)),
            ]
        );
        // What is no edit is said, and leaves the rest.
        let (edits, bad) = parse("32=1, x*2, 3=-1, 4=nan, 5, global=0, 6=0.5, fov=40, far=100");
        assert_eq!(edits.0, [(Target::Kind(6), Op::Set(0.5))]);
        assert_eq!(
            bad,
            [
                "32=1", "x*2", "3=-1", "4=nan", "5", "global=0", "fov=40", "far=100"
            ]
        );
        assert!(!edits.asks_view());
    }

    #[test]
    fn edits_work_on_the_titles_own_values_in_order() {
        let (edits, _) =
            parse("all*0.5, console*0.5, 18=0.2, 0*100, 31=0.001, global*0.7, global*0.5");
        let wanted = edits.kinds(&SERIES_S);
        // A kind both consoles have alike: halved once.
        assert_eq!(wanted[2], 0.5);
        // One the title lowers on a Series S (0.5): halved twice.
        assert_eq!(wanted[4], 0.125);
        // Set after both.
        assert_eq!(wanted[18], 0.2);
        // Kept between the least and the most.
        assert_eq!((wanted[0], wanted[31]), (MOST, LEAST));
        assert_eq!(edits.global(1.0), 0.35);
        // No edit: the title's own, bit for bit.
        assert!(same_tables(&Edits::default().kinds(&SERIES_S), &SERIES_S));
        assert_eq!(Edits::default().global(1.0), 1.0);
        // The camera's factors are apart from the scales, and multiply up.
        let (edits, bad) = parse("fov*0.8, all*0.5, FOV * 0.5, far*0.25");
        assert!(bad.is_empty() && edits.asks_view());
        assert_eq!(edits.view(), (0.4, 0.25));
        assert_eq!(edits.kinds(&SERIES_S)[2], 0.5);
        assert_eq!(edits.global(1.0), 1.0);
        assert_eq!(Edits::default().view(), (1.0, 1.0));
        // What the title has at 0 (the second of the 32) stays, unless it is set.
        assert_eq!(wanted[1], 0.0);
        assert_eq!(parse("1=0.5").0.kinds(&SERIES_S)[1], 0.5);
    }

    /// The twelve kinds the title lowers on a Series S, as read in its code.
    #[test]
    fn the_consoles_tables_differ_in_twelve_kinds() {
        let differ: Vec<usize> = (0..KINDS).filter(|&k| SERIES_S[k] != SERIES_X[k]).collect();
        assert_eq!(differ, [4, 18, 19, 20, 21, 22, 23, 25, 26, 28, 29, 30]);
        assert!(differ.iter().all(|&k| SERIES_S[k] < SERIES_X[k]));
        assert!(is_table_of(&SERIES_S, &SERIES_S) && !is_table_of(&SERIES_S, &SERIES_X));
        // The second of the 32 is not the function's: whatever is there.
        let mut with_other = SERIES_X;
        with_other[1] = 7.0;
        assert!(is_table_of(&with_other, &SERIES_X));
    }

    #[test]
    fn the_detail_distances_are_edited_apart_from_the_scales() {
        let (edits, bad) = parse("d0*0.5, D12 * 4, d1=0.001, all*0.5, d13=1, dx*2, d=1");
        assert_eq!(bad, ["d13=1", "dx*2", "d=1"]);
        assert_eq!(
            edits.0,
            [
                (Target::Detail(0), Op::Times(0.5)),
                (Target::Detail(12), Op::Times(4.0)),
                (Target::Detail(1), Op::Set(0.001)),
                (Target::All, Op::Times(0.5)),
            ]
        );
        let wanted = edits.details(&DETAIL_START);
        // Halved; set under the least; four times 32 is over the most.
        assert_eq!((wanted[0], wanted[1], wanted[12]), (0.5, DETAIL_LEAST, DETAIL_MOST));
        // `all` is of the 32 scales alone, and the scales know nothing of `d`.
        assert_eq!(wanted[2..12], DETAIL_START[2..12]);
        assert_eq!(edits.kinds(&SERIES_S)[2], 0.5);
        assert_eq!(parse("d3*0.5").0.kinds(&SERIES_S), SERIES_S);
        assert!(same_tables(&Edits::default().details(&DETAIL_START), &DETAIL_START));
        // Each of the thirteen has its own place in the block.
        let mut places = DETAIL_AT.to_vec();
        places.sort_unstable();
        places.dedup();
        assert_eq!(places.len(), DETAIL_COUNT);
        assert!(places.iter().all(|at| (0xD8..=0x108).contains(at) && at % 4 == 0));
    }

    #[test]
    fn the_settings_block_is_listed_by_offset_and_its_changes_too() {
        let mut block = [0u8; 0x20];
        // The class and a count come first and are not listed.
        block[..8].copy_from_slice(&0x1_4655_B9B0u64.to_le_bytes());
        block[0x10..0x14].copy_from_slice(&1.0f32.to_le_bytes());
        block[0x14..0x18].copy_from_slice(&3u32.to_le_bytes());
        block[0x1C..0x20].copy_from_slice(&0x0010_0000u32.to_le_bytes());
        assert_eq!(block_listed(&block), "+10:1 +14:3 +1c:0x100000");
        let mut later = block;
        later[0x10..0x14].copy_from_slice(&0.7f32.to_le_bytes());
        later[0x18..0x1C].copy_from_slice(&2u32.to_le_bytes());
        assert_eq!(block_changes(&block, &later), "+10:1>0.7 +18:0>2");
        assert_eq!(block_changes(&block, &block), "");
        // A float reads as one, a small whole number as one, the rest in hex.
        assert_eq!(
            [word_text(0.25f32.to_bits()), word_text(600), word_text(0x3E8), word_text(0xFFFF_FFFF)],
            ["0.25", "600", "1000", "0xffffffff"]
        );
    }

    /// Memory that is not there says so; memory of ours reads.
    #[test]
    fn memory_is_read_through_the_system() {
        let here = [7u8, 8, 9, 10];
        let mut got = [0u8; 4];
        assert!(read_memory(here.as_ptr() as usize, &mut got));
        assert_eq!(got, here);
        assert!(!read_memory(8, &mut got));
    }

    #[test]
    fn what_the_title_writes_is_taken_as_its_own_and_edited_again() {
        let mut held = None;
        let halve = |own: &f32| own * 0.5;
        // First look: the title's 1 becomes 0.5.
        assert_eq!(look(&mut held, 1.0, same_bits, halve), (Some(0.5), true));
        // Ours is there: nothing to write, and not the title's doing.
        assert_eq!(look(&mut held, 0.5, same_bits, halve), (None, false));
        // The title applied its settings again (0.8): its own is 0.8 now.
        assert_eq!(look(&mut held, 0.8, same_bits, halve), (Some(0.4), true));
        assert_eq!(
            held,
            Some(Held {
                own: 0.8,
                ours: 0.4
            })
        );
        // Another edit asked for (the file changed): from the title's own, not from ours.
        assert_eq!(
            look(&mut held, 0.4, same_bits, |own| own * 0.25),
            (Some(0.2), false)
        );
        // No edit any more: the title's own goes back.
        assert_eq!(
            look(&mut held, 0.2, same_bits, |own| *own),
            (Some(0.8), false)
        );
        assert_eq!(look(&mut held, 0.8, same_bits, |own| *own), (None, false));
    }

    #[test]
    fn words_of_the_settings_block_read_as_written() {
        let (edits, bad) = parse(
            "wc8=1, f0xC8=0.5, W+110 = 3, w110=0, f1d0=-1.5, w114=-1, w118=0x10, fc4=0, far*0.5, 18=0.2",
        );
        assert!(bad.is_empty(), "{bad:?}");
        let word = |at: usize, bits: u32, float: bool| Word { at, bits, float };
        assert_eq!(
            edits.1,
            [
                word(0xC8, 1, false),
                word(0xC8, 0.5f32.to_bits(), true),
                word(0x110, 3, false),
                word(0x110, 0, false),
                word(0x1D0, (-1.5f32).to_bits(), true),
                word(0x114, 0xFFFF_FFFF, false),
                word(0x118, 16, false),
                word(0xC4, 0, true),
            ]
        );
        // The other edits are read as before, beside them.
        assert_eq!(
            edits.0,
            [
                (Target::Far, Op::Times(0.5)),
                (Target::Kind(18), Op::Set(0.2))
            ]
        );
        assert!(!edits.is_empty() && !Edits(Vec::new(), edits.1.clone()).is_empty());
        // The last edit of a word counts.
        let wanted = edits.words();
        assert_eq!(wanted.len(), 6);
        assert_eq!(
            (wanted[&0xC8].bits, wanted[&0x110].bits),
            (0.5f32.to_bits(), 0)
        );
        // No edit: an offset that is no word of the block or is kept from
        // edits (its class and count, the text, the closing word), a value
        // that is no number of its kind, a factor.
        let (edits, bad) = parse(
            "w3=1, w8=1, w14=1, w2a0=1, w2a8=1, w218=1, f224=1, wc8=1.5, fc8=nan, fc8=inf, fc8*2, w=1, f=1, wc8=, w110=4294967296, w110=-2147483649",
        );
        assert!(edits.is_empty());
        assert_eq!(bad.len(), 16);
        // The first and the last word an edit may name.
        let (edits, bad) = parse("w18=6, f29c=1");
        assert!(bad.is_empty());
        assert_eq!(edits.1.len(), 2);
    }

    #[test]
    fn a_word_of_the_block_is_held_and_given_back() {
        let block_with = |at: usize, bits: u32| {
            let mut block = [0u8; BLOCK_LEN];
            block[at..at + 4].copy_from_slice(&bits.to_le_bytes());
            block
        };
        let (own, ours) = (0.8f32.to_bits(), 0.5f32.to_bits());
        let (edits, _) = parse("fc8=0.5");
        let wanted = edits.words();
        let mut held = BTreeMap::new();
        let never = |_: usize| false;
        // First look: the title's 0.8 gets our 0.5.
        let writes = words_look(&mut held, &block_with(0xC8, own), &wanted, never);
        assert_eq!(
            writes,
            [WordWrite {
                at: 0xC8,
                bits: ours,
                own,
                back: false
            }]
        );
        // Ours is there: nothing to write.
        assert!(words_look(&mut held, &block_with(0xC8, ours), &wanted, never).is_empty());
        // The title applied its settings again, with another value: that is
        // its own now, and ours goes over it.
        let other = 0.9f32.to_bits();
        let writes = words_look(&mut held, &block_with(0xC8, other), &wanted, never);
        assert_eq!(
            writes,
            [WordWrite {
                at: 0xC8,
                bits: ours,
                own: other,
                back: false
            }]
        );
        // The edit is gone from the file: the title's own goes back, once.
        let none = BTreeMap::new();
        let writes = words_look(&mut held, &block_with(0xC8, ours), &none, never);
        assert_eq!(
            writes,
            [WordWrite {
                at: 0xC8,
                bits: other,
                own: other,
                back: true
            }]
        );
        assert!(held.is_empty());
        assert!(words_look(&mut held, &block_with(0xC8, other), &none, never).is_empty());
        // A word that is not to be touched is not, and is not kept in mind.
        let writes = words_look(&mut held, &block_with(0xC8, own), &wanted, |at| at == 0xC8);
        assert!(writes.is_empty() && held.is_empty());
        // A word that has the wanted value already is kept in mind without
        // a write.
        assert!(words_look(&mut held, &block_with(0xC8, ours), &wanted, never).is_empty());
        assert_eq!(held.get(&0xC8), Some(&Held { own: ours, ours }));
    }

    #[test]
    fn the_classes_of_the_blocks_parts_are_known_by_their_addresses() {
        let (base, size) = (0x7ffe_ed96_0000usize, 0x1000_0000usize);
        let mut block = [0u8; 0x40];
        block[0x10..0x18].copy_from_slice(&(base + 0x656_85B8).to_le_bytes());
        block[0x18..0x1C].copy_from_slice(&6u32.to_le_bytes());
        block[0x24..0x28].copy_from_slice(&50u32.to_le_bytes());
        // Both halves of an address, whichever is named.
        assert!(holds_address(&block, 0x10, base, size) && holds_address(&block, 0x14, base, size));
        // Plain words beside it.
        assert!(
            !holds_address(&block, 0x18, base, size) && !holds_address(&block, 0x24, base, size)
        );
        // An address past the title's image is none of its.
        block[0x30..0x38].copy_from_slice(&(base + size).to_le_bytes());
        assert!(!holds_address(&block, 0x30, base, size));
    }

    /// Memory of ours is written through the system; memory that is not
    /// there says so.
    #[test]
    fn memory_is_written_through_the_system() {
        let mut here = [0u8; 4];
        assert!(write_memory(here.as_mut_ptr() as usize, &[7, 8, 9, 10]));
        assert_eq!(std::hint::black_box(here), [7, 8, 9, 10]);
        assert!(!write_memory(8, &[1]));
    }
}
