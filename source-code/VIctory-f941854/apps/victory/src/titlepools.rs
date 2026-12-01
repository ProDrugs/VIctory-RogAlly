//! `VICTORY_TITLE_POOLS`: the title's own memory pools at other sizes than it
//! picks for the console, and how full its streaming pages are (off unless
//! set).
//!
//! What the title has (build b99f876b, read in its code on disk;
//! notes/lod-1129.md):
//!
//! - **The streaming pages.** title+0x2479690 picks a size by console (3,977
//!   MiB on a Series S, 6,236 on a Series X) and stores it at [`LIMIT`].
//!   title+0x1E6C110 then takes that many 64 KiB pages of the console's
//!   memory at once and hands them to the device as the pool that the pages
//!   of its streamed textures and models are mapped from. The title counts
//!   what it has taken of them at [`IN_USE`] (the most so far at [`MOST`])
//!   and asks before it takes more (title+0x221C0C0, title+0x52384C0): past
//!   the limit the ask is refused and a flag is set ([`MET`]). On a PC these
//!   pages are RAM once they are filled.
//! - **Nine pools by a table.** Two entries of ten 64-bit numbers at
//!   [`TABLE`], the first the Series S's: the total and nine sizes.
//!   title+0x1E1CED0 copies the console's nine, and title+0x1E1CF60 makes
//!   pools 1, 3, 5 and 6 from them at once (1,162, 1,277, 194 and 258 MiB on
//!   a Series S). Pools 2 and 4 are 0; 7, 8 and 9 (568, 4,722 and 391 MiB)
//!   are numbers it keeps, with no memory taken there.
//!
//! The switch, a list separated by commas:
//!
//! ```text
//! VICTORY_TITLE_POOLS=watch         nothing changed: the sizes, and how full the pages are
//! VICTORY_TITLE_POOLS=pages*0.8     the streaming pages at 0.8 of the title's size
//! VICTORY_TITLE_POOLS=pages=3200    ... or at 3,200 MiB
//! VICTORY_TITLE_POOLS=3*0.9,8=4000  pools of the table by number (1 to 9), multiplied or in MiB
//! ```
//!
//! Sizes are kept to whole MiB, between a quarter and one and a half times
//! the title's own (the pages under 4 GiB: the title has their size in 32
//! bits there). Applied once, before the title runs, to the Series S's
//! numbers alone (the console the title takes our PC for); with a changed
//! pool the table's total follows. What is written are the title's own
//! bytes, after they were compared with this build's: the table (data), and
//! four bytes of one instruction (the pages' size). With any value the log
//! says every 30 s, when it changed, how much of the pages the title has
//! taken.
//!
//! A smaller pool is the title's own way of holding less, as on a smaller
//! console. It may also stop: what it does once an ask is refused was not
//! read further than the flag. So a changed size is for a run of its own.
use std::time::Duration;

unsafe extern "system" {
    fn VirtualProtect(addr: *mut u8, size: usize, protect: u32, old: *mut u32) -> i32;
    fn FlushInstructionCache(process: isize, addr: *const u8, size: usize) -> i32;
    fn GetCurrentProcess() -> isize;
}

const PAGE_READWRITE: u32 = 0x04;
const PAGE_EXECUTE_READWRITE: u32 = 0x40;
const MIB: u64 = 1 << 20;

/// A place in the title's code and the bytes this build has there.
struct Site {
    rva: usize,
    bytes: &'static [u8],
}

/// title+0x2479690 picking the pages' size: a conditional move, `mov r9d,
/// 0F8900000h` (the Series S's; its four bytes are [`PAGES_AT`]), a
/// conditional move.
const PAGES_PICK: Site = Site {
    rva: 0x247_96CF,
    bytes: &[
        0x4D, 0x0F, 0x45, 0xD1, 0x41, 0xB9, 0x00, 0x00, 0x90, 0xF8, 0x48, 0x0F, 0x45, 0xD0,
    ],
};
/// Its store of the size picked (the displacement names [`LIMIT`]).
const PAGES_STORE: Site = Site {
    rva: 0x247_9731,
    bytes: &[0x4C, 0x89, 0x1D, 0x28, 0x49, 0x7C, 0x07],
};
/// title+0x221C0C0 asking for more of the pages: what is taken ([`IN_USE`])
/// plus the ask, the limit ([`LIMIT`]), the compare, the new count stored,
/// and the most so far ([`MOST`]).
const PAGES_ASK: Site = Site {
    rva: 0x221_C0D5,
    bytes: &[
        0x48, 0x03, 0x35, 0xFC, 0x65, 0x6B, 0x07, 0x48, 0x8B, 0x05, 0x7D, 0x1F, 0xA2, 0x07, 0x48,
        0x39, 0xC6, 0x77, 0x19, 0x48, 0x89, 0x35, 0xE9, 0x65, 0x6B, 0x07, 0x48, 0x39, 0x35, 0xA2,
        0x1A, 0x3C, 0x05,
    ],
};
/// title+0x1E1CED0 picking the console's entry of the table: `lea rdx,
/// [TABLE]`, then the entry's number times 80.
const TABLE_PICK: Site = Site {
    rva: 0x1E1_CEDB,
    bytes: &[
        0x48, 0x8D, 0x15, 0x6E, 0x93, 0x36, 0x04, 0x0F, 0xB6, 0xC0, 0x48, 0x8D, 0x0C, 0x80, 0xC1,
        0xE1, 0x04,
    ],
};

/// The four bytes of the Series S's pages' size in [`PAGES_PICK`], and the
/// size.
const PAGES_AT: usize = PAGES_PICK.rva + 6;
const PAGES_S: u64 = 0xF890_0000;
/// The most the pages can be (their size is 32 bits there): 4,095 MiB.
const PAGES_MOST: u64 = 0xFFF0_0000;

/// The title's count of pages' bytes: the limit, what is taken, the most so
/// far, and the byte set when an ask was refused (offsets in its image).
const LIMIT: usize = 0x9C3_E060;
const IN_USE: usize = 0x98D_26D8;
const MOST: usize = 0x75D_DB98;
const MET: usize = 0x98D_26D0;

/// The table (offset in the title's image) and the Series S's entry as this
/// build has it: the total, then pools 1 to 9, in bytes.
const TABLE: usize = 0x618_6250;
const POOLS: usize = 9;
const SERIES_S: [u64; POOLS + 1] = [
    0x2_17C0_0000,
    0x48A0_0000,
    0,
    0x4FD0_0000,
    0,
    0x0C20_0000,
    0x1020_0000,
    0x2380_0000,
    0x1_2720_0000,
    0x1870_0000,
];

/// How often the pages' count is looked at.
const LOOK: Duration = Duration::from_secs(30);

#[derive(Debug, Clone, Copy, PartialEq)]
enum Op {
    Times(f64),
    Mib(u64),
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Target {
    /// The streaming pages.
    Pages,
    /// A pool of the table, 1 to 9.
    Pool(usize),
}

/// What the switch asks for: the edits in order, whether `watch` is among
/// them, and what did not read as either.
#[derive(Debug, Default, PartialEq)]
struct Asked {
    edits: Vec<(Target, Op)>,
    watch: bool,
    bad: Vec<String>,
}

/// One edit: `pages*0.8`, `pages=3200`, `3*0.9`, `8=4000`.
fn parse_one(text: &str) -> Option<(Target, Op)> {
    let at = text.find(['=', '*'])?;
    let (target, rest) = text.split_at(at);
    let number = rest[1..].trim();
    let op = if rest.starts_with('*') {
        Op::Times(number.parse::<f64>().ok().filter(|f| f.is_finite() && *f > 0.0)?)
    } else {
        Op::Mib(number.parse::<u64>().ok().filter(|mb| *mb > 0)?)
    };
    let target = match target.trim().to_ascii_lowercase().as_str() {
        "pages" => Target::Pages,
        pool => Target::Pool(pool.parse::<usize>().ok().filter(|p| (1..=POOLS).contains(p))?),
    };
    Some((target, op))
}

fn parse(text: &str) -> Asked {
    let mut asked = Asked::default();
    for part in text.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        if part.eq_ignore_ascii_case("watch") {
            asked.watch = true;
        } else if let Some(edit) = parse_one(part) {
            asked.edits.push(edit);
        } else {
            asked.bad.push(part.to_owned());
        }
    }
    asked
}

/// The size wanted for something the title has at `own` bytes, after the
/// edits of `of` in order: whole MiB, between a quarter and one and a half
/// times `own` and not over `most`. What the title has at 0 stays 0.
fn sized(edits: &[(Target, Op)], of: Target, own: u64, most: u64) -> u64 {
    if own == 0 {
        return 0;
    }
    let wanted = edits.iter().fold(own, |size, &(target, op)| match op {
        _ if target != of => size,
        Op::Times(by) => (size as f64 * by) as u64,
        Op::Mib(mib) => mib.saturating_mul(MIB),
    });
    let whole = |bytes: u64| bytes / MIB * MIB;
    let least = whole(own / 4).max(MIB);
    let top = whole((own + own / 2).min(most)).max(least);
    whole(wanted.saturating_add(MIB / 2)).clamp(least, top)
}

/// The Series S's entry of the table as wanted: the nine pools by the
/// edits, and the total that follows them.
fn table_wanted(edits: &[(Target, Op)]) -> [u64; POOLS + 1] {
    let mut wanted = SERIES_S;
    for pool in 1..=POOLS {
        wanted[pool] = sized(edits, Target::Pool(pool), SERIES_S[pool], u64::MAX);
    }
    wanted[0] = wanted[1..].iter().sum();
    wanted
}

fn in_mib(sizes: &[u64]) -> String {
    sizes
        .iter()
        .enumerate()
        .map(|(i, bytes)| format!("{}:{}", i + 1, bytes >> 20))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Writes `bytes` over the title's own at `at`, which is made writable for
/// that alone (`protect`) and put back.
///
/// # Safety
/// `at` and the bytes after it are the mapped title's, compared with this
/// build's before, and no thread of the title runs yet.
unsafe fn write(at: *mut u8, bytes: &[u8], protect: u32) -> bool {
    let mut old = 0;
    // SAFETY: the caller's.
    unsafe {
        if VirtualProtect(at, bytes.len(), protect, &mut old) == 0 {
            return false;
        }
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), at, bytes.len());
        VirtualProtect(at, bytes.len(), old, &mut old);
        if protect == PAGE_EXECUTE_READWRITE {
            FlushInstructionCache(GetCurrentProcess(), at, bytes.len());
        }
    }
    true
}

/// Applies the switch, if it is set and the title mapped at `base` (`size`
/// bytes) is the build the offsets are of. Before the title runs; once.
pub fn install(base: usize, size: usize) {
    let Ok(text) = std::env::var("VICTORY_TITLE_POOLS") else {
        return;
    };
    let asked = parse(&text);
    if !asked.bad.is_empty() {
        tracing::warn!(
            bad = ?asked.bad,
            "VICTORY_TITLE_POOLS: not understood (watch, pages*0.8, pages=3200, 3*0.9, 8=4000)"
        );
    }
    if asked.edits.is_empty() && !asked.watch {
        return;
    }
    let matches = |site: &Site| {
        site.rva + site.bytes.len() <= size
            // SAFETY: inside the mapped image (checked just before).
            && unsafe { std::slice::from_raw_parts((base + site.rva) as *const u8, site.bytes.len()) } == site.bytes
    };
    // The table: the code that picks from it, and the Series S's ten numbers.
    let table_there = TABLE + (POOLS + 1) * 8 <= size && matches(&TABLE_PICK) && {
        // SAFETY: inside the mapped image (checked just before); data the
        // title only reads.
        let entry = unsafe { ((base + TABLE) as *const [u64; POOLS + 1]).read_unaligned() };
        entry == SERIES_S
    };
    let pages_there = [LIMIT, IN_USE, MOST].iter().all(|at| at + 8 <= size)
        && MET < size
        && [&PAGES_PICK, &PAGES_STORE, &PAGES_ASK].into_iter().all(matches);
    if !table_there || !pages_there {
        tracing::warn!(
            table = table_there,
            pages = pages_there,
            "VICTORY_TITLE_POOLS: not the build these offsets are for; what is not there is left alone"
        );
    }
    tracing::info!(
        "the title's memory as its Series S numbers have it, in MiB: streaming pages {}; pools {} (in all {})",
        PAGES_S >> 20,
        in_mib(&SERIES_S[1..]),
        SERIES_S[0] >> 20
    );
    let pages = sized(&asked.edits, Target::Pages, PAGES_S, PAGES_MOST);
    if pages != PAGES_S && pages_there {
        // SAFETY: four bytes of the title's code compared above, before any
        // of its threads runs.
        let done = unsafe {
            write(
                (base + PAGES_AT) as *mut u8,
                &(pages as u32).to_le_bytes(),
                PAGE_EXECUTE_READWRITE,
            )
        };
        if done {
            tracing::info!(
                "the title's streaming pages set to {} MiB (its own: {}) (VICTORY_TITLE_POOLS)",
                pages >> 20,
                PAGES_S >> 20
            );
        } else {
            tracing::warn!("VICTORY_TITLE_POOLS: the pages' size could not be written; left alone");
        }
    }
    let table = table_wanted(&asked.edits);
    if table != SERIES_S && table_there {
        let mut bytes = [0u8; (POOLS + 1) * 8];
        for (to, from) in bytes.chunks_exact_mut(8).zip(table) {
            to.copy_from_slice(&from.to_le_bytes());
        }
        // SAFETY: the table's entry compared above, before any of the
        // title's threads runs.
        let done = unsafe { write((base + TABLE) as *mut u8, &bytes, PAGE_READWRITE) };
        if done {
            tracing::info!(
                "the title's pools set to, in MiB: {} (in all {}) (VICTORY_TITLE_POOLS)",
                in_mib(&table[1..]),
                table[0] >> 20
            );
        } else {
            tracing::warn!("VICTORY_TITLE_POOLS: the table could not be written; left alone");
        }
    }
    if pages_there {
        let spawned = std::thread::Builder::new()
            .name("victory-title-pools".into())
            .spawn(move || watch(base));
        if let Err(e) = spawned {
            tracing::warn!(%e, "VICTORY_TITLE_POOLS: no thread; the pages are not watched");
        }
    }
}

/// The thread: says how much of its streaming pages the title has taken,
/// when that changed by 64 MiB or an ask of its was refused, every [`LOOK`]
/// at most, for as long as the process lives. Reads only.
fn watch(base: usize) {
    // SAFETY (both): the title's own data inside its image, mapped for as
    // long as it runs (the offsets were compared with its code); plain
    // numbers it reads and writes, which we only read.
    let number = |rva: usize| unsafe { ((base + rva) as *const u64).read_volatile() };
    let met = || {
        let byte = unsafe { ((base + MET) as *const u8).read_volatile() };
        byte != 0
    };
    let mut said: Option<(u64, bool)> = None;
    loop {
        std::thread::sleep(LOOK);
        let (limit, taken, most, refused) = (number(LIMIT), number(IN_USE), number(MOST), met());
        // (Nothing until the title has picked the size.)
        if limit == 0 {
            continue;
        }
        if said.is_none_or(|(before, was)| before.abs_diff(taken) >= 64 * MIB || was != refused) {
            said = Some((taken, refused));
            tracing::info!(
                "the title's streaming pages: {} of {} MiB taken, the most so far {}{}",
                taken >> 20,
                limit >> 20,
                most >> 20,
                if refused {
                    "; an ask of its went past the limit and was refused"
                } else {
                    ""
                }
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_reads_as_written() {
        let asked = parse("watch, pages*0.8,8=4000 , 3 * 0.9, Pages=3200");
        assert!(asked.watch && asked.bad.is_empty());
        assert_eq!(
            asked.edits,
            [
                (Target::Pages, Op::Times(0.8)),
                (Target::Pool(8), Op::Mib(4000)),
                (Target::Pool(3), Op::Times(0.9)),
                (Target::Pages, Op::Mib(3200)),
            ]
        );
        // What is no edit is said, and leaves the rest.
        let asked = parse("0=5, 10*2, pages, pages=-1, pages*0, x*2, 5=1.5, 6*nan, 7=300");
        assert_eq!(asked.edits, [(Target::Pool(7), Op::Mib(300))]);
        assert_eq!(
            asked.bad,
            ["0=5", "10*2", "pages", "pages=-1", "pages*0", "x*2", "5=1.5", "6*nan"]
        );
        assert!(!asked.watch);
        assert_eq!(parse(""), Asked::default());
    }

    #[test]
    fn sizes_are_whole_mib_and_stay_near_the_titles_own() {
        let edits = parse("pages*0.8, 3*0.9, 8=4000, 1*0.1, 6*9, 2=500").edits;
        // 3,977 MiB times 0.8 is 3,181.6.
        assert_eq!(sized(&edits, Target::Pages, PAGES_S, PAGES_MOST), 3182 * MIB);
        let table = table_wanted(&edits);
        // 1,277 MiB times 0.9 is 1,149.3; pool 8 set; pool 1 not under a
        // quarter (1,162 / 4 = 290.5); pool 6 not over one and a half (258 * 1.5).
        assert_eq!(
            [table[3], table[8], table[1], table[6]],
            [1149 * MIB, 4000 * MIB, 290 * MIB, 387 * MIB]
        );
        // A pool the title does not have stays none; the others are its own.
        assert_eq!([table[2], table[4]], [0, 0]);
        assert_eq!([table[5], table[7], table[9]], [SERIES_S[5], SERIES_S[7], SERIES_S[9]]);
        // The total follows.
        assert_eq!(table[0], table[1..].iter().sum::<u64>());
        // The pages never reach 4 GiB, whatever is asked.
        let more = parse("pages*1.5").edits;
        assert_eq!(sized(&more, Target::Pages, PAGES_S, PAGES_MOST), 4095 * MIB);
        let set = parse("pages=9000").edits;
        assert_eq!(sized(&set, Target::Pages, PAGES_S, PAGES_MOST), 4095 * MIB);
        // Later edits work on what earlier ones left.
        let twice = parse("pages*0.9, pages*0.9").edits;
        assert_eq!(sized(&twice, Target::Pages, PAGES_S, PAGES_MOST), 3221 * MIB);
        // Nothing asked: the title's own, to the byte.
        assert_eq!(sized(&[], Target::Pages, PAGES_S, PAGES_MOST), PAGES_S);
        assert_eq!(table_wanted(&[]), SERIES_S);
    }

    /// What was read in the title's code: the table's total is the sum of
    /// its nine pools, and the sizes in MiB.
    #[test]
    fn the_series_s_numbers_are_as_read() {
        assert_eq!(SERIES_S[0], SERIES_S[1..].iter().sum::<u64>());
        assert_eq!(
            SERIES_S.map(|bytes| bytes >> 20),
            [8572, 1162, 0, 1277, 0, 194, 258, 568, 4722, 391]
        );
        assert_eq!(PAGES_S >> 20, 3977);
        assert_eq!(PAGES_S % (64 << 10), 0);
    }

    /// The four bytes written are the Series S's size in the instruction
    /// compared, and the addresses the compared instructions name are the
    /// ones read.
    #[test]
    fn the_places_are_the_ones_the_code_names() {
        let at = PAGES_AT - PAGES_PICK.rva;
        assert_eq!(PAGES_PICK.bytes[at - 2..at], [0x41, 0xB9]);
        assert_eq!(PAGES_PICK.bytes[at..at + 4], (PAGES_S as u32).to_le_bytes());
        // An instruction's four displacement bytes at `at` of a site, the
        // instruction ending at `end`: the address it names.
        let named = |site: &Site, at: usize, end: usize| {
            let d = i32::from_le_bytes([
                site.bytes[at],
                site.bytes[at + 1],
                site.bytes[at + 2],
                site.bytes[at + 3],
            ]);
            (site.rva + end).wrapping_add_signed(d as isize)
        };
        assert_eq!(named(&PAGES_STORE, 3, 7), LIMIT);
        assert_eq!(named(&PAGES_ASK, 3, 7), IN_USE);
        assert_eq!(named(&PAGES_ASK, 10, 14), LIMIT);
        assert_eq!(named(&PAGES_ASK, 22, 26), IN_USE);
        assert_eq!(named(&PAGES_ASK, 29, 33), MOST);
        assert_eq!(named(&TABLE_PICK, 3, 7), TABLE);
    }
}
