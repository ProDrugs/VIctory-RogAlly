//! The longest step of the title's clocks (`VICTORY_STEP_MOST_MS`, off
//! without it): the title caps a frame's step of game time at 1/15 s, and
//! the two places in its code that load that cap are made to load a larger
//! one.
//!
//! What the title does (image offsets; `frame_rate`'s notes have the same
//! functions): +0x22264d0 takes the real time since the last frame from
//! `QueryPerformanceCounter` and hands it to each of its clocks
//! (+0x2226040, a clock at `rcx`, the time in `xmm1`, a scale in `xmm2`, and
//! in `r9b` whether the step is capped). A capped clock steps
//! `min(1/15 s, real time)`; the constant is at +0x6159ec0, loaded at
//! +0x2226045, and once more at +0x2226833 for a clock stepped where the
//! others stand. The clock most of the title reads, +0xabbef40
//! (milliseconds; 7,144 places name it), is a capped one. Two clocks are
//! not capped (+0x74fa558, +0xa943788): the title has real time too.
//!
//! Why it matters here: on the console a frame is 33.3 ms and the cap never
//! bites. On the Ally a frame in the city is 83 to 91 ms (x312 to x315), so
//! every frame moves game time 66.7 ms: game time runs at about three
//! quarters of real time, more slowly in heavy seconds. What the title
//! times by a capped clock is that much slower than what it times by real
//! time or by sound that is played; the owner's cutscenes have the voice
//! ahead of the mouth. With a cap above the frame's time, game time is
//! real time again.
//!
//! What it may cost: the title's simulation then steps by the whole frame
//! time, up to the cap asked for, which is more than it was built to step
//! by. So the cap asked for is one of a few, each a constant the title has
//! in its own data (the load is 8 bytes and keeps its form: only where it
//! reads from changes), and the default is the title's own.
//!
//! The constant itself is left alone: 65 places of the title's code read
//! it for other things.

use crate::frame_rate::Patched;
use crate::resolution::{Site, matches};

/// `vmovss xmm3, [1/15]` in the function that steps one clock (+0x2226040).
pub const STEP_MOST: Site = Site {
    at: 0x2226045,
    what: "the longest step of the title's clocks",
    bytes: &[0xc5, 0xfa, 0x10, 0x1d, 0x73, 0x3e, 0xf3, 0x03],
};

/// `vmovss xmm0, [1/15]` in +0x22264d0, for the clock at +0xa958358 where
/// it is stepped beside the others.
pub const STEP_MOST_ALONE: Site = Site {
    at: 0x2226833,
    what: "the longest step of the title's clock stepped apart",
    bytes: &[0xc5, 0xfa, 0x10, 0x05, 0x85, 0x36, 0xf3, 0x03],
};

/// Where the title keeps its own 1/15 (what both loads name).
pub const FIFTEENTH: usize = 0x6159ec0;

/// The caps that can be asked for, in milliseconds, each with a place in the
/// title's read-only data that holds it as a float (compared before it is
/// used): 0.1, 0.125, 0.2 and 0.25 s.
pub static STEPS: [(u32, Site); 4] = [
    (100, Site { at: 0x5fc7020, what: "the title's constant 0.1", bytes: &[0xcd, 0xcc, 0xcc, 0x3d] }),
    (125, Site { at: 0x615a6b8, what: "the title's constant 0.125", bytes: &[0x00, 0x00, 0x00, 0x3e] }),
    (200, Site { at: 0x6159f8c, what: "the title's constant 0.2", bytes: &[0xcd, 0xcc, 0x4c, 0x3e] }),
    (250, Site { at: 0x6159ca4, what: "the title's constant 0.25", bytes: &[0x00, 0x00, 0x80, 0x3e] }),
];

/// `VICTORY_STEP_MOST_MS=<ms>`: 100, 125, 200 or 250. `None` if unset or not
/// one of them (said why): the title's own 66.7 ms stays.
pub fn asked() -> Option<usize> {
    let spec = std::env::var("VICTORY_STEP_MOST_MS").ok()?;
    let which = parse(&spec);
    if which.is_none() {
        eprintln!("VIctory: VICTORY_STEP_MOST_MS={spec}: expected 100, 125, 200 or 250 (the title's own cap is 66.7 ms)");
    }
    which
}

/// The place in [`STEPS`] of a cap asked for.
pub fn parse(spec: &str) -> Option<usize> {
    let ms = spec.trim().parse::<u32>().ok()?;
    STEPS.iter().position(|(step, _)| *step == ms)
}

/// What goes at `site` (one of the two loads) to make it read the float at
/// image offset `constant`: the same load, another place.
pub fn code(site: &Site, constant: usize) -> Vec<u8> {
    let next = site.at + site.bytes.len();
    let mut c = site.bytes[..4].to_vec();
    c.extend(((constant as i64 - next as i64) as i32).to_le_bytes());
    c
}

/// Applies the switch; a line for each place in the log and on standard
/// output. Nothing without the switch.
///
/// # Safety
/// The image of `size` bytes at `base` stays mapped and no thread runs its
/// code yet.
#[cfg(windows)]
pub unsafe fn apply_asked(base: usize, size: usize) {
    let Some(which) = asked() else {
        return;
    };
    let (ms, constant) = (STEPS[which].0, &STEPS[which].1);
    // SAFETY: the caller's promise.
    let there = unsafe { matches(base, size, constant) };
    if there != Patched::Done {
        tracing::warn!(ms, constant = format_args!("{:#x}", constant.at), ?there, "the clocks' longest step: not changed, the title's data does not hold that value there (another build?)");
        println!("clock step: {ms} ms not set, the title's data does not hold it at title+{:#x}: {there:?}", constant.at);
        return;
    }
    for site in [&STEP_MOST, &STEP_MOST_ALONE] {
        // SAFETY: the caller's promise.
        let done = unsafe { crate::resolution::write(base, size, site, &code(site, constant.at)) };
        let offset = format!("{:#x}", site.at);
        match done {
            Patched::Done => {
                tracing::info!(site = %offset, what = site.what, ms, "clock step: patched (VICTORY_STEP_MOST_MS; the title's own is 66.7 ms)");
            }
            Patched::Differs => {
                tracing::warn!(site = %offset, what = site.what, "clock step: not patched, the title's bytes there are not the ones expected (another build?)");
            }
            Patched::Failed(why) => tracing::warn!(site = %offset, what = site.what, why, "clock step: not patched"),
        }
        println!("clock step: {} ({ms} ms) at title+{offset}: {done:?}", site.what);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The address a load names: its end and the 32 bits before it.
    fn named(site: &Site, c: &[u8]) -> i64 {
        (site.at + 8) as i64 + i64::from(i32::from_le_bytes(c[4..8].try_into().unwrap()))
    }

    /// Both loads name the title's 1/15 as they are, and the constant asked
    /// for once changed; the form of the load stays.
    #[test]
    fn the_loads_name_the_titles_cap_and_then_the_one_asked_for() {
        for site in [&STEP_MOST, &STEP_MOST_ALONE] {
            assert_eq!(site.bytes.len(), 8);
            assert_eq!(named(site, site.bytes), FIFTEENTH as i64);
            for (ms, constant) in &STEPS {
                let c = code(site, constant.at);
                assert_eq!(c.len(), 8, "{ms} ms");
                assert_eq!(c[..4], site.bytes[..4], "{ms} ms");
                assert_eq!(named(site, &c), constant.at as i64, "{ms} ms");
            }
        }
    }

    /// The constants are the floats their names say, and only the caps listed
    /// are taken.
    #[test]
    fn the_caps_are_the_listed_ones() {
        for (ms, constant) in &STEPS {
            let value = f32::from_le_bytes(constant.bytes.try_into().unwrap());
            assert_eq!((value * 1000.0).round() as u32, *ms);
        }
        assert_eq!(parse("100"), Some(0));
        assert_eq!(parse(" 125 "), Some(1));
        assert_eq!(parse("250"), Some(3));
        assert_eq!(parse("66"), None);
        assert_eq!(parse("0.1"), None);
    }
}
