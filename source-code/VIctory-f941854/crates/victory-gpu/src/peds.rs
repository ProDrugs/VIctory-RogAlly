//! Less work for the title's characters (`VICTORY_PEDS`, diagnostics).
//!
//! Characters cost the replay thread much of its frame in command
//! translation: one skinning dispatch, one depth draw and one surface draw
//! a character, each binding the title's large view tables. The switch
//! takes part of that away by the programs' names, with no knowledge of the
//! title beyond them:
//!
//! - `shadows`: the position-only skinning (`CS_PosOnlyLodSkinning*`) and
//!   the draws of skinned characters into the lights' shadow maps
//!   (`MS_VS_LinearDepthPreSkin*`) are left out: characters cast no shadow
//!   from street lamps and car lights (the sun's shadows are other draws).
//! - `half`: the full skinning (`CS_PedStandardSkinning*`, and the
//!   position-only one when `shadows` is not given) runs in one title
//!   frame of `VICTORY_PEDS_EVERY` (2); between, every pass draws the pose
//!   it wrote last. Its output stays in the title's two skinned-vertex
//!   buffers, the same resources the whole run, so the reuse reads what
//!   the last run wrote, if the title keeps each character at its place in
//!   them (to be seen in a run: a character torn or in another's pose).
//! - `spread`: as `half`, but each frame skins every other character (by
//!   its dispatch's order in the frame), so the saving is the same every
//!   frame instead of every other one.
//!
//! On and off while the title runs: `VICTORY_AB=<s>,VICTORY_PEDS` (all of it), or
//! `VICTORY_AB=<s>,VICTORY_PEDS_RATE` (the rate alone, `shadows` kept).

#[cfg(all(windows, feature = "diagnostics"))]
use std::sync::OnceLock;
#[cfg(all(windows, feature = "diagnostics"))]
use std::sync::atomic::{AtomicU64, Ordering};

/// Not a character program.
pub(crate) const NONE: u8 = 0;
/// The full skinning of characters.
pub(crate) const SKIN: u8 = 1;
/// The position-only skinning, for the lights' shadow maps.
pub(crate) const SHADOW_SKIN: u8 = 2;
/// A draw of skinned characters into a light's shadow map.
pub(crate) const SHADOW_DRAW: u8 = 3;

/// The character work a program named `name` is ([`NONE`], [`SKIN`],
/// [`SHADOW_SKIN`] or [`SHADOW_DRAW`]).
pub(crate) fn kind(name: &str) -> u8 {
    if name.starts_with("CS_PedStandardSkinning") {
        SKIN
    } else if name.starts_with("CS_PosOnlyLodSkinning") {
        SHADOW_SKIN
    } else if name.starts_with("MS_VS_LinearDepthPreSkin") {
        SHADOW_DRAW
    } else {
        NONE
    }
}

/// What `VICTORY_PEDS` asks for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Asked {
    pub(crate) shadows: bool,
    /// 0 every frame, 1 `half`, 2 `spread`.
    pub(crate) rate: u8,
}

/// `value` of `VICTORY_PEDS` (words, comma-separated, any case).
pub(crate) fn parse(value: &str) -> Asked {
    let mut asked = Asked::default();
    for word in value.split(',').map(|w| w.trim().to_ascii_lowercase()) {
        match word.as_str() {
            "shadows" => asked.shadows = true,
            "half" => asked.rate = 1,
            "spread" => asked.rate = 2,
            _ => {}
        }
    }
    asked
}

/// Whether work of `kind` is left out now. `order` is the place of a
/// skinning dispatch among those of its frame (for `spread`), `frame` the
/// title frame, `every` one run in that many frames.
pub(crate) fn rests(asked: Asked, kind: u8, frame: u64, order: u64, every: u64) -> bool {
    match kind {
        SHADOW_SKIN | SHADOW_DRAW if asked.shadows => true,
        SKIN | SHADOW_SKIN => match asked.rate {
            1 => !frame.is_multiple_of(every),
            2 => !(frame + order).is_multiple_of(every),
            _ => false,
        },
        _ => false,
    }
}

#[cfg(all(windows, feature = "diagnostics"))]
fn asked() -> Asked {
    static ASKED: OnceLock<Asked> = OnceLock::new();
    *ASKED.get_or_init(|| {
        let value = std::env::var("VICTORY_PEDS").unwrap_or_default();
        let asked = parse(&value);
        if asked != Asked::default() {
            tracing::info!(value, ?asked, every = every(), "character work cut (VICTORY_PEDS)");
        }
        asked
    })
}

#[cfg(all(windows, feature = "diagnostics"))]
fn every() -> u64 {
    static EVERY: OnceLock<u64> = OnceLock::new();
    *EVERY.get_or_init(|| {
        std::env::var("VICTORY_PEDS_EVERY").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(2).max(1)
    })
}

/// Skinning dispatches of the frame so far (low 32 bits) and the frame
/// they count in (the rest), for `spread`.
#[cfg(all(windows, feature = "diagnostics"))]
static ORDER: AtomicU64 = AtomicU64::new(0);

/// Left out since the last line: skinning dispatches, shadow skinning
/// dispatches, shadow draws, and character work seen.
#[cfg(all(windows, feature = "diagnostics"))]
static LEFT: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// The place of this skinning dispatch among those of `frame`.
#[cfg(all(windows, feature = "diagnostics"))]
fn order(frame: u64) -> u64 {
    let stamp = frame & 0xffff_ffff;
    let mut now = ORDER.load(Ordering::Relaxed);
    loop {
        let next = if now >> 32 == stamp { now + 1 } else { stamp << 32 | 1 };
        match ORDER.compare_exchange_weak(now, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return (next & 0xffff_ffff) - 1,
            Err(seen) => now = seen,
        }
    }
}

/// Whether a draw or dispatch with programs of these kinds is left out
/// (counted).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn left_out(kinds: impl Iterator<Item = u8>) -> bool {
    let Some(kind) = kinds.into_iter().find(|&k| k != NONE) else {
        return false;
    };
    let mut asked = asked();
    if asked == Asked::default() || crate::ab::pick("VICTORY_PEDS") == Some(false) {
        return false;
    }
    // `VICTORY_AB=<s>,VICTORY_PEDS_RATE`: the skinning's rate (`half`,
    // `spread`) on and off alone; what else is asked (`shadows`) stays in
    // every phase (x256 switched it all, and its off phases had no cut).
    if crate::ab::pick("VICTORY_PEDS_RATE") == Some(false) {
        asked.rate = 0;
    }
    LEFT[3].fetch_add(1, Ordering::Relaxed);
    let frame = crate::frame::current();
    let order = if asked.rate == 2 && kind != SHADOW_DRAW { order(frame) } else { 0 };
    let out = rests(asked, kind, frame, order, every());
    if out {
        let slot = match kind {
            SKIN => 0,
            SHADOW_SKIN => 1,
            _ => 2,
        };
        LEFT[slot].fetch_add(1, Ordering::Relaxed);
    }
    out
}

/// The line each second (`frames` in it).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn line(frames: f64) {
    if asked() == Asked::default() {
        return;
    }
    let [skin, shadow_skin, shadow_draws, seen] = [0, 1, 2, 3].map(|i| LEFT[i].swap(0, Ordering::Relaxed));
    let frames = frames.max(1.0);
    tracing::info!(
        "character work left out this second (VICTORY_PEDS): {skin} skinning dispatches, {shadow_skin} shadow skinning dispatches, {shadow_draws} shadow draws, of {seen} (per frame {:.0}, {:.0}, {:.0} of {:.0})",
        skin as f64 / frames,
        shadow_skin as f64 / frames,
        shadow_draws as f64 / frames,
        seen as f64 / frames
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kinds_by_name() {
        assert_eq!(kind("CS_PedStandardSkinning_8_15f19d85_Wrapped"), SKIN);
        assert_eq!(kind("CS_PosOnlyLodSkinningSecmo_f1f31b8d_Wrapped"), SHADOW_SKIN);
        assert_eq!(kind("MS_VS_LinearDepthPreSkin_3f6e7b2b_Wrapped"), SHADOW_DRAW);
        // The screen's own character draws stay.
        assert_eq!(kind("MS_VS_PedTransformPreSkinD_PositionOnly_80bda104_Wrapped"), NONE);
        assert_eq!(kind("PS_DeferredPedTexturedNC_6a40bffd_Wrapped"), NONE);
        assert_eq!(kind("CS_HitDetectionPreSkin_a3ca385e_Wrapped"), NONE);
    }

    #[test]
    fn words() {
        assert_eq!(parse(""), Asked::default());
        assert_eq!(parse(" Shadows , half"), Asked { shadows: true, rate: 1 });
        assert_eq!(parse("spread,x"), Asked { shadows: false, rate: 2 });
    }

    #[test]
    fn which_frames_rest() {
        let half = Asked { shadows: false, rate: 1 };
        let ran: Vec<bool> = (0..4).map(|f| !rests(half, SKIN, f, 0, 2)).collect();
        assert_eq!(ran, [true, false, true, false]);
        // Without `shadows` the shadow skinning rests with the rest.
        assert!(rests(half, SHADOW_SKIN, 1, 0, 2));
        assert!(!rests(half, SHADOW_DRAW, 1, 0, 2));
        // With it, the shadow work never runs, the full skinning still does.
        let both = Asked { shadows: true, rate: 1 };
        assert!(rests(both, SHADOW_SKIN, 0, 0, 2) && rests(both, SHADOW_DRAW, 0, 0, 2));
        assert!(!rests(both, SKIN, 0, 0, 2));
        // `spread`: half the dispatches of each frame, the others the next.
        let spread = Asked { shadows: false, rate: 2 };
        for frame in 0..3 {
            let run = (0..10).filter(|&o| !rests(spread, SKIN, frame, o, 2)).count();
            assert_eq!(run, 5);
            assert!((0..10).all(|o| rests(spread, SKIN, frame, o, 2) != rests(spread, SKIN, frame + 1, o, 2)));
        }
        assert!(!rests(Asked::default(), SKIN, 1, 1, 2));
    }
}
