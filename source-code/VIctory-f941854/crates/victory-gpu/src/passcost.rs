//! What each program costs a frame (`VICTORY_PASS_COST=1`, diagnostics): per
//! program name, the draws and dispatches recorded with it, the time our
//! threads spend translating them (from a draw's entry in `draw.rs` to its
//! return, binding and tables included), and with `VICTORY_GPU_TIMING` (and
//! `VICTORY_D3D12_DRED` for the commands' notes) their time on the card. One
//! line a second with the top 25 by translation and the top 25 by card time,
//! for choosing what to skip or run at half rate.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

/// Whether the cost by program is gathered (`VICTORY_PASS_COST=1`).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_PASS_COST"))
}

/// Program names by shader hash (as logged), filled as shaders are made.
static NAMES: Mutex<Option<HashMap<String, String>>> = Mutex::new(None);

/// A shader of hash `hash` has the name `name` (or none).
pub(crate) fn named(hash: &str, name: Option<&str>) {
    if !on() {
        return;
    }
    let mut names = NAMES.lock().unwrap_or_else(|e| e.into_inner());
    names.get_or_insert_with(HashMap::new).insert(hash.to_owned(), name.unwrap_or("-").to_owned());
}

/// What a program is summed under, from its stages (stage, hash): the pixel
/// program's name, else the compute's, the mesh's, the vertex's, with the
/// hash after it (names repeat across variants).
pub(crate) fn label<'a>(stages: impl Iterator<Item = (&'a str, &'a str)>) -> String {
    let stages: Vec<(&str, &str)> = stages.collect();
    let pick = ["pixel", "compute", "mesh", "vertex"]
        .iter()
        .find_map(|want| stages.iter().find(|s| s.0 == *want))
        .or(stages.first());
    let Some(&(stage, hash)) = pick else {
        return "(no program)".to_owned();
    };
    let names = NAMES.lock().unwrap_or_else(|e| e.into_inner());
    let name = names.as_ref().and_then(|n| n.get(hash)).map_or("-", String::as_str);
    // A pixel program without a name says little: then the vertex or mesh
    // program's name too.
    if name == "-" && stage == "pixel" {
        if let Some(other) = stages.iter().find(|s| s.0 != "pixel") {
            let other_name = names.as_ref().and_then(|n| n.get(other.1)).map_or("-", String::as_str);
            return format!("{other_name} ({} {}, pixel {hash})", other.0, other.1);
        }
    }
    format!("{name} ({stage} {hash})")
}

/// Per label: commands, translation microseconds, card microseconds, card commands timed.
type Sums = HashMap<String, [u64; 4]>;

static SUMS: Mutex<Option<Sums>> = Mutex::new(None);

/// A thread's sums by title pipeline (commands, nanoseconds), and its labels.
struct Local {
    by: HashMap<usize, [u64; 2]>,
    labels: HashMap<usize, String>,
    since: Instant,
}

thread_local! {
    static LOCAL: RefCell<Option<Local>> = const { RefCell::new(None) };
}

/// Sums a translated command's time on drop (`Span::new` at a draw's entry).
pub(crate) struct Span {
    pipeline: usize,
    started: Option<Instant>,
}

impl Span {
    pub(crate) fn new(pipeline: usize) -> Self {
        Span { pipeline, started: on().then(Instant::now) }
    }
}

impl Drop for Span {
    fn drop(&mut self) {
        let Some(started) = self.started else {
            return;
        };
        let ns = started.elapsed().as_nanos() as u64;
        let pipeline = self.pipeline;
        LOCAL.with(|l| {
            let mut l = l.borrow_mut();
            let l = l.get_or_insert_with(|| Local { by: HashMap::new(), labels: HashMap::new(), since: Instant::now() });
            // Labelled while the pipeline is surely alive (it is being
            // drawn with); its address may be reused after the title
            // releases it, so the labels go with each hand-over.
            if !l.labels.contains_key(&pipeline) {
                l.labels.insert(pipeline, crate::pipeline::cost_label(pipeline));
            }
            let e = l.by.entry(pipeline).or_insert([0, 0]);
            e[0] += 1;
            e[1] += ns;
            // To the shared sums a few times a second.
            if l.since.elapsed().as_millis() >= 200 {
                let by = std::mem::take(&mut l.by);
                let labels = std::mem::take(&mut l.labels);
                let mut sums = SUMS.lock().unwrap_or_else(|e| e.into_inner());
                let sums = sums.get_or_insert_with(HashMap::new);
                for (p, [n, ns]) in by {
                    let label = labels.get(&p).cloned().unwrap_or_else(|| "(unlabelled)".to_owned());
                    let s = sums.entry(label).or_insert([0; 4]);
                    s[0] += n;
                    s[1] += ns / 1000;
                }
                l.since = Instant::now();
            }
        });
    }
}

/// A command took `ms` on the card (timing run); `op` is its note, the
/// pipeline in brackets (`[compute 0123..., ...]`).
pub(crate) fn card(op: &str, ms: f64) {
    if !on() {
        return;
    }
    let head = op.split(" | ").next().unwrap_or(op);
    let (Some(a), Some(b)) = (head.find('['), head.find(']')) else {
        return;
    };
    if a >= b {
        return;
    }
    let inner = &head[a + 1..b];
    let stages: Vec<(&str, &str)> = inner
        .split(',')
        .filter_map(|part| {
            let mut words = part.split_whitespace();
            Some((words.next()?, words.next()?))
        })
        .collect();
    let label = label(stages.into_iter());
    let mut sums = SUMS.lock().unwrap_or_else(|e| e.into_inner());
    let s = sums.get_or_insert_with(HashMap::new).entry(label).or_insert([0; 4]);
    s[2] += (ms * 1e3) as u64;
    s[3] += 1;
}

/// What a program draws, roughly, by the words of its name (the title's
/// own names, `VICTORY_PASS_COST`'s labels): the first kind whose word is in
/// it. Programs of many kinds of objects (`PS_DeferredTextured`: buildings,
/// props and parts of cars alike) count as generic surfaces; a vehicle's own
/// programs say `Vehicle`.
fn kind(label: &str) -> &'static str {
    // The order matters: a ray-traced shadow is ray tracing, a character's
    // shadow a character's, a far shadow far.
    const KINDS: [(&str, &[&str]); 22] = [
        ("vehicles", &["Vehicle", "Tyre", "Tire", "Wheel"]),
        ("characters", &["Ped", "Hair", "Skin", "Cloth", "Strand"]),
        ("grass and trails", &["Grass", "TrailMap"]),
        ("trees and plants", &["Tree", "Foliage", "Leaf", "Leaves", "Plant", "Bush"]),
        ("far things", &["Imposter", "Distant", "SLOD", "Slod", "Octa", "FarOnly"]),
        ("ray tracing", &["Raytrac", "RayBin", "RayBudget", "TraceRays", "TraceShadowRays", "BVH", "RayPrePass", "RayMiss", "Ray_", "RayTile", "RayCount", "RayCoord", "Raymarch"]),
        ("bounce light and probes", &["Irradiance", "Probe", "Radiance", "Ambient", "Diffusion", "Voxel"]),
        ("shadows", &["Shadow"]),
        ("water", &["Water", "Ocean", "River", "Wave", "Caustic", "Refraction"]),
        ("weather and wetness", &["Weather", "Wet", "Rain", "Snow", "Puddle"]),
        ("sky, fog and haze", &["Sky", "Cloud", "Fog", "Haze", "InScattering", "Volumetric", "Atmos", "Scatter"]),
        ("lights", &["Light"]),
        ("effects and decals", &["Particle", "Smoke", "Fire", "Decal", "Splash", "Spark", "Debris", "Timestep"]),
        ("neural network jobs", &["Operation", "MatMul", "Silu", "Technique"]),
        ("depth passes", &["Depth", "Prepass", "PrePass", "Pyramid"]),
        ("core surfaces from the visibility buffer", &["Resolve", "Material", "Binning", "Classify", "GBuffer", "VBuffer", "Tiled"]),
        ("post-processing", &["Blit", "Bloom", "Tonemap", "DOF", "Blur", "Exposure", "Histogram", "Sharpen", "FSR", "TAA", "Temporal", "LUT", "Grading", "Motion", "Boundary", "Upscale"]),
        ("cables and wires", &["Cable"]),
        ("video", &["Bink"]),
        ("generic surfaces", &["DeferredTextured", "Textured", "AlphaClip"]),
        ("culling", &["Cull", "Batch"]),
        ("copies and clears", &["Copy", "Clear", "Zero", "Fill", "Reset", "Init"]),
    ];
    if label.starts_with("- (") || label.starts_with('(') {
        return "unnamed";
    }
    KINDS.iter().find(|(_, words)| words.iter().any(|w| label.contains(w))).map_or("other named", |k| k.0)
}

/// The line: per frame over the `frames` since the last.
pub(crate) fn log(frames: f64) {
    if !on() {
        return;
    }
    let frames = frames.max(1.0);
    let sums = SUMS.lock().unwrap_or_else(|e| e.into_inner()).take();
    let rows: Vec<(String, [u64; 4])> = sums.into_iter().flatten().collect();
    if rows.is_empty() {
        return;
    }
    let all = rows.iter().fold([0u64; 4], |mut t, r| {
        (0..4).for_each(|i| t[i] += r.1[i]);
        t
    });
    let per = |v: u64| v as f64 / frames;
    tracing::info!(
        "pass cost (VICTORY_PASS_COST), per frame over {frames:.0}: {:.0} commands, {:.2} ms translating, {:.2} ms on \
         the card in {:.0} timed commands, {} programs",
        per(all[0]),
        per(all[1]) / 1e3,
        per(all[2]) / 1e3,
        per(all[3]),
        rows.len()
    );
    // Every program by what its name says it draws (the top 25 below were
    // 15% of the translating in the streets: a car's paint, glass, tyres
    // and lights are each small, and never among them).
    let mut kinds: Vec<(&str, [u64; 2])> = Vec::new();
    for r in &rows {
        let k = kind(&r.0);
        match kinds.iter_mut().find(|e| e.0 == k) {
            Some(e) => {
                e.1[0] += r.1[0];
                e.1[1] += r.1[1];
            }
            None => kinds.push((k, [r.1[0], r.1[1]])),
        }
    }
    kinds.sort_by_key(|e| std::cmp::Reverse(e.1[1]));
    let said: Vec<String> =
        kinds.iter().map(|(k, [n, us])| format!("{k} {:.1} ms ({:.0} commands)", per(*us) / 1e3, per(*n))).collect();
    tracing::info!("pass cost by kind, per frame, every program by its name: {}", said.join(", "));
    let line = |what: &str, i: usize, r: &(String, [u64; 4])| {
        tracing::info!(
            "pass cost by {what}: {:.1} commands, {:.0} us translating, {:.0} us on the card ({:.1} timed): {}",
            per(r.1[0]),
            per(r.1[1]),
            per(r.1[2]),
            per(r.1[3]),
            r.0
        );
        let _ = i;
    };
    let mut by_cpu = rows.clone();
    by_cpu.sort_by_key(|r| std::cmp::Reverse(r.1[1]));
    for (i, r) in by_cpu.iter().take(25).enumerate() {
        line("translation", i, r);
    }
    if all[2] > 0 {
        let mut by_card = rows;
        by_card.sort_by_key(|r| std::cmp::Reverse(r.1[2]));
        for (i, r) in by_card.iter().take(25).enumerate() {
            line("card", i, r);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::kind;

    /// Labels as the reports print them sort into kinds by the first word that matches.
    #[test]
    fn programs_sort_into_kinds_by_their_names() {
        assert_eq!(kind("PS_VehicleLiveryOffOnlyDeferred_NoDeform_1a2b3c4d_Wrapped (pixel 0123)"), "vehicles");
        assert_eq!(kind("PS_DeferredPedTexturedNC_098f3f41_Wrapped (pixel 4ad6)"), "characters");
        assert_eq!(kind("CS_PedStandardSkinning_0 (compute 99)"), "characters");
        assert_eq!(kind("CS_Tree_BatchCull_ImposterOnly (compute 1)"), "trees and plants");
        assert_eq!(kind("MS_VS_CascadeShadows_draw_f6ce4799_Wrapped (mesh db87)"), "shadows");
        assert_eq!(kind("PS_DeferredTextured_c5fd36bb_Wrapped (pixel 43e2)"), "generic surfaces");
        assert_eq!(kind("CS_Prop_BatchCull_c47eb2b0_Wrapped (compute 17af)"), "culling");
        assert_eq!(kind("- (mesh 4adfa13bea1c556a)"), "unnamed");
        assert_eq!(kind("PS_BinkNoAlpha_e9aa19fd_Wrapped (pixel 3bfe)"), "video");
        assert_eq!(kind("CS_RaytraceShadows_Mixed_1a2b3c4d_Wrapped (compute 77)"), "ray tracing");
        assert_eq!(kind("CS_ScreenProbes_TraceRays_BVH_Mixed_ShaderBinning_0a0b0c0d_Wrapped (compute 78)"), "ray tracing");
        assert_eq!(kind("CS_ScreenProbes_TemporalResolve_1f2e3d4c_Wrapped (compute 79)"), "bounce light and probes");
        assert_eq!(kind("PS_TiledWeathering_SpecialFeaturesEnabled_5a5a5a5a_Wrapped (pixel 7a)"), "weather and wetness");
        assert_eq!(kind("CS_SomethingNew_12345678_Wrapped (compute 7b)"), "other named");
    }
}
