//! A frame made between every two the title presents, at present time
//! (`VICTORY_INTERP=1`; off by default): colour-only motion between the
//! previous and the new frame (AMD FidelityFX Optical Flow, ported to
//! FXC), both warped halfway along it and averaged (afmf-linux's
//! synthesis), shown between the two real frames. The idea and the pacing
//! are afmf-linux's (a Vulkan layer that does this for Linux games, after
//! AMD's Fluid Motion Frames); the shaders and their notices are in
//! `interp/flow.hlsl`.
//!
//! Nothing of it runs on the title's threads but a copy. The host's
//! present ([`crate::host`]) records, in a list of ours, a copy of the scene
//! plane (and of the interface plane, if the title presents two) into a
//! history slot of ours ([`Slot`]), sends it straight to the host queue
//! ([`Interp::copy`], not through the host's submission and its lock),
//! signals our fence behind it on that queue and hands the slot to the
//! worker ([`Interp::hand`]), then returns: it never waits for the card, our
//! queues or a `Present`.
//!
//! - The worker ("victory-interp", [`Worker`]) records the flow and the
//!   synthesis into a list of our compute queue, which waits on the card for
//!   the copy (our fence on the host queue), and hands the frame on.
//! - The presenter ("victory-interp-present", [`Shower`]) owns the swap
//!   chain, which is made on a direct queue of ours (so its `Present`s queue
//!   behind nothing of the title's). For each frame it composes the generated
//!   frame with the interface over it into a back buffer and presents it,
//!   then, about half the last interval between the title's frames after
//!   the generated one is done on the card, the real frame the same way
//!   ([`Shower::show`]). Its queue waits on the card for the compute queue
//!   and for the copy; the interface is composed over both, never
//!   interpolated.
//!
//! Every slot, generated frame and list is used again only once the fence
//! of the last queue to read it has passed it; if none is free the frame
//! goes without (counted). Any failure (a shader, a queue, a resource) is
//! logged once and from then on only the real frames are shown. Each second
//! the presenter logs real and generated presents per second, our GPU time
//! for flow and synthesis per frame (timestamps), how long the host's
//! `Present` took for the title (and the longest of its parts), how long a
//! real frame took from the title's present to ours, and how far the
//! generated frames landed from midway between the real ones.
//!
//! Switches (only with `VICTORY_INTERP=1`; refused with `VICTORY_FRAMEGEN=1`):
//! - `VICTORY_INTERP_PACING=0`: the real frame right after the generated one
//!   instead of half a frame later.
//! - `VICTORY_INTERP_STATIC_SAD=<n>`: afmf-linux's `AFMF_STATIC_BLOCK_SAD`
//!   (128): a block within that of where it was (or of where the coarser
//!   level put it) skips its search; 0 searches every block.
//! - `VICTORY_INTERP_MAX_HOLD_MS=<n>` (50): the longest a real frame is held.
//! - `VICTORY_INTERP_STALL_MS=<n>` (250): a gap between the title's frames
//!   beyond which none is made between them.
//! - `VICTORY_INTERP_FALLBACK=repeat|blend`: where the flow is not believed
//!   (a cut, motion beyond [`MAX_MOTION`]) the previous frame, or both
//!   blended, instead of the current frame.
//! - `VICTORY_INTERP_OCCLUSION=0`: where the two warps disagree, the current
//!   pixel unmoved (afmf-linux's) instead of the side that saw the content.
//! - `VICTORY_INTERP_FLOW=full|half` (auto): the flow's resolution.
//! - `VICTORY_INTERP_LEVELS=<n>` (7 full, 5 half): pyramid levels searched.
//! - `VICTORY_INTERP_COPY=host`: the present's copy through the host's
//!   submission, as before.
//! - `VICTORY_INTERP_PROFILE=1`: our GPU time by stage.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, SyncSender, TrySendError};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Foundation::{HANDLE, S_OK, WAIT_OBJECT_0};
use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::{D3D_SHADER_MACRO, ID3DBlob};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::core::{Interface, PCSTR, s};

/// The passes, one per `PASS` value (`interp/flow.hlsl`).
const SOURCE: &str = include_str!("interp/flow.hlsl");

const PASS_CLEAR: usize = 0;
/// The luma and its pyramid, in one dispatch.
const PASS_LUMA: usize = 1;
const PASS_HISTOGRAM: usize = 3;
const PASS_DIVERGENCE: usize = 4;
const PASS_SEARCH: usize = 5;
const PASS_FILTER: usize = 6;
const PASS_SCALE: usize = 7;
const PASS_SYNTH: usize = 8;
const PASSES: usize = 9;
/// (Pass 2, the pyramid level by level, went into pass 1.)
const USED: [usize; 8] = [PASS_CLEAR, PASS_LUMA, PASS_HISTOGRAM, PASS_DIVERGENCE, PASS_SEARCH, PASS_FILTER, PASS_SCALE, PASS_SYNTH];

/// The detector's words (`SCD_WORDS` in the shader).
const SCD_WORDS: u32 = 4616;
/// Pyramid levels made (the luma pass makes all seven) and searched at full
/// flow resolution (afmf-linux's `auto` there: +-1016 pixels of reach).
const LEVELS: usize = 7;
/// Levels searched at half flow resolution (afmf-linux's `auto` there:
/// +-248 flow pixels, +-496 on screen, beyond [`MAX_MOTION`]; the sixth
/// level reached twice as far for a fifth more dispatches).
const HALF_LEVELS: usize = 5;

/// Levels searched at `scale` (1 full, 2 half): `VICTORY_INTERP_LEVELS=<n>`
/// (3 to 7) for both, else [`LEVELS`] and [`HALF_LEVELS`]. Each level
/// doubles the reach (+-8 pixels of its own); the coarse ones cost little
/// on the card but three dispatches and their barriers each.
fn levels_for(scale: u32) -> usize {
    static N: OnceLock<Option<usize>> = OnceLock::new();
    let asked = *N.get_or_init(|| switch("VICTORY_INTERP_LEVELS").and_then(|v| v.parse::<usize>().ok()).map(|n| n.clamp(3, LEVELS)));
    asked.unwrap_or(if scale > 1 { HALF_LEVELS } else { LEVELS })
}

/// Where the two warps disagree, the side that saw the content alone
/// (`VICTORY_INTERP_OCCLUSION=1`, the default) or the current pixel unmoved
/// (`=0`, afmf-linux's): `interp/flow.hlsl`, pass 8.
fn occlusion() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| switch("VICTORY_INTERP_OCCLUSION").as_deref() != Some("0"))
}
/// The smallest frame side the pyramid works on (afmf-linux's).
const MIN_EXTENT: u32 = 128;
/// Motion beyond which the flow is not believed, in pixels on screen.
/// afmf-linux's 128 is half its reach at half resolution with five levels;
/// ours reaches four times as far, and at 10-15 frames a second a camera turn
/// moves 150-300 pixels a frame (beyond 128 it fell back to a blend: a
/// doubled picture on fast turns).
const MAX_MOTION: f32 = 256.0;
/// History slots: the frame being copied, the one being shown and the one
/// before it, which the flow reads.
const SLOTS: usize = 3;
/// Generated frames: one being made while one is shown.
const GENERATED: usize = 2;
/// Our compute lists (and their timestamps and per-frame descriptors).
const LISTS: usize = 4;
/// The presenter's lists (and the composer's descriptors).
const SHOW_LISTS: usize = 8;
/// Descriptors per table: 2 shader resource views, then 8 unordered.
const TABLE: u32 = 10;
const TABLES: u32 = 64;
/// The longest any of our threads waits for one of our fences.
const PATIENCE_MS: u32 = 2000;
/// A slot, generated frame or list not to be used before its fence passes.
const HELD: u64 = u64::MAX;

/// Whether frames are generated (`VICTORY_INTERP=1`), unless frame
/// generation (`VICTORY_FRAMEGEN=1`) is asked for too: then it is refused,
/// said once.
pub(crate) fn wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = switch("VICTORY_INTERP").as_deref() == Some("1");
        if on && switch("VICTORY_FRAMEGEN").as_deref() == Some("1") {
            tracing::warn!(
                "VICTORY_INTERP=1 is refused with VICTORY_FRAMEGEN=1 (two frame generators on one swap chain): no frames interpolated by ours"
            );
            return false;
        }
        on
    })
}

fn switch(name: &str) -> Option<String> {
    std::env::var(name).ok().map(|v| v.trim().to_owned()).filter(|v| !v.is_empty())
}

fn pacing() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| switch("VICTORY_INTERP_PACING").as_deref() != Some("0"))
}

/// The longest a real frame is held for its generated one to land midway
/// (`VICTORY_INTERP_MAX_HOLD_MS`, 50: half of a 10 fps frame).
fn max_hold() -> Duration {
    static MS: OnceLock<u64> = OnceLock::new();
    Duration::from_millis(*MS.get_or_init(|| switch("VICTORY_INTERP_MAX_HOLD_MS").and_then(|v| v.parse().ok()).unwrap_or(50)))
}

fn static_sad() -> u32 {
    static N: OnceLock<u32> = OnceLock::new();
    *N.get_or_init(|| switch("VICTORY_INTERP_STATIC_SAD").and_then(|v| v.parse().ok()).unwrap_or(128))
}

/// What is shown where the flow is not believed (a cut, motion beyond
/// [`MAX_MOTION`]), as the synthesis takes it: `VICTORY_INTERP_FALLBACK=`
/// `repeat` (0) the previous frame, `blend` (1) both frames mixed (the
/// default before: a doubled picture on fast turns), `current` (2, the
/// default) the new frame unmoved.
fn fallback() -> u32 {
    static N: OnceLock<u32> = OnceLock::new();
    *N.get_or_init(|| match switch("VICTORY_INTERP_FALLBACK").as_deref() {
        Some("repeat") => 0,
        Some("blend") => 1,
        _ => 2,
    })
}

/// The flow's resolution: `VICTORY_INTERP_FLOW=full` (8-pixel blocks),
/// `half` (afmf-linux's performance mode: 16-pixel blocks, about a third of
/// the search's cost), or `auto` (the default): full, and half while our GPU
/// time stays above [`TO_HALF_NS`] (busy scenes), back below [`TO_FULL_NS`].
#[derive(Clone, Copy, PartialEq, Debug)]
enum FlowMode {
    Full,
    Half,
    Auto,
}

fn flow_mode() -> FlowMode {
    static M: OnceLock<FlowMode> = OnceLock::new();
    *M.get_or_init(|| match switch("VICTORY_INTERP_FLOW").as_deref() {
        Some("full") => FlowMode::Full,
        Some("half") => FlowMode::Half,
        _ => FlowMode::Auto,
    })
}

/// Our GPU time per frame (averaged) above which auto mode goes to half
/// resolution, and below which (at half) it goes back.
const TO_HALF_NS: f64 = 1.8e6;
const TO_FULL_NS: f64 = 0.6e6;
/// The least time between two such changes (each costs a frame without).
const MODE_HOLD: Duration = Duration::from_secs(5);

/// `VICTORY_INTERP_PROFILE=1`: a timestamp after every dispatch, and the
/// second's line says where our GPU time went (they cost GPU time
/// themselves: the totals are higher with it).
fn profile() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| switch("VICTORY_INTERP_PROFILE").as_deref() == Some("1"))
}

/// A gap between two of the title's frames beyond which no frame is made
/// between them (a load stall: the frame before is stale, and a frame
/// midway would show a long-gone moment after the new one is ready):
/// `VICTORY_INTERP_STALL_MS`, 250 (the title's slowest frames in game are
/// about 100 ms).
fn stall() -> Duration {
    static MS: OnceLock<u64> = OnceLock::new();
    Duration::from_millis(*MS.get_or_init(|| switch("VICTORY_INTERP_STALL_MS").and_then(|v| v.parse().ok()).unwrap_or(250)))
}

/// Counted since the last line (`line`), all threads.
struct Stats {
    /// Frames the title presented and we took (handed to the worker).
    handed: AtomicU64,
    /// Frames the title presented that we let go: no free slot, or the
    /// worker had two waiting.
    dropped: AtomicU64,
    /// The host's `Present` for the title: microseconds summed, calls, the
    /// longest.
    call_us: AtomicU64,
    calls: AtomicU64,
    call_max_us: AtomicU64,
    /// Presents of real and of generated frames that the swap chain took.
    real: AtomicU64,
    generated: AtomicU64,
    /// Frames the presenter skipped, being behind (a newer one waited).
    skipped: AtomicU64,
    /// Real frames shown without one generated before them.
    without: AtomicU64,
    /// Our compute lists' time on the card (nanoseconds) and how many were
    /// timed.
    gpu_ns: AtomicU64,
    gpu_n: AtomicU64,
    /// Frames made without one between them and the frame before, that
    /// came after a stall ([`stall`]).
    stale: AtomicU64,
    /// Real frames from their coming (the host's present) to their
    /// `Present` by ours: microseconds summed, frames, the longest.
    latency_us: AtomicU64,
    latency_n: AtomicU64,
    latency_max_us: AtomicU64,
    /// How far a generated frame's `Present` was from midway between the
    /// real ones' around it: microseconds summed (absolute), frames, the
    /// largest; and of them, by how much the generated frames were late
    /// rather than early (signed sum, offset by 2^40 to stay positive).
    pace_us: AtomicU64,
    pace_n: AtomicU64,
    pace_max_us: AtomicU64,
    pace_signed: AtomicU64,
    /// The parts of the host's present for the title, the longest of each:
    /// the slot, the copy recorded and sent, the hand-over.
    part_max_us: [AtomicU64; 3],
    /// Frames whose copy went the host's way ([`direct_copy`]).
    host_copies: AtomicU64,
    /// Generated frames not shown: the next real frame came before they
    /// were done on the card.
    late: AtomicU64,
}

/// Offset of [`Stats::pace_signed`].
const SIGNED: u64 = 1 << 40;

static STATS: Stats = Stats {
    handed: AtomicU64::new(0),
    dropped: AtomicU64::new(0),
    call_us: AtomicU64::new(0),
    calls: AtomicU64::new(0),
    call_max_us: AtomicU64::new(0),
    real: AtomicU64::new(0),
    generated: AtomicU64::new(0),
    skipped: AtomicU64::new(0),
    without: AtomicU64::new(0),
    gpu_ns: AtomicU64::new(0),
    gpu_n: AtomicU64::new(0),
    stale: AtomicU64::new(0),
    latency_us: AtomicU64::new(0),
    latency_n: AtomicU64::new(0),
    latency_max_us: AtomicU64::new(0),
    pace_us: AtomicU64::new(0),
    pace_n: AtomicU64::new(0),
    pace_max_us: AtomicU64::new(0),
    pace_signed: AtomicU64::new(SIGNED),
    part_max_us: [const { AtomicU64::new(0) }; 3],
    host_copies: AtomicU64::new(0),
    late: AtomicU64::new(0),
};

/// The longest of the host present's parts ([`Stats::part_max_us`]).
pub(crate) fn part(i: usize, since: Instant) {
    STATS.part_max_us[i].fetch_max(since.elapsed().as_micros() as u64, Ordering::Relaxed);
}

/// Set once generation failed: only real frames from then on.
static FAILED: AtomicBool = AtomicBool::new(false);

/// Logs `what` once and turns generation off.
fn fail(what: std::fmt::Arguments) {
    if !FAILED.swap(true, Ordering::AcqRel) {
        tracing::warn!("frame interpolation (VICTORY_INTERP) is off from here on, real frames only: {what}");
    }
}

/// How long the host's `Present` took for the title, from `began`.
pub(crate) fn called(began: Instant) {
    let us = began.elapsed().as_micros() as u64;
    STATS.call_us.fetch_add(us, Ordering::Relaxed);
    STATS.calls.fetch_add(1, Ordering::Relaxed);
    STATS.call_max_us.fetch_max(us, Ordering::Relaxed);
}

/// The line of the last second (the presenter's thread makes it).
fn line(seconds: f64) {
    let take = |a: &AtomicU64| a.swap(0, Ordering::Relaxed);
    let [handed, dropped, real, generated, skipped, without] =
        [&STATS.handed, &STATS.dropped, &STATS.real, &STATS.generated, &STATS.skipped, &STATS.without].map(take);
    let (gpu_ns, gpu_n) = (take(&STATS.gpu_ns), take(&STATS.gpu_n));
    let (call_us, calls, call_max) = (take(&STATS.call_us), take(&STATS.calls), take(&STATS.call_max_us));
    let stale = take(&STATS.stale);
    let (latency_us, latency_n, latency_max) = (take(&STATS.latency_us), take(&STATS.latency_n), take(&STATS.latency_max_us));
    let (pace_us, pace_n, pace_max) = (take(&STATS.pace_us), take(&STATS.pace_n), take(&STATS.pace_max_us));
    let pace_signed = STATS.pace_signed.swap(SIGNED, Ordering::Relaxed) as i64 - SIGNED as i64;
    let parts = STATS.part_max_us.each_ref().map(take);
    let (host_copies, late) = (take(&STATS.host_copies), take(&STATS.late));
    let per_second = |n: u64| n as f64 / seconds;
    let mean_ms = |sum: u64, n: u64| if n > 0 { sum as f64 / 1e3 / n as f64 } else { 0.0 };
    tracing::info!(
        "frame interpolation (VICTORY_INTERP): {:.1} real and {:.1} generated presents a second; our GPU time for flow and synthesis {:.2} ms a frame ({gpu_n} timed); the host's Present for the title {:.2} ms on average, {:.2} at most (the longest parts: slot {:.2}, copy recorded and sent {:.2}, hand-over {:.2}; {host_copies} copies the host's way); a real frame from the title to its present {:.1} ms on average, {:.1} at most; generated frames {:.1} ms from midway on average ({:+.1} late), {:.1} at most ({pace_n} paced, {late} not done on the card in time); the title presented {:.1} a second, {dropped} let go (no free slot, or the worker behind), {skipped} skipped by the presenter (behind), {without} real frames without a generated one, {stale} of them after a stall{}{}",
        per_second(real),
        per_second(generated),
        if gpu_n > 0 { gpu_ns as f64 / 1e6 / gpu_n as f64 } else { 0.0 },
        mean_ms(call_us, calls),
        call_max as f64 / 1e3,
        parts[0] as f64 / 1e3,
        parts[1] as f64 / 1e3,
        parts[2] as f64 / 1e3,
        mean_ms(latency_us, latency_n),
        latency_max as f64 / 1e3,
        mean_ms(pace_us, pace_n),
        if pace_n > 0 { pace_signed as f64 / 1e3 / pace_n as f64 } else { 0.0 },
        pace_max as f64 / 1e3,
        per_second(handed),
        if FAILED.load(Ordering::Relaxed) { " (generation off after a failure)" } else { "" },
        if HALF.load(Ordering::Relaxed) { " (flow at half resolution)" } else { "" }
    );
    if profile() && gpu_n > 0 {
        let stages: Vec<String> = STAGE_NAMES
            .iter()
            .zip(&STAGE_NS)
            .map(|(name, ns)| format!("{name} {:.3}", take(ns) as f64 / 1e6 / gpu_n as f64))
            .collect();
        tracing::info!("frame interpolation (VICTORY_INTERP_PROFILE): our GPU time a frame, ms: {}", stages.join(", "));
    }
}

/// Whether the flow is at half resolution now (for the line).
static HALF: AtomicBool = AtomicBool::new(false);

/// Waits up to `ms` for `fence` to reach `value`; false if it did not.
fn reach(fence: &ID3D12Fence, value: u64, event: HANDLE, ms: u32) -> bool {
    // SAFETY: our fence and event.
    unsafe {
        if fence.GetCompletedValue() >= value {
            return true;
        }
        if fence.SetEventOnCompletion(value, event).is_err() {
            return false;
        }
        WaitForSingleObject(event, ms) == WAIT_OBJECT_0 || fence.GetCompletedValue() >= value
    }
}

fn event() -> windows::core::Result<HANDLE> {
    // SAFETY: a plain auto-reset event of our own.
    unsafe { CreateEventW(None, false, false, None) }
}

/// The formats a plane is copied into: its own typeless family's, so that
/// every view the composer would take of the plane can be taken of the copy.
fn family(format: DXGI_FORMAT) -> DXGI_FORMAT {
    match format.0 {
        27..=32 => DXGI_FORMAT_R8G8B8A8_TYPELESS,
        87 | 90 | 91 => DXGI_FORMAT_B8G8R8A8_TYPELESS,
        88 | 92 | 93 => DXGI_FORMAT_B8G8R8X8_TYPELESS,
        23..=25 => DXGI_FORMAT_R10G10B10A2_TYPELESS,
        9..=14 => DXGI_FORMAT_R16G16B16A16_TYPELESS,
        _ => format,
    }
}

fn texture(
    device: &ID3D12Device,
    (width, height): (u32, u32),
    format: DXGI_FORMAT,
    flags: D3D12_RESOURCE_FLAGS,
    state: D3D12_RESOURCE_STATES,
) -> windows::core::Result<ID3D12Resource> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(width.max(1)),
        Height: height.max(1),
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: flags,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain creation in the card's own memory.
    unsafe {
        device.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &desc,
            state,
            None,
            &mut made,
        )?;
    }
    made.ok_or_else(windows::core::Error::empty)
}

fn uav_buffer(device: &ID3D12Device, bytes: u64) -> windows::core::Result<ID3D12Resource> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain creation in the card's own memory.
    unsafe {
        device.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &desc,
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut made,
        )?;
    }
    made.ok_or_else(windows::core::Error::empty)
}

fn uav_barrier() -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER { Type: D3D12_RESOURCE_BARRIER_TYPE_UAV, ..Default::default() }
}

/// Subresource 0 of `from` copied into `to` (of the same size and family).
///
/// # Safety
/// An open list; both resources live until it has run.
pub(crate) unsafe fn copy_first(list: &ID3D12GraphicsCommandList, to: &ID3D12Resource, from: &ID3D12Resource) {
    // SAFETY: borrowed pointers the locations never release; per the caller.
    unsafe {
        let to = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(to),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(from),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
    }
}

// ---------------------------------------------------------------------------
// The title's side.

/// A history slot: the copy of a presented frame's scene plane, and of its
/// interface plane if it has one. Made with simultaneous access, so the
/// host queue writes it and our queues read it without state changes.
pub(crate) struct Slot {
    pub(crate) scene: ID3D12Resource,
    pub(crate) ui: Option<ID3D12Resource>,
    /// The value of our presenting queue's fence from which nothing reads
    /// it any more ([`HELD`] while it is in use).
    free_at: AtomicU64,
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Slot {}
// SAFETY: as above.
unsafe impl Sync for Slot {}

impl Slot {
    /// Given back unused (the frame was let go after its copy was recorded:
    /// the next copy into it goes behind that one on the same queue).
    pub(crate) fn release(&self) {
        self.free_at.store(0, Ordering::Release);
    }
}

type Planes = ((u32, u32, DXGI_FORMAT), Option<(u32, u32, DXGI_FORMAT)>);

fn plane_key(d: &D3D12_RESOURCE_DESC) -> (u32, u32, DXGI_FORMAT) {
    (d.Width as u32, d.Height, family(d.Format))
}

/// A frame taken from the title, for the worker.
struct Job {
    slot: Arc<Slot>,
    /// The views the composer takes of the planes (and the flow of the
    /// scene's).
    scene_view: DXGI_FORMAT,
    ui_view: Option<DXGI_FORMAT>,
    /// Our fence on the host queue once the copy into the slot has run.
    after: u64,
    /// The scene's size and the swap chain's format for it.
    size: (u32, u32),
    format: DXGI_FORMAT,
    at: Instant,
    /// The title's number for the frame: the frame made before it is saved
    /// too when the host saves it ([`Shower::show`]).
    frame: u64,
}

/// Generation's part of the host's presenter: the history slots, our fence
/// on the host queue, and the way to the worker.
pub(crate) struct Interp {
    host_fence: ID3D12Fence,
    host_value: u64,
    /// Our presenting queue's fence (the slots are free behind it).
    shown: ID3D12Fence,
    ring: Vec<Arc<Slot>>,
    key: Option<Planes>,
    next: usize,
    to: SyncSender<Job>,
    /// Our lists for the present's copy on the host queue ([`Interp::copy`]).
    copies: Vec<CopyList>,
    next_copy: usize,
}

/// A list of ours for the present's copy, on the host queue.
struct CopyList {
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    /// Our fence on the host queue once it has run ([`HELD`]: never again).
    done_at: u64,
    /// The title's planes it reads, alive until it has run.
    kept: Vec<windows::core::IUnknown>,
}

/// Lists for the present's copy: one per frame the host queue may still be
/// behind on, beyond the history slots.
const COPY_LISTS: usize = 6;

/// How the present's copy into a history slot goes to the host queue:
/// in a list of ours, straight to the queue (the default), or
/// `VICTORY_INTERP_COPY=host` as before, through the host's submission (a
/// flight of its own, behind its lock and its settles: x168's 10-50 ms
/// presents).
pub(crate) fn direct_copy() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| switch("VICTORY_INTERP_COPY").as_deref() != Some("host"))
}

/// A frame's copy went the host's way (read back, or no list of ours free).
pub(crate) fn copied_by_host() {
    STATS.host_copies.fetch_add(1, Ordering::Relaxed);
}

// SAFETY: D3D12 objects are free-threaded; the presenter's lock guards it.
unsafe impl Send for Interp {}

/// What is made before the swap chain: our presenting queue (the swap chain
/// is made on it) and the fences.
pub(crate) struct Prepared {
    pub(crate) queue: ID3D12CommandQueue,
    compute: ID3D12CommandQueue,
    host_fence: ID3D12Fence,
    computed: ID3D12Fence,
    shown: ID3D12Fence,
}

impl Prepared {
    pub(crate) fn new(device: &ID3D12Device) -> windows::core::Result<Prepared> {
        // SAFETY: plain object creation.
        unsafe {
            let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                Priority: D3D12_COMMAND_QUEUE_PRIORITY_HIGH.0,
                ..Default::default()
            })?;
            let compute: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_COMPUTE,
                // VICTORY_INTERP_COMPUTE_HIGH=1: the flow and warp passes go
                // ahead of the title's work on the GPU, so a generated frame
                // is ready nearer its slot (measured 20-30 ms late on a
                // normal queue). Off by default until measured.
                Priority: if std::env::var("VICTORY_INTERP_COMPUTE_HIGH").as_deref() == Ok("1") {
                    D3D12_COMMAND_QUEUE_PRIORITY_HIGH.0
                } else {
                    D3D12_COMMAND_QUEUE_PRIORITY_NORMAL.0
                },
                ..Default::default()
            })?;
            Ok(Prepared {
                queue,
                compute,
                host_fence: device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?,
                computed: device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?,
                shown: device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?,
            })
        }
    }

    /// Starts the worker and the presenter, which takes `swap_chain` (made
    /// on [`Prepared::queue`]) of `size` and `format` with `buffers` buffers.
    pub(crate) fn start(
        self,
        device: &ID3D12Device,
        swap_chain: IDXGISwapChain3,
        size: (u32, u32),
        format: DXGI_FORMAT,
        buffers: u32,
    ) -> Result<Interp, String> {
        let (to_worker, jobs) = std::sync::mpsc::sync_channel::<Job>(2);
        let (to_shower, shows) = std::sync::mpsc::channel::<Show>();
        let worker = Worker::new(device, &self).map_err(|e| format!("the worker's objects were not made ({e})"))?;
        let shower = Shower::new(device, &self, swap_chain, size, format, buffers)
            .map_err(|e| format!("the presenter's objects were not made ({e})"))?;
        let worker = SendBox(worker);
        std::thread::Builder::new()
            .name("victory-interp".into())
            .spawn(move || {
                let worker = worker;
                worker.0.run(jobs, to_shower)
            })
            .map_err(|e| format!("no worker thread ({e})"))?;
        let shower = SendBox(shower);
        std::thread::Builder::new()
            .name("victory-interp-present".into())
            .spawn(move || {
                let shower = shower;
                shower.0.run(shows)
            })
            .map_err(|e| format!("no presenter thread ({e})"))?;
        tracing::info!(
            width = size.0,
            height = size.1,
            format = format.0,
            pacing = pacing(),
            static_sad = static_sad(),
            fallback = fallback(),
            occlusion = occlusion(),
            flow = ?flow_mode(),
            levels_full = levels_for(1),
            levels_half = levels_for(2),
            direct_copy = direct_copy(),
            stall_ms = stall().as_millis() as u64,
            "frame interpolation on (VICTORY_INTERP): the swap chain on a queue of ours, flow and synthesis on our compute queue, a frame between every two the title presents"
        );
        Ok(Interp {
            host_fence: self.host_fence,
            host_value: 0,
            shown: self.shown,
            ring: Vec::new(),
            key: None,
            next: 0,
            to: to_worker,
            copies: Vec::new(),
            next_copy: 0,
        })
    }
}

struct SendBox<T>(T);
// SAFETY: D3D12 and DXGI objects are free-threaded; each box is its
// thread's alone once moved there.
unsafe impl<T> Send for SendBox<T> {}

impl Interp {
    /// A free history slot for a frame whose planes are `scene` and `ui`,
    /// held from now on; `None` if none is free (the frame is let go) or
    /// slots of these planes could not be made.
    pub(crate) fn slot(
        &mut self,
        device: &ID3D12Device,
        scene: &D3D12_RESOURCE_DESC,
        ui: Option<&D3D12_RESOURCE_DESC>,
    ) -> Option<Arc<Slot>> {
        let key = (plane_key(scene), ui.map(plane_key));
        if self.key != Some(key) {
            // The old slots live on in the frames that hold them.
            self.ring.clear();
            self.key = None;
            let make = |(w, h, f): (u32, u32, DXGI_FORMAT)| {
                texture(device, (w, h), f, D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS, D3D12_RESOURCE_STATE_COMMON)
            };
            for _ in 0..SLOTS {
                let made = make(key.0).and_then(|scene| Ok((scene, key.1.map(make).transpose()?)));
                match made {
                    Ok((scene, ui)) => self.ring.push(Arc::new(Slot { scene, ui, free_at: AtomicU64::new(0) })),
                    Err(e) => {
                        static ONCE: AtomicBool = AtomicBool::new(false);
                        if !ONCE.swap(true, Ordering::Relaxed) {
                            tracing::warn!(error = %e, "frame interpolation: no history slots for these planes; their frames are not shown");
                        }
                        self.ring.clear();
                        STATS.dropped.fetch_add(1, Ordering::Relaxed);
                        return None;
                    }
                }
            }
            self.key = Some(key);
            tracing::info!(
                scene = ?key.0,
                ui = ?key.1,
                "frame interpolation: history slots made for these planes"
            );
        }
        // SAFETY: a plain query of our fence.
        let shown = unsafe { self.shown.GetCompletedValue() };
        for i in 0..self.ring.len() {
            let at = (self.next + i) % self.ring.len();
            let slot = &self.ring[at];
            if slot.free_at.load(Ordering::Acquire) <= shown {
                slot.free_at.store(HELD, Ordering::Release);
                self.next = (at + 1) % self.ring.len();
                return Some(slot.clone());
            }
        }
        STATS.dropped.fetch_add(1, Ordering::Relaxed);
        None
    }

    /// The present's planes copied into `slot` by a list of ours, sent
    /// straight to the host `queue` (behind the title's lists, which went to
    /// it before its present), and our fence behind it: its value. `None`
    /// if no list of ours is free or one could not be made or recorded
    /// (nothing was sent: the caller copies the host's way).
    pub(crate) fn copy(
        &mut self,
        device: &ID3D12Device,
        queue: &ID3D12CommandQueue,
        slot: &Slot,
        (scene, state): (&ID3D12Resource, D3D12_RESOURCE_STATES),
        ui: Option<(&ID3D12Resource, D3D12_RESOURCE_STATES)>,
    ) -> Option<u64> {
        // SAFETY: a plain query of our fence.
        let done = unsafe { self.host_fence.GetCompletedValue() };
        let free = (0..self.copies.len()).map(|i| (self.next_copy + i) % self.copies.len()).find(|&i| self.copies[i].done_at <= done);
        let at = match free {
            Some(at) => at,
            None if self.copies.len() < COPY_LISTS => {
                // SAFETY: plain object creation.
                let made = unsafe {
                    device.CreateCommandAllocator::<ID3D12CommandAllocator>(D3D12_COMMAND_LIST_TYPE_DIRECT).and_then(|allocator| {
                        let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
                        list.Close()?;
                        Ok(CopyList { allocator, list, done_at: 0, kept: Vec::new() })
                    })
                };
                match made {
                    Ok(made) => {
                        self.copies.push(made);
                        self.copies.len() - 1
                    }
                    Err(e) => {
                        static ONCE: AtomicBool = AtomicBool::new(false);
                        if !ONCE.swap(true, Ordering::Relaxed) {
                            tracing::warn!(error = %e, "frame interpolation: no list of ours for the present's copy; the host's way");
                        }
                        return None;
                    }
                }
            }
            None => return None,
        };
        self.next_copy = (at + 1) % COPY_LISTS;
        let entry = &mut self.copies[at];
        entry.kept.clear();
        let ui = ui.zip(slot.ui.as_ref());
        // SAFETY: our list (its last run finished), live planes kept until
        // it has run; the slot is ours alone until it is handed over.
        unsafe {
            if entry.allocator.Reset().is_err() || entry.list.Reset(&entry.allocator, None).is_err() {
                return None;
            }
            let l = &entry.list;
            let copy_source = D3D12_RESOURCE_STATE_COPY_SOURCE;
            let mut pre = Vec::with_capacity(2);
            let mut post = Vec::with_capacity(2);
            for (plane, plane_state) in [Some((scene, state)), ui.map(|(u, _)| u)].into_iter().flatten() {
                if plane_state != copy_source {
                    pre.push(crate::host::transition(plane, plane_state, copy_source));
                    post.push(crate::host::transition(plane, copy_source, plane_state));
                }
            }
            if !pre.is_empty() {
                l.ResourceBarrier(&pre);
            }
            // (The slots have simultaneous access: no state changes of theirs.)
            copy_first(l, &slot.scene, scene);
            if let Some(((over, _), to)) = ui {
                copy_first(l, to, over);
            }
            if !post.is_empty() {
                l.ResourceBarrier(&post);
            }
            if l.Close().is_err() {
                return None;
            }
            for kept in [Some(scene), ui.map(|((u, _), _)| u)].into_iter().flatten() {
                if let Ok(k) = kept.cast() {
                    entry.kept.push(k);
                }
            }
            let Ok(run) = l.cast::<ID3D12CommandList>() else { return None };
            queue.ExecuteCommandLists(&[Some(run)]);
        }
        let after = self.copied(queue);
        self.copies[at].done_at = after.unwrap_or(HELD);
        // (Sent but not signalled: generation is off; the host's copy
        // follows, harmless.)
        after
    }

    /// Our fence signalled on the host `queue` behind the copy just sent;
    /// the value, or `None` if the signal failed.
    pub(crate) fn copied(&mut self, queue: &ID3D12CommandQueue) -> Option<u64> {
        self.host_value += 1;
        // SAFETY: the host queue and our fence.
        match unsafe { queue.Signal(&self.host_fence, self.host_value) } {
            Ok(()) => Some(self.host_value),
            Err(e) => {
                fail(format_args!("our fence could not be signalled on the host queue ({e})"));
                None
            }
        }
    }

    /// Hands the frame in `slot` to the worker; false if it was let go.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn hand(
        &mut self,
        slot: Arc<Slot>,
        scene_view: DXGI_FORMAT,
        ui_view: Option<DXGI_FORMAT>,
        after: u64,
        size: (u32, u32),
        format: DXGI_FORMAT,
        frame: u64,
    ) -> bool {
        let job = Job { slot, scene_view, ui_view, after, size, format, at: Instant::now(), frame };
        match self.to.try_send(job) {
            Ok(()) => {
                STATS.handed.fetch_add(1, Ordering::Relaxed);
                true
            }
            Err(TrySendError::Full(job) | TrySendError::Disconnected(job)) => {
                job.slot.release();
                STATS.dropped.fetch_add(1, Ordering::Relaxed);
                false
            }
        }
    }
}

// ---------------------------------------------------------------------------
// The worker: flow and synthesis on our compute queue.

/// A generated frame (RGBA16F, simultaneous access).
struct Generated {
    texture: ID3D12Resource,
    /// As [`Slot::free_at`].
    free_at: AtomicU64,
}
// SAFETY: a free-threaded resource and an atomic.
unsafe impl Send for Generated {}
// SAFETY: as above.
unsafe impl Sync for Generated {}

/// A frame for the presenter.
struct Show {
    job: Job,
    generated: Option<Arc<Generated>>,
    /// Our compute fence once its flow (and the generated frame) has run.
    computed: u64,
    /// The frame before, which the flow read: held until that has run.
    _prev: Option<Arc<Slot>>,
}

/// What the flow keeps for frames of one size.
struct Flow {
    /// The flow's size (the luma's level 0), the frames' and the scale
    /// between them (1, or 2 at half resolution); levels searched.
    size: (u32, u32),
    out: (u32, u32),
    scale: u32,
    levels: usize,
    /// Luma pyramids (R32_UINT, UAV state), this frame's and the last's by
    /// parity.
    luma: [Vec<ID3D12Resource>; 2],
    luma_size: Vec<(u32, u32)>,
    /// Block vectors per level: searched (and predicted) in `a`, filtered
    /// into `b`; `b[0]` is the flow the synthesis reads. (`a` is named by
    /// the fixed tables only: held here so that it lives.)
    #[allow(dead_code)]
    a: Vec<ID3D12Resource>,
    b: Vec<ID3D12Resource>,
    flow_size: Vec<(u32, u32)>,
    scd: ID3D12Resource,
    generated: Vec<Arc<Generated>>,
}

/// The descriptor tables: fixed ones (rewritten with the flow), then two per
/// compute list (the luma's and the synthesis's, which name the slots).
fn table_clear() -> u32 {
    0
}
fn table_histogram(p: usize) -> u32 {
    1 + p as u32
}
fn table_divergence() -> u32 {
    3
}
fn table_search(p: usize, k: usize) -> u32 {
    4 + (p * LEVELS + k) as u32
}
fn table_filter(k: usize) -> u32 {
    4 + 2 * LEVELS as u32 + k as u32
}
fn table_scale(p: usize, k: usize) -> u32 {
    4 + 3 * LEVELS as u32 + (p * LEVELS + k) as u32
}
fn table_luma(list: usize) -> u32 {
    4 + 5 * LEVELS as u32 + 2 * list as u32
}
fn table_synth(list: usize) -> u32 {
    table_luma(list) + 1
}
const _: () = assert!(4 + 5 * LEVELS as u32 + 2 * LISTS as u32 <= TABLES);

enum View<'a> {
    /// A typed 2D texture view.
    Tex(&'a ID3D12Resource, DXGI_FORMAT),
    /// The detector's raw buffer.
    Raw(&'a ID3D12Resource),
    None,
}

struct Passes {
    root: ID3D12RootSignature,
    /// By pass (`None`: not used).
    pso: Vec<Option<ID3D12PipelineState>>,
}

fn compile(pass: usize) -> Result<ID3DBlob, String> {
    let digits = [format!("{pass}\0")];
    let defines = [
        D3D_SHADER_MACRO { Name: s!("PASS"), Definition: PCSTR(digits[0].as_ptr()) },
        D3D_SHADER_MACRO::default(),
    ];
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: the source, defines and names live through the call; the out
    // pointers are ours.
    let compiled = unsafe {
        D3DCompile(
            SOURCE.as_ptr().cast(),
            SOURCE.len(),
            s!("interp/flow.hlsl"),
            Some(defines.as_ptr()),
            None,
            s!("main"),
            s!("cs_5_1"),
            1 << 15, // D3DCOMPILE_OPTIMIZATION_LEVEL3
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    let text = |b: &Option<ID3DBlob>| {
        b.as_ref().map(|b| {
            // SAFETY: the blob's own bytes.
            let bytes = unsafe { std::slice::from_raw_parts(b.GetBufferPointer().cast::<u8>(), b.GetBufferSize()) };
            String::from_utf8_lossy(bytes).trim_end_matches('\0').trim().to_owned()
        })
    };
    match compiled {
        Ok(()) => code.ok_or_else(|| format!("pass {pass}: no code")),
        Err(e) => Err(format!("pass {pass}: {e} {}", text(&errors).unwrap_or_default())),
    }
}

fn bytes(blob: &ID3DBlob) -> &[u8] {
    // SAFETY: the blob's own bytes, alive as long as it is.
    unsafe { std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize()) }
}

impl Passes {
    fn new(device: &ID3D12Device) -> Result<Passes, String> {
        let blobs = USED.iter().map(|&p| compile(p).map(|b| (p, b))).collect::<Result<Vec<_>, _>>()?;
        // SAFETY: plain creation from the compiled code.
        unsafe {
            let root: ID3D12RootSignature =
                device.CreateRootSignature(0, bytes(&blobs[0].1)).map_err(|e| format!("root signature: {e}"))?;
            let mut pso = vec![None; PASSES];
            for (i, blob) in &blobs {
                let code = bytes(blob);
                let made: ID3D12PipelineState = device
                    .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                        pRootSignature: std::mem::transmute_copy(&root),
                        CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                        ..Default::default()
                    })
                    .map_err(|e| format!("pipeline of pass {i}: {e}"))?;
                pso[*i] = Some(made);
            }
            Ok(Passes { root, pso })
        }
    }
}

struct ComputeList {
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    /// Our compute fence once it has run; and whether its timestamps are
    /// to be read then.
    done_at: u64,
    timed: bool,
    /// The stage each of its timestamps after the first closes.
    stages: Vec<usize>,
}

/// Timestamps per compute list: one at its start, one after each dispatch.
const STAMPS: usize = 40;

/// What our GPU time goes to, by [`STAGE_NAMES`] (nanoseconds since the
/// last line).
static STAGE_NS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
const STAGE_NAMES: [&str; 6] = ["luma and pyramid", "search", "filter", "scale", "synthesis", "scene change"];
fn stage_of(pass: usize) -> usize {
    match pass {
        PASS_SEARCH => 1,
        PASS_FILTER => 2,
        PASS_SCALE => 3,
        PASS_SYNTH => 4,
        PASS_HISTOGRAM | PASS_DIVERGENCE => 5,
        _ => 0,
    }
}

struct Worker {
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    value: u64,
    host_fence: ID3D12Fence,
    shown: ID3D12Fence,
    event: HANDLE,
    passes: Option<Passes>,
    heap: ID3D12DescriptorHeap,
    step: u32,
    lists: Vec<ComputeList>,
    next_list: usize,
    queries: ID3D12QueryHeap,
    stamps: ID3D12Resource,
    stamps_at: *const u64,
    ticks_per_ns: f64,
    flow: Option<Flow>,
    /// The last frame's slot and its scene view; this frame's luma parity;
    /// frames since the flow's history began.
    prev: Option<(Arc<Slot>, DXGI_FORMAT)>,
    parity: usize,
    frame_index: u32,
    /// The detector's state is cleared in the next list.
    clear: bool,
    /// The flow's shaders, from the thread that compiles them.
    compiling: Option<Receiver<Result<SendBox<Passes>, String>>>,
    /// Our GPU time per frame, averaged (nanoseconds), for the auto mode;
    /// when the flow was last made.
    gpu_ema: f64,
    flow_since: Instant,
    /// When the last frame came from the title.
    last_at: Option<Instant>,
    /// [`occlusion`] (a field for the checks).
    occlusion: bool,
}

impl Worker {
    fn new(device: &ID3D12Device, prepared: &Prepared) -> windows::core::Result<Worker> {
        // SAFETY: plain object creation; the read-back buffer stays mapped.
        unsafe {
            let heap: ID3D12DescriptorHeap = device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: TABLES * TABLE,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })?;
            let mut lists = Vec::with_capacity(LISTS);
            for _ in 0..LISTS {
                let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE)?;
                let list: ID3D12GraphicsCommandList =
                    device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &allocator, None)?;
                list.Close()?;
                lists.push(ComputeList { allocator, list, done_at: 0, timed: false, stages: Vec::new() });
            }
            let mut queries: Option<ID3D12QueryHeap> = None;
            device.CreateQueryHeap(
                &D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: (STAMPS * LISTS) as u32, NodeMask: 0 },
                &mut queries,
            )?;
            let queries = queries.ok_or_else(windows::core::Error::empty)?;
            let mut stamps: Option<ID3D12Resource> = None;
            device.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: (8 * STAMPS * LISTS) as u64,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut stamps,
            )?;
            let stamps = stamps.ok_or_else(windows::core::Error::empty)?;
            let mut at = std::ptr::null_mut();
            stamps.Map(0, None, Some(&mut at))?;
            let frequency = prepared.compute.GetTimestampFrequency().unwrap_or(0);
            Ok(Worker {
                device: device.clone(),
                queue: prepared.compute.clone(),
                fence: prepared.computed.clone(),
                value: 0,
                host_fence: prepared.host_fence.clone(),
                shown: prepared.shown.clone(),
                event: event()?,
                passes: None,
                step: device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV),
                heap,
                lists,
                next_list: 0,
                queries,
                stamps,
                stamps_at: at.cast(),
                ticks_per_ns: frequency as f64 / 1e9,
                flow: None,
                prev: None,
                parity: 0,
                frame_index: 0,
                clear: true,
                compiling: None,
                gpu_ema: 0.0,
                flow_since: Instant::now(),
                last_at: None,
                occlusion: occlusion(),
            })
        }
    }

    fn run(mut self, jobs: Receiver<Job>, shows: Sender<Show>) {
        // Compiled on a thread of their own from the start (FXC takes a
        // while over the search): the frames that come meanwhile are shown
        // without generated ones between them.
        let (made, compiled) = std::sync::mpsc::channel();
        let device = SendBox(self.device.clone());
        let spawned = std::thread::Builder::new().name("victory-interp-compile".into()).spawn(move || {
            let device = device;
            let began = Instant::now();
            let passes = Passes::new(&device.0).map(SendBox);
            if passes.is_ok() {
                tracing::info!(ms = began.elapsed().as_millis() as u64, "frame interpolation: the flow's shaders compiled");
            }
            let _ = made.send(passes);
        });
        match spawned {
            Ok(_) => self.compiling = Some(compiled),
            Err(e) => fail(format_args!("no thread to compile the flow's shaders on ({e})")),
        }
        for job in jobs {
            let show = self.work(job);
            if shows.send(show).is_err() {
                break;
            }
        }
    }

    fn work(&mut self, job: Job) -> Show {
        let (generated, prev) = if FAILED.load(Ordering::Acquire) {
            (None, self.prev.replace((job.slot.clone(), job.scene_view)).map(|p| p.0))
        } else {
            match self.compute(&job) {
                Ok(made) => made,
                Err(e) => {
                    fail(format_args!("{e}"));
                    (None, self.prev.replace((job.slot.clone(), job.scene_view)).map(|p| p.0))
                }
            }
        };
        if generated.is_none() {
            STATS.without.fetch_add(1, Ordering::Relaxed);
        }
        Show { job, generated, computed: self.value, _prev: prev }
    }

    /// All of our compute work done (bounded): before the fixed tables and
    /// the flow's textures are made again.
    fn idle(&self) -> Result<(), String> {
        if reach(&self.fence, self.value, self.event, PATIENCE_MS) {
            Ok(())
        } else {
            Err(format!("our compute queue did not finish within {PATIENCE_MS} ms"))
        }
    }

    fn at(&self, table: u32, i: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        // SAFETY: a live heap.
        let start = unsafe { self.heap.GetCPUDescriptorHandleForHeapStart() };
        D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start.ptr + ((table * TABLE + i) * self.step) as usize }
    }

    fn gpu(&self, table: u32) -> D3D12_GPU_DESCRIPTOR_HANDLE {
        // SAFETY: a live shader-visible heap.
        let start = unsafe { self.heap.GetGPUDescriptorHandleForHeapStart() };
        D3D12_GPU_DESCRIPTOR_HANDLE { ptr: start.ptr + u64::from(table * TABLE * self.step) }
    }

    /// Writes table `table`: two shader resource views, then up to six
    /// unordered ones; the rest null.
    fn table(&self, table: u32, srvs: [Option<(&ID3D12Resource, DXGI_FORMAT)>; 2], uavs: &[View]) {
        // SAFETY: slots of our heap that no list in flight reads (the caller
        // waited for those that did); live resources.
        unsafe {
            for (i, srv) in srvs.iter().enumerate() {
                let (resource, format) = match srv {
                    Some((r, f)) => (Some(*r), *f),
                    None => (None, DXGI_FORMAT_R8G8B8A8_UNORM),
                };
                let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: format,
                    ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
                    },
                };
                self.device.CreateShaderResourceView(resource, Some(&desc), self.at(table, i as u32));
            }
            for i in 0..(TABLE - 2) as usize {
                let at = self.at(table, 2 + i as u32);
                match uavs.get(i).unwrap_or(&View::None) {
                    View::Tex(r, f) => {
                        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                            Format: *f,
                            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV::default() },
                        };
                        self.device.CreateUnorderedAccessView(*r, None::<&ID3D12Resource>, Some(&desc), at);
                    }
                    View::Raw(r) => {
                        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                            Format: DXGI_FORMAT_R32_TYPELESS,
                            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                                Buffer: D3D12_BUFFER_UAV {
                                    NumElements: SCD_WORDS,
                                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                                    ..Default::default()
                                },
                            },
                        };
                        self.device.CreateUnorderedAccessView(*r, None::<&ID3D12Resource>, Some(&desc), at);
                    }
                    View::None => {
                        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                            Format: DXGI_FORMAT_R32_UINT,
                            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV::default() },
                        };
                        self.device.CreateUnorderedAccessView(None::<&ID3D12Resource>, None::<&ID3D12Resource>, Some(&desc), at);
                    }
                }
            }
        }
    }

    /// The flow's textures for frames of `size`, and the fixed tables.
    fn make_flow(&mut self, out: (u32, u32), scale: u32) -> Result<(), String> {
        self.idle()?;
        let size = (out.0.div_ceil(scale), out.1.div_ceil(scale));
        let levels = levels_for(scale);
        self.flow = None;
        let device = &self.device;
        let made = |what: &str, r: windows::core::Result<ID3D12Resource>| r.map_err(|e| format!("{what} not made ({e})"));
        let uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        let luma_size: Vec<(u32, u32)> = (0..LEVELS).map(|k| ((size.0 >> k).max(1), (size.1 >> k).max(1))).collect();
        let mut flow_size = vec![(size.0.div_ceil(8), size.1.div_ceil(8))];
        for k in 1..LEVELS {
            let (w, h) = flow_size[k - 1];
            flow_size.push((w.div_ceil(2), h.div_ceil(2)));
        }
        let mut luma: [Vec<ID3D12Resource>; 2] = [Vec::new(), Vec::new()];
        for pyramid in &mut luma {
            for &s in &luma_size {
                pyramid.push(made("luma", texture(device, s, DXGI_FORMAT_R32_UINT, uav, D3D12_RESOURCE_STATE_UNORDERED_ACCESS))?);
            }
        }
        let (mut a, mut b) = (Vec::new(), Vec::new());
        for &s in &flow_size {
            a.push(made("flow", texture(device, s, DXGI_FORMAT_R32_UINT, uav, D3D12_RESOURCE_STATE_UNORDERED_ACCESS))?);
            b.push(made("flow", texture(device, s, DXGI_FORMAT_R32_UINT, uav, D3D12_RESOURCE_STATE_UNORDERED_ACCESS))?);
        }
        let scd = made("the scene change detector's buffer", uav_buffer(device, u64::from(SCD_WORDS) * 4))?;
        let mut generated = Vec::with_capacity(GENERATED);
        for _ in 0..GENERATED {
            let texture = made(
                "a generated frame",
                texture(
                    device,
                    out,
                    DXGI_FORMAT_R16G16B16A16_FLOAT,
                    uav | D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS,
                    D3D12_RESOURCE_STATE_COMMON,
                ),
            )?;
            generated.push(Arc::new(Generated { texture, free_at: AtomicU64::new(0) }));
        }
        let r = DXGI_FORMAT_R32_UINT;
        self.table(table_clear(), [None, None], &[View::Raw(&scd)]);
        for p in 0..2 {
            let q = 1 - p;
            self.table(table_histogram(p), [None, None], &[View::Tex(&luma[p][0], r), View::Raw(&scd)]);
            for k in 0..LEVELS {
                self.table(
                    table_search(p, k),
                    [None, None],
                    &[View::Tex(&luma[p][k], r), View::Tex(&luma[q][k], r), View::Tex(&a[k], r), View::Raw(&scd)],
                );
                if k > 0 {
                    self.table(
                        table_scale(p, k),
                        [None, None],
                        &[
                            View::Tex(&luma[p][k], r),
                            View::Tex(&luma[q][k], r),
                            View::Tex(&b[k], r),
                            View::Tex(&a[k - 1], r),
                            View::Raw(&scd),
                        ],
                    );
                }
            }
        }
        self.table(table_divergence(), [None, None], &[View::Raw(&scd)]);
        for k in 0..LEVELS {
            self.table(table_filter(k), [None, None], &[View::Tex(&a[k], r), View::Tex(&b[k], r)]);
        }
        self.flow = Some(Flow { size, out, scale, levels, luma, luma_size, a, b, flow_size, scd, generated });
        self.flow_since = Instant::now();
        HALF.store(scale > 1, Ordering::Relaxed);
        self.prev = None;
        self.parity = 0;
        self.frame_index = 0;
        self.clear = true;
        tracing::info!(
            width = out.0,
            height = out.1,
            flow_width = size.0,
            flow_height = size.1,
            levels,
            blocks = ?self.flow.as_ref().map(|f| f.flow_size[0]),
            block_pixels = 8 * scale,
            "frame interpolation: optical flow made for this size (8x8 blocks of the flow)"
        );
        Ok(())
    }

    /// The timestamps of list `i`, once it has run, into the counts.
    fn read_stamps(&mut self, i: usize) {
        if !std::mem::take(&mut self.lists[i].timed) || self.ticks_per_ns <= 0.0 {
            return;
        }
        let stages = std::mem::take(&mut self.lists[i].stages);
        // SAFETY: the mapped read-back buffer, written by the list that ran.
        let at = |n: usize| unsafe { self.stamps_at.add(STAMPS * i + n).read_volatile() };
        let (start, end) = (at(0), at(stages.len()));
        if end <= start {
            return;
        }
        let ns = |ticks: u64| (ticks as f64 / self.ticks_per_ns) as u64;
        STATS.gpu_ns.fetch_add(ns(end - start), Ordering::Relaxed);
        let took = ns(end - start) as f64;
        self.gpu_ema = if self.gpu_ema == 0.0 { took } else { 0.9 * self.gpu_ema + 0.1 * took };
        STATS.gpu_n.fetch_add(1, Ordering::Relaxed);
        for (n, &stage) in stages.iter().enumerate() {
            let (a, b) = (at(n), at(n + 1));
            if b >= a {
                STAGE_NS[stage].fetch_add(ns(b - a), Ordering::Relaxed);
            }
        }
    }

    /// Records and sends this frame's flow (and the frame between it and the
    /// last, if there is a last and a free generated frame).
    fn compute(&mut self, job: &Job) -> Result<(Option<Arc<Generated>>, Option<Arc<Slot>>), String> {
        let size = job.size;
        if size.0 < MIN_EXTENT || size.1 < MIN_EXTENT {
            return Ok((None, self.prev.take().map(|p| p.0)));
        }
        if self.passes.is_none() {
            match self.compiling.as_ref().map(|c| c.try_recv()) {
                Some(Ok(Ok(passes))) => {
                    self.passes = Some(passes.0);
                    self.compiling = None;
                }
                Some(Ok(Err(e))) => return Err(format!("the flow's shaders: {e}")),
                // Not yet: this frame without (and none to pair with next).
                Some(Err(std::sync::mpsc::TryRecvError::Empty)) => return Ok((None, self.prev.take().map(|p| p.0))),
                _ => return Err("the flow's shaders were not compiled".into()),
            }
        }
        let scale = match (flow_mode(), self.flow.as_ref()) {
            (FlowMode::Full, _) => 1,
            (FlowMode::Half, _) => 2,
            (FlowMode::Auto, Some(f)) if f.out == size && self.flow_since.elapsed() >= MODE_HOLD => match f.scale {
                1 if self.gpu_ema > TO_HALF_NS => 2,
                2 if self.gpu_ema > 0.0 && self.gpu_ema < TO_FULL_NS => 1,
                s => s,
            },
            (FlowMode::Auto, Some(f)) if f.out == size => f.scale,
            (FlowMode::Auto, _) => 1,
        };
        if self.flow.as_ref().map(|f| (f.out, f.scale)) != Some((size, scale)) {
            if let Some(f) = self.flow.as_ref().filter(|f| f.out == size) {
                tracing::info!(
                    from = f.scale,
                    to = scale,
                    gpu_ms = self.gpu_ema / 1e6,
                    "frame interpolation: the flow's resolution changed (VICTORY_INTERP_FLOW=auto; 1 full, 2 half)"
                );
            }
            self.make_flow(size, scale)?;
            self.gpu_ema = 0.0;
        }
        let gap = self.last_at.replace(job.at).map(|at| job.at.saturating_duration_since(at));
        let prev = self.prev.replace((job.slot.clone(), job.scene_view));
        let prev = prev.filter(|(_, view)| *view == job.scene_view);
        // After a stall the frame before is stale: none made between (it is
        // still held to the end of this frame's flow, which reads it).
        let stale = gap.is_some_and(|gap| gap > stall());
        if stale {
            STATS.stale.fetch_add(1, Ordering::Relaxed);
        }
        let i = self.next_list;
        self.next_list = (i + 1) % LISTS;
        if !reach(&self.fence, self.lists[i].done_at, self.event, PATIENCE_MS) {
            return Err(format!("a compute list of ours did not finish within {PATIENCE_MS} ms"));
        }
        self.read_stamps(i);
        // SAFETY: a plain query of our fence.
        let shown = unsafe { self.shown.GetCompletedValue() };
        let flow = self.flow.as_ref().ok_or("no flow")?;
        let generated = prev.as_ref().filter(|_| !stale).and_then(|_| {
            let g = flow.generated.iter().find(|g| g.free_at.load(Ordering::Acquire) <= shown)?;
            g.free_at.store(HELD, Ordering::Release);
            Some(g.clone())
        });
        // The tables that name this frame's slots (list `i` has run).
        let p = self.parity;
        let lumas: Vec<View> = flow.luma[p].iter().map(|l| View::Tex(l, DXGI_FORMAT_R32_UINT)).collect();
        self.table(table_luma(i), [Some((&job.slot.scene, job.scene_view)), None], &lumas);
        if let (Some(g), Some((prev_slot, prev_view))) = (&generated, &prev) {
            self.table(
                table_synth(i),
                [Some((&prev_slot.scene, *prev_view)), Some((&job.slot.scene, job.scene_view))],
                &[
                    View::Tex(&flow.b[0], DXGI_FORMAT_R32_UINT),
                    View::Raw(&flow.scd),
                    View::Tex(&g.texture, DXGI_FORMAT_R16G16B16A16_FLOAT),
                ],
            );
        }
        let clear = std::mem::take(&mut self.clear);
        let value = self.value + 1;
        let flow = self.flow.as_ref().ok_or("no flow")?;
        let passes = self.passes.as_ref().ok_or("no passes")?;
        let list = &self.lists[i];
        let (w, h) = flow.size;
        let (ow, oh) = flow.out;
        let levels = flow.levels;
        let constants = |level: usize, extra: [u32; 3]| -> [u32; 8] {
            [w, h, level as u32, levels as u32, self.frame_index, extra[0], extra[1], extra[2]]
        };
        let profiling = profile();
        let mut recorded;
        // SAFETY: our list (its last run finished), heap, pipelines and the
        // flow's live resources; the slots are held until the presenter
        // has passed this frame.
        unsafe {
            list.allocator.Reset().map_err(|e| format!("compute allocator reset: {e}"))?;
            let l = &list.list;
            l.Reset(&list.allocator, None).map_err(|e| format!("compute list reset: {e}"))?;
            l.SetDescriptorHeaps(&[Some(self.heap.clone())]);
            l.SetComputeRootSignature(&passes.root);
            let base = (STAMPS * i) as u32;
            l.EndQuery(&self.queries, D3D12_QUERY_TYPE_TIMESTAMP, base);
            let stages = std::cell::RefCell::new(Vec::with_capacity(STAMPS));
            let dispatch = |pass: usize, table: u32, c: [u32; 8], groups: (u32, u32, u32)| {
                if let Some(pso) = &passes.pso[pass] {
                    l.SetPipelineState(pso);
                }
                l.SetComputeRootDescriptorTable(1, self.gpu(table));
                l.SetComputeRoot32BitConstants(0, 8, c.as_ptr().cast(), 0);
                l.Dispatch(groups.0.max(1), groups.1.max(1), groups.2.max(1));
                l.ResourceBarrier(&[uav_barrier()]);
                let mut stages = stages.borrow_mut();
                if profiling && stages.len() + 1 < STAMPS {
                    stages.push(stage_of(pass));
                    l.EndQuery(&self.queries, D3D12_QUERY_TYPE_TIMESTAMP, base + stages.len() as u32);
                }
            };
            if clear {
                dispatch(PASS_CLEAR, table_clear(), constants(0, [0; 3]), (SCD_WORDS.div_ceil(64), 1, 1));
            }
            dispatch(PASS_LUMA, table_luma(i), constants(0, [flow.scale, 0, 0]), (w.div_ceil(64), h.div_ceil(64), 1));
            let strata = (w / 4) / 3;
            dispatch(PASS_HISTOGRAM, table_histogram(p), constants(0, [0; 3]), (strata.div_ceil(32), 16, 9));
            dispatch(PASS_DIVERGENCE, table_divergence(), constants(0, [0; 3]), (9, 3, 1));
            if generated.is_some() {
                for k in (0..levels).rev() {
                    let (lw, lh) = flow.luma_size[k];
                    let c = constants(k, [static_sad(), 0, 0]);
                    dispatch(PASS_SEARCH, table_search(p, k), c, ((lw.div_ceil(4) * 16).div_ceil(64), lh.div_ceil(16), 1));
                    let (fw, fh) = flow.flow_size[k];
                    dispatch(PASS_FILTER, table_filter(k), c, (fw.div_ceil(16), fh.div_ceil(4), 1));
                    if k > 0 {
                        let (fw, fh) = flow.flow_size[k - 1];
                        dispatch(PASS_SCALE, table_scale(p, k), c, (fw.div_ceil(4), fh.div_ceil(4), 1));
                    }
                }
                let modes = fallback() | (u32::from(self.occlusion) << 2);
                let c = [ow, oh, flow.scale, levels as u32, self.frame_index, modes, MAX_MOTION.to_bits(), (1.0f32 / 255.0).to_bits()];
                dispatch(PASS_SYNTH, table_synth(i), c, (ow.div_ceil(8), oh.div_ceil(8), 1));
            }
            recorded = stages.into_inner();
            if !profiling {
                // One timestamp at the end, for the whole.
                recorded.push(0);
                l.EndQuery(&self.queries, D3D12_QUERY_TYPE_TIMESTAMP, base + 1);
            }
            l.ResolveQueryData(&self.queries, D3D12_QUERY_TYPE_TIMESTAMP, base, recorded.len() as u32 + 1, &self.stamps, 8 * u64::from(base));
            l.Close().map_err(|e| format!("compute list close: {e}"))?;
            self.queue.Wait(&self.host_fence, job.after).map_err(|e| format!("compute queue wait: {e}"))?;
            self.queue.ExecuteCommandLists(&[Some(l.cast().map_err(|e| format!("{e}"))?)]);
            self.queue.Signal(&self.fence, value).map_err(|e| format!("compute queue signal: {e}"))?;
        }
        self.value = value;
        self.lists[i].done_at = value;
        self.lists[i].timed = true;
        self.lists[i].stages = recorded;
        self.frame_index = self.frame_index.saturating_add(1);
        self.parity ^= 1;
        Ok((generated, prev.map(|p| p.0)))
    }
}

// ---------------------------------------------------------------------------
// The presenter: the swap chain, on our direct queue.

struct ShowList {
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    done_at: u64,
    /// What it reads and writes, alive until it has run.
    kept: Vec<windows::core::IUnknown>,
}

struct Shower {
    queue: ID3D12CommandQueue,
    swap: IDXGISwapChain3,
    buffers: u32,
    size: (u32, u32),
    format: DXGI_FORMAT,
    fence: ID3D12Fence,
    value: u64,
    host_fence: ID3D12Fence,
    computed: ID3D12Fence,
    event: HANDLE,
    composer: Option<crate::compose::Composer>,
    /// The composer could not be made for this format: frames are copied.
    no_composer: Option<DXGI_FORMAT>,
    lists: Vec<ShowList>,
    next_list: usize,
    /// The last frame's slot, which the next frame's flow reads.
    prev: Option<Arc<Slot>>,
    /// When the title's last frame came, and the gap before it.
    last_at: Option<Instant>,
    /// When the last real frame was presented ([`Shower::show`]'s pacing).
    last_real: Option<Instant>,
    status: windows::core::HRESULT,
    logged: Instant,
    /// Frames passed, held until our queue's fence passes their value.
    retired: Vec<(u64, Show)>,
}

impl Shower {
    fn new(
        device: &ID3D12Device,
        prepared: &Prepared,
        swap: IDXGISwapChain3,
        size: (u32, u32),
        format: DXGI_FORMAT,
        buffers: u32,
    ) -> windows::core::Result<Shower> {
        let mut lists = Vec::with_capacity(SHOW_LISTS);
        // SAFETY: plain object creation.
        unsafe {
            for _ in 0..SHOW_LISTS {
                let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
                let list: ID3D12GraphicsCommandList =
                    device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
                list.Close()?;
                lists.push(ShowList { allocator, list, done_at: 0, kept: Vec::new() });
            }
        }
        Ok(Shower {
            queue: prepared.queue.clone(),
            swap,
            buffers,
            size,
            format,
            fence: prepared.shown.clone(),
            value: 0,
            host_fence: prepared.host_fence.clone(),
            computed: prepared.computed.clone(),
            event: event()?,
            composer: None,
            no_composer: None,
            lists,
            next_list: 0,
            prev: None,
            last_at: None,
            last_real: None,
            status: S_OK,
            logged: Instant::now(),
            retired: Vec::new(),
        })
    }

    fn run(mut self, shows: Receiver<Show>) {
        let mut early: Option<Show> = None;
        loop {
            let show = match early.take() {
                Some(s) => s,
                None => match shows.recv() {
                    Ok(s) => s,
                    Err(_) => break,
                },
            };
            // Behind: the newest frame only; the others pass.
            let mut show = show;
            while let Ok(newer) = shows.try_recv() {
                self.pass(show);
                show = newer;
            }
            early = self.show(show, &shows);
            let since = self.logged.elapsed();
            if since >= Duration::from_secs(1) {
                self.logged = Instant::now();
                line(since.as_secs_f64());
            }
        }
        // Nothing of ours in flight is let go before it has run.
        let _ = reach(&self.fence, self.value, self.event, PATIENCE_MS);
    }

    /// The end of a frame's part: our queue waits on the card for its copy
    /// and its flow, signals, and the frame before it (which that flow read)
    /// is free behind the signal, as is its generated frame.
    fn passed(&mut self, show: Show) {
        // SAFETY: our queue and fences.
        unsafe {
            let _ = self.queue.Wait(&self.host_fence, show.job.after);
            let _ = self.queue.Wait(&self.computed, show.computed);
            self.value += 1;
            if let Err(e) = self.queue.Signal(&self.fence, self.value) {
                fail(format_args!("our presenting queue could not signal ({e})"));
            }
        }
        if let Some(g) = &show.generated {
            g.free_at.store(self.value, Ordering::Release);
        }
        if let Some(prev) = self.prev.replace(show.job.slot.clone()) {
            prev.free_at.store(self.value, Ordering::Release);
        }
        // What it names lives until our queue has passed it.
        // SAFETY: a plain query of our fence.
        let done = unsafe { self.fence.GetCompletedValue() };
        self.retired.retain(|(at, _)| *at > done);
        self.retired.push((self.value, show));
    }

    /// A frame not shown, the presenter being behind.
    fn pass(&mut self, show: Show) {
        STATS.skipped.fetch_add(1, Ordering::Relaxed);
        self.passed(show);
    }

    /// The generated frame and then the real one, held so that the
    /// generated one lands midway between the real ones around it; a frame
    /// that came during the hold, to be shown next (the hold ends then).
    ///
    /// The hold: half the gap between the title's last two frames (the
    /// measured interval, not an average: at 10-15 frames a second it
    /// varies 65-100 ms frame to frame), corrected by how far the generated
    /// frame came after the last real one (half of each), so the cadence
    /// settles midway and does not swing; counted from when the generated
    /// frame is done on the card (afmf-linux's), at most
    /// `VICTORY_INTERP_MAX_HOLD_MS` (50) and never past a frame after the real
    /// one came. After a stall ([`stall`]) nothing is made between, and the
    /// real frame is not held.
    fn show(&mut self, show: Show, shows: &Receiver<Show>) -> Option<Show> {
        self.fit(show.job.size, show.job.format);
        let gap = self.last_at.replace(show.job.at).map(|last| show.job.at.saturating_duration_since(last));
        let ui = show.job.slot.ui.as_ref().zip(show.job.ui_view);
        let mut early = None;
        let mut generated_at = None;
        let fresh = gap.is_some_and(|gap| gap <= stall());
        // With diagnostics, the frame made before a real one the host saves
        // (`crate::capture`) is saved too, as shown, to set the two side by
        // side.
        let frame = show.job.frame;
        #[cfg(feature = "diagnostics")]
        let made = (crate::capture::folder().is_some() && (crate::capture::wanted(frame) || crate::capture::listed(frame)))
            .then(|| format!("made-{frame}"));
        #[cfg(not(feature = "diagnostics"))]
        let made: Option<String> = {
            let _ = frame;
            None
        };
        if let Some(g) = show.generated.as_ref().filter(|_| fresh)
            && self.present(&show, (&g.texture, DXGI_FORMAT_R16G16B16A16_FLOAT), ui, made.as_deref())
        {
            STATS.generated.fetch_add(1, Ordering::Relaxed);
            let mut at = Instant::now();
            if pacing()
                && let Some(gap) = gap
            {
                // The hold counts from when the generated frame is done on
                // the card (afmf-linux's): it shows no sooner, and under a
                // busy card that is milliseconds after its `Present`.
                let bound = (2 * max_hold()).as_millis() as u32;
                if !reach(&self.fence, self.value, self.event, bound) {
                    STATS.late.fetch_add(1, Ordering::Relaxed);
                }
                at = Instant::now();
                let since_real = self.last_real.map_or(gap / 2, |r| at.saturating_duration_since(r));
                let hold = (since_real / 2 + gap / 4).min(max_hold());
                // And the real frame never later than a frame after it came
                // (afmf-linux's bound: a starved card piles no latency up).
                let until = (at + hold).min(show.job.at + gap);
                match shows.recv_timeout(until.saturating_duration_since(Instant::now())) {
                    Ok(next) => early = Some(next),
                    Err(RecvTimeoutError::Timeout | RecvTimeoutError::Disconnected) => {}
                }
            }
            generated_at = Some(at);
        }
        if self.present(&show, (&show.job.slot.scene, show.job.scene_view), ui, None) {
            let at = Instant::now();
            STATS.real.fetch_add(1, Ordering::Relaxed);
            let latency = at.saturating_duration_since(show.job.at).as_micros() as u64;
            STATS.latency_us.fetch_add(latency, Ordering::Relaxed);
            STATS.latency_n.fetch_add(1, Ordering::Relaxed);
            STATS.latency_max_us.fetch_max(latency, Ordering::Relaxed);
            if let (Some(g), Some(r)) = (generated_at, self.last_real) {
                // Late (positive) or early against midway.
                let mid = r + at.saturating_duration_since(r) / 2;
                let off = if g >= mid { g.duration_since(mid).as_micros() as i64 } else { -(mid.duration_since(g).as_micros() as i64) };
                STATS.pace_us.fetch_add(off.unsigned_abs(), Ordering::Relaxed);
                STATS.pace_n.fetch_add(1, Ordering::Relaxed);
                STATS.pace_max_us.fetch_max(off.unsigned_abs(), Ordering::Relaxed);
                STATS.pace_signed.fetch_add(off as u64, Ordering::Relaxed);
            }
            self.last_real = Some(at);
        }
        self.passed(show);
        early
    }

    /// The swap chain's buffers made again for frames of another size or
    /// format (after everything of ours has run).
    fn fit(&mut self, size: (u32, u32), format: DXGI_FORMAT) {
        if (self.size, self.format) == (size, format) {
            return;
        }
        if !reach(&self.fence, self.value, self.event, PATIENCE_MS) {
            fail(format_args!("our presenting queue did not finish within {PATIENCE_MS} ms before a resize"));
        }
        for l in &mut self.lists {
            l.kept.clear();
        }
        // SAFETY: none of the swap chain's buffers is held (the lists that
        // named them have run and let go).
        let resized = unsafe { self.swap.ResizeBuffers(self.buffers, size.0, size.1, format, DXGI_SWAP_CHAIN_FLAG(0)) };
        match resized {
            Ok(()) => {
                if self.format != format {
                    self.composer = None;
                    self.no_composer = None;
                }
                (self.size, self.format) = (size, format);
                tracing::info!(width = size.0, height = size.1, format = format.0, "frame interpolation: the swap chain's buffers were made again for another size or format");
            }
            Err(e) => {
                static ONCE: AtomicBool = AtomicBool::new(false);
                if !ONCE.swap(true, Ordering::Relaxed) {
                    tracing::warn!(error = %e, width = size.0, height = size.1, "frame interpolation: the swap chain was not resized");
                }
            }
        }
    }

    /// Composes `scene` with `ui` over it into the next back buffer and
    /// presents it; true if the swap chain took it. With `save_as`, the
    /// back buffer is read back as composed and saved under that name once
    /// it has run (`crate::capture`; composed frames only).
    fn present(
        &mut self,
        show: &Show,
        scene: (&ID3D12Resource, DXGI_FORMAT),
        ui: Option<(&ID3D12Resource, DXGI_FORMAT)>,
        save_as: Option<&str>,
    ) -> bool {
        let Some(host) = crate::host::host() else { return false };
        if self.composer.is_none() && self.no_composer != Some(self.format) {
            match crate::compose::Composer::new(host, self.format) {
                Ok(c) => self.composer = Some(c),
                Err(e) => {
                    tracing::warn!(error = %e, format = self.format.0, "frame interpolation: no composer for the swap chain's format; frames copied, generated ones and the interface left out");
                    self.no_composer = Some(self.format);
                }
            }
        }
        let i = self.next_list;
        self.next_list = (i + 1) % SHOW_LISTS;
        if !reach(&self.fence, self.lists[i].done_at, self.event, PATIENCE_MS) {
            fail(format_args!("a presenting list of ours did not finish within {PATIENCE_MS} ms"));
            return false;
        }
        self.lists[i].kept.clear();
        // SAFETY: our swap chain (this thread alone uses it), our list (its
        // last run finished), live textures kept until it has run.
        unsafe {
            let index = self.swap.GetCurrentBackBufferIndex();
            let Ok(back) = self.swap.GetBuffer::<ID3D12Resource>(index) else {
                return false;
            };
            let entry = &mut self.lists[i];
            if entry.allocator.Reset().is_err() || entry.list.Reset(&entry.allocator, None).is_err() {
                fail(format_args!("a presenting list of ours could not be reset"));
                return false;
            }
            let l = &entry.list;
            let size = self.size;
            // With diagnostics and `save_as`: the composed frame read back,
            // saved once the list has run.
            #[cfg(feature = "diagnostics")]
            let mut read = None;
            #[cfg(not(feature = "diagnostics"))]
            let _ = save_as;
            match self.composer.as_mut() {
                Some(composer) => {
                    l.ResourceBarrier(&[crate::host::transition(&back, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_RENDER_TARGET)]);
                    if let Err(e) = composer.record(host, i, l, scene, ui, &back, size) {
                        let _ = l.Close();
                        fail(format_args!("the composition could not be recorded ({e})"));
                        return false;
                    }
                    #[cfg(feature = "diagnostics")]
                    if save_as.is_some() {
                        l.ResourceBarrier(&[crate::host::transition(&back, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                        read = crate::capture::read_back(&host.device, l, &back);
                        l.ResourceBarrier(&[crate::host::transition(&back, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET)]);
                    }
                    l.ResourceBarrier(&[crate::host::transition(&back, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PRESENT)]);
                }
                None => {
                    // (Only a real frame's scene is of the swap chain's family.)
                    if family(scene.0.GetDesc().Format) != family(self.format) {
                        let _ = l.Close();
                        return false;
                    }
                    l.ResourceBarrier(&[crate::host::transition(&back, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_DEST)]);
                    copy_first(l, &back, scene.0);
                    l.ResourceBarrier(&[crate::host::transition(&back, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PRESENT)]);
                }
            }
            if l.Close().is_err() {
                fail(format_args!("a presenting list of ours could not be closed"));
                return false;
            }
            for kept in [Some(&back), Some(scene.0), ui.map(|u| u.0)].into_iter().flatten() {
                if let Ok(k) = kept.cast() {
                    entry.kept.push(k);
                }
            }
            let _ = self.queue.Wait(&self.host_fence, show.job.after);
            let _ = self.queue.Wait(&self.computed, show.computed);
            let Ok(run) = l.cast::<ID3D12CommandList>() else { return false };
            self.queue.ExecuteCommandLists(&[Some(run)]);
            drop(back);
            let status = self.swap.Present(0, DXGI_PRESENT(0));
            self.value += 1;
            let _ = self.queue.Signal(&self.fence, self.value);
            self.lists[i].done_at = self.value;
            // The frame read back (`save_as`): saved once its list has run
            // (a frame of hundreds is waited for here); if it has not run in
            // time, its buffer stays with the list until it has, unsaved.
            #[cfg(feature = "diagnostics")]
            if let (Some((buffer, footprint)), Some(name)) = (read, save_as) {
                if reach(&self.fence, self.value, self.event, PATIENCE_MS) {
                    crate::capture::save_read_back_as(name, &buffer, &footprint);
                } else if let Ok(k) = buffer.cast() {
                    self.lists[i].kept.push(k);
                }
            }
            if status != S_OK && status != self.status {
                tracing::warn!(?status, "frame interpolation: the swap chain did not present the frame");
            }
            self.status = status;
            status == S_OK
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every pass compiles with FXC, as at run time (no card needed).
    #[test]
    fn every_pass_compiles() {
        for pass in USED {
            if let Err(e) = compile(pass) {
                panic!("{e}");
            }
        }
    }

    #[test]
    fn tables_fit_and_do_not_overlap() {
        let mut all = vec![table_clear(), table_divergence()];
        for p in 0..2 {
            all.push(table_histogram(p));
            for k in 0..LEVELS {
                all.push(table_search(p, k));
                if k > 0 {
                    all.push(table_scale(p, k));
                }
            }
        }
        for k in 0..LEVELS {
            all.push(table_filter(k));
        }
        for i in 0..LISTS {
            all.push(table_luma(i));
            all.push(table_synth(i));
        }
        let n = all.len();
        all.sort_unstable();
        all.dedup();
        assert_eq!(all.len(), n, "two passes share a table");
        assert!(all.iter().all(|&t| t < TABLES));
    }

    fn half_to_f32(h: u16) -> f32 {
        let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
        let exp = i32::from((h >> 10) & 0x1f);
        let frac = f32::from(h & 0x3ff);
        sign * match exp {
            0 => frac * 2f32.powi(-24),
            31 => f32::INFINITY,
            _ => (1.0 + frac / 1024.0) * 2f32.powi(exp - 15),
        }
    }

    /// A gray pattern of random 4x4 tiles, moved `shift` pixels right.
    fn pattern(x: i32, y: i32, shift: i32) -> u8 {
        let (tx, ty) = ((x - shift).div_euclid(4) as u32, y.div_euclid(4) as u32);
        let mut v = tx.wrapping_mul(0x9e37_79b1) ^ ty.wrapping_mul(0x85eb_ca77);
        v ^= v >> 15;
        v = v.wrapping_mul(0x2c1b_3c6d);
        v ^= v >> 12;
        (32 + (v % 192)) as u8
    }

    /// The worker on the software adapter (no card, no game): a pattern
    /// moving 8 pixels a frame comes out moved 4, not as a blend of both.
    /// `VICTORY_INTERP_TEST_DEBUG=1` runs it under the D3D12 debug layer.
    #[test]
    fn a_moving_pattern_is_generated_halfway_on_warp() {
        let _turn = crate::indirect::tests::warp_turn();
        // SAFETY: plain DXGI and D3D12 creation.
        let device = unsafe {
            if switch("VICTORY_INTERP_TEST_DEBUG").as_deref() == Some("1") {
                let mut debug: Option<ID3D12Debug> = None;
                if D3D12GetDebugInterface(&mut debug).is_ok()
                    && let Some(debug) = debug
                {
                    debug.EnableDebugLayer();
                }
            }
            let Ok(factory) = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0)) else {
                eprintln!("skipping: no DXGI factory");
                return;
            };
            let Ok(adapter) = factory.EnumWarpAdapter::<IDXGIAdapter>() else {
                eprintln!("skipping: no software adapter");
                return;
            };
            let mut device: Option<ID3D12Device> = None;
            if D3D12CreateDevice(&adapter, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0, &mut device).is_err() {
                eprintln!("skipping: no D3D12 device on the software adapter");
                return;
            }
            let device = device.unwrap();
            if let Ok(queue) = device.cast::<ID3D12InfoQueue1>() {
                unsafe extern "system" fn said(
                    _category: D3D12_MESSAGE_CATEGORY,
                    _severity: D3D12_MESSAGE_SEVERITY,
                    _id: D3D12_MESSAGE_ID,
                    description: windows::core::PCSTR,
                    _context: *mut core::ffi::c_void,
                ) {
                    // SAFETY: the layer's NUL-terminated text.
                    eprintln!("debug layer says: {}", unsafe { description.display() });
                }
                let mut cookie = 0;
                let _ = queue.RegisterMessageCallback(Some(said), D3D12_MESSAGE_CALLBACK_FLAG_NONE, std::ptr::null_mut(), &mut cookie);
            }
            device
        };
        moving_pattern(&device, (256, 192), 10);
    }

    /// A square moving over a still background: no worse at its edges with
    /// occlusion handling than with the current pixel unmoved, on the card
    /// (the software adapter's would be the same code, and slow).
    #[cfg(feature = "diagnostics")]
    #[test]
    fn a_square_over_a_background_on_the_card() {
        let Some(host) = crate::host::host() else {
            eprintln!("skipping the interpolation check: no D3D12 device");
            return;
        };
        occluding_square(&host.device);
    }

    /// The same on the host GPU.
    #[cfg(feature = "diagnostics")]
    #[test]
    fn a_moving_pattern_is_generated_halfway_on_the_card() {
        let Some(host) = crate::host::host() else {
            eprintln!("skipping the interpolation check: no D3D12 device");
            return;
        };
        moving_pattern(&host.device, (256, 192), 10);
    }

    /// Our GPU time for flow and synthesis at the title's 1280x720, on the
    /// card (`cargo test ... interp -- --ignored --nocapture`).
    #[cfg(feature = "diagnostics")]
    #[test]
    #[ignore]
    fn time_on_the_card_at_720p() {
        let Some(host) = crate::host::host() else { return };
        moving_pattern(&host.device, (1280, 720), 40);
    }

    /// The whole of it on the card, as the host's present uses it: slots,
    /// the copy's fence, the worker and the presenter with its swap chain on
    /// a small window of its own, shown for a second (`-- --ignored`; with
    /// `VICTORY_D3D12_DEBUG=1` the debug layer's errors fail it).
    #[cfg(feature = "diagnostics")]
    #[test]
    #[ignore]
    fn frames_go_through_the_presenter() {
        use windows::Win32::UI::WindowsAndMessaging::{CreateWindowExW, DestroyWindow, WINDOW_EX_STYLE, WS_POPUP, WS_VISIBLE};
        let Some(host) = crate::host::host() else { return };
        let device = &host.device;
        const W: u32 = 256;
        const H: u32 = 192;
        let format = DXGI_FORMAT_R8G8B8A8_UNORM;
        // SAFETY: test objects of our own, waited for before they go.
        unsafe {
            let hwnd = CreateWindowExW(WINDOW_EX_STYLE(0), windows::core::w!("STATIC"), windows::core::w!("interp test"), WS_POPUP | WS_VISIBLE, 0, 0, W as i32, H as i32, None, None, None, None)
                .unwrap();
            let prepared = Prepared::new(device).unwrap();
            let factory: IDXGIFactory2 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
            let desc = DXGI_SWAP_CHAIN_DESC1 {
                Width: W,
                Height: H,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
                BufferCount: 3,
                SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
                ..Default::default()
            };
            let swap = factory.CreateSwapChainForHwnd(&prepared.queue, hwnd, &desc, None, None).unwrap().cast::<IDXGISwapChain3>().unwrap();
            let mut interp = prepared.start(device, swap, (W, H), format, 3).unwrap();
            // (The shaders compile meanwhile: about 1.8 s on the Ally, in
            // game, more beside other tests.)
            std::thread::sleep(Duration::from_millis(4000));
            let queue: ID3D12CommandQueue =
                device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).unwrap();
            list.Close().unwrap();
            let source = texture(device, (W, H), format, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE).unwrap();
            let scene_desc = source.GetDesc();
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let event = event().unwrap();
            let mut handed = 0;
            for n in 0..20u64 {
                let Some(slot) = interp.slot(device, &scene_desc, None) else {
                    eprintln!("frame {n}: no slot (shown {})", interp.shown.GetCompletedValue());
                    std::thread::sleep(Duration::from_millis(33));
                    continue;
                };
                // A different clear each frame stands for the title's copy.
                reach(&fence, n, event, 5000);
                allocator.Reset().unwrap();
                list.Reset(&allocator, None).unwrap();
                list.ResourceBarrier(&[crate::host::transition(&source, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET)]);
                let rtv = host.rtv(Some(&source), None);
                let v = (n % 5) as f32 / 5.0;
                list.ClearRenderTargetView(rtv, &[v, 1.0 - v, 0.5, 1.0], None);
                list.ResourceBarrier(&[crate::host::transition(&source, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                // Every other frame copied by a list of ours, as at the
                // present by default ([`Interp::copy`]).
                let ours = n % 2 == 0;
                if !ours {
                    copy_first(&list, &slot.scene, &source);
                }
                list.Close().unwrap();
                queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
                queue.Signal(&fence, n + 1).unwrap();
                let after = if ours {
                    interp.copy(device, &queue, &slot, (&source, D3D12_RESOURCE_STATE_COPY_SOURCE), None).expect("a list of ours for the copy")
                } else {
                    interp.copied(&queue).unwrap()
                };
                if interp.hand(slot, format, None, after, (W, H), format, n) {
                    handed += 1;
                } else {
                    eprintln!("frame {n}: the worker was behind");
                }
                std::thread::sleep(Duration::from_millis(33));
            }
            std::thread::sleep(Duration::from_millis(500));
            eprintln!(
                "fences: copies {} of {}, shown {}, slots free at {:?}",
                interp.host_fence.GetCompletedValue(),
                interp.host_value,
                interp.shown.GetCompletedValue(),
                interp.ring.iter().map(|s| s.free_at.load(Ordering::Relaxed)).collect::<Vec<_>>()
            );
            let (real, generated, skipped) = (
                STATS.real.load(Ordering::Relaxed),
                STATS.generated.load(Ordering::Relaxed),
                STATS.skipped.load(Ordering::Relaxed),
            );
            eprintln!("{handed} handed; presents taken: {real} real, {generated} generated; {skipped} skipped");
            device.GetDeviceRemovedReason().unwrap();
            assert!(!FAILED.load(Ordering::Acquire), "generation failed");
            assert!(handed >= 15, "frames were let go: {handed} handed of 20");
            assert!(generated >= 10, "only {generated} generated frames presented");
            if let Some(first) = host.log_messages() {
                panic!("debug layer: {first}");
            }
            drop(interp);
            std::thread::sleep(Duration::from_millis(200));
            let _ = DestroyWindow(hwnd);
        }
    }

    /// A gray pattern of random 4x4 tiles moving 8 pixels a frame comes out
    /// moved 4 between two frames, not as a blend of both.
    #[allow(non_snake_case)]
    fn moving_pattern(device: &ID3D12Device, (W, H): (u32, u32), frames: u64) {
        let got = last_generated(device, (W, H), frames, true, &|x, y, n| pattern(x, y, 8 * n as i32));
        let shift = 8 * (frames - 1) as i32;
        let (mut moved, mut blended, mut count) = (0.0f64, 0.0f64, 0u32);
        for y in 16..H as i32 - 16 {
            for x in 32..W as i32 - 32 {
                let g = got[(y as u32 * W + x as u32) as usize];
                let want = f64::from(pattern(x, y, shift - 4));
                let blend = 0.5 * (f64::from(pattern(x, y, shift)) + f64::from(pattern(x, y, shift - 8)));
                moved += (g - want).abs();
                blended += (blend - want).abs();
                count += 1;
            }
        }
        let (moved, blended) = (moved / f64::from(count), blended / f64::from(count));
        eprintln!("generated frame off the halfway pattern by {moved:.2} levels on average (a blend: {blended:.2})");
        assert!(moved < 2.0 && moved * 5.0 < blended, "not interpolated: {moved:.2} against a blend's {blended:.2}");
    }

    /// A 64-pixel square of its own pattern moving 16 pixels a frame over a
    /// still background: what it covers and uncovers between two frames.
    fn square(x: i32, y: i32, n: u64) -> u8 {
        let left = 64 + 16 * n as i32;
        if (left..left + 64).contains(&x) && (64..128).contains(&y) {
            pattern(x - left + 1000, y + 1000, 0) / 2
        } else {
            pattern(x, y, 0)
        }
    }

    /// The square's edges: how far off the halfway frame the generated one
    /// is in the strips the square covers and uncovers (and around them),
    /// with occlusion handling and with afmf-linux's current pixel instead.
    #[allow(non_snake_case)]
    fn occluding_square(device: &ID3D12Device) {
        const W: u32 = 256;
        const H: u32 = 192;
        let frames = 8u64;
        let last = frames - 1;
        // Halfway between frames `last - 1` and `last`: the square moved 8.
        let left = 64 + 16 * last as i32 - 8;
        let want = |x: i32, y: i32| {
            if (left..left + 64).contains(&x) && (64..128).contains(&y) {
                pattern(x - left + 1000, y + 1000, 0) / 2
            } else {
                pattern(x, y, 0)
            }
        };
        let mut errors = Vec::new();
        for occlusion in [true, false] {
            let got = last_generated(device, (W, H), frames, occlusion, &square);
            let (mut sum, mut count) = (0.0f64, 0u32);
            for y in 56..136 {
                for x in (left - 24..left + 8).chain(left + 56..left + 88) {
                    sum += (got[(y as u32 * W + x as u32) as usize] - f64::from(want(x, y))).abs();
                    count += 1;
                }
            }
            errors.push(sum / f64::from(count));
        }
        eprintln!("about the square's edges: off by {:.2} levels with occlusion handling, {:.2} without", errors[0], errors[1]);
        assert!(errors[0] <= errors[1], "occlusion handling made the edges worse: {:.2} against {:.2}", errors[0], errors[1]);
    }

    /// Frames `0..frames` of `scene_at` through the worker; the last
    /// generated frame's green, 0 to 255, row by row.
    #[allow(non_snake_case)]
    fn last_generated(
        device: &ID3D12Device,
        (W, H): (u32, u32),
        frames: u64,
        occlusion: bool,
        scene_at: &dyn Fn(i32, i32, u64) -> u8,
    ) -> Vec<f64> {
        let prepared = Prepared::new(device).unwrap();
        let mut worker = Worker::new(device, &prepared).unwrap();
        worker.passes = Some(Passes::new(device).unwrap());
        worker.occlusion = occlusion;
        let event = event().unwrap();
        // SAFETY: test objects of our own, waited for before they go.
        unsafe {
            let queue: ID3D12CommandQueue =
                device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).unwrap();
            list.Close().unwrap();
            let buffer = |heap: D3D12_HEAP_TYPE, bytes: u64, state| {
                let mut made: Option<ID3D12Resource> = None;
                device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() },
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                            Width: bytes,
                            Height: 1,
                            DepthOrArraySize: 1,
                            MipLevels: 1,
                            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                            ..Default::default()
                        },
                        state,
                        None,
                        &mut made,
                    )
                    .unwrap();
                made.unwrap()
            };
            let pitch = W * 4;
            let upload = buffer(D3D12_HEAP_TYPE_UPLOAD, u64::from(pitch * H), D3D12_RESOURCE_STATE_GENERIC_READ);
            let pitch16 = (W * 8).next_multiple_of(256);
            let back = buffer(D3D12_HEAP_TYPE_READBACK, u64::from(pitch16 * H), D3D12_RESOURCE_STATE_COPY_DEST);
            let mut last = Vec::new();
            for n in 0..frames {
                let scene = texture(device, (W, H), DXGI_FORMAT_R8G8B8A8_TYPELESS, D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS, D3D12_RESOURCE_STATE_COMMON)
                    .unwrap();
                let mut at = std::ptr::null_mut();
                upload.Map(0, None, Some(&mut at)).unwrap();
                let bytes = std::slice::from_raw_parts_mut(at.cast::<u8>(), (pitch * H) as usize);
                for y in 0..H as i32 {
                    for x in 0..W as i32 {
                        let v = scene_at(x, y, n);
                        let i = (y as u32 * pitch + x as u32 * 4) as usize;
                        bytes[i..i + 4].copy_from_slice(&[v, v, v, 255]);
                    }
                }
                upload.Unmap(0, None);
                allocator.Reset().unwrap();
                list.Reset(&allocator, None).unwrap();
                let to = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&scene),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                let from = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&upload),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: 0,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                                Width: W,
                                Height: H,
                                Depth: 1,
                                RowPitch: pitch,
                            },
                        },
                    },
                };
                list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                list.Close().unwrap();
                queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
                queue.Signal(&prepared.host_fence, n + 1).unwrap();
                let slot = Arc::new(Slot { scene, ui: None, free_at: AtomicU64::new(HELD) });
                let job = Job {
                    slot,
                    scene_view: DXGI_FORMAT_R8G8B8A8_UNORM,
                    ui_view: None,
                    after: n + 1,
                    size: (W, H),
                    format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    at: Instant::now(),
                    frame: n,
                };
                let show = worker.work(job);
                assert!(!FAILED.load(Ordering::Acquire), "generation failed");
                assert!(reach(&prepared.computed, show.computed, event, 20000), "the flow did not run");
                if let Err(e) = device.GetDeviceRemovedReason() {
                    debug_messages(device);
                    panic!("device removed after frame {n}: {e}");
                }
                let Some(generated) = show.generated else {
                    assert_eq!(n, 0, "frame {n} without a generated frame");
                    continue;
                };
                generated.free_at.store(0, Ordering::Release);
                if n + 1 < frames {
                    continue;
                }
                // The last one read back.
                allocator.Reset().unwrap();
                list.Reset(&allocator, None).unwrap();
                let to = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&back),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: 0,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
                                Width: W,
                                Height: H,
                                Depth: 1,
                                RowPitch: pitch16,
                            },
                        },
                    },
                };
                let from = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&generated.texture),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                list.Close().unwrap();
                queue.Wait(&prepared.computed, show.computed).unwrap();
                queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
                queue.Signal(&prepared.host_fence, 1000).unwrap();
                assert!(reach(&prepared.host_fence, 1000, event, 5000), "the read-back did not run");
                device.GetDeviceRemovedReason().unwrap();
                let mut at = std::ptr::null_mut();
                back.Map(0, None, Some(&mut at)).unwrap();
                for y in 0..H {
                    for x in 0..W {
                        let p = at.cast::<u8>().add((y * pitch16 + x * 8) as usize).cast::<u16>();
                        last.push(f64::from(half_to_f32(p.add(1).read_unaligned())) * 255.0);
                    }
                }
                back.Unmap(0, None);
            }
            assert_eq!(last.len(), (W * H) as usize, "the last frame was not generated");
            assert!(reach(&prepared.computed, worker.value, event, 5000));
            for i in 0..LISTS {
                worker.read_stamps(i);
            }
            let (ns, n) = (STATS.gpu_ns.swap(0, Ordering::Relaxed), STATS.gpu_n.swap(0, Ordering::Relaxed));
            eprintln!("{W}x{H}: flow and synthesis {:.3} ms a frame on the GPU ({n} timed)", ns as f64 / 1e6 / n.max(1) as f64);
            for (name, s) in STAGE_NAMES.iter().zip(&STAGE_NS) {
                eprintln!("  {name}: {:.3} ms", s.swap(0, Ordering::Relaxed) as f64 / 1e6 / n.max(1) as f64);
            }
            debug_messages(device);
            last
        }
    }

    /// The debug layer's messages, if it is on.
    fn debug_messages(device: &ID3D12Device) {
        let Ok(queue) = device.cast::<ID3D12InfoQueue>() else { return };
        // SAFETY: the debug layer's own queue; buffers of the size it asks.
        unsafe {
            let _ = queue.SetBreakOnSeverity(D3D12_MESSAGE_SEVERITY_ERROR, false);
            let _ = queue.SetBreakOnSeverity(D3D12_MESSAGE_SEVERITY_CORRUPTION, false);
            for i in 0..queue.GetNumStoredMessages().min(40) {
                let mut len = 0usize;
                if queue.GetMessage(i, None, &mut len).is_err() || len == 0 {
                    continue;
                }
                let mut buffer = vec![0u64; len.div_ceil(8)];
                let message = buffer.as_mut_ptr().cast::<D3D12_MESSAGE>();
                if queue.GetMessage(i, Some(message), &mut len).is_ok() {
                    let m = &*message;
                    let text = std::slice::from_raw_parts(m.pDescription.cast::<u8>(), m.DescriptionByteLength.saturating_sub(1));
                    eprintln!("debug layer: {}", String::from_utf8_lossy(text));
                }
            }
            queue.ClearStoredMessages();
        }
    }

    #[test]
    fn planes_are_copied_into_their_typeless_family() {
        assert_eq!(family(DXGI_FORMAT_R8G8B8A8_UNORM_SRGB), DXGI_FORMAT_R8G8B8A8_TYPELESS);
        assert_eq!(family(DXGI_FORMAT_B8G8R8A8_UNORM), DXGI_FORMAT_B8G8R8A8_TYPELESS);
        assert_eq!(family(DXGI_FORMAT_R10G10B10A2_UNORM), DXGI_FORMAT_R10G10B10A2_TYPELESS);
        assert_eq!(family(DXGI_FORMAT_R16G16B16A16_FLOAT), DXGI_FORMAT_R16G16B16A16_TYPELESS);
        assert_eq!(family(DXGI_FORMAT_R11G11B10_FLOAT), DXGI_FORMAT_R11G11B10_FLOAT);
    }
}
