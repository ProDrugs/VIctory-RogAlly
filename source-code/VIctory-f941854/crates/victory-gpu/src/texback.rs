//! Textures shaders write that the title's own code then reads on the CPU.
//! On the console the CPU and the GPU share memory, so what a compute pass
//! stores into a texture is in title memory for the CPU to read. Here it stays
//! in the texture's host copy. The title's ocean is one: its wave passes write
//! a 256x256 height map (R32_FLOAT) and a displacement map (R32G32_FLOAT), and
//! its CPU code samples both, which is what boats float on; it read memory
//! nothing had written (run rw1, `VICTORY_READ_WATCH=1`: about 30 places in
//! the title read those two kinds), and boats sank.
//!
//! For textures of the kinds in `VICTORY_TEXTURE_BACK` (comma-separated
//! `<width>x<height>f<format>`; unset or `1`: the four water formats found by
//! the upstream trace; `0`: none), a list in which shaders write one copies it
//! into a read-back buffer of ours when it closes, and once the list has run
//! the texels are tiled into the texture's title memory in the console's
//! layout, as the console's GPU would have left them.
//!
//! shortcut: by kind, not by texture: textures of those kinds the title never
//! reads are copied back too (about a megabyte per such list). The copy shows
//! what the list's last write left; a title read in between sees the frame
//! before, as it would before the console's GPU has run.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use windows::Win32::Graphics::Direct3D12::*;

use crate::object::This;

/// The kinds copied back: (width, height, format).
fn kinds() -> &'static [(u64, u32, u32)] {
    static KINDS: OnceLock<Vec<(u64, u32, u32)>> = OnceLock::new();
    KINDS.get_or_init(|| {
        const DEFAULT: &str = "256x256f41,256x256f16,64x64f16,128x128f36";
        let list = match std::env::var("VICTORY_TEXTURE_BACK").as_deref() {
            Ok("1") | Err(_) => DEFAULT.to_owned(),
            Ok(spec) => spec.to_owned(),
        };
        let kinds: Vec<(u64, u32, u32)> = list
            .split(',')
            .filter_map(|k| {
                let (size, format) = k.trim().split_once('f')?;
                let (w, h) = size.split_once('x')?;
                Some((w.parse().ok()?, h.parse().ok()?, format.parse().ok()?))
            })
            .collect();
        if !kinds.is_empty() {
            tracing::info!(?kinds, "textures of these kinds that shaders write are copied back into title memory (VICTORY_TEXTURE_BACK)");
        }
        kinds
    })
}

/// Whether title texture `resource` is of a kind copied back and, with
/// `VICTORY_TEXBACK_PLAIN`, lies in memory the title's CPU is to read
/// ([`plain_only`]).
pub(crate) fn wanted(resource: This) -> bool {
    let kinds = kinds();
    if kinds.is_empty() || !crate::resource::texture_kind(resource).is_some_and(|k| kinds.contains(&k)) {
        return false;
    }
    if plain_only()
        && let Some((memory, _)) = crate::resource::texture_memory(resource)
        && left_out(memory as usize)
    {
        return false;
    }
    true
}

/// An outstanding write to a specific allocation. Mapping and resource
/// changes invalidate only the writes that could touch the replaced memory.
struct Ticket {
    owner: usize,
    at: usize,
    end: usize,
    valid: AtomicBool,
}

static TICKETS: Mutex<Vec<Weak<Ticket>>> = Mutex::new(Vec::new());
static TRACKING: AtomicBool = AtomicBool::new(false);

fn track(owner: usize, at: usize, end: usize) -> Arc<Ticket> {
    let ticket = Arc::new(Ticket { owner, at, end, valid: AtomicBool::new(true) });
    let mut tickets = TICKETS.lock().unwrap_or_else(|e| e.into_inner());
    tickets.retain(|weak| weak.strong_count() != 0);
    tickets.push(Arc::downgrade(&ticket));
    TRACKING.store(true, Ordering::Relaxed);
    ticket
}

fn invalidate(matches: impl Fn(&Ticket) -> bool) {
    if !TRACKING.load(Ordering::Relaxed) {
        return;
    }
    TICKETS.lock().unwrap_or_else(|e| e.into_inner()).retain(|weak| {
        let Some(ticket) = weak.upgrade() else { return false };
        if matches(&ticket) {
            ticket.valid.store(false, Ordering::Release);
        }
        true
    });
}

pub(crate) fn released(owner: usize) {
    invalidate(|ticket| ticket.owner == owner);
}

pub(crate) fn replaced(at: usize) {
    invalidate(|ticket| ticket.at == at);
}

pub(crate) fn remapped(at: usize, len: usize) {
    let end = at.saturating_add(len);
    invalidate(|ticket| at < ticket.end && ticket.at < end);
}

pub(crate) struct Target {
    pub(crate) copy: Arc<crate::resource::HostTexture>,
    layout: victory_formats::texture::Layout,
    ticket: Arc<Ticket>,
    /// The title's width, height and format, for [`count`].
    #[cfg(feature = "diagnostics")]
    kind: count::Kind,
}

impl Target {
    pub(crate) fn new(resource: This) -> Option<Self> {
        // Keep the host copy independently of the title's resource lifetime.
        let copy = crate::resource::host_copy(resource)?;
        let _mapping = crate::watch::title_memory_reading();
        let (layout, at, size) = crate::resource::title_texture(resource)?;
        let end = at.checked_add(size).filter(|&end| at != 0 && end > at)?;
        let ticket = track(resource as usize, at, end);
        Some(Self {
            copy,
            layout,
            ticket,
            #[cfg(feature = "diagnostics")]
            kind: crate::resource::texture_kind(resource).unwrap_or_default(),
        })
    }

    pub(crate) fn owner(&self) -> usize { self.ticket.owner }
}

/// The readback resources and the allocation the pixels belong to.
pub(crate) struct Back {
    buffer: ID3D12Resource,
    footprints: Vec<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>,
    rows: Vec<u32>,
    mips: u32,
    layout: victory_formats::texture::Layout,
    ticket: Arc<Ticket>,
    /// For [`count`]: the texture's kind and the frame the copy was recorded
    /// in (the frames presented by then).
    #[cfg(feature = "diagnostics")]
    noted: (count::Kind, u64),
}

impl Back {
    pub(crate) fn range(&self) -> (usize, usize) {
        (self.ticket.at, self.ticket.end)
    }
}

/// Records a host copy from a texture already in COPY_SOURCE.
pub(crate) fn record(list: &ID3D12GraphicsCommandList, target: Target) -> Option<Back> {
    if !target.ticket.valid.load(Ordering::Acquire) {
        return None;
    }
    let host = crate::host::host()?;
    let texture = &target.copy.texture;
    // SAFETY: a live texture kept through the command list's state tracking.
    let desc = unsafe { texture.GetDesc() };
    let mips = u32::from(desc.MipLevels.max(1));
    let subresources = mips * u32::from(desc.DepthOrArraySize.max(1));
    let n = subresources as usize;
    let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); n];
    let mut rows = vec![0u32; n];
    let mut total = 0u64;
    // SAFETY: out arrays of `n` entries.
    unsafe {
        host.device.GetCopyableFootprints(
            &desc,
            0,
            subresources,
            0,
            Some(footprints.as_mut_ptr()),
            Some(rows.as_mut_ptr()),
            None,
            Some(&mut total),
        )
    };
    // The last footprint's advertised extent can omit row-end padding.
    // The tiler reads a pitched slice, so the mapped buffer must include it.
    for (footprint, &rows) in footprints.iter().zip(&rows) {
        let format = footprint.Footprint;
        let pitched = u64::from(format.RowPitch)
            .checked_mul(u64::from(rows))?
            .checked_mul(u64::from(format.Depth))?;
        total = total.max(footprint.Offset.checked_add(pitched)?);
    }
    let buffer = host.read_back_buffer(total)?;
    for (i, footprint) in footprints.iter().enumerate() {
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(&buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *footprint },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: i as u32 },
        };
        // SAFETY: an open list; the texture is in the copy-source state.
        unsafe { list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
    }
    Some(Back {
        buffer,
        footprints,
        rows,
        mips,
        layout: target.layout,
        ticket: target.ticket,
        #[cfg(feature = "diagnostics")]
        noted: (target.kind, crate::queue::presented()),
    })
}

/// Once the list has run, tile its texels back into the same title allocation.
pub(crate) fn land(back: &Back) {
    static COPIED: AtomicU64 = AtomicU64::new(0);
    static STALE: AtomicU64 = AtomicU64::new(0);
    let _mapping = crate::watch::title_memory_reading();
    let _ticket_guard = TICKETS.lock().unwrap_or_else(|e| e.into_inner());
    if !back.ticket.valid.load(Ordering::Acquire) {
        let skipped = STALE.fetch_add(1, Ordering::Relaxed) + 1;
        if skipped.is_power_of_two() {
            tracing::info!(skipped, "skipping texture readbacks whose title allocation changed");
        }
        return;
    }
    let (at, end) = back.range();
    let size = end - at;
    let mut tiled = vec![0u8; size];
    // Keep title bytes the subresources do not cover.
    if !crate::host::read_into(at as *const u8, &mut tiled) {
        return;
    }
    let mut data = std::ptr::null_mut();
    // SAFETY: our read-back buffer, written by the list that has run.
    unsafe {
        if back.buffer.Map(0, None, Some(&mut data)).is_err() || data.is_null() {
            return;
        }
    }
    for (i, (footprint, &rows)) in back.footprints.iter().zip(&back.rows).enumerate() {
        let (mip, slice) = (i as u32 % back.mips, i as u32 / back.mips);
        let f = footprint.Footprint;
        let pitch = f.RowPitch as usize;
        let len = pitch * rows as usize * f.Depth as usize;
        // SAFETY: the subresource's part of the mapped buffer.
        let linear = unsafe { std::slice::from_raw_parts(data.cast::<u8>().add(footprint.Offset as usize), len) };
        if let Err(e) = back.layout.tile(&mut tiled, mip, slice, linear, pitch, pitch * rows as usize) {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(?e, mip, slice, "a texture copied back could not be tiled"));
            // SAFETY: mapped above.
            unsafe { back.buffer.Unmap(0, None) };
            return;
        }
    }
    // SAFETY: mapped above.
    unsafe { back.buffer.Unmap(0, None) };
    crate::host::copy_mapped(at as *mut u8, tiled.as_ptr(), size, true);
    let copied = COPIED.fetch_add(1, Ordering::Relaxed) + 1;
    if copied == 1 || copied.is_multiple_of(128) {
        tracing::info!(copied, bytes = size, "texture readback landed");
    }
    #[cfg(feature = "diagnostics")]
    count::landed(at, back.noted.0, size, back.noted.1);
}

/// The title asked for `[at, at + len)` of its memory as `protect`: the
/// console's protection, with the bits the host's call does not take (0x200
/// uncached, 0x400 write-combined, 0x800 and on the GPU's). Kept by range
/// ([`Asked`]): it says how the title's CPU reaches a texture, for
/// `VICTORY_TEXBACK_PLAIN` ([`plain_only`]) and for the count of the copies
/// (`count`, diagnostics).
pub fn title_memory_asked(at: usize, len: usize, protect: u32) {
    ASKED.lock().unwrap_or_else(|e| e.into_inner()).note(at, at.saturating_add(len), protect);
}

/// How the title's CPU reaches memory, by what the title asked it to be:
/// from what it reads best to what it cannot read. Not known lies after
/// plain, so that of the addresses that show a page the best counts only
/// where it is known to be the best.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Reach {
    /// Cached memory.
    Plain,
    /// Not memory `XMemVirtualAlloc` was asked for.
    Unknown,
    WriteCombined,
    Uncached,
    /// No access for the CPU: the GPU's alone.
    NoAccess,
}

impl Reach {
    fn of(protect: Option<u32>) -> Self {
        match protect {
            None => Self::Unknown,
            // No access bit but `PAGE_NOACCESS`.
            Some(p) if p & 0xfe == 0 => Self::NoAccess,
            Some(p) if p & 0x400 != 0 => Self::WriteCombined,
            Some(p) if p & 0x200 != 0 => Self::Uncached,
            Some(_) => Self::Plain,
        }
    }

    fn word(self) -> &'static str {
        match self {
            Self::Plain => "plain",
            Self::Unknown => "not known",
            Self::WriteCombined => "write-combined",
            Self::Uncached => "uncached",
            Self::NoAccess => "no CPU access",
        }
    }
}

/// What the title asked ranges of its memory to be: start to end and
/// protection. They do not overlap.
struct Asked(BTreeMap<usize, (usize, u32)>);

impl Asked {
    const fn new() -> Self {
        Self(BTreeMap::new())
    }

    /// `[at, end)` is asked for as `protect`, in place of what was noted of
    /// any part of it (a commit inside a reservation says its own).
    fn note(&mut self, at: usize, end: usize, protect: u32) {
        if end <= at {
            return;
        }
        let before = self.0.range(..at).next_back().filter(|(_, range)| range.0 > at).map(|(&start, &(e, p))| (start, e, p));
        let cut: Vec<(usize, usize, u32)> =
            before.into_iter().chain(self.0.range(at..end).map(|(&start, &(e, p))| (start, e, p))).collect();
        for (start, e, p) in cut {
            self.0.remove(&start);
            if start < at {
                self.0.insert(start, (at, p));
            }
            if e > end {
                self.0.insert(end, (e, p));
            }
        }
        self.0.insert(at, (end, protect));
    }

    fn at(&self, address: usize) -> Option<u32> {
        let (_, &(end, protect)) = self.0.range(..=address).next_back()?;
        (address < end).then_some(protect)
    }
}

// shortcut: a range the title frees stays noted. Nothing of the title's lies
// there until it asks for those addresses again, and that is noted.
static ASKED: Mutex<Asked> = Mutex::new(Asked::new());

/// The console's page, which the title's views are cut on.
const K64: usize = 64 << 10;

/// The addresses that show the first page of the texture at `at`, its own
/// first, each with what the title asked it to be. (A texture placed where
/// only the GPU reaches is read through another view of its pages.) Takes
/// the views' lock for reading and the asked ranges', which nothing holds
/// while it waits for another lock.
fn shown(at: usize) -> Vec<(usize, Option<u32>)> {
    let page = at & !(K64 - 1);
    // Empty for memory that is no view of the title's pages.
    let others = crate::inplace::pages_of(page);
    let asked = ASKED.lock().unwrap_or_else(|e| e.into_inner());
    std::iter::once((at, asked.at(at)))
        .chain(others.into_iter().filter(|&other| other != page).map(|other| (other, asked.at(other))))
        .collect()
}

/// The best way the title's CPU reaches the texture `shown` is of
/// ([`shown`]'s addresses), with what was asked there.
fn best(shown: &[(usize, Option<u32>)]) -> (Reach, Option<u32>) {
    shown.iter().map(|&(_, asked)| (Reach::of(asked), asked)).min_by_key(|&(reach, _)| reach).unwrap_or((Reach::Unknown, None))
}

/// `VICTORY_TEXBACK_PLAIN=1` (off by default; named in `VICTORY_AB` of a
/// diagnostics build it changes while the title runs): a texture is copied
/// back only if the title's CPU is to read it, by what the title asked its
/// memory to be: plain at the texture's own address or at another address
/// that shows its first page; memory nobody is known to have asked for counts
/// as plain. A texture in memory asked for write-combined, uncached or with
/// no access for the CPU is left where it is.
///
/// Why: run x329 copied back 18.7 textures a frame, 46 different ones. Ten
/// lie in plain memory (five pairs of a 256x256 height map and displacement
/// map, the kinds the title was seen to read; 2.3 copies a frame); 36 lie in
/// the title's write-combined block (16.3 a frame), which a title writes and
/// its GPU reads. Their read-back buffers were most of what the translating
/// threads made buffers for, and every one is a landing a present may wait
/// for (`VICTORY_TEXBACK_WAIT`).
///
/// shortcut: a title may read write-combined memory (it is only slow). No
/// read of those 36 was looked for; what reads them would see what the
/// title's own code last wrote there. Not on by default until water and
/// boats were looked at with it.
fn plain_only() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_TEXBACK_PLAIN") {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXBACK_PLAIN").is_some_and(|v| v == "1"))
}

/// Since the start, and since the count's last line: writes of textures
/// that [`plain_only`] left where they are.
static LEFT_OUT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Whether [`plain_only`] leaves the texture at `at` where it is; said for
/// the 1st, 2nd, 4th.. time.
fn left_out(at: usize) -> bool {
    let (reach, asked) = best(&shown(at));
    if matches!(reach, Reach::Plain | Reach::Unknown) {
        return false;
    }
    LEFT_OUT[1].fetch_add(1, Ordering::Relaxed);
    let writes = LEFT_OUT[0].fetch_add(1, Ordering::Relaxed) + 1;
    if writes.is_power_of_two() {
        tracing::info!(
            writes,
            at = format_args!("{at:#x}"),
            asked = format_args!("{:#x}", asked.unwrap_or(0)),
            "a texture shaders write is not copied back: the title asked its memory to be {}, not the CPU's to read (VICTORY_TEXBACK_PLAIN=1)",
            reach.word()
        );
    }
    true
}

/// Diagnostics: what the copies above are of. For every [`count::EVERY_MS`]
/// in which copies landed, a line says how many distinct textures they were
/// of, by kind, with the copies a frame of each kind; how many were of a
/// texture already copied in the same frame (of those only the last can
/// matter to a title that reads between frames); and how the title's CPU
/// reaches the textures: what the title asked the first page of each to be,
/// at the texture's own address and at every other address the title shows
/// that page at (a texture placed where only the GPU reaches is read through
/// another view of its pages). A second line names the textures, whenever
/// they are not the ones named last.
#[cfg(feature = "diagnostics")]
mod count {
    use std::collections::BTreeMap;
    use std::fmt::Write as _;
    use std::sync::Mutex;

    use super::Reach;

    /// The title's width, height and format.
    pub(super) type Kind = (u64, u32, u32);

    /// One line for every stretch this long in which copies landed.
    const EVERY_MS: u64 = 10_000;
    /// The textures the second line names, at most (run x329 copied 46
    /// back), and for each the other addresses that show its first page.
    const NAMED: usize = 96;
    const SHOWN: usize = 4;

    struct Texture {
        bytes: usize,
        copies: u64,
        /// Copies recorded in the frame the copy before was recorded in.
        again: u64,
        /// The frame the last copy was recorded in.
        frame: u64,
    }

    pub(super) struct Count {
        /// When the stretch began (ms), and the frames presented by then.
        began: Option<(u64, u64)>,
        /// The textures copied in the stretch, by address and kind.
        textures: BTreeMap<(usize, Kind), Texture>,
        /// The textures the second line named last.
        named: Vec<(usize, Kind)>,
    }

    fn kind_text(kind: Kind) -> String {
        format!("{}x{}f{}", kind.0, kind.1, kind.2)
    }

    fn textures_text(n: u64) -> String {
        format!("{n} texture{}", if n == 1 { "" } else { "s" })
    }

    impl Count {
        pub(super) const fn new() -> Self {
            Self { began: None, textures: BTreeMap::new(), named: Vec::new() }
        }

        /// A copy of the texture of `kind` at `at`, recorded in `frame`,
        /// landed.
        pub(super) fn note(&mut self, at: usize, kind: Kind, bytes: usize, frame: u64) {
            let t = self.textures.entry((at, kind)).or_insert(Texture { bytes, copies: 0, again: 0, frame: u64::MAX });
            t.again += u64::from(t.frame == frame);
            t.copies += 1;
            t.frame = frame;
        }

        /// The lines of the stretch that ends now, `ms` and `frames` long,
        /// and the count begins anew. `shown`: the addresses that show the
        /// first page of the texture at an address, its own first, each with
        /// what the title asked it to be. The second line: the textures, if
        /// they are not the ones named last.
        pub(super) fn say(
            &mut self,
            ms: u64,
            frames: u64,
            shown: impl Fn(usize) -> Vec<(usize, Option<u32>)>,
        ) -> (String, Option<String>) {
            let a_frame = |copies: u64| copies as f64 / frames.max(1) as f64;
            let textures = std::mem::take(&mut self.textures);
            self.began = None;
            let (mut copies, mut again) = (0u64, 0u64);
            // Textures, copies and copies again by kind; textures and copies
            // by the best reach of the addresses that show the first page.
            let mut kinds: BTreeMap<Kind, [u64; 3]> = BTreeMap::new();
            let mut reaches: BTreeMap<Reach, [u64; 2]> = BTreeMap::new();
            let mut names = String::from("the textures copied back:");
            for (i, (&(at, kind), t)) in textures.iter().enumerate() {
                copies += t.copies;
                again += t.again;
                let k = kinds.entry(kind).or_default();
                *k = [k[0] + 1, k[1] + t.copies, k[2] + t.again];
                let shown = shown(at);
                let best = shown.iter().map(|&(_, asked)| Reach::of(asked)).min().unwrap_or(Reach::Unknown);
                let r = reaches.entry(best).or_default();
                *r = [r[0] + 1, r[1] + t.copies];
                if i >= NAMED {
                    continue;
                }
                let asked_text = |asked: Option<u32>| match asked {
                    Some(p) => format!("asked {p:#x} {}", Reach::of(asked).word()),
                    None => Reach::Unknown.word().to_owned(),
                };
                let own = shown.first().map(|&(_, asked)| asked).unwrap_or_default();
                let _ = write!(
                    names,
                    "{} {at:#x} {} {} bytes {:.1} a frame, {}",
                    if i == 0 { "" } else { " |" },
                    kind_text(kind),
                    t.bytes,
                    a_frame(t.copies),
                    asked_text(own)
                );
                for &(other, asked) in shown.iter().skip(1).take(SHOWN) {
                    let _ = write!(names, "; also shown at {other:#x} {}", asked_text(asked));
                }
                if shown.len() > 1 + SHOWN {
                    let _ = write!(names, "; and at {} more", shown.len() - 1 - SHOWN);
                }
            }
            if textures.len() > NAMED {
                let _ = write!(names, " | and {} more", textures.len() - NAMED);
            }
            let mut line = format!(
                "texture copy-backs, the last {:.1} s ({frames} frames): {copies} copies of {}, {:.1} a frame, {again} of them of a texture copied earlier in its frame; by kind:",
                ms as f64 / 1000.0,
                textures_text(textures.len() as u64),
                a_frame(copies)
            );
            for (i, (&kind, k)) in kinds.iter().enumerate() {
                let _ = write!(
                    line,
                    "{} {} {} {:.1} a frame ({} again)",
                    if i == 0 { "" } else { "," },
                    kind_text(kind),
                    textures_text(k[0]),
                    a_frame(k[1]),
                    k[2]
                );
            }
            line.push_str("; by what the title asked their first page to be (the best of the addresses that show it):");
            for (i, (&reach, r)) in reaches.iter().enumerate() {
                let _ = write!(
                    line,
                    "{} {} {} {:.1} a frame",
                    if i == 0 { "" } else { "," },
                    reach.word(),
                    textures_text(r[0]),
                    a_frame(r[1])
                );
            }
            let now: Vec<(usize, Kind)> = textures.keys().copied().collect();
            let changed = now != self.named;
            self.named = now;
            (line, changed.then_some(names))
        }
    }

    static COUNT: Mutex<Count> = Mutex::new(Count::new());

    /// A copy recorded in `frame` landed in the texture of `kind` at `at`.
    /// Called with [`super::land`]'s locks held: this takes the count's own
    /// and, under it, the views' (for reading) and the asked ranges'
    /// ([`super::shown`]), which nothing holds while it waits for another
    /// lock.
    pub(super) fn landed(at: usize, kind: Kind, bytes: usize, frame: u64) {
        let (now, presented) = (crate::host::now_ms(), crate::queue::presented());
        let mut count = COUNT.lock().unwrap_or_else(|e| e.into_inner());
        let (since, from) = *count.began.get_or_insert((now, presented));
        count.note(at, kind, bytes, frame);
        if now.saturating_sub(since) < EVERY_MS {
            return;
        }
        let frames = presented.saturating_sub(from);
        let (mut line, names) = count.say(now - since, frames, super::shown);
        drop(count);
        // What `VICTORY_TEXBACK_PLAIN` left where it is, in the same stretch.
        let left_out = super::LEFT_OUT[1].swap(0, std::sync::atomic::Ordering::Relaxed);
        if left_out > 0 {
            let _ = write!(
                line,
                "; not copied back, their memory not the CPU's to read (VICTORY_TEXBACK_PLAIN): {left_out} writes by lists, {:.1} a frame",
                left_out as f64 / frames.max(1) as f64
            );
        }
        tracing::info!("{line}");
        if let Some(names) = names {
            tracing::info!("{names}");
        }
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_readbacks_for_changed_allocations_are_invalidated() {
        let first = track(91, 0x1000, 0x2000);
        let next = track(92, 0x2000, 0x3000);
        let far = track(93, 0x4000, 0x5000);

        remapped(0x0f00, 0x200);
        assert!(!first.valid.load(Ordering::Acquire));
        assert!(next.valid.load(Ordering::Acquire));
        replaced(0x2000);
        assert!(!next.valid.load(Ordering::Acquire));
        assert!(far.valid.load(Ordering::Acquire));

        released(93);
        assert!(!far.valid.load(Ordering::Acquire));
        assert!(track(94, 0x2000, 0x3000).valid.load(Ordering::Acquire));
    }

    /// A commit inside a reservation says its own protection for its part;
    /// what lies around it keeps the reservation's.
    #[test]
    fn asked_ranges_keep_what_was_asked_last_of_each_part() {
        let mut asked = Asked::new();
        asked.note(0x1000, 0x9000, 0x2404);
        assert_eq!(asked.at(0xfff), None);
        assert_eq!(asked.at(0x1000), Some(0x2404));
        assert_eq!(asked.at(0x8fff), Some(0x2404));
        assert_eq!(asked.at(0x9000), None);
        // A part in the middle.
        asked.note(0x3000, 0x4000, 0x4);
        assert_eq!(asked.at(0x2fff), Some(0x2404));
        assert_eq!(asked.at(0x3000), Some(0x4));
        assert_eq!(asked.at(0x3fff), Some(0x4));
        assert_eq!(asked.at(0x4000), Some(0x2404));
        // Over the start of one range, from below it.
        asked.note(0, 0x2000, 0x801);
        assert_eq!(asked.at(0x1fff), Some(0x801));
        assert_eq!(asked.at(0x2000), Some(0x2404));
        // Over the end of one range, the whole of another and the start of
        // a third.
        asked.note(0x2800, 0x8800, 0x1);
        assert_eq!(asked.at(0x27ff), Some(0x2404));
        assert_eq!(asked.at(0x2800), Some(0x1));
        assert_eq!(asked.at(0x3800), Some(0x1));
        assert_eq!(asked.at(0x87ff), Some(0x1));
        assert_eq!(asked.at(0x8800), Some(0x2404));
        assert_eq!(asked.at(0x9000), None);
        // Nothing of an empty range.
        asked.note(0x8900, 0x8900, 0x40);
        assert_eq!(asked.at(0x8900), Some(0x2404));
    }

    /// `VICTORY_TEXBACK_PLAIN`: a texture is the CPU's to read when the best
    /// of the addresses that show its first page is plain or not known; the
    /// title's write-combined block, uncached memory and memory only the GPU
    /// reaches are not.
    #[test]
    fn the_best_of_a_textures_addresses_says_whether_the_cpu_reads_it() {
        let reads = |shown: &[(usize, Option<u32>)]| matches!(best(shown).0, Reach::Plain | Reach::Unknown);
        // x329's two places: the five pairs the title reads, and its
        // write-combined block.
        assert!(reads(&[(0x9_1e88_0000, Some(0x22004))]));
        assert!(!reads(&[(0x9_8869_0000, Some(0x2404))]));
        assert_eq!(best(&[(0x9_8869_0000, Some(0x2404))]), (Reach::WriteCombined, Some(0x2404)));
        // Where only the GPU reaches, and shown to the CPU elsewhere: by the
        // best of the two.
        assert!(!reads(&[(0x5_4380_0000, Some(0x801))]));
        assert!(reads(&[(0x5_4380_0000, Some(0x801)), (0x9_0004_0000, Some(0x22004))]));
        assert!(!reads(&[(0x5_4380_0000, Some(0x801)), (0x9_5000_0000, Some(0x2404))]));
        assert_eq!(best(&[(0x5_4380_0000, Some(0x801)), (0x9_5000_0000, Some(0x2404))]).0, Reach::WriteCombined);
        // Memory nobody is known to have asked for counts as the CPU's, also
        // beside a write-combined view of it.
        assert!(reads(&[(0x7000, None)]));
        assert!(reads(&[(0x7000, None), (0x9_5000_0000, Some(0x2404))]));
        assert!(reads(&[]));
    }

    /// The console's protections this title asks for, as its log says them.
    #[test]
    fn reach_reads_the_consoles_protection() {
        assert_eq!(Reach::of(Some(0x4)), Reach::Plain);
        assert_eq!(Reach::of(Some(0x22004)), Reach::Plain);
        assert_eq!(Reach::of(Some(0x2404)), Reach::WriteCombined);
        assert_eq!(Reach::of(Some(0x42404)), Reach::WriteCombined);
        assert_eq!(Reach::of(Some(0x204)), Reach::Uncached);
        assert_eq!(Reach::of(Some(0x801)), Reach::NoAccess);
        assert_eq!(Reach::of(Some(0x1)), Reach::NoAccess);
        assert_eq!(Reach::of(None), Reach::Unknown);
        // The best of a page's addresses: plain before what is not known,
        // that before what the CPU reads badly or not at all.
        assert!(Reach::Plain < Reach::Unknown && Reach::Unknown < Reach::WriteCombined);
        assert!(Reach::WriteCombined < Reach::Uncached && Reach::Uncached < Reach::NoAccess);
    }

    /// Two textures in two frames: one where only the GPU reaches, shown to
    /// the CPU at another address, copied twice in its first frame; one in
    /// write-combined memory.
    #[cfg(feature = "diagnostics")]
    #[test]
    fn the_count_says_textures_by_kind_and_how_the_cpu_reaches_them() {
        let mut count = count::Count::new();
        let (height, small) = ((256, 256, 41), (64, 64, 16));
        for frame in [1, 1, 2] {
            count.note(0x7_0001_2000, height, 262_144, frame);
        }
        for frame in [1, 2] {
            count.note(0x9_5000_0000, small, 32_768, frame);
        }
        let shown = |at: usize| match at {
            0x7_0001_2000 => vec![(at, Some(0x801)), (0x9_0004_0000, Some(0x22004))],
            _ => vec![(at, Some(0x2404))],
        };
        let (line, names) = count.say(10_000, 2, shown);
        assert!(line.starts_with("texture copy-backs, the last 10.0 s (2 frames): 5 copies of 2 textures, 2.5 a frame, 1 of them of a texture copied earlier in its frame; by kind:"), "{line}");
        assert!(line.contains(" 64x64f16 1 texture 1.0 a frame (0 again), 256x256f41 1 texture 1.5 a frame (1 again);"), "{line}");
        assert!(line.ends_with("(the best of the addresses that show it): plain 1 texture 1.5 a frame, write-combined 1 texture 1.0 a frame"), "{line}");
        let names = names.expect("the textures are named the first time");
        assert_eq!(
            names,
            "the textures copied back: 0x700012000 256x256f41 262144 bytes 1.5 a frame, asked 0x801 no CPU access; also shown at 0x900040000 asked 0x22004 plain \
             | 0x950000000 64x64f16 32768 bytes 1.0 a frame, asked 0x2404 write-combined"
        );
        // The stretch after: the same textures are not named again, and the
        // count began anew.
        count.note(0x7_0001_2000, height, 262_144, 3);
        count.note(0x9_5000_0000, small, 32_768, 3);
        let (line, names) = count.say(20_000, 4, shown);
        assert!(line.contains("the last 20.0 s (4 frames): 2 copies of 2 textures, 0.5 a frame, 0 of them"), "{line}");
        assert!(names.is_none());
        // Another texture: named again. Memory nobody asked for is not known.
        count.note(0x9_6000_0000, small, 32_768, 5);
        let (line, names) = count.say(10_000, 1, |at| vec![(at, None)]);
        assert!(line.ends_with(": not known 1 texture 1.0 a frame"), "{line}");
        assert_eq!(names.as_deref(), Some("the textures copied back: 0x960000000 64x64f16 32768 bytes 1.0 a frame, not known"));
    }
}
