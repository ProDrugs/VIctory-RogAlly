//! D3D12.X on host D3D12.
//!
//! D3D12.X records commands from code inlined into the title, which writes
//! packets into the command list while its put pointer is below a limit and
//! calls the list's method otherwise. Our lists keep the limits at zero, so
//! every command arrives here as a call, to be run on host D3D12. The
//! title's GPU addresses are CPU addresses (console memory is unified).
//!
//! [`device`] is the device object titles create, [`dxgi`] its adapter side,
//! [`resource`] heaps and resources, [`fence`] fences, [`queue`] command
//! queues, [`list`] command allocators and lists, [`descriptor`]
//! descriptor heaps, [`root`] root signatures, [`query`] query heaps,
//! [`signature`] command signatures, [`pipeline`] pipeline states,
//! [`frame`] frame pacing, [`object`] what all console graphics objects
//! share, [`console`] which console model the title sees. Planned:
//! `present` (swap chain).

#[cfg(windows)]
mod ambient;
#[cfg(windows)]
mod lightprobe;
#[cfg(windows)]
mod texlate;
#[cfg(windows)]
mod texstore;
#[cfg(all(windows, feature = "diagnostics"))]
mod capture;
#[cfg(windows)]
mod compose;
pub mod console;
#[cfg(all(windows, feature = "diagnostics"))]
mod copystat;
#[cfg(all(windows, feature = "diagnostics"))]
mod passcost;
#[cfg(all(windows, feature = "diagnostics"))]
mod faultbook;
mod chain;
#[cfg(windows)]
mod cores;
#[cfg(windows)]
pub use cores::title_thread_asks;
pub mod descriptor;
pub mod device;
#[cfg(windows)]
mod draw;
pub mod dxgi;
#[cfg(windows)]
pub mod external;
pub mod fence;
pub mod frame;
#[cfg(all(windows, feature = "diagnostics"))]
mod book;
#[cfg(windows)]
mod host;
#[cfg(windows)]
mod indirect;
#[cfg(windows)]
mod inplace;
#[cfg(windows)]
mod interp;
#[cfg(windows)]
mod port;
#[cfg(windows)]
mod port_cbv;
/// Descriptors as data, stage 1: tables' constant buffers left to the
/// shaders (`VICTORY_DESC_DATA=1`).
mod desc_data;
#[cfg(windows)]
pub mod port_descriptors;
#[cfg(windows)]
mod port_journal;
#[cfg(windows)]
mod land;
pub mod list;
pub mod object;
pub mod pipeline;
mod peds;
#[cfg(windows)]
mod picked;
#[cfg(windows)]
mod pool;
#[cfg(all(windows, feature = "diagnostics"))]
mod popwatch;
#[cfg(windows)]
mod primitive;
pub mod query;
pub mod queue;
#[cfg(all(windows, feature = "diagnostics"))]
pub mod replay;
#[cfg(windows)]
mod residency;
#[cfg(windows)]
mod brake;
#[cfg(windows)]
mod dedicated;
pub mod resource;
pub mod root;
#[cfg(windows)]
mod safecopy;
#[cfg(windows)]
mod sampler;
#[cfg(windows)]
pub mod shader_cache;
#[cfg(windows)]
mod memory;
#[cfg(windows)]
mod shadow;
#[cfg(windows)]
mod sparse;
#[cfg(windows)]
mod tiles;
pub mod signature;
mod switch;
#[cfg(all(windows, feature = "diagnostics"))]
mod ab;
#[cfg(windows)]
mod tdr;
#[cfg(windows)]
mod texture;
pub mod timeline;
#[cfg(all(windows, feature = "diagnostics"))]
pub mod trace;
/// Without diagnostics the trace's hooks are nothing.
#[cfg(not(all(windows, feature = "diagnostics")))]
pub mod trace {
    /// What an event is for the reader.
    #[derive(Clone, Copy)]
    pub enum Cat {
        Work,
        Wait,
    }
    #[inline(always)]
    pub fn on() -> bool {
        false
    }
    #[inline(always)]
    pub fn now() -> u64 {
        0
    }
    #[inline(always)]
    pub fn instant(_: &'static str, _: &'static [&'static str], _: u64, _: u64, _: u64) {}
    #[inline(always)]
    pub fn since(_: u64, _: Cat, _: &'static str, _: &'static [&'static str], _: u64, _: u64, _: u64) {}
    pub struct Span;
    impl Span {
        #[inline(always)]
        pub fn args(&mut self, _: u64, _: u64, _: u64) {}
        #[inline(always)]
        pub fn rename(&mut self, _: &'static str) {}
        #[inline(always)]
        pub fn end(self) {}
    }
    #[inline(always)]
    pub fn span(_: &'static str, _: &'static [&'static str], _: u64, _: u64, _: u64) -> Span {
        Span
    }
    #[inline(always)]
    pub fn wait(_: &'static str, _: &'static [&'static str], _: u64, _: u64, _: u64) -> Span {
        Span
    }
    #[inline(always)]
    pub(crate) fn arm() {}
}
#[cfg(windows)]
pub mod titlewrite;
#[cfg(windows)]
mod upload;
#[cfg(windows)]
mod watch;
#[cfg(windows)]
mod texback;

#[cfg(windows)]
pub use host::on_failure;
#[cfg(windows)]
pub use host::{
    FrameGeneration, LazyViews, SwapChainMaker, reading_beside, set_frame_generation, set_swap_chain_maker, use_lazy_views,
};

/// Whether `switch` is on now, if it is one of those `VICTORY_AB` turns on and
/// off while the title runs (`ab`).
#[cfg(all(windows, feature = "diagnostics"))]
pub fn switched(switch: &str) -> Option<bool> {
    ab::pick(switch)
}

/// What the frame is at (`copystat::phase`), for the sampling profiler.
#[cfg(all(windows, feature = "diagnostics"))]
pub fn frame_phase() -> u32 {
    copystat::phase()
}

/// This thread does bulk work nothing on the frame's chain waits for (the
/// title's streaming decode): below normal with `VICTORY_CHAIN_PRIO=1`, its
/// own priority without (`chain`). Called at each piece of work, so that
/// the switch may change while the title runs.
pub fn bulk_work_here() {
    chain::be(chain::Role::Bulk);
}

/// Frames the title has begun (its frame waits that ended), for logs.
pub fn frames_begun() -> u64 {
    frame::current()
}
#[cfg(windows)]
pub use inplace::{
    title_memory_arranged, title_memory_freeing, title_memory_kept_let_go, title_memory_section, title_memory_section_gone, title_memory_view,
};
#[cfg(windows)]
pub use texback::title_memory_asked;
#[cfg(windows)]
pub use watch::{
    kernel_writing, lazy_guards, title_memory_allocated, title_memory_freed, title_memory_reading, title_memory_remapped,
    title_memory_remapping, title_memory_splitting, title_memory_unmapping, title_memory_view_made, title_memory_written,
    writing as kernel_will_write,
};
