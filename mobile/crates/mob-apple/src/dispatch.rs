//! The thin layer that differs between the real Metal device and the CPU execution of the same MSL kernels.
//! [`crate::backend::MslBackend`] plans every op as a list of [`Launch`]es (kernel name, Metal buffer bindings,
//! grid, threadgroup size, threadgroup memory) and hands them to a [`Dispatcher`]:
//! * `metal::MetalDispatcher` (macOS): compute encoder, `setBuffer:offset:atIndex:` / `setBytes`, dispatchThreadgroups;
//! * `host::HostDispatcher` (any native build): the MSL compiled as host C++ through the shim, run on CPU fibers.
use mob_core::{Buf, MemKind, Result, WeightRef};

pub enum Arg<'a> {
    /// `setBuffer(buf.storage, offset = buf.off, index)`
    Buf(&'a Buf),
    /// `setBytes(bytes, index)` (<= 4 KB, Metal limit)
    Bytes(Vec<u8>),
}

pub struct Launch<'a> {
    pub kernel: String,
    pub args: Vec<Arg<'a>>,
    /// threadgroups per grid
    pub grid: [u32; 3],
    /// threads per threadgroup
    pub tg: [u32; 3],
    /// threadgroup memory bytes bound at [[threadgroup(0)]]
    pub shmem: u32,
    /// buffers the kernel reaches only through GPU addresses stored in a table (Metal: `useResource:usage:`)
    pub uses: Vec<Buf>,
}

impl<'a> Launch<'a> {
    pub fn new(kernel: impl Into<String>, args: Vec<Arg<'a>>, grid: [u32; 3], tg: u32, shmem: u32) -> Self {
        Launch { kernel: kernel.into(), args, grid, tg: [tg, 1, 1], shmem, uses: Vec::new() }
    }
}

pub trait Dispatcher: Send + Sync {
    fn name(&self) -> &str;
    /// Encode (Metal) or run (host) one kernel launch. Launches are executed in order.
    fn launch(&self, l: &Launch) -> Result<()>;
    fn alloc(&self, bytes: usize, kind: MemKind) -> Result<Buf>;
    /// Zero-copy device view of a weight: no-copy MTLBuffer over the mmap window / expert-cache arena (Metal),
    /// or a borrowed host pointer (host). Never copies weight bytes.
    fn wrap_weight(&self, w: &WeightRef) -> Result<Buf>;
    /// Wait until every launch so far has completed.
    fn sync(&self) -> Result<()>;
    fn has_kernel(&self, name: &str) -> bool;
    fn max_buffer(&self) -> usize;
    /// Address a kernel can dereference for `b` (Metal: `gpuAddress + off`, host: the CPU pointer). Used for
    /// bindless expert tables so one dispatch covers experts living in different buffers.
    fn device_addr(&self, b: &Buf) -> Result<u64>;
    /// Weight ids served from a private copy (Metal: only when a no-copy wrap was impossible). Default: none.
    fn owned_weights(&self) -> Vec<u64> {
        Vec::new()
    }
    fn unified_memory(&self) -> bool {
        true
    }
}
