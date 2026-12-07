//! Expert-cache arena: ONE page-aligned unified-memory allocation (on Metal a single shared MTLBuffer, added to the
//! residency set), cut into fixed slots. SSD reads land directly in a slot (io::SsdReader, F_NOCACHE: no page-cache
//! copy) and the GPU reads the expert from the same bytes through `WeightRef { data: Device(arena.slice) }`:
//! one copy of each cached expert in RAM, zero copies on the CPU->GPU path. Slot replacement policy (LFU+decay,
//! router/MTP prefetch) belongs to mob-core's ExpertStore; this type only owns memory and layout.
use mob_core::backend::{new_weight_id, WeightData};
use mob_core::{Buf, MemKind, QType, Result, WeightRef};

/// Apple Silicon VM page (16 KiB). no-copy buffers and F_NOCACHE reads want this alignment.
pub const PAGE: usize = 16 * 1024;

pub fn round_up(x: usize, a: usize) -> usize {
    x.div_ceil(a) * a
}

/// Placement of one expert's three matrices inside a slot. Every matrix gets its own page-aligned window with
/// `PAGE` bytes of lead-in, so a page-aligned SSD read of the enclosing range fits (GGUF tensors are only
/// 32-byte aligned in the file).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct SlotLayout {
    pub mat_bytes: [usize; 3],
    pub win_off: [usize; 3],
    pub win_bytes: usize,
    pub slot_bytes: usize,
}

impl SlotLayout {
    pub fn new(gate: usize, up: usize, down: usize) -> Self {
        let win = round_up(gate.max(up).max(down) + PAGE, PAGE);
        SlotLayout { mat_bytes: [gate, up, down], win_off: [0, win, 2 * win], win_bytes: win, slot_bytes: 3 * win }
    }
    /// Largest expert of the UD-Q6_K GGUF: Q6_K gate/up/down 860,160 B each (layers 16..39); Q5_K gate/up are
    /// 720,896 B (layers 0..15); the MTP layer's Q8_0 experts are 1,114,112 B and use their own arena/slot size.
    pub fn qwen4_q6k_main() -> Self {
        Self::new(860_160, 860_160, 860_160)
    }
    pub fn qwen4_mtp_q8_0() -> Self {
        Self::new(1_114_112, 1_114_112, 1_114_112)
    }
}

pub struct ExpertArena {
    pub buf: Buf,
    pub layout: SlotLayout,
    pub n_slots: usize,
}

/// Where a matrix ended up inside its window after an aligned read: data starts at `lead` bytes into the window.
#[derive(Copy, Clone, Debug, Default)]
pub struct Placed {
    pub lead: [usize; 3],
}

impl ExpertArena {
    /// `alloc` is the backend's allocator (Metal: one shared MTLBuffer; host: aligned heap).
    pub fn new(alloc: impl Fn(usize, MemKind) -> Result<Buf>, layout: SlotLayout, n_slots: usize) -> Result<Self> {
        let buf = alloc(layout.slot_bytes * n_slots, MemKind::Unified)?;
        Ok(ExpertArena { buf, layout, n_slots })
    }
    /// Arena sized to a byte budget.
    pub fn with_budget(alloc: impl Fn(usize, MemKind) -> Result<Buf>, layout: SlotLayout, bytes: usize) -> Result<Self> {
        Self::new(alloc, layout, (bytes / layout.slot_bytes).max(1))
    }
    pub fn bytes(&self) -> usize {
        self.layout.slot_bytes * self.n_slots
    }
    pub fn window(&self, slot: usize, m: usize) -> Buf {
        assert!(slot < self.n_slots && m < 3);
        self.buf.slice(slot * self.layout.slot_bytes + self.layout.win_off[m], self.layout.win_bytes)
    }
    /// Mutable host view of a matrix window (the SSD read target).
    /// # Safety
    /// The GPU must not be reading this slot (ExpertStore fences in-use slots).
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn window_mut(&self, slot: usize, m: usize) -> &mut [u8] {
        let w = self.window(slot, m);
        let p = w.host_ptr().expect("arena must be host visible");
        unsafe { std::slice::from_raw_parts_mut(p, w.len) }
    }
    /// Zero-copy WeightRefs for the expert in `slot` (data placed at `placed.lead` inside each window).
    pub fn weight_refs(&self, slot: usize, placed: Placed, qt: [QType; 3], hidden: usize, inter: usize, name: &str) -> [WeightRef; 3] {
        let shapes = [[inter, hidden], [inter, hidden], [hidden, inter]];
        std::array::from_fn(|m| {
            let nbytes = qt[m].row_bytes(shapes[m][1]) * shapes[m][0];
            assert!(placed.lead[m] + nbytes <= self.layout.win_bytes, "matrix does not fit its window");
            let b = self.window(slot, m).slice(placed.lead[m], nbytes);
            WeightRef {
                id: new_weight_id(),
                name: format!("{name}.{}", ["gate", "up", "down"][m]).into(),
                qtype: qt[m],
                shape: shapes[m],
                data: WeightData::Device(b),
            }
        })
    }
}
