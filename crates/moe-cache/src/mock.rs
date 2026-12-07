//! Mock `ExpertStore` with synthetic, deterministic per-expert contents held in RAM in the
//! canonical `ExpertSlotLayout` (so `expert_host` pointers are real). Used by tests and the bench.
use moe_api::{ExpertHost, ExpertId, ExpertSlotLayout, ExpertStore};
use std::time::Duration;

pub struct SyntheticExpertStore {
    layout: ExpertSlotLayout,
    layers: usize,
    experts: usize,
    /// One packed expert per (layer, expert), `layout.total` bytes each.
    data: Vec<u8>,
    /// Artificial extra latency per `pack_expert` (to make scheduler tests deterministic).
    pub pack_delay: Duration,
}

pub fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

impl SyntheticExpertStore {
    /// RAM use = layers * experts * layout.total.
    pub fn new(layout: ExpertSlotLayout, layers: usize, experts: usize) -> Self {
        let n = layers * experts * layout.total;
        let mut data = vec![0u8; n];
        for (w, chunk) in data.chunks_exact_mut(8).enumerate() {
            chunk.copy_from_slice(&splitmix64(w as u64 ^ 0xC0FFEE).to_le_bytes());
        }
        Self { layout, layers, experts, data, pack_delay: Duration::ZERO }
    }
    pub fn with_pack_delay(mut self, d: Duration) -> Self {
        self.pack_delay = d;
        self
    }
    pub fn packed(&self, id: ExpertId) -> &[u8] {
        assert!((id.layer as usize) < self.layers && (id.expert as usize) < self.experts, "expert {id:?} out of range");
        let i = id.layer as usize * self.experts + id.expert as usize;
        &self.data[i * self.layout.total..(i + 1) * self.layout.total]
    }
}

impl ExpertStore for SyntheticExpertStore {
    fn expert_host(&self, id: ExpertId) -> ExpertHost {
        unsafe { self.layout.host_view(self.packed(id).as_ptr()) }
    }
    fn pack_expert(&self, id: ExpertId, dst: &mut [u8]) {
        if !self.pack_delay.is_zero() {
            std::thread::sleep(self.pack_delay);
        }
        let src = self.packed(id);
        dst[..src.len()].copy_from_slice(src);
    }
    fn layout(&self) -> ExpertSlotLayout {
        self.layout
    }
    fn num_moe_layers(&self) -> usize {
        self.layers
    }
    fn num_experts(&self) -> usize {
        self.experts
    }
}
