//! Static memory accounting for the KV/sparse-attention subsystem (no allocation).
use crate::attn::{KvOptions, PROJ_W, RING, SELW};
use crate::tier::{BLOCK_BYTES, BT, HOT_BYTES, RAW_BYTES, WARM_BYTES};

pub const CAP: usize = 4096;
pub const MAX_TQ: usize = 8;

#[derive(Debug, Clone)]
pub struct Budget {
    pub layers: usize,
    pub max_context: usize,
    /// VRAM
    pub weights: usize,
    pub idx_keys: usize,
    pub tables_rings: usize,
    pub hot: usize,
    pub workspace: usize,
    /// pinned RAM
    pub ram_warm: usize,
    pub ram_other: usize,
    /// NVMe needed for blocks that do not fit in RAM
    pub nvme_cold: usize,
    /// NVMe raw indexer keys (raw-key file; never in RAM)
    pub nvme_raw: usize,
    /// total lower-tier KV payload (RAM + NVMe) at max_context
    pub kv_payload: usize,
    /// per-step working set: one selection of 512 groups touches at most 512 blocks per layer
    pub step_working_set_blocks: usize,
}
impl Budget {
    pub fn vram_context(&self) -> usize {
        self.idx_keys + self.tables_rings + self.hot + self.workspace
    }
    pub fn vram_total(&self) -> usize {
        self.vram_context() + self.weights
    }
}

/// Workspace bytes allocated by `SparseAttention` (must mirror attn::Ws::new).
pub fn workspace_bytes(chunk: usize, max_groups: usize, max_blocks: usize, stage_blocks: usize) -> usize {
    let ns = MAX_TQ * 16 * 16;
    let stage = stage_blocks * HOT_BYTES + max_blocks.max(1) * 9 + stage_blocks.max(1) * 8 + 4;
    chunk * PROJ_W * 2
        + 3 * chunk * 4096 * 2
        + chunk * 512 * 4
        + chunk * SELW * 4
        + chunk * 4
        + ns * 4 * 2
        + ns * 256 * 4
        + MAX_TQ * 4 * 3
        + MAX_TQ * CAP * 4 * 2
        + MAX_TQ * 32
        + MAX_TQ * 4096 * 4
        + MAX_TQ * max_groups.max(1) * 4
        + stage
        + chunk * 4 * 3
        + chunk * CAP * 4 * 2
        + chunk * 2048 * 4
        + chunk * 12
        + (chunk / 4 + 2) * 12
        + max_groups.max(1) * 9
        + (stage_blocks * HOT_BYTES / crate::attn::GSTAGE_BYTES).max(1) * 8
}

/// Device bytes of one layer's weights (fused qkvi [9856,2048] + o [2048,4096] + norms).
pub fn layer_weight_bytes(dense_fp8: bool) -> usize {
    let (a, b) = (9856 * 2048, 2048 * 4096);
    if dense_fp8 {
        a + (9856 / 128) * 16 * 4 + b + 16 * 32 * 4 + 768 * 2
    } else {
        2 * (a + b) + 768 * 2
    }
}

/// Bytes per sequence and layer of indexer keys, tables, ring and selection at full capacity.
pub fn per_seq_layer_bytes(max_context: usize, idx_fp8: bool, idx_q4: bool) -> (usize, usize) {
    let groups = max_context / 4 + 1;
    let idx = if idx_q4 { groups * (80 + 4) } else if idx_fp8 { groups * (128 + 4) } else { groups * 256 };
    let other = max_context.div_ceil(BT) * 8 + RING * 256 + (SELW + 1) * 4;
    (idx, other)
}

pub fn plan(layers: usize, n_seqs: usize, o: &KvOptions) -> Budget {
    let (idx, other) = per_seq_layer_bytes(o.max_context, o.idx_fp8, o.idx_q4);
    let blocks_total = o.max_context.div_ceil(BT) * layers * n_seqs;
    let kv_payload = blocks_total * BLOCK_BYTES;
    // warm slots hold the HOT part only; raw indexer keys live in the NVMe raw-key file
    let ram_warm = o.warm_blocks * WARM_BYTES;
    Budget {
        layers,
        max_context: o.max_context,
        weights: layers * layer_weight_bytes(o.dense_fp8),
        idx_keys: idx * layers * n_seqs,
        tables_rings: other * layers * n_seqs,
        hot: o.hot_blocks * HOT_BYTES,
        workspace: workspace_bytes(o.chunk, o.max_context / 4 + 1, o.max_context.div_ceil(BT), o.stage_blocks),
        ram_warm,
        ram_other: o.chunk * (SELW + 1) * 4 + BLOCK_BYTES + layers * n_seqs * (SELW + 1) * 4 + 1024 * RAW_BYTES,
        nvme_cold: (blocks_total * WARM_BYTES).saturating_sub(ram_warm),
        nvme_raw: blocks_total * RAW_BYTES,
        kv_payload,
        step_working_set_blocks: layers * SELW.min(o.max_context.div_ceil(BT)),
    }
}

/// Largest hot pool (blocks) such that the VRAM context stays within `vram_context_budget`.
pub fn hot_blocks_for_budget(layers: usize, n_seqs: usize, o: &KvOptions, vram_context_budget: usize) -> usize {
    let mut q = o.clone();
    q.hot_blocks = 0;
    let fixed = plan(layers, n_seqs, &q).vram_context();
    vram_context_budget.saturating_sub(fixed) / HOT_BYTES
}

impl std::fmt::Display for Budget {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mb = |b: usize| b as f64 / (1u64 << 20) as f64;
        writeln!(f, "context {} tokens x {} layers", self.max_context, self.layers)?;
        writeln!(f, "  VRAM weights        {:9.1} MB", mb(self.weights))?;
        writeln!(f, "  VRAM indexer keys   {:9.1} MB", mb(self.idx_keys))?;
        writeln!(f, "  VRAM tables+rings   {:9.1} MB", mb(self.tables_rings))?;
        writeln!(f, "  VRAM hot KV blocks  {:9.1} MB ({} blocks)", mb(self.hot), self.hot / HOT_BYTES)?;
        writeln!(f, "  VRAM workspace      {:9.1} MB", mb(self.workspace))?;
        writeln!(f, "  VRAM context total  {:9.1} MB", mb(self.vram_context()))?;
        writeln!(f, "  RAM warm (pinned)   {:9.1} MB", mb(self.ram_warm))?;
        writeln!(f, "  NVMe cold           {:9.1} MB", mb(self.nvme_cold))?;
        writeln!(f, "  NVMe raw idx keys   {:9.1} MB", mb(self.nvme_raw))?;
        write!(f, "  KV payload total    {:9.1} MB; per-step working set <= {} blocks", mb(self.kv_payload), self.step_working_set_blocks)
    }
}
