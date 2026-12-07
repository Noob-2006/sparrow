//! Unified-memory plan for the MacBook Air M5 16 GB, under the design rule "the SSD is home of all weights, the Engram
//! table and cold KV; RAM holds only the working set". Byte counts come from the UD-Q6_K GGUF header (911 tensors,
//! parsed by C:\dev\tools\mobile\mc\scripts\gguf_hdr.py from the first 24 MB of the file on Hugging Face).
//!
//! What is resident and why (no category is held twice):
//! * dense weights: read by every token, so the pages stay hot; the GPU reads them through no-copy MTLBuffers over the
//!   mmap'd GGUF (page cache page == GPU buffer page), wired through a residency set;
//! * lm_head: same (Q8_0, every token); token_embd stays on SSD (one 1.7 KB row per token, read on the CPU);
//! * routed experts: bounded arena (arena.rs) filled by F_NOCACHE preads, the remainder of the budget;
//! * KV: hot tier for the target context (QSA reads 2048 selected tokens per layer per step from arbitrary positions,
//!   ~22 MB/token at FP8 for 11 layers, far too much for random SSD reads); indexer keys f16;
//! * DeltaNet + conv states: constant;
//! * Engram: rows read per token from the Q8_0 table on SSD (16 rows x 136 B), small CPU row cache (not GPU-wired).
use std::fmt::Write as _;

pub const GB: f64 = 1e9;

/// Tensor bytes per category in Qwen4-35B-A3B-UD-Q6_K-00001-of-00002.gguf (sum 29,175,975,424 B).
pub mod q6k {
    pub const ATTENTION: u64 = 315_914_240; // 10 QSA layers: q/k/v/o Q8_0, indexer BF16, norms
    pub const DELTANET: u64 = 1_077_680_640; // 30 layers: attn_qkv_gate + ssm_out Q8_0, beta_alpha, conv
    pub const HC: u64 = 366_411_776; // hyper-connection down_inject / up Q8_0 (+ final mixer)
    pub const ROUTER: u64 = 84_213_760; // ffn_gate_inp F32 [2048 x 256] x 41
    pub const SHARED_EXPERT: u64 = 133_693_440; // Q8_0
    pub const PLE_DENSE: u64 = 42_106_880; // ple key/value BF16 (layer 1)
    pub const LM_HEAD: u64 = 540_344_320; // output.weight Q8_0
    pub const TOKEN_EMBD: u64 = 417_177_600; // Q6_K, row-gathered on the CPU, stays on SSD
    pub const EXPERTS_MAIN: u64 = 25_283_264_512; // 40 layers x 256 experts
    pub const EXPERTS_MTP: u64 = 855_638_016; // blk.40 (Q8_0)
    pub const MTP_DENSE: u64 = 59_530_240;
    /// per-expert bytes (gate+up+down)
    pub const EXPERT_L0_15: u64 = 720_896 * 2 + 860_160; // Q5_K gate/up, Q6_K down
    pub const EXPERT_L16_39: u64 = 860_160 * 3; // Q6_K
    pub const EXPERT_MTP: u64 = 1_114_112 * 3; // Q8_0
    pub const ENGRAM_ROW: u64 = 136; // Q8_0 row of 128 values
    pub const ENGRAM_ROWS_PER_TOKEN: u64 = 16; // 2 n-gram orders x 8 heads
    pub const ENGRAM_TABLE: u64 = 21_760_487_424; // per_layer_token_embd Q8_0 (shard 2), SSD only
    /// MTP expert cache slots (Q8_0 experts, 3.34 MB each) when MTP drafting is on
    pub const MTP_EXPERT_SLOTS: u64 = 64;
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum KvDtype {
    F16,
    Fp8,
    Int4,
}
impl KvDtype {
    pub fn bytes_per_elem(self) -> f64 {
        match self {
            KvDtype::F16 => 2.0,
            KvDtype::Fp8 => 1.0 + 4.0 / 256.0, // + one f32 scale per (token, kv head)
            KvDtype::Int4 => 0.5 + 2.0 / 32.0, // + one f16 scale per 32
        }
    }
}

#[derive(Clone, Debug)]
pub struct MemPlan {
    pub ram_bytes: u64,
    /// `iogpu.wired_limit_mb` (0 = macOS default = MTLDevice.recommendedMaxWorkingSetSize)
    pub wired_limit: u64,
    /// what we let the engine wire: min(wired limit, RAM - OS/app reserve)
    pub budget: u64,
    pub ctx: usize,
    pub kv: KvDtype,
    pub mtp: bool,
    pub rows: Vec<(&'static str, u64, &'static str)>,
    pub arena: u64,
    pub arena_slots: u64,
    pub expert_slot_bytes: u64,
}

/// Default wired limit on a 16 GB Apple Silicon Mac: llama.cpp logs recommendedMaxWorkingSetSize = 12,124 MiB on a
/// 16 GB M4 Mac mini (see COSTS.md sources); other reports give ~10.7 GB. Raise with `sudo sysctl iogpu.wired_limit_mb=N`.
pub const DEFAULT_WIRED_LIMIT_16GB: u64 = 12_124 * 1024 * 1024;
/// RAM left to macOS + the user's apps when the engine runs (WindowServer, Safari, ...): 4 GiB.
pub const OS_RESERVE: u64 = 4 << 30;

impl MemPlan {
    pub fn m5_16gb(ctx: usize, kv: KvDtype, mtp: bool, wired_limit: Option<u64>) -> MemPlan {
        use q6k::*;
        let ram: u64 = 16 << 30;
        let wl = wired_limit.unwrap_or(DEFAULT_WIRED_LIMIT_16GB);
        let budget = wl.min(ram - OS_RESERVE);
        let attn_layers = 10 + mtp as usize;
        let kv_bytes = (ctx as f64 * attn_layers as f64 * 1024.0 * kv.bytes_per_elem()) as u64;
        let idx_bytes = (ctx / 4) as u64 * 128 * 2 * attn_layers as u64;
        let dn_state = 30u64 * 32 * 128 * 128 * 4;
        let conv_state = 30u64 * 3 * 8192 * 4 + 3 * 8192 * 4;
        let mut rows: Vec<(&'static str, u64, &'static str)> = vec![
            ("dense weights (attn+DeltaNet+hc+router+shared+PLE)", ATTENTION + DELTANET + HC + ROUTER + SHARED_EXPERT + PLE_DENSE, "mmap + no-copy MTLBuffer, residency set"),
            ("lm_head (Q8_0)", LM_HEAD, "mmap + no-copy MTLBuffer, residency set"),
            ("KV hot tier", kv_bytes, "MTLBuffer (shared)"),
            ("indexer keys (f16)", idx_bytes, "MTLBuffer (shared)"),
            ("DeltaNet + conv state", dn_state + conv_state, "MTLBuffer (shared)"),
            ("activations / scratch / command buffers", 96 << 20, "MTLBuffer (shared)"),
        ];
        if mtp {
            rows.push(("MTP dense (blk.40)", MTP_DENSE, "mmap + no-copy MTLBuffer"));
            let mslot = crate::arena::SlotLayout::qwen4_mtp_q8_0().slot_bytes as u64;
            rows.push(("MTP expert cache (Q8_0, 64 slots)", MTP_EXPERT_SLOTS * mslot, "shared MTLBuffer, F_NOCACHE preads"));
        }
        let fixed: u64 = rows.iter().map(|r| r.1).sum();
        let slot = crate::arena::SlotLayout::qwen4_q6k_main().slot_bytes as u64;
        let arena = budget.saturating_sub(fixed) / slot * slot;
        rows.push(("routed-expert cache arena", arena, "one shared MTLBuffer, F_NOCACHE preads"));
        MemPlan { ram_bytes: ram, wired_limit: wl, budget, ctx, kv, mtp, rows, arena, arena_slots: arena / slot, expert_slot_bytes: slot }
    }

    pub fn wired_total(&self) -> u64 {
        self.rows.iter().map(|r| r.1).sum()
    }
    /// CPU-side (not GPU-wired) residents: Engram row cache, tokenizer, token_embd rows touched.
    pub fn cpu_side(&self) -> Vec<(&'static str, u64)> {
        vec![("Engram row cache (Q8_0 rows)", 128 << 20), ("tokenizer + misc host state", 64 << 20)]
    }
    /// What stays on the SSD (read on demand, never duplicated in RAM): (name, bytes on SSD, bytes of it cached in RAM).
    pub fn ssd_side(&self) -> Vec<(&'static str, u64, u64)> {
        use q6k::*;
        let mtp_cached = if self.mtp { MTP_EXPERT_SLOTS * EXPERT_MTP } else { 0 };
        vec![
            ("routed experts, main (40 x 256)", EXPERTS_MAIN, self.arena_slots * (EXPERTS_MAIN / (40 * 256))),
            ("routed experts, MTP (256, Q8_0)", EXPERTS_MTP, mtp_cached),
            ("Engram table (per_layer_token_embd Q8_0)", ENGRAM_TABLE, 128 << 20),
            ("token_embd (Q6_K, one row per token)", TOKEN_EMBD, 0),
        ]
    }
    /// Fraction of all main-model experts the arena can hold.
    pub fn arena_fraction(&self) -> f64 {
        self.arena_slots as f64 / (40.0 * 256.0)
    }
    pub fn report(&self) -> String {
        let mut s = String::new();
        let _ = writeln!(
            s,
            "MacBook Air M5 16 GB: ctx {} KV {:?} MTP {} | wired limit {:.2} GB, engine budget {:.2} GB",
            self.ctx,
            self.kv,
            self.mtp,
            self.wired_limit as f64 / GB,
            self.budget as f64 / GB
        );
        for (n, b, how) in &self.rows {
            let _ = writeln!(s, "  {:<52} {:>8.3} GB  {}", n, *b as f64 / GB, how);
        }
        let _ = writeln!(s, "  {:<52} {:>8.3} GB", "TOTAL GPU-wired", self.wired_total() as f64 / GB);
        for (n, b) in self.cpu_side() {
            let _ = writeln!(s, "  {:<52} {:>8.3} GB  CPU heap (not wired)", n, b as f64 / GB);
        }
        let _ = writeln!(s, "  SSD-resident (Colibri rule: RAM holds only the working set):");
        for (n, b, c) in self.ssd_side() {
            let _ = writeln!(s, "    {:<50} {:>8.3} GB on SSD, {:>6.3} GB of it cached in RAM", n, b as f64 / GB, c as f64 / GB);
        }
        let _ = writeln!(
            s,
            "  arena: {} slots x {:.2} MB = {:.1}% of the 10,240 main-model experts",
            self.arena_slots,
            self.expert_slot_bytes as f64 / 1e6,
            100.0 * self.arena_fraction()
        );
        s
    }
}

/// Bytes moved per decoded token (main model, no MTP), for the simulator.
pub fn bytes_per_token(ctx: usize, kv: KvDtype) -> Vec<(&'static str, f64)> {
    use q6k::*;
    let dense = (ATTENTION + DELTANET + HC + ROUTER + SHARED_EXPERT + PLE_DENSE + LM_HEAD) as f64;
    let experts = 8.0 * (16.0 * EXPERT_L0_15 as f64 + 24.0 * EXPERT_L16_39 as f64);
    let sel = 2048.0f64.min(ctx as f64);
    let kv_read = sel * 10.0 * 1024.0 * kv.bytes_per_elem();
    let idx_read = (ctx / 4) as f64 * 128.0 * 2.0 * 10.0;
    let state = 2.0 * 30.0 * 32.0 * 128.0 * 128.0 * 4.0; // read + write
    vec![
        ("dense weights incl. lm_head", dense),
        ("routed experts (8/layer x 40)", experts),
        ("QSA selected KV", kv_read),
        ("indexer keys (all groups)", idx_read),
        ("DeltaNet state r+w", state),
        ("Engram rows (SSD)", (ENGRAM_ROW * ENGRAM_ROWS_PER_TOKEN) as f64),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn totals_match_header() {
        use q6k::*;
        let sum = ATTENTION + DELTANET + HC + ROUTER + SHARED_EXPERT + PLE_DENSE + LM_HEAD + TOKEN_EMBD + EXPERTS_MAIN + EXPERTS_MTP + MTP_DENSE;
        assert_eq!(sum, 29_175_975_424);
        assert_eq!(16 * 256 * EXPERT_L0_15 + 24 * 256 * EXPERT_L16_39, EXPERTS_MAIN);
        assert_eq!(256 * EXPERT_MTP, EXPERTS_MTP);
    }
    #[test]
    fn plan_fits_wired_limit() {
        for ctx in [4096usize, 32768, 131072, 262144] {
            let p = MemPlan::m5_16gb(ctx, KvDtype::Fp8, true, None);
            println!("{}", p.report());
            assert!(p.wired_total() <= p.budget, "plan exceeds budget at ctx {ctx}");
            assert!(p.arena_slots > 600, "arena too small at ctx {ctx}");
        }
        let b = bytes_per_token(262144, KvDtype::Fp8);
        for (n, v) in &b {
            println!("{n:<34} {:>9.1} MB/token", v / 1e6);
        }
    }
}
