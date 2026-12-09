//! `SparseAttention`: the M5 implementation of `moe_api::FullAttention` (Qwen Sparse Attention).
//!
//! Per layer and chunk of T tokens (decode: T = 1):
//!  1. fused FP8/BF16 projection [q|gate (16x512) | k 512 | v 512 | indexer q 512 + k 128]
//!  2. post kernel: q/k RMSNorm (1+w), partial MRoPE/YaRN rope, FP8 K/V into the 64-token block (VRAM),
//!     indexer q norm+rope, raw indexer key into a VRAM ring
//!  3. compress completed groups of 4 raw indexer keys (mean -> k_layernorm -> rope at group start)
//!  4. indexer: scores over all visible compressed keys, fused top-512 groups with warm start from the
//!     previous step's selection (exact; fallback radix select)
//!  5. if the sequence has blocks only on NVMe: read back the selection, load the selected cold blocks
//!  6. sparse attention over 4*512 selected tokens + the incomplete tail group, K/V read through the block
//!     table (VRAM hot slot or zero-copy pinned RAM), fp32 softmax, sigmoid gate; o_proj
//!  7. write back completed blocks to RAM (or NVMe), asynchronously promote selected warm blocks to VRAM
use crate::ffi::{self, ck, SelectWs};
use crate::rope::RopeParams;
use crate::tier::*;
use crate::weights::{read_layer, DevAttnWeights, HostAttnWeights};
use anyhow::{anyhow, bail, Context, Result};
use moe_api::cuda::{memcpy_d2d, memcpy_d2h, memcpy_h2d};
use moe_api::{AttnItem, DevPtr, DeviceBuffer, Event, FullAttention, Hidden, PinnedBuffer, SeqId, Stream, TextConfig, WeightSource};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Diagnostics (round 2e): `MOE_KV_SYNC_STATS=1` counts host syncs per source line (printed at drop).
static SYNC_STATS: std::sync::Mutex<Option<HashMap<u32, u64>>> = std::sync::Mutex::new(None);
fn sync_count(line: u32) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *ON.get_or_init(|| std::env::var_os("MOE_KV_SYNC_STATS").is_some()) {
        let mut g = SYNC_STATS.lock().unwrap();
        *g.get_or_insert_with(HashMap::new).entry(line).or_insert(0) += 1;
    }
}
fn sync_at(s: &Stream, line: u32) -> Result<(), moe_api::cuda::CudaError> {
    sync_count(line);
    s.synchronize()
}
pub fn sync_stats_report() -> Vec<(u32, u64)> {
    let g = SYNC_STATS.lock().unwrap();
    let mut v: Vec<(u32, u64)> = g.as_ref().map(|m| m.iter().map(|(a, b)| (*a, *b)).collect()).unwrap_or_default();
    v.sort();
    v
}

pub const SELW: usize = 512;
pub const RING: usize = 4096;
pub const PROJ_W: usize = 9856;
const MAX_TQ: usize = 8;
/// round 6 graph path: kv.cu CAP (candidate cap, groups) and PS (threshold samples per row)
const CAP_GROUPS: usize = 4096;
const PS_SAMPLES: usize = 2048;
/// Most split-K partitions of one decode row's selected tokens (attn_kernel grid z).
pub(crate) const MAX_SPLIT: usize = 64;

/// Round 4: split-K partitions for `n` decode rows (of a `t`-row call). The old fixed 16 (t == 1) / 4 (t <= 8)
/// launched only 2*T*4 = 24 blocks for a 3-row MTP verify on a 34-SM GPU (~345 us per layer at 256K). Aim for
/// ~192 blocks (T * NKV(2) * nsplit); a split owns at least one 32-token tile of the ~2K selected tokens, and empty
/// splits (short contexts) only publish m = -inf, which the combine skips. Depends on the row count only, so a
/// captured graph replays the same launch.
fn decode_splits(t: usize, n: usize) -> usize {
    if n > MAX_TQ {
        return 1;
    }
    let _ = t;
    if n > 1 && std::env::var_os("MOE_ATTN_SPLIT1").is_some() {
        return 1;
    }
    (96 / n.max(1)).clamp(4, MAX_SPLIT)
}
const ROWSTATE_BYTES: usize = 32;

#[derive(Debug, Clone)]
pub struct KvOptions {
    /// Maximum tokens per sequence (sizes per-sequence indexer-key and table capacity limits).
    pub max_context: usize,
    /// Convert BF16 dense weights to FP8 128x128 blocks at load (SPEC dense_fp8, default true).
    pub dense_fp8: bool,
    /// Store compressed indexer keys as FP8 + per-group scale (default) instead of BF16.
    pub idx_fp8: bool,
    /// VRAM hot pool size in 64-token blocks (shared by all sequences and layers).
    pub hot_blocks: usize,
    /// Pinned-RAM warm pool size in blocks.
    pub warm_blocks: usize,
    /// Pinned allocation granularity (blocks per cudaHostAlloc).
    pub warm_chunk_blocks: usize,
    /// NVMe directory for spilled blocks.
    pub cold_dir: PathBuf,
    /// Max tokens per internal forward chunk (<= 2048; 1024+ amortises long-context staging, ~2x workspace).
    pub chunk: usize,
    /// Force a YaRN factor (None: automatic when max_context > native 1M).
    pub yarn_factor: Option<f64>,
    /// Max blocks promoted RAM->VRAM per layer step.
    pub promote_per_step: usize,
    /// Multi-sequence hot-pool admission (round 3): a sequence may promote RAM->VRAM only while it holds fewer
    /// than hot_blocks / live sequences hot slots (prevents promotion thrash when the sequences' combined working
    /// set exceeds the pool; blocks beyond the quota are read zero-copy from RAM). Default false (unchanged).
    pub promote_quota: bool,
    /// Store compressed indexer keys as 4-bit codes + one f16 scale per 32 dims (80 B/group incl. pad,
    /// vs 132 B FP8). Overrides `idx_fp8`. Approximate: see NOTES (KV compression).
    pub idx_q4: bool,
    /// K/V storage format of every tier (VRAM / RAM / NVMe / prefix files): FP8 (default) or a TurboQuant
    /// format (round 3, see `KvFormat`).
    pub kv_format: KvFormat,
    /// Store compressed indexer keys as TurboQuant 4-bit (rotated, Lloyd-Max, 64 B + f32 gain = 68 B/group).
    /// Overrides idx_fp8 / idx_q4.
    pub idx_tq4: bool,
    /// bf16 indexer keys with idx_rerank / idx_shadow: the scan copy is tq4 (68 B/group) instead of FP8 (132 B).
    pub idx_copy_tq4: bool,
    /// VRAM staging area (blocks) for multi-row (prefill) attention: pinned-RAM blocks touched by a chunk
    /// are copied once into VRAM instead of being read over PCIe by every row. 0 disables.
    pub stage_blocks: usize,
    /// Prefill: select a whole chunk at once (sampled threshold + tensor-core scoring); exact, rows that miss
    /// the candidate window are redone by the sequential warm-start path. false = sequential path only.
    pub chunk_select: bool,
    /// Prefill rows (> 8 per launch): tensor-core attention (bf16 mma, P split hi+lo; same math up to fp32
    /// summation order). false = scalar kernel.
    pub mma_attention: bool,
    /// Study of FP8 indexer keys on a bf16-key sequence (requires idx_fp8 = false, decode rows only): 0 off,
    /// 1 = also select with an FP8 copy of the keys and record the overlap (KvStats::shadow_*), 2 = like 1 but
    /// attend over the FP8 selection (output difference). Costs a sync per layer step.
    pub idx_shadow: u8,
    /// bf16 indexer keys only (idx_fp8 = false): decode rows scan an FP8 copy of the keys (half the bytes) and
    /// rescore the ~1.5K candidates above the FP8 threshold with the bf16 keys before the exact top-512 (fallback
    /// rows are scored in bf16). Costs the FP8 copy (+50% indexer-key VRAM). With idx_shadow the overlap is
    /// measured against the pure bf16 selection.
    pub idx_rerank: bool,
    /// Round 8 (bf16 keys + idx_rerank only): a sequence's bf16 indexer keys move to mapped pinned RAM while it
    /// decodes; the rerank reads its ~1-2K candidates zero-copy over PCIe. The VRAM scan copy (FP8/tq4) still does
    /// the full scan, so the selection is the same as with VRAM keys. Prefill chunks (> 8 rows, dense tensor-core
    /// scan) move the keys back to VRAM first.
    pub idx_host: bool,
}

pub use crate::tq::KvFormat;
impl Default for KvOptions {
    fn default() -> Self {
        Self {
            max_context: 1 << 20,
            dense_fp8: true,
            idx_fp8: true,
            hot_blocks: 8192,
            warm_blocks: 16384,
            warm_chunk_blocks: 2048,
            cold_dir: PathBuf::from(std::env::var("MOE_FAST_DIR").unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/../../fast").into())),
            chunk: 512,
            yarn_factor: None,
            promote_per_step: 64,
            promote_quota: false,
            idx_q4: false,
            kv_format: KvFormat::Fp8,
            stage_blocks: 1024,
            chunk_select: true,
            mma_attention: true,
            idx_shadow: 0,
            idx_rerank: false,
            idx_tq4: false,
            idx_copy_tq4: false,
            idx_host: false,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct KvStats {
    pub forwards: u64,
    /// idx_host: bf16 key moves to pinned RAM (decode) / back to VRAM (prefill chunk)
    pub idx_host_moves: u64,
    pub idx_dev_moves: u64,
    pub tokens: u64,
    pub promoted_blocks: u64,
    pub promoted_bytes: u64,
    pub cold_loads: u64,
    pub cold_bytes: u64,
    pub sync_selects: u64,
    pub writebacks: u64,
    pub spills: u64,
    pub hot_evictions: u64,
    pub warm_evictions: u64,
    /// prefill rows selected by the whole-chunk path / of those, rows redone sequentially
    pub chunk_rows: u64,
    pub chunk_redo_rows: u64,
    /// idx_shadow: sparse decode rows compared, sum and minimum of |sel_fp8 ∩ sel_bf16| / |sel_bf16|
    pub shadow_rows: u64,
    pub shadow_overlap_sum: f64,
    pub shadow_overlap_min: f64,
    /// promote_quota: layer steps whose promotion candidates were all refused by the per-sequence hot quota
    pub promo_skipped: u64,
    /// round 3b: complete prefix blocks that sequences borrowed from a shared prefix template (`load_prefix_shared`)
    pub prefix_shared_blocks: u64,
}

#[derive(Clone, Copy, Debug)]
struct BlockMeta {
    hot: i32,
    warm: i32,
    cold: Option<(u32, u64)>,
    complete: bool,
    promo: bool,
    /// raw indexer keys on NVMe (raw-key file, or in place in a prefix file)
    raw: Option<(u32, u64)>,
    /// raw indexer keys still in the pinned raw staging ring (slot), not yet written to NVMe
    rstage: i32,
    /// round 3b: warm slot of a shared prefix template (never evicted while the template lives)
    pin: bool,
    /// round 3b: `warm` is a template's pinned slot, borrowed (read-only), not owned by this block
    borrowed: bool,
}
impl BlockMeta {
    fn new() -> Self {
        Self { hot: -1, warm: -1, cold: None, complete: false, promo: false, raw: None, rstage: -1, pin: false, borrowed: false }
    }
    fn cold_only(&self) -> bool {
        self.hot < 0 && self.warm < 0 && self.cold.is_some()
    }
}

/// bf16 indexer keys: VRAM, or mapped pinned RAM (`idx_host`, decoding sequences)
enum KeyBuf {
    Dev(DeviceBuffer),
    Host(PinnedBuffer, u64),
}
impl KeyBuf {
    fn new(bytes: usize, host: bool) -> Result<Self> {
        Ok(if host {
            let b = PinnedBuffer::new(bytes).map_err(|e| anyhow!("pinned indexer keys ({} MB): {e}", bytes >> 20))?;
            let d = crate::ffi::host_dev_ptr(b.as_ptr())?;
            KeyBuf::Host(b, d)
        } else {
            KeyBuf::Dev(DeviceBuffer::new(bytes)?)
        })
    }
    fn ptr(&self) -> DevPtr {
        match self {
            KeyBuf::Dev(b) => b.ptr(),
            KeyBuf::Host(_, d) => DevPtr(*d),
        }
    }
    fn vram(&self) -> usize {
        match self {
            KeyBuf::Dev(b) => b.len(),
            KeyBuf::Host(..) => 0,
        }
    }
    fn ram(&self) -> usize {
        match self {
            KeyBuf::Dev(_) => 0,
            KeyBuf::Host(b, _) => b.len(),
        }
    }
    fn is_host(&self) -> bool {
        matches!(self, KeyBuf::Host(..))
    }
}

struct SeqLayer {
    len: usize,
    blocks: Vec<BlockMeta>,
    table: DeviceBuffer,
    table_cap: usize,
    table_host: Vec<u64>,
    dirty: Option<(usize, usize)>,
    /// dirty entries (round 2e): a sparse update is staged as (index, value) pairs instead of the whole range
    dirty_idx: Vec<u32>,
    idx8: Option<DeviceBuffer>,
    idxs: Option<DeviceBuffer>,
    idx16: Option<KeyBuf>,
    gcap: usize,
    ring: DeviceBuffer,
    /// previous step's selection: 512 i32 + count
    sref: DeviceBuffer,
    n_cold: usize,
    pending: Vec<(u32, u32, Arc<Event>)>,
    stat_buf: PinnedBuffer,
    /// device (UVA) address of stat_buf
    stat_dev: u64,
    stat_ev: Event,
    stat_valid: bool,
    /// the warm-start selection must be invalidated before the next select (deferred from `truncate`)
    sref_reset: bool,
    /// blocks selected by the previous promotion-planning step (sorted): promotion needs reuse evidence
    prev_blocks: Vec<u32>,
    /// pinned (src, dst) job list of the promotion batch in flight (one batch per layer at a time)
    promo_jobs: PinnedBuffer,
    promo_jobs_dev: u64,
    /// idx_shadow: FP8 copy of the bf16 keys (row 128 B + f32 scale), its warm start, groups converted
    sh8: Option<DeviceBuffer>,
    shs: Option<DeviceBuffer>,
    sh_sref: Option<DeviceBuffer>,
    sh_cap: usize,
    sh_n: usize,
}

struct Seq {
    layers: Vec<SeqLayer>,
    /// MRoPE rotary position (t,h,w) of every group's first token; None while all positions equal the cache
    /// index (text). Shared by all layers (they see the same positions).
    gpos: Option<Vec<[i32; 3]>>,
    /// round 6: device position slot of the graph-replayable decode path (-1: none) and the position last written
    kslot: i32,
    kpos: i64,
}

/// Round 6: process-wide allocator of the device position slots (moe-kv's g_kvpos array).
static KV_SLOTS: std::sync::Mutex<[bool; 256]> = std::sync::Mutex::new([false; 256]);
fn kslot_alloc() -> i32 {
    let mut m = KV_SLOTS.lock().unwrap();
    match m.iter().position(|&u| !u) {
        Some(i) => {
            m[i] = true;
            i as i32
        }
        None => -1,
    }
}
fn kslot_free(i: i32) {
    if i >= 0 {
        KV_SLOTS.lock().unwrap()[i as usize] = false;
    }
}
fn graph_attn_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("MOE_ATTN_GRAPH").is_ok_and(|v| v == "0")
            && std::env::var_os("MOE_IDX_THRESH_OLD").is_none()
            && std::env::var_os("MOE_KV_SYNC").is_none()
    })
}
/// grid-sizing bucket of the graph path (tokens): graphs are re-captured when the position crosses one
/// (MOE_GRAPH_BUCKET overrides, for tests)
fn graph_bucket() -> usize {
    static B: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *B.get_or_init(|| std::env::var("MOE_GRAPH_BUCKET").ok().and_then(|v| v.parse().ok()).filter(|&b| b >= 8).unwrap_or(8192))
}

/// Decode-row buffers of one `forward_multi` item (MAX_TQ rows): the select output and the post-kernel q / gate the
/// attention launch reads, kept per item so all selects can run before a single host sync.
struct MultiSlot {
    q: DeviceBuffer,
    gate: DeviceBuffer,
    sel: DeviceBuffer,
    sel_cnt: DeviceBuffer,
}

impl MultiSlot {
    fn new() -> Result<Self> {
        Ok(Self {
            q: DeviceBuffer::new(MAX_TQ * 4096 * 2)?,
            gate: DeviceBuffer::new(MAX_TQ * 4096 * 2)?,
            sel: DeviceBuffer::new(MAX_TQ * SELW * 4)?,
            sel_cnt: DeviceBuffer::new(MAX_TQ * 4)?,
        })
    }
}

/// Per-chunk state carried from `chunk_pre` (projections .. selection) to `chunk_post` (attention .. bookkeeping).
struct ChunkState {
    b0: usize,
    b1: usize,
    prev_groups: Option<Vec<i32>>,
}

struct Ws {
    proj: DeviceBuffer,
    q: DeviceBuffer,
    gate: DeviceBuffer,
    qidx: DeviceBuffer,
    sel: DeviceBuffer,
    sel_cnt: DeviceBuffer,
    attn: DeviceBuffer,
    pm: DeviceBuffer,
    pl: DeviceBuffer,
    pacc: DeviceBuffer,
    mode: DeviceBuffer,
    thr: DeviceBuffer,
    cand_cnt: DeviceBuffer,
    cand_idx: DeviceBuffer,
    cand_sc: DeviceBuffer,
    rowstate: DeviceBuffer,
    ghist: DeviceBuffer,
    scratch: DeviceBuffer,
    gstride: usize,
    sel_host: PinnedBuffer,
    staging: PinnedBuffer,
    // prefill staging
    stage: Option<DeviceBuffer>,
    stage_cap: usize,
    stage_local: DeviceBuffer,
    stage_mark: DeviceBuffer,
    stage_src: DeviceBuffer,
    stage_cnt: DeviceBuffer,
    // whole-chunk selection
    pmode: DeviceBuffer,
    pthr: DeviceBuffer,
    pcnt: DeviceBuffer,
    pidx: DeviceBuffer,
    psc: DeviceBuffer,
    pdense: DeviceBuffer,
    // MRoPE positions of the current chunk: per token (t,h,w), per new group (first token)
    rpos: DeviceBuffer,
    gpos: DeviceBuffer,
    // group-granular staging (mma prefill path): per-group local pointer, mark, slot sources
    gstage_cap: usize,
    gstage_local: DeviceBuffer,
    gstage_mark: DeviceBuffer,
    gstage_src: DeviceBuffer,
    pmode_host: PinnedBuffer,
    /// rotated indexer queries (TurboQuant indexer keys / tq4 copy)
    qrot: DeviceBuffer,
}
impl Ws {
    fn new(chunk: usize, max_groups: usize, max_blocks: usize, stage_blocks: usize, hot: usize, gbytes: usize) -> Result<Self> {
        let cap = unsafe { ffi::moe_kv_cap() } as usize;
        let ns = MAX_TQ * 16 * MAX_SPLIT;
        Ok(Self {
            proj: DeviceBuffer::new(chunk * PROJ_W * 2)?,
            q: DeviceBuffer::new(chunk * 4096 * 2)?,
            gate: DeviceBuffer::new(chunk * 4096 * 2)?,
            qidx: DeviceBuffer::new(chunk * 512 * 4)?,
            sel: DeviceBuffer::new(chunk * SELW * 4)?,
            sel_cnt: DeviceBuffer::new(chunk * 4)?,
            attn: DeviceBuffer::new(chunk * 4096 * 2)?,
            pm: DeviceBuffer::new(ns * 4)?,
            pl: DeviceBuffer::new(ns * 4)?,
            pacc: DeviceBuffer::new(ns * 256 * 4)?,
            mode: DeviceBuffer::new(MAX_TQ * 4)?,
            thr: DeviceBuffer::new(MAX_TQ * 4)?,
            cand_cnt: DeviceBuffer::new(MAX_TQ * 4)?,
            cand_idx: DeviceBuffer::new(MAX_TQ * cap * 4)?,
            cand_sc: DeviceBuffer::new(MAX_TQ * cap * 4)?,
            rowstate: DeviceBuffer::new(MAX_TQ * ROWSTATE_BYTES)?,
            ghist: {
                // also cleared by every select call; zeroed here so no buffer starts with stale bytes
                let b = DeviceBuffer::new(MAX_TQ * 4096 * 4)?;
                let s = Stream::new()?;
                b.zero(&s)?;
                sync_at(&s, 273)?;
                b
            },
            scratch: DeviceBuffer::new(MAX_TQ * max_groups.max(1) * 4)?,
            gstride: max_groups.max(1),
            sel_host: PinnedBuffer::new(chunk * (SELW + 1) * 4)?,
            staging: PinnedBuffer::new(hot + RAW_BYTES)?,
            stage: if stage_blocks > 0 { Some(DeviceBuffer::new(stage_blocks * hot).context("prefill staging area")?) } else { None },
            stage_cap: stage_blocks,
            stage_local: DeviceBuffer::new(max_blocks.max(1) * 8)?,
            stage_mark: DeviceBuffer::new(max_blocks.max(1))?,
            stage_src: DeviceBuffer::new(stage_blocks.max(1) * 8)?,
            stage_cnt: DeviceBuffer::new(4)?,
            pmode: DeviceBuffer::new(chunk * 4)?,
            pthr: DeviceBuffer::new(chunk * 4)?,
            pcnt: DeviceBuffer::new(chunk * 4)?,
            pidx: DeviceBuffer::new(chunk * cap * 4)?,
            psc: DeviceBuffer::new(chunk * cap * 4)?,
            pdense: DeviceBuffer::new(chunk * 2048 * 4)?,
            rpos: DeviceBuffer::new(chunk * 12)?,
            gpos: DeviceBuffer::new((chunk / 4 + 2) * 12)?,
            gstage_cap: stage_blocks * hot / gbytes,
            gstage_local: DeviceBuffer::new(max_groups.max(1) * 8)?,
            gstage_mark: DeviceBuffer::new(max_groups.max(1))?,
            gstage_src: DeviceBuffer::new((stage_blocks * hot / gbytes).max(1) * 8)?,
            pmode_host: PinnedBuffer::new(chunk * 4)?,
            qrot: DeviceBuffer::new(chunk * 512 * 4)?,
        })
    }
    fn bytes(&self) -> usize {
        [
            &self.proj, &self.q, &self.gate, &self.qidx, &self.sel, &self.sel_cnt, &self.attn, &self.pm, &self.pl, &self.pacc, &self.mode,
            &self.thr, &self.cand_cnt, &self.cand_idx, &self.cand_sc, &self.rowstate, &self.ghist, &self.scratch,
            &self.stage_local, &self.stage_mark, &self.stage_src, &self.stage_cnt, &self.pmode, &self.pthr, &self.pcnt, &self.pidx, &self.psc, &self.pdense, &self.rpos, &self.gpos, &self.gstage_local, &self.gstage_mark, &self.gstage_src, &self.qrot,
        ]
        .iter()
        .map(|b| b.len())
        .sum::<usize>()
            + self.stage.as_ref().map_or(0, |b| b.len())
    }
}

/// VRAM / RAM / NVMe usage snapshot.
#[derive(Debug, Clone, Default)]
pub struct MemReport {
    pub vram_weights: usize,
    pub vram_hot: usize,
    pub vram_idx_keys: usize,
    pub vram_tables_rings: usize,
    pub vram_workspace: usize,
    pub ram_warm: usize,
    /// bf16 indexer keys in pinned RAM (idx_host)
    pub ram_idx_keys: usize,
    pub nvme_spill: u64,
}
impl MemReport {
    pub fn vram_context(&self) -> usize {
        self.vram_hot + self.vram_idx_keys + self.vram_tables_rings + self.vram_workspace
    }
}

pub struct SparseAttention {
    cfg: TextConfig,
    pub opts: KvOptions,
    layer_ids: Vec<usize>,
    weights: Vec<DevAttnWeights>,
    pub rope: RopeParams,
    inv_freq: DeviceBuffer,
    hot: HotPool,
    warm: WarmPool,
    warm_locked: Vec<bool>,
    /// round 3b: prefix file -> hidden template sequence holding its pinned warm blocks (`load_prefix_shared`)
    shared_prefix: Vec<(std::path::PathBuf, SeqId)>,
    hot_locked: Vec<bool>,
    cold: ColdStore,
    seqs: HashMap<SeqId, Seq>,
    next_seq: SeqId,
    ws: Ws,
    copy: Stream,
    evict_ev: Event,
    /// Ticket of the last D2H write-back issued into a pinned warm slot (strictly increasing, one per
    /// write-back). `wb_synced` = highest ticket known complete (set only right after a host sync of
    /// the compute stream, which covers every write-back issued before it). A host read of a warm
    /// slot whose ticket is > wb_synced must synchronize first.
    wb_epoch: u64,
    wb_synced: u64,
    /// per-item q / gate / selection buffers of `forward_multi` (swapped into `ws` while an item runs)
    mslots: Vec<MultiSlot>,
    /// pinned read-back of the items' selections in `forward_multi`
    mhost: Option<PinnedBuffer>,
    dirty: Vec<(SeqId, usize)>,
    pub stats: KvStats,
    eps: f32,
    max_blocks: usize,
    max_groups: usize,
    /// the chunk being run carries MRoPE positions in ws.rpos / ws.gpos
    chunk_rpos: bool,
    chunk_gpos: bool,
    /// pinned staging ring for raw indexer keys of written-back blocks (D2H target; flushed to NVMe in batches)
    raw_stage: PinnedBuffer,
    /// per staging slot: (block, write-back ticket)
    raw_owner: Vec<Option<(BlockRef, u64)>>,
    raw_free: Vec<u32>,
    /// idx_shadow workspace: selection + count of the FP8 copy (device), host read-back of both selections
    shadow_ws: Option<(DeviceBuffer, DeviceBuffer, PinnedBuffer)>,
    /// round 6: position encoding of the kernels being enqueued (graph path: -(slot+1)) and the host state of
    /// the prepared graph step (seq, layer, t, pos0, chunk state)
    genc: Option<i32>,
    gpend: Option<(SeqId, usize, usize, usize, ChunkState)>,
    /// pinned ring for block-table updates (copied by a kernel), its device address, write offset (entries)
    /// and the in-flight uses (start, end, event)
    tab_ring: PinnedBuffer,
    tab_ring_dev: u64,
    tab_off: usize,
    tab_uses: std::collections::VecDeque<(usize, usize, Event)>,
    tab_pool: Vec<Event>,
    /// block bytes in VRAM / RAM / NVMe spill (K/V format dependent) and full payload incl. raw indexer keys
    hot_bytes: usize,
    block_bytes: usize,
    /// K / V bits of the format (8 = FP8)
    kb: i32,
    vb: i32,
}

/// u64 entries of the table-update ring
const TAB_RING: usize = 1 << 17;

/// raw-key staging slots (RAW_BYTES each)
const RAW_STAGE: usize = 1024;

/// Result of `SparseAttention::warm_up`.
#[derive(Debug, Clone, Default)]
pub struct WarmUpReport {
    /// cold-only blocks read into RAM slots
    pub loaded: usize,
    /// cold-only blocks left on NVMe (no free RAM slot)
    pub left_cold: usize,
    /// blocks copied into free VRAM hot slots
    pub promoted: usize,
    pub bytes: u64,
    pub seconds: f64,
}

fn check_geometry(cfg: &TextConfig) -> Result<()> {
    let ok = cfg.head_dim == 256
        && cfg.num_attention_heads == 16
        && cfg.num_key_value_heads == 2
        && cfg.indexer_n_heads == 4
        && cfg.indexer_head_dim == 128
        && cfg.indexer_kv_heads == 1
        && cfg.indexer_compress_ratio == 4
        && cfg.indexer_budget == 2048
        && cfg.hidden_size == 2048
        && (cfg.head_dim as f64 * cfg.partial_rotary_factor) as usize == 64;
    if !ok {
        bail!("moe-kv kernels are specialised for Qwen4-35B-A3B attention geometry");
    }
    Ok(())
}

pub fn attn_prefix(cfg: &TextConfig, layer: usize) -> String {
    crate::mock::attn_prefix(cfg, layer)
}

impl SparseAttention {
    /// Load the attention weights of `layers` (e.g. cfg.full_attention_layers() plus 40 for MTP).
    pub fn new(ws: &dyn WeightSource, layers: &[usize], opts: KvOptions) -> Result<Self> {
        let cfg = ws.config().clone();
        let mut host = Vec::new();
        for &l in layers {
            host.push(read_layer(ws, &attn_prefix(&cfg, l), opts.dense_fp8).with_context(|| format!("layer {l}"))?);
        }
        Self::from_host(cfg, layers, &host, opts)
    }

    pub fn from_host(cfg: TextConfig, layers: &[usize], host: &[HostAttnWeights], opts: KvOptions) -> Result<Self> {
        let mut me = Self::from_host_inner(cfg, layers, host, opts)?;
        me.tab_ring_dev = crate::ffi::host_dev_ptr(me.tab_ring.as_ptr())?;
        Ok(me)
    }

    fn from_host_inner(cfg: TextConfig, layers: &[usize], host: &[HostAttnWeights], opts: KvOptions) -> Result<Self> {
        check_geometry(&cfg)?;
        check_layout()?;
        if opts.chunk == 0 || opts.chunk > 2048 {
            bail!("chunk must be 1..=2048");
        }
        let s = Stream::new()?;
        let weights = host.iter().map(|h| DevAttnWeights::upload(h, &s)).collect::<Result<Vec<_>>>()?;
        let rope = RopeParams::from_config(&cfg, opts.max_context, opts.yarn_factor);
        if rope.mrope_section != [11, 11, 10] {
            bail!("mrope_section {:?} unsupported (kernels implement interleaved [11,11,10])", rope.mrope_section);
        }
        let inv_freq = DeviceBuffer::new(rope.inv_freq.len() * 4)?;
        inv_freq.upload(bytemuck::cast_slice(&rope.inv_freq), &s)?;
        sync_at(&s, 449)?;
        let max_blocks = opts.max_context.div_ceil(BT);
        let max_groups = opts.max_context / 4 + 1;
        let hot_bytes = opts.kv_format.hot_bytes();
        let (kb, vb) = opts.kv_format.bits();
        let warm = WarmPool::new(opts.warm_blocks, opts.warm_chunk_blocks, hot_bytes)?;
        Ok(Self {
            eps: cfg.rms_norm_eps as f32,
            cfg,
            layer_ids: layers.to_vec(),
            weights,
            rope,
            inv_freq,
            hot: HotPool::new(opts.hot_blocks, hot_bytes)?,
            warm_locked: vec![false; opts.warm_blocks],
            shared_prefix: Vec::new(),
            hot_locked: vec![false; opts.hot_blocks],
            warm,
            cold: ColdStore::new(&opts.cold_dir, hot_bytes),
            seqs: HashMap::new(),
            next_seq: 1,
            ws: Ws::new(opts.chunk, max_groups, max_blocks, opts.stage_blocks, hot_bytes, opts.kv_format.group_bytes())?,
            copy: Stream::new()?,
            evict_ev: Event::new()?,
            wb_epoch: 0,
            wb_synced: 0,
            mslots: Vec::new(),
            mhost: None,
            dirty: Vec::new(),
            stats: KvStats::default(),
            max_blocks,
            max_groups,
            chunk_rpos: false,
            chunk_gpos: false,
            tab_ring_dev: 0,
            tab_ring: PinnedBuffer::new(TAB_RING * 8)?,
            tab_off: 0,
            tab_uses: Default::default(),
            tab_pool: Vec::new(),
            raw_stage: PinnedBuffer::new(RAW_STAGE * RAW_BYTES)?,
            raw_owner: vec![None; RAW_STAGE],
            raw_free: (0..RAW_STAGE as u32).rev().collect(),
            shadow_ws: None,
            genc: None,
            gpend: None,
            hot_bytes,
            block_bytes: hot_bytes + RAW_BYTES,
            kb: kb as i32,
            vb: vb as i32,
            opts,
        })
    }

    pub fn config(&self) -> &TextConfig {
        &self.cfg
    }
    pub fn layers(&self) -> &[usize] {
        &self.layer_ids
    }
    fn li(&self, layer: usize) -> Result<usize> {
        self.layer_ids.iter().position(|&l| l == layer).ok_or_else(|| anyhow!("layer {layer} not owned by SparseAttention"))
    }

    pub fn memory_report(&self) -> MemReport {
        let mut r = MemReport {
            vram_weights: self.weights.iter().map(|w| w.bytes()).sum::<usize>() + self.inv_freq.len(),
            vram_hot: self.hot.bytes(),
            vram_workspace: self.ws.bytes(),
            ram_warm: self.warm.bytes(),
            nvme_spill: self.cold.spill_bytes() + self.cold.raw_bytes(),
            ..Default::default()
        };
        for s in self.seqs.values() {
            for l in &s.layers {
                r.vram_idx_keys += l.idx8.as_ref().map_or(0, |b| b.len()) + l.idxs.as_ref().map_or(0, |b| b.len()) + l.idx16.as_ref().map_or(0, |b| b.vram());
                r.ram_idx_keys += l.idx16.as_ref().map_or(0, |b| b.ram());
                // scan copy of idx_rerank / idx_shadow (FP8 or tq4)
                r.vram_idx_keys += l.sh8.as_ref().map_or(0, |b| b.len()) + l.shs.as_ref().map_or(0, |b| b.len());
                r.vram_tables_rings += l.table.len() + l.ring.len() + l.sref.len();
            }
        }
        r
    }

    fn new_layer(&self) -> Result<SeqLayer> {
        let table_cap = self.max_blocks.min(1024);
        let gcap = self.max_groups.min(16384);
        let s = Stream::new()?;
        let table = DeviceBuffer::new(table_cap * 8)?;
        table.zero(&s)?;
        let sref = DeviceBuffer::new((SELW + 1) * 4)?;
        sref.zero(&s)?;
        let (idx8, idxs, idx16) = if self.idx8_mode() {
            (Some(DeviceBuffer::new(gcap * self.idx_row8())?), Some(DeviceBuffer::new(gcap * 4)?), None)
        } else {
            // idx_host: keys start in pinned RAM (prefix loads and decode-only sequences never hold VRAM keys)
            (None, None, Some(KeyBuf::new(gcap * 256, self.idx_host_on())?))
        };
        let ring = DeviceBuffer::new(RING * 128 * 2)?;
        ring.zero(&s)?;
        let promo_jobs = PinnedBuffer::new(self.opts.promote_per_step.max(1) * 16)?;
        let promo_jobs_dev = crate::ffi::host_dev_ptr(promo_jobs.as_ptr())?;
        sync_at(&s, 536)?;
        let mut sl = SeqLayer {
            len: 0,
            blocks: Vec::new(),
            table,
            table_cap,
            table_host: vec![0; table_cap],
            dirty: None,
            dirty_idx: Vec::new(),
            idx8,
            idxs,
            idx16,
            gcap,
            ring,
            sref,
            n_cold: 0,
            pending: Vec::new(),
            stat_dev: 0,
            stat_buf: PinnedBuffer::new((SELW + 1) * 4)?,
            stat_ev: Event::new()?,
            stat_valid: false,
            sref_reset: false,
            prev_blocks: Vec::new(),
            promo_jobs,
            promo_jobs_dev,
            sh8: None,
            shs: None,
            sh_sref: None,
            sh_cap: 0,
            sh_n: 0,
        };
        sl.stat_dev = crate::ffi::host_dev_ptr(sl.stat_buf.as_ptr())?;
        Ok(sl)
    }

    // ?????????????????????????????????????????????????? table / tier helpers ??????????????????????????????????????????????????

    fn set_table(&mut self, seq: SeqId, li: usize, b: usize, v: u64) {
        let sl = &mut self.seqs.get_mut(&seq).unwrap().layers[li];
        sl.table_host[b] = v;
        if sl.dirty_idx.len() < 4096 {
            sl.dirty_idx.push(b as u32);
        }
        sl.dirty = Some(match sl.dirty {
            None => (b, b),
            Some((lo, hi)) => (lo.min(b), hi.max(b)),
        });
        self.dirty.push((seq, li));
    }

    fn flush_tables(&mut self, s: &Stream) -> Result<()> {
        let list = std::mem::take(&mut self.dirty);
        for (seq, li) in list {
            let Some(sq) = self.seqs.get_mut(&seq) else { continue };
            let sl = &mut sq.layers[li];
            if let Some((lo, hi)) = sl.dirty.take() {
                let mut n = hi - lo + 1;
                let mut idx = std::mem::take(&mut sl.dirty_idx);
                let complete = idx.len() < 4096; // no push was dropped
                idx.sort_unstable();
                idx.dedup();
                // sparse: (index, value) pairs, 2 ring entries each (a decode step touches a few blocks spread
                // over the whole table; the dense range would wrap the staging ring every step)
                let sparse = complete && 2 * idx.len() < n;
                if sparse {
                    n = 2 * idx.len();
                }
                if n > TAB_RING / 4 {
                    // pageable source: staged by the driver before return, so the mirror may change afterwards
                    memcpy_h2d(sl.table.ptr().offset(lo * 8), sl.table_host[lo..].as_ptr() as *const u8, n * 8, s)?;
                    continue;
                }
                // small update: stage in the pinned ring, copy with a kernel (no kernel <-> memcpy switch)
                let mut o = self.tab_off;
                if o + n > TAB_RING {
                    o = 0;
                }
                // the region must not be read by an unfinished earlier copy
                while let Some((a, b, ev)) = self.tab_uses.front() {
                    let overlap = *a < o + n && o < *b;
                    if !ev.is_done() {
                        if !overlap {
                            break;
                        }
                        { sync_count(606); ev.synchronize()?; }
                    }
                    let (_, _, ev) = self.tab_uses.pop_front().unwrap();
                    self.tab_pool.push(ev);
                }
                let dst = unsafe { std::slice::from_raw_parts_mut((self.tab_ring.as_ptr() as *mut u64).add(o), n) };
                if sparse {
                    for (k, &i) in idx.iter().enumerate() {
                        dst[2 * k] = i as u64;
                        dst[2 * k + 1] = sl.table_host[i as usize];
                    }
                    ck(
                        unsafe { ffi::moe_kv_scatter_u64(sl.table.ptr().as_mut_ptr() as *mut u64, (self.tab_ring_dev as *const u64).add(o), idx.len() as i32, s.raw()) },
                        "moe_kv_scatter_u64",
                    )?;
                } else {
                    dst.copy_from_slice(&sl.table_host[lo..=hi]);
                    ck(
                        unsafe { ffi::moe_kv_copy_u64(sl.table.ptr().offset(lo * 8).as_mut_ptr() as *mut u64, (self.tab_ring_dev as *const u64).add(o), n as i32, s.raw()) },
                        "moe_kv_copy_u64",
                    )?;
                }
                idx.clear();
                let sl = &mut self.seqs.get_mut(&seq).unwrap().layers[li];
                sl.dirty_idx = idx;
                let ev = match self.tab_pool.pop() {
                    Some(e) => e,
                    None => Event::new()?,
                };
                ev.record(s)?;
                self.tab_uses.push_back((o, o + n, ev));
                self.tab_off = o + n;
            }
        }
        Ok(())
    }

    /// Round 4: small host -> device upload through the pinned table ring and a copy kernel. A cudaMemcpyAsync
    /// H2D goes through the copy engine, where it queues behind the expert cache's 3 MB prefetch copies (the
    /// GPU then idled up to ~1 ms on a 100-byte upload). `cap`: bytes writable at `dst` (rounded up to u64).
    fn upload_small(&mut self, dst: DevPtr, src: &[u8], cap: usize, s: &Stream) -> Result<()> {
        let n = src.len().div_ceil(8);
        if n == 0 {
            return Ok(());
        }
        if n * 8 > cap || n > TAB_RING / 4 || std::env::var_os("MOE_KV_UPLOAD_MEMCPY").is_some() {
            memcpy_h2d(dst, src.as_ptr(), src.len(), s)?;
            return Ok(());
        }
        let mut o = self.tab_off;
        if o + n > TAB_RING {
            o = 0;
        }
        while let Some((a, b, ev)) = self.tab_uses.front() {
            let overlap = *a < o + n && o < *b;
            if !ev.is_done() {
                if !overlap {
                    break;
                }
                ev.synchronize()?;
            }
            let (_, _, ev) = self.tab_uses.pop_front().unwrap();
            self.tab_pool.push(ev);
        }
        let ring = unsafe { std::slice::from_raw_parts_mut((self.tab_ring.as_ptr() as *mut u8).add(o * 8), n * 8) };
        ring[..src.len()].copy_from_slice(src);
        ring[src.len()..].fill(0);
        ck(
            unsafe { ffi::moe_kv_copy_u64(dst.as_mut_ptr() as *mut u64, (self.tab_ring_dev as *const u64).add(o), n as i32, s.raw()) },
            "moe_kv_copy_u64",
        )?;
        let ev = match self.tab_pool.pop() {
            Some(e) => e,
            None => Event::new()?,
        };
        ev.record(s)?;
        self.tab_uses.push_back((o, o + n, ev));
        self.tab_off = o + n;
        Ok(())
    }

    fn meta(&self, r: BlockRef) -> &BlockMeta {
        &self.seqs[&r.seq].layers[r.layer as usize].blocks[r.block as usize]
    }

    fn with_meta<T>(&mut self, r: BlockRef, f: impl FnOnce(&mut BlockMeta) -> T) -> T {
        let sl = &mut self.seqs.get_mut(&r.seq).unwrap().layers[r.layer as usize];
        let m = &mut sl.blocks[r.block as usize];
        let was = m.cold_only();
        let out = f(m);
        let now = m.cold_only();
        if was && !now {
            sl.n_cold -= 1;
        } else if !was && now {
            sl.n_cold += 1;
        }
        out
    }

    /// Finish all in-flight promotions (copy stream sync) so their slots become ordinary resident blocks.
    fn settle_promotions(&mut self) -> Result<bool> {
        let keys: Vec<(SeqId, usize)> = self
            .seqs
            .iter()
            .flat_map(|(k, s)| s.layers.iter().enumerate().filter(|(_, l)| !l.pending.is_empty()).map(move |(i, _)| (*k, i)))
            .collect();
        if keys.is_empty() {
            return Ok(false);
        }
        sync_at(&self.copy, 657)?;
        for (seq, li) in keys {
            let pend = std::mem::take(&mut self.seqs.get_mut(&seq).unwrap().layers[li].pending);
            for (b, slot, _) in pend {
                let r = BlockRef { seq, layer: li as u16, block: b };
                self.with_meta(r, |m| {
                    m.hot = slot as i32;
                    m.promo = false;
                });
                let p = self.hot.ptr(slot);
                self.set_table(seq, li, b as usize, p);
            }
        }
        Ok(true)
    }

    fn alloc_hot(&mut self, r: BlockRef) -> Result<u32> {
        match self.alloc_hot_once(r) {
            Ok(v) => Ok(v),
            Err(e) => {
                if self.settle_promotions()? {
                    self.alloc_hot_once(r)
                } else {
                    Err(e)
                }
            }
        }
    }

    fn alloc_hot_once(&mut self, r: BlockRef) -> Result<u32> {
        if let Some(s) = self.hot.clock.take_free(r) {
            return Ok(s);
        }
        let seqs = &self.seqs;
        let hl = &self.hot_locked;
        let v = self
            .hot
            .clock
            .victim(|i, o| {
                if hl[i as usize] {
                    return false;
                }
                let m = &seqs[&o.seq].layers[o.layer as usize].blocks[o.block as usize];
                m.complete && !m.promo && m.hot >= 0 && (m.warm >= 0 || m.cold.is_some())
            })
            .ok_or_else(|| anyhow!("VRAM hot KV pool exhausted ({} blocks); increase hot_blocks", self.hot.clock.len()))?;
        let o = self.hot.clock.owner[v as usize].unwrap();
        let warm = self.meta(o).warm;
        let dev = if warm >= 0 { self.warm.dev(warm as u32) } else { 0 };
        self.with_meta(o, |m| m.hot = -1);
        self.set_table(o.seq, o.layer as usize, o.block as usize, dev);
        self.hot.clock.owner[v as usize] = Some(r);
        self.hot.clock.touch(v);
        self.stats.hot_evictions += 1;
        Ok(v)
    }

    /// Warm slot for `r`; evicts (spilling to NVMe if needed). None if no slot can be freed.
    fn alloc_warm(&mut self, r: BlockRef, s: &Stream) -> Result<Option<u32>> {
        match self.alloc_warm_once(r, s)? {
            Some(w) => Ok(Some(w)),
            None => {
                if self.settle_promotions()? {
                    self.alloc_warm_once(r, s)
                } else {
                    Ok(None)
                }
            }
        }
    }

    fn alloc_warm_once(&mut self, r: BlockRef, s: &Stream) -> Result<Option<u32>> {
        if let Some(w) = self.warm.clock.take_free(r) {
            return Ok(Some(w));
        }
        let seqs = &self.seqs;
        let locked = &self.warm_locked;
        let Some(v) = self.warm.clock.victim(|i, o| {
            let m = &seqs[&o.seq].layers[o.layer as usize].blocks[o.block as usize];
            !locked[i as usize] && m.complete && !m.promo && m.warm >= 0 && !m.pin
        }) else {
            return Ok(None);
        };
        self.evict_warm_slot(v, r, s).map(Some)
    }

    fn evict_warm_slot(&mut self, v: u32, r: BlockRef, s: &Stream) -> Result<u32> {
        let o = self.warm.clock.owner[v as usize].unwrap();
        let m = *self.meta(o);
        if m.cold.is_none() {
            if self.warm.epoch[v as usize] > self.wb_synced {
                sync_at(s, 748)?;
                self.wb_synced = self.wb_epoch;
            }
            let loc = self.cold.write_block(self.warm.slice(v))?;
            self.with_meta(o, |m| m.cold = Some(loc));
            self.stats.spills += 1;
        }
        self.with_meta(o, |m| m.warm = -1);
        if m.hot < 0 {
            self.set_table(o.seq, o.layer as usize, o.block as usize, 0);
        }
        self.warm.clock.owner[v as usize] = Some(r);
        self.warm.clock.touch(v);
        self.stats.warm_evictions += 1;
        Ok(v)
    }

    fn ensure_capacity(&mut self, seq: SeqId, li: usize, blocks: usize, groups: usize, s: &Stream) -> Result<()> {
        let fp8 = self.idx8_mode();
        let row8 = self.idx_row8();
        let (max_blocks, max_groups) = (self.max_blocks, self.max_groups);
        let sl = &mut self.seqs.get_mut(&seq).unwrap().layers[li];
        if blocks > sl.table_cap {
            let cap = blocks.max(sl.table_cap * 2).min(max_blocks);
            let t = DeviceBuffer::new(cap * 8)?;
            sl.table_host.resize(cap, 0);
            memcpy_h2d(t.ptr(), sl.table_host.as_ptr() as *const u8, cap * 8, s)?;
            sync_at(s, 775)?;
            sl.table = t;
            sl.table_cap = cap;
            sl.dirty = None;
            sl.dirty_idx.clear();
        }
        if groups > sl.gcap {
            let cap = groups.max(sl.gcap * 2).min(max_groups);
            let old = sl.gcap;
            if fp8 {
                let k = DeviceBuffer::new(cap * row8)?;
                let sc = DeviceBuffer::new(cap * 4)?;
                memcpy_d2d(k.ptr(), sl.idx8.as_ref().unwrap().ptr(), old * row8, s)?;
                memcpy_d2d(sc.ptr(), sl.idxs.as_ref().unwrap().ptr(), old * 4, s)?;
                sync_at(s, 788)?;
                sl.idx8 = Some(k);
                sl.idxs = Some(sc);
            } else {
                let k = KeyBuf::new(cap * 256, sl.idx16.as_ref().unwrap().is_host())?;
                memcpy_d2d(k.ptr(), sl.idx16.as_ref().unwrap().ptr(), old * 256, s)?;
                sync_at(s, 794)?;
                sl.idx16 = Some(k);
            }
            sl.gcap = cap;
        }
        Ok(())
    }

    /// compressed indexer keys live in `idx8` (+ `idxs` scales): FP8, q4 or tq4
    /// idx_host applies: bf16 keys with the rerank scan copy
    fn idx_host_on(&self) -> bool {
        self.opts.idx_host && !self.idx8_mode() && self.opts.idx_rerank
    }

    /// Move (seq, layer)'s bf16 indexer keys to pinned RAM (`host`) or back to VRAM. Synchronous (once per
    /// sequence and phase change).
    fn place_keys(&mut self, seq: SeqId, li: usize, host: bool, s: &Stream) -> Result<()> {
        if self.seqs[&seq].layers[li].idx16.as_ref().is_none_or(|k| k.is_host() == host) {
            return Ok(());
        }
        // at most one sequence per layer holds VRAM keys: a prefill chunk first sends the others back to RAM
        if !host {
            let others: Vec<SeqId> = self.seqs.iter().filter(|(q, sq)| **q != seq && sq.layers[li].idx16.as_ref().is_some_and(|k| !k.is_host())).map(|(q, _)| *q).collect();
            for q in others {
                self.place_keys(q, li, true, s)?;
            }
        }
        let sl = &mut self.seqs.get_mut(&seq).unwrap().layers[li];
        let Some(cur) = &sl.idx16 else { return Ok(()) };
        if cur.is_host() == host {
            return Ok(());
        }
        let used = (sl.len / 4 + 1).min(sl.gcap);
        let k = KeyBuf::new(sl.gcap * 256, host)?;
        memcpy_d2d(k.ptr(), cur.ptr(), used * 256, s)?;
        sync_at(s, 9001)?;
        sl.idx16 = Some(k);
        if host {
            self.stats.idx_host_moves += 1;
        } else {
            self.stats.idx_dev_moves += 1;
        }
        Ok(())
    }

    fn idx8_mode(&self) -> bool {
        self.opts.idx_fp8 || self.opts.idx_q4 || self.opts.idx_tq4
    }
    /// bytes per group of the `idx8` buffer: FP8 row (128), q4 row (80) or tq4 row (64)
    fn idx_row8(&self) -> usize {
        if self.opts.idx_tq4 {
            64
        } else if self.opts.idx_q4 {
            80
        } else {
            128
        }
    }
    /// indexer key format for the kernels: 0 bf16, 1 FP8, 2 q4, 4 tq4
    fn idx_fmt(&self) -> i32 {
        if self.opts.idx_tq4 {
            4
        } else if self.opts.idx_q4 {
            2
        } else {
            self.opts.idx_fp8 as i32
        }
    }
    /// the post kernel must write rotated indexer queries (ws.qrot)
    fn need_qrot(&self) -> bool {
        self.opts.idx_tq4 || (self.opts.idx_copy_tq4 && !self.idx8_mode() && (self.opts.idx_rerank || self.opts.idx_shadow > 0))
    }
    /// persisted bytes per group (idx8 row + f32 scale, or bf16 row)
    fn idx_row_file(&self) -> usize {
        if self.idx8_mode() {
            self.idx_row8() + 4
        } else {
            256
        }
    }

    fn idx_ptrs(sl: &SeqLayer) -> (DevPtr, DevPtr, DevPtr) {
        (
            sl.idx8.as_ref().map_or(DevPtr::NULL, |b| b.ptr()),
            sl.idxs.as_ref().map_or(DevPtr::NULL, |b| b.ptr()),
            sl.idx16.as_ref().map_or(DevPtr::NULL, |b| b.ptr()),
        )
    }

    /// Apply finished promotions of (seq, layer). `force`: also wait for unfinished ones (stream wait);
    /// otherwise those stay pending and the attention keeps reading the RAM copy (no stall on the copy engine).
    fn apply_pending(&mut self, seq: SeqId, li: usize, s: &Stream, force: bool) -> Result<()> {
        let mut pend = std::mem::take(&mut self.seqs.get_mut(&seq).unwrap().layers[li].pending);
        if !force {
            let (done, keep): (Vec<_>, Vec<_>) = pend.into_iter().partition(|p| p.2.is_done());
            self.seqs.get_mut(&seq).unwrap().layers[li].pending = keep;
            pend = done;
        }
        let mut waited: Vec<*const Event> = Vec::new();
        for (b, slot, ev) in pend {
            if !waited.contains(&Arc::as_ptr(&ev)) {
                s.wait(&ev)?;
                waited.push(Arc::as_ptr(&ev));
            }
            let r = BlockRef { seq, layer: li as u16, block: b };
            self.with_meta(r, |m| {
                m.hot = slot as i32;
                m.promo = false;
            });
            let p = self.hot.ptr(slot);
            self.set_table(seq, li, b as usize, p);
        }
        Ok(())
    }

    /// Promote selected warm blocks into VRAM asynchronously (copy stream). Applied at the next forward.
    fn plan_promotions(&mut self, seq: SeqId, li: usize, groups: &[i32], s: &Stream) -> Result<()> {
        // round 7 study: MOE_KV_WS_LOG=FILE appends "layer len g g g ..." per decode step (working-set simulation)
        static WS_LOG: std::sync::OnceLock<Option<std::ffi::OsString>> = std::sync::OnceLock::new();
        if let Some(path) = WS_LOG.get_or_init(|| std::env::var_os("MOE_KV_WS_LOG")) {
            use std::io::Write;
            if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
                let len = self.seqs[&seq].layers[li].len;
                let mut line = format!("{li} {len}");
                for g in groups {
                    line.push(' ');
                    line.push_str(&g.to_string());
                }
                let _ = writeln!(f, "{line}");
            }
        }
        if self.hot.clock.len() == 0 {
            return Ok(());
        }
        // one batch in flight per (seq, layer): self-throttles promotion to the copy bandwidth
        let busy = !self.seqs[&seq].layers[li].pending.is_empty();
        let mut cur: Vec<u32> = groups.iter().filter(|&&g| g >= 0).map(|&g| ((g as usize * 4) / BT) as u32).collect();
        cur.sort_unstable();
        cur.dedup();
        let prev = std::mem::replace(&mut self.seqs.get_mut(&seq).unwrap().layers[li].prev_blocks, cur.clone());
        let mut cand = Vec::new();
        for b in cur {
            let reused = prev.binary_search(&b).is_ok();
            let b = b as usize;
            let m = self.seqs[&seq].layers[li].blocks[b];
            if m.hot >= 0 {
                self.hot.clock.touch(m.hot as u32);
            } else if m.warm >= 0 && !m.promo {
                self.warm.clock.touch(m.warm as u32);
                if !busy && reused && cand.len() < self.opts.promote_per_step.min(self.hot.clock.len() / 4) {
                    cand.push(b);
                }
            }
        }
        if !cand.is_empty() && self.opts.promote_quota && self.seqs.len() > 1 {
            let quota = self.hot.clock.len() / self.seqs.len();
            let mine = self.hot.clock.owner.iter().filter(|o| o.is_some_and(|r| r.seq == seq)).count();
            cand.truncate(quota.saturating_sub(mine));
            if cand.is_empty() {
                self.stats.promo_skipped += 1;
            }
        }
        if cand.is_empty() {
            return Ok(());
        }
        let mut issued = Vec::new();
        for b in cand {
            let r = BlockRef { seq, layer: li as u16, block: b as u32 };
            let Ok(slot) = self.alloc_hot(r) else { break };
            self.with_meta(r, |m| m.promo = true);
            issued.push((b, slot));
        }
        if issued.is_empty() {
            return Ok(());
        }
        self.flush_tables(s)?;
        self.evict_ev.record(s)?;
        self.copy.wait(&self.evict_ev)?;
        {
            // the previous batch of this layer is complete (busy check above), so its job list can be reused
            let sl = &self.seqs[&seq].layers[li];
            let jobs = unsafe { std::slice::from_raw_parts_mut(sl.promo_jobs.as_ptr() as *mut u64, 2 * issued.len()) };
            for (i, &(b, slot)) in issued.iter().enumerate() {
                let w = sl.blocks[b].warm as u32;
                jobs[2 * i] = self.warm.dev(w);
                jobs[2 * i + 1] = self.hot.ptr(slot);
            }
            ck(unsafe { ffi::moe_kv_copy_blocks(sl.promo_jobs_dev as *const u64, issued.len() as i32, self.hot_bytes as i32, self.copy.raw()) }, "moe_kv_copy_blocks")?;
        }
        let ev = Arc::new(Event::new()?);
        ev.record(&self.copy)?;
        let sl = &mut self.seqs.get_mut(&seq).unwrap().layers[li];
        for &(b, slot) in &issued {
            sl.pending.push((b as u32, slot, ev.clone()));
        }
        self.stats.promoted_blocks += issued.len() as u64;
        self.stats.promoted_bytes += (issued.len() * self.hot_bytes) as u64;
        Ok(())
    }

    /// Lock the slots the next attention launch reads (so staging cannot evict them).
    fn lock_blocks(&mut self, seq: SeqId, li: usize, blocks: &[usize], locked: &mut Vec<(bool, usize)>) {
        for &b in blocks {
            let m = self.seqs[&seq].layers[li].blocks[b];
            if m.hot >= 0 {
                if !self.hot_locked[m.hot as usize] {
                    self.hot_locked[m.hot as usize] = true;
                    locked.push((true, m.hot as usize));
                }
            } else if m.warm >= 0 && !self.warm_locked[m.warm as usize] {
                self.warm_locked[m.warm as usize] = true;
                locked.push((false, m.warm as usize));
            }
        }
    }
    fn unlock(&mut self, locked: Vec<(bool, usize)>) {
        for (hot, i) in locked {
            if hot {
                self.hot_locked[i] = false;
            } else {
                self.warm_locked[i] = false;
            }
        }
    }

    /// Load cold-only blocks into warm slots (parallel NVMe reads), or straight into VRAM slots when RAM
    /// has no evictable slot; update the table. New slots are added to `locked`.
    fn load_cold(&mut self, seq: SeqId, li: usize, need: &[usize], locked: &mut Vec<(bool, usize)>, s: &Stream) -> Result<()> {
        let mut direct = Vec::new();
        let mut jobs: Vec<(usize, u32, (u32, u64))> = Vec::new();
        let mut err = None;
        for &b in need {
            let r = BlockRef { seq, layer: li as u16, block: b as u32 };
            let loc = self.meta(r).cold.unwrap();
            match self.alloc_warm(r, s) {
                Ok(Some(w)) => {
                    self.warm_locked[w as usize] = true;
                    locked.push((false, w as usize));
                    jobs.push((b, w, loc));
                }
                Ok(None) => direct.push(b),
                Err(e) => {
                    err = Some(e);
                    break;
                }
            }
        }
        // host writes into warm slots: make sure no GPU work still reads the reused slots
        if !jobs.is_empty() {
            sync_at(s, 973)?;
            self.wb_synced = self.wb_epoch;
            let nthreads = jobs.len().clamp(1, 8);
            let per = jobs.len().div_ceil(nthreads);
            let cold = &self.cold;
            let warm = &self.warm;
            let res: Vec<Result<()>> = std::thread::scope(|sc| {
                let hs: Vec<_> = jobs
                    .chunks(per)
                    .map(|ch| {
                        sc.spawn(move || -> Result<()> {
                            for &(_, w, loc) in ch {
                                cold.read(loc, warm.slice_mut(w))?;
                            }
                            Ok(())
                        })
                    })
                    .collect();
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            for r in res {
                r?;
            }
        }
        for &(b, w, _) in &jobs {
            let r = BlockRef { seq, layer: li as u16, block: b as u32 };
            self.with_meta(r, |m| m.warm = w as i32);
            self.warm.epoch[w as usize] = 0;
            let d = self.warm.dev(w);
            self.set_table(seq, li, b, d);
        }
        self.stats.cold_loads += jobs.len() as u64;
        self.stats.cold_bytes += (jobs.len() * self.hot_bytes) as u64;
        self.cold.bytes_read += (jobs.len() * self.hot_bytes) as u64;
        if let Some(e) = err {
            return Err(e);
        }
        // RAM full of locked/unevictable slots: stage through pinned memory into VRAM slots
        for b in direct {
            let r = BlockRef { seq, layer: li as u16, block: b as u32 };
            let loc = self.meta(r).cold.unwrap();
            let slot = self.alloc_hot(r).map_err(|e| anyhow!("cannot stage cold block {b}: RAM and VRAM pools hold only locked blocks ({e})"))?;
            self.hot_locked[slot as usize] = true;
            locked.push((true, slot as usize));
            self.flush_tables(s)?;
            sync_at(s, 1018)?;
            self.cold.read(loc, &mut self.ws.staging.as_mut_slice()[..self.hot_bytes])?;
            memcpy_h2d(DevPtr(self.hot.ptr(slot)), self.ws.staging.as_ptr(), self.hot_bytes, s)?;
            sync_at(s, 1021)?;
            self.with_meta(r, |m| m.hot = slot as i32);
            let p = self.hot.ptr(slot);
            self.set_table(seq, li, b, p);
            self.stats.cold_loads += 1;
            self.stats.cold_bytes += self.hot_bytes as u64;
        }
        self.flush_tables(s)
    }

    fn writeback(&mut self, seq: SeqId, li: usize, b: usize, s: &Stream) -> Result<()> {
        let r = BlockRef { seq, layer: li as u16, block: b as u32 };
        let m = *self.meta(r);
        let hot = self.hot.ptr(m.hot as u32);
        let ring = self.seqs[&seq].layers[li].ring.ptr().offset(((b * BT) & (RING - 1)) * 256);
        // raw indexer keys -> pinned staging ring (written to the NVMe raw-key file in batches)
        if self.raw_free.is_empty() {
            sync_at(s, 1038)?;
            self.wb_synced = self.wb_epoch;
            self.flush_raw()?;
        }
        let rs = self.raw_free.pop().unwrap();
        memcpy_d2h(unsafe { self.raw_stage.as_ptr().add(rs as usize * RAW_BYTES) }, ring, RAW_BYTES, s)?;
        match self.alloc_warm(r, s)? {
            Some(w) => {
                self.flush_tables(s)?;
                let h = self.warm.host(w);
                memcpy_d2h(h, DevPtr(hot), self.hot_bytes, s)?;
                // fresh ticket: a sync point earlier in this forward must not cover this copy
                self.wb_epoch += 1;
                self.warm.epoch[w as usize] = self.wb_epoch;
                self.with_meta(r, |m| {
                    m.warm = w as i32;
                    m.complete = true;
                });
            }
            None => {
                self.flush_tables(s)?;
                let h = self.ws.staging.as_ptr();
                memcpy_d2h(h, DevPtr(hot), self.hot_bytes, s)?;
                sync_at(s, 1061)?;
                let loc = self.cold.write_block(self.ws.staging.as_slice())?;
                self.wb_epoch += 1;
                self.wb_synced = self.wb_epoch;
                self.with_meta(r, |m| {
                    m.cold = Some(loc);
                    m.complete = true;
                });
                self.stats.spills += 1;
            }
        }
        self.raw_owner[rs as usize] = Some((r, self.wb_epoch));
        self.with_meta(r, |m| m.rstage = rs as i32);
        self.stats.writebacks += 1;
        Ok(())
    }

    // ?????????????????????????????????????????????????? forward ??????????????????????????????????????????????????

    fn forward_chunk(&mut self, seq: SeqId, li: usize, x: DevPtr, t: usize, pos0: usize, out: DevPtr, s: &Stream) -> Result<()> {
        let st = self.chunk_pre(seq, li, x, t, pos0, s)?;
        self.chunk_post(seq, li, t, pos0, out, s, st, None)
    }

    /// Read the selection rows of the current chunk back to the host (one stream sync).
    fn read_selection(&mut self, t: usize, s: &Stream) -> Result<Vec<i32>> {
        self.stats.sync_selects += 1;
        let hs = self.ws.sel_host.as_ptr();
        memcpy_d2h(hs, self.ws.sel.ptr(), t * SELW * 4, s)?;
        memcpy_d2h(unsafe { hs.add(t * SELW * 4) }, self.ws.sel_cnt.ptr(), t * 4, s)?;
        sync_at(s, 1275)?;
        self.wb_synced = self.wb_epoch;
        Ok(unsafe { std::slice::from_raw_parts(hs as *const i32, t * (SELW + 1)) }.to_vec())
    }

    /// projections, cache writes, indexer keys and the top-k selection of one chunk (into ws.sel / ws.sel_cnt)
    fn chunk_pre(&mut self, seq: SeqId, li: usize, x: DevPtr, t: usize, pos0: usize, s: &Stream) -> Result<ChunkState> {
        let st = self.pre_host(seq, li, t, pos0, s)?;
        self.pre_kernels(seq, li, x, t, pos0, s)?;
        Ok(st)
    }

    /// host part of chunk_pre: pending promotions, warm-start reset, statistics read, tail blocks, table upload
    fn pre_host(&mut self, seq: SeqId, li: usize, t: usize, pos0: usize, s: &Stream) -> Result<ChunkState> {
        self.apply_pending(seq, li, s, false)?;
        if self.idx_host_on() {
            self.place_keys(seq, li, t <= MAX_TQ, s)?;
        }
        {
            let sl = &mut self.seqs.get_mut(&seq).unwrap().layers[li];
            if sl.sref_reset {
                ck(unsafe { ffi::moe_kv_sref_reset(sl.sref.ptr().offset(SELW * 4).as_mut_ptr() as *mut i32, s.raw()) }, "moe_kv_sref_reset")?;
                if let Some(r) = &sl.sh_sref {
                    ck(unsafe { ffi::moe_kv_sref_reset(r.ptr().offset(SELW * 4).as_mut_ptr() as *mut i32, s.raw()) }, "moe_kv_sref_reset")?;
                }
                sl.sref_reset = false;
            }
        }
        // previous step's selection (async copy) for promotion statistics
        let prev_groups = {
            let sl = &mut self.seqs.get_mut(&seq).unwrap().layers[li];
            let g = if sl.stat_valid && sl.stat_ev.is_done() {
                let a = unsafe { std::slice::from_raw_parts(sl.stat_buf.as_ptr() as *const i32, SELW + 1) };
                let c = (a[SELW].max(0) as usize).min(SELW);
                Some(a[..c].to_vec())
            } else {
                None
            };
            sl.stat_valid = false;
            g
        };
        // blocks for the new tokens (must be VRAM resident while written)
        let b0 = pos0 / BT;
        let b1 = (pos0 + t - 1) / BT;
        self.ensure_capacity(seq, li, b1 + 1, (pos0 + t) / 4 + 1, s)?;
        for b in b0..=b1 {
            let nblocks = self.seqs[&seq].layers[li].blocks.len();
            let r = BlockRef { seq, layer: li as u16, block: b as u32 };
            if b == nblocks {
                self.seqs.get_mut(&seq).unwrap().layers[li].blocks.push(BlockMeta::new());
                let slot = self.alloc_hot(r)?;
                self.with_meta(r, |m| m.hot = slot as i32);
                let p = self.hot.ptr(slot);
                self.set_table(seq, li, b, p);
            } else if self.meta(r).hot < 0 {
                bail!("internal: tail block {b} not VRAM resident");
            }
        }
        self.flush_tables(s)?;
        Ok(ChunkState { b0, b1, prev_groups })
    }

    /// kernel part of chunk_pre (graph-capturable when self.genc is set)
    fn pre_kernels(&mut self, seq: SeqId, li: usize, x: DevPtr, t: usize, pos0: usize, s: &Stream) -> Result<()> {
        let genc = self.genc;
        let pe = genc.unwrap_or(pos0 as i32);
        let w = &self.weights[li];
        let sl = &self.seqs[&seq].layers[li];
        let (k8, ks, k16) = Self::idx_ptrs(sl);
        let fp8 = self.idx_fmt();
        let ws = &self.ws;
        w.qkvi.run(x, t, ws.proj.ptr(), PROJ_W, s)?;
        ck(
            unsafe {
                    ffi::moe_kv_post(
                    ws.proj.ptr().as_ptr(),
                    t as i32,
                    pe,
                    self.inv_freq.ptr().as_ptr(),
                    self.rope.attention_scaling,
                    w.q_norm().as_ptr(),
                    w.k_norm().as_ptr(),
                    w.iq_norm().as_ptr(),
                    self.eps,
                    ws.q.ptr().as_mut_ptr(),
                    ws.gate.ptr().as_mut_ptr(),
                    ws.qidx.ptr().as_mut_ptr(),
                    sl.table.ptr().as_ptr(),
                    sl.ring.ptr().as_mut_ptr(),
                    (RING - 1) as i32,
                    if self.chunk_rpos { ws.rpos.ptr().as_ptr() } else { std::ptr::null() },
                    self.kb,
                    self.vb,
                    if self.need_qrot() { ws.qrot.ptr().as_mut_ptr() as *mut f32 } else { std::ptr::null_mut() },
                    s.raw(),
                )
            },
            "moe_kv_post",
        )?;
        let g_old = pos0 / 4;
        let g_new = (pos0 + t) / 4;
        ck(
            unsafe {
                ffi::moe_kv_compress(
                    sl.ring.ptr().as_ptr(),
                    (RING - 1) as i32,
                    if genc.is_some() { pe } else { g_old as i32 },
                    if genc.is_some() { t as i32 } else { (g_new - g_old) as i32 },
                    self.inv_freq.ptr().as_ptr(),
                    self.rope.attention_scaling,
                    w.ik_norm().as_ptr(),
                    self.eps,
                    k8.as_mut_ptr(),
                    ks.as_mut_ptr(),
                    k16.as_mut_ptr(),
                    fp8,
                    if self.chunk_gpos { ws.gpos.ptr().as_ptr() } else { std::ptr::null() },
                    s.raw(),
                )
            },
            "moe_kv_compress",
        )?;
        // idx_rerank (bf16 keys, decode rows): scan an FP8 copy, rescore the candidates with the bf16 keys
        let rerank = self.opts.idx_rerank && fp8 == 0 && t <= MAX_TQ;
        let (sk8, sks, sfmt) = if rerank {
            let (a, b) = self.ensure_fp8_copy(seq, li, g_old, g_new, s)?;
            (a, b, if self.opts.idx_copy_tq4 { 5 } else { 3 })
        } else {
            (k8, ks, fp8)
        };
        let ws = &self.ws;
        let sl = &self.seqs[&seq].layers[li];
        let sws = SelectWs {
            mode: ws.mode.ptr().as_mut_ptr(),
            thr: ws.thr.ptr().as_mut_ptr(),
            cand_cnt: ws.cand_cnt.ptr().as_mut_ptr(),
            cand_idx: ws.cand_idx.ptr().as_mut_ptr(),
            cand_sc: ws.cand_sc.ptr().as_mut_ptr(),
            rowstate: ws.rowstate.ptr().as_mut_ptr(),
            ghist: ws.ghist.ptr().as_mut_ptr(),
            scratch: ws.scratch.ptr().as_mut_ptr(),
            gstride: ws.gstride as i32,
        };
        // whole-chunk selection first; it leaves mode 2 on rows the sequential path must redo
        let mut redo: Option<Vec<bool>> = None;
        if self.opts.chunk_select && t > MAX_TQ {
            ck(
                unsafe {
                    ffi::moe_kv_select_chunk(
                        if fp8 == 4 { ws.qrot.ptr().as_ptr() } else { ws.qidx.ptr().as_ptr() },
                        t as i32,
                        pos0 as i32,
                        k8.as_ptr(),
                        ks.as_ptr(),
                        k16.as_ptr(),
                        fp8,
                        ws.pmode.ptr().as_mut_ptr(),
                        ws.pthr.ptr().as_mut_ptr(),
                        ws.pcnt.ptr().as_mut_ptr(),
                        ws.pidx.ptr().as_mut_ptr(),
                        ws.psc.ptr().as_mut_ptr(),
                        ws.pdense.ptr().as_mut_ptr(),
                        ws.sel.ptr().as_mut_ptr(),
                        ws.sel_cnt.ptr().as_mut_ptr(),
                        s.raw(),
                    )
                },
                "moe_kv_select_chunk",
            )?;
            memcpy_d2h(ws.pmode_host.as_ptr(), ws.pmode.ptr(), t * 4, s)?;
            sync_at(s, 1215)?;
            let m = unsafe { std::slice::from_raw_parts(ws.pmode_host.as_ptr() as *const i32, t) };
            let v: Vec<bool> = m.iter().map(|&x| x == 2).collect();
            let nredo = v.iter().filter(|&&b| b).count();
            self.stats.chunk_rows += t as u64;
            self.stats.chunk_redo_rows += nredo as u64;
            redo = Some(v);
        }
        let mut r0 = 0;
        while r0 < t {
            if let Some(v) = &redo {
                if !v[r0] {
                    r0 += 1;
                    continue;
                }
            }
            let mut tq = (t - r0).min(MAX_TQ);
            if let Some(v) = &redo {
                tq = (0..tq).take_while(|&i| v[r0 + i]).count();
            }
            let (sref, sref_cnt) = if r0 == 0 {
                (sl.sref.ptr(), sl.sref.ptr().offset(SELW * 4))
            } else {
                (ws.sel.ptr().offset((r0 - 1) * SELW * 4), ws.sel_cnt.ptr().offset((r0 - 1) * 4))
            };
            ck(
                unsafe {
                        ffi::moe_kv_select(
                        ws.qidx.ptr().offset(r0 * 512 * 4).as_ptr(),
                        ws.qrot.ptr().offset(r0 * 512 * 4).as_ptr(),
                        tq as i32,
                        if genc.is_some() { pe } else { (pos0 + r0) as i32 },
                        sk8.as_ptr(),
                        sks.as_ptr(),
                        k16.as_ptr(),
                        sfmt,
                        sref.as_ptr(),
                        sref_cnt.as_ptr(),
                        &sws,
                        ws.sel.ptr().offset(r0 * SELW * 4).as_mut_ptr(),
                        ws.sel_cnt.ptr().offset(r0 * 4).as_mut_ptr(),
                        1,
                        s.raw(),
                    )
                },
                "moe_kv_select",
            )?;
            r0 += tq;
        }
        if self.opts.idx_shadow > 0 && redo.is_none() && fp8 == 0 && t <= MAX_TQ {
            self.shadow_select(seq, li, t, pos0, g_old, g_new, s)?;
        }
        Ok(())
    }

    /// attention over the selection in ws.sel (staging NVMe-only blocks first), o_proj, write-back, promotions.
    /// `host_sel`: the selection rows already read back to the host (t * SELW entries, then t counts).
    #[allow(clippy::too_many_arguments)]
    fn chunk_post(&mut self, seq: SeqId, li: usize, t: usize, pos0: usize, out: DevPtr, s: &Stream, st: ChunkState, host_sel: Option<Vec<i32>>) -> Result<()> {
        let sl = &self.seqs[&seq].layers[li];

        // cold blocks among the selection must be staged before attention
        let mut promo_groups: Option<Vec<i32>> = None;
        let host_sel = match host_sel {
            Some(h) => Some(h),
            None if sl.n_cold > 0 => Some(self.read_selection(t, s)?),
            None => None,
        };
        if let Some(all) = host_sel {
            let (sel, cnt) = all.split_at(t * SELW);
            // rows are processed in sub-ranges whose touched blocks fit into the RAM+VRAM pools
            let limit = ((self.warm.clock.len() + self.hot.clock.len()) * 3 / 4).max(SELW + 8);
            let mut r0 = 0;
            while r0 < t {
                let mut touched: Vec<usize> = Vec::new();
                let mut seen = HashSet::new();
                let mut r1 = r0;
                while r1 < t {
                    let p = pos0 + r1;
                    let cg = (p + 1) / 4;
                    let mut row: Vec<usize> = sel[r1 * SELW..r1 * SELW + cnt[r1] as usize].iter().map(|&g| g as usize * 4 / BT).collect();
                    if cg * 4 <= p {
                        row.push(cg * 4 / BT);
                    }
                    let new: Vec<usize> = row.into_iter().filter(|b| !seen.contains(b)).collect::<HashSet<_>>().into_iter().collect();
                    if r1 > r0 && seen.len() + new.len() > limit {
                        break;
                    }
                    for b in new {
                        seen.insert(b);
                        touched.push(b);
                    }
                    r1 += 1;
                }
                let need: Vec<usize> = touched.iter().copied().filter(|&b| self.seqs[&seq].layers[li].blocks[b].cold_only()).collect();
                let mut locked = Vec::new();
                self.lock_blocks(seq, li, &touched, &mut locked);
                let res = if need.is_empty() { Ok(()) } else { self.load_cold(seq, li, &need, &mut locked, s) };
                let res = res.and_then(|_| self.flush_tables(s)).and_then(|_| self.launch_attention(seq, li, r0, r1, t, pos0, s));
                self.unlock(locked);
                res?;
                r0 = r1;
            }
            let last = t - 1;
            promo_groups = Some(sel[last * SELW..last * SELW + cnt[last] as usize].to_vec());
        } else {
            self.launch_attention(seq, li, 0, t, t, pos0, s)?;
        }
        self.post_kernels(seq, li, t, out, promo_groups.is_none(), s)?;
        self.post_host(seq, li, t, pos0, s, st, promo_groups)
    }

    /// o_proj and the warm-start save (graph-capturable)
    fn post_kernels(&mut self, seq: SeqId, li: usize, t: usize, out: DevPtr, stat_copy: bool, s: &Stream) -> Result<()> {
        let sl = &self.seqs[&seq].layers[li];
        let ws = &self.ws;
        self.weights[li].o.run(ws.attn.ptr(), t, out, self.cfg.hidden_size, s)?;
        // remember the last row's selection as next step's warm start; without a sync read-back also a
        // zero-copy copy into pinned memory for the promotion statistics (consumed at the next step)
        let stat = if stat_copy { sl.stat_dev as *mut i32 } else { std::ptr::null_mut() };
        ck(
            unsafe {
                ffi::moe_kv_sel_save(
                    ws.sel.ptr().offset((t - 1) * SELW * 4).as_ptr() as *const i32,
                    ws.sel_cnt.ptr().offset((t - 1) * 4).as_ptr() as *const i32,
                    sl.sref.ptr().as_mut_ptr() as *mut i32,
                    stat,
                    SELW as i32,
                    s.raw(),
                )
            },
            "moe_kv_sel_save",
        )?;
        Ok(())
    }

    /// host part after the kernels: statistics event, length, write-backs, promotions
    #[allow(clippy::too_many_arguments)]
    fn post_host(&mut self, seq: SeqId, li: usize, t: usize, pos0: usize, s: &Stream, st: ChunkState, promo_groups: Option<Vec<i32>>) -> Result<()> {
        let ChunkState { b0, b1, prev_groups } = st;
        let sl = &self.seqs[&seq].layers[li];
        if promo_groups.is_none() {
            sl.stat_ev.record(s)?;
        }
        let stat_issued = promo_groups.is_none();
        let new_len = pos0 + t;
        {
            let sl = &mut self.seqs.get_mut(&seq).unwrap().layers[li];
            sl.len = new_len;
            sl.stat_valid = stat_issued;
        }
        // completed blocks -> RAM (or NVMe)
        for b in b0..=b1 {
            if (b + 1) * BT <= new_len {
                self.writeback(seq, li, b, s)?;
            }
        }
        // promotions: current selection (sync path) or the previous step's async copy
        if let Some(g) = promo_groups.or(prev_groups) {
            self.plan_promotions(seq, li, &g, s)?;
        }
        self.stats.forwards += 1;
        self.stats.tokens += t as u64;
        Ok(())
    }

    /// FP8 copy of the bf16 indexer keys of (seq, layer) (idx_shadow / idx_rerank): (re)converts every group not
    /// converted yet or recomputed by this chunk's compress. Returns (keys8, scales).
    fn ensure_fp8_copy(&mut self, seq: SeqId, li: usize, g_old: usize, g_new: usize, s: &Stream) -> Result<(DevPtr, DevPtr)> {
        let gcap = self.seqs[&seq].layers[li].gcap;
        let tq4 = self.opts.idx_copy_tq4;
        let row = if tq4 { 64 } else { 128 };
        let sl = &mut self.seqs.get_mut(&seq).unwrap().layers[li];
        if sl.sh_cap < gcap {
            let k = DeviceBuffer::new(gcap * row)?;
            let sc = DeviceBuffer::new(gcap * 4)?;
            if let (Some(o8), Some(os)) = (&sl.sh8, &sl.shs) {
                memcpy_d2d(k.ptr(), o8.ptr(), sl.sh_cap * row, s)?;
                memcpy_d2d(sc.ptr(), os.ptr(), sl.sh_cap * 4, s)?;
                sync_at(s, 1378)?;
            }
            sl.sh8 = Some(k);
            sl.shs = Some(sc);
            sl.sh_cap = gcap;
        }
        if sl.sh_sref.is_none() {
            let r = DeviceBuffer::new((SELW + 1) * 4)?;
            r.zero(s)?;
            sl.sh_sref = Some(r);
        }
        let a = sl.sh_n.min(g_old);
        let k16 = sl.idx16.as_ref().unwrap().ptr();
        let (p8, ps) = (sl.sh8.as_ref().unwrap().ptr(), sl.shs.as_ref().unwrap().ptr());
        if let Some(pe) = self.genc {
            // graph path (pre-checked: sh_n >= g_old, FP8 copy): groups g_old..g_new from the device position
            let tt = self.gpend.as_ref().map_or(0, |g| g.2) as i32;
            ck(unsafe { ffi::moe_kv_idx16_to_fp8(k16.as_ptr(), pe, tt, p8.as_mut_ptr(), ps.as_mut_ptr(), s.raw()) }, "moe_kv_idx16_to_fp8")?;
            return Ok((p8, ps));
        }
        if g_new > a {
            if tq4 {
                ck(unsafe { ffi::moe_kv_idx16_to_tq4(k16.as_ptr(), a as i32, (g_new - a) as i32, p8.as_mut_ptr(), ps.as_mut_ptr(), s.raw()) }, "moe_kv_idx16_to_tq4")?;
            } else {
                ck(unsafe { ffi::moe_kv_idx16_to_fp8(k16.as_ptr(), a as i32, (g_new - a) as i32, p8.as_mut_ptr(), ps.as_mut_ptr(), s.raw()) }, "moe_kv_idx16_to_fp8")?;
            }
        }
        sl.sh_n = g_new;
        Ok((p8, ps))
    }

    /// `idx_shadow`: select the decode rows again over an FP8 copy of the bf16 indexer keys, record the overlap
    /// with the bf16 selection in `ws.sel` and (mode 2) replace `ws.sel` by the FP8 selection.
    #[allow(clippy::too_many_arguments)]
    fn shadow_select(&mut self, seq: SeqId, li: usize, t: usize, pos0: usize, g_old: usize, g_new: usize, s: &Stream) -> Result<()> {
        if self.shadow_ws.is_none() {
            self.shadow_ws = Some((DeviceBuffer::new(MAX_TQ * SELW * 4)?, DeviceBuffer::new(MAX_TQ * 4)?, PinnedBuffer::new(2 * MAX_TQ * (SELW + 1) * 4)?));
        }
        let rr = self.opts.idx_rerank;
        if !rr {
            self.ensure_fp8_copy(seq, li, g_old, g_new, s)?; // (rerank already converted this step)
        }
        let ws = &self.ws;
        let (ssel, scnt, host) = self.shadow_ws.as_ref().unwrap();
        let sl = &self.seqs[&seq].layers[li];
        let sref = sl.sh_sref.as_ref().unwrap().ptr();
        let sws = SelectWs {
            mode: ws.mode.ptr().as_mut_ptr(),
            thr: ws.thr.ptr().as_mut_ptr(),
            cand_cnt: ws.cand_cnt.ptr().as_mut_ptr(),
            cand_idx: ws.cand_idx.ptr().as_mut_ptr(),
            cand_sc: ws.cand_sc.ptr().as_mut_ptr(),
            rowstate: ws.rowstate.ptr().as_mut_ptr(),
            ghist: ws.ghist.ptr().as_mut_ptr(),
            scratch: ws.scratch.ptr().as_mut_ptr(),
            gstride: ws.gstride as i32,
        };
        ck(
            unsafe {
                ffi::moe_kv_select(
                    ws.qidx.ptr().as_ptr(),
                    ws.qrot.ptr().as_ptr(),
                    t as i32,
                    pos0 as i32,
                    sl.sh8.as_ref().unwrap().ptr().as_ptr(),
                    sl.shs.as_ref().unwrap().ptr().as_ptr(),
                    // with idx_rerank the main selection is the reranked one: compare it with pure bf16
                    if rr { sl.idx16.as_ref().unwrap().ptr().as_ptr() } else { std::ptr::null() },
                    if rr {
                        0
                    } else if self.opts.idx_copy_tq4 {
                        4
                    } else {
                        1
                    },
                    sref.as_ptr(),
                    sref.offset(SELW * 4).as_ptr(),
                    &sws,
                    ssel.ptr().as_mut_ptr(),
                    scnt.ptr().as_mut_ptr(),
                    1,
                    s.raw(),
                )
            },
            "moe_kv_select (shadow)",
        )?;
        ck(
            unsafe { ffi::moe_kv_sel_save(ssel.ptr().offset((t - 1) * SELW * 4).as_ptr() as *const i32, scnt.ptr().offset((t - 1) * 4).as_ptr() as *const i32, sref.as_mut_ptr() as *mut i32, std::ptr::null_mut(), SELW as i32, s.raw()) },
            "moe_kv_sel_save (shadow)",
        )?;
        let hp = host.as_ptr();
        let n = t * SELW * 4;
        memcpy_d2h(hp, ws.sel.ptr(), n, s)?;
        memcpy_d2h(unsafe { hp.add(n) }, ws.sel_cnt.ptr(), t * 4, s)?;
        memcpy_d2h(unsafe { hp.add(n + t * 4) }, ssel.ptr(), n, s)?;
        memcpy_d2h(unsafe { hp.add(2 * n + t * 4) }, scnt.ptr(), t * 4, s)?;
        sync_at(s, 1441)?;
        let all = unsafe { std::slice::from_raw_parts(hp as *const i32, 2 * t * (SELW + 1)) };
        let (a_sel, rest) = all.split_at(t * SELW);
        let (a_cnt, rest) = rest.split_at(t);
        let (b_sel, b_cnt) = rest.split_at(t * SELW);
        for r in 0..t {
            let vis = (pos0 + r + 1) / 4;
            if vis <= SELW {
                continue; // dense row: both take every group
            }
            let a: HashSet<i32> = a_sel[r * SELW..r * SELW + a_cnt[r] as usize].iter().copied().collect();
            let inter = b_sel[r * SELW..r * SELW + b_cnt[r] as usize].iter().filter(|g| a.contains(g)).count();
            let ov = inter as f64 / a.len().max(1) as f64;
            if self.stats.shadow_rows == 0 || ov < self.stats.shadow_overlap_min {
                self.stats.shadow_overlap_min = ov;
            }
            self.stats.shadow_rows += 1;
            self.stats.shadow_overlap_sum += ov;
        }
        if self.opts.idx_shadow >= 2 {
            memcpy_d2d(ws.sel.ptr(), ssel.ptr(), n, s)?;
            memcpy_d2d(ws.sel_cnt.ptr(), scnt.ptr(), t * 4, s)?;
        }
        Ok(())
    }

    /// Sparse attention for rows r0..r1 of a chunk of t rows starting at pos0.
    #[allow(clippy::too_many_arguments)]
    fn launch_attention(&self, seq: SeqId, li: usize, r0: usize, r1: usize, t: usize, pos0: usize, s: &Stream) -> Result<()> {
        let sl = &self.seqs[&seq].layers[li];
        let ws = &self.ws;
        let n = r1 - r0;
        let nsplit = decode_splits(t, n) as i32;
        let pe = match self.genc {
            Some(e) => e,
            None => (pos0 + r0) as i32,
        };
        let qoff = r0 * 4096 * 2;
        let mut table = sl.table.ptr();
        let mut glocal: *const u64 = std::ptr::null();
        let fp8kv = self.opts.kv_format == KvFormat::Fp8;
        let (kb, vb) = (self.kb, self.vb);
        if n > MAX_TQ && self.opts.mma_attention && ws.gstage_cap > 0 {
            if let (Some(stage), Some(hot)) = (&ws.stage, &self.hot.buf) {
                let ngroups = (pos0 + r1) / 4 + 1;
                if !fp8kv {
                    ck(
                        unsafe {
                            ffi::moe_kv_gstage_fmt(
                                ws.sel.ptr().offset(r0 * SELW * 4).as_ptr(),
                                ws.sel_cnt.ptr().offset(r0 * 4).as_ptr(),
                                n as i32,
                                sl.table.ptr().as_ptr(),
                                ngroups as i32,
                                hot.ptr().0,
                                hot.ptr().0 + hot.len() as u64,
                                stage.ptr().as_mut_ptr(),
                                ws.gstage_cap as i32,
                                ws.gstage_local.ptr().as_mut_ptr(),
                                ws.gstage_mark.ptr().as_mut_ptr(),
                                ws.stage_cnt.ptr().as_mut_ptr(),
                                ws.gstage_src.ptr().as_mut_ptr(),
                                96,
                                kb,
                                vb,
                                s.raw(),
                            )
                        },
                        "moe_kv_gstage_fmt",
                    )?;
                } else {
                ck(
                    unsafe {
                        ffi::moe_kv_gstage(
                            ws.sel.ptr().offset(r0 * SELW * 4).as_ptr(),
                            ws.sel_cnt.ptr().offset(r0 * 4).as_ptr(),
                            n as i32,
                            sl.table.ptr().as_ptr(),
                            ngroups as i32,
                            hot.ptr().0,
                            hot.ptr().0 + hot.len() as u64,
                            stage.ptr().as_mut_ptr(),
                            ws.gstage_cap as i32,
                            ws.gstage_local.ptr().as_mut_ptr(),
                            ws.gstage_mark.ptr().as_mut_ptr(),
                            ws.stage_cnt.ptr().as_mut_ptr(),
                            ws.gstage_src.ptr().as_mut_ptr(),
                            96,
                            s.raw(),
                        )
                    },
                    "moe_kv_gstage",
                )?;
                }
                glocal = ws.gstage_local.ptr().as_ptr();
            }
        } else if n > MAX_TQ {
            if let (Some(stage), Some(hot)) = (&ws.stage, &self.hot.buf) {
                let nb = sl.blocks.len();
                ck(
                    unsafe {
                        ffi::moe_kv_stage_fmt(
                            ws.sel.ptr().offset(r0 * SELW * 4).as_ptr(),
                            ws.sel_cnt.ptr().offset(r0 * 4).as_ptr(),
                            n as i32,
                            sl.table.ptr().as_ptr(),
                            nb as i32,
                            hot.ptr().0,
                            hot.ptr().0 + hot.len() as u64,
                            stage.ptr().as_mut_ptr(),
                            ws.stage_cap as i32,
                            ws.stage_local.ptr().as_mut_ptr(),
                            ws.stage_mark.ptr().as_mut_ptr(),
                            ws.stage_cnt.ptr().as_mut_ptr(),
                            ws.stage_src.ptr().as_mut_ptr(),
                            ws.stage_cap.min(96) as i32,
                            self.hot_bytes as i32,
                            s.raw(),
                        )
                    },
                    "moe_kv_stage_fmt",
                )?;
                table = ws.stage_local.ptr();
            }
        }
        if !fp8kv {
            let scale = 1.0 / (self.cfg.head_dim as f32).sqrt();
            if nsplit == 1 && self.opts.mma_attention {
                return ck(
                    unsafe {
                        ffi::moe_kv_attention_mma_fmt(
                            ws.q.ptr().offset(qoff).as_ptr(),
                            ws.sel.ptr().offset(r0 * SELW * 4).as_ptr(),
                            ws.sel_cnt.ptr().offset(r0 * 4).as_ptr(),
                            n as i32,
                            (pos0 + r0) as i32,
                            table.as_ptr(),
                            scale,
                            ws.gate.ptr().offset(qoff).as_ptr(),
                            ws.attn.ptr().offset(qoff).as_mut_ptr(),
                            glocal,
                            kb,
                            vb,
                            s.raw(),
                        )
                    },
                    "moe_kv_attention_mma_fmt",
                );
            }
            return ck(
                unsafe {
                    ffi::moe_kv_attention_fmt(
                        ws.q.ptr().offset(qoff).as_ptr(),
                        ws.sel.ptr().offset(r0 * SELW * 4).as_ptr(),
                        ws.sel_cnt.ptr().offset(r0 * 4).as_ptr(),
                        n as i32,
                        (pos0 + r0) as i32,
                        table.as_ptr(),
                        scale,
                        nsplit,
                        ws.gate.ptr().offset(qoff).as_ptr(),
                        ws.attn.ptr().offset(qoff).as_mut_ptr(),
                        ws.pm.ptr().as_mut_ptr(),
                        ws.pl.ptr().as_mut_ptr(),
                        ws.pacc.ptr().as_mut_ptr(),
                        kb,
                        vb,
                        s.raw(),
                    )
                },
                "moe_kv_attention_fmt",
            );
        }
        if nsplit == 1 && self.opts.mma_attention {
            return ck(
                unsafe {
                    ffi::moe_kv_attention_mma(
                        ws.q.ptr().offset(qoff).as_ptr(),
                        ws.sel.ptr().offset(r0 * SELW * 4).as_ptr(),
                        ws.sel_cnt.ptr().offset(r0 * 4).as_ptr(),
                        n as i32,
                        (pos0 + r0) as i32,
                        table.as_ptr(),
                        1.0 / (self.cfg.head_dim as f32).sqrt(),
                        ws.gate.ptr().offset(qoff).as_ptr(),
                        ws.attn.ptr().offset(qoff).as_mut_ptr(),
                        glocal,
                        s.raw(),
                    )
                },
                "moe_kv_attention_mma",
            );
        }
        ck(
            unsafe {
                ffi::moe_kv_attention(
                    ws.q.ptr().offset(qoff).as_ptr(),
                    ws.sel.ptr().offset(r0 * SELW * 4).as_ptr(),
                    ws.sel_cnt.ptr().offset(r0 * 4).as_ptr(),
                    n as i32,
                    pe,
                    table.as_ptr(),
                    1.0 / (self.cfg.head_dim as f32).sqrt(),
                    nsplit,
                    ws.gate.ptr().offset(qoff).as_ptr(),
                    ws.attn.ptr().offset(qoff).as_mut_ptr(),
                    ws.pm.ptr().as_mut_ptr(),
                    ws.pl.ptr().as_mut_ptr(),
                    ws.pacc.ptr().as_mut_ptr(),
                    s.raw(),
                )
            },
            "moe_kv_attention",
        )
    }

    /// Benchmark helper: fill an empty (seq, layer) with `len` tokens of random FP8 KV / indexer state
    /// without running the projections. Complete blocks go to free RAM slots, then to NVMe; the tail
    /// block to VRAM. (The indexer prefill is O(n^2); this makes 1M-token decode benchmarks feasible.)
    #[doc(hidden)]
    pub fn synth_fill(&mut self, seq: SeqId, layer: usize, len: usize, seed: u64) -> Result<()> {
        let li = self.li(layer)?;
        let s = Stream::new()?;
        if self.seqs[&seq].layers[li].len != 0 {
            bail!("synth_fill needs an empty sequence layer");
        }
        let nb = len.div_ceil(BT);
        let ng = len / 4;
        self.ensure_capacity(seq, li, nb.max(1), ng + 1, &s)?;
        let mut rng = crate::mock::Rng::new(seed);
        // random E4M3 code with exponent bit 3 cleared: never NaN, |x| < 2
        let fp8_byte = |r: &mut crate::mock::Rng| -> u8 { ((r.next_u64() >> 56) as u8) & 0xBF };
        // indexer keys
        let idx_fp8 = self.opts.idx_fp8;
        let idx_q4 = self.opts.idx_q4;
        let idx_tq4 = self.opts.idx_tq4;
        let mut done = 0;
        while done < ng {
            let n = (ng - done).min(1 << 16);
            let sl = &self.seqs[&seq].layers[li];
            if idx_tq4 {
                let k: Vec<u8> = (0..n * 64).map(|_| (rng.next_u64() >> 56) as u8).collect();
                let sc: Vec<f32> = (0..n).map(|_| 1.0 / 16.0).collect();
                memcpy_h2d(sl.idx8.as_ref().unwrap().ptr().offset(done * 64), k.as_ptr(), k.len(), &s)?;
                memcpy_h2d(sl.idxs.as_ref().unwrap().ptr().offset(done * 4), sc.as_ptr() as *const u8, n * 4, &s)?;
            } else if idx_q4 {
                let mut k = vec![0u8; n * 80];
                for r in k.chunks_mut(80) {
                    for b in r[..64].iter_mut() {
                        *b = (rng.next_u64() >> 56) as u8 & 0x77; // codes in [0, 7]
                    }
                    for j in 0..4 {
                        r[64 + 2 * j..66 + 2 * j].copy_from_slice(&half::f16::from_f32(1.0 / 4.0).to_le_bytes());
                    }
                }
                memcpy_h2d(sl.idx8.as_ref().unwrap().ptr().offset(done * 80), k.as_ptr(), k.len(), &s)?;
            } else if idx_fp8 {
                let k: Vec<u8> = (0..n * 128).map(|_| fp8_byte(&mut rng)).collect();
                let sc: Vec<f32> = (0..n).map(|_| 1.0 / 64.0).collect();
                memcpy_h2d(sl.idx8.as_ref().unwrap().ptr().offset(done * 128), k.as_ptr(), k.len(), &s)?;
                memcpy_h2d(sl.idxs.as_ref().unwrap().ptr().offset(done * 4), sc.as_ptr() as *const u8, n * 4, &s)?;
            } else {
                let k: Vec<half::bf16> = (0..n * 128).map(|_| half::bf16::from_f32(rng.uni())).collect();
                memcpy_h2d(sl.idx16.as_ref().unwrap().ptr().offset(done * 256), k.as_ptr() as *const u8, n * 256, &s)?;
            }
            sync_at(&s, 1618)?;
            done += n;
        }
        let mut payload = vec![0u8; self.block_bytes];
        // K/V bytes: random FP8 codes (|x| < 2) or random TurboQuant codes (every byte is valid), constant scales
        let ks_off = self.opts.kv_format.offsets().1;
        for b in 0..nb {
            for v in payload[..ks_off].iter_mut() {
                *v = fp8_byte(&mut rng);
            }
            for i in 0..(2 * BT * 2) {
                payload[ks_off + i * 4..ks_off + i * 4 + 4].copy_from_slice(&(1.0f32 / 128.0).to_le_bytes());
            }
            for i in 0..(BT * 128) {
                let v = half::bf16::from_f32(rng.uni());
                payload[self.hot_bytes + 2 * i..self.hot_bytes + 2 * i + 2].copy_from_slice(&v.to_bits().to_le_bytes());
            }
            let r = BlockRef { seq, layer: li as u16, block: b as u32 };
            self.seqs.get_mut(&seq).unwrap().layers[li].blocks.push(BlockMeta::new());
            if (b + 1) * BT <= len {
                if let Some(w) = self.warm.clock.take_free(r) {
                    self.warm.slice_mut(w).copy_from_slice(&payload[..self.hot_bytes]);
                    self.warm.epoch[w as usize] = 0;
                    self.with_meta(r, |m| {
                        m.warm = w as i32;
                        m.complete = true;
                    });
                    let d = self.warm.dev(w);
                    self.set_table(seq, li, b, d);
                } else {
                    let loc = self.cold.write_block(&payload)?;
                    self.with_meta(r, |m| {
                        m.cold = Some(loc);
                        m.complete = true;
                    });
                    self.set_table(seq, li, b, 0);
                }
            } else {
                let slot = self.alloc_hot(r)?;
                memcpy_h2d(DevPtr(self.hot.ptr(slot)), payload.as_ptr(), self.hot_bytes, &s)?;
                sync_at(&s, 1656)?;
                self.with_meta(r, |m| m.hot = slot as i32);
                let p = self.hot.ptr(slot);
                self.set_table(seq, li, b, p);
            }
        }
        // ring: raw keys of the incomplete group
        let sl = &self.seqs[&seq].layers[li];
        let raw: Vec<half::bf16> = (0..RING * 128).map(|_| half::bf16::from_f32(rng.uni())).collect();
        memcpy_h2d(sl.ring.ptr(), raw.as_ptr() as *const u8, raw.len() * 2, &s)?;
        self.seqs.get_mut(&seq).unwrap().layers[li].len = len;
        self.flush_tables(&s)?;
        sync_at(&s, 1668)?;
        Ok(())
    }

    /// The last selection (sorted group ids) of `layer` for `seq` (test/debug helper; synchronizes).
    pub fn last_selection(&self, seq: SeqId, layer: usize) -> Result<Vec<i32>> {
        let li = self.li(layer)?;
        let sl = &self.seqs.get(&seq).ok_or_else(|| anyhow!("no seq"))?.layers[li];
        let s = Stream::new()?;
        let mut v = vec![0u8; (SELW + 1) * 4];
        sl.sref.download(&mut v, &s)?;
        sync_at(&s, 1679)?;
        let a: &[i32] = bytemuck::cast_slice(&v);
        Ok(a[..a[SELW].max(0) as usize].to_vec())
    }

    /// Debug helper: selection (sorted group ids) of row `r` of the most recent forward chunk (any seq/layer).
    #[doc(hidden)]
    pub fn last_chunk_selection(&self, r: usize) -> Result<Vec<i32>> {
        let s = Stream::new()?;
        let mut v = vec![0u8; SELW * 4];
        let mut c = [0u8; 4];
        memcpy_d2h(v.as_mut_ptr(), self.ws.sel.ptr().offset(r * SELW * 4), SELW * 4, &s)?;
        memcpy_d2h(c.as_mut_ptr(), self.ws.sel_cnt.ptr().offset(r * 4), 4, &s)?;
        sync_at(&s, 1692)?;
        let a: &[i32] = bytemuck::cast_slice(&v);
        Ok(a[..(i32::from_le_bytes(c).max(0) as usize).min(SELW)].to_vec())
    }

    /// Where the blocks of (seq, layer) currently live: (hot, warm-only, cold-only).
    pub fn tier_counts(&self, seq: SeqId, layer: usize) -> (usize, usize, usize) {
        let Ok(li) = self.li(layer) else { return (0, 0, 0) };
        let Some(sq) = self.seqs.get(&seq) else { return (0, 0, 0) };
        let (mut h, mut w, mut c) = (0, 0, 0);
        for m in &sq.layers[li].blocks {
            if m.hot >= 0 {
                h += 1
            } else if m.warm >= 0 {
                w += 1
            } else if m.cold.is_some() {
                c += 1
            }
        }
        (h, w, c)
    }

    /// Bring a sequence's KV off NVMe before decoding (round 2c): every cold-only complete block gets a *free*
    /// RAM slot (nothing is evicted) and is read with large parallel span reads (prefix files and the spill
    /// file store blocks contiguously); then the last `hot_recent` complete blocks of every layer that are not
    /// VRAM resident are copied into *free* hot slots. Once a (seq, layer) has no cold-only block, decode
    /// steps take the asynchronous path (no selection read-back / host sync, no NVMe on the critical path).
    pub fn warm_up(&mut self, seq: SeqId, hot_recent: usize, s: &Stream) -> Result<WarmUpReport> {
        let t0 = std::time::Instant::now();
        let mut rep = WarmUpReport::default();
        if !self.seqs.contains_key(&seq) {
            bail!("unknown seq {seq}");
        }
        sync_at(s, 1725)?;
        sync_at(&self.copy, 1726)?;
        let nl = self.layer_ids.len();
        for li in 0..nl {
            self.apply_pending(seq, li, s, true)?;
        }
        sync_at(s, 1731)?;
        self.wb_synced = self.wb_epoch;
        // 1. cold-only -> free warm slots
        let mut jobs: Vec<(usize, usize, u32, (u32, u64))> = Vec::new(); // (li, block, warm slot, loc)
        for li in 0..nl {
            let nb = self.seqs[&seq].layers[li].blocks.len();
            for b in 0..nb {
                let m = self.seqs[&seq].layers[li].blocks[b];
                if !(m.complete && m.cold_only()) {
                    continue;
                }
                let r = BlockRef { seq, layer: li as u16, block: b as u32 };
                match self.warm.clock.take_free(r) {
                    Some(w) => jobs.push((li, b, w, m.cold.unwrap())),
                    None => rep.left_cold += 1,
                }
            }
        }
        jobs.sort_by_key(|j| j.3);
        // runs of records with a constant stride in one file, read as one span (<= 16 MB)
        let mut runs: Vec<std::ops::Range<usize>> = Vec::new();
        let mut i = 0;
        while i < jobs.len() {
            let mut j = i + 1;
            let mut stride = 0u64;
            while j < jobs.len() && j - i < 192 {
                let (a, b) = (jobs[j - 1].3, jobs[j].3);
                let d = b.1.wrapping_sub(a.1);
                if a.0 != b.0 || d < self.hot_bytes as u64 || d > self.block_bytes as u64 || (stride != 0 && d != stride) {
                    break;
                }
                stride = d;
                j += 1;
            }
            runs.push(i..j);
            i = j;
        }
        let nthreads = 8usize.min(runs.len()).max(1);
        let next = std::sync::atomic::AtomicUsize::new(0);
        let hb = self.hot_bytes;
        let cold = &self.cold;
        let warm = &self.warm;
        let jobs_r = &jobs;
        let runs_r = &runs;
        let res: Vec<Result<u64>> = std::thread::scope(|sc| {
            let hs: Vec<_> = (0..nthreads)
                .map(|_| {
                    sc.spawn(|| -> Result<u64> {
                        let mut buf: Vec<u8> = Vec::new();
                        let mut bytes = 0u64;
                        loop {
                            let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            let Some(run) = runs_r.get(k) else { break };
                            let js = &jobs_r[run.clone()];
                            let (f0, o0) = js[0].3;
                            let end = js[js.len() - 1].3 .1 + hb as u64;
                            let len = (end - o0) as usize;
                            buf.resize(len, 0);
                            read_at(cold.file(f0), &mut buf, o0)?;
                            for j in js {
                                let o = (j.3 .1 - o0) as usize;
                                warm.slice_mut(j.2).copy_from_slice(&buf[o..o + hb]);
                            }
                            bytes += len as u64;
                        }
                        Ok(bytes)
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for r in res {
            rep.bytes += r?;
        }
        for &(li, b, w, _) in &jobs {
            let r = BlockRef { seq, layer: li as u16, block: b as u32 };
            self.with_meta(r, |m| m.warm = w as i32);
            self.warm.epoch[w as usize] = 0;
            let d = self.warm.dev(w);
            self.set_table(seq, li, b, d);
        }
        rep.loaded = jobs.len();
        self.stats.cold_loads += jobs.len() as u64;
        self.stats.cold_bytes += rep.bytes;
        self.cold.bytes_read += rep.bytes;
        // 2. most recent blocks of every layer -> free VRAM slots (async copy kernel from pinned RAM)
        if hot_recent > 0 && self.hot.clock.len() > 0 {
            let mut pairs: Vec<u64> = Vec::new();
            for li in 0..nl {
                let nb = self.seqs[&seq].layers[li].blocks.len();
                let mut taken = 0;
                for b in (0..nb).rev() {
                    if taken >= hot_recent {
                        break;
                    }
                    let m = self.seqs[&seq].layers[li].blocks[b];
                    if !m.complete || m.warm < 0 {
                        continue;
                    }
                    taken += 1;
                    if m.hot >= 0 {
                        continue;
                    }
                    let r = BlockRef { seq, layer: li as u16, block: b as u32 };
                    let Some(slot) = self.hot.clock.take_free(r) else { break };
                    pairs.push(self.warm.dev(m.warm as u32));
                    pairs.push(self.hot.ptr(slot));
                    self.with_meta(r, |m| m.hot = slot as i32);
                    let p = self.hot.ptr(slot);
                    self.set_table(seq, li, b, p);
                }
            }
            if !pairs.is_empty() {
                let n = pairs.len() / 2;
                let jb = DeviceBuffer::new(pairs.len() * 8)?;
                memcpy_h2d(jb.ptr(), pairs.as_ptr() as *const u8, pairs.len() * 8, s)?;
                ck(unsafe { ffi::moe_kv_copy_blocks(jb.ptr().as_ptr() as *const u64, n as i32, self.hot_bytes as i32, s.raw()) }, "moe_kv_copy_blocks")?;
                sync_at(s, 1847)?;
                rep.promoted = n;
            }
        }
        self.flush_tables(s)?;
        sync_at(s, 1852)?;
        rep.seconds = t0.elapsed().as_secs_f64();
        Ok(rep)
    }

    /// Round 4: number of blocks of `seq` over all layers (complete or not).
    pub fn seq_blocks(&self, seq: SeqId) -> usize {
        self.seqs.get(&seq).map_or(0, |s| s.layers.iter().map(|l| l.blocks.len()).sum())
    }

    /// Number of complete blocks of `seq` (all layers) that live only on NVMe.
    pub fn cold_blocks(&self, seq: SeqId) -> usize {
        self.seqs.get(&seq).map_or(0, |s| s.layers.iter().map(|l| l.n_cold).sum())
    }

    /// Demote every complete block of `seq` out of VRAM (and optionally out of RAM to NVMe).
    /// Test helper to force reads from a specific tier.
    pub fn demote_all(&mut self, seq: SeqId, to_cold: bool, s: &Stream) -> Result<()> {
        sync_at(s, 1865)?;
        sync_at(&self.copy, 1866)?;
        self.wb_synced = self.wb_epoch;
        let nl = self.layer_ids.len();
        for li in 0..nl {
            self.apply_pending(seq, li, s, true)?;
        }
        sync_at(s, 1872)?;
        for li in 0..nl {
            let nb = self.seqs[&seq].layers[li].blocks.len();
            for b in 0..nb {
                let r = BlockRef { seq, layer: li as u16, block: b as u32 };
                let m = *self.meta(r);
                if !m.complete {
                    continue;
                }
                if m.hot >= 0 {
                    self.hot.clock.release(m.hot as u32);
                    let dev = if m.warm >= 0 { self.warm.dev(m.warm as u32) } else { 0 };
                    self.with_meta(r, |m| m.hot = -1);
                    self.set_table(seq, li, b, dev);
                }
                if to_cold && m.warm >= 0 && m.borrowed {
                    // a shared prefix slot: drop the reference only (the template keeps the data)
                    self.with_meta(r, |m| {
                        m.warm = -1;
                        m.borrowed = false;
                    });
                    self.set_table(seq, li, b, 0);
                } else if to_cold && m.warm >= 0 {
                    if m.cold.is_none() {
                        let loc = self.cold.write_block(self.warm.slice(m.warm as u32))?;
                        self.with_meta(r, |m| m.cold = Some(loc));
                    }
                    self.warm.clock.release(m.warm as u32);
                    self.with_meta(r, |m| m.warm = -1);
                    self.set_table(seq, li, b, 0);
                }
            }
        }
        self.flush_tables(s)?;
        sync_at(s, 1899)?;
        Ok(())
    }

    /// Debug/test helper: synchronize, then check that every copy (VRAM / pinned RAM / NVMe) of every
    /// complete block of `seq` holds identical bytes and that the device block table points at a live copy.
    /// Returns a list of human-readable inconsistencies (empty = consistent).
    #[doc(hidden)]
    pub fn verify_copies(&mut self, seq: SeqId) -> Result<Vec<String>> {
        let s = Stream::new()?;
        sync_at(&self.copy, 1909)?;
        moe_api::cuda::device_synchronize().map_err(|e| anyhow!(e))?;
        let mut bad = Vec::new();
        let mut hb = vec![0u8; self.hot_bytes];
        let mut cb = vec![0u8; self.block_bytes];
        for li in 0..self.layer_ids.len() {
            let sl = &self.seqs[&seq].layers[li];
            let nb = sl.blocks.len();
            let mut table = vec![0u8; nb * 8];
            memcpy_d2h(table.as_mut_ptr(), sl.table.ptr(), nb * 8, &s)?;
            sync_at(&s, 1919)?;
            let table: Vec<u64> = bytemuck::cast_slice(&table).to_vec();
            for b in 0..nb {
                let m = self.seqs[&seq].layers[li].blocks[b];
                let pend = self.seqs[&seq].layers[li].pending.iter().any(|p| p.0 as usize == b);
                let want = if m.hot >= 0 {
                    self.hot.ptr(m.hot as u32)
                } else if m.warm >= 0 {
                    self.warm.dev(m.warm as u32)
                } else {
                    0
                };
                if table[b] != want && !pend {
                    bad.push(format!("layer {li} block {b}: table {:#x} != expected {:#x} (meta {m:?})", table[b], want));
                }
                if self.seqs[&seq].layers[li].table_host[b] != table[b] {
                    bad.push(format!("layer {li} block {b}: host table mirror differs from device table"));
                }
                if !m.complete {
                    continue;
                }
                let mut copies: Vec<(&str, Vec<u8>)> = Vec::new();
                if m.hot >= 0 {
                    memcpy_d2h(hb.as_mut_ptr(), DevPtr(self.hot.ptr(m.hot as u32)), self.hot_bytes, &s)?;
                    sync_at(&s, 1943)?;
                    copies.push(("hot", hb.clone()));
                }
                if m.warm >= 0 {
                    copies.push(("warm", self.warm.slice(m.warm as u32)[..self.hot_bytes].to_vec()));
                }
                if let Some(loc) = m.cold {
                    self.cold.read(loc, &mut cb[..self.hot_bytes])?;
                    copies.push(("cold", cb[..self.hot_bytes].to_vec()));
                }
                for i in 1..copies.len() {
                    if copies[i].1 != copies[0].1 {
                        let first = copies[i].1.iter().zip(&copies[0].1).position(|(a, b)| a != b).unwrap();
                        bad.push(format!("layer {li} block {b}: {} copy differs from {} copy (first byte {first})", copies[i].0, copies[0].0));
                    }
                }
            }
        }
        Ok(bad)
    }

    fn drop_block_copies(&mut self, r: BlockRef, keep_hot: bool) {
        let m = *self.meta(r);
        if m.hot >= 0 && !keep_hot {
            self.hot.clock.release(m.hot as u32);
        }
        if m.warm >= 0 && !m.borrowed {
            self.warm.clock.release(m.warm as u32);
        }
        if let Some(loc) = m.cold {
            self.cold.free(loc);
        }
        if m.rstage >= 0 {
            self.raw_owner[m.rstage as usize] = None;
            self.raw_free.push(m.rstage as u32);
        }
        if let Some(loc) = m.raw {
            self.cold.free_raw(loc);
        }
        self.with_meta(r, |m| {
            if !keep_hot {
                m.hot = -1;
            }
            m.warm = -1;
            m.borrowed = false;
            m.cold = None;
            m.complete = false;
            m.promo = false;
            m.raw = None;
            m.rstage = -1;
        });
    }

    /// Write every staged raw-key slot to the NVMe raw-key file (synchronizes if a D2H may be in flight).
    fn flush_raw(&mut self) -> Result<()> {
        for i in 0..RAW_STAGE {
            let Some((r, ep)) = self.raw_owner[i] else { continue };
            if ep > self.wb_synced {
                moe_api::cuda::device_synchronize().map_err(|e| anyhow!(e))?;
                self.wb_synced = self.wb_epoch;
            }
            let data = unsafe { std::slice::from_raw_parts(self.raw_stage.as_ptr().add(i * RAW_BYTES), RAW_BYTES) };
            let loc = self.cold.write_raw(data)?;
            self.with_meta(r, |m| {
                m.raw = Some(loc);
                m.rstage = -1;
            });
            self.raw_owner[i] = None;
            self.raw_free.push(i as u32);
        }
        Ok(())
    }

    /// Full self.block_bytes payload of a complete block: HOT part from RAM / NVMe, raw indexer keys from the
    /// staging ring / raw-key file (zeros for `synth_fill` blocks, which have none).
    fn read_payload(&mut self, m: &BlockMeta, buf: &mut [u8]) -> Result<()> {
        if m.warm >= 0 {
            buf[..self.hot_bytes].copy_from_slice(self.warm.slice(m.warm as u32));
        } else if let Some(loc) = m.cold {
            self.cold.read(loc, &mut buf[..self.hot_bytes])?;
        } else {
            bail!("block has no RAM/NVMe copy")
        }
        if m.rstage >= 0 {
            let ep = self.raw_owner[m.rstage as usize].map_or(0, |o| o.1);
            if ep > self.wb_synced {
                moe_api::cuda::device_synchronize().map_err(|e| anyhow!(e))?;
                self.wb_synced = self.wb_epoch;
            }
            let src = unsafe { std::slice::from_raw_parts(self.raw_stage.as_ptr().add(m.rstage as usize * RAW_BYTES), RAW_BYTES) };
            buf[self.hot_bytes..self.block_bytes].copy_from_slice(src);
        } else if let Some(loc) = m.raw {
            self.cold.read(loc, &mut buf[self.hot_bytes..self.block_bytes])?;
        } else {
            buf[self.hot_bytes..self.block_bytes].fill(0);
        }
        Ok(())
    }

    // ?????????????????????????????????????????????????? prefix persistence ??????????????????????????????????????????????????

    /// Persist the complete KV state of `seq` (all layers) to `path` (NVMe). The file can be loaded
    /// with `load_prefix`; loaded blocks stay on NVMe until selected (lazy).
    pub fn persist_prefix(&mut self, seq: SeqId, path: &Path) -> Result<()> {
        let s = Stream::new()?;
        sync_at(&self.copy, 2047)?;
        moe_api::cuda::device_synchronize().map_err(|e| anyhow!(e))?;
        let len = self.seq_len(seq);
        let nl = self.layer_ids.len();
        let ng = len / 4;
        let idx_row = self.idx_row_file();
        let row8 = self.idx_row8();
        let nb = len.div_ceil(BT);
        let header_bytes = 4096usize;
        let layer_bytes = (ng * idx_row).div_ceil(4096) * 4096 + nb * self.block_bytes;
        let f = std::fs::OpenOptions::new().create(true).write(true).truncate(true).read(true).open(path).with_context(|| format!("{path:?}"))?;
        // MRoPE group-start positions (multimodal prefixes) after the layer sections
        let gpos: Option<Vec<[i32; 3]>> = self.seqs[&seq].gpos.as_ref().map(|g| g[..len.div_ceil(4).min(g.len())].to_vec());
        let gpos_off = header_bytes + nl * layer_bytes;
        let hdr = serde_json::json!({
            "magic": "MOEKV1", "len": len, "layers": self.layer_ids, "idx_fp8": self.opts.idx_fp8, "idx_q4": self.opts.idx_q4,
            "idx_tq4": self.opts.idx_tq4, "kv_format": self.opts.kv_format.name(),
            "block_bytes": self.block_bytes, "layer_bytes": layer_bytes, "header_bytes": header_bytes,
            "rope_scaling": self.rope.attention_scaling,
            "gpos_groups": gpos.as_ref().map(|g| g.len()), "gpos_off": gpos_off,
        })
        .to_string();
        let mut hb = hdr.into_bytes();
        if hb.len() > header_bytes {
            bail!("header too large");
        }
        hb.resize(header_bytes, b' ');
        write_at(&f, &hb, 0)?;
        let mut buf = vec![0u8; self.block_bytes];
        for li in 0..nl {
            let base = (header_bytes + li * layer_bytes) as u64;
            // compressed indexer keys
            let sl = &self.seqs[&seq].layers[li];
            let mut idx = vec![0u8; ng * idx_row];
            if self.idx8_mode() {
                memcpy_d2h(idx.as_mut_ptr(), sl.idx8.as_ref().unwrap().ptr(), ng * row8, &s)?;
                memcpy_d2h(unsafe { idx.as_mut_ptr().add(ng * row8) }, sl.idxs.as_ref().unwrap().ptr(), ng * 4, &s)?;
            } else {
                memcpy_d2h(idx.as_mut_ptr(), sl.idx16.as_ref().unwrap().ptr(), ng * 256, &s)?;
            }
            sync_at(&s, 2086)?;
            write_at(&f, &idx, base)?;
            let boff = base + (ng * idx_row).div_ceil(4096) as u64 * 4096;
            // batches of 64 blocks per write (5.3 MB)
            const PB: usize = 64;
            let mut b0 = 0;
            while b0 < nb {
                let n = (nb - b0).min(PB);
                buf.resize(n * self.block_bytes, 0);
                for k in 0..n {
                    let b = b0 + k;
                    let m = self.seqs[&seq].layers[li].blocks[b];
                    let dst = &mut buf[k * self.block_bytes..(k + 1) * self.block_bytes];
                    if m.complete {
                        self.read_payload(&m, dst)?;
                    } else {
                        let sl = &self.seqs[&seq].layers[li];
                        memcpy_d2h(dst.as_mut_ptr(), DevPtr(self.hot.ptr(m.hot as u32)), self.hot_bytes, &s)?;
                        let ring = sl.ring.ptr().offset(((b * BT) & (RING - 1)) * 256);
                        memcpy_d2h(unsafe { dst.as_mut_ptr().add(self.hot_bytes) }, ring, RAW_BYTES, &s)?;
                        sync_at(&s, 2106)?;
                    }
                }
                write_at(&f, &buf, boff + (b0 * self.block_bytes) as u64)?;
                b0 += n;
            }
        }
        if let Some(g) = &gpos {
            write_at(&f, bytemuck::cast_slice(g.as_slice()), gpos_off as u64)?;
        }
        f.sync_all()?;
        Ok(())
    }

    /// Create a new sequence from a persisted prefix. Complete blocks are referenced in place on NVMe.
    pub fn load_prefix(&mut self, path: &Path) -> Result<SeqId> {
        let s = Stream::new()?;
        let f = std::fs::File::open(path).with_context(|| format!("{path:?}"))?;
        let mut hb = vec![0u8; 4096];
        read_at(&f, &mut hb, 0)?;
        let h: serde_json::Value = serde_json::from_str(std::str::from_utf8(&hb)?.trim_end())?;
        if h["magic"] != "MOEKV1" {
            bail!("not a moe-kv prefix file");
        }
        let len = h["len"].as_u64().unwrap() as usize;
        let layers: Vec<usize> = serde_json::from_value(h["layers"].clone())?;
        if layers != self.layer_ids
            || h["idx_fp8"].as_bool() != Some(self.opts.idx_fp8)
            || h["idx_q4"].as_bool().unwrap_or(false) != self.opts.idx_q4
            || h["idx_tq4"].as_bool().unwrap_or(false) != self.opts.idx_tq4
            || h["kv_format"].as_str().unwrap_or("fp8") != self.opts.kv_format.name()
            || h["block_bytes"].as_u64() != Some(self.block_bytes as u64)
        {
            bail!(
                "prefix file layout does not match this SparseAttention (file: kv_format {}, idx_fp8 {}, idx_q4 {}, idx_tq4 {}; engine: {}, {}, {}, {})",
                h["kv_format"].as_str().unwrap_or("fp8"),
                h["idx_fp8"],
                h["idx_q4"].as_bool().unwrap_or(false),
                h["idx_tq4"].as_bool().unwrap_or(false),
                self.opts.kv_format.name(),
                self.opts.idx_fp8,
                self.opts.idx_q4,
                self.opts.idx_tq4
            );
        }
        if len > self.opts.max_context {
            bail!("prefix longer than max_context");
        }
        let layer_bytes = h["layer_bytes"].as_u64().unwrap() as usize;
        let header_bytes = h["header_bytes"].as_u64().unwrap() as usize;
        let fid = self.cold.open_readonly(path)?;
        let seq = self.create_seq()?;
        let ng = len / 4;
        let idx_row = self.idx_row_file();
        let row8 = self.idx_row8();
        let nb = len.div_ceil(BT);
        let mut buf = vec![0u8; self.block_bytes];
        for li in 0..self.layer_ids.len() {
            let base = (header_bytes + li * layer_bytes) as u64;
            self.ensure_capacity(seq, li, nb.max(1), ng + 1, &s)?;
            let mut idx = vec![0u8; ng * idx_row];
            read_at(&f, &mut idx, base)?;
            {
                let sl = &self.seqs[&seq].layers[li];
                if self.idx8_mode() {
                    memcpy_h2d(sl.idx8.as_ref().unwrap().ptr(), idx.as_ptr(), ng * row8, &s)?;
                    memcpy_h2d(sl.idxs.as_ref().unwrap().ptr(), unsafe { idx.as_ptr().add(ng * row8) }, ng * 4, &s)?;
                } else {
                    memcpy_h2d(sl.idx16.as_ref().unwrap().ptr(), idx.as_ptr(), ng * 256, &s)?;
                }
                sync_at(&s, 2164)?;
            }
            let boff = base + (ng * idx_row).div_ceil(4096) as u64 * 4096;
            for b in 0..nb {
                let r = BlockRef { seq, layer: li as u16, block: b as u32 };
                self.seqs.get_mut(&seq).unwrap().layers[li].blocks.push(BlockMeta::new());
                let off = boff + (b * self.block_bytes) as u64;
                if (b + 1) * BT <= len {
                    let hb = self.hot_bytes as u64;
                    self.with_meta(r, |m| {
                        m.cold = Some((fid, off));
                        m.raw = Some((fid, off + hb));
                        m.complete = true;
                    });
                    self.set_table(seq, li, b, 0);
                } else {
                    read_at(&f, &mut buf, off)?;
                    let slot = self.alloc_hot(r)?;
                    memcpy_h2d(DevPtr(self.hot.ptr(slot)), buf.as_ptr(), self.hot_bytes, &s)?;
                    sync_at(&s, 2182)?;
                    self.with_meta(r, |m| m.hot = slot as i32);
                    let p = self.hot.ptr(slot);
                    self.set_table(seq, li, b, p);
                }
            }
            // compression tail (raw indexer keys of positions [4*ng, len))
            if len % 4 != 0 {
                let b = (ng * 4) / BT;
                read_at(&f, &mut buf, boff + (b * self.block_bytes) as u64)?;
                self.restore_ring(seq, li, ng * 4, len, b, &buf, &s)?;
            }
            self.seqs.get_mut(&seq).unwrap().layers[li].len = len;
        }
        if let Some(n) = h["gpos_groups"].as_u64() {
            let mut g = vec![[0i32; 3]; n as usize];
            read_at(&f, bytemuck::cast_slice_mut(g.as_mut_slice()), h["gpos_off"].as_u64().unwrap())?;
            self.seqs.get_mut(&seq).unwrap().gpos = Some(g);
        }
        self.flush_tables(&s)?;
        sync_at(&s, 2202)?;
        Ok(seq)
    }

    /// Round 3b: `load_prefix` for many sequences of one prefix file. The first call loads the file into a hidden
    /// template sequence and brings all its complete blocks into the warm (RAM) tier, pinned; every call then
    /// returns a new sequence whose complete prefix blocks borrow the template's warm slots (no NVMe read, no RAM
    /// copy: the prefix is held in RAM once for all sequences). Only the incomplete last block of each layer and
    /// the indexer keys are per sequence. Blocks the template could not fit in the warm tier stay cold (on NVMe)
    /// per sequence. A borrowed block never becomes writable while borrowed (truncating into it drops the borrow).
    pub fn load_prefix_shared(&mut self, path: &Path) -> Result<SeqId> {
        let tpl = match self.shared_prefix.iter().find(|(p, _)| p == path) {
            Some(&(_, t)) => t,
            None => {
                let t = self.load_prefix(path)?;
                let s = Stream::new()?;
                self.warm_up(t, 0, &s)?;
                for li in 0..self.layer_ids.len() {
                    for m in self.seqs.get_mut(&t).unwrap().layers[li].blocks.iter_mut() {
                        if m.complete && m.warm >= 0 {
                            m.pin = true;
                        }
                    }
                }
                self.shared_prefix.push((path.to_path_buf(), t));
                t
            }
        };
        let c = self.load_prefix(path)?;
        let mut shared = 0usize;
        for li in 0..self.layer_ids.len() {
            let nb = self.seqs[&c].layers[li].blocks.len();
            for b in 0..nb {
                let tm = self.seqs[&tpl].layers[li].blocks[b];
                let cm = self.seqs[&c].layers[li].blocks[b];
                if !(tm.pin && tm.warm >= 0 && cm.complete && cm.warm < 0) {
                    continue;
                }
                let w = tm.warm;
                self.with_meta(BlockRef { seq: c, layer: li as u16, block: b as u32 }, |m| {
                    m.warm = w;
                    m.borrowed = true;
                });
                if cm.hot < 0 {
                    let d = self.warm.dev(w as u32);
                    self.set_table(c, li, b, d);
                }
                shared += 1;
            }
        }
        let s = Stream::new()?;
        self.flush_tables(&s)?;
        sync_at(&s, 2190)?;
        self.stats.prefix_shared_blocks += shared as u64;
        Ok(c)
    }

    fn restore_ring(&mut self, seq: SeqId, li: usize, p0: usize, p1: usize, b: usize, payload: &[u8], s: &Stream) -> Result<()> {
        let sl = &self.seqs[&seq].layers[li];
        for p in p0..p1 {
            debug_assert_eq!(p / BT, b);
            let src = &payload[self.hot_bytes + (p % BT) * 256..self.hot_bytes + (p % BT) * 256 + 256];
            memcpy_h2d(sl.ring.ptr().offset((p & (RING - 1)) * 256), src.as_ptr(), 256, s)?;
        }
        sync_at(s, 2213)?;
        Ok(())
    }
}

impl SparseAttention {
    #[allow(clippy::too_many_arguments)]
    fn forward_impl(&mut self, seq: SeqId, layer: usize, x: &Hidden, pos0: usize, rope: Option<&[[i64; 3]]>, out: DevPtr, stream: &Stream) -> Result<()> {
        let li = self.li(layer)?;
        if x.dim != self.cfg.hidden_size {
            bail!("hidden dim mismatch");
        }
        let cur = self.seqs.get(&seq).ok_or_else(|| anyhow!("unknown seq {seq}"))?.layers[li].len;
        if pos0 != cur {
            bail!("layer {layer}: pos0 {pos0} != cached length {cur} (truncate first)");
        }
        if pos0 + x.n_tokens > self.opts.max_context {
            bail!("sequence exceeds max_context {}", self.opts.max_context);
        }
        // text-consistent MRoPE positions on a text-only sequence take the plain path
        let rope = rope.filter(|r| {
            self.seqs[&seq].gpos.is_some() || r.iter().enumerate().any(|(i, p)| p.iter().any(|&c| c != (pos0 + i) as i64))
        });
        if let Some(r) = rope {
            if r.iter().flatten().any(|&c| c < 0 || c > i32::MAX as i64) {
                bail!("MRoPE position out of range");
            }
        }
        let mut done = 0;
        while done < x.n_tokens {
            let t = (x.n_tokens - done).min(self.opts.chunk);
            let p0 = pos0 + done;
            self.chunk_rpos = false;
            self.chunk_gpos = false;
            if rope.is_some() || self.seqs[&seq].gpos.is_some() {
                let rp: Vec<[i32; 3]> = match rope {
                    Some(r) => r[done..done + t].iter().map(|p| [p[0] as i32, p[1] as i32, p[2] as i32]).collect(),
                    None => (p0..p0 + t).map(|p| [p as i32; 3]).collect(),
                };
                // group-start positions (identity for groups before the first MRoPE token)
                let sq = self.seqs.get_mut(&seq).unwrap();
                let gv = sq.gpos.get_or_insert_with(Vec::new);
                let need = (p0 + t).div_ceil(4);
                while gv.len() < need {
                    let g = gv.len() as i32;
                    gv.push([4 * g; 3]);
                }
                for (i, r) in rp.iter().enumerate() {
                    if (p0 + i) % 4 == 0 {
                        gv[(p0 + i) / 4] = *r;
                    }
                }
                let (g_old, g_new) = (p0 / 4, (p0 + t) / 4);
                let gs: Vec<[i32; 3]> = gv[g_old..g_new].to_vec();
                let (rptr, gptr) = (self.ws.rpos.ptr(), self.ws.gpos.ptr());
                let (rcap, gcap) = (self.ws.rpos.len(), self.ws.gpos.len());
                self.upload_small(rptr, bytemuck::cast_slice(&rp[..t]), rcap, stream)?;
                if !gs.is_empty() {
                    self.upload_small(gptr, bytemuck::cast_slice(&gs), gcap, stream)?;
                }
                self.chunk_rpos = true;
                self.chunk_gpos = true;
            }
            let r = self.forward_chunk(seq, li, x.ptr.offset(done * x.dim * 2), t, p0, out.offset(done * self.cfg.hidden_size * 2), stream);
            self.chunk_rpos = false;
            self.chunk_gpos = false;
            r?;
            done += t;
        }
        Ok(())
    }
}

impl SparseAttention {
    /// Round 6: host part of a graph-replayable decode step (see FullAttention::graph_prepare).
    pub fn graph_prepare_impl(&mut self, seq: SeqId, layer: usize, pos0: usize, t: usize, s: &Stream) -> Result<Option<u64>> {
        self.gpend = None;
        if !graph_attn_on() || t == 0 || t > MAX_TQ || t > self.opts.chunk {
            return Ok(None);
        }
        let li = self.li(layer)?;
        let Some(sq) = self.seqs.get(&seq) else { return Ok(None) };
        let sl = &sq.layers[li];
        let fp8 = self.idx_fmt();
        let ok = sq.kslot >= 0
            && sq.gpos.is_none()
            && sl.len == pos0
            && pos0 + t <= self.opts.max_context
            && sl.n_cold == 0
            && self.opts.kv_format == KvFormat::Fp8
            && self.opts.idx_rerank
            && fp8 == 0
            && !self.opts.idx_copy_tq4
            && self.opts.idx_shadow == 0
            && !self.need_qrot()
            && (pos0 + t) / 4 > CAP_GROUPS
            && self.ws.gstride >= PS_SAMPLES + SELW
            && sl.sh8.is_some()
            && sl.sh_n >= pos0 / 4;
        if !ok {
            return Ok(None);
        }
        let st = self.pre_host(seq, li, t, pos0, s)?;
        let (g_old, g_new) = (pos0 / 4, (pos0 + t) / 4);
        // FP8 scan copy: buffers sized now (outside the graph); the graph converts groups g_old..g_new
        let gcap = self.seqs[&seq].layers[li].gcap;
        if self.seqs[&seq].layers[li].sh_cap < gcap {
            self.genc = None;
            self.ensure_fp8_copy(seq, li, g_old, g_old, s)?;
        }
        let bk = graph_bucket();
        let bound = ((pos0 + t) / bk + 1) * bk;
        let sq = self.seqs.get_mut(&seq).unwrap();
        let slot = sq.kslot;
        ck(unsafe { ffi::moe_kv_set_bound(slot, bound as i32) }, "moe_kv_set_bound")?;
        if sq.kpos != pos0 as i64 {
            ck(unsafe { ffi::moe_kv_set_pos(slot, pos0 as i32, bound as i32, s.raw()) }, "moe_kv_set_pos")?;
            sq.kpos = pos0 as i64;
        }
        let sl = &mut sq.layers[li];
        sl.sh_n = g_new;
        let (k8, ks, k16) = Self::idx_ptrs(sl);
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        (li, t, bound, slot).hash(&mut h);
        (
            sl.table.ptr().0,
            sl.ring.ptr().0,
            k8.0,
            ks.0,
            k16.0,
            sl.sh8.as_ref().map(|b| b.ptr().0),
            sl.shs.as_ref().map(|b| b.ptr().0),
            sl.sref.ptr().0,
            sl.stat_dev,
        )
            .hash(&mut h);
        self.gpend = Some((seq, li, t, pos0, st));
        Ok(Some(h.finish() | 1))
    }

    /// Round 6: the kernels of the prepared step (no host work, no sync: capturable).
    pub fn graph_enqueue_impl(&mut self, seq: SeqId, layer: usize, x: &Hidden, pos0: usize, out: DevPtr, s: &Stream) -> Result<()> {
        let li = self.li(layer)?;
        let (pseq, pli, t, ppos) = match &self.gpend {
            Some(g) => (g.0, g.1, g.2, g.3),
            None => bail!("graph_enqueue without graph_prepare"),
        };
        if pseq != seq || pli != li || t != x.n_tokens || ppos != pos0 {
            bail!("graph_enqueue does not match graph_prepare");
        }
        let slot = self.seqs[&seq].kslot;
        self.genc = Some(-(slot + 1));
        let r = self.pre_kernels(seq, li, x.ptr, t, pos0, s).and_then(|_| self.launch_attention(seq, li, 0, t, t, pos0, s)).and_then(|_| self.post_kernels(seq, li, t, out, true, s));
        self.genc = None;
        r
    }

    /// Round 6: host part after the prepared step's kernels were enqueued (directly or as a graph replay).
    pub fn graph_finish_impl(&mut self, seq: SeqId, layer: usize, s: &Stream) -> Result<()> {
        let li = self.li(layer)?;
        let Some((pseq, pli, t, pos0, st)) = self.gpend.take() else { bail!("graph_finish without graph_prepare") };
        if pseq != seq || pli != li {
            bail!("graph_finish does not match graph_prepare");
        }
        self.post_host(seq, li, t, pos0, s, st, None)
    }

    /// Several sequences' decode rows through one layer (round 3, multi-sequence decode). All projections and
    /// selections are issued first, then at most ONE host sync reads back the selections of the sequences that have
    /// NVMe-only blocks, then the attention launches follow. Results equal calling `forward` per item in order.
    /// Items with more than MAX_TQ (8) tokens or MRoPE state take the per-item path.
    pub fn forward_multi_impl(&mut self, layer: usize, items: &[AttnItem], stream: &Stream) -> Result<()> {
        let li = self.li(layer)?;
        let fast = items.len() > 1
            && items.iter().all(|it| {
                it.x.n_tokens >= 1
                    && it.x.n_tokens <= MAX_TQ.min(self.opts.chunk)
                    && self.seqs.get(&it.seq).is_some_and(|q| q.gpos.is_none())
            })
            && {
                let mut ids: Vec<SeqId> = items.iter().map(|i| i.seq).collect();
                ids.sort();
                ids.windows(2).all(|w| w[0] != w[1])
            };
        if !fast {
            for it in items {
                self.forward_impl(it.seq, layer, it.x, it.pos0, None, it.out, stream)?;
            }
            return Ok(());
        }
        for it in items {
            if it.x.dim != self.cfg.hidden_size {
                bail!("hidden dim mismatch");
            }
            let cur = self.seqs[&it.seq].layers[li].len;
            if it.pos0 != cur {
                bail!("layer {layer}: pos0 {} != cached length {cur} (truncate first)", it.pos0);
            }
            if it.pos0 + it.x.n_tokens > self.opts.max_context {
                bail!("sequence exceeds max_context {}", self.opts.max_context);
            }
        }
        while self.mslots.len() < items.len() {
            self.mslots.push(MultiSlot::new()?);
        }
        let hrow = MAX_TQ * (SELW + 1) * 4;
        if self.mhost.as_ref().map_or(true, |h| h.len() < items.len() * hrow) {
            self.mhost = Some(PinnedBuffer::new(items.len() * hrow)?);
        }
        self.chunk_rpos = false;
        self.chunk_gpos = false;
        let mut states = Vec::with_capacity(items.len());
        let mut readback = vec![false; items.len()];
        for (i, it) in items.iter().enumerate() {
            let t = it.x.n_tokens;
            self.swap_slot(i);
            let r = self.chunk_pre(it.seq, li, it.x.ptr, t, it.pos0, stream);
            self.swap_slot(i);
            states.push(r?);
        }
        // read back the selections of every item that has NVMe-only blocks now (after all write-backs of this step)
        for (i, it) in items.iter().enumerate() {
            if self.seqs[&it.seq].layers[li].n_cold > 0 {
                let t = it.x.n_tokens;
                let hs = unsafe { self.mhost.as_ref().unwrap().as_ptr().add(i * hrow) };
                memcpy_d2h(hs, self.mslots[i].sel.ptr(), t * SELW * 4, stream)?;
                memcpy_d2h(unsafe { hs.add(t * SELW * 4) }, self.mslots[i].sel_cnt.ptr(), t * 4, stream)?;
                readback[i] = true;
            }
        }
        if readback.iter().any(|&b| b) {
            self.stats.sync_selects += 1;
            sync_at(stream, 2460)?;
            self.wb_synced = self.wb_epoch;
        }
        for (i, (it, st)) in items.iter().zip(states).enumerate() {
            let t = it.x.n_tokens;
            let host = if readback[i] {
                let hs = unsafe { self.mhost.as_ref().unwrap().as_ptr().add(i * hrow) };
                Some(unsafe { std::slice::from_raw_parts(hs as *const i32, t * (SELW + 1)) }.to_vec())
            } else {
                None
            };
            self.swap_slot(i);
            // a later item's write-back may have pushed one of this item's blocks to NVMe: chunk_post re-checks
            // n_cold and reads the selection back itself in that (rare) case
            let r = self.chunk_post(it.seq, li, t, it.pos0, it.out, stream, st, host);
            self.swap_slot(i);
            r?;
        }
        Ok(())
    }

    fn swap_slot(&mut self, i: usize) {
        let m = &mut self.mslots[i];
        std::mem::swap(&mut self.ws.q, &mut m.q);
        std::mem::swap(&mut self.ws.gate, &mut m.gate);
        std::mem::swap(&mut self.ws.sel, &mut m.sel);
        std::mem::swap(&mut self.ws.sel_cnt, &mut m.sel_cnt);
    }
}

impl FullAttention for SparseAttention {
    fn forward_multi(&mut self, layer: usize, items: &[AttnItem], stream: &Stream) -> Result<()> {
        self.forward_multi_impl(layer, items, stream)
    }

    fn forward(&mut self, seq: SeqId, layer: usize, x: &Hidden, pos0: usize, out: DevPtr, stream: &Stream) -> Result<()> {
        self.gpend = None;
        self.forward_impl(seq, layer, x, pos0, None, out, stream)
    }

    fn graph_prepare(&mut self, seq: SeqId, layer: usize, pos0: usize, t: usize, stream: &Stream) -> Result<Option<u64>> {
        self.graph_prepare_impl(seq, layer, pos0, t, stream)
    }

    fn graph_enqueue(&mut self, seq: SeqId, layer: usize, x: &Hidden, pos0: usize, out: DevPtr, stream: &Stream) -> Result<()> {
        self.graph_enqueue_impl(seq, layer, x, pos0, out, stream)
    }

    fn graph_finish(&mut self, seq: SeqId, layer: usize, stream: &Stream) -> Result<()> {
        self.graph_finish_impl(seq, layer, stream)
    }

    /// MRoPE: `pos0` is the cache index, `rope_pos[i]` the (t,h,w) rotary position of token i. Attention q/k,
    /// indexer q and the compressed indexer keys (first token of each group, as HF) use these positions; the
    /// cache, causality and group visibility use the cache index.
    fn forward_mrope(&mut self, seq: SeqId, layer: usize, x: &Hidden, pos0: usize, rope_pos: &[[i64; 3]], out: DevPtr, stream: &Stream) -> Result<()> {
        if rope_pos.len() != x.n_tokens {
            bail!("rope_pos has {} entries for {} tokens", rope_pos.len(), x.n_tokens);
        }
        self.forward_impl(seq, layer, x, pos0, Some(rope_pos), out, stream)
    }

    fn create_seq(&mut self) -> Result<SeqId> {
        let id = self.next_seq;
        self.next_seq += 1;
        let layers = (0..self.layer_ids.len()).map(|_| self.new_layer()).collect::<Result<Vec<_>>>()?;
        self.seqs.insert(id, Seq { layers, gpos: None, kslot: kslot_alloc(), kpos: -1 });
        Ok(id)
    }


    fn free_seq(&mut self, seq: SeqId) {
        let _ = self.copy.synchronize();
        let _ = moe_api::cuda::device_synchronize();
        let Some(sq) = self.seqs.get(&seq) else { return };
        let nl = sq.layers.len();
        for li in 0..nl {
            let pend = std::mem::take(&mut self.seqs.get_mut(&seq).unwrap().layers[li].pending);
            for (b, slot, _) in pend {
                self.hot.clock.release(slot);
                let r = BlockRef { seq, layer: li as u16, block: b };
                self.with_meta(r, |m| m.promo = false);
            }
            let nb = self.seqs[&seq].layers[li].blocks.len();
            for b in 0..nb {
                self.drop_block_copies(BlockRef { seq, layer: li as u16, block: b as u32 }, false);
            }
        }
        self.dirty.retain(|(s, _)| *s != seq);
        if let Some(sq) = self.seqs.remove(&seq) {
            kslot_free(sq.kslot);
        }
    }

    fn truncate(&mut self, seq: SeqId, len: usize) -> Result<()> {
        // Fast path (speculative rollback, round 2c): nothing below the new length was written back, i.e.
        // every block that is dropped or becomes the tail again is an incomplete VRAM-only tail block.
        // Then truncation is host bookkeeping only: no stream, no device sync. The warm-start reset is
        // deferred to the next forward (kernel on the compute stream); dropped tail slots are reused only by
        // later work on the same stream / copy work ordered after it.
        {
            let sq = self.seqs.get(&seq).ok_or_else(|| anyhow!("unknown seq"))?;
            let fast = sq.layers.iter().all(|sl| {
                if len > sl.len {
                    return false;
                }
                let first = if len % BT != 0 { len / BT } else { len.div_ceil(BT) };
                sl.blocks[first.min(sl.blocks.len())..].iter().all(|m| !m.complete && !m.promo && m.warm < 0 && m.cold.is_none() && m.rstage < 0 && m.raw.is_none())
            });
            if fast {
                for li in 0..self.layer_ids.len() {
                    let old = self.seqs[&seq].layers[li].len;
                    if len == old {
                        continue;
                    }
                    let nb_keep = len.div_ceil(BT);
                    let nb = self.seqs[&seq].layers[li].blocks.len();
                    for b in (nb_keep..nb).rev() {
                        self.drop_block_copies(BlockRef { seq, layer: li as u16, block: b as u32 }, false);
                        self.set_table(seq, li, b, 0);
                        self.seqs.get_mut(&seq).unwrap().layers[li].blocks.pop();
                    }
                    let sl = &mut self.seqs.get_mut(&seq).unwrap().layers[li];
                    sl.len = len;
                    sl.stat_valid = false;
                    sl.sref_reset = true;
                }
                return Ok(());
            }
        }
        let s = Stream::new()?;
        sync_at(&self.copy, 2366)?;
        moe_api::cuda::device_synchronize().map_err(|e| anyhow!(e))?;
        let nl = self.layer_ids.len();
        for li in 0..nl {
            let old = self.seqs.get(&seq).ok_or_else(|| anyhow!("unknown seq"))?.layers[li].len;
            if len > old {
                bail!("truncate({len}) beyond length {old}");
            }
            if len == old {
                continue;
            }
            self.apply_pending(seq, li, &s, true)?;
            self.flush_tables(&s)?;
            sync_at(&s, 2379)?;
            // compression tail: raw keys of [4*(len/4), len)
            let gpos = (len / 4) * 4;
            if len % 4 != 0 {
                let b = gpos / BT;
                let m = self.seqs[&seq].layers[li].blocks[b];
                if m.complete {
                    let mut buf = vec![0u8; self.block_bytes];
                    self.read_payload(&m, &mut buf)?;
                    self.restore_ring(seq, li, gpos, len, b, &buf, &s)?;
                }
                // else: positions lie in the incomplete tail block, still present in the ring
            }
            let nb_keep = len.div_ceil(BT);
            let nb = self.seqs[&seq].layers[li].blocks.len();
            for b in (nb_keep..nb).rev() {
                self.drop_block_copies(BlockRef { seq, layer: li as u16, block: b as u32 }, false);
                self.set_table(seq, li, b, 0);
                self.seqs.get_mut(&seq).unwrap().layers[li].blocks.pop();
            }
            if len % BT != 0 {
                // the new tail block becomes writable again: needs a VRAM copy, lower-tier copies are stale
                let b = nb_keep - 1;
                let r = BlockRef { seq, layer: li as u16, block: b as u32 };
                let m = *self.meta(r);
                if m.hot < 0 {
                    let mut buf = vec![0u8; self.block_bytes];
                    self.read_payload(&m, &mut buf)?;
                    let slot = self.alloc_hot(r)?;
                    self.flush_tables(&s)?;
                    memcpy_h2d(DevPtr(self.hot.ptr(slot)), buf.as_ptr(), self.hot_bytes, &s)?;
                    sync_at(&s, 2410)?;
                    self.with_meta(r, |m| m.hot = slot as i32);
                    let p = self.hot.ptr(slot);
                    self.set_table(seq, li, b, p);
                }
                self.drop_block_copies(r, true);
            }
            let sl = &mut self.seqs.get_mut(&seq).unwrap().layers[li];
            sl.len = len;
            sl.stat_valid = false;
            sl.sref_reset = false;
            // invalidate the warm-start selection
            let zero = [0u8; 4];
            memcpy_h2d(sl.sref.ptr().offset(SELW * 4), zero.as_ptr(), 4, &s)?;
            if let Some(r) = &sl.sh_sref {
                memcpy_h2d(r.ptr().offset(SELW * 4), zero.as_ptr(), 4, &s)?;
            }
            sync_at(&s, 2427)?;
        }
        self.flush_tables(&s)?;
        sync_at(&s, 2430)?;
        Ok(())
    }

    fn seq_len(&self, seq: SeqId) -> usize {
        self.seqs.get(&seq).map_or(0, |s| s.layers.iter().map(|l| l.len).min().unwrap_or(0))
    }
}
