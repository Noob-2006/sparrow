//! Qwen4-35B-A3B graph on the CPU (GGUF `qwen4exp` tensor names). Math follows HF `modeling_qwen4_moe.py`
//! (transcribed and HF-verified in the PC engine, `crates/moe-core/scripts/make_tiny.py`):
//! hyper-connections (4 streams), Gated DeltaNet with sigmoid output gate, QSA with lightning indexer,
//! MoE 256/top-8 + sigmoid-gated shared expert, PLE/Engram in layer 1, MTP block = layer 40.
//!
//! GGUF layout facts (verified against the BF16/FP8 checkpoint, see mob-gguf/tools_verify_layout.py):
//! norm weights already include HF's `1 + w`; `attn_q` rows are per head `[q(256) | gate(256)]`;
//! `hc_*_down_inject` = `[down(256) ; inject(4)]`; indexer q/k are separate; `nextn.eh_proj` columns = `[emb | hidden]`.
use crate::backend::{Backend, Buf, ExpertJob, HostBytes, MemKind, WeightRef};
use crate::config::Config;
use crate::cpu::{self, Cpu, SyncPtr};
use crate::engram::{EngramStore, NgramHasher};
use crate::flash::Flash;
use crate::kv::{KvConfig, KvDtype, KvLayer};
use crate::mem::{MemAccount, MemCat};
use crate::store::{ExpertStore, ExpertW};
use crate::trace::Trace;
use mob_gguf::quants::{dequant_row, QAct};
use mob_gguf::{GgufModel, QTensorView};
use rayon::prelude::*;
use std::sync::Arc;

pub struct Hc {
    pub norm: Vec<f32>,
    pub down: WeightRef,
    pub up: WeightRef,
    pub inject: bool,
}

pub struct DnW {
    pub qkvz: WeightRef,
    pub ba: WeightRef,
    pub conv: Vec<f32>,
    pub a: Vec<f32>,
    pub dt_bias: Vec<f32>,
    pub norm: Vec<f32>,
    pub out: WeightRef,
}

pub struct AttnW {
    pub q: WeightRef,
    pub k: WeightRef,
    pub v: WeightRef,
    pub o: WeightRef,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub iq: WeightRef,
    pub ik: WeightRef,
    pub iq_norm: Vec<f32>,
    pub ik_norm: Vec<f32>,
}

pub struct MoeW {
    pub router: WeightRef,
    pub sh_gate_inp: Vec<f32>,
    pub sh_gate: WeightRef,
    pub sh_up: WeightRef,
    pub sh_down: WeightRef,
}

pub struct PleW {
    pub key: WeightRef,
    pub value: WeightRef,
    pub conv: Vec<f32>,
    pub norm_conv: Vec<f32>,
    pub norm_key: Vec<f32>,
    pub norm_query: Vec<f32>,
}

pub struct Layer {
    pub idx: usize,
    pub hc_attn: Hc,
    pub hc_ffn: Hc,
    pub dn: Option<DnW>,
    pub attn: Option<AttnW>,
    pub moe: MoeW,
    pub ple: Option<PleW>,
}

pub struct MtpW {
    pub eh: WeightRef,
    pub enorm: Vec<f32>,
    pub hnorm: Vec<f32>,
    pub head: Hc,
}

/// Expert-miss substitution policy (OFF by default). Applied only to experts not resident in the RAM cache.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum MissPolicy {
    Exact,
    /// replace a missing expert by the best-scoring *resident* expert outside the selected set
    Substitute,
    /// drop missing experts whose weight is below `drop_thresh` and renormalize the rest
    DropLow,
}

pub struct ModelOptions {
    pub threads: usize,
    pub kv_dtype: KvDtype,
    pub ctx: usize,
    /// expert RAM budget in bytes; None = mmap all experts (no cache)
    pub expert_budget: Option<u64>,
    pub engram_cache_bytes: u64,
    pub engram_mmap: bool,
    pub kv_ram_blocks: usize,
    pub kv_hot_window: usize,
    pub kv_spill_path: Option<std::path::PathBuf>,
    pub throttle: crate::flash::Throttle,
    pub io_threads: usize,
    pub prefetch: bool,
    pub prefetch_extra: usize,
    /// how many layers ahead the cross-layer router prediction runs (0 = demand reads only)
    pub prefetch_depth: usize,
    /// compute the cross-layer / MTP router predictions even without a budget (mmap) to measure their accuracy
    pub measure_prefetch: bool,
    /// speculative prefetch only for predicted experts whose predicted router probability is >= this
    pub prefetch_min_p: f32,
    /// MTP verify: cut the batch before the first draft token that needs a non-resident expert (exact)
    pub mtp_resident: bool,
    /// device-resident forward: activations stay in backend Bufs, host reads back router + final logits only
    pub resident: bool,
    pub miss_policy: MissPolicy,
    pub drop_thresh: f32,
    pub trace: Option<Arc<Trace>>,
}

impl Default for ModelOptions {
    fn default() -> Self {
        ModelOptions {
            threads: std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8),
            kv_dtype: KvDtype::F8,
            ctx: 8192,
            expert_budget: None,
            engram_cache_bytes: 64 << 20,
            engram_mmap: true,
            kv_ram_blocks: usize::MAX,
            kv_hot_window: 4096,
            kv_spill_path: None,
            throttle: crate::flash::Throttle::none(),
            io_threads: 4,
            prefetch: true,
            // tuned on IQ3_S/s26u and Q6_K/mba (runs/*/ab_*): speculative reads of non-resident experts were
            // 78-89% wasted at d2e2; L+1 only, no extras, min_p 0.05 is fastest and cuts flash/token 2.4x
            prefetch_extra: 0,
            prefetch_depth: 1,
            measure_prefetch: false,
            prefetch_min_p: 0.05,
            mtp_resident: false,
            resident: false,
            miss_policy: MissPolicy::Exact,
            drop_thresh: 0.1,
            trace: None,
        }
    }
}

pub struct Model {
    pub cfg: Config,
    pub gguf: Arc<GgufModel>,
    pub cpu: Cpu,
    pub layers: Vec<Layer>,
    pub tok_embd: WeightRef,
    pub output: WeightRef,
    pub out_hc: Hc,
    pub mtp: Option<MtpW>,
    pub store: Arc<ExpertStore>,
    pub engram: Option<EngramStore>,
    pub hasher: NgramHasher,
    pub mem: Arc<MemAccount>,
    pub flash: Arc<Flash>,
    pub opts: ModelOptions,
    inv_freq: Vec<f32>,
    pub stats: parking_lot::Mutex<RunStats>,
    /// weight ids whose mmap pages were released because the backend owns a copy (`release.rs`)
    pub(crate) released: parking_lot::Mutex<std::collections::HashSet<u64>>,
    /// cached result of `resident_missing().is_empty()` (reset by `set_backend`)
    pub(crate) resident_supported: std::sync::OnceLock<bool>,
    /// runtime-switchable miss policy (initialised from `opts.miss_policy`)
    pub policy: parking_lot::Mutex<MissPolicy>,
    spill: Option<Arc<(std::fs::File, Flash, parking_lot::Mutex<u64>)>>,
    /// Compute backend for matvec / MoE (None = direct CPU path, the default and fastest on CPU).
    pub(crate) backend: Option<parking_lot::Mutex<BackendSlot>>,
    /// Optional pruned lm_head used only for MTP drafting (first N vocab rows), see [`Model::set_draft_vocab`].
    pub draft_out: Option<WeightRef>,
    /// expert-prediction accuracy bookkeeping (see [`PredAcc`])
    pub pred: parking_lot::Mutex<PredAcc>,
    /// set by `moe` when a verify batch was cut (new length); consumed by `forward`
    trunc: parking_lot::Mutex<Option<usize>>,
    allow_trunc: std::sync::atomic::AtomicBool,
}

/// Accuracy of the expert predictors, measured against the routes actually taken.
/// Sources: 0 = router of layer L+1 on layer L's MoE input, 1 = layer L+2, 2 = MTP draft token hint (layers 0/1).
/// precision@k = |pred[..n_used] ∩ actual| / n_used; recall = |pred (all, incl. extra) ∩ actual| / n_used.
#[derive(Default)]
pub struct PredAcc {
    pending: std::collections::HashMap<(u8, usize, usize), Vec<usize>>,
    /// per source: (predictions scored, Σ hits in the first n_used, Σ hits in the whole predicted set)
    pub score: [(u64, u64, u64); 3],
}

impl PredAcc {
    fn put(&mut self, src: u8, layer: usize, ti: usize, p: Vec<usize>) {
        self.pending.insert((src, layer, ti), p);
    }
    fn check(&mut self, layer: usize, ti: usize, actual: &[usize]) {
        for src in 0..3u8 {
            if let Some(p) = self.pending.remove(&(src, layer, ti)) {
                let k = actual.len();
                let top = p.iter().take(k).filter(|e| actual.contains(e)).count() as u64;
                let all = p.iter().filter(|e| actual.contains(e)).count() as u64;
                let s = &mut self.score[src as usize];
                s.0 += 1;
                s.1 += top;
                s.2 += all;
            }
        }
    }
    pub fn clear_pending(&mut self) {
        self.pending.clear();
    }
    /// "L+1 p@8 0.62 r 0.70 (n) | L+2 ... | mtp ..."
    pub fn report(&self, n_used: usize) -> String {
        let names = ["L+1", "L+2", "mtp-hint"];
        let mut v = Vec::new();
        for (i, s) in self.score.iter().enumerate() {
            if s.0 > 0 {
                let d = (s.0 * n_used as u64) as f64;
                v.push(format!("{} precision@{} {:.3} recall(all predicted) {:.3} (n={})", names[i], n_used, s.1 as f64 / d, s.2 as f64 / d, s.0));
            }
        }
        if v.is_empty() { "n/a (no predictions)".into() } else { v.join(" | ") }
    }
}

/// A non-default backend plus reusable host-shared activation buffers.
pub struct BackendSlot {
    pub be: Box<dyn Backend>,
    bufs: Vec<Option<Buf>>,
    /// resident forward: named scratch buffers and uploaded constant f32 arrays (keyed by host address)
    pub(crate) named: std::collections::HashMap<&'static str, Buf>,
    pub(crate) consts: std::collections::HashMap<usize, Buf>,
    pub(crate) routers: std::collections::HashMap<usize, WeightRef>,
}

impl BackendSlot {
    fn buf(&mut self, i: usize, bytes: usize) -> crate::error::Result<Buf> {
        if self.bufs.len() <= i {
            self.bufs.resize_with(i + 1, || None);
        }
        if self.bufs[i].as_ref().map(|b| b.len < bytes).unwrap_or(true) {
            self.bufs[i] = Some(self.be.alloc(bytes.next_power_of_two().max(4096), MemKind::HostShared)?);
        }
        Ok(self.bufs[i].as_ref().unwrap().slice(0, bytes))
    }
}

fn f32_bytes(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}
fn f32_bytes_mut(v: &mut [f32]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, v.len() * 4) }
}

#[derive(Default, Clone, Debug)]
pub struct RunStats {
    /// mmap bytes released because the backend owns a copy (`Backend::owned_weights`)
    pub owned_bytes: u64,
    pub substitutions: u64,
    pub drops: u64,
    pub routed: u64,
    pub t_attn: f64,
    pub t_dn: f64,
    pub t_moe: f64,
    pub t_hc: f64,
    pub t_head: f64,
    pub t_ple: f64,
    /// calls dispatched to a non-default backend / fallbacks to CPU after `Unsupported`
    pub bk_matvec: u64,
    pub bk_moe: u64,
    pub bk_fallback: u64,
    /// backend sync() calls issued by the model
    pub bk_syncs: u64,
    /// Σ over MoE calls of |union of selected experts| and of tokens (unique experts per token)
    pub uniq_experts: u64,
    pub moe_tokens: u64,
    /// verify batches cut by `mtp_resident` and draft tokens dropped by it
    pub trunc_batches: u64,
    pub trunc_dropped: u64,
    /// MoE layer calls / of which every selected expert was already in RAM (bounds device-side routing)
    pub moe_layer_calls: u64,
    pub moe_layer_zero_miss: u64,
}

/// Per-sequence state.
pub struct State {
    pub pos: usize,
    pub dn_conv: Vec<Vec<f32>>,
    pub dn_s: Vec<Vec<f32>>,
    pub kv: Vec<Option<KvLayer>>,
    pub ple_hist: Vec<u32>,
    pub ple_conv: Vec<f32>,
    /// pre-mixer streams of the last processed token (input of the MTP block)
    pub last_hidden: Vec<f32>,
    pub mtp_pos: usize,
    pub(crate) ckpt: Vec<Ckpt>,
    /// valid checkpoints of the last forward (buffers in `ckpt` are reused across forwards)
    pub(crate) ckpt_n: usize,
    /// device-resident state (`ModelOptions::resident`), created by the first resident forward
    pub(crate) dev: Option<crate::resident::DevState>,
    pub step: u64,
}

#[derive(Clone)]
pub(crate) struct Ckpt {
    pub(crate) dn_conv: Vec<Vec<f32>>,
    pub(crate) dn_s: Vec<Vec<f32>>,
    pub(crate) ple_hist: Vec<u32>,
    pub(crate) ple_conv: Vec<f32>,
}

impl State {
    /// true once a device-resident forward (`--resident`) owns this state
    pub fn dev_active(&self) -> bool {
        self.dev.is_some()
    }
}

pub struct Output {
    /// rows × vocab (rows = 1 for last-only, T for all)
    pub logits: Vec<f32>,
    /// T × (hc*hidden) pre-mixer streams of every input token
    pub hidden: Vec<f32>,
}

/// RoPE inverse frequencies, f32 op order of HF `compute_default_rope_parameters`.
pub fn rope_inv_freq(theta: f32, rope_dims: usize) -> Vec<f32> {
    (0..rope_dims / 2).map(|i| 1.0 / theta.powf(2.0 * i as f32 / rope_dims as f32)).collect()
}

/// QSA compressed indexer key of one complete group: mean of its `g` raw keys (`raw` = g×idim) → RMSNorm
/// (`norm` = 1+w) → NeoX RoPE at the group's first position `first`.
pub fn qsa_compress_key(raw: &[f32], idim: usize, norm: &[f32], eps: f32, first: usize, rope_dims: usize, inv_freq: &[f32]) -> Vec<f32> {
    let g = raw.len() / idim;
    let mut kc = vec![0.0f32; idim];
    for j in 0..g {
        for i in 0..idim {
            kc[i] += raw[j * idim + i];
        }
    }
    kc.iter_mut().for_each(|v| *v /= g as f32);
    cpu::rmsnorm_inplace(&mut kc, norm, idim, eps);
    cpu::rope_head(&mut kc, first as f32, rope_dims, inv_freq);
    kc
}

/// Indexer score of one group: Σ_h relu(q_h · kc) / sqrt(idim). `q` = ih×idim (normed + RoPE'd).
pub fn qsa_indexer_score(q: &[f32], kc: &[f32], ih: usize, idim: usize) -> f32 {
    let mut acc = 0.0f32;
    for h in 0..ih {
        let d: f32 = q[h * idim..(h + 1) * idim].iter().zip(kc).map(|(a, b)| a * b).sum();
        acc += d.max(0.0);
    }
    acc / (idim as f32).sqrt()
}

/// Token selection of one query (see `Op::QsaIndexerScore` docs): all complete groups if
/// `complete <= budget_groups`, else the top `budget_groups` by score (ties → lower group index), expanded
/// to tokens in ascending order; plus the incomplete tail `[complete*g, count)`. `scores` may be empty in
/// the dense case.
pub fn qsa_select(complete: usize, g: usize, count: usize, budget_groups: usize, scores: &[f32]) -> Vec<usize> {
    let mut sel = Vec::with_capacity(budget_groups * g + g);
    if complete <= budget_groups {
        sel.extend(0..complete * g);
    } else {
        let mut idx: Vec<usize> = (0..complete).collect();
        idx.select_nth_unstable_by(budget_groups - 1, |&a, &b| scores[b].partial_cmp(&scores[a]).unwrap().then(a.cmp(&b)));
        idx.truncate(budget_groups);
        idx.sort_unstable();
        for gi in idx {
            sel.extend(gi * g..gi * g + g);
        }
    }
    sel.extend(complete * g..count);
    sel
}

pub fn wref(m: &Arc<GgufModel>, name: &str) -> Result<WeightRef, String> {
    let t = m.tensor(name).ok_or(format!("missing tensor {name}"))?;
    let b = m.tensor_bytes(t);
    let owner: Arc<dyn std::any::Any + Send + Sync> = Arc::new(m.clone());
    let hb = unsafe { HostBytes::from_raw(owner, b.as_ptr(), b.len()) };
    Ok(WeightRef::host(name, t.qtype, t.as_matrix(), hb))
}

fn vecf(m: &Arc<GgufModel>, name: &str) -> Result<Vec<f32>, String> {
    let t = m.tensor(name).ok_or(format!("missing tensor {name}"))?;
    let mut v = vec![0.0f32; t.n_elements() as usize];
    dequant_row(t.qtype, m.tensor_bytes(t), &mut v);
    Ok(v)
}

impl Model {
    /// `main` = path of the main GGUF (split 1); split siblings are discovered automatically.
    pub fn load(main: &std::path::Path, opts: ModelOptions) -> Result<Model, String> {
        let mut g = GgufModel::open(main).map_err(|e| e.to_string())?;
        g.mmap_all().map_err(|e| e.to_string())?;
        let g = Arc::new(g);
        let cfg = Config::from_gguf(&g)?;
        let mem = Arc::new(MemAccount::default());
        let flash = Arc::new(Flash::new(opts.throttle));
        let n_total = cfg.n_layer + cfg.n_nextn;
        let hc = |p: &str, inject: bool| -> Result<Hc, String> {
            Ok(Hc {
                norm: vecf(&g, &format!("{p}_norm.weight"))?,
                down: wref(&g, &format!("{p}_{}.weight", if inject { "down_inject" } else { "down" }))?,
                up: wref(&g, &format!("{p}_up.weight"))?,
                inject,
            })
        };
        let mut layers = Vec::new();
        for l in 0..n_total {
            let p = format!("blk.{l}.");
            let n = |s: &str| format!("{p}{s}");
            let dn = if cfg.is_recurrent(l) {
                Some(DnW {
                    qkvz: wref(&g, &n("attn_qkv_gate.weight"))?,
                    ba: wref(&g, &n("ssm_beta_alpha.weight"))?,
                    conv: vecf(&g, &n("ssm_conv1d.weight"))?,
                    a: vecf(&g, &n("ssm_a"))?,
                    dt_bias: vecf(&g, &n("ssm_dt.bias"))?,
                    norm: vecf(&g, &n("ssm_norm.weight"))?,
                    out: wref(&g, &n("ssm_out.weight"))?,
                })
            } else {
                None
            };
            let attn = if !cfg.is_recurrent(l) {
                Some(AttnW {
                    q: wref(&g, &n("attn_q.weight"))?,
                    k: wref(&g, &n("attn_k.weight"))?,
                    v: wref(&g, &n("attn_v.weight"))?,
                    o: wref(&g, &n("attn_output.weight"))?,
                    q_norm: vecf(&g, &n("attn_q_norm.weight"))?,
                    k_norm: vecf(&g, &n("attn_k_norm.weight"))?,
                    iq: wref(&g, &n("indexer.q_proj.weight"))?,
                    ik: wref(&g, &n("indexer.k_proj.weight"))?,
                    iq_norm: vecf(&g, &n("indexer.q_norm.weight"))?,
                    ik_norm: vecf(&g, &n("indexer.k_norm.weight"))?,
                })
            } else {
                None
            };
            let ple = if cfg.ple_layers.contains(&l) && g.tensor(&n("ple_key.weight")).is_some() {
                Some(PleW {
                    key: wref(&g, &n("ple_key.weight"))?,
                    value: wref(&g, &n("ple_value.weight"))?,
                    conv: vecf(&g, &n("ple_conv1d.weight"))?,
                    norm_conv: vecf(&g, &n("ple_norm_conv.weight"))?,
                    norm_key: vecf(&g, &n("ple_norm_key.weight"))?,
                    norm_query: vecf(&g, &n("ple_norm_query.weight"))?,
                })
            } else {
                None
            };
            layers.push(Layer {
                idx: l,
                hc_attn: hc(&format!("{p}hc_attn"), true)?,
                hc_ffn: hc(&format!("{p}hc_ffn"), true)?,
                dn,
                attn,
                moe: MoeW {
                    router: wref(&g, &n("ffn_gate_inp.weight"))?,
                    sh_gate_inp: vecf(&g, &n("ffn_gate_inp_shexp.weight"))?,
                    sh_gate: wref(&g, &n("ffn_gate_shexp.weight"))?,
                    sh_up: wref(&g, &n("ffn_up_shexp.weight"))?,
                    sh_down: wref(&g, &n("ffn_down_shexp.weight"))?,
                },
                ple,
            });
        }
        let mtp = if cfg.n_nextn > 0 {
            let p = format!("blk.{}.nextn.", cfg.n_layer);
            Some(MtpW {
                eh: wref(&g, &format!("{p}eh_proj.weight"))?,
                enorm: vecf(&g, &format!("{p}enorm.weight"))?,
                hnorm: vecf(&g, &format!("{p}hnorm.weight"))?,
                head: hc(&format!("{p}hc_head"), false)?,
            })
        } else {
            None
        };
        // Dense accounting: every non-expert tensor that each token touches (incl. lm_head). The token embedding
        // table and the engram table are row-gathered from flash and not counted as resident.
        let mut dense = 0u64;
        for t in &g.tensors {
            if t.name.contains("_exps.") || t.name == "token_embd.weight" || t.name.starts_with("per_layer_token_embd") {
                continue;
            }
            dense += t.nbytes;
        }
        mem.add(MemCat::Dense, dense as i64);
        let store = ExpertStore::new(g.clone(), n_total, opts.expert_budget, flash.clone(), mem.clone(), opts.trace.clone(), opts.io_threads);
        let engram = EngramStore::new(g.clone(), "per_layer_token_embd.weight", opts.engram_cache_bytes, opts.engram_mmap, flash.clone(), mem.clone());
        let hasher = NgramHasher {
            mults: cfg.ple_mults.clone(),
            offsets: cfg.ple_offsets.clone(),
            sizes: cfg.ple_sizes.clone(),
            ngram: cfg.ngram,
            heads_per_ngram: cfg.heads_per_ngram,
            eos: cfg.ple_eos,
        };
        let inv_freq = rope_inv_freq(cfg.rope_theta, cfg.rope_dims);
        let opts_policy = opts.miss_policy;
        let spill = match &opts.kv_spill_path {
            Some(p) => {
                let f = std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(true).open(p).map_err(|e| e.to_string())?;
                Some(Arc::new((f, Flash::new(opts.throttle), parking_lot::Mutex::new(0u64))))
            }
            None => None,
        };
        Ok(Model {
            tok_embd: wref(&g, "token_embd.weight")?,
            output: wref(&g, "output.weight")?,
            out_hc: hc("output_hc", false)?,
            cpu: Cpu::new(opts.threads),
            cfg,
            gguf: g,
            layers,
            mtp,
            store,
            engram,
            hasher,
            mem,
            flash,
            opts,
            inv_freq,
            stats: Default::default(),
            released: Default::default(),
            resident_supported: Default::default(),
            policy: parking_lot::Mutex::new(opts_policy),
            spill,
            backend: None,
            draft_out: None,
            pred: Default::default(),
            trunc: parking_lot::Mutex::new(None),
            allow_trunc: std::sync::atomic::AtomicBool::new(false),
        })
    }

    pub fn new_state(&self) -> State {
        let c = &self.cfg;
        let n_total = c.n_layer + c.n_nextn;
        let conv_ch = 2 * c.ssm_k_heads * c.ssm_dk + c.ssm_inner;
        let mut dn_conv = Vec::new();
        let mut dn_s = Vec::new();
        let mut kv = Vec::new();
        for l in 0..n_total {
            if c.is_recurrent(l) {
                dn_conv.push(vec![0.0; (c.conv_k - 1) * conv_ch]);
                dn_s.push(vec![0.0; c.ssm_v_heads * c.ssm_dk * (c.ssm_inner / c.ssm_v_heads)]);
                kv.push(None);
            } else {
                dn_conv.push(Vec::new());
                dn_s.push(Vec::new());
                kv.push(Some(KvLayer::new(
                    KvConfig {
                        dtype: self.opts.kv_dtype,
                        n_kv: c.n_kv,
                        head_dim: c.head_dim,
                        idx_dim: c.idx_dim,
                        group: c.compress,
                        ram_blocks: self.opts.kv_ram_blocks,
                        hot_window: self.opts.kv_hot_window,
                    },
                    self.spill.clone(),
                    self.mem.clone(),
                )));
            }
        }
        let st_bytes: usize = dn_conv.iter().chain(dn_s.iter()).map(|v| v.len() * 4).sum();
        self.mem.add(MemCat::State, st_bytes as i64);
        let hd = c.hc * c.hidden;
        State {
            pos: 0,
            dn_conv,
            dn_s,
            kv,
            ple_hist: vec![c.ple_eos; c.ngram - 1],
            ple_conv: vec![0.0; (c.ple_conv - 1) * c.ngram * hd],
            last_hidden: vec![0.0; hd],
            mtp_pos: 0,
            ckpt: Vec::new(),
            ckpt_n: 0,
            dev: None,
            step: 0,
        }
    }

    /// Route matvec / MoE through `be` instead of the direct CPU path. Small elementwise ops, DeltaNet,
    /// attention and the hyper-connection math stay on the host (they are <5% of decode bytes); every
    /// dense projection, the lm_head and all expert FFNs go through the backend.
    pub fn set_backend(&mut self, be: Box<dyn Backend>) {
        self.backend = Some(parking_lot::Mutex::new(BackendSlot { be, bufs: Vec::new(), named: Default::default(), consts: Default::default(), routers: Default::default() }));
        self.released.lock().clear();
        self.resident_supported = Default::default();
        self.release_backend_copies();
    }
    pub fn backend_name(&self) -> String {
        self.backend.as_ref().map(|b| b.lock().be.name().to_string()).unwrap_or_else(|| "cpu".into())
    }

    fn bk_matvec(&self, w: &WeightRef, x: &[f32], y: &mut [f32], t: usize) -> crate::error::Result<()> {
        let mut g = self.backend.as_ref().unwrap().lock();
        let xb = g.buf(0, x.len() * 4)?;
        let yb = g.buf(1, y.len() * 4)?;
        g.be.upload(&xb, 0, f32_bytes(x))?;
        g.be.matvec(w, &xb, &yb, t)?;
        g.be.sync()?;
        g.be.download(&yb, 0, f32_bytes_mut(y))
    }

    /// Several matvecs on the same input: one upload, all matvecs queued, ONE sync, then the downloads
    /// (instead of one sync per matvec). Falls back to CPU for all of them if any is unsupported.
    fn bk_matvec_many(&self, ws: &[&WeightRef], x: &[f32], t: usize) -> crate::error::Result<Vec<Vec<f32>>> {
        let mut g = self.backend.as_ref().unwrap().lock();
        let xb = g.buf(0, x.len() * 4)?;
        g.be.upload(&xb, 0, f32_bytes(x))?;
        let mut ybs = Vec::with_capacity(ws.len());
        for (i, w) in ws.iter().enumerate() {
            let yb = g.buf(1 + i, t * w.shape[0] * 4)?;
            g.be.matvec(w, &xb, &yb, t)?;
            ybs.push(yb);
        }
        g.be.sync()?;
        let mut out = Vec::with_capacity(ws.len());
        for (w, yb) in ws.iter().zip(&ybs) {
            let mut y = vec![0.0f32; t * w.shape[0]];
            g.be.download(yb, 0, f32_bytes_mut(&mut y))?;
            out.push(y);
        }
        Ok(out)
    }

    /// `mm` for several weights sharing the input `x` (batched on a backend: one sync for all).
    pub fn mm_many(&self, ws: &[&WeightRef], x: &[f32], t: usize) -> Vec<Vec<f32>> {
        if self.backend.is_some() && ws.len() > 1 {
            match self.bk_matvec_many(ws, x, t) {
                Ok(v) => {
                    let mut st = self.stats.lock();
                    st.bk_matvec += ws.len() as u64;
                    st.bk_syncs += 1;
                    return v;
                }
                Err(crate::MobError::Unsupported(_)) => self.stats.lock().bk_fallback += 1,
                Err(e) => panic!("backend matvec batch: {e}"),
            }
        }
        ws.iter().map(|w| self.mm(w, x, t)).collect()
    }

    pub fn mm(&self, w: &WeightRef, x: &[f32], t: usize) -> Vec<f32> {
        let mut y = vec![0.0f32; t * w.shape[0]];
        if self.backend.is_some() {
            match self.bk_matvec(w, x, &mut y, t) {
                Ok(()) => {
                    let mut st = self.stats.lock();
                    st.bk_matvec += 1;
                    st.bk_syncs += 1;
                    return y;
                }
                Err(crate::MobError::Unsupported(_)) => self.stats.lock().bk_fallback += 1,
                Err(e) => panic!("backend matvec {}: {e}", w.name),
            }
        }
        let v = w.view().unwrap();
        self.cpu.matmul(&v, x, &mut y);
        y
    }

    /// MoE (routed + gated shared expert) as one `moe_experts` call on the backend.
    fn bk_moe(&self, jobs: &[ExpertJob], x: &[f32], y: &mut [f32]) -> crate::error::Result<()> {
        let mut g = self.backend.as_ref().unwrap().lock();
        let xb = g.buf(0, x.len() * 4)?;
        let yb = g.buf(1, y.len() * 4)?;
        g.be.upload(&xb, 0, f32_bytes(x))?;
        g.be.upload(&yb, 0, f32_bytes(y))?;
        g.be.moe_experts(jobs, &xb, &yb)?;
        g.be.sync()?;
        g.be.download(&yb, 0, f32_bytes_mut(y))
    }

    pub fn embed(&self, tok: u32, out: &mut [f32]) {
        let v = self.tok_embd.view().unwrap();
        dequant_row(v.qtype, v.row(tok as usize), out);
    }

    /// GatedResidual: returns (mixed T×H, inj T×S) (inj empty for the mixers without injection).
    fn hc_pre(&self, hc: &Hc, x: &[f32], t: usize) -> (Vec<f32>, Vec<f32>) {
        let (s, h) = (self.cfg.hc, self.cfg.hidden);
        let mut xn = vec![0.0f32; t * s * h];
        cpu::rmsnorm(x, &hc.norm, h, self.cfg.eps, &mut xn);
        let dm = self.mm(&hc.down, &xn, t);
        let dr = hc.down.shape[0];
        let rank = self.cfg.hc_rank;
        let mut m = vec![0.0f32; t * rank];
        let mut inj = vec![0.0f32; t * s];
        for ti in 0..t {
            for r in 0..rank {
                m[ti * rank + r] = cpu::silu(dm[ti * dr + r] / s as f32);
            }
            if hc.inject {
                for k in 0..s {
                    inj[ti * s + k] = 2.0 * cpu::sigmoid(dm[ti * dr + rank + k] / s as f32);
                }
            }
        }
        let mw = self.mm(&hc.up, &m, t);
        let mut mixed = vec![0.0f32; t * h];
        for ti in 0..t {
            for i in 0..h {
                let mut acc = 0.0;
                for k in 0..s {
                    let o = (ti * s + k) * h + i;
                    acc += cpu::sigmoid(mw[o]) * xn[o];
                }
                mixed[ti * h + i] = acc / s as f32;
            }
        }
        (mixed, inj)
    }

    fn hc_inject(&self, x: &mut [f32], a: &[f32], inj: &[f32], t: usize) {
        let (s, h) = (self.cfg.hc, self.cfg.hidden);
        for ti in 0..t {
            for k in 0..s {
                let c = inj[ti * s + k];
                let xs = &mut x[(ti * s + k) * h..(ti * s + k + 1) * h];
                let av = &a[ti * h..(ti + 1) * h];
                for i in 0..h {
                    xs[i] += c * av[i];
                }
            }
        }
    }

    fn ple_forward(&self, w: &PleW, x: &mut [f32], toks: &[u32], st: &mut State, ckpt: bool) {
        let c = &self.cfg;
        let (s, h, t) = (c.hc, c.hidden, toks.len());
        let pd = c.ple_dim();
        let mut emb = vec![0.0f32; t * pd];
        let eng = self.engram.as_ref().expect("PLE layer needs the engram table (2nd GGUF split)");
        for (ti, &tok) in toks.iter().enumerate() {
            let rows = self.hasher.rows(&st.ple_hist, tok);
            eng.gather(&rows, &mut emb[ti * pd..(ti + 1) * pd], self.opts.trace.as_deref().map(|tr| (tr, ti)));
            st.ple_hist.remove(0);
            st.ple_hist.push(tok);
            if ckpt && ti + 1 < t {
                st.ckpt[ti].ple_hist.clone_from(&st.ple_hist);
            }
        }
        let mut pr = self.mm_many(&[&w.key, &w.value], &emb, t).into_iter();
        let (mut key, val) = (pr.next().unwrap(), pr.next().unwrap());
        cpu::rmsnorm_inplace(&mut key, &w.norm_key, h, c.eps);
        let mut qn = vec![0.0f32; t * s * h];
        cpu::rmsnorm(x, &w.norm_query, h, c.eps, &mut qn);
        let mut gv = vec![0.0f32; t * s * h];
        for ti in 0..t {
            for k in 0..s {
                let o = (ti * s + k) * h;
                let dot: f32 = (0..h).map(|i| key[o + i] * qn[o + i]).sum::<f32>() / (h as f32).sqrt();
                let g = dot.abs().max(1e-6).sqrt() * dot.signum();
                let sg = cpu::sigmoid(g);
                for i in 0..h {
                    gv[o + i] = sg * val[ti * h + i];
                }
            }
        }
        let mut gvn = vec![0.0f32; t * s * h];
        cpu::rmsnorm(&gv, &w.norm_conv, h, c.eps, &mut gvn);
        let mut conv = vec![0.0f32; t * s * h];
        if ckpt && t > 1 {
            for ti in 0..t {
                let o = ti * s * h;
                cpu::conv1d_causal(&gvn[o..o + s * h], &w.conv, &mut st.ple_conv, &mut conv[o..o + s * h], s * h, c.ple_conv, c.ngram, true);
                if ti + 1 < t {
                    st.ckpt[ti].ple_conv.clone_from(&st.ple_conv);
                }
            }
        } else {
            cpu::conv1d_causal(&gvn, &w.conv, &mut st.ple_conv, &mut conv, s * h, c.ple_conv, c.ngram, true);
        }
        for i in 0..x.len() {
            x[i] += gv[i] + conv[i];
        }
    }

    fn deltanet(&self, l: usize, w: &DnW, x: &[f32], t: usize, st: &mut State, ckpt: bool) -> Vec<f32> {
        let c = &self.cfg;
        let (nk, nv, dk) = (c.ssm_k_heads, c.ssm_v_heads, c.ssm_dk);
        let dv = c.ssm_inner / nv;
        let qkv_dim = 2 * nk * dk + nv * dv;
        let zdim = nv * dv;
        let mut pr = self.mm_many(&[&w.qkvz, &w.ba], x, t).into_iter();
        let (qkvz, ba) = (pr.next().unwrap(), pr.next().unwrap());
        let mut conv = vec![0.0f32; t * qkv_dim];
        let rep = nv / nk;
        let mut out = vec![0.0f32; t * nv * dv];
        let scale = 1.0 / (dk as f32).sqrt();
        // conv + q/k l2norm for all tokens (sequential: the conv state is shared by every channel)
        for ti in 0..t {
            let row = &qkvz[ti * (qkv_dim + zdim)..ti * (qkv_dim + zdim) + qkv_dim];
            cpu::conv1d_causal(row, &w.conv, &mut st.dn_conv[l], &mut conv[ti * qkv_dim..(ti + 1) * qkv_dim], qkv_dim, c.conv_k, 1, true);
            if ckpt && ti + 1 < t {
                st.ckpt[ti].dn_conv[l].clone_from(&st.dn_conv[l]);
            }
            let cv = &mut conv[ti * qkv_dim..(ti + 1) * qkv_dim];
            for hh in 0..nk {
                cpu::l2norm_inplace(&mut cv[hh * dk..(hh + 1) * dk], 1e-6);
                cv[hh * dk..(hh + 1) * dk].iter_mut().for_each(|v| *v *= scale);
                cpu::l2norm_inplace(&mut cv[nk * dk + hh * dk..nk * dk + (hh + 1) * dk], 1e-6);
            }
        }
        // recurrence: one parallel region per layer, heads outer / tokens inner; each head writes its own
        // slice of the per-token checkpoints (no full-state clone on the critical path)
        let ck_ptrs: Vec<SyncPtr<f32>> = if ckpt {
            (0..t - 1)
                .map(|ti| {
                    let v = &mut st.ckpt[ti].dn_s[l];
                    v.resize(nv * dk * dv, 0.0);
                    SyncPtr(v.as_mut_ptr())
                })
                .collect()
        } else {
            Vec::new()
        };
        let s_ptr = SyncPtr(st.dn_s[l].as_mut_ptr());
        let o_ptr = SyncPtr(out.as_mut_ptr());
        let conv = &conv;
        let ba = &ba;
        let ck_ptrs = &ck_ptrs;
        let body = |hv: usize| {
            // GGUF (llama.cpp convert) stores v-heads tiled: v head j = HF head 2k+r with j = r*nk + k,
            // so it reads k head j % nk (verified on the unsloth Q6_K tensors: ssm_a/dt/conv/beta match).
            let hk = hv % nk;
            let _ = rep;
            let s = unsafe { std::slice::from_raw_parts_mut(s_ptr.add(hv * dk * dv), dk * dv) };
            for ti in 0..t {
                let cv = &conv[ti * qkv_dim..(ti + 1) * qkv_dim];
                let bat = &ba[ti * 2 * nv..(ti + 1) * 2 * nv];
                let q = &cv[hk * dk..(hk + 1) * dk];
                let k = &cv[nk * dk + hk * dk..nk * dk + (hk + 1) * dk];
                let v = &cv[2 * nk * dk + hv * dv..2 * nk * dk + (hv + 1) * dv];
                let beta = cpu::sigmoid(bat[hv]);
                let g = w.a[hv] * cpu::softplus(bat[nv + hv] + w.dt_bias[hv]);
                let o = unsafe { std::slice::from_raw_parts_mut(o_ptr.add((ti * nv + hv) * dv), dv) };
                cpu::deltanet_step(q, k, v, g, beta, s, o);
                if ti + 1 < t && !ck_ptrs.is_empty() {
                    let d = unsafe { std::slice::from_raw_parts_mut(ck_ptrs[ti].add(hv * dk * dv), dk * dv) };
                    d.copy_from_slice(s);
                }
            }
        };
        self.cpu.pool.install(|| (0..nv).into_par_iter().for_each(body));
        // gated RMSNorm (sigmoid output gate), per v-head
        for ti in 0..t {
            for hv in 0..nv {
                let z = &qkvz[ti * (qkv_dim + zdim) + qkv_dim + hv * dv..ti * (qkv_dim + zdim) + qkv_dim + (hv + 1) * dv];
                let o = &mut out[(ti * nv + hv) * dv..(ti * nv + hv + 1) * dv];
                let ss: f32 = o.iter().map(|v| v * v).sum::<f32>() / dv as f32;
                let r = 1.0 / (ss + c.eps).sqrt();
                for i in 0..dv {
                    o[i] = w.norm[i] * (o[i] * r) * cpu::sigmoid(z[i]);
                }
            }
        }
        self.mm(&w.out, &out, t)
    }

    fn attention(&self, l: usize, w: &AttnW, x: &[f32], t: usize, pos0: usize, kv: &mut KvLayer) -> Vec<f32> {
        let c = &self.cfg;
        let (nq, nkv, hd) = (c.n_head, c.n_kv, c.head_dim);
        let (ih, idim) = (c.idx_heads, c.idx_dim);
        let mut pr = self.mm_many(&[&w.q, &w.k, &w.v, &w.iq, &w.ik], x, t).into_iter();
        let (qg, mut k, v, mut iq, ik) = (pr.next().unwrap(), pr.next().unwrap(), pr.next().unwrap(), pr.next().unwrap(), pr.next().unwrap());
        let mut q = vec![0.0f32; t * nq * hd];
        let mut gate = vec![0.0f32; t * nq * hd];
        for ti in 0..t {
            let p = (pos0 + ti) as f32;
            for h in 0..nq {
                let src = &qg[(ti * nq + h) * 2 * hd..(ti * nq + h + 1) * 2 * hd];
                gate[(ti * nq + h) * hd..(ti * nq + h + 1) * hd].copy_from_slice(&src[hd..]);
                let dst = &mut q[(ti * nq + h) * hd..(ti * nq + h + 1) * hd];
                dst.copy_from_slice(&src[..hd]);
                cpu::rmsnorm_inplace(dst, &w.q_norm, hd, c.eps);
                cpu::rope_head(dst, p, c.rope_dims, &self.inv_freq);
            }
            for h in 0..nkv {
                let dst = &mut k[(ti * nkv + h) * hd..(ti * nkv + h + 1) * hd];
                cpu::rmsnorm_inplace(dst, &w.k_norm, hd, c.eps);
                cpu::rope_head(dst, p, c.rope_dims, &self.inv_freq);
            }
            for h in 0..ih {
                let dst = &mut iq[(ti * ih + h) * idim..(ti * ih + h + 1) * idim];
                cpu::rmsnorm_inplace(dst, &w.iq_norm, idim, c.eps);
                cpu::rope_head(dst, p, c.rope_dims, &self.inv_freq);
            }
        }
        let mut out = vec![0.0f32; t * nq * hd];
        let g = c.compress;
        let budget_groups = c.idx_topk / g;
        for ti in 0..t {
            let pos = pos0 + ti;
            assert_eq!(kv.len, pos, "kv length mismatch in layer {l}");
            kv.append(&k[ti * nkv * hd..(ti + 1) * nkv * hd], &v[ti * nkv * hd..(ti + 1) * nkv * hd], &ik[ti * idim..(ti + 1) * idim]);
            if kv.len % g == 0 {
                // group complete: mean of raw keys -> k_norm -> RoPE at the group's first position
                let start = kv.ik_raw_start();
                let first = kv.len - g;
                let raw = &kv.ik_raw[(first - start) * idim..(kv.len - start) * idim];
                let kc = qsa_compress_key(raw, idim, &w.ik_norm, c.eps, first, c.rope_dims, &self.inv_freq);
                kv.push_group_key(&kc);
            }
            // lightning indexer: select complete groups (top budget/g by Σ_h relu(q_h·k_g)) + the unfinished tail
            let count = pos + 1;
            let complete = kv.n_groups();
            let mut scores = Vec::new();
            if complete > budget_groups {
                let qv = &iq[ti * ih * idim..(ti + 1) * ih * idim];
                scores = vec![0.0f32; complete];
                let sp = SyncPtr(scores.as_mut_ptr());
                let kvr: &KvLayer = kv;
                self.cpu.pool.install(|| {
                    (0..complete).into_par_iter().with_min_len(256).for_each(|gi| {
                        let mut kg = [0.0f32; 256];
                        kvr.kc_f32(gi, &mut kg[..idim]);
                        unsafe { *sp.add(gi) = qsa_indexer_score(qv, &kg[..idim], ih, idim) };
                    })
                });
            }
            let sel = qsa_select(complete, g, count, budget_groups, &scores);
            let cold0 = kv.cold_reads;
            kv.prepare(&sel);
            if let Some(tr) = &self.opts.trace {
                tr.kv(l, pos, sel.len(), kv.cold_reads - cold0);
            }
            self.attend(kv, &q[ti * nq * hd..(ti + 1) * nq * hd], &sel, &mut out[ti * nq * hd..(ti + 1) * nq * hd]);
        }
        for i in 0..out.len() {
            out[i] *= cpu::sigmoid(gate[i]);
        }
        self.mm(&w.o, &out, t)
    }

    /// Sparse GQA attention of one query over `sel` tokens; split-KV chunks with an online-softmax merge.
    fn attend(&self, kv: &KvLayer, q: &[f32], sel: &[usize], out: &mut [f32]) {
        let c = &self.cfg;
        let (nq, nkv, hd) = (c.n_head, c.n_kv, c.head_dim);
        let rep = nq / nkv;
        let scale = 1.0 / (hd as f32).sqrt();
        let chunk = 128usize;
        let nch = sel.len().div_ceil(chunk);
        let parts: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> = self.cpu.pool.install(|| {
            (0..nkv * nch)
                .into_par_iter()
                .map(|wi| {
                    let kh = wi / nch;
                    let ch = wi % nch;
                    let toks = &sel[ch * chunk..((ch + 1) * chunk).min(sel.len())];
                    let n = toks.len();
                    let mut kb = vec![0.0f32; hd];
                    let mut sc = vec![0.0f32; rep * n];
                    for (j, &tk) in toks.iter().enumerate() {
                        kv.decode_k(kv.kv_bytes(tk), kh, &mut kb);
                        for r in 0..rep {
                            let qh = &q[(kh * rep + r) * hd..(kh * rep + r + 1) * hd];
                            sc[r * n + j] = qh.iter().zip(&kb).map(|(a, b)| a * b).sum::<f32>() * scale;
                        }
                    }
                    let mut mx = vec![f32::NEG_INFINITY; rep];
                    let mut sm = vec![0.0f32; rep];
                    for r in 0..rep {
                        let s = &mut sc[r * n..(r + 1) * n];
                        mx[r] = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                        for v in s.iter_mut() {
                            *v = (*v - mx[r]).exp();
                            sm[r] += *v;
                        }
                    }
                    let mut acc = vec![0.0f32; rep * hd];
                    for (j, &tk) in toks.iter().enumerate() {
                        kv.decode_v(kv.kv_bytes(tk), kh, &mut kb);
                        for r in 0..rep {
                            let p = sc[r * n + j];
                            let a = &mut acc[r * hd..(r + 1) * hd];
                            for i in 0..hd {
                                a[i] += p * kb[i];
                            }
                        }
                    }
                    (mx, sm, acc)
                })
                .collect()
        });
        for kh in 0..nkv {
            for r in 0..rep {
                let h = kh * rep + r;
                let gm = (0..nch).map(|ch| parts[kh * nch + ch].0[r]).fold(f32::NEG_INFINITY, f32::max);
                let o = &mut out[h * hd..(h + 1) * hd];
                o.fill(0.0);
                let mut tot = 0.0f32;
                for ch in 0..nch {
                    let p = &parts[kh * nch + ch];
                    let f = (p.0[r] - gm).exp();
                    tot += p.1[r] * f;
                    for i in 0..hd {
                        o[i] += p.2[r * hd + i] * f;
                    }
                }
                let inv = 1.0 / tot;
                o.iter_mut().for_each(|v| *v *= inv);
            }
        }
    }

    /// Router: renormalized top-k (expert, weight) per token.
    pub fn route(&self, w: &MoeW, x: &[f32], t: usize) -> Vec<Vec<(usize, f32)>> {
        let logits = self.mm(&w.router, x, t);
        let ne = self.cfg.n_expert;
        (0..t)
            .map(|ti| {
                let mut p = logits[ti * ne..(ti + 1) * ne].to_vec();
                cpu::softmax_inplace(&mut p);
                let idx = cpu::topk(&p, self.cfg.n_used);
                let s: f32 = idx.iter().map(|&i| p[i]).sum();
                idx.into_iter().map(|i| (i, p[i] / s)).collect()
            })
            .collect()
    }

    fn predict_prefetch(&self, layer: usize, x: &[f32], t: usize) {
        let issue = self.opts.prefetch && !self.store.is_mmap();
        if !issue && !self.opts.measure_prefetch {
            return;
        }
        // cross-layer prediction: apply the routers of the next two layers to this layer's MoE input
        for dl in 1..=self.opts.prefetch_depth {
            let nl = layer + dl;
            if nl >= self.cfg.n_layer {
                break;
            }
            let logits = self.mm(&self.layers[nl].moe.router, x, t);
            let ne = self.cfg.n_expert;
            let k = self.cfg.n_used + if dl == 1 { self.opts.prefetch_extra } else { 0 };
            for ti in 0..t {
                let mut p = logits[ti * ne..(ti + 1) * ne].to_vec();
                cpu::softmax_inplace(&mut p);
                let idx = cpu::topk(&p, k);
                if issue {
                    let conf: Vec<usize> = idx.iter().copied().filter(|&e| p[e] >= self.opts.prefetch_min_p).collect();
                    self.store.prefetch(nl, &conf);
                }
                self.pred.lock().put(dl as u8 - 1, nl, ti, idx);
            }
        }
    }

    /// Issue prefetches for the first layers of an upcoming forward (driven by MTP draft tokens):
    /// layer-0 router applied to the draft token's embedding.
    /// (batch index of the first draft token = 1: the verify batch is [next, d1..dk])
    pub fn hint_tokens(&self, toks: &[u32]) {
        self.store.set_layer(0);
        let issue = self.opts.prefetch && !self.store.is_mmap() && !self.opts.mtp_resident;
        if !issue && !self.opts.measure_prefetch {
            return;
        }
        let h = self.cfg.hidden;
        let mut e = vec![0.0f32; h];
        for (j, &t) in toks.iter().enumerate() {
            self.embed(t, &mut e);
            for l in 0..2.min(self.cfg.n_layer) {
                let mut p = self.mm(&self.layers[l].moe.router, &e, 1);
                cpu::softmax_inplace(&mut p);
                let idx = cpu::topk(&p, self.cfg.n_used);
                if issue {
                    let conf: Vec<usize> = idx.iter().copied().filter(|&e| p[e] >= self.opts.prefetch_min_p).collect();
                    self.store.prefetch(l, &conf);
                }
                self.pred.lock().put(2, l, j + 1, idx);
            }
        }
    }

    fn moe(&self, layer: &Layer, x: &[f32], t: usize) -> Vec<f32> {
        let c = &self.cfg;
        let h = c.hidden;
        let l = layer.idx;
        let w = &layer.moe;
        self.store.set_layer(l);
        let mut routes = self.route(w, x, t);
        {
            let mut u: Vec<usize> = routes.iter().flat_map(|r| r.iter().map(|x| x.0)).collect();
            u.sort_unstable();
            u.dedup();
            self.store.cancel_unselected(l, &u);
            let mut st = self.stats.lock();
            st.uniq_experts += u.len() as u64;
            st.moe_tokens += t as u64;
        }
        // predictor accuracy against the router's own choice (before any miss policy)
        if self.opts.measure_prefetch || (self.opts.prefetch && !self.store.is_mmap()) {
            let mut pa = self.pred.lock();
            for (ti, r) in routes.iter().enumerate() {
                let e: Vec<usize> = r.iter().map(|x| x.0).collect();
                pa.check(l, ti, &e);
            }
        }
        let policy = *self.policy.lock();
        let apply_policy = policy != MissPolicy::Exact && !self.store.is_mmap();
        if apply_policy {
            // decide on misses BEFORE queueing reads (otherwise everything becomes resident)
            let logits = self.mm(&w.router, x, t);
            let mut st = self.stats.lock();
            for (ti, r) in routes.iter_mut().enumerate() {
                let chosen: Vec<usize> = r.iter().map(|x| x.0).collect();
                let mut changed = false;
                let mut keep: Vec<(usize, f32)> = Vec::new();
                for &(e, wt) in r.iter() {
                    if self.store.is_cached(l, e) {
                        keep.push((e, wt));
                        continue;
                    }
                    match policy {
                        MissPolicy::Substitute => {
                            let lg = &logits[ti * c.n_expert..(ti + 1) * c.n_expert];
                            let order = cpu::topk(lg, c.n_expert);
                            if let Some(&alt) = order.iter().find(|&&a| !chosen.contains(&a) && !keep.iter().any(|k| k.0 == a) && self.store.is_cached(l, a)) {
                                keep.push((alt, wt));
                                st.substitutions += 1;
                                changed = true;
                            } else {
                                keep.push((e, wt));
                            }
                        }
                        MissPolicy::DropLow => {
                            if wt < self.opts.drop_thresh {
                                st.drops += 1;
                                changed = true;
                            } else {
                                keep.push((e, wt));
                            }
                        }
                        MissPolicy::Exact => keep.push((e, wt)),
                    }
                }
                if changed {
                    let s: f32 = keep.iter().map(|k| k.1).sum();
                    for k in keep.iter_mut() {
                        k.1 /= s;
                    }
                    *r = keep;
                }
            }
        }
        // MTP verify restricted to resident experts: cut before the first draft token needing I/O (exact:
        // fewer drafts are verified; `forward` restores the earlier layers' state for the shorter batch)
        let t_full = t;
        let mut t = t;
        if t > 1 && self.allow_trunc.load(std::sync::atomic::Ordering::Relaxed) && !self.store.is_mmap() {
            if let Some(nt) = (1..t).find(|&ti| routes[ti].iter().any(|&(e, _)| !self.store.is_resident_or_loading(l, e))) {
                routes.truncate(nt);
                *self.trunc.lock() = Some(nt);
                let mut st = self.stats.lock();
                st.trunc_batches += 1;
                st.trunc_dropped += (t - nt) as u64;
                t = nt;
            }
        }
        let x = &x[..t * h];
        // demand: queue all selected experts first so the IO workers read them in parallel
        if !self.store.is_mmap() {
            let all: Vec<usize> = routes.iter().flat_map(|r| r.iter().map(|x| x.0)).collect();
            let miss = self.store.count_not_ready(l, &all);
            let mut rs = self.stats.lock();
            rs.moe_layer_calls += 1;
            rs.moe_layer_zero_miss += (miss == 0) as u64;
            drop(rs);
            for r in &routes {
                let e: Vec<usize> = r.iter().map(|x| x.0).collect();
                self.store.demand(l, &e);
            }
        }
        self.predict_prefetch(l, x, t);
        if let Some(tr) = &self.opts.trace {
            for (ti, r) in routes.iter().enumerate() {
                tr.route(l, ti, r);
            }
        }
        self.stats.lock().routed += (t * c.n_used) as u64;
        let mut by_e: std::collections::BTreeMap<usize, Vec<(usize, f32)>> = Default::default();
        for (ti, r) in routes.iter().enumerate() {
            for &(e, wt) in r {
                by_e.entry(e).or_default().push((ti, wt));
            }
        }
        let experts: Vec<Arc<ExpertW>> = by_e.keys().map(|&e| self.store.get(l, e)).collect();
        if self.backend.is_some() {
            let mut jobs = Vec::with_capacity(t * (c.n_used + 1));
            for (ew, (&e, toks)) in experts.iter().zip(&by_e) {
                for &(ti, wt) in toks {
                    jobs.push(ExpertJob { token: ti as u32, layer: l as u16, expert: e as u16, weight: wt, gate: ew.gate.clone(), up: ew.up.clone(), down: ew.down.clone() });
                }
            }
            for ti in 0..t {
                let xt = &x[ti * h..(ti + 1) * h];
                let gate = cpu::sigmoid(xt.iter().zip(&w.sh_gate_inp).map(|(a, b)| a * b).sum());
                jobs.push(ExpertJob { token: ti as u32, layer: l as u16, expert: u16::MAX, weight: gate, gate: w.sh_gate.clone(), up: w.sh_up.clone(), down: w.sh_down.clone() });
            }
            let mut y = vec![0.0f32; t * h];
            match self.bk_moe(&jobs, x, &mut y) {
                Ok(()) => {
                    let mut st = self.stats.lock();
                    st.bk_moe += 1;
                    st.bk_syncs += 1;
                    drop(st);
                    y.resize(t_full * h, 0.0);
                    return y;
                }
                Err(crate::MobError::Unsupported(_)) => self.stats.lock().bk_fallback += 1,
                Err(e) => panic!("backend moe_experts layer {l}: {e}"),
            }
        }
        let gq = experts[0].gate.qtype;
        let acts = self.cpu.quantize_acts(gq, x, h);
        let inter = c.ff_exp;
        let mut gu: Vec<(Vec<f32>, Vec<f32>)> = by_e.values().map(|v| (vec![0.0; v.len() * inter], vec![0.0; v.len() * inter])).collect();
        let eacts: Vec<Vec<QAct>> = by_e.values().map(|v| v.iter().map(|&(ti, _)| acts[ti].clone()).collect()).collect();
        {
            let mut tasks: Vec<(QTensorView, &[QAct], &mut [f32])> = Vec::new();
            for ((ew, a), (g, u)) in experts.iter().zip(&eacts).zip(gu.iter_mut()) {
                tasks.push((ew.gate.view().unwrap(), a, g));
                tasks.push((ew.up.view().unwrap(), a, u));
            }
            self.cpu.matmul_many(&mut tasks);
        }
        let dq = experts[0].down.qtype;
        let hacts: Vec<Vec<QAct>> = gu
            .iter()
            .map(|(g, u)| {
                let n = g.len() / inter;
                (0..n)
                    .map(|i| {
                        let hv: Vec<f32> = (0..inter).map(|j| cpu::silu(g[i * inter + j]) * u[i * inter + j]).collect();
                        self.cpu.quantize_acts(dq, &hv, inter).pop().unwrap()
                    })
                    .collect()
            })
            .collect();
        let mut downs: Vec<Vec<f32>> = by_e.values().map(|v| vec![0.0; v.len() * h]).collect();
        {
            let mut tasks: Vec<(QTensorView, &[QAct], &mut [f32])> = Vec::new();
            for ((ew, a), d) in experts.iter().zip(&hacts).zip(downs.iter_mut()) {
                tasks.push((ew.down.view().unwrap(), a, d));
            }
            self.cpu.matmul_many(&mut tasks);
        }
        let mut y = vec![0.0f32; t * h];
        for (toks, d) in by_e.values().zip(&downs) {
            for (k, &(ti, wt)) in toks.iter().enumerate() {
                let yt = &mut y[ti * h..(ti + 1) * h];
                let dk = &d[k * h..(k + 1) * h];
                for i in 0..h {
                    yt[i] += wt * dk[i];
                }
            }
        }
        drop(experts);
        // shared expert with sigmoid gate
        let mut pr = self.mm_many(&[&w.sh_gate, &w.sh_up], x, t).into_iter();
        let (sg, su) = (pr.next().unwrap(), pr.next().unwrap());
        let ff = c.ff_sh;
        let hs: Vec<f32> = (0..t * ff).map(|i| cpu::silu(sg[i]) * su[i]).collect();
        let sd = self.mm(&w.sh_down, &hs, t);
        for ti in 0..t {
            let xt = &x[ti * h..(ti + 1) * h];
            let gate = cpu::sigmoid(xt.iter().zip(&w.sh_gate_inp).map(|(a, b)| a * b).sum());
            for i in 0..h {
                y[ti * h + i] += gate * sd[ti * h + i];
            }
        }
        // rows of tokens cut by `mtp_resident` stay zero (they are dropped by `forward`)
        y.resize(t_full * h, 0.0);
        y
    }

    #[allow(clippy::too_many_arguments)]
    fn layer_forward(&self, layer: &Layer, xs: &mut [f32], toks: Option<&[u32]>, t: usize, pos0: usize, st: &mut State, ckpt: bool) {
        let l = layer.idx;
        let tm = std::time::Instant::now;
        if let (Some(p), Some(toks)) = (&layer.ple, toks) {
            let t0 = tm();
            self.ple_forward(p, xs, toks, st, ckpt);
            self.stats.lock().t_ple += t0.elapsed().as_secs_f64();
        }
        let t0 = tm();
        let (mixed, inj) = self.hc_pre(&layer.hc_attn, xs, t);
        let t1 = tm();
        let a = if let Some(dn) = &layer.dn {
            self.deltanet(l, dn, &mixed, t, st, ckpt)
        } else {
            let kv = st.kv[l].as_mut().unwrap();
            self.attention(l, layer.attn.as_ref().unwrap(), &mixed, t, pos0, kv)
        };
        let t2 = tm();
        self.hc_inject(xs, &a, &inj, t);
        let (mixed, inj) = self.hc_pre(&layer.hc_ffn, xs, t);
        let t3 = tm();
        let m = self.moe(layer, &mixed, t);
        let t4 = tm();
        self.hc_inject(xs, &m, &inj, t);
        let mut s = self.stats.lock();
        s.t_hc += (t1 - t0).as_secs_f64() + (t3 - t2).as_secs_f64();
        if layer.dn.is_some() {
            s.t_dn += (t2 - t1).as_secs_f64();
        } else {
            s.t_attn += (t2 - t1).as_secs_f64();
        }
        s.t_moe += (t4 - t3).as_secs_f64();
    }

    /// Draft lm_head = rows `[0, n)` of `output` (a zero-copy prefix view; low BPE ids ~ frequent tokens).
    /// Drafts can then only propose ids < n; verification stays exact with the full head.
    pub fn set_draft_vocab(&mut self, n: usize) {
        let o = &self.output;
        let n = n.min(o.shape[0]);
        if let crate::backend::WeightData::Host(h) = &o.data {
            let len = o.qtype.row_bytes(o.shape[1]) * n;
            let hb = unsafe { HostBytes::from_raw(h.owner().clone(), h.bytes().as_ptr(), len) };
            self.draft_out = Some(WeightRef::host("output.draft", o.qtype, [n, o.shape[1]], hb));
        }
    }

    fn head(&self, hc: &Hc, xs: &[f32], rows: &[usize]) -> Vec<f32> {
        self.head_with(hc, xs, rows, &self.output)
    }

    fn head_with(&self, hc: &Hc, xs: &[f32], rows: &[usize], out: &WeightRef) -> Vec<f32> {
        let sh = self.cfg.hc * self.cfg.hidden;
        let mut sel = Vec::with_capacity(rows.len() * sh);
        for &r in rows {
            sel.extend_from_slice(&xs[r * sh..(r + 1) * sh]);
        }
        let (mixed, _) = self.hc_pre(hc, &sel, rows.len());
        self.mm(out, &mixed, rows.len())
    }

    /// Forward `toks` at positions `st.pos..`. `all_logits`: logits for every token (verify) or only the last.
    /// `ckpt`: keep per-token recurrent-state checkpoints so [`Self::rollback`] can drop trailing tokens.
    pub fn forward(&self, st: &mut State, toks: &[u32], all_logits: bool, ckpt: bool) -> Output {
        let o = self.forward_any(st, toks, all_logits, ckpt);
        if self.backend.is_some() {
            self.release_backend_copies();
        }
        o
    }

    fn forward_any(&self, st: &mut State, toks: &[u32], all_logits: bool, ckpt: bool) -> Output {
        if self.resident_ok() {
            return self.forward_resident(st, toks, all_logits, ckpt);
        }
        let c = &self.cfg;
        let t = toks.len();
        let sh = c.hc * c.hidden;
        if let Some(tr) = &self.opts.trace {
            tr.forward(st.step, st.pos, t);
        }
        st.step += 1;
        let ckpt = ckpt && t > 1;
        st.ckpt_n = 0;
        if ckpt {
            let nl = st.dn_conv.len();
            if st.ckpt.len() < t - 1 {
                st.ckpt.resize_with(t - 1, || Ckpt { dn_conv: vec![Vec::new(); nl], dn_s: vec![Vec::new(); nl], ple_hist: Vec::new(), ple_conv: Vec::new() });
            }
            st.ckpt_n = t - 1;
        }
        let mut xs = vec![0.0f32; t * sh];
        let mut e = vec![0.0f32; c.hidden];
        for (ti, &tok) in toks.iter().enumerate() {
            self.embed(tok, &mut e);
            for k in 0..c.hc {
                xs[ti * sh + k * c.hidden..ti * sh + (k + 1) * c.hidden].copy_from_slice(&e);
            }
        }
        let pos0 = st.pos;
        self.store.set_layer(0);
        self.allow_trunc.store(ckpt && self.opts.mtp_resident, std::sync::atomic::Ordering::Relaxed);
        *self.trunc.lock() = None;
        let mut t = t;
        for l in 0..c.n_layer {
            self.layer_forward(&self.layers[l], &mut xs, Some(&toks[..t]), t, pos0, st, ckpt);
            if let Some(nt) = self.trunc.lock().take() {
                // the verify batch was cut at layer l: layers 0..=l processed t tokens -> restore their
                // recurrent state after nt tokens (checkpoint nt-1) and cut their KV; later layers see nt tokens
                for ll in 0..=l {
                    let ck = &st.ckpt[nt - 1];
                    if self.layers[ll].dn.is_some() {
                        st.dn_s[ll].clone_from(&ck.dn_s[ll]);
                        st.dn_conv[ll].clone_from(&ck.dn_conv[ll]);
                    } else if let Some(kv) = st.kv[ll].as_mut() {
                        kv.truncate(pos0 + nt);
                    }
                }
                if self.layers[..=l].iter().any(|ly| ly.ple.is_some()) {
                    let ck = &st.ckpt[nt - 1];
                    st.ple_hist.clone_from(&ck.ple_hist);
                    st.ple_conv.clone_from(&ck.ple_conv);
                }
                xs.truncate(nt * sh);
                t = nt;
            }
        }
        self.allow_trunc.store(false, std::sync::atomic::Ordering::Relaxed);
        if ckpt {
            st.ckpt_n = t - 1;
        }
        st.pos += t;
        st.last_hidden.copy_from_slice(&xs[(t - 1) * sh..t * sh]);
        let t0 = std::time::Instant::now();
        let rows: Vec<usize> = if all_logits { (0..t).collect() } else { vec![t - 1] };
        let logits = self.head(&self.out_hc, &xs, &rows);
        self.stats.lock().t_head += t0.elapsed().as_secs_f64();
        self.store.tick();
        Output { logits, hidden: xs }
    }

    /// Keep only the first `n_keep` tokens of the last `forward` batch (that forward must have used `ckpt`).
    pub fn rollback(&self, st: &mut State, batch_len: usize, n_keep: usize) {
        assert!(n_keep >= 1 && n_keep <= batch_len);
        if n_keep == batch_len {
            return;
        }
        if st.dev.is_some() {
            return self.rollback_resident(st, batch_len, n_keep);
        }
        assert!(n_keep - 1 < st.ckpt_n, "rollback without checkpoints");
        // swap the checkpoint buffers in (the old state buffers become reusable checkpoint storage)
        let State { ckpt, dn_conv, dn_s, ple_hist, ple_conv, .. } = st;
        let ck = &mut ckpt[n_keep - 1];
        for l in 0..dn_conv.len() {
            if !ck.dn_s[l].is_empty() {
                std::mem::swap(&mut dn_conv[l], &mut ck.dn_conv[l]);
                std::mem::swap(&mut dn_s[l], &mut ck.dn_s[l]);
            }
        }
        if !ck.ple_hist.is_empty() {
            std::mem::swap(ple_hist, &mut ck.ple_hist);
        }
        if !ck.ple_conv.is_empty() {
            std::mem::swap(ple_conv, &mut ck.ple_conv);
        }
        let new_pos = st.pos - (batch_len - n_keep);
        for l in 0..self.cfg.n_layer {
            if let Some(kv) = st.kv[l].as_mut() {
                kv.truncate(new_pos);
            }
        }
        st.pos = new_pos;
        st.ckpt_n = 0;
    }

    /// MTP block over pairs (hidden_i, next_tok_i) at positions `pos0..`; writes the MTP KV.
    /// Returns (logits of the last pair, output streams of every pair).
    pub fn mtp_forward(&self, st: &mut State, hidden: &[f32], next_toks: &[u32], pos0: usize) -> (Vec<f32>, Vec<f32>) {
        let c = &self.cfg;
        let m = self.mtp.as_ref().expect("model has no MTP block");
        let t = next_toks.len();
        let (s, h) = (c.hc, c.hidden);
        let sh = s * h;
        let ml = c.n_layer;
        if let Some(kv) = st.kv[ml].as_mut() {
            if kv.len > pos0 {
                kv.truncate(pos0);
            }
            assert_eq!(kv.len, pos0, "MTP KV gap: have {} need {}", kv.len, pos0);
        }
        // per stream input [norm_e(emb(tok)) ; norm_h(h)_s]; norm_h is ONE RMS over all hc*hidden dims
        let mut inp = vec![0.0f32; t * s * 2 * h];
        let mut e = vec![0.0f32; h];
        for ti in 0..t {
            self.embed(next_toks[ti], &mut e);
            cpu::rmsnorm_inplace(&mut e, &m.enorm, h, c.eps);
            let mut hn = hidden[ti * sh..(ti + 1) * sh].to_vec();
            cpu::rmsnorm_inplace(&mut hn, &m.hnorm, sh, c.eps);
            for k in 0..s {
                let o = (ti * s + k) * 2 * h;
                inp[o..o + h].copy_from_slice(&e);
                inp[o + h..o + 2 * h].copy_from_slice(&hn[k * h..(k + 1) * h]);
            }
        }
        let mut xs = self.mm(&m.eh, &inp, t * s);
        self.layer_forward(&self.layers[ml], &mut xs, None, t, pos0, st, false);
        st.mtp_pos = pos0 + t;
        let logits = self.head_with(&m.head, &xs, &[t - 1], self.draft_out.as_ref().unwrap_or(&self.output));
        (logits, xs)
    }

    /// Teacher-forced MTP scoring (parity): pairs (hidden_t, tok_{t+1}) at positions pos0.., logits for every row.
    pub fn mtp_score(&self, st: &mut State, hidden: &[f32], next_toks: &[u32], pos0: usize) -> Vec<f32> {
        let (_, xs) = self.mtp_forward(st, hidden, next_toks, pos0);
        let m = self.mtp.as_ref().unwrap();
        let rows: Vec<usize> = (0..next_toks.len()).collect();
        self.head(&m.head, &xs, &rows)
    }

    pub fn argmax(v: &[f32]) -> u32 {
        let mut b = 0;
        for i in 1..v.len() {
            if v[i] > v[b] {
                b = i;
            }
        }
        b as u32
    }

    pub fn mem_report(&self) -> String {
        let (rss, peak) = crate::mem::process_rss();
        format!("{} | process RSS={:.1}MB peak={:.1}MB", self.mem.report(), rss as f64 / 1e6, peak as f64 / 1e6)
    }
}
