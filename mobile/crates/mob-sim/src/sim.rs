//! Trace-driven decode timeline + analytic prefill.
//!
//! One forward pass (decode token, or MTP verify of 1+k rows) walks the layers in order on a single compute
//! timeline; flash is a separate queue (`flash.rs`). Per layer:
//!   1. issue prefetches for layer L+d (router/MTP-driven predictor with accuracy `prefetch_acc`; wrong guesses
//!      cost bandwidth and cache space) and the streamed slice of dense weights for layer L+2;
//!   2. dense + recurrent-state + attention/KV bytes at `bw = mem_bw × bw_eff` (attention × attn_eff);
//!      FLOP-bound check `2·params·rows / tflops` for multi-row verify;
//!   3. experts: union over rows; cache hit → RAM bytes; in-flight prefetch → wait for it; miss → demand read
//!      (or substitution when that lever is on); expert compute overlaps with arrivals;
//!   4. fixed per-layer + per-MoE-layer overhead (calibrated).
//! After the layers: lm_head; then k MTP draft steps (MTP layer + draft head) for the next pass.
use crate::budget::{Split, GB};
use crate::cache::{ExpertCache, Policy};
use crate::device::Device;
use crate::flash::FlashQueue;
use crate::model::ModelSpec;
use crate::trace::Trace;
use serde::Serialize;
use std::collections::{HashMap, VecDeque};

#[derive(Clone, Debug, Serialize)]
pub struct SimCfg {
    pub policy: Policy,
    pub ctx: usize,
    /// bytes per KV element: 2 f16, 1.03 fp8/int8 (+scales), 0.53 int4 (+scales)
    pub kv_elem_bytes: f64,
    /// override indexer key bytes/elem (lever: q4 indexer keys = 0.53)
    pub idx_bytes: Option<f64>,
    /// DeltaNet state size multiplier (lever: bf16 state = 0.5)
    pub state_scale: f64,
    pub mtp_k: usize,
    /// conditional acceptance per draft position
    pub accept: Vec<f64>,
    /// lever: pruned/low-rank draft lm_head bytes (None = full lm_head every draft)
    pub draft_head_bytes: Option<u64>,
    /// lever: expert-miss substitution (never wait for flash on a miss; quality cost from MA)
    pub substitute: bool,
    pub prefetch_acc: f64,
    pub prefetch_depth: usize,
    /// flash requests per expert (3 = GGUF gate/up/down tensors separately; 1 = repacked contiguous)
    pub reads_per_expert: usize,
    /// fraction of the QSA-selected KV that changes per step and is not in the hot window
    pub kv_churn: f64,
    pub sustained: bool,
    pub warmup: usize,
    pub ram_usable_gb: Option<f64>,
    pub dense_resident_frac: Option<f64>,
    pub kv_hot_gb: Option<f64>,
    pub engram_cache_mb: f64,
    pub embed_cache_mb: f64,
    pub min_expert_cache_gb: f64,
    pub unit: Option<String>,
    pub all_resident: bool,
    pub seed: u64,
    /// cap on simulated tokens (after warm-up)
    pub max_tokens: usize,
    /// override the expert-cache size from the budget split (constrained-emulation comparison)
    pub expert_cache_gb: Option<f64>,
}

impl Default for SimCfg {
    fn default() -> Self {
        SimCfg {
            policy: Policy::LfuDecay(0.98),
            ctx: 4096,
            kv_elem_bytes: 1.03,
            idx_bytes: None,
            state_scale: 1.0,
            mtp_k: 0,
            accept: vec![0.75, 0.64, 0.62],
            draft_head_bytes: None,
            substitute: false,
            prefetch_acc: 0.6,
            prefetch_depth: 1,
            reads_per_expert: 1,
            kv_churn: 0.10,
            sustained: false,
            warmup: 300,
            ram_usable_gb: None,
            dense_resident_frac: None,
            kv_hot_gb: None,
            engram_cache_mb: 128.0,
            embed_cache_mb: 32.0,
            min_expert_cache_gb: 1.0,
            unit: None,
            all_resident: false,
            seed: 1,
            max_tokens: usize::MAX,
            expert_cache_gb: None,
        }
    }
}

#[derive(Clone, Debug, Serialize, Default)]
pub struct Breakdown {
    pub dense_ms: f64,
    pub experts_ram_ms: f64,
    pub attn_kv_ms: f64,
    pub state_ms: f64,
    pub lm_head_ms: f64,
    pub overhead_ms: f64,
    pub mtp_draft_ms: f64,
    pub flash_stall_ms: f64,
}

#[derive(Clone, Debug, Serialize, Default)]
pub struct FlashBytes {
    pub expert_demand: f64,
    pub expert_prefetch: f64,
    pub dense_stream: f64,
    pub kv_cold: f64,
    pub engram: f64,
    pub embed: f64,
}

#[derive(Clone, Debug, Serialize, Default)]
pub struct SimResult {
    pub device: String,
    pub model: String,
    pub tok_s: f64,
    pub ms_per_token: f64,
    pub tokens: usize,
    pub passes: usize,
    pub tokens_per_pass: f64,
    /// per generated token, ms
    pub breakdown: Breakdown,
    /// per generated token, MB
    pub flash_mb: FlashBytes,
    pub flash_gb_per_token: f64,
    pub flash_util: f64,
    pub hit_rate: f64,
    pub prefetch_hit_rate: f64,
    pub late_prefetch_rate: f64,
    pub miss_rate: f64,
    pub substituted_rate: f64,
    pub engram_hit_rate: f64,
    pub ram_gb_per_token: f64,
    pub split: Split,
    pub prefill_tok_s: f64,
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    fn f(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// small LRU set over u64 keys (n-gram / embedding row caches)
struct LruSet {
    cap: usize,
    map: HashMap<u64, u64>,
    q: VecDeque<(u64, u64)>,
    clock: u64,
}
impl LruSet {
    fn new(cap: usize) -> Self {
        LruSet { cap, map: HashMap::new(), q: VecDeque::new(), clock: 0 }
    }
    fn access(&mut self, k: u64) -> bool {
        self.clock += 1;
        let hit = self.map.contains_key(&k);
        self.map.insert(k, self.clock);
        self.q.push_back((k, self.clock));
        while self.map.len() > self.cap {
            if let Some((k0, c0)) = self.q.pop_front() {
                if self.map.get(&k0) == Some(&c0) {
                    self.map.remove(&k0);
                }
            } else {
                break;
            }
        }
        if self.q.len() > 4 * self.cap + 1024 {
            let m = &self.map;
            self.q.retain(|(k, c)| m.get(k) == Some(c));
        }
        hit
    }
}

fn hash3(a: u64, b: u64, c: u64) -> u64 {
    let mut r = Rng(a.wrapping_mul(0x100000001B3) ^ b.rotate_left(21) ^ c.rotate_left(42));
    r.next()
}

pub fn run(dev: &Device, m: &ModelSpec, trace: Option<&Trace>, cfg: &SimCfg) -> anyhow::Result<SimResult> {
    let mut split = Split::compute(dev, m, cfg);
    if let Some(g) = cfg.expert_cache_gb {
        split.expert_cache = (g * GB) as u64;
    }
    let unit = dev.unit(cfg.unit.as_deref().unwrap_or(&dev.decode_unit)).clone();
    let thermal = if cfg.sustained { dev.sustained_factor } else { 1.0 };
    let bw = dev.mem_bw_gbps * 1e9 * unit.bw_eff * thermal;
    let bw_attn = bw * unit.attn_eff;
    let flops = unit.tflops_eff * 1e12 * thermal;
    let mut fq = FlashQueue::new(&dev.flash, if cfg.sustained { dev.sustained_flash_factor } else { 1.0 });
    let nl = m.n_layers;
    let ne = m.n_experts.max(1);
    let k = m.top_k;
    let is_moe = m.n_experts > 0;

    // synthetic single-token sequence for dense models / no trace
    let synth;
    let toks: &Vec<crate::trace::Tok> = match trace {
        Some(t) => &t.decode,
        None => {
            anyhow::ensure!(!is_moe || cfg.all_resident, "MoE model needs a routing trace unless all_resident");
            synth = (0..(cfg.warmup + 400).min(cfg.warmup.saturating_add(cfg.max_tokens)))
                .map(|i| crate::trace::Tok { id: (i * 7919 % 50000) as u32, routing: vec![(0..k as u16).collect(); nl] })
                .collect::<Vec<_>>();
            &synth
        }
    };
    let ntok = toks.len();
    anyhow::ensure!(ntok > cfg.warmup + 50, "trace too short ({ntok} tokens) for warm-up {}", cfg.warmup);

    // expert cache over main layers + MTP layer (index nl)
    let mut sizes: Vec<u64> = (0..nl).map(|l| m.expert_bytes.get(l).copied().unwrap_or(0)).collect();
    sizes.push(m.mtp.as_ref().map(|x| x.expert_bytes).unwrap_or(0));
    let mut cache = ExpertCache::new(cfg.policy, if cfg.all_resident { u64::MAX / 4 } else { split.expert_cache }, ne, sizes.clone());
    let mtp_layer_proxy = nl - 1; // MTP routing proxy: layer-39 routing of the same token (no MTP routing recorded)
    let route = |i: usize, l: usize| -> &Vec<u16> {
        if l == nl { &toks[i].routing[mtp_layer_proxy] } else { &toks[i].routing[l] }
    };
    // Belady future: time = token_index * (nl+1) + layer
    if cfg.policy == Policy::Belady {
        let mut acc = Vec::with_capacity(ntok * (nl + 1) * k);
        for i in 0..ntok {
            for l in 0..=nl {
                for &e in route(i, l) {
                    acc.push(((i * (nl + 1) + l) as u64, cache.key(l, e)));
                }
            }
        }
        cache.set_future(&acc);
    }
    if cfg.policy == Policy::Static {
        // hot set from warm-up counts
        let mut cnt: HashMap<u32, u64> = HashMap::new();
        for i in 0..cfg.warmup {
            for l in 0..=nl {
                for &e in route(i, l) {
                    *cnt.entry(cache.key(l, e)).or_default() += 1;
                }
            }
        }
        let mut v: Vec<_> = cnt.into_iter().collect();
        v.sort_by(|a, b| b.1.cmp(&a.1));
        for (key, _) in v {
            cache.insert(key, &[]);
        }
    }
    if cfg.all_resident {
        for l in 0..=nl {
            for e in 0..ne {
                let key = cache.key(l, e as u16);
                cache.insert(key, &[]);
            }
        }
    }

    let eng = m.engram.as_ref();
    let mut eng_cache = LruSet::new(eng.map(|e| (split.engram_cache / e.row_bytes.max(1)) as usize / 8).unwrap_or(0).max(1));
    let mut emb_cache = LruSet::new((split.embed_cache / m.embed_row_bytes.max(1)) as usize);
    let mut rng = Rng(cfg.seed);
    let ctx = cfg.ctx as f64;
    let idx_b = cfg.idx_bytes.unwrap_or(m.attn.idx_bytes);
    let kv_tok_layer = m.attn.kv_elems_per_token as f64 * cfg.kv_elem_bytes;
    let sel_tokens = m.attn.sparse_budget.map(|b| (b as f64).min(ctx)).unwrap_or(ctx);
    // fraction of the selected KV that must come from flash each step
    let kv_cold_frac = if split.kv_hot >= split.kv_total { 0.0 } else { cfg.kv_churn };
    let dense_stream_frac = if m.dense_total() == 0 { 0.0 } else { split.dense_streamed_per_token as f64 / m.dense_total() as f64 };
    let state_per_layer = if m.state_layers.is_empty() { 0.0 } else { m.state_bytes as f64 * cfg.state_scale / m.state_layers.len() as f64 };
    let is_attn: Vec<bool> = (0..nl).map(|l| m.attn.layers.contains(&l)).collect();
    let is_state: Vec<bool> = (0..nl).map(|l| m.state_layers.contains(&l)).collect();
    let params_of = |bytes: f64| bytes * 8.0 / m.bpw;
    let draft_head = cfg.draft_head_bytes.unwrap_or(m.lm_head_bytes) as f64;

    let mut t = 0.0f64;
    let mut i = 0usize;
    let mut bd = Breakdown::default();
    let mut fb = FlashBytes::default();
    let (mut hits, mut pf_hits, mut late, mut misses, mut subst, mut lookups) = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
    let (mut eh, mut el) = (0u64, 0u64);
    let mut ram_bytes = 0.0f64;
    let mut counted_tokens = 0usize;
    let mut passes = 0usize;
    let mut t_start = 0.0;
    let mut flash_busy_start = 0.0;
    let mut measuring = false;
    // inflight prefetch: key -> tag
    let mut inflight: HashMap<u32, u64> = HashMap::new();
    let mut tag_ctr: u64 = 0;
    let kmax = cfg.mtp_k;
    let end = ntok.saturating_sub(kmax + 2);

    while i < end {
        if !measuring && i >= cfg.warmup {
            measuring = true;
            t_start = t;
            flash_busy_start = fq.busy_time;
            fb = FlashBytes::default();
            bd = Breakdown::default();
            (hits, pf_hits, late, misses, subst, lookups, eh, el) = (0, 0, 0, 0, 0, 0, 0, 0);
            ram_bytes = 0.0;
        }
        if measuring && counted_tokens >= cfg.max_tokens {
            break;
        }
        // acceptance for this pass (decided up front; deterministic RNG)
        let mut acc_n = 0;
        for j in 0..kmax {
            if rng.f() < cfg.accept.get(j).copied().unwrap_or(0.5) {
                acc_n += 1;
            } else {
                break;
            }
        }
        let rows: Vec<usize> = (i..=i + kmax).collect();
        let nrows = rows.len() as f64;
        let next_i = i + 1 + acc_n;
        let t_pass0 = t;
        let mut comp = Breakdown::default();

        // --- early reads: embedding rows + engram rows (known as soon as the tokens are known)
        let mut emb_avail = t;
        for &r in &rows {
            if !emb_cache.access(toks[r].id as u64) {
                emb_avail = emb_avail.max(fq.demand(t, 4096));
                fb.embed += 4096.0;
            }
        }
        let mut eng_avail = t;
        if let Some(e) = eng {
            for &r in &rows {
                let a = toks[r].id as u64;
                let b = if r >= 1 { toks[r - 1].id as u64 } else { 0 };
                let c = if r >= 2 { toks[r - 2].id as u64 } else { 0 };
                for (ord, key) in [(2u64, hash3(b, a, 1 << 40)), (3u64, hash3(c, b, a))] {
                    let _ = ord;
                    el += 8;
                    if eng_cache.access(key) {
                        eh += 8;
                    } else {
                        // 8 heads → 8 random rows, one 4 KB page each
                        for _ in 0..(e.rows_per_token / 2) {
                            eng_avail = eng_avail.max(fq.demand(t, 4096));
                            fb.engram += 4096.0;
                        }
                    }
                }
            }
        }
        t = t.max(emb_avail);

        // dense-stream reads: issue layer 0,1 now; layer L+2 during layer L
        let mut dense_avail: Vec<f64> = vec![t; nl];
        let ds_bytes = |l: usize| (m.dense_bytes[l] as f64 * dense_stream_frac) as u64;
        let issue_dense = |l: usize, now: f64, fq: &mut FlashQueue, fb: &mut FlashBytes, dense_avail: &mut Vec<f64>| {
            let b = ds_bytes(l);
            if b > 0 {
                // stream in 1 MB requests
                let nreq = (b / (1 << 20)).max(1);
                let mut av = now;
                for _ in 0..nreq {
                    av = fq.prefetch(now, b / nreq, u64::MAX);
                }
                dense_avail[l] = av;
                fb.dense_stream += b as f64;
            }
        };
        if dense_stream_frac > 0.0 {
            for l in 0..2.min(nl) {
                issue_dense(l, t, &mut fq, &mut fb, &mut dense_avail);
            }
        }

        for l in 0..nl {
            cache.set_time((i * (nl + 1) + l) as u64);
            // union of experts over rows
            let mut set: Vec<u32> = Vec::with_capacity(k * rows.len());
            if is_moe {
                for &r in &rows {
                    for &e in route(r, l) {
                        let key = cache.key(l, e);
                        if !set.contains(&key) {
                            set.push(key);
                        }
                    }
                }
            }
            // 1. prefetch for layer l+d (wrap to next pass's first rows)
            if is_moe && cfg.prefetch_acc > 0.0 && !cfg.all_resident {
                let tl = l + cfg.prefetch_depth;
                let (tgt_layer, tgt_rows): (usize, Vec<usize>) =
                    if tl < nl { (tl, rows.clone()) } else { (tl - nl, (next_i..=next_i + kmax).filter(|&x| x < ntok).collect()) };
                let mut truth: Vec<u16> = Vec::new();
                for &r in &tgt_rows {
                    for &e in route(r, tgt_layer) {
                        if !truth.contains(&e) {
                            truth.push(e);
                        }
                    }
                }
                let mut pred: Vec<u16> = Vec::new();
                let mut wrong = 0;
                for &e in &truth {
                    if rng.f() < cfg.prefetch_acc { pred.push(e) } else { wrong += 1 }
                }
                for _ in 0..wrong {
                    let e = (rng.next() % ne as u64) as u16;
                    if !truth.contains(&e) && !pred.contains(&e) {
                        pred.push(e);
                    }
                }
                for e in pred {
                    let key = cache.key(tgt_layer, e);
                    if cache.contains(key) || inflight.contains_key(&key) {
                        continue;
                    }
                    let b = sizes[tgt_layer];
                    tag_ctr += 1;
                    let tag = tag_ctr;
                    for _ in 0..cfg.reads_per_expert {
                        fq.prefetch(t, b / cfg.reads_per_expert as u64, tag);
                    }
                    fb.expert_prefetch += b as f64;
                    inflight.insert(key, tag);
                    cache.insert(key, &set);
                }
            }
            if dense_stream_frac > 0.0 && l + 2 < nl {
                issue_dense(l + 2, t, &mut fq, &mut fb, &mut dense_avail);
            }
            // 2. dense / state / attention
            let db = m.dense_bytes[l] as f64;
            let c_dense = (db / bw).max(2.0 * params_of(db) * nrows / flops);
            let c_state = if is_state[l] { 2.0 * state_per_layer / bw } else { 0.0 };
            let mut c_attn = 0.0;
            let mut kv_avail = t;
            if is_attn[l] {
                let idx_scan = ctx * m.attn.idx_elems_per_token * idx_b;
                let selb = sel_tokens * kv_tok_layer * (1.0 + 0.15 * (nrows - 1.0));
                c_attn = (idx_scan + selb) / bw_attn;
                ram_bytes += idx_scan + selb;
                if kv_cold_frac > 0.0 {
                    let cb = (sel_tokens * kv_tok_layer * kv_cold_frac) as u64;
                    let nreq = (cb / 65536).max(1);
                    for _ in 0..nreq {
                        kv_avail = kv_avail.max(fq.demand(t, cb / nreq));
                    }
                    fb.kv_cold += cb as f64;
                }
            }
            ram_bytes += db + if is_state[l] { 2.0 * state_per_layer } else { 0.0 };
            let mut t1 = t.max(dense_avail[l]).max(kv_avail);
            if eng.map(|e| e.layer == l).unwrap_or(false) {
                t1 = t1.max(eng_avail);
            }
            t1 += c_dense + c_state + c_attn;
            comp.dense_ms += c_dense;
            comp.state_ms += c_state;
            comp.attn_kv_ms += c_attn;
            // 3. experts
            let mut hit_bytes = 0.0;
            let mut last_arrival = 0.0f64;
            let mut last_size = 0.0;
            for &key in &set {
                lookups += 1;
                let b = cache.size(key) as f64;
                cache.touch(key);
                if let Some(tag) = inflight.get(&key).copied() {
                    let av = fq.avail_of(tag).unwrap_or(0.0);
                    if av <= t1 {
                        pf_hits += 1;
                        hit_bytes += b;
                        inflight.remove(&key);
                        cache.insert(key, &set);
                        continue;
                    }
                    if cfg.substitute {
                        // substitute = compute with the next-best *cached* expert: costs the same RAM bytes
                        subst += 1;
                        hit_bytes += b;
                        continue;
                    }
                    late += 1;
                    inflight.remove(&key);
                    if av > last_arrival {
                        last_arrival = av;
                        last_size = b;
                    }
                    hit_bytes += 0.0;
                    ram_bytes += b;
                    continue;
                }
                if cache.contains(key) {
                    hits += 1;
                    hit_bytes += b;
                    continue;
                }
                misses += 1;
                if cfg.substitute {
                    subst += 1;
                    hit_bytes += b; // the substitute (a cached expert) is read from RAM
                    // fetch in background so the cache keeps learning
                    tag_ctr += 1;
                    fq.prefetch(t1, b as u64, tag_ctr);
                    inflight.insert(key, tag_ctr);
                    fb.expert_demand += b;
                    cache.insert(key, &set);
                    continue;
                }
                let mut av = t1;
                for _ in 0..cfg.reads_per_expert {
                    av = av.max(fq.demand(t1, b as u64 / cfg.reads_per_expert as u64));
                }
                fb.expert_demand += b;
                ram_bytes += b;
                cache.insert(key, &set);
                if av > last_arrival {
                    last_arrival = av;
                    last_size = b;
                }
            }
            ram_bytes += hit_bytes;
            let c_hits = (hit_bytes / bw).max(2.0 * params_of(hit_bytes) * nrows / (flops * set.len().max(1) as f64 / k as f64).max(1.0));
            comp.experts_ram_ms += c_hits;
            let mut t2 = t1 + c_hits;
            if last_arrival > 0.0 {
                let c_last = last_size / bw;
                t2 = t2.max(last_arrival + c_last);
            }
            let ovh = unit.layer_overhead_us * 1e-6 + if is_moe { unit.moe_overhead_us * 1e-6 } else { 0.0 };
            comp.overhead_ms += ovh;
            t = t2 + ovh;
        }
        // lm_head (+ embeddings of the hc output mixer are inside lm_head_bytes)
        let c_head = m.lm_head_bytes as f64 / bw;
        comp.lm_head_ms += c_head;
        ram_bytes += m.lm_head_bytes as f64;
        t += c_head;

        // MTP drafts for the next pass
        if kmax > 0 {
            let mt = m.mtp.as_ref().expect("mtp spec");
            let t_d0 = t;
            for j in 0..kmax {
                let r = (next_i + j).min(ntok - 1);
                let mut tt = t + mt.dense_bytes as f64 / bw + draft_head / bw + unit.layer_overhead_us * 1e-6 + unit.moe_overhead_us * 1e-6;
                ram_bytes += mt.dense_bytes as f64 + draft_head;
                // MTP attention: one QSA layer
                tt += (ctx * m.attn.idx_elems_per_token * idx_b + sel_tokens * kv_tok_layer) / bw_attn;
                let mut arr = 0.0f64;
                let mut set = Vec::new();
                for &e in route(r, nl) {
                    set.push(cache.key(nl, e));
                }
                for &key in &set {
                    cache.touch(key);
                    lookups += 1;
                    let b = cache.size(key) as f64;
                    if cache.contains(key) && !inflight.contains_key(&key) {
                        hits += 1;
                        tt += b / bw;
                    } else if cfg.substitute {
                        subst += 1;
                        misses += 1;
                        tt += b / bw;
                    } else {
                        misses += 1;
                        arr = arr.max(fq.demand(t, b as u64));
                        fb.expert_demand += b;
                        inflight.remove(&key);
                        cache.insert(key, &set);
                        tt += b / bw;
                    }
                    ram_bytes += b;
                }
                t = tt.max(arr);
            }
            comp.mtp_draft_ms += t - t_d0;
        }
        cache.tick_token();
        let produced = 1 + acc_n;
        if measuring {
            counted_tokens += produced;
            passes += 1;
            bd.dense_ms += comp.dense_ms;
            bd.state_ms += comp.state_ms;
            bd.attn_kv_ms += comp.attn_kv_ms;
            bd.experts_ram_ms += comp.experts_ram_ms;
            bd.overhead_ms += comp.overhead_ms;
            bd.lm_head_ms += comp.lm_head_ms;
            bd.mtp_draft_ms += comp.mtp_draft_ms;
            let compute = comp.dense_ms + comp.state_ms + comp.attn_kv_ms + comp.experts_ram_ms + comp.overhead_ms + comp.lm_head_ms + comp.mtp_draft_ms;
            bd.flash_stall_ms += ((t - t_pass0) - compute).max(0.0);
        }
        i = next_i;
    }
    let total = t - t_start;
    let n = counted_tokens.max(1) as f64;
    let per = |x: f64| x / n * 1e3;
    let bd = Breakdown {
        dense_ms: per(bd.dense_ms),
        experts_ram_ms: per(bd.experts_ram_ms),
        attn_kv_ms: per(bd.attn_kv_ms),
        state_ms: per(bd.state_ms),
        lm_head_ms: per(bd.lm_head_ms),
        overhead_ms: per(bd.overhead_ms),
        mtp_draft_ms: per(bd.mtp_draft_ms),
        flash_stall_ms: per(bd.flash_stall_ms),
    };
    let mb = |x: f64| x / n / 1e6;
    let fbm = FlashBytes {
        expert_demand: mb(fb.expert_demand),
        expert_prefetch: mb(fb.expert_prefetch),
        dense_stream: mb(fb.dense_stream),
        kv_cold: mb(fb.kv_cold),
        engram: mb(fb.engram),
        embed: mb(fb.embed),
    };
    let fl_total = fbm.expert_demand + fbm.expert_prefetch + fbm.dense_stream + fbm.kv_cold + fbm.engram + fbm.embed;
    let lk = lookups.max(1) as f64;
    let mut r = SimResult {
        device: dev.name.clone(),
        model: format!("{} {}", m.name, m.quant),
        tok_s: n / total,
        ms_per_token: total / n * 1e3,
        tokens: counted_tokens,
        passes,
        tokens_per_pass: n / passes.max(1) as f64,
        breakdown: bd,
        flash_mb: fbm,
        flash_gb_per_token: fl_total / 1e3,
        flash_util: (fq.busy_time - flash_busy_start) / total,
        hit_rate: hits as f64 / lk,
        prefetch_hit_rate: pf_hits as f64 / lk,
        late_prefetch_rate: late as f64 / lk,
        miss_rate: misses as f64 / lk,
        substituted_rate: subst as f64 / lk,
        engram_hit_rate: if el > 0 { eh as f64 / el as f64 } else { 0.0 },
        ram_gb_per_token: ram_bytes / n / GB,
        split,
        prefill_tok_s: 0.0,
    };
    r.prefill_tok_s = prefill(dev, m, &r.split, cfg, cfg.ctx.min(16384)).0;
    Ok(r)
}

/// Prefill throughput (tok/s) for a prompt of `len` tokens, chunked. Bound by max(compute, expert streaming,
/// dense weights from RAM/flash) per chunk. Returns (tok/s, compute_s, flash_s, ram_s) per chunk.
pub fn prefill(dev: &Device, m: &ModelSpec, split: &Split, cfg: &SimCfg, len: usize) -> (f64, f64, f64, f64) {
    let u = dev.prefill();
    let thermal = if cfg.sustained { dev.sustained_factor } else { 1.0 };
    let c = len.min(4096).max(1) as f64;
    let avg_ctx = (len as f64 / 2.0).max(c / 2.0);
    let sel = m.attn.sparse_budget.map(|b| (b as f64).min(avg_ctx)).unwrap_or(avg_ctx);
    let attn_flops = m.attn.layers.len() as f64 * 4.0 * m.attn_qdim as f64 * sel
        + m.attn.layers.len() as f64 * 2.0 * 4.0 * 128.0 * if m.attn.idx_elems_per_token > 0.0 { avg_ctx / 4.0 } else { 0.0 };
    let fl = c * (2.0 * m.active_params + attn_flops);
    let compute = fl / (u.tflops_eff * 1e12 * thermal);
    let bw = dev.mem_bw_gbps * 1e9 * u.bw_eff * thermal;
    let ram = m.dense_total() as f64 / bw + (m.active_expert_bytes() as f64 * c.min(32.0)) / bw;
    // experts touched by a chunk of c tokens: per expert P(touched) = 1-(1-k/E)^c (uniform approximation)
    let mut flash_bytes = split.dense_streamed_per_token as f64;
    if m.n_experts > 0 && !cfg.all_resident {
        let p = 1.0 - (1.0 - m.top_k as f64 / m.n_experts as f64).powf(c);
        let uncached = (m.experts_total() as f64 - split.expert_cache as f64).max(0.0);
        flash_bytes += uncached * p;
    }
    let fq = FlashQueue::new(&dev.flash, if cfg.sustained { dev.sustained_flash_factor } else { 1.0 });
    let eb = m.expert_bytes.first().copied().unwrap_or(1 << 20).max(1);
    let flash = flash_bytes / (fq.eff_gbps(eb) * 1e9);
    let ovh = m.n_layers as f64 * (u.layer_overhead_us + u.moe_overhead_us) * 1e-6;
    let t = compute.max(flash).max(ram) + ovh;
    (c / t, compute, flash, ram)
}
