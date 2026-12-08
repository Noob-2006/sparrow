//! Deterministic mock `CausalLm` for testing speculation, the scheduler and the server.
//!
//! The "true" next-token logits are a pure function of the token context (`LogitFn`). The MTP
//! draft for position p+2 returns the true logits of that position with probability
//! `draft_quality` (decided by a hash of the context, so runs are reproducible), otherwise
//! the logits of a perturbed context (a plausible but wrong distribution).
//!
//! Hidden states are fake device pointers that the mock maps back to the context they
//! represent; they are invalidated by the next `forward` exactly like the real contract
//! ("valid until next forward"), so misuse is detected.
use crate::spec::SpecLm;
use crate::tokenizer::{BYTE_SPECIALS, ByteCodec};
use anyhow::{Result, anyhow, bail};
use moe_api::{CausalLm, DevPtr, ExpertId, ForwardOut, Hidden, SeqId, TextConfig};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

pub type LogitFn = Arc<dyn Fn(&[u32]) -> Vec<f32> + Send + Sync>;

pub fn mock_text_config(vocab: usize, hidden: usize) -> TextConfig {
    let layer_types: Vec<String> = (0..4).map(|i| if i % 4 == 3 { "full_attention".into() } else { "linear_attention".into() }).collect();
    let j = serde_json::json!({
        "hidden_size": hidden, "num_hidden_layers": 4, "layer_types": layer_types,
        "full_attention_interval": 4, "vocab_size": vocab, "rms_norm_eps": 1e-6,
        "max_position_embeddings": 1 << 20, "num_attention_heads": 4, "num_key_value_heads": 1,
        "head_dim": 16, "partial_rotary_factor": 0.25, "rope_parameters": {"rope_theta": 1e7},
        "indexer_budget": 2048, "indexer_compress_ratio": 4, "indexer_head_dim": 16,
        "indexer_kv_heads": 1, "indexer_n_heads": 1, "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 16, "linear_num_key_heads": 2, "linear_num_value_heads": 4,
        "linear_value_head_dim": 16, "num_experts": 16, "num_experts_per_tok": 2,
        "moe_intermediate_size": 32, "shared_expert_intermediate_size": 32, "hc_count": 4,
        "hc_lowrank": 8, "ngram_size": 3, "ngram_vocab_size_base": 1000, "heads_per_ngram": 2,
        "split_ngram_parts": 2, "make_ngram_vocab_size_divisible_by": 1, "ple_embed_dim": hidden,
        "ple_layer_ids": [2], "ple_conv_kernel_size": 4,
        "mtp": {"num_hidden_layers": 1}, "mtp_num_hidden_layers": 1,
        "bos_token_id": null, "eos_token_id": null
    });
    serde_json::from_value(j).expect("mock TextConfig")
}

fn mix(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51afd7ed558ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ceb9fe1a85ec53);
    x ^ (x >> 33)
}

fn hash_ctx(ctx: &[u32], salt: u64) -> u64 {
    let mut h = 0x1234_5678_9abc_def0 ^ salt;
    for &t in ctx {
        h = mix(h ^ t as u64).wrapping_add(0x9e37);
    }
    h
}

/// Logits depend on the last `order` tokens through a hash: a random but fixed "language".
pub fn hash_logits(vocab: usize, order: usize, sharpness: f32) -> LogitFn {
    Arc::new(move |ctx: &[u32]| {
        let tail = &ctx[ctx.len().saturating_sub(order)..];
        let h = hash_ctx(tail, 77);
        (0..vocab)
            .map(|j| {
                let r = mix(h ^ (j as u64).wrapping_mul(0x9E3779B97F4A7C15));
                // ~uniform in [-1, 1) cubed: few large logits, many small ones
                let u = (r >> 11) as f32 / (1u64 << 53) as f32 * 2.0 - 1.0;
                sharpness * u * u * u
            })
            .collect()
    })
}

const TOY_CORPUS: &str = "The engine streams experts from host memory into a small cache on the GPU. \
Each decode step routes every token to eight experts and the cache keeps the hot ones resident. \
Speculative decoding drafts a few tokens with the multi token prediction head and verifies them in one pass. \
When a draft is rejected the engine rolls the state back and continues from the corrected token. \
The scheduler serves one request at a time and queues the rest. \
Long context is handled by sparse attention over a budget of selected tokens. \
The server speaks the OpenAI protocol and streams tokens as server sent events. ";

/// Byte-level toy "chat" language over `ByteCodec` ids: order-3 byte model of a small corpus,
/// closes the think block after a sentence or two and ends the answer with `<|im_end|>`.
pub fn toy_chat_logits() -> LogitFn {
    let c = TOY_CORPUS.as_bytes();
    let mut counts: HashMap<(u8, [u8; 3]), [u32; 256]> = HashMap::new();
    for i in 0..c.len() {
        for order in 0..=3usize {
            if i < order {
                continue;
            }
            let mut key = [0u8; 3];
            key[3 - order..].copy_from_slice(&c[i - order..i]);
            counts.entry((order as u8, key)).or_insert([0; 256])[c[i] as usize] += 1;
        }
    }
    let vocab = ByteCodec::vocab();
    let think_c = 256 + BYTE_SPECIALS.iter().position(|s| *s == "</think>").unwrap() as u32;
    let think_o = 256 + BYTE_SPECIALS.iter().position(|s| *s == "<think>").unwrap() as u32;
    let im_end = 256 + BYTE_SPECIALS.iter().position(|s| *s == "<|im_end|>").unwrap() as u32;
    let im_start = 256 + BYTE_SPECIALS.iter().position(|s| *s == "<|im_start|>").unwrap() as u32;
    Arc::new(move |ctx: &[u32]| {
        let mut l = vec![-30.0f32; vocab];
        let last_special = ctx.iter().rposition(|&t| t >= 256);
        let n_since = last_special.map(|p| ctx.len() - 1 - p).unwrap_or(ctx.len());
        let last_tok = last_special.map(|p| ctx[p]);
        let last_byte = ctx.last().copied().filter(|&t| t < 256).map(|t| t as u8);
        let sentence_end = matches!(last_byte, Some(b'.'));
        if last_tok == Some(think_o) && ((n_since >= 40 && sentence_end) || n_since >= 120) {
            l[think_c as usize] = 30.0;
            return l;
        }
        if last_tok == Some(think_c) && ((n_since >= 60 && sentence_end) || n_since >= 240) {
            l[im_end as usize] = 30.0;
            return l;
        }
        if last_tok == Some(im_end) {
            l[im_start as usize] = 30.0;
            return l;
        }
        // byte n-gram with back-off over the trailing bytes (specials reset the context)
        let tail: Vec<u8> = ctx[last_special.map(|p| p + 1).unwrap_or(0)..].iter().map(|&t| t as u8).collect();
        let start_ctx: &[u8] = if tail.is_empty() { b". " } else { &tail };
        for order in (0..=3usize).rev() {
            if start_ctx.len() < order {
                continue;
            }
            let mut key = [0u8; 3];
            key[3 - order..].copy_from_slice(&start_ctx[start_ctx.len() - order..]);
            if let Some(cnt) = counts.get(&(order as u8, key)) {
                let tot: u32 = cnt.iter().sum();
                if tot == 0 {
                    continue;
                }
                // position-dependent jitter keeps greedy decoding from looping forever
                let h = hash_ctx(&[ctx.len() as u32, n_since as u32], 5);
                for (b, &n) in cnt.iter().enumerate() {
                    if n > 0 {
                        let j = (mix(h ^ b as u64) >> 40) as f32 / (1u64 << 24) as f32;
                        l[b] = (n as f32 / tot as f32).ln() * 1.5 + 3.0 * j;
                    }
                }
                break;
            }
        }
        l
    })
}

#[derive(Debug, Clone, Default)]
pub struct MockStats {
    pub forwards: u64,
    pub forward_tokens: u64,
    pub mtp_calls: u64,
    pub truncates: u64,
    pub hint_calls: u64,
    pub hints: u64,
    pub max_seq_len: usize,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct MockCost {
    /// Fixed cost of one forward (weights streamed once regardless of tokens).
    pub forward: Duration,
    /// Extra cost per input token.
    pub per_token: Duration,
    pub mtp: Duration,
}

pub struct MockLm {
    cfg: TextConfig,
    vocab: usize,
    logit_fn: LogitFn,
    pub draft_quality: f32,
    pub chain_supported: bool,
    /// Round 3b: `max_prefill_rows` (0 = no multi-sequence prefill)
    pub prefill_rows: usize,
    pub cost: MockCost,
    seqs: HashMap<SeqId, Vec<u32>>,
    next_seq: SeqId,
    hidden_ctx: HashMap<u64, Vec<u32>>,
    next_ptr: u64,
    pub stats: MockStats,
    pub last_hints: Vec<(ExpertId, f32)>,
}

const ROW_BYTES: u64 = 4096;

impl MockLm {
    pub fn new(vocab: usize, logit_fn: LogitFn, draft_quality: f32) -> Self {
        Self {
            cfg: mock_text_config(vocab, 64),
            vocab,
            logit_fn,
            draft_quality,
            chain_supported: true,
            prefill_rows: 0,
            cost: MockCost::default(),
            seqs: HashMap::new(),
            next_seq: 1,
            hidden_ctx: HashMap::new(),
            next_ptr: 0x1000_0000,
            stats: MockStats::default(),
            last_hints: vec![],
        }
    }
    pub fn hash(vocab: usize, draft_quality: f32) -> Self {
        Self::new(vocab, hash_logits(vocab, 2, 6.0), draft_quality)
    }
    pub fn toy_chat(draft_quality: f32) -> Self {
        Self::new(ByteCodec::vocab(), toy_chat_logits(), draft_quality)
    }
    pub fn tokens(&self, seq: SeqId) -> &[u32] {
        &self.seqs[&seq]
    }
    /// True next-token logits after `ctx` (for exact-distribution tests).
    pub fn true_logits(&self, ctx: &[u32]) -> Vec<f32> {
        (self.logit_fn)(ctx)
    }
    fn alloc_hidden(&mut self, ctxs: Vec<Vec<u32>>) -> Hidden {
        let base = self.next_ptr;
        let n = ctxs.len();
        for (i, c) in ctxs.into_iter().enumerate() {
            self.hidden_ctx.insert(base + i as u64 * ROW_BYTES, c);
        }
        self.next_ptr += (n as u64 + 1) * ROW_BYTES;
        Hidden { ptr: DevPtr(base), n_tokens: n, dim: (ROW_BYTES / 2) as usize }
    }
    fn draft_logits(&self, ctx: &[u32]) -> Vec<f32> {
        let u = (hash_ctx(ctx, 4242) >> 11) as f32 / (1u64 << 53) as f32;
        if u < self.draft_quality {
            (self.logit_fn)(ctx)
        } else {
            let mut wrong = ctx.to_vec();
            wrong.push(0x5eed ^ (hash_ctx(ctx, 99) % 7) as u32);
            (self.logit_fn)(&wrong)
        }
    }
    fn mtp(&mut self, hidden: &Hidden, next_token: u32) -> Result<(Vec<f32>, Vec<u32>)> {
        if hidden.n_tokens != 1 {
            bail!("mtp_draft expects a single hidden row, got {}", hidden.n_tokens);
        }
        let ctx = self
            .hidden_ctx
            .get(&hidden.ptr.0)
            .ok_or_else(|| anyhow!("mtp_draft: unknown or stale hidden pointer {:#x}", hidden.ptr.0))?;
        let mut c = ctx.clone();
        c.push(next_token);
        self.stats.mtp_calls += 1;
        if !self.cost.mtp.is_zero() {
            spin(self.cost.mtp);
        }
        Ok((self.draft_logits(&c), c))
    }
}

fn spin(d: Duration) {
    // sleep granularity on Windows is ~1 ms; spin for accurate short delays
    // (std::thread::sleep can overshoot by up to a 15.6 ms timer tick on Windows)
    let t = std::time::Instant::now();
    while t.elapsed() < d {
        std::thread::yield_now();
    }
}

impl CausalLm for MockLm {
    fn config(&self) -> &TextConfig {
        &self.cfg
    }
    fn new_seq(&mut self) -> Result<SeqId> {
        let id = self.next_seq;
        self.next_seq += 1;
        self.seqs.insert(id, vec![]);
        Ok(id)
    }
    fn free_seq(&mut self, seq: SeqId) {
        self.seqs.remove(&seq);
    }
    fn forward(&mut self, seq: SeqId, tokens: &[u32], all_logits: bool) -> Result<ForwardOut> {
        if tokens.is_empty() {
            bail!("forward with no tokens");
        }
        if tokens.iter().any(|&t| t as usize >= self.vocab) {
            bail!("token id out of range");
        }
        let toks = self.seqs.get_mut(&seq).ok_or_else(|| anyhow!("unknown seq {seq}"))?;
        let start = toks.len();
        toks.extend_from_slice(tokens);
        let all = toks.clone();
        self.stats.forwards += 1;
        self.stats.forward_tokens += tokens.len() as u64;
        self.stats.max_seq_len = self.stats.max_seq_len.max(all.len());
        if !self.cost.forward.is_zero() || !self.cost.per_token.is_zero() {
            spin(self.cost.forward + self.cost.per_token * tokens.len() as u32);
        }
        // hidden states of the previous forward become invalid
        self.hidden_ctx.clear();
        let rows: Vec<usize> = if all_logits { (start..all.len()).collect() } else { vec![all.len() - 1] };
        let mut logits = Vec::with_capacity(rows.len() * self.vocab);
        let mut ctxs = Vec::with_capacity(rows.len());
        for &p in &rows {
            let l = (self.logit_fn)(&all[..=p]);
            debug_assert_eq!(l.len(), self.vocab);
            logits.extend_from_slice(&l);
            ctxs.push(all[..=p].to_vec());
        }
        let n_out = rows.len();
        let last_hidden = self.alloc_hidden(ctxs);
        Ok(ForwardOut { logits, n_out, last_hidden })
    }
    fn truncate(&mut self, seq: SeqId, len: usize) -> Result<()> {
        let toks = self.seqs.get_mut(&seq).ok_or_else(|| anyhow!("unknown seq {seq}"))?;
        if len > toks.len() {
            bail!("truncate to {len} > seq_len {}", toks.len());
        }
        toks.truncate(len);
        self.stats.truncates += 1;
        Ok(())
    }
    fn seq_len(&self, seq: SeqId) -> usize {
        self.seqs.get(&seq).map(|t| t.len()).unwrap_or(0)
    }
    fn mtp_draft(&mut self, _seq: SeqId, hidden: &Hidden, next_token: u32) -> Result<Vec<f32>> {
        Ok(self.mtp(hidden, next_token)?.0)
    }
    fn hint_experts(&mut self, hints: &[(ExpertId, f32)]) {
        self.stats.hint_calls += 1;
        self.stats.hints += hints.len() as u64;
        self.last_hints = hints.to_vec();
    }
}

impl SpecLm for MockLm {
    /// Round 3: a batched step costs one forward (+ per-token cost per row), like a weight-bandwidth-bound GPU.
    fn forward_batch(&mut self, items: &[(SeqId, &[u32])], _logits: bool) -> Result<crate::spec::BatchStep> {
        let cost = std::mem::take(&mut self.cost);
        let mut out = crate::spec::BatchStep::default();
        let mut row = 0;
        let mut ntok = 0u32;
        let r: Result<()> = (|| {
            for &(seq, toks) in items {
                let o = self.forward(seq, toks, true)?;
                out.rows.push((row, o.n_out));
                row += o.n_out;
                ntok += toks.len() as u32;
                out.logits.extend_from_slice(&o.logits);
                out.hidden.push(None);
            }
            Ok(())
        })();
        self.cost = cost;
        r?;
        if !self.cost.forward.is_zero() || !self.cost.per_token.is_zero() {
            spin(self.cost.forward + self.cost.per_token * ntok);
        }
        Ok(out)
    }
    fn max_prefill_rows(&self) -> usize {
        self.prefill_rows
    }
    /// Round 3b: a multi-sequence prefill costs one forward (+ per-token cost per row), like a pass whose
    /// experts are streamed once.
    fn forward_prefill_multi(&mut self, items: &[(SeqId, &[u32])]) -> Result<Vec<ForwardOut>> {
        if self.prefill_rows == 0 {
            bail!("multi-sequence prefill disabled");
        }
        let ntok: usize = items.iter().map(|i| i.1.len()).sum();
        if ntok > self.prefill_rows {
            bail!("{ntok} rows > {}", self.prefill_rows);
        }
        let cost = std::mem::take(&mut self.cost);
        let mut outs = Vec::with_capacity(items.len());
        let r: Result<()> = (|| {
            for &(seq, toks) in items {
                outs.push(self.forward(seq, toks, false)?);
            }
            Ok(())
        })();
        self.cost = cost;
        r?;
        self.stats.forwards = self.stats.forwards + 1 - items.len() as u64;
        if !self.cost.forward.is_zero() || !self.cost.per_token.is_zero() {
            spin(self.cost.forward + self.cost.per_token * ntok as u32);
        }
        // per-sequence hidden states that stay valid (the forwards above invalidated each other's)
        for (o, &(seq, _)) in outs.iter_mut().zip(items) {
            let ctx = self.seqs[&seq].clone();
            o.last_hidden = self.alloc_hidden(vec![ctx]);
        }
        Ok(outs)
    }
    fn mtp_draft_chain(&mut self, seq: SeqId, hidden: &Hidden, next_token: u32) -> Result<(Vec<f32>, Option<Hidden>)> {
        if !self.chain_supported {
            return Ok((self.mtp_draft(seq, hidden, next_token)?, None));
        }
        let (l, ctx) = self.mtp(hidden, next_token)?;
        let h = self.alloc_hidden(vec![ctx]);
        Ok((l, Some(h)))
    }
}
