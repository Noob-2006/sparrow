//! Independent CPU reference of the Qwen4 sparse-attention math (HF `Qwen4MoeTextAttention` +
//! `Qwen4MoeTextQSAIndexer` semantics: bf16 activations with torch-style rounding, bf16 K/V cache —
//! i.e. NOT the engine's FP8 KV / FP8 indexer-key storage), f64 accumulation. Used by the tests.
use crate::fp8::round_bf16 as rbf;
use crate::rope::RopeParams;
use crate::weights::HostAttnWeights;

pub struct RefWeights {
    pub qkvi: Vec<f32>,
    pub o: Vec<f32>,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub iq_norm: Vec<f32>,
    pub ik_norm: Vec<f32>,
}
impl RefWeights {
    pub fn from_host(h: &HostAttnWeights) -> Self {
        let v = |x: &[half::bf16]| x.iter().map(|a| a.to_f32()).collect::<Vec<f32>>();
        Self { qkvi: h.qkvi.to_f32(), o: h.o.to_f32(), q_norm: v(&h.q_norm), k_norm: v(&h.k_norm), iq_norm: v(&h.iq_norm), ik_norm: v(&h.ik_norm) }
    }
}

fn par_rows(rows: usize, f: impl Fn(usize) -> f32 + Sync) -> Vec<f32> {
    let nt = std::thread::available_parallelism().map_or(8, |n| n.get()).min(16);
    let mut out = vec![0f32; rows];
    let per = rows.div_ceil(nt);
    std::thread::scope(|s| {
        for (ci, ch) in out.chunks_mut(per).enumerate() {
            let f = &f;
            s.spawn(move || {
                for (i, o) in ch.iter_mut().enumerate() {
                    *o = f(ci * per + i);
                }
            });
        }
    });
    out
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    // 8 independent f32 lanes (vectorisable), combined in f64
    let mut acc = [0f32; 8];
    let n = a.len() / 8 * 8;
    for i in (0..n).step_by(8) {
        for k in 0..8 {
            acc[k] += a[i + k] * b[i + k];
        }
    }
    let mut s: f64 = acc.iter().map(|&v| v as f64).sum();
    for i in n..a.len() {
        s += (a[i] * b[i]) as f64;
    }
    s as f32
}

/// bf16 outputs of the fused projection for each input row (x already bf16 values).
pub fn project(w: &RefWeights, x: &[f32]) -> Vec<f32> {
    let cols = 2048;
    par_rows(9856, |r| rbf(dot(&w.qkvi[r * cols..(r + 1) * cols], x)))
}

pub fn project_many(w: &RefWeights, xs: &[Vec<f32>]) -> Vec<Vec<f32>> {
    let cols = 2048;
    let nt = std::thread::available_parallelism().map_or(8, |n| n.get()).min(16);
    let mut out: Vec<Vec<f32>> = vec![Vec::new(); xs.len()];
    let per = xs.len().div_ceil(nt).max(1);
    std::thread::scope(|s| {
        for (ci, ch) in out.chunks_mut(per).enumerate() {
            s.spawn(move || {
                for (i, o) in ch.iter_mut().enumerate() {
                    let x = &xs[ci * per + i];
                    *o = (0..9856).map(|r| rbf(dot(&w.qkvi[r * cols..(r + 1) * cols], x))).collect();
                }
            });
        }
    });
    out
}

pub fn rmsnorm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let ss: f64 = x.iter().map(|&v| (v as f64) * (v as f64)).sum();
    let r = 1.0 / ((ss / x.len() as f64) as f32 + eps).sqrt();
    x.iter().zip(w).map(|(&v, &wi)| rbf((v * r) * (1.0 + wi))).collect()
}

pub fn rope_apply(x: &mut [f32], cs: &[f32], sn: &[f32]) {
    let r = cs.len();
    let h = r / 2;
    let orig: Vec<f32> = x[..r].to_vec();
    for j in 0..r {
        let partner = if j < h { -orig[j + h] } else { orig[j - h] };
        x[j] = rbf(rbf(orig[j] * cs[j]) + rbf(partner * sn[j]));
    }
}

/// Post-projection state of one token at position `pos`.
pub struct TokPost {
    pub q: Vec<f32>,    // 16 x 256
    pub gate: Vec<f32>, // 16 x 256
    pub k: Vec<f32>,    // 2 x 256
    pub v: Vec<f32>,    // 2 x 256
    pub iq: Vec<f32>,   // 4 x 128
    pub ikraw: Vec<f32>,
}

/// Position-independent part: normalised (pre-rope) q, k, iq + gate, v, raw indexer key.
pub struct TokNorm {
    pub q: Vec<f32>,
    pub gate: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub iq: Vec<f32>,
    pub ikraw: Vec<f32>,
}

pub fn normalize(w: &RefWeights, eps: f32, p: &[f32]) -> TokNorm {
    let mut q = Vec::with_capacity(4096);
    let mut gate = Vec::with_capacity(4096);
    for h in 0..16 {
        q.extend(rmsnorm(&p[h * 512..h * 512 + 256], &w.q_norm, eps));
        gate.extend_from_slice(&p[h * 512 + 256..h * 512 + 512]);
    }
    let mut k = Vec::with_capacity(512);
    for h in 0..2 {
        k.extend(rmsnorm(&p[8192 + h * 256..8192 + (h + 1) * 256], &w.k_norm, eps));
    }
    let v = p[8704..9216].to_vec();
    let mut iq = Vec::with_capacity(512);
    for h in 0..4 {
        iq.extend(rmsnorm(&p[9216 + h * 128..9216 + (h + 1) * 128], &w.iq_norm, eps));
    }
    TokNorm { q, gate, k, v, iq, ikraw: p[9728..9856].to_vec() }
}

pub fn at_pos(n: &TokNorm, rope: &RopeParams, pos: usize) -> TokPost {
    let p = pos as i64;
    at_pos_mrope(n, rope, [p, p, p])
}

/// `at_pos` for an MRoPE (t, h, w) rotary position.
pub fn at_pos_mrope(n: &TokNorm, rope: &RopeParams, pos: [i64; 3]) -> TokPost {
    let (cs, sn) = rope.cos_sin_mrope(pos);
    let mut q = n.q.clone();
    for h in 0..16 {
        rope_apply(&mut q[h * 256..(h + 1) * 256], &cs, &sn);
    }
    let mut k = n.k.clone();
    for h in 0..2 {
        rope_apply(&mut k[h * 256..(h + 1) * 256], &cs, &sn);
    }
    let mut iq = n.iq.clone();
    for h in 0..4 {
        rope_apply(&mut iq[h * 128..(h + 1) * 128], &cs, &sn);
    }
    TokPost { q, gate: n.gate.clone(), k, v: n.v.clone(), iq, ikraw: n.ikraw.clone() }
}

/// Only the rope'd key (cheap path for long synthetic sequences).
pub fn key_at(n: &TokNorm, rope: &RopeParams, pos: usize) -> Vec<f32> {
    let (cs, sn) = rope.cos_sin(pos);
    let mut k = n.k.clone();
    for h in 0..2 {
        rope_apply(&mut k[h * 256..(h + 1) * 256], &cs, &sn);
    }
    k
}

/// Compressed indexer key of group g from the 4 raw keys (HF: mean(fp32) -> bf16 -> k_layernorm -> rope(4g)).
pub fn compress(w: &RefWeights, rope: &RopeParams, eps: f32, raw: [&[f32]; 4], g: usize) -> Vec<f32> {
    let p = (g * 4) as i64;
    compress_mrope(w, rope, eps, raw, [p, p, p])
}

/// `compress` with the rotary position of the group's first token given explicitly (HF uses the cos/sin of
/// the group's first token, i.e. its MRoPE position under multimodal inputs).
pub fn compress_mrope(w: &RefWeights, rope: &RopeParams, eps: f32, raw: [&[f32]; 4], first: [i64; 3]) -> Vec<f32> {
    let m: Vec<f32> = (0..128).map(|d| rbf((raw[0][d] + raw[1][d] + raw[2][d] + raw[3][d]) * 0.25)).collect();
    let mut y = rmsnorm(&m, &w.ik_norm, eps);
    let (cs, sn) = rope.cos_sin_mrope(first);
    rope_apply(&mut y, &cs, &sn);
    y
}

pub fn index_score(iq: &[f32], key: &[f32]) -> f64 {
    let mut s = 0f64;
    for h in 0..4 {
        let d: f64 = (0..128).map(|j| iq[h * 128 + j] as f64 * key[j] as f64).sum();
        s += d.max(0.0);
    }
    s / (128f64).sqrt()
}

/// top-512 groups among [0, vis), ties -> smallest index, sorted ascending.
pub fn topk(scores: &[f64], vis: usize, k: usize) -> Vec<i32> {
    if vis <= k {
        return (0..vis as i32).collect();
    }
    let mut idx: Vec<usize> = (0..vis).collect();
    idx.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap().then(a.cmp(&b)));
    let mut s: Vec<i32> = idx[..k].iter().map(|&i| i as i32).collect();
    s.sort();
    s
}

/// Gated attention output (16 x 256, bf16 values) over `tokens` for query state `qp`.
pub fn attend(qp: &TokPost, tokens: &[usize], kv: &dyn Fn(usize) -> (Vec<f32>, Vec<f32>)) -> Vec<f32> {
    let kvs: Vec<(Vec<f32>, Vec<f32>)> = tokens.iter().map(|&t| kv(t)).collect();
    let mut out = vec![0f32; 4096];
    for h in 0..16 {
        let kh = h / 8;
        let q = &qp.q[h * 256..(h + 1) * 256];
        let logits: Vec<f64> = kvs
            .iter()
            .map(|(k, _)| (0..256).map(|d| q[d] as f64 * k[kh * 256 + d] as f64).sum::<f64>() / 16.0)
            .collect();
        let m = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let p: Vec<f64> = logits.iter().map(|&l| (l - m).exp()).collect();
        let l: f64 = p.iter().sum();
        for d in 0..256 {
            let o: f64 = kvs.iter().zip(&p).map(|((_, v), &pi)| pi * v[kh * 256 + d] as f64).sum::<f64>() / l;
            let g = qp.gate[h * 256 + d];
            let sg = rbf((1.0 / (1.0 + (-(g as f64)).exp())) as f32);
            out[h * 256 + d] = rbf(rbf(o as f32) * sg);
        }
    }
    out
}

/// Like `attend`, but with the extra roundings of HF's eager bf16 path (`eager_attention_forward`):
/// logits = bf16(q·k) * 1/16 (exact), softmax in fp32, probabilities cast to bf16, then P·V with fp32
/// accumulation rounded to bf16. Used to compare against HF run in bf16.
pub fn attend_eager_bf16(qp: &TokPost, tokens: &[usize], kv: &dyn Fn(usize) -> (Vec<f32>, Vec<f32>)) -> Vec<f32> {
    let kvs: Vec<(Vec<f32>, Vec<f32>)> = tokens.iter().map(|&t| kv(t)).collect();
    let mut out = vec![0f32; 4096];
    for h in 0..16 {
        let kh = h / 8;
        let q = &qp.q[h * 256..(h + 1) * 256];
        let logits: Vec<f32> =
            kvs.iter().map(|(k, _)| rbf((0..256).map(|d| q[d] as f64 * k[kh * 256 + d] as f64).sum::<f64>() as f32) / 16.0).collect();
        let m = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let e: Vec<f64> = logits.iter().map(|&l| ((l - m) as f64).exp()).collect();
        let l: f64 = e.iter().sum();
        let p: Vec<f32> = e.iter().map(|&v| rbf((v / l) as f32)).collect();
        for d in 0..256 {
            let o: f64 = kvs.iter().zip(&p).map(|((_, v), &pi)| pi as f64 * v[kh * 256 + d] as f64).sum();
            let g = qp.gate[h * 256 + d];
            let sg = rbf((1.0 / (1.0 + (-(g as f64)).exp())) as f32);
            out[h * 256 + d] = rbf(rbf(o as f32) * sg);
        }
    }
    out
}

pub fn o_proj(w: &RefWeights, a: &[f32]) -> Vec<f32> {
    par_rows(2048, |r| rbf(dot(&w.o[r * 4096..(r + 1) * 4096], a)))
}

/// Tokens attended by query position p given selected groups: groups*4 ++ tail [4*cg, p].
pub fn tokens_for(sel: &[i32], p: usize) -> Vec<usize> {
    let cg = (p + 1) / 4;
    let mut t: Vec<usize> = sel.iter().flat_map(|&g| (0..4).map(move |i| g as usize * 4 + i)).collect();
    t.extend(cg * 4..=p);
    t
}

pub fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let num: f64 = a.iter().zip(b).map(|(&x, &y)| ((x - y) as f64).powi(2)).sum();
    let den: f64 = b.iter().map(|&y| (y as f64).powi(2)).sum();
    (num / den.max(1e-30)).sqrt()
}
pub fn max_abs(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| (x - y).abs() as f64).fold(0.0, f64::max)
}

/// FP8 E4M3 quantise -> dequantise with one scale (amax/448), exactly as the engine stores K/V per
/// (token, kv head) and compressed indexer keys per group.
pub fn fp8_qdq(x: &[f32]) -> Vec<f32> {
    let m = x.iter().fold(0f32, |a, &v| a.max(v.abs()));
    let sc = if m > 0.0 { m / 448.0 } else { 1.0 };
    x.iter().map(|&v| crate::fp8::e4m3_to_f32(crate::fp8::f32_to_e4m3(v / sc)) * sc).collect()
}

/// Per-head FP8 qdq of a [heads x 256] K or V row.
pub fn fp8_qdq_heads(x: &[f32], dim: usize) -> Vec<f32> {
    x.chunks(dim).flat_map(fp8_qdq).collect()
}

/// Symmetric 4-bit quantise/dequantise with one scale per `group` elements (scale = amax/7 stored as f16,
/// codes in [-7, 7]): the "q4" storage format evaluated for indexer keys and cold K/V tiers.
pub fn q4_qdq(x: &[f32], group: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(x.len());
    for c in x.chunks(group) {
        let m = c.iter().fold(0f32, |a, &v| a.max(v.abs()));
        let sc = half::f16::from_f32(if m > 0.0 { m / 7.0 } else { 1.0 }).to_f32();
        out.extend(c.iter().map(|&v| (v / sc).round().clamp(-7.0, 7.0) * sc));
    }
    out
}

/// `attend` for any K/V storage format (round 3). `kv(t)` returns the stored K and V of token t as the engine
/// decodes them, 2 x 256 each: FP8 value * scale (original domain) for 8-bit components, gain * codebook value
/// (rotated domain) for TurboQuant components. With TurboQuant K the query is rotated exactly as the post kernel
/// does (f32 WHT, then bf16); with TurboQuant V the f64 output is un-rotated before the bf16 rounding and gate.
pub fn attend_fmt(qp: &TokPost, tokens: &[usize], kv: &dyn Fn(usize) -> (Vec<f32>, Vec<f32>), kbits: u32, vbits: u32) -> Vec<f32> {
    use crate::tq;
    let kvs: Vec<(Vec<f32>, Vec<f32>)> = tokens.iter().map(|&t| kv(t)).collect();
    let mut out = vec![0f32; 4096];
    for h in 0..16 {
        let kh = h / 8;
        let q0 = &qp.q[h * 256..(h + 1) * 256];
        let q: Vec<f32> = if kbits != 8 { tq::rotate_f32(q0, tq::SALT_KV).iter().map(|&v| rbf(v)).collect() } else { q0.to_vec() };
        let logits: Vec<f64> = kvs.iter().map(|(k, _)| (0..256).map(|d| q[d] as f64 * k[kh * 256 + d] as f64).sum::<f64>() / 16.0).collect();
        let m = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let p: Vec<f64> = logits.iter().map(|&l| (l - m).exp()).collect();
        let l: f64 = p.iter().sum();
        let mut o: Vec<f64> = (0..256).map(|d| kvs.iter().zip(&p).map(|((_, v), &pi)| pi * v[kh * 256 + d] as f64).sum::<f64>() / l).collect();
        if vbits != 8 {
            o = tq::unrotate_f64(&o, tq::SALT_KV);
        }
        for d in 0..256 {
            let g = qp.gate[h * 256 + d];
            let sg = rbf((1.0 / (1.0 + (-(g as f64)).exp())) as f32);
            out[h * 256 + d] = rbf(rbf(o[d] as f32) * sg);
        }
    }
    out
}

/// Stored (decoded) K or V row of one token (2 heads x 256) in `bits` (see `attend_fmt`).
pub fn kv_store_heads(x: &[f32], bits: u32) -> Vec<f32> {
    x.chunks(256)
        .flat_map(|h| {
            let (b, sc) = crate::tq::store_vec(h, bits);
            crate::tq::load_vec(&b, bits).into_iter().map(move |v| v * sc)
        })
        .collect()
}

/// Indexer score with TurboQuant 4-bit keys exactly as the engine computes it: per head the query is rotated
/// (f32 WHT, bf16-rounded) and dotted with the rotated-domain key gain * codebook value.
pub fn index_score_tq4(iq: &[f32], comp: &[f32]) -> f64 {
    use crate::tq;
    let (c, g) = tq::encode(comp, 4, tq::SALT_IDX);
    let k = tq::decode_rot(&c, g, 4);
    let mut s = 0f64;
    for h in 0..4 {
        let q: Vec<f32> = tq::rotate_f32(&iq[h * 128..(h + 1) * 128], tq::SALT_IDX).iter().map(|&v| rbf(v)).collect();
        let d: f64 = (0..128).map(|j| q[j] as f64 * k[j] as f64).sum();
        s += d.max(0.0);
    }
    s / (128f64).sqrt()
}
