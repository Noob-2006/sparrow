//! RoPE parameters: partial rotary (64 of 256 dims), interleaved MRoPE (text: all three position
//! components equal, so the section recomposition is the identity), and YaRN context extension.
//!
//! Mirrors HF `modeling_rope_utils._compute_default_rope_parameters` / `_compute_yarn_parameters`
//! and `Qwen4MoeTextRotaryEmbedding`: cos/sin = cos/sin(pos * inv_freq) * attention_scaling, cast to bf16,
//! applied identically to attention q/k AND indexer q/compressed-k (they share position_embeddings).
use moe_api::TextConfig;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Yarn {
    pub factor: f64,
    pub original_max_position_embeddings: usize,
    pub beta_fast: f64,
    pub beta_slow: f64,
    pub truncate: bool,
    /// explicit attention_factor; None => 0.1*ln(factor)+1 (YaRN paper Eq. 21 / sqrt(1/t)).
    pub attention_factor: Option<f64>,
}
impl Yarn {
    pub fn new(factor: f64, original_max_position_embeddings: usize) -> Self {
        Self { factor, original_max_position_embeddings, beta_fast: 32.0, beta_slow: 1.0, truncate: true, attention_factor: None }
    }
}

#[derive(Debug, Clone)]
pub struct RopeParams {
    pub rotary_dim: usize,
    pub inv_freq: Vec<f32>,
    pub attention_scaling: f32,
    pub theta: f64,
    pub yarn: Option<Yarn>,
    pub mrope_section: Vec<usize>,
}

pub fn yarn_get_mscale(scale: f64, mscale: f64) -> f64 {
    if scale <= 1.0 { 1.0 } else { 0.1 * mscale * scale.ln() + 1.0 }
}

impl RopeParams {
    pub fn new(theta: f64, head_dim: usize, partial: f64, yarn: Option<Yarn>) -> Self {
        let dim = (head_dim as f64 * partial) as usize;
        let half = dim / 2;
        // Bit-exact with HF/torch, which evaluates everything in float32:
        //   pos_freqs = base ** (arange(0, dim, 2).float() / dim)   (f32 exponent, correctly rounded f32 pow)
        //   inv_freq  = 1.0 / pos_freqs                              (f32 division)
        // A 1-ulp difference in inv_freq is a visible phase error at ~1M positions (verified vs HF, see
        // tests/hf_parity.rs), so no f64 shortcuts here.
        let pos_freqs: Vec<f32> = (0..half)
            .map(|i| {
                let e = (2 * i) as f32 / dim as f32;
                (theta.powf(e as f64)) as f32
            })
            .collect();
        let (inv, att) = match yarn {
            None => (pos_freqs.iter().map(|&p| 1.0f32 / p).collect::<Vec<f32>>(), 1.0),
            Some(y) => {
                let att = y.attention_factor.unwrap_or_else(|| yarn_get_mscale(y.factor, 1.0));
                let find_dim = |rot: f64| {
                    (dim as f64 * (y.original_max_position_embeddings as f64 / (rot * 2.0 * std::f64::consts::PI)).ln())
                        / (2.0 * theta.ln())
                };
                let (mut low, mut high) = (find_dim(y.beta_fast), find_dim(y.beta_slow));
                if y.truncate {
                    low = low.floor();
                    high = high.ceil();
                }
                let low = low.max(0.0);
                let high = high.min(dim as f64 - 1.0);
                let high = if low == high { high + 0.001 } else { high };
                // HF: ramp = clamp((arange(dim//2).float() - low) / (high - low), 0, 1); all tensor ops in f32
                let (lo32, span32, f32fac) = (low as f32, (high - low) as f32, y.factor as f32);
                let inv = (0..half)
                    .map(|i| {
                        let ramp = ((i as f32 - lo32) / span32).clamp(0.0, 1.0);
                        let extra_factor = 1.0f32 - ramp;
                        let extra = 1.0f32 / pos_freqs[i];
                        let inter = 1.0f32 / (f32fac * pos_freqs[i]);
                        inter * (1.0f32 - extra_factor) + extra * extra_factor
                    })
                    .collect();
                (inv, att)
            }
        };
        Self {
            rotary_dim: dim,
            inv_freq: inv.iter().map(|&v| v as f32).collect(),
            attention_scaling: att as f32,
            theta,
            yarn,
            mrope_section: vec![11, 11, 10],
        }
    }

    /// From the model config. `max_context` > native max_position_embeddings enables YaRN with
    /// factor = ceil(max_context / native) unless the config already carries YaRN fields.
    pub fn from_config(cfg: &TextConfig, max_context: usize, yarn_factor: Option<f64>) -> Self {
        let rp = &cfg.rope_parameters;
        let partial = rp.partial_rotary_factor.unwrap_or(cfg.partial_rotary_factor);
        let native = rp.original_max_position_embeddings.unwrap_or(cfg.max_position_embeddings);
        let factor = yarn_factor.or(rp.factor).or_else(|| {
            if max_context > cfg.max_position_embeddings {
                Some((max_context as f64 / native as f64).ceil())
            } else {
                None
            }
        });
        let yarn = factor.filter(|&f| f > 1.0).map(|f| Yarn::new(f, native));
        let mut p = Self::new(rp.rope_theta, cfg.head_dim, partial, yarn);
        if let Some(s) = &rp.mrope_section {
            p.mrope_section = s.clone();
        }
        p
    }

    /// Interleaved MRoPE component used by frequency i (0=T,1=H,2=W), per HF recomposition_frequencies.
    pub fn mrope_component(&self, i: usize) -> usize {
        let s = &self.mrope_section;
        if i % 3 == 1 && i < s[1] * 3 {
            1
        } else if i % 3 == 2 && i < s[2] * 3 {
            2
        } else {
            0
        }
    }

    /// Host reference of cos/sin (bf16-rounded, 64 entries cat(f,f)) for a text position.
    pub fn cos_sin(&self, pos: usize) -> (Vec<f32>, Vec<f32>) {
        let p = pos as i64;
        self.cos_sin_mrope([p, p, p])
    }

    /// cos/sin for an MRoPE (t, h, w) position: frequency i uses component `mrope_component(i)` (HF
    /// `recomposition_frequencies`, interleaved [11,11,10]); equal components give the text table.
    pub fn cos_sin_mrope(&self, pos: [i64; 3]) -> (Vec<f32>, Vec<f32>) {
        let h = self.rotary_dim / 2;
        let mut c = vec![0f32; self.rotary_dim];
        let mut s = vec![0f32; self.rotary_dim];
        for i in 0..h {
            let f = (pos[self.mrope_component(i)] as f32) * self.inv_freq[i];
            let cv = crate::fp8::round_bf16(((f as f64).cos() as f32) * self.attention_scaling);
            let sv = crate::fp8::round_bf16(((f as f64).sin() as f32) * self.attention_scaling);
            c[i] = cv;
            c[i + h] = cv;
            s[i] = sv;
            s[i + h] = sv;
        }
        (c, s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn default_and_yarn_basic() {
        let p = RopeParams::new(1e7, 256, 0.25, None);
        assert_eq!(p.rotary_dim, 64);
        assert_eq!(p.inv_freq.len(), 32);
        assert_eq!(p.inv_freq[0], 1.0);
        assert!((p.inv_freq[1] as f64 - 1e7f64.powf(-2.0 / 64.0)).abs() < 1e-7);
        let y = RopeParams::new(1e7, 256, 0.25, Some(Yarn::new(4.0, 1 << 20)));
        assert!((y.attention_scaling as f64 - (0.1 * 4f64.ln() + 1.0)).abs() < 1e-6);
        // high-frequency dims (i < low=16) are extrapolated (unchanged), low-frequency dims (i >= high=24) interpolated /4
        for i in 0..16 {
            assert_eq!(y.inv_freq[i], p.inv_freq[i]);
        }
        for i in 24..32 {
            assert!(((y.inv_freq[i] / p.inv_freq[i]) as f64 - 0.25).abs() < 1e-6);
        }
        // mrope identity for text
        let c: Vec<usize> = (0..32).map(|i| p.mrope_component(i)).collect();
        assert_eq!(c[1], 1);
        assert_eq!(c[2], 2);
        assert_eq!(c[31], 1);
        assert_eq!(c[29], 2);
        assert_eq!(c[30], 0);
    }
}
