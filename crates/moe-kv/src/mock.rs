//! Test helpers: model config, deterministic RNG and a mock `WeightSource` with random attention weights
//! (BF16 like the real checkpoint, or FP8 + weight_scale_inv).
use half::bf16;
use moe_api::{DType, TensorView, TextConfig, WeightSource};
use std::collections::HashMap;

pub fn test_config() -> TextConfig {
    let m: moe_api::ModelConfig = serde_json::from_str(include_str!("../testdata/config.json")).expect("config");
    m.text_config
}

#[derive(Clone)]
pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// uniform in [-1, 1)
    pub fn uni(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

pub struct MockTensor {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub bytes: Vec<u8>,
}

pub struct MockWeights {
    pub cfg: TextConfig,
    pub tensors: HashMap<String, MockTensor>,
}

pub fn attn_prefix(cfg: &TextConfig, layer: usize) -> String {
    if layer >= cfg.num_hidden_layers {
        "mtp.layers.0.self_attn.".to_string()
    } else {
        format!("model.language_model.layers.{layer}.self_attn.")
    }
}

impl MockWeights {
    /// Random BF16 attention weights for `layers`. If `fp8` is set, the linears are stored as
    /// F8_E4M3 with 128x128 `weight_scale_inv` (as an FP8-converted checkpoint would be).
    pub fn new(cfg: TextConfig, layers: &[usize], seed: u64, fp8: bool) -> Self {
        let mut tensors = HashMap::new();
        let mut rng = Rng::new(seed);
        let h = cfg.hidden_size;
        let nq = cfg.num_attention_heads * cfg.head_dim;
        let nkv = cfg.num_key_value_heads * cfg.head_dim;
        let idx = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
        for &l in layers {
            let p = attn_prefix(&cfg, l);
            let lin = [
                ("q_proj", 2 * nq, h, 0.03f32),
                ("k_proj", nkv, h, 0.03),
                ("v_proj", nkv, h, 0.03),
                ("o_proj", h, nq, 0.03),
                ("indexer.index_qk_proj", idx, h, 0.03),
            ];
            for (n, r, c, amp) in lin {
                let w: Vec<f32> = (0..r * c).map(|_| crate::fp8::round_bf16(rng.uni() * amp)).collect();
                if fp8 {
                    let q = crate::fp8::quantize_block(r, c, &w);
                    tensors.insert(format!("{p}{n}.weight"), MockTensor { dtype: DType::F8E4M3, shape: vec![r, c], bytes: q.data });
                    tensors.insert(
                        format!("{p}{n}.weight_scale_inv"),
                        MockTensor { dtype: DType::F32, shape: vec![r.div_ceil(128), c.div_ceil(128)], bytes: bytemuck::cast_slice(&q.scale).to_vec() },
                    );
                } else {
                    let b: Vec<bf16> = w.iter().map(|&v| bf16::from_f32(v)).collect();
                    tensors.insert(format!("{p}{n}.weight"), MockTensor { dtype: DType::BF16, shape: vec![r, c], bytes: bytemuck::cast_slice(&b).to_vec() });
                }
            }
            for (n, d) in [("q_norm", cfg.head_dim), ("k_norm", cfg.head_dim), ("indexer.q_layernorm", cfg.indexer_head_dim), ("indexer.k_layernorm", cfg.indexer_head_dim)] {
                let b: Vec<bf16> = (0..d).map(|_| bf16::from_f32(rng.uni() * 0.2)).collect();
                tensors.insert(format!("{p}{n}.weight"), MockTensor { dtype: DType::BF16, shape: vec![d], bytes: bytemuck::cast_slice(&b).to_vec() });
            }
        }
        Self { cfg, tensors }
    }
}

impl WeightSource for MockWeights {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        self.tensors.get(name).map(|t| TensorView { dtype: t.dtype, shape: t.shape.clone(), bytes: &t.bytes })
    }
    fn names(&self) -> Vec<String> {
        self.tensors.keys().cloned().collect()
    }
    fn config(&self) -> &TextConfig {
        &self.cfg
    }
}

/// Deterministic synthetic hidden state x[t][j] in bf16, reproducible in Python (see pyref/ref_attn.py):
/// h = splitmix64(seed*1_000_003 + t*4096 + j); x = ((h>>40)/2^24*2-1) * amp, rounded to bf16.
pub fn synth_x(seed: u64, t: u64, dim: usize, amp: f32) -> Vec<bf16> {
    (0..dim)
        .map(|j| {
            let mut r = Rng(seed.wrapping_mul(1_000_003).wrapping_add(t * 4096 + j as u64));
            bf16::from_f32(r.uni() * amp)
        })
        .collect()
}
