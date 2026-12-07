//! Parsed `config.json` of Qwen/Qwen4-35B-A3B(-FP8). Only `text_config` matters for the engine.
use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct ModelConfig {
    pub text_config: TextConfig,
    #[serde(default)]
    pub quantization_config: Option<QuantConfig>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct QuantConfig {
    pub quant_method: String,
    /// [128, 128] for this checkpoint.
    pub weight_block_size: Vec<usize>,
    #[serde(default)]
    pub modules_to_not_convert: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RopeParameters {
    pub rope_theta: f64,
    #[serde(default)]
    pub rope_type: Option<String>,
    #[serde(default)]
    pub partial_rotary_factor: Option<f64>,
    #[serde(default)]
    pub mrope_section: Option<Vec<usize>>,
    #[serde(default)]
    pub mrope_interleaved: Option<bool>,
    /// YaRN fields (absent in the shipped config; set by the engine for >1M context).
    #[serde(default)]
    pub factor: Option<f64>,
    #[serde(default)]
    pub original_max_position_embeddings: Option<usize>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct MtpConfig {
    pub num_hidden_layers: usize,
    #[serde(default)]
    pub layer_types: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TextConfig {
    pub hidden_size: usize,              // 2048
    pub num_hidden_layers: usize,        // 40
    pub layer_types: Vec<String>,        // "linear_attention" | "full_attention"
    pub full_attention_interval: usize,  // 4
    pub vocab_size: usize,               // 248320
    pub rms_norm_eps: f64,
    pub max_position_embeddings: usize,  // 1048576

    // full (sparse) attention
    pub num_attention_heads: usize,      // 16
    pub num_key_value_heads: usize,      // 2
    pub head_dim: usize,                 // 256
    pub partial_rotary_factor: f64,      // 0.25
    pub rope_parameters: RopeParameters,
    #[serde(default)]
    pub output_gate_type: Option<String>, // "sigmoid"

    // sparse-attention indexer
    pub indexer_budget: usize,           // 2048 selected per query
    pub indexer_compress_ratio: usize,   // 4
    pub indexer_head_dim: usize,         // 128
    pub indexer_kv_heads: usize,         // 1
    pub indexer_n_heads: usize,          // 4

    // Gated DeltaNet (linear attention)
    pub linear_conv_kernel_dim: usize,   // 4
    pub linear_key_head_dim: usize,      // 128
    pub linear_num_key_heads: usize,     // 16
    pub linear_num_value_heads: usize,   // 32
    pub linear_value_head_dim: usize,    // 128

    // MoE
    pub num_experts: usize,              // 256
    pub num_experts_per_tok: usize,      // 8
    pub moe_intermediate_size: usize,    // 512
    pub shared_expert_intermediate_size: usize, // 512

    // hyper-connections (4 residual streams)
    pub hc_count: usize,                 // 4
    pub hc_lowrank: usize,               // 256

    // per-layer n-gram embedding (Engram-like)
    pub ngram_size: usize,               // 3 (bigram+trigram)
    pub ngram_vocab_size_base: usize,    // 10_000_000
    pub heads_per_ngram: usize,          // 8
    pub split_ngram_parts: usize,        // 128
    pub make_ngram_vocab_size_divisible_by: usize,
    pub ple_embed_dim: usize,            // 2048
    pub ple_layer_ids: Vec<usize>,       // [2]
    pub ple_conv_kernel_size: usize,     // 4

    // MTP
    pub mtp: MtpConfig,
    pub mtp_num_hidden_layers: usize,    // 1

    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
}

impl ModelConfig {
    pub fn load(path: impl AsRef<std::path::Path>) -> anyhow::Result<Self> {
        let s = std::fs::read_to_string(path)?;
        Ok(serde_json::from_str(&s)?)
    }
}

impl TextConfig {
    pub fn is_full_attention(&self, layer: usize) -> bool {
        self.layer_types[layer] == "full_attention"
    }
    /// Indices of full (sparse) attention layers: 3,7,...,39.
    pub fn full_attention_layers(&self) -> Vec<usize> {
        (0..self.num_hidden_layers).filter(|&l| self.is_full_attention(l)).collect()
    }
    /// The MTP block is addressed as layer index `num_hidden_layers` (=40) everywhere.
    pub fn mtp_layer(&self) -> usize {
        self.num_hidden_layers
    }
}
