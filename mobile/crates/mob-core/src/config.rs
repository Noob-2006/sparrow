//! Model hyper-parameters read from GGUF metadata (arch `qwen4exp`).
use mob_gguf::GgufModel;

#[derive(Clone, Debug)]
pub struct Config {
    pub arch: String,
    /// decoder layers excluding MTP
    pub n_layer: usize,
    pub n_nextn: usize,
    pub hidden: usize,
    pub n_head: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub rope_dims: usize,
    pub rope_theta: f32,
    pub eps: f32,
    pub n_expert: usize,
    pub n_used: usize,
    pub ff_exp: usize,
    pub ff_sh: usize,
    pub ssm_dk: usize,
    pub ssm_k_heads: usize,
    pub ssm_v_heads: usize,
    pub ssm_inner: usize,
    pub conv_k: usize,
    pub hc: usize,
    pub hc_rank: usize,
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub idx_topk: usize,
    pub compress: usize,
    pub recurrent: Vec<bool>,
    pub ple_layers: Vec<usize>,
    pub ngram: usize,
    pub heads_per_ngram: usize,
    pub ple_conv: usize,
    pub ple_eos: u32,
    pub ple_dim_per_head: usize,
    pub ple_mults: Vec<i64>,
    pub ple_offsets: Vec<i64>,
    pub ple_sizes: Vec<i64>,
    pub vocab: usize,
    pub eos: u32,
}

impl Config {
    pub fn from_gguf(m: &GgufModel) -> Result<Config, String> {
        let a = m.arch().to_string();
        let u = |k: &str| m.arch_get(k).and_then(|v| v.as_u64()).map(|v| v as usize).ok_or(format!("missing {a}.{k}"));
        let f = |k: &str| m.arch_get(k).and_then(|v| v.as_f64()).ok_or(format!("missing {a}.{k}"));
        let arr_i = |k: &str| -> Vec<i64> {
            m.arch_get(k).and_then(|v| v.as_arr()).map(|v| v.iter().filter_map(|x| x.as_i64()).collect()).unwrap_or_default()
        };
        let block_count = u("block_count")?;
        let n_nextn = u("nextn_predict_layers").unwrap_or(0);
        let recurrent: Vec<bool> = m
            .arch_get("attention.recurrent_layers")
            .and_then(|v| v.as_arr())
            .map(|v| v.iter().map(|x| x.as_bool().unwrap_or(false)).collect())
            .unwrap_or_default();
        let vocab = m.tensor("output.weight").map(|t| t.dims[1] as usize).or_else(|| m.tensor("token_embd.weight").map(|t| t.dims[1] as usize)).unwrap_or(0);
        Ok(Config {
            arch: a.clone(),
            n_layer: block_count - n_nextn,
            n_nextn,
            hidden: u("embedding_length")?,
            n_head: u("attention.head_count")?,
            n_kv: u("attention.head_count_kv")?,
            head_dim: u("attention.key_length")?,
            rope_dims: u("rope.dimension_count")?,
            rope_theta: f("rope.freq_base")? as f32,
            eps: f("attention.layer_norm_rms_epsilon")? as f32,
            n_expert: u("expert_count")?,
            n_used: u("expert_used_count")?,
            ff_exp: u("expert_feed_forward_length")?,
            ff_sh: u("expert_shared_feed_forward_length")?,
            ssm_dk: u("ssm.state_size")?,
            ssm_k_heads: u("ssm.group_count")?,
            ssm_v_heads: u("ssm.time_step_rank")?,
            ssm_inner: u("ssm.inner_size")?,
            conv_k: u("ssm.conv_kernel")?,
            hc: u("hyper_connection.count")?,
            hc_rank: u("hyper_connection.low_rank")?,
            idx_heads: u("attention.indexer.head_count")?,
            idx_dim: u("attention.indexer.key_length")?,
            idx_topk: u("attention.indexer.top_k")?,
            compress: arr_i("attention.compress_ratios").into_iter().find(|&v| v > 0).unwrap_or(4) as usize,
            recurrent,
            ple_layers: arr_i("ple.layers").into_iter().map(|v| v as usize).collect(),
            ngram: u("ple.ngram_size").unwrap_or(3),
            heads_per_ngram: u("ple.heads_per_ngram").unwrap_or(8),
            ple_conv: u("ple.conv_kernel").unwrap_or(4),
            ple_eos: u("ple.eos_token_id").unwrap_or(248044) as u32,
            ple_dim_per_head: u("embedding_length_per_layer_input").unwrap_or(128),
            ple_mults: arr_i("ple.layer_multipliers"),
            ple_offsets: arr_i("ple.head_offsets"),
            ple_sizes: arr_i("ple.head_vocab_sizes"),
            vocab,
            eos: m.get_u64("tokenizer.ggml.eos_token_id").unwrap_or(248046) as u32,
        })
    }
    pub fn is_recurrent(&self, l: usize) -> bool {
        self.recurrent.get(l).copied().unwrap_or(false)
    }
    pub fn ple_dim(&self) -> usize {
        (self.ngram - 1) * self.heads_per_ngram * self.ple_dim_per_head
    }
    pub fn attn_layers(&self) -> Vec<usize> {
        (0..self.n_layer + self.n_nextn).filter(|&l| !self.is_recurrent(l)).collect()
    }
}
