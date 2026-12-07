//! Model byte layout: what has to be read per token, per layer, and what can be kept resident.
//! Built from a GGUF header summary (`tools/layout_summary.py` → `data/layout_<quant>.json`) for Qwen4-35B-A3B,
//! or by hand for the calibration models (see `calib.rs`, every number there carries its derivation).
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AttnSpec {
    /// layer indices that hold attention (they read KV); other layers are recurrent (DeltaNet) or attention-free
    pub layers: Vec<usize>,
    /// K+V elements stored per token per attention layer (e.g. 2 kv heads × 256 × 2 = 1024)
    pub kv_elems_per_token: usize,
    /// sparse attention: number of tokens attended per query (QSA budget 2048); None = dense attention over all ctx
    pub sparse_budget: Option<usize>,
    /// indexer key elements per token per attention layer, after compression (128 / ratio 4 = 32); 0 = no indexer
    pub idx_elems_per_token: f64,
    /// bytes per indexer-key element (fp8 = 1)
    pub idx_bytes: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MtpSpec {
    pub dense_bytes: u64,
    pub expert_bytes: u64,
    pub top_k: usize,
    pub n_experts: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EngramSpec {
    pub row_bytes: u64,
    pub rows_per_token: usize,
    pub layer: usize,
    pub total_bytes: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelSpec {
    pub name: String,
    pub quant: String,
    pub n_layers: usize,
    /// 0 = dense model
    pub n_experts: usize,
    pub top_k: usize,
    /// per layer, bytes of one routed expert (gate+up+down); empty for dense models
    pub expert_bytes: Vec<u64>,
    /// per layer, non-routed weights read every token (attention/DeltaNet/shared expert/router/hc/PLE proj)
    pub dense_bytes: Vec<u64>,
    pub lm_head_bytes: u64,
    pub embed_row_bytes: u64,
    /// embedding table total (lives on flash; rows gathered per token)
    pub embed_total_bytes: u64,
    pub attn: AttnSpec,
    /// recurrent state bytes (DeltaNet S + conv), read and written once per forward pass; spread over these layers
    pub state_bytes: u64,
    pub state_layers: Vec<usize>,
    pub mtp: Option<MtpSpec>,
    pub engram: Option<EngramSpec>,
    /// average bits per weight of the matmul weights, used to convert bytes → params → FLOPs
    pub bpw: f64,
    /// FLOPs per token for prefill = 2 × active params (excluding attention-score FLOPs, added separately)
    pub active_params: f64,
    /// attention heads × head_dim for score/value FLOPs (q heads × head dim)
    pub attn_qdim: usize,
    pub provenance: String,
}

impl ModelSpec {
    pub fn dense_total(&self) -> u64 {
        self.dense_bytes.iter().sum::<u64>() + self.lm_head_bytes
    }
    pub fn experts_total(&self) -> u64 {
        self.expert_bytes.iter().map(|b| b * self.n_experts as u64).sum()
    }
    pub fn active_expert_bytes(&self) -> u64 {
        self.expert_bytes.iter().map(|b| b * self.top_k as u64).sum()
    }
    /// KV bytes per token (all attention layers) at a given KV element size
    pub fn kv_bytes_per_token(&self, kv_elem_bytes: f64) -> f64 {
        self.attn.layers.len() as f64 * self.attn.kv_elems_per_token as f64 * kv_elem_bytes
    }
    pub fn idx_bytes_per_token(&self) -> f64 {
        self.attn.layers.len() as f64 * self.attn.idx_elems_per_token * self.attn.idx_bytes
    }

    /// Qwen4-35B-A3B from a GGUF layout summary JSON. Architecture constants are from the GGUF KV header
    /// (`qwen4exp.*`, see DEVICES.md "model facts") and SPEC.md §2.
    pub fn qwen4_from_layout(path: &str) -> Result<Self> {
        let s = std::fs::read_to_string(path).with_context(|| format!("read {path}"))?;
        let j: serde_json::Value = serde_json::from_str(&s)?;
        let u = |k: &str| j[k].as_u64().with_context(|| format!("{path}: missing {k}"));
        let vecu = |k: &str| -> Result<Vec<u64>> {
            j[k].as_array().with_context(|| format!("{path}: missing {k}"))?.iter().map(|v| v.as_u64().context("num")).collect()
        };
        let n_layers = u("n_layers")? as usize;
        let expert_bytes = vecu("expert_bytes_per_layer")?;
        let dense_bytes = vecu("dense_bytes_per_layer")?;
        let quant = j["quant"].as_str().unwrap_or("?").to_string();
        let lm_head = u("lm_head_bytes")? + u("output_hc_bytes").unwrap_or(0);
        let row = u("engram_row_bytes")?;
        let rows_total = u("engram_rows_total")?;
        let total_w: u64 = expert_bytes.iter().map(|b| b * 256).sum::<u64>() + dense_bytes.iter().sum::<u64>() + lm_head;
        // params: 40 layers × 256 experts × 3 × 2048 × 512 + dense ≈ 32.2 B + ~2.3 B
        let params_total = 40.0 * 256.0 * 3.0 * 2048.0 * 512.0 + 2.3e9;
        let bpw = total_w as f64 * 8.0 / params_total;
        Ok(ModelSpec {
            name: "Qwen4-35B-A3B".into(),
            quant,
            n_layers,
            n_experts: 256,
            top_k: 8,
            expert_bytes,
            dense_bytes,
            lm_head_bytes: lm_head,
            embed_row_bytes: u("token_embd_row_bytes")?,
            embed_total_bytes: u("token_embd_total")?,
            attn: AttnSpec {
                layers: (0..n_layers).filter(|l| l % 4 == 3).collect(),
                kv_elems_per_token: 2 * 256 * 2,
                sparse_budget: Some(2048),
                idx_elems_per_token: 128.0 / 4.0,
                idx_bytes: 1.0,
            },
            // DeltaNet: 30 layers × 32 v-heads × 128 × 128 × fp32 = 62.9 MB; conv state 30 × 8192 × 3 × fp32 = 2.9 MB
            state_bytes: 30 * 32 * 128 * 128 * 4 + 30 * 8192 * 3 * 4,
            state_layers: (0..n_layers).filter(|l| l % 4 != 3).collect(),
            mtp: Some(MtpSpec { dense_bytes: u("mtp_dense_bytes")?, expert_bytes: u("mtp_expert_bytes")?, top_k: 8, n_experts: 256 }),
            engram: Some(EngramSpec { row_bytes: row, rows_per_token: 16, layer: 1, total_bytes: row * rows_total }),
            bpw,
            // 8 routed experts × 40 layers × 3.15 M + dense ≈ 1.0 B + 2.3 B
            active_params: 8.0 * 40.0 * 3.0 * 2048.0 * 512.0 + 2.3e9,
            attn_qdim: 16 * 256,
            provenance: format!("GGUF header summary {path} (source file {})", j["source_file"].as_str().unwrap_or("?")),
        })
    }
}
