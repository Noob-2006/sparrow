//! RAM budget split ("flash is home; RAM holds only what is needed now").
//! Categories match `mob_core::mem::MemCat`: Dense, Experts, Engram(+embed rows), Kv(hot + indexer keys), State, Embed, Work.
use crate::device::Device;
use crate::model::ModelSpec;
use crate::sim::SimCfg;
use serde::Serialize;

#[derive(Clone, Debug, Serialize, Default)]
pub struct Split {
    pub usable: u64,
    pub runtime: u64,
    pub state: u64,
    pub idx_keys: u64,
    pub kv_hot: u64,
    pub kv_total: u64,
    pub engram_cache: u64,
    pub embed_cache: u64,
    pub mtp_dense: u64,
    pub dense_resident: u64,
    pub dense_streamed_per_token: u64,
    pub expert_cache: u64,
    pub total_resident: u64,
    pub fits: bool,
    pub note: String,
}

pub const GB: f64 = 1e9;

impl Split {
    pub fn compute(dev: &Device, m: &ModelSpec, cfg: &SimCfg) -> Split {
        let usable = (cfg.ram_usable_gb.unwrap_or(dev.ram_usable_gb) * GB) as u64;
        let runtime = (dev.runtime_gb * GB) as u64;
        // state + one snapshot for MTP rollback
        let state = ((m.state_bytes as f64 * cfg.state_scale) as u64) * if cfg.mtp_k > 0 { 2 } else { 1 };
        let idx_keys = (cfg.ctx as f64 * m.attn.layers.len() as f64 * m.attn.idx_elems_per_token * cfg.idx_bytes.unwrap_or(m.attn.idx_bytes)) as u64;
        let kv_tok = m.kv_bytes_per_token(cfg.kv_elem_bytes);
        let kv_total = (cfg.ctx as f64 * kv_tok) as u64;
        // minimum hot KV: recent window 4096 tokens + 4× the selected working set (QSA budget per query)
        let sel = m.attn.sparse_budget.map(|b| b.min(cfg.ctx)).unwrap_or(cfg.ctx);
        let kv_min = ((4096.min(cfg.ctx) + 4 * sel) as f64 * kv_tok) as u64;
        let kv_hot = match cfg.kv_hot_gb {
            Some(g) => ((g * GB) as u64).min(kv_total).max(kv_min.min(kv_total)),
            None => {
                if m.attn.sparse_budget.is_none() || kv_total as f64 <= 0.05 * usable as f64 { kv_total } else { kv_min.min(kv_total) }
            }
        };
        let engram_cache = if m.engram.is_some() { (cfg.engram_cache_mb * 1e6) as u64 } else { 0 };
        let embed_cache = (cfg.embed_cache_mb * 1e6) as u64;
        let mtp_dense = if cfg.mtp_k > 0 { m.mtp.as_ref().map(|x| x.dense_bytes).unwrap_or(0) } else { 0 };
        let fixed = runtime + state + idx_keys + kv_hot + engram_cache + embed_cache + mtp_dense;
        let dense_total = m.dense_total();
        let mut s = Split { usable, runtime, state, idx_keys, kv_hot, kv_total, engram_cache, embed_cache, mtp_dense, ..Default::default() };
        if cfg.all_resident {
            s.dense_resident = dense_total;
            s.expert_cache = m.experts_total() + m.mtp.as_ref().map(|x| x.expert_bytes * x.n_experts as u64).unwrap_or(0);
            s.total_resident = fixed + s.dense_resident + s.expert_cache;
            s.fits = s.total_resident <= usable;
            s.note = "all-resident (ceiling, ignores RAM limit)".into();
            return s;
        }
        let avail = usable.saturating_sub(fixed);
        let min_cache = (cfg.min_expert_cache_gb * GB) as u64;
        let dense_res = match cfg.dense_resident_frac {
            Some(f) => ((dense_total as f64 * f) as u64).min(avail),
            None => dense_total.min(avail.saturating_sub(min_cache)),
        };
        s.dense_resident = dense_res;
        s.dense_streamed_per_token = dense_total - dense_res;
        s.expert_cache = avail - dense_res;
        s.total_resident = fixed + s.dense_resident + s.expert_cache;
        s.fits = fixed <= usable;
        if !s.fits {
            s.note = "fixed categories alone exceed the usable RAM".into();
        } else if s.dense_streamed_per_token > 0 {
            s.note = format!("dense partly streamed ({:.2} GB/token from flash)", s.dense_streamed_per_token as f64 / GB);
        }
        s
    }
}
