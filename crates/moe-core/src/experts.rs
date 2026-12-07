//! Checkpoint-backed FP8 `ExpertStore`.
//!
//! Real checkpoint: `…layers.{L}.mlp.experts.{E}.{gate,up,down}_proj.weight` F8_E4M3 + `weight_scale_inv` F32;
//! the store hands out raw pointers into the mmap (zero-copy). BF16 checkpoints (per-expert or HF-fused
//! `experts.gate_up_proj [E,2I,H]` / `experts.down_proj [E,H,I]`, e.g. tiny test models) are quantized to FP8
//! 128x128 blocks once at load and kept in owned memory in the canonical slot layout.
use crate::fp8;
use crate::st::Prefixes;
use anyhow::{Result, anyhow, bail};
use moe_api::{DType, ExpertHost, ExpertId, ExpertSlotLayout, ExpertStore, Fp8MatHost, WeightSource};
use rayon::prelude::*;
use std::sync::Arc;

pub struct CheckpointExpertStore {
    _ws: Arc<dyn WeightSource>,
    layout: ExpertSlotLayout,
    /// [layer][expert]
    experts: Vec<Vec<ExpertHost>>,
    _owned: Vec<Vec<u8>>,
    num_experts: usize,
}

unsafe impl Send for CheckpointExpertStore {}
unsafe impl Sync for CheckpointExpertStore {}

fn mat_from(ws: &dyn WeightSource, name: &str) -> Result<Option<Fp8MatHost>> {
    let Some(t) = ws.tensor(name) else { return Ok(None) };
    if t.dtype != DType::F8E4M3 {
        return Ok(None);
    }
    let s = ws.tensor(&format!("{name}_scale_inv")).ok_or_else(|| anyhow!("missing {name}_scale_inv"))?;
    if s.dtype != DType::F32 {
        bail!("{name}_scale_inv: expected F32");
    }
    let (rows, cols) = (t.shape[0], t.shape[1]);
    if s.bytes.len() != rows.div_ceil(128) * cols.div_ceil(128) * 4 {
        bail!("{name}: scale shape mismatch");
    }
    Ok(Some(Fp8MatHost { data: t.bytes.as_ptr(), scale_inv: s.bytes.as_ptr() as *const f32, rows: rows as u32, cols: cols as u32 }))
}

impl CheckpointExpertStore {
    pub fn new(ws: Arc<dyn WeightSource>) -> Result<Self> {
        let cfg = ws.config().clone();
        let pre = Prefixes::detect(ws.as_ref())?;
        let layout = ExpertSlotLayout::new(cfg.hidden_size, cfg.moe_intermediate_size);
        let nl = cfg.num_hidden_layers;
        let ne = cfg.num_experts;
        let mut experts = Vec::new();
        let mut owned: Vec<Vec<u8>> = Vec::new();
        for l in 0..=nl {
            let lp = pre.layer(l, nl);
            let gname = |e: usize, w: &str| format!("{lp}mlp.experts.{e}.{w}_proj.weight");
            let fused = format!("{lp}mlp.experts.gate_up_proj");
            let has_per = ws.tensor(&gname(0, "gate")).is_some();
            let has_fused = ws.tensor(&fused).is_some() || ws.tensor(&format!("{fused}.weight")).is_some();
            if !has_per && !has_fused {
                if l == nl {
                    break; // no MTP experts in this checkpoint
                }
                bail!("layer {l}: no routed expert weights found ({})", gname(0, "gate"));
            }
            let mut row = Vec::with_capacity(ne);
            if has_per && ws.tensor(&gname(0, "gate")).unwrap().dtype == DType::F8E4M3 {
                for e in 0..ne {
                    let g = mat_from(ws.as_ref(), &gname(e, "gate"))?.ok_or_else(|| anyhow!("{} missing", gname(e, "gate")))?;
                    let u = mat_from(ws.as_ref(), &gname(e, "up"))?.ok_or_else(|| anyhow!("{} missing", gname(e, "up")))?;
                    let d = mat_from(ws.as_ref(), &gname(e, "down"))?.ok_or_else(|| anyhow!("{} missing", gname(e, "down")))?;
                    row.push(ExpertHost { gate: g, up: u, down: d });
                }
            } else {
                // BF16/F32 -> quantize into owned canonical slots
                let (h, i) = (cfg.hidden_size, cfg.moe_intermediate_size);
                let get = |name: &str| crate::gpu::host_f32(ws.as_ref(), name);
                let (gu_all, dn_all): (Option<Vec<f32>>, Option<Vec<f32>>) = if has_per {
                    (None, None)
                } else {
                    let gu = get(&fused).or_else(|_| get(&format!("{fused}.weight")))?;
                    let dn_name = format!("{lp}mlp.experts.down_proj");
                    let dn = get(&dn_name).or_else(|_| get(&format!("{dn_name}.weight")))?;
                    (Some(gu), Some(dn))
                };
                let slots: Vec<Result<Vec<u8>>> = (0..ne)
                    .into_par_iter()
                    .map(|e| -> Result<Vec<u8>> {
                        let (g, u, d) = if has_per {
                            (get(&gname(e, "gate"))?, get(&gname(e, "up"))?, get(&gname(e, "down"))?)
                        } else {
                            let gu = gu_all.as_ref().unwrap();
                            let dn = dn_all.as_ref().unwrap();
                            let base = e * 2 * i * h;
                            (gu[base..base + i * h].to_vec(), gu[base + i * h..base + 2 * i * h].to_vec(), dn[e * h * i..(e + 1) * h * i].to_vec())
                        };
                        let mut slot = vec![0u8; layout.total];
                        let (gq, gs) = fp8::quantize_block(&g, i, h);
                        let (uq, us) = fp8::quantize_block(&u, i, h);
                        let (dq, ds) = fp8::quantize_block(&d, h, i);
                        slot[layout.gate_off..layout.gate_off + gq.len()].copy_from_slice(&gq);
                        slot[layout.up_off..layout.up_off + uq.len()].copy_from_slice(&uq);
                        slot[layout.down_off..layout.down_off + dq.len()].copy_from_slice(&dq);
                        slot[layout.gate_s_off..layout.gate_s_off + gs.len() * 4].copy_from_slice(bytemuck::cast_slice(&gs));
                        slot[layout.up_s_off..layout.up_s_off + us.len() * 4].copy_from_slice(bytemuck::cast_slice(&us));
                        slot[layout.down_s_off..layout.down_s_off + ds.len() * 4].copy_from_slice(bytemuck::cast_slice(&ds));
                        Ok(slot)
                    })
                    .collect();
                for s in slots {
                    let s = s?;
                    row.push(unsafe { layout.host_view(s.as_ptr()) });
                    owned.push(s);
                }
            }
            experts.push(row);
        }
        Ok(Self { _ws: ws, layout, experts, _owned: owned, num_experts: ne })
    }
}

fn copy_mat(m: &Fp8MatHost, dst_data: &mut [u8], dst_scale: &mut [u8]) {
    unsafe {
        let n = m.data_bytes();
        std::ptr::copy_nonoverlapping(m.data, dst_data.as_mut_ptr(), n);
        let sb = m.scale_count() * 4;
        std::ptr::copy_nonoverlapping(m.scale_inv as *const u8, dst_scale.as_mut_ptr(), sb);
    }
}

impl ExpertStore for CheckpointExpertStore {
    fn expert_host(&self, id: ExpertId) -> ExpertHost {
        self.experts[id.layer as usize][id.expert as usize]
    }
    fn pack_expert(&self, id: ExpertId, dst: &mut [u8]) {
        let l = &self.layout;
        assert!(dst.len() >= l.total);
        let e = self.expert_host(id);
        let m = l.hidden * l.inter;
        let s = l.hidden.div_ceil(128) * l.inter.div_ceil(128) * 4;
        let (a, rest) = dst.split_at_mut(l.up_off);
        let (b, rest) = rest.split_at_mut(m);
        let (c, rest) = rest.split_at_mut(m);
        let (gs, rest) = rest.split_at_mut(s);
        let (us, rest) = rest.split_at_mut(s);
        let (ds, _) = rest.split_at_mut(s);
        copy_mat(&e.gate, &mut a[..m], gs);
        copy_mat(&e.up, b, us);
        copy_mat(&e.down, c, ds);
    }
    fn layout(&self) -> ExpertSlotLayout {
        self.layout
    }
    fn num_moe_layers(&self) -> usize {
        self.experts.len()
    }
    fn num_experts(&self) -> usize {
        self.num_experts
    }
}
