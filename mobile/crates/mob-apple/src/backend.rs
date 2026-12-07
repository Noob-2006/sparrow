//! `MslBackend<D>`: the mob-core `Backend` implemented with the mob-apple MSL kernels. All op -> kernel planning
//! (grids, threadgroup sizes, argument binding, MoE job grouping, chunk/scan split) lives here, shared by the real
//! Metal device and the host-shim CPU execution, so what the Windows tests exercise is the Mac's dispatch plan.
use crate::dispatch::{Arg, Dispatcher, Launch};
use crate::kernels::*;
use mob_core::backend::{unsupported, ExpertJob, GateAct, ResOp};
use mob_core::{Backend, BackendCaps, Buf, MemKind, MobError, Op, QType, Result, WeightRef};
use std::sync::{Arc, Mutex};

pub struct MslBackend<D: Dispatcher> {
    pub d: D,
    /// grown-on-demand scratch for MoE intermediates (n_jobs x inter f32)
    scratch: Mutex<Option<Buf>>,
    /// use the Metal-4 neural-accelerator GEMM when the library has it (M5)
    pub use_mpp: bool,
    /// n_tok threshold above which matvec switches from the simdgroup-reduction GEMV to the tiled GEMM
    pub gemm_min_tok: usize,
    /// MoE calls with n_tok <= MOE_TMAX use the expert-batched kernels (each expert's bytes read once per call)
    pub moe_batched: bool,
    /// dispatch-plan accounting: weight bytes the kernels read (GEMV reads a weight once per <= 8 tokens),
    /// launches, MoE calls; printed on drop when MOB_APPLE_STATS is set
    pub stats: Mutex<PlanStats>,
}

#[derive(Default, Clone, Debug)]
pub struct PlanStats {
    pub launches: u64,
    /// host<->device synchronisations (Metal: commit + waitUntilCompleted of the open command buffer)
    pub syncs: u64,
    launches_at_sync: u64,
    /// uploads routed through a staging buffer + queued copy because launches were pending
    pub staged_uploads: u64,
    pub matvec_calls: u64,
    pub matvec_weight_bytes: u64,
    pub moe_calls: u64,
    pub moe_weight_bytes: u64,
    /// MoE weight bytes the per-(token, expert) kernels would have read for the same calls
    pub moe_weight_bytes_unbatched: u64,
    /// histogram of n_tok per matvec call (index min(n_tok, 16))
    pub ntok_hist: [u64; 17],
}

impl<D: Dispatcher> Drop for MslBackend<D> {
    fn drop(&mut self) {
        if std::env::var_os("MOB_APPLE_STATS").is_some() {
            let s = self.stats.lock().unwrap();
            eprintln!(
                "mob-apple plan stats: launches {} syncs {} staged-uploads {} | matvec {} calls {:.3} GB weights | moe {} calls {:.3} GB weights (per-token kernels would read {:.3} GB) | n_tok hist {:?}",
                s.launches,
                s.syncs,
                s.staged_uploads,
                s.matvec_calls,
                s.matvec_weight_bytes as f64 / 1e9,
                s.moe_calls,
                s.moe_weight_bytes as f64 / 1e9,
                s.moe_weight_bytes_unbatched as f64 / 1e9,
                &s.ntok_hist[..9]
            );
        }
    }
}

fn cdiv(a: usize, b: usize) -> u32 {
    a.div_ceil(b) as u32
}

impl<D: Dispatcher> MslBackend<D> {
    pub fn new(d: D) -> Self {
        let use_mpp = MPP_KERNELS.iter().all(|k| d.has_kernel(k));
        MslBackend { d, scratch: Mutex::new(None), use_mpp, gemm_min_tok: 9, moe_batched: true, stats: Mutex::new(PlanStats::default()) }
    }

    fn launch(&self, l: &Launch) -> Result<()> {
        self.stats.lock().unwrap().launches += 1;
        self.d.launch(l)
    }

    fn scratch(&self, bytes: usize) -> Result<Buf> {
        let mut g = self.scratch.lock().unwrap();
        if g.as_ref().is_none_or(|b| b.len < bytes) {
            *g = Some(self.d.alloc(bytes.next_power_of_two().max(1 << 16), MemKind::Unified)?);
        }
        Ok(g.as_ref().unwrap().slice(0, bytes))
    }

    /// Bytes or buffer for a small table (Metal setBytes is limited to 4 KB).
    fn table<'a>(&self, bytes: Vec<u8>, hold: &'a mut Option<Buf>) -> Result<Arg<'a>> {
        if bytes.len() <= 4096 {
            return Ok(Arg::Bytes(bytes));
        }
        let b = self.d.alloc(bytes.len(), MemKind::Unified)?;
        unsafe { b.as_bytes_mut().copy_from_slice(&bytes) };
        *hold = Some(b);
        Ok(Arg::Buf(hold.as_ref().unwrap()))
    }

    /// y[n_tok][rows] = x[n_tok][cols] . W^T with a weight already bound as a device buffer.
    pub fn matvec_buf(&self, wb: &Buf, qt: u32, rows: usize, cols: usize, x: &Buf, y: &Buf, n_tok: usize) -> Result<()> {
        if cols % 256 != 0 {
            return unsupported(format!("metal matvec: cols {cols} not a multiple of 256"));
        }
        let a = MvArgs { rows: rows as u32, cols: cols as u32, n_tok: n_tok as u32, qt };
        let sfx = qt_suffix(qt);
        if n_tok < self.gemm_min_tok {
            let l = Launch::new(
                format!("mv_{sfx}"),
                vec![Arg::Buf(wb), Arg::Buf(x), Arg::Buf(y), Arg::Bytes(pod_bytes(&a))],
                [cdiv(rows, (MV_NSG * MV_NR) as usize), cdiv(n_tok, MV_MT as usize), 1],
                32 * MV_NSG,
                0,
            );
            return self.launch(&l);
        }
        let mpp = self.use_mpp && matches!(qt, QT_Q6_K | QT_Q5_K | QT_Q8_0);
        let (name, r, t, shm) =
            if mpp { (format!("mm_mpp_{sfx}"), MPP_R, MPP_T, MPP_SHMEM) } else { (format!("mm_{sfx}"), MM_R, MM_T, MM_SHMEM) };
        let l = Launch::new(
            name,
            vec![Arg::Buf(wb), Arg::Buf(x), Arg::Buf(y), Arg::Bytes(pod_bytes(&a))],
            [cdiv(rows, r as usize), cdiv(n_tok, t as usize), 1],
            128,
            shm,
        );
        self.launch(&l)
    }

    /// Interleaved MRoPE / YaRN RoPE (Custom op of the QSA layers): inv_freq (rot/2, host-computed, YaRN-adjusted),
    /// positions i32 [n_tok][3], sections e.g. [11, 11, 10], attention scaling multiplies cos/sin.
    #[allow(clippy::too_many_arguments)]
    pub fn mrope(&self, x: &Buf, pos3: &Buf, n_tok: usize, n_heads: usize, head_dim: usize, inv_freq: &[f32], sections: [u32; 3], attn_scale: f32) -> Result<()> {
        let rot = inv_freq.len() * 2;
        let a = RopeArgs {
            n_tok: n_tok as u32,
            n_heads: n_heads as u32,
            head_dim: head_dim as u32,
            rot_dims: rot as u32,
            theta: 0.0,
            attn_scale,
            sec: sections,
            pad: [0; 3],
        };
        let l = Launch::new(
            "rope",
            vec![Arg::Buf(x), Arg::Buf(pos3), Arg::Bytes(pod_bytes(&a)), Arg::Bytes(slice_bytes(inv_freq))],
            [n_heads as u32, n_tok as u32, 1],
            (rot / 2) as u32,
            0,
        );
        self.launch(&l)
    }

    /// Indexer scoring with f16 compressed keys (the bandwidth-saving storage; Op::QsaIndexerScore is f32).
    pub fn qsa_index_f16(&self, q: &Buf, kc_f16: &Buf, score: &Buf, n_tok: usize, heads: usize, d: usize, n_groups: usize) -> Result<()> {
        self.qsa_index(q, kc_f16, score, n_tok, heads, d, n_groups, true)
    }
    /// Sparse attention with f16 K/V cache.
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_attn_f16(&self, q: &Buf, k: &Buf, v: &Buf, idx: &Buf, out: &Buf, n_tok: usize, n_q: usize, n_kv: usize, head_dim: usize, n_sel: usize, kv_len: usize) -> Result<()> {
        self.qsa_attn(q, k, v, idx, out, n_tok, n_q, n_kv, head_dim, n_sel, kv_len, true)
    }

    #[allow(clippy::too_many_arguments)]
    fn qsa_index(&self, q: &Buf, kc: &Buf, score: &Buf, n_tok: usize, heads: usize, d: usize, n_groups: usize, f16: bool) -> Result<()> {
        if d % 32 != 0 || d > 256 || heads * d > 1024 {
            return unsupported("qsa indexer shape");
        }
        let a = QsaArgs { n_tok: n_tok as u32, heads: heads as u32, d: d as u32, n_groups: n_groups as u32, ..Default::default() };
        let l = Launch::new(
            if f16 { "qsa_index_f16" } else { "qsa_index_f32" },
            vec![Arg::Buf(q), Arg::Buf(kc), Arg::Buf(score), Arg::Bytes(pod_bytes(&a))],
            [cdiv(n_groups, (QSA_NSG * QSA_GPS) as usize), n_tok as u32, 1],
            32 * QSA_NSG,
            (heads * d * 4) as u32,
        );
        self.launch(&l)
    }

    #[allow(clippy::too_many_arguments)]
    fn qsa_attn(&self, q: &Buf, k: &Buf, v: &Buf, idx: &Buf, out: &Buf, n_tok: usize, n_q: usize, n_kv: usize, hd: usize, n_sel: usize, kv_len: usize, f16: bool) -> Result<()> {
        if hd % 32 != 0 || hd > 256 || n_q % n_kv != 0 {
            return unsupported("qsa attention shape");
        }
        let a = QsaArgs {
            n_tok: n_tok as u32,
            heads: n_q as u32,
            d: hd as u32,
            n_groups: 0,
            n_kv: n_kv as u32,
            n_sel: n_sel as u32,
            kv_len: kv_len as u32,
            pad: 0,
        };
        let l = Launch::new(
            if f16 { "qsa_attn_f16" } else { "qsa_attn_f32" },
            vec![Arg::Buf(q), Arg::Buf(k), Arg::Buf(v), Arg::Buf(idx), Arg::Buf(out), Arg::Bytes(pod_bytes(&a))],
            [n_q as u32, n_tok as u32, 1],
            32 * QSA_NSG,
            (QSA_NSG as usize * (2 + hd) * 4) as u32,
        );
        self.launch(&l)
    }

    /// Gated DeltaNet over n_tok tokens: chunked kernel for whole 16-token chunks when n_tok >= 32, scan for the rest.
    #[allow(clippy::too_many_arguments)]
    pub fn deltanet(&self, q: &Buf, k: &Buf, v: &Buf, g: &Buf, beta: &Buf, state: &Buf, out: &Buf, n_tok: usize, hv: usize, dk: usize, dv: usize, allow_chunk: bool) -> Result<()> {
        if dk != DN_DK || dv % 32 != 0 {
            return unsupported(format!("deltanet dk={dk} dv={dv} (kernels need dk=128, dv%32==0)"));
        }
        let tc = if allow_chunk && n_tok >= 2 * DN_C { n_tok / DN_C * DN_C } else { 0 };
        let run = |kern: &str, t0: usize, nt: usize, shm: u32| -> Result<()> {
            let a = DnArgs { n_tok: nt as u32, hv: hv as u32, dk: dk as u32, dv: dv as u32 };
            let (qs, ks, vs) = (q.slice(t0 * hv * dk * 4, nt * hv * dk * 4), k.slice(t0 * hv * dk * 4, nt * hv * dk * 4), v.slice(t0 * hv * dv * 4, nt * hv * dv * 4));
            let (gs, bs, os) = (g.slice(t0 * hv * 4, nt * hv * 4), beta.slice(t0 * hv * 4, nt * hv * 4), out.slice(t0 * hv * dv * 4, nt * hv * dv * 4));
            let l = Launch::new(
                kern,
                vec![Arg::Buf(&qs), Arg::Buf(&ks), Arg::Buf(&vs), Arg::Buf(&gs), Arg::Buf(&bs), Arg::Buf(state), Arg::Buf(&os), Arg::Bytes(pod_bytes(&a))],
                [hv as u32, (dv / 32) as u32, 1],
                128,
                shm,
            );
            self.launch(&l)
        };
        if tc > 0 {
            run("deltanet_chunk", 0, tc, DN_CHUNK_SHMEM)?;
        }
        if n_tok > tc {
            run("deltanet_scan", tc, n_tok - tc, DN_SCAN_SHMEM)?;
        }
        Ok(())
    }

    /// Top-k per row; `by_index` returns the selected indices sorted ascending (QSA block list),
    /// otherwise by value descending, ties to the lower index (router).
    pub fn topk(&self, x: &Buf, idx: &Buf, val: &Buf, rows: usize, n: usize, k: usize, by_index: bool) -> Result<()> {
        if k == 0 || k > TOPK_CAP as usize || k > n {
            return unsupported(format!("topk k={k} n={n}"));
        }
        let a = TopKArgs { rows: rows as u32, n: n as u32, k: k as u32, order: by_index as u32 };
        let l = Launch::new(
            "topk",
            vec![Arg::Buf(x), Arg::Buf(idx), Arg::Buf(val), Arg::Bytes(pod_bytes(&a))],
            [rows as u32, 1, 1],
            TOPK_TG,
            TOPK_SHMEM,
        );
        self.launch(&l)
    }

    fn ew(&self, kern: &str, bufs: &[&Buf], a: EwArgs, n: usize) -> Result<()> {
        let mut args: Vec<Arg> = bufs.iter().map(|b| Arg::Buf(b)).collect();
        args.push(Arg::Bytes(pod_bytes(&a)));
        self.launch(&Launch::new(kern, args, [cdiv(n, 256), 1, 1], 256, 0))
    }
}

fn norm_tg(n: usize) -> u32 {
    (n.next_power_of_two().clamp(32, 256)) as u32
}

impl<D: Dispatcher> Backend for MslBackend<D> {
    fn name(&self) -> &str {
        self.d.name()
    }
    fn caps(&self) -> BackendCaps {
        BackendCaps {
            matvec_qtypes: vec![QType::Q6_K, QType::Q5_K, QType::Q8_0, QType::F16, QType::BF16, QType::F32],
            moe_qtypes: vec![QType::Q6_K, QType::Q5_K, QType::Q8_0, QType::F16, QType::BF16, QType::F32],
            ops: vec![
                "RmsNorm", "RmsNormGated", "L2Norm", "Rope", "SiluMul", "Sigmoid", "Axpy", "Softmax", "TopK", "Conv1dCausal",
                "DeltaNet", "QsaIndexerScore", "QsaAttention", "HcMix", "HcInject",
                // device-resident forward (ResOp)
                "CopyRows", "Scale", "Fill", "GateMul", "HcPreAct", "DeltaNetGates", "PleGate",
            ],
            max_buffer: self.d.max_buffer(),
            unified_memory: self.d.unified_memory(),
            max_batch: 4096,
        }
    }
    fn alloc(&self, bytes: usize, kind: MemKind) -> Result<Buf> {
        self.d.alloc(bytes, kind)
    }
    fn upload(&self, dst: &Buf, off: usize, src: &[u8]) -> Result<()> {
        // Unified memory: a plain CPU store, unless launches are queued since the last sync. With sync() as the only
        // commit point (Metal), a queued kernel may still read `dst` (e.g. the resident forward reuses its small
        // position buffer for several RoPE launches in one batch), so the bytes go through a staging buffer and a
        // queued copy kernel instead: queue order == program order, no host wait.
        let pending = {
            let s = self.stats.lock().unwrap();
            s.launches > s.launches_at_sync
        };
        if pending && src.len() % 4 == 0 && off % 4 == 0 && !src.is_empty() && src.len() <= (1 << 20) {
            let n = src.len() / 4;
            let stage = self.d.alloc(src.len(), MemKind::Unified)?;
            unsafe { stage.as_bytes_mut().copy_from_slice(src) };
            let d = dst.slice(off, src.len());
            self.stats.lock().unwrap().staged_uploads += 1;
            return self.op_res(&ResOp::CopyRows { rows: 1, n, src_stride: n, dst_stride: n }, &[&stage, &d]);
        }
        if pending {
            self.sync()?;
        }
        let p = dst.host_ptr().ok_or_else(|| MobError::Unsupported("upload to private buffer".into()))?;
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), p.add(off), src.len()) };
        Ok(())
    }
    fn download(&self, src: &Buf, off: usize, dst: &mut [u8]) -> Result<()> {
        self.sync()?;
        let p = src.host_ptr().ok_or_else(|| MobError::Unsupported("download from private buffer".into()))?;
        unsafe { std::ptr::copy_nonoverlapping(p.add(off), dst.as_mut_ptr(), dst.len()) };
        Ok(())
    }
    fn matvec(&self, w: &WeightRef, x: &Buf, y: &Buf, n_tok: usize) -> Result<()> {
        let qt = qt_id(w.qtype).ok_or_else(|| MobError::Unsupported(format!("metal matvec qtype {:?}", w.qtype)))?;
        let wb = self.d.wrap_weight(w)?;
        {
            let mut s = self.stats.lock().unwrap();
            s.matvec_calls += 1;
            s.ntok_hist[n_tok.min(16)] += 1;
            // GEMV: one pass over W per 8 tokens; GEMM: one pass per 32-token tile column (L2 reuse ignored)
            let passes = if n_tok < self.gemm_min_tok { n_tok.div_ceil(MV_MT as usize) } else { n_tok.div_ceil(MM_T as usize) };
            s.matvec_weight_bytes += (w.nbytes() * passes) as u64;
        }
        self.matvec_buf(&wb, qt, w.shape[0], w.shape[1], x, y, n_tok)
    }

    fn moe_experts(&self, jobs: &[ExpertJob], x: &Buf, y: &Buf) -> Result<()> {
        if jobs.is_empty() {
            return Ok(());
        }
        let hidden = jobs[0].gate.shape[1];
        let inter = jobs[0].gate.shape[0];
        if hidden % 256 != 0 || inter % 256 != 0 {
            return unsupported("moe shapes must be multiples of 256");
        }
        // sort by token (stable): moe_down owns output rows and flushes on token change
        let mut order: Vec<usize> = (0..jobs.len()).collect();
        order.sort_by_key(|&i| jobs[i].token);
        struct W {
            g: Buf,
            u: Buf,
            dn: Buf,
            desc: MoeJobDesc,
        }
        let mut ws = Vec::with_capacity(jobs.len());
        for &i in &order {
            let j = &jobs[i];
            if j.gate.shape != [inter, hidden] || j.up.shape != [inter, hidden] || j.down.shape != [hidden, inter] {
                return unsupported("moe: mixed expert shapes in one call");
            }
            let q = |w: &WeightRef| qt_id(w.qtype).ok_or_else(|| MobError::Unsupported(format!("moe qtype {:?}", w.qtype)));
            let (gq, uq, dq) = (q(&j.gate)?, q(&j.up)?, q(&j.down)?);
            let (g, u, dn) = (self.d.wrap_weight(&j.gate)?, self.d.wrap_weight(&j.up)?, self.d.wrap_weight(&j.down)?);
            let desc = MoeJobDesc {
                gate_off: g.off as u64,
                up_off: u.off as u64,
                down_off: dn.off as u64,
                gate_qt: gq,
                up_qt: uq,
                down_qt: dq,
                token: j.token,
                weight: j.weight,
                pad: 0,
            };
            ws.push(W { g, u, dn, desc });
        }
        // same storage: one Arc (arena / cached no-copy buffer) or two wrappers over the same host bytes
        let same = |a: &Buf, b: &Buf| {
            Arc::ptr_eq(&a.storage, &b.storage) || matches!((a.storage.host_ptr(), b.storage.host_ptr()), (Some(p), Some(q)) if p == q && a.storage.len() == b.storage.len())
        };
        let n_tok = ws.iter().map(|w| w.desc.token as usize + 1).max().unwrap_or(0);
        let job_bytes = |i: usize| (jobs[order[i]].gate.nbytes() + jobs[order[i]].up.nbytes() + jobs[order[i]].down.nbytes()) as u64;
        let unbatched: u64 = (0..ws.len()).map(job_bytes).sum();
        let mut read_bytes = 0u64;
        if self.moe_batched && n_tok <= MOE_TMAX as usize {
            // Expert-batched, bindless path (decode and MTP verify): one job per (expert, <= MOE_BT tokens) holding
            // absolute weight addresses => one moe_gate_up_b + one moe_down_b for the whole call, whatever buffers
            // the experts live in. An expert used by k tokens is read once (k <= MOE_BT) instead of k times.
            let mut bj: Vec<MoeBJob> = Vec::new();
            let mut uses: Vec<Buf> = Vec::new();
            for (i, w) in ws.iter().enumerate() {
                let (ga, ua, da) = (self.d.device_addr(&w.g)?, self.d.device_addr(&w.u)?, self.d.device_addr(&w.dn)?);
                for b in [&w.g, &w.u, &w.dn] {
                    if !uses.iter().any(|u| same(u, b)) {
                        uses.push(Buf::new(b.storage.clone()));
                    }
                }
                let d = &w.desc;
                let k = bj.iter().position(|b| b.gate == ga && b.up == ua && b.down == da && (b.nt as usize) < MOE_BT as usize);
                let b = match k {
                    Some(k) => &mut bj[k],
                    None => {
                        read_bytes += job_bytes(i);
                        bj.push(MoeBJob { gate: ga, up: ua, down: da, gate_qt: d.gate_qt, up_qt: d.up_qt, down_qt: d.down_qt, ..Default::default() });
                        bj.last_mut().unwrap()
                    }
                };
                b.tok[b.nt as usize] = d.token;
                b.w[b.nt as usize] = d.weight;
                b.nt += 1;
            }
            let n = bj.len();
            let hs = self.scratch(n * MOE_BT as usize * inter * 4)?;
            let a = MoeArgs { n_jobs: n as u32, hidden: hidden as u32, inter: inter as u32, pad: n_tok as u32 };
            let mut hold = None;
            let tab = self.table(slice_bytes(&bj), &mut hold)?;
            let mut l = Launch::new(
                "moe_gate_up_b",
                vec![Arg::Buf(x), Arg::Buf(&hs), tab, Arg::Bytes(pod_bytes(&a))],
                [cdiv(inter, (MV_NSG * MV_NR) as usize), n as u32, 1],
                32 * MV_NSG,
                0,
            );
            l.uses = uses.clone();
            self.launch(&l)?;
            let mut hold2 = None;
            let tab2 = self.table(slice_bytes(&bj), &mut hold2)?;
            let mut l = Launch::new(
                "moe_down_b",
                vec![Arg::Buf(&hs), Arg::Buf(y), tab2, Arg::Bytes(pod_bytes(&a))],
                [cdiv(hidden, (MV_NSG * MV_NR) as usize), 1, 1],
                32 * MV_NSG,
                0,
            );
            l.uses = uses;
            self.launch(&l)?;
            let mut st = self.stats.lock().unwrap();
            st.moe_calls += 1;
            st.moe_weight_bytes += read_bytes;
            st.moe_weight_bytes_unbatched += unbatched;
            return Ok(());
        }
        {
            let mut st = self.stats.lock().unwrap();
            st.moe_calls += 1;
            st.moe_weight_bytes += unbatched;
            st.moe_weight_bytes_unbatched += unbatched;
        }
        // per-(token, expert) path (prefill): group consecutive jobs whose gate/up/down live in the same three buffers
        let h = self.scratch(jobs.len() * inter * 4)?;
        let mut s = 0;
        while s < ws.len() {
            let mut e = s + 1;
            while e < ws.len() && same(&ws[e].g, &ws[s].g) && same(&ws[e].u, &ws[s].u) && same(&ws[e].dn, &ws[s].dn) {
                e += 1;
            }
            let n = e - s;
            let descs: Vec<MoeJobDesc> = ws[s..e].iter().map(|w| w.desc).collect();
            let mut hold = None;
            let tab = self.table(slice_bytes(&descs), &mut hold)?;
            let a = MoeArgs { n_jobs: n as u32, hidden: hidden as u32, inter: inter as u32, pad: 0 };
            let (gb, ub, db) = (Buf::new(ws[s].g.storage.clone()), Buf::new(ws[s].u.storage.clone()), Buf::new(ws[s].dn.storage.clone()));
            let hs = h.slice(0, n * inter * 4);
            self.launch(&Launch::new(
                "moe_gate_up",
                vec![Arg::Buf(&gb), Arg::Buf(&ub), Arg::Buf(x), Arg::Buf(&hs), tab, Arg::Bytes(pod_bytes(&a))],
                [cdiv(inter, (MV_NSG * MV_NR) as usize), n as u32, 1],
                32 * MV_NSG,
                0,
            ))?;
            let mut hold2 = None;
            let tab2 = self.table(slice_bytes(&descs), &mut hold2)?;
            self.launch(&Launch::new(
                "moe_down",
                vec![Arg::Buf(&db), Arg::Buf(&hs), Arg::Buf(y), tab2, Arg::Bytes(pod_bytes(&a))],
                [cdiv(hidden, (MV_NSG * MV_NR) as usize), 1, 1],
                32 * MV_NSG,
                0,
            ))?;
            // the scratch is reused by the next group: on Metal, launches on one encoder execute in order
            // (hazard-tracked shared buffer), on the host they are synchronous.
            s = e;
        }
        Ok(())
    }

    fn op(&self, op: &Op, a: &[&Buf]) -> Result<()> {
        match *op {
            Op::RmsNorm { rows, n, group, eps } => {
                if group == 0 || n % group != 0 {
                    return unsupported("rmsnorm group");
                }
                let na = NormArgs { rows: rows as u32, n: n as u32, group: group as u32, eps, ..Default::default() };
                self.launch(&Launch::new(
                    "rmsnorm",
                    vec![Arg::Buf(a[0]), Arg::Buf(a[1]), Arg::Buf(a[2]), Arg::Bytes(pod_bytes(&na))],
                    [(rows * (n / group)) as u32, 1, 1],
                    norm_tg(group),
                    32 * 4,
                ))
            }
            Op::RmsNormGated { rows, n, eps, act } => {
                let na = NormArgs { rows: rows as u32, n: n as u32, group: n as u32, eps, act: (act == GateAct::Silu) as u32, pad: [0; 3] };
                self.launch(&Launch::new(
                    "rmsnorm_gated",
                    vec![Arg::Buf(a[0]), Arg::Buf(a[1]), Arg::Buf(a[2]), Arg::Buf(a[3]), Arg::Bytes(pod_bytes(&na))],
                    [rows as u32, 1, 1],
                    norm_tg(n),
                    32 * 4,
                ))
            }
            Op::L2Norm { rows, n, eps } => {
                let na = NormArgs { rows: rows as u32, n: n as u32, group: n as u32, eps, ..Default::default() };
                self.launch(&Launch::new("l2norm", vec![Arg::Buf(a[0]), Arg::Bytes(pod_bytes(&na))], [rows as u32, 1, 1], norm_tg(n), 32 * 4))
            }
            Op::Rope { n_tok, n_heads, head_dim, rot_dims, theta } => {
                // identical f32 formula to the CPU reference => bit-identical frequencies
                let inv: Vec<f32> = (0..rot_dims / 2).map(|i| 1.0 / theta.powf(2.0 * i as f32 / rot_dims as f32)).collect();
                let ra = RopeArgs {
                    n_tok: n_tok as u32,
                    n_heads: n_heads as u32,
                    head_dim: head_dim as u32,
                    rot_dims: rot_dims as u32,
                    theta,
                    attn_scale: 1.0,
                    sec: [0; 3],
                    pad: [0; 3],
                };
                self.launch(&Launch::new(
                    "rope",
                    vec![Arg::Buf(a[0]), Arg::Buf(a[1]), Arg::Bytes(pod_bytes(&ra)), Arg::Bytes(slice_bytes(&inv))],
                    [n_heads as u32, n_tok as u32, 1],
                    (rot_dims / 2) as u32,
                    0,
                ))
            }
            Op::SiluMul { n } => self.ew("silu_mul", &[a[0], a[1], a[2]], EwArgs { n: n as u32, ..Default::default() }, n),
            Op::Sigmoid { n } => self.ew("sigmoid_ip", &[a[0]], EwArgs { n: n as u32, ..Default::default() }, n),
            Op::Axpy { n, alpha } => self.ew("axpy", &[a[0], a[1]], EwArgs { n: n as u32, alpha, ..Default::default() }, n),
            Op::Softmax { rows, n } => {
                let ea = EwArgs { n: (rows * n) as u32, alpha: 0.0, rows: rows as u32, cols: n as u32 };
                self.launch(&Launch::new("softmax_rows", vec![Arg::Buf(a[0]), Arg::Bytes(pod_bytes(&ea))], [rows as u32, 1, 1], 256, 32 * 4))
            }
            Op::TopK { rows, n, k } => self.topk(a[0], a[1], a[2], rows, n, k, false),
            Op::Conv1dCausal { n_tok, channels, kernel, dilation, silu } => {
                let ca = ConvArgs { n_tok: n_tok as u32, channels: channels as u32, ksize: kernel as u32, dilation: dilation as u32, silu: silu as u32, pad: [0; 3] };
                self.launch(&Launch::new(
                    "conv1d_causal",
                    vec![Arg::Buf(a[0]), Arg::Buf(a[1]), Arg::Buf(a[2]), Arg::Buf(a[3]), Arg::Bytes(pod_bytes(&ca))],
                    [cdiv(channels, 128), 1, 1],
                    128,
                    0,
                ))
            }
            Op::DeltaNet { n_tok, n_v_heads, dk, dv } => self.deltanet(a[0], a[1], a[2], a[3], a[4], a[5], a[6], n_tok, n_v_heads, dk, dv, true),
            Op::QsaIndexerScore { n_tok, heads, d, n_groups } => self.qsa_index(a[0], a[1], a[2], n_tok, heads, d, n_groups, false),
            Op::QsaAttention { n_tok, n_q, n_kv, head_dim, n_sel, kv_len } => {
                self.qsa_attn(a[0], a[1], a[2], a[3], a[4], n_tok, n_q, n_kv, head_dim, n_sel, kv_len, false)
            }
            Op::HcMix { n_tok, streams, hidden } => {
                let ha = HcArgs { n_tok: n_tok as u32, streams: streams as u32, hidden: hidden as u32, pad: 0 };
                self.launch(&Launch::new(
                    "hc_mix",
                    vec![Arg::Buf(a[0]), Arg::Buf(a[1]), Arg::Buf(a[2]), Arg::Bytes(pod_bytes(&ha))],
                    [cdiv(hidden, 256), n_tok as u32, 1],
                    256,
                    0,
                ))
            }
            Op::HcInject { n_tok, streams, hidden } => {
                let ha = HcArgs { n_tok: n_tok as u32, streams: streams as u32, hidden: hidden as u32, pad: 0 };
                self.launch(&Launch::new(
                    "hc_inject",
                    vec![Arg::Buf(a[0]), Arg::Buf(a[1]), Arg::Buf(a[2]), Arg::Bytes(pod_bytes(&ha))],
                    [cdiv(streams * hidden, 256), n_tok as u32, 1],
                    256,
                    0,
                ))
            }
            Op::Custom(ref s) => unsupported(format!("{}: custom op {s} (use the typed MslBackend methods)", self.d.name())),
        }
    }
    /// No-copy MTLBuffers alias the mmap pages, so normally nothing is owned; only fallback copies are reported.
    fn owned_weights(&self) -> Vec<u64> {
        self.d.owned_weights()
    }
    fn op_res(&self, op: &ResOp, a: &[&Buf]) -> Result<()> {
        let ew = |kern: &str, bufs: &[&Buf], ra: ResArgs, n: usize, grid_y: usize| -> Result<()> {
            if n == 0 || grid_y == 0 {
                return Ok(());
            }
            let mut args: Vec<Arg> = bufs.iter().map(|b| Arg::Buf(b)).collect();
            args.push(Arg::Bytes(pod_bytes(&ra)));
            self.launch(&Launch::new(kern, args, [cdiv(n, 256), grid_y as u32, 1], 256, 0))
        };
        match *op {
            ResOp::CopyRows { rows, n, src_stride, dst_stride } => {
                let ra = ResArgs { n_tok: rows as u32, n: n as u32, a0: src_stride as u32, a1: dst_stride as u32, ..Default::default() };
                ew("copy_rows", &[a[0], a[1]], ra, n, rows)
            }
            ResOp::Scale { n, alpha } => ew("scale_ip", &[a[0]], ResArgs { n: n as u32, alpha, ..Default::default() }, n, 1),
            ResOp::Fill { n, value } => ew("fill_f32", &[a[0]], ResArgs { n: n as u32, alpha: value, ..Default::default() }, n, 1),
            ResOp::GateMul { n } => ew("gate_mul", &[a[0], a[1]], ResArgs { n: n as u32, ..Default::default() }, n, 1),
            ResOp::HcPreAct { n_tok, dr, rank, streams, inject } => {
                let ra = ResArgs { n_tok: n_tok as u32, a0: dr as u32, a1: rank as u32, a2: streams as u32, flag: inject as u32, ..Default::default() };
                ew("hc_preact", &[a[0], a[1], a[2]], ra, rank + streams, n_tok)
            }
            ResOp::DeltaNetGates { n_tok, n_v_heads } => {
                let ra = ResArgs { n_tok: n_tok as u32, a0: n_v_heads as u32, ..Default::default() };
                ew("dn_gates", &[a[0], a[1], a[2], a[3], a[4]], ra, n_tok * n_v_heads, 1)
            }
            ResOp::PleGate { n_tok, streams, hidden } => {
                if n_tok == 0 {
                    return Ok(());
                }
                let ra = ResArgs { n_tok: n_tok as u32, a0: streams as u32, a1: hidden as u32, ..Default::default() };
                self.launch(&Launch::new(
                    "ple_gate",
                    vec![Arg::Buf(a[0]), Arg::Buf(a[1]), Arg::Buf(a[2]), Arg::Buf(a[3]), Arg::Bytes(pod_bytes(&ra))],
                    [streams as u32, n_tok as u32, 1],
                    256,
                    32 * 4,
                ))
            }
        }
    }
    fn sync(&self) -> Result<()> {
        // a sync with nothing encoded since the last one is free on Metal (no open command buffer)
        let mut s = self.stats.lock().unwrap();
        if s.launches > s.launches_at_sync {
            s.syncs += 1;
            s.launches_at_sync = s.launches;
        }
        drop(s);
        self.d.sync()
    }
}
