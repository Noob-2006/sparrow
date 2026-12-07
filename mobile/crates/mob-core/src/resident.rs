//! Device-resident forward (`ModelOptions::resident`, `--resident`).
//!
//! Activations, DeltaNet / conv / PLE recurrent state and an f32 KV cache (keys, values, raw and compressed
//! indexer keys) live in backend [`Buf`]s. Every per-layer step is a backend `matvec`, `op` or `moe_experts`
//! call, queued without host round-trips. The host reads back only:
//! * the router logits of each MoE layer (one sync per layer): expert residency / flash I/O is host-side;
//! * the QSA indexer scores of an attention layer once the context exceeds the selection budget
//!   (> 512 complete groups = 2048 tokens); below that every token is selected and no readback is needed;
//! * the final logits and the hidden streams (one sync).
//!
//! So a decode token costs about n_layer + 1 syncs instead of one per matvec (~470 for Qwen4-35B-A3B).
//! Same math as the host path ([`Model::forward`]), op by op; `tests/tiny_golden.rs` checks it through
//! `CpuBackend`. Not supported in this path (it falls back to the host forward): miss policies other than
//! exact, `--mtp-resident`, cross-layer prefetch prediction (demand reads still work). MTP drafting
//! (`mtp_forward`) stays on the host path and uses the downloaded hidden streams.
use crate::backend::*;
use crate::model::{BackendSlot, Ckpt, Hc, Layer, MissPolicy, Model, Output, State};
use std::sync::Arc;

type R<T> = crate::error::Result<T>;

/// Device-side sequence state (per [`State`]).
pub struct DevState {
    dn_s: Vec<Option<Buf>>,
    dn_conv: Vec<Option<Buf>>,
    ple_conv: Option<Buf>,
    k: Vec<Option<Buf>>,
    v: Vec<Option<Buf>>,
    ik: Vec<Option<Buf>>,
    kc: Vec<Option<Buf>>,
    kv_len: usize,
    ctx: usize,
    /// per-token checkpoints for MTP rollback: [slot][layer]
    ck_dn_s: Vec<Vec<Option<Buf>>>,
    ck_dn_conv: Vec<Vec<Option<Buf>>>,
    ck_ple_conv: Vec<Option<Buf>>,
}

const OPS: &[&str] = &[
    "RmsNorm", "RmsNormGated", "L2Norm", "Rope", "Sigmoid", "Axpy", "Conv1dCausal", "DeltaNet", "QsaIndexerScore",
    "QsaAttention", "HcMix", "HcInject", "CopyRows", "Scale", "Fill", "GateMul", "HcPreAct", "DeltaNetGates", "PleGate",
];

enum AnyOp {
    O(Op),
    R(ResOp),
}
impl From<Op> for AnyOp {
    fn from(o: Op) -> Self {
        AnyOp::O(o)
    }
}
impl From<ResOp> for AnyOp {
    fn from(o: ResOp) -> Self {
        AnyOp::R(o)
    }
}

struct Dev<'a> {
    g: parking_lot::MutexGuard<'a, BackendSlot>,
    syncs: u64,
}

impl Dev<'_> {
    /// Named scratch buffer of `n` f32 (reused across calls; grows).
    fn buf(&mut self, name: &'static str, n: usize) -> R<Buf> {
        let bytes = n.max(1) * 4;
        if self.g.named.get(name).map(|b| b.len < bytes).unwrap_or(true) {
            let b = self.g.be.alloc(bytes.next_power_of_two().max(4096), MemKind::HostShared)?;
            self.g.named.insert(name, b);
        }
        Ok(self.g.named[name].slice(0, bytes))
    }
    /// Zero-initialised persistent buffer of `n` f32.
    fn zeros(&mut self, n: usize) -> R<Buf> {
        let b = self.g.be.alloc(n.max(1) * 4, MemKind::HostShared)?;
        self.op(ResOp::Fill { n, value: 0.0 }, &[&b])?;
        Ok(b)
    }
    /// Constant f32 array uploaded once (keyed by its host address; model weights never move).
    fn cst(&mut self, v: &[f32]) -> R<Buf> {
        let key = v.as_ptr() as usize;
        if !self.g.consts.contains_key(&key) {
            let b = self.g.be.alloc(v.len().max(1) * 4, MemKind::HostShared)?;
            self.g.be.upload(&b, 0, f32b(v))?;
            self.g.consts.insert(key, b);
        }
        Ok(self.g.consts[&key].clone())
    }
    fn up(&self, b: &Buf, v: &[f32]) -> R<()> {
        self.g.be.upload(b, 0, f32b(v))
    }
    fn up_i32(&self, b: &Buf, v: &[i32]) -> R<()> {
        self.g.be.upload(b, 0, unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) })
    }
    fn op(&self, op: impl Into<AnyOp>, a: &[&Buf]) -> R<()> {
        match op.into() {
            AnyOp::O(o) => self.g.be.op(&o, a),
            AnyOp::R(o) => self.g.be.op_res(&o, a),
        }
    }
    fn mv(&self, w: &WeightRef, x: &Buf, y: &Buf, t: usize) -> R<()> {
        assert!(x.len >= t * w.shape[1] * 4 && y.len >= t * w.shape[0] * 4, "resident matvec {}: shape {:?} t {t} x {} y {} bytes", w.name, w.shape, x.len, y.len);
        self.g.be.matvec(w, x, y, t)
    }
    fn copy(&self, src: &Buf, dst: &Buf, n: usize) -> R<()> {
        self.op(ResOp::CopyRows { rows: 1, n, src_stride: n, dst_stride: n }, &[src, dst])
    }
    /// sync + download `n` f32
    fn read(&mut self, b: &Buf, n: usize) -> R<Vec<f32>> {
        self.g.be.sync()?;
        self.syncs += 1;
        self.read_nosync(b, n)
    }
    fn read_nosync(&self, b: &Buf, n: usize) -> R<Vec<f32>> {
        let mut v = vec![0.0f32; n];
        self.g.be.download(b, 0, unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, n * 4) })?;
        Ok(v)
    }
}

fn f32b(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}
/// f32-element sub-slice [off, off+n) of a Buf
fn sl(b: &Buf, off: usize, n: usize) -> Buf {
    b.slice(off * 4, n * 4)
}
/// f32-element tail [off, len) of a Buf
fn tail(b: &Buf, off: usize) -> Buf {
    b.slice(off * 4, b.len - off * 4)
}

impl Model {
    /// What the backend lacks for the resident path: op names not in `caps().ops`, plus weight types not in
    /// `matvec_qtypes` (dense weights) / `moe_qtypes` (routed + shared experts) as "matvec:<T>" / "moe:<T>".
    pub fn resident_missing(&self) -> Vec<String> {
        let Some(b) = &self.backend else { return OPS.iter().map(|s| s.to_string()).collect() };
        let caps = b.lock().be.caps();
        let mut miss: Vec<String> = OPS.iter().filter(|o| !caps.ops.contains(o)).map(|s| s.to_string()).collect();
        let mut mv: Vec<crate::quant::QType> = self.dense_weights().iter().filter(|w| !w.name.contains("ffn_") || w.name.contains("gate_inp")).map(|w| w.qtype).collect();
        mv.push(crate::quant::QType::F32); // shared-gate row
        let mut moe: Vec<crate::quant::QType> = self.gguf.tensors.iter().filter(|t| t.name.contains("_exps.") || t.name.contains("_shexp.")).filter(|t| !t.name.contains("gate_inp")).map(|t| t.qtype).collect();
        for l in &self.layers {
            moe.extend([l.moe.sh_gate.qtype, l.moe.sh_up.qtype, l.moe.sh_down.qtype]);
        }
        mv.sort_by_key(|q| format!("{q:?}"));
        mv.dedup();
        moe.sort_by_key(|q| format!("{q:?}"));
        moe.dedup();
        miss.extend(mv.iter().filter(|q| !caps.matvec_qtypes.contains(q)).map(|q| format!("matvec:{q:?}")));
        miss.extend(moe.iter().filter(|q| !caps.moe_qtypes.contains(q)).map(|q| format!("moe:{q:?}")));
        miss
    }

    /// true if `--resident` was requested and the backend supports every resident op
    pub fn resident_active(&self) -> bool {
        self.resident_ok()
    }

    /// The resident path is used when requested and the backend implements every op it needs.
    pub(crate) fn resident_ok(&self) -> bool {
        if !self.opts.resident || self.opts.mtp_resident || *self.policy.lock() != MissPolicy::Exact {
            return false;
        }
        if self.backend.is_none() {
            return false;
        }
        // checked once per model (caps and weight types do not change after set_backend)
        *self.resident_supported.get_or_init(|| self.resident_missing().is_empty())
    }

    fn dev_init(&self, d: &mut Dev, st: &State) -> R<DevState> {
        let c = &self.cfg;
        let n = c.n_layer;
        let conv_ch = 2 * c.ssm_k_heads * c.ssm_dk + c.ssm_inner;
        let ctx = self.opts.ctx;
        let mut ds = DevState {
            dn_s: vec![None; n],
            dn_conv: vec![None; n],
            ple_conv: None,
            k: vec![None; n],
            v: vec![None; n],
            ik: vec![None; n],
            kc: vec![None; n],
            kv_len: st.pos,
            ctx,
            ck_dn_s: Vec::new(),
            ck_dn_conv: Vec::new(),
            ck_ple_conv: Vec::new(),
        };
        assert_eq!(st.pos, 0, "resident forward must start from an empty state");
        for l in 0..n {
            if self.layers[l].dn.is_some() {
                ds.dn_s[l] = Some(d.zeros(c.ssm_v_heads * c.ssm_dk * (c.ssm_inner / c.ssm_v_heads))?);
                ds.dn_conv[l] = Some(d.zeros((c.conv_k - 1) * conv_ch)?);
            } else {
                ds.k[l] = Some(d.zeros(ctx * c.n_kv * c.head_dim)?);
                ds.v[l] = Some(d.zeros(ctx * c.n_kv * c.head_dim)?);
                ds.ik[l] = Some(d.zeros(ctx * c.idx_dim)?);
                ds.kc[l] = Some(d.zeros((ctx / c.compress + 1) * c.idx_dim)?);
            }
        }
        if self.layers.iter().any(|l| l.ple.is_some()) {
            ds.ple_conv = Some(d.zeros(st.ple_conv.len())?);
        }
        // Colibri accounting: the device-side KV (f32, full --ctx) and the device copy of the recurrent state
        let sz = |v: &Vec<Option<Buf>>| v.iter().flatten().map(|b| b.len as i64).sum::<i64>();
        self.mem.add(crate::mem::MemCat::Kv, sz(&ds.k) + sz(&ds.v) + sz(&ds.ik) + sz(&ds.kc));
        self.mem.add(crate::mem::MemCat::State, sz(&ds.dn_s) + sz(&ds.dn_conv) + ds.ple_conv.as_ref().map(|b| b.len as i64).unwrap_or(0));
        Ok(ds)
    }

    fn dev_ckpt_slots(&self, d: &mut Dev, ds: &mut DevState, slots: usize) -> R<()> {
        while ds.ck_dn_s.len() < slots {
            let mut s = Vec::new();
            let mut cv = Vec::new();
            for l in 0..self.cfg.n_layer {
                match (&ds.dn_s[l], &ds.dn_conv[l]) {
                    (Some(a), Some(b)) => {
                        s.push(Some(d.zeros(a.len / 4)?));
                        cv.push(Some(d.zeros(b.len / 4)?));
                    }
                    _ => {
                        s.push(None);
                        cv.push(None);
                    }
                }
            }
            ds.ck_dn_s.push(s);
            ds.ck_dn_conv.push(cv);
            let p = match &ds.ple_conv {
                Some(b) => Some(d.zeros(b.len / 4)?),
                None => None,
            };
            let slot_bytes: i64 = ds.ck_dn_s.last().unwrap().iter().chain(ds.ck_dn_conv.last().unwrap()).flatten().map(|b| b.len as i64).sum::<i64>()
                + p.as_ref().map(|b| b.len as i64).unwrap_or(0);
            self.mem.add(crate::mem::MemCat::State, slot_bytes);
            ds.ck_ple_conv.push(p);
        }
        Ok(())
    }

    /// Resident equivalent of [`Model::forward`].
    pub(crate) fn forward_resident(&self, st: &mut State, toks: &[u32], all_logits: bool, ckpt: bool) -> Output {
        self.forward_resident_r(st, toks, all_logits, ckpt).unwrap_or_else(|e| panic!("resident forward: {e}"))
    }

    fn forward_resident_r(&self, st: &mut State, toks: &[u32], all_logits: bool, ckpt: bool) -> R<Output> {
        let c = &self.cfg;
        let t = toks.len();
        let sh = c.hc * c.hidden;
        if let Some(tr) = &self.opts.trace {
            tr.forward(st.step, st.pos, t);
        }
        st.step += 1;
        let ckpt = ckpt && t > 1;
        let mut d = Dev { g: self.backend.as_ref().unwrap().lock(), syncs: 0 };
        let mut ds = match st.dev.take() {
            Some(x) => x,
            None => self.dev_init(&mut d, st)?,
        };
        st.ckpt_n = 0;
        if ckpt {
            let nl = st.dn_conv.len();
            if st.ckpt.len() < t - 1 {
                st.ckpt.resize_with(t - 1, || Ckpt { dn_conv: vec![Vec::new(); nl], dn_s: vec![Vec::new(); nl], ple_hist: Vec::new(), ple_conv: Vec::new() });
            }
            self.dev_ckpt_slots(&mut d, &mut ds, t - 1)?;
            st.ckpt_n = t - 1;
        }
        let pos0 = st.pos;
        assert!(pos0 + t <= ds.ctx, "resident KV: context {} exceeds --ctx {}", pos0 + t, ds.ctx);
        // embeddings -> S identical streams
        let mut xh = vec![0.0f32; t * sh];
        let mut e = vec![0.0f32; c.hidden];
        for (ti, &tok) in toks.iter().enumerate() {
            self.embed(tok, &mut e);
            for k in 0..c.hc {
                xh[ti * sh + k * c.hidden..ti * sh + (k + 1) * c.hidden].copy_from_slice(&e);
            }
        }
        let xs = d.buf("xs", t * sh)?;
        d.up(&xs, &xh)?;
        let posb = d.buf("pos", t)?;
        d.up_i32(&posb, &(0..t).map(|i| (pos0 + i) as i32).collect::<Vec<_>>())?;
        for l in 0..c.n_layer {
            self.dev_layer(&mut d, st, &mut ds, &self.layers[l], &xs, toks, t, pos0, &posb, ckpt)?;
        }
        ds.kv_len = pos0 + t;
        st.pos += t;
        // head on the requested rows
        let nr = if all_logits { t } else { 1 };
        let xsel = if nr == t {
            xs.clone()
        } else {
            let b = d.buf("xsel", sh)?;
            d.copy(&sl(&xs, (t - 1) * sh, sh), &b, sh)?;
            b
        };
        let (mixed, _) = self.dev_hc_pre(&mut d, &self.out_hc, &xsel, nr, "inj_h")?;
        let lg = d.buf("logits", nr * c.vocab)?;
        d.mv(&self.output, &mixed, &lg, nr)?;
        let logits = d.read(&lg, nr * c.vocab)?;
        let hidden = d.read_nosync(&xs, t * sh)?;
        st.last_hidden.copy_from_slice(&hidden[(t - 1) * sh..t * sh]);
        let syncs = d.syncs;
        drop(d);
        st.dev = Some(ds);
        self.stats.lock().bk_syncs += syncs;
        self.store.tick();
        Ok(Output { logits, hidden })
    }

    /// Restore the device state after `n_keep` tokens of the last (checkpointed) resident forward.
    pub(crate) fn rollback_resident(&self, st: &mut State, batch_len: usize, n_keep: usize) {
        assert!(n_keep - 1 < st.ckpt_n, "rollback without checkpoints");
        let slot = n_keep - 1;
        {
            let d = Dev { g: self.backend.as_ref().unwrap().lock(), syncs: 0 };
            let ds = st.dev.as_ref().unwrap();
            for l in 0..self.cfg.n_layer {
                if let (Some(s), Some(cs)) = (&ds.dn_s[l], &ds.ck_dn_s[slot][l]) {
                    d.copy(cs, s, s.len / 4).expect("rollback copy");
                }
                if let (Some(s), Some(cs)) = (&ds.dn_conv[l], &ds.ck_dn_conv[slot][l]) {
                    d.copy(cs, s, s.len / 4).expect("rollback copy");
                }
            }
            if let (Some(s), Some(cs)) = (&ds.ple_conv, &ds.ck_ple_conv[slot]) {
                d.copy(cs, s, s.len / 4).expect("rollback copy");
            }
        }
        if !st.ckpt[slot].ple_hist.is_empty() {
            st.ple_hist = st.ckpt[slot].ple_hist.clone();
        }
        let new_pos = st.pos - (batch_len - n_keep);
        st.dev.as_mut().unwrap().kv_len = new_pos;
        st.pos = new_pos;
        st.ckpt_n = 0;
    }

    #[allow(clippy::too_many_arguments)]
    fn dev_layer(&self, d: &mut Dev, st: &mut State, ds: &mut DevState, layer: &Layer, xs: &Buf, toks: &[u32], t: usize, pos0: usize, posb: &Buf, ckpt: bool) -> R<()> {
        let (s, h) = (self.cfg.hc, self.cfg.hidden);
        if let Some(p) = &layer.ple {
            self.dev_ple(d, st, ds, p, xs, toks, t, ckpt)?;
        }
        let (mixed, inj) = self.dev_hc_pre(d, &layer.hc_attn, xs, t, "inj_a")?;
        let a = if let Some(dn) = &layer.dn {
            self.dev_deltanet(d, ds, layer.idx, dn, &mixed, t, ckpt)?
        } else {
            self.dev_attention(d, ds, layer.idx, layer.attn.as_ref().unwrap(), &mixed, t, pos0, posb)?
        };
        d.op(Op::HcInject { n_tok: t, streams: s, hidden: h }, &[&a, &inj, xs])?;
        let (mixed, inj) = self.dev_hc_pre(d, &layer.hc_ffn, xs, t, "inj_f")?;
        let m = self.dev_moe(d, layer, &mixed, t)?;
        d.op(Op::HcInject { n_tok: t, streams: s, hidden: h }, &[&m, &inj, xs])
    }

    /// GatedResidual pre-mix (see `Model::hc_pre`): returns (mixed T×H, inj T×S).
    fn dev_hc_pre(&self, d: &mut Dev, hc: &Hc, x: &Buf, t: usize, inj_name: &'static str) -> R<(Buf, Buf)> {
        let c = &self.cfg;
        let (s, h, rank) = (c.hc, c.hidden, c.hc_rank);
        let n_all = t * s * h;
        let xn = d.buf("hc_xn", n_all)?;
        let w = d.cst(&hc.norm)?;
        let nw = hc.norm.len();
        d.op(Op::RmsNorm { rows: n_all / nw, n: nw, group: h, eps: c.eps }, &[x, &w, &xn])?;
        let dr = hc.down.shape[0];
        let dm = d.buf("hc_dm", t * dr)?;
        d.mv(&hc.down, &xn, &dm, t)?;
        let m = d.buf("hc_m", t * rank)?;
        let inj = d.buf(inj_name, t * s)?;
        d.op(ResOp::HcPreAct { n_tok: t, dr, rank, streams: s, inject: hc.inject }, &[&dm, &m, &inj])?;
        let mw = d.buf("hc_mw", n_all)?;
        d.mv(&hc.up, &m, &mw, t)?;
        d.op(Op::Sigmoid { n: n_all }, &[&mw])?;
        let mixed = d.buf("hc_mixed", t * h)?;
        d.op(Op::HcMix { n_tok: t, streams: s, hidden: h }, &[&xn, &mw, &mixed])?;
        Ok((mixed, inj))
    }

    #[allow(clippy::too_many_arguments)]
    fn dev_ple(&self, d: &mut Dev, st: &mut State, ds: &mut DevState, w: &crate::model::PleW, xs: &Buf, toks: &[u32], t: usize, ckpt: bool) -> R<()> {
        let c = &self.cfg;
        let (s, h) = (c.hc, c.hidden);
        let pd = c.ple_dim();
        let mut emb = vec![0.0f32; t * pd];
        let eng = self.engram.as_ref().expect("PLE layer needs the engram table (2nd GGUF split)");
        for (ti, &tok) in toks.iter().enumerate() {
            let rows = self.hasher.rows(&st.ple_hist, tok);
            eng.gather(&rows, &mut emb[ti * pd..(ti + 1) * pd], self.opts.trace.as_deref().map(|tr| (tr, ti)));
            st.ple_hist.remove(0);
            st.ple_hist.push(tok);
            if ckpt && ti + 1 < t {
                st.ckpt[ti].ple_hist.clone_from(&st.ple_hist);
            }
        }
        let embb = d.buf("ple_emb", t * pd)?;
        d.up(&embb, &emb)?;
        let key = d.buf("ple_key", t * s * h)?;
        let val = d.buf("ple_val", t * h)?;
        d.mv(&w.key, &embb, &key, t)?;
        d.mv(&w.value, &embb, &val, t)?;
        let n_all = t * s * h;
        let nk = w.norm_key.len();
        let keyn = d.buf("ple_keyn", n_all)?;
        let wk = d.cst(&w.norm_key)?;
        d.op(Op::RmsNorm { rows: n_all / nk, n: nk, group: h, eps: c.eps }, &[&key, &wk, &keyn])?;
        let nq = w.norm_query.len();
        let qn = d.buf("ple_qn", n_all)?;
        let wq = d.cst(&w.norm_query)?;
        d.op(Op::RmsNorm { rows: n_all / nq, n: nq, group: h, eps: c.eps }, &[xs, &wq, &qn])?;
        let gv = d.buf("ple_gv", n_all)?;
        d.op(ResOp::PleGate { n_tok: t, streams: s, hidden: h }, &[&keyn, &qn, &val, &gv])?;
        let nc = w.norm_conv.len();
        let gvn = d.buf("ple_gvn", n_all)?;
        let wc = d.cst(&w.norm_conv)?;
        d.op(Op::RmsNorm { rows: n_all / nc, n: nc, group: h, eps: c.eps }, &[&gv, &wc, &gvn])?;
        let conv = d.buf("ple_conv", n_all)?;
        let cw = d.cst(&w.conv)?;
        let state = ds.ple_conv.clone().unwrap();
        let ch = s * h;
        if ckpt {
            for ti in 0..t {
                d.op(Op::Conv1dCausal { n_tok: 1, channels: ch, kernel: c.ple_conv, dilation: c.ngram, silu: true }, &[&sl(&gvn, ti * ch, ch), &cw, &state, &sl(&conv, ti * ch, ch)])?;
                if ti + 1 < t {
                    d.copy(&state, ds.ck_ple_conv[ti].as_ref().unwrap(), state.len / 4)?;
                }
            }
        } else {
            d.op(Op::Conv1dCausal { n_tok: t, channels: ch, kernel: c.ple_conv, dilation: c.ngram, silu: true }, &[&gvn, &cw, &state, &conv])?;
        }
        d.op(Op::Axpy { n: n_all, alpha: 1.0 }, &[&gv, xs])?;
        d.op(Op::Axpy { n: n_all, alpha: 1.0 }, &[&conv, xs])
    }

    #[allow(clippy::too_many_arguments)]
    fn dev_deltanet(&self, d: &mut Dev, ds: &mut DevState, l: usize, w: &crate::model::DnW, x: &Buf, t: usize, ckpt: bool) -> R<Buf> {
        let c = &self.cfg;
        let (nk, nv, dk) = (c.ssm_k_heads, c.ssm_v_heads, c.ssm_dk);
        let dv = c.ssm_inner / nv;
        let qkv_dim = 2 * nk * dk + nv * dv;
        let zdim = nv * dv;
        let row = qkv_dim + zdim;
        let qkvz = d.buf("dn_qkvz", t * row)?;
        let ba = d.buf("dn_ba", t * 2 * nv)?;
        d.mv(&w.qkvz, x, &qkvz, t)?;
        d.mv(&w.ba, x, &ba, t)?;
        let qkv = d.buf("dn_qkv", t * qkv_dim)?;
        d.op(ResOp::CopyRows { rows: t, n: qkv_dim, src_stride: row, dst_stride: qkv_dim }, &[&qkvz, &qkv])?;
        let z = d.buf("dn_z", t * zdim)?;
        d.op(ResOp::CopyRows { rows: t, n: zdim, src_stride: row, dst_stride: zdim }, &[&tail(&qkvz, qkv_dim), &z])?;
        let cv = d.buf("dn_cv", t * qkv_dim)?;
        let cw = d.cst(&w.conv)?;
        let cstate = ds.dn_conv[l].clone().unwrap();
        if ckpt {
            for ti in 0..t {
                d.op(Op::Conv1dCausal { n_tok: 1, channels: qkv_dim, kernel: c.conv_k, dilation: 1, silu: true }, &[&sl(&qkv, ti * qkv_dim, qkv_dim), &cw, &cstate, &sl(&cv, ti * qkv_dim, qkv_dim)])?;
                if ti + 1 < t {
                    d.copy(&cstate, ds.ck_dn_conv[ti][l].as_ref().unwrap(), cstate.len / 4)?;
                }
            }
        } else {
            d.op(Op::Conv1dCausal { n_tok: t, channels: qkv_dim, kernel: c.conv_k, dilation: 1, silu: true }, &[&qkv, &cw, &cstate, &cv])?;
        }
        let q = d.buf("dn_q", t * nk * dk)?;
        let k = d.buf("dn_k", t * nk * dk)?;
        let v = d.buf("dn_v", t * nv * dv)?;
        d.op(ResOp::CopyRows { rows: t, n: nk * dk, src_stride: qkv_dim, dst_stride: nk * dk }, &[&cv, &q])?;
        d.op(ResOp::CopyRows { rows: t, n: nk * dk, src_stride: qkv_dim, dst_stride: nk * dk }, &[&tail(&cv, nk * dk), &k])?;
        d.op(ResOp::CopyRows { rows: t, n: nv * dv, src_stride: qkv_dim, dst_stride: nv * dv }, &[&tail(&cv, 2 * nk * dk), &v])?;
        d.op(Op::L2Norm { rows: t * nk, n: dk, eps: 1e-6 }, &[&q])?;
        d.op(ResOp::Scale { n: t * nk * dk, alpha: 1.0 / (dk as f32).sqrt() }, &[&q])?;
        d.op(Op::L2Norm { rows: t * nk, n: dk, eps: 1e-6 }, &[&k])?;
        // tiled v-heads (GGUF order): v head j = r*nk + kh reads k head kh
        let qt = d.buf("dn_qt", t * nv * dk)?;
        let kt = d.buf("dn_kt", t * nv * dk)?;
        for r in 0..nv / nk {
            d.op(ResOp::CopyRows { rows: t, n: nk * dk, src_stride: nk * dk, dst_stride: nv * dk }, &[&q, &tail(&qt, r * nk * dk)])?;
            d.op(ResOp::CopyRows { rows: t, n: nk * dk, src_stride: nk * dk, dst_stride: nv * dk }, &[&k, &tail(&kt, r * nk * dk)])?;
        }
        let gb = d.buf("dn_g", t * nv)?;
        let bb = d.buf("dn_beta", t * nv)?;
        let (aw, dtb) = (d.cst(&w.a)?, d.cst(&w.dt_bias)?);
        d.op(ResOp::DeltaNetGates { n_tok: t, n_v_heads: nv }, &[&ba, &aw, &dtb, &gb, &bb])?;
        let out = d.buf("dn_out", t * nv * dv)?;
        let sstate = ds.dn_s[l].clone().unwrap();
        if ckpt {
            for ti in 0..t {
                d.op(
                    Op::DeltaNet { n_tok: 1, n_v_heads: nv, dk, dv },
                    &[&sl(&qt, ti * nv * dk, nv * dk), &sl(&kt, ti * nv * dk, nv * dk), &sl(&v, ti * nv * dv, nv * dv), &sl(&gb, ti * nv, nv), &sl(&bb, ti * nv, nv), &sstate, &sl(&out, ti * nv * dv, nv * dv)],
                )?;
                if ti + 1 < t {
                    d.copy(&sstate, ds.ck_dn_s[ti][l].as_ref().unwrap(), sstate.len / 4)?;
                }
            }
        } else {
            d.op(Op::DeltaNet { n_tok: t, n_v_heads: nv, dk, dv }, &[&qt, &kt, &v, &gb, &bb, &sstate, &out])?;
        }
        let y = d.buf("dn_y", t * nv * dv)?;
        let nw = d.cst(&w.norm)?;
        d.op(Op::RmsNormGated { rows: t * nv, n: dv, eps: c.eps, act: GateAct::Sigmoid }, &[&out, &z, &nw, &y])?;
        let a = d.buf("mix_out", t * c.hidden)?;
        d.mv(&w.out, &y, &a, t)?;
        Ok(a)
    }

    #[allow(clippy::too_many_arguments)]
    fn dev_attention(&self, d: &mut Dev, ds: &mut DevState, l: usize, w: &crate::model::AttnW, x: &Buf, t: usize, pos0: usize, posb: &Buf) -> R<Buf> {
        let c = &self.cfg;
        let (nq, nkv, hd) = (c.n_head, c.n_kv, c.head_dim);
        let (ih, idim) = (c.idx_heads, c.idx_dim);
        let g = c.compress;
        let budget = c.idx_topk / g;
        let qg = d.buf("at_qg", t * nq * 2 * hd)?;
        let kb = d.buf("at_k", t * nkv * hd)?;
        let vb = d.buf("at_v", t * nkv * hd)?;
        let iq = d.buf("at_iq", t * ih * idim)?;
        let ik = d.buf("at_ik", t * idim)?;
        d.mv(&w.q, x, &qg, t)?;
        d.mv(&w.k, x, &kb, t)?;
        d.mv(&w.v, x, &vb, t)?;
        d.mv(&w.iq, x, &iq, t)?;
        d.mv(&w.ik, x, &ik, t)?;
        // attn_q rows are [q | gate] per head
        let q = d.buf("at_q", t * nq * hd)?;
        let gate = d.buf("at_gate", t * nq * hd)?;
        d.op(ResOp::CopyRows { rows: t * nq, n: hd, src_stride: 2 * hd, dst_stride: hd }, &[&qg, &q])?;
        d.op(ResOp::CopyRows { rows: t * nq, n: hd, src_stride: 2 * hd, dst_stride: hd }, &[&tail(&qg, hd), &gate])?;
        let (qn, kn, iqn) = (d.cst(&w.q_norm)?, d.cst(&w.k_norm)?, d.cst(&w.iq_norm)?);
        let qn2 = d.buf("at_qn", t * nq * hd)?;
        d.op(Op::RmsNorm { rows: t * nq, n: hd, group: hd, eps: c.eps }, &[&q, &qn, &qn2])?;
        let kn2 = d.buf("at_kn", t * nkv * hd)?;
        d.op(Op::RmsNorm { rows: t * nkv, n: hd, group: hd, eps: c.eps }, &[&kb, &kn, &kn2])?;
        let iqn2 = d.buf("at_iqn", t * ih * idim)?;
        d.op(Op::RmsNorm { rows: t * ih, n: idim, group: idim, eps: c.eps }, &[&iq, &iqn, &iqn2])?;
        let theta = c.rope_theta;
        d.op(Op::Rope { n_tok: t, n_heads: nq, head_dim: hd, rot_dims: c.rope_dims, theta }, &[&qn2, posb])?;
        d.op(Op::Rope { n_tok: t, n_heads: nkv, head_dim: hd, rot_dims: c.rope_dims, theta }, &[&kn2, posb])?;
        d.op(Op::Rope { n_tok: t, n_heads: ih, head_dim: idim, rot_dims: c.rope_dims, theta }, &[&iqn2, posb])?;
        // KV append (positions pos0..pos0+t)
        let (kc, vc, ikc, kcc) = (ds.k[l].clone().unwrap(), ds.v[l].clone().unwrap(), ds.ik[l].clone().unwrap(), ds.kc[l].clone().unwrap());
        d.copy(&kn2, &tail(&kc, pos0 * nkv * hd), t * nkv * hd)?;
        d.copy(&vb, &tail(&vc, pos0 * nkv * hd), t * nkv * hd)?;
        d.copy(&ik, &tail(&ikc, pos0 * idim), t * idim)?;
        // groups completed by this batch: mean of g raw keys -> k_norm -> RoPE at the group's first position
        let ikn = d.cst(&w.ik_norm)?;
        // groups not yet compressed: floor(pos0 / g) (a group completed by this batch may hold earlier tokens;
        // after a rollback the partially rejected group is recomputed here too)
        let first_g = pos0 / g;
        let end_g = (pos0 + t) / g;
        if end_g > first_g {
            let tmp = d.buf("at_kcm", idim)?;
            let pg = d.buf("at_pg", 1)?;
            for gi in first_g..end_g {
                d.copy(&sl(&ikc, gi * g * idim, idim), &tmp, idim)?;
                for j in 1..g {
                    d.op(Op::Axpy { n: idim, alpha: 1.0 }, &[&sl(&ikc, (gi * g + j) * idim, idim), &tmp])?;
                }
                d.op(ResOp::Scale { n: idim, alpha: 1.0 / g as f32 }, &[&tmp])?;
                let dst = sl(&kcc, gi * idim, idim);
                d.op(Op::RmsNorm { rows: 1, n: idim, group: idim, eps: c.eps }, &[&tmp, &ikn, &dst])?;
                d.up_i32(&pg, &[(gi * g) as i32])?;
                d.op(Op::Rope { n_tok: 1, n_heads: 1, head_dim: idim, rot_dims: c.rope_dims, theta }, &[&dst, &pg])?;
            }
        }
        // selection per query token (host), scores read back only beyond the budget
        let mut sels: Vec<Vec<usize>> = Vec::with_capacity(t);
        for ti in 0..t {
            let count = pos0 + ti + 1;
            let complete = count / g;
            let scores = if complete > budget {
                let sc = d.buf("at_sc", complete)?;
                d.op(Op::QsaIndexerScore { n_tok: 1, heads: ih, d: idim, n_groups: complete }, &[&sl(&iqn2, ti * ih * idim, ih * idim), &sl(&kcc, 0, complete * idim), &sc])?;
                d.read(&sc, complete)?
            } else {
                Vec::new()
            };
            sels.push(crate::model::qsa_select(complete, g, count, budget, &scores));
            if let Some(tr) = &self.opts.trace {
                tr.kv(l, pos0 + ti, sels[ti].len(), 0);
            }
        }
        let n_sel = sels.iter().map(|s| s.len()).max().unwrap_or(1);
        let mut idx = vec![-1i32; t * n_sel];
        for (ti, s) in sels.iter().enumerate() {
            for (j, &k) in s.iter().enumerate() {
                idx[ti * n_sel + j] = k as i32;
            }
        }
        let idxb = d.buf("at_idx", t * n_sel)?;
        d.up_i32(&idxb, &idx)?;
        let kv_len = pos0 + t;
        let out = d.buf("at_out", t * nq * hd)?;
        d.op(
            Op::QsaAttention { n_tok: t, n_q: nq, n_kv: nkv, head_dim: hd, n_sel, kv_len },
            &[&qn2, &sl(&kc, 0, kv_len * nkv * hd), &sl(&vc, 0, kv_len * nkv * hd), &idxb, &out],
        )?;
        d.op(ResOp::GateMul { n: t * nq * hd }, &[&gate, &out])?;
        let a = d.buf("mix_out", t * c.hidden)?;
        d.mv(&w.o, &out, &a, t)?;
        Ok(a)
    }

    /// Shared-expert gate row (`ffn_gate_inp_shexp`, f32) as a 1-row F32 weight, so the gate logit comes from the
    /// same queue as the router logits (one sync for both). The router itself runs as the original weight, the
    /// same matvec the host path does, so routing is identical to the host path.
    fn dev_shgate(&self, d: &mut Dev, layer: &Layer) -> WeightRef {
        let key = layer.idx;
        if let Some(w) = d.g.routers.get(&key) {
            return w.clone();
        }
        let h = self.cfg.hidden;
        let bytes: Vec<u8> = layer.moe.sh_gate_inp.iter().flat_map(|v| v.to_le_bytes()).collect();
        let owner = Arc::new(bytes);
        let (p, n) = (owner.as_ptr(), owner.len());
        let hb = unsafe { HostBytes::from_raw(owner, p, n) };
        let w = WeightRef::host(&format!("blk.{key}.ffn_gate_inp_shexp"), crate::quant::QType::F32, [1, h], hb);
        d.g.routers.insert(key, w.clone());
        w
    }

    fn dev_moe(&self, d: &mut Dev, layer: &Layer, x: &Buf, t: usize) -> R<Buf> {
        let c = &self.cfg;
        let (ne, h) = (c.n_expert, c.hidden);
        let l = layer.idx;
        self.store.set_layer(l);
        let gw = self.dev_shgate(d, layer);
        let rl = d.buf("moe_rl", t * ne)?;
        let gl = d.buf("moe_gl", t)?;
        d.mv(&layer.moe.router, x, &rl, t)?;
        d.mv(&gw, x, &gl, t)?;
        let lg = d.read(&rl, t * ne)?;
        let gate_logits = d.read_nosync(&gl, t)?;
        let mut routes: Vec<Vec<(usize, f32)>> = Vec::with_capacity(t);
        let mut gates = Vec::with_capacity(t);
        for ti in 0..t {
            let mut p = lg[ti * ne..(ti + 1) * ne].to_vec();
            crate::cpu::softmax_inplace(&mut p);
            let idx = crate::cpu::topk(&p, c.n_used);
            let s: f32 = idx.iter().map(|&i| p[i]).sum();
            routes.push(idx.into_iter().map(|i| (i, p[i] / s)).collect());
            gates.push(crate::cpu::sigmoid(gate_logits[ti]));
        }
        {
            let mut u: Vec<usize> = routes.iter().flat_map(|r| r.iter().map(|x| x.0)).collect();
            u.sort_unstable();
            u.dedup();
            self.store.cancel_unselected(l, &u);
            let mut st = self.stats.lock();
            st.uniq_experts += u.len() as u64;
            st.moe_tokens += t as u64;
            st.routed += (t * c.n_used) as u64;
            st.bk_moe += 1;
        }
        if !self.store.is_mmap() {
            let all: Vec<usize> = routes.iter().flat_map(|r| r.iter().map(|x| x.0)).collect();
            let miss = self.store.count_not_ready(l, &all);
            let mut rs = self.stats.lock();
            rs.moe_layer_calls += 1;
            rs.moe_layer_zero_miss += (miss == 0) as u64;
            drop(rs);
            for r in &routes {
                let e: Vec<usize> = r.iter().map(|x| x.0).collect();
                self.store.demand(l, &e);
            }
        }
        if let Some(tr) = &self.opts.trace {
            for (ti, r) in routes.iter().enumerate() {
                tr.route(l, ti, r);
            }
        }
        let mut by_e: std::collections::BTreeMap<usize, Vec<(usize, f32)>> = Default::default();
        for (ti, r) in routes.iter().enumerate() {
            for &(e, wt) in r {
                by_e.entry(e).or_default().push((ti, wt));
            }
        }
        let mut jobs = Vec::with_capacity(t * (c.n_used + 1));
        for (&e, toks) in &by_e {
            let ew = self.store.get(l, e);
            for &(ti, wt) in toks {
                jobs.push(ExpertJob { token: ti as u32, layer: l as u16, expert: e as u16, weight: wt, gate: ew.gate.clone(), up: ew.up.clone(), down: ew.down.clone() });
            }
        }
        let w = &layer.moe;
        for (ti, &gw) in gates.iter().enumerate() {
            jobs.push(ExpertJob { token: ti as u32, layer: l as u16, expert: u16::MAX, weight: gw, gate: w.sh_gate.clone(), up: w.sh_up.clone(), down: w.sh_down.clone() });
        }
        let y = d.buf("moe_y", t * h)?;
        d.op(ResOp::Fill { n: t * h, value: 0.0 }, &[&y])?;
        d.g.be.moe_experts(&jobs, x, &y)?;
        Ok(y)
    }
}
