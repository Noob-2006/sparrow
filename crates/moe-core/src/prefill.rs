//! Layer-major prefill for long prompts.
//!
//! A pass covers up to `ModelOptions::prefill_chunk` tokens (default 8192). For every layer, the dense work
//! (hyper-connections, DeltaNet / attention, router, shared expert) runs in sub-chunks of `ModelOptions::chunk`
//! tokens (weights are resident, so sub-chunking costs nothing), while the routed experts run ONCE per layer over
//! the whole pass: each expert's weights are read (or streamed over PCIe by the MoE layer) once per pass instead
//! of once per 512-token chunk. Persistent per-pass buffers: the hyper-connection streams X (f32 [N, 4H]), the
//! MoE input (bf16 [N, H]), the inject coefficients, the routing and the MoE output (f32 [N, H]).
//!
//! Linears with FP8 weights use the FP8 tensor-core GEMM (`cuda/gemm8.cu`) with block-quantized activations
//! (`ModelOptions::prefill_fp8`); the rest falls back to the bf16 WMMA GEMM.
use super::*;
use crate::gpu::Q8;

pub(super) struct PfBufs {
    cap: usize,
    x: DeviceBuffer,
    mix: DeviceBuffer,
    raw: DeviceBuffer,
    blk: DeviceBuffer,
    ids: DeviceBuffer,
    pin_ids: PinnedBuffer,
    qa: DeviceBuffer,
    qh: DeviceBuffer,
    dn: Option<crate::dnchunk::DnChunkWs>,
}

impl PfBufs {
    fn new(d: &Dims, cap: usize, sub: usize) -> Result<Self> {
        let kmax = d.hs.max(d.value_dim).max(d.h).max(d.p);
        Ok(Self {
            cap,
            x: DeviceBuffer::new(cap * d.hs * 4)?,
            mix: DeviceBuffer::new(cap * d.h * 2)?,
            raw: DeviceBuffer::new(cap * d.ns * 4)?,
            blk: DeviceBuffer::new(cap * d.h * 4)?,
            ids: DeviceBuffer::new(2 * cap * d.k * 4)?,
            pin_ids: PinnedBuffer::new(2 * cap * d.k * 4)?,
            qa: DeviceBuffer::new(Q8::bytes(sub, kmax))?,
            qh: DeviceBuffer::new(Q8::bytes(sub, d.ish.max(128)))?,
            dn: None,
        })
    }
}

/// Split n rows into sub-chunks of <= sub rows; the last one gets >= min_last rows when possible
/// (it keeps the rollback snapshots).
fn split(n: usize, sub: usize, min_last: usize) -> Vec<(usize, usize)> {
    let mut v = Vec::new();
    let mut o = 0;
    while o < n {
        let t = (n - o).min(sub);
        v.push((o, t));
        o += t;
    }
    let k = v.len();
    if k > 1 && v[k - 1].1 < min_last {
        let need = min_last - v[k - 1].1;
        v[k - 2].1 -= need;
        v[k - 1].0 -= need;
        v[k - 1].1 += need;
    }
    v
}

impl Engine {
    fn pf(&self) -> &PfBufs {
        self.pf.as_ref().unwrap()
    }

    /// y = x W^T for prefill rows (FP8 tensor cores when possible).
    fn pf_lin(&self, w: &DevLinear, x: DevPtr, ldx: usize, y: DevPtr, ldy: usize, t: usize) -> Result<()> {
        if self.opts.prefill_fp8 {
            gpu::linear_q8(&w.lin(), x, ldx, y, ldy, t, false, self.pf().qa.ptr(), &self.stream)
        } else {
            gpu::linear(&w.lin(), x, ldx, y, ldy, t, false, &self.stream)
        }
    }

    /// Hyper-connection pre-mix of X rows [t, HS] -> mixed (bf16, row stride ldm) and inject coefficients raw.
    fn pf_hc_pre(&self, hc: &HcW, x: DevPtr, t: usize, mixed: DevPtr, ldm: usize, raw: DevPtr) -> Result<()> {
        let d = &self.d;
        let s = &self.stream;
        let ws = &self.ws;
        gpu::group_norm_f32_to_bf16(x, t, d.ns, d.h, hc.norm.ptr(), d.eps, ws.xn.ptr(), s)?;
        self.pf_lin(&hc.down, ws.xn.ptr(), d.hs, ws.hcd.ptr(), d.r, t)?;
        gpu::hc_act(ws.hcd.ptr(), d.r, d.r, d.ns, t, ws.hca.ptr(), s)?;
        self.pf_lin(&hc.up, ws.hca.ptr(), d.r, ws.hcu.ptr(), d.hs, t)?;
        gpu::hc_mix(ws.hcu.ptr(), ws.xn.ptr(), d.h, d.ns, t, mixed, ldm, s)?;
        if let Some(inj) = &hc.inject {
            gpu::linear(&inj.lin(), ws.xn.ptr(), d.hs, raw, d.ns, t, false, s)?;
        }
        Ok(())
    }

    /// Gated DeltaNet over t rows of ws.mixed at positions pos.. -> ws.blk_b (bf16 [t, H]).
    fn pf_deltanet(&mut self, w: &DeltaW, li: usize, st: &SeqState, t: usize, pos: usize, keep: usize) -> Result<()> {
        let d = &self.d;
        let s = &self.stream;
        let ws = &self.ws;
        let x = ws.mixed.ptr();
        let (qkv, z) = (w.in_qkv.lin(), w.in_z.lin());
        if self.opts.prefill_fp8 && gpu::g8_ok(&qkv) && gpu::g8_ok(&z) {
            let q = Q8::view(self.pf().qa.ptr(), t, d.h);
            gpu::quant_rows(x, d.h, None, t, d.h, &q, s)?;
            gpu::gemm8_f32(&qkv, &q, t, ws.qkv.ptr(), d.conv_dim, false, s)?;
            gpu::gemm8_f32(&z, &q, t, ws.z.ptr(), d.value_dim, false, s)?;
        } else {
            self.pf_lin(&w.in_qkv, x, d.h, ws.qkv.ptr(), d.conv_dim, t)?;
            self.pf_lin(&w.in_z, x, d.h, ws.z.ptr(), d.value_dim, t)?;
        }
        gpu::linear(&w.in_b.lin(), x, d.h, ws.b.ptr(), d.nv, t, false, s)?;
        gpu::linear(&w.in_a.lin(), x, d.h, ws.a.ptr(), d.nv, t, false, s)?;
        let ring = self.opts.state_ring;
        let sl = (d.conv_k - 1) * d.conv_dim;
        let conv_base = st.dn_conv.as_ref().unwrap().ptr().offset(li * ring * sl * 4);
        gpu::conv1d(
            &ConvArgs {
                x: ws.qkv.ptr(),
                ldx: d.conv_dim,
                t,
                c: d.conv_dim,
                w: w.conv_w.ptr(),
                k: d.conv_k,
                dil: 1,
                state: conv_base,
                ring,
                l: pos,
                keep,
                zero_init: pos == 0,
                out: ws.convo.ptr(),
                ldo: d.conv_dim,
                silu: true,
                round_in: true,
                dl: None,
            },
            s,
        )?;
        let slot = d.nv * d.dk * d.dv;
        let st_base = st.dn_state.as_ref().unwrap().ptr().offset(li * ring * slot * 4);
        let scan = ScanArgs {
            x: ws.convo.ptr(),
            ldx: d.conv_dim,
            key_dim: d.key_dim,
            a: ws.a.ptr(),
            b: ws.b.ptr(),
            ldab: d.nv,
            a_log: w.a_log.ptr(),
            dt_bias: w.dt_bias.ptr(),
            state: st_base,
            ring,
            l: pos,
            keep,
            zero_init: pos == 0,
            out: ws.core.ptr(),
            ldo: d.value_dim,
            t,
            nk: d.nk,
            nv: d.nv,
            dk: d.dk,
            dv: d.dv,
            dl: None,
        };
        let chunked = self.opts.chunked_deltanet && crate::dnchunk::supported(&scan);
        if chunked {
            let pf = self.pf.as_mut().unwrap();
            if pf.dn.is_none() {
                pf.dn = Some(crate::dnchunk::DnChunkWs::new(self.opts.chunk, d.nv, d.dk, d.dv)?);
            }
            crate::dnchunk::run(&scan, pf.dn.as_ref().unwrap(), &self.stream)?;
        } else {
            gpu::deltanet_scan(&scan, &self.stream)?;
        }
        let d = &self.d;
        let ws = &self.ws;
        gpu::gated_rmsnorm(ws.core.ptr(), ws.z.ptr(), t * d.nv, d.dv, w.norm.ptr(), d.eps, d.gate_sigmoid, ws.normed.ptr(), &self.stream)?;
        self.pf_lin(&w.out_proj, ws.normed.ptr(), d.value_dim, ws.proj.ptr(), d.h, t)?;
        gpu::f32_to_bf16(ws.proj.ptr(), d.h, d.h, t, ws.blk_b.ptr(), d.h, &self.stream)?;
        Ok(())
    }

    /// Shared expert of t MoE-input rows x -> ws.sh_o (f32) and ws.sg (gate logit).
    fn pf_shared(&self, m: &MoeW, x: DevPtr, t: usize) -> Result<()> {
        let d = &self.d;
        let s = &self.stream;
        let ws = &self.ws;
        let (g, u, dn) = (m.sh_gate.lin(), m.sh_up.lin(), m.sh_down.lin());
        if self.opts.prefill_fp8 && gpu::g8_ok(&g) && gpu::g8_ok(&u) && gpu::g8_ok(&dn) && d.ish % 128 == 0 {
            let q = Q8::view(self.pf().qa.ptr(), t, d.h);
            gpu::quant_rows(x, d.h, None, t, d.h, &q, s)?;
            let h = Q8::view(self.pf().qh.ptr(), t, d.ish);
            gpu::gemm8_silu(&g, &u, &q, t, &h, s)?;
            gpu::gemm8_f32(&dn, &h, t, ws.sh_o.ptr(), d.h, false, s)?;
        } else {
            self.pf_lin(&m.sh_gate, x, d.h, ws.sh_g.ptr(), d.ish, t)?;
            self.pf_lin(&m.sh_up, x, d.h, ws.sh_u.ptr(), d.ish, t)?;
            gpu::silu_mul(ws.sh_g.ptr(), d.ish, ws.sh_u.ptr(), d.ish, d.ish, t, ws.sh_h.ptr(), d.ish, s)?;
            self.pf_lin(&m.sh_down, ws.sh_h.ptr(), d.ish, ws.sh_o.ptr(), d.h, t)?;
        }
        gpu::linear(&m.sh_expert_gate.lin(), x, d.h, ws.sg.ptr(), 1, t, false, s)?;
        Ok(())
    }

    /// One decoder layer over the pass rows X[0..n) (sub-chunks `subs`), MoE batched over all n rows.
    fn pf_layer(&mut self, lw: &LayerW, l: usize, st: &SeqState, l0: usize, n: usize, subs: &[(usize, usize)], rope_on: bool) -> Result<()> {
        let ring = self.opts.state_ring;
        let (h, hs, ns, k) = (self.d.h, self.d.hs, self.d.ns, self.d.k);
        let nsub = subs.len();
        let keep_of = |i: usize, t: usize| if i + 1 == nsub { t.min(ring - 1) } else { 1 };
        let (xp, mix, rawp, blk, ids) = {
            let p = self.pf();
            (p.x.ptr(), p.mix.ptr(), p.raw.ptr(), p.blk.ptr(), p.ids.ptr())
        };
        let cap = self.pf().cap;
        if let Some(p) = &lw.ple {
            let pi = self.ple_index[l].ok_or_else(|| anyhow!("ple index"))?;
            for (i, &(o, t)) in subs.iter().enumerate() {
                self.ple(p, pi, st, xp.offset(o * hs * 4), t, l0 + o, keep_of(i, t))?;
            }
        }
        for (i, &(o, t)) in subs.iter().enumerate() {
            let xs = xp.offset(o * hs * 4);
            let pos = l0 + o;
            self.pf_hc_pre(&lw.attn_hc, xs, t, self.ws.mixed.ptr(), h, self.ws.raw.ptr())?;
            match &lw.mixer {
                Mixer::Linear(dw) => {
                    let li = self.lin_index[l].ok_or_else(|| anyhow!("lin index"))?;
                    self.pf_deltanet(dw, li, st, t, pos, keep_of(i, t))?;
                }
                Mixer::Full => {
                    let hid = Hidden { ptr: self.ws.mixed.ptr(), n_tokens: t, dim: h };
                    if rope_on {
                        self.attn.forward_mrope(st.attn_seq, l, &hid, pos, &self.rope[o..o + t], self.ws.blk_b.ptr(), &self.stream)?;
                    } else {
                        self.attn.forward(st.attn_seq, l, &hid, pos, self.ws.blk_b.ptr(), &self.stream)?;
                    }
                }
            }
            gpu::hc_inject(xs, None, Some(self.ws.blk_b.ptr()), h, self.ws.raw.ptr(), ns, h, ns, t, &self.stream)?;
            self.pf_hc_pre(&lw.mlp_hc, xs, t, mix.offset(o * h * 2), h, rawp.offset(o * ns * 4))?;
            let (d, s, ws) = (&self.d, &self.stream, &self.ws);
            gpu::linear(&lw.moe.router.lin(), mix.offset(o * h * 2), h, ws.rlogits.ptr(), d.e, t, false, s)?;
            gpu::router_topk(ws.rlogits.ptr(), d.e, t, d.e, k, true, self.opts.router_bf16, ids.offset(o * k * 4), ids.offset((cap + o) * k * 4), s)?;
        }
        // routing -> host (one sync per layer)
        let kb = n * k * 4;
        let pin = self.pf().pin_ids.as_ptr();
        memcpy_d2h(pin, ids, kb, &self.stream)?;
        memcpy_d2h(unsafe { pin.add(kb) }, ids.offset(cap * k * 4), kb, &self.stream)?;
        self.stream.synchronize()?;
        let routing = {
            let sl = unsafe { std::slice::from_raw_parts(pin as *const u8, 2 * kb) };
            let idv: &[i32] = bytemuck::cast_slice(&sl[..kb]);
            let wv: &[f32] = bytemuck::cast_slice(&sl[kb..]);
            Routing { n_tokens: n, top_k: k, ids: idv.iter().map(|&i| i as u16).collect(), weights: wv.to_vec() }
        };
        let hid = Hidden { ptr: mix, n_tokens: n, dim: h };
        self.moe.forward(l, &hid, &routing, blk, &self.stream)?;
        for &(o, t) in subs {
            self.pf_shared(&lw.moe, mix.offset(o * h * 2), t)?;
            let (s, ws) = (&self.stream, &self.ws);
            gpu::moe_combine(blk.offset(o * h * 4), ws.sh_o.ptr(), h, ws.sg.ptr(), 1, h, t, s)?;
            gpu::hc_inject(xp.offset(o * hs * 4), Some(blk.offset(o * h * 4)), None, h, rawp.offset(o * ns * 4), ns, h, ns, t, s)?;
        }
        if self.last_routing.len() <= l {
            self.last_routing.resize(l + 1, Routing::default());
        }
        self.last_routing[l] = routing;
        Ok(())
    }
}

impl Qwen4Model {
    /// Prefill pass over tokens [l0, l0+n) already appended to the sequence. `last`: produce the logits of the
    /// final row (into `logits`).
    pub(super) fn forward_prefill(&mut self, id: SeqId, l0: usize, n: usize, last: bool, logits: &mut Vec<f32>, rope: Option<&[[i64; 3]]>, splice: &[(usize, DevPtr, usize)]) -> Result<()> {
        let ring = self.e.opts.state_ring;
        let sub = self.e.opts.chunk;
        let subs = split(n, sub, ring - 1);
        let keep_last = subs.last().unwrap().1.min(ring - 1);
        {
            let e = &mut self.e;
            if e.pf.as_ref().is_none_or(|p| p.cap < n) {
                e.pf = None;
                e.pf = Some(PfBufs::new(&e.d, n.max(e.opts.prefill_chunk.min(n.next_power_of_two())), sub)?);
            }
        }
        let st = self.seqs.get(&id).unwrap();
        let e = &mut self.e;
        let w = &self.w;
        let (h, hs) = (e.d.h, e.d.hs);
        let pos: Vec<[i64; 3]> = match rope {
            Some(r) => r.to_vec(),
            None => (0..n).map(|i| [(l0 + i) as i64 + st.rope_delta; 3]).collect(),
        };
        let rope_on = !text_positions(&pos, l0);
        e.rope = pos.clone();
        e.dl_on = false;
        e.xn_ready = false;
        let xp = e.pf().x.ptr();
        for &(o, t) in &subs {
            let toks: Vec<u32> = st.tokens[l0 + o..l0 + o + t].to_vec();
            e.embed(w, &toks, 0)?;
            for &(r, src, cnt) in splice {
                let (a, b) = (r.max(o), (r + cnt).min(o + t));
                if a < b {
                    memcpy_d2d(e.ws.emb.ptr().offset((a - o) * h * 2), src.offset((a - r) * h * 2), (b - a) * h * 2, &e.stream)?;
                }
            }
            gpu::embed_streams(e.ws.emb.ptr(), h, e.d.ns, t, xp.offset(o * hs * 4), &e.stream)?;
        }
        let nl = e.cfg.num_hidden_layers;
        for l in 0..nl {
            e.pf_layer(&w.layers[l], l, st, l0, n, &subs, rope_on).with_context(|| format!("prefill layer {l}"))?;
        }
        // hidden-stream history (last rows) for MTP / last_hidden / rollback
        let hn = n.min(sub);
        gpu::f32_to_bf16(xp.offset((n - hn) * hs * 4), hs, hs, hn, st.hist.ptr(), hs, &e.stream)?;
        if last {
            e.xn_ready = false;
            e.hc_pre(&w.mixer, xp.offset((n - 1) * hs * 4), 1)?;
            e.logits(w, 0..1, logits)?;
        }
        // MTP shadow pass: pairs (h_p, tok_{p+1}) for p in [l0-1, l0+n-2]
        let mut mtp_ok = st.mtp_ok;
        if e.opts.mtp && mtp_ok {
            let mseq = st.mtp_seq.unwrap();
            let start = l0.saturating_sub(1);
            if e.attn.seq_len(mseq) < start || (l0 > 0 && !st.prev_valid) {
                mtp_ok = false;
            } else {
                e.attn.truncate(mseq, start)?;
                let end = l0 + n - 1; // exclusive
                let mut p0 = start;
                while p0 < end {
                    let p1 = (p0 + sub).min(end);
                    let mut r = 0;
                    let mut p = p0;
                    if p < l0 {
                        memcpy_d2d(e.ws.mh_in.ptr(), st.prev_h.ptr(), hs * 2, &e.stream)?;
                        r = 1;
                        p += 1;
                    }
                    if p < p1 {
                        gpu::f32_to_bf16(xp.offset((p - l0) * hs * 4), hs, hs, p1 - p, e.ws.mh_in.ptr().offset(r * hs * 2), hs, &e.stream)?;
                    }
                    let mtoks: Vec<u32> = st.tokens[p0 + 1..p1 + 1].to_vec();
                    let mrope: Vec<[i64; 3]> = (p0..p1).map(|q| if q < l0 { st.last_rope } else { pos[q - l0] }).collect();
                    e.mtp_shadow(w, st, &mtoks, p0, Some(mrope))?;
                    p0 = p1;
                }
            }
        }
        let st = self.seqs.get_mut(&id).unwrap();
        st.mtp_ok = mtp_ok;
        st.mtp_chain = 0;
        st.last_rope = pos[n - 1];
        memcpy_d2d(st.prev_h.ptr(), st.hist.ptr().offset((hn - 1) * hs * 2), hs * 2, &self.e.stream)?;
        st.prev_valid = true;
        st.hist_start = l0 + n - hn;
        st.hist_n = hn;
        st.valid_min = l0 + n - keep_last;
        Ok(())
    }
}
