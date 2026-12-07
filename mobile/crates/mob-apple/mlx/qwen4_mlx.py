"""Qwen4-35B-A3B decode step in MLX (agent MC) — the alternative Apple path to the hand-written Metal backend.

One decode step = per layer: hyper-connection pre-mix -> mixer (Gated DeltaNet or Qwen Sparse Attention with the
lightning indexer) -> inject -> hyper-connection pre-mix -> MoE (router softmax/top-k/renorm, routed experts through
mx.gather_qmm on MLX-quantized expert stacks, sigmoid-gated shared expert) -> inject; final mixer -> lm_head.
Math follows SPEC.md / crates/moe-core (HF-verified); norm weights use the GGUF convention (final multiplier).

Check: an independent float64 NumPy implementation of the same step runs on the *dequantized* MLX weights, so the
difference isolates MLX kernel numerics (quantized matmul, gather_qmm, recurrences) from quantization error.
Runs on MLX CUDA (WSL, RTX 4060 Ti) or MLX CPU; on a Mac the same file runs on Metal unchanged.

  python -I qwen4_mlx.py [--steps 12] [--real-dims] [--cpu]
"""
import argparse, math, time
import numpy as np
import mlx.core as mx

TINY = dict(H=256, S=4, R=64, layers=8, attn_every=4, nk=2, nv=4, dk=64, dv=64, conv=4, nq=4, nkv=2, hd=64, rot=16,
            ih=2, idim=32, ratio=4, budget_groups=2, E=16, K=4, I=128, Ish=128, V=1000, theta=1e7)
REAL = dict(H=2048, S=4, R=256, layers=4, attn_every=4, nk=16, nv=32, dk=128, dv=128, conv=4, nq=16, nkv=2, hd=256,
            rot=64, ih=4, idim=128, ratio=4, budget_groups=4, E=16, K=8, I=512, Ish=512, V=16384, theta=1e7)
# REAL = real per-layer dims (H, heads, head dims, expert width); E and V reduced so the float64 reference fits < 8 GB RAM
BITS, GS = 6, 64  # MLX affine for every linear (experts and dense); compare ggml Q6_K in quant_compare.py


def silu(x, xp):
    return x / (1 + xp.exp(-x))


def sigmoid(x, xp):
    return 1 / (1 + xp.exp(-x))


def softplus(x, xp):
    return xp.log(1 + xp.exp(x))


# ------------------------------------------------------------------ weights
def make_weights(c, rng):
    H, S, R = c["H"], c["S"], c["R"]
    g = lambda *s, sc=None: (rng.standard_normal(s) * (sc if sc else 1 / math.sqrt(s[-1]))).astype(np.float32)
    norm = lambda n: (1 + 0.1 * rng.standard_normal(n)).astype(np.float32)
    W = {"emb": g(c["V"], H, sc=1.0), "lm_head": g(c["V"], H), "out_hc": dict(norm=norm(S * H), down=g(R, S * H), up=g(S * H, R))}
    layers = []
    for li in range(c["layers"]):
        L = {"attn_hc": dict(norm=norm(S * H), down=g(R + S, S * H), up=g(S * H, R)),
             "mlp_hc": dict(norm=norm(S * H), down=g(R + S, S * H), up=g(S * H, R))}
        if (li + 1) % c["attn_every"] == 0:
            nq, nkv, hd = c["nq"], c["nkv"], c["hd"]
            L["attn"] = dict(q=g(2 * nq * hd, H), k=g(nkv * hd, H), v=g(nkv * hd, H), o=g(H, nq * hd), q_norm=norm(hd), k_norm=norm(hd),
                             iq=g(c["ih"] * c["idim"], H), ik=g(c["idim"], H), iq_norm=norm(c["idim"]), ik_norm=norm(c["idim"]))
        else:
            kd, vd = c["nk"] * c["dk"], c["nv"] * c["dv"]
            L["dn"] = dict(qkvz=g(2 * kd + 2 * vd, H), ba=g(2 * c["nv"], H), conv=g(2 * kd + vd, c["conv"], sc=0.5),
                           A=-np.exp(rng.uniform(-1, 1, c["nv"])).astype(np.float32), dt=rng.uniform(-1, 1, c["nv"]).astype(np.float32),
                           norm=norm(c["dv"]), out=g(H, vd))
        L["moe"] = dict(router=g(c["E"], H), gate=g(c["E"], c["I"], H), up=g(c["E"], c["I"], H), down=g(c["E"], H, c["I"]),
                        sg=g(c["Ish"], H), su=g(c["Ish"], H), sd=g(H, c["Ish"]), sgate=g(1, H))
        layers.append(L)
    W["layers"] = layers
    return W


class QLinear:
    """MLX 6-bit affine weight; `.deq` is the exact dequantized f32 matrix the NumPy reference uses."""

    def __init__(self, w):
        self.q, self.s, self.b = mx.quantize(mx.array(w), group_size=GS, bits=BITS)
        self.deq = np.array(mx.dequantize(self.q, self.s, self.b, group_size=GS, bits=BITS)).astype(np.float64)
        self.out = w.shape[-2]

    def __call__(self, x):
        y = mx.quantized_matmul(x.reshape(1, -1), self.q, self.s, self.b, transpose=True, group_size=GS, bits=BITS)
        return y.reshape(-1)  # quantized_matmul needs a 2-D lhs


def quantize_tree(t):
    if isinstance(t, dict):
        return {k: (QLinear(v) if isinstance(v, np.ndarray) and v.ndim >= 2 and k not in ("conv", "emb") and v.shape[-1] % GS == 0 else quantize_tree(v)) for k, v in t.items()}
    if isinstance(t, list):
        return [quantize_tree(v) for v in t]
    return t


def deq_tree(t):
    if isinstance(t, QLinear):
        return t.deq
    if isinstance(t, dict):
        return {k: deq_tree(v) for k, v in t.items()}
    if isinstance(t, list):
        return [deq_tree(v) for v in t]
    return t.astype(np.float64) if isinstance(t, np.ndarray) else t


# ------------------------------------------------------------------ shared math, written once per framework
class Ops:
    def __init__(self, xp, mm):
        self.xp, self.mm = xp, mm  # mm(W, x): x[..., in] -> [..., out]

    def rms(self, x, w, eps=1e-6):
        xp = self.xp
        return x / xp.sqrt((x * x).mean(axis=-1, keepdims=True) + eps) * w

    def rope(self, x, pos, rot, theta):
        """x: [heads, d]; NeoX rotate-half on the first `rot` dims (text MRoPE == plain RoPE)."""
        xp = self.xp
        h = rot // 2
        inv = 1.0 / theta ** (np.arange(h, dtype=np.float64) * 2 / rot)
        f = pos * inv
        c, s = xp.array(np.cos(f).astype(np.float32)), xp.array(np.sin(f).astype(np.float32))
        if xp is np:
            c, s = np.cos(f), np.sin(f)
        a, b, rest = x[:, :h], x[:, h:rot], x[:, rot:]
        return xp.concatenate([a * c - b * s, b * c + a * s, rest], axis=-1)

    def hc_pre(self, hc, X, c, inject=True):
        xp = self.xp
        S, H, R = c["S"], c["H"], c["R"]
        xn = self.rms(X, hc["norm"].reshape(S, H) if not isinstance(hc["norm"], mx.array) else hc["norm"].reshape(S, H))
        flat = xn.reshape(S * H)
        dr = self.mm(hc["down"], flat)
        d, raw = (dr[:R], dr[R:]) if inject else (dr, None)
        u = self.mm(hc["up"], silu(d / S, xp))
        m = sigmoid(u, xp).reshape(S, H)
        return (m * xn).mean(axis=0), raw

    def inject(self, X, y, raw, S):
        return X + y[None, :] * (2 * sigmoid(raw / S, self.xp))[:, None]

    def moe(self, M, x, c, experts):
        xp = self.xp
        p = self.mm(M["router"], x)
        p = xp.exp(p - p.max())
        p = p / p.sum()
        pn = np.array(p).astype(np.float64)
        top = np.argsort(-pn, kind="stable")[: c["K"]]
        w = pn[top] / pn[top].sum()
        y = experts(M, x, top, w)
        sh = self.mm(M["sd"], silu(self.mm(M["sg"], x), xp) * self.mm(M["su"], x))
        return y + sh * sigmoid(self.mm(M["sgate"], x), xp)[0], top


def deltanet_step(o, D, x, st, c):
    xp = o.xp
    kd, vd, nk, nv, dk, dv = c["nk"] * c["dk"], c["nv"] * c["dv"], c["nk"], c["nv"], c["dk"], c["dv"]
    qkvz = o.mm(D["qkvz"], x)
    qkv, z = qkvz[: 2 * kd + vd], qkvz[2 * kd + vd:]
    ba = o.mm(D["ba"], x)
    b, a = ba[:nv], ba[nv:]
    win = xp.concatenate([st["conv"], qkv[None, :]], axis=0)  # [K, C]
    st["conv"] = win[1:]
    conv = silu((win * D["conv"].T).sum(axis=0), xp)
    q, k, v = conv[:kd].reshape(nk, dk), conv[kd:2 * kd].reshape(nk, dk), conv[2 * kd:].reshape(nv, dv)
    l2 = lambda t: t / xp.sqrt((t * t).sum(axis=-1, keepdims=True) + 1e-6)
    q, k = l2(q) / math.sqrt(dk), l2(k)
    rep = nv // nk
    # GGUF (llama.cpp tiled) v-head order: v-head j uses k-head j % nk (GGUF j = r*nk + k <-> HF head 2k + r).
    # Tiling, not np.repeat (which would be the HF j // rep mapping).
    q, k = xp.concatenate([q] * rep, axis=0), xp.concatenate([k] * rep, axis=0)
    g = D["A"] * softplus(a + D["dt"], xp)
    beta = sigmoid(b, xp)
    S = st["S"] * xp.exp(g)[:, None, None]  # [nv, dk, dv]
    kv = (S * k[:, :, None]).sum(axis=1)
    delta = (v - kv) * beta[:, None]
    S = S + k[:, :, None] * delta[:, None, :]
    st["S"] = S
    out = (S * q[:, :, None]).sum(axis=1)  # [nv, dv]
    out = o.rms(out, D["norm"]) * sigmoid(z.reshape(nv, dv), xp)
    return o.mm(D["out"], out.reshape(vd))


def qsa_step(o, A, x, st, pos, c):
    xp = o.xp
    nq, nkv, hd, rot = c["nq"], c["nkv"], c["hd"], c["rot"]
    qg = o.mm(A["q"], x).reshape(nq, 2 * hd)
    q, gate = o.rms(qg[:, :hd], A["q_norm"]), qg[:, hd:]
    k = o.rms(o.mm(A["k"], x).reshape(nkv, hd), A["k_norm"])
    v = o.mm(A["v"], x).reshape(nkv, hd)
    q, k = o.rope(q, pos, rot, c["theta"]), o.rope(k, pos, rot, c["theta"])
    st["K"].append(k)
    st["V"].append(v)
    iq = o.rope(o.rms(o.mm(A["iq"], x).reshape(c["ih"], c["idim"]), A["iq_norm"]), pos, rot, c["theta"])
    st["ikraw"].append(o.mm(A["ik"], x))
    r = c["ratio"]
    if len(st["ikraw"]) % r == 0:  # a group completed: compress (mean -> norm -> rope at the group's first position)
        g0 = len(st["ikraw"]) - r
        m = sum(st["ikraw"][g0:]) / r
        st["kc"].append(o.rope(o.rms(m, A["ik_norm"])[None, :], g0, rot, c["theta"])[0])
    ng = len(st["kc"])
    sel = []
    if ng:
        kc = xp.stack(st["kc"])
        sc = np.array(xp.maximum((kc[None, :, :] * iq[:, None, :]).sum(axis=-1), 0).sum(axis=0)).astype(np.float64) / math.sqrt(c["idim"])
        top = np.sort(np.argsort(-sc, kind="stable")[: c["budget_groups"]])
        sel = [int(gg) * r + i for gg in top for i in range(r)]
    sel += list(range(ng * r, pos + 1))  # uncompressed tail incl. the current token
    K = xp.stack([st["K"][j] for j in sel])  # [n, nkv, hd]
    Vv = xp.stack([st["V"][j] for j in sel])
    rep = nq // nkv
    Kq, Vq = xp.repeat(K, rep, axis=1), xp.repeat(Vv, rep, axis=1)  # [n, nq, hd]
    logits = (Kq * q[None]).sum(axis=-1) / math.sqrt(hd)  # [n, nq]
    p = xp.exp(logits - logits.max(axis=0, keepdims=True))
    p = p / p.sum(axis=0, keepdims=True)
    att = (p[:, :, None] * Vq).sum(axis=0)  # [nq, hd]
    att = att * sigmoid(gate, xp)
    return o.mm(A["o"], att.reshape(nq * hd)), len(sel)


def new_state(c, xp, zeros):
    st = []
    for li in range(c["layers"]):
        if (li + 1) % c["attn_every"] == 0:
            st.append(dict(K=[], V=[], ikraw=[], kc=[]))
        else:
            st.append(dict(conv=zeros((c["conv"] - 1, 2 * c["nk"] * c["dk"] + c["nv"] * c["dv"])), S=zeros((c["nv"], c["dk"], c["dv"]))))
    return st


def decode_step(o, W, st, tok, pos, c, experts):
    xp = o.xp
    S = c["S"]
    e = W["emb"][tok]
    X = xp.stack([e] * S)  # embedding -> all hyper-connection streams
    routes, nsel = [], 0
    for li, L in enumerate(W["layers"]):
        mixed, raw = o.hc_pre(L["attn_hc"], X, c)
        if "attn" in L:
            y, nsel = qsa_step(o, L["attn"], mixed, st[li], pos, c)
        else:
            y = deltanet_step(o, L["dn"], mixed, st[li], c)
        X = o.inject(X, y, raw, S)
        mixed, raw = o.hc_pre(L["mlp_hc"], X, c)
        y, top = o.moe(L["moe"], mixed, c, experts)
        routes.append(top)
        X = o.inject(X, y, raw, S)
    mixed, _ = o.hc_pre(W["out_hc"], X, c, inject=False)
    return o.mm(W["lm_head"], mixed), routes, nsel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--real-dims", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    if a.cpu:
        mx.set_default_device(mx.cpu)
    c = REAL if a.real_dims else TINY
    rng = np.random.default_rng(1)
    t0 = time.time()
    Wf = make_weights(c, rng)
    Wq = quantize_tree(Wf)
    Wd = deq_tree(Wq)
    print(f"mlx {mx.__version__} on {mx.default_device()} | config {'REAL dims, %d layers' % c['layers'] if a.real_dims else 'tiny'} | weights {time.time() - t0:.1f}s")

    # MLX: every linear is an MLX 6-bit quantized matmul; routed experts through mx.gather_qmm
    def mm_mlx(w, x):
        return w(x) if isinstance(w, QLinear) else (w @ x)

    def to_mx(t):
        if isinstance(t, dict):
            return {k: to_mx(v) for k, v in t.items()}
        if isinstance(t, list):
            return [to_mx(v) for v in t]
        return mx.array(t) if isinstance(t, np.ndarray) else t

    Wm = to_mx(Wq)

    def experts_mlx(M, x, top, w):
        idx = mx.array(top.astype(np.uint32))[None]
        xx = x[None, None]  # [1, 1, H]
        gq, uq, dq = M["gate"], M["up"], M["down"]
        gg = mx.gather_qmm(xx, gq.q, gq.s, gq.b, rhs_indices=idx, transpose=True, group_size=GS, bits=BITS)
        uu = mx.gather_qmm(xx, uq.q, uq.s, uq.b, rhs_indices=idx, transpose=True, group_size=GS, bits=BITS)
        h = silu(gg, mx) * uu  # [1, K, 1, I]
        dd = mx.gather_qmm(h, dq.q, dq.s, dq.b, rhs_indices=idx, transpose=True, group_size=GS, bits=BITS)
        return (dd.reshape(len(top), -1) * mx.array(w.astype(np.float32))[:, None]).sum(axis=0)

    def experts_np(M, x, top, w):
        y = 0
        for e, we in zip(top, w):
            y = y + we * (M["down"][e] @ (silu(M["gate"][e] @ x, np) * (M["up"][e] @ x)))
        return y

    om = Ops(mx, mm_mlx)
    on = Ops(np, lambda w, x: w @ x)
    stm = new_state(c, mx, lambda s: mx.zeros(s))
    stn = new_state(c, np, lambda s: np.zeros(s))
    toks = rng.integers(0, c["V"], a.steps)
    worst, agree, rsel = 0.0, 0, 0
    tm = 0.0
    for p, t in enumerate(toks):
        t1 = time.time()
        lm, rm, ns = decode_step(om, Wm, stm, int(t), p, c, experts_mlx)
        mx.eval(lm, stm)
        tm += time.time() - t1
        ln, rn, _ = decode_step(on, Wd, stn, int(t), p, c, experts_np)
        lm = np.array(lm).astype(np.float64)
        err = float(np.sqrt(((lm - ln) ** 2).sum() / (ln ** 2).sum()))
        worst = max(worst, err)
        agree += int(np.argmax(lm) == np.argmax(ln))
        rsel += sum(int(set(x.tolist()) == set(y.tolist())) for x, y in zip(rm, rn))
        if p < 3 or p == a.steps - 1:
            print(f"  step {p:2d}: logits rel err MLX vs float64 ref {err:.2e}  argmax {'==' if np.argmax(lm) == np.argmax(ln) else '!='}  QSA keys attended {ns}")
    print(f"RESULT steps={a.steps}: worst logits rel err {worst:.2e}, argmax agreement {agree}/{a.steps}, "
          f"expert-set agreement {rsel}/{a.steps * c['layers']}, MLX {1000 * tm / a.steps:.1f} ms/step ({c['layers']} layers, incl. Python dispatch)")


if __name__ == "__main__":
    main()
