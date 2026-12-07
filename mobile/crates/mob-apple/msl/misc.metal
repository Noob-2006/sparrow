// mob-apple: norms, RoPE/MRoPE, elementwise, softmax, top-k, causal conv1d, hyper-connection mix/inject.
#include "mob_common.h"

#ifdef MOB_METAL
#define mob_sin(x) precise::sin(x)
#define mob_cos(x) precise::cos(x)
#else
#define mob_sin(x) std::sin(x)
#define mob_cos(x) std::cos(x)
#endif

// Threadgroup reductions (shm needs >= 32 floats). Every thread gets the result.
MOB_INLINE float tg_sum(float v, threadgroup float* shm, ushort tiisg, ushort sgitg, uint nthreads) {
    const uint nsg = (nthreads + 31) / 32;
    v = simd_sum(v);
    if (tiisg == 0) shm[sgitg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = 0.0f;
    for (uint i = 0; i < nsg; ++i) s += shm[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return s;
}
MOB_INLINE float tg_max(float v, threadgroup float* shm, ushort tiisg, ushort sgitg, uint nthreads) {
    const uint nsg = (nthreads + 31) / 32;
    v = simd_max(v);
    if (tiisg == 0) shm[sgitg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = shm[0];
    for (uint i = 1; i < nsg; ++i) s = max(s, shm[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return s;
}
MOB_INLINE uint tg_sum_u(uint v, threadgroup uint* shm, ushort tiisg, ushort sgitg, uint nthreads) {
    const uint nsg = (nthreads + 31) / 32;
    v = simd_sum(v);
    if (tiisg == 0) shm[sgitg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint s = 0;
    for (uint i = 0; i < nsg; ++i) s += shm[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return s;
}

// ------------------------------------------------------------------ RMSNorm: y = x * rsqrt(mean(x^2)+eps) * w per group
// grid = rows * (n / group) threadgroups.
kernel void rmsnorm(device const float* x BUF(0), device const float* w BUF(1), device float* y BUF(2),
                    constant NormArgs& a BUF(3), threadgroup float* shm TGMEM(0), MOB_BUILTINS) {
    const uint ng = a.n / a.group;
    const uint row = tgpig.x / ng, g = tgpig.x % ng;
    const ulong base = (ulong)row * a.n + g * a.group;
    float ss = 0.0f;
    for (uint i = tpitg.x; i < a.group; i += ntg.x) {
        const float v = x[base + i];
        ss += v * v;
    }
    ss = tg_sum(ss, shm, tiisg, sgitg, ntg.x);
    const float r = rsqrt(ss / float(a.group) + a.eps);
    for (uint i = tpitg.x; i < a.group; i += ntg.x) y[base + i] = x[base + i] * r * w[g * a.group + i];
}

// HF RMSNormGated: y = w * x/rms(x) * act(z), rows of n. grid = rows.
kernel void rmsnorm_gated(device const float* x BUF(0), device const float* z BUF(1), device const float* w BUF(2),
                          device float* y BUF(3), constant NormArgs& a BUF(4), threadgroup float* shm TGMEM(0),
                          MOB_BUILTINS) {
    const ulong base = (ulong)tgpig.x * a.n;
    float ss = 0.0f;
    for (uint i = tpitg.x; i < a.n; i += ntg.x) {
        const float v = x[base + i];
        ss += v * v;
    }
    ss = tg_sum(ss, shm, tiisg, sgitg, ntg.x);
    const float r = rsqrt(ss / float(a.n) + a.eps);
    for (uint i = tpitg.x; i < a.n; i += ntg.x) {
        const float g = z[base + i];
        const float ga = a.act ? mob_silu(g) : mob_sigmoid(g);
        y[base + i] = w[i] * (x[base + i] * r) * ga;
    }
}

// x /= sqrt(sum x^2 + eps) per row of n, in place. grid = rows.
kernel void l2norm(device float* x BUF(0), constant NormArgs& a BUF(1), threadgroup float* shm TGMEM(0), MOB_BUILTINS) {
    const ulong base = (ulong)tgpig.x * a.n;
    float ss = 0.0f;
    for (uint i = tpitg.x; i < a.n; i += ntg.x) ss += x[base + i] * x[base + i];
    ss = tg_sum(ss, shm, tiisg, sgitg, ntg.x);
    const float r = rsqrt(ss + a.eps);
    for (uint i = tpitg.x; i < a.n; i += ntg.x) x[base + i] *= r;
}

// ------------------------------------------------------------------ NeoX rotate-half RoPE / interleaved MRoPE
// x: [n_tok][n_heads][head_dim] in place; inv_freq: f32[rot/2] (host-computed, YaRN-adjusted if needed);
// pos: i32 [n_tok] (sec0 == 0) or [n_tok][3] (t, h, w) for MRoPE. grid = (n_heads, n_tok), threads = rot/2.
kernel void rope(device float* x BUF(0), device const int* pos BUF(1), constant RopeArgs& a BUF(2),
                 device const float* inv_freq BUF(3), MOB_BUILTINS) {
    const uint i = tpitg.x, h = tgpig.x, t = tgpig.y;
    const uint half_rot = a.rot_dims / 2;
    if (i >= half_rot) return;
    float p;
    if (a.sec0 == 0) {
        p = float(pos[t]);
    } else {
        uint comp = 0;
        if (i % 3 == 1 && i < a.sec1 * 3) comp = 1;
        else if (i % 3 == 2 && i < a.sec2 * 3) comp = 2;
        p = float(pos[t * 3 + comp]);
    }
    const float f = p * inv_freq[i];
    const float c = mob_cos(f) * a.attn_scale, s = mob_sin(f) * a.attn_scale;
    device float* xh = x + ((ulong)t * a.n_heads + h) * a.head_dim;
    const float x0 = xh[i], x1 = xh[i + half_rot];
    xh[i] = x0 * c - x1 * s;
    xh[i + half_rot] = x1 * c + x0 * s;
}

// ------------------------------------------------------------------ elementwise (grid = ceil(n / 256), 256 threads)
kernel void silu_mul(device const float* av BUF(0), device const float* bv BUF(1), device float* y BUF(2),
                     constant EwArgs& a BUF(3), MOB_BUILTINS) {
    const uint i = tgpig.x * ntg.x + tpitg.x;
    if (i < a.n) y[i] = mob_silu(av[i]) * bv[i];
}
kernel void sigmoid_ip(device float* x BUF(0), constant EwArgs& a BUF(1), MOB_BUILTINS) {
    const uint i = tgpig.x * ntg.x + tpitg.x;
    if (i < a.n) x[i] = mob_sigmoid(x[i]);
}
kernel void axpy(device const float* x BUF(0), device float* y BUF(1), constant EwArgs& a BUF(2), MOB_BUILTINS) {
    const uint i = tgpig.x * ntg.x + tpitg.x;
    if (i < a.n) y[i] += a.alpha * x[i];
}

// row softmax in place; grid = rows, 256 threads.
kernel void softmax_rows(device float* x BUF(0), constant EwArgs& a BUF(1), threadgroup float* shm TGMEM(0),
                         MOB_BUILTINS) {
    device float* r = x + (ulong)tgpig.x * a.cols;
    float m = -FLT_MAX;
    for (uint i = tpitg.x; i < a.cols; i += ntg.x) m = max(m, r[i]);
    m = tg_max(m, shm, tiisg, sgitg, ntg.x);
    float s = 0.0f;
    for (uint i = tpitg.x; i < a.cols; i += ntg.x) {
        const float e = exp(r[i] - m);
        r[i] = e;
        s += e;
    }
    s = tg_sum(s, shm, tiisg, sgitg, ntg.x);
    const float inv = 1.0f / s;
    for (uint i = tpitg.x; i < a.cols; i += ntg.x) r[i] *= inv;
}

// ------------------------------------------------------------------ top-k (router top-8 of 256, QSA top-512 of n_groups)
// One threadgroup (256 threads) per row; k <= 2048.
//  1. radix select of the k-th largest order-preserving key P (32 counting passes);
//  2. ordered compaction: all keys > P, then the lowest-index keys == P until k are taken;
//  3. bitonic sort in threadgroup memory by (value desc, index asc) or by index asc.
// shm: 2 * 2048 uint (sort keys / indices) + 64 uint scratch = 16.6 KB.
#define TOPK_TG 256
#define TOPK_CAP 2048
MOB_INLINE uint fkey(float f) {
    const uint u = as_type<uint>(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
kernel void topk(device const float* x BUF(0), device int* oidx BUF(1), device float* oval BUF(2),
                 constant TopKArgs& a BUF(3), threadgroup uint* shm TGMEM(0), MOB_BUILTINS) {
    threadgroup uint* sk = shm;
    threadgroup uint* si = shm + TOPK_CAP;
    threadgroup uint* scratch = shm + 2 * TOPK_CAP;
    device const float* r = x + (ulong)tgpig.x * a.n;
    const uint tid = tpitg.x, nth = ntg.x;
    const uint k = min(a.k, a.n);
    // 1. radix select
    uint prefix = 0;
    for (int bit = 31; bit >= 0; --bit) {
        const uint cand = prefix | (1u << bit);
        uint c = 0;
        for (uint i = tid; i < a.n; i += nth) c += (fkey(r[i]) >= cand) ? 1u : 0u;
        c = tg_sum_u(c, scratch, tiisg, sgitg, nth);
        if (c >= k) prefix = cand;
    }
    uint cgt = 0;
    for (uint i = tid; i < a.n; i += nth) cgt += (fkey(r[i]) > prefix) ? 1u : 0u;
    cgt = tg_sum_u(cgt, scratch, tiisg, sgitg, nth);
    const uint need_eq = k - cgt;
    // 2. ordered compaction, one tile of nth elements at a time
    uint pos_gt = 0, pos_eq = 0;
    for (uint base = 0; base < a.n; base += nth) {
        const uint i = base + tid;
        const uint key = (i < a.n) ? fkey(r[i]) : 0u;
        const uint fg = (i < a.n && key > prefix) ? 1u : 0u;
        const uint fe = (i < a.n && key == prefix) ? 1u : 0u;
        const uint pg = simd_prefix_exclusive_sum(fg), pe = simd_prefix_exclusive_sum(fe);
        const uint tg_ = simd_sum(fg), te = simd_sum(fe);
        if (tiisg == 0) {
            scratch[sgitg] = tg_;
            scratch[32 + sgitg] = te;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint og = 0, oe = 0, totg = 0, tote = 0;
        for (uint s = 0; s < nth / 32; ++s) {
            if (s < sgitg) {
                og += scratch[s];
                oe += scratch[32 + s];
            }
            totg += scratch[s];
            tote += scratch[32 + s];
        }
        if (fg) {
            const uint p = pos_gt + og + pg;
            sk[p] = key;
            si[p] = i;
        }
        if (fe) {
            const uint q = pos_eq + oe + pe;
            if (q < need_eq) {
                sk[cgt + q] = key;
                si[cgt + q] = i;
            }
        }
        pos_gt += totg;
        pos_eq += tote;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // 3. bitonic sort of the k selected entries (padded to a power of two)
    uint np = 1;
    while (np < k) np <<= 1;
    for (uint i = k + tid; i < np; i += nth) {
        sk[i] = 0u;
        si[i] = 0xFFFFFFFFu;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint size = 2; size <= np; size <<= 1) {
        for (uint stride = size >> 1; stride > 0; stride >>= 1) {
            for (uint e = tid; e < np / 2; e += nth) {
                const uint lo = 2 * e - (e & (stride - 1));
                const uint hi = lo + stride;
                const bool up = ((lo & size) == 0);
                const uint ka = sk[lo], kb = sk[hi], ia = si[lo], ib = si[hi];
                // "a before b" in the final order
                bool a_first;
                if (a.order == 1) a_first = ia < ib;
                else a_first = (ka > kb) || (ka == kb && ia < ib);
                if (a_first != up) {
                    sk[lo] = kb;
                    sk[hi] = ka;
                    si[lo] = ib;
                    si[hi] = ia;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    for (uint i = tid; i < k; i += nth) {
        const uint id = si[i];
        oidx[(ulong)tgpig.x * a.k + i] = int(id);
        oval[(ulong)tgpig.x * a.k + i] = r[id];
    }
}

// ------------------------------------------------------------------ depthwise causal conv1d with rolling state
// x [n_tok][ch], w [ch][kernel] (taps per channel, last = current), state [(kernel-1)*dil][ch] (oldest first, in/out).
// grid = ceil(ch / 128), 128 threads, one thread per channel.
MOB_INLINE float conv_win(int i, uint c, uint hist, uint ch, device const float* x, device const float* st) {
    return (i < (int)hist) ? st[(ulong)i * ch + c] : x[(ulong)(i - (int)hist) * ch + c];
}
kernel void conv1d_causal(device const float* x BUF(0), device const float* w BUF(1), device float* st BUF(2),
                          device float* y BUF(3), constant ConvArgs& a BUF(4), MOB_BUILTINS) {
    const uint c = tgpig.x * ntg.x + tpitg.x;
    if (c >= a.channels) return;
    const uint hist = (a.ksize - 1) * a.dilation;
    for (uint t = 0; t < a.n_tok; ++t) {
        const int cur = int(t + hist);
        float s = 0.0f;
        for (uint k = 0; k < a.ksize; ++k)
            s += w[(ulong)c * a.ksize + k] * conv_win(cur - int((a.ksize - 1 - k) * a.dilation), c, hist, a.channels, x, st);
        y[(ulong)t * a.channels + c] = a.silu ? mob_silu(s) : s;
    }
    const uint total = hist + a.n_tok;
    for (uint i = 0; i < hist; ++i)  // src index > i, so in-place update reads state entries not yet overwritten
        st[(ulong)i * a.channels + c] = conv_win(int(total - hist + i), c, hist, a.channels, x, st);
}

// ------------------------------------------------------------------ hyper-connections
// mixed[t][i] = mean_s xn[t][s][i] * m[t][s][i]; grid = (ceil(H / 256), n_tok).
kernel void hc_mix(device const float* xn BUF(0), device const float* m BUF(1), device float* mixed BUF(2),
                   constant HcArgs& a BUF(3), MOB_BUILTINS) {
    const uint i = tgpig.x * ntg.x + tpitg.x, t = tgpig.y;
    if (i >= a.hidden) return;
    float s = 0.0f;
    for (uint st = 0; st < a.streams; ++st) {
        const ulong o = ((ulong)t * a.streams + st) * a.hidden + i;
        s += xn[o] * m[o];
    }
    mixed[(ulong)t * a.hidden + i] = s / float(a.streams);
}
// X[t][s][i] += inj[t][s] * av[t][i]; grid = (ceil(S*H / 256), n_tok).
kernel void hc_inject(device const float* av BUF(0), device const float* inj BUF(1), device float* X BUF(2),
                      constant HcArgs& a BUF(3), MOB_BUILTINS) {
    const uint e = tgpig.x * ntg.x + tpitg.x, t = tgpig.y;
    if (e >= a.streams * a.hidden) return;
    const uint s = e / a.hidden, i = e % a.hidden;
    X[(ulong)t * a.streams * a.hidden + e] += inj[t * a.streams + s] * av[(ulong)t * a.hidden + i];
}

// ------------------------------------------------------------------ device-resident forward ops (mob_core::ResOp)
// copy_rows: dst[r*a1 + i] = src[r*a0 + i], i < n, r < a.n_tok (rows). grid = (ceil(n/256), rows), 256 threads.
kernel void copy_rows(device const float* src BUF(0), device float* dst BUF(1), constant ResArgs& a BUF(2), MOB_BUILTINS) {
    const uint i = tgpig.x * ntg.x + tpitg.x, r = tgpig.y;
    if (i < a.n) dst[(ulong)r * a.a1 + i] = src[(ulong)r * a.a0 + i];
}
// scale_ip: x *= alpha; fill: x = alpha; gate_mul: x *= sigmoid(gate). grid = ceil(n/256).
kernel void scale_ip(device float* x BUF(0), constant ResArgs& a BUF(1), MOB_BUILTINS) {
    const uint i = tgpig.x * ntg.x + tpitg.x;
    if (i < a.n) x[i] *= a.alpha;
}
kernel void fill_f32(device float* x BUF(0), constant ResArgs& a BUF(1), MOB_BUILTINS) {
    const uint i = tgpig.x * ntg.x + tpitg.x;
    if (i < a.n) x[i] = a.alpha;
}
kernel void gate_mul(device const float* g BUF(0), device float* x BUF(1), constant ResArgs& a BUF(2), MOB_BUILTINS) {
    const uint i = tgpig.x * ntg.x + tpitg.x;
    if (i < a.n) x[i] *= mob_sigmoid(g[i]);
}
// hc_preact: n_tok, a0 = dr, a1 = rank, a2 = streams, flag = inject. grid = (ceil((rank+S)/256), n_tok).
kernel void hc_preact(device const float* dm BUF(0), device float* m BUF(1), device float* inj BUF(2),
                      constant ResArgs& a BUF(3), MOB_BUILTINS) {
    const uint i = tgpig.x * ntg.x + tpitg.x, t = tgpig.y;
    const float sf = (float)a.a2;
    if (i < a.a1) {
        m[(ulong)t * a.a1 + i] = mob_silu(dm[(ulong)t * a.a0 + i] / sf);
    } else if (a.flag && i < a.a1 + a.a2) {
        const uint k = i - a.a1;
        inj[(ulong)t * a.a2 + k] = 2.0f * mob_sigmoid(dm[(ulong)t * a.a0 + a.a1 + k] / sf);
    }
}
// dn_gates: n_tok, a0 = Hv. grid = ceil(n_tok*Hv/256).
kernel void dn_gates(device const float* ba BUF(0), device const float* av BUF(1), device const float* dtb BUF(2),
                     device float* g BUF(3), device float* beta BUF(4), constant ResArgs& a BUF(5), MOB_BUILTINS) {
    const uint i = tgpig.x * ntg.x + tpitg.x;
    if (i >= a.n_tok * a.a0) return;
    const uint t = i / a.a0, h = i % a.a0;
    beta[i] = mob_sigmoid(ba[(ulong)t * 2 * a.a0 + h]);
    const float x = ba[(ulong)t * 2 * a.a0 + a.a0 + h] + dtb[h];
    const float sp = x > 20.0f ? x : log(1.0f + exp(x));
    g[i] = av[h] * sp;
}
// ple_gate: n_tok, a0 = streams, a1 = hidden. grid = (streams, n_tok), 256 threads, shm 32 floats.
kernel void ple_gate(device const float* key BUF(0), device const float* qn BUF(1), device const float* val BUF(2),
                     device float* gv BUF(3), constant ResArgs& a BUF(4), threadgroup float* shm TGMEM(0), MOB_BUILTINS) {
    const uint k = tgpig.x, t = tgpig.y, h = a.a1;
    const ulong o = ((ulong)t * a.a0 + k) * h;
    float s = 0.0f;
    for (uint i = tpitg.x; i < h; i += ntg.x) s += key[o + i] * qn[o + i];
    s = tg_sum(s, shm, tiisg, sgitg, ntg.x);
    const float dot = s / sqrt((float)h);
    const float sgn = dot > 0.0f ? 1.0f : (dot < 0.0f ? -1.0f : 0.0f);
    const float gg = mob_sigmoid(sqrt(max(fabs(dot), 1e-6f)) * sgn);
    for (uint i = tpitg.x; i < h; i += ntg.x) gv[o + i] = gg * val[(ulong)t * h + i];
}
