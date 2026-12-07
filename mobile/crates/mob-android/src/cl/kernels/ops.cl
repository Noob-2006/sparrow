// Non-quantized ops. Semantics follow mob_core::backend::Op exactly (argument order is documented there);
// the math mirrors the HF-verified CUDA reference in crates/moe-core/cuda/{elementwise,attention,deltanet}.cu.
// Every buffer argument is (pointer, byte offset) because mob_core::Buf slices are arbitrary byte ranges and
// OpenCL sub-buffers need CL_DEVICE_MEM_BASE_ADDR_ALIGN alignment.
#define BUF(T, n) global T *n##_, ulong n##_o
#define P(T, n) global T *n = (global T *)((global char *)n##_ + n##_o)

// RmsNorm { rows, n, group, eps }: y = x / rms(x over each group of `group`) * w[i % n]. grid (ngroups*LWS)
kernel void rmsnorm(BUF(const float, x), BUF(const float, w), BUF(float, y), uint n, uint group, float eps) {
    P(const float, x); P(const float, w); P(float, y);
    local float sh[LWS];
    const ulong g = get_group_id(0), lid = get_local_id(0);
    const ulong base = g * group;
    float ss = 0.0f;
    for (uint d = lid; d < group; d += LWS) ss += x[base + d] * x[base + d];
    ss = wg_sum(ss, sh);
    const float rs = rsqrt(ss / (float)group + eps);
    for (uint d = lid; d < group; d += LWS) y[base + d] = x[base + d] * rs * w[(base + d) % n];
}

// RmsNormGated { rows, n, eps, act }: y = w * x/rms(x) * act(z). act_sigmoid: 1 sigmoid, 0 silu. grid (rows*LWS)
kernel void rmsnorm_gated(BUF(const float, x), BUF(const float, z), BUF(const float, w), BUF(float, y), uint n,
                          float eps, uint act_sigmoid) {
    P(const float, x); P(const float, z); P(const float, w); P(float, y);
    local float sh[LWS];
    const ulong base = (ulong)get_group_id(0) * n;
    const uint lid = get_local_id(0);
    float ss = 0.0f;
    for (uint d = lid; d < n; d += LWS) ss += x[base + d] * x[base + d];
    ss = wg_sum(ss, sh);
    const float rs = rsqrt(ss / (float)n + eps);
    for (uint d = lid; d < n; d += LWS) {
        const float g = z[base + d];
        y[base + d] = w[d] * x[base + d] * rs * (act_sigmoid ? sigmoid_f(g) : silu_f(g));
    }
}

// L2Norm { rows, n, eps }: x /= sqrt(sum x^2 + eps), in place. grid (rows*LWS)
kernel void l2norm(BUF(float, x), uint n, float eps) {
    P(float, x);
    local float sh[LWS];
    const ulong base = (ulong)get_group_id(0) * n;
    const uint lid = get_local_id(0);
    float ss = 0.0f;
    for (uint d = lid; d < n; d += LWS) ss += x[base + d] * x[base + d];
    ss = wg_sum(ss, sh);
    const float r = rsqrt(ss + eps);
    for (uint d = lid; d < n; d += LWS) x[base + d] *= r;
}

// Rope { n_tok, n_heads, head_dim, rot_dims, theta }: NeoX rotate-half on the first rot_dims of each head, in
// place; inv_freq[i] = theta^(-2i/rot_dims). grid (rot_dims/2, n_heads, n_tok)
kernel void rope_neox(BUF(float, x), BUF(const int, pos), uint n_heads, uint head_dim, uint rot_dims, float theta) {
    P(float, x); P(const int, pos);
    const uint i = get_global_id(0), h = get_global_id(1), t = get_global_id(2);
    const uint half_ = rot_dims / 2;
    if (i >= half_) return;
    const float inv_freq = pow(theta, -2.0f * (float)i / (float)rot_dims);
    const float ang = (float)pos[t] * inv_freq;
    const float c = cos(ang), s = sin(ang);
    global float *p = x + ((ulong)t * n_heads + h) * head_dim;
    const float a = p[i], b = p[i + half_];
    p[i] = a * c - b * s;
    p[i + half_] = b * c + a * s;
}

// SiluMul { n }: y = silu(a) * b. Sigmoid { n } in place. Axpy { n, alpha }: y += alpha * x. grid (n)
kernel void silu_mul(BUF(const float, a), BUF(const float, b), BUF(float, y), uint n) {
    P(const float, a); P(const float, b); P(float, y);
    const uint i = get_global_id(0);
    if (i < n) y[i] = silu_f(a[i]) * b[i];
}
kernel void sigmoid_ip(BUF(float, x), uint n) {
    P(float, x);
    const uint i = get_global_id(0);
    if (i < n) x[i] = sigmoid_f(x[i]);
}
kernel void axpy(BUF(const float, x), BUF(float, y), uint n, float alpha) {
    P(const float, x); P(float, y);
    const uint i = get_global_id(0);
    if (i < n) y[i] = fma(alpha, x[i], y[i]);
}

// Softmax { rows, n } in place. grid (rows*LWS)
kernel void softmax_rows(BUF(float, x), uint n) {
    P(float, x);
    local float sh[LWS];
    global float *r = x + (ulong)get_group_id(0) * n;
    const uint lid = get_local_id(0);
    float mx = -INFINITY;
    for (uint i = lid; i < n; i += LWS) mx = fmax(mx, r[i]);
    mx = wg_max(mx, sh);
    float s = 0.0f;
    for (uint i = lid; i < n; i += LWS) { const float e = exp(r[i] - mx); r[i] = e; s += e; }
    s = wg_sum(s, sh);
    const float inv = 1.0f / s;
    for (uint i = lid; i < n; i += LWS) r[i] *= inv;
}

// TopK { rows, n, k }: descending, ties -> lowest index. n <= 1024, k <= 64. grid (rows*LWS)
kernel void topk_rows(BUF(const float, x), BUF(int, idx), BUF(float, val), uint n, uint k) {
    P(const float, x); P(int, idx); P(float, val);
    local float p[1024];
    local float sh[LWS];
    local int shi[LWS];
    const uint row = get_group_id(0), lid = get_local_id(0);
    global const float *r = x + (ulong)row * n;
    for (uint e = lid; e < n; e += LWS) p[e] = r[e];
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint kk = 0; kk < k; ++kk) {
        float bv = -INFINITY;
        int bi = 0x7fffffff;
        for (uint e = lid; e < n; e += LWS) {
            const float v = p[e];
            if (v > bv || (v == bv && (int)e < bi)) { bv = v; bi = (int)e; }
        }
        sh[lid] = bv; shi[lid] = bi;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint s = LWS >> 1; s > 0; s >>= 1) {
            if (lid < s) {
                const float ov = sh[lid + s]; const int oi = shi[lid + s];
                if (ov > sh[lid] || (ov == sh[lid] && oi < shi[lid])) { sh[lid] = ov; shi[lid] = oi; }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (lid == 0) {
            idx[(ulong)row * k + kk] = shi[0];
            val[(ulong)row * k + kk] = sh[0];
            if (shi[0] >= 0 && shi[0] < (int)n) p[shi[0]] = -INFINITY;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

// Conv1dCausal { n_tok, channels, kernel, dilation, silu }:
//   y[t,c] = sum_k w[c*K + k] * xin(t - (K-1-k)*dil), xin(<0) taken from state ((K-1)*dil x C, oldest first).
// The state is updated with the last (K-1)*dil inputs. grid (C)
kernel void conv1d_causal(BUF(const float, x), BUF(const float, w), BUF(float, state), BUF(float, y), uint T,
                          uint C, uint K, uint dil, uint act_silu) {
    P(const float, x); P(const float, w); P(float, state); P(float, y);
    const uint c = get_global_id(0);
    if (c >= C) return;
    const int SL = (int)((K - 1) * dil);
    for (uint t = 0; t < T; ++t) {
        float acc = 0.0f;
        for (uint k = 0; k < K; ++k) {
            const int id = (int)t - (int)((K - 1 - k) * dil);
            const float v = id >= 0 ? x[(ulong)id * C + c] : state[(ulong)(SL + id) * C + c];
            acc = fma(w[(ulong)c * K + k], v, acc);
        }
        y[(ulong)t * C + c] = act_silu ? silu_f(acc) : acc;
    }
    // new state = last SL entries of [state ; x]
    if (SL > 0) {
        if ((int)T >= SL) {
            for (int j = 0; j < SL; ++j) state[(ulong)j * C + c] = x[(ulong)(T - SL + j) * C + c];
        } else {
            for (int j = 0; j < SL - (int)T; ++j) state[(ulong)j * C + c] = state[(ulong)(j + T) * C + c];
            for (uint j = 0; j < T; ++j) state[(ulong)(SL - T + j) * C + c] = x[(ulong)j * C + c];
        }
    }
}

// DeltaNet { n_tok, n_v_heads, dk, dv }: q,k (T x Hv x dk) pre-normalised/scaled, v (T x Hv x dv), g = log decay,
// beta (T x Hv), state (Hv x dk x dv, in/out), out (T x Hv x dv).
//   S <- S*exp(g); kv = S^T k; delta = (v - kv)*beta; S <- S + k delta^T; o = S^T q
// One group per value head, one work-item per value column; the DK-long state column lives in private memory.
#ifndef DKMAX
#define DKMAX 128
#endif
kernel void deltanet(BUF(const float, q), BUF(const float, k), BUF(const float, v), BUF(const float, g),
                     BUF(const float, beta), BUF(float, state), BUF(float, out), uint T, uint H, uint dk) {
    P(const float, q); P(const float, k); P(const float, v); P(const float, g); P(const float, beta);
    P(float, state); P(float, out);
    local float q_s[DKMAX];
    local float k_s[DKMAX];
    const uint h = get_group_id(0), c = get_local_id(0), dv = get_local_size(0);
    float s[DKMAX];
    global float *sp = state + (ulong)h * dk * dv + c;
    for (uint i = 0; i < dk; ++i) s[i] = sp[(ulong)i * dv];
    for (uint t = 0; t < T; ++t) {
        const ulong qk = ((ulong)t * H + h) * dk;
        for (uint i = c; i < dk; i += dv) { q_s[i] = q[qk + i]; k_s[i] = k[qk + i]; }
        barrier(CLK_LOCAL_MEM_FENCE);
        const float decay = exp(g[(ulong)t * H + h]);
        const float bt = beta[(ulong)t * H + h];
        float kvm = 0.0f;
        for (uint i = 0; i < dk; ++i) { s[i] *= decay; kvm = fma(s[i], k_s[i], kvm); }
        const float delta = (v[((ulong)t * H + h) * dv + c] - kvm) * bt;
        float o = 0.0f;
        for (uint i = 0; i < dk; ++i) { s[i] = fma(k_s[i], delta, s[i]); o = fma(s[i], q_s[i], o); }
        out[((ulong)t * H + h) * dv + c] = o;
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (uint i = 0; i < dk; ++i) sp[(ulong)i * dv] = s[i];
}

// QsaIndexerScore { n_tok, heads, d, n_groups }: score[t,g] = sum_h relu(q[t,h].kc[g]) / sqrt(d).
// grid (n_groups, n_tok). kc_half selects an f16 key cache (Custom path; Op contract is f32).
kernel void qsa_indexer_score(BUF(const float, q), BUF(const void, kc), BUF(float, score), uint heads, uint d,
                              uint n_groups, uint kc_half) {
    P(const float, q); P(const void, kc); P(float, score);
    const uint gi = get_global_id(0), t = get_global_id(1);
    if (gi >= n_groups) return;
    float s = 0.0f;
    for (uint h = 0; h < heads; ++h) {
        global const float *qp = q + ((ulong)t * heads + h) * d;
        float a = 0.0f;
        if (kc_half) {
            global const half *kp = (global const half *)kc + (ulong)gi * d;
            for (uint i = 0; i < d; i += 4) a += dot(vload4(0, qp + i), vload_half4(0, kp + i));
        } else {
            global const float *kp = (global const float *)kc + (ulong)gi * d;
            for (uint i = 0; i < d; i += 4) a += dot(vload4(0, qp + i), vload4(0, kp + i));
        }
        s += fmax(a, 0.0f);
    }
    score[(ulong)t * n_groups + gi] = s * rsqrt((float)d);
}

// QsaAttention { n_tok, n_q, n_kv, head_dim, n_sel, kv_len }: softmax(q.k_sel / sqrt(hd)) . v_sel over the selected
// key indices idx[t, j] (-1 = skip); GQA (q head h uses kv head h / (n_q/n_kv)). The output gate is the caller's.
// Split over the selected list: grid (CH*nsplit, n_q, n_tok), local CH; writes partials (m, l, acc[hd]).
inline float ldkv(global const void *p, ulong i, uint is_half) {
    return is_half ? vload_half(i, (global const half *)p) : ((global const float *)p)[i];
}
kernel void qsa_attn_split(BUF(const float, q), BUF(const void, kc), BUF(const void, vc), BUF(const int, idx),
                           BUF(float, part), uint n_q, uint n_kv, uint hd, uint n_sel, uint nsplit,
                           uint kv_half) {
    P(const float, q); P(const void, kc); P(const void, vc); P(const int, idx); P(float, part);
    local float p[256];
    local int kp_l[256];
    local float sh[256];
    const uint CH = get_local_size(0);
    const uint sp = get_group_id(0), head = get_group_id(1), t = get_group_id(2), lid = get_local_id(0);
    const uint kvh = head / (n_q / n_kv);
    const uint j = sp * CH + lid;
    global const float *qp = q + ((ulong)t * n_q + head) * hd;
    const int kpos = j < n_sel ? idx[(ulong)t * n_sel + j] : -1;
    kp_l[lid] = kpos;
    float s = -INFINITY;
    if (kpos >= 0) {
        const ulong kb = ((ulong)kpos * n_kv + kvh) * hd;
        float a = 0.0f;
        for (uint i = 0; i < hd; ++i) a = fma(qp[i], ldkv(kc, kb + i, kv_half), a);
        s = a * rsqrt((float)hd);
    }
    const float m = wg_max(s, sh);
    const float e = (kpos >= 0) ? exp(s - m) : 0.0f;
    p[lid] = e;
    const float l = wg_sum(e, sh);  // barriers inside make p[] / kp_l[] visible
    global float *pp = part + (((ulong)t * n_q + head) * nsplit + sp) * (hd + 2);
    if (lid == 0) { pp[0] = m; pp[1] = l; }
    for (uint dd = lid; dd < hd; dd += CH) {
        float acc = 0.0f;
        for (uint jj = 0; jj < CH; ++jj) {
            const int kq = kp_l[jj];
            if (kq >= 0) acc = fma(p[jj], ldkv(vc, ((ulong)kq * n_kv + kvh) * hd + dd, kv_half), acc);
        }
        pp[2 + dd] = acc;
    }
}
// grid (hd, n_q, n_tok): out[t, head, d] = sum_s e^(m_s-M) acc_s / sum_s e^(m_s-M) l_s
kernel void qsa_attn_combine(BUF(const float, part), BUF(float, out), uint n_q, uint hd, uint nsplit) {
    P(const float, part); P(float, out);
    const uint d = get_global_id(0), head = get_global_id(1), t = get_global_id(2);
    global const float *pp = part + ((ulong)t * n_q + head) * nsplit * (hd + 2);
    float M = -INFINITY;
    for (uint s = 0; s < nsplit; ++s) M = fmax(M, pp[s * (hd + 2)]);
    float L = 0.0f, A = 0.0f;
    for (uint s = 0; s < nsplit; ++s) {
        const float m = pp[s * (hd + 2)];
        if (m == -INFINITY) continue;
        const float w = exp(m - M);
        L = fma(pp[s * (hd + 2) + 1], w, L);
        A = fma(pp[s * (hd + 2) + 2 + d], w, A);
    }
    out[((ulong)t * n_q + head) * hd + d] = L > 0.0f ? A / L : 0.0f;
}

// HcMix { n_tok, streams, hidden }: mixed[t,h] = mean_s(m[t,s,h] * xn[t,s,h]). grid (H, T)
kernel void hc_mix(BUF(const float, xn), BUF(const float, m), BUF(float, mixed), uint S, uint H) {
    P(const float, xn); P(const float, m); P(float, mixed);
    const uint h = get_global_id(0), t = get_global_id(1);
    if (h >= H) return;
    float acc = 0.0f;
    for (uint s = 0; s < S; ++s) {
        const ulong i = ((ulong)t * S + s) * H + h;
        acc = fma(m[i], xn[i], acc);
    }
    mixed[(ulong)t * H + h] = acc / (float)S;
}
// HcInject { n_tok, streams, hidden }: X[t,s,:] += inj[t,s] * a[t,:]. grid (S*H, T)
kernel void hc_inject(BUF(const float, a), BUF(const float, inj), BUF(float, X), uint S, uint H) {
    P(const float, a); P(const float, inj); P(float, X);
    const uint i = get_global_id(0), t = get_global_id(1);
    if (i >= S * H) return;
    const uint s = i / H, h = i % H;
    X[(ulong)t * S * H + i] = fma(inj[(ulong)t * S + s], a[(ulong)t * H + h], X[(ulong)t * S * H + i]);
}

// ---------------------------------------------------------------- prefill GEMM on a dequantised f16 weight tile
// Y[t*ldy + r] = beta*Y + sum_c W[r, c] X[t, c]  (W = rows [r0, r0+rows) of the weight; Y offset by r0). 16x16 tiles. grid (ceil16(rows), ceil16(T)), local (16,16)
#define TL 16
kernel void gemm_f16w(global const half *W, uint rows, uint cols, BUF(const float, X), uint T, BUF(float, Y),
                      uint ldy, float beta) {
    P(const float, X); P(float, Y);
    local float Ws[TL][TL + 1];
    local float Xs[TL][TL + 1];
    const uint lr = get_local_id(0), lt = get_local_id(1);
    const uint r = get_group_id(0) * TL + lr, t = get_group_id(1) * TL + lt;
    float acc = 0.0f;
    for (uint c0 = 0; c0 < cols; c0 += TL) {
        const uint wr = get_group_id(0) * TL + lt;
        Ws[lt][lr] = (wr < rows && c0 + lr < cols) ? vload_half((ulong)wr * cols + c0 + lr, W) : 0.0f;
        Xs[lt][lr] = (t < T && c0 + lr < cols) ? X[(ulong)t * cols + c0 + lr] : 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint kk = 0; kk < TL; ++kk) acc = fma(Ws[lr][kk], Xs[lt][kk], acc);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (r < rows && t < T) {
        global float *yp = Y + (ulong)t * ldy + r;
        *yp = (beta != 0.0f ? beta * *yp : 0.0f) + acc;
    }
}

// Memory-bandwidth probe (COSTS.md): grid-stride read of n4 float4.
kernel void bw_read(global const float4 *src, uint n4, global float *out) {
    const uint gid = get_global_id(0), gs = get_global_size(0);
    float4 acc = (float4)(0.0f);
    for (uint i = gid; i < n4; i += gs) acc += src[i];
    out[gid] = acc.x + acc.y + acc.z + acc.w;
}

// ---- device-resident forward ops (mob_core::backend::ResOp) ----
// CopyRows { rows, n, src_stride, dst_stride }: grid (n, rows)
kernel void res_copy_rows(BUF(const float, x), BUF(float, y), uint n, uint ss, uint ds) {
    P(const float, x); P(float, y);
    const uint i = get_global_id(0), r = get_global_id(1);
    if (i < n) y[(ulong)r * ds + i] = x[(ulong)r * ss + i];
}
kernel void res_scale(BUF(float, x), uint n, float alpha) {
    P(float, x);
    const uint i = get_global_id(0);
    if (i < n) x[i] *= alpha;
}
kernel void res_fill(BUF(float, x), uint n, float v) {
    P(float, x);
    const uint i = get_global_id(0);
    if (i < n) x[i] = v;
}
kernel void res_gate_mul(BUF(const float, g), BUF(float, x), uint n) {
    P(const float, g); P(float, x);
    const uint i = get_global_id(0);
    if (i < n) x[i] *= sigmoid_f(g[i]);
}
// HcPreAct: grid (rank + streams, n_tok)
kernel void res_hc_preact(BUF(const float, dm), BUF(float, m), BUF(float, inj), uint dr, uint rank, uint S, uint inject) {
    P(const float, dm); P(float, m); P(float, inj);
    const uint i = get_global_id(0), t = get_global_id(1);
    const float sf = (float)S;
    if (i < rank) m[(ulong)t * rank + i] = silu_f(dm[(ulong)t * dr + i] / sf);
    else if (inject && i < rank + S) inj[(ulong)t * S + (i - rank)] = 2.0f * sigmoid_f(dm[(ulong)t * dr + i] / sf);
}
// DeltaNetGates: grid (Hv, n_tok)
kernel void res_dn_gates(BUF(const float, ba), BUF(const float, av), BUF(const float, dtb), BUF(float, g), BUF(float, beta), uint nv) {
    P(const float, ba); P(const float, av); P(const float, dtb); P(float, g); P(float, beta);
    const uint h = get_global_id(0), t = get_global_id(1);
    if (h >= nv) return;
    beta[(ulong)t * nv + h] = sigmoid_f(ba[(ulong)t * 2 * nv + h]);
    g[(ulong)t * nv + h] = av[h] * softplus_f(ba[(ulong)t * 2 * nv + nv + h] + dtb[h]);
}
// PleGate: one work-group (LWS) per (stream, token). grid (S*LWS, n_tok)
kernel void res_ple_gate(BUF(const float, key), BUF(const float, qn), BUF(const float, val), BUF(float, gv), uint S, uint H) {
    P(const float, key); P(const float, qn); P(const float, val); P(float, gv);
    local float sh[LWS];
    const uint k = get_group_id(0), t = get_global_id(1), lid = get_local_id(0);
    const ulong o = ((ulong)t * S + k) * H;
    float s = 0.0f;
    for (uint i = lid; i < H; i += LWS) s = fma(key[o + i], qn[o + i], s);
    sh[lid] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint w = LWS / 2; w > 0; w >>= 1) {
        if (lid < w) sh[lid] += sh[lid + w];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float dot = sh[0] / sqrt((float)H);
    const float sgn = copysign(1.0f, dot); // == f32::signum (CPU reference)
    const float sg = sigmoid_f(sqrt(fmax(fabs(dot), 1e-6f)) * sgn);
    for (uint i = lid; i < H; i += LWS) gv[o + i] = sg * val[(ulong)t * H + i];
}
