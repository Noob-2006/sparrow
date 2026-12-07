// Chunked Gated DeltaNet prefill (the chunk-parallel WY form of HF torch_chunk_gated_delta_rule / fla
// chunk_gated_delta_rule), fp32 state, same input roundings as deltanet_scan_kernel.
// Per v head h, chunk of C tokens with in-chunk cumulative log-decay G_i:
//   A[i][j]  = -beta_i (k_i.k_j) exp(G_i - G_j)  (j < i);   T = (I - A)^-1 by forward substitution (HF loop)
//   value_i  = sum_j T_ij beta_j v_j;   kcd_i = sum_j T_ij beta_j exp(G_j) k_j
//   qg_i = q_i exp(G_i);   kd_i = k_i exp(G_last - G_i);   P_ij = (q_i.k_j) exp(G_i - G_j)  (j <= i)
// recurrence over chunks (sequential per head, columns of S independent):
//   vnew = value - kcd S;   o = qg S + P vnew;   S = S exp(G_last) + kd^T vnew
// Kernel 1 (dn_intra) is parallel over (chunk, head); kernel 2 (dn_inter) runs one warp per (head, 32 columns).
#include "common.cuh"

#define DNC 32

template <int DK>
__global__ void __launch_bounds__(128) dn_intra_kernel(const float* __restrict__ x, int ldx, int key_dim,
                                                       const float* __restrict__ a, const float* __restrict__ b,
                                                       int ldab, const float* __restrict__ A_log,
                                                       const float* __restrict__ dt_bias, int T, int nk, int nv,
                                                       int dv, float* __restrict__ value, float* __restrict__ kcd,
                                                       float* __restrict__ qg, float* __restrict__ kd,
                                                       float* __restrict__ P, float* __restrict__ gl) {
    extern __shared__ float sm[];
    constexpr int SK = DK + 1;  // padded rows: the (i, j) dot products below read rows j = lane (no bank conflicts)
    float* qs = sm;
    float* ks = qs + DNC * SK;
    float* vs = ks + DNC * SK;
    __shared__ float G[DNC], beta[DNC], M[DNC][DNC + 1], rowtmp[DNC], eg[DNC];
    const int c = blockIdx.x, h = blockIdx.y, tid = threadIdx.x, bd = blockDim.x;
    const int lane = tid & 31, warp = tid >> 5, nw = bd >> 5;
    const int t0 = c * DNC;
    const int nc = min(DNC, T - t0);
    const int kh = h / (nv / nk);
    // float4 loads, unrolled: many loads in flight (2 blocks / SM; the kernel was load-latency bound)
    const bool vec = ((ldx | key_dim | DK | dv) & 3) == 0 && ((size_t)x & 15) == 0;
    if (vec) {
#pragma unroll 4
        for (int idx = tid; idx < DNC * DK / 4; idx += bd) {
            const int i = idx / (DK / 4), d = (idx % (DK / 4)) * 4;
            float4 q = make_float4(0.f, 0.f, 0.f, 0.f), k = q;
            if (i < nc) {
                const float* xr = x + (size_t)(t0 + i) * ldx;
                q = *reinterpret_cast<const float4*>(xr + kh * DK + d);
                k = *reinterpret_cast<const float4*>(xr + key_dim + kh * DK + d);
            }
            float* qd = qs + i * SK + d;
            float* kd_ = ks + i * SK + d;
            qd[0] = round_bf(q.x); qd[1] = round_bf(q.y); qd[2] = round_bf(q.z); qd[3] = round_bf(q.w);
            kd_[0] = round_bf(k.x); kd_[1] = round_bf(k.y); kd_[2] = round_bf(k.z); kd_[3] = round_bf(k.w);
        }
#pragma unroll 4
        for (int idx = tid; idx < DNC * dv / 4; idx += bd) {
            const int i = idx / (dv / 4), d = (idx % (dv / 4)) * 4;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (i < nc) v = *reinterpret_cast<const float4*>(x + (size_t)(t0 + i) * ldx + 2 * key_dim + h * dv + d);
            float* vd = vs + i * dv + d;
            vd[0] = round_bf(v.x); vd[1] = round_bf(v.y); vd[2] = round_bf(v.z); vd[3] = round_bf(v.w);
        }
    } else {
        for (int idx = tid; idx < DNC * DK; idx += bd) {
            int i = idx / DK, d = idx % DK;
            float q = 0.f, k = 0.f;
            if (i < nc) {
                const float* xr = x + (size_t)(t0 + i) * ldx;
                q = round_bf(xr[kh * DK + d]);
                k = round_bf(xr[key_dim + kh * DK + d]);
            }
            qs[i * SK + d] = q;
            ks[i * SK + d] = k;
        }
        for (int idx = tid; idx < DNC * dv; idx += bd) {
            int i = idx / dv, d = idx % dv;
            vs[idx] = i < nc ? round_bf(x[(size_t)(t0 + i) * ldx + 2 * key_dim + h * dv + d]) : 0.f;
        }
    }
    if (tid < DNC) {
        float g = 0.f, be = 0.f;
        if (tid < nc) {
            const float A = -expf(A_log[h]);
            const float av = round_bf(a[(size_t)(t0 + tid) * ldab + h]);
            g = A * softplus_f(av + dt_bias[h]);
            be = round_bf(sigmoid_f(round_bf(b[(size_t)(t0 + tid) * ldab + h])));
        }
        G[tid] = g;
        beta[tid] = be;
    }
    __syncthreads();
    // L2 norms (q also scaled by DK^-0.5), one warp per row
    const float qscale = rsqrtf((float)DK);
    for (int i = warp; i < DNC; i += nw) {
        float sq = 0.f, sk = 0.f;
        for (int d = lane; d < DK; d += 32) {
            sq += qs[i * SK + d] * qs[i * SK + d];
            sk += ks[i * SK + d] * ks[i * SK + d];
        }
        sq = warp_sum(sq);
        sk = warp_sum(sk);
        const float rq = rsqrtf(sq + 1e-6f) * qscale, rk = rsqrtf(sk + 1e-6f);
        for (int d = lane; d < DK; d += 32) {
            qs[i * SK + d] *= rq;
            ks[i * SK + d] *= rk;
        }
    }
    if (tid == 0) {
        float s = 0.f;
        for (int i = 0; i < DNC; ++i) {
            s += G[i];
            G[i] = s;
        }
    }
    __syncthreads();
    if (tid < DNC) eg[tid] = expf(G[tid]);
    float* Pc = P + ((size_t)c * nv + h) * DNC * DNC;
    for (int p = tid; p < DNC * DNC; p += bd) {
        const int i = p / DNC, j = p % DNC;
        float m = 0.f, pq = 0.f;
        if (j <= i && i < nc) {
            float dkk = 0.f, dqk = 0.f;
            for (int d = 0; d < DK; ++d) {
                const float kj = ks[j * SK + d];
                dkk = fmaf(ks[i * SK + d], kj, dkk);
                dqk = fmaf(qs[i * SK + d], kj, dqk);
            }
            const float dec = expf(G[i] - G[j]);
            if (j < i) m = -beta[i] * dkk * dec;
            pq = dqk * dec;
        }
        M[i][j] = m;
        Pc[p] = pq;
    }
    __syncthreads();
    // forward substitution (HF): row_i[j] += sum_m row_i[m] * row_m[j], rows m < i already final
    for (int i = 1; i < DNC; ++i) {
        if (tid < i) {
            float s = M[i][tid];
            for (int m = tid + 1; m < i; ++m) s = fmaf(M[i][m], M[m][tid], s);
            rowtmp[tid] = s;
        }
        __syncthreads();
        if (tid < i) M[i][tid] = rowtmp[tid];
        __syncthreads();
    }
    // value / kcd / qg / kd   (T = M + I)
    for (int col = tid; col < dv; col += bd) {
        for (int i = 0; i < nc; ++i) {
            float s = beta[i] * vs[i * dv + col];
            for (int j = 0; j < i; ++j) s = fmaf(M[i][j], beta[j] * vs[j * dv + col], s);
            value[((size_t)(t0 + i) * nv + h) * dv + col] = s;
        }
    }
    const float glast = G[nc - 1];
    for (int col = tid; col < DK; col += bd) {
        for (int i = 0; i < nc; ++i) {
            float s = beta[i] * eg[i] * ks[i * SK + col];
            for (int j = 0; j < i; ++j) s = fmaf(M[i][j], beta[j] * eg[j] * ks[j * SK + col], s);
            const size_t o = ((size_t)(t0 + i) * nv + h) * DK + col;
            kcd[o] = s;
            qg[o] = qs[i * SK + col] * eg[i];
            kd[o] = ks[i * SK + col] * expf(glast - G[i]);
        }
    }
    if (tid == 0) gl[(size_t)c * nv + h] = expf(glast);
}

template <int DK>
__global__ void __launch_bounds__(32) dn_inter_kernel(const float* __restrict__ value, const float* __restrict__ kcd,
                                                      const float* __restrict__ qg, const float* __restrict__ kd,
                                                      const float* __restrict__ P, const float* __restrict__ gl,
                                                      float* __restrict__ state, int ring, long long L, int zero_init,
                                                      int T, int nv, int dv, float* __restrict__ out, int ldo) {
    const int h = blockIdx.x;
    const int v = blockIdx.y * 32 + threadIdx.x;
    const size_t slot_elems = (size_t)nv * DK * dv;
    float S[DK];
    {
        const float* sp = state + (size_t)(L % ring) * slot_elems + (size_t)h * DK * dv + v;
#pragma unroll
        for (int k = 0; k < DK; ++k) S[k] = zero_init ? 0.f : sp[(size_t)k * dv];
    }
    const int nch = (T + DNC - 1) / DNC;
    for (int c = 0; c < nch; ++c) {
        const int t0 = c * DNC;
        const int nc = min(DNC, T - t0);
        float vn[DNC];
#pragma unroll
        for (int i = 0; i < DNC; ++i) {
            float s = 0.f;
            if (i < nc) {
                const float4* kr = reinterpret_cast<const float4*>(kcd + ((size_t)(t0 + i) * nv + h) * DK);
#pragma unroll
                for (int k4 = 0; k4 < DK / 4; ++k4) {
                    float4 w = __ldg(kr + k4);
                    s = fmaf(w.x, S[4 * k4], s);
                    s = fmaf(w.y, S[4 * k4 + 1], s);
                    s = fmaf(w.z, S[4 * k4 + 2], s);
                    s = fmaf(w.w, S[4 * k4 + 3], s);
                }
                s = value[((size_t)(t0 + i) * nv + h) * dv + v] - s;
            }
            vn[i] = s;
        }
        const float* Pc = P + ((size_t)c * nv + h) * DNC * DNC;
#pragma unroll
        for (int i = 0; i < DNC; ++i) {
            if (i < nc) {
                float o = 0.f;
                const float4* qr = reinterpret_cast<const float4*>(qg + ((size_t)(t0 + i) * nv + h) * DK);
#pragma unroll
                for (int k4 = 0; k4 < DK / 4; ++k4) {
                    float4 w = __ldg(qr + k4);
                    o = fmaf(w.x, S[4 * k4], o);
                    o = fmaf(w.y, S[4 * k4 + 1], o);
                    o = fmaf(w.z, S[4 * k4 + 2], o);
                    o = fmaf(w.w, S[4 * k4 + 3], o);
                }
#pragma unroll
                for (int j = 0; j <= i; ++j) o = fmaf(__ldg(Pc + i * DNC + j), vn[j], o);
                out[(size_t)(t0 + i) * ldo + h * dv + v] = o;
            }
        }
        const float g = __ldg(gl + (size_t)c * nv + h);
#pragma unroll
        for (int k = 0; k < DK; ++k) S[k] *= g;
#pragma unroll
        for (int i = 0; i < DNC; ++i) {
            if (i < nc) {
                const float4* kr = reinterpret_cast<const float4*>(kd + ((size_t)(t0 + i) * nv + h) * DK);
                const float vi = vn[i];
#pragma unroll
                for (int k4 = 0; k4 < DK / 4; ++k4) {
                    float4 w = __ldg(kr + k4);
                    S[4 * k4] = fmaf(w.x, vi, S[4 * k4]);
                    S[4 * k4 + 1] = fmaf(w.y, vi, S[4 * k4 + 1]);
                    S[4 * k4 + 2] = fmaf(w.z, vi, S[4 * k4 + 2]);
                    S[4 * k4 + 3] = fmaf(w.w, vi, S[4 * k4 + 3]);
                }
            }
        }
    }
    float* so = state + (size_t)((L + T) % ring) * slot_elems + (size_t)h * DK * dv + v;
#pragma unroll
    for (int k = 0; k < DK; ++k) so[(size_t)k * dv] = S[k];
}

// Multi-warp variant of dn_inter: block = NW warps for (head, 32 columns); warp w owns state rows
// [w*DK/NW, (w+1)*DK/NW) of the 32 columns (registers), so the dependent chains are NW x shorter; partial dot
// products are reduced through a small shared buffer (small smem: all (head, column-block) blocks are resident
// at once - the recurrence is latency bound, waves would serialize it).
template <int DK, int NW>
__global__ void __launch_bounds__(NW * 32) dn_inter2_kernel(const float* __restrict__ value, const float* __restrict__ kcd,
                                                            const float* __restrict__ qg, const float* __restrict__ kd,
                                                            const float* __restrict__ P, const float* __restrict__ gl,
                                                            float* __restrict__ state, int ring, long long L,
                                                            int zero_init, int T, int nv, int dv,
                                                            float* __restrict__ out, int ldo) {
    constexpr int KS = DK / NW;
    __shared__ float red[NW][DNC][33];
    const int h = blockIdx.x, lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int v = blockIdx.y * 32 + lane;
    const int k0 = w * KS;
    const size_t slot_elems = (size_t)nv * DK * dv;
    float S[KS];
    {
        const float* sp = state + (size_t)(L % ring) * slot_elems + (size_t)h * DK * dv + v;
#pragma unroll
        for (int k = 0; k < KS; ++k) S[k] = zero_init ? 0.f : sp[(size_t)(k0 + k) * dv];
    }
    const int nch = (T + DNC - 1) / DNC;
    for (int c = 0; c < nch; ++c) {
        const int t0 = c * DNC;
        const int nc = min(DNC, T - t0);
        // partial kcd S
#pragma unroll 4
        for (int i = 0; i < DNC; ++i) {
            float s = 0.f;
            if (i < nc) {
                const float4* r = reinterpret_cast<const float4*>(kcd + ((size_t)(t0 + i) * nv + h) * DK + k0);
#pragma unroll
                for (int k4 = 0; k4 < KS / 4; ++k4) {
                    const float4 q = __ldg(r + k4);
                    s = fmaf(q.x, S[4 * k4], s);
                    s = fmaf(q.y, S[4 * k4 + 1], s);
                    s = fmaf(q.z, S[4 * k4 + 2], s);
                    s = fmaf(q.w, S[4 * k4 + 3], s);
                }
            }
            red[w][i][lane] = s;
        }
        __syncthreads();
        float vn[DNC];
#pragma unroll
        for (int i = 0; i < DNC; ++i) {
            float s = 0.f;
#pragma unroll
            for (int ww = 0; ww < NW; ++ww) s += red[ww][i][lane];
            vn[i] = i < nc ? value[((size_t)(t0 + i) * nv + h) * dv + v] - s : 0.f;
        }
        __syncthreads();
        // partial qg S
#pragma unroll 4
        for (int i = 0; i < DNC; ++i) {
            float s = 0.f;
            if (i < nc) {
                const float4* r = reinterpret_cast<const float4*>(qg + ((size_t)(t0 + i) * nv + h) * DK + k0);
#pragma unroll
                for (int k4 = 0; k4 < KS / 4; ++k4) {
                    const float4 q = __ldg(r + k4);
                    s = fmaf(q.x, S[4 * k4], s);
                    s = fmaf(q.y, S[4 * k4 + 1], s);
                    s = fmaf(q.z, S[4 * k4 + 2], s);
                    s = fmaf(q.w, S[4 * k4 + 3], s);
                }
            }
            red[w][i][lane] = s;
        }
        __syncthreads();
        const float* Pc = P + ((size_t)c * nv + h) * DNC * DNC;
#pragma unroll
        for (int ii = 0; ii < DNC / NW; ++ii) {
            const int i = ii * NW + w;
            if (i < nc) {
                float o = 0.f;
#pragma unroll
                for (int ww = 0; ww < NW; ++ww) o += red[ww][i][lane];
#pragma unroll
                for (int j = 0; j < DNC; ++j)
                    if (j <= i) o = fmaf(__ldg(Pc + i * DNC + j), vn[j], o);
                out[(size_t)(t0 + i) * ldo + h * dv + v] = o;
            }
        }
        const float g = __ldg(gl + (size_t)c * nv + h);
#pragma unroll
        for (int k = 0; k < KS; ++k) S[k] *= g;
#pragma unroll 4
        for (int i = 0; i < DNC; ++i) {
            if (i < nc) {
                const float4* r = reinterpret_cast<const float4*>(kd + ((size_t)(t0 + i) * nv + h) * DK + k0);
                const float vi = vn[i];
#pragma unroll
                for (int k4 = 0; k4 < KS / 4; ++k4) {
                    const float4 q = __ldg(r + k4);
                    S[4 * k4] = fmaf(q.x, vi, S[4 * k4]);
                    S[4 * k4 + 1] = fmaf(q.y, vi, S[4 * k4 + 1]);
                    S[4 * k4 + 2] = fmaf(q.z, vi, S[4 * k4 + 2]);
                    S[4 * k4 + 3] = fmaf(q.w, vi, S[4 * k4 + 3]);
                }
            }
        }
        __syncthreads();
    }
    float* so = state + (size_t)((L + T) % ring) * slot_elems + (size_t)h * DK * dv + v;
#pragma unroll
    for (int k = 0; k < KS; ++k) so[(size_t)(k0 + k) * dv] = S[k];
}

// Head-wide variant: one block per head covers all dv columns (warp = (column group of 32, k slice)), so the
// chunk's kcd / qg / kd rows are loaded once per head into shared memory with all loads in flight; the k slices
// reduce through shared memory. 32 blocks x (dv/32 * NKW) warps.
template <int DK, int NKW>
__global__ void __launch_bounds__(512) dn_inter3_kernel(const float* __restrict__ value, const float* __restrict__ kcd,
                                                        const float* __restrict__ qg, const float* __restrict__ kd,
                                                        const float* __restrict__ P, const float* __restrict__ gl,
                                                        float* __restrict__ state, int ring, long long L, int zero_init,
                                                        int T, int nv, int dv, float* __restrict__ out, int ldo) {
    constexpr int KS = DK / NKW;
    extern __shared__ float sm[];
    float* buf = sm;             // [DNC][DK]
    float* Ps = sm + DNC * DK;   // [DNC][DNC]
    float* red = Ps + DNC * DNC;  // [NKW][DNC][dv]
    const int h = blockIdx.x, lane = threadIdx.x & 31, w = threadIdx.x >> 5, tid = threadIdx.x, nt = blockDim.x;
    const int ncg = dv >> 5;
    const int cg = w % ncg, kw = w / ncg;
    const int v = cg * 32 + lane;
    const int k0 = kw * KS;
    const size_t slot_elems = (size_t)nv * DK * dv;
    float S[KS];
    {
        const float* sp = state + (size_t)(L % ring) * slot_elems + (size_t)h * DK * dv + v;
#pragma unroll
        for (int k = 0; k < KS; ++k) S[k] = zero_init ? 0.f : sp[(size_t)(k0 + k) * dv];
    }
    auto stage = [&](const float* src, int t0, int nc) {
        for (int e = tid; e < DNC * DK / 4; e += nt) {
            const int i = e / (DK / 4), k4 = e % (DK / 4);
            float4 q = make_float4(0.f, 0.f, 0.f, 0.f);
            if (i < nc) q = __ldg(reinterpret_cast<const float4*>(src + ((size_t)(t0 + i) * nv + h) * DK) + k4);
            reinterpret_cast<float4*>(buf)[e] = q;
        }
    };
    auto partial = [&]() {
#pragma unroll
        for (int i = 0; i < DNC; ++i) {
            const float4* r = reinterpret_cast<const float4*>(buf + i * DK + k0);
            float s0 = 0.f, s1 = 0.f;
#pragma unroll
            for (int k4 = 0; k4 < KS / 4; ++k4) {
                const float4 q = r[k4];
                s0 = fmaf(q.x, S[4 * k4], s0);
                s1 = fmaf(q.y, S[4 * k4 + 1], s1);
                s0 = fmaf(q.z, S[4 * k4 + 2], s0);
                s1 = fmaf(q.w, S[4 * k4 + 3], s1);
            }
            red[(kw * DNC + i) * dv + v] = s0 + s1;
        }
    };
    const int nch = (T + DNC - 1) / DNC;
    for (int c = 0; c < nch; ++c) {
        const int t0 = c * DNC;
        const int nc = min(DNC, T - t0);
        stage(kcd, t0, nc);
        {
            const float4* Pg = reinterpret_cast<const float4*>(P + ((size_t)c * nv + h) * DNC * DNC);
            for (int e = tid; e < DNC * DNC / 4; e += nt) reinterpret_cast<float4*>(Ps)[e] = __ldg(Pg + e);
        }
        __syncthreads();
        partial();
        __syncthreads();
        float vn[DNC];
#pragma unroll
        for (int i = 0; i < DNC; ++i) {
            float s = 0.f;
#pragma unroll
            for (int ww = 0; ww < NKW; ++ww) s += red[(ww * DNC + i) * dv + v];
            vn[i] = i < nc ? value[((size_t)(t0 + i) * nv + h) * dv + v] - s : 0.f;
        }
        stage(qg, t0, nc);
        __syncthreads();
        partial();
        __syncthreads();
#pragma unroll
        for (int ii = 0; ii < DNC / NKW; ++ii) {
            const int i = ii * NKW + kw;
            if (i < nc) {
                float o = 0.f;
#pragma unroll
                for (int ww = 0; ww < NKW; ++ww) o += red[(ww * DNC + i) * dv + v];
#pragma unroll
                for (int j = 0; j < DNC; ++j)
                    if (j <= i) o = fmaf(Ps[i * DNC + j], vn[j], o);
                out[(size_t)(t0 + i) * ldo + h * dv + v] = o;
            }
        }
        stage(kd, t0, nc);
        __syncthreads();
        const float g = __ldg(gl + (size_t)c * nv + h);
#pragma unroll
        for (int k = 0; k < KS; ++k) S[k] *= g;
#pragma unroll
        for (int i = 0; i < DNC; ++i) {
            const float4* r = reinterpret_cast<const float4*>(buf + i * DK + k0);
            const float vi = vn[i];
#pragma unroll
            for (int k4 = 0; k4 < KS / 4; ++k4) {
                const float4 q = r[k4];
                S[4 * k4] = fmaf(q.x, vi, S[4 * k4]);
                S[4 * k4 + 1] = fmaf(q.y, vi, S[4 * k4 + 1]);
                S[4 * k4 + 2] = fmaf(q.z, vi, S[4 * k4 + 2]);
                S[4 * k4 + 3] = fmaf(q.w, vi, S[4 * k4 + 3]);
            }
        }
        __syncthreads();
    }
    float* so = state + (size_t)((L + T) % ring) * slot_elems + (size_t)h * DK * dv + v;
#pragma unroll
    for (int k = 0; k < KS; ++k) so[(size_t)(k0 + k) * dv] = S[k];
}

template <int DK>
static void launch_inter(const float* value, const float* kcd, const float* qg, const float* kd, const float* P,
                         const float* gl, float* state, int ring, long long L, int zero_init, int T, int nv, int dv,
                         float* out, int ldo, cudaStream_t s) {
    constexpr int NKW = 4;
    const size_t sm3 = (size_t)(DNC * DK + DNC * DNC + NKW * DNC * dv) * sizeof(float);
    if (dv <= 128 && sm3 <= 96 * 1024) {
        static bool init = false;
        if (!init) {
            cudaFuncSetAttribute(dn_inter3_kernel<DK, NKW>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
            init = true;
        }
        dn_inter3_kernel<DK, NKW><<<nv, (dv / 32) * NKW * 32, sm3, s>>>(value, kcd, qg, kd, P, gl, state, ring, L,
                                                                       zero_init, T, nv, dv, out, ldo);
    } else {
        dn_inter2_kernel<DK, 4><<<dim3(nv, dv / 32), 128, 0, s>>>(value, kcd, qg, kd, P, gl, state, ring, L, zero_init, T,
                                                                  nv, dv, out, ldo);
    }
}

// Processes tokens [0, T) of the sub-chunk: reads the state snapshot at slot L % ring (zero if zero_init),
// writes core output rows and the final state into slot (L + T) % ring. ws: value [T*nv*dv], kcd/qg/kd [T*nv*dk],
// P [ceil(T/32)*nv*32*32], gl [ceil(T/32)*nv] floats.
MC_EXPORT int moe_core_deltanet_chunked(const float* x, int ldx, int key_dim, const float* a, const float* b, int ldab,
                                        const float* A_log, const float* dt_bias, float* state, int ring, long long L,
                                        int zero_init, float* out, int ldo, int T, int nk, int nv, int dk, int dv,
                                        float* value, float* kcd, float* qg, float* kd, float* P, float* gl,
                                        cudaStream_t s) {
    if (T <= 0) return 0;
    if (dv % 32 != 0) return -1;
    const int nch = (T + DNC - 1) / DNC;
    dim3 g1(nch, nv);
    const size_t sm = (size_t)(2 * DNC * (dk + 1) + DNC * dv) * sizeof(float);
    switch (dk) {
        case 64:
            dn_intra_kernel<64><<<g1, 128, sm, s>>>(x, ldx, key_dim, a, b, ldab, A_log, dt_bias, T, nk, nv, dv, value,
                                                   kcd, qg, kd, P, gl);
            launch_inter<64>(value, kcd, qg, kd, P, gl, state, ring, L, zero_init, T, nv, dv, out, ldo, s);
            break;
        case 128: {
            static bool init = false;
            if (!init) {
                cudaFuncSetAttribute(dn_intra_kernel<128>, cudaFuncAttributeMaxDynamicSharedMemorySize, 64 * 1024);
                init = true;
            }
            if (sm > 64 * 1024) return -1;
            dn_intra_kernel<128><<<g1, 128, sm, s>>>(x, ldx, key_dim, a, b, ldab, A_log, dt_bias, T, nk, nv, dv,
                                                    value, kcd, qg, kd, P, gl);
            launch_inter<128>(value, kcd, qg, kd, P, gl, state, ring, L, zero_init, T, nv, dv, out, ldo, s);
            break;
        }
        default:
            return -1;
    }
    return 0;
}
