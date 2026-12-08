// Fused decode-path kernels (T <= 8): fewer launches and fewer passes over small activations.
//   gemv_multi      : several weight matrices sharing one input vector in ONE launch (DeltaNet in_proj qkv/z/b/a,
//                     hyper-connection down+inject, shared expert gate/up/gate-logit, PLE key/value), optional input
//                     prologue computed per block into shared memory (silu(g)*u for the shared-expert down proj,
//                     the DeltaNet gated RMSNorm for out_proj), f32 or bf16 outputs.
//   hc_up_mix       : hyper-connection silu(down/S) -> up GEMV -> sigmoid -> gated mean over streams, one launch.
//   hc_inject_norm  : [MoE combine] + X += y * inject + the next module's grouped RMSNorm, one launch.
// Rounding points are identical to the unfused kernels (only f32 summation order of GEMV dots may differ).
#include "common.cuh"
#include <cstdlib>

#define MS_MAX 6

struct MultiSeg {
    LinW w[MS_MAX];
    void* y[MS_MAX];
    int ldy[MS_MAX];
    int ybf16[MS_MAX];
    int row0[MS_MAX + 1];  // prefix sums of rows
    int nseg;
};

// Dot products of one weight row with T input rows (warp-wide; result valid in all lanes after warp_sum).
template <int NT, int UNR = 2>
__device__ __forceinline__ void row_dot(const LinW& W, int row, const bf16* __restrict__ x, int ldx, int T,
                                        float* acc) {
    const int lane = threadIdx.x & 31;
    const int cols = W.cols;
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.f;
    if (W.fmt == FMT_FP8) {
        const uint8_t* wrow = (const uint8_t*)W.w + (size_t)row * cols;
        const int nbc = (cols + 127) >> 7;
        const float* srow = W.s + (size_t)(row >> 7) * nbc;
        const int nch = cols >> 4;
#pragma unroll UNR
        for (int c = lane; c < nch; c += 32) {
            uint4 wv = __ldg(reinterpret_cast<const uint4*>(wrow) + c);
            const int col0 = c << 4;
            const float sc = __ldg(srow + (col0 >> 7));
            float wf[16];
            const uint32_t wr[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 a = fp8x2_to_f2((uint16_t)(wr[i] & 0xffff));
                float2 b = fp8x2_to_f2((uint16_t)(wr[i] >> 16));
                wf[4 * i + 0] = a.x; wf[4 * i + 1] = a.y; wf[4 * i + 2] = b.x; wf[4 * i + 3] = b.y;
            }
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (t < T) {
                    const uint4* xp = reinterpret_cast<const uint4*>(x + (size_t)t * ldx + col0);
                    uint4 x0 = xp[0], x1 = xp[1];
                    const bf16* xa = reinterpret_cast<const bf16*>(&x0);
                    const bf16* xb = reinterpret_cast<const bf16*>(&x1);
                    float p = 0.f;
#pragma unroll
                    for (int i = 0; i < 8; ++i) p = fmaf(wf[i], bf2f(xa[i]), p);
#pragma unroll
                    for (int i = 0; i < 8; ++i) p = fmaf(wf[8 + i], bf2f(xb[i]), p);
                    acc[t] = fmaf(p, sc, acc[t]);
                }
            }
        }
    } else {
        const bf16* wrow = (const bf16*)W.w + (size_t)row * cols;
        const int nch = cols >> 3;
#pragma unroll 2
        for (int c = lane; c < nch; c += 32) {
            uint4 wv = __ldg(reinterpret_cast<const uint4*>(wrow) + c);
            const bf16* wb = reinterpret_cast<const bf16*>(&wv);
            float wf[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) wf[i] = bf2f(wb[i]);
            const int col0 = c << 3;
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (t < T) {
                    uint4 xv = *reinterpret_cast<const uint4*>(x + (size_t)t * ldx + col0);
                    const bf16* xa = reinterpret_cast<const bf16*>(&xv);
                    float p = acc[t];
#pragma unroll
                    for (int i = 0; i < 8; ++i) p = fmaf(wf[i], bf2f(xa[i]), p);
                    acc[t] = p;
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t)
        if (t < T) acc[t] = warp_sum(acc[t]);
}

enum { PRO_NONE = 0, PRO_SILU_MUL = 1, PRO_GATED_NORM = 2 };

struct Prologue {
    // PRO_SILU_MUL: x[t][c] = bf(bf(silu(bf(g))) * bf(u))      g, u f32 with row stride ld
    // PRO_GATED_NORM: per group of D (= head_v_dim): x = bf(bf(w * bf(bf(a) * rs)) * act(bf(b))), a=core, b=z
    const float* a;
    const float* b;
    int ld;
    const bf16* w;
    int D;
    float eps;
    int act_sigmoid;
};

template <int NT, int PRO, int UNR = 2>
__global__ void __launch_bounds__(256) gemv_multi_kernel(MultiSeg M, const bf16* __restrict__ xg, int ldx, int T,
                                                         Prologue P) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    const int cols = M.w[0].cols;
    const bf16* x = xg;
    int lx = ldx;
    if (PRO != PRO_NONE) {
        bf16* xs = reinterpret_cast<bf16*>(smem_raw);
        if (PRO == PRO_SILU_MUL) {
            for (int i = threadIdx.x; i < T * cols; i += blockDim.x) {
                int t = i / cols, c = i - t * cols;
                float gv = round_bf(P.a[(size_t)t * P.ld + c]);
                float uv = round_bf(P.b[(size_t)t * P.ld + c]);
                xs[i] = f2bf(round_bf(silu_f(gv)) * uv);
            }
        } else {
            // one warp per (t, group) row of D elements
            const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
            const int G = cols / P.D;
            for (int r = warp; r < T * G; r += nw) {
                const int t = r / G, gi = r - t * G;
                const float* xa = P.a + (size_t)t * P.ld + (size_t)gi * P.D;
                const float* zb = P.b + (size_t)t * P.ld + (size_t)gi * P.D;
                float ss = 0.f;
                for (int d = lane; d < P.D; d += 32) {
                    float v = round_bf(xa[d]);
                    ss += v * v;
                }
                ss = warp_sum(ss);
                const float rs = rsqrtf(ss / (float)P.D + P.eps);
                for (int d = lane; d < P.D; d += 32) {
                    float n = round_bf(round_bf(xa[d]) * rs);
                    float v = round_bf(bf2f(P.w[d]) * n);
                    float g = round_bf(zb[d]);
                    xs[(size_t)t * cols + (size_t)gi * P.D + d] = f2bf(v * (P.act_sigmoid ? sigmoid_f(g) : silu_f(g)));
                }
            }
        }
        __syncthreads();
        x = xs;
        lx = cols;
    }
    const int warps = blockDim.x >> 5;
    const int grow = blockIdx.x * warps + (threadIdx.x >> 5);
    if (grow >= M.row0[M.nseg]) return;
    int sgi = 0;
#pragma unroll
    for (int i = 1; i < MS_MAX; ++i)
        if (i < M.nseg && grow >= M.row0[i]) sgi = i;
    const int row = grow - M.row0[sgi];
    float acc[NT];
    row_dot<NT, UNR>(M.w[sgi], row, x, lx, T, acc);
    if ((threadIdx.x & 31) == 0) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t < T) {
                size_t idx = (size_t)t * M.ldy[sgi] + row;
                if (M.ybf16[sgi]) reinterpret_cast<bf16*>(M.y[sgi])[idx] = f2bf(acc[t]);
                else reinterpret_cast<float*>(M.y[sgi])[idx] = acc[t];
            }
        }
    }
}

template <int NT>
static int launch_multi(const MultiSeg& M, const bf16* x, int ldx, int T, int pro, const Prologue& P, cudaStream_t s) {
    const int warps = 8;
    const int rows = M.row0[M.nseg];
    const int grid = cdiv(rows, warps);
    size_t sm = pro == PRO_NONE ? 0 : (size_t)T * M.w[0].cols * sizeof(bf16);
    if (sm > 48 * 1024) return -3;
    switch (pro) {
        case PRO_NONE: gemv_multi_kernel<NT, PRO_NONE><<<grid, warps * 32, 0, s>>>(M, x, ldx, T, P); break;
        case PRO_SILU_MUL: gemv_multi_kernel<NT, PRO_SILU_MUL><<<grid, warps * 32, sm, s>>>(M, x, ldx, T, P); break;
        case PRO_GATED_NORM: gemv_multi_kernel<NT, PRO_GATED_NORM><<<grid, warps * 32, sm, s>>>(M, x, ldx, T, P); break;
        default: return -4;
    }
    return 0;
}

// Returns 0 on success, < 0 if unsupported (caller falls back to unfused kernels).
MC_EXPORT int moe_core_gemv_multi(const LinW* w, void* const* y, const int* ldy, const int* ybf16, int nseg,
                                  const bf16* x, int ldx, int T, int pro, const float* pa, const float* pb, int pld,
                                  const bf16* pw, int pD, float peps, int pact_sigmoid, cudaStream_t s) {
    if (T <= 0) return 0;
    if (T > 8 || nseg < 1 || nseg > MS_MAX) return -1;
    MultiSeg M;
    M.nseg = nseg;
    M.row0[0] = 0;
    for (int i = 0; i < nseg; ++i) {
        if (w[i].cols != w[0].cols) return -2;
        if ((w[i].fmt == FMT_FP8 && (w[i].cols & 15)) || (w[i].fmt == FMT_BF16 && (w[i].cols & 7))) return -2;
        M.w[i] = w[i];
        M.y[i] = y[i];
        M.ldy[i] = ldy[i];
        M.ybf16[i] = ybf16[i];
        M.row0[i + 1] = M.row0[i] + w[i].rows;
    }
    for (int i = nseg; i < MS_MAX; ++i) {
        M.w[i] = w[0];
        M.y[i] = nullptr;
        M.ldy[i] = 0;
        M.ybf16[i] = 0;
        M.row0[i + 1] = M.row0[nseg];
    }
    Prologue P{pa, pb, pld, pw, pD, peps, pact_sigmoid};
    if (pro == PRO_GATED_NORM && (pD <= 0 || w[0].cols % pD)) return -2;
    if (T <= 1) return launch_multi<1>(M, x, ldx, T, pro, P, s);
    if (T <= 2) return launch_multi<2>(M, x, ldx, T, pro, P, s);
    if (T <= 4) return launch_multi<4>(M, x, ldx, T, pro, P, s);
    return launch_multi<8>(M, x, ldx, T, pro, P, s);
}

// ---------------------------------------------------------------- hc_up_mix
// a[t][r] = bf(silu(bf(bf(d[t][r]) / S)));  u[t][s*H+h] = up[s*H+h] . a[t];
// mixed[t][h] = bf( sum_s bf( bf(sigmoid(bf(u))) * xn[t][s*H+h] ) / S )
template <int NT>
__global__ void __launch_bounds__(256) hc_up_mix_kernel(LinW up, const float* __restrict__ d, int ldd, int R,
                                                        const bf16* __restrict__ xn, int H, int S, int T,
                                                        bf16* __restrict__ mixed, int ldm) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    bf16* a = reinterpret_cast<bf16*>(smem_raw);
    for (int i = threadIdx.x; i < T * R; i += blockDim.x) {
        int t = i / R, r = i - t * R;
        float v = round_bf(round_bf(d[(size_t)t * ldd + r]) / (float)S);
        a[i] = f2bf(silu_f(v));
    }
    __syncthreads();
    const int h = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (h >= H) return;
    float sum[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) sum[t] = 0.f;
    for (int s = 0; s < S; ++s) {
        float acc[NT];
        row_dot<NT>(up, s * H + h, a, R, T, acc);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t < T) {
                size_t idx = (size_t)t * S * H + (size_t)s * H + h;
                float m = round_bf(sigmoid_f(round_bf(acc[t])));
                sum[t] += round_bf(m * bf2f(xn[idx]));
            }
        }
    }
    if ((threadIdx.x & 31) == 0) {
#pragma unroll
        for (int t = 0; t < NT; ++t)
            if (t < T) mixed[(size_t)t * ldm + h] = f2bf(sum[t] / (float)S);
    }
}

// Same as hc_up_mix_kernel for FP8 up with R == 256 (16 chunks of 16 columns: row_dot leaves lanes 16..31 idle):
// the two half-warps compute streams s and s+1 at once. Bit-identical: each lane's chunk dot is unchanged, the
// 16-lane butterfly equals warp_sum when lanes 16..31 hold 0, and lane 0 adds the stream terms in order.
template <int NT>
__global__ void __launch_bounds__(256) hc_up_mix_hw_kernel(LinW up, const float* __restrict__ d, int ldd, int R,
                                                           const bf16* __restrict__ xn, int H, int S, int T,
                                                           bf16* __restrict__ mixed, int ldm) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    bf16* a = reinterpret_cast<bf16*>(smem_raw);
    for (int i = threadIdx.x; i < T * R; i += blockDim.x) {
        int t = i / R, r = i - t * R;
        float v = round_bf(round_bf(d[(size_t)t * ldd + r]) / (float)S);
        a[i] = f2bf(silu_f(v));
    }
    __syncthreads();
    const int h = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (h >= H) return;
    const int lane = threadIdx.x & 31, half = lane >> 4, c = lane & 15;
    const int nbc = (R + 127) >> 7;
    const int col0 = c << 4;
    float sum[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) sum[t] = 0.f;
    for (int s0 = 0; s0 < S; s0 += 2) {
        const int s = s0 + half;
        float acc[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = 0.f;
        if (s < S) {
            const int row = s * H + h;
            const uint4 wv = __ldg(reinterpret_cast<const uint4*>((const uint8_t*)up.w + (size_t)row * R) + c);
            const float sc = __ldg(up.s + (size_t)(row >> 7) * nbc + (col0 >> 7));
            float wf[16];
            const uint32_t wr[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 x0 = fp8x2_to_f2((uint16_t)(wr[i] & 0xffff));
                float2 x1 = fp8x2_to_f2((uint16_t)(wr[i] >> 16));
                wf[4 * i + 0] = x0.x; wf[4 * i + 1] = x0.y; wf[4 * i + 2] = x1.x; wf[4 * i + 3] = x1.y;
            }
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (t < T) {
                    const uint4* xp = reinterpret_cast<const uint4*>(a + (size_t)t * R + col0);
                    uint4 x0 = xp[0], x1 = xp[1];
                    const bf16* xa = reinterpret_cast<const bf16*>(&x0);
                    const bf16* xb = reinterpret_cast<const bf16*>(&x1);
                    float p = 0.f;
#pragma unroll
                    for (int i = 0; i < 8; ++i) p = fmaf(wf[i], bf2f(xa[i]), p);
#pragma unroll
                    for (int i = 0; i < 8; ++i) p = fmaf(wf[8 + i], bf2f(xb[i]), p);
                    acc[t] = fmaf(p, sc, acc[t]);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t < T) {
                float v = acc[t];
#pragma unroll
                for (int o = 8; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                float term = 0.f;
                if (s < S) {
                    const size_t idx = (size_t)t * S * H + (size_t)s * H + h;
                    const float m = round_bf(sigmoid_f(round_bf(v)));
                    term = round_bf(m * bf2f(xn[idx]));
                }
                const float t1 = __shfl_sync(0xffffffffu, term, 16);
                if (lane == 0) {
                    sum[t] += term;
                    if (s0 + 1 < S) sum[t] += t1;
                }
            }
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < NT; ++t)
            if (t < T) mixed[(size_t)t * ldm + h] = f2bf(sum[t] / (float)S);
    }
}

MC_EXPORT int moe_core_hc_up_mix(LinW up, const float* d, int ldd, int R, const bf16* xn, int H, int S, int T,
                                 bf16* mixed, int ldm, cudaStream_t s) {
    if (T <= 0) return 0;
    if (T > 8 || up.cols != R || up.rows != S * H) return -1;
    if ((up.fmt == FMT_FP8 && (R & 15)) || (up.fmt == FMT_BF16 && (R & 7))) return -2;
    size_t sm = (size_t)T * R * sizeof(bf16);
    if (sm > 48 * 1024) return -3;
    const int warps = 8;
    const int grid = cdiv(H, warps);
    static const int hw = getenv("MOE_HC_UP_OLD") ? 0 : 1;
    if (hw && up.fmt == FMT_FP8 && R == 256) {
        if (T <= 1) hc_up_mix_hw_kernel<1><<<grid, warps * 32, sm, s>>>(up, d, ldd, R, xn, H, S, T, mixed, ldm);
        else if (T <= 2) hc_up_mix_hw_kernel<2><<<grid, warps * 32, sm, s>>>(up, d, ldd, R, xn, H, S, T, mixed, ldm);
        else if (T <= 4) hc_up_mix_hw_kernel<4><<<grid, warps * 32, sm, s>>>(up, d, ldd, R, xn, H, S, T, mixed, ldm);
        else hc_up_mix_hw_kernel<8><<<grid, warps * 32, sm, s>>>(up, d, ldd, R, xn, H, S, T, mixed, ldm);
        return 0;
    }
    if (T <= 1) hc_up_mix_kernel<1><<<grid, warps * 32, sm, s>>>(up, d, ldd, R, xn, H, S, T, mixed, ldm);
    else if (T <= 2) hc_up_mix_kernel<2><<<grid, warps * 32, sm, s>>>(up, d, ldd, R, xn, H, S, T, mixed, ldm);
    else if (T <= 4) hc_up_mix_kernel<4><<<grid, warps * 32, sm, s>>>(up, d, ldd, R, xn, H, S, T, mixed, ldm);
    else hc_up_mix_kernel<8><<<grid, warps * 32, sm, s>>>(up, d, ldd, R, xn, H, S, T, mixed, ldm);
    return 0;
}

// ---------------------------------------------------------------- hc_inject_norm
// y[t,h] = y_b ? y_b : (shared ? bf(y_f + bf(bf(sigmoid(bf(sg))) * bf(shared))) : bf(y_f))
// X[t,s,h] += bf(y * bf(2*bf(sigmoid(bf(bf(raw[t,s]) / S)))))
// if nw: xn[t,s,h] = bf(X * rsqrt(mean_h X^2 + eps) * (1 + nw[s*H+h]))
// grid (T, S), block 256.
__global__ void __launch_bounds__(256) hc_inject_norm_kernel(float* __restrict__ X, const float* __restrict__ y_f,
                                                             const bf16* __restrict__ y_b, int ldy,
                                                             const float* __restrict__ shared, int ldsh,
                                                             const float* __restrict__ sg, int ldsg,
                                                             const float* __restrict__ raw, int ldr, int H, int S,
                                                             const bf16* __restrict__ nw, float eps,
                                                             bf16* __restrict__ xn) {
    __shared__ float sh[32];
    const int t = blockIdx.x, s = blockIdx.y;
    float r = round_bf(round_bf(raw[(size_t)t * ldr + s]) / (float)S);
    const float inj = round_bf(2.0f * round_bf(sigmoid_f(r)));
    float g = 0.f;
    if (!y_b && shared) g = round_bf(sigmoid_f(round_bf(sg[(size_t)t * ldsg])));
    float* xr = X + (size_t)t * S * H + (size_t)s * H;
    float ss = 0.f;
    for (int h = threadIdx.x; h < H; h += blockDim.x) {
        float y;
        if (y_b) y = bf2f(y_b[(size_t)t * ldy + h]);
        else if (shared) y = round_bf(y_f[(size_t)t * ldy + h] + round_bf(g * round_bf(shared[(size_t)t * ldsh + h])));
        else y = round_bf(y_f[(size_t)t * ldy + h]);
        float v = xr[h] + round_bf(y * inj);
        xr[h] = v;
        ss += v * v;
    }
    if (!nw) return;
    ss = block_sum(ss, sh);
    const float rs = rsqrtf(ss / (float)H + eps);
    bf16* o = xn + (size_t)t * S * H + (size_t)s * H;
    const bf16* wr = nw + (size_t)s * H;
    for (int h = threadIdx.x; h < H; h += blockDim.x) o[h] = f2bf(xr[h] * rs * (1.0f + bf2f(wr[h])));
}

MC_EXPORT void moe_core_hc_inject_norm(float* X, const float* y_f, const bf16* y_b, int ldy, const float* shared,
                                       int ldsh, const float* sg, int ldsg, const float* raw, int ldr, int H, int S,
                                       int T, const bf16* nw, float eps, bf16* xn, cudaStream_t s) {
    if (T <= 0) return;
    hc_inject_norm_kernel<<<dim3(T, S), 256, 0, s>>>(X, y_f, y_b, ldy, shared, ldsh, sg, ldsg, raw, ldr, H, S, nw, eps,
                                                      xn);
}

// Gated RMSNorm rows (warp per row of D, same arithmetic and reduction order as gemv_multi's GATED_NORM prologue),
// computed once into a bf16 buffer so the following GEMV runs without a per-block prologue.
__global__ void __launch_bounds__(256) gated_norm_warp_kernel(const float* __restrict__ a, const float* __restrict__ b,
                                                              int nrows, int D, const bf16* __restrict__ w, float eps,
                                                              int act_sigmoid, bf16* __restrict__ out) {
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (r >= nrows) return;
    const float* xa = a + (size_t)r * D;
    const float* zb = b + (size_t)r * D;
    float ss = 0.f;
    for (int d = lane; d < D; d += 32) {
        float v = round_bf(xa[d]);
        ss += v * v;
    }
    ss = warp_sum(ss);
    const float rs = rsqrtf(ss / (float)D + eps);
    for (int d = lane; d < D; d += 32) {
        float n = round_bf(round_bf(xa[d]) * rs);
        float v = round_bf(bf2f(w[d]) * n);
        float g = round_bf(zb[d]);
        out[(size_t)r * D + d] = f2bf(v * (act_sigmoid ? sigmoid_f(g) : silu_f(g)));
    }
}
MC_EXPORT void moe_core_gated_norm_warp(const float* x, const float* z, int nrows, int D, const bf16* w, float eps,
                                        int act_sigmoid, bf16* out, cudaStream_t s) {
    if (nrows <= 0) return;
    gated_norm_warp_kernel<<<cdiv(nrows, 8), 256, 0, s>>>(x, z, nrows, D, w, eps, act_sigmoid, out);
}
