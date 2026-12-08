// Linear layers: y[T, rows] (+)= x[T, cols] . W^T  with W BF16 or FP8 (128x128 block scales).
// T <= 8 : warp-per-row GEMV (weight-bandwidth bound decode path), x read through L1.
// T  > 8 : tiled tensor-core GEMM (wmma bf16, f32 accumulate), FP8 tiles dequantized to bf16 in smem.
#include "common.cuh"
#include <mma.h>
using namespace nvcuda;

// ---------------------------------------------------------------- GEMV
template <int NT, int FMT>
__global__ void __launch_bounds__(256) gemv_kernel(LinW W, const bf16* __restrict__ x, int ldx,
                                                   float* __restrict__ y, int ldy, int T, int accumulate) {
    const int warps = blockDim.x >> 5;
    const int row = blockIdx.x * warps + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= W.rows) return;
    const int cols = W.cols;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.f;

    if (FMT == FMT_FP8) {
        const uint8_t* wrow = (const uint8_t*)W.w + (size_t)row * cols;
        const int nbc = (cols + 127) >> 7;
        const float* srow = W.s + (size_t)(row >> 7) * nbc;
        const int nch = cols >> 4;  // 16-byte chunks
#pragma unroll 2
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
        const int nch = cols >> 3;  // 8 bf16 per chunk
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
    for (int t = 0; t < NT; ++t) {
        if (t < T) {
            float v = warp_sum(acc[t]);
            if (lane == 0) {
                float* yp = y + (size_t)t * ldy + row;
                *yp = accumulate ? (*yp + v) : v;
            }
        }
    }
}

template <int NT>
static void launch_gemv(const LinW& w, const bf16* x, int ldx, float* y, int ldy, int T, int acc, cudaStream_t s) {
    const int warps = 8;
    dim3 grid(cdiv(w.rows, warps));
    if (w.fmt == FMT_FP8)
        gemv_kernel<NT, FMT_FP8><<<grid, warps * 32, 0, s>>>(w, x, ldx, y, ldy, T, acc);
    else
        gemv_kernel<NT, FMT_BF16><<<grid, warps * 32, 0, s>>>(w, x, ldx, y, ldy, T, acc);
}

// ---------------------------------------------------------------- GEMM (wmma)
#define GM_BM 64
#define GM_BN 64
#define GM_BK 32
#define GM_LDS (GM_BK + 8)

template <int FMT>
__global__ void __launch_bounds__(128) gemm_kernel(LinW W, const bf16* __restrict__ x, int ldx,
                                                   float* __restrict__ y, int ldy, int T, int accumulate) {
    __shared__ __align__(32) bf16 As[GM_BM * GM_LDS];
    __shared__ __align__(32) bf16 Bs[GM_BN * GM_LDS];
    __shared__ __align__(32) float Cs[GM_BM * (GM_BN + 4)];
    const int m0 = blockIdx.y * GM_BM;  // token tile
    const int n0 = blockIdx.x * GM_BN;  // weight-row tile
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int wm = (warp >> 1) * 32, wn = (warp & 1) * 32;
    const int K = W.cols;
    const int nbc = (K + 127) >> 7;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) wmma::fill_fragment(c[i][j], 0.f);

    for (int k0 = 0; k0 < K; k0 += GM_BK) {
        // A tile: 64 x 32 bf16 = 256 chunks of 8 -> 2 per thread
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            int idx = tid + it * 128;
            int r = idx >> 2, cc = (idx & 3) << 3;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (m0 + r < T) v = *reinterpret_cast<const uint4*>(x + (size_t)(m0 + r) * ldx + k0 + cc);
            *reinterpret_cast<uint4*>(&As[r * GM_LDS + cc]) = v;
        }
        // B tile: 64 rows x 32 cols
        if (FMT == FMT_FP8) {
            // 64*32 bytes = 128 chunks of 16 -> 1 per thread
            int r = tid >> 1, cc = (tid & 1) << 4;
            int gr = n0 + r;
            bf16* dst = &Bs[r * GM_LDS + cc];
            if (gr < W.rows) {
                uint4 wv = *reinterpret_cast<const uint4*>((const uint8_t*)W.w + (size_t)gr * K + k0 + cc);
                float sc = W.s[(size_t)(gr >> 7) * nbc + ((k0 + cc) >> 7)];
                const uint32_t wr[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 a = fp8x2_to_f2((uint16_t)(wr[i] & 0xffff));
                    float2 b = fp8x2_to_f2((uint16_t)(wr[i] >> 16));
                    dst[4 * i + 0] = f2bf(a.x * sc);
                    dst[4 * i + 1] = f2bf(a.y * sc);
                    dst[4 * i + 2] = f2bf(b.x * sc);
                    dst[4 * i + 3] = f2bf(b.y * sc);
                }
            } else {
#pragma unroll
                for (int i = 0; i < 16; ++i) dst[i] = f2bf(0.f);
            }
        } else {
#pragma unroll
            for (int it = 0; it < 2; ++it) {
                int idx = tid + it * 128;
                int r = idx >> 2, cc = (idx & 3) << 3;
                int gr = n0 + r;
                uint4 v = make_uint4(0, 0, 0, 0);
                if (gr < W.rows) v = *reinterpret_cast<const uint4*>((const bf16*)W.w + (size_t)gr * K + k0 + cc);
                *reinterpret_cast<uint4*>(&Bs[r * GM_LDS + cc]) = v;
            }
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < GM_BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> a[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::col_major> b[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) wmma::load_matrix_sync(a[i], &As[(wm + 16 * i) * GM_LDS + kk], GM_LDS);
#pragma unroll
            for (int j = 0; j < 2; ++j) wmma::load_matrix_sync(b[j], &Bs[(wn + 16 * j) * GM_LDS + kk], GM_LDS);
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 2; ++j) wmma::mma_sync(c[i][j], a[i], b[j], c[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
            wmma::store_matrix_sync(&Cs[(wm + 16 * i) * (GM_BN + 4) + wn + 16 * j], c[i][j], GM_BN + 4,
                                    wmma::mem_row_major);
    __syncthreads();
    for (int idx = tid; idx < GM_BM * GM_BN; idx += 128) {
        int r = idx / GM_BN, cc = idx % GM_BN;
        int gm = m0 + r, gn = n0 + cc;
        if (gm < T && gn < W.rows) {
            float v = Cs[r * (GM_BN + 4) + cc];
            float* yp = y + (size_t)gm * ldy + gn;
            *yp = accumulate ? (*yp + v) : v;
        }
    }
}

MC_EXPORT void moe_core_linear(LinW w, const bf16* x, int ldx, float* y, int ldy, int T, int accumulate,
                               cudaStream_t s) {
    if (T <= 0) return;
    if (T <= 1) launch_gemv<1>(w, x, ldx, y, ldy, T, accumulate, s);
    else if (T <= 2) launch_gemv<2>(w, x, ldx, y, ldy, T, accumulate, s);
    else if (T <= 4) launch_gemv<4>(w, x, ldx, y, ldy, T, accumulate, s);
    else if (T <= 8) launch_gemv<8>(w, x, ldx, y, ldy, T, accumulate, s);
    else {
        dim3 grid(cdiv(w.rows, GM_BN), cdiv(T, GM_BM));
        if (w.fmt == FMT_FP8) gemm_kernel<FMT_FP8><<<grid, 128, 0, s>>>(w, x, ldx, y, ldy, T, accumulate);
        else gemm_kernel<FMT_BF16><<<grid, 128, 0, s>>>(w, x, ldx, y, ldy, T, accumulate);
    }
}

// Force a particular path (tests / benchmarks): mode 0 = gemv (T<=8), 1 = gemm.
MC_EXPORT void moe_core_linear_mode(LinW w, const bf16* x, int ldx, float* y, int ldy, int T, int accumulate,
                                    int mode, cudaStream_t s) {
    if (mode == 0) moe_core_linear(w, x, ldx, y, ldy, T, accumulate, s);
    else {
        dim3 grid(cdiv(w.rows, GM_BN), cdiv(T, GM_BM));
        if (w.fmt == FMT_FP8) gemm_kernel<FMT_FP8><<<grid, 128, 0, s>>>(w, x, ldx, y, ldy, T, accumulate);
        else gemm_kernel<FMT_BF16><<<grid, 128, 0, s>>>(w, x, ldx, y, ldy, T, accumulate);
    }
}

// ---------------------------------------------------------------- BF16 -> FP8 block quantization
__global__ void quant_fp8_block_kernel(const bf16* __restrict__ in, int rows, int cols, uint8_t* __restrict__ out,
                                       float* __restrict__ scale) {
    __shared__ float sh[32];
    const int bc = blockIdx.x, br = blockIdx.y;
    const int r0 = br * 128, c0 = bc * 128;
    float amax = 0.f;
    for (int i = threadIdx.x; i < 128 * 128; i += blockDim.x) {
        int r = r0 + i / 128, c = c0 + i % 128;
        if (r < rows && c < cols) amax = fmaxf(amax, fabsf(bf2f(in[(size_t)r * cols + c])));
    }
    // block max
    amax = warp_max(amax);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = amax;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = threadIdx.x < (blockDim.x >> 5) ? sh[threadIdx.x] : 0.f;
        v = warp_max(v);
        if (threadIdx.x == 0) sh[0] = v;
    }
    __syncthreads();
    amax = sh[0];
    float sinv = fmaxf(amax, 1e-12f) / 448.0f;
    if (threadIdx.x == 0) scale[(size_t)br * ((cols + 127) / 128) + bc] = sinv;
    for (int i = threadIdx.x; i < 128 * 128; i += blockDim.x) {
        int r = r0 + i / 128, c = c0 + i % 128;
        if (r < rows && c < cols) {
            float v = __fdiv_rn(bf2f(in[(size_t)r * cols + c]), sinv);
            out[(size_t)r * cols + c] = (uint8_t)__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
        }
    }
}

MC_EXPORT void moe_core_quantize_fp8_block(const bf16* in, int rows, int cols, uint8_t* out, float* scale,
                                           cudaStream_t s) {
    dim3 grid(cdiv(cols, 128), cdiv(rows, 128));
    quant_fp8_block_kernel<<<grid, 256, 0, s>>>(in, rows, cols, out, scale);
}

// ---------------------------------------------------------------- gathered-row GEMV (pruned MTP draft head)
// y[i] = W[ids[i]] . x for an FP8 (128x128 block-scaled) W and one bf16 row x; reads only the listed rows.
__global__ void __launch_bounds__(256) gemv_rows_fp8_kernel(LinW W, const int* __restrict__ ids, int n,
                                                            const bf16* __restrict__ x, float* __restrict__ y) {
    const int warps = blockDim.x >> 5;
    const int i = blockIdx.x * warps + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (i >= n) return;
    const int row = ids[i];
    const int cols = W.cols;
    const uint8_t* wrow = (const uint8_t*)W.w + (size_t)row * cols;
    const int nbc = (cols + 127) >> 7;
    const float* srow = W.s + (size_t)(row >> 7) * nbc;
    const int nch = cols >> 4;
    float acc = 0.f;
#pragma unroll 2
    for (int c = lane; c < nch; c += 32) {
        uint4 wv = __ldg(reinterpret_cast<const uint4*>(wrow) + c);
        const int col0 = c << 4;
        const float sc = __ldg(srow + (col0 >> 7));
        const uint32_t wr[4] = {wv.x, wv.y, wv.z, wv.w};
        const uint4* xp = reinterpret_cast<const uint4*>(x + col0);
        uint4 x0 = xp[0], x1 = xp[1];
        const bf16* xa = reinterpret_cast<const bf16*>(&x0);
        const bf16* xb = reinterpret_cast<const bf16*>(&x1);
        float p = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 a = fp8x2_to_f2((uint16_t)(wr[k] & 0xffff));
            float2 b = fp8x2_to_f2((uint16_t)(wr[k] >> 16));
            const bf16* xs = k < 2 ? xa + 4 * k : xb + 4 * (k - 2);
            p = fmaf(a.x, bf2f(xs[0]), p);
            p = fmaf(a.y, bf2f(xs[1]), p);
            p = fmaf(b.x, bf2f(xs[2]), p);
            p = fmaf(b.y, bf2f(xs[3]), p);
        }
        acc = fmaf(p, sc, acc);
    }
    float v = warp_sum(acc);
    if (lane == 0) y[i] = v;
}
MC_EXPORT int moe_core_gemv_rows_fp8(LinW w, const int* ids, int n, const bf16* x, float* y, cudaStream_t s) {
    if (n <= 0) return 0;
    if (w.fmt != FMT_FP8 || (w.cols & 15)) return -1;
    gemv_rows_fp8_kernel<<<cdiv(n, 8), 256, 0, s>>>(w, ids, n, x, y);
    return 0;
}

// ---------------------------------------------------------------- int4 draft head (MTP drafts only)
// Q4 layout: row-major nibbles (byte j of a row = elements 2j (low) and 2j+1 (high), stored q+8), one fp16
// scale per 64-column group: w ~= (q) * s. Built from an FP8 weight (block-128 scales) on the device.
__global__ void quant_q4_from_fp8_kernel(LinW W, uint8_t* __restrict__ q, __half* __restrict__ sc) {
    const int ng = W.cols >> 6;
    const size_t g = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= (size_t)W.rows * ng) return;
    const int row = (int)(g / ng), gi = (int)(g % ng);
    const int col0 = gi << 6;
    const int nbc = (W.cols + 127) >> 7;
    const float bs = W.s[(size_t)(row >> 7) * nbc + (col0 >> 7)];
    const uint8_t* src = (const uint8_t*)W.w + (size_t)row * W.cols + col0;
    float v[64];
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 64; ++i) { v[i] = fp8_to_f32(src[i]) * bs; amax = fmaxf(amax, fabsf(v[i])); }
    const float s = amax > 0.f ? amax / 7.f : 1.f;
    const float inv = 1.f / s;
    uint8_t* dst = q + (size_t)row * (W.cols >> 1) + (col0 >> 1);
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        int a = max(-8, min(7, __float2int_rn(v[2 * i] * inv))) + 8;
        int b = max(-8, min(7, __float2int_rn(v[2 * i + 1] * inv))) + 8;
        dst[i] = (uint8_t)(a | (b << 4));
    }
    sc[g] = __float2half(s);
}
MC_EXPORT int moe_core_quant_q4_from_fp8(LinW w, uint8_t* q, __half* s, cudaStream_t st) {
    if (w.fmt != FMT_FP8 || (w.cols & 63)) return -1;
    const size_t n = (size_t)w.rows * (w.cols >> 6);
    quant_q4_from_fp8_kernel<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(w, q, s);
    return 0;
}

// y[r] = Wq4[r] . x for r < rows (one bf16 row x). Warp per row, 16 bytes (32 weights) per lane step.
// ids != nullptr: y[i] = Wq4[ids[i]] . x for i < rows (gathered rows)
__global__ void __launch_bounds__(256) gemv_q4_kernel(const uint8_t* __restrict__ q, const __half* __restrict__ sc,
                                                      int rows, int cols, const bf16* __restrict__ x,
                                                      float* __restrict__ y, const int* __restrict__ ids) {
    const int oi = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (oi >= rows) return;
    const int row = ids ? __ldg(ids + oi) : oi;
    const uint4* wrow = reinterpret_cast<const uint4*>(q + (size_t)row * (cols >> 1));
    const __half* srow = sc + (size_t)row * (cols >> 6);
    const int nch = cols >> 5;
    float acc = 0.f;
#pragma unroll 2
    for (int c = lane; c < nch; c += 32) {
        const uint4 wv = __ldg(wrow + c);
        const int col0 = c << 5;
        const float s = __half2float(__ldg(srow + (col0 >> 6)));
        const uint4* xp = reinterpret_cast<const uint4*>(x + col0);
        const uint32_t wr[4] = {wv.x, wv.y, wv.z, wv.w};
        float p = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint4 xv = __ldg(xp + k);
            const bf16* xs = reinterpret_cast<const bf16*>(&xv);
            const uint32_t w = wr[k];
#pragma unroll
            for (int i = 0; i < 8; ++i) p = fmaf((float)((int)((w >> (4 * i)) & 15) - 8), bf2f(xs[i]), p);
        }
        acc = fmaf(p, s, acc);
    }
    const float v = warp_sum(acc);
    if (lane == 0) y[oi] = v;
}
MC_EXPORT int moe_core_gemv_q4(const uint8_t* q, const __half* s, int rows, int cols, const bf16* x, float* y,
                               cudaStream_t st) {
    if (rows <= 0) return 0;
    if (cols & 63) return -1;
    gemv_q4_kernel<<<cdiv(rows, 8), 256, 0, st>>>(q, s, rows, cols, x, y, nullptr);
    return 0;
}
MC_EXPORT int moe_core_gemv_q4_rows(const uint8_t* q, const __half* s, const int* ids, int n, int cols, const bf16* x,
                                    float* y, cudaStream_t st) {
    if (n <= 0) return 0;
    if (cols & 63) return -1;
    gemv_q4_kernel<<<cdiv(n, 8), 256, 0, st>>>(q, s, n, cols, x, y, ids);
    return 0;
}
