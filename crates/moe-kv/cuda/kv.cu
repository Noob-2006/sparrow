// moe-kv CUDA kernels: FP8/BF16 projections, QSA post-processing (q/k norm, partial MRoPE+YaRN rope,
// FP8 KV quantisation), lightning-indexer compression / scoring / fused top-k with warm start, and
// sparse attention over the selected tokens. All exported symbols are prefixed moe_kv_.
//
// Fixed model geometry (asserted on the Rust side): head_dim 256, 16 q heads, 2 kv heads, indexer 4x128,
// rotary dims 64, compress ratio 4, budget 2048 tokens (= 512 groups), 64-token KV blocks.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <mma.h>
#include <stdint.h>

typedef __nv_bfloat16 bf16;

#define HD 256
#define NQ 16
#define NKV 2
#define GQA 8
#define IH 4
#define ID 128
#define ROT 64
#define GRP 4
#define BT 64
#define K_OFF 0
#define V_OFF (BT * NKV * HD)
#define KS_OFF (2 * BT * NKV * HD)
#define VS_OFF (KS_OFF + BT * NKV * 4)
#define HOT_BYTES (VS_OFF + BT * NKV * 4)
#define SELW 512
#define CAP 4096
#define Q4ROW 80  // q4 indexer key row: 64 B codes + 4 x f16 scales + 8 B pad
#define PROJ_Q 0
#define PROJ_K 8192
#define PROJ_V 8704
#define PROJ_I 9216
#define PROJ_W 9856

// ------------------------------------------------------------------------------------------------
// helpers
// ------------------------------------------------------------------------------------------------
__device__ __forceinline__ float rbf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float b2f(bf16 x) { return __bfloat162float(x); }

__device__ __forceinline__ void fp8x4_to_f32(uint32_t v, float* o) {
    __half2_raw lo = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(v & 0xFFFFu), __NV_E4M3);
    __half2_raw hi = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(v >> 16), __NV_E4M3);
    __half2 l = *reinterpret_cast<__half2*>(&lo);
    __half2 h = *reinterpret_cast<__half2*>(&hi);
    float2 a = __half22float2(l), b = __half22float2(h);
    o[0] = a.x; o[1] = a.y; o[2] = b.x; o[3] = b.y;
}
__device__ __forceinline__ float fp8_to_f32(uint8_t v) {
    __half_raw r = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)v, __NV_E4M3);
    return __half2float(*reinterpret_cast<__half*>(&r));
}
__device__ __forceinline__ uint8_t f32_to_fp8(float x) {
    return (uint8_t)__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float warp_min(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fminf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// cos/sin exactly as HF: freqs = float(pos) * inv_freq (fp32), cos/sin in (near) exact arithmetic,
// times attention_scaling (YaRN mscale), cast to bf16. cs/sn get the 64-entry cat(f, f) layout.
__device__ __forceinline__ void rope_table(int pos, const float* inv_freq, float mscale, float* cs, float* sn, int tid) {
    if (tid < ROT / 2) {
        float f = __fmul_rn((float)pos, inv_freq[tid]);
        double fd = (double)f;
        float c = rbf(__fmul_rn((float)cos(fd), mscale));
        float s = rbf(__fmul_rn((float)sin(fd), mscale));
        cs[tid] = c; cs[tid + ROT / 2] = c;
        sn[tid] = s; sn[tid + ROT / 2] = s;
    }
}

// MRoPE variant: frequency i uses position component c(i) (interleaved T/H/W, mrope_section [11,11,10]:
// i%3==1 && i<33 -> H, i%3==2 && i<30 -> W, else T). p3 == nullptr -> text position `pos`.
__device__ __forceinline__ void rope_table3(int pos, const int* p3, const float* inv_freq, float mscale, float* cs, float* sn,
                                            int tid) {
    if (tid < ROT / 2) {
        int pp = pos;
        if (p3) {
            int c = (tid % 3 == 1 && tid < 33) ? 1 : (tid % 3 == 2 && tid < 30) ? 2 : 0;
            pp = p3[c];
        }
        float f = __fmul_rn((float)pp, inv_freq[tid]);
        double fd = (double)f;
        float c = rbf(__fmul_rn((float)cos(fd), mscale));
        float s = rbf(__fmul_rn((float)sin(fd), mscale));
        cs[tid] = c; cs[tid + ROT / 2] = c;
        sn[tid] = s; sn[tid + ROT / 2] = s;
    }
}

// Warp-level: RMSNorm (HF Qwen4MoeTextRMSNorm: x*rsqrt(mean(x^2)+eps)*(1+w), cast to bf16) over buf[0..D).
__device__ void warp_rmsnorm(float* buf, int D, const bf16* w, float eps, int lane) {
    float ss = 0.f;
    for (int j = lane; j < D; j += 32) ss += buf[j] * buf[j];
    ss = warp_sum(ss);
    float r = 1.0f / sqrtf(ss / (float)D + eps);
    for (int j = lane; j < D; j += 32) {
        float t = __fmul_rn(buf[j], r);
        buf[j] = rbf(__fmul_rn(t, 1.0f + b2f(w[j])));
    }
    __syncwarp();
}
// Warp-level rope on buf[0..64): x*cos + rotate_half(x)*sin with bf16 rounding per torch op.
__device__ void warp_rope(float* buf, const float* cs, const float* sn, int lane) {
    float o[2];
    for (int k = 0; k < 2; k++) {
        int j = lane + 32 * k;
        float x = buf[j];
        float partner = (j < 32) ? -buf[j + 32] : buf[j - 32];
        o[k] = rbf(rbf(x * cs[j]) + rbf(partner * sn[j]));
    }
    __syncwarp();
    buf[lane] = o[0];
    buf[lane + 32] = o[1];
    __syncwarp();
}
// Warp-level FP8 quantisation of buf[0..256) with one scale; writes 256 bytes + scale.
__device__ void warp_quant256(const float* buf, uint8_t* dst, float* scale_dst, int lane) {
    float m = 0.f;
    for (int j = lane; j < 256; j += 32) m = fmaxf(m, fabsf(buf[j]));
    m = warp_max(m);
    float sc = m > 0.f ? m / 448.0f : 1.0f;
    uint32_t w0 = 0, w1 = 0;
    for (int k = 0; k < 4; k++) w0 |= (uint32_t)f32_to_fp8(buf[lane * 8 + k] / sc) << (8 * k);
    for (int k = 0; k < 4; k++) w1 |= (uint32_t)f32_to_fp8(buf[lane * 8 + 4 + k] / sc) << (8 * k);
    *reinterpret_cast<uint2*>(dst + lane * 8) = make_uint2(w0, w1);
    if (lane == 0) *scale_dst = sc;
}

// ------------------------------------------------------------------------------------------------
// Projections. W [rows, cols] FP8 (block 128x128 scales, scale_inv[(r/128)*(cols/128) + c/128]) or BF16.
// X bf16 [T, cols], Y bf16 [T, ldy] (Y[t*ldy + r]).
// ------------------------------------------------------------------------------------------------
#define GEMV_MAXT 8
template <bool FP8>
__global__ void __launch_bounds__(256) gemv_kernel(const uint8_t* __restrict__ W, const float* __restrict__ S, int rows,
                                                  int cols, const bf16* __restrict__ X, int T, bf16* __restrict__ Y,
                                                  int ldy) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp >= rows) return;
    int r = warp;
    float acc[GEMV_MAXT];
#pragma unroll
    for (int t = 0; t < GEMV_MAXT; t++) acc[t] = 0.f;
    int ncb = cols / 128;
    if (FP8) {
        const uint8_t* wr = W + (size_t)r * cols;
        const float* sr = S + (size_t)(r / 128) * ncb;
        for (int c0 = 0; c0 < cols; c0 += 512) {
            int c = c0 + lane * 16;
            uint4 wv = __ldg(reinterpret_cast<const uint4*>(wr + c));
            float w[16];
            fp8x4_to_f32(wv.x, w); fp8x4_to_f32(wv.y, w + 4); fp8x4_to_f32(wv.z, w + 8); fp8x4_to_f32(wv.w, w + 12);
            float s = __ldg(sr + c / 128);
#pragma unroll
            for (int t = 0; t < GEMV_MAXT; t++) {
                if (t < T) {
                    const uint4* xp = reinterpret_cast<const uint4*>(X + (size_t)t * cols + c);
                    uint4 xa = __ldg(xp), xb = __ldg(xp + 1);
                    const bf16* xa_ = reinterpret_cast<const bf16*>(&xa);
                    const bf16* xb_ = reinterpret_cast<const bf16*>(&xb);
                    float d = 0.f;
#pragma unroll
                    for (int k = 0; k < 8; k++) d = fmaf(w[k], b2f(xa_[k]), d);
#pragma unroll
                    for (int k = 0; k < 8; k++) d = fmaf(w[8 + k], b2f(xb_[k]), d);
                    acc[t] = fmaf(d, s, acc[t]);
                }
            }
        }
    } else {
        const bf16* wr = reinterpret_cast<const bf16*>(W) + (size_t)r * cols;
        for (int c0 = 0; c0 < cols; c0 += 256) {
            int c = c0 + lane * 8;
            uint4 wv = __ldg(reinterpret_cast<const uint4*>(wr + c));
            const bf16* w_ = reinterpret_cast<const bf16*>(&wv);
#pragma unroll
            for (int t = 0; t < GEMV_MAXT; t++) {
                if (t < T) {
                    uint4 xa = __ldg(reinterpret_cast<const uint4*>(X + (size_t)t * cols + c));
                    const bf16* xa_ = reinterpret_cast<const bf16*>(&xa);
#pragma unroll
                    for (int k = 0; k < 8; k++) acc[t] = fmaf(b2f(w_[k]), b2f(xa_[k]), acc[t]);
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < GEMV_MAXT; t++) {
        if (t < T) {
            float v = warp_sum(acc[t]);
            if (lane == 0) Y[(size_t)t * ldy + r] = __float2bfloat16_rn(v);
        }
    }
}

// Tensor-core GEMM (bf16 WMMA, fp32 accumulate): tile 64 rows x 64 tokens x 32, 4 warps (2x2 of 32x32).
// FP8 weights are converted exactly to bf16 and the 128x128 block scale is applied per 128-column
// k-block to the fp32 accumulator (exact block dequantisation).
using namespace nvcuda;
#define GBM 64
#define GBN 64
#define GBK 32
#define GPAD 8
template <bool FP8>
__global__ void __launch_bounds__(128) gemm_kernel(const uint8_t* __restrict__ W, const float* __restrict__ S, int rows,
                                                  int cols, const bf16* __restrict__ X, int T, bf16* __restrict__ Y,
                                                  int ldy) {
    __shared__ __align__(32) bf16 As[GBM][GBK + GPAD];
    __shared__ __align__(32) bf16 Bs[GBN][GBK + GPAD];
    __shared__ __align__(32) float Cs[GBN][GBM + 4];
    int row0 = blockIdx.x * GBM;
    int tok0 = blockIdx.y * GBN;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int wm = warp & 1, wn = warp >> 1;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2], tmp[2][2];
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++) wmma::fill_fragment(acc[i][j], 0.f);
    int ncb = cols / 128;
    for (int kb = 0; kb < cols; kb += 128) {
        for (int i = 0; i < 2; i++)
            for (int j = 0; j < 2; j++) wmma::fill_fragment(tmp[i][j], 0.f);
        for (int k0 = kb; k0 < kb + 128; k0 += GBK) {
            // A tile: 64 x 32
            {
                int r = tid >> 1, cpart = (tid & 1) * 16;
                if (FP8) {
                    uint4 wv = __ldg(reinterpret_cast<const uint4*>(W + (size_t)(row0 + r) * cols + k0 + cpart));
                    float w[16];
                    fp8x4_to_f32(wv.x, w); fp8x4_to_f32(wv.y, w + 4); fp8x4_to_f32(wv.z, w + 8); fp8x4_to_f32(wv.w, w + 12);
#pragma unroll
                    for (int k = 0; k < 16; k++) As[r][cpart + k] = __float2bfloat16_rn(w[k]);
                } else {
                    const bf16* wb = reinterpret_cast<const bf16*>(W) + (size_t)(row0 + r) * cols + k0 + cpart;
                    uint4 a = __ldg(reinterpret_cast<const uint4*>(wb));
                    uint4 b = __ldg(reinterpret_cast<const uint4*>(wb + 8));
                    *reinterpret_cast<uint4*>(&As[r][cpart]) = a;
                    *reinterpret_cast<uint4*>(&As[r][cpart + 8]) = b;
                }
            }
            // B tile: 64 tokens x 32
            {
                int n = tid >> 1, cpart = (tid & 1) * 16;
                uint4 a = make_uint4(0, 0, 0, 0), b = make_uint4(0, 0, 0, 0);
                if (tok0 + n < T) {
                    const bf16* xb = X + (size_t)(tok0 + n) * cols + k0 + cpart;
                    a = __ldg(reinterpret_cast<const uint4*>(xb));
                    b = __ldg(reinterpret_cast<const uint4*>(xb + 8));
                }
                *reinterpret_cast<uint4*>(&Bs[n][cpart]) = a;
                *reinterpret_cast<uint4*>(&Bs[n][cpart + 8]) = b;
            }
            __syncthreads();
            for (int kk = 0; kk < GBK; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> fa[2];
                wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::col_major> fb[2];
                for (int i = 0; i < 2; i++) wmma::load_matrix_sync(fa[i], &As[wm * 32 + i * 16][kk], GBK + GPAD);
                for (int j = 0; j < 2; j++) wmma::load_matrix_sync(fb[j], &Bs[wn * 32 + j * 16][kk], GBK + GPAD);
                for (int i = 0; i < 2; i++)
                    for (int j = 0; j < 2; j++) wmma::mma_sync(tmp[i][j], fa[i], fb[j], tmp[i][j]);
            }
            __syncthreads();
        }
        float s = FP8 ? __ldg(S + (size_t)(row0 / 128) * ncb + kb / 128) : 1.0f;
        for (int i = 0; i < 2; i++)
            for (int j = 0; j < 2; j++)
                for (int e = 0; e < acc[i][j].num_elements; e++) acc[i][j].x[e] = fmaf(tmp[i][j].x[e], s, acc[i][j].x[e]);
    }
    // C[r][n] stored col-major => Cs[n][r]
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++)
            wmma::store_matrix_sync(&Cs[wn * 32 + j * 16][wm * 32 + i * 16], acc[i][j], GBM + 4, wmma::mem_col_major);
    __syncthreads();
    for (int e = tid; e < GBM * GBN; e += 128) {
        int n = e / GBM, r = e % GBM;
        if (tok0 + n < T) Y[(size_t)(tok0 + n) * ldy + row0 + r] = __float2bfloat16_rn(Cs[n][r]);
    }
}

// ------------------------------------------------------------------------------------------------
// Post-projection: per token. proj row = [q|gate interleaved per head (16x512)] [k 512] [v 512] [idx q 512 | idx k 128]
// ------------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(256) post_kernel(const bf16* __restrict__ proj, int ldp, int pos0,
                                                  const float* __restrict__ inv_freq, float mscale,
                                                  const bf16* qnw, const bf16* knw, const bf16* iqnw, float eps,
                                                  bf16* __restrict__ q_out, bf16* __restrict__ gate_out,
                                                  float* __restrict__ qidx_out, const unsigned long long* __restrict__ table,
                                                  bf16* __restrict__ ring, int ring_mask, const int* __restrict__ rpos) {
    int t = blockIdx.x;
    int p = pos0 + t;
    __shared__ float cs[ROT], sn[ROT];
    __shared__ float buf[8][HD];
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    rope_table3(p, rpos ? rpos + 3 * t : nullptr, inv_freq, mscale, cs, sn, tid);
    __syncthreads();
    const bf16* row = proj + (size_t)t * ldp;
    float* b = buf[warp];
    uint8_t* blk = reinterpret_cast<uint8_t*>(table[p >> 6]);
    int off = p & 63;
    for (int task = warp; task < 25; task += 8) {
        if (task < 16) {
            int h = task;
            const bf16* src = row + PROJ_Q + h * 512;
            for (int j = lane; j < HD; j += 32) b[j] = b2f(src[j]);
            __syncwarp();
            warp_rmsnorm(b, HD, qnw, eps, lane);
            warp_rope(b, cs, sn, lane);
            bf16* dq = q_out + ((size_t)t * NQ + h) * HD;
            bf16* dg = gate_out + ((size_t)t * NQ + h) * HD;
            for (int j = lane; j < HD; j += 32) {
                dq[j] = __float2bfloat16_rn(b[j]);
                dg[j] = src[HD + j];
            }
        } else if (task < 18) {
            int h = task - 16;
            const bf16* src = row + PROJ_K + h * HD;
            for (int j = lane; j < HD; j += 32) b[j] = b2f(src[j]);
            __syncwarp();
            warp_rmsnorm(b, HD, knw, eps, lane);
            warp_rope(b, cs, sn, lane);
            warp_quant256(b, blk + K_OFF + (off * NKV + h) * HD, reinterpret_cast<float*>(blk + KS_OFF) + off * NKV + h, lane);
        } else if (task < 20) {
            int h = task - 18;
            const bf16* src = row + PROJ_V + h * HD;
            for (int j = lane; j < HD; j += 32) b[j] = b2f(src[j]);
            __syncwarp();
            warp_quant256(b, blk + V_OFF + (off * NKV + h) * HD, reinterpret_cast<float*>(blk + VS_OFF) + off * NKV + h, lane);
        } else if (task < 24) {
            int h = task - 20;
            const bf16* src = row + PROJ_I + h * ID;
            for (int j = lane; j < ID; j += 32) b[j] = b2f(src[j]);
            __syncwarp();
            warp_rmsnorm(b, ID, iqnw, eps, lane);
            warp_rope(b, cs, sn, lane);
            float* dq = qidx_out + ((size_t)t * IH + h) * ID;
            for (int j = lane; j < ID; j += 32) dq[j] = b[j];
        } else {
            const bf16* src = row + PROJ_I + IH * ID;
            bf16* dr = ring + (size_t)(p & ring_mask) * ID;
            for (int j = lane; j < ID; j += 32) dr[j] = src[j];
        }
        __syncwarp();
    }
}

// Compress groups g0..g0+n-1: mean of 4 raw indexer keys -> bf16 -> k_layernorm -> rope at group start.
__global__ void __launch_bounds__(128) compress_kernel(const bf16* __restrict__ ring, int ring_mask, int g0,
                                                      const float* __restrict__ inv_freq, float mscale,
                                                      const bf16* iknw, float eps, uint8_t* keys8, float* kscale,
                                                      bf16* keys16, int fp8, const int* __restrict__ gpos) {
    int g = g0 + blockIdx.x;
    int d = threadIdx.x;
    __shared__ float cs[ROT], sn[ROT];
    __shared__ float v[ID];
    __shared__ float red[4];
    rope_table3(g * GRP, gpos ? gpos + 3 * blockIdx.x : nullptr, inv_freq, mscale, cs, sn, d);
    float s = 0.f;
    for (int i = 0; i < GRP; i++) s += b2f(ring[(size_t)((g * GRP + i) & ring_mask) * ID + d]);
    float m = rbf(s * 0.25f);
    float ss = warp_sum(m * m);
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    ss = red[0] + red[1] + red[2] + red[3];
    float r = 1.0f / sqrtf(ss / (float)ID + eps);
    float y = rbf(__fmul_rn(__fmul_rn(m, r), 1.0f + b2f(iknw[d])));
    v[d] = y;
    __syncthreads();
    if (d < ROT) {
        float partner = (d < 32) ? -v[d + 32] : v[d - 32];
        y = rbf(rbf(y * cs[d]) + rbf(partner * sn[d]));
    }
    __syncthreads();
    if (fp8 == 2) {  // q4: warp == one 32-dim block
        float a = warp_max(fabsf(y));
        float sc = __half2float(__float2half_rn(a > 0.f ? a / 7.0f : 1.0f));
        int c = (int)fminf(fmaxf(roundf(y / sc), -7.f), 7.f);
        uint32_t nib = ((uint32_t)c & 15u) << (4 * (d & 7));
        nib |= __shfl_xor_sync(0xffffffffu, nib, 1);
        nib |= __shfl_xor_sync(0xffffffffu, nib, 2);
        nib |= __shfl_xor_sync(0xffffffffu, nib, 4);
        uint8_t* row = keys8 + (size_t)g * Q4ROW;
        if ((d & 7) == 0) reinterpret_cast<uint32_t*>(row)[d >> 3] = nib;
        if ((d & 31) == 0) reinterpret_cast<unsigned short*>(row + 64)[d >> 5] = __half_as_ushort(__float2half_rn(sc));
        if (d < 2) reinterpret_cast<uint32_t*>(row + 72)[d] = 0u;
    } else if (fp8) {
        float a = warp_max(fabsf(y));
        if ((d & 31) == 0) red[d >> 5] = a;
        __syncthreads();
        a = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
        float sc = a > 0.f ? a / 448.0f : 1.0f;
        keys8[(size_t)g * ID + d] = f32_to_fp8(y / sc);
        if (d == 0) kscale[g] = sc;
    } else {
        keys16[(size_t)g * ID + d] = __float2bfloat16_rn(y);
    }
}

// ------------------------------------------------------------------------------------------------
// Indexer scoring + fused top-k
// score(g) = sum_h relu(q_h . k_g) / sqrt(128); visible groups for row r: g < (rowpos0 + r + 1) / 4
// mode per row: 0 = select all visible (<=512), 1 = warm-start candidate path, 2 = full fallback, 3 = tie fallback
// ------------------------------------------------------------------------------------------------
struct RowState {
    unsigned int prefix, mask, thr_key, v;
    int need, above, resolved, pad;
};

__host__ __device__ __forceinline__ int vis_of(int rowpos0, int r) { return (rowpos0 + r + 1) >> 2; }

// deterministic score (explicit _rn intrinsics so every kernel computes bit-identical values)
__device__ __forceinline__ float score_fp8_words(const float* q, const uint32_t* kw, float ksc) {
    float s = 0.f;
    for (int h = 0; h < IH; h++) {
        float a = 0.f;
        const float* qh = q + h * ID;
        for (int w = 0; w < 32; w++) {
            float k4[4];
            fp8x4_to_f32(kw[w], k4);
            a = __fmaf_rn(qh[4 * w + 0], k4[0], a);
            a = __fmaf_rn(qh[4 * w + 1], k4[1], a);
            a = __fmaf_rn(qh[4 * w + 2], k4[2], a);
            a = __fmaf_rn(qh[4 * w + 3], k4[3], a);
        }
        s = __fadd_rn(s, fmaxf(__fmul_rn(a, ksc), 0.f));
    }
    return __fdiv_rn(s, 11.313708498984761f);
}
__device__ __forceinline__ float score_bf16_words(const float* q, const uint32_t* kw) {
    float s = 0.f;
    for (int h = 0; h < IH; h++) {
        float a = 0.f;
        const float* qh = q + h * ID;
        for (int w = 0; w < 64; w++) {
            uint32_t x = kw[w];
            float k0 = __uint_as_float(x << 16), k1 = __uint_as_float(x & 0xFFFF0000u);
            a = __fmaf_rn(qh[2 * w + 0], k0, a);
            a = __fmaf_rn(qh[2 * w + 1], k1, a);
        }
        s = __fadd_rn(s, fmaxf(a, 0.f));
    }
    return __fdiv_rn(s, 11.313708498984761f);
}

struct IdxKeys {
    const uint8_t* k8;  // FP8 rows [G][128], or q4 rows [G][Q4ROW] (64 B codes, 4 x f16 scales, 8 B pad)
    const float* ks;
    const bf16* k16;
    int fp8;
    int q4;
};
// q4 key: 128 signed 4-bit codes (two per byte, low nibble = even dim) x one f16 scale per 32 dims.
__device__ __forceinline__ float score_q4_words(const float* q, const uint32_t* kw) {
    float sc[4];
    for (int b = 0; b < 4; b++) {
        uint32_t hw = kw[16 + (b >> 1)] >> (16 * (b & 1));
        sc[b] = __half2float(__ushort_as_half((unsigned short)(hw & 0xFFFFu)));
    }
    float s = 0.f;
    for (int h = 0; h < IH; h++) {
        float a = 0.f;
        const float* qh = q + h * ID;
        for (int w = 0; w < 16; w++) {
            uint32_t x = kw[w];
            float scb = sc[w >> 2];
            for (int n = 0; n < 8; n++) {
                int c = (int)((x >> (4 * n)) & 15u);
                c = c >= 8 ? c - 16 : c;
                a = __fmaf_rn(qh[8 * w + n], __fmul_rn((float)c, scb), a);
            }
        }
        s = __fadd_rn(s, fmaxf(a, 0.f));
    }
    return __fdiv_rn(s, 11.313708498984761f);
}

__device__ __forceinline__ float score_global(const float* q, const IdxKeys& K, int g) {
    if (K.q4) {
        uint32_t kw[20];
        const uint4* src = reinterpret_cast<const uint4*>(K.k8 + (size_t)g * Q4ROW);
        for (int i = 0; i < 5; i++) {
            uint4 v = src[i];
            kw[4 * i] = v.x; kw[4 * i + 1] = v.y; kw[4 * i + 2] = v.z; kw[4 * i + 3] = v.w;
        }
        return score_q4_words(q, kw);
    }
    if (K.fp8) {
        uint32_t kw[32];
        const uint4* src = reinterpret_cast<const uint4*>(K.k8 + (size_t)g * ID);
        for (int i = 0; i < 8; i++) {
            uint4 v = src[i];
            kw[4 * i] = v.x; kw[4 * i + 1] = v.y; kw[4 * i + 2] = v.z; kw[4 * i + 3] = v.w;
        }
        return score_fp8_words(q, kw, K.ks[g]);
    } else {
        uint32_t kw[64];
        const uint4* src = reinterpret_cast<const uint4*>(K.k16 + (size_t)g * ID);
        for (int i = 0; i < 16; i++) {
            uint4 v = src[i];
            kw[4 * i] = v.x; kw[4 * i + 1] = v.y; kw[4 * i + 2] = v.z; kw[4 * i + 3] = v.w;
        }
        return score_bf16_words(q, kw);
    }
}

__device__ void bitonic_sort_u32(unsigned int* a, int n /*pow2*/) {
    for (int k = 2; k <= n; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = threadIdx.x; i < n; i += blockDim.x) {
                int ixj = i ^ j;
                if (ixj > i) {
                    bool up = ((i & k) == 0);
                    unsigned int x = a[i], y = a[ixj];
                    if ((x > y) == up) { a[i] = y; a[ixj] = x; }
                }
            }
            __syncthreads();
        }
    }
}

#define PS 2048          // samples per row
#define PTARGET 1536     // aimed-for candidates per row
__device__ __forceinline__ uint32_t hash32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16;
    return x;
}
// j-th largest (1-based) of keys[0..n) via 4 x 8-bit radix passes; all threads of the block must call it.
__device__ unsigned int kth_largest_u32(const unsigned int* keys, int n, int j, unsigned int* hist /*256*/) {
    __shared__ unsigned int s_pre, s_msk, s_need;
    if (threadIdx.x == 0) { s_pre = 0; s_msk = 0; s_need = (unsigned)j; }
    __syncthreads();
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0;
        __syncthreads();
        unsigned int pre = s_pre, msk = s_msk;
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            unsigned int k = keys[i];
            if ((k & msk) == pre) atomicAdd(&hist[(k >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            unsigned int cum = 0, need = s_need;
            int b = 255;
            for (; b > 0; b--) {
                if (cum + hist[b] >= need) break;
                cum += hist[b];
            }
            s_need = need - cum;
            s_pre = pre | ((unsigned int)b << shift);
            s_msk = msk | (255u << shift);
        }
        __syncthreads();
    }
    return s_pre;
}
// one block (512 threads) per row
__global__ void __launch_bounds__(512) idx_thresh_kernel(const float* __restrict__ qidx, int rowpos0, IdxKeys K,
                                                        const int* __restrict__ sref, const int* __restrict__ sref_cnt,
                                                        int* mode, float* thr, int* cand_cnt, RowState* st,
                                                        unsigned int* ghist) {
    int r = blockIdx.x;
    int tid = threadIdx.x;
    __shared__ float q[IH * ID];
    __shared__ float red[16];
    __shared__ unsigned int skey[PS];
    int vis = vis_of(rowpos0, r);
    int sc = *sref_cnt;
    // The fallback histogram accumulates with atomics and must start at zero. Clear it on every call
    // instead of relying on the previous call (or the allocation) having left it zeroed.
    for (int i = tid; i < 4096; i += blockDim.x) ghist[(size_t)r * 4096 + i] = 0u;
    if (tid == 0) {
        cand_cnt[r] = 0;
        RowState s; s.prefix = 0; s.mask = 0; s.thr_key = 0; s.v = 0; s.need = SELW; s.above = 0; s.resolved = 0; s.pad = 0;
        st[r] = s;
    }
    if (vis <= SELW) {
        if (tid == 0) mode[r] = 0;
        return;
    }
    if (vis <= CAP) {  // every visible group is a candidate: exact without any threshold
        if (tid == 0) { mode[r] = 1; thr[r] = -1.0f; }
        return;
    }
    for (int i = tid; i < IH * ID; i += blockDim.x) q[i] = qidx[(size_t)r * IH * ID + i];
    __syncthreads();
    // (a) warm start: min score of the previous step's 512 groups (a lower bound of the 512th score)
    float wthr = -1.0f;
    if (sc >= SELW) {
        int g = sref[tid];
        float s = (g >= 0 && g < vis) ? score_global(q, K, g) : -1.0f;  // -1 => invalid
        float m = warp_min(s);
        if ((tid & 31) == 0) red[tid >> 5] = m;
        __syncthreads();
        float mm = red[0];
        for (int i = 1; i < 16; i++) mm = fminf(mm, red[i]);
        wthr = mm;
    }
    // (b) sampled estimate aiming at ~PTARGET candidates. Using max(a, b): with (a) valid and larger the count is
    // >= 512 by construction; otherwise the count check after scoring decides (outside [512, CAP] -> fallback).
    for (int i = tid; i < PS; i += blockDim.x) {
        long long lo = (long long)i * vis / PS, hi = (long long)(i + 1) * vis / PS;
        int g = (int)(lo + hash32((uint32_t)(i * 2654435761u) ^ (uint32_t)rowpos0) % (uint32_t)max(1LL, hi - lo));
        skey[i] = __float_as_uint(score_global(q, K, g));
    }
    __syncthreads();
    __shared__ unsigned int hist[256];
    int j = (int)(((long long)PTARGET * PS + vis / 2) / vis);
    j = max(1, min(PS, j));
    unsigned int kj = kth_largest_u32(skey, PS, j, hist);
    if (tid == 0) {
        mode[r] = 1;
        thr[r] = fmaxf(wthr, __uint_as_float(kj));
    }
}

// grid (ceil(Gmax/128)), block 128, dynamic smem = Tq*IH*ID*4 + 128*65*4
__global__ void __launch_bounds__(128) idx_score_kernel(const float* __restrict__ qidx, int rowpos0, int Tq, int Gmax,
                                                       IdxKeys K, const int* __restrict__ mode, const float* __restrict__ thr,
                                                       int* cand_cnt, int* cand_idx, float* cand_sc) {
    extern __shared__ __align__(16) unsigned char smem[];
    float* q = reinterpret_cast<float*>(smem);
    uint32_t* kt = reinterpret_cast<uint32_t*>(smem + Tq * IH * ID * 4);
    int tid = threadIdx.x;
    int gbase = blockIdx.x * 128;
    // any active row?
    bool any = false;
    for (int r = 0; r < Tq; r++) any |= (mode[r] == 1 && gbase < vis_of(rowpos0, r));
    if (!any) return;
    for (int i = tid; i < Tq * IH * ID; i += 128) q[i] = qidx[i];
    int stride = K.q4 ? 21 : K.fp8 ? 33 : 65;
    int words = K.q4 ? Q4ROW / 4 : K.fp8 ? 32 : 64;
    const uint32_t* src = (K.fp8 || K.q4) ? reinterpret_cast<const uint32_t*>(K.k8) : reinterpret_cast<const uint32_t*>(K.k16);
    {
        int q4 = words / 4;  // uint4 per key
        for (int i = tid; i < 128 * q4; i += 128) {
            int rr = i / q4, w = i % q4;
            int g = gbase + rr;
            uint4 v = (g < Gmax) ? reinterpret_cast<const uint4*>(src + (size_t)g * words)[w] : make_uint4(0u, 0u, 0u, 0u);
            uint32_t* d = kt + rr * stride + 4 * w;
            d[0] = v.x; d[1] = v.y; d[2] = v.z; d[3] = v.w;
        }
    }
    __syncthreads();
    int g = gbase + tid;
    if (g >= Gmax) return;
    float ksc = (K.fp8 && !K.q4) ? K.ks[g] : 1.0f;
    uint32_t kw[64];
    for (int w = 0; w < words; w++) kw[w] = kt[tid * stride + w];
    for (int r = 0; r < Tq; r++) {
        if (mode[r] != 1 || g >= vis_of(rowpos0, r)) continue;
        float s = K.q4 ? score_q4_words(q + r * IH * ID, kw)
                       : K.fp8 ? score_fp8_words(q + r * IH * ID, kw, ksc) : score_bf16_words(q + r * IH * ID, kw);
        if (s >= thr[r]) {
            int slot = atomicAdd(&cand_cnt[r], 1);
            if (slot < CAP) {
                cand_idx[(size_t)r * CAP + slot] = g;
                cand_sc[(size_t)r * CAP + slot] = s;
            }
        }
    }
}

// Exact top-512 among candidates (n <= CAP), ties broken by smallest group index, output sorted ascending.
// grid Tq, block 1024, dynamic smem: keys[CAP] idx[CAP] ties[CAP] out[512] hist[256] + scalars
__global__ void __launch_bounds__(1024) idx_select_kernel(int which, int rowpos0, int* mode, const int* __restrict__ cand_cnt,
                                                         const int* __restrict__ cand_idx, const float* __restrict__ cand_sc,
                                                         int* sel, int* sel_cnt) {
    extern __shared__ __align__(16) unsigned char smem[];
    unsigned int* keys = reinterpret_cast<unsigned int*>(smem);
    unsigned int* idx = keys + CAP;
    unsigned int* ties = idx + CAP;
    unsigned int* out = ties + CAP;
    unsigned int* hist = out + SELW;
    __shared__ unsigned int s_prefix, s_mask, s_need, n_out, n_ties;
    int r = blockIdx.x;
    int tid = threadIdx.x;
    int m = mode[r];
    if (which == 1 && m == 0) {
        int vis = vis_of(rowpos0, r);
        for (int i = tid; i < vis; i += blockDim.x) sel[(size_t)r * SELW + i] = i;
        if (tid == 0) sel_cnt[r] = vis;
        return;
    }
    if (m != which) return;
    int n = cand_cnt[r];
    if (n > CAP || n < SELW) {
        __syncthreads();
        if (tid == 0) mode[r] = (which == 1) ? 2 : 3;
        return;
    }
    for (int i = tid; i < n; i += blockDim.x) {
        keys[i] = __float_as_uint(cand_sc[(size_t)r * CAP + i]);
        idx[i] = (unsigned int)cand_idx[(size_t)r * CAP + i];
    }
    if (tid == 0) { s_prefix = 0; s_mask = 0; s_need = SELW; n_out = 0; n_ties = 0; }
    __syncthreads();
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = tid; i < 256; i += blockDim.x) hist[i] = 0;
        __syncthreads();
        unsigned int pre = s_prefix, msk = s_mask;
        for (int i = tid; i < n; i += blockDim.x) {
            unsigned int k = keys[i];
            if ((k & msk) == pre) atomicAdd(&hist[(k >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            unsigned int cum = 0, need = s_need;
            int b = 255;
            for (; b > 0; b--) {
                if (cum + hist[b] >= need) break;
                cum += hist[b];
            }
            s_need = need - cum;
            s_prefix = pre | ((unsigned int)b << shift);
            s_mask = msk | (255u << shift);
        }
        __syncthreads();
    }
    unsigned int v = s_prefix, need = s_need;
    for (int i = tid; i < n; i += blockDim.x) {
        unsigned int k = keys[i];
        if (k > v) out[atomicAdd(&n_out, 1u)] = idx[i];
        else if (k == v) ties[atomicAdd(&n_ties, 1u)] = idx[i];
    }
    __syncthreads();
    unsigned int nt = n_ties, ng = n_out;
    if (nt > need) {
        int p2 = 1;
        while (p2 < (int)nt) p2 <<= 1;
        for (int i = nt + tid; i < p2; i += blockDim.x) ties[i] = 0xFFFFFFFFu;
        __syncthreads();
        bitonic_sort_u32(ties, p2);
    }
    for (int i = tid; i < (int)need; i += blockDim.x) out[ng + i] = ties[i];
    __syncthreads();
    bitonic_sort_u32(out, SELW);
    for (int i = tid; i < SELW; i += blockDim.x) sel[(size_t)r * SELW + i] = (int)out[i];
    if (tid == 0) sel_cnt[r] = SELW;
}

// ---- fallback: full scores, histogram refinement, gather ----
__global__ void __launch_bounds__(128) idx_fb_score_kernel(const float* __restrict__ qidx, int rowpos0, int Gstride,
                                                          IdxKeys K, const int* __restrict__ mode, float* scratch) {
    int r = blockIdx.y;
    if (mode[r] != 2) return;
    int vis = vis_of(rowpos0, r);
    int g = blockIdx.x * 128 + threadIdx.x;
    __shared__ float q[IH * ID];
    if (blockIdx.x * 128 >= vis) return;
    for (int i = threadIdx.x; i < IH * ID; i += 128) q[i] = qidx[(size_t)r * IH * ID + i];
    __syncthreads();
    if (g >= vis) return;
    scratch[(size_t)r * Gstride + g] = score_global(q, K, g);
}

__global__ void __launch_bounds__(256) idx_fb_hist_kernel(int round, int rowpos0, int Gstride, const int* __restrict__ mode,
                                                         const RowState* __restrict__ st, const float* __restrict__ scratch,
                                                         unsigned int* ghist) {
    int r = blockIdx.y;
    if (mode[r] != 2 || st[r].resolved) return;
    int vis = vis_of(rowpos0, r);
    int g0 = blockIdx.x * 2048;
    if (g0 >= vis) return;
    __shared__ unsigned int h[4096];
    int shift = round == 0 ? 20 : (round == 1 ? 8 : 0);
    unsigned int bmask = round == 2 ? 255u : 4095u;
    for (int i = threadIdx.x; i < 4096; i += 256) h[i] = 0;
    __syncthreads();
    unsigned int pre = st[r].prefix, msk = st[r].mask;
    int g1 = min(vis, g0 + 2048);
    for (int g = g0 + threadIdx.x; g < g1; g += 256) {
        unsigned int k = __float_as_uint(scratch[(size_t)r * Gstride + g]);
        if ((k & msk) == pre) atomicAdd(&h[(k >> shift) & bmask], 1u);
    }
    __syncthreads();
    for (int i = threadIdx.x; i <= (int)bmask; i += 256)
        if (h[i]) atomicAdd(&ghist[(size_t)r * 4096 + i], h[i]);
}

// One block (256 threads) per row: find the histogram bin holding the need-th largest key (walking bins
// from the top), then clear the row's histogram. Semantics identical to a serial walk b = top..1 that
// stops at the first bin where cum + h[b] >= need (b = 0 if none).
__global__ void __launch_bounds__(256) idx_fb_pick_kernel(int round, int* mode, RowState* st, unsigned int* ghist, int* cand_cnt) {
    int r = blockIdx.x;
    if (mode[r] != 2 || st[r].resolved) return;  // uniform per block
    int shift = round == 0 ? 20 : (round == 1 ? 8 : 0);
    unsigned int bmask = round == 2 ? 255u : 4095u;
    int nb = (int)bmask + 1;
    int per = nb / 256;
    unsigned int* h = ghist + (size_t)r * 4096;
    __shared__ unsigned int part[256];
    __shared__ int s_b;
    __shared__ unsigned int s_cum, s_hb;
    RowState s = st[r];
    int tid = threadIdx.x;
    int hi = nb - 1 - tid * per;  // this thread covers bins hi, hi-1, ..., hi-per+1
    unsigned int loc = 0;
    for (int k = 0; k < per; k++) loc += h[hi - k];
    part[tid] = loc;
    __syncthreads();
    if (tid == 0) {
        unsigned int cum = 0, need = (unsigned int)s.need;
        int t = 0;
        for (; t < 256; t++) {
            if (cum + part[t] >= need) break;
            cum += part[t];
        }
        int b;
        if (t == 256) {
            // never reached: serial semantics end at b = 0 with cum excluding h[0]
            b = 0;
            cum -= h[0];
        } else {
            int top = nb - 1 - t * per;
            b = top;
            for (int k = 0; k < per; k++, b--) {
                if (b == 0) break;
                if (cum + h[b] >= need) break;
                cum += h[b];
            }
        }
        s_b = b;
        s_cum = cum;
        s_hb = h[b];
    }
    __syncthreads();
    for (int i = tid; i < nb; i += 256) h[i] = 0;
    if (tid != 0) return;
    int b = s_b;
    unsigned int cum = s_cum, hb = s_hb;
    if ((unsigned int)s.above + cum + hb <= CAP) {
        s.resolved = 1;
        s.thr_key = s.prefix | ((unsigned int)b << shift);
        cand_cnt[r] = 0;
    } else if (round == 2) {
        s.above += cum;
        s.need -= cum;
        s.v = s.prefix | (unsigned int)b;
        mode[r] = 3;
    } else {
        s.above += cum;
        s.need -= cum;
        s.prefix |= ((unsigned int)b << shift);
        s.mask |= (bmask << shift);
    }
    st[r] = s;
}

__global__ void __launch_bounds__(256) idx_fb_gather_kernel(int rowpos0, int Gstride, int* mode, const RowState* __restrict__ st,
                                                           const float* __restrict__ scratch, int* cand_cnt, int* cand_idx,
                                                           float* cand_sc) {
    int r = blockIdx.y;
    if (mode[r] != 2 || !st[r].resolved) return;
    int vis = vis_of(rowpos0, r);
    int g = blockIdx.x * 256 + threadIdx.x;
    if (g >= vis) return;
    float s = scratch[(size_t)r * Gstride + g];
    if (__float_as_uint(s) >= st[r].thr_key) {
        int slot = atomicAdd(&cand_cnt[r], 1);
        if (slot < CAP) {
            cand_idx[(size_t)r * CAP + slot] = g;
            cand_sc[(size_t)r * CAP + slot] = s;
        }
    }
}

// mode 3: exact kth value v known; take all > v plus the `need` smallest-index ties. Ordered scan, one block.
__global__ void __launch_bounds__(1024) idx_fb_ordered_kernel(int rowpos0, int Gstride, const int* __restrict__ mode,
                                                             const RowState* __restrict__ st, const float* __restrict__ scratch,
                                                             int* sel, int* sel_cnt) {
    int r = blockIdx.x;
    if (mode[r] != 3) return;
    int vis = vis_of(rowpos0, r);
    __shared__ unsigned int out[SELW];
    __shared__ unsigned int n_out;
    __shared__ int wsum[32];
    __shared__ int taken;
    unsigned int v = st[r].v;
    int need = st[r].need;
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (tid == 0) { n_out = 0; taken = 0; }
    __syncthreads();
    for (int base = 0; base < vis; base += 1024) {
        int g = base + tid;
        unsigned int k = 0;
        bool valid = g < vis;
        if (valid) k = __float_as_uint(scratch[(size_t)r * Gstride + g]);
        bool gt = valid && k > v;
        int tie = (valid && k == v) ? 1 : 0;
        // inclusive warp scan
        int x = tie;
        for (int o = 1; o < 32; o <<= 1) {
            int y = __shfl_up_sync(0xffffffffu, x, o);
            if (lane >= o) x += y;
        }
        if (lane == 31) wsum[warp] = x;
        __syncthreads();
        if (warp == 0) {
            int w = wsum[lane];
            for (int o = 1; o < 32; o <<= 1) {
                int y = __shfl_up_sync(0xffffffffu, w, o);
                if (lane >= o) w += y;
            }
            wsum[lane] = w;
        }
        __syncthreads();
        int excl = x - tie + (warp > 0 ? wsum[warp - 1] : 0);
        int tk = taken;
        bool take = tie && (tk + excl < need);
        if (gt || take) {
            unsigned int slot = atomicAdd(&n_out, 1u);
            if (slot < SELW) out[slot] = g;
        }
        __syncthreads();
        if (tid == 0) taken = tk + wsum[31];
        __syncthreads();
    }
    unsigned int no = min(n_out, (unsigned int)SELW);
    for (int i = no + tid; i < SELW; i += 1024) out[i] = 0xFFFFFFFFu;
    __syncthreads();
    bitonic_sort_u32(out, SELW);
    for (int i = tid; i < SELW; i += 1024) sel[(size_t)r * SELW + i] = (int)out[i];
    if (tid == 0) sel_cnt[r] = (int)no;
}

// ------------------------------------------------------------------------------------------------
// Sparse attention. Per row t (absolute pos p = pos0+t): tokens = expand(sel groups)*4 ++ tail [4*cg, p].
// grid (T, NKV, nsplit), block 256. K/V gathered through the block table (VRAM slot or mapped pinned host).
// ------------------------------------------------------------------------------------------------
#define AT 32
__device__ __forceinline__ int tok_of(const int* selr, int nsel4, int cg4, int i) {
    return i < nsel4 ? selr[i >> 2] * GRP + (i & 3) : cg4 + (i - nsel4);
}

__global__ void __launch_bounds__(256) attn_kernel(const bf16* __restrict__ q, const int* __restrict__ sel,
                                                  const int* __restrict__ sel_cnt, int pos0,
                                                  const unsigned long long* __restrict__ table, float scale, int nsplit,
                                                  const bf16* __restrict__ gate, bf16* __restrict__ out,
                                                  float* __restrict__ pm, float* __restrict__ pl, float* __restrict__ pacc) {
    int t = blockIdx.x, kh = blockIdx.y, sp = blockIdx.z;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int p = pos0 + t;
    int cg = (p + 1) >> 2;
    int nsel4 = sel_cnt[t] * GRP;
    int ntail = p + 1 - cg * GRP;
    int n = nsel4 + ntail;
    int ntiles = (n + AT - 1) / AT;
    int tps = (ntiles + nsplit - 1) / nsplit;
    int tile0 = sp * tps, tile1 = min(ntiles, tile0 + tps);
    const int* selr = sel + (size_t)t * SELW;

    __shared__ float qs[GQA][HD];
    __shared__ uint32_t Ks[AT][HD / 4 + 1];
    __shared__ __align__(16) uint8_t Vs[AT][HD];
    __shared__ float ksc[AT], vsc[AT];
    __shared__ float ps[GQA][AT];
    __shared__ float alpha_s[GQA];
    __shared__ int toks[AT];

    for (int i = tid; i < GQA * HD; i += 256) {
        int h = i / HD, d = i % HD;
        qs[h][d] = b2f(q[((size_t)t * NQ + kh * GQA + h) * HD + d]);
    }
    float m_run = -INFINITY, l_run = 0.f;  // per warp == per head (warp index = head)
    float acc[GQA];
#pragma unroll
    for (int h = 0; h < GQA; h++) acc[h] = 0.f;
    __syncthreads();

    for (int tile = tile0; tile < tile1; tile++) {
        int base = tile * AT;
        if (tid < AT) {
            int i = base + tid;
            toks[tid] = i < n ? tok_of(selr, nsel4, cg * GRP, i) : -1;
        }
        __syncthreads();
        // load K/V rows: 32 tokens x 256 B each for K and V -> 512 uint4 each, 2 per thread
        for (int e = tid; e < AT * 16; e += 256) {
            int j = e >> 4, c = e & 15;
            int tk = toks[j];
            uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            if (tk >= 0) {
                const uint8_t* blk = reinterpret_cast<const uint8_t*>(table[tk >> 6]);
                int off = tk & 63;
                kv = *reinterpret_cast<const uint4*>(blk + K_OFF + (off * NKV + kh) * HD + c * 16);
                vv = *reinterpret_cast<const uint4*>(blk + V_OFF + (off * NKV + kh) * HD + c * 16);
                if (c == 0) {
                    ksc[j] = reinterpret_cast<const float*>(blk + KS_OFF)[off * NKV + kh];
                    vsc[j] = reinterpret_cast<const float*>(blk + VS_OFF)[off * NKV + kh];
                }
            } else if (c == 0) {
                ksc[j] = 0.f; vsc[j] = 0.f;
            }
            Ks[j][c * 4 + 0] = kv.x; Ks[j][c * 4 + 1] = kv.y; Ks[j][c * 4 + 2] = kv.z; Ks[j][c * 4 + 3] = kv.w;
            *reinterpret_cast<uint4*>(&Vs[j][c * 16]) = vv;
        }
        __syncthreads();
        // logits: warp = head, lane = token
        {
            int h = warp, j = lane;
            float d = 0.f;
            for (int w = 0; w < HD / 4; w++) {
                float k4[4];
                fp8x4_to_f32(Ks[j][w], k4);
                d = fmaf(qs[h][4 * w], k4[0], d);
                d = fmaf(qs[h][4 * w + 1], k4[1], d);
                d = fmaf(qs[h][4 * w + 2], k4[2], d);
                d = fmaf(qs[h][4 * w + 3], k4[3], d);
            }
            float logit = toks[j] >= 0 ? d * ksc[j] * scale : -INFINITY;
            float mt = warp_max(logit);
            float m_new = fmaxf(m_run, mt);
            float pj = (toks[j] >= 0) ? expf(logit - m_new) : 0.f;
            float alpha = (m_run == -INFINITY) ? 0.f : expf(m_run - m_new);
            l_run = l_run * alpha + warp_sum(pj);
            m_run = m_new;
            ps[h][j] = pj * vsc[j];
            if (lane == 0) alpha_s[h] = alpha;
        }
        __syncthreads();
        // PV: thread = dim
        {
            int d = tid;
#pragma unroll
            for (int h = 0; h < GQA; h++) acc[h] *= alpha_s[h];
            for (int j = 0; j < AT; j++) {
                float v = fp8_to_f32(Vs[j][d]);
#pragma unroll
                for (int h = 0; h < GQA; h++) acc[h] = fmaf(ps[h][j], v, acc[h]);
            }
        }
        __syncthreads();
    }
    // publish per-head stats (warp h owns m_run/l_run for head h)
    __shared__ float m_s[GQA], l_s[GQA];
    if (lane == 0) { m_s[warp] = m_run; l_s[warp] = l_run; }
    __syncthreads();
    int d = tid;
    if (nsplit == 1) {
        for (int h = 0; h < GQA; h++) {
            int qh = kh * GQA + h;
            float o = l_s[h] > 0.f ? acc[h] / l_s[h] : 0.f;
            float ob = rbf(o);
            size_t idx = ((size_t)t * NQ + qh) * HD + d;
            float g = b2f(gate[idx]);
            float sg = rbf(1.0f / (1.0f + expf(-g)));
            out[idx] = __float2bfloat16_rn(ob * sg);
        }
    } else {
        for (int h = 0; h < GQA; h++) {
            int qh = kh * GQA + h;
            size_t ps_ = ((size_t)t * NQ + qh) * nsplit + sp;
            pacc[ps_ * HD + d] = acc[h];
            if (d == 0) { pm[ps_] = m_s[h]; pl[ps_] = l_s[h]; }
        }
    }
}

__global__ void __launch_bounds__(256) attn_combine_kernel(int nsplit, const float* __restrict__ pm, const float* __restrict__ pl,
                                                          const float* __restrict__ pacc, const bf16* __restrict__ gate,
                                                          bf16* __restrict__ out) {
    int t = blockIdx.x, qh = blockIdx.y, d = threadIdx.x;
    size_t b = ((size_t)t * NQ + qh) * nsplit;
    float M = -INFINITY;
    for (int s = 0; s < nsplit; s++) M = fmaxf(M, pm[b + s]);
    float L = 0.f, o = 0.f;
    for (int s = 0; s < nsplit; s++) {
        float m = pm[b + s];
        if (m == -INFINITY) continue;
        float w = expf(m - M);
        L += pl[b + s] * w;
        o += pacc[(b + s) * HD + d] * w;
    }
    o = L > 0.f ? o / L : 0.f;
    size_t idx = ((size_t)t * NQ + qh) * HD + d;
    float g = b2f(gate[idx]);
    float sg = rbf(1.0f / (1.0f + expf(-g)));
    out[idx] = __float2bfloat16_rn(rbf(o) * sg);
}

// ------------------------------------------------------------------------------------------------
// Prefill staging: the rows of a chunk share most of their selected blocks. Blocks that live in pinned
// RAM (zero-copy pointers) are copied once per chunk into a VRAM staging area and attention reads them
// through a chunk-local block table. Blocks beyond the staging capacity keep their zero-copy pointer.
// ------------------------------------------------------------------------------------------------
__global__ void stage_mark_kernel(const int* __restrict__ sel, const int* __restrict__ sel_cnt, unsigned char* mark) {
    int r = blockIdx.x;
    int n = sel_cnt[r];
    for (int i = threadIdx.x; i < n; i += blockDim.x) mark[(sel[(size_t)r * SELW + i] * GRP) / BT] = 1;
}
__global__ void stage_assign_kernel(int nblocks, const unsigned char* __restrict__ mark, const unsigned long long* __restrict__ table,
                                    unsigned long long* local, unsigned long long hot_lo, unsigned long long hot_hi,
                                    unsigned long long stage_base, int cap, int* count, unsigned long long* src) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nblocks) return;
    unsigned long long p = table[b];
    local[b] = p;
    if (!mark[b] || p == 0 || (p >= hot_lo && p < hot_hi)) return;
    int s = atomicAdd(count, 1);
    if (s < cap) {
        local[b] = stage_base + (unsigned long long)s * HOT_BYTES;
        src[s] = p;
    }
}
__global__ void __launch_bounds__(256) stage_copy_kernel(const int* __restrict__ count, int cap, const unsigned long long* __restrict__ src, unsigned char* stage) {
    int n = min(*count, cap);
    for (int s = blockIdx.x; s < n; s += gridDim.x) {
        const uint4* a = reinterpret_cast<const uint4*>(src[s]);
        uint4* d = reinterpret_cast<uint4*>(stage + (size_t)s * HOT_BYTES);
        for (int i = threadIdx.x; i < HOT_BYTES / 16; i += 256) d[i] = a[i];
    }
}

// ------------------------------------------------------------------------------------------------
// ---- chunk (prefill) indexer: sampled threshold + tensor-core scoring with fused filter -------------------
// Exactness does not depend on the threshold being a proven bound: every group scoring >= thr becomes a
// candidate, so if a row ends with SELW <= count <= CAP candidates its exact top-SELW lies inside them. Rows
// outside that window are flagged (mode 2) and redone by the sequential warm-start path.
__device__ __forceinline__ int sample_pos(int i, int vs, int seed) {
    long long lo = (long long)i * vs / PS, hi = (long long)(i + 1) * vs / PS;
    return (int)(lo + hash32((uint32_t)(i * 2654435761u) ^ (uint32_t)seed) % (uint32_t)max(1LL, hi - lo));
}
__device__ __forceinline__ int chunk_vs(int rowpos0) { return max(SELW, vis_of(rowpos0, 0)); }
// per row: mode 0 (dense), 1 with thr -1 (all visible groups are candidates), or 4 (needs a sampled threshold)
__global__ void pidx_prep_kernel(int T, int rowpos0, int* mode, float* thr, int* cand_cnt) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= T) return;
    int vis = vis_of(rowpos0, r);
    cand_cnt[r] = 0;
    if (vis <= SELW) mode[r] = 0;
    else if (vis <= CAP) { mode[r] = 1; thr[r] = -1.0f; }
    else mode[r] = 4;
}
// grid T, block 256: threshold = j-th largest of the row's PS sampled scores (all rows share the sample groups)
__global__ void __launch_bounds__(256) pidx_thr_kernel(int rowpos0, const float* __restrict__ dense, int* mode, float* thr) {
    int r = blockIdx.x, tid = threadIdx.x;
    __shared__ unsigned int key[PS];
    if (mode[r] != 4) return;
    for (int i = tid; i < PS; i += 256) key[i] = __float_as_uint(dense[(size_t)r * PS + i]);  // scores >= 0
    __syncthreads();
    __shared__ unsigned int hist[256];
    int vs = chunk_vs(rowpos0);
    int j = (int)(((long long)PTARGET * PS + vs / 2) / vs);
    j = max(1, min(PS, j));
    unsigned int kj = kth_largest_u32(key, PS, j, hist);
    if (tid == 0) {
        mode[r] = 1;
        thr[r] = __uint_as_float(kj);
    }
}

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&v);
}
__device__ __forceinline__ void mma_bf16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#define PRT 32   // rows per CTA
#define PGT 64   // groups per tile
#define PKS 68   // smem row stride of a key, in 32-bit words (128 bf16 + 8 pad)
// grid (ceil(T/32), NS), block 256 = 8 warps: warp w -> row tile (w>>2) of 16 rows, head (w&3).
// samp != 0: score rows in mode 4 against the PS shared sample groups and write them densely to dense[T][PS].
__global__ void __launch_bounds__(256) pidx_mma_kernel(const float* __restrict__ qidx, int rowpos0, int T, IdxKeys K,
                                                       const int* __restrict__ mode, const float* __restrict__ thr,
                                                       int* cand_cnt, int* cand_idx, float* cand_sc, int samp, float* dense) {
    __shared__ __align__(16) uint32_t ks_w[PGT * PKS];
    __shared__ float kscale[PGT];
    __shared__ float ksc4[PGT][4];
    __shared__ float red[PRT][PGT + 1];
    __shared__ int s_mode[PRT], s_vis[PRT];
    __shared__ float s_thr[PRT];
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int row0 = blockIdx.x * PRT;
    int nrow = min(PRT, T - row0);
    if (tid < PRT) {
        int r = row0 + tid;
        bool ok = tid < nrow && mode[r] == (samp ? 4 : 1);
        s_mode[tid] = ok;
        s_vis[tid] = ok ? (samp ? PS : vis_of(rowpos0, r)) : 0;
        s_thr[tid] = ok ? thr[r] : 0.f;
    }
    __syncthreads();
    int gend = 0;
    for (int i = 0; i < PRT; i++) gend = max(gend, s_vis[i]);
    if (gend == 0) return;
    int rt = warp >> 2, h = warp & 3;
    // A fragments: 16 rows x 128 dims of head h, bf16 (exact: qidx values are bf16)
    uint32_t a[8][4];
    {
        int ra = row0 + rt * 16 + (lane >> 2), rb = ra + 8;
        const float* qa = qidx + ((size_t)min(ra, T - 1) * IH + h) * ID;
        const float* qb = qidx + ((size_t)min(rb, T - 1) * IH + h) * ID;
        for (int k = 0; k < 8; k++) {
            int c = k * 16 + (lane & 3) * 2;
            a[k][0] = pack_bf16x2(qa[c], qa[c + 1]);
            a[k][1] = pack_bf16x2(qb[c], qb[c + 1]);
            a[k][2] = pack_bf16x2(qa[c + 8], qa[c + 9]);
            a[k][3] = pack_bf16x2(qb[c + 8], qb[c + 9]);
        }
    }
    int ntiles = (gend + PGT - 1) / PGT;
    int vs = chunk_vs(rowpos0);
    for (int tile = blockIdx.y; tile < ntiles; tile += gridDim.y) {
        int g0 = tile * PGT;
        __syncthreads();  // previous tile fully consumed
        // load + convert 64 keys (each thread: 1/4 key = 32 dims)
        {
            int kk = tid >> 2, part = tid & 3;
            int gv = g0 + kk;
            int g = samp ? sample_pos(gv, vs, rowpos0) : gv;
            uint32_t* dst = ks_w + kk * PKS + part * 16;
            if (gv < gend) {
                if (K.q4) {
                    const uint32_t* src = reinterpret_cast<const uint32_t*>(K.k8 + (size_t)g * Q4ROW);
                    for (int i = 0; i < 4; i++) {
                        uint32_t x = src[part * 4 + i];
                        for (int n = 0; n < 4; n++) {
                            int c0 = (int)((x >> (8 * n)) & 15u), c1 = (int)((x >> (8 * n + 4)) & 15u);
                            c0 = c0 >= 8 ? c0 - 16 : c0;
                            c1 = c1 >= 8 ? c1 - 16 : c1;
                            dst[4 * i + n] = pack_bf16x2((float)c0, (float)c1);  // codes are exact in bf16
                        }
                    }
                    uint32_t hw = src[16 + (part >> 1)] >> (16 * (part & 1));
                    ksc4[kk][part] = __half2float(__ushort_as_half((unsigned short)(hw & 0xFFFFu)));
                    if (part == 0) kscale[kk] = 1.0f;
                } else if (K.fp8) {
                    const uint4* src = reinterpret_cast<const uint4*>(K.k8 + (size_t)g * ID + part * 32);
                    uint4 v0 = src[0], v1 = src[1];
                    uint32_t w[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
                    for (int i = 0; i < 8; i++) {
                        float f[4];
                        fp8x4_to_f32(w[i], f);
                        dst[2 * i] = pack_bf16x2(f[0], f[1]);
                        dst[2 * i + 1] = pack_bf16x2(f[2], f[3]);
                    }
                    if (part == 0) kscale[kk] = K.ks[g];
                } else {
                    const uint4* src = reinterpret_cast<const uint4*>(K.k16 + (size_t)g * ID + part * 32);
                    for (int i = 0; i < 4; i++) {
                        uint4 v = src[i];
                        dst[4 * i] = v.x; dst[4 * i + 1] = v.y; dst[4 * i + 2] = v.z; dst[4 * i + 3] = v.w;
                    }
                    if (part == 0) kscale[kk] = 1.0f;
                }
            } else {
                for (int i = 0; i < 16; i++) dst[i] = 0u;
                if (part == 0) kscale[kk] = 0.f;
                ksc4[kk][part] = 0.f;
            }
        }
        __syncthreads();
        float acc[8][4];
        for (int n = 0; n < 8; n++) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
        if (!K.q4) {
            for (int k = 0; k < 8; k++) {
                for (int n = 0; n < 8; n++) {
                    const uint32_t* kb = ks_w + (n * 8 + (lane >> 2)) * PKS + k * 8 + (lane & 3);
                    mma_bf16(acc[n], a[k], kb[0], kb[4]);
                }
            }
        } else {
            // q4: integer codes in bf16; per 32-dim block, partial dot products times the block scale
            for (int b = 0; b < 4; b++) {
                float tmp[8][4];
                for (int n = 0; n < 8; n++) tmp[n][0] = tmp[n][1] = tmp[n][2] = tmp[n][3] = 0.f;
                for (int k = 2 * b; k < 2 * b + 2; k++) {
                    for (int n = 0; n < 8; n++) {
                        const uint32_t* kb = ks_w + (n * 8 + (lane >> 2)) * PKS + k * 8 + (lane & 3);
                        mma_bf16(tmp[n], a[k], kb[0], kb[4]);
                    }
                }
                for (int n = 0; n < 8; n++)
                    for (int c = 0; c < 4; c++) acc[n][c] = __fmaf_rn(tmp[n][c], ksc4[n * 8 + (lane & 3) * 2 + (c & 1)][b], acc[n][c]);
            }
        }
        // relu(score_h * kscale) summed over heads in order 0..3 (deterministic)
        for (int ph = 0; ph < 4; ph++) {
            if (h == ph) {
                for (int n = 0; n < 8; n++) {
                    for (int c = 0; c < 4; c++) {
                        int rl = rt * 16 + (lane >> 2) + (c >> 1) * 8;
                        int gl = n * 8 + (lane & 3) * 2 + (c & 1);
                        float v = fmaxf(__fmul_rn(acc[n][c], kscale[gl]), 0.f);
                        red[rl][gl] = ph == 0 ? v : __fadd_rn(red[rl][gl], v);
                    }
                }
            }
            __syncthreads();
        }
        // filter: 32 rows x 64 groups, 8 per thread
        for (int i = tid; i < PRT * PGT; i += 256) {
            int rl = i / PGT, gl = i % PGT;
            int g = g0 + gl;
            if (!s_mode[rl] || g >= s_vis[rl]) continue;
            float s = __fdiv_rn(red[rl][gl], 11.313708498984761f);
            if (samp) {
                dense[(size_t)(row0 + rl) * PS + g] = s;
            } else if (s >= s_thr[rl]) {
                int r = row0 + rl;
                int slot = atomicAdd(&cand_cnt[r], 1);
                if (slot < CAP) {
                    cand_idx[(size_t)r * CAP + slot] = g;
                    cand_sc[(size_t)r * CAP + slot] = s;
                }
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------
// Tensor-core sparse attention for prefill rows (no split). grid (T, NKV), block 128 (4 warps), tiles of 64 tokens.
// S^T[tok][head] = K . Q^T  (m16n8k16: M = 16 tokens, N = the 8 q heads of the kv head, K = dims; FP8 K -> bf16 exact)
// O^T[d][head]  += V^T . P^T (M = 16 dims, N = 8 heads, K = 16 tokens); P*vscale is split into bf16 hi + lo so the
// product keeps ~fp32 accuracy. Online softmax in fp32 per head, same math as attn_kernel up to summation order.
// ------------------------------------------------------------------------------------------------
// Group-granular prefill staging: only the selected 4-token groups whose block lives in pinned RAM are copied
// (K 2048 B, V 2048 B, K/V scales 32+32 B per group) into VRAM slots; glocal[g] = slot pointer or 0.
#define GBYTES (2 * GRP * NKV * HD + 2 * GRP * NKV * 4)
__global__ void gstage_mark_kernel(const int* __restrict__ sel, const int* __restrict__ sel_cnt, unsigned char* mark) {
    int r = blockIdx.x;
    int n = sel_cnt[r];
    for (int i = threadIdx.x; i < n; i += blockDim.x) mark[sel[(size_t)r * SELW + i]] = 1;
}
__global__ void gstage_assign_kernel(int ngroups, const unsigned char* __restrict__ mark, const unsigned long long* __restrict__ table,
                                     unsigned long long* glocal, unsigned long long hot_lo, unsigned long long hot_hi,
                                     unsigned long long stage_base, int cap, int* count, unsigned long long* src) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= ngroups) return;
    unsigned long long v = 0;
    if (mark[g]) {
        unsigned long long p = table[(g * GRP) >> 6];
        if (p && (p < hot_lo || p >= hot_hi)) {
            int s = atomicAdd(count, 1);
            if (s < cap) {
                v = stage_base + (unsigned long long)s * GBYTES;
                src[s] = p | (unsigned long long)(((g * GRP) & 63) >> 2);  // block bases are 64-B aligned
            }
        }
    }
    glocal[g] = v;
}
// one warp per slot
__global__ void __launch_bounds__(256) gstage_copy_kernel(const int* __restrict__ count, int cap, const unsigned long long* __restrict__ src,
                                                         unsigned char* stage) {
    int n = min(*count, cap);
    int lane = threadIdx.x & 31;
    for (int s = blockIdx.x * 8 + (threadIdx.x >> 5); s < n; s += gridDim.x * 8) {
        unsigned long long e = src[s];
        const uint8_t* blk = reinterpret_cast<const uint8_t*>(e & ~63ull);
        int off = (int)(e & 15) * GRP;
        uint4* dst = reinterpret_cast<uint4*>(stage + (size_t)s * GBYTES);
        const uint4* k = reinterpret_cast<const uint4*>(blk + K_OFF + off * NKV * HD);
        const uint4* v = reinterpret_cast<const uint4*>(blk + V_OFF + off * NKV * HD);
        const uint4* ks = reinterpret_cast<const uint4*>(blk + KS_OFF + off * NKV * 4);
        const uint4* vs = reinterpret_cast<const uint4*>(blk + VS_OFF + off * NKV * 4);
        for (int i = lane; i < 128; i += 32) { dst[i] = k[i]; dst[128 + i] = v[i]; }
        if (lane < 2) dst[256 + lane] = ks[lane];
        else if (lane < 4) dst[256 + lane] = vs[lane - 2];
    }
}

#define MT 32
#define MKS (HD + 16)
__device__ __forceinline__ uint32_t fp8x2_bf16x2(uint32_t v16) {
    __half2_raw r = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(v16 & 0xFFFFu), __NV_E4M3);
    float2 f = __half22float2(*reinterpret_cast<__half2*>(&r));
    return pack_bf16x2(f.x, f.y);
}
__global__ void __launch_bounds__(128) attn_mma_kernel(const bf16* __restrict__ q, const int* __restrict__ sel,
                                                      const int* __restrict__ sel_cnt, int pos0,
                                                      const unsigned long long* __restrict__ table, float scale,
                                                      const bf16* __restrict__ gate, bf16* __restrict__ out,
                                                      const unsigned long long* __restrict__ glocal) {
    int t = blockIdx.x, kh = blockIdx.y;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tq = lane & 3;
    int p = pos0 + t;
    int cg = (p + 1) >> 2;
    int nsel4 = sel_cnt[t] * GRP;
    int ntail = p + 1 - cg * GRP;
    int n = nsel4 + ntail;
    const int* selr = sel + (size_t)t * SELW;
    __shared__ __align__(16) uint8_t Ks[MT][MKS];
    __shared__ __align__(16) uint8_t Vs[MT][MKS];
    __shared__ float ksc[MT], vsc[MT];
    __shared__ int toks[MT];
    __shared__ __align__(16) bf16 Ph[GQA][MT + 8];
    __shared__ __align__(16) bf16 Pl[GQA][MT + 8];
    __shared__ float wmax[4][GQA], wsum[4][GQA], m_run[GQA], l_run[GQA], alpha_s[GQA];
    uint32_t qb[16][2];
    {
        const uint32_t* qr = reinterpret_cast<const uint32_t*>(q + ((size_t)t * NQ + kh * GQA + g) * HD);
        for (int k = 0; k < 16; k++) { qb[k][0] = qr[k * 8 + tq]; qb[k][1] = qr[k * 8 + tq + 4]; }
    }
    if (tid < GQA) { m_run[tid] = -INFINITY; l_run[tid] = 0.f; }
    float acc[4][4];
    for (int i = 0; i < 4; i++) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
    int h0 = 2 * tq, h1 = 2 * tq + 1;
    int ntiles = (n + MT - 1) / MT;
    for (int tile = 0; tile < ntiles; tile++) {
        int base = tile * MT;
        if (tid < MT) {
            int i = base + tid;
            toks[tid] = i < n ? tok_of(selr, nsel4, cg * GRP, i) : -1;
        }
        __syncthreads();
        for (int e = tid; e < MT * 16; e += 128) {
            int j = e >> 4, c = e & 15;
            int tk = toks[j];
            uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            if (tk >= 0) {
                unsigned long long gl = glocal ? glocal[tk >> 2] : 0ull;
                if (gl) {
                    const uint8_t* gp = reinterpret_cast<const uint8_t*>(gl);
                    int o4 = (tk & 3) * NKV + kh;
                    kv = *reinterpret_cast<const uint4*>(gp + o4 * HD + c * 16);
                    vv = *reinterpret_cast<const uint4*>(gp + GRP * NKV * HD + o4 * HD + c * 16);
                    if (c == 0) {
                        ksc[j] = reinterpret_cast<const float*>(gp + 2 * GRP * NKV * HD)[o4];
                        vsc[j] = reinterpret_cast<const float*>(gp + 2 * GRP * NKV * HD + GRP * NKV * 4)[o4];
                    }
                } else {
                const uint8_t* blk = reinterpret_cast<const uint8_t*>(table[tk >> 6]);
                int off = tk & 63;
                kv = *reinterpret_cast<const uint4*>(blk + K_OFF + (off * NKV + kh) * HD + c * 16);
                vv = *reinterpret_cast<const uint4*>(blk + V_OFF + (off * NKV + kh) * HD + c * 16);
                if (c == 0) {
                    ksc[j] = reinterpret_cast<const float*>(blk + KS_OFF)[off * NKV + kh];
                    vsc[j] = reinterpret_cast<const float*>(blk + VS_OFF)[off * NKV + kh];
                }
                }
            } else if (c == 0) {
                ksc[j] = 0.f; vsc[j] = 0.f;
            }
            *reinterpret_cast<uint4*>(&Ks[j][c * 16]) = kv;
            *reinterpret_cast<uint4*>(&Vs[j][c * 16]) = vv;
        }
        __syncthreads();
        // logits for tokens warp*16 + {g, g+8}, heads {2tq, 2tq+1}
        bool sw = warp < MT / 16;  // this warp owns 16 tokens of the tile
        int ja = (sw ? warp : 0) * 16 + g, jb = ja + 8;
        float s[4] = {0.f, 0.f, 0.f, 0.f};
        if (sw)
        for (int k = 0; k < 16; k++) {
            uint32_t a[4];
            a[0] = fp8x2_bf16x2(*reinterpret_cast<const uint16_t*>(&Ks[ja][k * 16 + 2 * tq]));
            a[1] = fp8x2_bf16x2(*reinterpret_cast<const uint16_t*>(&Ks[jb][k * 16 + 2 * tq]));
            a[2] = fp8x2_bf16x2(*reinterpret_cast<const uint16_t*>(&Ks[ja][k * 16 + 2 * tq + 8]));
            a[3] = fp8x2_bf16x2(*reinterpret_cast<const uint16_t*>(&Ks[jb][k * 16 + 2 * tq + 8]));
            mma_bf16(s, a, qb[k][0], qb[k][1]);
        }
        bool va = sw && toks[ja] >= 0, vb = sw && toks[jb] >= 0;
        float l0 = va ? s[0] * ksc[ja] * scale : -INFINITY;
        float l1 = va ? s[1] * ksc[ja] * scale : -INFINITY;
        float l2 = vb ? s[2] * ksc[jb] * scale : -INFINITY;
        float l3 = vb ? s[3] * ksc[jb] * scale : -INFINITY;
        float mx0 = fmaxf(l0, l2), mx1 = fmaxf(l1, l3);
        for (int o = 4; o < 32; o <<= 1) {
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o));
        }
        if (g == 0) { wmax[warp][h0] = mx0; wmax[warp][h1] = mx1; }
        __syncthreads();
        float mn0 = m_run[h0], mn1 = m_run[h1];
        for (int w = 0; w < 4; w++) { mn0 = fmaxf(mn0, wmax[w][h0]); mn1 = fmaxf(mn1, wmax[w][h1]); }
        float p0 = va && mn0 > -INFINITY ? expf(l0 - mn0) : 0.f;
        float p1 = va && mn1 > -INFINITY ? expf(l1 - mn1) : 0.f;
        float p2 = vb && mn0 > -INFINITY ? expf(l2 - mn0) : 0.f;
        float p3 = vb && mn1 > -INFINITY ? expf(l3 - mn1) : 0.f;
        if (sw) {
            float x;
            bf16 hb;
            x = p0 * vsc[ja]; hb = __float2bfloat16_rn(x); Ph[h0][ja] = hb; Pl[h0][ja] = __float2bfloat16_rn(x - b2f(hb));
            x = p1 * vsc[ja]; hb = __float2bfloat16_rn(x); Ph[h1][ja] = hb; Pl[h1][ja] = __float2bfloat16_rn(x - b2f(hb));
            x = p2 * vsc[jb]; hb = __float2bfloat16_rn(x); Ph[h0][jb] = hb; Pl[h0][jb] = __float2bfloat16_rn(x - b2f(hb));
            x = p3 * vsc[jb]; hb = __float2bfloat16_rn(x); Ph[h1][jb] = hb; Pl[h1][jb] = __float2bfloat16_rn(x - b2f(hb));
        }
        float sm0 = p0 + p2, sm1 = p1 + p3;
        for (int o = 4; o < 32; o <<= 1) {
            sm0 += __shfl_xor_sync(0xffffffffu, sm0, o);
            sm1 += __shfl_xor_sync(0xffffffffu, sm1, o);
        }
        if (g == 0) { wsum[warp][h0] = sm0; wsum[warp][h1] = sm1; }
        __syncthreads();
        if (tid < GQA) {
            int h = tid;
            float mo = m_run[h], mn = mo;
            for (int w = 0; w < 4; w++) mn = fmaxf(mn, wmax[w][h]);
            float alpha = (mo == -INFINITY) ? 0.f : expf(mo - mn);
            l_run[h] = l_run[h] * alpha + (((wsum[0][h] + wsum[1][h]) + wsum[2][h]) + wsum[3][h]);
            m_run[h] = mn;
            alpha_s[h] = alpha;
        }
        __syncthreads();
        float al0 = alpha_s[h0], al1 = alpha_s[h1];
        for (int mi = 0; mi < 4; mi++) { acc[mi][0] *= al0; acc[mi][1] *= al1; acc[mi][2] *= al0; acc[mi][3] *= al1; }
        for (int kk = 0; kk < MT / 16; kk++) {
            int tk = kk * 16 + 2 * tq;
            uint32_t bh0 = *reinterpret_cast<const uint32_t*>(&Ph[g][tk]);
            uint32_t bh1 = *reinterpret_cast<const uint32_t*>(&Ph[g][tk + 8]);
            uint32_t bl0 = *reinterpret_cast<const uint32_t*>(&Pl[g][tk]);
            uint32_t bl1 = *reinterpret_cast<const uint32_t*>(&Pl[g][tk + 8]);
            for (int mi = 0; mi < 4; mi++) {
                int d0 = (warp * 4 + mi) * 16 + g;
                uint32_t a[4];
                a[0] = fp8x2_bf16x2((uint32_t)Vs[tk][d0] | ((uint32_t)Vs[tk + 1][d0] << 8));
                a[1] = fp8x2_bf16x2((uint32_t)Vs[tk][d0 + 8] | ((uint32_t)Vs[tk + 1][d0 + 8] << 8));
                a[2] = fp8x2_bf16x2((uint32_t)Vs[tk + 8][d0] | ((uint32_t)Vs[tk + 9][d0] << 8));
                a[3] = fp8x2_bf16x2((uint32_t)Vs[tk + 8][d0 + 8] | ((uint32_t)Vs[tk + 9][d0 + 8] << 8));
                mma_bf16(acc[mi], a, bh0, bh1);
                mma_bf16(acc[mi], a, bl0, bl1);
            }
        }
        __syncthreads();
    }
    for (int mi = 0; mi < 4; mi++) {
        for (int c = 0; c < 4; c++) {
            int d = (warp * 4 + mi) * 16 + g + (c >> 1) * 8;
            int h = (c & 1) ? h1 : h0;
            float L = l_run[h];
            float o = L > 0.f ? acc[mi][c] / L : 0.f;
            float ob = rbf(o);
            size_t idx = ((size_t)t * NQ + kh * GQA + h) * HD + d;
            float gg = b2f(gate[idx]);
            float sg = rbf(1.0f / (1.0f + expf(-gg)));
            out[idx] = __float2bfloat16_rn(ob * sg);
        }
    }
}

// Batched block copy (promotion RAM -> VRAM): jobs[2i] = source (zero-copy device pointer), jobs[2i+1] = dest.
// One launch per batch instead of one cudaMemcpyAsync per block (host API cost dominated decode steps).
__global__ void __launch_bounds__(256) copy_blocks_kernel(const unsigned long long* __restrict__ jobs, int bytes) {
    const uint4* src = reinterpret_cast<const uint4*>(jobs[2 * blockIdx.x]);
    uint4* dst = reinterpret_cast<uint4*>(jobs[2 * blockIdx.x + 1]);
    for (int i = threadIdx.x; i < bytes / 16; i += 256) dst[i] = src[i];
}

// extern "C" launchers
// ------------------------------------------------------------------------------------------------
extern "C" {

int moe_kv_linear(const void* W, const float* S, int rows, int cols, int fp8, const void* X, int T, void* Y, int ldy,
                  cudaStream_t st) {
    if (rows % 64 != 0 || cols % 512 != 0) return 1;
    const bf16* x = (const bf16*)X;
    bf16* y = (bf16*)Y;
    if (T <= GEMV_MAXT) {
        int blocks = (rows * 32 + 255) / 256;
        if (fp8) gemv_kernel<true><<<blocks, 256, 0, st>>>((const uint8_t*)W, S, rows, cols, x, T, y, ldy);
        else gemv_kernel<false><<<blocks, 256, 0, st>>>((const uint8_t*)W, S, rows, cols, x, T, y, ldy);
    } else {
        dim3 grid(rows / GBM, (T + GBN - 1) / GBN);
        if (fp8) gemm_kernel<true><<<grid, 128, 0, st>>>((const uint8_t*)W, S, rows, cols, x, T, y, ldy);
        else gemm_kernel<false><<<grid, 128, 0, st>>>((const uint8_t*)W, S, rows, cols, x, T, y, ldy);
    }
    return (int)cudaGetLastError();
}

int moe_kv_post(const void* proj, int T, int pos0, const float* inv_freq, float mscale, const void* qnw, const void* knw,
                const void* iqnw, float eps, void* q_out, void* gate_out, float* qidx_out,
                const unsigned long long* table, void* ring, int ring_mask, const int* rpos, cudaStream_t st) {
    post_kernel<<<T, 256, 0, st>>>((const bf16*)proj, PROJ_W, pos0, inv_freq, mscale, (const bf16*)qnw, (const bf16*)knw,
                                   (const bf16*)iqnw, eps, (bf16*)q_out, (bf16*)gate_out, qidx_out, table, (bf16*)ring,
                                   ring_mask, rpos);
    return (int)cudaGetLastError();
}

int moe_kv_compress(const void* ring, int ring_mask, int g0, int n, const float* inv_freq, float mscale, const void* iknw,
                    float eps, void* keys8, float* kscale, void* keys16, int fp8, const int* gpos, cudaStream_t st) {
    if (n <= 0) return 0;
    compress_kernel<<<n, 128, 0, st>>>((const bf16*)ring, ring_mask, g0, inv_freq, mscale, (const bf16*)iknw, eps,
                                       (uint8_t*)keys8, kscale, (bf16*)keys16, fp8, gpos);
    return (int)cudaGetLastError();
}

struct MoeKvSelectWs {
    int* mode;        // [Tq]
    float* thr;       // [Tq]
    int* cand_cnt;    // [Tq]
    int* cand_idx;    // [Tq*CAP]
    float* cand_sc;   // [Tq*CAP]
    void* rowstate;   // [Tq] RowState (32 B each)
    unsigned int* ghist;  // [Tq*4096]
    float* scratch;   // [Tq*Gstride]
    int Gstride;
};

// FP8-scan + bf16-rerank (fp8 == 3): replace the FP8 candidate scores by exact bf16 scores before the exact
// top-512. grid (CAP/128, Tq), block 128.
__global__ void __launch_bounds__(128) idx_rescore_kernel(const float* __restrict__ qidx, const bf16* __restrict__ k16,
                                                         const int* __restrict__ mode, const int* __restrict__ cand_cnt,
                                                         const int* __restrict__ cand_idx, float* cand_sc) {
    __shared__ float q[IH * ID];
    const int r = blockIdx.y;
    if (mode[r] != 1) return;
    const int n = min(cand_cnt[r], CAP);
    const int i = blockIdx.x * 128 + threadIdx.x;
    if (blockIdx.x * 128 >= n) return;
    for (int j = threadIdx.x; j < IH * ID; j += 128) q[j] = qidx[(size_t)r * IH * ID + j];
    __syncthreads();
    if (i >= n) return;
    IdxKeys K;
    K.k8 = nullptr; K.ks = nullptr; K.k16 = k16; K.fp8 = 0; K.q4 = 0;
    cand_sc[(size_t)r * CAP + i] = score_global(q, K, cand_idx[(size_t)r * CAP + i]);
}

// Select top-512 groups for Tq (<= 8) consecutive query rows starting at absolute position rowpos0.
// fp8: 0 bf16 keys, 1 FP8 keys, 2 q4 keys, 3 FP8 scan of keys8/kscale + bf16 rescore of the candidates with keys16
// (the fallback path, rare, scores with bf16).
int moe_kv_select(const float* qidx, int Tq, int rowpos0, const void* keys8, const float* kscale, const void* keys16, int fp8,
                  const int* sref, const int* sref_cnt, const MoeKvSelectWs* ws, int* sel, int* sel_cnt, int fallback,
                  cudaStream_t st) {
    // C++11 magic static: thread-safe one-time init (several engines / test threads may call concurrently)
    static const bool attr = [] {
        cudaFuncSetAttribute(idx_select_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 3 * CAP * 4 + SELW * 4 + 256 * 4);
        cudaFuncSetAttribute(idx_score_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 8 * IH * ID * 4 + 128 * 65 * 4);
        return true;
    }();
    (void)attr;
    if (Tq < 1 || Tq > 8) return 1;
    IdxKeys K;
    K.k8 = (const uint8_t*)keys8; K.ks = kscale; K.k16 = (const bf16*)keys16; K.fp8 = fp8 == 1 || fp8 == 3; K.q4 = fp8 == 2;
    const bool rerank = fp8 == 3;
    if (rerank && !keys16) return 2;
    RowState* rs = (RowState*)ws->rowstate;
    int Gmax = vis_of(rowpos0, Tq - 1);
    idx_thresh_kernel<<<Tq, 512, 0, st>>>(qidx, rowpos0, K, sref, sref_cnt, ws->mode, ws->thr, ws->cand_cnt, rs, ws->ghist);
    if (Gmax > SELW) {
        size_t smem = (size_t)Tq * IH * ID * 4 + 128 * 65 * 4;
        idx_score_kernel<<<(Gmax + 127) / 128, 128, smem, st>>>(qidx, rowpos0, Tq, Gmax, K, ws->mode, ws->thr, ws->cand_cnt,
                                                                 ws->cand_idx, ws->cand_sc);
        if (rerank) {
            idx_rescore_kernel<<<dim3(CAP / 128, Tq), 128, 0, st>>>(qidx, K.k16, ws->mode, ws->cand_cnt, ws->cand_idx,
                                                                   ws->cand_sc);
        }
    }
    if (rerank) K.fp8 = 0;  // fallback: exact bf16
    size_t ssm = 3 * CAP * 4 + SELW * 4 + 256 * 4;
    idx_select_kernel<<<Tq, 1024, ssm, st>>>(1, rowpos0, ws->mode, ws->cand_cnt, ws->cand_idx, ws->cand_sc, sel, sel_cnt);
    if (fallback && Gmax > SELW) {
        dim3 g1((Gmax + 127) / 128, Tq);
        idx_fb_score_kernel<<<g1, 128, 0, st>>>(qidx, rowpos0, ws->Gstride, K, ws->mode, ws->scratch);
        for (int round = 0; round < 3; round++) {
            dim3 g2((Gmax + 2047) / 2048, Tq);
            idx_fb_hist_kernel<<<g2, 256, 0, st>>>(round, rowpos0, ws->Gstride, ws->mode, rs, ws->scratch, ws->ghist);
            idx_fb_pick_kernel<<<Tq, 256, 0, st>>>(round, ws->mode, rs, ws->ghist, ws->cand_cnt);
        }
        dim3 g3((Gmax + 255) / 256, Tq);
        idx_fb_gather_kernel<<<g3, 256, 0, st>>>(rowpos0, ws->Gstride, ws->mode, rs, ws->scratch, ws->cand_cnt, ws->cand_idx,
                                                 ws->cand_sc);
        idx_select_kernel<<<Tq, 1024, ssm, st>>>(2, rowpos0, ws->mode, ws->cand_cnt, ws->cand_idx, ws->cand_sc, sel, sel_cnt);
        idx_fb_ordered_kernel<<<Tq, 1024, 0, st>>>(rowpos0, ws->Gstride, ws->mode, rs, ws->scratch, sel, sel_cnt);
    }
    return (int)cudaGetLastError();
}

int moe_kv_attention(const void* q, const int* sel, const int* sel_cnt, int T, int pos0, const unsigned long long* table,
                     float scale, int nsplit, const void* gate, void* out, float* pm, float* pl, float* pacc,
                     cudaStream_t st) {
    dim3 grid(T, NKV, nsplit);
    attn_kernel<<<grid, 256, 0, st>>>((const bf16*)q, sel, sel_cnt, pos0, table, scale, nsplit, (const bf16*)gate,
                                      (bf16*)out, pm, pl, pacc);
    if (nsplit > 1) {
        dim3 g2(T, NQ);
        attn_combine_kernel<<<g2, 256, 0, st>>>(nsplit, pm, pl, pacc, (const bf16*)gate, (bf16*)out);
    }
    return (int)cudaGetLastError();
}

// Stage the pinned-RAM blocks touched by rows [0, T) of `sel` into `stage` (cap blocks); writes the
// chunk-local table `local[0..nblocks)`. `mark` (nblocks bytes) and `count` are scratch.
int moe_kv_stage(const int* sel, const int* sel_cnt, int T, const unsigned long long* table, int nblocks, unsigned long long hot_lo,
                 unsigned long long hot_hi, void* stage, int cap, unsigned long long* local, unsigned char* mark, int* count,
                 unsigned long long* src, int copy_ctas, cudaStream_t st) {
    cudaMemsetAsync(mark, 0, nblocks, st);
    cudaMemsetAsync(count, 0, 4, st);
    stage_mark_kernel<<<T, 256, 0, st>>>(sel, sel_cnt, mark);
    stage_assign_kernel<<<(nblocks + 255) / 256, 256, 0, st>>>(nblocks, mark, table, local, hot_lo, hot_hi, (unsigned long long)stage, cap,
                                                              count, src);
    stage_copy_kernel<<<copy_ctas, 256, 0, st>>>(count, cap, src, (unsigned char*)stage);
    return (int)cudaGetLastError();
}

int moe_kv_hot_bytes() { return HOT_BYTES; }

// Whole-chunk selection (T rows, T <= chunk). Rows left in mode 2 must be redone by moe_kv_select.
int moe_kv_select_chunk(const float* qidx, int T, int rowpos0, const void* keys8, const float* kscale, const void* keys16,
                        int fp8, int* mode, float* thr, int* cand_cnt, int* cand_idx, float* cand_sc, float* dense, int* sel,
                        int* sel_cnt, cudaStream_t st) {
    static const bool attr = [] {
        cudaFuncSetAttribute(idx_select_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 3 * CAP * 4 + SELW * 4 + 256 * 4);
        return true;
    }();
    (void)attr;
    if (T < 1) return 1;
    IdxKeys K;
    K.k8 = (const uint8_t*)keys8; K.ks = kscale; K.k16 = (const bf16*)keys16; K.fp8 = fp8 == 1; K.q4 = fp8 == 2;
    pidx_prep_kernel<<<(T + 127) / 128, 128, 0, st>>>(T, rowpos0, mode, thr, cand_cnt);
    int Gmax = vis_of(rowpos0, T - 1);
    int rts = (T + PRT - 1) / PRT;
    if (Gmax > CAP) {
        int ns = max(1, min(PS / PGT, (34 * 6 + rts - 1) / rts));
        pidx_mma_kernel<<<dim3(rts, ns), 256, 0, st>>>(qidx, rowpos0, T, K, mode, thr, cand_cnt, cand_idx, cand_sc, 1, dense);
        pidx_thr_kernel<<<T, 256, 0, st>>>(rowpos0, dense, mode, thr);
    }
    if (Gmax > SELW) {
        int ntiles = (Gmax + PGT - 1) / PGT;
        int ns = max(1, min(ntiles, (34 * 6 + rts - 1) / rts));
        pidx_mma_kernel<<<dim3(rts, ns), 256, 0, st>>>(qidx, rowpos0, T, K, mode, thr, cand_cnt, cand_idx, cand_sc, 0, nullptr);
    }
    size_t ssm = 3 * CAP * 4 + SELW * 4 + 256 * 4;
    idx_select_kernel<<<T, 1024, ssm, st>>>(1, rowpos0, mode, cand_cnt, cand_idx, cand_sc, sel, sel_cnt);
    return (int)cudaGetLastError();
}

int moe_kv_attention_mma(const void* q, const int* sel, const int* sel_cnt, int T, int pos0, const unsigned long long* table,
                         float scale, const void* gate, void* out, const unsigned long long* glocal, cudaStream_t st) {
    dim3 grid(T, NKV);
    attn_mma_kernel<<<grid, 128, 0, st>>>((const bf16*)q, sel, sel_cnt, pos0, table, scale, (const bf16*)gate, (bf16*)out, glocal);
    return (int)cudaGetLastError();
}

int moe_kv_gstage(const int* sel, const int* sel_cnt, int T, const unsigned long long* table, int ngroups, unsigned long long hot_lo,
                  unsigned long long hot_hi, void* stage, int cap, unsigned long long* glocal, unsigned char* mark, int* count,
                  unsigned long long* src, int copy_ctas, cudaStream_t st) {
    cudaMemsetAsync(mark, 0, (size_t)ngroups, st);
    cudaMemsetAsync(count, 0, 4, st);
    gstage_mark_kernel<<<T, 256, 0, st>>>(sel, sel_cnt, mark);
    gstage_assign_kernel<<<(ngroups + 255) / 256, 256, 0, st>>>(ngroups, mark, table, glocal, hot_lo, hot_hi,
                                                                (unsigned long long)stage, cap, count, src);
    gstage_copy_kernel<<<copy_ctas, 256, 0, st>>>(count, cap, src, (unsigned char*)stage);
    return (int)cudaGetLastError();
}

int moe_kv_copy_blocks(const unsigned long long* jobs, int n, int bytes, cudaStream_t st) {
    if (n <= 0) return 0;
    copy_blocks_kernel<<<n, 256, 0, st>>>(jobs, bytes);
    return (int)cudaGetLastError();
}
int moe_kv_cap() { return CAP; }

// Decode epilogue (round 2c): sref <- selection of the last row (warm start of the next step) and an optional
// zero-copy copy into pinned host memory (promotion statistics). One launch instead of 4 memcpys (WDDM
// switches kernel <-> copy cost ~20 us each). n = SELW ints + 1 count.
__global__ void sel_save_kernel(const int* __restrict__ sel, const int* __restrict__ cnt, int* sref, int* stat, int selw) {
    for (int i = threadIdx.x; i <= selw; i += blockDim.x) {
        int v = i < selw ? sel[i] : cnt[0];
        sref[i] = v;
        if (stat) stat[i] = v;
    }
}
int moe_kv_sel_save(const int* sel, const int* cnt, int* sref, int* stat, int selw, cudaStream_t st) {
    sel_save_kernel<<<1, 512, 0, st>>>(sel, cnt, sref, stat, selw);
    return (int)cudaGetLastError();
}
// block-table update from pinned host memory (UVA) instead of a pageable memcpy (WDDM copy switch)
__global__ void copy_u64_kernel(unsigned long long* dst, const unsigned long long* src, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) dst[i] = src[i];
}
int moe_kv_copy_u64(unsigned long long* dst, const unsigned long long* src, int n, cudaStream_t st) {
    if (n <= 0) return 0;
    int b = (n + 255) / 256;
    copy_u64_kernel<<<b < 64 ? b : 64, 256, 0, st>>>(dst, src, n);
    return (int)cudaGetLastError();
}
// sparse block-table update: pairs[2i] = index, pairs[2i+1] = value (round 2e)
__global__ void scatter_u64_kernel(unsigned long long* dst, const unsigned long long* pairs, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) dst[pairs[2 * i]] = pairs[2 * i + 1];
}
int moe_kv_scatter_u64(unsigned long long* dst, const unsigned long long* pairs, int n, cudaStream_t st) {
    if (n <= 0) return 0;
    int b = (n + 255) / 256;
    scatter_u64_kernel<<<b < 64 ? b : 64, 256, 0, st>>>(dst, pairs, n);
    return (int)cudaGetLastError();
}
// zero the warm-start count (deferred truncate reset, no host sync)
__global__ void sref_reset_kernel(int* cnt) { *cnt = 0; }
int moe_kv_sref_reset(int* cnt, cudaStream_t st) {
    sref_reset_kernel<<<1, 1, 0, st>>>(cnt);
    return (int)cudaGetLastError();
}
// bf16 compressed indexer keys -> FP8 + per-group scale, bit-identical to compress_kernel's FP8 branch
// (its y is bf16-exact, so quantizing the stored bf16 key gives the same bytes). Shadow-FP8 study.
__global__ void __launch_bounds__(128) idx16_to_fp8_kernel(const bf16* __restrict__ k16, int g0, uint8_t* keys8, float* kscale) {
    int g = g0 + blockIdx.x;
    int d = threadIdx.x;
    __shared__ float red[4];
    float y = b2f(k16[(size_t)g * ID + d]);
    float a = warp_max(fabsf(y));
    if ((d & 31) == 0) red[d >> 5] = a;
    __syncthreads();
    a = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
    float sc = a > 0.f ? a / 448.0f : 1.0f;
    keys8[(size_t)g * ID + d] = f32_to_fp8(y / sc);
    if (d == 0) kscale[g] = sc;
}
int moe_kv_idx16_to_fp8(const void* k16, int g0, int n, void* keys8, float* kscale, cudaStream_t st) {
    if (n <= 0) return 0;
    idx16_to_fp8_kernel<<<n, 128, 0, st>>>((const bf16*)k16, g0, (uint8_t*)keys8, kscale);
    return (int)cudaGetLastError();
}
}
