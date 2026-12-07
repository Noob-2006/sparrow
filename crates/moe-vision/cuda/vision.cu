// moe-vision CUDA kernels: BF16 tensor-core GEMM with fused epilogues, LayerNorm, 2-D vision RoPE,
// learned position-embedding interpolation, and a flash-attention kernel over block-diagonal segments
// (cu_seqlens) for head_dim 72. All exported symbols are prefixed moe_vision_.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <stdint.h>

using namespace nvcuda;
typedef __nv_bfloat16 bf16;

// ───────────────────────────── GEMM: C[M,N] = A[M,K] · W[N,K]^T + bias ─────────────────────────────
enum { EPI_BF16 = 0, EPI_GELU_TANH = 1, EPI_GELU_ERF = 2, EPI_F32 = 3, EPI_F32_ADD = 4 };

#define GM_BM 128
#define GM_BN 128
#define GM_BK 32
#define GM_LD (GM_BK + 8)
#define GM_STAGES 3
#define GM_THREADS 256
#define GM_STAGE_ELEMS ((GM_BM + GM_BN) * GM_LD)

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool pred) {
    unsigned s = (unsigned)__cvta_generic_to_shared(smem);
    int n = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(n));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

__device__ __forceinline__ float gelu_tanh(float x) {
    const float k0 = 0.7978845608028654f, k1 = 0.044715f;
    return 0.5f * x * (1.f + tanhf(k0 * (x + k1 * x * x * x)));
}
__device__ __forceinline__ float gelu_erf(float x) { return 0.5f * x * (1.f + erff(x * 0.7071067811865476f)); }

__global__ void __launch_bounds__(GM_THREADS) gemm_bf16_kernel(const bf16* __restrict__ A, int lda, const bf16* __restrict__ W,
                                                               int ldw, const bf16* __restrict__ bias, void* __restrict__ C,
                                                               int ldc, int M, int N, int K, int epi) {
    extern __shared__ __align__(128) unsigned char gm_smem[];
    bf16* sm = reinterpret_cast<bf16*>(gm_smem);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int m0 = blockIdx.y * GM_BM, n0 = blockIdx.x * GM_BN;
    const int wm = warp >> 2, wn = warp & 3;  // 2 x 4 warps, warp tile 64 x 32
    const int KT = (K + GM_BK - 1) / GM_BK;

    auto load_tile = [&](int kt, int stage) {
        bf16* as = sm + stage * GM_STAGE_ELEMS;
        bf16* bs = as + GM_BM * GM_LD;
        const int k0 = kt * GM_BK;
#pragma unroll
        for (int i = 0; i < 2; i++) {
            int c = tid + i * GM_THREADS;  // 512 chunks of 8 per operand
            int r = c >> 2, kc = (c & 3) * 8;
            int gk = k0 + kc;
            {
                int gr = m0 + r;
                bool ok = gr < M && gk < K;
                const bf16* src = ok ? A + (size_t)gr * lda + gk : A;
                cp_async16(as + r * GM_LD + kc, src, ok);
            }
            {
                int gr = n0 + r;
                bool ok = gr < N && gk < K;
                const bf16* src = ok ? W + (size_t)gr * ldw + gk : W;
                cp_async16(bs + r * GM_LD + kc, src, ok);
            }
        }
    };

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4][2];
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 2; j++) wmma::fill_fragment(acc[i][j], 0.f);

#pragma unroll
    for (int s = 0; s < GM_STAGES - 1; s++) {
        if (s < KT) load_tile(s, s);
        cp_async_commit();
    }
    for (int kt = 0; kt < KT; kt++) {
        int nk = kt + GM_STAGES - 1;
        if (nk < KT) load_tile(nk, nk % GM_STAGES);
        cp_async_commit();
        cp_async_wait<GM_STAGES - 1>();
        __syncthreads();
        const bf16* as = sm + (kt % GM_STAGES) * GM_STAGE_ELEMS;
        const bf16* bs = as + GM_BM * GM_LD;
#pragma unroll
        for (int kk = 0; kk < GM_BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> af[4];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::col_major> bfr[2];
#pragma unroll
            for (int i = 0; i < 4; i++) wmma::load_matrix_sync(af[i], as + (wm * 64 + i * 16) * GM_LD + kk, GM_LD);
#pragma unroll
            for (int j = 0; j < 2; j++) wmma::load_matrix_sync(bfr[j], bs + (wn * 32 + j * 16) * GM_LD + kk, GM_LD);
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int j = 0; j < 2; j++) wmma::mma_sync(acc[i][j], af[i], bfr[j], acc[i][j]);
        }
        __syncthreads();
    }
    cp_async_wait<0>();
    __syncthreads();

    // epilogue through a per-warp 16x16 f32 scratch
    float* scratch = reinterpret_cast<float*>(gm_smem) + warp * 256;
    const int er = lane >> 1, ec = (lane & 1) * 8;
#pragma unroll
    for (int i = 0; i < 4; i++) {
#pragma unroll
        for (int j = 0; j < 2; j++) {
            wmma::store_matrix_sync(scratch, acc[i][j], 16, wmma::mem_row_major);
            __syncwarp();
            int gr = m0 + wm * 64 + i * 16 + er;
            int gc = n0 + wn * 32 + j * 16 + ec;
            if (gr < M && gc < N) {
                float v[8];
#pragma unroll
                for (int e = 0; e < 8; e++) v[e] = scratch[er * 16 + ec + e];
                if (bias) {
                    uint4 bb = *reinterpret_cast<const uint4*>(bias + gc);
                    const bf16* b8 = reinterpret_cast<const bf16*>(&bb);
#pragma unroll
                    for (int e = 0; e < 8; e++) v[e] += __bfloat162float(b8[e]);
                }
                if (epi == EPI_F32 || epi == EPI_F32_ADD) {
                    float* c = reinterpret_cast<float*>(C) + (size_t)gr * ldc + gc;
                    float4* c4 = reinterpret_cast<float4*>(c);
                    if (epi == EPI_F32_ADD) {
                        float4 o0 = c4[0], o1 = c4[1];
                        v[0] += o0.x; v[1] += o0.y; v[2] += o0.z; v[3] += o0.w;
                        v[4] += o1.x; v[5] += o1.y; v[6] += o1.z; v[7] += o1.w;
                    }
                    c4[0] = make_float4(v[0], v[1], v[2], v[3]);
                    c4[1] = make_float4(v[4], v[5], v[6], v[7]);
                } else {
                    if (epi == EPI_GELU_TANH) {
#pragma unroll
                        for (int e = 0; e < 8; e++) v[e] = gelu_tanh(v[e]);
                    } else if (epi == EPI_GELU_ERF) {
#pragma unroll
                        for (int e = 0; e < 8; e++) v[e] = gelu_erf(v[e]);
                    }
                    uint4 o;
                    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&o);
#pragma unroll
                    for (int e = 0; e < 4; e++) o2[e] = __floats2bfloat162_rn(v[2 * e], v[2 * e + 1]);
                    *reinterpret_cast<uint4*>(reinterpret_cast<bf16*>(C) + (size_t)gr * ldc + gc) = o;
                }
            }
            __syncwarp();
        }
    }
}

extern "C" int moe_vision_gemm_bf16(const void* A, int lda, const void* W, int ldw, const void* bias, void* C, int ldc, int M,
                                    int N, int K, int epi, cudaStream_t s) {
    static bool attr = false;
    const int smem = GM_STAGES * GM_STAGE_ELEMS * (int)sizeof(bf16);
    if (!attr) {
        cudaFuncSetAttribute(gemm_bf16_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        attr = true;
    }
    if (M <= 0 || N <= 0) return 0;
    if ((N % 8) || (K % 8) || (lda % 8) || (ldw % 8) || (ldc % 8)) return 1;
    dim3 grid((N + GM_BN - 1) / GM_BN, (M + GM_BM - 1) / GM_BM);
    gemm_bf16_kernel<<<grid, GM_THREADS, smem, s>>>((const bf16*)A, lda, (const bf16*)W, ldw, (const bf16*)bias, C, ldc, M, N, K, epi);
    return 0;
}

// ───────────────────────────── LayerNorm: f32 in -> bf16 out ─────────────────────────────
// one warp per row, dim <= 32 * LN_MAX
#define LN_MAX 48
__global__ void layernorm_kernel(const float* __restrict__ x, const bf16* __restrict__ w, const bf16* __restrict__ b,
                                 bf16* __restrict__ y, int rows, int dim, float eps) {
    int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= rows) return;
    const float* xr = x + (size_t)row * dim;
    float v[LN_MAX];
    float s = 0.f;
    int n = 0;
    for (int i = lane; i < dim; i += 32, n++) {
        v[n] = xr[i];
        s += v[n];
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
    float mean = s / dim;
    float q = 0.f;
    for (int k = 0; k < n; k++) {
        float d = v[k] - mean;
        q += d * d;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(0xffffffff, q, o);
    float rstd = rsqrtf(q / dim + eps);
    bf16* yr = y + (size_t)row * dim;
    n = 0;
    for (int i = lane; i < dim; i += 32, n++)
        yr[i] = __float2bfloat16((v[n] - mean) * rstd * __bfloat162float(w[i]) + __bfloat162float(b[i]));
}

extern "C" int moe_vision_layernorm(const float* x, const void* w, const void* b, void* y, int rows, int dim, float eps,
                                    cudaStream_t s) {
    if (dim > 32 * LN_MAX) return 1;
    if (rows <= 0) return 0;
    layernorm_kernel<<<(rows + 3) / 4, 128, 0, s>>>(x, (const bf16*)w, (const bf16*)b, (bf16*)y, rows, dim, eps);
    return 0;
}

// ───────────────────────────── 2-D vision RoPE + conversion to fp16 ─────────────────────────────
// in: f32 qkv [n, 3*heads*head_dim] (q | k | v); out: fp16 same layout, q and k rotated:
// x[d], x[d+half] with cos[d], sin[d] (cos/sin: [n, half], half = head_dim/2). fp16 (10-bit mantissa) keeps
// the attention inputs 8x more precise than bf16; values are saturated to the fp16 range.
__device__ __forceinline__ __half sat_half(float x) { return __float2half_rn(fminf(fmaxf(x, -65504.f), 65504.f)); }
__global__ void rope_kernel(const float* __restrict__ qkv, __half* __restrict__ out, const float* __restrict__ cs,
                            const float* __restrict__ sn, int heads, int head_dim) {
    int tok = blockIdx.x;
    int half_d = head_dim / 2, hid = heads * head_dim;
    const float* x = qkv + (size_t)tok * 3 * hid;
    __half* y = out + (size_t)tok * 3 * hid;
    for (int i = threadIdx.x; i < 2 * heads * half_d; i += blockDim.x) {
        int which = i / (heads * half_d);
        int r = i % (heads * half_d);
        int h = r / half_d, d = r % half_d;
        int base = which * hid + h * head_dim;
        float c = cs[(size_t)tok * half_d + d], s = sn[(size_t)tok * half_d + d];
        float x1 = x[base + d], x2 = x[base + d + half_d];
        y[base + d] = sat_half(x1 * c - x2 * s);
        y[base + d + half_d] = sat_half(x2 * c + x1 * s);
    }
    for (int i = threadIdx.x; i < hid; i += blockDim.x) y[2 * hid + i] = sat_half(x[2 * hid + i]);
}

extern "C" int moe_vision_rope(const float* qkv, void* out, const float* cos, const float* sin, int n, int heads, int head_dim,
                               cudaStream_t s) {
    if (n <= 0) return 0;
    rope_kernel<<<n, 256, 0, s>>>(qkv, (__half*)out, cos, sin, heads, head_dim);
    return 0;
}

// ───────────────────────────── position embedding: resid[p] += sum_k w[p,k] * table[idx[p,k]] ─────────────────────────────
__global__ void pos_add_kernel(float* __restrict__ resid, const bf16* __restrict__ table, const int* __restrict__ idx,
                               const float* __restrict__ wts, int dim) {
    int p = blockIdx.x;
    int i0 = idx[p * 4], i1 = idx[p * 4 + 1], i2 = idx[p * 4 + 2], i3 = idx[p * 4 + 3];
    float w0 = wts[p * 4], w1 = wts[p * 4 + 1], w2 = wts[p * 4 + 2], w3 = wts[p * 4 + 3];
    for (int c = threadIdx.x; c < dim; c += blockDim.x) {
        float v = __bfloat162float(table[(size_t)i0 * dim + c]) * w0 + __bfloat162float(table[(size_t)i1 * dim + c]) * w1 +
                  __bfloat162float(table[(size_t)i2 * dim + c]) * w2 + __bfloat162float(table[(size_t)i3 * dim + c]) * w3;
        resid[(size_t)p * dim + c] += v;
    }
}

extern "C" int moe_vision_pos_add(float* resid, const void* table, const int* idx, const float* wts, int n, int dim, cudaStream_t s) {
    if (n <= 0) return 0;
    pos_add_kernel<<<n, 256, 0, s>>>(resid, (const bf16*)table, idx, wts, dim);
    return 0;
}

// ───────────────────────────── flash attention, head_dim 72 (padded to 80), block-diagonal segments ─────────────────────────────
#define AT_BQ 64
#define AT_BK 64
#define AT_HD 72
#define AT_HDP 80
#define AT_KLD (AT_HDP + 8)
#define AT_VLD (AT_BK + 8)

__device__ __forceinline__ void mma_f16(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack_f16(float lo, float hi) {
    __half2 v = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&v);
}
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&v);
}

// tiles[i] = (q0, q1, k0, k1): queries [q0,q1) attend to keys [k0,k1) (their segment).
// fp16 q at qkv[t*ld + h*72], k at +k_off, v at +v_off; bf16 out[t*ldo + h*72].
__global__ void __launch_bounds__(128) attn_kernel(const __half* __restrict__ qkv, bf16* __restrict__ out, const int4* __restrict__ tiles,
                                                   int ld, int k_off, int v_off, int ldo, float scale_log2) {
    __shared__ __align__(16) __half Qs[AT_BQ][AT_KLD];
    __shared__ __align__(16) __half Ks[AT_BK][AT_KLD];
    __shared__ __align__(16) __half Vt[AT_HDP][AT_VLD];
    const int4 ti = tiles[blockIdx.x];
    const int head = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const __half zero = __float2half(0.f);

    // Q tile (dims 72..79 zero), V^T padding rows zero
    for (int c = tid; c < AT_BQ * 10; c += 128) {
        int r = c / 10, ch = c % 10;
        uint4 val = make_uint4(0, 0, 0, 0);
        int q = ti.x + r;
        if (ch < 9 && q < ti.y) val = *reinterpret_cast<const uint4*>(qkv + (size_t)q * ld + head * AT_HD + ch * 8);
        *reinterpret_cast<uint4*>(&Qs[r][ch * 8]) = val;
    }
    for (int c = tid; c < (AT_HDP - AT_HD) * AT_BK; c += 128) Vt[AT_HD + c / AT_BK][c % AT_BK] = zero;
    __syncthreads();
    uint32_t qa[5][4];
#pragma unroll
    for (int kk = 0; kk < 5; kk++) {
        const int r0 = warp * 16 + g;
        qa[kk][0] = *reinterpret_cast<const uint32_t*>(&Qs[r0][kk * 16 + 2 * t]);
        qa[kk][1] = *reinterpret_cast<const uint32_t*>(&Qs[r0 + 8][kk * 16 + 2 * t]);
        qa[kk][2] = *reinterpret_cast<const uint32_t*>(&Qs[r0][kk * 16 + 2 * t + 8]);
        qa[kk][3] = *reinterpret_cast<const uint32_t*>(&Qs[r0 + 8][kk * 16 + 2 * t + 8]);
    }
    float o[10][4];
#pragma unroll
    for (int d = 0; d < 10; d++) o[d][0] = o[d][1] = o[d][2] = o[d][3] = 0.f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;

    for (int kt = ti.z; kt < ti.w; kt += AT_BK) {
        __syncthreads();
        for (int c = tid; c < AT_BK * 10; c += 128) {
            int r = c / 10, ch = c % 10;
            int key = kt + r;
            uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            if (ch < 9 && key < ti.w) {
                const __half* base = qkv + (size_t)key * ld + head * AT_HD + ch * 8;
                kv = *reinterpret_cast<const uint4*>(base + k_off);
                vv = *reinterpret_cast<const uint4*>(base + v_off);
            }
            *reinterpret_cast<uint4*>(&Ks[r][ch * 8]) = kv;
            if (ch < 9) {
                const __half* v8 = reinterpret_cast<const __half*>(&vv);
#pragma unroll
                for (int e = 0; e < 8; e++) Vt[ch * 8 + e][r] = v8[e];
            }
        }
        __syncthreads();
        float s[8][4];
#pragma unroll
        for (int j = 0; j < 8; j++) {
            s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
#pragma unroll
            for (int kk = 0; kk < 5; kk++) {
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&Ks[j * 8 + g][kk * 16 + 2 * t]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&Ks[j * 8 + g][kk * 16 + 2 * t + 8]);
                mma_f16(s[j], qa[kk], b0, b1);
            }
        }
        float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            int key = kt + j * 8 + 2 * t;
            bool v0 = key < ti.w, v1 = key + 1 < ti.w;
            s[j][0] = v0 ? s[j][0] * scale_log2 : -INFINITY;
            s[j][1] = v1 ? s[j][1] * scale_log2 : -INFINITY;
            s[j][2] = v0 ? s[j][2] * scale_log2 : -INFINITY;
            s[j][3] = v1 ? s[j][3] * scale_log2 : -INFINITY;
            mx0 = fmaxf(mx0, fmaxf(s[j][0], s[j][1]));
            mx1 = fmaxf(mx1, fmaxf(s[j][2], s[j][3]));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
        float nm0 = fmaxf(m0, mx0), nm1 = fmaxf(m1, mx1);
        float a0 = exp2f(m0 - nm0), a1 = exp2f(m1 - nm1);
        m0 = nm0;
        m1 = nm1;
        float ps0 = 0.f, ps1 = 0.f;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            s[j][0] = exp2f(s[j][0] - nm0);
            s[j][1] = exp2f(s[j][1] - nm0);
            s[j][2] = exp2f(s[j][2] - nm1);
            s[j][3] = exp2f(s[j][3] - nm1);
            ps0 += s[j][0] + s[j][1];
            ps1 += s[j][2] + s[j][3];
        }
        l0 = l0 * a0 + ps0;
        l1 = l1 * a1 + ps1;
#pragma unroll
        for (int d = 0; d < 10; d++) {
            o[d][0] *= a0;
            o[d][1] *= a0;
            o[d][2] *= a1;
            o[d][3] *= a1;
        }
        uint32_t pa[4][4];
#pragma unroll
        for (int m = 0; m < 4; m++) {
            pa[m][0] = pack_f16(s[2 * m][0], s[2 * m][1]);
            pa[m][1] = pack_f16(s[2 * m][2], s[2 * m][3]);
            pa[m][2] = pack_f16(s[2 * m + 1][0], s[2 * m + 1][1]);
            pa[m][3] = pack_f16(s[2 * m + 1][2], s[2 * m + 1][3]);
        }
#pragma unroll
        for (int d = 0; d < 10; d++) {
#pragma unroll
            for (int m = 0; m < 4; m++) {
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&Vt[d * 8 + g][m * 16 + 2 * t]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&Vt[d * 8 + g][m * 16 + 2 * t + 8]);
                mma_f16(o[d], pa[m], b0, b1);
            }
        }
    }
    l0 += __shfl_xor_sync(0xffffffff, l0, 1);
    l0 += __shfl_xor_sync(0xffffffff, l0, 2);
    l1 += __shfl_xor_sync(0xffffffff, l1, 1);
    l1 += __shfl_xor_sync(0xffffffff, l1, 2);
    float i0 = 1.f / l0, i1 = 1.f / l1;
    int q0 = ti.x + warp * 16 + g, q1 = q0 + 8;
#pragma unroll
    for (int d = 0; d < 9; d++) {
        int dim = d * 8 + 2 * t;
        if (q0 < ti.y) *reinterpret_cast<uint32_t*>(out + (size_t)q0 * ldo + head * AT_HD + dim) = pack_bf16(o[d][0] * i0, o[d][1] * i0);
        if (q1 < ti.y) *reinterpret_cast<uint32_t*>(out + (size_t)q1 * ldo + head * AT_HD + dim) = pack_bf16(o[d][2] * i1, o[d][3] * i1);
    }
}

extern "C" int moe_vision_attention(const void* qkv, void* out, const int* tiles, int n_tiles, int heads, int head_dim, int ld,
                                    int k_off, int v_off, int ldo, float scale, cudaStream_t s) {
    if (head_dim != AT_HD) return 1;
    if (n_tiles <= 0) return 0;
    const float scale_log2 = scale * 1.4426950408889634f;
    attn_kernel<<<dim3(n_tiles, heads), 128, 0, s>>>((const __half*)qkv, (bf16*)out, (const int4*)tiles, ld, k_off, v_off, ldo, scale_log2);
    return 0;
}

extern "C" int moe_vision_tile_q() { return AT_BQ; }
