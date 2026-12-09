// moe-kv CUDA kernels: FP8/BF16 projections, QSA post-processing (q/k norm, partial MRoPE+YaRN rope,
// FP8 KV quantisation), lightning-indexer compression / scoring / fused top-k with warm start, and
// sparse attention over the selected tokens. All exported symbols are prefixed moe_kv_.
//
// Fixed model geometry (asserted on the Rust side): head_dim 256, 16 q heads, 2 kv heads, indexer 4x128,
// rotary dims 64, compress ratio 4, budget 2048 tokens (= 512 groups), 64-token KV blocks.
#include <cstdlib>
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

// Round 6 (graph-replayable decode attention): a negative position argument -(slot+1) means "read the position
// from g_kvpos[slot]" (written by moe_kv_set_pos before the captured graph runs). Launchers size their grids
// from h_kvbound[slot], an upper bound of the position the captured graph may see.
#define KV_SLOTS 256
__device__ int g_kvpos[KV_SLOTS];
static int h_kvbound[KV_SLOTS];
__device__ __forceinline__ int rpos_of(int p) { return p >= 0 ? p : g_kvpos[-p - 1]; }
static inline int hpos_of(int p) { return p >= 0 ? p : h_kvbound[-p - 1]; }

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

// ------------------------------------------------------------------------------------------------
// TurboQuant-style vector formats (round 3). A vector x of D = 256 (K/V head) or 128 (indexer key) dims is
// stored as: y' = WHT(sign o x) (unnormalised Walsh-Hadamard, fixed seeded signs), u = y' / rms(y'),
// codes = nearest Lloyd-Max N(0,1) centroid (bf16-exact codebook, 3/4/5 bits), and one f32 gain
// G = (|y'|^2 / <y', c>) / sqrt(D), so that the rotated, normalised vector is reconstructed as G * c with
// <y, G c> = |y|^2 (projection-unbiased: q.k has no shrinkage bias). No QJL residual (it adds variance;
// measured worse). Attention works in the rotated domain: q is rotated once (post kernel), K is never
// un-rotated; the V output is un-rotated once per head. Every float op of the encoder uses explicit _rn
// intrinsics in a fixed order so the CPU emulation in src/tq.rs is bit-identical.
// Bit packing of one 256-dim vector (bits B): base plane (B = 3: 2 bits/dim, 64 B; B = 4/5: 4 bits/dim,
// 128 B; dim i in byte i*bits/8, low bits first), then for B = 3/5 a 1-bit plane of the top code bit
// (32 B, dim i -> byte i/8, bit i%8). Vector bytes: 96 / 128 / 160; FP8 (B = 8) = 256.
// ------------------------------------------------------------------------------------------------
#define SALT_KV 0x7a3b9c1du
#define SALT_IDX 0x51c2e8f3u
__device__ __constant__ float c_cb3[8] = {-2.15625f, -1.34375f, -0.75390625f, -0.24511719f, 0.24511719f, 0.75390625f, 1.34375f, 2.15625f};
__device__ __constant__ float c_cb4[16] = {-2.734375f, -2.0625f, -1.6171875f, -1.2578125f, -0.94140625f, -0.65625f, -0.38671875f, -0.12792969f,
                                           0.12792969f, 0.38671875f, 0.65625f, 0.94140625f, 1.2578125f, 1.6171875f, 2.0625f, 2.734375f};
__device__ __constant__ float c_cb5[32] = {-3.1875f, -2.59375f, -2.21875f, -1.9296875f, -1.6875f, -1.4765625f, -1.2890625f, -1.1171875f,
                                           -0.9609375f, -0.8125f, -0.67578125f, -0.546875f, -0.41796875f, -0.296875f, -0.17675781f, -0.058837891f,
                                           0.058837891f, 0.17675781f, 0.296875f, 0.41796875f, 0.546875f, 0.67578125f, 0.8125f, 0.9609375f,
                                           1.1171875f, 1.2890625f, 1.4765625f, 1.6875f, 1.9296875f, 2.21875f, 2.59375f, 3.1875f};
// round 8: 6-bit codebook (K of k6v4). Packing: the 4-bit base plane (128 B) + a 2-bit plane of code bits 4-5
// (64 B, dim i -> byte 128 + i/4, bits 2*(i%4)).
__device__ __constant__ float c_cb6[64] = {-3.75f, -3.234375f, -2.921875f, -2.671875f, -2.46875f, -2.296875f, -2.140625f, -2.015625f, -1.8828125f, -1.765625f, -1.65625f, -1.5546875f, -1.4609375f, -1.3671875f, -1.2734375f, -1.1875f, -1.109375f, -1.0234375f, -0.94921875f, -0.87109375f, -0.796875f, -0.72265625f, -0.6484375f, -0.578125f, -0.5078125f, -0.439453125f, -0.37109375f, -0.302734375f, -0.234375f, -0.1669921875f, -0.10009765625f, -0.033447265625f, 0.033447265625f, 0.10009765625f, 0.1669921875f, 0.234375f, 0.302734375f, 0.37109375f, 0.439453125f, 0.5078125f, 0.578125f, 0.6484375f, 0.72265625f, 0.796875f, 0.87109375f, 0.94921875f, 1.0234375f, 1.109375f, 1.1875f, 1.2734375f, 1.3671875f, 1.4609375f, 1.5546875f, 1.65625f, 1.765625f, 1.8828125f, 2.015625f, 2.140625f, 2.296875f, 2.46875f, 2.671875f, 2.921875f, 3.234375f, 3.75f};
__device__ __forceinline__ const float* tq_cb(int B) { return B == 3 ? c_cb3 : B == 4 ? c_cb4 : B == 6 ? c_cb6 : c_cb5; }
__host__ __device__ constexpr int tq_vb(int B) { return B == 8 ? 256 : B == 3 ? 96 : B == 4 ? 128 : B == 6 ? 192 : 160; }
__host__ __device__ __forceinline__ uint32_t tq_hash(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16;
    return x;
}
__device__ __forceinline__ float tq_sign(int i, uint32_t salt) { return (tq_hash((uint32_t)i * 0x9E3779B9u ^ salt) & 1u) ? -1.f : 1.f; }
// block layout of a (K bits, V bits) format: [K 64x2 vecs][V 64x2 vecs][K scale f32 64x2][V scale f32 64x2]
struct KvLay {
    int voff, ksoff, vsoff, hot;
};
__host__ __device__ constexpr KvLay kv_lay(int KB, int VB) {
    return KvLay{BT * NKV * tq_vb(KB), BT * NKV * (tq_vb(KB) + tq_vb(VB)), BT * NKV * (tq_vb(KB) + tq_vb(VB)) + BT * NKV * 4,
                 BT * NKV * (tq_vb(KB) + tq_vb(VB)) + 2 * BT * NKV * 4};
}
// bytes of one staged 4-token group: K (4 tok x 2 heads), V, K scales (8 f32), V scales (8 f32)
__host__ __device__ constexpr int kv_gbytes(int KB, int VB) { return GRP * NKV * (tq_vb(KB) + tq_vb(VB)) + 2 * GRP * NKV * 4; }

// unnormalised in-warp WHT of a D = 32*NPL vector; lane holds dims lane*NPL .. lane*NPL+NPL-1. Stages h = 1, 2, ..
// D/2 in increasing order; pair (i, i+h) -> (a+b, a-b).
template <int NPL>
__device__ __forceinline__ void warp_fwht(float* x, int lane) {
#pragma unroll
    for (int h = 1; h < NPL; h <<= 1) {
#pragma unroll
        for (int k = 0; k < NPL; k++) {
            if (!(k & h)) {
                float a = x[k], b = x[k + h];
                x[k] = __fadd_rn(a, b);
                x[k + h] = __fsub_rn(a, b);
            }
        }
    }
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
#pragma unroll
        for (int k = 0; k < NPL; k++) {
            float p = __shfl_xor_sync(0xffffffffu, x[k], o);
            x[k] = (lane & o) ? __fsub_rn(p, x[k]) : __fadd_rn(x[k], p);
        }
    }
}
// deterministic warp sum: per lane sequential, then xor tree 16..1 (every lane ends with the same value)
__device__ __forceinline__ float warp_tree(float s) {
    for (int o = 16; o > 0; o >>= 1) s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, o));
    return s;
}
// TurboQuant encode of a D = 32*NPL vector held per lane in x (destroyed). Returns codes and the gain.
template <int NPL>
__device__ void warp_tq_encode(float* x, int lane, int B, uint32_t salt, int* code, float* gain) {
    constexpr int D = 32 * NPL;
#pragma unroll
    for (int k = 0; k < NPL; k++) x[k] = __fmul_rn(x[k], tq_sign(lane * NPL + k, salt));
    warp_fwht<NPL>(x, lane);
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < NPL; k++) s = __fadd_rn(s, __fmul_rn(x[k], x[k]));
    float n2 = warp_tree(s);
    const float* cb = tq_cb(B);
    int nl = 1 << B;
    float ds = 0.f;
    float r = n2 > 0.f ? __fdiv_rn(1.f, __fsqrt_rn(__fdiv_rn(n2, (float)D))) : 0.f;
#pragma unroll
    for (int k = 0; k < NPL; k++) {
        float u = __fmul_rn(x[k], r);
        int c = 0;
        for (int i = 0; i < nl - 1; i++) c += (u > __fmul_rn(__fadd_rn(cb[i], cb[i + 1]), 0.5f)) ? 1 : 0;
        code[k] = c;
        ds = __fadd_rn(ds, __fmul_rn(x[k], cb[c]));
    }
    float dot = warp_tree(ds);
    *gain = (n2 > 0.f && dot > 0.f) ? __fmul_rn(__fdiv_rn(n2, dot), D == 256 ? 0.0625f : 0.088388347648315f) : 0.f;
}
// store the 8 codes of this lane (dims lane*8..) of a 256-dim vector
__device__ __forceinline__ void tq_store256(const int* c, int lane, int B, uint8_t* vec) {
    if (B == 3) {
        uint32_t w = 0;
        for (int k = 0; k < 8; k++) w |= (uint32_t)(c[k] & 3) << (2 * k);
        reinterpret_cast<uint16_t*>(vec)[lane] = (uint16_t)w;
    } else {
        uint32_t w = 0;
        for (int k = 0; k < 8; k++) w |= (uint32_t)(c[k] & 15) << (4 * k);
        reinterpret_cast<uint32_t*>(vec)[lane] = w;
    }
    if (B == 6) {
        uint32_t w = 0;
        for (int k = 0; k < 8; k++) w |= (uint32_t)((c[k] >> 4) & 3) << (2 * k);
        reinterpret_cast<uint16_t*>(vec + 128)[lane] = (uint16_t)w;
    }
    if (B == 3 || B == 5) {
        int bb = B == 3 ? 2 : 4;
        uint32_t w = 0;
        for (int k = 0; k < 8; k++) w |= (uint32_t)((c[k] >> bb) & 1) << k;
        vec[(B == 3 ? 64 : 128) + lane] = (uint8_t)w;
    }
}
// decode dims 32c .. 32c+31 of a 256-dim vector (B = 8: FP8 values; else codebook values from lut), no scale/gain
template <int B>
__device__ __forceinline__ void tq_dec32(const uint8_t* vec, int c, const float* lut, float* o) {
    if (B == 8) {
        const uint4* p = reinterpret_cast<const uint4*>(vec + 32 * c);
        uint4 a = p[0], b = p[1];
        fp8x4_to_f32(a.x, o); fp8x4_to_f32(a.y, o + 4); fp8x4_to_f32(a.z, o + 8); fp8x4_to_f32(a.w, o + 12);
        fp8x4_to_f32(b.x, o + 16); fp8x4_to_f32(b.y, o + 20); fp8x4_to_f32(b.z, o + 24); fp8x4_to_f32(b.w, o + 28);
    } else if (B == 3) {
        uint2 w = *reinterpret_cast<const uint2*>(vec + 8 * c);
        uint32_t hi = *reinterpret_cast<const uint32_t*>(vec + 64 + 4 * c);
#pragma unroll
        for (int k = 0; k < 16; k++) {
            o[k] = lut[((w.x >> (2 * k)) & 3u) | (((hi >> k) & 1u) << 2)];
            o[16 + k] = lut[((w.y >> (2 * k)) & 3u) | (((hi >> (16 + k)) & 1u) << 2)];
        }
    } else {
        uint4 w = *reinterpret_cast<const uint4*>(vec + 16 * c);
        uint32_t ws[4] = {w.x, w.y, w.z, w.w};
        uint32_t hi = 0;
        uint2 h6 = make_uint2(0u, 0u);
        if (B == 5) hi = *reinterpret_cast<const uint32_t*>(vec + 128 + 4 * c);
        if (B == 6) h6 = *reinterpret_cast<const uint2*>(vec + 128 + 8 * c);
#pragma unroll
        for (int q = 0; q < 4; q++) {
#pragma unroll
            for (int k = 0; k < 8; k++) {
                uint32_t id = (ws[q] >> (4 * k)) & 15u;
                if (B == 5) id |= ((hi >> (8 * q + k)) & 1u) << 4;
                if (B == 6) id |= (((q < 2 ? h6.x : h6.y) >> (16 * (q & 1) + 2 * k)) & 3u) << 4;
                o[8 * q + k] = lut[id];
            }
        }
    }
}
__device__ __forceinline__ void tq_lut_init(float* lut, int B, int tid) {
    if (tid < 32) lut[tid] = (B != 8 && tid < (1 << B)) ? tq_cb(B)[tid] : 0.f;
    if (B == 6 && tid >= 32 && tid < 64) lut[tid] = c_cb6[tid];  // 6-bit LUTs have 64 entries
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
                                                  bf16* __restrict__ ring, int ring_mask, const int* __restrict__ rpos, int kfmt,
                                                  int vfmt, float* __restrict__ qidx_rot) {
    int t = blockIdx.x;
    pos0 = rpos_of(pos0);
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
    const KvLay L = kv_lay(kfmt, vfmt);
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
            if (kfmt != 8) {  // TurboQuant K: attention runs in the rotated domain, q' = WHT(sign o q) / 16
                float x[8];
                for (int k = 0; k < 8; k++) x[k] = __fmul_rn(b[lane * 8 + k], tq_sign(lane * 8 + k, SALT_KV));
                warp_fwht<8>(x, lane);
                for (int k = 0; k < 8; k++) dq[lane * 8 + k] = __float2bfloat16_rn(__fmul_rn(x[k], 0.0625f));
                for (int j = lane; j < HD; j += 32) dg[j] = src[HD + j];
            } else {
                for (int j = lane; j < HD; j += 32) {
                    dq[j] = __float2bfloat16_rn(b[j]);
                    dg[j] = src[HD + j];
                }
            }
        } else if (task < 20) {
            bool isk = task < 18;
            int h = isk ? task - 16 : task - 18;
            int B = isk ? kfmt : vfmt;
            const bf16* src = row + (isk ? PROJ_K : PROJ_V) + h * HD;
            for (int j = lane; j < HD; j += 32) b[j] = b2f(src[j]);
            __syncwarp();
            if (isk) {
                warp_rmsnorm(b, HD, knw, eps, lane);
                warp_rope(b, cs, sn, lane);
            }
            uint8_t* vec = blk + (isk ? 0 : L.voff) + (off * NKV + h) * tq_vb(B);
            float* sc = reinterpret_cast<float*>(blk + (isk ? L.ksoff : L.vsoff)) + off * NKV + h;
            if (B == 8) {
                warp_quant256(b, vec, sc, lane);
            } else {
                float x[8];
                int c[8];
                float g;
                for (int k = 0; k < 8; k++) x[k] = b[lane * 8 + k];
                warp_tq_encode<8>(x, lane, B, SALT_KV, c, &g);
                tq_store256(c, lane, B, vec);
                if (lane == 0) *sc = g;
            }
        } else if (task < 24) {
            int h = task - 20;
            const bf16* src = row + PROJ_I + h * ID;
            for (int j = lane; j < ID; j += 32) b[j] = b2f(src[j]);
            __syncwarp();
            warp_rmsnorm(b, ID, iqnw, eps, lane);
            warp_rope(b, cs, sn, lane);
            float* dq = qidx_out + ((size_t)t * IH + h) * ID;
            for (int j = lane; j < ID; j += 32) dq[j] = b[j];
            if (qidx_rot) {  // rotated copy for TurboQuant indexer keys: WHT(sign o q) / sqrt(128)
                float x[4];
                for (int k = 0; k < 4; k++) x[k] = __fmul_rn(b[lane * 4 + k], tq_sign(lane * 4 + k, SALT_IDX));
                warp_fwht<4>(x, lane);
                float* dr = qidx_rot + ((size_t)t * IH + h) * ID;
                // bf16-rounded (like qidx): the tensor-core scan (pidx_mma) and the scalar scan see identical values
                for (int k = 0; k < 4; k++) dr[lane * 4 + k] = __bfloat162float(__float2bfloat16_rn(__fmul_rn(x[k], 0.088388347648315f)));
            }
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
                                                      bf16* keys16, int fp8, const int* __restrict__ gpos, int gT) {
    if (g0 < 0) {
        // graph form: groups (p/4) .. ((p+T)/4 - 1) of position p
        int p = rpos_of(g0);
        int go = p >> 2;
        if ((int)blockIdx.x >= ((p + gT) >> 2) - go) return;
        g0 = go;
    }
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
    if (fp8 == 4) {  // TurboQuant 4-bit: row = 64 B of codes (dim i -> byte i/2, low nibble even), gain in kscale
        v[d] = y;
        __syncthreads();
        if (d < 32) {
            float x[4];
            int c[4];
            float gn;
            for (int k = 0; k < 4; k++) x[k] = v[d * 4 + k];
            warp_tq_encode<4>(x, d, 4, SALT_IDX, c, &gn);
            uint32_t w = (uint32_t)(c[0] & 15) | ((uint32_t)(c[1] & 15) << 4) | ((uint32_t)(c[2] & 15) << 8) | ((uint32_t)(c[3] & 15) << 12);
            reinterpret_cast<uint16_t*>(keys8 + (size_t)g * 64)[d] = (uint16_t)w;
            if (d == 0) kscale[g] = gn;
        }
    } else if (fp8 == 2) {  // q4: warp == one 32-dim block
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
    const uint8_t* k8;  // FP8 rows [G][128], q4 rows [G][Q4ROW] (64 B codes, 4 x f16 scales, 8 B pad), or tq4 rows [G][64]
    const float* ks;    // FP8 scale / tq4 gain per group
    const bf16* k16;
    int fp8;
    int q4;
    int tq;             // TurboQuant 4-bit rows (query must be the rotated one)
    const float* lut;   // tq: 16-entry codebook in shared memory
};
// tq4 key: 128 4-bit codes (16 words; dim 2i in the low nibble of byte i), centroid * gain
__device__ __forceinline__ float score_tq4_words(const float* q, const uint32_t* kw, float ksc, const float* lut) {
    float s = 0.f;
    for (int h = 0; h < IH; h++) {
        float a = 0.f;
        const float* qh = q + h * ID;
        for (int w = 0; w < 16; w++) {
            uint32_t x = kw[w];
            for (int n = 0; n < 8; n++) a = __fmaf_rn(qh[8 * w + n], lut[(x >> (4 * n)) & 15u], a);
        }
        s = __fadd_rn(s, fmaxf(__fmul_rn(a, ksc), 0.f));
    }
    return __fdiv_rn(s, 11.313708498984761f);
}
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
    if (K.tq) {
        uint32_t kw[16];
        const uint4* src = reinterpret_cast<const uint4*>(K.k8 + (size_t)g * 64);
        for (int i = 0; i < 4; i++) {
            uint4 v = src[i];
            kw[4 * i] = v.x; kw[4 * i + 1] = v.y; kw[4 * i + 2] = v.z; kw[4 * i + 3] = v.w;
        }
        return score_tq4_words(q, kw, K.ks[g], K.lut);
    }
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
// Radix digit pick, same result as the serial scan "b = 255..1: stop when cum + hist[b] >= need" (else b = 0;
// cum = sum of bins above b), done by warp 0 with a lane prefix sum (the serial loop was ~3.5 us per pass).
// Must be called by all 32 lanes of warp 0; the lane holding the answer returns true and sets b / cum.
__device__ __forceinline__ bool radix_pick_warp(const unsigned int* hist, unsigned int need, int* ob, unsigned int* ocum) {
    const int lane = threadIdx.x & 31;
    const int hi = 255 - 8 * lane;
    unsigned int h[8], s = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) { h[k] = hist[hi - k]; s += h[k]; }
    unsigned int incl = s;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        unsigned int y = __shfl_up_sync(0xffffffffu, incl, o);
        if (lane >= o) incl += y;
    }
    const unsigned int ok = __ballot_sync(0xffffffffu, incl >= need || lane == 31);
    if (lane != __ffs(ok) - 1) return false;
    unsigned int cum = incl - s;
    int k = 0;
    for (; k < 8; ++k) {
        if (hi - k == 0) break;
        if (cum + h[k] >= need) break;
        cum += h[k];
    }
    *ob = hi - k;
    *ocum = cum;
    return true;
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
        if (threadIdx.x < 32) {
            unsigned int cum, need = s_need;
            int b;
            if (radix_pick_warp(hist, need, &b, &cum)) {
                s_need = need - cum;
                s_pre = pre | ((unsigned int)b << shift);
                s_msk = msk | (255u << shift);
            }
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
    rowpos0 = rpos_of(rowpos0);
    int r = blockIdx.x;
    int tid = threadIdx.x;
    __shared__ float q[IH * ID];
    __shared__ float s_lut[32];
    tq_lut_init(s_lut, 4, tid);
    K.lut = s_lut;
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

// Split threshold (same result as idx_thresh_kernel): (1) grid (PS/128 + SELW/128, Tq) scores the PS samples and
// the SELW warm-start groups of each row into scratch[r*Gstride + 0..PS+SELW) with the same score_global; (2) one
// block per row does the state init, the warm-start min and the radix select. The one-block version spent most of
// its ~25 us on the 2560 dependent random key reads.
__global__ void __launch_bounds__(128) idx_thr_sample_kernel(const float* __restrict__ qidx, int rowpos0, IdxKeys K,
                                                            const int* __restrict__ sref, const int* __restrict__ sref_cnt,
                                                            float* scratch, int Gstride) {
    rowpos0 = rpos_of(rowpos0);
    const int r = blockIdx.y, tid = threadIdx.x;
    const int vis = vis_of(rowpos0, r);
    if (vis <= CAP) return;
    const bool warm = blockIdx.x >= PS / 128;
    if (warm && *sref_cnt < SELW) return;
    __shared__ float q[IH * ID];
    __shared__ float s_lut[32];
    tq_lut_init(s_lut, 4, tid);
    K.lut = s_lut;
    for (int i = tid; i < IH * ID; i += 128) q[i] = qidx[(size_t)r * IH * ID + i];
    __syncthreads();
    float* out = scratch + (size_t)r * Gstride;
    if (!warm) {
        const int i = blockIdx.x * 128 + tid;
        long long lo = (long long)i * vis / PS, hi = (long long)(i + 1) * vis / PS;
        int g = (int)(lo + hash32((uint32_t)(i * 2654435761u) ^ (uint32_t)rowpos0) % (uint32_t)max(1LL, hi - lo));
        out[i] = score_global(q, K, g);
    } else {
        const int i = (blockIdx.x - PS / 128) * 128 + tid;
        int g = sref[i];
        out[PS + i] = (g >= 0 && g < vis) ? score_global(q, K, g) : -1.0f;
    }
}
__global__ void __launch_bounds__(512) idx_thr_final_kernel(int rowpos0, const int* __restrict__ sref_cnt, int* mode,
                                                           float* thr, int* cand_cnt, RowState* st, unsigned int* ghist,
                                                           const float* __restrict__ scratch, int Gstride) {
    rowpos0 = rpos_of(rowpos0);
    int r = blockIdx.x;
    int tid = threadIdx.x;
    __shared__ float red[16];
    __shared__ unsigned int skey[PS];
    int vis = vis_of(rowpos0, r);
    int sc = *sref_cnt;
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
    if (vis <= CAP) {
        if (tid == 0) { mode[r] = 1; thr[r] = -1.0f; }
        return;
    }
    const float* in = scratch + (size_t)r * Gstride;
    float wthr = -1.0f;
    if (sc >= SELW) {
        float m = warp_min(in[PS + tid]);
        if ((tid & 31) == 0) red[tid >> 5] = m;
        __syncthreads();
        float mm = red[0];
        for (int i = 1; i < 16; i++) mm = fminf(mm, red[i]);
        wthr = mm;
    }
    for (int i = tid; i < PS; i += blockDim.x) skey[i] = __float_as_uint(in[i]);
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
    rowpos0 = rpos_of(rowpos0);
    extern __shared__ __align__(16) unsigned char smem[];
    float* q = reinterpret_cast<float*>(smem);
    uint32_t* kt = reinterpret_cast<uint32_t*>(smem + Tq * IH * ID * 4);
    int tid = threadIdx.x;
    int gbase = blockIdx.x * 128;
    Gmax = vis_of(rowpos0, Tq - 1);
    __shared__ float s_lut[32];
    tq_lut_init(s_lut, 4, tid);
    // any active row?
    bool any = false;
    for (int r = 0; r < Tq; r++) any |= (mode[r] == 1 && gbase < vis_of(rowpos0, r));
    if (!any) return;
    for (int i = tid; i < Tq * IH * ID; i += 128) q[i] = qidx[i];
    int stride = K.tq ? 17 : K.q4 ? 21 : K.fp8 ? 33 : 65;
    int words = K.tq ? 16 : K.q4 ? Q4ROW / 4 : K.fp8 ? 32 : 64;
    const uint32_t* src = (K.fp8 || K.q4 || K.tq) ? reinterpret_cast<const uint32_t*>(K.k8) : reinterpret_cast<const uint32_t*>(K.k16);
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
    float ksc = ((K.fp8 && !K.q4) || K.tq) ? K.ks[g] : 1.0f;
    uint32_t kw[64];
    for (int w = 0; w < words; w++) kw[w] = kt[tid * stride + w];
    for (int r = 0; r < Tq; r++) {
        if (mode[r] != 1 || g >= vis_of(rowpos0, r)) continue;
        float s = K.tq ? score_tq4_words(q + r * IH * ID, kw, ksc, s_lut) : K.q4 ? score_q4_words(q + r * IH * ID, kw)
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

// FP8-key scan, one thread per group, NT rows: every key word converted once and applied to all heads / rows with
// float4 query loads. Per (row, head) the accumulation runs over w = 0..31 in order as in score_fp8_words, and the
// head sum / scale / divide are the same _rn ops: bit-identical scores.
template <int NT>
__global__ void __launch_bounds__(128) idx_score_fp8_kernel(const float* __restrict__ qidx, int rowpos0, int Tq, int Gmax,
                                                           const uint8_t* __restrict__ k8, const float* __restrict__ ks,
                                                           const int* __restrict__ mode, const float* __restrict__ thr,
                                                           int* cand_cnt, int* cand_idx, float* cand_sc) {
    rowpos0 = rpos_of(rowpos0);
    __shared__ __align__(16) float q[NT * IH * ID];
    const int tid = threadIdx.x;
    const int gbase = blockIdx.x * 128;
    Gmax = vis_of(rowpos0, Tq - 1);
    bool any = false;
    for (int r = 0; r < Tq; r++) any |= (mode[r] == 1 && gbase < vis_of(rowpos0, r));
    if (!any) return;
    for (int i = tid; i < Tq * IH * ID; i += 128) q[i] = qidx[i];
    __syncthreads();
    const int g = gbase + tid;
    if (g >= Gmax) return;
    bool act[NT];
#pragma unroll
    for (int r = 0; r < NT; r++) act[r] = r < Tq && mode[r] == 1 && g < vis_of(rowpos0, r);
    const uint4* kp = reinterpret_cast<const uint4*>(k8 + (size_t)g * 128);
    uint32_t kw[32];
#pragma unroll
    for (int i = 0; i < 8; i++) {
        uint4 v = __ldg(kp + i);
        kw[4 * i] = v.x; kw[4 * i + 1] = v.y; kw[4 * i + 2] = v.z; kw[4 * i + 3] = v.w;
    }
    const float ksc = __ldg(ks + g);
    float a[NT][IH];
#pragma unroll
    for (int r = 0; r < NT; r++)
#pragma unroll
        for (int h = 0; h < IH; h++) a[r][h] = 0.f;
#pragma unroll
    for (int w = 0; w < 32; w++) {
        float k4[4];
        fp8x4_to_f32(kw[w], k4);
#pragma unroll
        for (int r = 0; r < NT; r++) {
            if (r < Tq) {
#pragma unroll
                for (int h = 0; h < IH; h++) {
                    const float4 qv = *reinterpret_cast<const float4*>(q + r * IH * ID + h * ID + 4 * w);
                    float x = a[r][h];
                    x = __fmaf_rn(qv.x, k4[0], x);
                    x = __fmaf_rn(qv.y, k4[1], x);
                    x = __fmaf_rn(qv.z, k4[2], x);
                    x = __fmaf_rn(qv.w, k4[3], x);
                    a[r][h] = x;
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < NT; r++) {
        if (!act[r]) continue;
        float sc = 0.f;
#pragma unroll
        for (int h = 0; h < IH; h++) sc = __fadd_rn(sc, fmaxf(__fmul_rn(a[r][h], ksc), 0.f));
        sc = __fdiv_rn(sc, 11.313708498984761f);
        if (sc >= thr[r]) {
            int slot = atomicAdd(&cand_cnt[r], 1);
            if (slot < CAP) {
                cand_idx[(size_t)r * CAP + slot] = g;
                cand_sc[(size_t)r * CAP + slot] = sc;
            }
        }
    }
}

// Exact top-512 among candidates (n <= CAP), ties broken by smallest group index, output sorted ascending.
// grid Tq, block 1024, dynamic smem: keys[CAP] idx[CAP] ties[CAP] out[512] hist[256] + scalars
__global__ void __launch_bounds__(1024) idx_select_kernel(int which, int rowpos0, int* mode, const int* __restrict__ cand_cnt,
                                                         const int* __restrict__ cand_idx, const float* __restrict__ cand_sc,
                                                         int* sel, int* sel_cnt) {
    rowpos0 = rpos_of(rowpos0);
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
        if (tid < 32) {
            unsigned int cum, need = s_need;
            int b;
            if (radix_pick_warp(hist, need, &b, &cum)) {
                s_need = need - cum;
                s_prefix = pre | ((unsigned int)b << shift);
                s_mask = msk | (255u << shift);
            }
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
    rowpos0 = rpos_of(rowpos0);
    int r = blockIdx.y;
    if (mode[r] != 2) return;
    int vis = vis_of(rowpos0, r);
    int g = blockIdx.x * 128 + threadIdx.x;
    __shared__ float q[IH * ID];
    __shared__ float s_lut[32];
    tq_lut_init(s_lut, 4, threadIdx.x);
    K.lut = s_lut;
    if (blockIdx.x * 128 >= vis) return;
    for (int i = threadIdx.x; i < IH * ID; i += 128) q[i] = qidx[(size_t)r * IH * ID + i];
    __syncthreads();
    if (g >= vis) return;
    scratch[(size_t)r * Gstride + g] = score_global(q, K, g);
}

__global__ void __launch_bounds__(256) idx_fb_hist_kernel(int round, int rowpos0, int Gstride, const int* __restrict__ mode,
                                                         const RowState* __restrict__ st, const float* __restrict__ scratch,
                                                         unsigned int* ghist) {
    rowpos0 = rpos_of(rowpos0);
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
    rowpos0 = rpos_of(rowpos0);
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
    rowpos0 = rpos_of(rowpos0);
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
    pos0 = rpos_of(pos0);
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
    rowpos0 = rpos_of(rowpos0);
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
    rowpos0 = rpos_of(rowpos0);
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
    rowpos0 = rpos_of(rowpos0);
    __shared__ __align__(16) uint32_t ks_w[PGT * PKS];
    __shared__ float kscale[PGT];
    __shared__ float ksc4[PGT][4];
    __shared__ float red[PRT][PGT + 1];
    __shared__ int s_mode[PRT], s_vis[PRT];
    __shared__ float s_thr[PRT];
    __shared__ float s_lut[32];
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    tq_lut_init(s_lut, 4, tid);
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
                if (K.tq) {  // 32 dims = 16 B of codes -> bf16 centroids (exact)
                    uint4 v = *reinterpret_cast<const uint4*>(K.k8 + (size_t)g * 64 + part * 16);
                    uint32_t w[4] = {v.x, v.y, v.z, v.w};
                    for (int i = 0; i < 4; i++)
                        for (int n = 0; n < 4; n++)
                            dst[4 * i + n] = pack_bf16x2(s_lut[(w[i] >> (8 * n)) & 15u], s_lut[(w[i] >> (8 * n + 4)) & 15u]);
                    if (part == 0) kscale[kk] = K.ks[g];
                } else if (K.q4) {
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

// ------------------------------------------------------------------------------------------------
// Round 3: attention over TurboQuant / mixed K/V formats (KB, VB in {8 = FP8, 3, 4, 5}). The tile loader reads the
// compressed bytes of each selected token straight from the block (VRAM slot, zero-copy pinned RAM or the
// group-staging slot) and decodes them into bf16 shared memory (exact: FP8 and the bf16 codebook values are
// bf16-representable); the per-token scale (FP8 scale or tq gain) is applied to the logit / probability exactly
// as the FP8 kernels apply theirs. With KB != 8, q is already rotated (post kernel). With VB != 8 the
// accumulator is in the rotated domain and is un-rotated once per head (sign o WHT / 16) before the gate.
// ------------------------------------------------------------------------------------------------
// un-rotate one 256-dim head vector in shared memory (one warp)
__device__ __forceinline__ void warp_unrot256(float* v, int lane) {
    float x[8];
    for (int k = 0; k < 8; k++) x[k] = v[lane * 8 + k];
    warp_fwht<8>(x, lane);
    for (int k = 0; k < 8; k++) v[lane * 8 + k] = x[k] * 0.0625f * tq_sign(lane * 8 + k, SALT_KV);
    __syncwarp();
}

// grid (T, NKV, nsplit), block 256
template <int KB, int VB>
__global__ void __launch_bounds__(256) attn_tq_kernel(const bf16* __restrict__ q, const int* __restrict__ sel,
                                                     const int* __restrict__ sel_cnt, int pos0,
                                                     const unsigned long long* __restrict__ table, float scale, int nsplit,
                                                     const bf16* __restrict__ gate, bf16* __restrict__ out,
                                                     float* __restrict__ pm, float* __restrict__ pl, float* __restrict__ pacc) {
    constexpr KvLay L = kv_lay(KB, VB);
    int t = blockIdx.x, kh = blockIdx.y, sp = blockIdx.z;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    pos0 = rpos_of(pos0);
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
    __shared__ uint32_t Ks[AT][HD / 2 + 1];  // bf16 pairs
    __shared__ __align__(16) bf16 Vs[AT][HD];
    __shared__ float ksc[AT], vsc[AT];
    __shared__ float ps[GQA][AT];
    __shared__ float alpha_s[GQA];
    __shared__ int toks[AT];
    __shared__ float lutk[64], lutv[64];
    tq_lut_init(lutk, KB, tid);
    tq_lut_init(lutv, VB, tid);

    for (int i = tid; i < GQA * HD; i += 256) {
        int h = i / HD, d = i % HD;
        qs[h][d] = b2f(q[((size_t)t * NQ + kh * GQA + h) * HD + d]);
    }
    float m_run = -INFINITY, l_run = 0.f;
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
        {
            // one item = 32 dims of K and of V of one token
            int j = tid >> 3, c = tid & 7;
            int tk = toks[j];
            float kf[32], vf[32];
            float ks = 0.f, vs = 0.f;
            if (tk >= 0) {
                const uint8_t* blk = reinterpret_cast<const uint8_t*>(table[tk >> 6]);
                int o = (tk & 63) * NKV + kh;
                tq_dec32<KB>(blk + o * tq_vb(KB), c, lutk, kf);
                tq_dec32<VB>(blk + L.voff + o * tq_vb(VB), c, lutv, vf);
                if (c == 0) {
                    ks = reinterpret_cast<const float*>(blk + L.ksoff)[o];
                    vs = reinterpret_cast<const float*>(blk + L.vsoff)[o];
                }
            } else {
                for (int k = 0; k < 32; k++) kf[k] = vf[k] = 0.f;
            }
            for (int k = 0; k < 16; k++) Ks[j][c * 16 + k] = pack_bf16x2(kf[2 * k], kf[2 * k + 1]);
            uint32_t vw[16];
            for (int k = 0; k < 16; k++) vw[k] = pack_bf16x2(vf[2 * k], vf[2 * k + 1]);
            uint4* vd = reinterpret_cast<uint4*>(&Vs[j][c * 32]);
            for (int k = 0; k < 4; k++) vd[k] = make_uint4(vw[4 * k], vw[4 * k + 1], vw[4 * k + 2], vw[4 * k + 3]);
            if (c == 0) { ksc[j] = ks; vsc[j] = vs; }
        }
        __syncthreads();
        {
            int h = warp, j = lane;
            float d = 0.f;
            for (int w = 0; w < HD / 2; w++) {
                uint32_t x = Ks[j][w];
                d = fmaf(qs[h][2 * w], __uint_as_float(x << 16), d);
                d = fmaf(qs[h][2 * w + 1], __uint_as_float(x & 0xFFFF0000u), d);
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
        {
            int d = tid;
#pragma unroll
            for (int h = 0; h < GQA; h++) acc[h] *= alpha_s[h];
            for (int j = 0; j < AT; j++) {
                float v = b2f(Vs[j][d]);
#pragma unroll
                for (int h = 0; h < GQA; h++) acc[h] = fmaf(ps[h][j], v, acc[h]);
            }
        }
        __syncthreads();
    }
    __shared__ float m_s[GQA], l_s[GQA];
    if (lane == 0) { m_s[warp] = m_run; l_s[warp] = l_run; }
    __syncthreads();
    int d = tid;
    if (nsplit == 1) {
        for (int h = 0; h < GQA; h++) qs[h][d] = l_s[h] > 0.f ? acc[h] / l_s[h] : 0.f;
        __syncthreads();
        if (VB != 8) warp_unrot256(qs[warp], lane);
        __syncthreads();
        for (int h = 0; h < GQA; h++) {
            int qh = kh * GQA + h;
            size_t idx = ((size_t)t * NQ + qh) * HD + d;
            float g = b2f(gate[idx]);
            float sg = rbf(1.0f / (1.0f + expf(-g)));
            out[idx] = __float2bfloat16_rn(rbf(qs[h][d]) * sg);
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

// split-K combine with optional un-rotation of the (rotated-domain) V output
__global__ void __launch_bounds__(256) attn_combine_rot_kernel(int nsplit, const float* __restrict__ pm, const float* __restrict__ pl,
                                                              const float* __restrict__ pacc, const bf16* __restrict__ gate,
                                                              bf16* __restrict__ out, int vrot) {
    int t = blockIdx.x, qh = blockIdx.y, d = threadIdx.x;
    __shared__ float os[HD];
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
    if (vrot) {
        os[d] = o;
        __syncthreads();
        if (d < 32) warp_unrot256(os, d);
        __syncthreads();
        o = os[d];
    }
    size_t idx = ((size_t)t * NQ + qh) * HD + d;
    float g = b2f(gate[idx]);
    float sg = rbf(1.0f / (1.0f + expf(-g)));
    out[idx] = __float2bfloat16_rn(rbf(o) * sg);
}

// Tensor-core prefill attention over any K/V format: grid (T, NKV), block 128, tiles of MT = 32 tokens.
#define TKS (HD + 8)
template <int KB, int VB>
__global__ void __launch_bounds__(128) attn_mma_tq_kernel(const bf16* __restrict__ q, const int* __restrict__ sel,
                                                         const int* __restrict__ sel_cnt, int pos0,
                                                         const unsigned long long* __restrict__ table, float scale,
                                                         const bf16* __restrict__ gate, bf16* __restrict__ out,
                                                         const unsigned long long* __restrict__ glocal) {
    constexpr KvLay L = kv_lay(KB, VB);
    constexpr int VBK = tq_vb(KB), VBV = tq_vb(VB);
    int t = blockIdx.x, kh = blockIdx.y;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tq = lane & 3;
    int p = pos0 + t;
    int cg = (p + 1) >> 2;
    int nsel4 = sel_cnt[t] * GRP;
    int ntail = p + 1 - cg * GRP;
    int n = nsel4 + ntail;
    const int* selr = sel + (size_t)t * SELW;
    __shared__ __align__(16) bf16 Kb[MT][TKS];
    __shared__ __align__(16) bf16 Vb[MT][TKS];
    __shared__ float ksc[MT], vsc[MT];
    __shared__ int toks[MT];
    __shared__ __align__(16) bf16 Ph[GQA][MT + 8];
    __shared__ __align__(16) bf16 Pl[GQA][MT + 8];
    __shared__ float wmax[4][GQA], wsum[4][GQA], m_run[GQA], l_run[GQA], alpha_s[GQA];
    __shared__ float lutk[64], lutv[64];
    tq_lut_init(lutk, KB, tid);
    tq_lut_init(lutv, VB, tid);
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
        for (int e = tid; e < MT * 8; e += 128) {
            int j = e >> 3, c = e & 7;
            int tk = toks[j];
            float kf[32], vf[32];
            float ks = 0.f, vs = 0.f;
            if (tk >= 0) {
                const uint8_t *kp, *vp;
                const float *ksp, *vsp;
                unsigned long long gl = glocal ? glocal[tk >> 2] : 0ull;
                if (gl) {
                    const uint8_t* gp = reinterpret_cast<const uint8_t*>(gl);
                    int o4 = (tk & 3) * NKV + kh;
                    kp = gp + o4 * VBK;
                    vp = gp + GRP * NKV * VBK + o4 * VBV;
                    ksp = reinterpret_cast<const float*>(gp + GRP * NKV * (VBK + VBV)) + o4;
                    vsp = ksp + GRP * NKV;
                } else {
                    const uint8_t* blk = reinterpret_cast<const uint8_t*>(table[tk >> 6]);
                    int o = (tk & 63) * NKV + kh;
                    kp = blk + o * VBK;
                    vp = blk + L.voff + o * VBV;
                    ksp = reinterpret_cast<const float*>(blk + L.ksoff) + o;
                    vsp = reinterpret_cast<const float*>(blk + L.vsoff) + o;
                }
                tq_dec32<KB>(kp, c, lutk, kf);
                tq_dec32<VB>(vp, c, lutv, vf);
                if (c == 0) { ks = *ksp; vs = *vsp; }
            } else {
                for (int k = 0; k < 32; k++) kf[k] = vf[k] = 0.f;
            }
            uint32_t kw[16], vw[16];
            for (int k = 0; k < 16; k++) { kw[k] = pack_bf16x2(kf[2 * k], kf[2 * k + 1]); vw[k] = pack_bf16x2(vf[2 * k], vf[2 * k + 1]); }
            uint4* kd = reinterpret_cast<uint4*>(&Kb[j][c * 32]);
            uint4* vd = reinterpret_cast<uint4*>(&Vb[j][c * 32]);
            for (int k = 0; k < 4; k++) {
                kd[k] = make_uint4(kw[4 * k], kw[4 * k + 1], kw[4 * k + 2], kw[4 * k + 3]);
                vd[k] = make_uint4(vw[4 * k], vw[4 * k + 1], vw[4 * k + 2], vw[4 * k + 3]);
            }
            if (c == 0) { ksc[j] = ks; vsc[j] = vs; }
        }
        __syncthreads();
        bool sw = warp < MT / 16;
        int ja = (sw ? warp : 0) * 16 + g, jb = ja + 8;
        float s[4] = {0.f, 0.f, 0.f, 0.f};
        if (sw)
            for (int k = 0; k < 16; k++) {
                uint32_t a[4];
                a[0] = *reinterpret_cast<const uint32_t*>(&Kb[ja][k * 16 + 2 * tq]);
                a[1] = *reinterpret_cast<const uint32_t*>(&Kb[jb][k * 16 + 2 * tq]);
                a[2] = *reinterpret_cast<const uint32_t*>(&Kb[ja][k * 16 + 2 * tq + 8]);
                a[3] = *reinterpret_cast<const uint32_t*>(&Kb[jb][k * 16 + 2 * tq + 8]);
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
            const unsigned short* V0 = reinterpret_cast<const unsigned short*>(&Vb[tk][0]);
            const unsigned short* V1 = reinterpret_cast<const unsigned short*>(&Vb[tk + 1][0]);
            const unsigned short* V8 = reinterpret_cast<const unsigned short*>(&Vb[tk + 8][0]);
            const unsigned short* V9 = reinterpret_cast<const unsigned short*>(&Vb[tk + 9][0]);
            for (int mi = 0; mi < 4; mi++) {
                int d0 = (warp * 4 + mi) * 16 + g;
                uint32_t a[4];
                a[0] = (uint32_t)V0[d0] | ((uint32_t)V1[d0] << 16);
                a[1] = (uint32_t)V0[d0 + 8] | ((uint32_t)V1[d0 + 8] << 16);
                a[2] = (uint32_t)V8[d0] | ((uint32_t)V9[d0] << 16);
                a[3] = (uint32_t)V8[d0 + 8] | ((uint32_t)V9[d0 + 8] << 16);
                mma_bf16(acc[mi], a, bh0, bh1);
                mma_bf16(acc[mi], a, bl0, bl1);
            }
        }
        __syncthreads();
    }
    // epilogue: normalised output of every (head, dim) into shared memory (aliases Kb), un-rotate, gate
    float* os = reinterpret_cast<float*>(&Kb[0][0]);  // [GQA][HD] f32 = 8 KB <= sizeof(Kb)
    for (int mi = 0; mi < 4; mi++) {
        for (int c = 0; c < 4; c++) {
            int d = (warp * 4 + mi) * 16 + g + (c >> 1) * 8;
            int h = (c & 1) ? h1 : h0;
            float Lh = l_run[h];
            os[h * HD + d] = Lh > 0.f ? acc[mi][c] / Lh : 0.f;
        }
    }
    __syncthreads();
    if (VB != 8) {
        warp_unrot256(os + (2 * warp) * HD, lane);
        warp_unrot256(os + (2 * warp + 1) * HD, lane);
        __syncthreads();
    }
    for (int i = tid; i < GQA * HD; i += 128) {
        int h = i / HD, d = i % HD;
        size_t idx = ((size_t)t * NQ + kh * GQA + h) * HD + d;
        float gg = b2f(gate[idx]);
        float sg = rbf(1.0f / (1.0f + expf(-gg)));
        out[idx] = __float2bfloat16_rn(rbf(os[i]) * sg);
    }
}

// group staging for any format: copies K (4 tok x 2 heads), V, K/V scales of each staged group (one warp per slot)
__global__ void __launch_bounds__(256) gstage_copy_fmt_kernel(const int* __restrict__ count, int cap, const unsigned long long* __restrict__ src,
                                                             unsigned char* stage, int vbk, int vbv, int voff, int ksoff, int vsoff) {
    int n = min(*count, cap);
    int lane = threadIdx.x & 31;
    int gb = GRP * NKV * (vbk + vbv) + 2 * GRP * NKV * 4;
    int nk = GRP * NKV * vbk / 16, nv = GRP * NKV * vbv / 16;
    for (int s = blockIdx.x * 8 + (threadIdx.x >> 5); s < n; s += gridDim.x * 8) {
        unsigned long long e = src[s];
        const uint8_t* blk = reinterpret_cast<const uint8_t*>(e & ~63ull);
        int off = (int)(e & 15) * GRP;
        uint4* dst = reinterpret_cast<uint4*>(stage + (size_t)s * gb);
        const uint4* k = reinterpret_cast<const uint4*>(blk + off * NKV * vbk);
        const uint4* v = reinterpret_cast<const uint4*>(blk + voff + off * NKV * vbv);
        const uint4* ks = reinterpret_cast<const uint4*>(blk + ksoff + off * NKV * 4);
        const uint4* vs = reinterpret_cast<const uint4*>(blk + vsoff + off * NKV * 4);
        for (int i = lane; i < nk; i += 32) dst[i] = k[i];
        for (int i = lane; i < nv; i += 32) dst[nk + i] = v[i];
        if (lane < 2) dst[nk + nv + lane] = ks[lane];
        else if (lane < 4) dst[nk + nv + lane] = vs[lane - 2];
    }
}
__global__ void stage_assign_fmt_kernel(int nblocks, const unsigned char* __restrict__ mark, const unsigned long long* __restrict__ table,
                                        unsigned long long* local, unsigned long long hot_lo, unsigned long long hot_hi,
                                        unsigned long long stage_base, int cap, int* count, unsigned long long* src, int hot) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nblocks) return;
    unsigned long long p = table[b];
    local[b] = p;
    if (!mark[b] || p == 0 || (p >= hot_lo && p < hot_hi)) return;
    int s = atomicAdd(count, 1);
    if (s < cap) {
        local[b] = stage_base + (unsigned long long)s * hot;
        src[s] = p;
    }
}
__global__ void __launch_bounds__(256) stage_copy_fmt_kernel(const int* __restrict__ count, int cap, const unsigned long long* __restrict__ src,
                                                            unsigned char* stage, int hot) {
    int n = min(*count, cap);
    for (int s = blockIdx.x; s < n; s += gridDim.x) {
        const uint4* a = reinterpret_cast<const uint4*>(src[s]);
        uint4* d = reinterpret_cast<uint4*>(stage + (size_t)s * hot);
        for (int i = threadIdx.x; i < hot / 16; i += 256) d[i] = a[i];
    }
}
__global__ void gstage_assign_fmt_kernel(int ngroups, const unsigned char* __restrict__ mark, const unsigned long long* __restrict__ table,
                                         unsigned long long* glocal, unsigned long long hot_lo, unsigned long long hot_hi,
                                         unsigned long long stage_base, int cap, int* count, unsigned long long* src, int gb) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= ngroups) return;
    unsigned long long v = 0;
    if (mark[g]) {
        unsigned long long p = table[(g * GRP) >> 6];
        if (p && (p < hot_lo || p >= hot_hi)) {
            int s = atomicAdd(count, 1);
            if (s < cap) {
                v = stage_base + (unsigned long long)s * gb;
                src[s] = p | (unsigned long long)(((g * GRP) & 63) >> 2);
            }
        }
    }
    glocal[g] = v;
}

// bf16 compressed indexer keys -> tq4 rows + gains, bit-identical to compress_kernel's tq4 branch (its input y is
// the bf16 value that the bf16 path stores). One warp per group, 4 groups per 128-thread block.
__global__ void __launch_bounds__(128) idx16_to_tq4_kernel(const bf16* __restrict__ k16, int g0, int n, uint8_t* keys8, float* kscale) {
    int g = g0 + blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (g >= g0 + n) return;
    float x[4];
    int c[4];
    float gn;
    for (int k = 0; k < 4; k++) x[k] = b2f(k16[(size_t)g * ID + lane * 4 + k]);
    warp_tq_encode<4>(x, lane, 4, SALT_IDX, c, &gn);
    uint32_t w = (uint32_t)(c[0] & 15) | ((uint32_t)(c[1] & 15) << 4) | ((uint32_t)(c[2] & 15) << 8) | ((uint32_t)(c[3] & 15) << 12);
    reinterpret_cast<uint16_t*>(keys8 + (size_t)g * 64)[lane] = (uint16_t)w;
    if (lane == 0) kscale[g] = gn;
}

// Test hook: encode n vectors of 256 (KV) or 128 (indexer) dims with the kernel encoder (codes unpacked as bytes).
__global__ void tq_encode_test_kernel(const float* __restrict__ x, int n, int dim, int bits, unsigned char* codes, float* gains) {
    int v = blockIdx.x;
    int lane = threadIdx.x;
    if (v >= n) return;
    if (dim == 256) {
        float a[8];
        int c[8];
        float g;
        for (int k = 0; k < 8; k++) a[k] = x[(size_t)v * 256 + lane * 8 + k];
        warp_tq_encode<8>(a, lane, bits, SALT_KV, c, &g);
        for (int k = 0; k < 8; k++) codes[(size_t)v * 256 + lane * 8 + k] = (unsigned char)c[k];
        if (lane == 0) gains[v] = g;
    } else {
        float a[4];
        int c[4];
        float g;
        for (int k = 0; k < 4; k++) a[k] = x[(size_t)v * 128 + lane * 4 + k];
        warp_tq_encode<4>(a, lane, bits, SALT_IDX, c, &g);
        for (int k = 0; k < 4; k++) codes[(size_t)v * 128 + lane * 4 + k] = (unsigned char)c[k];
        if (lane == 0) gains[v] = g;
    }
}

// extern "C" launchers
// ------------------------------------------------------------------------------------------------
#define KV_FMT_DISPATCH(KBv, VBv, CALL)                                   \
    if (KBv == 8 && VBv == 8) { constexpr int KB = 8, VB = 8; CALL; }      \
    else if (KBv == 8 && VBv == 4) { constexpr int KB = 8, VB = 4; CALL; } \
    else if (KBv == 8 && VBv == 3) { constexpr int KB = 8, VB = 3; CALL; } \
    else if (KBv == 6 && VBv == 4) { constexpr int KB = 6, VB = 4; CALL; } \
    else if (KBv == 5 && VBv == 5) { constexpr int KB = 5, VB = 5; CALL; } \
    else if (KBv == 4 && VBv == 6) { constexpr int KB = 4, VB = 6; CALL; } \
    else if (KBv == 5 && VBv == 4) { constexpr int KB = 5, VB = 4; CALL; } \
    else if (KBv == 4 && VBv == 4) { constexpr int KB = 4, VB = 4; CALL; } \
    else if (KBv == 4 && VBv == 3) { constexpr int KB = 4, VB = 3; CALL; } \
    else if (KBv == 3 && VBv == 3) { constexpr int KB = 3, VB = 3; CALL; } \
    else return 100;
__global__ void set_pos_kernel(int slot, int pos) { g_kvpos[slot] = pos; }

extern "C" {
// Round 6: position of slot for the next graph replays (stream ordered); `bound` >= every position the captured
// launches must cover (host-side grid sizing).
int moe_kv_set_pos(int slot, int pos, int bound, cudaStream_t st) {
    if (slot < 0 || slot >= KV_SLOTS) return 1;
    h_kvbound[slot] = bound;
    set_pos_kernel<<<1, 1, 0, st>>>(slot, pos);
    return (int)cudaGetLastError();
}
int moe_kv_set_bound(int slot, int bound) {
    if (slot < 0 || slot >= KV_SLOTS) return 1;
    h_kvbound[slot] = bound;
    return 0;
}

int moe_kv_hot_bytes_fmt(int kb, int vb) { return kv_lay(kb, vb).hot; }

int moe_kv_attention_fmt(const void* q, const int* sel, const int* sel_cnt, int T, int pos0, const unsigned long long* table,
                         float scale, int nsplit, const void* gate, void* out, float* pm, float* pl, float* pacc, int kb, int vb,
                         cudaStream_t st) {
    dim3 grid(T, NKV, nsplit);
    KV_FMT_DISPATCH(kb, vb, (attn_tq_kernel<KB, VB><<<grid, 256, 0, st>>>((const bf16*)q, sel, sel_cnt, pos0, table, scale, nsplit,
                                                                          (const bf16*)gate, (bf16*)out, pm, pl, pacc)));
    if (nsplit > 1) {
        dim3 g2(T, NQ);
        attn_combine_rot_kernel<<<g2, 256, 0, st>>>(nsplit, pm, pl, pacc, (const bf16*)gate, (bf16*)out, vb != 8);
    }
    return (int)cudaGetLastError();
}

int moe_kv_attention_mma_fmt(const void* q, const int* sel, const int* sel_cnt, int T, int pos0, const unsigned long long* table,
                             float scale, const void* gate, void* out, const unsigned long long* glocal, int kb, int vb, cudaStream_t st) {
    dim3 grid(T, NKV);
    KV_FMT_DISPATCH(kb, vb, (attn_mma_tq_kernel<KB, VB><<<grid, 128, 0, st>>>((const bf16*)q, sel, sel_cnt, pos0, table, scale,
                                                                              (const bf16*)gate, (bf16*)out, glocal)));
    return (int)cudaGetLastError();
}

int moe_kv_gstage_fmt(const int* sel, const int* sel_cnt, int T, const unsigned long long* table, int ngroups, unsigned long long hot_lo,
                      unsigned long long hot_hi, void* stage, int cap, unsigned long long* glocal, unsigned char* mark, int* count,
                      unsigned long long* src, int copy_ctas, int kb, int vb, cudaStream_t st) {
    KvLay L = kv_lay(kb, vb);
    int gb = kv_gbytes(kb, vb);
    cudaMemsetAsync(mark, 0, (size_t)ngroups, st);
    cudaMemsetAsync(count, 0, 4, st);
    gstage_mark_kernel<<<T, 256, 0, st>>>(sel, sel_cnt, mark);
    gstage_assign_fmt_kernel<<<(ngroups + 255) / 256, 256, 0, st>>>(ngroups, mark, table, glocal, hot_lo, hot_hi, (unsigned long long)stage,
                                                                    cap, count, src, gb);
    gstage_copy_fmt_kernel<<<copy_ctas, 256, 0, st>>>(count, cap, src, (unsigned char*)stage, tq_vb(kb), tq_vb(vb), L.voff, L.ksoff, L.vsoff);
    return (int)cudaGetLastError();
}

int moe_kv_stage_fmt(const int* sel, const int* sel_cnt, int T, const unsigned long long* table, int nblocks, unsigned long long hot_lo,
                     unsigned long long hot_hi, void* stage, int cap, unsigned long long* local, unsigned char* mark, int* count,
                     unsigned long long* src, int copy_ctas, int hot, cudaStream_t st) {
    cudaMemsetAsync(mark, 0, nblocks, st);
    cudaMemsetAsync(count, 0, 4, st);
    stage_mark_kernel<<<T, 256, 0, st>>>(sel, sel_cnt, mark);
    stage_assign_fmt_kernel<<<(nblocks + 255) / 256, 256, 0, st>>>(nblocks, mark, table, local, hot_lo, hot_hi, (unsigned long long)stage, cap,
                                                                   count, src, hot);
    stage_copy_fmt_kernel<<<copy_ctas, 256, 0, st>>>(count, cap, src, (unsigned char*)stage, hot);
    return (int)cudaGetLastError();
}

int moe_kv_idx16_to_tq4(const void* k16, int g0, int n, void* keys8, float* kscale, cudaStream_t st) {
    if (n <= 0) return 0;
    idx16_to_tq4_kernel<<<(n + 3) / 4, 128, 0, st>>>((const bf16*)k16, g0, n, (uint8_t*)keys8, kscale);
    return (int)cudaGetLastError();
}

int moe_kv_tq_encode_test(const float* x, int n, int dim, int bits, unsigned char* codes, float* gains, cudaStream_t st) {
    if (n <= 0) return 0;
    tq_encode_test_kernel<<<n, 32, 0, st>>>(x, n, dim, bits, codes, gains);
    return (int)cudaGetLastError();
}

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
                const unsigned long long* table, void* ring, int ring_mask, const int* rpos, int kfmt, int vfmt, float* qidx_rot,
                cudaStream_t st) {
    post_kernel<<<T, 256, 0, st>>>((const bf16*)proj, PROJ_W, pos0, inv_freq, mscale, (const bf16*)qnw, (const bf16*)knw,
                                   (const bf16*)iqnw, eps, (bf16*)q_out, (bf16*)gate_out, qidx_out, table, (bf16*)ring,
                                   ring_mask, rpos, kfmt, vfmt, qidx_rot);
    return (int)cudaGetLastError();
}

int moe_kv_compress(const void* ring, int ring_mask, int g0, int n, const float* inv_freq, float mscale, const void* iknw,
                    float eps, void* keys8, float* kscale, void* keys16, int fp8, const int* gpos, cudaStream_t st) {
    // g0 < 0: graph form, n = number of tokens T; up to T/4 + 1 groups complete
    if (g0 < 0) {
        if (gpos) return 7;
        compress_kernel<<<n / 4 + 1, 128, 0, st>>>((const bf16*)ring, ring_mask, g0, inv_freq, mscale, (const bf16*)iknw, eps,
                                                   (uint8_t*)keys8, kscale, (bf16*)keys16, fp8, gpos, n);
        return (int)cudaGetLastError();
    }
    if (n <= 0) return 0;
    compress_kernel<<<n, 128, 0, st>>>((const bf16*)ring, ring_mask, g0, inv_freq, mscale, (const bf16*)iknw, eps,
                                       (uint8_t*)keys8, kscale, (bf16*)keys16, fp8, gpos, 0);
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
    K.k8 = nullptr; K.ks = nullptr; K.k16 = k16; K.fp8 = 0; K.q4 = 0; K.tq = 0; K.lut = nullptr;
    cand_sc[(size_t)r * CAP + i] = score_global(q, K, cand_idx[(size_t)r * CAP + i]);
}

// Select top-512 groups for Tq (<= 8) consecutive query rows starting at absolute position rowpos0.
// fp8: 0 bf16 keys, 1 FP8 keys, 2 q4 keys, 3 FP8 scan of keys8/kscale + bf16 rescore of the candidates with keys16
// (the fallback path, rare, scores with bf16), 4 tq4 keys (scored with the rotated query qrot), 5 tq4 scan (qrot) +
// bf16 rescore (qidx).
int moe_kv_select(const float* qidx, const float* qrot, int Tq, int rowpos0, const void* keys8, const float* kscale, const void* keys16,
                  int fp8, const int* sref, const int* sref_cnt, const MoeKvSelectWs* ws, int* sel, int* sel_cnt, int fallback,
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
    K.tq = fp8 == 4 || fp8 == 5; K.lut = nullptr;
    const bool rerank = fp8 == 3 || fp8 == 5;
    if (rerank && !keys16) return 2;
    if (K.tq && !qrot) return 3;
    const float* qs = K.tq ? qrot : qidx;  // query of the scan
    RowState* rs = (RowState*)ws->rowstate;
    int Gmax = vis_of(hpos_of(rowpos0), Tq - 1);
    static int thr_old = -1;
    if (thr_old < 0) { const char* e = getenv("MOE_IDX_THRESH_OLD"); thr_old = (e && e[0] == '1') ? 1 : 0; }
    if (thr_old || Gmax <= CAP || ws->Gstride < PS + SELW) {
        idx_thresh_kernel<<<Tq, 512, 0, st>>>(qs, rowpos0, K, sref, sref_cnt, ws->mode, ws->thr, ws->cand_cnt, rs, ws->ghist);
    } else {
        idx_thr_sample_kernel<<<dim3(PS / 128 + SELW / 128, Tq), 128, 0, st>>>(qs, rowpos0, K, sref, sref_cnt, ws->scratch, ws->Gstride);
        idx_thr_final_kernel<<<Tq, 512, 0, st>>>(rowpos0, sref_cnt, ws->mode, ws->thr, ws->cand_cnt, rs, ws->ghist, ws->scratch, ws->Gstride);
    }
    if (Gmax > SELW) {
        static int fast = -1;
        if (fast < 0) { const char* e = getenv("MOE_IDX_SCORE_OLD"); fast = (e && e[0] == '1') ? 0 : 1; }
        const int gs = (Gmax + 127) / 128;
        if (fast && K.fp8 && !K.q4 && !K.tq) {
            if (Tq <= 1) idx_score_fp8_kernel<1><<<gs, 128, 0, st>>>(qs, rowpos0, Tq, Gmax, K.k8, K.ks, ws->mode, ws->thr, ws->cand_cnt, ws->cand_idx, ws->cand_sc);
            else if (Tq <= 2) idx_score_fp8_kernel<2><<<gs, 128, 0, st>>>(qs, rowpos0, Tq, Gmax, K.k8, K.ks, ws->mode, ws->thr, ws->cand_cnt, ws->cand_idx, ws->cand_sc);
            else if (Tq <= 4) idx_score_fp8_kernel<4><<<gs, 128, 0, st>>>(qs, rowpos0, Tq, Gmax, K.k8, K.ks, ws->mode, ws->thr, ws->cand_cnt, ws->cand_idx, ws->cand_sc);
            else idx_score_fp8_kernel<8><<<gs, 128, 0, st>>>(qs, rowpos0, Tq, Gmax, K.k8, K.ks, ws->mode, ws->thr, ws->cand_cnt, ws->cand_idx, ws->cand_sc);
        } else {
            size_t smem = (size_t)Tq * IH * ID * 4 + 128 * 65 * 4;
            idx_score_kernel<<<gs, 128, smem, st>>>(qs, rowpos0, Tq, Gmax, K, ws->mode, ws->thr, ws->cand_cnt,
                                                    ws->cand_idx, ws->cand_sc);
        }
        if (rerank) {
            idx_rescore_kernel<<<dim3(CAP / 128, Tq), 128, 0, st>>>(qidx, K.k16, ws->mode, ws->cand_cnt, ws->cand_idx,
                                                                   ws->cand_sc);
        }
    }
    if (rerank) { K.fp8 = 0; K.tq = 0; qs = qidx; }  // fallback: exact bf16
    size_t ssm = 3 * CAP * 4 + SELW * 4 + 256 * 4;
    idx_select_kernel<<<Tq, 1024, ssm, st>>>(1, rowpos0, ws->mode, ws->cand_cnt, ws->cand_idx, ws->cand_sc, sel, sel_cnt);
    if (fallback && Gmax > SELW) {
        dim3 g1((Gmax + 127) / 128, Tq);
        idx_fb_score_kernel<<<g1, 128, 0, st>>>(qs, rowpos0, ws->Gstride, K, ws->mode, ws->scratch);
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
    K.tq = fp8 == 4; K.lut = nullptr;  // tq4: qidx must be the rotated query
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
__global__ void __launch_bounds__(128) idx16_to_fp8_kernel(const bf16* __restrict__ k16, int g0, uint8_t* keys8, float* kscale, int gT) {
    if (g0 < 0) {
        int p = rpos_of(g0);
        int go = p >> 2;
        if ((int)blockIdx.x >= ((p + gT) >> 2) - go) return;
        g0 = go;
    }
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
    if (g0 < 0) {
        idx16_to_fp8_kernel<<<n / 4 + 1, 128, 0, st>>>((const bf16*)k16, g0, (uint8_t*)keys8, kscale, n);
        return (int)cudaGetLastError();
    }
    if (n <= 0) return 0;
    idx16_to_fp8_kernel<<<n, 128, 0, st>>>((const bf16*)k16, g0, (uint8_t*)keys8, kscale, 0);
    return (int)cudaGetLastError();
}
}
