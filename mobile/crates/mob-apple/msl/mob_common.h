// mob-apple: shared MSL header. Compiles as Metal Shading Language (on a Mac, __METAL_VERSION__ defined)
// and as host C++17 through shim/msl_shim.hpp (Windows/Linux functional tests).
//
// Kernel-writing rules that keep both compilers happy (see NOTES.md):
//  * shared memory only via a `threadgroup T* shm TGMEM(0)` kernel argument (no threadgroup arrays in bodies);
//  * builtins only via MOB_BUILTINS (tgpig, tpitg, ntg, tiisg, sgitg);
//  * simd_* reductions and barriers in simdgroup/threadgroup-uniform control flow;
//  * scalar types + simdgroup matrices only (no float4/half4 vector types);
//  * half/bfloat values are converted to float immediately (bf16 is handled as raw ushort bits).
#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
#define MOB_METAL 1
#define BUF(n) [[buffer(n)]]
#define TGMEM(n) [[threadgroup(n)]]
#define MOB_BUILTINS                                                                                      \
    uint3 tgpig [[threadgroup_position_in_grid]], uint3 tpitg [[thread_position_in_threadgroup]],         \
        uint3 ntg [[threads_per_threadgroup]], ushort tiisg [[thread_index_in_simdgroup]],                \
        ushort sgitg [[simdgroup_index_in_threadgroup]]
typedef char i8;
#define MOB_INLINE inline
#else
#include "../shim/msl_shim.hpp"
#endif

// ------------------------------------------------------------------ ggml quant type ids (= GGUF ids)
#define QT_F32 0
#define QT_F16 1
#define QT_Q5_K 13
#define QT_Q6_K 14
#define QT_Q8_0 8
#define QT_BF16 30

// rows are processed in "chunks" of 256 columns: every simdgroup lane owns 8 values of each chunk.
#define MOB_CHUNK 256

MOB_INLINE float mob_f16(device const uchar* p) {
    return float(*(device const half*)p);
}
MOB_INLINE float mob_bf16_bits(ushort b) {
    return as_type<float>(uint(b) << 16);
}

MOB_INLINE uint mob_row_bytes(uint qt, uint cols) {
    switch (qt) {
        case QT_F32: return cols * 4;
        case QT_F16: return cols * 2;
        case QT_BF16: return cols * 2;
        case QT_Q8_0: return cols / 32 * 34;
        case QT_Q5_K: return cols / 256 * 176;
        case QT_Q6_K: return cols / 256 * 210;
    }
    return 0;
}

// ------------------------------------------------------------------ per-lane dequant of one 256-column chunk
// lane_vals: the 8 values lane `lane` owns in chunk `c` of a row, plus their column offsets inside the chunk.

// Q6_K block (210 B): ql[128] qh[64] scales[16] (int8) d (f16). Lane: half = lane/16, l in {2m, 2m+1}, m = lane%16;
// each l gives 4 values at l, l+32, l+64, l+96 (+128*half).
MOB_INLINE void lane_vals_q6k(device const uchar* row, uint c, ushort lane, thread float* v, thread uint* idx) {
    device const uchar* b = row + c * 210;
    const float d = mob_f16(b + 208);
    const uint hf = lane / 16;
    const uint l0 = (lane % 16) * 2;
    device const uchar* ql = b + hf * 64;
    device const uchar* qh = b + 128 + hf * 32;
    device const i8* sc = (device const i8*)(b + 192) + hf * 8;
    for (uint j = 0; j < 2; ++j) {
        const uint l = l0 + j;
        const uint is = l / 16;
        const int q1 = int((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
        const int q2 = int((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
        const int q3 = int((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
        const int q4 = int((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
        v[j * 4 + 0] = d * float(sc[is + 0]) * float(q1);
        v[j * 4 + 1] = d * float(sc[is + 2]) * float(q2);
        v[j * 4 + 2] = d * float(sc[is + 4]) * float(q3);
        v[j * 4 + 3] = d * float(sc[is + 6]) * float(q4);
        idx[j * 4 + 0] = hf * 128 + l;
        idx[j * 4 + 1] = hf * 128 + l + 32;
        idx[j * 4 + 2] = hf * 128 + l + 64;
        idx[j * 4 + 3] = hf * 128 + l + 96;
    }
}

MOB_INLINE void q5k_scale_min(uint j, device const uchar* q, thread uint& d, thread uint& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// Q5_K block (176 B): d f16, dmin f16, scales[12], qh[32], qs[128]. 4 groups of 64; lane: g = lane/8, l = 4*(lane%8)+0..3;
// low nibble -> col g*64+l (scale 2g), high nibble -> col g*64+32+l (scale 2g+1).
MOB_INLINE void lane_vals_q5k(device const uchar* row, uint c, ushort lane, thread float* v, thread uint* idx) {
    device const uchar* b = row + c * 176;
    const float d = mob_f16(b);
    const float dmin = mob_f16(b + 2);
    device const uchar* scales = b + 4;
    device const uchar* qh = b + 16;
    const uint g = lane / 8;
    device const uchar* qs = b + 48 + g * 32;
    uint s1, m1, s2, m2;
    q5k_scale_min(2 * g, scales, s1, m1);
    q5k_scale_min(2 * g + 1, scales, s2, m2);
    const float d1 = d * float(s1), mm1 = dmin * float(m1);
    const float d2 = d * float(s2), mm2 = dmin * float(m2);
    const uint u1 = 1u << (2 * g), u2 = 2u << (2 * g);
    const uint l0 = (lane % 8) * 4;
    for (uint j = 0; j < 4; ++j) {
        const uint l = l0 + j;
        v[j] = d1 * float((qs[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - mm1;
        v[4 + j] = d2 * float((qs[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - mm2;
        idx[j] = g * 64 + l;
        idx[4 + j] = g * 64 + 32 + l;
    }
}

// Q8_0 block (34 B): d f16, qs[32] int8. Chunk = 8 blocks; lane -> block lane/4, values 8*(lane%4)..+8.
MOB_INLINE void lane_vals_q8_0(device const uchar* row, uint c, ushort lane, thread float* v, thread uint* idx) {
    device const uchar* b = row + (c * 8 + lane / 4) * 34;
    const float d = mob_f16(b);
    device const i8* qs = (device const i8*)(b + 2) + (lane % 4) * 8;
    for (uint j = 0; j < 8; ++j) {
        v[j] = d * float(qs[j]);
        idx[j] = (lane / 4) * 32 + (lane % 4) * 8 + j;
    }
}

MOB_INLINE void lane_vals_f32(device const uchar* row, uint c, ushort lane, thread float* v, thread uint* idx) {
    device const float* p = (device const float*)row + c * 256 + lane * 8;
    for (uint j = 0; j < 8; ++j) {
        v[j] = p[j];
        idx[j] = lane * 8 + j;
    }
}
MOB_INLINE void lane_vals_f16(device const uchar* row, uint c, ushort lane, thread float* v, thread uint* idx) {
    device const half* p = (device const half*)row + c * 256 + lane * 8;
    for (uint j = 0; j < 8; ++j) {
        v[j] = float(p[j]);
        idx[j] = lane * 8 + j;
    }
}
MOB_INLINE void lane_vals_bf16(device const uchar* row, uint c, ushort lane, thread float* v, thread uint* idx) {
    device const ushort* p = (device const ushort*)row + c * 256 + lane * 8;
    for (uint j = 0; j < 8; ++j) {
        v[j] = mob_bf16_bits(p[j]);
        idx[j] = lane * 8 + j;
    }
}

MOB_INLINE void lane_vals(uint qt, device const uchar* row, uint c, ushort lane, thread float* v, thread uint* idx) {
    switch (qt) {
        case QT_Q6_K: lane_vals_q6k(row, c, lane, v, idx); break;
        case QT_Q5_K: lane_vals_q5k(row, c, lane, v, idx); break;
        case QT_Q8_0: lane_vals_q8_0(row, c, lane, v, idx); break;
        case QT_F16: lane_vals_f16(row, c, lane, v, idx); break;
        case QT_BF16: lane_vals_bf16(row, c, lane, v, idx); break;
        default: lane_vals_f32(row, c, lane, v, idx); break;
    }
}

// Scalar dequant of element i of a row (used by the tiled GEMM loaders; 8 consecutive elements per call).
MOB_INLINE void dequant8(uint qt, device const uchar* row, uint i0, thread float* out) {
    if (qt == QT_F32) {
        for (uint j = 0; j < 8; ++j) out[j] = ((device const float*)row)[i0 + j];
    } else if (qt == QT_F16) {
        for (uint j = 0; j < 8; ++j) out[j] = float(((device const half*)row)[i0 + j]);
    } else if (qt == QT_BF16) {
        for (uint j = 0; j < 8; ++j) out[j] = mob_bf16_bits(((device const ushort*)row)[i0 + j]);
    } else if (qt == QT_Q8_0) {
        device const uchar* b = row + (i0 / 32) * 34;
        const float d = mob_f16(b);
        device const i8* qs = (device const i8*)(b + 2) + (i0 % 32);
        for (uint j = 0; j < 8; ++j) out[j] = d * float(qs[j]);
    } else if (qt == QT_Q6_K) {
        device const uchar* b = row + (i0 / 256) * 210;
        const float d = mob_f16(b + 208);
        device const i8* sc = (device const i8*)(b + 192);
        for (uint j = 0; j < 8; ++j) {
            const uint e = (i0 % 256) + j;
            const uint hf = e / 128, r = e % 128, quad = r / 32, l = r % 32;
            const uchar qlb = b[hf * 64 + l + ((quad & 1) ? 32 : 0)];
            const uchar qhb = b[128 + hf * 32 + l];
            const uint lo = (quad < 2) ? (qlb & 0xF) : (qlb >> 4);
            const uint hi = (qhb >> (2 * quad)) & 3;
            const int q = int(lo | (hi << 4)) - 32;
            out[j] = d * float(sc[hf * 8 + l / 16 + 2 * quad]) * float(q);
        }
    } else {  // Q5_K
        device const uchar* b = row + (i0 / 256) * 176;
        const float d = mob_f16(b), dmin = mob_f16(b + 2);
        for (uint j = 0; j < 8; ++j) {
            const uint e = (i0 % 256) + j;
            const uint g = e / 64, r = e % 64, hiq = r / 32, l = r % 32;
            uint s, m;
            q5k_scale_min(2 * g + hiq, b + 4, s, m);
            const uchar q = b[48 + g * 32 + l];
            const uint lo = hiq ? (q >> 4) : (q & 0xF);
            const uint hb = (b[16 + l] >> (2 * g + hiq)) & 1;
            out[j] = d * float(s) * float(lo + 16 * hb) - dmin * float(m);
        }
    }
}

MOB_INLINE float mob_silu(float x) {
    return x / (1.0f + exp(-x));
}
MOB_INLINE float mob_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

// ------------------------------------------------------------------ argument structs (mirrored by #[repr(C)] in src/kernels.rs)
struct MvArgs {
    uint rows;
    uint cols;
    uint n_tok;
    uint qt;
};

struct MoeJobDesc {  // one (token, expert) pair; offsets are byte offsets into the bound gate/up/down buffers
    ulong gate_off;
    ulong up_off;
    ulong down_off;
    uint gate_qt;
    uint up_qt;
    uint down_qt;
    uint token;
    float weight;
    uint pad;
};
struct MoeArgs {
    uint n_jobs;
    uint hidden;
    uint inter;
    uint pad;  // batched kernels: n_tok of the call (<= MOE_TMAX)
};
// Batched (MTP-verify) MoE: one job = one expert applied to up to MOE_BT tokens, so its weights are read once.
#define MOE_BT 4
#define MOE_TMAX 8
struct MoeBJob {  // bindless: absolute weight addresses (Metal 3 gpuAddress / host pointer in the shim)
    device const uchar* gate;
    device const uchar* up;
    device const uchar* down;
    uint gate_qt;
    uint up_qt;
    uint down_qt;
    uint nt;
    uint tok[MOE_BT];
    float w[MOE_BT];
};

struct NormArgs {
    uint rows;
    uint n;
    uint group;
    float eps;
    uint act;  // RmsNormGated: 0 sigmoid, 1 silu
    uint pad0;
    uint pad1;
    uint pad2;
};

struct RopeArgs {
    uint n_tok;
    uint n_heads;
    uint head_dim;
    uint rot_dims;
    float theta;
    float attn_scale;  // MRoPE/YaRN attention scaling multiplier on cos/sin (1.0 for plain RoPE)
    uint sec0;         // MRoPE interleaved sections (11, 11, 10); sec0 = 0 -> plain positions
    uint sec1;
    uint sec2;
    uint pad0;
    uint pad1;
    uint pad2;
};

// device-resident forward ops (mob_core::ResOp); field use per kernel in misc.metal
struct ResArgs {
    uint n_tok;
    uint n;
    uint a0;
    uint a1;
    uint a2;
    uint a3;
    uint flag;
    float alpha;
};
struct EwArgs {
    uint n;
    float alpha;
    uint rows;
    uint cols;
};

struct TopKArgs {
    uint rows;
    uint n;
    uint k;
    uint order;  // 0: by value descending (ties: lower index first); 1: indices ascending
};

struct ConvArgs {
    uint n_tok;
    uint channels;
    uint ksize;
    uint dilation;
    uint silu;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct DnArgs {
    uint n_tok;
    uint hv;
    uint dk;
    uint dv;
};

struct QsaArgs {
    uint n_tok;
    uint heads;  // indexer heads / attention q heads
    uint d;      // indexer dim / head dim
    uint n_groups;
    uint n_kv;
    uint n_sel;
    uint kv_len;
    uint pad;
};

struct HcArgs {
    uint n_tok;
    uint streams;
    uint hidden;
    uint pad;
};
