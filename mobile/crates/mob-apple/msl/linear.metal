// mob-apple: quantized matvec (decode), tiled simdgroup-matrix GEMM (prefill), MoE expert batches.
// Weights are ggml-layout rows ([rows=out][cols=in]); x is f32 [n_tok][cols]; y is f32 [n_tok][rows].
#include "mob_common.h"

// ------------------------------------------------------------------ matvec: n_tok <= 8 per grid row
// threadgroup = MV_NSG simdgroups; each simdgroup owns MV_NR rows; grid = (ceil(rows / (NSG*NR)), ceil(n_tok / MT)).
#define MV_NSG 4
#define MV_NR 2
#define MV_MT 8

MOB_INLINE void mv_impl(const uint QT, device const uchar* w, device const float* x, device float* y,
                        constant MvArgs& a, uint3 tgpig, ushort tiisg, ushort sgitg) {
    const uint rb = mob_row_bytes(QT, a.cols);
    const uint r0 = (tgpig.x * MV_NSG + sgitg) * MV_NR;
    const uint t0 = tgpig.y * MV_MT;
    const uint nt = min(a.n_tok - t0, (uint)MV_MT);
    const uint nch = a.cols / MOB_CHUNK;
    float acc[MV_NR * MV_MT];
    for (uint i = 0; i < MV_NR * MV_MT; ++i) acc[i] = 0.0f;
    for (uint c = 0; c < nch; ++c) {
        for (uint r = 0; r < MV_NR; ++r) {
            const uint row = r0 + r;
            if (row >= a.rows) break;
            float v[8];
            uint idx[8];
            lane_vals(QT, w + (ulong)row * rb, c, tiisg, v, idx);
            for (uint t = 0; t < nt; ++t) {
                device const float* xt = x + (ulong)(t0 + t) * a.cols + c * MOB_CHUNK;
                float s = 0.0f;
                for (uint j = 0; j < 8; ++j) s += v[j] * xt[idx[j]];
                acc[r * MV_MT + t] += s;
            }
        }
    }
    for (uint r = 0; r < MV_NR; ++r) {
        for (uint t = 0; t < MV_MT; ++t) {
            const float s = simd_sum(acc[r * MV_MT + t]);
            if (tiisg == 0 && r0 + r < a.rows && t < nt) y[(ulong)(t0 + t) * a.rows + r0 + r] = s;
        }
    }
}

#define MOB_MV_KERNEL(NAME, QT)                                                                            \
    kernel void NAME(device const uchar* w BUF(0), device const float* x BUF(1), device float* y BUF(2), \
                     constant MvArgs& a BUF(3), MOB_BUILTINS) {                                          \
        mv_impl(QT, w, x, y, a, tgpig, tiisg, sgitg);                                                    \
    }
MOB_MV_KERNEL(mv_q6k, QT_Q6_K)
MOB_MV_KERNEL(mv_q5k, QT_Q5_K)
MOB_MV_KERNEL(mv_q8_0, QT_Q8_0)
MOB_MV_KERNEL(mv_f16, QT_F16)
MOB_MV_KERNEL(mv_bf16, QT_BF16)
MOB_MV_KERNEL(mv_f32, QT_F32)

// ------------------------------------------------------------------ GEMM (prefill): simdgroup 8x8 matrices
// Tile 32 rows x 32 tokens, K step 32, 4 simdgroups (2x2, 16x16 each = 2x2 fragments).
// Threadgroup memory: W tile half[32][32] (2 KB) | X tile float[32][32] (4 KB) | out float[32][32] (4 KB) = 10 KB.
#define MM_R 32
#define MM_T 32
#define MM_K 32

MOB_INLINE void mm_impl(const uint QT, device const uchar* w, device const float* x, device float* y,
                        constant MvArgs& a, threadgroup uchar* shm, uint3 tgpig, uint3 tpitg, ushort sgitg) {
    threadgroup half* Ws = (threadgroup half*)shm;
    threadgroup float* Xs = (threadgroup float*)(shm + MM_R * MM_K * 2);
    threadgroup float* Os = (threadgroup float*)(shm + MM_R * MM_K * 2 + MM_T * MM_K * 4);
    const uint rb = mob_row_bytes(QT, a.cols);
    const uint rbase = tgpig.x * MM_R, tbase = tgpig.y * MM_T;
    const uint tid = tpitg.x;  // 0..127
    const uint lr = tid / 4, lc = (tid % 4) * 8;
    const uint sr = sgitg % 2, st = sgitg / 2;
    simdgroup_float8x8 acc[4];
    for (uint i = 0; i < 4; ++i) acc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint k0 = 0; k0 < a.cols; k0 += MM_K) {
        float v[8];
        if (rbase + lr < a.rows) {
            dequant8(QT, w + (ulong)(rbase + lr) * rb, k0 + lc, v);
        } else {
            for (uint j = 0; j < 8; ++j) v[j] = 0.0f;
        }
        for (uint j = 0; j < 8; ++j) Ws[lr * MM_K + lc + j] = half(v[j]);
        for (uint j = 0; j < 8; ++j)
            Xs[lr * MM_K + lc + j] = (tbase + lr < a.n_tok) ? x[(ulong)(tbase + lr) * a.cols + k0 + lc + j] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < MM_K; kk += 8) {
            simdgroup_half8x8 wa[2];
            simdgroup_float8x8 xb[2];
            for (uint i = 0; i < 2; ++i) simdgroup_load(wa[i], Ws + (sr * 16 + i * 8) * MM_K + kk, MM_K);
            // B(k, t) = X[t][k]: transposed load of the token rows
            for (uint j = 0; j < 2; ++j) simdgroup_load(xb[j], Xs + (st * 16 + j * 8) * MM_K + kk, MM_K, ulong2(0, 0), true);
            for (uint i = 0; i < 2; ++i)
                for (uint j = 0; j < 2; ++j) simdgroup_multiply_accumulate(acc[i * 2 + j], wa[i], xb[j], acc[i * 2 + j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0; i < 2; ++i)
        for (uint j = 0; j < 2; ++j) simdgroup_store(acc[i * 2 + j], Os + (sr * 16 + i * 8) * MM_T + st * 16 + j * 8, MM_T);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < MM_R * MM_T; e += 128) {
        const uint r = e / MM_T, t = e % MM_T;
        if (rbase + r < a.rows && tbase + t < a.n_tok) y[(ulong)(tbase + t) * a.rows + rbase + r] = Os[r * MM_T + t];
    }
}

#define MOB_MM_KERNEL(NAME, QT)                                                                            \
    kernel void NAME(device const uchar* w BUF(0), device const float* x BUF(1), device float* y BUF(2), \
                     constant MvArgs& a BUF(3), threadgroup uchar* shm TGMEM(0), MOB_BUILTINS) {         \
        mm_impl(QT, w, x, y, a, shm, tgpig, tpitg, sgitg);                                               \
    }
MOB_MM_KERNEL(mm_q6k, QT_Q6_K)
MOB_MM_KERNEL(mm_q5k, QT_Q5_K)
MOB_MM_KERNEL(mm_q8_0, QT_Q8_0)
MOB_MM_KERNEL(mm_f16, QT_F16)
MOB_MM_KERNEL(mm_bf16, QT_BF16)
MOB_MM_KERNEL(mm_f32, QT_F32)

// ------------------------------------------------------------------ M5 Neural Accelerator GEMM (Metal 4 tensor ops)
// UNVERIFIED (no Mac / no Metal 4 compiler here): compiled only when the host library is built with
// -std=metal4.0 -DMOB_MPP=1 and the device reports MTLGPUFamilyMetal4 + Apple10 (M5). Same dequant-to-threadgroup
// scheme as mm_impl, but the 64x32 tile product runs through mpp::tensor_ops::matmul2d (C = X * W^T,
// M = tokens, N = rows, K = 64) so it can use the per-core neural accelerators. The host falls back to mm_* if the
// pipeline fails to build. API spelling follows Apple's "Metal Performance Primitives Programming Guide" (2026-03)
// and llama.cpp's Metal 4 probe kernel.
#if defined(MOB_METAL) && defined(MOB_MPP)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#define MPP_T 32
#define MPP_R 64
#define MPP_K 64
MOB_INLINE void mm_mpp_impl(const uint QT, device const uchar* w, device const float* x, device float* y,
                            constant MvArgs& a, threadgroup uchar* shm, uint3 tgpig, uint3 tpitg) {
    threadgroup half* Ws = (threadgroup half*)shm;                      // [MPP_R][MPP_K]
    threadgroup half* Xs = (threadgroup half*)(shm + MPP_R * MPP_K * 2);  // [MPP_T][MPP_K]
    const uint rb = mob_row_bytes(QT, a.cols);
    const uint rbase = tgpig.x * MPP_R, tbase = tgpig.y * MPP_T;
    auto tW = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(Ws, dextents<int32_t, 2>(MPP_K, MPP_R));
    auto tX = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(Xs, dextents<int32_t, 2>(MPP_K, MPP_T));
    constexpr auto desc = matmul2d_descriptor(MPP_T, MPP_R, MPP_K, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cT = op.get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>();
    for (uint i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;
    const uint tid = tpitg.x;  // 128 threads
    for (uint k0 = 0; k0 < a.cols; k0 += MPP_K) {
        for (uint e = tid; e < MPP_R * (MPP_K / 8); e += 128) {
            const uint r = e / (MPP_K / 8), c8 = (e % (MPP_K / 8)) * 8;
            float v[8];
            if (rbase + r < a.rows) dequant8(QT, w + (ulong)(rbase + r) * rb, k0 + c8, v);
            else for (uint j = 0; j < 8; ++j) v[j] = 0.0f;
            for (uint j = 0; j < 8; ++j) Ws[r * MPP_K + c8 + j] = half(v[j]);
        }
        for (uint e = tid; e < MPP_T * MPP_K; e += 128) {
            const uint t = e / MPP_K, c = e % MPP_K;
            Xs[e] = half((tbase + t < a.n_tok) ? x[(ulong)(tbase + t) * a.cols + k0 + c] : 0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tX, tW, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto tY = tensor<device float, dextents<int32_t, 2>, tensor_inline>(y, dextents<int32_t, 2>(a.rows, a.n_tok));
    auto tYs = tY.slice(rbase, tbase);
    cT.store(tYs);
}
#define MOB_MPP_KERNEL(NAME, QT)                                                                           \
    kernel void NAME(device const uchar* w BUF(0), device const float* x BUF(1), device float* y BUF(2), \
                     constant MvArgs& a BUF(3), threadgroup uchar* shm TGMEM(0), MOB_BUILTINS) {         \
        mm_mpp_impl(QT, w, x, y, a, shm, tgpig, tpitg);                                                  \
    }
MOB_MPP_KERNEL(mm_mpp_q6k, QT_Q6_K)
MOB_MPP_KERNEL(mm_mpp_q5k, QT_Q5_K)
MOB_MPP_KERNEL(mm_mpp_q8_0, QT_Q8_0)
#endif

// ------------------------------------------------------------------ MoE experts (decode / small batches)
// Jobs are sorted by token on the host. Step 1: h[j][r] = silu(gate_j[r] . x_tok) * (up_j[r] . x_tok).
// grid = (ceil(inter / (NSG*NR)), n_jobs). Weights are addressed as base buffer + per-job byte offset, so all routed
// experts of one dispatch live in one buffer (the unified-memory expert cache arena, or one mmap window).
kernel void moe_gate_up(device const uchar* gbuf BUF(0), device const uchar* ubuf BUF(1), device const float* x BUF(2),
                        device float* h BUF(3), device const MoeJobDesc* jobs BUF(4), constant MoeArgs& a BUF(5),
                        MOB_BUILTINS) {
    const uint j = tgpig.y;
    const MoeJobDesc jd = jobs[j];
    const uint grb = mob_row_bytes(jd.gate_qt, a.hidden), urb = mob_row_bytes(jd.up_qt, a.hidden);
    device const float* xt = x + (ulong)jd.token * a.hidden;
    const uint r0 = (tgpig.x * MV_NSG + sgitg) * MV_NR;
    float ag[MV_NR], au[MV_NR];
    for (uint r = 0; r < MV_NR; ++r) ag[r] = au[r] = 0.0f;
    for (uint c = 0; c < a.hidden / MOB_CHUNK; ++c) {
        for (uint r = 0; r < MV_NR; ++r) {
            const uint row = r0 + r;
            if (row >= a.inter) break;
            float v[8];
            uint idx[8];
            lane_vals(jd.gate_qt, gbuf + jd.gate_off + (ulong)row * grb, c, tiisg, v, idx);
            float s = 0.0f;
            for (uint e = 0; e < 8; ++e) s += v[e] * xt[c * MOB_CHUNK + idx[e]];
            ag[r] += s;
            lane_vals(jd.up_qt, ubuf + jd.up_off + (ulong)row * urb, c, tiisg, v, idx);
            s = 0.0f;
            for (uint e = 0; e < 8; ++e) s += v[e] * xt[c * MOB_CHUNK + idx[e]];
            au[r] += s;
        }
    }
    for (uint r = 0; r < MV_NR; ++r) {
        const float g = simd_sum(ag[r]);
        const float u = simd_sum(au[r]);
        if (tiisg == 0 && r0 + r < a.inter) h[(ulong)j * a.inter + r0 + r] = mob_silu(g) * u;
    }
}

// Step 2: y[tok][r] += sum_j weight_j * (down_j[r] . h[j]). One simdgroup owns NR output rows for all jobs, so the
// accumulation needs no atomics. grid = ceil(hidden / (NSG*NR)).
kernel void moe_down(device const uchar* dbuf BUF(0), device const float* h BUF(1), device float* y BUF(2),
                     device const MoeJobDesc* jobs BUF(3), constant MoeArgs& a BUF(4), MOB_BUILTINS) {
    const uint r0 = (tgpig.x * MV_NSG + sgitg) * MV_NR;
    float acc[MV_NR];
    for (uint r = 0; r < MV_NR; ++r) acc[r] = 0.0f;
    uint cur = a.n_jobs ? jobs[0].token : 0;
    for (uint j = 0; j < a.n_jobs; ++j) {
        const MoeJobDesc jd = jobs[j];
        if (jd.token != cur) {
            for (uint r = 0; r < MV_NR; ++r) {
                const float s = simd_sum(acc[r]);
                if (tiisg == 0 && r0 + r < a.hidden) y[(ulong)cur * a.hidden + r0 + r] += s;
                acc[r] = 0.0f;
            }
            cur = jd.token;
        }
        const uint drb = mob_row_bytes(jd.down_qt, a.inter);
        device const float* hj = h + (ulong)j * a.inter;
        for (uint c = 0; c < a.inter / MOB_CHUNK; ++c) {
            for (uint r = 0; r < MV_NR; ++r) {
                const uint row = r0 + r;
                if (row >= a.hidden) break;
                float v[8];
                uint idx[8];
                lane_vals(jd.down_qt, dbuf + jd.down_off + (ulong)row * drb, c, tiisg, v, idx);
                float s = 0.0f;
                for (uint e = 0; e < 8; ++e) s += v[e] * hj[c * MOB_CHUNK + idx[e]];
                acc[r] += jd.weight * s;
            }
        }
    }
    for (uint r = 0; r < MV_NR; ++r) {
        const float s = simd_sum(acc[r]);
        if (tiisg == 0 && r0 + r < a.hidden && a.n_jobs) y[(ulong)cur * a.hidden + r0 + r] += s;
    }
}

// ------------------------------------------------------------------ MoE, batched over tokens (decode T=1, MTP verify T=2..8)
// A job is one expert with up to MOE_BT tokens: each weight row chunk is dequantized once and dotted with every token,
// so an expert picked by several verify tokens costs its bytes once (the per-(token, expert) kernels above read it
// once per token). Bindless: the job table holds absolute weight addresses, so ONE dispatch covers every expert of the
// layer (routed + shared), wherever each lives (expert arena, mmap no-copy buffers); the host declares the buffers
// with useResource. 2 launches per MoE layer instead of 2 per expert. h layout: h[(job * MOE_BT + t) * inter + row].  grid = (ceil(inter / (NSG*NR)), n_jobs).
kernel void moe_gate_up_b(device const float* x BUF(0), device float* h BUF(1), device const MoeBJob* jobs BUF(2),
                          constant MoeArgs& a BUF(3), MOB_BUILTINS) {
    const uint j = tgpig.y;
    const MoeBJob jd = jobs[j];
    const uint grb = mob_row_bytes(jd.gate_qt, a.hidden), urb = mob_row_bytes(jd.up_qt, a.hidden);
    const uint r0 = (tgpig.x * MV_NSG + sgitg) * MV_NR;
    float ag[MV_NR * MOE_BT], au[MV_NR * MOE_BT];
    for (uint i = 0; i < MV_NR * MOE_BT; ++i) ag[i] = au[i] = 0.0f;
    for (uint c = 0; c < a.hidden / MOB_CHUNK; ++c) {
        for (uint r = 0; r < MV_NR; ++r) {
            const uint row = r0 + r;
            if (row >= a.inter) break;
            float vg[8], vu[8];
            uint ig[8], iu[8];
            lane_vals(jd.gate_qt, jd.gate + (ulong)row * grb, c, tiisg, vg, ig);
            lane_vals(jd.up_qt, jd.up + (ulong)row * urb, c, tiisg, vu, iu);
            for (uint t = 0; t < jd.nt; ++t) {
                device const float* xt = x + (ulong)jd.tok[t] * a.hidden + c * MOB_CHUNK;
                float sg = 0.0f, su = 0.0f;
                for (uint e = 0; e < 8; ++e) {
                    sg += vg[e] * xt[ig[e]];
                    su += vu[e] * xt[iu[e]];
                }
                ag[r * MOE_BT + t] += sg;
                au[r * MOE_BT + t] += su;
            }
        }
    }
    for (uint r = 0; r < MV_NR; ++r) {
        for (uint t = 0; t < MOE_BT; ++t) {
            const float g = simd_sum(ag[r * MOE_BT + t]);
            const float u = simd_sum(au[r * MOE_BT + t]);
            if (tiisg == 0 && r0 + r < a.inter && t < jd.nt) h[((ulong)j * MOE_BT + t) * a.inter + r0 + r] = mob_silu(g) * u;
        }
    }
}

// y[tok][r] += sum_jobs sum_t w_t * (down_job[r] . h[job][t]); every token of the call (a.pad = n_tok <= MOE_TMAX) is
// accumulated in registers, one simdgroup per NR output rows => no atomics, each down row read once per expert.
kernel void moe_down_b(device const float* h BUF(0), device float* y BUF(1), device const MoeBJob* jobs BUF(2),
                       constant MoeArgs& a BUF(3), MOB_BUILTINS) {
    const uint r0 = (tgpig.x * MV_NSG + sgitg) * MV_NR;
    float acc[MV_NR * MOE_TMAX];
    for (uint i = 0; i < MV_NR * MOE_TMAX; ++i) acc[i] = 0.0f;
    for (uint j = 0; j < a.n_jobs; ++j) {
        const MoeBJob jd = jobs[j];
        const uint drb = mob_row_bytes(jd.down_qt, a.inter);
        for (uint c = 0; c < a.inter / MOB_CHUNK; ++c) {
            for (uint r = 0; r < MV_NR; ++r) {
                const uint row = r0 + r;
                if (row >= a.hidden) break;
                float v[8];
                uint idx[8];
                lane_vals(jd.down_qt, jd.down + (ulong)row * drb, c, tiisg, v, idx);
                for (uint t = 0; t < jd.nt; ++t) {
                    device const float* hj = h + ((ulong)j * MOE_BT + t) * a.inter + c * MOB_CHUNK;
                    float s = 0.0f;
                    for (uint e = 0; e < 8; ++e) s += v[e] * hj[idx[e]];
                    const float ws = jd.w[t] * s;
                    const uint tk = jd.tok[t];
                    for (uint tt = 0; tt < MOE_TMAX; ++tt) acc[r * MOE_TMAX + tt] += (tt == tk) ? ws : 0.0f;
                }
            }
        }
    }
    for (uint r = 0; r < MV_NR; ++r) {
        for (uint t = 0; t < MOE_TMAX; ++t) {
            const float s = simd_sum(acc[r * MOE_TMAX + t]);
            if (tiisg == 0 && r0 + r < a.hidden && t < a.pad) y[(ulong)t * a.hidden + r0 + r] += s;
        }
    }
}
