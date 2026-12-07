// FP8 x FP8 tensor-core GEMM (sm_89 mma.sync m16n8k32 e4m3, f32 accumulate) for prefill (W8A8 block FP8,
// the DeepSeek/vLLM scheme for 128x128-block FP8 checkpoints):
//   activations: fp8 e4m3 with one f32 scale per (row, 128 columns)   (quant_rows below)
//   weights:     fp8 e4m3 with one f32 scale per (128 rows, 128 columns)
//   y[m, n] = sum_kb sa[m, kb] * sw[n/128, kb] * sum_{k in kb} a[m, k] * w[n, k]
// Each 128-wide k block is accumulated exactly in a partial f32 fragment and then scaled into the result.
//
// Modes (epilogues):
//   G8_F32     y f32 [M, N] (ldy), optional accumulate
//   G8_SILU_Q  gate/up: tile columns [0,128) come from w0 (gate) rows n0.., [128,256) from w1 (up) rows n0..;
//              h = bf16(silu(bf16 g)) * bf16(u) (same roundings as the decode expert kernel), quantized to
//              fp8 per (row, 128 cols): hq [M, N] (ldh bytes) + hs [M, N/128] (ldhs)
//   G8_SCATTER out[idx[m], n] += wt[m] * bf16(v)   (f32 atomics: several experts per token)
// Grouped launches (MoE): a tile table gives each blockIdx.y an A row range (<= BM rows, contiguous in the
// expert-sorted activation matrix) and a weight set (expert pointers).
#include "common.cuh"

enum { G8_F32 = 0, G8_SILU_Q = 1, G8_SCATTER = 2 };

struct G8Set {
    const uint8_t* w0;
    const float* s0;
    const uint8_t* w1;
    const float* s1;
};

struct G8Tile {
    int row0;
    int rows;
    int set;
    int pad;
};

struct G8Args {
    const uint8_t* a;  // fp8 [M, K], row stride lda bytes
    int lda;
    const float* sa;  // [M, K/128], row stride ldsa
    int ldsa;
    int M, N, K;  // N = rows of w0 (SILU: rows of w0 == rows of w1 == h width)
    G8Set set;     // non-grouped launches
    const G8Set* sets;
    const G8Tile* tiles;  // grouped launches (nullptr: blockIdx.y = dense m tile)
    int mode;
    float* y;
    int ldy;
    int accumulate;
    uint8_t* hq;
    int ldh;
    float* hs;
    int ldhs;
    const int* idx;
    const float* wt;
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, int src_bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes));
}
__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src, int src_bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void mma_fp8(float* d, const uint32_t* a, const uint32_t* b) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// swizzled byte offset of 16-byte chunk c of row r in a [rows][128 B] tile
__device__ __forceinline__ int swz(int r, int c) { return r * 128 + ((c ^ (r & 7)) << 4); }

// BM x BN tile, BK = 128 (one scale block), WM x WN warps.
template <int BM, int BN, int WM, int WN, int STAGES, int MODE>
__global__ void __launch_bounds__(WM* WN * 32) gemm8_kernel(G8Args g) {
    constexpr int NTH = WM * WN * 32;
    constexpr int WTM = BM / WM, WTN = BN / WN;
    constexpr int MT = WTM / 16, NT = WTN / 8;
    static_assert(NT % 2 == 0, "NT even");
    constexpr int A_BYTES = BM * 128, B_BYTES = BN * 128;
    constexpr int STAGE_BYTES = A_BYTES + B_BYTES + BM * 4;
    extern __shared__ __align__(128) uint8_t smem[];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = (warp / WN) * WTM, wn = (warp % WN) * WTN;

    // ---- tile -> rows / weights
    int row0, rows;
    G8Set ws;
    if (g.tiles) {
        G8Tile t = g.tiles[blockIdx.y];
        row0 = t.row0;
        rows = t.rows;
        ws = g.sets[t.set];
    } else {
        row0 = blockIdx.y * BM;
        rows = min(BM, g.M - row0);
        ws = g.set;
    }
    const int K = g.K, KB = K >> 7;
    // B tile rows: MODE SILU: [0,BN/2) <- w0 rows nb.., [BN/2,BN) <- w1 rows nb..; else [0,BN) <- w0 rows nb..
    const int nb = (MODE == G8_SILU_Q) ? blockIdx.x * (BN / 2) : blockIdx.x * BN;
    const int nvalid = g.N - nb;  // rows of each source still in range

    auto load_stage = [&](int stage, int kb) {
        uint8_t* As = smem + stage * STAGE_BYTES;
        uint8_t* Bs = As + A_BYTES;
        float* Ss = reinterpret_cast<float*>(Bs + B_BYTES);
        const int k0 = kb << 7;
#pragma unroll
        for (int i = 0; i < (BM * 8 + NTH - 1) / NTH; ++i) {
            int c = tid + i * NTH;
            if (c < BM * 8) {
                int r = c >> 3, cc = c & 7;
                bool ok = r < rows;
                const uint8_t* src = g.a + (size_t)(row0 + (ok ? r : 0)) * g.lda + k0 + cc * 16;
                cp_async16(smem_u32(As + swz(r, cc)), src, ok ? 16 : 0);
            }
        }
#pragma unroll
        for (int i = 0; i < (BN * 8 + NTH - 1) / NTH; ++i) {
            int c = tid + i * NTH;
            if (c < BN * 8) {
                int r = c >> 3, cc = c & 7;
                const uint8_t* w;
                int rr;
                if (MODE == G8_SILU_Q) {
                    w = r < BN / 2 ? ws.w0 : ws.w1;
                    rr = r < BN / 2 ? r : r - BN / 2;
                } else {
                    w = ws.w0;
                    rr = r;
                }
                bool ok = rr < nvalid;
                const uint8_t* src = w + (size_t)(nb + (ok ? rr : 0)) * K + k0 + cc * 16;
                cp_async16(smem_u32(Bs + swz(r, cc)), src, ok ? 16 : 0);
            }
        }
        if (tid < BM) {
            bool ok = tid < rows;
            cp_async4(smem_u32(Ss + tid), g.sa + (size_t)(row0 + (ok ? tid : 0)) * g.ldsa + kb, ok ? 4 : 0);
        }
    };

    float acc[MT][NT][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[i][j][q] = 0.f;

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < KB) load_stage(s, s);
        cp_commit();
    }

    // weight scale row block for this warp's columns
    const bool upper = (MODE == G8_SILU_Q) && (wn >= BN / 2);
    const float* sw = upper ? ws.s1 : ws.s0;
    const size_t sw_row = (size_t)(nb >> 7) * KB;

    for (int kb = 0; kb < KB; ++kb) {
        cp_wait<STAGES - 2>();
        __syncthreads();
        {
            int nk = kb + STAGES - 1;
            if (nk < KB) load_stage(nk % STAGES, nk);
            cp_commit();
        }
        const int stage = kb % STAGES;
        const uint8_t* As = smem + stage * STAGE_BYTES;
        const uint8_t* Bs = As + A_BYTES;
        const float* Ss = reinterpret_cast<const float*>(Bs + B_BYTES);
        float part[MT][NT][4];
#pragma unroll
        for (int i = 0; i < MT; ++i)
#pragma unroll
            for (int j = 0; j < NT; ++j)
#pragma unroll
                for (int q = 0; q < 4; ++q) part[i][j][q] = 0.f;
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            uint32_t af[MT][4], bfr[NT][2];
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                int r = wm + i * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                int c = kk * 2 + (lane >> 4);
                ldsm_x4(smem_u32(As + swz(r, c)), af[i][0], af[i][1], af[i][2], af[i][3]);
            }
#pragma unroll
            for (int j = 0; j < NT / 2; ++j) {
                int r = wn + j * 16 + (lane & 7) + (lane >> 4) * 8;
                int c = kk * 2 + ((lane >> 3) & 1);
                ldsm_x4(smem_u32(Bs + swz(r, c)), bfr[2 * j][0], bfr[2 * j][1], bfr[2 * j + 1][0], bfr[2 * j + 1][1]);
            }
#pragma unroll
            for (int i = 0; i < MT; ++i)
#pragma unroll
                for (int j = 0; j < NT; ++j) mma_fp8(part[i][j], af[i], bfr[j]);
        }
        const float swv = __ldg(sw + sw_row + kb);
#pragma unroll
        for (int i = 0; i < MT; ++i) {
            const int r = wm + i * 16 + (lane >> 2);
            const float f0 = Ss[r] * swv, f1 = Ss[r + 8] * swv;
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                acc[i][j][0] = fmaf(part[i][j][0], f0, acc[i][j][0]);
                acc[i][j][1] = fmaf(part[i][j][1], f0, acc[i][j][1]);
                acc[i][j][2] = fmaf(part[i][j][2], f1, acc[i][j][2]);
                acc[i][j][3] = fmaf(part[i][j][3], f1, acc[i][j][3]);
            }
        }
    }
    cp_wait<0>();

    // ---- epilogues
    if (MODE == G8_F32 || MODE == G8_SCATTER) {
#pragma unroll
        for (int i = 0; i < MT; ++i) {
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                const int r = wm + i * 16 + (lane >> 2) + hh * 8;
                if (r >= rows) continue;
                const int grow = row0 + r;
                float* yrow;
                float w = 1.f;
                if (MODE == G8_SCATTER) {
                    yrow = g.y + (size_t)g.idx[grow] * g.ldy;
                    w = g.wt[grow];
                } else {
                    yrow = g.y + (size_t)grow * g.ldy;
                }
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    const int col = nb + wn + j * 8 + (lane & 3) * 2;
                    if (col >= g.N) continue;
                    float v0 = acc[i][j][hh * 2], v1 = acc[i][j][hh * 2 + 1];
                    if (MODE == G8_SCATTER) {
                        atomicAdd(yrow + col, w * round_bf(v0));
                        if (col + 1 < g.N) atomicAdd(yrow + col + 1, w * round_bf(v1));
                    } else if (col + 1 < g.N && ((g.ldy & 1) == 0)) {
                        float2* p = reinterpret_cast<float2*>(yrow + col);
                        if (g.accumulate) {
                            float2 o = *p;
                            v0 += o.x;
                            v1 += o.y;
                        }
                        *p = make_float2(v0, v1);
                    } else {
                        yrow[col] = g.accumulate ? yrow[col] + v0 : v0;
                        if (col + 1 < g.N) yrow[col + 1] = g.accumulate ? yrow[col + 1] + v1 : v1;
                    }
                }
            }
        }
    } else {
        // SILU_Q: stage f32 tile in smem [BM][BN+4], then h = silu(g)*u, quantize per (row, 128 cols)
        static_assert(MODE != G8_SILU_Q || BN == 256, "SILU tile is 128 gate + 128 up columns");
        constexpr int LDC = BN + 4;
        __syncthreads();
        float* Cs = reinterpret_cast<float*>(smem);
#pragma unroll
        for (int i = 0; i < MT; ++i)
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                const int r = wm + i * 16 + (lane >> 2) + hh * 8;
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    const int c = wn + j * 8 + (lane & 3) * 2;
                    Cs[r * LDC + c] = acc[i][j][hh * 2];
                    Cs[r * LDC + c + 1] = acc[i][j][hh * 2 + 1];
                }
            }
        __syncthreads();
        constexpr int NW = NTH / 32;
        for (int r = warp; r < BM; r += NW) {
            if (r >= rows) break;
            float hv[4];
            float amax = 0.f;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int c = lane * 4 + q;
                float gg = Cs[r * LDC + c], uu = Cs[r * LDC + 128 + c];
                float h = round_bf(round_bf(silu_f(round_bf(gg))) * round_bf(uu));
                hv[q] = (nb + c < g.N) ? h : 0.f;
                amax = fmaxf(amax, fabsf(hv[q]));
            }
            amax = warp_max(amax);
            const float sc = fmaxf(amax, 1e-12f) / 448.f;
            uint32_t packed = 0;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                uint32_t b = (uint32_t)__nv_cvt_float_to_fp8(__fdiv_rn(hv[q], sc), __NV_SATFINITE, __NV_E4M3);
                packed |= b << (8 * q);
            }
            const int grow = row0 + r;
            if (nb + lane * 4 < g.N) *reinterpret_cast<uint32_t*>(g.hq + (size_t)grow * g.ldh + nb + lane * 4) = packed;
            if (lane == 0) g.hs[(size_t)grow * g.ldhs + (nb >> 7)] = sc;
        }
    }
}

template <int BM, int BN, int WM, int WN, int STAGES, int MODE>
static int launch_g8(const G8Args& g, int mtiles, cudaStream_t s) {
    constexpr int STAGE_BYTES = BM * 128 + BN * 128 + BM * 4;
    constexpr int SMEM_PIPE = STAGES * STAGE_BYTES;
    constexpr int SMEM_EPI = (MODE == G8_SILU_Q) ? BM * (BN + 4) * 4 : 0;
    constexpr int SMEM = SMEM_PIPE > SMEM_EPI ? SMEM_PIPE : SMEM_EPI;
    static bool init = false;
    if (!init) {
        if (cudaFuncSetAttribute(gemm8_kernel<BM, BN, WM, WN, STAGES, MODE>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 SMEM) != cudaSuccess)
            return -2;
        init = true;
    }
    const int ncols = (MODE == G8_SILU_Q) ? BN / 2 : BN;
    dim3 grid(cdiv(g.N, ncols), mtiles);
    gemm8_kernel<BM, BN, WM, WN, STAGES, MODE><<<grid, WM * WN * 32, SMEM, s>>>(g);
    return 0;
}

// Tile constants exported for host-side tile tables.
MC_EXPORT int moe_core_g8_bm(int mode) { return mode == G8_SILU_Q ? 64 : 128; }

// mtiles: number of m tiles (grouped: entries of g.tiles; dense: ceil(M / bm)).
MC_EXPORT int moe_core_gemm8(const G8Args* g, int mtiles, cudaStream_t s) {
    if (mtiles <= 0) return 0;
    if (g->K % 128 != 0) return -1;
    switch (g->mode) {
        case G8_F32: return launch_g8<128, 128, 2, 4, 3, G8_F32>(*g, mtiles, s);
        case G8_SCATTER: return launch_g8<128, 128, 2, 4, 3, G8_SCATTER>(*g, mtiles, s);
        case G8_SILU_Q:
            if (g->N % 128 != 0) return -1;
            return launch_g8<64, 256, 2, 4, 2, G8_SILU_Q>(*g, mtiles, s);
    }
    return -1;
}

// ---------------------------------------------------------------- activation quantization
// q[r] = fp8(x[src(r)] / s[r, kb]), s[r, kb] = amax(x[src(r), kb*128 .. +128]) / 448; src(r) = gather ? gather[r] : r.
// One warp per (row, 128-column block); lane handles 4 columns.
__global__ void quant_rows_kernel(const bf16* __restrict__ x, int ldx, const int* __restrict__ gather, int M, int K,
                                  uint8_t* __restrict__ q, int ldq, float* __restrict__ s, int lds) {
    const int KB = K >> 7;
    const int wid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (wid >= M * KB) return;
    const int r = wid / KB, kb = wid % KB;
    const int src = gather ? gather[r] : r;
    const bf16* xp = x + (size_t)src * ldx + kb * 128 + lane * 4;
    uint2 raw = *reinterpret_cast<const uint2*>(xp);
    const bf16* xb = reinterpret_cast<const bf16*>(&raw);
    float v[4];
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = bf2f(xb[i]);
        amax = fmaxf(amax, fabsf(v[i]));
    }
    amax = warp_max(amax);
    const float sc = fmaxf(amax, 1e-12f) / 448.f;
    uint32_t packed = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i)
        packed |= (uint32_t)__nv_cvt_float_to_fp8(__fdiv_rn(v[i], sc), __NV_SATFINITE, __NV_E4M3) << (8 * i);
    *reinterpret_cast<uint32_t*>(q + (size_t)r * ldq + kb * 128 + lane * 4) = packed;
    if (lane == 0) s[(size_t)r * lds + kb] = sc;
}

MC_EXPORT int moe_core_quant_rows(const bf16* x, int ldx, const int* gather, int M, int K, uint8_t* q, int ldq, float* s,
                                  int lds, cudaStream_t st) {
    if (M <= 0) return 0;
    if (K % 128 != 0 || ldx % 4 != 0) return -1;
    const long long warps = (long long)M * (K / 128);
    const int th = 256;
    quant_rows_kernel<<<(unsigned)((warps * 32 + th - 1) / th), th, 0, st>>>(x, ldx, gather, M, K, q, ldq, s, lds);
    return 0;
}
