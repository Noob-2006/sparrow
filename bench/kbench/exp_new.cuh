// Candidate expert kernels: all weight loads of a warp issued before the math (more bytes in flight),
// same per-lane accumulation order as fp8_row_dot -> bit-identical results.
#ifndef NEW_ROWS
#define NEW_ROWS 1
#endif
#ifndef DOWN_U
#define DOWN_U 4
#endif

__device__ __forceinline__ void fp8x16_to_f(const uint4 wv, float* wf) {
    const uint32_t wr[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 a = fp8x2_to_f2((uint16_t)(wr[i] & 0xffff));
        float2 b = fp8x2_to_f2((uint16_t)(wr[i] >> 16));
        wf[4 * i + 0] = a.x; wf[4 * i + 1] = a.y; wf[4 * i + 2] = b.x; wf[4 * i + 3] = b.y;
    }
}

template <int NT>
__device__ __forceinline__ void dot16(const uint4 wv, float sc, const bf16* const* xs, int nt, int col0, float* acc) {
    float wf[16];
    fp8x16_to_f(wv, wf);
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (t < nt) {
            const uint4* xp = reinterpret_cast<const uint4*>(xs[t] + col0);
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

// H = 2048 (4 chunks of 16 per lane), R rows per warp.
template <int NT, int R>
__global__ void __launch_bounds__(256) gate_up_v2(const ExpTask* __restrict__ tasks, const bf16* __restrict__ x, int H,
                                                  int I, bf16* __restrict__ hbuf, const int* __restrict__ ntask_dev) {
    if ((int)blockIdx.x >= *ntask_dev) return;
    const ExpTask& tk = tasks[blockIdx.x];
    const int row0 = (blockIdx.y * (blockDim.x >> 5) + (threadIdx.x >> 5)) * R;
    if (row0 >= I) return;
    const int nt = tk.ntok;
    const int lane = threadIdx.x & 31;
    constexpr int CH = 4;  // 2048 / 16 / 32
    uint4 wg[R][CH], wu[R][CH];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int k = 0; k < CH; ++k) {
            wg[r][k] = __ldg(reinterpret_cast<const uint4*>(tk.gate + (size_t)(row0 + r) * 2048) + lane + 32 * k);
            wu[r][k] = __ldg(reinterpret_cast<const uint4*>(tk.up + (size_t)(row0 + r) * 2048) + lane + 32 * k);
        }
    const bf16* xs[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) xs[t] = x + (size_t)tk.tok[t < nt ? t : 0] * H;
    const float* gs = tk.gate_s + (size_t)(row0 >> 7) * 16;
    const float* us = tk.up_s + (size_t)(row0 >> 7) * 16;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float ag[NT], au[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) { ag[t] = 0.f; au[t] = 0.f; }
#pragma unroll
        for (int k = 0; k < CH; ++k) {
            const int col0 = (lane + 32 * k) << 4;
            dot16<NT>(wg[r][k], __ldg(gs + (col0 >> 7)), xs, nt, col0, ag);
        }
#pragma unroll
        for (int k = 0; k < CH; ++k) {
            const int col0 = (lane + 32 * k) << 4;
            dot16<NT>(wu[r][k], __ldg(us + (col0 >> 7)), xs, nt, col0, au);
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t < nt) {
                float g = warp_sum(ag[t]);
                float u = warp_sum(au[t]);
                if (lane == 0) {
                    float hv = round_bf(silu_f(round_bf(g))) * round_bf(u);
                    hbuf[((size_t)blockIdx.x * EXP_MAXTOK + t) * I + row0 + r] = f2bf(hv);
                }
            }
        }
    }
}

// I = 512 (one chunk of 16 per lane); U tasks' weights loaded ahead.
template <int NT, int U>
__global__ void __launch_bounds__(256) down_v2(const ExpTask* __restrict__ tasks, const bf16* __restrict__ hbuf, int H,
                                               int I, int T, float* __restrict__ out, const int* __restrict__ ntask_dev) {
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= H) return;
    const int ntask = *ntask_dev;
    const int lane = threadIdx.x & 31;
    const int col0 = lane << 4;
    float o[EXP_MAXTOK];
#pragma unroll
    for (int q = 0; q < EXP_MAXTOK; ++q) o[q] = 0.f;
    for (int i0 = 0; i0 < ntask; i0 += U) {
        uint4 w[U];
        float sc[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int i = i0 + u;
            if (i < ntask) {
                const ExpTask& tk = tasks[i];
                w[u] = __ldg(reinterpret_cast<const uint4*>(tk.down + (size_t)row * 512) + lane);
                sc[u] = __ldg(tk.down_s + (size_t)(row >> 7) * 4 + (col0 >> 7));
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int i = i0 + u;
            if (i < ntask) {
                const ExpTask& tk = tasks[i];
                const int nt = tk.ntok;
                const bf16* hs[NT];
#pragma unroll
                for (int t = 0; t < NT; ++t) hs[t] = hbuf + ((size_t)i * EXP_MAXTOK + (t < nt ? t : 0)) * I;
                float acc[NT];
#pragma unroll
                for (int t = 0; t < NT; ++t) acc[t] = 0.f;
                dot16<NT>(w[u], sc[u], hs, nt, col0, acc);
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    if (t < nt) {
                        const float v = tk.wt[t] * round_bf(warp_sum(acc[t]));
                        const int tok = tk.tok[t];
#pragma unroll
                        for (int q = 0; q < NT; ++q)
                            if (q == tok) o[q] += v;
                    }
                }
            }
        }
    }
    if (lane < T && lane < NT) {
        float v = 0.f;
#pragma unroll
        for (int q = 0; q < NT; ++q)
            if (q == lane) v = o[q];
        out[(size_t)lane * H + row] = v;
    }
}

static void new_gate_up(const ExpTask* t, const bf16* x, int H, int I, bf16* h, const int* dn, int nmax) {
    dim3 g(nmax, cdiv(I, 8 * NEW_ROWS));
    gate_up_v2<4, NEW_ROWS><<<g, 256>>>(t, x, H, I, h, dn);
}
static void new_down(const ExpTask* t, const bf16* h, int H, int I, int T, float* o, const int* dn) {
    down_v2<4, DOWN_U><<<cdiv(H, 8), 256>>>(t, h, H, I, T, o, dn);
}
