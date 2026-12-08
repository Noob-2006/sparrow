// Routed-expert compute for experts resident in VRAM (FP8 128x128 block weights, canonical slot layout).
// Work is described by tasks: one expert and up to 8 tokens (gathered rows of x) with mixing weights.
//   kernel A: h[task, j, :] = silu(gate . x_j) * (up . x_j)          (bf16, inter dims)
//   kernel B: out[tok_j, :] += w_j * (down . h[task, j, :])           (f32 atomics: several experts per token)
#include "common.cuh"
#include <cstdlib>

#define EXP_MAXTOK 8

struct ExpTask {
    const uint8_t* gate;
    const float* gate_s;
    const uint8_t* up;
    const float* up_s;
    const uint8_t* down;
    const float* down_s;
    int ntok;
    int tok[EXP_MAXTOK];
    float wt[EXP_MAXTOK];
};

// acc[j] += sum_c w[row, c] * x_j[c]   for one FP8 row, lanes of a warp split the columns (16 per lane per step).
template <int NT>
__device__ __forceinline__ void fp8_row_dot(const uint8_t* __restrict__ wrow, const float* __restrict__ srow, int cols,
                                            const bf16* const* xs, int nt, float* acc) {
    const int lane = threadIdx.x & 31;
    const int nch = cols >> 4;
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
}

template <int NT>
__global__ void __launch_bounds__(256) expert_gate_up_kernel(const ExpTask* __restrict__ tasks,
                                                             const bf16* __restrict__ x, int ldx, int H, int I,
                                                             bf16* __restrict__ hbuf, const int* __restrict__ ntask_dev) {
    if (ntask_dev && (int)blockIdx.x >= *ntask_dev) return;
    const ExpTask& tk = tasks[blockIdx.x];
    const int row = blockIdx.y * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= I) return;
    const int nt = tk.ntok;
    const bf16* xs[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) xs[t] = x + (size_t)tk.tok[t < nt ? t : 0] * ldx;
    const int nbc = (H + 127) >> 7;
    float ag[NT], au[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) { ag[t] = 0.f; au[t] = 0.f; }
    fp8_row_dot<NT>(tk.gate + (size_t)row * H, tk.gate_s + (size_t)(row >> 7) * nbc, H, xs, nt, ag);
    fp8_row_dot<NT>(tk.up + (size_t)row * H, tk.up_s + (size_t)(row >> 7) * nbc, H, xs, nt, au);
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (t < nt) {
            float g = warp_sum(ag[t]);
            float u = warp_sum(au[t]);
            if (lane == 0) {
                float hv = round_bf(silu_f(round_bf(g))) * round_bf(u);
                hbuf[((size_t)blockIdx.x * EXP_MAXTOK + t) * I + row] = f2bf(hv);
            }
        }
    }
}

template <int NT>
__global__ void __launch_bounds__(256) expert_down_kernel(const ExpTask* __restrict__ tasks,
                                                          const bf16* __restrict__ hbuf, int H, int I,
                                                          float* __restrict__ out, int ldo, const int* __restrict__ ntask_dev) {
    if (ntask_dev && (int)blockIdx.x >= *ntask_dev) return;
    const ExpTask& tk = tasks[blockIdx.x];
    const int row = blockIdx.y * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= H) return;
    const int nt = tk.ntok;
    const bf16* hs[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) hs[t] = hbuf + ((size_t)blockIdx.x * EXP_MAXTOK + (t < nt ? t : 0)) * I;
    const int nbc = (I + 127) >> 7;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.f;
    fp8_row_dot<NT>(tk.down + (size_t)row * I, tk.down_s + (size_t)(row >> 7) * nbc, I, hs, nt, acc);
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (t < nt) {
            float v = warp_sum(acc[t]);
            if (lane == 0) atomicAdd(out + (size_t)tk.tok[t] * ldo + row, tk.wt[t] * round_bf(v));
        }
    }
}

// Deterministic variant (device dispatch): a warp owns one output row and walks every task in task order, so the
// sum over experts has a fixed order (the atomic version's order follows block timing, which prefetch DMA traffic
// perturbs: run-to-run drift). out[tok, row] = sum_task w * bf(down . h) (overwrites; tokens >= T untouched).
template <int NT>
__global__ void __launch_bounds__(256) expert_down_det_kernel(const ExpTask* __restrict__ tasks,
                                                              const bf16* __restrict__ hbuf, int H, int I, int T,
                                                              float* __restrict__ out, int ldo, const int* __restrict__ ntask_dev) {
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= H) return;
    const int ntask = *ntask_dev;
    const int nbc = (I + 127) >> 7;
    const int lane = threadIdx.x & 31;
    float o[EXP_MAXTOK];
#pragma unroll
    for (int q = 0; q < EXP_MAXTOK; ++q) o[q] = 0.f;
    for (int i = 0; i < ntask; ++i) {
        const ExpTask& tk = tasks[i];
        const int nt = tk.ntok;
        const bf16* hs[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) hs[t] = hbuf + ((size_t)i * EXP_MAXTOK + (t < nt ? t : 0)) * I;
        float acc[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = 0.f;
        fp8_row_dot<NT>(tk.down + (size_t)row * I, tk.down_s + (size_t)(row >> 7) * nbc, I, hs, nt, acc);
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
    if (lane < T && lane < NT) {
        float v = 0.f;
#pragma unroll
        for (int q = 0; q < NT; ++q)
            if (q == lane) v = o[q];
        out[(size_t)lane * ldo + row] = v;
    }
}

MC_EXPORT int moe_core_expert_task_size() { return (int)sizeof(ExpTask); }

// tasks: device array of ExpTask; hbuf: device bf16 [ntasks * 8, I] scratch; max_tok = max ntok over tasks.
MC_EXPORT void moe_core_experts(const void* tasks, int ntasks, int max_tok, const bf16* x, int ldx, int H, int I,
                                bf16* hbuf, float* out, int ldo, cudaStream_t s) {
    if (ntasks <= 0) return;
    const ExpTask* tk = (const ExpTask*)tasks;
    const int warps = 8;
    dim3 ga(ntasks, cdiv(I, warps)), gb(ntasks, cdiv(H, warps));
    if (max_tok <= 1) {
        expert_gate_up_kernel<1><<<ga, warps * 32, 0, s>>>(tk, x, ldx, H, I, hbuf, nullptr);
        expert_down_kernel<1><<<gb, warps * 32, 0, s>>>(tk, hbuf, H, I, out, ldo, nullptr);
    } else if (max_tok <= 4) {
        expert_gate_up_kernel<4><<<ga, warps * 32, 0, s>>>(tk, x, ldx, H, I, hbuf, nullptr);
        expert_down_kernel<4><<<gb, warps * 32, 0, s>>>(tk, hbuf, H, I, out, ldo, nullptr);
    } else {
        expert_gate_up_kernel<8><<<ga, warps * 32, 0, s>>>(tk, x, ldx, H, I, hbuf, nullptr);
        expert_down_kernel<8><<<gb, warps * 32, 0, s>>>(tk, hbuf, H, I, out, ldo, nullptr);
    }
}

// ????????????????????????? device-side dispatch (round 2e) ?????????????????????????
// The routed experts of a decode layer are dispatched without a host round trip:
//   dd_build:    top-k (device) + residency table (host-mapped, written by the expert cache) -> task list
//                (device) for the resident experts, the routing + miss flags (+ x when there are misses)
//                to a pinned per-layer mailbox for the host, and zeroes `out`.
//   experts:     the usual gate_up / down kernels over a fixed grid of T*K tasks (count read on the device).
//   dd_wait_add: if the layer had misses, wait until the host published their CPU result (pinned flag)
//                and add it into `out`.
// A per-layer device counter (ctl[2]) numbers the dispatches; the host counts them the same way, so all
// kernel arguments are constant per (layer, T) and the sequence is graph-capturable.
#define DD_MAXITEMS 64

struct DdMail {
    unsigned int ready;  // dispatch number (written last)
    unsigned int nmiss;
    unsigned int ntok;
    unsigned int k;
    int ids[DD_MAXITEMS];
    float w[DD_MAXITEMS];
    unsigned char miss[DD_MAXITEMS];
    int slot[DD_MAXITEMS];  // round 4: slot read from the residency table (-1 = miss), for MOE_DD_CHECK
};

struct DdArgs {
    const int* topk;  // i32 ids [T*K] then f32 weights [T*K]
    int T, K, layer, E;
    const int* table;  // [layers * E] slot index or -1 (host-mapped)
    const uint8_t* pool;
    long long slot_bytes;
    long long off_gate, off_gs, off_up, off_us, off_down, off_ds;
    ExpTask* tasks;  // device [T*K]
    int* ctl;        // device: [0] ntasks, [1] nmiss, [2] dispatch counter
    DdMail* mail;    // pinned
    const bf16* x;   // [T, H]
    int H;
    bf16* xpin;  // pinned [T, H]
    float* out;  // [T, H], zeroed here
    int* gctr;              // device: dispatches executed (all layers)
    unsigned int* progress; // pinned: copy of gctr written at the end of each build (eviction fence)
    // optional shared expert (FP8 block weights; null = none): one more task weighted by sigmoid(gw . x)
    const uint8_t* sh_gate; const float* sh_gs;
    const uint8_t* sh_up; const float* sh_us;
    const uint8_t* sh_down; const float* sh_ds;
    const uint8_t* sh_gw; const float* sh_gws;
};

__global__ void __launch_bounds__(256) dd_build_kernel(DdArgs a) {
    __shared__ int s_e[DD_MAXITEMS], s_slot[DD_MAXITEMS], s_lead[DD_MAXITEMS];
    __shared__ int s_nmiss;
    __shared__ float s_sg[EXP_MAXTOK];
    const int n = a.T * a.K;
    const int tid = threadIdx.x;
    const float* wts = reinterpret_cast<const float*>(a.topk + n);
    if (tid < n) {
        int e = a.topk[tid];
        s_e[tid] = e;
        int sl = -1;
        if (e >= 0 && e < a.E) sl = *((volatile const int*)(a.table + (size_t)a.layer * a.E + e));
        s_slot[tid] = sl;
    }
    if (tid == 0) s_nmiss = 0;
    __syncthreads();
    if (tid < n) {
        int e = s_e[tid];
        int lead = tid;
        for (int j = 0; j < tid; ++j)
            if (s_e[j] == e) { lead = j; break; }
        s_lead[tid] = lead;
        bool miss = s_slot[tid] < 0;
        a.mail->slot[tid] = s_slot[tid];
        a.mail->ids[tid] = e;
        a.mail->w[tid] = wts[tid];
        a.mail->miss[tid] = miss ? 1 : 0;
        if (miss) atomicAdd(&s_nmiss, 1);
    }
    __syncthreads();
    if (tid < n && s_lead[tid] == tid && s_slot[tid] >= 0) {
        // task index = number of resident leaders before this one (deterministic order)
        int ti = 0;
        for (int j = 0; j < tid; ++j) ti += (s_lead[j] == j && s_slot[j] >= 0);
        const uint8_t* base = a.pool + (size_t)s_slot[tid] * a.slot_bytes;
        ExpTask tk;
        tk.gate = base + a.off_gate;
        tk.gate_s = (const float*)(base + a.off_gs);
        tk.up = base + a.off_up;
        tk.up_s = (const float*)(base + a.off_us);
        tk.down = base + a.off_down;
        tk.down_s = (const float*)(base + a.off_ds);
        int nt = 0;
        for (int j = tid; j < n && nt < EXP_MAXTOK; ++j)
            if (s_e[j] == s_e[tid]) { tk.tok[nt] = j / a.K; tk.wt[nt] = wts[j]; ++nt; }
        for (int q = nt; q < EXP_MAXTOK; ++q) { tk.tok[q] = 0; tk.wt[q] = 0.f; }
        tk.ntok = nt;
        a.tasks[ti] = tk;
    }
    if (a.sh_gate) {
        // shared-expert gate: warp w computes token w (bf16 rounding like the reference)
        const int w = tid >> 5, lane = tid & 31;
        if (w < a.T) {
            const bf16* xr = a.x + (size_t)w * a.H;
            float acc = 0.f;
            for (int c = lane * 16; c < a.H; c += 32 * 16) {
                if (!a.sh_gws) {  // BF16 gate row
                    const bf16* wb = reinterpret_cast<const bf16*>(a.sh_gw) + c;
                    float p = 0.f;
#pragma unroll
                    for (int i = 0; i < 16; ++i) p = fmaf(bf2f(wb[i]), bf2f(xr[c + i]), p);
                    acc += p;
                    continue;
                }
                uint4 wv = *reinterpret_cast<const uint4*>(a.sh_gw + c);
                const uint32_t wr[4] = {wv.x, wv.y, wv.z, wv.w};
                float p = 0.f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 f0 = fp8x2_to_f2((uint16_t)(wr[i] & 0xffff));
                    float2 f1 = fp8x2_to_f2((uint16_t)(wr[i] >> 16));
                    p = fmaf(f0.x, bf2f(xr[c + 4 * i + 0]), p);
                    p = fmaf(f0.y, bf2f(xr[c + 4 * i + 1]), p);
                    p = fmaf(f1.x, bf2f(xr[c + 4 * i + 2]), p);
                    p = fmaf(f1.y, bf2f(xr[c + 4 * i + 3]), p);
                }
                acc = fmaf(p, a.sh_gws[c >> 7], acc);
            }
            acc = warp_sum(acc);
            if (lane == 0) s_sg[w] = round_bf(sigmoid_f(round_bf(acc)));
        }
        __syncthreads();
    }
    if (tid == 0) {
        int nt = 0;
        for (int j = 0; j < n; ++j) nt += (s_lead[j] == j && s_slot[j] >= 0);
        if (a.sh_gate) {
            ExpTask tk;
            tk.gate = a.sh_gate; tk.gate_s = a.sh_gs;
            tk.up = a.sh_up; tk.up_s = a.sh_us;
            tk.down = a.sh_down; tk.down_s = a.sh_ds;
            for (int q = 0; q < EXP_MAXTOK; ++q) {
                tk.tok[q] = q < a.T ? q : 0;
                tk.wt[q] = q < a.T ? s_sg[q] : 0.f;
            }
            tk.ntok = a.T;
            a.tasks[nt] = tk;
            ++nt;
        }
        a.ctl[0] = nt;
        a.ctl[1] = s_nmiss;
    }
    // zero the routed output
    float4* o4 = reinterpret_cast<float4*>(a.out);
    const int n4 = a.T * a.H / 4;
    for (int i = tid; i < n4; i += blockDim.x) o4[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    // x for the CPU-computed misses
    if (s_nmiss > 0) {
        const uint4* xs = reinterpret_cast<const uint4*>(a.x);
        uint4* xd = reinterpret_cast<uint4*>(a.xpin);
        const int nx = a.T * a.H * 2 / 16;
        for (int i = tid; i < nx; i += blockDim.x) xd[i] = xs[i];
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        unsigned int seq = (unsigned int)a.ctl[2] + 1u;
        a.ctl[2] = (int)seq;
        a.mail->nmiss = s_nmiss;
        a.mail->ntok = a.T;
        a.mail->k = a.K;
        __threadfence_system();
        *((volatile unsigned int*)&a.mail->ready) = seq;
        if (a.gctr) {
            unsigned int g = (unsigned int)a.gctr[0] + 1u;
            a.gctr[0] = (int)g;
            if (a.progress) *((volatile unsigned int*)a.progress) = g;
        }
    }
}

__device__ __forceinline__ unsigned long long dd_globaltimer() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// out[i] += res[i] once done[0] == ctl[2] (only if ctl[1] > 0). Gives up after ~1 s (err[0] = 1) so a dead
// host thread cannot hang the GPU into a TDR.
__global__ void dd_wait_add_kernel(const int* __restrict__ ctl, const volatile unsigned int* done, const float* res,
                                   float* __restrict__ out, int n, unsigned int* err) {
    if (ctl[1] == 0) return;
    __shared__ int ok;
    if (threadIdx.x == 0) {
        const unsigned int want = (unsigned int)ctl[2];
        const unsigned long long t0 = dd_globaltimer();
        int good = 1;
        while (*done != want) {
            if (dd_globaltimer() - t0 > 1000000000ull) {
                *((volatile unsigned int*)err) = 1u;
                good = 0;
                break;
            }
            __nanosleep(256);
        }
        __threadfence_system();
        ok = good;
    }
    __syncthreads();
    if (!ok) return;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) out[i] += __ldcv(res + i);
}

// Debug (round 4, MOE_DD_CHECK): after a layer's expert kernels, checksum the first CK_WORDS u32 of every
// resident slot the dispatch used and compare with the expected checksum of the expert (ck[layer * E + e]).
// A slot overwritten while (or before) the experts read it shows up as a mismatch: err4 = {count, layer, e, slot}.
#define DD_CK_WORDS 16384
__global__ void __launch_bounds__(256) dd_check_kernel(const DdMail* mail, int layer, int E, const uint8_t* pool,
                                                       long long slot_bytes, const unsigned int* ck, unsigned int* err4) {
    const int i = blockIdx.x;
    const int n = (int)(mail->ntok * mail->k);
    if (i >= n) return;
    const int sl = mail->slot[i];
    const int e = mail->ids[i];
    if (sl < 0 || e < 0 || e >= E) return;
    const unsigned int* p = reinterpret_cast<const unsigned int*>(pool + (size_t)sl * slot_bytes);
    unsigned int s = 0;
    const long long nw = slot_bytes / 4;
    for (long long w = threadIdx.x; w < nw; w += blockDim.x) s += p[w] * (unsigned int)(2 * w + 1);
    __shared__ unsigned int red[256];
    red[threadIdx.x] = s;
    __syncthreads();
    for (int o = 128; o > 0; o >>= 1) {
        if (threadIdx.x < o) red[threadIdx.x] += red[threadIdx.x + o];
        __syncthreads();
    }
    if (threadIdx.x == 0 && red[0] != ck[(size_t)layer * E + e]) {
        unsigned int c = atomicAdd(err4, 1u);
        if (c == 0) { err4[1] = layer; err4[2] = e; err4[3] = sl; }
    }
}
MC_EXPORT void moe_core_dd_check(const void* mail, int layer, int E, const uint8_t* pool, long long slot_bytes,
                                 const unsigned int* ck, unsigned int* err4, cudaStream_t s) {
    dd_check_kernel<<<DD_MAXITEMS, 256, 0, s>>>((const DdMail*)mail, layer, E, pool, slot_bytes, ck, err4);
}
/// Host checksum matching dd_check_kernel (first DD_CK_WORDS u32 of a packed expert record).
MC_EXPORT unsigned int moe_core_dd_ck_host(const unsigned char* rec, long long nbytes) {
    const unsigned int* p = reinterpret_cast<const unsigned int*>(rec);
    unsigned int s = 0;
    for (long long w = 0; w < nbytes / 4; ++w) s += p[w] * (unsigned int)(2 * w + 1);
    return s;
}

MC_EXPORT int moe_core_dd_sizes(int* mail, int* args) {
    *mail = (int)sizeof(DdMail);
    *args = (int)sizeof(DdArgs);
    return (int)sizeof(ExpTask);
}

// Enqueue build + experts (part & 1) and / or wait/add (part & 2). hbuf: device bf16 [T*K*8, I]. done/err/res: pinned.
MC_EXPORT int moe_core_dd_dispatch(const DdArgs* a, int I, bf16* hbuf, const unsigned int* done, const float* res,
                                   unsigned int* err, int part, cudaStream_t s) {
    const int n = a->T * a->K;
    if (n <= 0 || n > DD_MAXITEMS || a->T > EXP_MAXTOK || (a->H & 7)) return 1;
    const int tot = a->T * a->H;
    if (!(part & 1)) {
        dd_wait_add_kernel<<<cdiv(tot, 1024) < 8 ? cdiv(tot, 1024) : 8, 256, 0, s>>>(a->ctl, (const volatile unsigned int*)done, res, a->out, tot, err);
        return 0;
    }
    if (!(part & 16)) dd_build_kernel<<<1, 256, 0, s>>>(*a);
    if (part & 8) return 0;  // build only (debug checker runs between build and experts)
    const int warps = 8;
    const int nmax = n + (a->sh_gate ? 1 : 0);
    dim3 ga(nmax, cdiv(I, warps)), gb(nmax, cdiv(a->H, warps));
    const int* ntd = a->ctl;
    static const int det = getenv("MOE_DD_ATOMIC") ? 0 : 1;
    const int gd = cdiv(a->H, warps);
    if (a->T <= 1) {
        expert_gate_up_kernel<1><<<ga, warps * 32, 0, s>>>(a->tasks, a->x, a->H, a->H, I, hbuf, ntd);
        if (det) expert_down_det_kernel<1><<<gd, warps * 32, 0, s>>>(a->tasks, hbuf, a->H, I, a->T, a->out, a->H, ntd);
        else expert_down_kernel<1><<<gb, warps * 32, 0, s>>>(a->tasks, hbuf, a->H, I, a->out, a->H, ntd);
    } else if (a->T <= 4) {
        expert_gate_up_kernel<4><<<ga, warps * 32, 0, s>>>(a->tasks, a->x, a->H, a->H, I, hbuf, ntd);
        if (det) expert_down_det_kernel<4><<<gd, warps * 32, 0, s>>>(a->tasks, hbuf, a->H, I, a->T, a->out, a->H, ntd);
        else expert_down_kernel<4><<<gb, warps * 32, 0, s>>>(a->tasks, hbuf, a->H, I, a->out, a->H, ntd);
    } else {
        expert_gate_up_kernel<8><<<ga, warps * 32, 0, s>>>(a->tasks, a->x, a->H, a->H, I, hbuf, ntd);
        if (det) expert_down_det_kernel<8><<<gd, warps * 32, 0, s>>>(a->tasks, hbuf, a->H, I, a->T, a->out, a->H, ntd);
        else expert_down_kernel<8><<<gb, warps * 32, 0, s>>>(a->tasks, hbuf, a->H, I, a->out, a->H, ntd);
    }
    if (part & 2)
        dd_wait_add_kernel<<<cdiv(tot, 1024) < 8 ? cdiv(tot, 1024) : 8, 256, 0, s>>>(a->ctl, (const volatile unsigned int*)done, res, a->out, tot, err);
    return 0;
}
