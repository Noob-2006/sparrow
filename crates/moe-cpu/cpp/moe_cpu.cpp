// moe-cpu C++ kernels: INT8 (AVX-VNNI vpdpbusd / AVX2 maddubs) and FP8-direct routed-expert compute,
// persistent thread pool pinned to P-cores (E-cores optional).
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <immintrin.h>
#include <intrin.h>

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#include "moe_cpu.h"

namespace {

// ───────────────────────────── CPU detection ─────────────────────────────

struct CoreDesc {
    WORD group;
    KAFFINITY mask;  // single logical processor of this core
    BYTE eff_class;
};

static bool os_avx_ok() {
    int r[4];
    __cpuid(r, 1);
    bool osxsave = (r[2] >> 27) & 1;
    bool avx = (r[2] >> 28) & 1;
    if (!osxsave || !avx) return false;
    unsigned long long xcr0 = _xgetbv(0);
    return (xcr0 & 6) == 6;
}

static void detect_isa(int* avx2, int* vnni) {
    int r[4];
    __cpuid(r, 0);
    int max_leaf = r[0];
    *avx2 = 0;
    *vnni = 0;
    if (max_leaf < 7 || !os_avx_ok()) return;
    __cpuidex(r, 7, 0);
    *avx2 = (r[1] >> 5) & 1;
    int max_sub = r[0];
    if (max_sub >= 1) {
        __cpuidex(r, 7, 1);
        *vnni = (r[0] >> 4) & 1;  // CPUID.(EAX=7,ECX=1):EAX[4] = AVX-VNNI (VEX encoded)
    }
}

static std::vector<CoreDesc> enumerate_cores(int* n_logical) {
    std::vector<CoreDesc> cores;
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    std::vector<uint8_t> buf(len);
    auto* base = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data());
    *n_logical = 0;
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, base, &len)) return cores;
    for (DWORD off = 0; off < len;) {
        auto* e = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data() + off);
        if (e->Relationship == RelationProcessorCore && e->Processor.GroupCount >= 1) {
            const GROUP_AFFINITY& ga = e->Processor.GroupMask[0];
            KAFFINITY m = ga.Mask;
            *n_logical += (int)__popcnt64(m);
            unsigned long bit = 0;
            _BitScanForward64(&bit, m);
            cores.push_back(CoreDesc{ga.Group, (KAFFINITY)1 << bit, e->Processor.EfficiencyClass});
        }
        off += e->Size;
    }
    return cores;
}

// ───────────────────────────── helpers ─────────────────────────────

static inline int64_t qpc() {
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return t.QuadPart;
}
static int64_t qpf() {
    LARGE_INTEGER f;
    QueryPerformanceFrequency(&f);
    return f.QuadPart;
}

// Wait while a == old: spin (with pause) for spin_ticks, then sleep in WaitOnAddress.
static void wait_change(std::atomic<uint32_t>& a, uint32_t old, int64_t spin_ticks) {
    if (a.load(std::memory_order_acquire) != old) return;
    int64_t t0 = qpc();
    for (;;) {
        for (int i = 0; i < 64; i++) {
            _mm_pause();
            if (a.load(std::memory_order_acquire) != old) return;
        }
        if (qpc() - t0 > spin_ticks) break;
    }
    while (a.load(std::memory_order_acquire) == old) {
        uint32_t cmp = old;
        WaitOnAddress(reinterpret_cast<volatile void*>(&a), &cmp, sizeof(cmp), INFINITE);
    }
}

static void* aligned_grow(void* p, size_t& cap, size_t need) {
    if (need <= cap) return p;
    _aligned_free(p);
    size_t n = need + need / 4 + 4096;
    cap = n;
    return _aligned_malloc(n, 64);
}

static inline float hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
    lo = _mm_add_ss(lo, _mm_movehdup_ps(lo));
    return _mm_cvtss_f32(lo);
}
static inline int32_t hsum256i(__m256i v) {
    __m128i lo = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, 0x4E));
    lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, 0xB1));
    return _mm_cvtsi128_si32(lo);
}

// Quantize one row of n (multiple of 128) floats to int8 with one scale per 128 block.
// q = round(x / s), s = amax/127; sum = Σ q per block (needed by the VNNI u8*s8 offset correction).
static void quant_row_i8(const float* x, int n, int8_t* q, float* s, int32_t* sum) {
    const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    for (int b = 0; b < n / 128; b++) {
        const float* xb = x + b * 128;
        __m256 m = _mm256_setzero_ps();
        for (int i = 0; i < 128; i += 8) m = _mm256_max_ps(m, _mm256_and_ps(_mm256_loadu_ps(xb + i), absmask));
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_movehdup_ps(m4));
        float amax = _mm_cvtss_f32(m4);
        float inv = amax > 0.f ? 127.f / amax : 0.f;
        s[b] = amax / 127.f;
        __m256 vinv = _mm256_set1_ps(inv);
        __m256i acc = _mm256_setzero_si256();
        for (int i = 0; i < 128; i += 32) {
            __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xb + i), vinv));
            __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xb + i + 8), vinv));
            __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xb + i + 16), vinv));
            __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xb + i + 24), vinv));
            acc = _mm256_add_epi32(acc, _mm256_add_epi32(_mm256_add_epi32(i0, i1), _mm256_add_epi32(i2, i3)));
            __m256i p = _mm256_packs_epi16(_mm256_packs_epi32(i0, i1), _mm256_packs_epi32(i2, i3));
            p = _mm256_permutevar8x32_epi32(p, perm);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(q + b * 128 + i), p);
        }
        sum[b] = hsum256i(acc);
    }
}

// ───────────────────────────── INT8 row-group dot ─────────────────────────────
// 8 rows x NT tokens over nblk 128-blocks of one row-group chunk. Result: out[j] = 8 row dots for token j.

template <int NT, bool VNNI>
static inline void rg_dot_i8(const uint8_t* chunk, int nblk, const int8_t* const* xq, const float* const* xs,
                             const int32_t* const* xsum, __m256* out) {
    __m256 facc[NT];
    for (int j = 0; j < NT; j++) facc[j] = _mm256_setzero_ps();
    const float* sc = reinterpret_cast<const float*>(chunk + (size_t)nblk * MOE_CPU_TILE_BYTES);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i flip = _mm256_set1_epi8((char)0x80);
    for (int b = 0; b < nblk; b++) {
        const uint8_t* t = chunk + (size_t)b * MOE_CPU_TILE_BYTES;
        _mm_prefetch(reinterpret_cast<const char*>(t + 4096), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(t + 4096 + 512), _MM_HINT_T0);
        __m256i acc[NT];
        for (int j = 0; j < NT; j++) acc[j] = _mm256_setzero_si256();
        const int32_t* xb[NT];
        for (int j = 0; j < NT; j++) xb[j] = reinterpret_cast<const int32_t*>(xq[j] + b * 128);
#pragma unroll(8)
        for (int k4 = 0; k4 < 32; k4++) {
            __m256i w = _mm256_load_si256(reinterpret_cast<const __m256i*>(t + k4 * 32));
            if constexpr (VNNI) {
                for (int j = 0; j < NT; j++) acc[j] = _mm256_dpbusd_avx_epi32(acc[j], w, _mm256_set1_epi32(xb[j][k4]));
            } else {
                __m256i ws = _mm256_xor_si256(w, flip);  // back to signed weights
                __m256i wa = _mm256_abs_epi8(ws);
                for (int j = 0; j < NT; j++) {
                    __m256i xv = _mm256_sign_epi8(_mm256_set1_epi32(xb[j][k4]), ws);
                    acc[j] = _mm256_add_epi32(acc[j], _mm256_madd_epi16(_mm256_maddubs_epi16(wa, xv), ones16));
                }
            }
        }
        __m256 ws = _mm256_loadu_ps(sc + b * 8);
        for (int j = 0; j < NT; j++) {
            __m256i a = acc[j];
            if constexpr (VNNI) a = _mm256_sub_epi32(a, _mm256_set1_epi32(128 * xsum[j][b]));
            facc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a), _mm256_mul_ps(ws, _mm256_set1_ps(xs[j][b])), facc[j]);
        }
    }
    for (int j = 0; j < NT; j++) out[j] = facc[j];
}

// ───────────────────────────── FP8 direct ─────────────────────────────
#ifndef MOE_PF
#define MOE_PF 0
#endif
// E4M3 byte -> f16 bits: sign<<8 | (b&0x7F)<<7 gives value * 2^-8 exactly (normals and subnormals);
// the 256 factor is folded into the block scale. NaN (0x7F/0xFF) never occurs in weights.
// Sign-extending the byte to 16 bits and shifting left by 7 puts the sign at bit 15, a copy of it at bit 14 and
// b&0x7F at bits 13..7; masking bit 14 gives the same f16 bits as (b&0x80)<<8 | (b&0x7F)<<7 in 3 ops instead of 6.
static inline void fp8x16_to_f32(const uint8_t* p, __m256& lo, __m256& hi) {
    __m256i v = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
    __m256i h = _mm256_and_si256(_mm256_slli_epi16(v, 7), _mm256_set1_epi16((short)0xBF80));
    lo = _mm256_cvtph_ps(_mm256_castsi256_si128(h));
    hi = _mm256_cvtph_ps(_mm256_extracti128_si256(h, 1));
}

// 4 consecutive rows (row stride = cols) of an FP8 block matrix dotted with one f32 vector.
// srow[b] = scale_inv of block column b for these rows' 128-row block.
static inline void dot4_fp8(const uint8_t* w, int cols, const float* srow, const float* x, float* out) {
    int nblk = cols / 128;
    __m256 tot[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    for (int b = 0; b < nblk; b++) {
        __m256 a[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
        if (MOE_PF) for (int r = 0; r < 4; r++) { _mm_prefetch((const char*)(w + (size_t)r * cols + b * 128 + MOE_PF), _MM_HINT_T0); _mm_prefetch((const char*)(w + (size_t)r * cols + b * 128 + MOE_PF + 64), _MM_HINT_T0); }
        for (int c = b * 128; c < b * 128 + 128; c += 16) {
            __m256 x0 = _mm256_loadu_ps(x + c), x1 = _mm256_loadu_ps(x + c + 8);
            for (int r = 0; r < 4; r++) {
                __m256 w0, w1;
                fp8x16_to_f32(w + (size_t)r * cols + c, w0, w1);
                a[r] = _mm256_fmadd_ps(w0, x0, a[r]);
                a[r] = _mm256_fmadd_ps(w1, x1, a[r]);
            }
        }
        __m256 s = _mm256_set1_ps(srow[b] * 256.f);
        for (int r = 0; r < 4; r++) tot[r] = _mm256_fmadd_ps(a[r], s, tot[r]);
    }
    for (int r = 0; r < 4; r++) out[r] = hsum256(tot[r]);
}

// dot4_fp8 for two vectors at once (weights decoded once); per vector the same operations in the same order.
static inline void dot4_fp8_x2(const uint8_t* w, int cols, const float* srow, const float* x, const float* y,
                               float* ox, float* oy) {
    int nblk = cols / 128;
    __m256 tx[4], ty[4];
    for (int r = 0; r < 4; r++) { tx[r] = _mm256_setzero_ps(); ty[r] = _mm256_setzero_ps(); }
    for (int b = 0; b < nblk; b++) {
        __m256 ax[4], ay[4];
        for (int r = 0; r < 4; r++) { ax[r] = _mm256_setzero_ps(); ay[r] = _mm256_setzero_ps(); }
        if (MOE_PF) for (int r = 0; r < 4; r++) { _mm_prefetch((const char*)(w + (size_t)r * cols + b * 128 + MOE_PF), _MM_HINT_T0); _mm_prefetch((const char*)(w + (size_t)r * cols + b * 128 + MOE_PF + 64), _MM_HINT_T0); }
        for (int c = b * 128; c < b * 128 + 128; c += 16) {
            __m256 x0 = _mm256_loadu_ps(x + c), x1 = _mm256_loadu_ps(x + c + 8);
            __m256 y0 = _mm256_loadu_ps(y + c), y1 = _mm256_loadu_ps(y + c + 8);
            for (int r = 0; r < 4; r++) {
                __m256 w0, w1;
                fp8x16_to_f32(w + (size_t)r * cols + c, w0, w1);
                ax[r] = _mm256_fmadd_ps(w0, x0, ax[r]);
                ax[r] = _mm256_fmadd_ps(w1, x1, ax[r]);
                ay[r] = _mm256_fmadd_ps(w0, y0, ay[r]);
                ay[r] = _mm256_fmadd_ps(w1, y1, ay[r]);
            }
        }
        __m256 s = _mm256_set1_ps(srow[b] * 256.f);
        for (int r = 0; r < 4; r++) { tx[r] = _mm256_fmadd_ps(ax[r], s, tx[r]); ty[r] = _mm256_fmadd_ps(ay[r], s, ty[r]); }
    }
    for (int r = 0; r < 4; r++) { ox[r] = hsum256(tx[r]); oy[r] = hsum256(ty[r]); }
}

static inline float silu(float g) { return g / (1.f + std::exp(-g)); }

// f32 -> bf16 -> f32, round to nearest even (as __float2bfloat16_rn; weights/activations are finite).
static inline float rbf(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    u &= 0xFFFF0000u;
    float r;
    std::memcpy(&r, &u, 4);
    return r;
}
// The GPU expert kernels' rounding (HF bf16 reference): h = bf(bf(silu(bf(g))) * bf(u)), output bf(down . h).
// Round 4: the FP8-direct CPU path rounds at the same points, so a miss computed on the CPU gives (up to f32
// summation order) the GPU's result; the f32-only CPU path made decode depend on which experts were cached
// (two identical runs agreed on only ~94-96 % of teacher-forced tokens).
static inline float h_gpu(float g, float u) { return rbf(rbf(silu(rbf(g))) * rbf(u)); }

// ───────────────────────────── pool ─────────────────────────────

struct Pool;
using TaskFn = void (*)(Pool*, int tid);

struct alignas(64) PaddedCounter {
    std::atomic<int32_t> v{0};
    char pad[60];
};

struct Pool {
    int n = 0;
    int n_p = 0, n_e = 0;
    bool vnni = false;
    std::atomic<bool> pinned_all{true};
    int64_t spin_ticks = 0;
    std::vector<std::thread> threads;
    std::vector<CoreDesc> placement;

    alignas(64) std::atomic<uint32_t> gen{0};
    alignas(64) std::atomic<uint32_t> done{0};
    alignas(64) std::atomic<uint32_t> bar_count{0};
    alignas(64) std::atomic<uint32_t> bar_gen{0};
    alignas(64) std::atomic<int> stop{0};
    PaddedCounter ctr[4];

    TaskFn fn = nullptr;
    const MoeCpuJob* job = nullptr;
    std::mutex run_mtx;

    // scratch (grown under run_mtx)
    int8_t* xq = nullptr; size_t xq_cap = 0;
    float* xs = nullptr; size_t xs_cap = 0;
    int32_t* xsum = nullptr; size_t xsum_cap = 0;
    float* H = nullptr; size_t H_cap = 0;
    int8_t* hq = nullptr; size_t hq_cap = 0;
    float* hs = nullptr; size_t hs_cap = 0;
    int32_t* hsum = nullptr; size_t hsum_cap = 0;

    void barrier() {
        uint32_t g = bar_gen.load(std::memory_order_acquire);
        if (bar_count.fetch_add(1, std::memory_order_acq_rel) == (uint32_t)n - 1) {
            bar_count.store(0, std::memory_order_relaxed);
            bar_gen.fetch_add(1, std::memory_order_release);
        } else {
            while (bar_gen.load(std::memory_order_acquire) == g) _mm_pause();
        }
    }
};

static void worker_main(Pool* p, int tid) {
    if (tid < (int)p->placement.size()) {
        const CoreDesc& c = p->placement[tid];
        GROUP_AFFINITY ga{};
        ga.Group = c.group;
        ga.Mask = c.mask;
        if (!SetThreadGroupAffinity(GetCurrentThread(), &ga, nullptr)) p->pinned_all.store(false);
    }
    // Opt out of EcoQoS / power throttling so Windows does not park or slow the worker.
    THREAD_POWER_THROTTLING_STATE pt{};
    pt.Version = THREAD_POWER_THROTTLING_CURRENT_VERSION;
    pt.ControlMask = THREAD_POWER_THROTTLING_EXECUTION_SPEED;
    pt.StateMask = 0;
    SetThreadInformation(GetCurrentThread(), ThreadPowerThrottling, &pt, sizeof(pt));
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);

    uint32_t last = 0;
    for (;;) {
        wait_change(p->gen, last, p->spin_ticks);
        last = p->gen.load(std::memory_order_acquire);
        if (p->stop.load(std::memory_order_acquire)) break;
        p->fn(p, tid);
        if (p->done.fetch_add(1, std::memory_order_acq_rel) + 1 == (uint32_t)p->n) WakeByAddressAll(&p->done);
    }
}

static void pool_dispatch(Pool* p, TaskFn fn) {
    p->fn = fn;
    for (auto& c : p->ctr) c.v.store(0, std::memory_order_relaxed);
    p->done.store(0, std::memory_order_relaxed);
    p->gen.fetch_add(1, std::memory_order_release);
    WakeByAddressAll(&p->gen);
    // Caller waits (spins briefly; the job typically takes 0.1-10 ms).
    for (;;) {
        uint32_t d = p->done.load(std::memory_order_acquire);
        if (d == (uint32_t)p->n) break;
        wait_change(p->done, d, p->spin_ticks);
    }
}

// Dynamic chunked work distribution.
template <class F>
static inline void dyn_for(std::atomic<int32_t>& ctr, int total, int chunk, F&& f) {
    for (;;) {
        int s = ctr.fetch_add(chunk, std::memory_order_relaxed);
        if (s >= total) break;
        int e = s + chunk < total ? s + chunk : total;
        for (int u = s; u < e; u++) f(u);
    }
}

// ───────────────────────────── job phases ─────────────────────────────

template <bool VNNI>
static void run_int8_tokens(const uint8_t* chunk, int nblk, int8_t* q, float* s, int32_t* sm, int stride_q,
                            int stride_s, const int32_t* rows, int nrows, __m256* res) {
    // rows: list of activation row indices (<= 4)
    const int8_t* xq[4];
    const float* xs[4];
    const int32_t* xsum[4];
    for (int j = 0; j < nrows; j++) {
        xq[j] = q + (size_t)rows[j] * stride_q;
        xs[j] = s + (size_t)rows[j] * stride_s;
        xsum[j] = sm + (size_t)rows[j] * stride_s;
    }
    switch (nrows) {
        case 1: rg_dot_i8<1, VNNI>(chunk, nblk, xq, xs, xsum, res); break;
        case 2: rg_dot_i8<2, VNNI>(chunk, nblk, xq, xs, xsum, res); break;
        case 3: rg_dot_i8<3, VNNI>(chunk, nblk, xq, xs, xsum, res); break;
        default: rg_dot_i8<4, VNNI>(chunk, nblk, xq, xs, xsum, res); break;
    }
}

// Quantize a row as one (R=1) or two (R=2, residual) int8 rows at q[0..], q[stride..].
static void quant_act(const float* x, int n, int R, int8_t* q, float* s, int32_t* sum, size_t qstride, size_t sstride) {
    quant_row_i8(x, n, q, s, sum);
    if (R == 1) return;
    thread_local std::vector<float> res;
    if ((int)res.size() < n) res.resize(n);
    for (int b = 0; b < n / 128; b++)
        for (int i = b * 128; i < b * 128 + 128; i++) res[i] = x[i] - (float)q[i] * s[b];
    quant_row_i8(res.data(), n, q + qstride, s + sstride, sum + sstride);
}

// Dot of one row-group chunk with up to 4/R logical activation rows (each R physical rows, summed).
template <bool VNNI>
static inline void rg_logical(const uint8_t* chunk, int nblk, const int8_t* q, const float* s, const int32_t* sm,
                              int n_elems, int nbs, int R, const int32_t* lrows, int nl, __m256* res) {
    int32_t phys[4];
    int np = 0;
    for (int j = 0; j < nl; j++)
        for (int k = 0; k < R; k++) phys[np++] = lrows[j] * R + k;
    __m256 tmp[4];
    run_int8_tokens<VNNI>(chunk, nblk, (int8_t*)q, (float*)s, (int32_t*)sm, n_elems, nbs, phys, np, tmp);
    for (int j = 0; j < nl; j++) res[j] = R == 1 ? tmp[j] : _mm256_add_ps(tmp[2 * j], tmp[2 * j + 1]);
}

template <bool VNNI>
static void task_int8(Pool* p, int tid) {
    (void)tid;
    const MoeCpuJob& J = *p->job;
    const int H = J.hidden, I = J.inter, T = J.n_tokens;
    const int nbh = H / 128, nbi = I / 128;
    const size_t chunk_h = (size_t)nbh * (MOE_CPU_TILE_BYTES + 32);
    const size_t chunk_i = (size_t)nbi * (MOE_CPU_TILE_BYTES + 32);
    const int total_rows = J.tok_off[J.n_experts];
    const int Rx = (J.flags & MOE_CPU_FLAG_X_RESIDUAL) ? 2 : 1;
    const int Rh = (J.flags & MOE_CPU_FLAG_H_RESIDUAL) ? 2 : 1;
    const int cx = 4 / Rx, ch = 4 / Rh;  // logical rows per kernel call

    // phase 0: quantize x (physical row t*Rx + k), zero out
    dyn_for(p->ctr[0].v, T, 1, [&](int t) {
        size_t pr = (size_t)t * Rx;
        quant_act(J.x + (size_t)t * H, H, Rx, p->xq + pr * H, p->xs + pr * nbh, p->xsum + pr * nbh, H, nbh);
        std::memset(J.out + (size_t)t * H, 0, sizeof(float) * H);
    });
    p->barrier();

    // phase 1: gate/up per (expert, row-group) -> H rows (one per (expert, slot))
    const int rg_i = I / 8;
    dyn_for(p->ctr[1].v, J.n_experts * rg_i, 2, [&](int u) {
        int e = u / rg_i, rg = u % rg_i;
        const uint8_t* g = J.experts[e].gu + (size_t)rg * 2 * chunk_h;
        const uint8_t* up = g + chunk_h;
        int o0 = J.tok_off[e], o1 = J.tok_off[e + 1];
        for (int o = o0; o < o1; o += cx) {
            int nr = o1 - o < cx ? o1 - o : cx;
            int32_t rows[4];
            for (int j = 0; j < nr; j++) rows[j] = J.tok_idx[o + j];
            __m256 gv[4], uv[4];
            rg_logical<VNNI>(g, nbh, p->xq, p->xs, p->xsum, H, nbh, Rx, rows, nr, gv);
            rg_logical<VNNI>(up, nbh, p->xq, p->xs, p->xsum, H, nbh, Rx, rows, nr, uv);
            for (int j = 0; j < nr; j++) {
                alignas(32) float gg[8], uu[8];
                _mm256_store_ps(gg, gv[j]);
                _mm256_store_ps(uu, uv[j]);
                float* hrow = p->H + (size_t)(o + j) * I + rg * 8;
                for (int r = 0; r < 8; r++) hrow[r] = silu(gg[r]) * uu[r];
            }
        }
    });
    p->barrier();

    // phase 1b: quantize H rows (physical row r*Rh + k)
    dyn_for(p->ctr[2].v, total_rows, 4, [&](int r) {
        size_t pr = (size_t)r * Rh;
        quant_act(p->H + (size_t)r * I, I, Rh, p->hq + pr * I, p->hs + pr * nbi, p->hsum + pr * nbi, I, nbi);
    });
    p->barrier();

    // phase 2: down, each unit owns 8 output columns of every token -> race free
    dyn_for(p->ctr[3].v, H / 8, 2, [&](int rg) {
        for (int e = 0; e < J.n_experts; e++) {
            const uint8_t* d = J.experts[e].down + (size_t)rg * chunk_i;
            int o0 = J.tok_off[e], o1 = J.tok_off[e + 1];
            for (int o = o0; o < o1; o += ch) {
                int nr = o1 - o < ch ? o1 - o : ch;
                int32_t rows[4];
                for (int j = 0; j < nr; j++) rows[j] = o + j;
                __m256 y[4];
                rg_logical<VNNI>(d, nbi, p->hq, p->hs, p->hsum, I, nbi, Rh, rows, nr, y);
                for (int j = 0; j < nr; j++) {
                    float* orow = J.out + (size_t)J.tok_idx[o + j] * H + rg * 8;
                    _mm256_storeu_ps(orow, _mm256_fmadd_ps(y[j], _mm256_set1_ps(J.tok_w[o + j]), _mm256_loadu_ps(orow)));
                }
            }
        }
    });
}

static void task_fp8(Pool* p, int tid) {
    (void)tid;
    const MoeCpuJob& J = *p->job;
    const int H = J.hidden, I = J.inter, T = J.n_tokens;
    const int nbh = H / 128, nbi = I / 128;

    dyn_for(p->ctr[0].v, T, 1, [&](int t) { std::memset(J.out + (size_t)t * H, 0, sizeof(float) * H); });
    p->barrier();

    // phase 1: units of 4 rows of gate+up
    const int rg_i = I / 4;
    dyn_for(p->ctr[1].v, J.n_experts * rg_i, 4, [&](int u) {
        int e = u / rg_i, r0 = (u % rg_i) * 4;
        const MoeCpuExpert& E = J.experts[e];
        const uint8_t* g = E.gu + (size_t)r0 * H;
        const uint8_t* up = E.up + (size_t)r0 * H;
        const float* gs = E.gs + (size_t)(r0 / 128) * nbh;
        const float* us = E.us + (size_t)(r0 / 128) * nbh;
        int o = J.tok_off[e];
        const int oe = J.tok_off[e + 1];
        for (; o + 1 < oe; o += 2) {
            const float* x = J.x + (size_t)J.tok_idx[o] * H;
            const float* y = J.x + (size_t)J.tok_idx[o + 1] * H;
            float gx[4], ux[4], gy[4], uy[4];
            dot4_fp8_x2(g, H, gs, x, y, gx, gy);
            dot4_fp8_x2(up, H, us, x, y, ux, uy);
            float* hx = p->H + (size_t)o * I + r0;
            float* hy = p->H + (size_t)(o + 1) * I + r0;
            for (int r = 0; r < 4; r++) { hx[r] = h_gpu(gx[r], ux[r]); hy[r] = h_gpu(gy[r], uy[r]); }
        }
        for (; o < oe; o++) {
            const float* x = J.x + (size_t)J.tok_idx[o] * H;
            float gg[4], uu[4];
            dot4_fp8(g, H, gs, x, gg);
            dot4_fp8(up, H, us, x, uu);
            float* hrow = p->H + (size_t)o * I + r0;
            for (int r = 0; r < 4; r++) hrow[r] = h_gpu(gg[r], uu[r]);
        }
    });
    p->barrier();
    p->barrier();  // keep the same barrier count as the int8 task

    dyn_for(p->ctr[3].v, H / 8, 2, [&](int rg) {
        int r0 = rg * 8;
        for (int e = 0; e < J.n_experts; e++) {
            const MoeCpuExpert& E = J.experts[e];
            const uint8_t* d = E.down + (size_t)r0 * I;
            const float* ds = E.ds + (size_t)(r0 / 128) * nbi;
            int o = J.tok_off[e];
            const int oe = J.tok_off[e + 1];
            for (; o + 1 < oe; o += 2) {
                const float* h0 = p->H + (size_t)o * I;
                const float* h1 = p->H + (size_t)(o + 1) * I;
                alignas(32) float y[8], z[8];
                dot4_fp8_x2(d, I, ds, h0, h1, y, z);
                dot4_fp8_x2(d + (size_t)4 * I, I, ds, h0, h1, y + 4, z + 4);
                for (int r = 0; r < 8; r++) { y[r] = rbf(y[r]); z[r] = rbf(z[r]); }
                float* orow = J.out + (size_t)J.tok_idx[o] * H + r0;
                _mm256_storeu_ps(orow, _mm256_fmadd_ps(_mm256_load_ps(y), _mm256_set1_ps(J.tok_w[o]), _mm256_loadu_ps(orow)));
                float* orow1 = J.out + (size_t)J.tok_idx[o + 1] * H + r0;
                _mm256_storeu_ps(orow1, _mm256_fmadd_ps(_mm256_load_ps(z), _mm256_set1_ps(J.tok_w[o + 1]), _mm256_loadu_ps(orow1)));
            }
            for (; o < oe; o++) {
                const float* h = p->H + (size_t)o * I;
                alignas(32) float y[8];
                dot4_fp8(d, I, ds, h, y);
                dot4_fp8(d + (size_t)4 * I, I, ds, h, y + 4);
                for (int r = 0; r < 8; r++) y[r] = rbf(y[r]);
                float* orow = J.out + (size_t)J.tok_idx[o] * H + r0;
                _mm256_storeu_ps(orow, _mm256_fmadd_ps(_mm256_load_ps(y), _mm256_set1_ps(J.tok_w[o]), _mm256_loadu_ps(orow)));
            }
        }
    });
}

static void task_noop(Pool* p, int) {
    p->barrier();
    p->barrier();
    p->barrier();
}

}  // namespace

// ───────────────────────────── C API ─────────────────────────────

struct MoeCpuPool : Pool {};

// Round 6: restrict the whole process (every thread, present and future) to the logical processors of the
// performance cores (highest efficiency class) of processor group 0. Returns the number of logical processors
// kept, 0 when the CPU is not hybrid / nothing changed, -1 on failure.
extern "C" int32_t moe_cpu_restrict_to_pcores() {
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    std::vector<uint8_t> buf(len);
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data()), &len)) return -1;
    BYTE top = 0, low = 255;
    for (DWORD off = 0; off < len;) {
        auto* e = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data() + off);
        if (e->Relationship == RelationProcessorCore) {
            top = e->Processor.EfficiencyClass > top ? e->Processor.EfficiencyClass : top;
            low = e->Processor.EfficiencyClass < low ? e->Processor.EfficiencyClass : low;
        }
        off += e->Size;
    }
    if (top == low) return 0;
    KAFFINITY m = 0;
    for (DWORD off = 0; off < len;) {
        auto* e = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data() + off);
        if (e->Relationship == RelationProcessorCore && e->Processor.EfficiencyClass == top && e->Processor.GroupCount >= 1 &&
            e->Processor.GroupMask[0].Group == 0)
            m |= e->Processor.GroupMask[0].Mask;
        off += e->Size;
    }
    if (!m) return 0;
    if (!SetProcessAffinityMask(GetCurrentProcess(), (DWORD_PTR)m)) return -1;
    return (int32_t)__popcnt64(m);
}

extern "C" void moe_cpu_get_info(MoeCpuInfo* info) {
    int avx2, vnni, nl = 0;
    detect_isa(&avx2, &vnni);
    auto cores = enumerate_cores(&nl);
    BYTE maxc = 0, minc = 255;
    for (auto& c : cores) {
        if (c.eff_class > maxc) maxc = c.eff_class;
        if (c.eff_class < minc) minc = c.eff_class;
    }
    int np = 0, ne = 0;
    for (auto& c : cores) (c.eff_class == maxc ? np : ne)++;
    info->has_avx2 = avx2;
    info->has_avx_vnni = vnni;
    info->n_pcores = np;
    info->n_ecores = ne;
    info->n_logical = nl;
    info->hybrid = (maxc != minc) ? 1 : 0;
}

extern "C" MoeCpuPool* moe_cpu_pool_create(int32_t n_p, int32_t n_e, int32_t spin_us, int32_t force_avx2, int32_t pin) {
    int avx2, vnni, nl = 0;
    detect_isa(&avx2, &vnni);
    if (!avx2) return nullptr;
    auto cores = enumerate_cores(&nl);
    BYTE maxc = 0;
    for (auto& c : cores) maxc = c.eff_class > maxc ? c.eff_class : maxc;
    std::vector<CoreDesc> pc, ec;
    for (auto& c : cores) (c.eff_class == maxc ? pc : ec).push_back(c);
    if (n_p < 0 || n_p > (int)pc.size()) n_p = (int)pc.size();
    // n_e = -1: all E-cores but 2, which stay free for the submitting thread, the CUDA driver and the OS
    // (with every core occupied by a spinning, above-normal-priority worker the caller gets starved).
    if (n_e < 0) n_e = (int)ec.size() > 2 ? (int)ec.size() - 2 : 0;
    if (n_e > (int)ec.size()) n_e = (int)ec.size();
    if (n_p + n_e == 0) n_p = 1;

    auto* p = new MoeCpuPool();
    p->n_p = n_p;
    p->n_e = n_e;
    p->n = n_p + n_e;
    p->vnni = vnni && !force_avx2;
    p->spin_ticks = qpf() * (int64_t)(spin_us < 0 ? 0 : spin_us) / 1000000;
    if (pin) {
        for (int i = 0; i < n_p; i++) p->placement.push_back(pc[i]);
        for (int i = 0; i < n_e; i++) p->placement.push_back(ec[i]);
    } else {
        p->pinned_all.store(false);
    }
    for (int i = 0; i < p->n; i++) p->threads.emplace_back(worker_main, p, i);
    return p;
}

extern "C" void moe_cpu_pool_destroy(MoeCpuPool* p) {
    if (!p) return;
    {
        std::lock_guard<std::mutex> g(p->run_mtx);
        p->stop.store(1, std::memory_order_release);
        p->gen.fetch_add(1, std::memory_order_release);
        WakeByAddressAll(&p->gen);
    }
    for (auto& t : p->threads) t.join();
    _aligned_free(p->xq);
    _aligned_free(p->xs);
    _aligned_free(p->xsum);
    _aligned_free(p->H);
    _aligned_free(p->hq);
    _aligned_free(p->hs);
    _aligned_free(p->hsum);
    delete p;
}

extern "C" void moe_cpu_pool_get_info(const MoeCpuPool* p, MoeCpuPoolInfo* info) {
    info->n_threads = p->n;
    info->n_p_threads = p->n_p;
    info->n_e_threads = p->n_e;
    info->use_vnni = p->vnni ? 1 : 0;
    info->pinned = p->pinned_all.load() ? 1 : 0;
}

extern "C" int32_t moe_cpu_run(MoeCpuPool* p, const MoeCpuJob* job) {
    if (!p || !job) return -1;
    if (job->hidden % 128 || job->inter % 128 || job->n_tokens <= 0) return -2;
    std::lock_guard<std::mutex> g(p->run_mtx);
    const size_t T = job->n_tokens, Hd = job->hidden, I = job->inter;
    const size_t rows = (size_t)job->tok_off[job->n_experts];
    p->xq = (int8_t*)aligned_grow(p->xq, p->xq_cap, 2 * T * Hd);
    p->xs = (float*)aligned_grow(p->xs, p->xs_cap, 2 * T * (Hd / 128) * 4);
    p->xsum = (int32_t*)aligned_grow(p->xsum, p->xsum_cap, 2 * T * (Hd / 128) * 4);
    p->H = (float*)aligned_grow(p->H, p->H_cap, (rows + 1) * I * 4);
    p->hq = (int8_t*)aligned_grow(p->hq, p->hq_cap, 2 * (rows + 1) * I);
    p->hs = (float*)aligned_grow(p->hs, p->hs_cap, 2 * (rows + 1) * (I / 128) * 4);
    p->hsum = (int32_t*)aligned_grow(p->hsum, p->hsum_cap, 2 * (rows + 1) * (I / 128) * 4);
    if (!p->xq || !p->xs || !p->xsum || !p->H || !p->hq || !p->hs || !p->hsum) return -3;
    p->job = job;
    TaskFn fn = job->mode == 1 ? task_fp8 : (p->vnni ? task_int8<true> : task_int8<false>);
    pool_dispatch(p, fn);
    p->job = nullptr;
    return 0;
}

extern "C" int32_t moe_cpu_noop(MoeCpuPool* p) {
    std::lock_guard<std::mutex> g(p->run_mtx);
    pool_dispatch(p, task_noop);
    return 0;
}
