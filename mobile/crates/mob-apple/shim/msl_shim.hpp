// MSL -> host C++17 shim (mob-apple). Lets the Metal kernel sources in ../msl run on a CPU:
//  * address-space qualifiers (device/constant/threadgroup/thread) and `kernel` become no-ops;
//  * builtins (thread/threadgroup position, simd lane/group) are plain parameters filled by the dispatcher;
//  * every GPU thread of a threadgroup is a cooperative fiber (Windows Fibers / POSIX ucontext), so
//    threadgroup_barrier / simdgroup_barrier and simd_* reductions have their real semantics;
//  * simdgroup 8x8 matrices are emulated with a full copy of the matrix per lane (all lanes compute the
//    same result, which is exactly what the collective op guarantees);
//  * threadgroup atomics are plain ops (fibers of one threadgroup never run concurrently).
// Only what the mob-apple kernels use is provided.
#pragma once
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

typedef uint8_t uchar;
typedef uint16_t ushort;
typedef uint32_t uint;
typedef uint64_t ulong;
typedef signed char i8;

struct uint3 {
    uint x, y, z;
};
struct ulong2 {
    ulong x, y;
    ulong2(ulong a = 0, ulong b = 0) : x(a), y(b) {}
};

// ---------------------------------------------------------------- half (IEEE binary16, RNE conversion)
inline float mobshim_h2f(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 0x1F, m = h & 0x3FF, bits;
    if (e == 0) {
        if (m == 0) {
            bits = s;
        } else {  // subnormal
            e = 127 - 15 + 1;
            while (!(m & 0x400)) {
                m <<= 1;
                e--;
            }
            m &= 0x3FF;
            bits = s | (e << 23) | (m << 13);
        }
    } else if (e == 31) {
        bits = s | 0x7F800000 | (m << 13);
    } else {
        bits = s | ((e + 127 - 15) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}
inline uint16_t mobshim_f2h(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t s = (x >> 16) & 0x8000;
    int32_t e = (int32_t)((x >> 23) & 0xFF) - 127 + 15;
    uint32_t m = x & 0x7FFFFF;
    if (((x >> 23) & 0xFF) == 0xFF) return (uint16_t)(s | 0x7C00 | (m ? 0x200 : 0));
    if (e >= 31) return (uint16_t)(s | 0x7C00);
    if (e <= 0) {
        if (e < -10) return (uint16_t)s;
        m |= 0x800000;
        uint32_t shift = (uint32_t)(14 - e);
        uint32_t hm = m >> shift, rem = m & ((1u << shift) - 1), halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (hm & 1))) hm++;
        return (uint16_t)(s | hm);
    }
    uint32_t hm = m >> 13, rem = m & 0x1FFF;
    uint32_t out = s | ((uint32_t)e << 10) | hm;
    if (rem > 0x1000 || (rem == 0x1000 && (hm & 1))) out++;
    return (uint16_t)out;
}
struct half {
    uint16_t bits;
    half() = default;
    half(float f) : bits(mobshim_f2h(f)) {}
    operator float() const { return mobshim_h2f(bits); }
};
static_assert(sizeof(half) == 2, "half must be 2 bytes");

template <typename T, typename S>
inline T as_type(S v) {
    static_assert(sizeof(T) == sizeof(S), "as_type size mismatch");
    T t;
    std::memcpy(&t, &v, sizeof(T));
    return t;
}

// ---------------------------------------------------------------- math (metal:: names)
using std::cos;
using std::exp;
using std::fabs;
using std::log;
using std::pow;
using std::sin;
using std::sqrt;
inline float rsqrt(float x) { return 1.0f / std::sqrt(x); }
template <typename T>
inline T max(T a, T b) { return a > b ? a : b; }
template <typename T>
inline T min(T a, T b) { return a < b ? a : b; }
using std::fmax;
using std::fmin;
template <typename T>
inline T clamp(T v, T lo, T hi) { return v < lo ? lo : (v > hi ? hi : v); }
namespace metal {}

// ---------------------------------------------------------------- runtime hooks (shim_runtime.cpp)
enum class mem_flags : int { mem_none = 0, mem_device = 1, mem_threadgroup = 2, mem_texture = 4 };
inline mem_flags operator|(mem_flags a, mem_flags b) { return (mem_flags)((int)a | (int)b); }
extern "C" void mobshim_barrier(int simd_scope);
// simd exchange: every active lane publishes 8 bytes; returns all 32 slots + active-lane mask.
extern "C" uint32_t mobshim_simd_exchange(uint64_t mine, uint64_t* all32);
extern "C" uint32_t mobshim_lane_id();

inline void threadgroup_barrier(mem_flags) { mobshim_barrier(0); }
inline void simdgroup_barrier(mem_flags) { mobshim_barrier(1); }

template <typename T>
inline uint64_t mobshim_pack(T v) {
    uint64_t u = 0;
    std::memcpy(&u, &v, sizeof(T));
    return u;
}
template <typename T>
inline T mobshim_unpack(uint64_t u) {
    T v;
    std::memcpy(&v, &u, sizeof(T));
    return v;
}
template <typename T, typename F>
inline T mobshim_simd_reduce(T v, F f) {
    uint64_t all[32];
    uint32_t mask = mobshim_simd_exchange(mobshim_pack(v), all);
    bool first = true;
    T acc{};
    for (int i = 0; i < 32; ++i) {  // lane order, like a deterministic tree would be
        if (!(mask >> i & 1)) continue;
        T x = mobshim_unpack<T>(all[i]);
        acc = first ? x : f(acc, x);
        first = false;
    }
    return acc;
}
template <typename T>
inline T simd_sum(T v) { return mobshim_simd_reduce(v, [](T a, T b) { return a + b; }); }
template <typename T>
inline T simd_max(T v) { return mobshim_simd_reduce(v, [](T a, T b) { return a > b ? a : b; }); }
template <typename T>
inline T simd_min(T v) { return mobshim_simd_reduce(v, [](T a, T b) { return a < b ? a : b; }); }
template <typename T>
inline T simd_shuffle(T v, ushort lane) {
    uint64_t all[32];
    mobshim_simd_exchange(mobshim_pack(v), all);
    return mobshim_unpack<T>(all[lane & 31]);
}
template <typename T>
inline T simd_broadcast(T v, ushort lane) { return simd_shuffle(v, lane); }
template <typename T>
inline T simd_shuffle_xor(T v, ushort m) {
    uint64_t all[32];
    mobshim_simd_exchange(mobshim_pack(v), all);
    return mobshim_unpack<T>(all[(mobshim_lane_id() ^ m) & 31]);
}
template <typename T>
inline T simd_prefix_exclusive_sum(T v) {
    uint64_t all[32];
    uint32_t mask = mobshim_simd_exchange(mobshim_pack(v), all);
    uint32_t me = mobshim_lane_id();
    T acc{};
    for (uint32_t i = 0; i < me; ++i)
        if (mask >> i & 1) acc = acc + mobshim_unpack<T>(all[i]);
    return acc;
}

// ---------------------------------------------------------------- threadgroup atomics (cooperative => plain)
enum memory_order { memory_order_relaxed = 0 };
struct atomic_uint {
    uint v;
};
struct atomic_int {
    int v;
};
inline uint atomic_fetch_add_explicit(atomic_uint* p, uint x, memory_order) {
    uint o = p->v;
    p->v += x;
    return o;
}
inline int atomic_fetch_add_explicit(atomic_int* p, int x, memory_order) {
    int o = p->v;
    p->v += x;
    return o;
}
inline uint atomic_load_explicit(atomic_uint* p, memory_order) { return p->v; }
inline void atomic_store_explicit(atomic_uint* p, uint x, memory_order) { p->v = x; }

// ---------------------------------------------------------------- simdgroup matrices (8x8)
template <typename T, int R, int C>
struct simdgroup_matrix {
    float e[R * C];
};
typedef simdgroup_matrix<float, 8, 8> simdgroup_float8x8;
typedef simdgroup_matrix<half, 8, 8> simdgroup_half8x8;

template <typename T>
inline float mobshim_round_to(float v) { return v; }
template <>
inline float mobshim_round_to<half>(float v) { return (float)half(v); }

template <typename T, int R, int C>
inline simdgroup_matrix<T, R, C> make_filled_simdgroup_matrix(T v) {
    simdgroup_matrix<T, R, C> m;
    for (int i = 0; i < R * C; ++i) m.e[i] = mobshim_round_to<T>((float)v);
    return m;
}
template <typename T, typename S>
inline void simdgroup_load(simdgroup_matrix<T, 8, 8>& d, const S* src, ulong elements_per_row = 8,
                           ulong2 origin = ulong2(0, 0), bool transpose = false) {
    for (int r = 0; r < 8; ++r)
        for (int c = 0; c < 8; ++c) {
            ulong idx = transpose ? (origin.y + c) * elements_per_row + origin.x + r
                                  : (origin.y + r) * elements_per_row + origin.x + c;
            d.e[r * 8 + c] = mobshim_round_to<T>((float)src[idx]);
        }
}
template <typename T, typename S>
inline void simdgroup_store(const simdgroup_matrix<T, 8, 8>& m, S* dst, ulong elements_per_row = 8,
                            ulong2 origin = ulong2(0, 0), bool transpose = false) {
    for (int r = 0; r < 8; ++r)
        for (int c = 0; c < 8; ++c) {
            ulong idx = transpose ? (origin.y + c) * elements_per_row + origin.x + r
                                  : (origin.y + r) * elements_per_row + origin.x + c;
            dst[idx] = (S)m.e[r * 8 + c];
        }
}
template <typename TD, typename TA, typename TB, typename TC>
inline void simdgroup_multiply_accumulate(simdgroup_matrix<TD, 8, 8>& d, const simdgroup_matrix<TA, 8, 8>& a,
                                          const simdgroup_matrix<TB, 8, 8>& b,
                                          const simdgroup_matrix<TC, 8, 8>& c) {
    simdgroup_matrix<TD, 8, 8> r;
    for (int i = 0; i < 8; ++i)
        for (int j = 0; j < 8; ++j) {
            float s = c.e[i * 8 + j];
            for (int k = 0; k < 8; ++k) s += a.e[i * 8 + k] * b.e[k * 8 + j];
            r.e[i * 8 + j] = mobshim_round_to<TD>(s);
        }
    d = r;
}

// ---------------------------------------------------------------- MSL keywords -> nothing (defined last!)
#define kernel
#define device
#define constant const
#define threadgroup
#define thread
#define BUF(n)
#define TGMEM(n)
#define MOB_BUILTINS uint3 tgpig, uint3 tpitg, uint3 ntg, ushort tiisg, ushort sgitg
#define MOB_INLINE inline
#define MOB_HOST_SHIM 1
