// mob-apple: Qwen Sparse Attention (QSA) — lightning indexer scoring and sparse GQA attention over selected keys.
#include "mob_common.h"

#define QSA_NSG 4
#define QSA_GPS 8  // groups per simdgroup in the indexer

// ------------------------------------------------------------------ indexer: score[t][g] = sum_h relu(q[t,h].kc[g]) / sqrt(d)
// q: [T][heads][d] f32; kc: [n_groups][d] (f32 or f16). grid = (ceil(n_groups / (NSG*GPS)), T), 128 threads.
// d % 32 == 0, d <= 256, heads*d <= 1024 (shm = heads*d floats).
template <typename KT>
MOB_INLINE void qsa_index_impl(device const float* q, device const KT* kc, device float* score, constant QsaArgs& a,
                               threadgroup float* qs, uint3 tgpig, uint3 tpitg, ushort tiisg, ushort sgitg) {
    const uint t = tgpig.y;
    const uint hd = a.heads * a.d;
    for (uint i = tpitg.x; i < hd; i += 32 * QSA_NSG) qs[i] = q[(ulong)t * hd + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint nd = a.d / 32;
    const float inv = 1.0f / sqrt(float(a.d));
    for (uint gi = 0; gi < QSA_GPS; ++gi) {
        const uint grp = (tgpig.x * QSA_NSG + sgitg) * QSA_GPS + gi;
        if (grp >= a.n_groups) break;
        float kd[8];
        for (uint jj = 0; jj < nd; ++jj) kd[jj] = float(kc[(ulong)grp * a.d + tiisg + 32 * jj]);
        float acc = 0.0f;
        for (uint h = 0; h < a.heads; ++h) {
            float p = 0.0f;
            for (uint jj = 0; jj < nd; ++jj) p += qs[h * a.d + tiisg + 32 * jj] * kd[jj];
            p = simd_sum(p);
            acc += max(p, 0.0f);
        }
        if (tiisg == 0) score[(ulong)t * a.n_groups + grp] = acc * inv;
    }
}
kernel void qsa_index_f32(device const float* q BUF(0), device const float* kc BUF(1), device float* score BUF(2),
                          constant QsaArgs& a BUF(3), threadgroup float* shm TGMEM(0), MOB_BUILTINS) {
    qsa_index_impl(q, kc, score, a, shm, tgpig, tpitg, tiisg, sgitg);
}
kernel void qsa_index_f16(device const float* q BUF(0), device const half* kc BUF(1), device float* score BUF(2),
                          constant QsaArgs& a BUF(3), threadgroup float* shm TGMEM(0), MOB_BUILTINS) {
    qsa_index_impl(q, kc, score, a, shm, tgpig, tpitg, tiisg, sgitg);
}

// ------------------------------------------------------------------ sparse attention (decode / prefill rows)
// q [T][nq][hd]; k, v [kv_len][nkv][hd] (f32 or f16); idx [T][n_sel] i32 (-1 = skip); out [T][nq][hd].
// grid = (nq, T), 128 threads: 4 simdgroups split the selected keys, online softmax per simdgroup, merged in shm.
// hd % 32 == 0, hd <= 256. shm = 4 * (2 + hd) floats.
template <typename KT>
MOB_INLINE void qsa_attn_impl(device const float* q, device const KT* k, device const KT* v, device const int* idx,
                              device float* out, constant QsaArgs& a, threadgroup float* shm, uint3 tgpig,
                              ushort tiisg, ushort sgitg) {
    const uint h = tgpig.x, t = tgpig.y;
    const uint hd = a.d, nd = hd / 32;
    const uint kh = h / (a.heads / a.n_kv);
    const float scale = 1.0f / sqrt(float(hd));
    float qv[8], acc[8];
    for (uint jj = 0; jj < nd; ++jj) {
        qv[jj] = q[((ulong)t * a.heads + h) * hd + tiisg + 32 * jj] * scale;
        acc[jj] = 0.0f;
    }
    float m = -1e30f, l = 0.0f;  // finite sentinel: safe under Metal fast-math
    device const int* sel = idx + (ulong)t * a.n_sel;
    for (uint s = sgitg; s < a.n_sel; s += QSA_NSG) {
        const int jtok = sel[s];
        if (jtok < 0 || (uint)jtok >= a.kv_len) continue;
        const ulong base = ((ulong)jtok * a.n_kv + kh) * hd;
        float d = 0.0f;
        for (uint jj = 0; jj < nd; ++jj) d += qv[jj] * float(k[base + tiisg + 32 * jj]);
        d = simd_sum(d);
        const float mn = max(m, d);
        const float corr = exp(m - mn), p = exp(d - mn);
        l = l * corr + p;
        for (uint jj = 0; jj < nd; ++jj) acc[jj] = acc[jj] * corr + p * float(v[base + tiisg + 32 * jj]);
        m = mn;
    }
    threadgroup float* M = shm;
    threadgroup float* L = shm + QSA_NSG;
    threadgroup float* ACC = shm + 2 * QSA_NSG;
    if (tiisg == 0) {
        M[sgitg] = m;
        L[sgitg] = l;
    }
    for (uint jj = 0; jj < nd; ++jj) ACC[sgitg * hd + tiisg + 32 * jj] = acc[jj];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {
        float mt = -1e30f;
        for (uint s = 0; s < QSA_NSG; ++s) mt = max(mt, M[s]);
        float lt = 0.0f, f[QSA_NSG];
        for (uint s = 0; s < QSA_NSG; ++s) {
            f[s] = (M[s] <= -1e29f) ? 0.0f : exp(M[s] - mt);
            lt += L[s] * f[s];
        }
        const float il = lt > 0.0f ? 1.0f / lt : 0.0f;
        for (uint jj = 0; jj < nd; ++jj) {
            float o = 0.0f;
            for (uint s = 0; s < QSA_NSG; ++s) o += ACC[s * hd + tiisg + 32 * jj] * f[s];
            out[((ulong)t * a.heads + h) * hd + tiisg + 32 * jj] = o * il;
        }
    }
}
kernel void qsa_attn_f32(device const float* q BUF(0), device const float* k BUF(1), device const float* v BUF(2),
                         device const int* idx BUF(3), device float* out BUF(4), constant QsaArgs& a BUF(5),
                         threadgroup float* shm TGMEM(0), MOB_BUILTINS) {
    qsa_attn_impl(q, k, v, idx, out, a, shm, tgpig, tiisg, sgitg);
}
kernel void qsa_attn_f16(device const float* q BUF(0), device const half* k BUF(1), device const half* v BUF(2),
                         device const int* idx BUF(3), device float* out BUF(4), constant QsaArgs& a BUF(5),
                         threadgroup float* shm TGMEM(0), MOB_BUILTINS) {
    qsa_attn_impl(q, k, v, idx, out, a, shm, tgpig, tiisg, sgitg);
}
