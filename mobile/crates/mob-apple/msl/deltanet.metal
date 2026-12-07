// mob-apple: Gated DeltaNet (Qwen3-Next / Qwen4 linear attention), f32 state [Hv][dk][dv].
// q, k: [T][Hv][dk] (already l2-normalized, q scaled), v: [T][Hv][dv], g: [T][Hv] log-decay, beta: [T][Hv].
//   S <- S*exp(g);  kv = S^T k;  delta = (v - kv)*beta;  S <- S + k delta^T;  o = S^T q
// Thread mapping (both kernels): threadgroup = 4 simdgroups = 128 threads handles v-head h and a block of 32 state
// columns j; simdgroup sg owns state rows i in [32 sg, 32 sg + 32) of column j = 32*blk + lane in registers.
// grid = (Hv, dv / 32). dk must be 128.
#include "mob_common.h"

#define DN_DK 128
#define DN_C 16  // chunk length of the chunked (WY / UT-transform) prefill kernel

// ------------------------------------------------------------------ sequential scan (decode, T small)
// shm: q[128] k[128] red[128] red2[128] floats = 2 KB
kernel void deltanet_scan(device const float* q BUF(0), device const float* k BUF(1), device const float* v BUF(2),
                          device const float* g BUF(3), device const float* beta BUF(4), device float* state BUF(5),
                          device float* out BUF(6), constant DnArgs& a BUF(7), threadgroup float* shm TGMEM(0),
                          MOB_BUILTINS) {
    threadgroup float* qs = shm;
    threadgroup float* ks = shm + DN_DK;
    threadgroup float* red = shm + 2 * DN_DK;
    threadgroup float* red2 = shm + 3 * DN_DK;
    const uint h = tgpig.x, lane = tiisg, sg = sgitg, tid = sg * 32 + lane;
    const uint j = tgpig.y * 32 + lane, i0 = sg * 32;
    device float* S = state + (ulong)h * DN_DK * a.dv;
    float s[32];
    for (uint ii = 0; ii < 32; ++ii) s[ii] = S[(ulong)(i0 + ii) * a.dv + j];
    for (uint t = 0; t < a.n_tok; ++t) {
        const ulong th = (ulong)t * a.hv + h;
        qs[tid] = q[th * DN_DK + tid];
        ks[tid] = k[th * DN_DK + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float decay = exp(g[th]);
        const float b = beta[th];
        float p = 0.0f;
        for (uint ii = 0; ii < 32; ++ii) {
            s[ii] *= decay;
            p += s[ii] * ks[i0 + ii];
        }
        red[tid] = p;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float kv = red[lane] + red[32 + lane] + red[64 + lane] + red[96 + lane];
        const float delta = (v[th * a.dv + j] - kv) * b;
        float po = 0.0f;
        for (uint ii = 0; ii < 32; ++ii) {
            s[ii] += ks[i0 + ii] * delta;
            po += s[ii] * qs[i0 + ii];
        }
        red2[tid] = po;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) out[th * a.dv + j] = red2[lane] + red2[32 + lane] + red2[64 + lane] + red2[96 + lane];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint ii = 0; ii < 32; ++ii) S[(ulong)(i0 + ii) * a.dv + j] = s[ii];
}

// ------------------------------------------------------------------ chunked form (prefill), chunks of DN_C tokens
// Per chunk (HF torch_chunk_gated_delta_rule): gc = cumsum(g); A[t][s] = -beta_t (k_t.k_s) e^{gc_t-gc_s} (s<t);
// T = (I - A)^-1 by forward substitution; U = T (beta*v); W = T (beta e^{gc} k);
// v_new = U - W S; o = e^{gc} q S + tril(q k^T e^{gc_t-gc_s}) v_new; S = e^{gc_last} S + (k e^{gc_last-gc})^T v_new.
// n_tok must be a multiple of DN_C (the host runs the remainder through deltanet_scan).
// shm floats: Q[16][128] K[16][128] W[16][128] gc[16] bt[16] A[16][16] U[16][32] O[16][32] red[128] red2[128]
//           = 2048*3 + 32 + 256 + 512*2 + 256 = 7712 floats = 30.8 KB
kernel void deltanet_chunk(device const float* q BUF(0), device const float* k BUF(1), device const float* v BUF(2),
                           device const float* g BUF(3), device const float* beta BUF(4), device float* state BUF(5),
                           device float* out BUF(6), constant DnArgs& a BUF(7), threadgroup float* shm TGMEM(0),
                           MOB_BUILTINS) {
    threadgroup float* Q = shm;
    threadgroup float* K = Q + DN_C * DN_DK;
    threadgroup float* W = K + DN_C * DN_DK;
    threadgroup float* gc = W + DN_C * DN_DK;
    threadgroup float* bt = gc + DN_C;
    threadgroup float* A = bt + DN_C;
    threadgroup float* U = A + DN_C * DN_C;
    threadgroup float* O = U + DN_C * 32;
    threadgroup float* red = O + DN_C * 32;
    threadgroup float* red2 = red + 128;
    const uint h = tgpig.x, lane = tiisg, sg = sgitg, tid = sg * 32 + lane;
    const uint j = tgpig.y * 32 + lane, i0 = sg * 32;
    device float* S = state + (ulong)h * DN_DK * a.dv;
    float s[32];
    for (uint ii = 0; ii < 32; ++ii) s[ii] = S[(ulong)(i0 + ii) * a.dv + j];
    for (uint c0 = 0; c0 + DN_C <= a.n_tok; c0 += DN_C) {
        // 1. load chunk
        for (uint t = 0; t < DN_C; ++t) {
            const ulong th = (ulong)(c0 + t) * a.hv + h;
            Q[t * DN_DK + tid] = q[th * DN_DK + tid];
            K[t * DN_DK + tid] = k[th * DN_DK + tid];
        }
        if (tid < DN_C) bt[tid] = beta[(ulong)(c0 + tid) * a.hv + h];
        if (tid == 0) {
            float acc = 0.0f;
            for (uint t = 0; t < DN_C; ++t) {
                acc += g[(ulong)(c0 + t) * a.hv + h];
                gc[t] = acc;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // 2. A (strictly lower)
        for (uint e = tid; e < DN_C * DN_C; e += 128) {
            const uint t = e / DN_C, u = e % DN_C;
            float val = 0.0f;
            if (u < t) {
                float d = 0.0f;
                for (uint i = 0; i < DN_DK; ++i) d += K[t * DN_DK + i] * K[u * DN_DK + i];
                val = -bt[t] * d * exp(gc[t] - gc[u]);
            }
            A[e] = val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // 3. forward substitution: A[i][u] += sum_{u<m<i} A[i][m] A[m][u]
        for (uint i = 1; i < DN_C; ++i) {
            float nv = 0.0f;
            if (tid < i) {
                nv = A[i * DN_C + tid];
                for (uint m = tid + 1; m < i; ++m) nv += A[i * DN_C + m] * A[m * DN_C + tid];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < i) A[i * DN_C + tid] = nv;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        // 4. U = T (beta v) for this column block; W = T (beta e^gc k)
        {
            float vb[DN_C];
            for (uint u = 0; u < DN_C; ++u) vb[u] = bt[u] * v[((ulong)(c0 + u) * a.hv + h) * a.dv + j];
            for (uint tt = 0; tt < 4; ++tt) {
                const uint t = sg * 4 + tt;
                float acc = vb[t];
                for (uint u = 0; u < t; ++u) acc += A[t * DN_C + u] * vb[u];
                U[t * 32 + lane] = acc;
            }
            const uint i = tid;  // one k-dim per thread
            float kb[DN_C];
            for (uint u = 0; u < DN_C; ++u) kb[u] = bt[u] * exp(gc[u]) * K[u * DN_DK + i];
            for (uint t = 0; t < DN_C; ++t) {
                float acc = kb[t];
                for (uint u = 0; u < t; ++u) acc += A[t * DN_C + u] * kb[u];
                W[t * DN_DK + i] = acc;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // 5. inter-chunk terms with the old state
        for (uint t = 0; t < DN_C; ++t) {
            float pw = 0.0f, pq = 0.0f;
            for (uint ii = 0; ii < 32; ++ii) {
                pw += W[t * DN_DK + i0 + ii] * s[ii];
                pq += Q[t * DN_DK + i0 + ii] * s[ii];
            }
            red[tid] = pw;
            red2[tid] = pq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0) {
                U[t * 32 + lane] -= red[lane] + red[32 + lane] + red[64 + lane] + red[96 + lane];
                O[t * 32 + lane] = exp(gc[t]) * (red2[lane] + red2[32 + lane] + red2[64 + lane] + red2[96 + lane]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        // 6. intra-chunk: A <- tril(q k^T e^{gc_t - gc_s}) incl. diagonal, O += A v_new
        for (uint e = tid; e < DN_C * DN_C; e += 128) {
            const uint t = e / DN_C, u = e % DN_C;
            float val = 0.0f;
            if (u <= t) {
                float d = 0.0f;
                for (uint i = 0; i < DN_DK; ++i) d += Q[t * DN_DK + i] * K[u * DN_DK + i];
                val = d * exp(gc[t] - gc[u]);
            }
            A[e] = val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint tt = 0; tt < 4; ++tt) {
            const uint t = sg * 4 + tt;
            float acc = O[t * 32 + lane];
            for (uint u = 0; u <= t; ++u) acc += A[t * DN_C + u] * U[u * 32 + lane];
            out[((ulong)(c0 + t) * a.hv + h) * a.dv + j] = acc;
        }
        // 7. state update
        const float glast = gc[DN_C - 1];
        const float dl = exp(glast);
        for (uint ii = 0; ii < 32; ++ii) {
            float acc = s[ii] * dl;
            for (uint u = 0; u < DN_C; ++u) acc += K[u * DN_DK + i0 + ii] * exp(glast - gc[u]) * U[u * 32 + lane];
            s[ii] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint ii = 0; ii < 32; ++ii) S[(ulong)(i0 + ii) * a.dv + j] = s[ii];
}
