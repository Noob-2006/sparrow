// Gated DeltaNet (Qwen3-Next / Qwen4 linear attention), fp32 recurrent state.
// One block per value head, one thread per value column; the column of the state (DK floats) lives in registers.
// Tokens are consumed sequentially in a fused scan (prefill processes the whole chunk inside one kernel launch,
// decode is the T=1 case). Math is identical to torch_recurrent_gated_delta_rule / torch_chunk_gated_delta_rule:
//   S <- S*exp(g);  kv = S^T k;  delta = (v - kv)*beta;  S <- S + k delta^T;  o = S^T q
// with q,k L2-normalized (eps 1e-6) and q scaled by DK^-0.5. GQA: v head h uses k head h / (nv/nk).
#include "common.cuh"

template <int DK>
__device__ __forceinline__ void deltanet_scan_body(const float* __restrict__ x, int ldx, int key_dim,
                                     const float* __restrict__ a, const float* __restrict__ b, int ldab,
                                     const float* __restrict__ A_log, const float* __restrict__ dt_bias,
                                     float* __restrict__ state, int ring, long long L, int keep, int zero_init,
                                     float* __restrict__ out, int ldo, int T, int nk, int nv) {
    __shared__ float q_s[DK];
    __shared__ float k_s[DK];
    __shared__ float sh[32];
    const int h = blockIdx.x;
    const int dv = blockDim.x;
    const int v = threadIdx.x;
    const int kh = h / (nv / nk);
    const size_t slot_elems = (size_t)nv * DK * dv;
    float s[DK];
    {
        const float* sp = state + (size_t)(L % ring) * slot_elems + (size_t)h * DK * dv + v;
#pragma unroll
        for (int k = 0; k < DK; ++k) s[k] = zero_init ? 0.f : sp[(size_t)k * dv];
    }
    const float A = -expf(A_log[h]);
    const float dtb = dt_bias[h];
    const float qscale = rsqrtf((float)DK);
    int t0 = T - keep;
    if (t0 < 0) t0 = 0;
    for (int t = 0; t < T; ++t) {
        const float* xr = x + (size_t)t * ldx;
        float sq = 0.f, sk = 0.f;
        float qv[(DK + 31) / 32], kv[(DK + 31) / 32];
        int n = 0;
        for (int i = v; i < DK; i += dv, ++n) {
            qv[n] = round_bf(xr[kh * DK + i]);
            kv[n] = round_bf(xr[key_dim + kh * DK + i]);
            sq += qv[n] * qv[n];
            sk += kv[n] * kv[n];
        }
        sq = block_sum(sq, sh);
        sk = block_sum(sk, sh);
        const float rq = rsqrtf(sq + 1e-6f) * qscale;
        const float rk = rsqrtf(sk + 1e-6f);
        n = 0;
        for (int i = v; i < DK; i += dv, ++n) {
            q_s[i] = qv[n] * rq;
            k_s[i] = kv[n] * rk;
        }
        __syncthreads();
        const float av = round_bf(a[(size_t)t * ldab + h]);
        const float g = A * softplus_f(av + dtb);
        const float beta = round_bf(sigmoid_f(round_bf(b[(size_t)t * ldab + h])));
        const float vv = round_bf(xr[2 * key_dim + h * dv + v]);
        const float decay = expf(g);
        float kvm = 0.f;
#pragma unroll
        for (int k = 0; k < DK; ++k) {
            s[k] *= decay;
            kvm = fmaf(s[k], k_s[k], kvm);
        }
        const float delta = (vv - kvm) * beta;
        float o = 0.f;
#pragma unroll
        for (int k = 0; k < DK; ++k) {
            s[k] = fmaf(k_s[k], delta, s[k]);
            o = fmaf(s[k], q_s[k], o);
        }
        out[(size_t)t * ldo + h * dv + v] = o;
        if (t >= t0) {
            float* so = state + (size_t)((L + t + 1) % ring) * slot_elems + (size_t)h * DK * dv + v;
#pragma unroll
            for (int k = 0; k < DK; ++k) so[(size_t)k * dv] = s[k];
        }
        __syncthreads();
    }
}

template <int DK>
__global__ void deltanet_scan_kernel(const float* __restrict__ x, int ldx, int key_dim,
                                     const float* __restrict__ a, const float* __restrict__ b, int ldab,
                                     const float* __restrict__ A_log, const float* __restrict__ dt_bias,
                                     float* __restrict__ state, int ring, long long L, int keep, int zero_init,
                                     float* __restrict__ out, int ldo, int T, int nk, int nv,
                                     const long long* __restrict__ dL) {
    if (dL) L = *dL;
    deltanet_scan_body<DK>(x, ldx, key_dim, a, b, ldab, A_log, dt_bias, state, ring, L, keep, zero_init, out, ldo, T,
                           nk, nv);
}

// Multi-sequence decode (round 3): blockIdx.y = sequence. Each sequence has its own rows [row0, row0+t) of x / a /
// b / out, its own state ring (desc.dn_state + layer_off floats) and position desc.L. Same math as the single
// sequence kernel (shared body), so a sequence in a batch gets bit-identical DeltaNet outputs.
template <int DK>
__global__ void deltanet_scan_batch_kernel(const float* __restrict__ x, int ldx, int key_dim,
                                           const float* __restrict__ a, const float* __restrict__ b, int ldab,
                                           const float* __restrict__ A_log, const float* __restrict__ dt_bias,
                                           const BatchSeq* __restrict__ bd, long long layer_off, int ring,
                                           float* __restrict__ out, int ldo, int nk, int nv) {
    const BatchSeq d = bd[blockIdx.y];
    if (d.t <= 0) return;
    deltanet_scan_body<DK>(x + (size_t)d.row0 * ldx, ldx, key_dim, a + (size_t)d.row0 * ldab, b + (size_t)d.row0 * ldab,
                           ldab, A_log, dt_bias, d.dn_state + layer_off, ring, d.L, d.keep < 1 ? 1 : d.keep, d.zero,
                           out + (size_t)d.row0 * ldo, ldo, d.t, nk, nv);
}

// x: conv output f32 [T, 2*key_dim + value_dim]; a, b: f32 [T, nv] (ld ldab); out f32 [T, nv*dv].
MC_EXPORT int moe_core_deltanet_scan(const float* x, int ldx, int key_dim, const float* a, const float* b, int ldab,
                                     const float* A_log, const float* dt_bias, float* state, int ring, long long L,
                                     int keep, int zero_init, float* out, int ldo, int T, int nk, int nv, int dk,
                                     int dv, const long long* dL, cudaStream_t s) {
    if (T <= 0) return 0;
    if (keep < 1) keep = 1;
    switch (dk) {
        case 32:
            deltanet_scan_kernel<32><<<nv, dv, 0, s>>>(x, ldx, key_dim, a, b, ldab, A_log, dt_bias, state, ring, L,
                                                      keep, zero_init, out, ldo, T, nk, nv, dL);
            break;
        case 64:
            deltanet_scan_kernel<64><<<nv, dv, 0, s>>>(x, ldx, key_dim, a, b, ldab, A_log, dt_bias, state, ring, L,
                                                      keep, zero_init, out, ldo, T, nk, nv, dL);
            break;
        case 128:
            deltanet_scan_kernel<128><<<nv, dv, 0, s>>>(x, ldx, key_dim, a, b, ldab, A_log, dt_bias, state, ring, L,
                                                       keep, zero_init, out, ldo, T, nk, nv, dL);
            break;
        default:
            return -1;
    }
    return 0;
}

MC_EXPORT int moe_core_deltanet_scan_batch(const float* x, int ldx, int key_dim, const float* a, const float* b,
                                           int ldab, const float* A_log, const float* dt_bias, const void* bd,
                                           int nseq, long long layer_off, int ring, float* out, int ldo, int nk,
                                           int nv, int dk, int dv, cudaStream_t s) {
    if (nseq <= 0) return 0;
    dim3 g(nv, nseq);
    const BatchSeq* d = (const BatchSeq*)bd;
    switch (dk) {
        case 32:
            deltanet_scan_batch_kernel<32><<<g, dv, 0, s>>>(x, ldx, key_dim, a, b, ldab, A_log, dt_bias, d, layer_off, ring, out, ldo, nk, nv);
            break;
        case 64:
            deltanet_scan_batch_kernel<64><<<g, dv, 0, s>>>(x, ldx, key_dim, a, b, ldab, A_log, dt_bias, d, layer_off, ring, out, ldo, nk, nv);
            break;
        case 128:
            deltanet_scan_batch_kernel<128><<<g, dv, 0, s>>>(x, ldx, key_dim, a, b, ldab, A_log, dt_bias, d, layer_off, ring, out, ldo, nk, nv);
            break;
        default:
            return -1;
    }
    return 0;
}
MC_EXPORT int moe_core_batch_seq_size() { return (int)sizeof(BatchSeq); }
