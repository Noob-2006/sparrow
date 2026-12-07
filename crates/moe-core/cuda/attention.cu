// Dense full attention baseline (exact Qwen4 attention while every key is selected by the QSA indexer).
// q_proj gives per head [q(hd) | gate(hd)]; q_norm/k_norm are per-head RMSNorm (1+w); partial NeoX RoPE on the
// first rot_dim dims (text-only interleaved M-RoPE == plain RoPE since all 3 position components are equal);
// GQA causal softmax attention; output *= sigmoid(gate).
#include "common.cuh"

// grid (T, nh + 2*nkv), block hd threads.
__global__ void attn_prep_kernel(const float* __restrict__ qg, int ldqg, const float* __restrict__ kp,
                                 const float* __restrict__ vp, int ldkv, const bf16* __restrict__ qnw,
                                 const bf16* __restrict__ knw, float eps, int nh, int nkv, int hd, int rot,
                                 const float* __restrict__ inv_freq, long long pos0, int bf16_trig,
                                 bf16* __restrict__ q_out, bf16* __restrict__ kcache, bf16* __restrict__ vcache,
                                 const long long* __restrict__ rpos, int sec1, int sec2) {
    extern __shared__ float y[];
    __shared__ float sh[32];
    const int t = blockIdx.x, slot = blockIdx.y, d = threadIdx.x;
    const long long pos = pos0 + t;
    if (slot >= nh + nkv) {  // V head: copy
        int j = slot - nh - nkv;
        vcache[((size_t)pos * nkv + j) * hd + d] = f2bf(vp[(size_t)t * ldkv + j * hd + d]);
        return;
    }
    const bool isq = slot < nh;
    const int j = isq ? slot : slot - nh;
    float x = isq ? qg[(size_t)t * ldqg + (size_t)j * 2 * hd + d] : kp[(size_t)t * ldkv + j * hd + d];
    x = round_bf(x);
    float ss = block_sum(x * x, sh);
    float rs = rsqrtf(ss / (float)hd + eps);
    const bf16* w = isq ? qnw : knw;
    float v = round_bf(x * rs * (1.0f + bf2f(w[d])));
    y[d] = v;
    __syncthreads();
    if (d < rot) {
        int half = rot / 2;
        int i = d < half ? d : d - half;
        // interleaved MRoPE (HF apply_interleaved_mrope): frequency i uses h if i%3==1 && i<3*sec1, w if
        // i%3==2 && i<3*sec2, else t. Text tokens (rpos == nullptr) use the cache index on all three axes.
        long long rp = pos;
        if (rpos) {
            int comp = (i % 3 == 1 && i < 3 * sec1) ? 1 : ((i % 3 == 2 && i < 3 * sec2) ? 2 : 0);
            rp = rpos[(size_t)t * 3 + comp];
        }
        float ang = (float)rp * inv_freq[i];
        float c = cosf(ang), s = sinf(ang);
        if (bf16_trig) { c = round_bf(c); s = round_bf(s); }
        float other = d < half ? -y[d + half] : y[d - half];
        v = round_bf(round_bf(v * c) + round_bf(other * s));
    }
    if (isq) q_out[((size_t)t * nh + j) * hd + d] = f2bf(v);
    else kcache[((size_t)pos * nkv + j) * hd + d] = f2bf(v);
}

MC_EXPORT void moe_core_attn_prep(const float* qg, int ldqg, const float* kp, const float* vp, int ldkv,
                                  const bf16* qnw, const bf16* knw, float eps, int nh, int nkv, int hd, int rot,
                                  const float* inv_freq, long long pos0, int bf16_trig, int T, bf16* q_out,
                                  bf16* kcache, bf16* vcache, const long long* rpos, int sec1, int sec2,
                                  cudaStream_t s) {
    if (T <= 0) return;
    dim3 grid(T, nh + 2 * nkv);
    attn_prep_kernel<<<grid, hd, hd * sizeof(float), s>>>(qg, ldqg, kp, vp, ldkv, qnw, knw, eps, nh, nkv, hd, rot,
                                                         inv_freq, pos0, bf16_trig, q_out, kcache, vcache, rpos,
                                                         sec1, sec2);
}

// Split-KV ("flash decoding"): grid (T, nkv, nsplit), block 32*G (warp = one query head); each block covers keys
// [split*CH, split*CH+CH) and writes partial (m, l, acc[hd]); attn_combine merges the splits and applies the gate.
template <int DPL>
__global__ void attn_kernel(const bf16* __restrict__ q, const bf16* __restrict__ kc, const bf16* __restrict__ vc,
                            int nh, int nkv, long long pos0, float scale, int CH, int nsplit,
                            float* __restrict__ part) {
    const int hd = DPL * 32;
    const int t = blockIdx.x, kvh = blockIdx.y, sp = blockIdx.z;
    const int G = nh / nkv;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int head = kvh * G + warp;
    const long long npos = pos0 + t + 1;
    const long long j0 = (long long)sp * CH;
    const long long j1 = j0 + CH < npos ? j0 + CH : npos;
    float qv[DPL], acc[DPL];
    const bf16* qp = q + ((size_t)t * nh + head) * hd + lane * DPL;
#pragma unroll
    for (int i = 0; i < DPL; ++i) { qv[i] = bf2f(qp[i]) * scale; acc[i] = 0.f; }
    float m = -INFINITY, l = 0.f;
    for (long long j = j0; j < j1; ++j) {
        const bf16* kp = kc + ((size_t)j * nkv + kvh) * hd + lane * DPL;
        float sdot = 0.f;
#pragma unroll
        for (int i = 0; i < DPL; ++i) sdot = fmaf(qv[i], bf2f(kp[i]), sdot);
        sdot = warp_sum(sdot);
        float mn = fmaxf(m, sdot);
        float corr = expf(m - mn);
        float p = expf(sdot - mn);
        l = l * corr + p;
        const bf16* vp = vc + ((size_t)j * nkv + kvh) * hd + lane * DPL;
#pragma unroll
        for (int i = 0; i < DPL; ++i) acc[i] = fmaf(p, bf2f(vp[i]), acc[i] * corr);
        m = mn;
    }
    float* pp = part + (((size_t)t * nh + head) * nsplit + sp) * (hd + 2);
    if (lane == 0) { pp[0] = m; pp[1] = l; }
#pragma unroll
    for (int i = 0; i < DPL; ++i) pp[2 + lane * DPL + i] = acc[i];
}

// grid (T, nh), block hd.
__global__ void attn_combine_kernel(const float* __restrict__ part, const float* __restrict__ qg, int ldqg, int nh,
                                    int hd, int nsplit, bf16* __restrict__ out) {
    const int t = blockIdx.x, head = blockIdx.y, d = threadIdx.x;
    const float* pp = part + ((size_t)t * nh + head) * nsplit * (hd + 2);
    float M = -INFINITY;
    for (int s = 0; s < nsplit; ++s) M = fmaxf(M, pp[s * (hd + 2)]);
    float L = 0.f, A = 0.f;
    for (int s = 0; s < nsplit; ++s) {
        float m = pp[s * (hd + 2)];
        if (m == -INFINITY) continue;
        float w = expf(m - M);
        L = fmaf(pp[s * (hd + 2) + 1], w, L);
        A = fmaf(pp[s * (hd + 2) + 2 + d], w, A);
    }
    float o = round_bf(A / L);
    float g = round_bf(sigmoid_f(round_bf(qg[(size_t)t * ldqg + (size_t)head * 2 * hd + hd + d])));
    out[(size_t)t * nh * hd + (size_t)head * hd + d] = f2bf(o * g);
}

MC_EXPORT int moe_core_attention(const bf16* q, const bf16* kc, const bf16* vc, const float* qg, int ldqg, int nh,
                                 int nkv, int hd, long long pos0, int T, float scale, bf16* out, cudaStream_t s) {
    if (T <= 0) return 0;
    int G = nh / nkv;
    if (G * nkv != nh || G > 32) return -1;
    if (hd != 64 && hd != 128 && hd != 256) return -2;
    const long long maxpos = pos0 + T;
    int CH = 64;
    while ((maxpos + CH - 1) / CH * (long long)T * nkv > 4096 && CH < (1 << 20)) CH *= 2;
    const int nsplit = (int)((maxpos + CH - 1) / CH);
    float* part = nullptr;
    size_t bytes = (size_t)T * nh * nsplit * (hd + 2) * sizeof(float);
    if (cudaMallocAsync((void**)&part, bytes, s) != cudaSuccess) return -3;
    dim3 grid(T, nkv, nsplit);
    switch (hd) {
        case 64: attn_kernel<2><<<grid, 32 * G, 0, s>>>(q, kc, vc, nh, nkv, pos0, scale, CH, nsplit, part); break;
        case 128: attn_kernel<4><<<grid, 32 * G, 0, s>>>(q, kc, vc, nh, nkv, pos0, scale, CH, nsplit, part); break;
        case 256: attn_kernel<8><<<grid, 32 * G, 0, s>>>(q, kc, vc, nh, nkv, pos0, scale, CH, nsplit, part); break;
    }
    attn_combine_kernel<<<dim3(T, nh), hd, 0, s>>>(part, qg, ldqg, nh, hd, nsplit, out);
    cudaFreeAsync(part, s);
    return 0;
}
