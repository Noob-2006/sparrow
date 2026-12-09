// Norms, activations, hyper-connection mixing, router top-k, PLE gating, causal conv1d.
// Rounding to bf16 at the places where the HF reference holds bf16 tensors keeps us close to it.
#include "common.cuh"
#include <cstdlib>

// ---------------------------------------------------------------- RMSNorm (Qwen4 style: x*rsqrt(ms+eps)*(1+w))
// rows of length D. Input f32 (in_f) or bf16 (in_b), row stride in elements.
// Weight index = (row % wgroups) * D + d   (grouped norm over hc streams), add_one selects (1+w) vs w.
// Outputs (any may be null): f32 and/or bf16, with their own row strides.
__global__ void rmsnorm_kernel(const float* __restrict__ in_f, const bf16* __restrict__ in_b, int in_stride, int D,
                               const bf16* __restrict__ w, int wgroups, int add_one, float eps,
                               float* __restrict__ out_f, int out_stride_f, bf16* __restrict__ out_b,
                               int out_stride_b) {
    __shared__ float sh[32];
    const int row = blockIdx.x;
    const float* xf = in_f ? in_f + (size_t)row * in_stride : nullptr;
    const bf16* xb = in_b ? in_b + (size_t)row * in_stride : nullptr;
    float ss = 0.f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = xf ? xf[d] : bf2f(xb[d]);
        ss += v * v;
    }
    ss = block_sum(ss, sh);
    const float rs = rsqrtf(ss / (float)D + eps);
    const bf16* wr = w ? w + (size_t)(row % wgroups) * D : nullptr;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = (xf ? xf[d] : bf2f(xb[d])) * rs;
        if (wr) v = v * (add_one ? (1.0f + bf2f(wr[d])) : bf2f(wr[d]));
        if (out_f) out_f[(size_t)row * out_stride_f + d] = v;
        if (out_b) out_b[(size_t)row * out_stride_b + d] = f2bf(v);
    }
}

MC_EXPORT void moe_core_rmsnorm(const float* in_f, const bf16* in_b, int in_stride, int nrows, int D, const bf16* w,
                                int wgroups, int add_one, float eps, float* out_f, int out_stride_f, bf16* out_b,
                                int out_stride_b, cudaStream_t s) {
    if (nrows <= 0) return;
    int threads = D >= 1024 ? 256 : 128;
    rmsnorm_kernel<<<nrows, threads, 0, s>>>(in_f, in_b, in_stride, D, w, wgroups < 1 ? 1 : wgroups, add_one, eps,
                                             out_f, out_stride_f, out_b, out_stride_b);
}

// Gated RMSNorm of Gated DeltaNet: out = w * norm(x) * act(z), rows of D (= head_v_dim);
// act = config.output_gate_type or hidden_act: sigmoid (Qwen4 real config) or silu.
__global__ void gated_rmsnorm_kernel(const float* __restrict__ x, const float* __restrict__ z, int D,
                                     const bf16* __restrict__ w, float eps, int act_sigmoid, bf16* __restrict__ out) {
    __shared__ float sh[32];
    const size_t base = (size_t)blockIdx.x * D;
    float ss = 0.f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = round_bf(x[base + d]);
        ss += v * v;
    }
    ss = block_sum(ss, sh);
    const float rs = rsqrtf(ss / (float)D + eps);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float n = round_bf(round_bf(x[base + d]) * rs);
        float v = round_bf(bf2f(w[d]) * n);
        float g = round_bf(z[base + d]);
        out[base + d] = f2bf(v * (act_sigmoid ? sigmoid_f(g) : silu_f(g)));
    }
}

MC_EXPORT void moe_core_gated_rmsnorm(const float* x, const float* z, int nrows, int D, const bf16* w, float eps,
                                      int act_sigmoid, bf16* out, cudaStream_t s) {
    if (nrows <= 0) return;
    gated_rmsnorm_kernel<<<nrows, 128, 0, s>>>(x, z, D, w, eps, act_sigmoid, out);
}

// ---------------------------------------------------------------- elementwise
// out_b[t*ldo + i] = silu(g[t*ldg+i]) * u[t*ldu+i]   (bf16 rounding of inputs like the bf16 reference)
__global__ void silu_mul_kernel(const float* __restrict__ g, int ldg, const float* __restrict__ u, int ldu, int n,
                                int T, bf16* __restrict__ out, int ldo) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (i >= n || t >= T) return;
    float gv = round_bf(g[(size_t)t * ldg + i]);
    float uv = round_bf(u[(size_t)t * ldu + i]);
    out[(size_t)t * ldo + i] = f2bf(round_bf(silu_f(gv)) * uv);
}

MC_EXPORT void moe_core_silu_mul(const float* g, int ldg, const float* u, int ldu, int n, int T, bf16* out, int ldo,
                                 cudaStream_t s) {
    if (T <= 0) return;
    dim3 grid(cdiv(n, 256), T);
    silu_mul_kernel<<<grid, 256, 0, s>>>(g, ldg, u, ldu, n, T, out, ldo);
}

__global__ void f32_to_bf16_kernel(const float* __restrict__ in, int ldi, int n, int T, bf16* __restrict__ out,
                                   int ldo) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (i >= n) return;
    out[(size_t)t * ldo + i] = f2bf(in[(size_t)t * ldi + i]);
}
MC_EXPORT void moe_core_f32_to_bf16(const float* in, int ldi, int n, int T, bf16* out, int ldo, cudaStream_t s) {
    if (T <= 0) return;
    dim3 grid(cdiv(n, 256), T);
    f32_to_bf16_kernel<<<grid, 256, 0, s>>>(in, ldi, n, T, out, ldo);
}

__global__ void bf16_to_f32_kernel(const bf16* __restrict__ in, int n, float* __restrict__ out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = bf2f(in[i]);
}
MC_EXPORT void moe_core_bf16_to_f32(const bf16* in, int n, float* out, cudaStream_t s) {
    if (n <= 0) return;
    bf16_to_f32_kernel<<<cdiv(n, 256), 256, 0, s>>>(in, n, out);
}

// X[t, s, h] = e[t, h] for all S streams (embedding -> hyper-connection streams)
__global__ void embed_streams_kernel(const bf16* __restrict__ e, int H, int S, int T, float* __restrict__ X) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (i >= S * H) return;
    X[(size_t)t * S * H + i] = bf2f(e[(size_t)t * H + (i % H)]);
}
MC_EXPORT void moe_core_embed_streams(const bf16* e, int H, int S, int T, float* X, cudaStream_t s) {
    if (T <= 0) return;
    dim3 grid(cdiv(S * H, 256), T);
    embed_streams_kernel<<<grid, 256, 0, s>>>(e, H, S, T, X);
}

// ---------------------------------------------------------------- hyper-connections
// d (f32 [T, R], ld) -> out bf16 [T, R] = silu(bf(d) / S)
__global__ void hc_act_kernel(const float* __restrict__ d, int ldd, int R, int S, int T, bf16* __restrict__ out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (i >= R) return;
    float v = round_bf(round_bf(d[(size_t)t * ldd + i]) / (float)S);
    out[(size_t)t * R + i] = f2bf(silu_f(v));
}
MC_EXPORT void moe_core_hc_act(const float* d, int ldd, int R, int S, int T, bf16* out, cudaStream_t s) {
    if (T <= 0) return;
    dim3 grid(cdiv(R, 256), T);
    hc_act_kernel<<<grid, 256, 0, s>>>(d, ldd, R, S, T, out);
}

// mixed[t, h] = mean_s( sigmoid(bf(u[t,s,h])) * xn[t,s,h] )  -> bf16 [T, H]
__global__ void hc_mix_kernel(const float* __restrict__ u, const bf16* __restrict__ xn, int H, int S, int T,
                              bf16* __restrict__ mixed, int ldm) {
    int h = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (h >= H) return;
    float acc = 0.f;
    for (int s = 0; s < S; ++s) {
        size_t idx = (size_t)t * S * H + (size_t)s * H + h;
        float m = round_bf(sigmoid_f(round_bf(u[idx])));
        acc += round_bf(m * bf2f(xn[idx]));
    }
    mixed[(size_t)t * ldm + h] = f2bf(acc / (float)S);
}
MC_EXPORT void moe_core_hc_mix(const float* u, const bf16* xn, int H, int S, int T, bf16* mixed, int ldm,
                               cudaStream_t s) {
    if (T <= 0) return;
    dim3 grid(cdiv(H, 256), T);
    hc_mix_kernel<<<grid, 256, 0, s>>>(u, xn, H, S, T, mixed, ldm);
}

// X[t,s,h] += y[t,h] * 2*sigmoid(bf(raw[t,s]) / S);  y given as f32 (y_f) or bf16 (y_b) with row stride ldy.
__global__ void hc_inject_kernel(float* __restrict__ X, const float* __restrict__ y_f, const bf16* __restrict__ y_b,
                                 int ldy, const float* __restrict__ raw, int ldr, int H, int S, int T) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (i >= S * H) return;
    int s = i / H, h = i % H;
    float r = round_bf(round_bf(raw[(size_t)t * ldr + s]) / (float)S);
    float inj = round_bf(2.0f * round_bf(sigmoid_f(r)));
    float y = y_f ? round_bf(y_f[(size_t)t * ldy + h]) : bf2f(y_b[(size_t)t * ldy + h]);
    X[(size_t)t * S * H + i] += round_bf(y * inj);
}
MC_EXPORT void moe_core_hc_inject(float* X, const float* y_f, const bf16* y_b, int ldy, const float* raw, int ldr,
                                  int H, int S, int T, cudaStream_t s) {
    if (T <= 0) return;
    dim3 grid(cdiv(S * H, 256), T);
    hc_inject_kernel<<<grid, 256, 0, s>>>(X, y_f, y_b, ldy, raw, ldr, H, S, T);
}

__global__ void fill_f32_kernel(float* __restrict__ p, float v, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = v;
}
MC_EXPORT void moe_core_fill_f32(float* p, float v, long long n, cudaStream_t s) {
    if (n <= 0) return;
    fill_f32_kernel<<<(unsigned)((n + 255) / 256), 256, 0, s>>>(p, v, n);
}

// X[t, s, h] += y[t, h]  (broadcast a [T, H] f32 vector onto all S streams)
__global__ void add_streams_kernel(float* __restrict__ X, const float* __restrict__ y, int H, int S) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (i >= S * H) return;
    X[(size_t)t * S * H + i] += y[(size_t)t * H + (i % H)];
}
MC_EXPORT void moe_core_add_streams(float* X, const float* y, int H, int S, int T, cudaStream_t s) {
    if (T <= 0) return;
    dim3 grid(cdiv(S * H, 256), T);
    add_streams_kernel<<<grid, 256, 0, s>>>(X, y, H, S);
}

// X[i] += a[i] + b[i]   (n elements)
__global__ void add2_kernel(float* __restrict__ X, const float* __restrict__ a, const float* __restrict__ b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) X[i] += a[i] + (b ? b[i] : 0.f);
}
MC_EXPORT void moe_core_add2(float* X, const float* a, const float* b, int n, cudaStream_t s) {
    if (n <= 0) return;
    add2_kernel<<<cdiv(n, 256), 256, 0, s>>>(X, a, b, n);
}

// MoE combine: routed[t,h] += sigmoid(bf(sg[t])) * bf(shared[t,h])
__global__ void moe_combine_kernel(float* __restrict__ routed, const float* __restrict__ shared, int ldsh,
                                   const float* __restrict__ sg, int ldsg, int H, int T) {
    int h = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (h >= H) return;
    float g = round_bf(sigmoid_f(round_bf(sg[(size_t)t * ldsg])));
    float sv = round_bf(shared[(size_t)t * ldsh + h]);
    routed[(size_t)t * H + h] += round_bf(g * sv);
}
MC_EXPORT void moe_core_moe_combine(float* routed, const float* shared, int ldsh, const float* sg, int ldsg, int H,
                                    int T, cudaStream_t s) {
    if (T <= 0) return;
    dim3 grid(cdiv(H, 256), T);
    moe_combine_kernel<<<grid, 256, 0, s>>>(routed, shared, ldsh, sg, ldsg, H, T);
}

// ---------------------------------------------------------------- router: softmax -> top-k -> renorm
// logits f32 [T, E] (ld). One block (256 threads) per token. E <= 1024.
__global__ void router_topk_kernel(const float* __restrict__ logits, int ld, int E, int K, int norm,
                                   int round_bf16, int* __restrict__ ids, float* __restrict__ wts) {
    __shared__ float p[1024];
    __shared__ float sh[32];
    __shared__ float sel_v[64];
    __shared__ int sel_i[64];
    __shared__ float red_v[32];
    __shared__ int red_i[32];
    const int t = blockIdx.x;
    const float* l = logits + (size_t)t * ld;
    float mx = -INFINITY;
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        float v = round_bf16 ? round_bf(l[e]) : l[e];
        p[e] = v;
        mx = fmaxf(mx, v);
    }
    // block max
    mx = warp_max(mx);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = mx;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = threadIdx.x < (blockDim.x >> 5) ? sh[threadIdx.x] : -INFINITY;
        v = warp_max(v);
        if (threadIdx.x == 0) sh[0] = v;
    }
    __syncthreads();
    mx = sh[0];
    __syncthreads();
    float sum = 0.f;
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        float v = expf(p[e] - mx);
        p[e] = v;
        sum += v;
    }
    sum = block_sum(sum, sh);
    for (int e = threadIdx.x; e < E; e += blockDim.x) p[e] = p[e] / sum;
    __syncthreads();
    // top-k by repeated argmax (ties -> lowest index)
    for (int k = 0; k < K; ++k) {
        float bv = -1.f;
        int bi = 0x7fffffff;
        for (int e = threadIdx.x; e < E; e += blockDim.x) {
            float v = p[e];
            if (v > bv || (v == bv && e < bi)) { bv = v; bi = e; }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if ((threadIdx.x & 31) == 0) { red_v[threadIdx.x >> 5] = bv; red_i[threadIdx.x >> 5] = bi; }
        __syncthreads();
        if (threadIdx.x == 0) {
            int nw = blockDim.x >> 5;
            float v = red_v[0];
            int ii = red_i[0];
            for (int w = 1; w < nw; ++w)
                if (red_v[w] > v || (red_v[w] == v && red_i[w] < ii)) { v = red_v[w]; ii = red_i[w]; }
            sel_v[k] = v;
            sel_i[k] = ii;
            p[ii] = -2.f;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float s = 0.f;
        for (int k = 0; k < K; ++k) s += sel_v[k];
        for (int k = 0; k < K; ++k) {
            float v = norm ? sel_v[k] / s : sel_v[k];
            if (round_bf16) v = round_bf(v);
            ids[t * K + k] = sel_i[k];
            wts[t * K + k] = v;
        }
    }
}
MC_EXPORT void moe_core_router_topk(const float* logits, int ld, int T, int E, int K, int norm, int round_bf16,
                                    int* ids, float* wts, cudaStream_t s) {
    if (T <= 0) return;
    router_topk_kernel<<<T, 256, 0, s>>>(logits, ld, E, K, norm, round_bf16, ids, wts);
}

// ---------------------------------------------------------------- PLE gating
// keyn, qn: bf16 [T, S*H] (normalized key per stream / normalized query per stream), value f32 [T, H] (ld).
// gated[t,s,h] = sigmoid(g) * value[t,h], g = signed sqrt( <keyn_s, qn_s> / sqrt(H) )
__global__ void ple_gate_kernel(const bf16* __restrict__ keyn, const bf16* __restrict__ qn,
                                const float* __restrict__ value, int ldv, int H, int S, float* __restrict__ gated) {
    __shared__ float sh[32];
    const int t = blockIdx.y, s = blockIdx.x;
    const size_t base = (size_t)t * S * H + (size_t)s * H;
    float acc = 0.f;
    for (int h = threadIdx.x; h < H; h += blockDim.x) acc += round_bf(bf2f(keyn[base + h]) * bf2f(qn[base + h]));
    acc = block_sum(acc, sh);
    float g = round_bf(round_bf(acc) / sqrtf((float)H));
    float sg = (g > 0.f) ? 1.f : ((g < 0.f) ? -1.f : 0.f);
    g = round_bf(sqrtf(fmaxf(fabsf(g), 1e-6f))) * sg;
    float sig = round_bf(sigmoid_f(g));
    for (int h = threadIdx.x; h < H; h += blockDim.x)
        gated[base + h] = round_bf(sig * round_bf(value[(size_t)t * ldv + h]));
}
MC_EXPORT void moe_core_ple_gate(const bf16* keyn, const bf16* qn, const float* value, int ldv, int H, int S, int T,
                                 float* gated, cudaStream_t s) {
    if (T <= 0) return;
    dim3 grid(S, T);
    ple_gate_kernel<<<grid, 256, 0, s>>>(keyn, qn, value, ldv, H, S, gated);
}

// ---------------------------------------------------------------- causal depthwise conv1d with state ring
// x f32 [T, C] (row stride ldx), w bf16 [C, K], dilation dil, state length SL = (K-1)*dil.
// state ring: ring slots, slot for "sequence length p" at state + (p % ring) * SL * C, layout [SL][C], oldest first.
// Reads the state of length L (zeros if zero_init), writes states for lengths L+T-keep+1 .. L+T.
// out f32 [T, C] = act( sum_k w[c,k] * xe(t - (K-1-k)*dil) )   with xe = [state, x]
#define CONV_MAX_SL 16
__device__ __forceinline__ void conv1d_body(const float* __restrict__ x, int ldx, int T, int C, const bf16* __restrict__ w, int K,
                              int dil, float* __restrict__ state, int ring, long long L, int keep, int zero_init,
                              float* __restrict__ out, int ldo, int act_silu, int round_in) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int SL = (K - 1) * dil;
    float st[CONV_MAX_SL];
    const float* sin_ = state + (size_t)(L % ring) * SL * C;
    for (int j = 0; j < SL; ++j) st[j] = zero_init ? 0.f : sin_[(size_t)j * C + c];
    float wk[8];
    for (int k = 0; k < K; ++k) wk[k] = bf2f(w[(size_t)c * K + k]);
    for (int t = 0; t < T; ++t) {
        float acc = 0.f;
        for (int k = 0; k < K; ++k) {
            int idx = t - (K - 1 - k) * dil;
            float v;
            if (idx >= 0) {
                v = x[(size_t)idx * ldx + c];
                if (round_in) v = round_bf(v);
            } else {
                v = st[SL + idx];
            }
            acc = fmaf(wk[k], v, acc);
        }
        if (round_in) acc = round_bf(acc);
        if (act_silu) acc = silu_f(acc);
        if (round_in) acc = round_bf(acc);
        out[(size_t)t * ldo + c] = acc;
    }
    int t0 = T - keep;
    if (t0 < 0) t0 = 0;
    for (int t = t0; t < T; ++t) {
        long long p = L + t + 1;
        float* so = state + (size_t)(p % ring) * SL * C;
        for (int j = 0; j < SL; ++j) {
            int idx = t - SL + 1 + j;
            float v;
            if (idx >= 0) {
                v = x[(size_t)idx * ldx + c];
                if (round_in) v = round_bf(v);
            } else {
                v = st[SL + idx];
            }
            so[(size_t)j * C + c] = v;
        }
    }
}
__global__ void conv1d_kernel(const float* __restrict__ x, int ldx, int T, int C, const bf16* __restrict__ w, int K,
                              int dil, float* __restrict__ state, int ring, long long L, int keep, int zero_init,
                              float* __restrict__ out, int ldo, int act_silu, int round_in,
                              const long long* __restrict__ dL) {
    if (dL) L = *dL;
    conv1d_body(x, ldx, T, C, w, K, dil, state, ring, L, keep, zero_init, out, ldo, act_silu, round_in);
}
// Multi-sequence variant (round 3): blockIdx.y = sequence (BatchSeq: rows, position, conv_state + layer_off).
__global__ void conv1d_batch_kernel(const float* __restrict__ x, int ldx, int C, const bf16* __restrict__ w, int K,
                                    int dil, const BatchSeq* __restrict__ bd, long long layer_off, int ring,
                                    float* __restrict__ out, int ldo, int act_silu, int round_in) {
    const BatchSeq d = bd[blockIdx.y];
    if (d.t <= 0) return;
    conv1d_body(x + (size_t)d.row0 * ldx, ldx, d.t, C, w, K, dil, d.conv_state + layer_off, ring, d.L,
                d.keep < 1 ? 1 : d.keep, d.zero, out + (size_t)d.row0 * ldo, ldo, act_silu, round_in);
}
MC_EXPORT void moe_core_conv1d_batch(const float* x, int ldx, int C, const bf16* w, int K, int dil, const void* bd,
                                     int nseq, long long layer_off, int ring, float* out, int ldo, int act_silu,
                                     int round_in, cudaStream_t s) {
    if (nseq <= 0) return;
    dim3 g(cdiv(C, 128), nseq);
    conv1d_batch_kernel<<<g, 128, 0, s>>>(x, ldx, C, w, K, dil, (const BatchSeq*)bd, layer_off, ring, out, ldo,
                                          act_silu, round_in);
}
MC_EXPORT void moe_core_conv1d(const float* x, int ldx, int T, int C, const bf16* w, int K, int dil, float* state,
                               int ring, long long L, int keep, int zero_init, float* out, int ldo, int act_silu,
                               int round_in, const long long* dL, cudaStream_t s) {
    if (T <= 0) return;
    conv1d_kernel<<<cdiv(C, 128), 128, 0, s>>>(x, ldx, T, C, w, K, dil, state, ring, L, keep, zero_init, out, ldo,
                                               act_silu, round_in, dL);
}

// ---------------------------------------------------------------- zero-copy transfers
// Plain copy kernel; either side may be pinned host memory (UVA: host pointer == device pointer).
// On WDDM a kernel <-> memcpy switch on a stream costs ~20 us, so small decode transfers go through kernels.
__global__ void copy_kernel(uint4* __restrict__ dst, const uint4* __restrict__ src, size_t n16,
                            unsigned char* __restrict__ dtail, const unsigned char* __restrict__ stail, int ntail) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    for (; i < n16; i += (size_t)gridDim.x * blockDim.x) dst[i] = src[i];
    if (blockIdx.x == 0 && (int)threadIdx.x < ntail) dtail[threadIdx.x] = stail[threadIdx.x];
}
MC_EXPORT int moe_core_copy(void* dst, const void* src, size_t bytes, cudaStream_t s) {
    if (bytes == 0) return 0;
    if (((size_t)dst | (size_t)src) & 15) return -1;
    size_t n16 = bytes / 16;
    int ntail = (int)(bytes - n16 * 16);
    int blocks = (int)((n16 + 255) / 256);
    if (blocks < 1) blocks = 1;
    if (blocks > 64) blocks = 64;
    copy_kernel<<<blocks, 256, 0, s>>>((uint4*)dst, (const uint4*)src, n16, (unsigned char*)dst + n16 * 16,
                                       (const unsigned char*)src + n16 * 16, ntail);
    return 0;
}

// ---------------------------------------------------------------- device argmax (greedy decoding / MTP drafts)
// One block per row; first index of the maximum (same tie rule as a host scan `if x > best`). The result may be
// written straight into pinned host memory (UVA), so greedy steps copy 4 bytes per row instead of the logits.
__global__ void argmax_rows_kernel(const float* __restrict__ x, int n, int ld, int* __restrict__ out) {
    const float* r = x + (size_t)blockIdx.x * ld;
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = r[i];
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }
    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, bv, o);
        int oi = __shfl_down_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float sv[32];
    __shared__ int si[32];
    int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    if (l == 0) { sv[w] = bv; si[w] = bi; }
    __syncthreads();
    if (w == 0) {
        int nw = blockDim.x >> 5;
        bv = l < nw ? sv[l] : -INFINITY;
        bi = l < nw ? si[l] : 0x7fffffff;
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, bv, o);
            int oi = __shfl_down_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (l == 0) out[blockIdx.x] = bi == 0x7fffffff ? 0 : bi;
    }
}
// Split variant: grid (parts, rows). Each block reduces its slice to a packed key (order-preserving float bits,
// then ~index so equal values prefer the smaller index = the same winner as the one-block scan for finite x), merged
// with a 64-bit atomicMax; the last block of a row writes the index and resets the row's key / counter.
#define AMAX_ROWS 64
__device__ unsigned long long g_amax_key[AMAX_ROWS];
__device__ unsigned int g_amax_cnt[AMAX_ROWS];
__device__ __forceinline__ unsigned long long amax_pack(float v, int i) {
    unsigned int b = __float_as_uint(v);
    b = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
    return ((unsigned long long)b << 32) | (unsigned long long)(0xffffffffu - (unsigned int)i);
}
__global__ void __launch_bounds__(512) argmax_split_kernel(const float* __restrict__ x, int n, int ld, int chunk,
                                                           int* __restrict__ out) {
    const int row = blockIdx.y;
    const float* r = x + (size_t)row * ld;
    const int lo = blockIdx.x * chunk, hi = min(n, lo + chunk);
    unsigned long long best = 0ull;
    for (int i = lo + threadIdx.x; i < hi; i += blockDim.x) {
        unsigned long long k = amax_pack(r[i], i);
        best = k > best ? k : best;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        unsigned long long y = __shfl_xor_sync(0xffffffffu, best, o);
        best = y > best ? y : best;
    }
    __shared__ unsigned long long sb[16];
    __shared__ bool last;
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    if (l == 0) sb[w] = best;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int i = 1; i < (int)(blockDim.x >> 5); ++i) best = sb[i] > best ? sb[i] : best;
        atomicMax(&g_amax_key[row], best);
        __threadfence();
        last = atomicAdd(&g_amax_cnt[row], 1u) == gridDim.x - 1;
        if (last) {
            __threadfence();
            unsigned long long k = atomicExch(&g_amax_key[row], 0ull);
            g_amax_cnt[row] = 0u;
            out[row] = k == 0ull ? 0 : (int)(0xffffffffu - (unsigned int)(k & 0xffffffffull));
        }
    }
}
MC_EXPORT void moe_core_argmax_rows(const float* x, int n, int ld, int rows, int* out, cudaStream_t s) {
    if (rows <= 0) return;
    static int mode = -1;
    if (mode < 0) { const char* e = getenv("MOE_ARGMAX_OLD"); mode = (e && e[0] == '1') ? 0 : 1; }
    if (mode == 1 && rows <= AMAX_ROWS && n >= 8192) {
        const int chunk = 4096;
        argmax_split_kernel<<<dim3(cdiv(n, chunk), rows), 512, 0, s>>>(x, n, ld, chunk, out);
        return;
    }
    argmax_rows_kernel<<<rows, 1024, 0, s>>>(x, n, ld, out);
}

// Top-1 softmax probability of one row (draft confidence): out = 1 / sum_i exp(x_i - max). One block.
__global__ void __launch_bounds__(1024) maxprob_kernel(const float* __restrict__ x, int n, float* __restrict__ out) {
    __shared__ float sh[32];
    float m = -INFINITY;
    for (int i = threadIdx.x; i < n; i += blockDim.x) m = fmaxf(m, x[i]);
    m = warp_max(m);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    if (l == 0) sh[w] = m;
    __syncthreads();
    if (w == 0) {
        float v = l < (int)(blockDim.x >> 5) ? sh[l] : -INFINITY;
        v = warp_max(v);
        if (l == 0) sh[0] = v;
    }
    __syncthreads();
    m = sh[0];
    __syncthreads();
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += __expf(x[i] - m);
    s = warp_sum(s);
    if (l == 0) sh[w] = s;
    __syncthreads();
    if (w == 0) {
        float v = l < (int)(blockDim.x >> 5) ? sh[l] : 0.f;
        v = warp_sum(v);
        if (l == 0) *out = 1.f / v;
    }
}
MC_EXPORT void moe_core_maxprob(const float* x, int n, float* out, cudaStream_t s) {
    maxprob_kernel<<<1, 1024, 0, s>>>(x, n, out);
}
