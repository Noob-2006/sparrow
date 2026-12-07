// moe-cache (M3) CUDA kernels: the small math needed by the cross-layer expert predictor.
//
// Model math (HF transformers qwen4_moe, Qwen4MoeTextGatedResidual + Qwen4MoeTextTopKRouter):
//   hn   = RMSNorm_grouped(H; group 2048) * (1 + hc_norm.w)          H: [T, hc*2048]
//   a    = silu(input_mix_weight_down(hn) / hc)                       [T, hc_lowrank]
//   g    = sigmoid(input_mix_weight_up(a))                            [T, hc*2048]
//   x    = mean_s(g[s] * hn[s])                                       [T, 2048]   (= MoE input)
//   p    = softmax(gate.weight @ x)                                   [T, 256]
// All weights are BF16 row-major [out, in] (nn.Linear layout). Math in fp32.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// out[t, g*D + j] = x * rsqrt(mean(x^2 over group) + eps) * (1 + w[g*D + j]); one block per (group, token).
__global__ void k_hc_norm(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                          float* __restrict__ out, int G, int D, float eps) {
    const int g = blockIdx.x, t = blockIdx.y;
    const size_t base = (size_t)t * G * D + (size_t)g * D;
    __shared__ float red[32];
    float ss = 0.f;
    for (int j = threadIdx.x; j < D; j += blockDim.x) {
        float v = __bfloat162float(x[base + j]);
        ss += v * v;
    }
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f;
        v = warp_sum(v);
        if (threadIdx.x == 0) red[0] = v;
    }
    __syncthreads();
    const float r = rsqrtf(red[0] / (float)D + eps);
    for (int j = threadIdx.x; j < D; j += blockDim.x) {
        float v = __bfloat162float(x[base + j]) * r;
        out[base + j] = v * (1.f + __bfloat162float(w[(size_t)g * D + j]));
    }
}

// y[t, r] = act(in_scale * sum_c W[r, c] * x[t, c]); W bf16 [R, C] row-major, x f32 [T, C].
// One warp per output row; C must be a multiple of 8. act: 0 none, 1 silu, 2 sigmoid.
__global__ void k_gemv_bf16(const __nv_bfloat16* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
                            int R, int C, float in_scale, int act) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * (blockDim.x >> 5) + warp;
    const int t = blockIdx.y;
    if (r >= R) return;
    const uint4* wrow = reinterpret_cast<const uint4*>(W + (size_t)r * C);
    const float* xr = x + (size_t)t * C;
    float acc = 0.f;
    const int n8 = C >> 3;
    for (int i = lane; i < n8; i += 32) {
        uint4 pk = wrow[i];
        const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&pk);
        const float4 xa = *reinterpret_cast<const float4*>(xr + i * 8);
        const float4 xb = *reinterpret_cast<const float4*>(xr + i * 8 + 4);
        float2 w0 = __bfloat1622float2(h2[0]);
        float2 w1 = __bfloat1622float2(h2[1]);
        float2 w2 = __bfloat1622float2(h2[2]);
        float2 w3 = __bfloat1622float2(h2[3]);
        acc += w0.x * xa.x + w0.y * xa.y + w1.x * xa.z + w1.y * xa.w + w2.x * xb.x + w2.y * xb.y + w3.x * xb.z + w3.y * xb.w;
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        float v = acc * in_scale;
        if (act == 1) v = v / (1.f + __expf(-v));
        else if (act == 2) v = 1.f / (1.f + __expf(-v));
        y[(size_t)t * R + r] = v;
    }
}

// out[t, j] = (1/G) * sum_g gate[t, g*D+j] * hn[t, g*D+j]
__global__ void k_hc_mix(const float* __restrict__ gate, const float* __restrict__ hn, float* __restrict__ out, int G, int D) {
    const int t = blockIdx.y;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= D) return;
    const size_t base = (size_t)t * G * D;
    float s = 0.f;
    for (int g = 0; g < G; ++g) s += gate[base + (size_t)g * D + j] * hn[base + (size_t)g * D + j];
    out[(size_t)t * D + j] = s / (float)G;
}

// In-place row softmax over N (<= 1024*k) columns, one block per row.
__global__ void k_softmax(float* __restrict__ x, int N) {
    float* row = x + (size_t)blockIdx.x * N;
    __shared__ float red[32];
    __shared__ float bc;
    float m = -INFINITY;
    for (int j = threadIdx.x; j < N; j += blockDim.x) m = fmaxf(m, row[j]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = m;
    __syncthreads();
    if (threadIdx.x == 0) {
        float v = -INFINITY;
        for (int i = 0; i < (int)(blockDim.x >> 5); ++i) v = fmaxf(v, red[i]);
        bc = v;
    }
    __syncthreads();
    m = bc;
    float s = 0.f;
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        float e = __expf(row[j] - m);
        row[j] = e;
        s += e;
    }
    s = warp_sum(s);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        float v = 0.f;
        for (int i = 0; i < (int)(blockDim.x >> 5); ++i) v += red[i];
        bc = v;
    }
    __syncthreads();
    const float inv = 1.f / bc;
    for (int j = threadIdx.x; j < N; j += blockDim.x) row[j] *= inv;
}

__global__ void k_bf16_to_f32(const __nv_bfloat16* __restrict__ x, float* __restrict__ y, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __bfloat162float(x[i]);
}

// Busy-wait kernel used by tests to keep an in-use fence pending for a while.
__global__ void k_spin(long long cycles) {
    long long start = clock64();
    while (clock64() - start < cycles) {
    }
}

extern "C" {

int moe_cache_hc_norm(const void* x, const void* w, float* out, int T, int G, int D, float eps, cudaStream_t s) {
    k_hc_norm<<<dim3(G, T), 256, 0, s>>>((const __nv_bfloat16*)x, (const __nv_bfloat16*)w, out, G, D, eps);
    return (int)cudaGetLastError();
}

int moe_cache_gemv_bf16(const void* W, const float* x, float* y, int R, int C, int T, float in_scale, int act,
                        cudaStream_t s) {
    if (C % 8 != 0) return 1;  // cudaErrorInvalidValue
    const int warps = 8;
    k_gemv_bf16<<<dim3((R + warps - 1) / warps, T), warps * 32, 0, s>>>((const __nv_bfloat16*)W, x, y, R, C, in_scale, act);
    return (int)cudaGetLastError();
}

int moe_cache_hc_mix(const float* gate, const float* hn, float* out, int T, int G, int D, cudaStream_t s) {
    k_hc_mix<<<dim3((D + 255) / 256, T), 256, 0, s>>>(gate, hn, out, G, D);
    return (int)cudaGetLastError();
}

int moe_cache_softmax(float* x, int T, int N, cudaStream_t s) {
    k_softmax<<<T, 256, 0, s>>>(x, N);
    return (int)cudaGetLastError();
}

int moe_cache_bf16_to_f32(const void* x, float* y, size_t n, cudaStream_t s) {
    k_bf16_to_f32<<<(unsigned)((n + 255) / 256), 256, 0, s>>>((const __nv_bfloat16*)x, y, n);
    return (int)cudaGetLastError();
}

int moe_cache_test_spin(long long cycles, cudaStream_t s) {
    k_spin<<<1, 1, 0, s>>>(cycles);
    return (int)cudaGetLastError();
}

}  // extern "C"
