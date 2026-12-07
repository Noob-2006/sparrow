// moe-cpu CUDA kernels: accumulate CPU expert results into out_f32, zero, and a simple REFERENCE
// FP8 routed-expert implementation used by the mock GpuExpertKernels (correctness, not speed).
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>

__global__ void k_add_f32(float* __restrict__ out, const float* __restrict__ src, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; i < n; i += stride) out[i] += src[i];
}

__global__ void k_zero_f32(float* __restrict__ out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; i < n; i += stride) out[i] = 0.f;
}

extern "C" int moe_cpu_cuda_add_f32(float* out, const float* src, size_t n, cudaStream_t s) {
    if (n == 0) return 0;
    int blocks = (int)((n + 255) / 256);
    if (blocks > 1024) blocks = 1024;
    k_add_f32<<<blocks, 256, 0, s>>>(out, src, n);
    return (int)cudaGetLastError();
}

extern "C" int moe_cpu_cuda_zero_f32(float* out, size_t n, cudaStream_t s) {
    if (n == 0) return 0;
    int blocks = (int)((n + 255) / 256);
    if (blocks > 1024) blocks = 1024;
    k_zero_f32<<<blocks, 256, 0, s>>>(out, n);
    return (int)cudaGetLastError();
}

// ---------------- reference expert kernels ----------------
struct RefItem {
    const uint8_t* gate; const float* gate_s;
    const uint8_t* up;   const float* up_s;
    const uint8_t* down; const float* down_s;
    int token;
    float weight;
};

__device__ __forceinline__ float fp8e4m3_to_f32(uint8_t b) {
    unsigned short h = (unsigned short)(((b & 0x80u) << 8) | ((b & 0x7Fu) << 7));
    return __half2float(__ushort_as_half(h)) * 256.f;
}

// One warp per (item, row of inter). h[item][i] = silu(gate_i . x) * (up_i . x)
__global__ void k_ref_gateup(const RefItem* __restrict__ items, const __nv_bfloat16* __restrict__ x, int hidden,
                             int inter, float* __restrict__ hbuf) {
    int item = blockIdx.y;
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int i = blockIdx.x * (blockDim.x / 32) + warp;
    if (i >= inter) return;
    RefItem it = items[item];
    const __nv_bfloat16* xr = x + (size_t)it.token * hidden;
    int nbh = (hidden + 127) / 128;
    float g = 0.f, u = 0.f;
    for (int c = lane; c < hidden; c += 32) {
        float xv = __bfloat162float(xr[c]);
        int s = (i / 128) * nbh + c / 128;
        g += fp8e4m3_to_f32(it.gate[(size_t)i * hidden + c]) * it.gate_s[s] * xv;
        u += fp8e4m3_to_f32(it.up[(size_t)i * hidden + c]) * it.up_s[s] * xv;
    }
    for (int o = 16; o > 0; o >>= 1) {
        g += __shfl_xor_sync(0xffffffffu, g, o);
        u += __shfl_xor_sync(0xffffffffu, u, o);
    }
    if (lane == 0) hbuf[(size_t)item * inter + i] = g / (1.f + __expf(-g)) * u;
}

// One warp per (item, output row). out[token][r] += w * down_r . h[item]
__global__ void k_ref_down(const RefItem* __restrict__ items, const float* __restrict__ hbuf, int hidden, int inter,
                           float* __restrict__ out) {
    int item = blockIdx.y;
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int r = blockIdx.x * (blockDim.x / 32) + warp;
    if (r >= hidden) return;
    RefItem it = items[item];
    const float* h = hbuf + (size_t)item * inter;
    int nbi = (inter + 127) / 128;
    float acc = 0.f;
    for (int c = lane; c < inter; c += 32)
        acc += fp8e4m3_to_f32(it.down[(size_t)r * inter + c]) * it.down_s[(r / 128) * nbi + c / 128] * h[c];
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) atomicAdd(out + (size_t)it.token * hidden + r, it.weight * acc);
}

// items: device array of RefItem; hbuf: device f32 [n_items, inter]
extern "C" int moe_cpu_cuda_ref_experts(const void* items, int n_items, const void* x_bf16, int hidden, int inter,
                                        float* hbuf, float* out, cudaStream_t s) {
    if (n_items == 0) return 0;
    const int warps = 8;
    dim3 g1((inter + warps - 1) / warps, n_items);
    k_ref_gateup<<<g1, warps * 32, 0, s>>>((const RefItem*)items, (const __nv_bfloat16*)x_bf16, hidden, inter, hbuf);
    dim3 g2((hidden + warps - 1) / warps, n_items);
    k_ref_down<<<g2, warps * 32, 0, s>>>((const RefItem*)items, hbuf, hidden, inter, out);
    return (int)cudaGetLastError();
}

extern "C" size_t moe_cpu_cuda_ref_item_size() { return sizeof(RefItem); }
