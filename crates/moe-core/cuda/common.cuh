// moe-core shared CUDA helpers.
#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

typedef __nv_bfloat16 bf16;

#define MC_EXPORT extern "C"

// Weight formats of a linear layer.
enum { FMT_BF16 = 0, FMT_FP8 = 1 };

// y = W x with W[rows, cols] row-major.
// FMT_FP8: w[r][c] = fp8(data[r*cols+c]) * scale_inv[(r/128)*ceil(cols/128) + c/128]
struct LinW {
    const void* w;
    const float* s;
    int rows;
    int cols;
    int fmt;
};

__device__ __forceinline__ float bf2f(bf16 v) { return __bfloat162float(v); }
__device__ __forceinline__ bf16 f2bf(float v) { return __float2bfloat16(v); }
__device__ __forceinline__ float round_bf(float v) { return __bfloat162float(__float2bfloat16(v)); }

__device__ __forceinline__ float fp8_to_f32(uint8_t b) {
    __half_raw h = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)b, __NV_E4M3);
    return __half2float(*reinterpret_cast<__half*>(&h));
}

// 2 fp8 (packed in low 16 bits) -> float2
__device__ __forceinline__ float2 fp8x2_to_f2(uint16_t v) {
    __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)v, __NV_E4M3);
    return __half22float2(*reinterpret_cast<__half2*>(&h));
}

__device__ __forceinline__ float silu_f(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float sigmoid_f(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float softplus_f(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// Block-wide sum; `sh` must hold >= 32 floats. All threads get the result.
__device__ __forceinline__ float block_sum(float v, float* sh) {
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    int nw = (blockDim.x + 31) >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) sh[wid] = v;
    __syncthreads();
    float r = (threadIdx.x < nw) ? sh[threadIdx.x] : 0.0f;
    if (wid == 0) {
        r = warp_sum(r);
        if (lane == 0) sh[0] = r;
    }
    __syncthreads();
    r = sh[0];
    return r;
}

static inline int cdiv(int a, int b) { return (a + b - 1) / b; }

// Round 3 (multi-sequence decode): one entry per sequence of a batched step (device array, written once per
// step, so CUDA graphs over a layer replay for any set of sequences with the same row layout).
struct BatchSeq {
    long long L;       // sequence length before this step = position of the sequence's first row
    float* dn_state;   // DeltaNet state rings of the sequence (all linear layers)
    float* conv_state; // conv state rings of the sequence (all linear layers)
    int row0;          // first row of the sequence in the step's [T, ...] activations
    int t;             // rows of the sequence
    int keep;          // state snapshots to keep (rollback depth)
    int zero;          // zero initial state (empty sequence)
};
