// Tiny test kernels for the CUDA-graph capture helper (moe-serve, M6).
// All exported symbols are prefixed moe_serve_.
#include <cuda_runtime.h>

__global__ void moe_serve_axpb_kernel(float* x, int n, float a, float b) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = a * x[i] + b;
}

__global__ void moe_serve_add_kernel(float* y, const float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += x[i];
}

// Reads a scalar from device memory so a captured graph can see per-step
// parameters that are written (memcpy) before each replay.
__global__ void moe_serve_scale_by_dev_kernel(float* x, int n, const float* s) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= s[0];
}

extern "C" {

// x = a*x + b
int moe_serve_axpb(float* x, int n, float a, float b, cudaStream_t s) {
    int t = 256;
    moe_serve_axpb_kernel<<<(n + t - 1) / t, t, 0, s>>>(x, n, a, b);
    return (int)cudaPeekAtLastError();
}

// y += x
int moe_serve_add(float* y, const float* x, int n, cudaStream_t s) {
    int t = 256;
    moe_serve_add_kernel<<<(n + t - 1) / t, t, 0, s>>>(y, x, n);
    return (int)cudaPeekAtLastError();
}

// x *= *s_dev
int moe_serve_scale_by_dev(float* x, int n, const float* s_dev, cudaStream_t s) {
    int t = 256;
    moe_serve_scale_by_dev_kernel<<<(n + t - 1) / t, t, 0, s>>>(x, n, s_dev);
    return (int)cudaPeekAtLastError();
}

}
