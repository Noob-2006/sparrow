// Microbenchmark: routed-expert kernels (gate_up + deterministic down) at decode shape.
// Build: nvcc -O3 -arch=sm_89 -std=c++17 -I ../../crates/moe-core/cuda exp_bench.cu -o exp_bench.exe
#include "../../crates/moe-core/cuda/moe.cu"
#include <cstdio>
#include <vector>
#include <cstring>
#include <random>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("CUDA %s at %d\n", cudaGetErrorString(e), __LINE__); exit(1);} } while (0)

#ifndef VARIANT_INC
#define VARIANT_INC "exp_new.cuh"
#endif
#include VARIANT_INC

int main(int argc, char** argv) {
    const int H = 2048, I = 512, T = argc > 1 ? atoi(argv[1]) : 2;
    const int NTASK = argc > 2 ? atoi(argv[2]) : 12;
    const int NSET = 4;  // rotate weight sets (> L2)
    const int NMAX = 17;
    size_t gsz = (size_t)I * H, dsz = (size_t)H * I;
    size_t gss = (size_t)(I / 128) * (H / 128), dss = (size_t)(H / 128) * (I / 128);
    std::mt19937 rng(1);
    std::vector<uint8_t> hw((gsz * 2 + dsz) * NTASK * NSET);
    for (auto& b : hw) { uint8_t v = rng() & 0xff; if ((v & 0x7f) == 0x7f) v ^= 1; b = v & 0xBF; }  // finite, moderate
    std::vector<float> hs((gss * 2 + dss) * NTASK * NSET);
    for (auto& f : hs) f = 0.001f * (1 + (rng() % 1000) / 1000.f);
    uint8_t* dw; float* ds;
    CK(cudaMalloc(&dw, hw.size())); CK(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&ds, hs.size() * 4)); CK(cudaMemcpy(ds, hs.data(), hs.size() * 4, cudaMemcpyHostToDevice));
    std::vector<bf16> hx(8 * H);
    for (auto& v : hx) v = __float2bfloat16(((int)(rng() % 2001) - 1000) / 500.f);
    bf16* dx; CK(cudaMalloc(&dx, hx.size() * 2)); CK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    // tasks per set
    std::vector<ExpTask> ht(NMAX * NSET);
    for (int s = 0; s < NSET; ++s)
        for (int i = 0; i < NTASK; ++i) {
            ExpTask& t = ht[s * NMAX + i];
            size_t e = (size_t)s * NTASK + i;
            uint8_t* base = dw + e * (gsz * 2 + dsz);
            float* sb = ds + e * (gss * 2 + dss);
            t.gate = base; t.up = base + gsz; t.down = base + 2 * gsz;
            t.gate_s = sb; t.up_s = sb + gss; t.down_s = sb + 2 * gss;
            int nt = (i % 3 == 0 && T > 1) ? T : 1;
            t.ntok = nt;
            for (int j = 0; j < EXP_MAXTOK; ++j) { t.tok[j] = j < nt ? (nt == T ? j : (i % T)) : 0; t.wt[j] = 0.1f + 0.01f * (i + j); }
        }
    ExpTask* dt; CK(cudaMalloc(&dt, ht.size() * sizeof(ExpTask)));
    CK(cudaMemcpy(dt, ht.data(), ht.size() * sizeof(ExpTask), cudaMemcpyHostToDevice));
    int* dn; CK(cudaMalloc(&dn, 4)); CK(cudaMemcpy(dn, &NTASK, 4, cudaMemcpyHostToDevice));
    bf16 *h0, *h1; float *o0, *o1;
    CK(cudaMalloc(&h0, (size_t)NMAX * 8 * I * 2)); CK(cudaMalloc(&h1, (size_t)NMAX * 8 * I * 2));
    CK(cudaMalloc(&o0, (size_t)8 * H * 4)); CK(cudaMalloc(&o1, (size_t)8 * H * 4));
    CK(cudaMemset(h0, 0, (size_t)NMAX * 8 * I * 2)); CK(cudaMemset(h1, 0, (size_t)NMAX * 8 * I * 2));
    const int warps = 8;
    dim3 ga(NMAX, cdiv(I, warps));
    int gd = cdiv(H, warps);
    // correctness
    expert_gate_up_kernel<4><<<ga, 256>>>(dt, dx, H, H, I, h0, dn);
    expert_down_det_kernel<4><<<gd, 256>>>(dt, h0, H, I, T, o0, H, dn);
    new_gate_up(dt, dx, H, I, h1, dn, NMAX);
    new_down(dt, h1, H, I, T, o1, dn);
    CK(cudaDeviceSynchronize());
    std::vector<uint16_t> a((size_t)NMAX * 8 * I), b(a.size());
    CK(cudaMemcpy(a.data(), h0, a.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(b.data(), h1, b.size() * 2, cudaMemcpyDeviceToHost));
    int bad = 0;
    for (int i = 0; i < NTASK; ++i) for (int j = 0; j < ht[i].ntok; ++j)
        if (memcmp(&a[((size_t)i * 8 + j) * I], &b[((size_t)i * 8 + j) * I], I * 2)) ++bad;
    std::vector<float> oa((size_t)T * H), ob(oa.size());
    CK(cudaMemcpy(oa.data(), o0, oa.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ob.data(), o1, ob.size() * 4, cudaMemcpyDeviceToHost));
    int bado = memcmp(oa.data(), ob.data(), oa.size() * 4) != 0;
    printf("T=%d ntask=%d  gate_up rows mismatch %d  down mismatch %d  (o[0]=%g)\n", T, NTASK, bad, bado, oa[0]);
    // timing
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    const int IT = 400;
    float ms;
    auto timeit = [&](auto fn) {
        for (int i = 0; i < 20; ++i) fn(i);
        cudaEventRecord(e0);
        for (int i = 0; i < IT; ++i) fn(i);
        cudaEventRecord(e1); cudaEventSynchronize(e1);
        cudaEventElapsedTime(&ms, e0, e1);
        return ms * 1000 / IT;
    };
    double gbytes = (double)NTASK * gsz * 2, dbytes = (double)NTASK * dsz;
    float t;
    t = timeit([&](int i) { expert_gate_up_kernel<4><<<ga, 256>>>(dt + (i % NSET) * NMAX, dx, H, H, I, h0, dn); });
    printf("old gate_up %7.1f us  %6.1f GB/s\n", t, gbytes / t / 1e3);
    t = timeit([&](int i) { new_gate_up(dt + (i % NSET) * NMAX, dx, H, I, h1, dn, NMAX); });
    printf("new gate_up %7.1f us  %6.1f GB/s\n", t, gbytes / t / 1e3);
    t = timeit([&](int i) { expert_down_det_kernel<4><<<gd, 256>>>(dt + (i % NSET) * NMAX, h0, H, I, T, o0, H, dn); });
    printf("old down    %7.1f us  %6.1f GB/s\n", t, dbytes / t / 1e3);
    t = timeit([&](int i) { new_down(dt + (i % NSET) * NMAX, h1, H, I, T, o1, dn); });
    printf("new down    %7.1f us  %6.1f GB/s\n", t, dbytes / t / 1e3);
    // pure streaming reference: read all bytes of a set with a trivial kernel
    CK(cudaGetLastError());
    return 0;
}
