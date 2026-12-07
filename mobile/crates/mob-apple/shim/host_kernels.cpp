// Compiles the MSL kernel sources as host C++ (through msl_shim.hpp) and exposes one C entry point that launches a
// kernel by name with Metal-identical binding: buffer index n == [[buffer(n)]], threadgroup memory == [[threadgroup(0)]].
#include "../msl/mob_common.h"
#include "../msl/linear.metal"
#include "../msl/misc.metal"
#include "../msl/deltanet.metal"
#include "../msl/attention.metal"
#include "shim_runtime.hpp"

#include <cstring>

namespace {
struct Ctx {
    void** b;
};
#define B(i, T) ((T)(c->b[i]))
#define TH th.tgpig, th.tpitg, th.ntg, th.tiisg, th.sgitg
#define LAUNCHER(NAME, CALL)                                                       \
    static void body_##NAME(const mobshim::Thread& th, void* shm, void* user) {    \
        Ctx* c = (Ctx*)user;                                                       \
        (void)shm;                                                                 \
        CALL;                                                                      \
    }

// matvec / gemm
#define MV_L(N) LAUNCHER(N, N(B(0, const uchar*), B(1, const float*), B(2, float*), *B(3, const MvArgs*), TH))
#define MM_L(N) LAUNCHER(N, N(B(0, const uchar*), B(1, const float*), B(2, float*), *B(3, const MvArgs*), (uchar*)shm, TH))
MV_L(mv_q6k) MV_L(mv_q5k) MV_L(mv_q8_0) MV_L(mv_f16) MV_L(mv_bf16) MV_L(mv_f32)
MM_L(mm_q6k) MM_L(mm_q5k) MM_L(mm_q8_0) MM_L(mm_f16) MM_L(mm_bf16) MM_L(mm_f32)
LAUNCHER(moe_gate_up, moe_gate_up(B(0, const uchar*), B(1, const uchar*), B(2, const float*), B(3, float*),
                                  B(4, const MoeJobDesc*), *B(5, const MoeArgs*), TH))
LAUNCHER(moe_down, moe_down(B(0, const uchar*), B(1, const float*), B(2, float*), B(3, const MoeJobDesc*),
                            *B(4, const MoeArgs*), TH))
LAUNCHER(moe_gate_up_b, moe_gate_up_b(B(0, const float*), B(1, float*), B(2, const MoeBJob*), *B(3, const MoeArgs*), TH))
LAUNCHER(moe_down_b, moe_down_b(B(0, const float*), B(1, float*), B(2, const MoeBJob*), *B(3, const MoeArgs*), TH))
// misc
LAUNCHER(rmsnorm, rmsnorm(B(0, const float*), B(1, const float*), B(2, float*), *B(3, const NormArgs*), (float*)shm, TH))
LAUNCHER(rmsnorm_gated, rmsnorm_gated(B(0, const float*), B(1, const float*), B(2, const float*), B(3, float*),
                                      *B(4, const NormArgs*), (float*)shm, TH))
LAUNCHER(l2norm, l2norm(B(0, float*), *B(1, const NormArgs*), (float*)shm, TH))
LAUNCHER(rope, rope(B(0, float*), B(1, const int*), *B(2, const RopeArgs*), B(3, const float*), TH))
LAUNCHER(silu_mul, silu_mul(B(0, const float*), B(1, const float*), B(2, float*), *B(3, const EwArgs*), TH))
LAUNCHER(copy_rows, copy_rows(B(0, const float*), B(1, float*), *B(2, const ResArgs*), TH))
LAUNCHER(scale_ip, scale_ip(B(0, float*), *B(1, const ResArgs*), TH))
LAUNCHER(fill_f32, fill_f32(B(0, float*), *B(1, const ResArgs*), TH))
LAUNCHER(gate_mul, gate_mul(B(0, const float*), B(1, float*), *B(2, const ResArgs*), TH))
LAUNCHER(hc_preact, hc_preact(B(0, const float*), B(1, float*), B(2, float*), *B(3, const ResArgs*), TH))
LAUNCHER(dn_gates, dn_gates(B(0, const float*), B(1, const float*), B(2, const float*), B(3, float*), B(4, float*),
                            *B(5, const ResArgs*), TH))
LAUNCHER(ple_gate, ple_gate(B(0, const float*), B(1, const float*), B(2, const float*), B(3, float*),
                            *B(4, const ResArgs*), (float*)shm, TH))
LAUNCHER(sigmoid_ip, sigmoid_ip(B(0, float*), *B(1, const EwArgs*), TH))
LAUNCHER(axpy, axpy(B(0, const float*), B(1, float*), *B(2, const EwArgs*), TH))
LAUNCHER(softmax_rows, softmax_rows(B(0, float*), *B(1, const EwArgs*), (float*)shm, TH))
LAUNCHER(topk, topk(B(0, const float*), B(1, int*), B(2, float*), *B(3, const TopKArgs*), (uint*)shm, TH))
LAUNCHER(conv1d_causal, conv1d_causal(B(0, const float*), B(1, const float*), B(2, float*), B(3, float*),
                                      *B(4, const ConvArgs*), TH))
LAUNCHER(hc_mix, hc_mix(B(0, const float*), B(1, const float*), B(2, float*), *B(3, const HcArgs*), TH))
LAUNCHER(hc_inject, hc_inject(B(0, const float*), B(1, const float*), B(2, float*), *B(3, const HcArgs*), TH))
// deltanet
#define DN_L(N) LAUNCHER(N, N(B(0, const float*), B(1, const float*), B(2, const float*), B(3, const float*), \
                              B(4, const float*), B(5, float*), B(6, float*), *B(7, const DnArgs*), (float*)shm, TH))
DN_L(deltanet_scan) DN_L(deltanet_chunk)
// attention
LAUNCHER(qsa_index_f32, qsa_index_f32(B(0, const float*), B(1, const float*), B(2, float*), *B(3, const QsaArgs*),
                                      (float*)shm, TH))
LAUNCHER(qsa_index_f16, qsa_index_f16(B(0, const float*), B(1, const half*), B(2, float*), *B(3, const QsaArgs*),
                                      (float*)shm, TH))
LAUNCHER(qsa_attn_f32, qsa_attn_f32(B(0, const float*), B(1, const float*), B(2, const float*), B(3, const int*),
                                    B(4, float*), *B(5, const QsaArgs*), (float*)shm, TH))
LAUNCHER(qsa_attn_f16, qsa_attn_f16(B(0, const float*), B(1, const half*), B(2, const half*), B(3, const int*),
                                    B(4, float*), *B(5, const QsaArgs*), (float*)shm, TH))

struct Entry {
    const char* name;
    mobshim::Body body;
};
#define E(N) {#N, body_##N}
const Entry kTable[] = {
    E(mv_q6k), E(mv_q5k), E(mv_q8_0), E(mv_f16), E(mv_bf16), E(mv_f32),
    E(mm_q6k), E(mm_q5k), E(mm_q8_0), E(mm_f16), E(mm_bf16), E(mm_f32),
    E(moe_gate_up), E(moe_down), E(moe_gate_up_b), E(moe_down_b),
    E(rmsnorm), E(rmsnorm_gated), E(l2norm), E(rope), E(silu_mul), E(sigmoid_ip), E(axpy), E(softmax_rows), E(topk),
    E(copy_rows), E(scale_ip), E(fill_f32), E(gate_mul), E(hc_preact), E(dn_gates), E(ple_gate),
    E(conv1d_causal), E(hc_mix), E(hc_inject),
    E(deltanet_scan), E(deltanet_chunk),
    E(qsa_index_f32), E(qsa_index_f16), E(qsa_attn_f32), E(qsa_attn_f16),
};
}  // namespace

// returns 0 on success, -1 if the kernel name is unknown
extern "C" int mob_apple_host_launch(const char* name, void** bufs, const uint32_t* grid, const uint32_t* tg,
                                     uint32_t shmem) {
    for (const Entry& e : kTable) {
        if (std::strcmp(e.name, name) == 0) {
            Ctx c{bufs};
            mobshim::Launch L{e.name, {grid[0], grid[1], grid[2]}, {tg[0], tg[1], tg[2]}, shmem, e.body, &c};
            mobshim::dispatch(L);
            return 0;
        }
    }
    return -1;
}

extern "C" int mob_apple_host_kernel_count() { return (int)(sizeof(kTable) / sizeof(kTable[0])); }
extern "C" const char* mob_apple_host_kernel_name(int i) { return kTable[i].name; }
extern "C" int mob_apple_host_workers() { return mobshim::workers(); }
