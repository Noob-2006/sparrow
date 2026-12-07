// moe-cpu: C ABI between the Rust crate and the C++ CPU expert kernels.
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---- INT8 repacked record layout (must match src/repack.rs) ----
// A matrix W[rows, cols] (rows % 8 == 0, cols % 128 == 0) is stored as rows/8 "row-group chunks".
// Chunk (rg) = nblk = cols/128 tiles of 1024 bytes followed by nblk*8 f32 scales:
//   tile b, byte (k4*32 + r*4 + j) = u8(q[rg*8 + r][b*128 + k4*4 + j] + 128),  k4 in 0..32, r in 0..8, j in 0..4
//   scale (b*8 + r)                = per-(row, 128-col block) dequant scale of row rg*8+r, block b
// One expert record = [gate/up region][down region], padded to 4096 bytes:
//   gate/up region: for rg in 0..inter/8: [gate chunk rg][up chunk rg]      (cols = hidden)
//   down region:    for rg in 0..hidden/8: [down chunk rg]                  (cols = inter)
#define MOE_CPU_TILE_BYTES 1024
#define MOE_CPU_BLOCK 128

typedef struct {
    // mode 0 (int8): gu = record base (gate/up region), down = down region. Other fields unused.
    // mode 1 (fp8):  gu = gate data, up = up data, down = down data, gs/us/ds = 128x128 block scale_inv.
    const uint8_t* gu;
    const uint8_t* up;
    const uint8_t* down;
    const float* gs;
    const float* us;
    const float* ds;
} MoeCpuExpert;

typedef struct {
    int32_t mode;      // 0 = INT8 repacked (VNNI / AVX2), 1 = FP8 direct (dequant on the fly)
    int32_t hidden;
    int32_t inter;
    int32_t n_tokens;
    int32_t n_experts;
    const float* x;                 // [n_tokens, hidden]
    const MoeCpuExpert* experts;    // [n_experts]
    const int32_t* tok_off;         // [n_experts + 1] CSR offsets into tok_idx / tok_w
    const int32_t* tok_idx;         // token index per (expert, slot)
    const float* tok_w;             // mixing weight per (expert, slot)
    float* out;                     // [n_tokens, hidden], OVERWRITTEN
    int32_t flags;                  // MOE_CPU_FLAG_* (int8 mode only)
} MoeCpuJob;

// Two-level ("residual") int8 activation quantization: a ~= q1*s1 + q2*s2 (~15-bit effective).
// Doubles the integer dot-product work of that projection; weight traffic is unchanged.
#define MOE_CPU_FLAG_X_RESIDUAL 1   // gate/up input x
#define MOE_CPU_FLAG_H_RESIDUAL 2   // down input h = silu(g)*u

typedef struct {
    int32_t has_avx2;
    int32_t has_avx_vnni;
    int32_t n_pcores;      // physical cores with the highest EfficiencyClass
    int32_t n_ecores;      // other physical cores
    int32_t n_logical;
    int32_t hybrid;        // 1 if more than one EfficiencyClass exists
} MoeCpuInfo;

typedef struct {
    int32_t n_threads;
    int32_t n_p_threads;
    int32_t n_e_threads;
    int32_t use_vnni;
    int32_t pinned;        // 1 if affinity pinning succeeded for all workers
} MoeCpuPoolInfo;

typedef struct MoeCpuPool MoeCpuPool;

void moe_cpu_get_info(MoeCpuInfo* info);
// n_p / n_e: worker threads on P / E cores (n_p -1 = all P-cores; n_e -1 = all E-cores but 2). spin_us: busy-wait before sleeping.
// force_avx2: 1 disables the AVX-VNNI path. pin: 1 pins each worker to one core.
MoeCpuPool* moe_cpu_pool_create(int32_t n_p, int32_t n_e, int32_t spin_us, int32_t force_avx2, int32_t pin);
void moe_cpu_pool_destroy(MoeCpuPool* pool);
void moe_cpu_pool_get_info(const MoeCpuPool* pool, MoeCpuPoolInfo* info);
// Blocking; jobs on one pool are serialized internally. Returns 0 on success.
int32_t moe_cpu_run(MoeCpuPool* pool, const MoeCpuJob* job);
// Empty round trip through the pool (wake + 4 barriers), for overhead measurement.
int32_t moe_cpu_noop(MoeCpuPool* pool);

#ifdef __cplusplus
}
#endif
