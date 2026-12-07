// mob-android OpenCL common helpers: reductions, fp16/bf16 loads, per-qtype 32-element dequantizers.
// Quant block layouts follow ggml-common.h (llama.cpp, MIT). The decode formulas are re-derived from
// ggml's reference dequantize_row_* functions; ideas for Adreno layouts (SOA / image1d_buffer lookup
// tables / subgroup reductions) come from llama.cpp's ggml-opencl backend (MIT, The ggml authors).
//
// Build-time macros (set by the host):
//   WQ         ggml type id of the weight in this program (0 F32, 1 F16, 8 Q8_0, 12 Q4_K, 13 Q5_K, 14 Q6_K,
//              18 IQ3_XXS, 20 IQ4_NL, 21 IQ3_S, 23 IQ4_XS, 30 BF16)
//   GRID_MODE  0: IQ grids in __constant memory, 1: global buffer, 2: image1d_buffer, 3 (default): local-memory copy
//              (texture path; preferred on Adreno where divergent __constant indexing serialises)
//   USE_SUBGROUPS  use cl_khr_subgroups / OpenCL C 3.0 subgroup reductions (fallback: local-memory tree)
//   LWS        work-group size of the 1-D reduction kernels (power of two)
//   MAXT       max tokens handled per matvec launch (decode = 1, MTP verify = 2..4)

#ifdef cl_khr_fp16
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#endif
#if defined(USE_SUBGROUPS) && defined(cl_khr_subgroups)
#pragma OPENCL EXTENSION cl_khr_subgroups : enable
#endif

#ifndef LWS
#define LWS 64
#endif
#ifndef MAXT
#define MAXT 4
#endif
#ifndef GRID_MODE
#define GRID_MODE 0
#endif

// Adreno: ask for full-wave (128-wide on A7xx/A8xx) subgroups on the reduction kernels when available.
#if defined(cl_qcom_reqd_sub_group_size)
#pragma OPENCL EXTENSION cl_qcom_reqd_sub_group_size : enable
#define ADRENO_SG __attribute__((qcom_reqd_sub_group_size("full")))
#else
#define ADRENO_SG
#endif

// GRIDK = kernel parameter type, GRIDT = helper parameter type, GRID_SETUP at the top of each kernel.
// Mode 3: all lookup tables (iq3s 512 | iq3xxs 256 | kvalues_iq4nl 16 | ksigns 128, as u32) copied once per
// work-group into local memory: divergent per-lane lookups then hit local memory instead of serialising on the
// constant cache (NVIDIA) / going through the texture path.
#define GRID_N (512 + 256 + 16 + 128)
#if GRID_MODE == 3
#define GRIDK global const uint *
#define GRIDP gridk
#define GRIDT local const uint *
#define GRID_SETUP     local uint grid_l[GRID_N];     { const uint nl = get_local_size(0) * get_local_size(1) * get_local_size(2);       const uint li = get_local_id(0) + get_local_size(0) * (get_local_id(1) + get_local_size(1) * get_local_id(2));       for (uint i_ = li; i_ < GRID_N; i_ += nl) grid_l[i_] = gridk[i_];       barrier(CLK_LOCAL_MEM_FENCE); }     local const uint *grid = grid_l;
#define GRID3S(i) (grid[(i)])
#define GRID3XXS(i) (grid[512 + (i)])
#define KV4(i) ((int)grid[768 + (i)])
#define KSIGN(i) (grid[784 + (i)])
#else
#define GRIDP grid
#define GRID_SETUP
#define KV4(i) ((int)kvalues_iq4nl[(i)])
#define KSIGN(i) ((uint)ksigns_iq2xs[(i)])
#if GRID_MODE == 2
#define GRIDT __read_only image1d_buffer_t
#define GRIDK GRIDT
#define GRID3S(i) (read_imageui(grid, (int)(i)).x)
#define GRID3XXS(i) (read_imageui(grid, 512 + (int)(i)).x)
#elif GRID_MODE == 1
#define GRIDT global const uint *
#define GRIDK GRIDT
#define GRID3S(i) (grid[(i)])
#define GRID3XXS(i) (grid[512 + (i)])
#else
#define GRIDT global const uint *
#define GRIDK GRIDT
#define GRID3S(i) (iq3s_grid[(i)])
#define GRID3XXS(i) (iq3xxs_grid[(i)])
#endif
#endif

inline float silu_f(float x) { return x / (1.0f + exp(-x)); }
inline float sigmoid_f(float x) { return 1.0f / (1.0f + exp(-x)); }
inline float softplus_f(float x) { return x > 20.0f ? x : log1p(exp(x)); }
inline float ld_half(global const uchar *p) { return vload_half(0, (global const half *)p); }
inline uint ld_u16(global const uchar *p) { return (uint)p[0] | ((uint)p[1] << 8); }
inline uint ld_u32(global const uchar *p) {
    return (uint)p[0] | ((uint)p[1] << 8) | ((uint)p[2] << 16) | ((uint)p[3] << 24);
}
inline float bf16_f(ushort v) { return as_float((uint)v << 16); }

// Work-group sum of one float; all work-items get the result. `sh` must hold >= LWS floats.
inline float wg_sum(float v, local float *sh) {
#if defined(USE_SUBGROUPS)
    v = sub_group_reduce_add(v);
    const uint ns = get_num_sub_groups();
    if (ns == 1) return v;
    if (get_sub_group_local_id() == 0) sh[get_sub_group_id()] = v;
    barrier(CLK_LOCAL_MEM_FENCE);
    float r = 0.0f;
    for (uint i = 0; i < ns; ++i) r += sh[i];
    barrier(CLK_LOCAL_MEM_FENCE);
    return r;
#else
    const uint lid = get_local_id(0) + get_local_id(1) * get_local_size(0);
    const uint n = get_local_size(0) * get_local_size(1);
    sh[lid] = v;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = n >> 1; s > 0; s >>= 1) {
        if (lid < s) sh[lid] += sh[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float r = sh[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    return r;
#endif
}

inline float wg_max(float v, local float *sh) {
#if defined(USE_SUBGROUPS)
    v = sub_group_reduce_max(v);
    const uint ns = get_num_sub_groups();
    if (ns == 1) return v;
    if (get_sub_group_local_id() == 0) sh[get_sub_group_id()] = v;
    barrier(CLK_LOCAL_MEM_FENCE);
    float r = -INFINITY;
    for (uint i = 0; i < ns; ++i) r = fmax(r, sh[i]);
    barrier(CLK_LOCAL_MEM_FENCE);
    return r;
#else
    const uint lid = get_local_id(0) + get_local_id(1) * get_local_size(0);
    const uint n = get_local_size(0) * get_local_size(1);
    sh[lid] = v;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = n >> 1; s > 0; s >>= 1) {
        if (lid < s) sh[lid] = fmax(sh[lid], sh[lid + s]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float r = sh[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    return r;
#endif
}

#ifdef WQ
// ---------------------------------------------------------------- per-qtype geometry
// QK: elements per block, TS: bytes per block, NSUB: 32-element sub-blocks per block.
#if WQ == 0
#define QK 32
#define TS 128
#elif WQ == 1 || WQ == 30
#define QK 32
#define TS 64
#elif WQ == 8
#define QK 32
#define TS 34
#elif WQ == 20
#define QK 32
#define TS 18
#elif WQ == 12
#define QK 256
#define TS 144
#elif WQ == 13
#define QK 256
#define TS 176
#elif WQ == 14
#define QK 256
#define TS 210
#elif WQ == 18
#define QK 256
#define TS 98
#elif WQ == 21
#define QK 256
#define TS 110
#elif WQ == 23
#define QK 256
#define TS 136
#else
#error "unsupported WQ"
#endif
#define NSUB (QK / 32)

#if WQ == 12 || WQ == 13
inline void scale_min_k4(uint j, global const uchar *q, float *d, float *m) {
    if (j < 4) {
        *d = (float)(q[j] & 63);
        *m = (float)(q[j + 4] & 63);
    } else {
        *d = (float)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = (float)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}
#endif

// Dequantize sub-block j (32 weights) of the block at `b` into w[0..32).
inline void deq32(global const uchar *b, uint j, float *w, GRIDT grid) {
#if WQ == 0
    global const float *f = (global const float *)b;
    for (int i = 0; i < 32; ++i) w[i] = f[i];
#elif WQ == 1
    for (int i = 0; i < 32; ++i) w[i] = vload_half(i, (global const half *)b);
#elif WQ == 30
    global const ushort *h = (global const ushort *)b;
    for (int i = 0; i < 32; ++i) w[i] = bf16_f(h[i]);
#elif WQ == 8
    const float d = ld_half(b);
    global const char *q = (global const char *)(b + 2);
    for (int i = 0; i < 32; ++i) w[i] = d * (float)q[i];
#elif WQ == 20
    const float d = ld_half(b);
    for (int i = 0; i < 16; ++i) {
        const uchar q = b[2 + i];
        w[i] = d * (float)KV4(q & 15);
        w[i + 16] = d * (float)KV4(q >> 4);
    }
#elif WQ == 12
    // block 144 B (16-byte aligned): 32 quant bytes as two uint4
    const float d = ld_half(b), dmin = ld_half(b + 2);
    float sc, m;
    scale_min_k4(j, b + 4, &sc, &m);
    const float d1 = d * sc, m1 = dmin * m;
    global const uint4 *q16 = (global const uint4 *)(b + 16 + 32 * (j >> 1));
    const uint4 qa = q16[0], qb = q16[1];
    const uint qq[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
    const uint sh = (j & 1) * 4;
    for (int l = 0; l < 32; ++l) w[l] = d1 * (float)((qq[l >> 2] >> (8 * (l & 3) + sh)) & 15) - m1;
#elif WQ == 13
    const float d = ld_half(b), dmin = ld_half(b + 2);
    float sc, m;
    scale_min_k4(j, b + 4, &sc, &m);
    const float d1 = d * sc, m1 = dmin * m;
    global const uchar *qh = b + 16;
    global const uchar *q = b + 48 + 32 * (j >> 1);
    const uint sh = (j & 1) * 4;
    for (int l = 0; l < 32; ++l) w[l] = d1 * (float)(((q[l] >> sh) & 15) | (((qh[l] >> j) & 1) << 4)) - m1;
#elif WQ == 14
    const uint n = j >> 2, q4 = j & 3;
    global const uchar *ql = b + n * 64 + (q4 & 1) * 32;
    global const uchar *qh = b + 128 + n * 32;
    global const char *sc = (global const char *)(b + 192) + n * 8 + q4 * 2;
    const float d = ld_half(b + 208);
    const uint shl = (q4 >> 1) * 4, shh = 2 * q4;
    const float d0 = d * (float)sc[0], d1 = d * (float)sc[1];
    for (int l = 0; l < 32; ++l) {
        const int q = (int)(((ql[l] >> shl) & 15) | (((qh[l] >> shh) & 3) << 4)) - 32;
        w[l] = (l < 16 ? d0 : d1) * (float)q;
    }
#elif WQ == 18
    // block 98 B (2-byte aligned)
    const float d = ld_half(b);
    global const ushort *qs2 = (global const ushort *)(b + 2 + 8 * j);
    global const ushort *a2 = (global const ushort *)(b + 66 + 4 * j);
    const uint aux = (uint)a2[0] | ((uint)a2[1] << 16);
    const float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
    for (int l = 0; l < 4; ++l) {
        const uint signs = KSIGN((aux >> (7 * l)) & 127);
        const uint q2 = qs2[l];
        const uint g1 = GRID3XXS(q2 & 255), g2 = GRID3XXS(q2 >> 8);
        for (int k = 0; k < 4; ++k) {
            w[8 * l + k] = db * (float)((g1 >> (8 * k)) & 255) * (((signs >> k) & 1) ? -1.0f : 1.0f);
            w[8 * l + 4 + k] = db * (float)((g2 >> (8 * k)) & 255) * (((signs >> (k + 4)) & 1) ? -1.0f : 1.0f);
        }
    }
#elif WQ == 21
    // block 110 B (2-byte aligned): ushort loads for qs / signs
    const float d = ld_half(b);
    global const ushort *qs2 = (global const ushort *)(b + 2 + 8 * j);
    const uint qh = b[66 + j];
    global const ushort *sg2 = (global const ushort *)(b + 74 + 4 * j);
    const uint nib = (b[106 + (j >> 1)] >> (4 * (j & 1))) & 15;
    const float db = d * (float)(1 + 2 * nib);
    const uint sgw = (uint)sg2[0] | ((uint)sg2[1] << 16);
    for (int l = 0; l < 4; ++l) {
        const uint q2 = qs2[l];
        const uint i1 = (q2 & 255) | ((qh << (8 - 2 * l)) & 256);
        const uint i2 = (q2 >> 8) | ((qh << (7 - 2 * l)) & 256);
        const uint g1 = GRID3S(i1), g2 = GRID3S(i2);
        const uint s = (sgw >> (8 * l)) & 255;
        for (int k = 0; k < 4; ++k) {
            w[8 * l + k] = db * (float)((g1 >> (8 * k)) & 255) * (((s >> k) & 1) ? -1.0f : 1.0f);
            w[8 * l + 4 + k] = db * (float)((g2 >> (8 * k)) & 255) * (((s >> (k + 4)) & 1) ? -1.0f : 1.0f);
        }
    }
#elif WQ == 23
    // block 136 B (8-byte aligned): qs as two uint2
    const float d = ld_half(b);
    const uint sh = ld_u16(b + 2);
    const uint ls = ((b[4 + (j >> 1)] >> (4 * (j & 1))) & 15) | (((sh >> (2 * j)) & 3) << 4);
    const float dl = d * (float)((int)ls - 32);
    global const uint2 *q8 = (global const uint2 *)(b + 8 + 16 * j);
    const uint2 qa = q8[0], qb = q8[1];
    const uint qq[4] = {qa.x, qa.y, qb.x, qb.y};
    for (int k = 0; k < 16; ++k) {
        const uint q = (qq[k >> 2] >> (8 * (k & 3))) & 255;
        w[k] = dl * (float)KV4(q & 15);
        w[k + 16] = dl * (float)KV4(q >> 4);
    }
#endif
}

// sum_i w[i] * x[i] for 32 elements, x via vload4 (any alignment)
inline float dot32(const float *w, global const float *x) {
    float a = 0.0f;
    for (int i = 0; i < 8; ++i) {
        const float4 v = vload4(i, x);
        a = fma(w[4 * i], v.x, a); a = fma(w[4 * i + 1], v.y, a); a = fma(w[4 * i + 2], v.z, a); a = fma(w[4 * i + 3], v.w, a);
    }
    return a;
}

// Pointer to block `b` of row `r`. AOS = GGUF order (row-major blocks, what is streamed from flash).
// BI = block-interleaved repack (block-major: all rows of block 0, then block 1, ...): neighbouring rows
// (neighbouring work-items) read neighbouring memory, the Adreno-friendly order.
inline global const uchar *blk_aos(global const uchar *W, ulong row_bytes, uint r, uint b) {
    return W + (ulong)r * row_bytes + (ulong)b * TS;
}
inline global const uchar *blk_bi(global const uchar *W, uint rows, uint r, uint b) {
    return W + ((ulong)b * rows + r) * TS;
}
#endif // WQ
