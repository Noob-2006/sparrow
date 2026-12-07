// Decode / MTP-verify matvec on the SOA ("split planes") repack of dense weights.
//
// Why: the GGUF block structs (Q6_K 210 B, Q8_0 34 B, ...) are only 2-byte aligned and interleave scales with
// quants, so per-lane decoding from AOS needs ~3 byte loads per weight. The SOA repack (see repack.rs
// `repack_soa`, same byte count as GGUF) splits every row into aligned planes in natural element order, so a
// lane decoding 8 consecutive weights ("group" g = elements 8g..8g+7) issues one u32 nibble load, one small
// high-bit load and a broadcast scale load, all coalesced across lanes. Idea follows llama.cpp ggml-opencl's
// "noshuffle" Q4_0 layout (MIT); planes/kernels here are our own.
//
// Planes (each plane starts at a 64-byte aligned offset; per-row stride in brackets):
//   Q8_0 (8):  Q [cols] int8              D [cols/32 * 2] f16
//   Q4_K (12): QL [cols/2] nibbles        HDR [cols/256 * 16] = {d, dmin, scales[12]} (the GGUF header)
//   Q5_K (13): QL [cols/2]   QH [cols/8] (bit k of byte g = 5th bit of weight 8g+k)   HDR [cols/16]
//   Q6_K (14): QL [cols/2]   QH [cols/4] (2 bits per weight)   SC [cols/16] int8   D [cols/128] f16
//   F32 / F16 / BF16: the GGUF rows unchanged (already aligned).
// Work-group (SOA_L, SOA_RW): SOA_L lanes share a row set, each lane handles SOA_RL rows (x reused SOA_RL times), SOA_RW row sets.
#if defined(WQ) && (WQ == 0 || WQ == 1 || WQ == 30 || WQ == 8 || WQ == 12 || WQ == 13 || WQ == 14)
#ifndef SOA_L
#define SOA_L 32
#endif
#ifndef SOA_RL
#define SOA_RL 2
#endif
#ifndef SOA_RW
#define SOA_RW 2
#endif
#ifndef SOA_MAXT
#define SOA_MAXT 8
#endif

inline ulong soa_up64(ulong v) { return (v + 63) & ~(ulong)63; }

// Decode group g of row r into w[0..8).
inline void soa_deq8(global const uchar *W, uint rows, uint cols, uint r, uint g, float *w) {
#if WQ == 0
    global const float4 *p = (global const float4 *)(W + ((ulong)r * cols + 8 * g) * 4);
    const float4 a = p[0], b = p[1];
    w[0] = a.s0; w[1] = a.s1; w[2] = a.s2; w[3] = a.s3; w[4] = b.s0; w[5] = b.s1; w[6] = b.s2; w[7] = b.s3;
#elif WQ == 1
    global const half *p = (global const half *)(W + ((ulong)r * cols + 8 * g) * 2);
    const float8 v = vload_half8(0, p);
    w[0] = v.s0; w[1] = v.s1; w[2] = v.s2; w[3] = v.s3; w[4] = v.s4; w[5] = v.s5; w[6] = v.s6; w[7] = v.s7;
#elif WQ == 30
    const uint4 v = *(global const uint4 *)(W + ((ulong)r * cols + 8 * g) * 2);
    w[0] = as_float(v.x << 16); w[1] = as_float(v.x & 0xFFFF0000u);
    w[2] = as_float(v.y << 16); w[3] = as_float(v.y & 0xFFFF0000u);
    w[4] = as_float(v.z << 16); w[5] = as_float(v.z & 0xFFFF0000u);
    w[6] = as_float(v.w << 16); w[7] = as_float(v.w & 0xFFFF0000u);
#elif WQ == 8
    const ulong p0 = soa_up64((ulong)rows * cols);
    const uint2 q = *(global const uint2 *)(W + (ulong)r * cols + 8 * g);
    const float d = vload_half(0, (global const half *)(W + p0 + ((ulong)r * (cols / 32) + g / 4) * 2));
    const char4 a = as_char4(q.x), b = as_char4(q.y);
    w[0] = d * a.s0; w[1] = d * a.s1; w[2] = d * a.s2; w[3] = d * a.s3;
    w[4] = d * b.s0; w[5] = d * b.s1; w[6] = d * b.s2; w[7] = d * b.s3;
#elif WQ == 12 || WQ == 13
    const ulong pql = soa_up64((ulong)rows * (cols / 2));
#if WQ == 13
    const ulong phdr = pql + soa_up64((ulong)rows * (cols / 8));
    const uint qh = W[pql + (ulong)r * (cols / 8) + g];
#else
    const ulong phdr = pql;
    const uint qh = 0;
#endif
    const uint nib = *(global const uint *)(W + (ulong)r * (cols / 2) + 4 * g);
    const uchar16 h = as_uchar16(*(global const uint4 *)(W + phdr + ((ulong)r * (cols / 256) + g / 32) * 16));
    const float d = vload_half(0, (global const half *)(W + phdr + ((ulong)r * (cols / 256) + g / 32) * 16));
    const float dmin = vload_half(1, (global const half *)(W + phdr + ((ulong)r * (cols / 256) + g / 32) * 16));
    const uint j = (g & 31) >> 2;
    uint sc, m;
    // scales[12] = h.s4..h.sf ; ggml get_scale_min_k4
    uchar q[12] = {h.s4, h.s5, h.s6, h.s7, h.s8, h.s9, h.sa, h.sb, h.sc, h.sd, h.se, h.sf};
    if (j < 4) {
        sc = q[j] & 63; m = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
    const float d1 = d * (float)sc, m1 = dmin * (float)m;
    for (int k = 0; k < 8; ++k) w[k] = d1 * (float)(((nib >> (4 * k)) & 15) | (((qh >> k) & 1) << 4)) - m1;
#elif WQ == 14
    const ulong pqh = soa_up64((ulong)rows * (cols / 2));
    const ulong psc = pqh + soa_up64((ulong)rows * (cols / 4));
    const ulong pd = psc + soa_up64((ulong)rows * (cols / 16));
    const uint nib = *(global const uint *)(W + (ulong)r * (cols / 2) + 4 * g);
    const uint qh = *(global const ushort *)(W + pqh + (ulong)r * (cols / 4) + 2 * g);
    const float sc = (float)((global const char *)W)[psc + (ulong)r * (cols / 16) + g / 2];
    const float d = vload_half(0, (global const half *)(W + pd + ((ulong)r * (cols / 256) + g / 32) * 2)) * sc;
    for (int k = 0; k < 8; ++k) w[k] = d * (float)((int)(((nib >> (4 * k)) & 15) | (((qh >> (2 * k)) & 3) << 4)) - 32);
#else
#error "mv_soa: unsupported WQ"
#endif
}

// y[t*ldy + r] = beta*y + sum_c W[r,c] x[t*ldx + c]   for t < ntok <= SOA_MAXT.  x must be 16-byte aligned rows.
// global (SOA_L * ksplit, ceil(rows / (SOA_RL*SOA_RW)) * SOA_RW), local (SOA_L, SOA_RW).
// ksplit > 1 (few rows: not enough work-groups to keep DRAM busy): work-group column slice k writes partial
// sums to part[(k*ntok + t)*rows + r] and soa_reduce finishes.
kernel void mv_soa(global const uchar *W, ulong w_off, uint rows, uint cols,
                   BUF(const float, x), uint ldx, BUF(float, y), uint ldy, uint ntok, float beta,
                   uint ksplit, global float *part) {
    P(const float, x); P(float, y);
    const uint ks = get_group_id(0);
    local float red[SOA_RW][SOA_RL * SOA_MAXT][SOA_L];
    const uint lane = get_local_id(0), rs = get_local_id(1);
    const uint r0 = (get_group_id(1) * SOA_RW + rs) * SOA_RL;
    W += w_off;
    float acc[SOA_RL][SOA_MAXT];
#pragma unroll
    for (int i = 0; i < SOA_RL; ++i)
#pragma unroll
        for (int t = 0; t < SOA_MAXT; ++t) acc[i][t] = 0.0f;
    const uint ngt = cols / 8;
    const uint g0 = (uint)(((ulong)ngt * ks) / ksplit), ng = (uint)(((ulong)ngt * (ks + 1)) / ksplit);
    for (uint g = g0 + lane; g < ng; g += SOA_L) {
        float w[SOA_RL][8];
#pragma unroll
        for (int i = 0; i < SOA_RL; ++i) {
            if (r0 + i < rows) soa_deq8(W, rows, cols, r0 + i, g, w[i]);
            else for (int k = 0; k < 8; ++k) w[i][k] = 0.0f;
        }
#pragma unroll
        for (int t = 0; t < SOA_MAXT; ++t) {
            if (t < (int)ntok) {
                global const float4 *xp = (global const float4 *)(x + (ulong)t * ldx + 8 * g);
                const float4 a = xp[0], b = xp[1];
#pragma unroll
                for (int i = 0; i < SOA_RL; ++i) {
                    float s = acc[i][t];
                    s = fma(w[i][0], a.s0, s); s = fma(w[i][1], a.s1, s); s = fma(w[i][2], a.s2, s); s = fma(w[i][3], a.s3, s);
                    s = fma(w[i][4], b.s0, s); s = fma(w[i][5], b.s1, s); s = fma(w[i][6], b.s2, s); s = fma(w[i][7], b.s3, s);
                    acc[i][t] = s;
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < SOA_RL; ++i)
#pragma unroll
        for (int t = 0; t < SOA_MAXT; ++t) red[rs][i * SOA_MAXT + t][lane] = acc[i][t];
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = SOA_L >> 1; s > 0; s >>= 1) {
        if (lane < s) {
            for (int v = 0; v < SOA_RL * SOA_MAXT; ++v)
                if ((uint)(v % SOA_MAXT) < ntok) red[rs][v][lane] += red[rs][v][lane + s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (uint v = lane; v < SOA_RL * SOA_MAXT; v += SOA_L) {
        const uint i = v / SOA_MAXT, t = v % SOA_MAXT;
        if (t < ntok && r0 + i < rows) {
            if (ksplit == 1) {
                global float *yp = y + (ulong)t * ldy + r0 + i;
                *yp = (beta != 0.0f ? beta * *yp : 0.0f) + red[rs][v][0];
            } else {
                part[((ulong)ks * ntok + t) * rows + r0 + i] = red[rs][v][0];
            }
        }
    }
}
// Fused gate/up/SiLU (shared expert, dense FFNs): h[t*rows + r] = silu(G[r].x_t) * (U[r].x_t), G and U SOA
// weights of the same qtype/shape; x read once for both.  global (SOA_L, ceil(rows/SOA_RW)*SOA_RW), local (SOA_L, SOA_RW)
kernel void mv_soa_gu(global const uchar *G, ulong g_off, global const uchar *U, ulong u_off, uint rows, uint cols,
                      BUF(const float, x), uint ldx, BUF(float, h), uint ntok) {
    P(const float, x); P(float, h);
    local float red[SOA_RW][2 * SOA_MAXT][SOA_L];
    const uint lane = get_local_id(0), rs = get_local_id(1);
    const uint r = get_group_id(1) * SOA_RW + rs;
    G += g_off; U += u_off;
    float acc[2][SOA_MAXT];
#pragma unroll
    for (int t = 0; t < SOA_MAXT; ++t) { acc[0][t] = 0.0f; acc[1][t] = 0.0f; }
    const uint ng = cols / 8;
    if (r < rows) {
        for (uint g = lane; g < ng; g += SOA_L) {
            float w[2][8];
            soa_deq8(G, rows, cols, r, g, w[0]);
            soa_deq8(U, rows, cols, r, g, w[1]);
#pragma unroll
            for (int t = 0; t < SOA_MAXT; ++t) {
                if (t < (int)ntok) {
                    global const float4 *xp = (global const float4 *)(x + (ulong)t * ldx + 8 * g);
                    const float4 a = xp[0], b = xp[1];
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        float s = acc[i][t];
                        s = fma(w[i][0], a.s0, s); s = fma(w[i][1], a.s1, s); s = fma(w[i][2], a.s2, s); s = fma(w[i][3], a.s3, s);
                        s = fma(w[i][4], b.s0, s); s = fma(w[i][5], b.s1, s); s = fma(w[i][6], b.s2, s); s = fma(w[i][7], b.s3, s);
                        acc[i][t] = s;
                    }
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < SOA_MAXT; ++t) { red[rs][t][lane] = acc[0][t]; red[rs][SOA_MAXT + t][lane] = acc[1][t]; }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = SOA_L >> 1; s > 0; s >>= 1) {
        if (lane < s) {
            for (int v = 0; v < 2 * SOA_MAXT; ++v)
                if ((uint)(v % SOA_MAXT) < ntok) red[rs][v][lane] += red[rs][v][lane + s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lane < ntok && r < rows) h[(ulong)lane * rows + r] = silu_f(red[rs][lane][0]) * red[rs][SOA_MAXT + lane][0];
}
// y[t*ldy + r] = beta*y + sum_k part[(k*ntok + t)*rows + r]      global (rows, ntok)
kernel void soa_reduce(global const float *part, uint ksplit, uint rows, uint ntok, BUF(float, y), uint ldy, float beta) {
    P(float, y);
    const uint r = get_global_id(0), t = get_global_id(1);
    if (r >= rows) return;
    float s = 0.0f;
    for (uint k = 0; k < ksplit; ++k) s += part[((ulong)k * ntok + t) * rows + r];
    global float *yp = y + (ulong)t * ldy + r;
    *yp = (beta != 0.0f ? beta * *yp : 0.0f) + s;
}
// prefill operand: dequantise SOA rows [r0, r0+nr) to f16.   grid (cols/8, nr)
kernel void soa_dequant_f16(global const uchar *W, ulong w_off, uint rows, uint cols, uint r0, global half *out) {
    const uint g = get_global_id(0), rl = get_global_id(1);
    float w[8];
    soa_deq8(W + w_off, rows, cols, r0 + rl, g, w);
    global half *o = out + (ulong)rl * cols + 8 * g;
    for (int k = 0; k < 8; ++k) vstore_half(w[k], k, o);
}
#endif // SOA WQ
