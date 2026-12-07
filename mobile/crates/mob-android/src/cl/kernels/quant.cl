// Quantized-weight kernels, compiled once per weight qtype (-DWQ=<ggml id>).
//   y[t*ldy + r] = beta * y[t*ldy + r] + sum_c W[r, c] * x[t*ldx + c]      (t < ntok <= MAXT)
// x/y are (pointer, byte offset) pairs (mob_core::Buf slices).
#define BUF(T, n) global T *n##_, ulong n##_o
#define P(T, n) global T *n = (global T *)((global char *)n##_ + n##_o)

// ---- AOS (GGUF byte order). Work-group (AL, ARW): AL lanes share a row (strided over 32-wide sub-blocks),
// ARW rows per work-group (one launch-sized work-group per row was reduction/launch bound: ~30 ns per row).
#ifndef AL
#define AL 16
#endif
#ifndef ARW
#define ARW 4
#endif
inline float red_al(float v, local float *sh, uint lane) {
    // sum over the AL lanes of this row; sh = this row's AL slots
    sh[lane] = v;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = AL >> 1; s > 0; s >>= 1) {
        if (lane < s) sh[lane] += sh[lane + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float r = sh[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    return r;
}
// global (AL, ceil(rows/ARW)*ARW), local (AL, ARW)
kernel void mv_aos(global const uchar *W, ulong w_off, uint rows, uint cols,
                   BUF(const float, x), uint ldx, BUF(float, y), uint ldy,
                   uint ntok, float beta, GRIDK GRIDP) {
    GRID_SETUP
    P(const float, x); P(float, y);
    local float sh[ARW][AL];
    const uint lane = get_local_id(0), rl = get_local_id(1);
    const uint r = get_group_id(1) * ARW + rl;
    const uint nsub = cols / 32;
    const ulong row_bytes = (ulong)(cols / QK) * TS;
    W += w_off;
    float acc[MAXT];
#pragma unroll
    for (int t = 0; t < MAXT; ++t) acc[t] = 0.0f;
    float w[32];
    if (r < rows) {
        for (uint s = lane; s < nsub; s += AL) {
            deq32(blk_aos(W, row_bytes, r, s / NSUB), s % NSUB, w, grid);
#pragma unroll
            for (int t = 0; t < MAXT; ++t)
                if (t < (int)ntok) acc[t] += dot32(w, x + (ulong)t * ldx + s * 32);
        }
    }
#pragma unroll
    for (int t = 0; t < MAXT; ++t) {
        if (t < (int)ntok) {
            const float v = red_al(acc[t], sh[rl], lane);
            if (lane == 0 && r < rows) {
                global float *yp = y + (ulong)t * ldy + r;
                *yp = (beta != 0.0f ? beta * *yp : 0.0f) + v;
            }
        }
    }
}

// ---- BI (block-interleaved repack). Local size (SPLIT, RPG): SPLIT lanes share a row, RPG rows per group.
#ifndef SPLIT
#define SPLIT 16
#endif
#ifndef RPG
#define RPG 4
#endif
kernel void mv_bi(global const uchar *W, ulong w_off, uint rows, uint cols,
                  BUF(const float, x), uint ldx, BUF(float, y), uint ldy,
                  uint ntok, float beta, GRIDK GRIDP) {
    GRID_SETUP
    P(const float, x); P(float, y);
    local float red[RPG][SPLIT];
    const uint lane = get_local_id(0);
    const uint rl = get_local_id(1);
    const uint r = get_group_id(1) * RPG + rl;
    const uint nsub = cols / 32;
    W += w_off;
    float acc[MAXT];
    for (int t = 0; t < MAXT; ++t) acc[t] = 0.0f;
    float w[32];
    if (r < rows) {
        for (uint s = lane; s < nsub; s += SPLIT) {
            deq32(blk_bi(W, rows, r, s / NSUB), s % NSUB, w, grid);
            for (uint t = 0; t < ntok; ++t) {
                acc[t] += dot32(w, x + (ulong)t * ldx + s * 32);
            }
        }
    }
    for (uint t = 0; t < ntok; ++t) {
        red[rl][lane] = acc[t];
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint s = SPLIT >> 1; s > 0; s >>= 1) {
            if (lane < s) red[rl][lane] += red[rl][lane + s];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (lane == 0 && r < rows) {
            global float *yp = y + (ulong)t * ldy + r;
            *yp = (beta != 0.0f ? beta * *yp : 0.0f) + red[rl][0];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

// ---- MoE, routed experts. Expert matrices live anywhere inside one arena buffer (stacked GGUF tensor
// mapped from flash, or slots of the RAM expert cache); each job carries byte offsets.
// job j: offs[3j+0] = gate, offs[3j+1] = up, offs[3j+2] = down; tok[j] = token row of x; wt[j] = router weight.
// gate_up: h[j*inter + r] = silu(gate_j[r] . x_tok) * (up_j[r] . x_tok)     grid (inter*LWS, njobs)
kernel void moe_gate_up(global const uchar *A, global const ulong *offs, global const int *tok,
                        uint inter, uint hidden, BUF(const float, x), uint ldx,
                        global float *h, GRIDK GRIDP) {
    GRID_SETUP
    // global (AL, ceil(inter/ARW)*ARW, njobs), local (AL, ARW, 1)
    P(const float, x);
    local float sh[ARW][AL];
    const uint lane = get_local_id(0), rl = get_local_id(1);
    const uint r = get_group_id(1) * ARW + rl;
    const uint j = get_group_id(2);
    const uint nsub = hidden / 32;
    const ulong row_bytes = (ulong)(hidden / QK) * TS;
    global const uchar *G = A + offs[3 * j + 0];
    global const uchar *U = A + offs[3 * j + 1];
    global const float *xp0 = x + (ulong)tok[j] * ldx;
    float ag = 0.0f, au = 0.0f;
    float w[32];
    if (r < inter) {
        for (uint s = lane; s < nsub; s += AL) {
            global const float *xp = xp0 + s * 32;
            deq32(blk_aos(G, row_bytes, r, s / NSUB), s % NSUB, w, grid);
            ag += dot32(w, xp);
            deq32(blk_aos(U, row_bytes, r, s / NSUB), s % NSUB, w, grid);
            au += dot32(w, xp);
        }
    }
    ag = red_al(ag, sh[rl], lane);
    au = red_al(au, sh[rl], lane);
    if (lane == 0 && r < inter) h[(ulong)j * inter + r] = silu_f(ag) * au;
}

// down: y[tid[g]*ldy + r] (+)= sum_{j in [starts[g], starts[g+1])} wt[j] * (down_j[r] . h_j)
// Jobs are grouped by token (group g = one output token row tid[g]). grid (hidden*LWS, ngroups)
// Lanes are spread over (job, sub-block) pairs so the short 512-wide rows still fill the work-group.
kernel void moe_down(global const uchar *A, global const ulong *offs, global const float *wt,
                     global const int *starts, global const int *tid, uint hidden, uint inter,
                     global const float *h, BUF(float, y), uint ldy, float beta, GRIDK GRIDP) {
    GRID_SETUP
    // global (AL, ceil(hidden/ARW)*ARW, ngroups), local (AL, ARW, 1); lanes over (job, sub-block) pairs
    P(float, y);
    local float sh[ARW][AL];
    const uint lane = get_local_id(0), rl = get_local_id(1);
    const uint r = get_group_id(1) * ARW + rl;
    const uint g = get_group_id(2);
    const uint nsub = inter / 32;
    const ulong row_bytes = (ulong)(inter / QK) * TS;
    const uint j0 = (uint)starts[g], nj = (uint)starts[g + 1] - j0;
    float acc = 0.0f;
    float w[32];
    if (r < hidden) {
        for (uint k = lane; k < nj * nsub; k += AL) {
            const uint jj = j0 + k / nsub, s = k % nsub;
            global const uchar *D = A + offs[3 * jj + 2];
            deq32(blk_aos(D, row_bytes, r, s / NSUB), s % NSUB, w, grid);
            acc = fma(wt[jj], dot32(w, h + (ulong)jj * inter + s * 32), acc);
        }
    }
    acc = red_al(acc, sh[rl], lane);
    if (lane == 0 && r < hidden) {
        global float *yp = y + (ulong)tid[g] * ldy + r;
        *yp = (beta != 0.0f ? beta * *yp : 0.0f) + acc;
    }
}

// ---- dequantize rows [r0, r0+nr) to f16 (prefill GEMM operand) or f32 (embedding row gather).
// grid (cols/32, nr)
kernel void dequant_f16(global const uchar *W, ulong w_off, uint cols, uint r0, global half *out, GRIDK GRIDP) {
    GRID_SETUP
    const uint s = get_global_id(0), r = r0 + get_global_id(1);
    const ulong row_bytes = (ulong)(cols / QK) * TS;
    float w[32];
    deq32(blk_aos(W + w_off, row_bytes, r, s / NSUB), s % NSUB, w, grid);
    global half *o = out + (ulong)get_global_id(1) * cols + s * 32;
    for (int i = 0; i < 32; ++i) vstore_half(w[i], i, o);
}
kernel void dequant_f32(global const uchar *W, ulong w_off, uint cols, uint r0, BUF(float, out), GRIDK GRIDP) {
    GRID_SETUP
    P(float, out);
    const uint s = get_global_id(0), r = r0 + get_global_id(1);
    const ulong row_bytes = (ulong)(cols / QK) * TS;
    float w[32];
    deq32(blk_aos(W + w_off, row_bytes, r, s / NSUB), s % NSUB, w, grid);
    global float *o = out + (ulong)get_global_id(1) * cols + s * 32;
    for (int i = 0; i < 32; ++i) o[i] = w[i];
}
// Gather embedding rows: out[t] = dequant(W[ids[t]])   grid (cols/32, ntok)
kernel void get_rows_f32(global const uchar *W, ulong w_off, uint cols, BUF(const int, ids),
                         BUF(float, out), GRIDK GRIDP) {
    GRID_SETUP
    P(const int, ids); P(float, out);
    const uint s = get_global_id(0), t = get_global_id(1);
    const ulong row_bytes = (ulong)(cols / QK) * TS;
    float w[32];
    deq32(blk_aos(W + w_off, row_bytes, (uint)ids[t], s / NSUB), s % NSUB, w, grid);
    global float *o = out + (ulong)t * cols + s * 32;
    for (int i = 0; i < 32; ++i) o[i] = w[i];
}
