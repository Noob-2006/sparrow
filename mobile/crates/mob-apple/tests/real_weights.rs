//! MSL kernels on the real UD-Q6_K GGUF weights (zero-copy `WeightRef::from_gguf`), vs an f64 reference on the
//! dequantized rows. Skipped unless `MOB_GGUF` points at the first shard.
#![cfg(mob_host_kernels)]
use mob_apple::host::host_backend;
use mob_core::backend::{ExpertJob, WeightData};
use mob_core::quant::dequant_row;
use mob_core::{Backend, MemKind, QType, WeightRef};
use std::sync::Arc;

fn rng_vec(seed: &mut u64, n: usize) -> Vec<f32> {
    (0..n)
        .map(|_| {
            *seed ^= *seed << 13;
            *seed ^= *seed >> 7;
            *seed ^= *seed << 17;
            (*seed >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
        })
        .collect()
}

fn deq(w: &WeightRef) -> Vec<f32> {
    let v = w.view().unwrap();
    let mut out = vec![0f32; w.shape[0] * w.shape[1]];
    for r in 0..w.shape[0] {
        dequant_row(v.qtype, v.row(r), &mut out[r * w.shape[1]..(r + 1) * w.shape[1]]);
    }
    out
}

fn ref_mv(wd: &[f32], rows: usize, cols: usize, x: &[f32], t: usize) -> Vec<f64> {
    let mut y = vec![0f64; t * rows];
    for ti in 0..t {
        for r in 0..rows {
            y[ti * rows + r] = (0..cols).map(|c| wd[r * cols + c] as f64 * x[ti * cols + c] as f64).sum();
        }
    }
    y
}

fn rel(a: &[f32], b: &[f64]) -> f64 {
    let (mut n, mut d) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        n += (*x as f64 - y).powi(2);
        d += y * y;
    }
    (n / d).sqrt()
}

fn expert(m: &Arc<mob_gguf::GgufModel>, name: &str, e: usize) -> WeightRef {
    let t = m.tensor(name).unwrap();
    let (cols, rows) = (t.dims[0] as usize, t.dims[1] as usize);
    let eb = t.qtype.row_bytes(cols) * rows;
    let all = mob_core::backend::HostBytes::from_gguf(m, name).unwrap();
    WeightRef::host(&format!("{name}[{e}]"), t.qtype, [rows, cols], all.slice(e * eb, eb))
}

#[test]
fn real_gguf_matvec_and_moe() {
    let Some(p) = std::env::var_os("MOB_GGUF") else {
        eprintln!("MOB_GGUF not set: skipped");
        return;
    };
    let mut m = mob_gguf::GgufModel::open(std::path::PathBuf::from(p)).unwrap();
    m.mmap_all().unwrap();
    let m = Arc::new(m);
    let mut be = host_backend();
    let mut seed = 0x1234_5678_9abc_def1u64;
    let names = [
        "blk.0.attn_qkv_gate.weight",
        "blk.0.ssm_out.weight",
        "blk.0.ssm_beta_alpha.weight",
        "blk.0.hc_attn_down_inject.weight",
        "blk.0.hc_attn_up.weight",
        "blk.0.ffn_gate_inp.weight",
        "blk.3.indexer.q_proj.weight",
        "blk.3.attn_q.weight",
        "blk.3.attn_k.weight",
        "blk.20.ffn_gate_shexp.weight",
        "blk.20.ffn_down_shexp.weight",
        "output_hc_down.weight",
    ];
    for name in names {
        let w = WeightRef::from_gguf(&m, name).unwrap();
        assert!(matches!(w.data, WeightData::Host(_)));
        let (rows, cols) = (w.shape[0], w.shape[1]);
        let wd = deq(&w);
        for t in [1usize, 3, 8, 12] {
            let x = rng_vec(&mut seed, t * cols);
            let xb = be.alloc(x.len() * 4, MemKind::Unified).unwrap();
            let yb = be.alloc(t * rows * 4, MemKind::Unified).unwrap();
            be.upload(&xb, 0, bytemuck_f32(&x)).unwrap();
            be.matvec(&w, &xb, &yb, t).unwrap();
            let mut y = vec![0f32; t * rows];
            be.download(&yb, 0, bytemuck_f32_mut(&mut y)).unwrap();
            let r = rel(&y, &ref_mv(&wd, rows, cols, &x, t));
            println!("{name:<36} {:?} [{rows}x{cols}] T={t:<2} rel {r:.2e}", w.qtype);
            assert!(r < if t >= 9 { 2e-3 } else { 1e-5 }, "{name} T={t}: rel {r}");
        }
    }
    // MoE: layer 0 (Q5_K gate/up + Q6_K down) and layer 20 (Q6_K), 2 tokens sharing an expert (MTP verify shape)
    for l in [0usize, 20] {
        let (h, inter) = (2048usize, 512usize);
        let es = [3usize, 77, 3, 200];
        let toks = [0u32, 0, 1, 1];
        let wts = [0.6f32, 0.4, 0.7, 0.3];
        let jobs: Vec<ExpertJob> = (0..4)
            .map(|i| ExpertJob {
                token: toks[i],
                layer: l as u16,
                expert: es[i] as u16,
                weight: wts[i],
                gate: expert(&m, &format!("blk.{l}.ffn_gate_exps.weight"), es[i]),
                up: expert(&m, &format!("blk.{l}.ffn_up_exps.weight"), es[i]),
                down: expert(&m, &format!("blk.{l}.ffn_down_exps.weight"), es[i]),
            })
            .collect();
        let x = rng_vec(&mut seed, 2 * h);
        let mut want = vec![0f64; 2 * h];
        for j in &jobs {
            let (g, u, d) = (deq(&j.gate), deq(&j.up), deq(&j.down));
            let xt = &x[j.token as usize * h..(j.token as usize + 1) * h];
            let gg = ref_mv(&g, inter, h, xt, 1);
            let uu = ref_mv(&u, inter, h, xt, 1);
            let hh: Vec<f32> = gg.iter().zip(&uu).map(|(a, b)| ((a / (1.0 + (-a).exp())) * b) as f32).collect();
            let dd = ref_mv(&d, h, inter, &hh, 1);
            for r in 0..h {
                want[j.token as usize * h + r] += j.weight as f64 * dd[r];
            }
        }
        for batched in [true, false] {
            be.moe_batched = batched;
            let xb = be.alloc(x.len() * 4, MemKind::Unified).unwrap();
            let yb = be.alloc(2 * h * 4, MemKind::Unified).unwrap();
            be.upload(&xb, 0, bytemuck_f32(&x)).unwrap();
            be.upload(&yb, 0, &vec![0u8; 2 * h * 4]).unwrap();
            be.moe_experts(&jobs, &xb, &yb).unwrap();
            let mut y = vec![0f32; 2 * h];
            be.download(&yb, 0, bytemuck_f32_mut(&mut y)).unwrap();
            let r = rel(&y, &want);
            println!(
                "moe layer {l} ({:?}/{:?}) 4 jobs, 2 tokens sharing expert 3, {}: rel {r:.2e}",
                jobs[0].gate.qtype,
                jobs[0].down.qtype,
                if batched { "expert-batched kernels" } else { "per-(token,expert) kernels" }
            );
            assert!(r < 1e-5, "moe layer {l}: rel {r}");
        }
        be.moe_batched = true;
    }
    let _ = QType::F32;
}

fn bytemuck_f32(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}
fn bytemuck_f32_mut(v: &mut [f32]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, v.len() * 4) }
}
