//! Real-checkpoint spot checks that touch only a few MB (never loads the full model): layer-0 expert-0 FP8
//! weights + weight_scale_inv from the downloaded shards, run through the GPU FP8 GEMV vs a CPU dequant reference.
mod common;
use common::*;
use moe_core::gpu::{self, DenseFormat, DevLinear};
use moe_core::SafeTensorsDir;
use std::path::PathBuf;

fn model_dir() -> String {
    std::env::var("MOE_MODEL_DIR").unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/Qwen4-35B-A3B-FP8").into())
}

#[test]
fn real_layer0_expert0_fp8_gemv() {
    let dir = PathBuf::from(model_dir());
    let shards: Vec<PathBuf> = ["model-00011-of-00033.safetensors", "model-00012-of-00033.safetensors"].iter().map(|f| dir.join(f)).collect();
    if !shards.iter().all(|p| p.exists()) || !dir.join("config.json").exists() {
        eprintln!("real shards 11/12 not present; skipping");
        return;
    }
    let cfg = moe_api::ModelConfig::load(dir.join("config.json")).unwrap();
    let ws = match SafeTensorsDir::open_files(dir.clone(), shards, cfg) {
        Ok(w) => w,
        Err(e) => {
            eprintln!("shards not readable yet ({e}); skipping");
            return;
        }
    };
    let s = setup();
    let mut rng = Rng::new(3);
    for w in ["gate_proj", "up_proj", "down_proj"] {
        let name = format!("model.language_model.layers.0.mlp.experts.0.{w}.weight");
        let info = ws.info(&name).unwrap_or_else(|| panic!("{name} missing")).clone();
        let (rows, cols) = (info.shape[0], info.shape[1]);
        let q = ws.bytes(&name).unwrap();
        let sc: Vec<f32> = ws.bytes(&format!("{name}_scale_inv")).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        assert_eq!(sc.len(), rows.div_ceil(128) * cols.div_ceil(128));
        assert!(sc.iter().all(|v| v.is_finite() && *v > 0.0));
        let wf = moe_core::fp8::dequantize_block(q, &sc, rows, cols);
        let rms = (wf.iter().map(|v| v * v).sum::<f32>() / wf.len() as f32).sqrt();
        let lin = DevLinear::load(&ws, &name, DenseFormat::Fp8, &s).unwrap();
        assert!(lin.is_fp8());
        for t in [1usize, 3, 40] {
            let x = rbf_vec(&rng.vec(t * cols, 1.0));
            let xd = up_bf16(&x, &s);
            let y = zeros(t * rows * 4, &s);
            gpu::linear(&lin.lin(), xd.ptr(), cols, y.ptr(), rows, t, false, &s).unwrap();
            let got = down_f32(y.ptr(), t * rows, &s);
            let want = matmul_ref(&wf, rows, cols, &x, t);
            let e = rel_err(&got, &want);
            println!("real L0 E0 {w} [{rows}x{cols}] weight rms {rms:.4e}, T={t}: rel err {e:.2e}");
            assert!(e < 1e-2, "{w} T={t}: {e}");
        }
    }
}
