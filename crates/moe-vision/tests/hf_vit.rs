//! GPU vision tower vs HF Qwen4MoeVisionModel on CPU with the real weights (fixture vit.safetensors,
//! scripts/hf_reference.py `vit`). Hard-failing; needs the checkpoint (MOE_MODEL_DIR or <repo>/models/Qwen4-35B-A3B-FP8).
mod common;
use common::*;
use moe_api::{Stream, VisionEncoder, VisualInput};
use moe_vision::preprocess::f32_to_bf16_bits;
use moe_vision::QwenVisionEncoder;

fn download_bf16(buf: &moe_api::DeviceBuffer, n: usize, s: &Stream) -> Vec<f32> {
    let mut raw = vec![0u8; n * 2];
    buf.download(&mut raw, s).unwrap();
    s.synchronize().unwrap();
    raw.chunks_exact(2).map(|c| half::bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32()).collect()
}

#[test]
fn vision_tower_matches_hf() {
    moe_api::cuda::set_device(0).unwrap();
    let st = fixture("vit.safetensors");
    let s = Stream::new().unwrap();
    let mut enc = QwenVisionEncoder::new(model_dir()).expect("model dir with config.json");
    let t0 = std::time::Instant::now();
    enc.load(&s).expect("loading model.visual.* weights");
    let tower_bytes = enc.tower_mut().unwrap().weight_bytes();
    println!("weights: {:.1} MB on GPU, load {:.2} s", tower_bytes as f64 / 1e6, t0.elapsed().as_secs_f64());
    for name in ["img", "vid"] {
        let (_, pv) = st.f32(&format!("{name}.pv")).unwrap();
        let g = i64s(&st, &format!("{name}.grid"));
        let grid = [g[0], g[1], g[2]];
        let px = f32_to_bf16_bits(&pv);
        // stage check: patch embed + interpolated position embedding
        let (_, emb_ref) = st.f32(&format!("{name}.embed.f32")).unwrap();
        let emb = enc.tower_mut().unwrap().debug_embed(&px, grid, &s).unwrap();
        let e_emb = rel_err(&emb, &emb_ref);
        // full tower
        let out = enc.tower_mut().unwrap().forward(&px, grid, &s).unwrap();
        let n_tok = grid.iter().product::<usize>() / 4;
        let got = download_bf16(&out, n_tok * 2048, &s);
        let (oshape, ref32) = st.f32(&format!("{name}.pooler.f32")).unwrap();
        let (_, ref16) = st.f32(&format!("{name}.pooler.bf16")).unwrap();
        assert_eq!(oshape, vec![n_tok, 2048]);
        let e32 = rel_err(&got, &ref32);
        let e16 = rel_err(&got, &ref16);
        let hf16 = rel_err(&ref16, &ref32);
        println!(
            "{name}: grid {grid:?} -> {n_tok} tokens | embed rel err {e_emb:.2e} | out vs HF f32 {e32:.3e} (max abs {:.3e}) | vs HF bf16 {e16:.3e} | HF bf16 vs HF f32 {hf16:.3e}",
            max_abs(&got, &ref32)
        );
        assert!(e_emb < 5e-3, "{name}: embedding stage rel err {e_emb}");
        assert!(e32 <= 1e-2, "{name}: vision tower rel err vs HF f32 {e32} > 1e-2");
    }
    // end to end through the VisionEncoder trait from raw RGB (our preprocessing)
    let (shape, raw) = u8s(&st, "vid.in");
    let (f, h, w) = (shape[0], shape[1], shape[2]);
    let input = VisualInput { width: w as u32, height: h as u32, frames: raw.chunks_exact(h * w * 3).map(|c| c.to_vec()).collect() };
    assert_eq!(f, 4);
    assert_eq!(enc.num_tokens(w as u32, h as u32, f), 40);
    let ve = enc.encode(&input, &s).unwrap();
    assert_eq!(ve.grid_thw, [2, 4, 5]);
    let got = download_bf16(&ve.embeds, 40 * 2048, &s);
    let (_, ref32) = st.f32("vid.pooler.f32").unwrap();
    let e = rel_err(&got, &ref32);
    println!("encode(VisualInput video) vs HF f32: {e:.3e}; timings {:?}", enc.last);
    assert!(e <= 1e-2);

    // larger image (600x500 -> 608x512, 1216 patches, 19 attention tiles), raw RGB -> encode
    let (shape, raw) = u8s(&st, "big.in");
    let (h, w) = (shape[1], shape[2]);
    let input = VisualInput { width: w as u32, height: h as u32, frames: vec![raw] };
    let ve = enc.encode(&input, &s).unwrap();
    let g = i64s(&st, "big.grid");
    assert_eq!(ve.grid_thw, [g[0] as u32, (g[1] / 2) as u32, (g[2] / 2) as u32]);
    let n = ve.grid_thw.iter().product::<u32>() as usize;
    let got = download_bf16(&ve.embeds, n * 2048, &s);
    let (_, ref32) = st.f32("big.pooler.f32").unwrap();
    let e = rel_err(&got, &ref32);
    println!("encode(VisualInput image 600x500, {n} tokens) vs HF f32: {e:.3e} (max abs {:.3e})", max_abs(&got, &ref32));
    assert!(e <= 1e-2);
    // unload frees the weights; encode reloads on demand
    enc.unload();
    assert!(!enc.is_loaded());
}
