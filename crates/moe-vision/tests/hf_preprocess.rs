//! Preprocessing parity vs the HF processors (fixtures from scripts/hf_reference.py `pre`).
mod common;
use common::*;
use moe_vision::preprocess::{self, smart_resize_image, smart_resize_video};
use moe_vision::ProcessorConfig;

#[test]
fn smart_resize_matches_hf_table() {
    let t: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(data("smart_resize.json")).unwrap()).unwrap();
    let p = ProcessorConfig::default();
    let mut n = 0;
    for c in t["image"].as_array().unwrap() {
        let (h, w) = (c["h"].as_u64().unwrap() as usize, c["w"].as_u64().unwrap() as usize);
        let got = smart_resize_image(h, w, 32, p.image.min_pixels, p.image.max_pixels).ok().map(|(a, b)| vec![a, b]);
        let want: Option<Vec<usize>> = serde_json::from_value(c["out"].clone()).unwrap();
        assert_eq!(got, want, "image {h}x{w}");
        n += 1;
    }
    for c in t["video"].as_array().unwrap() {
        let (f, h, w) = (c["t"].as_u64().unwrap() as usize, c["h"].as_u64().unwrap() as usize, c["w"].as_u64().unwrap() as usize);
        let got = smart_resize_video(f, h, w, 2, 32, p.video.min_pixels, p.video.max_pixels).ok().map(|(a, b)| vec![a, b]);
        let want: Option<Vec<usize>> = serde_json::from_value(c["out"].clone()).unwrap();
        assert_eq!(got, want, "video {f}x{h}x{w}");
        n += 1;
    }
    println!("smart_resize: {n} sizes match HF");
}

#[test]
fn pixels_match_hf_processor() {
    let st = fixture("pre.safetensors");
    let names = ["img_up", "img_down", "img_exact", "img_wide", "img_tall", "vid3", "vid5"];
    let p = ProcessorConfig::default();
    for name in names {
        let (shape, input) = u8s(&st, &format!("{name}.in"));
        let (f, h, w) = (shape[0], shape[1], shape[2]);
        let frames: Vec<Vec<u8>> = input.chunks_exact(h * w * 3).map(|c| c.to_vec()).collect();
        let pp = if f == 1 && !name.starts_with("vid") {
            preprocess::preprocess_image(&frames[0], w, h, &p.image).unwrap()
        } else {
            preprocess::preprocess_video(&frames, w, h, &p.video).unwrap()
        };
        // 1) resized uint8 frames: bit exact
        let (rshape, rs) = u8s(&st, &format!("{name}.resized"));
        assert_eq!((pp.resized_hw.0, pp.resized_hw.1), (rshape[1], rshape[2]), "{name} size");
        let ours: Vec<u8> = pp.resized.concat();
        let ndiff = ours.iter().zip(&rs).filter(|(a, b)| a != b).count();
        let maxd = ours.iter().zip(&rs).map(|(a, b)| (*a as i32 - *b as i32).abs()).max().unwrap_or(0);
        assert_eq!(ndiff, 0, "{name}: {ndiff} resized bytes differ (max diff {maxd})");
        // 2) grid
        let grid = i64s(&st, &format!("{name}.grid"));
        assert_eq!(pp.grid_thw.to_vec(), grid, "{name} grid");
        // 3) pixel values: full fingerprint for all cases, element-wise where stored
        let fp = st.f64(&format!("{name}.pv_sum")).unwrap();
        let (mut s0, mut s1) = (0f64, 0f64);
        for (i, &v) in pp.pixels.iter().enumerate() {
            s0 += v as f64;
            s1 += v as f64 * (i % 9973) as f64;
        }
        assert!((s0 - fp[0]).abs() <= 1e-6 * fp[0].abs().max(1.0) && (s1 - fp[1]).abs() <= 1e-6 * fp[1].abs().max(1.0),
                "{name}: pixel fingerprint ({s0}, {s1}) vs HF ({}, {})", fp[0], fp[1]);
        if st.get(&format!("{name}.pv")).is_some() {
            let (pshape, pv) = st.f32(&format!("{name}.pv")).unwrap();
            assert_eq!(pshape, vec![pp.n_patches(), 1536]);
            let m = max_abs(&pp.pixels, &pv);
            assert!(m <= 1e-6, "{name}: max |pixel diff| {m}");
            println!("{name}: resized exact, {} patches, max |pv - hf| = {m:e}", pp.n_patches());
        } else {
            println!("{name}: resized exact, grid {:?}, fingerprint ok", pp.grid_thw);
        }
    }
}
