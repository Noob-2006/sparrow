//! moe-vision-bench: preprocessing and vision-encode timings + VRAM.
//!   moe-vision-bench [--model-dir D] [--repeat N] [--cases 448,1024,video16,video16x720p]
use anyhow::Result;
use moe_api::{Stream, VisionEncoder, VisualInput};
use moe_vision::QwenVisionEncoder;
use std::time::Instant;

fn synth(w: usize, h: usize, seed: u32) -> Vec<u8> {
    let mut v = Vec::with_capacity(w * h * 3);
    let mut x = seed.wrapping_mul(2654435761).wrapping_add(12345);
    for y in 0..h {
        for i in 0..w {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            let n = (x & 31) as i32 - 16;
            let r = 128.0 + 100.0 * ((i as f32) / 9.0 + seed as f32).sin() * ((y as f32) / 13.0).cos();
            let g = 255.0 * (i + y) as f32 / (w + h) as f32;
            let b = 128.0 + 120.0 * ((i * y) as f32 / 700.0).sin();
            for c in [r, g, b] {
                v.push((c as i32 + n).clamp(0, 255) as u8);
            }
        }
    }
    v
}

fn stats(v: &mut [f64]) -> (f64, f64) {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (v[0], v[v.len() / 2])
}

fn main() -> Result<()> {
    let mut model_dir = std::env::var("MOE_MODEL_DIR").unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/Qwen4-35B-A3B-FP8").into());
    let mut repeat = 5usize;
    let mut cases: Vec<String> = ["448", "1024", "video16"].iter().map(|s| s.to_string()).collect();
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        match a.as_str() {
            "--model-dir" => model_dir = it.next().unwrap(),
            "--repeat" => repeat = it.next().unwrap().parse()?,
            "--cases" => cases = it.next().unwrap().split(',').map(String::from).collect(),
            _ => anyhow::bail!("usage: moe-vision-bench [--model-dir D] [--repeat N] [--cases 448,1024,video16,video16x720p,WxH,videoNxWxH]"),
        }
    }
    moe_api::cuda::set_device(0)?;
    let s = Stream::new()?;
    let (free0, total) = moe_api::cuda::mem_info()?;
    let mut enc = QwenVisionEncoder::new(&model_dir)?;
    let t = Instant::now();
    enc.load(&s)?;
    let load_s = t.elapsed().as_secs_f64();
    let (free1, _) = moe_api::cuda::mem_info()?;
    let wbytes = enc.tower_mut().unwrap().weight_bytes();
    println!(
        "weights: {:.1} MB (device free {:.2} -> {:.2} GB of {:.2}), load {:.2} s",
        wbytes as f64 / 1e6,
        free0 as f64 / 1e9,
        free1 as f64 / 1e9,
        total as f64 / 1e9,
        load_s
    );
    println!("| input | resized | patches | LLM tokens | preprocess ms (min/med) | GPU encode ms (min/med) | workspace MB |");
    println!("|---|---|---|---|---|---|---|");
    for case in &cases {
        let (w, h, frames) = match case.as_str() {
            "448" => (448, 448, 1),
            "1024" => (1024, 1024, 1),
            "video16" => (448, 448, 16),
            "video16x720p" => (1280, 720, 16),
            other => {
                let p: Vec<usize> = other.trim_start_matches("video").split('x').map(|x| x.parse().unwrap()).collect();
                if p.len() == 3 { (p[1], p[2], p[0]) } else { (p[0], p[1], 1) }
            }
        };
        let input = VisualInput { width: w as u32, height: h as u32, frames: (0..frames).map(|f| synth(w, h, f as u32)).collect() };
        let (mut pre, mut gpu) = (vec![], vec![]);
        let mut info = String::new();
        for r in 0..repeat + 1 {
            let t0 = Instant::now();
            let pp = enc.preprocess(&input)?;
            let tp = t0.elapsed().as_secs_f64() * 1e3;
            let t1 = Instant::now();
            let out = enc.encode_preprocessed(&pp, &s)?;
            let tg = t1.elapsed().as_secs_f64() * 1e3;
            if r == repeat {
                eprintln!("  {case}: {:?}", enc.last);
            }
            if r > 0 {
                pre.push(tp);
                gpu.push(tg);
            }
            info = format!("{}x{} | {} | {}", pp.resized_hw.1, pp.resized_hw.0, pp.n_patches(), out.grid_thw.iter().product::<u32>());
            assert_eq!(enc.num_tokens(w as u32, h as u32, frames), out.grid_thw.iter().product::<u32>() as usize);
        }
        let (p0, p1) = stats(&mut pre);
        let (g0, g1) = stats(&mut gpu);
        let label = if frames > 1 { format!("{frames} frames {w}x{h}") } else { format!("image {w}x{h}") };
        println!(
            "| {label} | {info} | {p0:.1} / {p1:.1} | {g0:.1} / {g1:.1} | {:.0} |",
            enc.tower_mut().unwrap().workspace_bytes() as f64 / 1e6
        );
    }
    let (free2, _) = moe_api::cuda::mem_info()?;
    println!("device free after runs: {:.2} GB (process uses ~{:.2} GB incl. CUDA context)", free2 as f64 / 1e9, (free0 - free2) as f64 / 1e9);
    Ok(())
}
