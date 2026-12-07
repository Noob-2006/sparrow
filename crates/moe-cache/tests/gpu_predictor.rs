//! Cross-layer router predictor vs an f64 CPU reference of the qwen4_moe math
//! (grouped RMSNorm*(1+w) -> silu(down/hc) -> sigmoid(up) -> stream mean -> router softmax),
//! plus predictor accuracy on synthetic data where the next layer's router input is known.
use half::bf16;
use moe_api::cuda::set_device;
use moe_api::{DeviceBuffer, ExpertId, ExpertPredictor, Hidden, Routing, Stream};
use moe_cache::cross_layer::top_k_indices;
use moe_cache::trace::Rng;
use moe_cache::{CombinedPredictor, CrossLayerConfig, CrossLayerPredictor, CrossLayerWeights, RoutingObserver, TemporalPredictor};
use std::sync::Mutex;

static GPU: Mutex<()> = Mutex::new(());

const H: usize = 2048;
const HC: usize = 4;
const LR: usize = 256;
const E: usize = 256;
const K: usize = 8;
const EPS: f64 = 1e-6;

struct LayerW {
    router: Vec<bf16>,
    norm: Vec<bf16>,
    down: Vec<bf16>,
    up: Vec<bf16>,
}

fn randn_bf16(rng: &mut Rng, n: usize, std: f64) -> Vec<bf16> {
    (0..n).map(|_| bf16::from_f64(rng.normal() * std)).collect()
}

fn make_layer(rng: &mut Rng) -> LayerW {
    LayerW {
        router: randn_bf16(rng, E * H, 2.5 / (H as f64).sqrt()),
        norm: randn_bf16(rng, HC * H, 0.1),
        down: randn_bf16(rng, LR * HC * H, 2.0 / ((HC * H) as f64).sqrt()),
        up: randn_bf16(rng, HC * H * LR, 2.0 / (LR as f64).sqrt()),
    }
}

fn bytes(v: &[bf16]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 2) }
}

fn gemv(w: &[bf16], x: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    (0..rows).map(|r| (0..cols).map(|c| w[r * cols + c].to_f64() * x[c]).sum()).collect()
}

/// MoE input the layer with weights `w` would compute from hyper state `h` (one token).
fn ref_mixed(w: &LayerW, h: &[bf16]) -> Vec<f64> {
    let mut hn = vec![0f64; HC * H];
    for g in 0..HC {
        let seg = &h[g * H..(g + 1) * H];
        let ms: f64 = seg.iter().map(|v| v.to_f64().powi(2)).sum::<f64>() / H as f64;
        let r = 1.0 / (ms + EPS).sqrt();
        for j in 0..H {
            hn[g * H + j] = seg[j].to_f64() * r * (1.0 + w.norm[g * H + j].to_f64());
        }
    }
    let a: Vec<f64> = gemv(&w.down, &hn, LR, HC * H).into_iter().map(|v| {
        let v = v / HC as f64;
        v / (1.0 + (-v).exp())
    }).collect();
    let gt: Vec<f64> = gemv(&w.up, &a, HC * H, LR).into_iter().map(|v| 1.0 / (1.0 + (-v).exp())).collect();
    (0..H).map(|j| (0..HC).map(|g| gt[g * H + j] * hn[g * H + j]).sum::<f64>() / HC as f64).collect()
}

fn ref_probs(w: &LayerW, x: &[f64]) -> Vec<f64> {
    let l = gemv(&w.router, x, E, H);
    let m = l.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let ex: Vec<f64> = l.iter().map(|v| (v - m).exp()).collect();
    let s: f64 = ex.iter().sum();
    ex.into_iter().map(|v| v / s).collect()
}

fn topk64(p: &[f64], k: usize) -> Vec<usize> {
    let f: Vec<f32> = p.iter().map(|&v| v as f32).collect();
    top_k_indices(&f, k)
}

fn cfg(n_layers: usize, t: usize) -> CrossLayerConfig {
    CrossLayerConfig {
        hidden: H,
        num_experts: E,
        top_k: K,
        hc_count: HC,
        hc_lowrank: LR,
        eps: EPS as f32,
        num_main_layers: n_layers,
        distances: vec![1, 2],
        n_hints: 12,
        conf: vec![0.8, 0.6],
        max_tokens: t,
        hc_max_distance: usize::MAX,
    }
}

fn setup(rng: &mut Rng, n_layers: usize, s: &Stream) -> (Vec<LayerW>, CrossLayerWeights) {
    let ws: Vec<LayerW> = (0..n_layers).map(|_| make_layer(rng)).collect();
    let up = ws
        .iter()
        .map(|w| Some((bytes(&w.router), Some((bytes(&w.norm), bytes(&w.down), bytes(&w.up))))))
        .collect();
    let dw = CrossLayerWeights::upload(up, s).unwrap();
    (ws, dw)
}

fn upload_hidden(v: &[bf16], t: usize, dim: usize, s: &Stream) -> (DeviceBuffer, Hidden) {
    let d = DeviceBuffer::new(v.len() * 2).unwrap();
    d.upload(bytes(v), s).unwrap();
    s.synchronize().unwrap();
    let h = Hidden { ptr: d.ptr(), n_tokens: t, dim };
    (d, h)
}

#[test]
fn gpu_matches_cpu_reference_hc_and_direct_modes() {
    let _g = GPU.lock().unwrap_or_else(|p| p.into_inner());
    set_device(0).unwrap();
    let s = Stream::new().unwrap();
    let mut rng = Rng::new(42);
    let (ws, dw) = setup(&mut rng, 3, &s);
    let t = 4;
    let mut pred = CrossLayerPredictor::new(cfg(3, t), dw).unwrap();
    // hyper state H: 4 streams with different scales
    let hs: Vec<bf16> = (0..t * HC * H).map(|i| bf16::from_f64(rng.normal() * (1.0 + (i / H % HC) as f64))).collect();
    let (_buf, hid) = upload_hidden(&hs, t, HC * H, &s);
    let hints = pred.predict(0, &hid, &s).unwrap();
    assert_eq!(pred.last_probs().len(), 2);
    let mut max_err = 0f64;
    let mut set_mismatch = 0;
    for (tl, probs) in pred.last_probs() {
        for tok in 0..t {
            let r = ref_probs(&ws[*tl], &ref_mixed(&ws[*tl], &hs[tok * HC * H..(tok + 1) * HC * H]));
            let g = &probs[tok * E..(tok + 1) * E];
            for j in 0..E {
                max_err = max_err.max((g[j] as f64 - r[j]).abs() / r[j].max(1e-3));
            }
            let a = topk64(&r, K);
            let b = top_k_indices(g, K);
            set_mismatch += a.iter().filter(|x| !b.contains(x)).count();
        }
    }
    println!("hc mode: max rel err of router probs {max_err:.2e}, top-8 mismatches {set_mismatch}");
    assert!(max_err < 2e-2, "max rel err {max_err}");
    assert!(set_mismatch <= 1);
    assert!(hints.iter().all(|(id, v)| (id.layer == 1 || id.layer == 2) && *v > 0.0 && *v <= 1.0));
    assert_eq!(hints.len(), 24);

    // chained mode (default config): L+2 reuses the L+1 MoE-input estimate with its own router
    let mut c1 = cfg(3, t);
    c1.hc_max_distance = 1;
    let up2 = ws.iter().map(|w| Some((bytes(&w.router), Some((bytes(&w.norm), bytes(&w.down), bytes(&w.up)))))).collect();
    let dw2 = CrossLayerWeights::upload(up2, &s).unwrap();
    let mut chained = CrossLayerPredictor::new(c1, dw2).unwrap();
    chained.predict(0, &hid, &s).unwrap();
    let mut max_err = 0f64;
    for (tl, probs) in chained.last_probs() {
        for tok in 0..t {
            let mixed1 = ref_mixed(&ws[1], &hs[tok * HC * H..(tok + 1) * HC * H]);
            let r = ref_probs(&ws[*tl], &mixed1);
            for j in 0..E {
                max_err = max_err.max((probs[tok * E + j] as f64 - r[j]).abs() / r[j].max(1e-3));
            }
        }
    }
    println!("chained mode: max rel err {max_err:.2e}");
    assert!(max_err < 2e-2);

    // direct mode: x = MoE input (dim 2048) -> router of L+1 / L+2 applied as-is
    let xs: Vec<bf16> = (0..t * H).map(|_| bf16::from_f64(rng.normal())).collect();
    let (_b2, hx) = upload_hidden(&xs, t, H, &s);
    pred.predict(0, &hx, &s).unwrap();
    let mut max_err = 0f64;
    for (tl, probs) in pred.last_probs() {
        for tok in 0..t {
            let x: Vec<f64> = xs[tok * H..(tok + 1) * H].iter().map(|v| v.to_f64()).collect();
            let r = ref_probs(&ws[*tl], &x);
            for j in 0..E {
                max_err = max_err.max((probs[tok * E + j] as f64 - r[j]).abs() / r[j].max(1e-3));
            }
        }
    }
    println!("direct mode: max rel err {max_err:.2e}");
    assert!(max_err < 2e-2);
    // last layer: nothing to predict
    assert!(pred.predict(2, &hx, &s).unwrap().is_empty());
}

#[test]
fn predictor_accuracy_when_next_router_input_is_known() {
    let _g = GPU.lock().unwrap_or_else(|p| p.into_inner());
    set_device(0).unwrap();
    let s = Stream::new().unwrap();
    let mut rng = Rng::new(7);
    let (ws, dw) = setup(&mut rng, 3, &s);
    let mut pred = CrossLayerPredictor::new(cfg(3, 1), dw).unwrap();
    for (noise, min_recall) in [(0.0, 0.99), (0.15, 0.75), (0.4, 0.45)] {
        let mut hit1 = 0usize;
        let trials = 40;
        for _ in 0..trials {
            // H_L and the (unknown to the predictor) H_{L+1} = H_L + noise
            let hl: Vec<f64> = (0..HC * H).map(|_| rng.normal()).collect();
            let hl_b: Vec<bf16> = hl.iter().map(|&v| bf16::from_f64(v)).collect();
            let hn_b: Vec<bf16> = hl.iter().map(|&v| bf16::from_f64(v + noise * rng.normal())).collect();
            let truth = topk64(&ref_probs(&ws[1], &ref_mixed(&ws[1], &hn_b)), K);
            let (_b, hid) = upload_hidden(&hl_b, 1, HC * H, &s);
            let hints = pred.predict(0, &hid, &s).unwrap();
            let mut l1: Vec<(ExpertId, f32)> = hints.into_iter().filter(|(id, _)| id.layer == 1).collect();
            l1.sort_by(|a, b| b.1.total_cmp(&a.1));
            // top-8 by hint value (ties broken by router prob)
            let probs = &pred.last_probs().iter().find(|(l, _)| *l == 1).unwrap().1;
            let pred8 = top_k_indices(probs, K);
            hit1 += truth.iter().filter(|e| pred8.contains(e)).count();
            // calibration: feed the true routing of layer 1
            let r = Routing { n_tokens: 1, top_k: K, ids: truth.iter().map(|&e| e as u16).collect(), weights: vec![0.125; K] };
            pred.observe(1, &r);
            assert!(l1.iter().take(8).all(|(id, _)| pred8.contains(&(id.expert as usize))));
        }
        let recall = hit1 as f64 / (trials * K) as f64;
        println!("noise {noise}: top-8 recall {recall:.3}, calibrated precision[d=1] {:.3}", pred.precision()[0]);
        assert!(recall >= min_recall, "noise {noise}: recall {recall}");
        assert!((pred.precision()[0] as f64 - recall).abs() < 0.2);
    }
}

#[test]
fn combined_predictor_runs_on_gpu() {
    let _g = GPU.lock().unwrap_or_else(|p| p.into_inner());
    set_device(0).unwrap();
    let s = Stream::new().unwrap();
    let mut rng = Rng::new(9);
    let (_ws, dw) = setup(&mut rng, 3, &s);
    let cl = CrossLayerPredictor::new(cfg(3, 1), dw).unwrap();
    let mut temporal = TemporalPredictor::new(3, 2);
    temporal.observe(1, &Routing { n_tokens: 1, top_k: K, ids: (100..108).collect(), weights: vec![0.125; K] });
    let mut comb = CombinedPredictor::new(32).with(cl, 1.0).with(temporal, 0.5);
    let x: Vec<bf16> = (0..H).map(|_| bf16::from_f64(rng.normal())).collect();
    let (_b, hx) = upload_hidden(&x, 1, H, &s);
    let h = comb.predict(0, &hx, &s).unwrap();
    assert!(h.len() > 12 && h.len() <= 32);
    assert!(h.iter().any(|(id, _)| id.layer == 1 && (100..108).contains(&id.expert)));
    assert!(h.windows(2).all(|w| w[0].1 >= w[1].1));
}
