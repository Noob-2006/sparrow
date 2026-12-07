//! QNN/HTP tests.
//!   mb-qnntest repack <tensor_dir>   quality of the HTP weight repacks (f16 / w8 per-channel / w4 block) on real
//!                                    GGUF tensors (dir with meta.txt: "name qtype rows cols file" per line)
//!   mb-qnntest run [tensor_dir]      load the QNN HTP backend (QNN_SDK_ROOT / QNN_BACKEND_LIB; on x86 this is the
//!                                    HTP emulator) and check prefill FullyConnected parity vs the CPU reference
use mob_android::qnn::repack::*;
use mob_android::testdata::*;
use mob_core::backend::{HostBytes, WeightRef};
use mob_core::quant::QType;

fn qtype(s: &str) -> QType {
    QType::ALL.iter().copied().find(|q| format!("{q:?}") == s).unwrap_or_else(|| panic!("qtype {s}"))
}

fn load_dir(dir: &str) -> Vec<(String, QType, usize, usize, Vec<u8>)> {
    let meta = std::fs::read_to_string(format!("{dir}/meta.txt")).expect("meta.txt");
    meta.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let p: Vec<&str> = l.split_whitespace().collect();
            let (qt, rows, cols) = (qtype(p[1]), p[2].parse().unwrap(), p[3].parse().unwrap());
            let data = std::fs::read(format!("{dir}/{}", p[4])).unwrap();
            (p[0].to_string(), qt, rows, cols, data)
        })
        .collect()
}

fn repack_report(dir: &str) {
    println!("{:<34} {:<8} {:>11} | {:>9} {:>9} | {:>9} {:>9} | {:>9} {:>9} | bytes GGUF/f16/w8/w4", "tensor", "qtype", "shape",
        "f16 w", "f16 y", "w8 w", "w8 y", "w4b w", "w4b y");
    for (name, qt, rows, cols, data) in load_dir(dir) {
        let rows = rows.min(4096); // cap work
        let wf = dequant(qt, rows, cols, &data[..qt.row_bytes(cols) * rows]);
        let x = random_f32(cols, 99, 1.0);
        let f16w: Vec<f32> = wf.iter().map(|v| half::f16::from_f32(*v).to_f32()).collect();
        let e16 = measure(&wf, &f16w, rows, cols, &x);
        let w8 = to_w8(&wf, rows, cols);
        let e8 = measure(&wf, &w8.dequant(), rows, cols, &x);
        let (e4, b4) = if cols % 32 == 0 {
            let w4 = to_w4_block(&wf, rows, cols);
            (Some(measure(&wf, &w4.dequant(), rows, cols, &x)), w4.bytes())
        } else {
            (None, 0)
        };
        println!("{:<34} {:<8} {:>5}x{:<5} | {:>9.2e} {:>9.2e} | {:>9.2e} {:>9.2e} | {:>9} {:>9} | {:.2}/{:.2}/{:.2}/{:.2} MB",
            name, format!("{qt:?}"), rows, cols, e16.weight_rel_rms, e16.out_rel_rms, e8.weight_rel_rms, e8.out_rel_rms,
            e4.as_ref().map(|e| format!("{:.2e}", e.weight_rel_rms)).unwrap_or("-".into()),
            e4.as_ref().map(|e| format!("{:.2e}", e.out_rel_rms)).unwrap_or("-".into()),
            (qt.row_bytes(cols) * rows) as f64 / 1e6, (rows * cols * 2) as f64 / 1e6, w8.bytes() as f64 / 1e6, b4 as f64 / 1e6);
    }
    println!("(rel RMS error vs the dequantised GGUF weight; 'y' = error of W.x for a random x. GGUF quantisation itself is the baseline.)");
}

fn run(dir: Option<&str>) {
    let be = match mob_android::qnn::backend::QnnBackend::new() {
        Ok(b) => b,
        Err(e) => {
            println!("QNN backend unavailable: {e}");
            std::process::exit(2);
        }
    };
    println!("QNN backend: {} ({}) mode={:?}", be.api_version(), be.lib_path, be.mode);
    let mut cases: Vec<(String, QType, usize, usize, Vec<u8>)> = vec![
        ("random Q6_K".into(), QType::Q6_K, 256, 512, random_weight(QType::Q6_K, 256, 512, 1)),
        ("random IQ3_S".into(), QType::IQ3_S, 128, 1024, random_weight(QType::IQ3_S, 128, 1024, 2)),
        ("random Q8_0".into(), QType::Q8_0, 64, 256, random_weight(QType::Q8_0, 64, 256, 3)),
    ];
    if let Some(d) = dir {
        for (n, qt, rows, cols, data) in load_dir(d) {
            if ["blk.3.ffn_gate_shexp.weight", "blk.4.ssm_out.weight"].contains(&n.as_str()) {
                let rows = rows.min(1024);
                cases.push((format!("real {n}"), qt, rows, cols, data[..qt.row_bytes(cols) * rows].to_vec()));
            }
        }
    }
    let mut fails = 0;
    for (name, qt, rows, cols, data) in cases {
        for nt in [40usize, 64] {
            let x = random_f32(nt * cols, 5, 1.0);
            // W8 mode: check the HTP result against the same w8-requantised weight on the CPU (HTP correctness);
            // the requantisation loss itself is reported by `repack`.
            let want = if be.mode == mob_android::qnn::backend::WeightMode::W8 {
                let wf = dequant(qt, rows, cols, &data);
                let w8 = to_w8(&wf, rows, cols).dequant();
                let mut y = vec![0f32; nt * rows];
                for t in 0..nt { for r in 0..rows {
                    y[t * rows + r] = (0..cols).map(|c| w8[r * cols + c] as f64 * x[t * cols + c] as f64).sum::<f64>() as f32;
                }}
                y
            } else {
                ref_matvec(qt, &data, rows, cols, &x, nt)
            };
            let w = WeightRef::host("w", qt, [rows, cols], HostBytes::from_vec(data.clone()));
            let mut y = vec![0f32; nt * rows];
            let t0 = std::time::Instant::now();
            match be.matvec_host(&w, &x, &mut y, nt) {
                Ok(()) => {
                    let e = rel_err(&y, &want);
                    // fp16 activations/weights/accumulation-output: ~1e-3 relative
                    let tol = 5e-3;
                    let ok = e < tol;
                    if !ok { fails += 1; }
                    println!("  {:<40} {:>5}x{:<5} ntok={:<3} rel_err {:.2e} {} ({:.0} ms incl. build)", name, rows, cols, nt, e, if ok { "ok" } else { "FAIL" }, t0.elapsed().as_secs_f64() * 1e3);
                }
                Err(e) => {
                    fails += 1;
                    println!("  {name} ntok={nt}: {e}");
                }
            }
        }
    }
    println!("graph finalize total: {:.0} ms", *be.finalize_ms.lock().unwrap());
    println!("RESULT: {}", if fails == 0 { "all ok" } else { "FAILURES" });
    std::process::exit(if fails == 0 { 0 } else { 1 });
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    match a.get(1).map(|s| s.as_str()) {
        Some("repack") => repack_report(a.get(2).expect("tensor dir")),
        Some("run") => run(a.get(2).map(|s| s.as_str())),
        _ => eprintln!("usage: mb-qnntest repack <dir> | run [dir]"),
    }
}
