//! Kernel tests: (1) scalar dequant vs gguf-py's numpy reference (random blocks, tests/data),
//! (2) scalar integer dot vs f64 dot of dequantized operands, (3) SIMD dot (AVX2 / NEON) vs scalar dot.
use mob_gguf::quants::{self, dequant_row, vec_dot_scalar, Isa, QAct};
use mob_gguf::QType;

const TYPES: &[&str] = &[
    "Q8_0", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "IQ4_NL", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS",
    "IQ3_S", "IQ1_S", "IQ4_XS",
];

fn data(name: &str) -> (Vec<u8>, Vec<f32>) {
    let d = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data");
    let q = std::fs::read(d.join(format!("{name}.q"))).unwrap();
    let f = std::fs::read(d.join(format!("{name}.f32"))).unwrap();
    let f = f.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    (q, f)
}

struct Rng(u64);
impl Rng {
    fn f(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as f32
    }
}

#[test]
fn dequant_matches_gguf_py() {
    let mut report = String::new();
    for name in TYPES {
        let qt = QType::from_name(name).unwrap();
        let (q, r) = data(name);
        let mut y = vec![0.0f32; r.len()];
        dequant_row(qt, &q, &mut y);
        let mut exact = 0;
        let mut maxd = 0.0f32;
        let scale = r.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-30);
        for (a, b) in y.iter().zip(&r) {
            if a.to_bits() == b.to_bits() {
                exact += 1;
            }
            maxd = maxd.max((a - b).abs());
        }
        report += &format!("{name:8} exact {exact}/{} max|diff|/max|ref| {:.2e}\n", r.len(), maxd / scale);
        assert!(maxd / scale < 1e-6, "{name}: dequant mismatch {maxd} (scale {scale})");
    }
    println!("{report}");
}

fn act_for(qt: QType, x: &[f32]) -> QAct {
    QAct::quantize(qt.vec_dot_type(), x)
}

fn deq_act(a: &QAct, n: usize) -> Vec<f32> {
    match a {
        QAct::F32(v) => v.clone(),
        QAct::Q8K(b) => {
            let mut o = Vec::with_capacity(n);
            for blk in b {
                o.extend(blk.qs.iter().map(|&q| q as f32 * blk.d));
            }
            o
        }
        QAct::Q80(b) => {
            let mut o = Vec::with_capacity(n);
            for blk in b {
                let d = half::f16::from_bits(blk.d).to_f32();
                o.extend(blk.qs.iter().map(|&q| q as f32 * d));
            }
            o
        }
    }
}

#[test]
fn scalar_dot_matches_dequant_dot() {
    let mut rng = Rng(0x9E3779B97F4A7C15);
    let mut report = String::new();
    for name in TYPES {
        let qt = QType::from_name(name).unwrap();
        let (q, r) = data(name);
        let n = r.len();
        let x: Vec<f32> = (0..n).map(|_| rng.f()).collect();
        let a = act_for(qt, &x);
        let xa = deq_act(&a, n);
        let refd: f64 = r.iter().zip(&xa).map(|(w, v)| *w as f64 * *v as f64).sum();
        let mag: f64 = r.iter().zip(&xa).map(|(w, v)| (*w as f64 * *v as f64).abs()).sum();
        let got = vec_dot_scalar(qt, n, &q, &a) as f64;
        let rel = (got - refd).abs() / mag.max(1e-30);
        report += &format!("{name:8} dot {got:+.6e} ref {refd:+.6e} |err|/Σ|wx| {rel:.2e}\n");
        assert!(rel < 2e-6, "{name}: scalar dot {got} vs {refd} (rel {rel})");
    }
    println!("{report}");
}

fn simd_vs_scalar(isa: Isa) {
    let mut rng = Rng(12345);
    let mut report = String::new();
    let mut n_simd = 0;
    for name in TYPES {
        let qt = QType::from_name(name).unwrap();
        let (q, r) = data(name);
        let n = r.len();
        for trial in 0..3 {
            let x: Vec<f32> = (0..n).map(|_| rng.f() * if trial == 2 { 30.0 } else { 1.0 }).collect();
            let a = act_for(qt, &x);
            let s = vec_dot_scalar(qt, n, &q, &a);
            let f = quants::dot_fn(qt, isa);
            let v = f(n, &q, &a);
            let xa = deq_act(&a, n);
            let mag: f64 = r.iter().zip(&xa).map(|(w, v)| (*w as f64 * *v as f64).abs()).sum();
            let rel = (s as f64 - v as f64).abs() / mag.max(1e-30);
            if trial == 0 {
                report += &format!("{name:8} {:?} simd={} scalar {s:+.6e} simd {v:+.6e} rel {rel:.2e}\n", isa, quants::has_simd(qt, isa));
            }
            assert!(rel < 1e-5, "{name} {isa:?}: simd {v} vs scalar {s} (rel {rel})");
        }
        if quants::has_simd(qt, isa) {
            n_simd += 1;
        }
    }
    // F32 / BF16 / F16 rows
    for qt in [QType::F32, QType::F16, QType::BF16] {
        let n = 4096 + 32;
        let w: Vec<f32> = (0..n).map(|_| rng.f()).collect();
        let bytes: Vec<u8> = match qt {
            QType::F32 => w.iter().flat_map(|v| v.to_le_bytes()).collect(),
            QType::F16 => w.iter().flat_map(|v| half::f16::from_f32(*v).to_bits().to_le_bytes()).collect(),
            _ => w.iter().flat_map(|v| half::bf16::from_f32(*v).to_bits().to_le_bytes()).collect(),
        };
        let x: Vec<f32> = (0..n).map(|_| rng.f()).collect();
        let a = act_for(qt, &x);
        let s = vec_dot_scalar(qt, n, &bytes, &a);
        let v = quants::dot_fn(qt, isa)(n, &bytes, &a);
        let rel = ((s - v) as f64).abs() / n as f64;
        report += &format!("{qt:8} {isa:?} simd={} scalar {s:+.6e} simd {v:+.6e}\n", quants::has_simd(qt, isa));
        assert!(rel < 1e-6, "{qt}: {v} vs {s}");
    }
    println!("{report}SIMD kernels: {n_simd}/{}", TYPES.len());
}

#[test]
fn simd_matches_scalar() {
    let isa = quants::best_isa();
    println!("best isa: {isa:?}");
    simd_vs_scalar(isa);
    #[cfg(target_arch = "aarch64")]
    {
        // also exercise the lower NEON tiers
        simd_vs_scalar(Isa::Neon);
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            simd_vs_scalar(Isa::NeonDotprod);
        }
    }
}

#[test]
fn q8k_quantizer_reference_values() {
    // amax element maps to -127 * sign convention of ggml (iscale = -127/max)
    let mut x = vec![0.0f32; 256];
    x[3] = 2.0;
    x[7] = -1.0;
    x[9] = 0.5;
    let a = QAct::quantize(QType::Q8_K, &x);
    if let QAct::Q8K(b) = a {
        assert_eq!(b[0].qs[3], -127);
        assert_eq!(b[0].qs[7], 64); // nearest_int(63.5) = 64 (round half to even)
        assert_eq!(b[0].qs[9], -32);
        assert!((b[0].d - (-2.0 / 127.0)).abs() < 1e-9);
        assert_eq!(b[0].bsums[0], -127 + 64 - 32);
    } else {
        panic!()
    }
}

/// Multi-activation kernels must be bit-identical to the single-row kernel for every T in 1..=9.
fn multi_vs_single(isa: Isa) -> usize {
    let mut rng = Rng(777);
    let mut n_multi = 0;
    let mut cases: Vec<(QType, Vec<u8>, usize)> = Vec::new();
    for name in TYPES {
        let qt = QType::from_name(name).unwrap();
        let (q, r) = data(name);
        cases.push((qt, q, r.len()));
    }
    for qt in [QType::F32, QType::F16, QType::BF16] {
        let n = 4096 + 32;
        let w: Vec<f32> = (0..n).map(|_| rng.f()).collect();
        let bytes: Vec<u8> = match qt {
            QType::F32 => w.iter().flat_map(|v| v.to_le_bytes()).collect(),
            QType::F16 => w.iter().flat_map(|v| half::f16::from_f32(*v).to_bits().to_le_bytes()).collect(),
            _ => w.iter().flat_map(|v| half::bf16::from_f32(*v).to_bits().to_le_bytes()).collect(),
        };
        cases.push((qt, bytes, n));
    }
    for (qt, q, n) in cases {
        let Some(m) = quants::dot_multi_fn(qt, isa) else { continue };
        n_multi += 1;
        let single = quants::dot_fn(qt, isa);
        for t in 1..=9 {
            let acts: Vec<QAct> = (0..t).map(|_| act_for(qt, &(0..n).map(|_| rng.f()).collect::<Vec<_>>())).collect();
            let mut out = vec![0.0f32; t];
            m(n, &q, &acts, &mut out);
            for (i, a) in acts.iter().enumerate() {
                let s = single(n, &q, a);
                assert_eq!(out[i].to_bits(), s.to_bits(), "{qt:?} {isa:?} T={t} row {i}: multi {} vs single {s}", out[i]);
            }
        }
    }
    n_multi
}

#[test]
fn multi_matches_single() {
    let isa = quants::best_isa();
    let n = multi_vs_single(isa);
    println!("{isa:?}: {n} multi-activation kernels bit-identical to single-row");
    #[cfg(target_arch = "aarch64")]
    {
        multi_vs_single(Isa::Neon);
    }
}
