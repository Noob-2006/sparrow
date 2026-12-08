//! Correctness of repack, CPU backend (INT8 VNNI / AVX2 / FP8-direct) and HybridMoeLayer vs an f32 reference.
//! Tolerance (SPEC rule 8): FP8 GEMV vs f32 reference rel. error <= 2e-2.
use moe_api::cuda::{DeviceBuffer, Stream, set_device};
use moe_api::*;
use moe_cpu::mock::*;
use moe_cpu::repack::{Int8Experts, Int8Layout, unpack_matrix};
use moe_cpu::*;
use std::sync::{Arc, OnceLock};

const H: usize = 2048;
const I: usize = 512;
const TOL: f64 = 2e-2;

fn store() -> Arc<SyntheticExpertStore> {
    static S: OnceLock<Arc<SyntheticExpertStore>> = OnceLock::new();
    S.get_or_init(|| Arc::new(SyntheticExpertStore::new(2, 16, H, I, 42))).clone()
}
fn int8() -> Arc<Int8Experts> {
    static S: OnceLock<Arc<Int8Experts>> = OnceLock::new();
    S.get_or_init(|| Arc::new(Int8Experts::from_store(store().as_ref(), 0).unwrap())).clone()
}
fn rand_x(rng: &mut Rng, n: usize) -> Vec<f32> {
    // round to bf16 so CPU / GPU / reference see identical inputs
    (0..n).map(|_| half::bf16::from_f32(rng.normal()).to_f32()).collect()
}

#[test]
fn repack_error_is_small() {
    let s = store();
    let w = int8();
    let err = &w.error;
    println!(
        "repack INT8 vs FP8-dequant: rel Frobenius {:.5}, worst matrix {:.5}, max |err|/row-block-amax {:.5} over {} matrices",
        err.rel_frobenius(),
        err.worst_matrix_rel,
        err.max_err_rel_amax,
        err.matrices
    );
    assert!(err.rel_frobenius() < 0.01);
    assert!(err.max_err_rel_amax <= 0.5 / 127.0 + 1e-6);
    // unpack and compare explicitly
    let lay = w.layout;
    let id = ExpertId::new(1, 3);
    let e = s.expert_host(id);
    let rec = w.record_slice(id);
    let g_ref = unsafe { moe_cpu::fp8::dequant_matrix(&e.gate) };
    let u_ref = unsafe { moe_cpu::fp8::dequant_matrix(&e.up) };
    let d_ref = unsafe { moe_cpu::fp8::dequant_matrix(&e.down) };
    let g = unpack_matrix(&rec[..lay.gu_bytes], I, H, 2 * lay.chunk_h);
    let u = unpack_matrix(&rec[lay.chunk_h..lay.gu_bytes], I, H, 2 * lay.chunk_h);
    let d = unpack_matrix(&rec[lay.down_off..], H, I, lay.chunk_i);
    for (a, b, n) in [(&g, &g_ref, "gate"), (&u, &u_ref, "up"), (&d, &d_ref, "down")] {
        let r = rel_err(a, b);
        println!("  {n}: rel err {r:.5}");
        assert!(r < 0.01);
    }
    assert_eq!(lay, Int8Layout::new(H, I).unwrap());
    assert_eq!(lay.record, 3_244_032);
}

#[test]
fn repack_file_roundtrip() {
    let s = SyntheticExpertStore::new(2, 3, 256, 128, 7);
    let dir = std::env::temp_dir().join("moe_cpu_test");
    let path = dir.join("experts_roundtrip.i8");
    let rep = repack_store_to_file(&s, &path, 4, |_, _| {}).unwrap();
    assert_eq!(rep.experts, 6);
    let mem = Int8Experts::from_store(&s, 2).unwrap();
    for mmap in [true, false] {
        let f = Int8Experts::open(&path, mmap).unwrap();
        assert_eq!(f.layout, mem.layout);
        assert_eq!((f.n_layers, f.n_experts), (2, 3));
        f.prefault();
        for l in 0..2 {
            for e in 0..3 {
                let id = ExpertId::new(l, e);
                assert!(f.record_slice(id) == mem.record_slice(id), "record {id:?} differs (mmap={mmap})");
            }
        }
        assert!((f.error.rel_frobenius() - rep.error.rel_frobenius()).abs() < 1e-12);
    }
    let _ = std::fs::remove_file(&path);
}

fn check_backend(name: &str, weights: CpuWeights, cfg: CpuBackendConfig) {
    let s = store();
    let be = CpuBackend::new(weights, &cfg).unwrap();
    let info = be.pool_info();
    let mut rng = Rng::new(1234);
    // decode: 1 token x 8 experts; batch: 7 tokens x top-8 of 16 (experts get 1..7 tokens -> NT chunks 4+3 etc.)
    for (layer, t) in [(0usize, 1usize), (1, 7), (0, 13)] {
        let r = random_routing(&mut rng, t, 8, 16);
        let work = routing_to_work(&r);
        let x = rand_x(&mut rng, t * H);
        let got = be.run_blocking(layer, t, &x, &work).unwrap();
        let want = reference_moe(s.as_ref(), layer, t, &x, &work);
        let e = rel_err(&got, &want);
        println!(
            "{name} (threads {} P{}+E{}, vnni {}, pinned {}): layer {layer} T={t} rel err {e:.5}",
            info.n_threads, info.n_p_threads, info.n_e_threads, info.use_vnni, info.pinned
        );
        assert!(e <= TOL, "{name}: rel err {e} > {TOL}");
    }
}

#[test]
fn cpu_int8_vnni_vs_reference() {
    let ci = cpu_info();
    println!("cpu: {ci:?}");
    check_backend("int8-auto", CpuWeights::Int8(int8()), CpuBackendConfig::default());
}

#[test]
fn cpu_int8_avx2_vs_reference() {
    check_backend("int8-avx2", CpuWeights::Int8(int8()), CpuBackendConfig { force_avx2: true, ..Default::default() });
}

#[test]
fn cpu_fp8_direct_vs_reference() {
    check_backend("fp8-direct", CpuWeights::Fp8(store()), CpuBackendConfig::default());
}

#[test]
fn cpu_int8_p_plus_e_vs_reference() {
    check_backend("int8-P+E", CpuWeights::Int8(int8()), CpuBackendConfig { e_threads: -1, ..Default::default() });
}

#[test]
fn cpu_backend_trait_submit() {
    let s = store();
    let be: Arc<dyn CpuExpertBackend> = Arc::new(CpuBackend::new(CpuWeights::Int8(int8()), &CpuBackendConfig::default()).unwrap());
    let mut rng = Rng::new(99);
    let mut pend = Vec::new();
    let mut wants = Vec::new();
    for k in 0..4 {
        let r = random_routing(&mut rng, 2, 8, 16);
        let work = routing_to_work(&r);
        let x = rand_x(&mut rng, 2 * H);
        wants.push(reference_moe(s.as_ref(), k % 2, 2, &x, &work));
        pend.push(be.submit(CpuMoeJob { layer: k % 2, n_tokens: 2, x: x.into(), work }));
    }
    for (p, want) in pend.into_iter().zip(wants) {
        let got = p.wait().unwrap();
        assert!(rel_err(&got, &want) <= TOL);
    }
    // empty work -> zeros
    let p = be.submit(CpuMoeJob { layer: 0, n_tokens: 1, x: vec![1.0; H].into(), work: vec![] });
    assert!(p.wait().unwrap().iter().all(|v| *v == 0.0));
}

// ───────────────────────────── hybrid (GPU) ─────────────────────────────

struct Gpu {
    stream: Stream,
}
fn gpu() -> Gpu {
    set_device(0).unwrap();
    Gpu { stream: Stream::new().unwrap() }
}

fn run_hybrid(
    layer: &mut HybridMoeLayer,
    g: &Gpu,
    layer_idx: usize,
    x: &[f32],
    t: usize,
    routing: &Routing,
) -> Vec<f32> {
    let xb: Vec<u16> = x.iter().map(|v| half::bf16::from_f32(*v).to_bits()).collect();
    let xd = DeviceBuffer::new(xb.len() * 2).unwrap();
    let bytes = unsafe { std::slice::from_raw_parts(xb.as_ptr() as *const u8, xb.len() * 2) };
    xd.upload(bytes, &g.stream).unwrap();
    let out = DeviceBuffer::new(t * H * 4).unwrap();
    let hid = Hidden { ptr: xd.ptr(), n_tokens: t, dim: H };
    layer.forward(layer_idx, &hid, routing, out.ptr(), &g.stream).unwrap();
    let mut o = vec![0u8; t * H * 4];
    out.download(&mut o, &g.stream).unwrap();
    g.stream.synchronize().unwrap();
    o.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn make_layer(policy: MissPolicy, deferral: bool, resident: &[ExpertId], g: &Gpu) -> HybridMoeLayer {
    let s = store();
    let mut cache = MockExpertCache::new(s.clone(), 12);
    cache.preload(resident, &g.stream).unwrap();
    let cpu = Arc::new(CpuBackend::new(CpuWeights::Int8(int8()), &CpuBackendConfig::default()).unwrap());
    HybridMoeLayer::new(Box::new(cache), Arc::new(MockGpuExpertKernels::new(H, I)), cpu, H, HybridConfig { policy, deferral }).unwrap()
}

#[test]
fn hybrid_split_gpu_cpu_vs_reference() {
    let g = gpu();
    let s = store();
    let resident: Vec<ExpertId> = (0..8).map(|e| ExpertId::new(0, e)).chain((4..8).map(|e| ExpertId::new(1, e))).collect();
    let mut layer = make_layer(MissPolicy::Cpu, false, &resident, &g);
    let mut rng = Rng::new(5);
    for (li, t) in [(0usize, 1usize), (1, 3), (0, 5)] {
        let r = random_routing(&mut rng, t, 8, 16);
        let x = rand_x(&mut rng, t * H);
        let got = run_hybrid(&mut layer, &g, li, &x, t, &r);
        let want = reference_moe(s.as_ref(), li, t, &x, &routing_to_work(&r));
        let e = rel_err(&got, &want);
        println!("hybrid(Cpu policy) layer {li} T={t}: rel err {e:.5}  stats {:?}", layer.stats);
        assert!(e <= TOL);
    }
    assert!(layer.stats.gpu_items > 0 && layer.stats.cpu_items > 0, "both paths must be exercised");
    assert_eq!(layer.stats.fetched, 0);
}

#[test]
fn hybrid_all_cpu_and_all_gpu() {
    let g = gpu();
    let s = store();
    let mut rng = Rng::new(6);
    let t = 4;
    let r = random_routing(&mut rng, t, 8, 16);
    let x = rand_x(&mut rng, t * H);
    let want = reference_moe(s.as_ref(), 1, t, &x, &routing_to_work(&r));
    // nothing resident, CPU policy -> everything on the CPU
    let mut l1 = make_layer(MissPolicy::Cpu, false, &[], &g);
    let e1 = rel_err(&run_hybrid(&mut l1, &g, 1, &x, t, &r), &want);
    assert_eq!(l1.stats.gpu_items, 0);
    // nothing resident, FetchNow -> everything fetched and on the GPU (reference kernel)
    let mut l2 = make_layer(MissPolicy::FetchNow, false, &[], &g);
    let e2 = rel_err(&run_hybrid(&mut l2, &g, 1, &x, t, &r), &want);
    assert_eq!(l2.stats.cpu_items, 0);
    assert!(l2.stats.fetched > 0);
    // threshold policy: experts with >=2 tokens fetched
    let mut l3 = make_layer(MissPolicy::FetchIfTokensAtLeast(2), false, &[], &g);
    let e3 = rel_err(&run_hybrid(&mut l3, &g, 1, &x, t, &r), &want);
    println!("all-CPU {e1:.5}  all-GPU(fetch_now) {e2:.5}  threshold {e3:.5}  stats3 {:?}", l3.stats);
    assert!(e1 <= TOL && e2 <= TOL && e3 <= TOL);
    let st = l2.cache().stats();
    assert!(st.misses > 0 && st.bytes_h2d > 0);
}

#[test]
fn hybrid_deferral_moves_cpu_result_to_next_layer() {
    let g = gpu();
    let s = store();
    let mut rng = Rng::new(8);
    let t = 2;
    let r0 = random_routing(&mut rng, t, 8, 16);
    let r1 = random_routing(&mut rng, t, 8, 16);
    let x0 = rand_x(&mut rng, t * H);
    let x1 = rand_x(&mut rng, t * H);
    // no residents: all CPU. With deferral, layer 0 output is empty, layer 1 output = CPU(layer0) + CPU(layer1 deferred? no)
    let mut l = make_layer(MissPolicy::Cpu, true, &[], &g);
    let o0 = run_hybrid(&mut l, &g, 0, &x0, t, &r0);
    assert!(o0.iter().all(|v| *v == 0.0), "deferred result must not appear in its own layer");
    let o1 = run_hybrid(&mut l, &g, 1, &x1, t, &r1);
    let want0 = reference_moe(s.as_ref(), 0, t, &x0, &routing_to_work(&r0));
    let e = rel_err(&o1, &want0);
    println!("deferral: layer1 output vs layer0 CPU result rel err {e:.5}");
    assert!(e <= TOL);
    // flush the layer-1 result
    let out = DeviceBuffer::new(t * H * 4).unwrap();
    out.zero(&g.stream).unwrap();
    l.flush_deferred(out.ptr(), &g.stream).unwrap();
    let mut o = vec![0u8; t * H * 4];
    out.download(&mut o, &g.stream).unwrap();
    g.stream.synchronize().unwrap();
    let of: Vec<f32> = o.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    let want1 = reference_moe(s.as_ref(), 1, t, &x1, &routing_to_work(&r1));
    assert!(rel_err(&of, &want1) <= TOL);
}

#[test]
fn mock_gpu_kernel_vs_reference() {
    // the reference CUDA kernel itself (used as GpuExpertKernels mock) must match the f32 reference
    let g = gpu();
    let s = store();
    let mut layer = make_layer(MissPolicy::FetchNow, false, &[], &g);
    let mut rng = Rng::new(77);
    let r = random_routing(&mut rng, 3, 8, 16);
    let x = rand_x(&mut rng, 3 * H);
    let got = run_hybrid(&mut layer, &g, 0, &x, 3, &r);
    let want = reference_moe(s.as_ref(), 0, 3, &x, &routing_to_work(&r));
    let e = rel_err(&got, &want);
    println!("mock GPU kernel rel err {e:.2e}");
    assert!(e < 1e-4);
}

#[test]
fn int8_activation_quant_breakdown() {
    // error contribution of weight repack vs activation quantization (x and h), on the same work
    let s = store();
    let mut rng = Rng::new(4321);
    let t = 6;
    let r = random_routing(&mut rng, t, 8, 16);
    let work = routing_to_work(&r);
    let x = rand_x(&mut rng, t * H);
    let want = reference_moe(s.as_ref(), 0, t, &x, &work);
    let fp8 = CpuBackend::new(CpuWeights::Fp8(s.clone()), &CpuBackendConfig::default()).unwrap();
    let e_fp8 = rel_err(&fp8.run_blocking(0, t, &x, &work).unwrap(), &want);
    println!("fp8-direct (f32 activations, GPU bf16 rounding points): {e_fp8:.5}");
    // round 4: h and the expert output are rounded to bf16 like the GPU kernels (vs this f32 reference)
    assert!(e_fp8 < 6e-3);
    for (xr, hr) in [(false, false), (false, true), (true, false), (true, true)] {
        let be = CpuBackend::new(CpuWeights::Int8(int8()), &CpuBackendConfig { x_residual: xr, h_residual: hr, ..Default::default() }).unwrap();
        let e = rel_err(&be.run_blocking(0, t, &x, &work).unwrap(), &want);
        println!("int8 x_residual={xr} h_residual={hr}: rel err {e:.5}");
    }
}

#[test]
fn checkpoint_store_reads_safetensors() {
    // synthetic experts written with the real checkpoint tensor names (2 decoder layers + 1 MTP layer)
    let s = SyntheticExpertStore::new(3, 4, 256, 128, 21);
    let dir = std::env::temp_dir().join("moe_cpu_test_ckpt");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    moe_cpu::checkpoint::write_experts_safetensors(&s, 2, dir.join("model-00001-of-00001.safetensors")).unwrap();
    let c = moe_cpu::checkpoint::CheckpointExpertStore::open(&dir, 2).unwrap();
    assert_eq!((c.num_moe_layers(), c.num_experts()), (3, 4));
    assert_eq!(c.layout(), s.layout());
    let mut a = vec![0u8; s.layout().total];
    let mut b = vec![0u8; s.layout().total];
    for l in 0..3 {
        for e in 0..4 {
            let id = ExpertId::new(l, e);
            s.pack_expert(id, &mut a);
            c.pack_expert(id, &mut b);
            assert!(a == b, "{id:?} differs");
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}
