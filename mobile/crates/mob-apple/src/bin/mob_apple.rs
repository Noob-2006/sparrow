//! `mob-apple` — diagnostics CLI of the Apple backend.
//!   mob-apple info                 backend, kernels, device facts (Metal on macOS, MSL-on-CPU elsewhere)
//!   mob-apple plan [ctx] [kv]      unified-memory plan for the M5 16 GB (kv = f16|fp8|int4)
//!   mob-apple msl [--mpp]          print the single-file MSL source (what newLibraryWithSource compiles)
//!   mob-apple ssd <file> [block_kb] [threads]   random-read benchmark (F_NOCACHE on macOS)
use mob_apple::mem_plan::{KvDtype, MemPlan};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(|s| s.as_str()).unwrap_or("info") {
        "plan" => {
            let ctx = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(262_144);
            let kv = match args.get(3).map(|s| s.as_str()) {
                Some("f16") => KvDtype::F16,
                Some("int4") => KvDtype::Int4,
                _ => KvDtype::Fp8,
            };
            let wl = std::env::var("MOB_WIRED_LIMIT_MB").ok().and_then(|s| s.parse::<u64>().ok()).map(|mb| mb << 20);
            print!("{}", MemPlan::m5_16gb(ctx, kv, true, wl).report());
        }
        "msl" => print!("{}", mob_apple::kernels::msl_source(args.iter().any(|a| a == "--mpp"))),
        "ssd" => {
            let p = std::path::PathBuf::from(args.get(2).expect("file"));
            let kb: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(1024);
            let th: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(8);
            let (gbs, lat) = mob_apple::io::bench_random_reads(&p, kb * 1024, th, 256, true).expect("bench");
            println!("random {kb} KiB reads, {th} in flight: {gbs:.2} GB/s, {lat:.0} us per read");
        }
        _ => info(),
    }
}

fn info() {
    println!("mob-apple (agent MC) kernels: {}", mob_apple::kernels::KERNELS.len());
    #[cfg(target_os = "macos")]
    match mob_apple::metal::MetalDispatcher::new(None) {
        Ok(d) => println!("{}", d.describe()),
        Err(e) => println!("Metal unavailable: {e}"),
    }
    #[cfg(mob_host_kernels)]
    println!("host shim: {} kernels, {} worker threads", mob_apple::host::HostDispatcher::kernel_names().len(), mob_apple::host::HostDispatcher::workers());
}
