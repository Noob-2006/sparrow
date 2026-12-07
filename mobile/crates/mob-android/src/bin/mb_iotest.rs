//! Flash IO test/bench: correctness of aligned direct expert reads + random-read throughput of the IoPool.
//!   mb-iotest <file> [expert_bytes=1351680] [reads=400]
//! Each "expert" = one random, unaligned offset of `expert_bytes` (UD-IQ3_S gate+up+down ~1.35 MB).
use mob_android::io::*;
use mob_android::testdata::Rng;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).expect("usage: mb-iotest <file> [expert_bytes] [reads]");
    let eb: usize = args.get(2).and_then(|v| v.parse().ok()).unwrap_or(1_351_680);
    let reads: usize = args.get(3).and_then(|v| v.parse().ok()).unwrap_or(400);
    let topo = mob_android::affinity::Topology::detect();
    println!("cpu topology: {}", topo.describe());
    println!("io_uring: {:?}", io_uring_probe());

    let fb = Arc::new(FlashFile::open(Path::new(path), false).unwrap());
    let fd = Arc::new(FlashFile::open(Path::new(path), true).unwrap());
    println!("file {} ({:.1} GB), direct mode available: {}", path, fb.len as f64 / 1e9, fd.direct);

    // 1. correctness: direct aligned-superset read == buffered read
    let mut rng = Rng::new(42);
    let mut slot = AlignedBuf::new(slot_len(eb));
    let mut ok = true;
    for _ in 0..20 {
        let off = rng.u64() % (fb.len - eb as u64);
        let mut want = vec![0u8; eb];
        fb.read_at(off, &mut want).unwrap();
        let head = fd.read_expert(off, eb, slot.as_mut()).unwrap();
        ok &= slot.as_slice()[head..head + eb] == want[..];
    }
    println!("direct read_expert payload == buffered read (20 random unaligned experts): {}", if ok { "ok" } else { "FAIL" });

    // 2. throughput: IoPool, direct, random experts, varying threads/chunk
    println!("{:<8} {:>7} {:>9} {:>10} {:>12}", "mode", "threads", "chunk_KB", "GB/s", "ms/expert");
    for &(direct, threads, chunk) in &[
        (true, 1usize, 4096usize << 10), (true, 4, 256 << 10), (true, 8, 256 << 10), (true, 8, 512 << 10),
        (true, 16, 256 << 10), (false, 8, 256 << 10),
    ] {
        let f = if direct { fd.clone() } else { fb.clone() };
        let pool = IoPool::new(threads, chunk, None);
        let mut slots: Vec<AlignedBuf> = (0..8).map(|_| AlignedBuf::new(slot_len(eb))).collect();
        let mut rng = Rng::new(7 + threads as u64);
        let t0 = Instant::now();
        let mut lat = 0f64;
        let mut i = 0;
        while i < reads {
            // 8 experts in flight (one MoE layer's top-8 misses)
            let mut pend = Vec::new();
            for s in slots.iter_mut() {
                let off = (rng.u64() % (f.len - eb as u64 - 8192)) & !(ALIGN as u64 - 1);
                let len = (eb + ALIGN - 1) / ALIGN * ALIGN;
                let c = unsafe { pool.submit(&f, off, len, s.ptr()) };
                pend.push((Instant::now(), c));
                i += 1;
            }
            for (ts, c) in pend {
                c.wait().unwrap();
                lat += ts.elapsed().as_secs_f64();
            }
        }
        let dt = t0.elapsed().as_secs_f64();
        let bytes = pool.bytes.load(std::sync::atomic::Ordering::Relaxed) as f64;
        println!("{:<8} {:>7} {:>9} {:>10.2} {:>12.2}", if direct { "direct" } else { "buffered" }, threads, chunk >> 10, bytes / dt / 1e9, lat / i as f64 * 1e3);
    }
}
