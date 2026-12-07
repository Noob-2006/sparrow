//! engram-bench: NVMe + store benchmarks.
//!
//!   engram-bench iops  FILE [--sizes 512,4096] [--qds 1,32,64] [--threads 1,2] [--secs 4] [--buffered]
//!   engram-bench fetch FILE [--cache-mb 1024] [--tokens 2000] [--prefill 4096] [--read-size 4096] [--qd 64] [--io-threads 2]
//!   engram-bench synth FILE --rows N      (write a table file with the real header + N random rows, partial)
use anyhow::{bail, Context, Result};
use moe_api::NgramStore;
use moe_engram::format::TableHeader;
use moe_engram::io::{AlignedBuf, IoEngine, IoOptions};
use moe_engram::synth::Rng;
use moe_engram::{EngramStore, EngramStoreConfig, NgramHashParams};
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

fn list(s: &str) -> Vec<usize> {
    s.split(',').map(|x| x.trim().parse().unwrap()).collect()
}

fn pct(v: &mut [f64], p: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[((v.len() - 1) as f64 * p).round() as usize]
}

#[cfg(windows)]
#[link(name = "ntdll")]
unsafe extern "system" {
    fn NtSetTimerResolution(desired: u32, set: u8, current: *mut u32) -> i32;
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    #[cfg(windows)]
    if let Some(i) = args.iter().position(|a| a == "--timer-res-100ns") {
        let v: u32 = args[i + 1].parse()?;
        let mut cur = 0u32;
        let st = unsafe { NtSetTimerResolution(v, 1, &mut cur) };
        println!("NtSetTimerResolution({v}) -> status {st:#x}, current {cur} x100ns");
    }
    let cmd = args.first().context("subcommand: iops | fetch | synth")?.clone();
    let file: PathBuf = args.get(1).context("FILE")?.into();
    let opt = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    let flag = |k: &str| args.iter().any(|a| a == k);
    match cmd.as_str() {
        "iops" => iops(
            &file,
            &list(&opt("--sizes").unwrap_or("512,4096".into())),
            &list(&opt("--qds").unwrap_or("1,32,64".into())),
            &list(&opt("--threads").unwrap_or("1".into())),
            opt("--secs").map(|s| s.parse().unwrap()).unwrap_or(4.0),
            !flag("--buffered"),
            flag("--poll"),
            opt("--burst").map(|s| s.parse().unwrap()).unwrap_or(0),
            opt("--gap-us").map(|s| s.parse().unwrap()).unwrap_or(0),
        ),
        "fetch" => fetch(
            &file,
            opt("--cache-mb").map(|s| s.parse().unwrap()).unwrap_or(1024),
            opt("--tokens").map(|s| s.parse().unwrap()).unwrap_or(2000),
            opt("--prefill").map(|s| s.parse().unwrap()).unwrap_or(4096),
            opt("--read-size").map(|s| s.parse().unwrap()).unwrap_or(512),
            opt("--qd").map(|s| s.parse().unwrap()).unwrap_or(32),
            opt("--io-threads").map(|s| s.parse().unwrap()).unwrap_or(4),
            !flag("--no-poll"),
        ),
        "synth" => synth(&file, opt("--rows").context("--rows")?.parse()?),
        _ => bail!("unknown subcommand {cmd}"),
    }
}

fn iops(file: &PathBuf, sizes: &[usize], qds: &[usize], threads: &[usize], secs: f64, unbuffered: bool, poll: bool, burst: usize, gap_us: u64) -> Result<()> {
    if burst > 0 {
        println!("burst mode: {burst} reads per batch, {gap_us} us gap; latency columns = whole-batch latency");
    }
    let probe = IoEngine::open(file, IoOptions { read_size: 4096, qd: 1, unbuffered, poll: false })?;
    let len = probe.file_len();
    println!(
        "file {} ({:.2} GB), logical sector {} B, physical sector {} B, unbuffered={unbuffered} poll={poll}",
        file.display(),
        len as f64 / 1e9,
        probe.sector_size(),
        probe.physical_sector_size()
    );
    drop(probe);
    println!("| read size | QD/thread | threads | IOPS | MB/s | lat avg us | p50 us | p99 us | p99.9 us | >500us |");
    println!("|---|---|---|---|---|---|---|---|---|---|");
    for &rs in sizes {
        for &qd in qds {
            for &th in threads {
                let t0 = Instant::now();
                let res: Vec<(u64, Vec<u32>)> = std::thread::scope(|s| {
                    let hs: Vec<_> = (0..th)
                        .map(|t| {
                            s.spawn(move || -> Result<(u64, Vec<u32>)> {
                                let mut eng = IoEngine::open(file, IoOptions { read_size: rs, qd, unbuffered, poll })?;
                                let mut rng = Rng(0x1234 + t as u64 * 7919 + rs as u64 + qd as u64);
                                let units = len / rs as u64;
                                let mut lat = Vec::new();
                                let mut n = 0u64;
                                let batch = if burst > 0 { burst } else { (qd * 64).max(256) };
                                let mut blat = Vec::new();
                                let mut offs = vec![0u64; batch];
                                let st = Instant::now();
                                while st.elapsed().as_secs_f64() < secs {
                                    for o in offs.iter_mut() {
                                        *o = rng.below(units) * rs as u64;
                                    }
                                    let tb = Instant::now();
                                    eng.run(&offs, |_, _| {}, Some(&mut lat))?;
                                    if burst > 0 {
                                        blat.push(tb.elapsed().as_nanos() as u32);
                                        if gap_us > 0 {
                                            let tg = Instant::now();
                                            while tg.elapsed().as_micros() < gap_us as u128 {
                                                std::hint::spin_loop();
                                            }
                                        }
                                    }
                                    n += batch as u64;
                                }
                                Ok((n, if burst > 0 { blat } else { lat }))
                            })
                        })
                        .collect();
                    hs.into_iter().map(|h| h.join().unwrap().unwrap()).collect()
                });
                let el = t0.elapsed().as_secs_f64();
                let n: u64 = res.iter().map(|r| r.0).sum();
                let mut lat: Vec<f64> = res.iter().flat_map(|r| r.1.iter().map(|&x| x as f64 / 1e3)).collect();
                let avg = lat.iter().sum::<f64>() / lat.len() as f64;
                let slow = lat.iter().filter(|&&x| x > 500.0).count() as f64 / lat.len() as f64 * 100.0;
                let (p50, p99, p999) = (pct(&mut lat, 0.5), pct(&mut lat, 0.99), pct(&mut lat, 0.999));
                println!(
                    "| {rs} | {qd} | {th} | {:.0} | {:.0} | {avg:.1} | {p50:.1} | {p99:.1} | {p999:.1} | {slow:.2}% |",
                    n as f64 / el,
                    n as f64 * rs as f64 / el / 1e6
                );
            }
        }
    }
    Ok(())
}

fn random_tokens(rng: &mut Rng, n: usize, vocab: u32) -> Vec<u32> {
    (0..n).map(|_| rng.below(vocab as u64) as u32).collect()
}

fn fetch(file: &PathBuf, cache_mb: usize, tokens: usize, prefill: usize, rs: usize, qd: usize, io_threads: usize, poll: bool) -> Result<()> {
    let mut cfg = EngramStoreConfig::new(file);
    cfg.cache_bytes = cache_mb << 20;
    cfg.read_size = rs;
    cfg.qd = qd;
    cfg.io_threads = io_threads;
    cfg.wrap_absent_rows = true;
    cfg.poll = poll;
    if let Some(i) = std::env::args().position(|a| a == "--io-affinity") {
        let m = std::env::args().nth(i + 1).unwrap();
        cfg.io_affinity = Some(usize::from_str_radix(m.trim_start_matches("0x"), 16)?);
    }
    if let Some(i) = std::env::args().position(|a| a == "--main-affinity") {
        let m = std::env::args().nth(i + 1).unwrap();
        let m = usize::from_str_radix(m.trim_start_matches("0x"), 16)?;
        unsafe {
            windows_sys::Win32::System::Threading::SetThreadAffinityMask(windows_sys::Win32::System::Threading::GetCurrentThread(), m);
        }
    }
    let store = EngramStore::open(cfg)?;
    let hdr = store.header().clone();
    println!(
        "table {}: {} rows ({} stored{}), cache {} MiB, read {} B, QD {} x {} I/O threads, poll={poll}",
        file.display(),
        hdr.n_rows,
        hdr.n_rows_stored,
        if hdr.n_rows_stored < hdr.n_rows { ", rows wrapped into the stored prefix" } else { "" },
        cache_mb,
        rs,
        qd,
        io_threads
    );
    let vocab = 248320u32;
    let mut rng = Rng(99);
    let hist = random_tokens(&mut rng, tokens + 2, vocab);

    // hashing cost
    let t = Instant::now();
    let mut ids = Vec::new();
    for _ in 0..10 {
        ids.clear();
        hdr.hash.row_ids(&hist, 0, hist.len(), &mut ids);
    }
    let hash_ns = t.elapsed().as_nanos() as f64 / (10.0 * hist.len() as f64);
    println!("hashing: {hash_ns:.0} ns/token (16 rows)");

    // decode, cold: fresh random tokens (rows practically never cached: 16 rows/token out of 160M)
    let mut lat = Vec::new();
    let mut sub = Vec::new();
    let s0 = store.stats();
    for p in 2..tokens + 2 {
        let t = Instant::now();
        let pend = store.fetch(&hist[..p + 1], p, 1);
        sub.push(t.elapsed().as_secs_f64() * 1e6);
        let r = pend.wait()?;
        lat.push(t.elapsed().as_secs_f64() * 1e6);
        std::hint::black_box(r);
    }
    let s1 = store.stats();
    let hit = (s1.cache.hits - s0.cache.hits) as f64 / (s1.rows_requested - s0.rows_requested) as f64;
    let avg = lat.iter().sum::<f64>() / lat.len() as f64;
    println!(
        "decode cold (16 rows, hit rate {:.3}%)", hit * 100.0
    );
    println!(
        "  latency: avg {avg:.1} us  p50 {:.1}  p90 {:.1}  p99 {:.1}  max {:.1} us   (fetch() call = hash+probe+submit: p50 {:.1} us)",
        pct(&mut lat, 0.5),
        pct(&mut lat, 0.9),
        pct(&mut lat, 0.99),
        pct(&mut lat, 1.0),
        pct(&mut sub, 0.5)
    );
    // decode warm: populate then repeat
    store.clear_cache();
    for p in 2..tokens + 2 {
        store.fetch(&hist[..p + 1], p, 1).wait()?;
    }
    let s0 = store.stats();
    let mut lat = Vec::new();
    for p in 2..tokens + 2 {
        let t = Instant::now();
        let r = store.fetch(&hist[..p + 1], p, 1).wait()?;
        lat.push(t.elapsed().as_secs_f64() * 1e6);
        std::hint::black_box(r);
    }
    let s1 = store.stats();
    let avg = lat.iter().sum::<f64>() / lat.len() as f64;
    println!(
        "decode warm (all hits, {} extra reads): avg {avg:.2} us  p50 {:.2}  p99 {:.2} us",
        s1.reads_issued - s0.reads_issued,
        pct(&mut lat, 0.5),
        pct(&mut lat, 0.99)
    );
    // decode with prefetch hiding: issue fetch, simulate layer-0 compute, then wait
    // the caller computes (pure user-mode spin) while the 16 reads are in flight, then waits
    for &overlap_us in &[50u64, 100, 200, 500] {
        let hist = random_tokens(&mut rng, tokens + 2, vocab);
        let mut lat = Vec::new();
        for p in 2..(tokens / 2) + 2 {
            let pend = store.fetch(&hist[..p + 1], p, 1);
            let t = Instant::now();
            while t.elapsed().as_micros() < overlap_us as u128 {
                std::hint::spin_loop();
            }
            let t2 = Instant::now();
            pend.wait()?;
            lat.push(t2.elapsed().as_secs_f64() * 1e6);
        }
        let avg = lat.iter().sum::<f64>() / lat.len() as f64;
        println!(
            "decode cold, fetch overlapped with {overlap_us} us of compute: exposed wait avg {avg:.1} us  p90 {:.1}  p99 {:.1} us",
            pct(&mut lat, 0.9),
            pct(&mut lat, 0.99)
        );
    }
    // prefill throughput (cold), single fetch and 512-token chunks
    for &chunk in &[prefill, 512] {
        store.clear_cache();
        let ph = random_tokens(&mut rng, prefill, vocab);
        let s0 = store.stats();
        let t = Instant::now();
        let mut pos = 0;
        let mut pend = Vec::new();
        while pos < prefill {
            let n = chunk.min(prefill - pos);
            pend.push(store.fetch(&ph[..pos + n], pos, n));
            pos += n;
        }
        for p in pend {
            std::hint::black_box(p.wait()?);
        }
        let el = t.elapsed().as_secs_f64();
        let s1 = store.stats();
        let rows = (s1.rows_requested - s0.rows_requested) as f64;
        let reads = (s1.reads_issued - s0.reads_issued) as f64;
        println!(
            "prefill {prefill} tokens in chunks of {chunk} (cold): {:.1} ms  -> {:.0} tokens/s, {:.0} rows/s, {:.0} reads/s ({:.0} MB/s)",
            el * 1e3,
            prefill as f64 / el,
            rows / el,
            reads / el,
            reads * rs as f64 / el / 1e6
        );
    }
    let s = store.stats();
    println!("store stats: {s:?}");
    // cache footprint
    println!("RAM row cache: {} rows capacity ({} MiB data)", s.cache.capacity, s.cache.capacity * 128 >> 20);
    Ok(())
}

fn synth(file: &PathBuf, rows: u64) -> Result<()> {
    let hash = NgramHashParams::qwen4_35b();
    let hdr = TableHeader {
        row_bytes: 128,
        row_elems: 128,
        n_rows: hash.padded_rows,
        n_rows_stored: rows.min(hash.padded_rows),
        scale: 0.005126953125,
        scale_bf16_bits: 0x3ba8,
        parts: 128,
        rows_per_part: hash.padded_rows / 128,
        complete: 1,
        hash,
    };
    let mut f = std::io::BufWriter::with_capacity(16 << 20, std::fs::File::create(file)?);
    f.write_all(&hdr.encode())?;
    let mut rng = Rng(77);
    let mut buf = AlignedBuf::new(16 << 20)?;
    let mut left = hdr.n_rows_stored * 128;
    while left > 0 {
        let n = (left as usize).min(buf.len());
        rng.fill_fp8(&mut buf.as_mut_slice()[..n]);
        f.write_all(&buf.as_slice()[..n])?;
        left -= n as u64;
    }
    f.flush()?;
    let fl = f.get_ref().metadata()?.len();
    f.get_ref().set_len(fl.next_multiple_of(4096))?;
    println!("wrote {} ({} rows, {:.2} GB)", file.display(), hdr.n_rows_stored, fl as f64 / 1e9);
    Ok(())
}
