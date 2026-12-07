//! Export -> NVMe file -> EngramStore::fetch equals the dequantized reference rows (synthetic checkpoint with the
//! real tensor names/dtypes), cache behaviour, prefetch, partial tables.
use half::bf16;
use moe_api::NgramStore;
use moe_engram::export::{export_from_dir, ExportOptions};
use moe_engram::synth::{fast_dir, small_params, write_checkpoint, Rng};
use moe_engram::{EngramStore, EngramStoreConfig, NgramHashParams};
use std::path::{Path, PathBuf};

const ROW: usize = 128;
const SCALE_BITS: u16 = 0x3ba8; // the real checkpoint's weight_scale (0.005126953125)

/// Independent oracle dequant: decode E4M3 by bit manipulation into f32 bits, multiply, round to bf16.
fn oracle_dequant(b: u8) -> bf16 {
    let s = (b as u32 >> 7) << 31;
    let e = (b >> 3) & 0xF;
    let m = (b & 7) as u32;
    let f = if e == 0 {
        (m as f32) * (1.0 / 512.0) // m/8 * 2^-6
    } else {
        f32::from_bits(((e as u32 + 127 - 7) << 23) | (m << 20))
    };
    let f = f32::from_bits(f.to_bits() | s);
    bf16::from_f32(f * bf16::from_bits(SCALE_BITS).to_f32())
}

fn oracle_rows(p: &NgramHashParams, table: &[u8], hist: &[u32], pos0: usize, n: usize) -> Vec<bf16> {
    let mut ids = vec![];
    p.row_ids(hist, pos0, n, &mut ids);
    ids.iter().flat_map(|&r| table[r as usize * ROW..(r as usize + 1) * ROW].iter().map(|&b| oracle_dequant(b))).collect()
}

struct Fixture {
    dir: PathBuf,
    file: PathBuf,
    p: NgramHashParams,
    table: Vec<u8>,
    vocab: u32,
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn fixture(name: &str, vocab_base: u64, parts: usize, max_parts: Option<usize>) -> Fixture {
    let dir = fast_dir().join(format!("m4_test_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let vocab = 5000u32;
    let p = small_params(vocab as usize, vocab_base, vocab - 7);
    let table = write_checkpoint(&dir.join("ckpt"), &p, parts, ROW, SCALE_BITS, 3, 42).unwrap();
    let file = dir.join("table.engram");
    let hdr = export_from_dir(
        &dir.join("ckpt"),
        &ExportOptions { out: file.clone(), hash: p.clone(), max_parts, chunk_bytes: 1 << 20, verbose: false },
        parts,
    )
    .unwrap();
    assert_eq!(hdr.complete, 1);
    assert_eq!(hdr.scale, 0.005126953125);
    Fixture { dir, file, p, table, vocab }
}

fn random_history(rng: &mut Rng, n: usize, vocab: u32, eos: u32) -> Vec<u32> {
    (0..n).map(|_| if rng.below(20) == 0 { eos } else { rng.below(vocab as u64) as u32 }).collect()
}

fn check_store(fx: &Fixture, cfg: EngramStoreConfig) {
    let store = EngramStore::open(cfg).unwrap();
    assert_eq!(store.embed_dim(), 16 * ROW);
    let mut rng = Rng(7);
    let eos = fx.p.eos;
    for case in 0..6 {
        let hist = random_history(&mut rng, 50 + case * 97, fx.vocab, eos);
        // prefill in one fetch
        let got = store.fetch(&hist, 0, hist.len()).wait().unwrap();
        assert_eq!(got.n_tokens, hist.len());
        assert_eq!(got.data, oracle_rows(&fx.p, &fx.table, &hist, 0, hist.len()), "prefill case {case}");
        // decode-style token by token on the tail (several fetches in flight at once)
        let start = hist.len() - 20;
        let pend: Vec<_> = (start..hist.len()).map(|t| store.fetch(&hist[..t + 1], t, 1)).collect();
        for (i, pd) in pend.into_iter().enumerate() {
            let t = start + i;
            assert_eq!(pd.wait().unwrap().data, oracle_rows(&fx.p, &fx.table, &hist, t, 1), "decode t={t}");
        }
    }
}

#[test]
fn roundtrip_4k_reads_tiny_cache() {
    let fx = fixture("rt4k", 1000, 4, None);
    let mut cfg = EngramStoreConfig::new(&fx.file);
    cfg.cache_bytes = 64 * 1024; // 512 rows: forces constant eviction
    cfg.cache_shards = 4;
    cfg.split_threshold = 8; // prefill jobs split across all I/O threads
    check_store(&fx, cfg);
}

#[test]
fn roundtrip_512b_reads_big_table_mem_mock_agrees() {
    // ~1.6M rows (205 MB) so reads really are spread over the file
    let fx = fixture("rt512", 100_000, 8, None);
    let mut cfg = EngramStoreConfig::new(&fx.file);
    cfg.read_size = 512;
    cfg.cache_bytes = 8 << 20;
    cfg.qd = 32;
    cfg.io_threads = 3;
    check_store(&fx, cfg);
    // the in-RAM mock store agrees with the oracle too (used by other crates)
    let mock = moe_engram::mock::MemNgramStore { hash: fx.p.clone(), table: fx.table.clone(), row_elems: ROW, scale: 0.005126953125 };
    let hist = random_history(&mut Rng(3), 300, fx.vocab, fx.p.eos);
    assert_eq!(mock.fetch(&hist, 10, 290).wait().unwrap().data, oracle_rows(&fx.p, &fx.table, &hist, 10, 290));
}

#[test]
fn cache_hits_dedupe_and_prefetch() {
    let fx = fixture("cache", 1000, 4, None);
    let mut cfg = EngramStoreConfig::new(&fx.file);
    cfg.cache_bytes = 16 << 20; // whole table (2 MB) fits
    let store = EngramStore::open(cfg).unwrap();
    // repeated n-grams in one prefill: dedupe -> unique reads only
    let pat = [11u32, 12, 13, 14];
    let hist: Vec<u32> = pat.iter().cycle().take(400).copied().collect();
    let a = store.fetch_sync(&hist, 0, hist.len()).unwrap();
    assert_eq!(a.data, oracle_rows(&fx.p, &fx.table, &hist, 0, hist.len()));
    let s1 = store.stats();
    assert_eq!(s1.rows_requested, 400 * 16);
    // distinct (s0,s1,s2) contexts: first 2 positions are special (BOS-EOS padding), then 4 periodic -> <= 6*16 rows
    assert!(s1.rows_unique_missed <= 6 * 16, "unique missed {}", s1.rows_unique_missed);
    assert!(s1.reads_issued <= s1.rows_unique_missed);
    // second identical fetch: all hits, no I/O
    let b = store.fetch_sync(&hist, 0, hist.len()).unwrap();
    assert_eq!(a.data, b.data);
    let s2 = store.stats();
    assert_eq!(s2.reads_issued, s1.reads_issued);
    assert_eq!(s2.cache.hits - s1.cache.hits, 400 * 16);
    // prefetch the next token's candidates, then fetching the chosen one needs no new reads
    let mut h2 = hist.clone();
    store.prefetch_candidates(&h2, &[777, 778, 4000]);
    // wait for the prefetch to land (it is asynchronous)
    let t0 = std::time::Instant::now();
    loop {
        let s = store.stats();
        let mut ids = vec![];
        h2.push(778);
        fx.p.row_ids(&h2, h2.len() - 1, 1, &mut ids);
        h2.pop();
        let _ = s;
        if ids.iter().all(|&r| store.is_row_cached(r)) {
            break;
        }
        assert!(t0.elapsed().as_secs() < 5, "prefetch did not complete");
        std::thread::yield_now();
    }
    let s3 = store.stats();
    assert!(s3.prefetch_rows_issued > 0);
    h2.push(778);
    let c = store.fetch_sync(&h2, h2.len() - 1, 1).unwrap();
    assert_eq!(c.data, oracle_rows(&fx.p, &fx.table, &h2, h2.len() - 1, 1));
    assert_eq!(store.stats().reads_issued, s3.reads_issued, "prefetched token caused I/O");
}

#[test]
fn partial_table() {
    let fx = fixture("partial", 1000, 4, Some(2));
    let hdr = moe_engram::store::read_header(&fx.file).unwrap();
    assert_eq!(hdr.n_rows_stored * 2, hdr.n_rows);
    // strict: rows outside the stored prefix are an error
    let store = EngramStore::open(EngramStoreConfig::new(&fx.file)).unwrap();
    let hist: Vec<u32> = (0..200).map(|i| (i * 37 % 4000) as u32).collect();
    assert!(store.fetch_sync(&hist, 0, hist.len()).is_err());
    // benchmark mode: wrap
    let mut cfg = EngramStoreConfig::new(&fx.file);
    cfg.wrap_absent_rows = true;
    let store = EngramStore::open(cfg).unwrap();
    let got = store.fetch_sync(&hist, 0, hist.len()).unwrap();
    let mut ids = vec![];
    fx.p.row_ids(&hist, 0, hist.len(), &mut ids);
    let want: Vec<bf16> = ids
        .iter()
        .map(|&r| (r as u64 % hdr.n_rows_stored) as usize)
        .flat_map(|r| fx.table[r * ROW..(r + 1) * ROW].iter().map(|&b| oracle_dequant(b)))
        .collect();
    assert_eq!(got.data, want);
}

#[test]
fn incomplete_file_rejected() {
    let fx = fixture("incomplete", 1000, 4, None);
    // flip the complete flag off
    let mut b = std::fs::read(&fx.file).unwrap();
    let mut h = moe_engram::format::TableHeader::decode(&b).unwrap();
    h.complete = 0;
    b[..4096].copy_from_slice(&h.encode());
    let f2 = fx.dir.join("bad.engram");
    std::fs::write(&f2, &b).unwrap();
    assert!(EngramStore::open(EngramStoreConfig::new(&f2)).is_err());
    let _ = Path::new(&f2);
}
