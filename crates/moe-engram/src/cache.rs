//! RAM row cache: fixed-capacity, sharded (one mutex per shard), CLOCK (second chance) eviction.
//! Rows are stored as raw FP8 bytes (128 B) — twice the capacity of a bf16 cache; dequantization is a LUT.
use parking_lot::Mutex;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Hasher for u32 row ids (multiplicative mixing; the ids are already hash outputs).
#[derive(Default)]
pub struct IdHasher(u64);
impl Hasher for IdHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ b as u64).wrapping_mul(0x100000001b3);
        }
    }
    fn write_u32(&mut self, v: u32) {
        self.0 = (v as u64).wrapping_mul(0x9E3779B97F4A7C15);
    }
}
type IdMap = HashMap<u32, u32, BuildHasherDefault<IdHasher>>;

const EMPTY: u32 = u32::MAX;

struct Shard {
    map: IdMap,
    keys: Vec<u32>,
    refbit: Vec<u8>,
    data: Vec<u8>,
    hand: usize,
    used: usize,
}

pub struct RowCache {
    shards: Vec<Mutex<Shard>>,
    shard_bits: u32,
    row_bytes: usize,
    cap_per_shard: usize,
    pub hits: AtomicU64,
    pub misses: AtomicU64,
    pub inserts: AtomicU64,
    pub evictions: AtomicU64,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct RowCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub inserts: u64,
    pub evictions: u64,
    pub resident: usize,
    pub capacity: usize,
}

impl RowCache {
    /// `bytes`: budget for row data (index overhead is extra, ~12 B/row). `shards` is rounded to a power of two.
    pub fn new(bytes: usize, row_bytes: usize, shards: usize) -> Self {
        let shards = shards.max(1).next_power_of_two();
        let total_rows = (bytes / row_bytes).max(shards);
        let cap = total_rows / shards;
        let shard_bits = shards.trailing_zeros();
        let shards = (0..shards)
            .map(|_| {
                Mutex::new(Shard {
                    map: IdMap::with_capacity_and_hasher(cap, Default::default()),
                    keys: vec![EMPTY; cap],
                    refbit: vec![0; cap],
                    data: vec![0; cap * row_bytes],
                    hand: 0,
                    used: 0,
                })
            })
            .collect();
        Self {
            shards,
            shard_bits,
            row_bytes,
            cap_per_shard: cap,
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            inserts: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
        }
    }

    #[inline]
    fn shard_of(&self, row: u32) -> usize {
        if self.shard_bits == 0 {
            return 0;
        }
        ((row.wrapping_mul(0x9E37_79B1)) >> (32 - self.shard_bits)) as usize
    }

    pub fn capacity(&self) -> usize {
        self.cap_per_shard * self.shards.len()
    }

    /// Copy row into `dst` if resident (marks it referenced). Counts hit/miss.
    pub fn get(&self, row: u32, dst: &mut [u8]) -> bool {
        let r = self.peek(row, dst);
        if r {
            self.hits.fetch_add(1, Relaxed);
        } else {
            self.misses.fetch_add(1, Relaxed);
        }
        r
    }

    /// Like `get` without touching the hit/miss counters.
    pub fn peek(&self, row: u32, dst: &mut [u8]) -> bool {
        let mut s = self.shards[self.shard_of(row)].lock();
        if let Some(&slot) = s.map.get(&row) {
            let slot = slot as usize;
            s.refbit[slot] = 1;
            dst[..self.row_bytes].copy_from_slice(&s.data[slot * self.row_bytes..(slot + 1) * self.row_bytes]);
            true
        } else {
            false
        }
    }

    pub fn contains(&self, row: u32) -> bool {
        self.shards[self.shard_of(row)].lock().map.contains_key(&row)
    }

    /// Insert (or refresh) a row.
    pub fn insert(&self, row: u32, src: &[u8]) {
        let rb = self.row_bytes;
        let cap = self.cap_per_shard;
        let mut g = self.shards[self.shard_of(row)].lock();
        let s = &mut *g;
        if let Some(&slot) = s.map.get(&row) {
            s.refbit[slot as usize] = 1;
            return;
        }
        let slot = if s.used < cap {
            s.used += 1;
            s.used - 1
        } else {
            // CLOCK: advance until a slot with refbit 0
            loop {
                let h = s.hand;
                s.hand = if h + 1 == cap { 0 } else { h + 1 };
                if s.refbit[h] == 0 {
                    break h;
                }
                s.refbit[h] = 0;
            }
        };
        let old = s.keys[slot];
        if old != EMPTY {
            s.map.remove(&old);
            self.evictions.fetch_add(1, Relaxed);
        }
        s.keys[slot] = row;
        s.refbit[slot] = 0; // new rows get no second chance until referenced again
        s.data[slot * rb..(slot + 1) * rb].copy_from_slice(&src[..rb]);
        s.map.insert(row, slot as u32);
        self.inserts.fetch_add(1, Relaxed);
    }

    pub fn stats(&self) -> RowCacheStats {
        RowCacheStats {
            hits: self.hits.load(Relaxed),
            misses: self.misses.load(Relaxed),
            inserts: self.inserts.load(Relaxed),
            evictions: self.evictions.load(Relaxed),
            resident: self.shards.iter().map(|s| s.lock().map.len()).sum(),
            capacity: self.capacity(),
        }
    }

    pub fn clear(&self) {
        for s in &self.shards {
            let mut s = s.lock();
            s.map.clear();
            s.keys.iter_mut().for_each(|k| *k = EMPTY);
            s.refbit.iter_mut().for_each(|r| *r = 0);
            s.used = 0;
            s.hand = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn row(v: u32) -> Vec<u8> {
        (0..128).map(|i| (v as u8).wrapping_add(i as u8)).collect()
    }
    #[test]
    fn hit_miss_and_content() {
        let c = RowCache::new(128 * 64, 128, 4);
        let mut d = vec![0u8; 128];
        assert!(!c.get(5, &mut d));
        c.insert(5, &row(5));
        assert!(c.get(5, &mut d));
        assert_eq!(d, row(5));
        let s = c.stats();
        assert_eq!((s.hits, s.misses, s.resident), (1, 1, 1));
    }
    #[test]
    fn capacity_bounded_and_clock_keeps_hot() {
        // single shard, 16 rows
        let c = RowCache::new(128 * 16, 128, 1);
        let mut d = vec![0u8; 128];
        for r in 0..16 {
            c.insert(r, &row(r));
        }
        // reference rows 0..4 (hot)
        for r in 0..4 {
            assert!(c.get(r, &mut d));
        }
        // stream 12 new rows through: CLOCK must evict the 12 unreferenced ones first
        for r in 100..112 {
            c.insert(r, &row(r));
        }
        assert_eq!(c.stats().resident, 16);
        for r in 0..4 {
            assert!(c.peek(r, &mut d), "hot row {r} evicted");
            assert_eq!(d, row(r));
        }
        for r in 4..16 {
            assert!(!c.contains(r), "cold row {r} should be evicted");
        }
        for r in 100..112 {
            assert!(c.contains(r));
        }
        assert_eq!(c.stats().evictions, 12);
    }
}
