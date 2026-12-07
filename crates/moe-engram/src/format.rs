//! On-NVMe table file format ("MOEENGR1").
//!
//! ```text
//! [0, 4096)            header (little endian, see `TableHeader::encode`)
//! [4096, 4096+N*128)   FP8 E4M3 rows, row r at DATA_OFFSET + r*ROW_BYTES, global row order = concat(shard_0..shard_P-1)
//! ```
//! 128-byte rows at 128-byte aligned offsets never straddle a 512 B sector or a 4 KiB page, so one lookup is
//! exactly one aligned read (512 B or 4 KiB, configurable). The FP8 table has a single per-tensor scale (stored in
//! the header), so no per-row scale data exists; dequantization is a 256-entry LUT at gather time.
use crate::hash::NgramHashParams;
use anyhow::{bail, ensure, Result};

pub const MAGIC: &[u8; 8] = b"MOEENGR1";
pub const VERSION: u32 = 1;
pub const HEADER_BYTES: u64 = 4096;
pub const DATA_OFFSET: u64 = HEADER_BYTES;

#[derive(Debug, Clone, PartialEq)]
pub struct TableHeader {
    /// Bytes per row (= head_dim = 128 for this model, FP8 => 1 byte/element).
    pub row_bytes: u32,
    /// Elements per row.
    pub row_elems: u32,
    /// Rows of the logical (padded) table.
    pub n_rows: u64,
    /// Rows physically present (a partial export stores only a prefix; rows >= n_rows_stored are absent).
    pub n_rows_stored: u64,
    /// Per-tensor dequant scale (`weight_scale`), f32 value and original bf16 bits.
    pub scale: f32,
    pub scale_bf16_bits: u16,
    /// Number of checkpoint parts the table was split into (`split_ngram_parts`) and rows per part.
    pub parts: u32,
    pub rows_per_part: u64,
    /// 1 when the export finished (written last).
    pub complete: u32,
    pub hash: NgramHashParams,
}

impl TableHeader {
    pub fn encode(&self) -> Vec<u8> {
        let mut b = Vec::with_capacity(HEADER_BYTES as usize);
        b.extend_from_slice(MAGIC);
        b.extend_from_slice(&VERSION.to_le_bytes());
        b.extend_from_slice(&(HEADER_BYTES as u32).to_le_bytes());
        b.extend_from_slice(&self.row_bytes.to_le_bytes());
        b.extend_from_slice(&self.row_elems.to_le_bytes());
        b.extend_from_slice(&self.n_rows.to_le_bytes());
        b.extend_from_slice(&self.n_rows_stored.to_le_bytes());
        b.extend_from_slice(&DATA_OFFSET.to_le_bytes());
        b.extend_from_slice(&self.scale.to_le_bytes());
        b.extend_from_slice(&(self.scale_bf16_bits as u32).to_le_bytes());
        b.extend_from_slice(&self.parts.to_le_bytes());
        b.extend_from_slice(&self.rows_per_part.to_le_bytes());
        b.extend_from_slice(&self.complete.to_le_bytes());
        let h = &self.hash;
        b.extend_from_slice(&(h.ngram_size as u32).to_le_bytes());
        b.extend_from_slice(&(h.heads_per_ngram as u32).to_le_bytes());
        b.extend_from_slice(&h.eos.to_le_bytes());
        b.extend_from_slice(&h.padded_rows.to_le_bytes());
        for m in &h.multipliers {
            b.extend_from_slice(&m.to_le_bytes());
        }
        for s in &h.head_sizes {
            b.extend_from_slice(&s.to_le_bytes());
        }
        for o in &h.head_offsets {
            b.extend_from_slice(&o.to_le_bytes());
        }
        assert!(b.len() <= HEADER_BYTES as usize);
        b.resize(HEADER_BYTES as usize, 0);
        b
    }

    pub fn decode(b: &[u8]) -> Result<Self> {
        ensure!(b.len() >= HEADER_BYTES as usize, "short header");
        if &b[0..8] != MAGIC {
            bail!("not a moe-engram table (bad magic)");
        }
        let mut c = Cur { b, o: 8 };
        let version = c.u32();
        ensure!(version == VERSION, "unsupported version {version}");
        ensure!(c.u32() as u64 == HEADER_BYTES);
        let row_bytes = c.u32();
        let row_elems = c.u32();
        let n_rows = c.u64();
        let n_rows_stored = c.u64();
        ensure!(c.u64() == DATA_OFFSET);
        let scale = f32::from_bits(c.u32());
        let scale_bf16_bits = c.u32() as u16;
        let parts = c.u32();
        let rows_per_part = c.u64();
        let complete = c.u32();
        let ngram_size = c.u32() as usize;
        let heads_per_ngram = c.u32() as usize;
        let eos = c.u32();
        ensure!((2..=8).contains(&ngram_size) && (1..=64).contains(&heads_per_ngram), "bad hash params");
        let padded_rows = c.u64();
        let multipliers = (0..ngram_size).map(|_| c.u64() as i64).collect();
        let nh = (ngram_size - 1) * heads_per_ngram;
        let head_sizes = (0..nh).map(|_| c.u64()).collect();
        let head_offsets = (0..nh).map(|_| c.u64()).collect();
        let hash = NgramHashParams { ngram_size, heads_per_ngram, eos, multipliers, head_sizes, head_offsets, padded_rows };
        hash.validate()?;
        ensure!(n_rows == padded_rows && n_rows_stored <= n_rows, "inconsistent row counts");
        ensure!(row_bytes > 0 && row_bytes <= 4096 && 4096 % row_bytes == 0, "row_bytes must divide 4096");
        Ok(Self { row_bytes, row_elems, n_rows, n_rows_stored, scale, scale_bf16_bits, parts, rows_per_part, complete, hash })
    }

    pub fn row_offset(&self, row: u64) -> u64 {
        DATA_OFFSET + row * self.row_bytes as u64
    }
    pub fn file_len(&self) -> u64 {
        DATA_OFFSET + self.n_rows_stored * self.row_bytes as u64
    }
}

struct Cur<'a> {
    b: &'a [u8],
    o: usize,
}
impl Cur<'_> {
    fn u32(&mut self) -> u32 {
        let v = u32::from_le_bytes(self.b[self.o..self.o + 4].try_into().unwrap());
        self.o += 4;
        v
    }
    fn u64(&mut self) -> u64 {
        let v = u64::from_le_bytes(self.b[self.o..self.o + 8].try_into().unwrap());
        self.o += 8;
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn roundtrip() {
        let h = TableHeader {
            row_bytes: 128,
            row_elems: 128,
            n_rows: 128 * 1250028,
            n_rows_stored: 77,
            scale: 0.005126953125,
            scale_bf16_bits: 0x3ba8,
            parts: 128,
            rows_per_part: 1250028,
            complete: 1,
            hash: NgramHashParams::qwen4_35b(),
        };
        let e = h.encode();
        assert_eq!(e.len(), 4096);
        assert_eq!(TableHeader::decode(&e).unwrap(), h);
    }
}
