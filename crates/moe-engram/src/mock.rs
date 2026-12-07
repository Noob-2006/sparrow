//! In-memory reference `NgramStore` (whole FP8 table in RAM, synchronous). Used as the oracle in tests and
//! usable by other crates' tests with tiny tables.
use crate::fp8::scaled_lut;
use crate::hash::NgramHashParams;
use half::bf16;
use moe_api::{NgramRows, NgramStore, Pending};

pub struct MemNgramStore {
    pub hash: NgramHashParams,
    /// FP8 rows [padded_rows, row_elems]
    pub table: Vec<u8>,
    pub row_elems: usize,
    pub scale: f32,
}

pub struct Ready<T>(pub anyhow::Result<T>);
impl<T: Send> Pending<T> for Ready<T> {
    fn is_ready(&self) -> bool {
        true
    }
    fn wait(self: Box<Self>) -> anyhow::Result<T> {
        self.0
    }
}

impl MemNgramStore {
    pub fn rows(&self, history: &[u32], pos0: usize, n: usize) -> Vec<bf16> {
        let lut = scaled_lut(self.scale);
        let mut ids = Vec::new();
        self.hash.row_ids(history, pos0, n, &mut ids);
        let mut out = Vec::with_capacity(ids.len() * self.row_elems);
        for r in ids {
            let r = r as usize;
            out.extend(self.table[r * self.row_elems..(r + 1) * self.row_elems].iter().map(|&b| lut[b as usize]));
        }
        out
    }
}

impl NgramStore for MemNgramStore {
    fn embed_dim(&self) -> usize {
        self.hash.n_heads() * self.row_elems
    }
    fn fetch(&self, history: &[u32], pos0: usize, n_new: usize) -> Box<dyn Pending<NgramRows>> {
        Box::new(Ready(Ok(NgramRows { n_tokens: n_new, data: self.rows(history, pos0, n_new) })))
    }
}
