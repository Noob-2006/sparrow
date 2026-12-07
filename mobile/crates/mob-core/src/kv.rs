//! QSA KV cache for one full-attention layer: K/V in a selectable dtype (f32/f16/bf16/fp8-e4m3/int8/int4), 64-token blocks,
//! RAM hot tier with LRU, cold (full, immutable) blocks spilled to a flash file and read back when the indexer
//! selects them. Indexer compressed keys (one 128-d key per 4-token group) stay in RAM (f16).
use crate::flash::Flash;
use crate::mem::{MemAccount, MemCat};
use half::f16;
use std::fs::File;
use std::sync::Arc;

pub const BLOCK: usize = 64;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum KvDtype {
    F32,
    F16,
    /// bfloat16 (same range as f32, 8-bit mantissa)
    Bf16,
    /// FP8 E4M3 with one f32 scale per (token, head) vector (scale = amax / 448)
    F8,
    I8,
    I4,
}

/// E4M3 (OCP FP8, no inf, max 448) decode table
fn e4m3_table() -> &'static [f32; 256] {
    static T: std::sync::OnceLock<[f32; 256]> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        let mut t = [0.0f32; 256];
        for (b, o) in t.iter_mut().enumerate() {
            let s = if b & 0x80 != 0 { -1.0 } else { 1.0 };
            let e = ((b >> 3) & 0xF) as i32;
            let m = (b & 7) as f32;
            let v = if e == 0 { m / 8.0 * 2f32.powi(-6) } else { (1.0 + m / 8.0) * 2f32.powi(e - 7) };
            *o = if b & 0x7F == 0x7F { f32::NAN } else { s * v };
        }
        t
    })
}

/// nearest E4M3 code for x (|x| <= 448), round-to-nearest over the positive code table
fn e4m3_encode(x: f32) -> u8 {
    let t = e4m3_table();
    let a = x.abs().min(448.0);
    // positive codes 0..=0x7E are monotonic
    let (mut lo, mut hi) = (0usize, 0x7Eusize);
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        if t[mid] <= a { lo = mid } else { hi = mid }
    }
    let c = if (a - t[lo]) <= (t[hi] - a) { lo } else { hi } as u8;
    if x < 0.0 && c != 0 { c | 0x80 } else { c }
}

impl KvDtype {
    pub fn parse(s: &str) -> Option<KvDtype> {
        Some(match s {
            "f32" => KvDtype::F32,
            "f16" => KvDtype::F16,
            "bf16" => KvDtype::Bf16,
            "f8" | "fp8" | "e4m3" => KvDtype::F8,
            "int8" | "i8" | "q8" => KvDtype::I8,
            "int4" | "i4" | "q4" => KvDtype::I4,
            _ => return None,
        })
    }
    /// bytes to store one vector of `d` values (incl. scales)
    pub fn vec_bytes(self, d: usize) -> usize {
        match self {
            KvDtype::F32 => 4 * d,
            KvDtype::F16 | KvDtype::Bf16 => 2 * d,
            KvDtype::F8 | KvDtype::I8 => d + 4,
            KvDtype::I4 => d / 2 + 4 * (d / 32),
        }
    }
    pub fn encode(self, x: &[f32], out: &mut [u8]) {
        match self {
            KvDtype::F32 => out.copy_from_slice(unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, x.len() * 4) }),
            KvDtype::F16 => {
                for (i, v) in x.iter().enumerate() {
                    out[2 * i..2 * i + 2].copy_from_slice(&f16::from_f32(*v).to_bits().to_le_bytes());
                }
            }
            KvDtype::Bf16 => {
                for (i, v) in x.iter().enumerate() {
                    out[2 * i..2 * i + 2].copy_from_slice(&half::bf16::from_f32(*v).to_bits().to_le_bytes());
                }
            }
            KvDtype::F8 => {
                let amax = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                let d = amax / 448.0;
                let id = if d > 0.0 { 1.0 / d } else { 0.0 };
                out[..4].copy_from_slice(&d.to_le_bytes());
                for (i, v) in x.iter().enumerate() {
                    out[4 + i] = e4m3_encode(v * id);
                }
            }
            KvDtype::I8 => {
                let amax = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                let d = amax / 127.0;
                let id = if d > 0.0 { 1.0 / d } else { 0.0 };
                out[..4].copy_from_slice(&d.to_le_bytes());
                for (i, v) in x.iter().enumerate() {
                    out[4 + i] = ((v * id).round() as i32).clamp(-127, 127) as i8 as u8;
                }
            }
            KvDtype::I4 => {
                let ng = x.len() / 32;
                for g in 0..ng {
                    let xs = &x[g * 32..(g + 1) * 32];
                    let amax = xs.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                    let d = amax / 7.0;
                    let id = if d > 0.0 { 1.0 / d } else { 0.0 };
                    out[4 * g..4 * g + 4].copy_from_slice(&d.to_le_bytes());
                    let q = &mut out[4 * ng + 16 * g..4 * ng + 16 * (g + 1)];
                    for j in 0..16 {
                        let a = ((xs[2 * j] * id).round() as i32).clamp(-7, 7) + 8;
                        let b = ((xs[2 * j + 1] * id).round() as i32).clamp(-7, 7) + 8;
                        q[j] = (a as u8) | ((b as u8) << 4);
                    }
                }
            }
        }
    }
    pub fn decode(self, b: &[u8], out: &mut [f32]) {
        match self {
            KvDtype::F32 => {
                for (i, o) in out.iter_mut().enumerate() {
                    *o = f32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]]);
                }
            }
            KvDtype::F16 => {
                for (i, o) in out.iter_mut().enumerate() {
                    *o = f16::from_bits(u16::from_le_bytes([b[2 * i], b[2 * i + 1]])).to_f32();
                }
            }
            KvDtype::Bf16 => {
                for (i, o) in out.iter_mut().enumerate() {
                    *o = half::bf16::from_bits(u16::from_le_bytes([b[2 * i], b[2 * i + 1]])).to_f32();
                }
            }
            KvDtype::F8 => {
                let d = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                let t = e4m3_table();
                for (i, o) in out.iter_mut().enumerate() {
                    *o = t[b[4 + i] as usize] * d;
                }
            }
            KvDtype::I8 => {
                let d = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                for (i, o) in out.iter_mut().enumerate() {
                    *o = (b[4 + i] as i8) as f32 * d;
                }
            }
            KvDtype::I4 => {
                let ng = out.len() / 32;
                for g in 0..ng {
                    let d = f32::from_le_bytes([b[4 * g], b[4 * g + 1], b[4 * g + 2], b[4 * g + 3]]);
                    let q = &b[4 * ng + 16 * g..4 * ng + 16 * (g + 1)];
                    for j in 0..16 {
                        out[g * 32 + 2 * j] = ((q[j] & 0xF) as i32 - 8) as f32 * d;
                        out[g * 32 + 2 * j + 1] = ((q[j] >> 4) as i32 - 8) as f32 * d;
                    }
                }
            }
        }
    }
}

struct Block {
    ram: Option<Vec<u8>>,
    flash_off: Option<u64>,
    last_use: u64,
}

pub struct KvConfig {
    pub dtype: KvDtype,
    pub n_kv: usize,
    pub head_dim: usize,
    pub idx_dim: usize,
    pub group: usize,
    /// max blocks kept in RAM per layer (usize::MAX = no spill)
    pub ram_blocks: usize,
    /// most recent tokens always kept in RAM
    pub hot_window: usize,
}

pub struct KvLayer {
    pub cfg: KvConfig,
    vb: usize, // bytes per (token, head) vector
    blocks: Vec<Block>,
    pub len: usize,
    /// compressed indexer keys, f16, one per complete group
    pub kc: Vec<u16>,
    /// raw indexer keys of all tokens of the current incomplete group (and recent ones, for rollback)
    pub ik_raw: Vec<f32>,
    spill: Option<Arc<(File, Flash, parking_lot::Mutex<u64>)>>,
    tick: u64,
    pin_from: u64,
    mem: Arc<MemAccount>,
    pub cold_reads: usize,
}

impl KvLayer {
    pub fn new(cfg: KvConfig, spill: Option<Arc<(File, Flash, parking_lot::Mutex<u64>)>>, mem: Arc<MemAccount>) -> KvLayer {
        let vb = cfg.dtype.vec_bytes(cfg.head_dim);
        KvLayer { cfg, vb, blocks: Vec::new(), len: 0, kc: Vec::new(), ik_raw: Vec::new(), spill, tick: 0, pin_from: u64::MAX, mem, cold_reads: 0 }
    }
    fn tok_bytes(&self) -> usize {
        2 * self.cfg.n_kv * self.vb
    }
    fn block_bytes(&self) -> usize {
        BLOCK * self.tok_bytes()
    }
    pub fn ram_bytes(&self) -> usize {
        self.blocks.iter().filter(|b| b.ram.is_some()).count() * self.block_bytes() + self.kc.len() * 2 + self.ik_raw.len() * 4
    }

    /// Append one token: k, v are n_kv*head_dim f32; ik = raw indexer key (idx_dim).
    pub fn append(&mut self, k: &[f32], v: &[f32], ik: &[f32]) {
        let pos = self.len;
        let b = pos / BLOCK;
        if b == self.blocks.len() {
            let bb = self.block_bytes();
            self.blocks.push(Block { ram: Some(vec![0u8; bb]), flash_off: None, last_use: self.tick });
            self.mem.add(MemCat::Kv, bb as i64);
        }
        self.ensure_ram(b);
        if std::env::var_os("MOB_KV_STATS").is_some() {
            let st = |x: &[f32]| {
                let amax = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                let sub = x.iter().filter(|v| v.abs() > 0.0 && v.abs() < 6.1e-5).count();
                let big = x.iter().filter(|v| v.abs() > 65504.0).count();
                let rms = (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt();
                (amax, rms, sub, big)
            };
            let (ka, kr, ks, kb) = st(k);
            let (va, vr, vs, vbg) = st(v);
            eprintln!("kvstats pos {pos} K amax {ka:.3e} rms {kr:.3e} sub {ks} big {kb} | V amax {va:.3e} rms {vr:.3e} sub {vs} big {vbg}");
        }
        let (tb, vb, nkv, hd) = (self.tok_bytes(), self.vb, self.cfg.n_kv, self.cfg.head_dim);
        let dt = self.cfg.dtype;
        let blk = self.blocks[b].ram.as_mut().unwrap();
        let o = (pos % BLOCK) * tb;
        for h in 0..nkv {
            dt.encode(&k[h * hd..(h + 1) * hd], &mut blk[o + h * vb..o + (h + 1) * vb]);
            dt.encode(&v[h * hd..(h + 1) * hd], &mut blk[o + (nkv + h) * vb..o + (nkv + h + 1) * vb]);
        }
        self.ik_raw.extend_from_slice(ik);
        self.mem.add(MemCat::Kv, (ik.len() * 4) as i64);
        self.len += 1;
        // keep raw indexer keys only for the current incomplete group (+ one group for rollback)
        let keep = (self.len % self.cfg.group + self.cfg.group) * self.cfg.idx_dim;
        if self.ik_raw.len() > keep + 8 * self.cfg.group * self.cfg.idx_dim {
            let drop = self.ik_raw.len() - keep;
            self.ik_raw.drain(..drop);
            self.mem.add(MemCat::Kv, -((drop * 4) as i64));
        }
        if self.len % BLOCK == 0 {
            self.maybe_spill();
        }
    }

    /// Number of raw indexer keys retained and the position of the first one.
    pub fn ik_raw_start(&self) -> usize {
        self.len - self.ik_raw.len() / self.cfg.idx_dim
    }

    pub fn push_group_key(&mut self, kc: &[f32]) {
        for v in kc {
            self.kc.push(f16::from_f32(*v).to_bits());
        }
        self.mem.add(MemCat::Kv, (kc.len() * 2) as i64);
    }
    pub fn n_groups(&self) -> usize {
        self.kc.len() / self.cfg.idx_dim
    }

    pub fn truncate(&mut self, len: usize) {
        assert!(len <= self.len);
        let start = self.ik_raw_start();
        assert!(len >= start, "rollback deeper than the retained indexer tail");
        self.ik_raw.truncate((len - start) * self.cfg.idx_dim);
        let ng = len / self.cfg.group;
        self.kc.truncate(ng * self.cfg.idx_dim);
        self.len = len;
        let nb = len.div_ceil(BLOCK);
        while self.blocks.len() > nb {
            let b = self.blocks.pop().unwrap();
            if b.ram.is_some() {
                self.mem.add(MemCat::Kv, -(self.block_bytes() as i64));
            }
        }
        if nb > 0 {
            self.ensure_ram(nb - 1);
            self.blocks[nb - 1].flash_off = None; // mutable again
        }
    }

    fn ensure_ram(&mut self, b: usize) {
        self.tick += 1;
        self.blocks[b].last_use = self.tick;
        if self.blocks[b].ram.is_some() {
            return;
        }
        let bb = self.block_bytes();
        let mut buf = vec![0u8; bb];
        let sp = self.spill.as_ref().expect("cold block without spill file");
        sp.1.read_at(&sp.0, self.blocks[b].flash_off.unwrap(), &mut buf).expect("kv spill read");
        self.cold_reads += 1;
        self.blocks[b].ram = Some(buf);
        self.mem.add(MemCat::Kv, bb as i64);
        self.maybe_spill();
    }

    fn maybe_spill(&mut self) {
        let Some(sp) = self.spill.clone() else { return };
        let ram_blocks = self.blocks.iter().filter(|b| b.ram.is_some()).count();
        if ram_blocks <= self.cfg.ram_blocks {
            return;
        }
        let hot_from = self.len.saturating_sub(self.cfg.hot_window) / BLOCK;
        let full = self.len / BLOCK;
        let mut cands: Vec<(u64, usize)> = self
            .blocks
            .iter()
            .enumerate()
            .filter(|(i, b)| b.ram.is_some() && *i < hot_from.min(full) && b.last_use < self.pin_from)
            .map(|(i, b)| (b.last_use, i))
            .collect();
        cands.sort();
        let mut excess = ram_blocks - self.cfg.ram_blocks;
        let bb = self.block_bytes();
        for (_, i) in cands {
            if excess == 0 {
                break;
            }
            let data = self.blocks[i].ram.take().unwrap();
            if self.blocks[i].flash_off.is_none() {
                let off = {
                    let mut o = sp.2.lock();
                    let off = *o;
                    *o += bb as u64;
                    off
                };
                write_at(&sp.0, off, &data);
                self.blocks[i].flash_off = Some(off);
            }
            self.mem.add(MemCat::Kv, -(bb as i64));
            excess -= 1;
        }
    }

    /// Visit selected tokens (sorted ascending), decoding K and V of kv-head `h`.
    /// Cold blocks are read back from flash (counted in `cold_reads`).
    pub fn prepare(&mut self, sel: &[usize]) {
        self.pin_from = self.tick + 1;
        let mut last = usize::MAX;
        for &j in sel {
            let b = j / BLOCK;
            if b != last {
                self.ensure_ram(b);
                last = b;
            }
        }
        self.pin_from = u64::MAX;
    }
    /// Read-only access after `prepare` (all selected blocks resident).
    pub fn kv_bytes(&self, j: usize) -> &[u8] {
        let tb = self.tok_bytes();
        let blk = self.blocks[j / BLOCK].ram.as_ref().expect("block not resident; call prepare");
        &blk[(j % BLOCK) * tb..(j % BLOCK + 1) * tb]
    }
    pub fn decode_k(&self, tokbytes: &[u8], h: usize, out: &mut [f32]) {
        self.cfg.dtype.decode(&tokbytes[h * self.vb..(h + 1) * self.vb], out);
    }
    pub fn decode_v(&self, tokbytes: &[u8], h: usize, out: &mut [f32]) {
        let n = self.cfg.n_kv;
        self.cfg.dtype.decode(&tokbytes[(n + h) * self.vb..(n + h + 1) * self.vb], out);
    }
    pub fn kc_f32(&self, g: usize, out: &mut [f32]) {
        let d = self.cfg.idx_dim;
        for i in 0..d {
            out[i] = f16::from_bits(self.kc[g * d + i]).to_f32();
        }
    }
}

fn write_at(f: &File, off: u64, data: &[u8]) {
    #[cfg(windows)]
    {
        let mut done = 0;
        while done < data.len() {
            done += std::os::windows::fs::FileExt::seek_write(f, &data[done..], off + done as u64).expect("kv spill write");
        }
    }
    #[cfg(unix)]
    std::os::unix::fs::FileExt::write_all_at(f, data, off).expect("kv spill write");
}

/// Bytes of KV (K+V for all attention layers) per token for a dtype.
pub fn kv_bytes_per_token(dtype: KvDtype, n_attn_layers: usize, n_kv: usize, head_dim: usize) -> usize {
    n_attn_layers * 2 * n_kv * dtype.vec_bytes(head_dim)
}
