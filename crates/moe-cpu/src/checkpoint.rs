//! Minimal read-only safetensors `ExpertStore` over the checkpoint shards, used by the offline repack
//! tool so it does not depend on M1 (M0 may swap in M1's store; `repack_store_to_file` takes any store).
//!
//! Tensor names (verified, SPEC §2 checkpoint facts):
//!   model.language_model.layers.{L}.mlp.experts.{E}.{gate,up,down}_proj.weight            F8_E4M3
//!   model.language_model.layers.{L}.mlp.experts.{E}.{gate,up,down}_proj.weight_scale_inv  F32 [4,16]/[16,4]
//!   mtp.layers.0.mlp.experts.{E}.*  -> addressed as layer = num_hidden_layers (40)
use anyhow::{Context, Result, anyhow, bail, ensure};
use moe_api::{ExpertHost, ExpertId, ExpertSlotLayout, ExpertStore, Fp8MatHost};
use std::collections::HashMap;
use std::path::Path;

struct TensorLoc {
    shard: usize,
    start: usize,
    end: usize,
    dtype: String,
    shape: Vec<usize>,
}

pub struct CheckpointExpertStore {
    maps: Vec<memmap2::Mmap>,
    layout: ExpertSlotLayout,
    n_layers: usize,
    n_experts: usize,
    /// per expert: (gate, up, down) data pointers into the mmaps
    data: Vec<[*const u8; 3]>,
    /// per expert: owned, aligned copies of the three scale_inv tensors
    scales: Vec<[Vec<f32>; 3]>,
}
unsafe impl Send for CheckpointExpertStore {}
unsafe impl Sync for CheckpointExpertStore {}

fn parse_shard(path: &Path, shard: usize, out: &mut HashMap<String, TensorLoc>) -> Result<memmap2::Mmap> {
    let f = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    let m = unsafe { memmap2::Mmap::map(&f)? };
    ensure!(m.len() >= 8, "short safetensors file");
    let n = u64::from_le_bytes(m[..8].try_into().unwrap()) as usize;
    ensure!(8 + n <= m.len(), "bad header length");
    let hdr: serde_json::Value = serde_json::from_slice(&m[8..8 + n])?;
    let base = 8 + n;
    for (name, v) in hdr.as_object().ok_or_else(|| anyhow!("header not an object"))? {
        if name == "__metadata__" || !name.contains(".mlp.experts.") {
            continue;
        }
        let dtype = v["dtype"].as_str().unwrap_or("").to_string();
        let shape: Vec<usize> = v["shape"].as_array().map(|a| a.iter().filter_map(|x| x.as_u64()).map(|x| x as usize).collect()).unwrap_or_default();
        let off = v["data_offsets"].as_array().ok_or_else(|| anyhow!("no data_offsets for {name}"))?;
        let (s, e) = (off[0].as_u64().unwrap() as usize, off[1].as_u64().unwrap() as usize);
        ensure!(base + e <= m.len(), "tensor {name} out of file bounds");
        out.insert(name.clone(), TensorLoc { shard, start: base + s, end: base + e, dtype, shape });
    }
    Ok(m)
}

/// "…layers.{L}.mlp.experts.{E}.{proj}.weight[_scale_inv]" -> (layer, expert)
fn parse_name(name: &str, mtp_layer: usize) -> Option<(usize, usize)> {
    let is_mtp = name.starts_with("mtp.");
    let li = name.find("layers.")? + 7;
    let rest = &name[li..];
    let l: usize = rest[..rest.find('.')?].parse().ok()?;
    let ei = name.find(".experts.")? + 9;
    let rest = &name[ei..];
    let e: usize = rest[..rest.find('.')?].parse().ok()?;
    Some((if is_mtp { mtp_layer + l } else { l }, e))
}

impl CheckpointExpertStore {
    /// Open all `*.safetensors` shards in `dir`. `num_hidden_layers` places the MTP experts at that layer index.
    pub fn open(dir: impl AsRef<Path>, num_hidden_layers: usize) -> Result<Self> {
        let mut files: Vec<_> = std::fs::read_dir(dir.as_ref())?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
            .collect();
        files.sort();
        ensure!(!files.is_empty(), "no .safetensors files in {}", dir.as_ref().display());
        let mut locs = HashMap::new();
        let mut maps = Vec::new();
        for (i, f) in files.iter().enumerate() {
            maps.push(parse_shard(f, i, &mut locs)?);
        }
        let (mut n_layers, mut n_experts) = (0, 0);
        for name in locs.keys() {
            if let Some((l, e)) = parse_name(name, num_hidden_layers) {
                n_layers = n_layers.max(l + 1);
                n_experts = n_experts.max(e + 1);
            }
        }
        ensure!(n_experts > 0, "no routed experts found");
        let probe = |l: usize, e: usize, p: &str| -> String {
            if l >= num_hidden_layers {
                format!("mtp.layers.{}.mlp.experts.{e}.{p}", l - num_hidden_layers)
            } else {
                format!("model.language_model.layers.{l}.mlp.experts.{e}.{p}")
            }
        };
        // shapes from expert (0,0)
        let g0 = locs.get(&probe(0, 0, "gate_proj.weight")).ok_or_else(|| anyhow!("missing layer 0 expert 0"))?;
        ensure!(g0.dtype == "F8_E4M3" && g0.shape.len() == 2, "unexpected gate dtype/shape");
        let (inter, hidden) = (g0.shape[0], g0.shape[1]);
        let layout = ExpertSlotLayout::new(hidden, inter);
        let ns = hidden.div_ceil(128) * inter.div_ceil(128);
        let mut data = Vec::with_capacity(n_layers * n_experts);
        let mut scales = Vec::with_capacity(n_layers * n_experts);
        for l in 0..n_layers {
            for e in 0..n_experts {
                let mut d = [std::ptr::null(); 3];
                let mut s: [Vec<f32>; 3] = Default::default();
                for (k, p) in ["gate_proj", "up_proj", "down_proj"].iter().enumerate() {
                    let wn = probe(l, e, &format!("{p}.weight"));
                    let sn = probe(l, e, &format!("{p}.weight_scale_inv"));
                    let w = locs.get(&wn).ok_or_else(|| anyhow!("missing {wn}"))?;
                    let sc = locs.get(&sn).ok_or_else(|| anyhow!("missing {sn}"))?;
                    if w.dtype != "F8_E4M3" || w.end - w.start != hidden * inter {
                        bail!("{wn}: unexpected dtype {} / size {}", w.dtype, w.end - w.start);
                    }
                    if sc.dtype != "F32" || sc.end - sc.start != ns * 4 {
                        bail!("{sn}: unexpected dtype {} / size {}", sc.dtype, sc.end - sc.start);
                    }
                    d[k] = unsafe { maps[w.shard].as_ptr().add(w.start) };
                    s[k] = maps[sc.shard][sc.start..sc.end].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
                }
                data.push(d);
                scales.push(s);
            }
        }
        Ok(Self { maps, layout, n_layers, n_experts, data, scales })
    }
    pub fn shard_count(&self) -> usize {
        self.maps.len()
    }
}

impl ExpertStore for CheckpointExpertStore {
    fn expert_host(&self, id: ExpertId) -> ExpertHost {
        let i = id.layer as usize * self.n_experts + id.expert as usize;
        let (h, n) = (self.layout.hidden as u32, self.layout.inter as u32);
        let d = &self.data[i];
        let s = &self.scales[i];
        ExpertHost {
            gate: Fp8MatHost { data: d[0], scale_inv: s[0].as_ptr(), rows: n, cols: h },
            up: Fp8MatHost { data: d[1], scale_inv: s[1].as_ptr(), rows: n, cols: h },
            down: Fp8MatHost { data: d[2], scale_inv: s[2].as_ptr(), rows: h, cols: n },
        }
    }
    fn pack_expert(&self, id: ExpertId, dst: &mut [u8]) {
        let l = self.layout;
        let e = self.expert_host(id);
        let m = l.hidden * l.inter;
        for (mat, off, soff) in [(&e.gate, l.gate_off, l.gate_s_off), (&e.up, l.up_off, l.up_s_off), (&e.down, l.down_off, l.down_s_off)] {
            dst[off..off + m].copy_from_slice(unsafe { std::slice::from_raw_parts(mat.data, m) });
            let sc = unsafe { std::slice::from_raw_parts(mat.scale_inv as *const u8, mat.scale_count() * 4) };
            dst[soff..soff + sc.len()].copy_from_slice(sc);
        }
        dst[l.down_s_off + (l.hidden.div_ceil(128) * l.inter.div_ceil(128)) * 4..l.total].fill(0);
    }
    fn layout(&self) -> ExpertSlotLayout {
        self.layout
    }
    fn num_moe_layers(&self) -> usize {
        self.n_layers
    }
    fn num_experts(&self) -> usize {
        self.n_experts
    }
}

/// Write the routed experts of any store as a safetensors file with checkpoint tensor names
/// (test fixture for `CheckpointExpertStore`; layers >= num_hidden_layers are written as `mtp.layers.*`).
pub fn write_experts_safetensors(store: &dyn ExpertStore, num_hidden_layers: usize, path: impl AsRef<Path>) -> Result<()> {
    use std::io::Write;
    let l = store.layout();
    let (h, i) = (l.hidden, l.inter);
    let ns = h.div_ceil(128) * i.div_ceil(128);
    let mut header = serde_json::Map::new();
    let mut blobs: Vec<Vec<u8>> = Vec::new();
    let mut off = 0usize;
    for layer in 0..store.num_moe_layers() {
        for e in 0..store.num_experts() {
            let eh = store.expert_host(ExpertId::new(layer, e));
            let prefix = if layer >= num_hidden_layers {
                format!("mtp.layers.{}.mlp.experts.{e}", layer - num_hidden_layers)
            } else {
                format!("model.language_model.layers.{layer}.mlp.experts.{e}")
            };
            for (p, m, shape, sshape) in [
                ("gate_proj", eh.gate, [i, h], [i / 128, h / 128]),
                ("up_proj", eh.up, [i, h], [i / 128, h / 128]),
                ("down_proj", eh.down, [h, i], [h / 128, i / 128]),
            ] {
                let w = unsafe { std::slice::from_raw_parts(m.data, h * i) }.to_vec();
                let s = unsafe { std::slice::from_raw_parts(m.scale_inv as *const u8, ns * 4) }.to_vec();
                for (name, dt, shp, b) in [(format!("{prefix}.{p}.weight"), "F8_E4M3", shape, w), (format!("{prefix}.{p}.weight_scale_inv"), "F32", sshape, s)] {
                    header.insert(name, serde_json::json!({"dtype": dt, "shape": shp, "data_offsets": [off, off + b.len()]}));
                    off += b.len();
                    blobs.push(b);
                }
            }
        }
    }
    let mut hj = serde_json::to_vec(&serde_json::Value::Object(header))?;
    while hj.len() % 8 != 0 {
        hj.push(b' ');
    }
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    f.write_all(&(hj.len() as u64).to_le_bytes())?;
    f.write_all(&hj)?;
    for b in blobs {
        f.write_all(&b)?;
    }
    f.flush()?;
    Ok(())
}
