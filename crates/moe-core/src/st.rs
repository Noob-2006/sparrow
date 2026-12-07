//! Zero-copy, mmap-backed access to a directory of safetensors shards (`WeightSource`).
use anyhow::{Context, Result, anyhow, bail};
use memmap2::Mmap;
use moe_api::{DType, ModelConfig, TensorView, TextConfig, WeightSource};
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub file: usize,
    pub dtype: DType,
    pub shape: Vec<usize>,
    /// absolute byte range inside the file
    pub start: usize,
    pub end: usize,
}

pub struct SafeTensorsDir {
    pub dir: PathBuf,
    maps: Vec<Mmap>,
    pub files: Vec<PathBuf>,
    index: HashMap<String, TensorInfo>,
    model_config: ModelConfig,
}

fn parse_header(path: &Path, map: &Mmap, file: usize, out: &mut HashMap<String, TensorInfo>) -> Result<()> {
    if map.len() < 8 {
        bail!("{}: too small for safetensors", path.display());
    }
    let n = u64::from_le_bytes(map[0..8].try_into().unwrap()) as usize;
    if 8 + n > map.len() {
        bail!("{}: header length {} exceeds file size (incomplete download?)", path.display(), n);
    }
    let hdr: serde_json::Value = serde_json::from_slice(&map[8..8 + n]).with_context(|| format!("{}: bad header", path.display()))?;
    let obj = hdr.as_object().ok_or_else(|| anyhow!("header not an object"))?;
    let base = 8 + n;
    for (name, v) in obj {
        if name == "__metadata__" {
            continue;
        }
        let dt = v["dtype"].as_str().ok_or_else(|| anyhow!("{name}: no dtype"))?;
        let dtype = match DType::from_safetensors(dt) {
            Some(d) => d,
            None => continue, // unsupported dtype (not used by the text model)
        };
        let shape: Vec<usize> = v["shape"].as_array().ok_or_else(|| anyhow!("{name}: no shape"))?.iter().map(|x| x.as_u64().unwrap() as usize).collect();
        let off = v["data_offsets"].as_array().ok_or_else(|| anyhow!("{name}: no offsets"))?;
        let (s, e) = (off[0].as_u64().unwrap() as usize + base, off[1].as_u64().unwrap() as usize + base);
        if e > map.len() {
            bail!("{}: tensor {name} beyond end of file (incomplete download?)", path.display());
        }
        out.insert(name.clone(), TensorInfo { file, dtype, shape, start: s, end: e });
    }
    Ok(())
}

impl SafeTensorsDir {
    /// Open every `*.safetensors` in `dir` plus `dir/config.json`.
    pub fn open(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        let model_config = ModelConfig::load(dir.join("config.json")).with_context(|| format!("loading {}/config.json", dir.display()))?;
        let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().map(|x| x == "safetensors").unwrap_or(false))
            .collect();
        files.sort();
        if files.is_empty() {
            bail!("no *.safetensors in {}", dir.display());
        }
        Self::open_files(dir, files, model_config)
    }

    pub fn open_files(dir: PathBuf, files: Vec<PathBuf>, model_config: ModelConfig) -> Result<Self> {
        let mut maps = Vec::new();
        let mut index = HashMap::new();
        for (i, f) in files.iter().enumerate() {
            let file = File::open(f).with_context(|| format!("open {}", f.display()))?;
            // SAFETY: read-only mapping; the checkpoint must not be modified while the engine runs.
            let map = unsafe { Mmap::map(&file)? };
            parse_header(f, &map, i, &mut index)?;
            maps.push(map);
        }
        Ok(Self { dir, maps, files, index, model_config })
    }

    pub fn info(&self, name: &str) -> Option<&TensorInfo> {
        self.index.get(name)
    }
    pub fn model_config(&self) -> &ModelConfig {
        &self.model_config
    }
    pub fn contains(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }
    /// Raw bytes of a tensor (lifetime of self).
    pub fn bytes(&self, name: &str) -> Option<&[u8]> {
        let i = self.index.get(name)?;
        Some(&self.maps[i.file][i.start..i.end])
    }
}

impl WeightSource for SafeTensorsDir {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        let i = self.index.get(name)?;
        Some(TensorView { dtype: i.dtype, shape: i.shape.clone(), bytes: &self.maps[i.file][i.start..i.end] })
    }
    fn names(&self) -> Vec<String> {
        let mut v: Vec<String> = self.index.keys().cloned().collect();
        v.sort();
        v
    }
    fn config(&self) -> &TextConfig {
        &self.model_config.text_config
    }
}

/// Name prefixes used by a checkpoint (real: `model.language_model.` / `mtp.`).
#[derive(Debug, Clone)]
pub struct Prefixes {
    pub text: String,
    pub mtp: String,
    pub lm_head: String,
}

impl Prefixes {
    pub fn detect(ws: &dyn WeightSource) -> Result<Self> {
        for p in ["model.language_model.", "model.", ""] {
            if ws.tensor(&format!("{p}embed_tokens.weight")).is_some() {
                return Ok(Self { text: p.to_string(), mtp: "mtp.".to_string(), lm_head: "lm_head.weight".to_string() });
            }
        }
        bail!("cannot find embed_tokens.weight in checkpoint")
    }
    pub fn layer(&self, l: usize, num_layers: usize) -> String {
        if l >= num_layers { format!("{}layers.{}.", self.mtp, l - num_layers) } else { format!("{}layers.{}.", self.text, l) }
    }
}
