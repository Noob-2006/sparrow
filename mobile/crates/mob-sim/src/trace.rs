//! Routing traces. Reads the PC engine format (crates/moe-cache/src/trace.rs, magic "MOETRC01"):
//!   header 32 B: magic, u32 version=1, u32 num_layers, u32 num_experts, u32 top_k, u64 reserved;
//!   records: u8 tag 1 = STEP {u32 n, n × u32 token}; tag 2 = ROUTING {u16 layer, u32 n, u8 has_w, n·k × u16 ids, [n·k × f32]}.
//! The simulator consumes a flat decode sequence: one entry per generated token with per-layer top-k ids.
//! Multi-token steps (prefill chunks, MTP verify passes) are kept separately (`multi`) for statistics.
use anyhow::{bail, ensure, Context, Result};

#[derive(Clone, Debug)]
pub struct Tok {
    pub id: u32,
    /// routing[layer] = top-k expert ids (layer index as recorded; MTP layer = n_layers if present)
    pub routing: Vec<Vec<u16>>,
}

#[derive(Clone, Debug)]
pub struct MultiStep {
    pub tokens: Vec<u32>,
    /// per layer: n_tokens × k ids
    pub routing: Vec<(usize, Vec<u16>)>,
}

#[derive(Clone, Debug)]
pub struct Trace {
    pub num_layers: usize,
    pub num_experts: usize,
    pub top_k: usize,
    pub decode: Vec<Tok>,
    pub multi: Vec<MultiStep>,
    pub provenance: String,
}

fn rd_u32(b: &[u8], p: &mut usize) -> Result<u32> {
    ensure!(*p + 4 <= b.len(), "truncated");
    let v = u32::from_le_bytes(b[*p..*p + 4].try_into().unwrap());
    *p += 4;
    Ok(v)
}

impl Trace {
    pub fn load(path: &str) -> Result<Self> {
        let b = std::fs::read(path).with_context(|| format!("read {path}"))?;
        if b.starts_with(b"# mob-trace v1") {
            return Self::load_mob_v1(path, &b);
        }
        ensure!(b.len() >= 32 && &b[..8] == b"MOETRC01", "{path}: not a MOETRC01 trace");
        let mut p = 8;
        let ver = rd_u32(&b, &mut p)?;
        ensure!(ver == 1, "trace version {ver}");
        let nl = rd_u32(&b, &mut p)? as usize;
        let ne = rd_u32(&b, &mut p)? as usize;
        let k = rd_u32(&b, &mut p)? as usize;
        p = 32;
        let mut steps: Vec<MultiStep> = Vec::new();
        while p < b.len() {
            let tag = b[p];
            p += 1;
            match tag {
                1 => {
                    let n = rd_u32(&b, &mut p)? as usize;
                    let mut t = Vec::with_capacity(n);
                    for _ in 0..n {
                        t.push(rd_u32(&b, &mut p)?);
                    }
                    steps.push(MultiStep { tokens: t, routing: vec![] });
                }
                2 => {
                    ensure!(p + 7 <= b.len(), "truncated");
                    let layer = u16::from_le_bytes([b[p], b[p + 1]]) as usize;
                    p += 2;
                    let n = rd_u32(&b, &mut p)? as usize;
                    let hw = b[p] != 0;
                    p += 1;
                    let m = n * k;
                    ensure!(p + 2 * m <= b.len(), "truncated routing");
                    let ids: Vec<u16> = (0..m).map(|i| u16::from_le_bytes([b[p + 2 * i], b[p + 2 * i + 1]])).collect();
                    p += 2 * m;
                    if hw {
                        p += 4 * m;
                    }
                    if steps.is_empty() {
                        steps.push(MultiStep { tokens: vec![], routing: vec![] });
                    }
                    steps.last_mut().unwrap().routing.push((layer, ids));
                }
                t => bail!("{path}: corrupt tag {t} at {p}"),
            }
        }
        let mut decode = Vec::new();
        let mut multi = Vec::new();
        for s in steps {
            let n = s.routing.first().map(|r| r.1.len() / k).unwrap_or(0);
            if n == 1 {
                let maxl = s.routing.iter().map(|r| r.0).max().unwrap_or(0);
                let mut routing = vec![Vec::new(); maxl + 1];
                for (l, ids) in s.routing {
                    routing[l] = ids;
                }
                decode.push(Tok { id: s.tokens.first().copied().unwrap_or(u32::MAX), routing });
            } else if n > 1 {
                multi.push(s);
            }
        }
        Ok(Trace { num_layers: nl, num_experts: ne, top_k: k, decode, multi, provenance: path.to_string() })
    }

    /// MA's text format `mob-trace v1` (crates/mob-core/src/trace.rs): T (forward), R (routing), M (MTP) lines.
    /// Token ids are not recorded; positions are used as ids (embed/engram caches then see no reuse: conservative).
    pub fn load_mob_v1(path: &str, b: &[u8]) -> Result<Self> {
        let text = std::str::from_utf8(b)?;
        let mut steps: Vec<(usize, usize, Vec<(usize, usize, Vec<u16>)>)> = Vec::new(); // (pos, ntok, routing)
        let (mut nl, mut ne, mut k) = (0usize, 256usize, 0usize);
        for line in text.lines() {
            let mut it = line.split_whitespace();
            match it.next() {
                Some("T") => {
                    let _step = it.next();
                    let pos: usize = it.next().unwrap_or("0").parse().unwrap_or(0);
                    let ntok: usize = it.next().unwrap_or("1").parse().unwrap_or(1);
                    steps.push((pos, ntok, vec![]));
                }
                Some("R") => {
                    let layer: usize = it.next().context("R layer")?.parse()?;
                    let tok: usize = it.next().context("R tok")?.parse()?;
                    let ids: Vec<u16> = it.filter_map(|x| x.split(':').next()?.parse().ok()).collect();
                    nl = nl.max(layer + 1);
                    k = k.max(ids.len());
                    if let Some(m) = ids.iter().max() {
                        ne = ne.max(*m as usize + 1);
                    }
                    if let Some(s) = steps.last_mut() {
                        s.2.push((layer, tok, ids));
                    }
                }
                _ => {}
            }
        }
        let mut decode = Vec::new();
        let mut multi = Vec::new();
        for (pos, ntok, rs) in steps {
            if rs.is_empty() {
                continue;
            }
            if ntok == 1 {
                let mut routing = vec![Vec::new(); nl];
                for (l, _t, ids) in rs {
                    routing[l] = ids;
                }
                decode.push(Tok { id: pos as u32, routing });
            } else {
                let mut by_layer: Vec<(usize, Vec<u16>)> = Vec::new();
                for (l, _t, ids) in rs {
                    match by_layer.iter_mut().find(|x| x.0 == l) {
                        Some(x) => x.1.extend(ids),
                        None => by_layer.push((l, ids)),
                    }
                }
                multi.push(MultiStep { tokens: (pos..pos + ntok).map(|x| x as u32).collect(), routing: by_layer });
            }
        }
        ensure!(k > 0, "{path}: no routing records");
        Ok(Trace { num_layers: nl, num_experts: ne, top_k: k, decode, multi, provenance: path.to_string() })
    }

    /// Concatenate several traces (different prompts) into one decode sequence.
    pub fn concat(ts: Vec<Trace>) -> Result<Trace> {
        let mut it = ts.into_iter();
        let mut a = it.next().context("no traces")?;
        for t in it {
            ensure!(t.num_layers == a.num_layers && t.num_experts == a.num_experts && t.top_k == a.top_k, "trace shape mismatch");
            a.decode.extend(t.decode);
            a.multi.extend(t.multi);
            a.provenance.push_str(" + ");
            a.provenance.push_str(&t.provenance);
        }
        Ok(a)
    }

    /// Re-map the trace onto a model with a different expert count / layer count (calibration proxies only).
    /// layer l' = l mod L_src; expert e' = e × E'/E (collisions are replaced by the next free id).
    pub fn remap(&self, n_layers: usize, n_experts: usize, top_k: usize) -> Trace {
        let src_l = self.num_layers.min(self.decode.first().map(|t| t.routing.len()).unwrap_or(self.num_layers));
        let decode = self
            .decode
            .iter()
            .map(|t| {
                let routing = (0..n_layers)
                    .map(|l| {
                        let src = &t.routing[l % src_l];
                        let mut out: Vec<u16> = Vec::with_capacity(top_k);
                        for &e in src.iter() {
                            if out.len() == top_k {
                                break;
                            }
                            let mut x = (e as usize * n_experts / self.num_experts) as u16;
                            while out.contains(&x) {
                                x = ((x as usize + 1) % n_experts) as u16;
                            }
                            out.push(x);
                        }
                        let mut x = 0u16;
                        while out.len() < top_k {
                            if !out.contains(&x) {
                                out.push(x);
                            }
                            x += 1;
                        }
                        out
                    })
                    .collect();
                Tok { id: t.id, routing }
            })
            .collect();
        Trace { num_layers: n_layers, num_experts: n_experts, top_k, decode, multi: vec![], provenance: format!("{} remapped to L={n_layers} E={n_experts} k={top_k}", self.provenance) }
    }
}
