//! Trace recorder for MD's simulator. Format `mob-trace v1` (text, one record per line, space separated):
//!
//! ```text
//! # mob-trace v1
//! H <key>=<value> ...                  header: model, quant, ctx, budget, threads, ...
//! T <step> <pos> <ntok> <t_us>         a forward pass starts: step index, first position, batch tokens, time since start
//! R <layer> <tok> <e>:<w> x8           routing of batch token <tok> in <layer> (expert id : renormalized weight)
//! E <tok> <row>:<h|m> x16              engram rows read for batch token <tok> (h = RAM cache hit, m = flash read)
//! C <ev> <layer> <expert>              expert cache event: hit | miss | late | prefetch | evict
//! K <layer> <pos> <n_sel> <cold_blocks> QSA: selected tokens and cold KV blocks read from flash for this query
//! M <drafted> <accepted> <t_us>        MTP speculative step: drafts proposed / accepted
//! S <step> <t_us> <key>=<value> ...    per-forward summary (flash bytes, stalls, ...)
//! ```
use parking_lot::Mutex;
use std::io::Write;
use std::time::Instant;

pub struct Trace {
    w: Mutex<std::io::BufWriter<std::fs::File>>,
    t0: Instant,
    pub routing: bool,
    pub cache: bool,
    pub engram: bool,
}

impl Trace {
    pub fn create(path: &std::path::Path, header: &[(String, String)]) -> std::io::Result<Trace> {
        let mut w = std::io::BufWriter::with_capacity(1 << 20, std::fs::File::create(path)?);
        writeln!(w, "# mob-trace v1")?;
        let h: Vec<String> = header.iter().map(|(k, v)| format!("{k}={}", v.replace(' ', "_"))).collect();
        writeln!(w, "H {}", h.join(" "))?;
        Ok(Trace { w: Mutex::new(w), t0: Instant::now(), routing: true, cache: true, engram: true })
    }
    pub fn us(&self) -> u64 {
        self.t0.elapsed().as_micros() as u64
    }
    pub fn line(&self, s: &str) {
        let _ = writeln!(self.w.lock(), "{s}");
    }
    pub fn forward(&self, step: u64, pos: usize, ntok: usize) {
        self.line(&format!("T {step} {pos} {ntok} {}", self.us()));
    }
    pub fn route(&self, layer: usize, tok: usize, experts: &[(usize, f32)]) {
        if !self.routing {
            return;
        }
        let mut s = format!("R {layer} {tok}");
        for (e, w) in experts {
            s += &format!(" {e}:{w:.4}");
        }
        self.line(&s);
    }
    pub fn engram(&self, tok: usize, rows: &[(u64, bool)]) {
        if !self.engram {
            return;
        }
        let mut s = format!("E {tok}");
        for (r, h) in rows {
            s += &format!(" {r}:{}", if *h { 'h' } else { 'm' });
        }
        self.line(&s);
    }
    pub fn cache_event(&self, ev: &str, layer: u16, e: u16) {
        if self.cache {
            self.line(&format!("C {ev} {layer} {e}"));
        }
    }
    pub fn kv(&self, layer: usize, pos: usize, n_sel: usize, cold: usize) {
        self.line(&format!("K {layer} {pos} {n_sel} {cold}"));
    }
    pub fn mtp(&self, drafted: usize, accepted: usize) {
        self.line(&format!("M {drafted} {accepted} {}", self.us()));
    }
    pub fn flush(&self) {
        let _ = self.w.lock().flush();
    }
}

impl Drop for Trace {
    fn drop(&mut self) {
        self.flush();
    }
}
