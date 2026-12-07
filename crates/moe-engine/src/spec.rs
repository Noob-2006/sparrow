//! Greedy MTP speculative decoding on the engine's fast paths (M1 round 2c).
//!
//! Same algorithm as M6's `moe_serve::spec::Generation` for temperature 0, but
//! * drafts and verify use device-side argmax (`mtp_draft_argmax`, `forward_argmax`): 4 bytes per row to the
//!   host instead of 1 MB of logits and a host softmax per row;
//! * the adaptive controller uses **measured** wall times: an EMA of the draft time and of the verify time per
//!   verify length T = k+1 (T = 1 is a plain step), and EMAs of the conditional acceptance per depth. It picks
//!   the k (0..=max_k) that maximises expected tokens per second. Depths that are not used are re-measured
//!   every `explore_every` steps, so a k that starts paying (e.g. on repetitive text) is found again.
use crate::engine::MoeEngine;
use anyhow::Result;
use moe_api::{CausalLm, Hidden, SeqId};
use std::time::Instant;

#[derive(Debug, Clone, Default)]
pub struct GreedyStats {
    pub steps: u64,
    pub forwards: u64,
    pub drafted_at: [u64; 3],
    pub accepted_at: [u64; 3],
    pub emitted: u64,
    /// steps per chosen k (0..=3)
    pub k_hist: [u64; 4],
    pub draft_s: f64,
    pub verify_s: [f64; 4],
    pub verify_n: [u64; 4],
}

impl GreedyStats {
    pub fn tokens_per_forward(&self) -> f64 {
        self.emitted as f64 / self.forwards.max(1) as f64
    }
    pub fn acceptance(&self) -> f64 {
        self.accepted_at.iter().sum::<u64>() as f64 / self.drafted_at.iter().sum::<u64>().max(1) as f64
    }
    pub fn summary(&self) -> String {
        let ms = |i: usize| if self.verify_n[i] > 0 { 1e3 * self.verify_s[i] / self.verify_n[i] as f64 } else { 0.0 };
        format!(
            "{} forwards, {:.2} tok/forward, acceptance {:.1}% (per depth {:?}/{:?}), k chosen {:?}, verify ms T=1..4 {:.1}/{:.1}/{:.1}/{:.1}, draft {:.2} ms",
            self.forwards,
            self.tokens_per_forward(),
            100.0 * self.acceptance(),
            self.accepted_at,
            self.drafted_at,
            self.k_hist,
            ms(0),
            ms(1),
            ms(2),
            ms(3),
            1e3 * self.draft_s / self.drafted_at.iter().sum::<u64>().max(1) as f64
        )
    }
}

pub struct GreedySpec {
    pub seq: SeqId,
    pub max_k: usize,
    pub adaptive: bool,
    pub explore_every: u64,
    pending: u32,
    hidden: Hidden,
    /// conditional acceptance per depth (EMA)
    alpha: [f64; 3],
    /// EMA wall times (s): draft call, verify of T = 1..=4 tokens
    t_draft: f64,
    t_verify: [f64; 4],
    measured: [bool; 4],
    ema: f64,
    pub stats: GreedyStats,
}

fn row(h: &Hidden, r: usize) -> Hidden {
    Hidden { ptr: h.ptr.offset(r * h.dim * 2), n_tokens: 1, dim: h.dim }
}

impl GreedySpec {
    /// Prefill `prompt` (a sequence adopted from a persisted prefix only runs the rest) and pick the first token.
    pub fn start(eng: &mut MoeEngine, prompt: &[u32], max_k: usize, adaptive: bool) -> Result<(Self, u32)> {
        let seq = eng.new_seq()?;
        let out = match eng.forward(seq, prompt, false) {
            Ok(o) => o,
            Err(e) => {
                eng.free_seq(seq);
                return Err(e);
            }
        };
        let first = crate::engine::argmax(&out.logits);
        let g = Self {
            seq,
            max_k: max_k.min(3),
            adaptive,
            explore_every: 32,
            pending: first,
            hidden: row(&out.last_hidden, out.n_out - 1),
            alpha: [0.75, 0.64, 0.62],
            t_draft: 0.0,
            t_verify: [0.0; 4],
            measured: [false; 4],
            ema: 0.1,
            stats: GreedyStats { forwards: 1, emitted: 1, ..Default::default() },
        };
        Ok((g, first))
    }

    pub fn finish(self, eng: &mut MoeEngine) -> GreedyStats {
        eng.free_seq(self.seq);
        self.stats
    }

    fn choose_k(&self, max_k: usize) -> usize {
        if !self.adaptive {
            return max_k;
        }
        // explore: re-measure an unused depth now and then
        let s = self.stats.steps;
        if max_k > 0 && s % self.explore_every == self.explore_every - 1 {
            return 1 + ((s / self.explore_every) as usize % max_k);
        }
        let t1 = if self.measured[0] { self.t_verify[0] } else { 0.02 };
        let tv = |t: usize| -> f64 {
            if self.measured[t - 1] {
                self.t_verify[t - 1]
            } else {
                // prior: a verify of T tokens costs ~(1 + 0.27 (T-1)) plain steps
                t1 * (1.0 + 0.27 * (t - 1) as f64)
            }
        };
        let td = if self.t_draft > 0.0 { self.t_draft } else { 0.12 * t1 };
        let mut best = (0usize, 1.0 / tv(1));
        let mut expected = 1.0;
        let mut prod = 1.0;
        for k in 1..=max_k {
            prod *= self.alpha[k - 1];
            expected += prod;
            let rate = expected / (k as f64 * td + tv(k + 1));
            if rate > best.1 * 1.001 {
                best = (k, rate);
            }
        }
        best.0
    }

    fn note_verify(&mut self, t: usize, dt: f64) {
        let i = t - 1;
        self.t_verify[i] = if self.measured[i] { (1.0 - self.ema) * self.t_verify[i] + self.ema * dt } else { dt };
        self.measured[i] = true;
        self.stats.verify_s[i] += dt;
        self.stats.verify_n[i] += 1;
    }

    /// Generate the next 1..=k+1 tokens (at most `budget`).
    pub fn step(&mut self, eng: &mut MoeEngine, budget: usize) -> Result<Vec<u32>> {
        self.stats.steps += 1;
        let max_k = budget.saturating_sub(1).min(self.max_k);
        let mut k = self.choose_k(max_k);
        // 1. draft chain (falls back to a plain step if the MTP cache is not usable)
        let mut drafts = Vec::with_capacity(k);
        if k > 0 {
            let t0 = Instant::now();
            let mut h = self.hidden;
            let mut tok = self.pending;
            for _ in 0..k {
                match eng.mtp_draft_argmax(self.seq, &h, tok) {
                    Ok((d, nh)) => {
                        drafts.push(d);
                        h = nh;
                        tok = d;
                    }
                    Err(_) => break,
                }
            }
            let dt = t0.elapsed().as_secs_f64();
            if !drafts.is_empty() {
                let per = dt / drafts.len() as f64;
                self.t_draft = if self.t_draft > 0.0 { (1.0 - self.ema) * self.t_draft + self.ema * per } else { per };
                self.stats.draft_s += dt;
            }
            k = drafts.len();
        }
        self.stats.k_hist[k] += 1;
        // 2. verify (k = 0: plain step)
        let mut input = Vec::with_capacity(k + 1);
        input.push(self.pending);
        input.extend_from_slice(&drafts);
        let n0 = eng.seq_len(self.seq);
        let t0 = Instant::now();
        let (am, hid) = eng.forward_argmax(self.seq, &input)?;
        self.stats.forwards += 1;
        // 3. accept the longest matching prefix
        let mut accepted = 0;
        while accepted < k && am[accepted] == drafts[accepted] {
            accepted += 1;
        }
        let emitted: Vec<u32> = am[..=accepted].to_vec();
        // 4. rollback
        if accepted < k {
            eng.truncate(self.seq, n0 + 1 + accepted)?;
        }
        self.note_verify(k + 1, t0.elapsed().as_secs_f64());
        self.hidden = row(&hid, accepted);
        self.pending = *emitted.last().unwrap();
        for d in 0..k {
            self.stats.drafted_at[d] += 1;
            let hit = d < accepted;
            if hit {
                self.stats.accepted_at[d] += 1;
            }
            self.alpha[d] = (1.0 - self.ema) * self.alpha[d] + self.ema * if hit { 1.0 } else { 0.0 };
            if !hit {
                break; // deeper depths were not evaluated conditionally
            }
        }
        self.stats.emitted += emitted.len() as u64;
        Ok(emitted)
    }
}
