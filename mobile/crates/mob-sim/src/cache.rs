//! Byte-budgeted expert cache with several replacement policies.
//! Keys are `layer * n_experts + expert`; entry sizes are per layer (UD quants mix types per layer).
use serde::{Deserialize, Serialize};
use std::cmp::Reverse;
use std::collections::BinaryHeap;

#[derive(Clone, Copy, PartialEq, PartialOrd)]
struct F(f64);
impl Eq for F {}
impl Ord for F {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&o.0)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum Policy {
    /// LFU with exponential decay (score ← score·decay per token, +1 per use) — the mob-core / moe-cache policy family
    LfuDecay(f64),
    Lru,
    /// furthest-next-use (Belady/MIN with variable sizes; an upper bound, needs the future → trace only)
    Belady,
    /// static hot set by warm-up frequency, no insertion on miss (misses go through a small streaming buffer)
    Static,
}

impl Policy {
    pub fn parse(s: &str) -> Option<Policy> {
        Some(match s {
            "lfu" => Policy::LfuDecay(0.98),
            "lru" => Policy::Lru,
            "belady" | "opt" => Policy::Belady,
            "static" => Policy::Static,
            _ if s.starts_with("lfu:") => Policy::LfuDecay(s[4..].parse().ok()?),
            _ => return None,
        })
    }
    pub fn name(&self) -> String {
        match self {
            Policy::LfuDecay(d) => format!("lfu{d}"),
            Policy::Lru => "lru".into(),
            Policy::Belady => "belady".into(),
            Policy::Static => "static".into(),
        }
    }
}

pub struct ExpertCache {
    pub policy: Policy,
    pub cap: u64,
    pub used: u64,
    n_experts: usize,
    size_of_layer: Vec<u64>,
    present: Vec<bool>,
    pos: Vec<usize>,
    keys: Vec<u32>,
    score: Vec<f64>,
    last: Vec<u64>,
    /// inflation for LFU-decay: increments grow by 1/decay per token so no global decay pass is needed
    inc: f64,
    /// Belady: per key, sorted future access times; cursor per key
    fut: Vec<Vec<u64>>,
    fut_cur: Vec<usize>,
    pub now: u64,
    heap: BinaryHeap<Reverse<(F, u32)>>,
}

impl ExpertCache {
    pub fn new(policy: Policy, cap: u64, n_experts: usize, size_of_layer: Vec<u64>) -> Self {
        let n = size_of_layer.len() * n_experts;
        ExpertCache {
            policy,
            cap,
            used: 0,
            n_experts,
            size_of_layer,
            present: vec![false; n],
            pos: vec![usize::MAX; n],
            keys: Vec::new(),
            score: vec![0.0; n],
            last: vec![0; n],
            inc: 1.0,
            fut: vec![Vec::new(); n],
            fut_cur: vec![0; n],
            now: 0,
            heap: BinaryHeap::new(),
        }
    }
    pub fn key(&self, layer: usize, e: u16) -> u32 {
        (layer * self.n_experts + e as usize) as u32
    }
    pub fn size(&self, k: u32) -> u64 {
        self.size_of_layer[k as usize / self.n_experts]
    }
    pub fn contains(&self, k: u32) -> bool {
        self.present[k as usize]
    }
    /// Belady: provide the full future access sequence (time, key), time increasing.
    pub fn set_future(&mut self, acc: &[(u64, u32)]) {
        for &(t, k) in acc {
            self.fut[k as usize].push(t);
        }
    }
    fn next_use(&mut self, k: u32) -> u64 {
        let f = &self.fut[k as usize];
        let mut c = self.fut_cur[k as usize];
        while c < f.len() && f[c] <= self.now {
            c += 1;
        }
        self.fut_cur[k as usize] = c;
        if c < f.len() { f[c] } else { u64::MAX }
    }
    /// advance the clock by one token (LFU decay)
    pub fn tick_token(&mut self) {
        if let Policy::LfuDecay(d) = self.policy {
            self.inc /= d;
            if self.inc > 1e200 {
                for s in self.score.iter_mut() {
                    *s /= self.inc;
                }
                self.inc = 1.0;
                self.rebuild();
            }
        }
    }
    pub fn set_time(&mut self, t: u64) {
        self.now = t;
    }
    /// record a use (hit or miss) for scoring
    pub fn touch(&mut self, k: u32) {
        self.score[k as usize] += self.inc;
        self.last[k as usize] = self.now;
        if self.present[k as usize] && self.policy != Policy::Static {
            let v = self.victim_score(k);
            self.heap.push(Reverse((F(v), k)));
        }
    }
    fn victim_score(&mut self, k: u32) -> f64 {
        match self.policy {
            Policy::LfuDecay(_) => self.score[k as usize],
            Policy::Lru => self.last[k as usize] as f64,
            Policy::Belady => -(self.next_use(k) as f64),
            Policy::Static => f64::INFINITY,
        }
    }
    fn remove(&mut self, k: u32) {
        let i = self.pos[k as usize];
        let last = *self.keys.last().unwrap();
        self.keys.swap_remove(i);
        if last != k {
            self.pos[last as usize] = i;
        }
        self.pos[k as usize] = usize::MAX;
        self.present[k as usize] = false;
        self.used -= self.size(k);
    }
    /// Insert k, evicting lowest-score entries not in `protect`. For Belady, refuse insertion if k's next use
    /// is further than every victim's (bypass). Returns false if not inserted.
    pub fn insert(&mut self, k: u32, protect: &[u32]) -> bool {
        if self.present[k as usize] {
            return true;
        }
        let sz = self.size(k);
        if sz > self.cap {
            return false;
        }
        if self.policy == Policy::Static && self.used + sz > self.cap {
            return false;
        }
        let my = self.victim_score(k);
        let mut aside: Vec<Reverse<(F, u32)>> = Vec::new();
        let mut ok = true;
        while self.used + sz > self.cap {
            let Some(Reverse((F(v), c))) = self.heap.pop() else {
                ok = false;
                break;
            };
            if !self.present[c as usize] {
                continue;
            }
            let cur = self.victim_score(c);
            if cur != v {
                continue; // stale entry (a fresher one exists)
            }
            if protect.contains(&c) {
                aside.push(Reverse((F(v), c)));
                continue;
            }
            if self.policy == Policy::Belady && v > my {
                aside.push(Reverse((F(v), c)));
                ok = false; // k is needed later than every candidate victim: bypass
                break;
            }
            self.remove(c);
        }
        for e in aside {
            self.heap.push(e);
        }
        if !ok {
            return false;
        }
        if self.heap.len() > 8 * self.keys.len() + 4096 {
            self.rebuild();
        }
        self.present[k as usize] = true;
        self.pos[k as usize] = self.keys.len();
        self.keys.push(k);
        self.used += sz;
        let v = self.victim_score(k);
        self.heap.push(Reverse((F(v), k)));
        true
    }
    fn rebuild(&mut self) {
        let keys = self.keys.clone();
        self.heap.clear();
        for k in keys {
            let v = self.victim_score(k);
            self.heap.push(Reverse((F(v), k)));
        }
    }
    pub fn len(&self) -> usize {
        self.keys.len()
    }
}
