//! Pure (CPU-only) residency policy shared by the real GPU cache and the offline simulator:
//! LFU with exponential decay, slot table with pins / position-based protection, victim selection
//! with prefetch admission control, and the (token, layer) position clock.
use moe_api::ExpertId;
use std::collections::HashMap;

/// Monotone decode position: `token * 64 + layer` (layers <= 41 < 64).
pub type Pos = u64;
pub const POS_LAYER_BITS: u64 = 64;

/// Tracks the current (token step, layer) from the order of `observe(layer, ..)` calls.
#[derive(Debug, Clone, Default)]
pub struct PosClock {
    pub token: u64,
    pub layer: Option<usize>,
}
impl PosClock {
    /// A new layer was observed; a layer index <= the previous one starts a new token step.
    pub fn advance(&mut self, layer: usize) {
        if let Some(prev) = self.layer {
            if layer <= prev {
                self.token += 1;
            }
        }
        self.layer = Some(layer);
    }
    pub fn now(&self) -> Pos {
        self.token * POS_LAYER_BITS + self.layer.unwrap_or(0) as u64
    }
    /// Position at which a hint for `layer` will be consumed: this step if the layer is still
    /// ahead, otherwise the next step.
    pub fn target(&self, layer: usize) -> Pos {
        match self.layer {
            Some(cur) if layer <= cur => (self.token + 1) * POS_LAYER_BITS + layer as u64,
            _ => self.token * POS_LAYER_BITS + layer as u64,
        }
    }
}

/// LFU with exponential decay (per token step), stored in a scaled domain so that comparing
/// two experts is a single f64 compare: `scaled = score * decay^-tick_of_update` (renormalised
/// before it overflows). True score at tick `t` = `scaled * decay^t`.
#[derive(Debug, Clone)]
pub struct DecayLfu {
    scaled: Vec<f64>,
    num_experts: usize,
    decay: f64,
    /// decay^-tick
    growth: f64,
    tick: u64,
}
impl DecayLfu {
    pub fn new(num_layers: usize, num_experts: usize, decay: f64) -> Self {
        assert!(decay > 0.0 && decay <= 1.0);
        Self { scaled: vec![0.0; num_layers * num_experts], num_experts, decay, growth: 1.0, tick: 0 }
    }
    #[inline]
    pub fn idx(&self, id: ExpertId) -> usize {
        id.layer as usize * self.num_experts + id.expert as usize
    }
    /// Advance the decay clock to token `tick` (monotone).
    pub fn set_tick(&mut self, tick: u64) {
        while self.tick < tick {
            self.tick += 1;
            self.growth /= self.decay;
            if self.growth > 1e200 {
                let k = 1.0 / self.growth;
                for s in &mut self.scaled {
                    *s *= k;
                }
                self.growth = 1.0;
            }
        }
    }
    /// Add `amount` (in current-tick units) to the expert's score.
    #[inline]
    pub fn touch(&mut self, id: ExpertId, amount: f64) {
        let i = self.idx(id);
        self.scaled[i] += amount * self.growth;
    }
    /// Comparable key (same units for all experts at any instant).
    #[inline]
    pub fn key(&self, id: ExpertId) -> f64 {
        self.scaled[self.idx(id)]
    }
    /// Key that an extra `amount` (current units) would add.
    #[inline]
    pub fn key_of_amount(&self, amount: f64) -> f64 {
        amount * self.growth
    }
    /// True decayed score at the current tick.
    pub fn score(&self, id: ExpertId) -> f64 {
        self.key(id) / self.growth
    }
    pub fn tick(&self) -> u64 {
        self.tick
    }
}

#[derive(Debug)]
pub struct Slot<P> {
    pub id: Option<ExpertId>,
    /// Static hot set: never evicted.
    pub pinned: bool,
    /// Not evictable while `now <= protect_until` (pending prefetch target / current-layer use).
    pub protect_until: Pos,
    /// Filled by a prefetch and not yet hit (for `prefetch_useful`).
    pub prefetched_unused: bool,
    pub payload: P,
}

/// Slot table: fixed number of equally sized slots, map expert -> slot, free list.
#[derive(Debug)]
pub struct SlotTable<P> {
    pub slots: Vec<Slot<P>>,
    pub map: HashMap<ExpertId, usize>,
    free: Vec<usize>,
}

impl<P: Default> SlotTable<P> {
    pub fn new(capacity: usize) -> Self {
        let slots = (0..capacity)
            .map(|_| Slot { id: None, pinned: false, protect_until: 0, prefetched_unused: false, payload: P::default() })
            .collect();
        Self { slots, map: HashMap::with_capacity(capacity * 2), free: (0..capacity).rev().collect() }
    }
}
impl<P> SlotTable<P> {
    pub fn capacity(&self) -> usize {
        self.slots.len()
    }
    pub fn resident(&self) -> usize {
        self.map.len()
    }
    pub fn lookup(&self, id: ExpertId) -> Option<usize> {
        self.map.get(&id).copied()
    }
    pub fn pop_free(&mut self) -> Option<usize> {
        self.free.pop()
    }
    pub fn n_free(&self) -> usize {
        self.free.len()
    }
    pub fn n_pinned(&self) -> usize {
        self.slots.iter().filter(|s| s.pinned).count()
    }
    /// Pick the eviction victim: min LFU key among occupied, unpinned, unprotected slots that pass
    /// `can_evict` (the expensive check, evaluated only for slots that would improve the minimum).
    /// With `admit_below = Some(k)` only victims with key < k are accepted (prefetch admission).
    pub fn victim(
        &mut self,
        lfu: &DecayLfu,
        now: Pos,
        admit_below: Option<f64>,
        mut can_evict: impl FnMut(&mut Slot<P>) -> bool,
    ) -> Option<usize> {
        let mut best: Option<(f64, usize)> = None;
        for (i, s) in self.slots.iter_mut().enumerate() {
            let Some(id) = s.id else { continue };
            if s.pinned || s.protect_until >= now {
                continue;
            }
            let k = lfu.key(id);
            if let Some(lim) = admit_below {
                if k >= lim {
                    continue;
                }
            }
            if let Some((bk, _)) = best {
                if k >= bk {
                    continue;
                }
            }
            if can_evict(s) {
                best = Some((k, i));
            }
        }
        best.map(|(_, i)| i)
    }
    /// Remove the expert in slot `i` (slot stays allocated to the caller for reuse).
    pub fn evict(&mut self, i: usize) -> Option<ExpertId> {
        let s = &mut self.slots[i];
        let id = s.id.take();
        if let Some(id) = id {
            self.map.remove(&id);
        }
        s.pinned = false;
        s.prefetched_unused = false;
        s.protect_until = 0;
        id
    }
    pub fn assign(&mut self, i: usize, id: ExpertId) {
        debug_assert!(self.slots[i].id.is_none());
        self.slots[i].id = Some(id);
        self.map.insert(id, i);
    }
    /// Return slot `i` (already evicted / never assigned) to the free list.
    pub fn release(&mut self, i: usize) {
        self.evict(i);
        self.free.push(i);
    }
}

/// Pick the experts used most often in `counts` (flat [layer*E + e]) as a static hot set.
pub fn top_experts(counts: &[u64], num_experts: usize, n: usize) -> Vec<ExpertId> {
    let mut v: Vec<(u64, usize)> = counts.iter().copied().enumerate().map(|(i, c)| (c, i)).filter(|x| x.0 > 0).collect();
    v.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    v.truncate(n);
    v.into_iter().map(|(_, i)| ExpertId::new(i / num_experts, i % num_experts)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lfu_decay_orders_recent_over_old() {
        let mut l = DecayLfu::new(1, 4, 0.5);
        let (a, b) = (ExpertId::new(0, 0), ExpertId::new(0, 1));
        for _ in 0..3 {
            l.touch(a, 1.0);
        }
        l.set_tick(4); // a's 3 hits decay to 3/16
        l.touch(b, 1.0);
        assert!(l.key(b) > l.key(a));
        assert!((l.score(a) - 3.0 / 16.0).abs() < 1e-9);
        // renormalisation path
        l.set_tick(2000);
        assert!(l.score(b).is_finite() && l.score(b) >= 0.0);
    }

    #[test]
    fn victim_respects_pins_protection_and_admission() {
        let mut lfu = DecayLfu::new(1, 8, 1.0);
        let mut t: SlotTable<()> = SlotTable::new(4);
        for e in 0..4 {
            let i = t.pop_free().unwrap();
            t.assign(i, ExpertId::new(0, e));
            lfu.touch(ExpertId::new(0, e), (e + 1) as f64);
        }
        let s0 = t.lookup(ExpertId::new(0, 0)).unwrap();
        t.slots[s0].pinned = true;
        let s1 = t.lookup(ExpertId::new(0, 1)).unwrap();
        t.slots[s1].protect_until = 10;
        // expert 2 (score 3) is the coldest evictable one
        let v = t.victim(&lfu, 5, None, |_| true).unwrap();
        assert_eq!(t.slots[v].id, Some(ExpertId::new(0, 2)));
        // admission: an incoming key of 2.5 cannot displace score >= 3
        assert!(t.victim(&lfu, 5, Some(2.5), |_| true).is_none());
        // after protection expires expert 1 (score 2) is chosen
        let v = t.victim(&lfu, 11, None, |_| true).unwrap();
        assert_eq!(t.slots[v].id, Some(ExpertId::new(0, 1)));
        // can_evict veto
        let v = t.victim(&lfu, 11, None, |s| s.id != Some(ExpertId::new(0, 1))).unwrap();
        assert_eq!(t.slots[v].id, Some(ExpertId::new(0, 2)));
    }

    #[test]
    fn pos_clock_targets() {
        let mut c = PosClock::default();
        c.advance(0);
        c.advance(5);
        assert_eq!(c.target(7), 7);
        assert_eq!(c.target(3), 64 + 3);
        c.advance(0);
        assert_eq!(c.token, 1);
        assert_eq!(c.now(), 64);
    }
}
