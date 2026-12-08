//! Speculative decoding correctness on the mock CausalLm:
//! * greedy output is token-identical with and without speculation (all k, qualities, modes)
//! * sampling output distribution equals the exact target distribution (rejection rule)
//! * rollback keeps the model's sequence consistent; hints reach `hint_experts`
//! * measured speedup / acceptance on the mock cost model
use moe_api::{CausalLm, ExpertId};
use moe_serve::mock::{MockCost, MockLm};
use moe_serve::sampler::{PenaltyState, Sampler, SamplingParams};
use moe_serve::spec::{DraftHinter, Generation, SpecConfig, TokenExpertTable, generate};
use std::collections::HashMap;
use std::time::{Duration, Instant};

fn no_spec() -> SpecConfig {
    SpecConfig { enabled: false, ..Default::default() }
}

#[test]
fn greedy_identical_with_and_without_speculation() {
    let prompt = [3u32, 14, 15, 9, 2, 6];
    let mut checked = 0;
    for params in [
        SamplingParams::greedy(),
        SamplingParams { repetition_penalty: 1.3, presence_penalty: 0.4, frequency_penalty: 0.2, ..SamplingParams::greedy() },
    ] {
        let mut base_lm = MockLm::hash(97, 0.0);
        let (base, _) = generate(&mut base_lm, &prompt, params.clone(), no_spec(), 120, &[]).unwrap();
        assert_eq!(base.len(), 120);
        for q in [0.0f32, 0.3, 0.7, 0.95, 1.0] {
            for k in 1..=3 {
                for adaptive in [false, true] {
                    for chain in [true, false] {
                        for reuse in [false, true] {
                            if chain && reuse {
                                continue;
                            }
                            let mut lm = MockLm::hash(97, q);
                            lm.chain_supported = chain;
                            let cfg = SpecConfig { enabled: true, max_k: k, adaptive, reuse_hidden_for_chain: reuse, ..Default::default() };
                            let (out, st) = generate(&mut lm, &prompt, params.clone(), cfg, 120, &[]).unwrap();
                            assert_eq!(out, base, "q={q} k={k} adaptive={adaptive} chain={chain} reuse={reuse}");
                            if q == 1.0 && (chain || k == 1) {
                                assert_eq!(st.accepted, st.drafted, "perfect drafts must all be accepted");
                            }
                            if q == 0.0 {
                                // wrong-context drafts are almost never right
                                assert!(st.acceptance_rate() < 0.3, "acc {}", st.acceptance_rate());
                            }
                            checked += 1;
                        }
                    }
                }
            }
        }
    }
    eprintln!("[spec] greedy equivalence: {checked} configurations identical to non-speculative output");
}

#[test]
fn rollback_keeps_sequence_consistent_and_stop_ids_work() {
    let prompt = [1u32, 2, 3];
    let mut lm = MockLm::hash(50, 0.6);
    let cfg = SpecConfig { enabled: true, max_k: 3, adaptive: false, ..Default::default() };
    let (mut g, first) = Generation::start(&mut lm, &prompt, SamplingParams::greedy(), cfg, None).unwrap();
    let mut out = vec![first];
    while out.len() < 200 {
        let toks = g.step(&mut lm, 200 - out.len()).unwrap();
        assert!(!toks.is_empty() && toks.len() <= 4);
        out.extend(toks);
        // the model holds prompt + every emitted token except the pending (last) one
        let mut expect = prompt.to_vec();
        expect.extend_from_slice(&out[..out.len() - 1]);
        assert_eq!(lm.tokens(g.seq), &expect[..]);
    }
    assert!(g.stats.drafted > 0 && g.stats.accepted > 0 && g.stats.accepted < g.stats.drafted);
    assert!(lm.stats.truncates > 0);
    let seq = g.seq;
    let st = g.finish(&mut lm);
    assert_eq!(lm.seq_len(seq), 0, "sequence freed");
    assert_eq!(st.forwards, lm.stats.forwards);
    // stop id
    let stop = out[37];
    let mut lm2 = MockLm::hash(50, 0.6);
    let (o2, _) = generate(&mut lm2, &prompt, SamplingParams::greedy(), SpecConfig::default(), 200, &[stop]).unwrap();
    let first_stop = out.iter().position(|&t| t == stop).unwrap();
    assert_eq!(o2, out[..=first_stop].to_vec());
}

/// Exact probability of every length-`n` continuation under the sampler's target distribution.
fn exact_joint(lm: &MockLm, params: &SamplingParams, prompt: &[u32], n: usize, vocab: u32) -> HashMap<Vec<u32>, f64> {
    let s = Sampler::new(params.clone());
    let mut out = HashMap::new();
    fn rec(
        lm: &MockLm,
        s: &Sampler,
        ctx: &mut Vec<u32>,
        pen: &mut PenaltyState,
        seqv: &mut Vec<u32>,
        p: f64,
        n: usize,
        vocab: u32,
        out: &mut HashMap<Vec<u32>, f64>,
    ) {
        if seqv.len() == n {
            out.insert(seqv.clone(), p);
            return;
        }
        let d = s.distribution(&lm.true_logits(ctx), pen);
        for t in 0..vocab {
            let pt = d.prob(t) as f64;
            if pt == 0.0 {
                continue;
            }
            ctx.push(t);
            seqv.push(t);
            pen.push(t);
            rec(lm, s, ctx, pen, seqv, p * pt, n, vocab, out);
            pen.pop(t);
            seqv.pop();
            ctx.pop();
        }
    }
    let mut pen = PenaltyState::new(params, prompt);
    rec(lm, &s, &mut prompt.to_vec(), &mut pen, &mut vec![], 1.0, n, vocab, &mut out);
    out
}

fn tv(emp: &HashMap<Vec<u32>, usize>, n: usize, exact: &HashMap<Vec<u32>, f64>) -> f64 {
    let mut keys: std::collections::HashSet<&Vec<u32>> = exact.keys().collect();
    keys.extend(emp.keys());
    0.5 * keys.iter().map(|k| (emp.get(*k).copied().unwrap_or(0) as f64 / n as f64 - exact.get(*k).copied().unwrap_or(0.0)).abs()).sum::<f64>()
}

#[test]
fn sampling_distribution_matches_target_with_speculation() {
    // (vocab, tokens measured, params, spec config)
    let configs: Vec<(usize, usize, SamplingParams, SpecConfig, bool)> = vec![
        (4, 4, SamplingParams { temperature: 1.0, ..Default::default() }, SpecConfig { max_k: 3, adaptive: false, ..Default::default() }, true),
        (
            5,
            4,
            SamplingParams { temperature: 0.8, top_k: 4, top_p: 0.9, presence_penalty: 0.5, repetition_penalty: 1.2, ..Default::default() },
            SpecConfig { max_k: 3, adaptive: true, ..Default::default() },
            true,
        ),
        // no chain support, deeper drafts re-use the main hidden (bad q) - must still be exact
        (3, 5, SamplingParams { temperature: 1.2, min_p: 0.05, ..Default::default() }, SpecConfig { max_k: 3, adaptive: false, reuse_hidden_for_chain: true, ..Default::default() }, false),
    ];
    let prompt = [1u32, 0, 2];
    let n_runs = 40_000usize;
    for (ci, (vocab, ntok, params, spec, chain)) in configs.into_iter().enumerate() {
        let lm0 = MockLm::hash(vocab, 0.5);
        let exact = exact_joint(&lm0, &params, &prompt, ntok, vocab as u32);
        let total: f64 = exact.values().sum();
        assert!((total - 1.0).abs() < 1e-4, "exact sums to {total}");
        let mut res = vec![];
        for use_spec in [false, true] {
            let mut lm = MockLm::hash(vocab, 0.5);
            lm.chain_supported = chain;
            let mut emp: HashMap<Vec<u32>, usize> = HashMap::new();
            let mut acc = (0u64, 0u64);
            for seed in 0..n_runs as u64 {
                let p = SamplingParams { seed: Some(seed * 7919 + ci as u64), ..params.clone() };
                let cfg = if use_spec { spec.clone() } else { no_spec() };
                let (out, st) = generate(&mut lm, &prompt, p, cfg, ntok + 3, &[]).unwrap();
                acc.0 += st.drafted;
                acc.1 += st.accepted;
                *emp.entry(out[..ntok].to_vec()).or_insert(0) += 1;
            }
            let d = tv(&emp, n_runs, &exact);
            res.push((use_spec, d, if acc.0 > 0 { acc.1 as f64 / acc.0 as f64 } else { 0.0 }));
        }
        eprintln!(
            "[spec] dist cfg{ci} V={vocab} joint of {ntok} tokens ({} outcomes), {n_runs} runs: TV(plain)={:.4} TV(spec)={:.4} acceptance={:.2}",
            exact.len(),
            res[0].1,
            res[1].1,
            res[1].2
        );
        // expected TV of an empirical distribution from n_runs samples (pure sampling noise)
        let noise: f64 = 0.5 * exact.values().map(|&p| (2.0 * p * (1.0 - p) / (std::f64::consts::PI * n_runs as f64)).sqrt()).sum::<f64>();
        eprintln!("[spec]   expected TV from sampling noise alone: {noise:.4}");
        for (s, d, _) in &res {
            assert!(*d < 1.5 * noise + 0.003, "cfg{ci} spec={s}: TV {d} vs noise {noise}");
        }
        assert!(res[1].2 > 0.05 && res[1].2 < 0.999, "cfg{ci}: drafts must be partly rejected, acc {}", res[1].2);
    }
}

struct RecordingHinter(std::sync::Arc<std::sync::Mutex<Vec<Vec<(u32, f32)>>>>);
impl DraftHinter for RecordingHinter {
    fn hints(&mut self, drafts: &[(u32, f32)]) -> Vec<(ExpertId, f32)> {
        self.0.lock().unwrap().push(drafts.to_vec());
        drafts.iter().map(|&(t, p)| (ExpertId::new(1, t as usize % 16), p)).collect()
    }
}

#[test]
fn draft_hints_reach_hint_experts() {
    let rec = std::sync::Arc::new(std::sync::Mutex::new(vec![]));
    let mut lm = MockLm::hash(40, 0.8);
    let cfg = SpecConfig { max_k: 2, adaptive: false, ..Default::default() };
    let (mut g, _) = Generation::start(&mut lm, &[1, 2], SamplingParams::greedy(), cfg, Some(Box::new(RecordingHinter(rec.clone())))).unwrap();
    for _ in 0..10 {
        g.step(&mut lm, 100).unwrap();
    }
    g.finish(&mut lm);
    let calls = rec.lock().unwrap();
    assert_eq!(calls.len(), 10);
    assert!(calls.iter().all(|d| d.len() == 2 && d.iter().all(|&(_, p)| p == 1.0)));
    assert_eq!(lm.stats.hint_calls, 10);
    assert!(!lm.last_hints.is_empty());

    let mut t = TokenExpertTable::from_json(r#"{"5": [[0, 3, 0.9], [1, 7, 0.5]], "6": [[0, 3, 0.4]]}"#).unwrap();
    let h = t.hints(&[(5, 0.5), (6, 1.0), (9, 1.0)]);
    assert_eq!(h, vec![(ExpertId::new(0, 3), 0.45), (ExpertId::new(1, 7), 0.25)]);
}

#[test]
fn adaptive_k_tracks_acceptance() {
    for (q, expect_hi) in [(0.95f32, true), (0.05, false)] {
        let mut lm = MockLm::hash(64, q);
        let (mut g, _) = Generation::start(&mut lm, &[7, 8], SamplingParams::greedy(), SpecConfig::default(), None).unwrap();
        for _ in 0..200 {
            g.step(&mut lm, 1000).unwrap();
        }
        let k = g.kctl.choose(&g.cfg, 3);
        eprintln!("[spec] adaptive k: draft quality {q} -> alpha {:?} -> k={k}, acceptance {:.2}", g.kctl.alpha, g.stats.acceptance_rate());
        if expect_hi {
            assert_eq!(k, 3);
        } else {
            // measured-cost mode (round 4) may also pick a plain step (k = 0) for useless drafts
            assert!(k <= 1, "k={k}");
        }
        g.finish(&mut lm);
    }
}

#[test]
fn speedup_on_mock_cost_model() {
    // cost model roughly shaped like the target machine: a decode forward is weight-bandwidth bound
    // (fixed cost), extra verify tokens are cheap, an MTP step is ~1/12 of a forward.
    let cost = MockCost { forward: Duration::from_millis(6), per_token: Duration::from_micros(150), mtp: Duration::from_micros(500) };
    let n = 150;
    let prompt: Vec<u32> = (0..32).map(|i| (i * 7 % 64) as u32).collect();
    let mut rows = vec![];
    for (label, cfg, q) in [
        ("no-spec", no_spec(), 0.8f32),
        ("k=1", SpecConfig { max_k: 1, adaptive: false, ..Default::default() }, 0.8),
        ("k=3 fixed", SpecConfig { max_k: 3, adaptive: false, ..Default::default() }, 0.8),
        ("k adaptive", SpecConfig::default(), 0.8),
        ("k adaptive, q=0.3", SpecConfig::default(), 0.3),
    ] {
        let mut lm = MockLm::hash(64, q);
        lm.cost = cost;
        let t = Instant::now();
        let (out, st) = generate(&mut lm, &prompt, SamplingParams::greedy(), cfg, n, &[]).unwrap();
        let dt = t.elapsed().as_secs_f64();
        rows.push((label, out.len() as f64 / dt, st.acceptance_rate(), st.tokens_per_forward()));
    }
    for r in &rows {
        eprintln!("[spec] mock speed {:<18} {:6.1} tok/s  acceptance {:.2}  tokens/forward {:.2}", r.0, r.1, r.2, r.3);
    }
    let base = rows[0].1;
    assert!(rows[3].1 > 1.5 * base, "adaptive spec should be >1.5x faster at q=0.8");
    assert!(rows[4].1 > 0.9 * base, "low-quality drafts must not slow down much");
}
