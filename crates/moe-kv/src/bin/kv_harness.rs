//! Standalone long-context harness for moe-kv: N full-attention layers (mock weights through the production
//! loader, or real ones with --weights) driven with synthetic correlated hidden states.
//!
//!   kv_harness --layers 11 --ctx 32768,131072,524288,1048576 [--decode 32] [--synth] [--hot B] [--warm B]
//!              [--idx fp8|q4|tq4|bf16] [--kv fp8|k8v4|k8v3|k5v4|tq4|k4v3|tq3] [--chunk 512] [--persist FILE] [--load FILE]
//!              [--promote N (blocks/layer/step, 0=off)] [--no-chunk-select] [--no-mma-attn] [--seed S] [--drift D]
//!
//! Prefill: chunks of `--chunk` tokens through every layer (attention only), tok/s per checkpoint window.
//! Decode: at every checkpoint, `--decode` timed steps through every layer (GPU ms/token = sum over layers).
//! --synth: fill the KV state directly (random keys; worst case for selection locality), decode only.
use anyhow::{bail, Context, Result};
use half::bf16;
use moe_api::{DeviceBuffer, FullAttention, Hidden, Stream};
use moe_kv::ffi::GpuTimer;
use moe_kv::mock::{attn_prefix, test_config, MockWeights, Rng};
use moe_kv::weights::read_layer;
use moe_kv::{KvOptions, SparseAttention};
use std::time::Instant;

struct Args {
    layers: usize,
    ctx: Vec<usize>,
    decode: usize,
    synth: bool,
    hot: usize,
    warm: usize,
    chunk: usize,
    idx: String,
    kv: String,
    persist: Option<String>,
    load: Option<String>,
    seed: u64,
    drift: f32,
    promote: usize,
    no_chunk_select: bool,
    no_mma_attn: bool,
}

fn parse() -> Result<Args> {
    let mut a = Args {
        layers: 1,
        ctx: vec![32768],
        decode: 32,
        synth: false,
        hot: 4096,
        warm: 8192,
        chunk: 512,
        idx: "fp8".into(),
        kv: "fp8".into(),
        persist: None,
        load: None,
        seed: 1,
        drift: 0.97,
        promote: 64,
        no_chunk_select: false,
        no_mma_attn: false,
    };
    let v: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < v.len() {
        let k = v[i].as_str();
        let mut val = || -> Result<String> {
            i += 1;
            v.get(i).cloned().with_context(|| format!("{k} needs a value"))
        };
        match k {
            "--layers" => a.layers = val()?.parse()?,
            "--ctx" => a.ctx = val()?.split(',').map(|s| parse_n(s)).collect::<Result<_>>()?,
            "--decode" => a.decode = val()?.parse()?,
            "--synth" => a.synth = true,
            "--hot" => a.hot = val()?.parse()?,
            "--warm" => a.warm = val()?.parse()?,
            "--chunk" => a.chunk = val()?.parse()?,
            "--idx" => a.idx = val()?,
            "--kv" => a.kv = val()?,
            "--persist" => a.persist = Some(val()?),
            "--load" => a.load = Some(val()?),
            "--seed" => a.seed = val()?.parse()?,
            "--drift" => a.drift = val()?.parse()?,
            "--promote" => a.promote = val()?.parse()?,
            "--no-chunk-select" => a.no_chunk_select = true,
            "--no-mma-attn" => a.no_mma_attn = true,
            "-h" | "--help" => {
                println!("{}", include_str!("kv_harness.rs").lines().take_while(|l| l.starts_with("//!")).map(|l| &l[3..]).collect::<Vec<_>>().join("\n"));
                std::process::exit(0);
            }
            _ => bail!("unknown argument {k}"),
        }
        i += 1;
    }
    Ok(a)
}

fn parse_n(s: &str) -> Result<usize> {
    let s = s.trim().to_ascii_uppercase();
    let (n, m) = if let Some(x) = s.strip_suffix('M') { (x, 1 << 20) } else if let Some(x) = s.strip_suffix('K') { (x, 1 << 10) } else { (s.as_str(), 1) };
    Ok(n.parse::<usize>()? * m)
}

/// Correlated synthetic hidden states: x_t = drift * x_{t-1} + sqrt(1-drift^2) * u_t (unit variance).
struct XGen {
    rng: Rng,
    cur: Vec<f32>,
    drift: f32,
}
impl XGen {
    fn next_chunk(&mut self, t: usize) -> Vec<bf16> {
        let c = (1.0 - self.drift * self.drift).sqrt() * 1.732;
        let mut out = Vec::with_capacity(t * 2048);
        for _ in 0..t {
            for v in self.cur.iter_mut() {
                *v = self.drift * *v + c * self.rng.uni();
                out.push(bf16::from_f32(*v));
            }
        }
        out
    }
}

fn main() -> Result<()> {
    let a = parse()?;
    moe_api::cuda::set_device(0)?;
    let cfg = test_config();
    let all: Vec<usize> = (0..cfg.num_hidden_layers).filter(|&l| cfg.is_full_attention(l)).chain([cfg.num_hidden_layers]).collect();
    let layers: Vec<usize> = all.into_iter().take(a.layers).collect();
    let max_ctx = *a.ctx.iter().max().unwrap() + a.decode * (a.ctx.len() + 1) + 4096;
    let opts = KvOptions {
        max_context: max_ctx,
        hot_blocks: a.hot,
        warm_blocks: a.warm,
        warm_chunk_blocks: a.warm.clamp(1, 2048),
        chunk: a.chunk,
        idx_fp8: a.idx == "fp8",
        idx_tq4: a.idx == "tq4",
        idx_q4: a.idx == "q4",
        kv_format: a.kv.parse()?,
        promote_per_step: a.promote,
        chunk_select: !a.no_chunk_select,
        mma_attention: !a.no_mma_attn,
        ..Default::default()
    };
    let dir = opts.cold_dir.clone();
    let t0 = Instant::now();
    let mw = MockWeights::new(cfg.clone(), &layers, 7, false);
    let hw: Vec<_> = layers.iter().map(|&l| read_layer(&mw, &attn_prefix(&cfg, l), true)).collect::<Result<_>>()?;
    drop(mw);
    let mut e = SparseAttention::from_host(cfg.clone(), &layers, &hw, opts.clone())?;
    drop(hw);
    println!(
        "kv_harness: {} layers {:?}, max_context {}, hot {} blocks, warm {} blocks, idx {}, kv {}, chunk {}, cold dir {} (setup {:.1}s)",
        layers.len(),
        layers,
        max_ctx,
        a.hot,
        a.warm,
        a.idx,
        a.kv,
        a.chunk,
        dir.display(),
        t0.elapsed().as_secs_f64()
    );
    println!("{:?}", e.memory_report());
    let s = Stream::new()?;
    let mut xg = XGen { rng: Rng::new(a.seed), cur: vec![0.0; 2048], drift: a.drift };
    let seq = match &a.load {
        Some(p) => {
            let t = Instant::now();
            let q = e.load_prefix(std::path::Path::new(p))?;
            println!("loaded prefix {p}: {} tokens in {:.2}s", e.seq_len(q), t.elapsed().as_secs_f64());
            q
        }
        None => e.create_seq()?,
    };
    let xb = DeviceBuffer::new(a.chunk.max(1) * 2048 * 2)?;
    let ob = DeviceBuffer::new(a.chunk.max(1) * 2048 * 2)?;
    let timer = GpuTimer::new()?;
    let mut pos = e.seq_len(seq);
    let t_all = Instant::now();
    let (mut win_t, mut win_tok) = (0f64, 0usize);
    println!("\n| context | prefill tok/s (window) | prefill tok/s (cumulative) | decode ms/token GPU med (all layers) | wall med | per layer | promoted KB/step | NVMe loads/step | tiers (hot,warm,cold) layer0 |");
    println!("|---|---|---|---|---|---|---|---|---|");
    let mut cum_t = 0f64;
    for &ctx in &a.ctx {
        if ctx > pos {
            if a.synth {
                if pos != 0 {
                    bail!("--synth needs an empty sequence");
                }
                let t = Instant::now();
                for &l in &layers {
                    e.synth_fill(seq, l, ctx, a.seed ^ l as u64)?;
                }
                println!("(synth fill to {ctx}: {:.1}s)", t.elapsed().as_secs_f64());
                pos = ctx;
            } else {
                while pos < ctx {
                    let t = (ctx - pos).min(a.chunk);
                    let x = xg.next_chunk(t);
                    xb.upload(bytemuck::cast_slice(&x), &s)?;
                    let w = Instant::now();
                    for &l in &layers {
                        e.forward(seq, l, &Hidden { ptr: xb.ptr(), n_tokens: t, dim: 2048 }, pos, ob.ptr(), &s)?;
                    }
                    s.synchronize()?;
                    let dt = w.elapsed().as_secs_f64();
                    win_t += dt;
                    cum_t += dt;
                    win_tok += t;
                    pos += t;
                }
            }
        }
        // decode
        let mut gpu = Vec::new();
        let mut wall = Vec::new();
        let warm = (a.decode / 4).max(2);
        let st0 = e.stats.clone();
        let mut stw = st0.clone();
        for i in 0..a.decode + warm {
            let x = xg.next_chunk(1);
            xb.upload(bytemuck::cast_slice(&x), &s)?;
            s.synchronize()?;
            if i == warm {
                stw = e.stats.clone();
            }
            let w = Instant::now();
            timer.start(&s);
            for &l in &layers {
                e.forward(seq, l, &Hidden { ptr: xb.ptr(), n_tokens: 1, dim: 2048 }, pos, ob.ptr(), &s)?;
            }
            let ms = timer.stop_ms(&s) as f64;
            let wl = w.elapsed().as_secs_f64() * 1e3;
            if i >= warm {
                gpu.push(ms);
                wall.push(wl);
            }
            pos += 1;
        }
        let med = |v: &mut Vec<f64>| {
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            if v.is_empty() {
                0.0
            } else {
                v[v.len() / 2]
            }
        };
        let (gm, wm) = (med(&mut gpu), med(&mut wall));
        let n = a.decode.max(1) as f64;
        let st = &e.stats;
        let pre = if win_tok > 0 { format!("{:.0}", win_tok as f64 / win_t) } else { "-".into() };
        let cum = if cum_t > 0.0 { format!("{:.0}", (pos - a.decode - warm) as f64 / cum_t) } else { "-".into() };
        println!(
            "| {} | {} | {} | {:.2} | {:.2} | {:.3} | {:.0} | {:.1} | {:?} |",
            ctx,
            pre,
            cum,
            gm,
            wm,
            gm / layers.len() as f64,
            (st.promoted_bytes - stw.promoted_bytes) as f64 / n / 1024.0,
            (st.cold_loads - stw.cold_loads) as f64 / n,
            e.tier_counts(seq, layers[0])
        );
        win_t = 0.0;
        win_tok = 0;
    }
    println!("total {:.1}s; stats {:?}", t_all.elapsed().as_secs_f64(), e.stats);
    if let Some(p) = &a.persist {
        let t = Instant::now();
        e.persist_prefix(seq, std::path::Path::new(p))?;
        println!("persisted {} tokens to {p} ({:.1} GB) in {:.1}s", e.seq_len(seq), std::fs::metadata(p)?.len() as f64 / 1e9, t.elapsed().as_secs_f64());
    }
    e.free_seq(seq);
    Ok(())
}
