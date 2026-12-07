//! Interactive CLI chat over the engine (same scheduler/template/sampler as the server).
//! `moe-chat --mock` uses the toy model. Commands: /reset, /stats, /quit.
use moe_serve::chat_template::{self, EncodeOptions};
use moe_serve::engine::{GenEvent, GenRequest};
use moe_serve::output::OutputConfig;
use serde_json::{Value, json};
use std::io::{BufRead, Write};

fn main() {
    let args = match moe_serve::setup::parse_args(std::env::args().skip(1)) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(2);
        }
    };
    if let Err(e) = run(args) {
        eprintln!("moe-chat: {e:#}");
        std::process::exit(1);
    }
}

fn run(args: moe_serve::setup::Args) -> anyhow::Result<()> {
    let b = moe_serve::setup::build(&args, None)?;
    let engine = b.engine;
    let cfg = b.server_cfg;
    let codec = engine.codec.clone();
    let mut msgs: Vec<Value> = vec![];
    let opts = EncodeOptions { reasoning_effort: args.reasoning_effort, ..Default::default() };
    let starts_in_think = chat_template::generation_starts_in_think(&opts)?;
    let mut stop_ids = cfg.eos_token_ids.clone();
    stop_ids.extend(codec.token_id(chat_template::IM_END));
    let one_shot = args.prompt.clone();
    let stdin = std::io::stdin();
    let mut lines = stdin.lock().lines();
    if one_shot.is_none() {
        eprintln!("moe-chat ({}), /reset /stats /quit", cfg.model_name);
    }
    loop {
        let line = match &one_shot {
            Some(p) => p.clone(),
            None => {
                print!("\n> ");
                std::io::stdout().flush()?;
                match lines.next() {
                    Some(l) => l?,
                    None => break,
                }
            }
        };
        let line = line.trim().to_string();
        match line.as_str() {
            "" => continue,
            "/quit" | "/exit" => break,
            "/reset" => {
                msgs.clear();
                continue;
            }
            "/stats" => {
                print!("{}", engine.metrics.render(&cfg.model_name));
                continue;
            }
            _ => {}
        }
        msgs.push(json!({"role": "user", "content": line}));
        let segs = chat_template::encode(&msgs, None, &opts)?;
        let prompt = chat_template::to_tokens(&segs, codec.as_ref())?;
        let req = GenRequest {
            prompt,
            params: cfg.defaults.clone(),
            max_tokens: args.max_tokens,
            stop: vec![],
            stop_token_ids: stop_ids.clone(),
            ignore_eos: false,
            output: OutputConfig { starts_in_think, chat: true, stop: vec![] },
            speculative: None,
            mm: None,
        };
        let mut rs = engine.submit(req).map_err(|e| anyhow::anyhow!("{e}"))?;
        let (mut reasoning, mut content) = (String::new(), String::new());
        let mut in_reasoning = false;
        let out = std::io::stdout();
        while let Some(ev) = rs.rx.blocking_recv() {
            let mut o = out.lock();
            match ev {
                GenEvent::Delta(d) => {
                    if !d.reasoning.is_empty() {
                        if !in_reasoning {
                            write!(o, "\x1b[2m[thinking] ")?;
                            in_reasoning = true;
                        }
                        write!(o, "{}", d.reasoning)?;
                        reasoning.push_str(&d.reasoning);
                    }
                    if !d.content.is_empty() {
                        if in_reasoning {
                            write!(o, "\x1b[0m\n")?;
                            in_reasoning = false;
                        }
                        write!(o, "{}", d.content)?;
                        content.push_str(&d.content);
                    }
                    for tc in d.tool_calls {
                        write!(o, "\n[tool call] {}({})", tc.name, Value::Object(tc.arguments))?;
                    }
                    o.flush()?;
                }
                GenEvent::Done(f) => {
                    if in_reasoning {
                        write!(o, "\x1b[0m")?;
                    }
                    writeln!(
                        o,
                        "\n\x1b[2m[{} | {} tok | ttft {:.0} ms | {:.1} tok/s | accept {:.0}%]\x1b[0m",
                        f.reason.as_str(),
                        f.completion_tokens,
                        f.ttft_s * 1e3,
                        f.decode_tps,
                        f.acceptance_rate * 100.0
                    )?;
                    break;
                }
                GenEvent::Error(e) => {
                    writeln!(o, "\n[error] {e}")?;
                    break;
                }
            }
        }
        msgs.push(json!({"role": "assistant", "content": content, "reasoning_content": reasoning}));
        if one_shot.is_some() {
            break;
        }
    }
    Ok(())
}
