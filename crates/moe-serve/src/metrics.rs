//! Serving metrics, rendered as Prometheus-style text at `/metrics`.
use parking_lot::Mutex;
use std::fmt::Write;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

#[derive(Default)]
pub struct Metrics {
    pub requests_total: AtomicU64,
    pub requests_finished: AtomicU64,
    pub requests_cancelled: AtomicU64,
    pub requests_rejected: AtomicU64,
    pub requests_failed: AtomicU64,
    pub queue_depth: AtomicU64,
    pub active: AtomicU64,
    pub prompt_tokens_total: AtomicU64,
    pub generated_tokens_total: AtomicU64,
    pub forwards_total: AtomicU64,
    pub drafted_total: AtomicU64,
    pub accepted_total: AtomicU64,
    pub drafted_at: [AtomicU64; 3],
    pub accepted_at: [AtomicU64; 3],
    inner: Mutex<Timing>,
}

#[derive(Default)]
struct Timing {
    prefill_seconds: f64,
    decode_seconds: f64,
    ttft_sum: f64,
    ttft_count: u64,
    ttft_last: f64,
    last_decode_tps: f64,
    last_acceptance: f64,
}

impl Metrics {
    pub fn record_ttft(&self, secs: f64, prefill_secs: f64) {
        let mut t = self.inner.lock();
        t.ttft_sum += secs;
        t.ttft_count += 1;
        t.ttft_last = secs;
        t.prefill_seconds += prefill_secs;
    }
    pub fn record_finished(&self, decode_secs: f64, decode_tokens: u64, st: &crate::spec::SpecStats) {
        let mut t = self.inner.lock();
        t.decode_seconds += decode_secs;
        if decode_secs > 0.0 && decode_tokens > 0 {
            t.last_decode_tps = decode_tokens as f64 / decode_secs;
        }
        if st.drafted > 0 {
            t.last_acceptance = st.acceptance_rate();
        }
        drop(t);
        self.forwards_total.fetch_add(st.forwards, Relaxed);
        self.drafted_total.fetch_add(st.drafted, Relaxed);
        self.accepted_total.fetch_add(st.accepted, Relaxed);
        for i in 0..3 {
            self.drafted_at[i].fetch_add(st.drafted_at[i], Relaxed);
            self.accepted_at[i].fetch_add(st.accepted_at[i], Relaxed);
        }
    }
    pub fn acceptance_rate(&self) -> f64 {
        let d = self.drafted_total.load(Relaxed);
        if d == 0 { 0.0 } else { self.accepted_total.load(Relaxed) as f64 / d as f64 }
    }
    pub fn decode_tokens_per_second(&self) -> f64 {
        let t = self.inner.lock();
        // generated tokens minus the first token of each request (that one is prefill output)
        let gtok = self.generated_tokens_total.load(Relaxed).saturating_sub(t.ttft_count) as f64;
        if t.decode_seconds > 0.0 { gtok / t.decode_seconds } else { 0.0 }
    }

    pub fn render(&self, model: &str) -> String {
        let mut s = String::new();
        let c = |s: &mut String, name: &str, help: &str, v: u64| {
            let _ = writeln!(s, "# HELP moe_{name} {help}\n# TYPE moe_{name} counter\nmoe_{name}{{model=\"{model}\"}} {v}");
        };
        let g = |s: &mut String, name: &str, help: &str, v: f64| {
            let _ = writeln!(s, "# HELP moe_{name} {help}\n# TYPE moe_{name} gauge\nmoe_{name}{{model=\"{model}\"}} {v}");
        };
        c(&mut s, "requests_total", "Requests received.", self.requests_total.load(Relaxed));
        c(&mut s, "requests_finished_total", "Requests completed (stop/length).", self.requests_finished.load(Relaxed));
        c(&mut s, "requests_cancelled_total", "Requests cancelled (client gone or cancel).", self.requests_cancelled.load(Relaxed));
        c(&mut s, "requests_rejected_total", "Requests rejected (queue full).", self.requests_rejected.load(Relaxed));
        c(&mut s, "requests_failed_total", "Requests that failed with an engine error.", self.requests_failed.load(Relaxed));
        g(&mut s, "queue_depth", "Requests waiting in the queue.", self.queue_depth.load(Relaxed) as f64);
        g(&mut s, "requests_active", "Requests currently generating.", self.active.load(Relaxed) as f64);
        c(&mut s, "prompt_tokens_total", "Prompt tokens prefilled.", self.prompt_tokens_total.load(Relaxed));
        c(&mut s, "generated_tokens_total", "Tokens generated.", self.generated_tokens_total.load(Relaxed));
        c(&mut s, "forwards_total", "Model forward calls (decode + verify; prefill counted once per request).", self.forwards_total.load(Relaxed));
        c(&mut s, "spec_drafted_total", "MTP draft tokens verified.", self.drafted_total.load(Relaxed));
        c(&mut s, "spec_accepted_total", "MTP draft tokens accepted.", self.accepted_total.load(Relaxed));
        for i in 0..3 {
            let d = self.drafted_at[i].load(Relaxed);
            let a = self.accepted_at[i].load(Relaxed);
            let _ = writeln!(s, "moe_spec_acceptance_depth{{model=\"{model}\",depth=\"{}\"}} {}", i + 1, if d == 0 { 0.0 } else { a as f64 / d as f64 });
        }
        g(&mut s, "spec_acceptance_rate", "Accepted / drafted (all requests).", self.acceptance_rate());
        let t = self.inner.lock();
        let ttft_avg = if t.ttft_count == 0 { 0.0 } else { t.ttft_sum / t.ttft_count as f64 };
        let (last_tps, last_acc, ttft_last, prefill, decode) = (t.last_decode_tps, t.last_acceptance, t.ttft_last, t.prefill_seconds, t.decode_seconds);
        drop(t);
        g(&mut s, "ttft_seconds_avg", "Mean time to first token (queue wait excluded).", ttft_avg);
        g(&mut s, "ttft_seconds_last", "Time to first token of the last request.", ttft_last);
        g(&mut s, "prefill_seconds_total", "Time spent in prefill.", prefill);
        g(&mut s, "decode_seconds_total", "Time spent decoding (after the first token).", decode);
        g(&mut s, "decode_tokens_per_second", "Decode throughput over all requests.", self.decode_tokens_per_second());
        g(&mut s, "decode_tokens_per_second_last", "Decode throughput of the last request.", last_tps);
        g(&mut s, "spec_acceptance_rate_last", "Acceptance rate of the last request.", last_acc);
        s
    }
}
