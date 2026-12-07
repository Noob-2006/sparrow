//! `mob-a`: the `mob` CLI with the Snapdragon backends registered (added by lead; stats hook by MB).
//! --backend opencl | qnn | hetero (GPU dense + cached experts, NPU prefill, CPU misses) | cpu | cpu-trait
//! After the run it prints the placement split (hetero) and the OpenCL resident-memory report.
use mob_android::cl::backend::{ClBackend, ClMemStats};
use mob_android::qnn::backend::QnnBackend;
use mob_android::sched::{HeteroBackend, SchedStats};
use mob_core::backend::Backend;
use mob_core::cli::{run, BackendCtx};
use std::sync::{Arc, Mutex};

static SCHED: Mutex<Option<Arc<SchedStats>>> = Mutex::new(None);
static CLMEM: Mutex<Option<Arc<ClMemStats>>> = Mutex::new(None);

fn opencl() -> mob_core::Result<ClBackend> {
    let b = ClBackend::new()?;
    eprintln!("opencl: {}", b.describe());
    *CLMEM.lock().unwrap() = Some(b.stats.clone());
    Ok(b)
}

fn factory(name: &str, ctx: &BackendCtx) -> Option<mob_core::Result<Box<dyn Backend>>> {
    match name {
        "opencl" => Some(opencl().map(|b| Box::new(b) as Box<dyn Backend>)),
        // CPU through the Backend trait (lets `--resident` run on the CPU reference ops: isolates GPU kernel error)
        "cputrait" => Some(Ok(Box::new(mob_core::cpu::CpuBackend::new(std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4))) as Box<dyn Backend>)),
        "qnn" => Some(QnnBackend::new().map(|b| Box::new(b) as Box<dyn Backend>)),
        "hetero" => {
            let gpu = match opencl() {
                Ok(b) => Some(Arc::new(b)),
                Err(e) => {
                    eprintln!("hetero: no GPU ({e})");
                    None
                }
            };
            let npu = match QnnBackend::new() {
                Ok(b) => Some(Box::new(b) as Box<dyn Backend>),
                Err(e) => {
                    eprintln!("hetero: no NPU ({e})");
                    None
                }
            };
            let cpu: Box<dyn Backend> = Box::new(mob_core::cpu::CpuBackend::new(ctx.threads));
            let h = match gpu {
                Some(cl) => HeteroBackend::with_opencl(cl, npu, cpu),
                None => HeteroBackend::new(None, npu, cpu),
            };
            *SCHED.lock().unwrap() = Some(h.stats.clone());
            Some(Ok(Box::new(h)))
        }
        _ => None,
    }
}

fn main() {
    run(std::env::args().skip(1).collect(), &factory);
    if let Some(s) = SCHED.lock().unwrap().as_ref() {
        eprintln!("{}", s.report());
    }
    if let Some(m) = CLMEM.lock().unwrap().as_ref() {
        eprintln!("{}", m.report());
    }
}
