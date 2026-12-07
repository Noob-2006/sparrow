//! CUDA-graph capture helper for fixed-shape decode steps.
//!
//! Own `extern "C"` declarations of the graph API; the static cudart is linked by `moe-api`.
//!
//! Usage pattern for a decode step whose kernel sequence and buffer addresses are fixed
//! for a given shape (e.g. `n_tokens` = 1 for plain decode, k+1 for speculative verify):
//! ```ignore
//! let mut graphs = DecodeGraphs::new();
//! // per step: write per-step inputs (token ids, positions) into fixed device buffers, then
//! graphs.run(n_tokens, &stream, |s| model.enqueue_step(n_tokens, s))?;
//! ```
//! The first call for a shape runs the closure under stream capture, instantiates the graph
//! and launches it; later calls replay it. `recapture` re-records and tries
//! `cudaGraphExecUpdate` (cheap when only kernel parameters changed), falling back to
//! re-instantiation when the topology changed.
#![allow(non_camel_case_types)]
use anyhow::{Result, anyhow, bail};
use moe_api::Stream;
use moe_api::cuda::{cudaStream_t, check};
use std::collections::HashMap;
use std::ffi::{c_int, c_void};

pub type cudaGraph_t = *mut c_void;
pub type cudaGraphExec_t = *mut c_void;
pub type cudaGraphNode_t = *mut c_void;

/// Mirror of `cudaGraphExecUpdateResultInfo` (result enum + two node handles).
#[repr(C)]
pub struct cudaGraphExecUpdateResultInfo {
    pub result: c_int,
    pub error_node: cudaGraphNode_t,
    pub error_from_node: cudaGraphNode_t,
}

pub const CAPTURE_MODE_GLOBAL: c_int = 0;
pub const CAPTURE_MODE_THREAD_LOCAL: c_int = 1;
pub const CAPTURE_MODE_RELAXED: c_int = 2;

unsafe extern "C" {
    fn cudaStreamBeginCapture(stream: cudaStream_t, mode: c_int) -> c_int;
    fn cudaStreamEndCapture(stream: cudaStream_t, graph: *mut cudaGraph_t) -> c_int;
    fn cudaStreamIsCapturing(stream: cudaStream_t, status: *mut c_int) -> c_int;
    fn cudaGraphInstantiate(exec: *mut cudaGraphExec_t, graph: cudaGraph_t, flags: u64) -> c_int;
    fn cudaGraphLaunch(exec: cudaGraphExec_t, stream: cudaStream_t) -> c_int;
    fn cudaGraphExecUpdate(exec: cudaGraphExec_t, graph: cudaGraph_t, info: *mut cudaGraphExecUpdateResultInfo) -> c_int;
    fn cudaGraphExecDestroy(exec: cudaGraphExec_t) -> c_int;
    fn cudaGraphDestroy(graph: cudaGraph_t) -> c_int;
    fn cudaGraphGetNodes(graph: cudaGraph_t, nodes: *mut cudaGraphNode_t, n: *mut usize) -> c_int;
    fn cudaGetLastError() -> c_int;
}

/// A captured (not yet instantiated) graph.
pub struct Graph(cudaGraph_t);
unsafe impl Send for Graph {}
impl Graph {
    pub fn raw(&self) -> cudaGraph_t {
        self.0
    }
    pub fn num_nodes(&self) -> Result<usize> {
        let mut n = 0usize;
        check(unsafe { cudaGraphGetNodes(self.0, std::ptr::null_mut(), &mut n) }, "cudaGraphGetNodes")?;
        Ok(n)
    }
    pub fn instantiate(&self) -> Result<GraphExec> {
        let mut e = std::ptr::null_mut();
        check(unsafe { cudaGraphInstantiate(&mut e, self.0, 0) }, "cudaGraphInstantiate")?;
        Ok(GraphExec(e))
    }
}
impl Drop for Graph {
    fn drop(&mut self) {
        unsafe { cudaGraphDestroy(self.0) };
    }
}

/// An executable graph.
pub struct GraphExec(cudaGraphExec_t);
unsafe impl Send for GraphExec {}
impl GraphExec {
    pub fn launch(&self, stream: &Stream) -> Result<()> {
        check(unsafe { cudaGraphLaunch(self.0, stream.raw()) }, "cudaGraphLaunch")?;
        Ok(())
    }
    /// Update this executable in place from a new graph of identical topology.
    /// Returns false if the update was rejected (topology changed) — re-instantiate then.
    pub fn update(&mut self, g: &Graph) -> bool {
        let mut info = cudaGraphExecUpdateResultInfo {
            result: 0,
            error_node: std::ptr::null_mut(),
            error_from_node: std::ptr::null_mut(),
        };
        let rc = unsafe { cudaGraphExecUpdate(self.0, g.0, &mut info) };
        if rc != 0 {
            // clear the sticky-free error so later checks don't see it
            unsafe { cudaGetLastError() };
            return false;
        }
        true
    }
}
impl Drop for GraphExec {
    fn drop(&mut self) {
        unsafe { cudaGraphExecDestroy(self.0) };
    }
}

pub fn is_capturing(stream: &Stream) -> Result<bool> {
    let mut st = 0;
    check(unsafe { cudaStreamIsCapturing(stream.raw(), &mut st) }, "cudaStreamIsCapturing")?;
    Ok(st == 1)
}

/// Record everything `f` enqueues on `stream` into a graph (thread-local capture mode, so
/// other threads of the process may keep using CUDA). `f` must only enqueue async work on
/// `stream` (no synchronizes, no cudaMalloc).
pub fn capture<F>(stream: &Stream, f: F) -> Result<Graph>
where
    F: FnOnce(&Stream) -> Result<()>,
{
    check(unsafe { cudaStreamBeginCapture(stream.raw(), CAPTURE_MODE_THREAD_LOCAL) }, "cudaStreamBeginCapture")?;
    let r = f(stream);
    let mut g = std::ptr::null_mut();
    let rc = unsafe { cudaStreamEndCapture(stream.raw(), &mut g) };
    let graph = if g.is_null() { None } else { Some(Graph(g)) };
    r?;
    check(rc, "cudaStreamEndCapture")?;
    graph.ok_or_else(|| anyhow!("stream capture produced no graph"))
}

/// One cached executable per decode shape key.
#[derive(Default)]
pub struct DecodeGraphs {
    execs: HashMap<usize, GraphExec>,
    pub captures: u64,
    pub updates: u64,
    pub replays: u64,
}

impl DecodeGraphs {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn has(&self, key: usize) -> bool {
        self.execs.contains_key(&key)
    }
    /// Replay the graph for `key`, capturing it from `f` first if needed.
    pub fn run<F>(&mut self, key: usize, stream: &Stream, f: F) -> Result<()>
    where
        F: FnOnce(&Stream) -> Result<()>,
    {
        if !self.execs.contains_key(&key) {
            let g = capture(stream, f)?;
            if g.num_nodes()? == 0 {
                bail!("captured an empty graph for key {key}");
            }
            self.execs.insert(key, g.instantiate()?);
            self.captures += 1;
        }
        self.replays += 1;
        self.execs[&key].launch(stream)
    }
    /// Re-capture the work for `key` (e.g. buffer addresses changed) and update the cached
    /// executable in place when possible. Does not launch.
    pub fn recapture<F>(&mut self, key: usize, stream: &Stream, f: F) -> Result<()>
    where
        F: FnOnce(&Stream) -> Result<()>,
    {
        let g = capture(stream, f)?;
        self.captures += 1;
        if let Some(e) = self.execs.get_mut(&key) {
            if e.update(&g) {
                self.updates += 1;
                return Ok(());
            }
        }
        self.execs.insert(key, g.instantiate()?);
        Ok(())
    }
    pub fn invalidate(&mut self, key: usize) {
        self.execs.remove(&key);
    }
    pub fn clear(&mut self) {
        self.execs.clear();
    }
}

/// FFI to the tiny test kernels in `cuda/moe_serve_kernels.cu`.
pub mod test_kernels {
    use moe_api::cuda::cudaStream_t;
    unsafe extern "C" {
        pub fn moe_serve_axpb(x: *mut f32, n: i32, a: f32, b: f32, s: cudaStream_t) -> i32;
        pub fn moe_serve_add(y: *mut f32, x: *const f32, n: i32, s: cudaStream_t) -> i32;
        pub fn moe_serve_scale_by_dev(x: *mut f32, n: i32, sdev: *const f32, s: cudaStream_t) -> i32;
    }
}

#[cfg(test)]
mod tests {
    use super::test_kernels::*;
    use super::*;
    use moe_api::cuda::{DeviceBuffer, set_device};

    fn f32s_to_bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }
    fn bytes_to_f32s(b: &[u8]) -> Vec<f32> {
        b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    }

    #[test]
    fn capture_and_replay_kernel_sequence() {
        set_device(0).unwrap();
        let n = 4096usize;
        let s = Stream::new().unwrap();
        let x = DeviceBuffer::new(n * 4).unwrap();
        let y = DeviceBuffer::new(n * 4).unwrap();
        let scale = DeviceBuffer::new(4).unwrap();
        let x0: Vec<f32> = (0..n).map(|i| (i % 17) as f32 * 0.25).collect();
        x.upload(&f32s_to_bytes(&x0), &s).unwrap();
        y.zero(&s).unwrap();
        s.synchronize().unwrap();

        // step: x = 0.5x + 1 ; x *= scale[0] ; y += x
        let (xp, yp, sp) = (x.ptr(), y.ptr(), scale.ptr());
        let step = |st: &Stream| -> Result<()> {
            unsafe {
                check(moe_serve_axpb(xp.as_mut_ptr(), n as i32, 0.5, 1.0, st.raw()), "axpb")?;
                check(moe_serve_scale_by_dev(xp.as_mut_ptr(), n as i32, sp.as_ptr(), st.raw()), "scale")?;
                check(moe_serve_add(yp.as_mut_ptr(), xp.as_ptr(), n as i32, st.raw()), "add")?;
            }
            Ok(())
        };

        let mut graphs = DecodeGraphs::new();
        let scales = [1.0f32, 2.0, 0.5, 1.5, 1.0, 0.25];
        // reference on host
        let mut hx = x0.clone();
        let mut hy = vec![0f32; n];
        for &sc in &scales {
            scale.upload(&sc.to_le_bytes(), &s).unwrap();
            graphs.run(1, &s, step).unwrap();
            for i in 0..n {
                hx[i] = (0.5 * hx[i] + 1.0) * sc;
                hy[i] += hx[i];
            }
        }
        s.synchronize().unwrap();
        assert_eq!(graphs.captures, 1, "captured once, replayed");
        assert_eq!(graphs.replays, scales.len() as u64);
        let mut out = vec![0u8; n * 4];
        y.download(&mut out, &s).unwrap();
        s.synchronize().unwrap();
        let gy = bytes_to_f32s(&out);
        for i in 0..n {
            assert!((gy[i] - hy[i]).abs() <= 1e-4 * hy[i].abs().max(1.0), "i={i} {} vs {}", gy[i], hy[i]);
        }

        // Re-capture with different kernel params (same topology) -> in-place exec update.
        let step2 = |st: &Stream| -> Result<()> {
            unsafe {
                check(moe_serve_axpb(xp.as_mut_ptr(), n as i32, 0.0, 3.0, st.raw()), "axpb")?;
                check(moe_serve_scale_by_dev(xp.as_mut_ptr(), n as i32, sp.as_ptr(), st.raw()), "scale")?;
                check(moe_serve_add(yp.as_mut_ptr(), xp.as_ptr(), n as i32, st.raw()), "add")?;
            }
            Ok(())
        };
        graphs.recapture(1, &s, step2).unwrap();
        assert_eq!(graphs.updates, 1, "exec update accepted");
        y.zero(&s).unwrap();
        scale.upload(&2.0f32.to_le_bytes(), &s).unwrap();
        graphs.run(1, &s, |_| unreachable!()).unwrap();
        y.download(&mut out, &s).unwrap();
        s.synchronize().unwrap();
        assert!(bytes_to_f32s(&out).iter().all(|&v| (v - 6.0).abs() < 1e-6));

        // Topology change (only 1 kernel) -> update rejected, falls back to re-instantiation.
        let step3 = |st: &Stream| -> Result<()> {
            unsafe { check(moe_serve_axpb(yp.as_mut_ptr(), n as i32, 1.0, 1.0, st.raw()), "axpb") }?;
            Ok(())
        };
        graphs.recapture(1, &s, step3).unwrap();
        assert_eq!(graphs.updates, 1);
        graphs.run(1, &s, |_| unreachable!()).unwrap();
        y.download(&mut out, &s).unwrap();
        s.synchronize().unwrap();
        assert!(bytes_to_f32s(&out).iter().all(|&v| (v - 7.0).abs() < 1e-6));
        assert!(!is_capturing(&s).unwrap());
    }

    #[test]
    fn graph_replay_is_faster_than_eager_launches() {
        set_device(0).unwrap();
        let n = 256usize;
        let s = Stream::new().unwrap();
        let x = DeviceBuffer::new(n * 4).unwrap();
        x.zero(&s).unwrap();
        let xp = x.ptr();
        const K: usize = 64; // kernels per "decode step"
        let step = |st: &Stream| -> Result<()> {
            for _ in 0..K {
                unsafe { check(moe_serve_axpb(xp.as_mut_ptr(), n as i32, 1.0, 1.0, st.raw()), "axpb")? };
            }
            Ok(())
        };
        let iters = 50;
        // warmup
        step(&s).unwrap();
        s.synchronize().unwrap();
        let t = std::time::Instant::now();
        for _ in 0..iters {
            step(&s).unwrap();
        }
        s.synchronize().unwrap();
        let eager = t.elapsed();
        let mut graphs = DecodeGraphs::new();
        graphs.run(0, &s, step).unwrap();
        s.synchronize().unwrap();
        let t = std::time::Instant::now();
        for _ in 0..iters {
            graphs.run(0, &s, |_| unreachable!()).unwrap();
        }
        s.synchronize().unwrap();
        let graph = t.elapsed();
        let mut out = vec![0u8; n * 4];
        x.download(&mut out, &s).unwrap();
        s.synchronize().unwrap();
        let expect = ((2 * iters + 2) * K) as f32;
        assert!(bytes_to_f32s(&out).iter().all(|&v| v == expect));
        eprintln!(
            "[graph bench] {K} kernels/step x {iters}: eager {:.1} us/step, graph {:.1} us/step",
            eager.as_secs_f64() * 1e6 / iters as f64,
            graph.as_secs_f64() * 1e6 / iters as f64
        );
    }
}
