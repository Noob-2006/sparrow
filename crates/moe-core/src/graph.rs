//! Minimal CUDA-graph capture / replay (own declarations; cudart is linked by moe-api).
//! Used by the decode path to replay the fixed per-layer kernel sequence between two MoE host round trips.
#![allow(non_camel_case_types)]
use anyhow::{Result, bail};
use moe_api::cuda::{Event, Stream};
use std::ffi::{c_int, c_void};

type cudaGraph_t = *mut c_void;
type cudaGraphExec_t = *mut c_void;

unsafe extern "C" {
    fn cudaStreamBeginCapture(stream: *mut c_void, mode: c_int) -> c_int;
    fn cudaStreamEndCapture(stream: *mut c_void, graph: *mut cudaGraph_t) -> c_int;
    fn cudaGraphInstantiate(exec: *mut cudaGraphExec_t, graph: cudaGraph_t, flags: u64) -> c_int;
    fn cudaGraphLaunch(exec: cudaGraphExec_t, stream: *mut c_void) -> c_int;
    fn cudaGraphExecDestroy(exec: cudaGraphExec_t) -> c_int;
    fn cudaGraphDestroy(graph: cudaGraph_t) -> c_int;
    fn cudaEventRecordWithFlags(e: *mut c_void, s: *mut c_void, flags: u32) -> c_int;
    fn cudaGetLastError() -> c_int;
}

const CAPTURE_MODE_THREAD_LOCAL: c_int = 1;
const EVENT_RECORD_EXTERNAL: u32 = 1;

pub struct GraphExec(cudaGraphExec_t);
unsafe impl Send for GraphExec {}
impl GraphExec {
    pub fn launch(&self, s: &Stream) -> Result<()> {
        let rc = unsafe { cudaGraphLaunch(self.0, s.raw() as *mut c_void) };
        if rc != 0 {
            bail!("cudaGraphLaunch failed: {rc}");
        }
        Ok(())
    }
}
impl Drop for GraphExec {
    fn drop(&mut self) {
        unsafe { cudaGraphExecDestroy(self.0) };
    }
}

/// Begin capturing `s` (thread-local mode: other threads keep using CUDA normally).
pub fn begin(s: &Stream) -> Result<()> {
    let rc = unsafe { cudaStreamBeginCapture(s.raw() as *mut c_void, CAPTURE_MODE_THREAD_LOCAL) };
    if rc != 0 {
        bail!("cudaStreamBeginCapture failed: {rc}");
    }
    Ok(())
}

/// End capturing and instantiate. On a capture error (`ok == false` or the API fails) the capture is
/// still ended so the stream is usable again; returns None then.
pub fn end(s: &Stream, ok: bool) -> Result<Option<GraphExec>> {
    let mut g: cudaGraph_t = std::ptr::null_mut();
    let rc = unsafe { cudaStreamEndCapture(s.raw() as *mut c_void, &mut g) };
    if rc != 0 || g.is_null() || !ok {
        if !g.is_null() {
            unsafe { cudaGraphDestroy(g) };
        }
        unsafe { cudaGetLastError() };
        return Ok(None);
    }
    let mut e: cudaGraphExec_t = std::ptr::null_mut();
    let rc = unsafe { cudaGraphInstantiate(&mut e, g, 0) };
    unsafe { cudaGraphDestroy(g) };
    if rc != 0 {
        unsafe { cudaGetLastError() };
        return Ok(None);
    }
    Ok(Some(GraphExec(e)))
}

/// Record `ev` so that it is usable outside a graph: an external event-record node while capturing,
/// a plain record otherwise.
pub fn record(ev: &Event, s: &Stream, capturing: bool) -> Result<()> {
    if capturing {
        let rc = unsafe { cudaEventRecordWithFlags(ev.raw() as *mut c_void, s.raw() as *mut c_void, EVENT_RECORD_EXTERNAL) };
        if rc != 0 {
            bail!("cudaEventRecordWithFlags failed: {rc}");
        }
    } else {
        ev.record(s)?;
    }
    Ok(())
}
