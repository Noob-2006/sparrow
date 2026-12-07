//! Chunked Gated DeltaNet prefill (`cuda/dnchunk.cu`): chunk-parallel WY form for all but the last `keep`
//! tokens of a sub-chunk, then the sequential scan for those (it writes the per-token rollback snapshots).
use crate::ffi;
use crate::gpu::{self, ScanArgs};
use anyhow::{Result, bail};
use moe_api::cuda::{DeviceBuffer, Stream, last_error};

const C: usize = 32;

pub struct DnChunkWs {
    max_t: usize,
    value: DeviceBuffer,
    kcd: DeviceBuffer,
    qg: DeviceBuffer,
    kd: DeviceBuffer,
    p: DeviceBuffer,
    gl: DeviceBuffer,
}

impl DnChunkWs {
    pub fn new(max_t: usize, nv: usize, dk: usize, dv: usize) -> Result<Self> {
        let nch = max_t.div_ceil(C);
        Ok(Self {
            max_t,
            value: DeviceBuffer::new(max_t * nv * dv * 4)?,
            kcd: DeviceBuffer::new(max_t * nv * dk * 4)?,
            qg: DeviceBuffer::new(max_t * nv * dk * 4)?,
            kd: DeviceBuffer::new(max_t * nv * dk * 4)?,
            p: DeviceBuffer::new(nch * nv * C * C * 4)?,
            gl: DeviceBuffer::new(nch * nv * 4)?,
        })
    }
}

pub fn supported(a: &ScanArgs) -> bool {
    (a.dk == 64 || a.dk == 128) && a.dv % 32 == 0 && a.dl.is_none() && a.t > a.keep.max(1)
}

/// Same contract as `gpu::deltanet_scan` (outputs, state ring snapshots of the last `keep` tokens).
pub fn run(a: &ScanArgs, ws: &DnChunkWs, s: &Stream) -> Result<()> {
    let keep = a.keep.max(1);
    let tc = a.t - keep;
    if tc > ws.max_t {
        bail!("deltanet_chunked: {tc} tokens > workspace {}", ws.max_t);
    }
    if tc > 0 {
        let rc = unsafe {
            ffi::moe_core_deltanet_chunked(
                a.x.as_ptr(),
                a.ldx as i32,
                a.key_dim as i32,
                a.a.as_ptr(),
                a.b.as_ptr(),
                a.ldab as i32,
                a.a_log.as_ptr(),
                a.dt_bias.as_ptr(),
                a.state.as_mut_ptr(),
                a.ring as i32,
                a.l as i64,
                a.zero_init as i32,
                a.out.as_mut_ptr(),
                a.ldo as i32,
                tc as i32,
                a.nk as i32,
                a.nv as i32,
                a.dk as i32,
                a.dv as i32,
                ws.value.ptr().as_mut_ptr(),
                ws.kcd.ptr().as_mut_ptr(),
                ws.qg.ptr().as_mut_ptr(),
                ws.kd.ptr().as_mut_ptr(),
                ws.p.ptr().as_mut_ptr(),
                ws.gl.ptr().as_mut_ptr(),
                s.raw(),
            )
        };
        if rc != 0 {
            bail!("deltanet_chunked: unsupported dims dk={} dv={}", a.dk, a.dv);
        }
        last_error("deltanet_chunked")?;
    }
    let tail = ScanArgs {
        x: a.x.offset(tc * a.ldx * 4),
        a: a.a.offset(tc * a.ldab * 4),
        b: a.b.offset(tc * a.ldab * 4),
        out: a.out.offset(tc * a.ldo * 4),
        l: a.l + tc,
        t: keep,
        keep,
        zero_init: a.zero_init && tc == 0,
        ..*a
    };
    gpu::deltanet_scan(&tail, s)
}
