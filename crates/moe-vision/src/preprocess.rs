//! HF-exact preprocessing for Qwen4 images and videos.
//!
//! Matches `Qwen2VLImageProcessor` (images) and `Qwen3VLVideoProcessor` (videos) with the torchvision backend:
//! 1. `smart_resize` (Python `round` = ties-to-even, floor/ceil branches, aspect-ratio check);
//! 2. resize uint8 RGB with torchvision `resize(BICUBIC, antialias=True)`, which on CPU runs torch's native
//!    uint8 antialiased kernel (Pillow-SIMD algorithm: separable, horizontal pass first, fixed-point int16
//!    weights with a data-dependent precision, intermediate uint8 clamp) — ported bit-exactly below;
//! 3. fused rescale+normalize `(v - 127.5) / 127.5` in f32 (mean = std = 0.5);
//! 4. patchify into [grid_t * grid_h * grid_w, C * T * P * P] in spatial-merge-block order
//!    (images repeat the single frame `temporal_patch_size` times; videos pad by repeating the last frame).
use crate::config::{ProcParams, ProcessorConfig};
use anyhow::{Result, anyhow, bail};
use moe_api::VisualInput;

/// Python `round()` (banker's rounding).
fn py_round(x: f64) -> f64 {
    x.round_ties_even()
}

/// `transformers.models.qwen2_vl.image_processing_qwen2_vl.smart_resize` -> (h, w).
pub fn smart_resize_image(height: usize, width: usize, factor: usize, min_pixels: usize, max_pixels: usize) -> Result<(usize, usize)> {
    if height == 0 || width == 0 {
        bail!("empty image {width}x{height}");
    }
    let (hf, wf, f) = (height as f64, width as f64, factor as f64);
    if hf.max(wf) / hf.min(wf) > 200.0 {
        bail!("absolute aspect ratio must be smaller than 200, got {}", hf.max(wf) / hf.min(wf));
    }
    let mut h_bar = py_round(hf / f) as usize * factor;
    let mut w_bar = py_round(wf / f) as usize * factor;
    if h_bar * w_bar > max_pixels {
        let beta = ((hf * wf) / max_pixels as f64).sqrt();
        h_bar = factor.max((hf / beta / f).floor() as usize * factor);
        w_bar = factor.max((wf / beta / f).floor() as usize * factor);
    } else if h_bar * w_bar < min_pixels {
        let beta = (min_pixels as f64 / (hf * wf)).sqrt();
        h_bar = (hf * beta / f).ceil() as usize * factor;
        w_bar = (wf * beta / f).ceil() as usize * factor;
    }
    Ok((h_bar, w_bar))
}

/// `transformers.models.qwen3_vl.video_processing_qwen3_vl.smart_resize` -> (h, w).
pub fn smart_resize_video(
    num_frames: usize,
    height: usize,
    width: usize,
    temporal_factor: usize,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> Result<(usize, usize)> {
    if num_frames < temporal_factor {
        bail!("t:{num_frames} must be larger than temporal_factor:{temporal_factor}");
    }
    if height == 0 || width == 0 {
        bail!("empty video frame {width}x{height}");
    }
    let (mut height, mut width) = (height, width);
    if height < factor || width < factor {
        let scale = (factor as f64 / height as f64).max(factor as f64 / width as f64);
        height = (height as f64 * scale) as usize;
        width = (width as f64 * scale) as usize;
    }
    let (hf, wf, f) = (height as f64, width as f64, factor as f64);
    if hf.max(wf) / hf.min(wf) > 200.0 {
        bail!("absolute aspect ratio must be smaller than 200, got {}", hf.max(wf) / hf.min(wf));
    }
    let mut h_bar = py_round(hf / f) as usize * factor;
    let mut w_bar = py_round(wf / f) as usize * factor;
    let t_bar = num_frames.div_ceil(temporal_factor) * temporal_factor;
    if t_bar * h_bar * w_bar > max_pixels {
        let beta = ((t_bar as f64 * hf * wf) / max_pixels as f64).sqrt();
        h_bar = factor.max((hf / beta / f).floor() as usize * factor);
        w_bar = factor.max((wf / beta / f).floor() as usize * factor);
    } else if t_bar * h_bar * w_bar < min_pixels {
        let beta = (min_pixels as f64 / (t_bar as f64 * hf * wf)).sqrt();
        h_bar = (hf * beta / f).ceil() as usize * factor;
        w_bar = (wf * beta / f).ceil() as usize * factor;
    }
    Ok((h_bar, w_bar))
}

// ───────────────────────────── uint8 antialiased bicubic (torch / Pillow-SIMD) ─────────────────────────────

fn bicubic_aa_filter(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        return ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
    }
    if x < 2.0 {
        return (((x - 5.0) * x + 8.0) * x - 4.0) * A;
    }
    0.0
}

/// Fixed-point resampling coefficients for one axis (ATen `_compute_index_ranges_int16_weights`).
pub struct AxisCoeffs {
    pub xmin: Vec<usize>,
    pub xsize: Vec<usize>,
    /// [out_size * ksize] int16 weights.
    pub w: Vec<i16>,
    pub ksize: usize,
    pub precision: u32,
}

pub fn axis_coeffs(in_size: usize, out_size: usize) -> AxisCoeffs {
    let scale = in_size as f64 / out_size as f64;
    let support = if scale >= 1.0 { 2.0 * scale } else { 2.0 };
    let ksize = support.ceil() as usize * 2 + 1;
    let invscale = if scale >= 1.0 { 1.0 / scale } else { 1.0 };
    let mut wf = vec![0f64; out_size * ksize];
    let (mut xmin_v, mut xsize_v) = (Vec::with_capacity(out_size), Vec::with_capacity(out_size));
    let mut wt_max = 0f64;
    for i in 0..out_size {
        let center = scale * (i as f64 + 0.5);
        let xmin = ((center - support + 0.5) as i64).max(0);
        let xsize = (((center + support + 0.5) as i64).min(in_size as i64) - xmin).clamp(0, ksize as i64);
        let row = &mut wf[i * ksize..(i + 1) * ksize];
        let mut total = 0f64;
        for j in 0..xsize as usize {
            let w = bicubic_aa_filter((((j as i64 + xmin) as f64 - center) + 0.5) * invscale);
            row[j] = w;
            total += w;
        }
        if total != 0.0 {
            for v in row.iter_mut().take(xsize as usize) {
                *v /= total;
                wt_max = wt_max.max(*v);
            }
        }
        xmin_v.push(xmin as usize);
        xsize_v.push(xsize as usize);
    }
    let mut precision = 0u32;
    while precision < 22 {
        let next = (0.5 + wt_max * (1u32 << (precision + 1)) as f64) as i32;
        if next >= (1 << 15) {
            break;
        }
        precision += 1;
    }
    let w = wf
        .iter()
        .map(|&x| {
            let v = x * (1u32 << precision) as f64;
            (if v < 0.0 { (-0.5 + v) as i32 } else { (0.5 + v) as i32 }) as i16
        })
        .collect();
    AxisCoeffs { xmin: xmin_v, xsize: xsize_v, w, ksize, precision }
}

#[inline]
fn clamp_shift(acc: i32, prec: u32) -> u8 {
    (acc >> prec).clamp(0, 255) as u8
}

/// Resize an interleaved RGB8 image (row-major [h][w][3]) like torchvision BICUBIC + antialias on CPU uint8.
pub fn resize_rgb8(src: &[u8], w: usize, h: usize, ow: usize, oh: usize) -> Vec<u8> {
    assert_eq!(src.len(), w * h * 3);
    if ow == w && oh == h {
        return src.to_vec();
    }
    // horizontal pass first (only if the width changes), then vertical
    let horiz: Vec<u8> = if ow != w {
        let c = axis_coeffs(w, ow);
        let round = 1i32 << (c.precision - 1);
        let mut out = vec![0u8; h * ow * 3];
        for y in 0..h {
            let row = &src[y * w * 3..(y + 1) * w * 3];
            let orow = &mut out[y * ow * 3..(y + 1) * ow * 3];
            for x in 0..ow {
                let (x0, n) = (c.xmin[x], c.xsize[x]);
                let k = &c.w[x * c.ksize..x * c.ksize + n];
                let (mut r, mut g, mut b) = (round, round, round);
                for (j, &kw) in k.iter().enumerate() {
                    let p = &row[(x0 + j) * 3..(x0 + j) * 3 + 3];
                    let kw = kw as i32;
                    r += p[0] as i32 * kw;
                    g += p[1] as i32 * kw;
                    b += p[2] as i32 * kw;
                }
                orow[x * 3] = clamp_shift(r, c.precision);
                orow[x * 3 + 1] = clamp_shift(g, c.precision);
                orow[x * 3 + 2] = clamp_shift(b, c.precision);
            }
        }
        out
    } else {
        src.to_vec()
    };
    if oh == h {
        return horiz;
    }
    let c = axis_coeffs(h, oh);
    let round = 1i32 << (c.precision - 1);
    let stride = ow * 3;
    let mut out = vec![0u8; oh * stride];
    let mut acc = vec![0i32; stride];
    for y in 0..oh {
        let (y0, n) = (c.xmin[y], c.xsize[y]);
        acc.iter_mut().for_each(|a| *a = round);
        for j in 0..n {
            let kw = c.w[y * c.ksize + j] as i32;
            let row = &horiz[(y0 + j) * stride..(y0 + j + 1) * stride];
            for (a, &p) in acc.iter_mut().zip(row) {
                *a += p as i32 * kw;
            }
        }
        for (o, &a) in out[y * stride..(y + 1) * stride].iter_mut().zip(&acc) {
            *o = clamp_shift(a, c.precision);
        }
    }
    out
}

// ───────────────────────────── normalize + patchify ─────────────────────────────

/// Result of preprocessing one image or video.
#[derive(Debug, Clone)]
pub struct Preprocessed {
    /// [grid_t * grid_h * grid_w, C*T*P*P] f32 (HF `pixel_values` / `pixel_values_videos`).
    pub pixels: Vec<f32>,
    /// Patch grid BEFORE spatial merge (HF `image_grid_thw` / `video_grid_thw`).
    pub grid_thw: [usize; 3],
    /// Resized frames (RGB8, rh x rw), kept for tests/debugging.
    pub resized: Vec<Vec<u8>>,
    pub resized_hw: (usize, usize),
}

impl Preprocessed {
    pub fn n_patches(&self) -> usize {
        self.grid_thw.iter().product()
    }
}

/// Normalize + patchify resized frames (all `rh x rw` RGB8). `frames.len()` must be a multiple of
/// `temporal_patch_size` (images: pass the frame repeated).
pub fn patchify(frames: &[&[u8]], rh: usize, rw: usize, p: &ProcParams) -> (Vec<f32>, [usize; 3]) {
    let (ps, tp, ms) = (p.patch_size, p.temporal_patch_size, p.merge_size);
    assert_eq!(frames.len() % tp, 0);
    let (gt, gh, gw) = (frames.len() / tp, rh / ps, rw / ps);
    let dim = 3 * tp * ps * ps;
    // fused rescale+normalize exactly like HF: mean' = mean * 255, std' = std * 255 (f32), (v - mean') / std'
    let mean: [f32; 3] = std::array::from_fn(|c| p.mean[c] * (1.0f64 / (1.0f64 / 255.0)) as f32);
    let std: [f32; 3] = std::array::from_fn(|c| p.std[c] * (1.0f64 / (1.0f64 / 255.0)) as f32);
    let lut: Vec<[f32; 3]> = (0..256).map(|v| std::array::from_fn(|c| (v as f32 - mean[c]) / std[c])).collect();
    let mut out = vec![0f32; gt * gh * gw * dim];
    let mut idx = 0;
    for t in 0..gt {
        for bh in 0..gh / ms {
            for bw in 0..gw / ms {
                for mh in 0..ms {
                    for mw in 0..ms {
                        let (py0, px0) = ((bh * ms + mh) * ps, (bw * ms + mw) * ps);
                        let dst = &mut out[idx * dim..(idx + 1) * dim];
                        for c in 0..3 {
                            for tt in 0..tp {
                                let f = frames[t * tp + tt];
                                for y in 0..ps {
                                    let row = &f[((py0 + y) * rw + px0) * 3..];
                                    let o = ((c * tp + tt) * ps + y) * ps;
                                    for x in 0..ps {
                                        dst[o + x] = lut[row[x * 3 + c] as usize][c];
                                    }
                                }
                            }
                        }
                        idx += 1;
                    }
                }
            }
        }
    }
    (out, [gt, gh, gw])
}

/// Image path (`Qwen2VLImageProcessor`). `rgb` is [h][w][3].
pub fn preprocess_image(rgb: &[u8], width: usize, height: usize, p: &ProcParams) -> Result<Preprocessed> {
    if rgb.len() != width * height * 3 {
        bail!("image buffer has {} bytes, expected {}x{}x3", rgb.len(), width, height);
    }
    let (rh, rw) = smart_resize_image(height, width, p.factor(), p.min_pixels, p.max_pixels)?;
    let resized = resize_rgb8(rgb, width, height, rw, rh);
    let frames: Vec<&[u8]> = (0..p.temporal_patch_size).map(|_| resized.as_slice()).collect();
    let (pixels, grid_thw) = patchify(&frames, rh, rw, p);
    Ok(Preprocessed { pixels, grid_thw, resized: vec![resized], resized_hw: (rh, rw) })
}

/// Video path (`Qwen3VLVideoProcessor`, frames already sampled, `cap_pixels_per_frame=False`).
pub fn preprocess_video(frames: &[Vec<u8>], width: usize, height: usize, p: &ProcParams) -> Result<Preprocessed> {
    if frames.is_empty() {
        bail!("video without frames");
    }
    for f in frames {
        if f.len() != width * height * 3 {
            bail!("video frame has {} bytes, expected {}x{}x3", f.len(), width, height);
        }
    }
    let (rh, rw) = smart_resize_video(frames.len(), height, width, p.temporal_patch_size, p.factor(), p.min_pixels, p.max_pixels)?;
    use rayon::prelude::*;
    let resized: Vec<Vec<u8>> = frames.par_iter().map(|f| resize_rgb8(f, width, height, rw, rh)).collect();
    let mut refs: Vec<&[u8]> = resized.iter().map(|f| f.as_slice()).collect();
    while refs.len() % p.temporal_patch_size != 0 {
        refs.push(resized.last().unwrap());
    }
    let (pixels, grid_thw) = patchify(&refs, rh, rw, p);
    Ok(Preprocessed { pixels, grid_thw, resized, resized_hw: (rh, rw) })
}

/// Dispatch on `frames.len()` (1 = image, >1 = video), as the server builds `VisualInput`s.
pub fn preprocess(input: &VisualInput, cfg: &ProcessorConfig) -> Result<Preprocessed> {
    let (w, h) = (input.width as usize, input.height as usize);
    match input.frames.len() {
        0 => bail!("visual input without frames"),
        1 => preprocess_image(&input.frames[0], w, h, &cfg.image),
        _ => preprocess_video(&input.frames, w, h, &cfg.video),
    }
}

/// Patch grid (before merge) an input of this size will produce, without touching pixels.
pub fn grid_for(width: usize, height: usize, frames: usize, cfg: &ProcessorConfig) -> Result<[usize; 3]> {
    if frames <= 1 {
        let p = &cfg.image;
        let (rh, rw) = smart_resize_image(height, width, p.factor(), p.min_pixels, p.max_pixels)?;
        Ok([1, rh / p.patch_size, rw / p.patch_size])
    } else {
        let p = &cfg.video;
        let (rh, rw) = smart_resize_video(frames, height, width, p.temporal_patch_size, p.factor(), p.min_pixels, p.max_pixels)?;
        Ok([frames.div_ceil(p.temporal_patch_size), rh / p.patch_size, rw / p.patch_size])
    }
}

/// Round f32 to bf16 bits (round-to-nearest-even, like torch `.to(torch.bfloat16)`).
pub fn f32_to_bf16_bits(x: &[f32]) -> Vec<u16> {
    x.iter().map(|&v| half::bf16::from_f32(v).to_bits()).collect()
}

// ───────────────────────────── decoding ─────────────────────────────

/// Decode PNG/JPEG/GIF/WebP/BMP bytes to RGB8, applying EXIF orientation; transparent pixels are
/// composited on white (HF `convert_to_rgb` for PIL images). Returns (width, height, rgb).
pub fn decode_image(bytes: &[u8]) -> Result<(u32, u32, Vec<u8>)> {
    use image::ImageDecoder;
    let reader = image::ImageReader::new(std::io::Cursor::new(bytes)).with_guessed_format()?;
    let mut dec = reader.into_decoder().map_err(|e| anyhow!("image decode: {e}"))?;
    let orient = dec.orientation().unwrap_or(image::metadata::Orientation::NoTransforms);
    let mut img = image::DynamicImage::from_decoder(dec).map_err(|e| anyhow!("image decode: {e}"))?;
    img.apply_orientation(orient);
    let (w, h) = (img.width(), img.height());
    let rgb = if img.color().has_alpha() {
        let rgba = img.to_rgba8();
        let mut out = Vec::with_capacity((w * h * 3) as usize);
        for p in rgba.pixels() {
            let a = p[3] as u32;
            for c in 0..3 {
                out.push(((p[c] as u32 * a + 255 * (255 - a) + 127) / 255) as u8);
            }
        }
        out
    } else {
        img.to_rgb8().into_raw()
    };
    Ok((w, h, rgb))
}

/// Resolve an OpenAI-style image reference: `data:image/...;base64,...`, `file://path`, or a local path.
pub fn load_image_ref(url: &str) -> Result<(u32, u32, Vec<u8>)> {
    use base64::Engine;
    let bytes = if let Some(rest) = url.strip_prefix("data:") {
        let (meta, data) = rest.split_once(',').ok_or_else(|| anyhow!("malformed data URL"))?;
        if !meta.ends_with(";base64") {
            bail!("data URL must be base64-encoded");
        }
        base64::engine::general_purpose::STANDARD
            .decode(data.trim().as_bytes())
            .or_else(|_| base64::engine::general_purpose::STANDARD_NO_PAD.decode(data.trim().as_bytes()))
            .map_err(|e| anyhow!("bad base64 in data URL: {e}"))?
    } else if url.starts_with("http://") || url.starts_with("https://") {
        bail!("remote image URLs are not supported; send a data: URL or a local file path");
    } else {
        let path = url.strip_prefix("file://").unwrap_or(url);
        std::fs::read(path).map_err(|e| anyhow!("reading image {path}: {e}"))?
    };
    decode_image(&bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn py_round_is_bankers() {
        assert_eq!(py_round(2.5), 2.0);
        assert_eq!(py_round(3.5), 4.0);
        assert_eq!(py_round(2.4999), 2.0);
    }

    #[test]
    fn identity_resize_and_grid() {
        let p = ProcessorConfig::default();
        assert_eq!(grid_for(320, 256, 1, &p).unwrap(), [1, 16, 20]);
        assert_eq!(grid_for(160, 128, 4, &p).unwrap(), [2, 8, 10]);
        let img = vec![7u8; 320 * 256 * 3];
        assert_eq!(resize_rgb8(&img, 320, 256, 320, 256), img);
        // constant image stays constant through the antialiased kernel
        let r = resize_rgb8(&img, 320, 256, 100, 300);
        assert!(r.iter().all(|&v| v == 7));
    }
}
