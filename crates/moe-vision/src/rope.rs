//! MRoPE positions (HF `Qwen4MoeModel.get_rope_index`) and the placeholder token layout of
//! `processing_qwen4.Qwen4VLProcessor` (`replace_image_token` / `replace_video_token`).
//!
//! Layout produced by the chat template + processor:
//! * image: `<|vision_start|>` + N x `<|image_pad|>` + `<|vision_end|>`, N = t*h*w / merge^2 (grid before merge);
//! * video: `<|vision_start|>` + for each temporal group i: `<{ts_i:.1f} seconds><|vision_start|>` +
//!   (h*w/merge^2) x `<|video_pad|>` + `<|vision_end|>`, then the template's own `<|vision_end|>`.
//!   (The template emits `<|vision_start|><|video_pad|><|vision_end|>` and the single pad is replaced.)
//!
//! Positions: text tokens advance t = h = w together; each image / each video frame group gets
//! t = start, h = start + row, w = start + col (merged grid), and the running position then advances by
//! max(h, w) of that grid. delta = max(position) + 1 - seq_len is applied to every later text token
//! (generation continues at cache_index + delta).
use anyhow::{Result, bail};

/// Token type as in `create_mm_token_type_ids`: 0 text, 1 image, 2 video.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokType {
    Text,
    Image,
    Video,
}

/// `get_rope_index` for one sequence. `image_grids` / `video_grids` are HF `*_grid_thw` (BEFORE merge), in
/// order of appearance. Returns per-token (t, h, w) and the rope delta.
pub fn get_rope_index(
    ids: &[u32],
    image_token_id: u32,
    video_token_id: u32,
    image_grids: &[[usize; 3]],
    video_grids: &[[usize; 3]],
    spatial_merge: usize,
) -> Result<(Vec<[i64; 3]>, i64)> {
    // videos are split per temporal group (timestamps separate the frames)
    let mut vids: Vec<[usize; 3]> = vec![];
    for g in video_grids {
        for _ in 0..g[0] {
            vids.push([1, g[1], g[2]]);
        }
    }
    let ty = |t: u32| {
        if t == image_token_id {
            TokType::Image
        } else if t == video_token_id {
            TokType::Video
        } else {
            TokType::Text
        }
    };
    let (mut img_it, mut vid_it) = (image_grids.iter(), vids.iter());
    let mut pos: Vec<[i64; 3]> = Vec::with_capacity(ids.len());
    let mut current: i64 = 0;
    let mut i = 0;
    while i < ids.len() {
        let k = ty(ids[i]);
        let mut j = i + 1;
        while j < ids.len() && ty(ids[j]) == k {
            j += 1;
        }
        match k {
            TokType::Text => {
                for n in 0..(j - i) as i64 {
                    let p = current + n;
                    pos.push([p, p, p]);
                }
                current += (j - i) as i64;
            }
            _ => {
                let g = match k {
                    TokType::Image => img_it.next(),
                    _ => vid_it.next(),
                };
                let Some(g) = g else { bail!("more {k:?} placeholder runs than grids") };
                let (lt, lh, lw) = (g[0], g[1] / spatial_merge, g[2] / spatial_merge);
                // HF consumes exactly one grid per run and assumes the run length matches; enforce it.
                if lt * lh * lw != j - i {
                    bail!("{k:?} run of {} tokens at {i} does not match grid {:?} ({} tokens)", j - i, g, lt * lh * lw);
                }
                for t in 0..lt as i64 {
                    for h in 0..lh as i64 {
                        for w in 0..lw as i64 {
                            pos.push([t + current, h + current, w + current]);
                        }
                    }
                }
                current += lh.max(lw) as i64;
            }
        }
        i = j;
    }
    let max = pos.iter().flat_map(|p| p.iter().copied()).max().unwrap_or(-1);
    Ok((pos, max + 1 - ids.len() as i64))
}

/// Text-only continuation positions: cache index + delta on all three axes.
pub fn text_positions(start_cache_index: usize, n: usize, delta: i64) -> Vec<[i64; 3]> {
    (0..n).map(|i| {
        let p = (start_cache_index + i) as i64 + delta;
        [p, p, p]
    }).collect()
}

/// Number of LLM tokens for a (pre-merge) grid.
pub fn merged_tokens(grid: [usize; 3], spatial_merge: usize) -> usize {
    grid[0] * grid[1] * grid[2] / (spatial_merge * spatial_merge)
}

/// Python `f"{x:.1f}"` (correctly rounded, ties-to-even on the exact binary value).
pub fn py_fmt_1f(x: f64) -> String {
    // Rust's `{:.1}` formatting is exact (Grisu with Dragon fallback) and rounds ties to even like CPython.
    let s = format!("{x:.1}");
    if s == "-0.0" { "-0.0".into() } else { s }
}

/// `Qwen4VLProcessor._calculate_timestamps` with `frames_indices = 0..n_frames` (frames given pre-sampled)
/// and timestamp_anchor "midpoint".
pub fn video_timestamps(n_frames: usize, fps: f64, temporal_patch: usize) -> Vec<f64> {
    let mut idx: Vec<usize> = (0..n_frames).collect();
    if idx.len() % temporal_patch != 0 {
        let last = *idx.last().unwrap_or(&0);
        while idx.len() % temporal_patch != 0 {
            idx.push(last);
        }
    }
    let ts: Vec<f64> = idx.iter().map(|&i| i as f64 / fps).collect();
    (0..ts.len()).step_by(temporal_patch).map(|i| (ts[i] + ts[i + temporal_patch - 1]) / 2.0).collect()
}

/// Replacement text for the single `<|video_pad|>` of a video (`replace_video_token`); tokenize with
/// allow_special = true. `grid` is the pre-merge video grid.
pub fn video_replacement(grid: [usize; 3], n_frames: usize, fps: f64, temporal_patch: usize, spatial_merge: usize) -> String {
    let per_frame = grid[1] * grid[2] / (spatial_merge * spatial_merge);
    let ts = video_timestamps(n_frames, fps, temporal_patch);
    let mut s = String::new();
    for f in 0..grid[0] {
        s.push_str(&format!("<{} seconds>", py_fmt_1f(ts[f])));
        s.push_str("<|vision_start|>");
        for _ in 0..per_frame {
            s.push_str("<|video_pad|>");
        }
        s.push_str("<|vision_end|>");
    }
    s
}

/// Expand single vision pads (as emitted by the chat template) into their full runs.
/// `image_runs[i]` / `video_runs[i]` are the token ids replacing the i-th `<|image_pad|>` / `<|video_pad|>`
/// (`Qwen4VLProcessor._expand_pad_ids`). Returns the expanded ids and, for each visual in order of appearance,
/// (kind, offset of its first pad token in the expanded ids).
pub fn expand_pads(
    ids: &[u32],
    image_token_id: u32,
    video_token_id: u32,
    image_runs: &[Vec<u32>],
    video_runs: &[Vec<u32>],
) -> Result<(Vec<u32>, Vec<(TokType, usize)>)> {
    let n_img = ids.iter().filter(|&&t| t == image_token_id).count();
    let n_vid = ids.iter().filter(|&&t| t == video_token_id).count();
    if n_img != image_runs.len() || n_vid != video_runs.len() {
        bail!(
            "got {} image(s) and {} video(s) but the prompt carries {n_img} <|image_pad|> and {n_vid} <|video_pad|> placeholder(s)",
            image_runs.len(),
            video_runs.len()
        );
    }
    let (mut ii, mut vi) = (0, 0);
    let mut out = Vec::with_capacity(ids.len());
    let mut visuals = vec![];
    for &t in ids {
        if t == image_token_id {
            let run = &image_runs[ii];
            ii += 1;
            let first = run.iter().position(|&x| x == image_token_id).unwrap_or(0);
            visuals.push((TokType::Image, out.len() + first));
            out.extend_from_slice(run);
        } else if t == video_token_id {
            let run = &video_runs[vi];
            vi += 1;
            let first = run.iter().position(|&x| x == video_token_id).unwrap_or(0);
            visuals.push((TokType::Video, out.len() + first));
            out.extend_from_slice(run);
        } else {
            out.push(t);
        }
    }
    Ok((out, visuals))
}

/// Offsets of every maximal run of `token` in `ids` as (start, len).
pub fn runs_of(ids: &[u32], token: u32) -> Vec<(usize, usize)> {
    let mut out = vec![];
    let mut i = 0;
    while i < ids.len() {
        if ids[i] == token {
            let s = i;
            while i < ids.len() && ids[i] == token {
                i += 1;
            }
            out.push((s, i - s));
        } else {
            i += 1;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_float_format() {
        // values checked against CPython f"{x:.1f}"
        for (x, s) in [(0.25, "0.2"), (0.75, "0.8"), (1.25, "1.2"), (2.25, "2.2"), (0.35, "0.3"), (0.05, "0.1"),
                       (0.15, "0.1"), (1.0 / 3.0, "0.3"), (5.0 / 3.0, "1.7"), (3.0, "3.0"), (0.45, "0.5"), (12.65, "12.7")] {
            assert_eq!(py_fmt_1f(x), s, "{x}");
        }
    }

    #[test]
    fn timestamps_midpoint() {
        assert_eq!(video_timestamps(4, 2.0, 2), vec![0.25, 1.25]);
        assert_eq!(video_timestamps(3, 2.0, 2), vec![0.25, 1.0]);
    }

    #[test]
    fn text_only_positions() {
        let (p, d) = get_rope_index(&[1, 2, 3], 9, 10, &[], &[], 2).unwrap();
        assert_eq!(p, vec![[0, 0, 0], [1, 1, 1], [2, 2, 2]]);
        assert_eq!(d, 0);
    }

    #[test]
    fn image_positions() {
        // grid 1x4x6 -> merged 2x3 = 6 tokens
        let ids = [1, 7, 9, 9, 9, 9, 9, 9, 8, 2];
        let (p, d) = get_rope_index(&ids, 9, 10, &[[1, 4, 6]], &[], 2).unwrap();
        assert_eq!(&p[..2], &[[0, 0, 0], [1, 1, 1]]);
        assert_eq!(p[2], [2, 2, 2]);
        assert_eq!(p[7], [2, 3, 4]);
        assert_eq!(p[8], [5, 5, 5]); // 2 + max(2,3)
        assert_eq!(d, 7 - 10);
    }
}
