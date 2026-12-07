//! get_rope_index + placeholder layout vs HF (fixture rope.json from scripts/hf_reference.py `rope`).
mod common;
use common::*;
use moe_vision::rope;

#[test]
fn rope_index_matches_hf() {
    let cases: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(data("rope.json")).unwrap()).unwrap();
    let tk = moe_vision::VisionTokens::default();
    for c in cases.as_array().unwrap() {
        let name = c["name"].as_str().unwrap();
        let ids: Vec<u32> = serde_json::from_value(c["ids"].clone()).unwrap();
        let mut img = vec![];
        let mut vid = vec![];
        let mut vids_meta = vec![];
        for v in c["visuals"].as_array().unwrap() {
            let g: [usize; 3] = serde_json::from_value(v["grid"].clone()).unwrap();
            if v["kind"] == "image" {
                img.push(g)
            } else {
                vid.push(g);
                vids_meta.push((g, v["frames"].as_u64().unwrap() as usize, v["fps"].as_f64().unwrap()));
            }
        }
        let (pos, delta) = rope::get_rope_index(&ids, tk.image_token_id, tk.video_token_id, &img, &vid, 2).unwrap();
        let want: Vec<Vec<i64>> = serde_json::from_value(c["positions"].clone()).unwrap();
        for (i, p) in pos.iter().enumerate() {
            for a in 0..3 {
                assert_eq!(p[a], want[a][i], "{name}: token {i} axis {a}");
            }
        }
        assert_eq!(delta, c["delta"].as_i64().unwrap(), "{name}: delta");
        // video replacement strings (timestamps + per-frame runs)
        let reps: Vec<String> = serde_json::from_value(c["replacements"].clone()).unwrap();
        let n_img = img.len();
        for (k, (g, frames, fps)) in vids_meta.iter().enumerate() {
            assert_eq!(rope::video_replacement(*g, *frames, *fps, 2, 2), reps[n_img + k], "{name}: video {k} replacement");
        }
        for (k, g) in img.iter().enumerate() {
            assert_eq!(reps[k].matches("<|image_pad|>").count(), rope::merged_tokens(*g, 2), "{name}: image {k}");
        }
        println!("{name}: {} tokens, delta {delta}: positions identical to HF", ids.len());
    }
}
