//! Pack -> load round trip of the pinned expert store on a small synthetic store (no model needed).
use moe_api::{ExpertId, ExpertStore};
use moe_cpu::mock::SyntheticExpertStore;
use moe_engine::store::{PinnedExpertStore, pack_to_file, read_header};

#[test]
fn pack_load_roundtrip() {
    let src = SyntheticExpertStore::new(3, 5, 256, 128, 7);
    let dir = std::env::temp_dir().join(format!("moe-engine-store-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("experts_test.bin");
    let h = pack_to_file(&src, &path, false).unwrap();
    assert_eq!(h.complete, 1);
    assert_eq!(read_header(&path).unwrap(), h);
    assert_eq!(std::fs::metadata(&path).unwrap().len() as usize, h.file_len());
    let p = PinnedExpertStore::open(&path, false).unwrap();
    assert_eq!(p.num_moe_layers(), 3);
    assert_eq!(p.num_experts(), 5);
    assert_eq!(p.layout(), src.layout());
    let n = src.layout().total;
    let (mut a, mut b) = (vec![0u8; n], vec![0u8; n]);
    for l in 0..3 {
        for e in 0..5 {
            let id = ExpertId::new(l, e);
            src.pack_expert(id, &mut a);
            p.pack_expert(id, &mut b);
            assert_eq!(a, b, "{id:?}");
            // host views point into the record with the canonical layout
            let v = p.expert_host(id);
            assert_eq!(v.gate.data, p.host_record(id));
            assert!(p.host_contiguous(id).is_none(), "not pinned -> no direct DMA");
        }
    }
    drop(p);
    // an incomplete file is refused
    let mut bytes = std::fs::read(&path).unwrap();
    bytes[36] = 0;
    std::fs::write(&path, &bytes).unwrap();
    assert!(PinnedExpertStore::open(&path, false).is_err());
    std::fs::remove_dir_all(&dir).ok();
}
