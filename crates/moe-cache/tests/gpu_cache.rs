//! GPU tests of GpuExpertCache: residency correctness, in-use fences, scheduler priority,
//! stale-prefetch dropping, admission, hot set. Small slot pools (<= 64 MB VRAM per test).
use moe_api::cuda::set_device;
use moe_api::{Event, ExpertCache, ExpertId, ExpertSlotLayout, Routing, Stream};
use moe_cache::mock::SyntheticExpertStore;
use moe_cache::{CacheConfig, GpuExpertCache};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

static GPU: Mutex<()> = Mutex::new(());

fn serial() -> std::sync::MutexGuard<'static, ()> {
    let g = GPU.lock().unwrap_or_else(|p| p.into_inner());
    set_device(0).unwrap();
    g
}

fn small_layout() -> ExpertSlotLayout {
    ExpertSlotLayout::new(256, 128)
}

fn routing(ids: &[u16]) -> Routing {
    Routing { n_tokens: 1, top_k: ids.len(), ids: ids.to_vec(), weights: vec![0.125; ids.len()] }
}

fn download_slot(cache: &GpuExpertCache, id: ExpertId) -> Vec<u8> {
    let slot = cache.slot_of(id).expect("resident");
    let n = cache.layout().total;
    let mut out = vec![0u8; n];
    let s = Stream::new().unwrap();
    moe_api::cuda::memcpy_d2h(out.as_mut_ptr(), cache.slot_ptr(slot), n, &s).unwrap();
    s.synchronize().unwrap();
    out
}

#[test]
fn residency_bytes_match_packed_expert_real_layout() {
    let _g = serial();
    let layout = ExpertSlotLayout::new(2048, 512);
    assert_eq!(layout.total, 3_146_496);
    let store = Arc::new(SyntheticExpertStore::new(layout, 2, 24));
    let mut cache = GpuExpertCache::new(store.clone(), CacheConfig::with_capacity(16)).unwrap();
    let s = Stream::new().unwrap();
    // prefetch path
    cache.observe(0, &routing(&[0, 1, 2, 3, 4, 5, 6, 7]));
    let hints: Vec<_> = (0..10).map(|e| (ExpertId::new(1, e), 0.9)).collect();
    cache.prefetch(&hints);
    cache.wait_idle(Duration::from_secs(10)).unwrap();
    let st = cache.ext_stats();
    assert_eq!(st.base.prefetch_issued, 10, "{st:?}");
    for e in 0..10 {
        let id = ExpertId::new(1, e);
        assert_eq!(download_slot(&cache, id), store.packed(id), "prefetched {id:?}");
        let r = cache.get(id).expect("hit");
        assert!(r.ready.is_none(), "copy completed after wait_idle");
        // dev view points into the slot with the canonical offsets
        let base = cache.slot_ptr(cache.slot_of(id).unwrap());
        assert_eq!(r.dev.gate.data, base);
        assert_eq!(r.dev.down.scale_inv, base.offset(layout.down_s_off));
        assert_eq!((r.dev.down.rows, r.dev.down.cols), (2048, 512));
    }
    assert_eq!(cache.stats().prefetch_useful, 10);
    // demand path with evictions (48 distinct experts through 16 slots)
    for round in 0..2 {
        for l in 0..2 {
            for e in 0..24 {
                let id = ExpertId::new(l, e);
                let r = cache.fetch_now(id, &s).unwrap();
                if let Some(ev) = &r.ready {
                    ev.synchronize().unwrap();
                }
                assert_eq!(download_slot(&cache, id), store.packed(id), "demand {id:?} round {round}");
            }
        }
    }
    let st = cache.ext_stats();
    assert!(st.evictions >= 30, "{st:?}");
    assert_eq!(st.base.resident, 16);
    assert!(cache.worker_error().is_none());
}

#[test]
fn in_use_fences_block_eviction() {
    let _g = serial();
    let store = Arc::new(SyntheticExpertStore::new(small_layout(), 1, 32));
    let s = Stream::new().unwrap();
    let busy = Stream::new().unwrap();

    // capacity 6: A..D fenced by a long GPU job, only E.. may be evicted
    let mut cache = GpuExpertCache::new(store.clone(), CacheConfig::with_capacity(6)).unwrap();
    let fenced: Vec<ExpertId> = (0..4).map(|e| ExpertId::new(0, e)).collect();
    for &id in &fenced {
        cache.fetch_now(id, &s).unwrap();
    }
    s.synchronize().unwrap();
    unsafe { assert_eq!(moe_cache::ffi::moe_cache_test_spin(800_000_000, busy.raw()), 0) }; // ~0.3 s
    let ev = Arc::new(Event::new().unwrap());
    ev.record(&busy).unwrap();
    cache.mark_in_use(&fenced, ev.clone());
    for e in 4..20 {
        cache.fetch_now(ExpertId::new(0, e), &s).unwrap();
    }
    s.synchronize().unwrap();
    assert!(!ev.is_done(), "spin kernel finished too early for the test to be meaningful");
    for &id in &fenced {
        assert!(cache.is_resident(id), "{id:?} evicted while in use");
    }
    ev.synchronize().unwrap();

    // capacity 4, all fenced: a demand fetch must wait for the fence
    let mut cache = GpuExpertCache::new(store.clone(), CacheConfig::with_capacity(4)).unwrap();
    for &id in &fenced {
        cache.fetch_now(id, &s).unwrap();
    }
    s.synchronize().unwrap();
    unsafe { moe_cache::ffi::moe_cache_test_spin(500_000_000, busy.raw()) };
    let ev = Arc::new(Event::new().unwrap());
    ev.record(&busy).unwrap();
    cache.mark_in_use(&fenced, ev.clone());
    let t0 = Instant::now();
    let id = ExpertId::new(0, 10);
    cache.fetch_now(id, &s).unwrap();
    assert!(ev.is_done(), "fetch_now reused an in-use slot before its fence completed");
    assert!(t0.elapsed() > Duration::from_millis(20));
    assert!(cache.ext_stats().fence_waits >= 1);
    s.synchronize().unwrap();
    assert_eq!(download_slot(&cache, id), store.packed(id));
}

#[test]
fn demand_preempts_queued_prefetches() {
    let _g = serial();
    // 4 ms per pack makes the queue drain slowly (40 hints ~ 160 ms)
    let store = Arc::new(SyntheticExpertStore::new(small_layout(), 4, 64).with_pack_delay(Duration::from_millis(4)));
    let mut cfg = CacheConfig::with_capacity(64);
    cfg.prefetch_staging = 2;
    let mut cache = GpuExpertCache::new(store.clone(), cfg).unwrap();
    let s = Stream::new().unwrap();
    cache.observe(0, &routing(&[0, 1, 2, 3, 4, 5, 6, 7]));
    let hints: Vec<_> = (0..40).map(|e| (ExpertId::new(1 + e % 2, e), 0.9)).collect();
    cache.prefetch(&hints);
    std::thread::sleep(Duration::from_millis(6));
    let t0 = Instant::now();
    let issued_before = cache.ext_stats().base.prefetch_issued;
    let want = ExpertId::new(3, 50);
    let r = cache.fetch_now(want, &s).unwrap();
    let dt = t0.elapsed();
    if let Some(e) = r.ready {
        e.synchronize().unwrap();
    }
    let issued_during = cache.ext_stats().base.prefetch_issued - issued_before;
    println!("demand latency behind 40 queued prefetches: {:?}, prefetches issued meanwhile: {issued_during}", dt);
    assert!(issued_during <= 1, "demand waited for {issued_during} prefetches");
    assert!(dt < Duration::from_millis(40), "demand took {dt:?}");
    assert_eq!(download_slot(&cache, want), store.packed(want));
    cache.wait_idle(Duration::from_secs(10)).unwrap();
    assert_eq!(cache.ext_stats().base.prefetch_issued, 40);
}

#[test]
fn stale_prefetches_are_dropped_and_queue_is_bounded() {
    let _g = serial();
    let store = Arc::new(SyntheticExpertStore::new(small_layout(), 4, 64).with_pack_delay(Duration::from_millis(4)));
    let mut cfg = CacheConfig::with_capacity(64);
    cfg.prefetch_queue_cap = 20;
    let mut cache = GpuExpertCache::new(store.clone(), cfg).unwrap();
    cache.observe(0, &routing(&[0, 1, 2, 3, 4, 5, 6, 7]));
    let hints: Vec<_> = (0..30).map(|e| (ExpertId::new(1, e), 0.5 + e as f32 / 100.0)).collect();
    cache.prefetch(&hints);
    let st = cache.ext_stats();
    assert!(st.prefetch_dropped_full >= 9, "{st:?}");
    std::thread::sleep(Duration::from_millis(10));
    // the forward pass moves past layer 1 and 2
    cache.observe(1, &routing(&[0, 1, 2, 3, 4, 5, 6, 7]));
    cache.observe(2, &routing(&[0, 1, 2, 3, 4, 5, 6, 7]));
    cache.wait_idle(Duration::from_secs(10)).unwrap();
    let st = cache.ext_stats();
    println!("{st:?}");
    assert!(st.prefetch_dropped_stale >= 15, "{st:?}");
    assert!(st.base.prefetch_issued <= 5, "{st:?}");
    // highest-probability hints were kept when the queue overflowed
    let resident: Vec<_> = cache.resident_ids();
    assert!(resident.iter().all(|id| id.expert >= 10), "{resident:?}");
}

#[test]
fn admission_hot_set_and_stats() {
    let _g = serial();
    let store = Arc::new(SyntheticExpertStore::new(small_layout(), 2, 64));
    let mut cache = GpuExpertCache::new(store.clone(), CacheConfig::with_capacity(8)).unwrap();
    let s = Stream::new().unwrap();
    // hot set: pin 3 experts
    let hot: Vec<ExpertId> = (0..3).map(|e| ExpertId::new(0, 60 + e)).collect();
    assert_eq!(cache.load_hot_set(&hot).unwrap(), 3);
    // 5 frequently used experts fill the rest
    let warm: Vec<u16> = (0..5).collect();
    for step in 0..20 {
        cache.observe(0, &routing(&warm));
        cache.observe(1, &routing(&[]));
        if step == 0 {
            for &e in &warm {
                cache.fetch_now(ExpertId::new(0, e as usize), &s).unwrap();
            }
        }
    }
    cache.observe(0, &routing(&warm));
    assert_eq!(cache.ext_stats().base.resident, 8);
    // speculative prefetch of a never-used expert must not displace the warm ones
    cache.prefetch(&[(ExpertId::new(1, 40), 0.5)]);
    cache.wait_idle(Duration::from_secs(5)).unwrap();
    let st = cache.ext_stats();
    assert_eq!(st.prefetch_rejected_admission, 1, "{st:?}");
    assert!(!cache.is_resident(ExpertId::new(1, 40)));
    // stats: hits / misses
    assert!(cache.get(ExpertId::new(0, 1)).is_some());
    assert!(cache.get(ExpertId::new(1, 41)).is_none());
    // demand churn never evicts pinned experts
    for e in 10..40 {
        cache.fetch_now(ExpertId::new(1, e), &s).unwrap();
    }
    for &id in &hot {
        assert!(cache.is_resident(id));
    }
    let st = cache.ext_stats();
    assert_eq!(st.pinned, 3);
    assert_eq!(st.base.hits, 1);
    assert_eq!(st.base.misses, 1);
    assert_eq!(st.base.capacity, 8);
    s.synchronize().unwrap();
    for &id in &hot {
        assert_eq!(download_slot(&cache, id), store.packed(id));
    }
}

/// Round 2e device residency table: published entries always name the slot that holds that expert's bytes;
/// an evicted expert's entry is cleared before its slot is refilled, and the slot is not refilled until the
/// GPU progress counter (or an idle epoch) proves no dispatch that could still read the old entry is in flight.
#[test]
fn device_table_tracks_residency_and_fences_reuse() {
    let _g = serial();
    let layout = small_layout();
    let ne = 16usize;
    let store = Arc::new(SyntheticExpertStore::new(layout, 2, ne));
    let mut cache = GpuExpertCache::new(store.clone(), CacheConfig::with_capacity(4)).unwrap();
    let tab = cache.enable_device_table().unwrap();
    let prog = cache.device_progress_ptr().unwrap();
    let epochs = cache.epoch_handle();
    let read_tab = || -> Vec<i32> { (0..ne).map(|e| unsafe { std::ptr::read_volatile(tab.add(ne + e)) }).collect() };
    let check = |cache: &GpuExpertCache| {
        let t = read_tab();
        let mut seen = std::collections::HashSet::new();
        for (e, &sl) in t.iter().enumerate() {
            if sl < 0 {
                continue;
            }
            let id = ExpertId::new(1, e);
            assert!(seen.insert(sl), "slot {sl} published twice: {t:?}");
            assert_eq!(cache.slot_of(id), Some(sl as usize), "table entry of {id:?} names the wrong slot");
            assert_eq!(download_slot(cache, id), store.packed(id), "table slot of {id:?} holds other bytes");
        }
    };
    // let the worker finish, then one observe (same layer as the last one -> no token advance, so queued
    // prefetches do not go stale) publishes completed fills
    let settle = |cache: &mut GpuExpertCache, _pos: u64| {
        std::thread::sleep(Duration::from_millis(100));
        cache.observe(0, &Routing { n_tokens: 1, top_k: 1, ids: vec![15], weights: vec![1.0] });
    };
    cache.observe(0, &Routing { n_tokens: 1, top_k: 1, ids: vec![15], weights: vec![1.0] });
    // fill the cache through prefetch; publication happens lazily (observe)
    cache.prefetch(&(0..4).map(|e| (ExpertId::new(1, e), 0.9)).collect::<Vec<_>>());
    cache.wait_idle(Duration::from_secs(10)).unwrap();
    settle(&mut cache, 0);
    let t = read_tab();
    assert!(t[..4].iter().all(|&v| v >= 0), "prefetched experts published: {t:?} {:?} {:?} {:?}", cache.ext_stats(), cache.device_table_info(), (0..4).map(|e| cache.slot_of(ExpertId::new(1, e))).collect::<Vec<_>>());
    check(&cache);
    // more prefetches with the progress counter frozen: victims are unpublished, but their slots must not be
    // refilled until the GPU is known to have moved on
    let before: Vec<i32> = read_tab();
    cache.prefetch(&(4..8).map(|e| (ExpertId::new(1, e), 0.95)).collect::<Vec<_>>());
    std::thread::sleep(Duration::from_millis(100));
    check(&cache);
    let mid = read_tab();
    let refilled = (4..8).filter(|&e| mid[e] >= 0).count();
    let unpublished = (0..4).filter(|&e| before[e] >= 0 && mid[e] < 0).count();
    assert_eq!(refilled, 0, "a drained slot was refilled without a fence: {mid:?}");
    // the GPU advances (two dispatches) -> drains complete, prefetches land
    unsafe { std::ptr::write_volatile(prog, std::ptr::read_volatile(prog) + 2) };
    std::thread::sleep(Duration::from_millis(100)); // no observe here: it would advance the token and stale the queue
    epochs.mark_idle();
    cache.wait_idle(Duration::from_secs(10)).unwrap();
    settle(&mut cache, 2);
    check(&cache);
    let end = read_tab();
    assert!((4..8).filter(|&e| end[e] >= 0).count() >= 1, "prefetches never landed after the fence: {end:?} (unpublished {unpublished}) {:?} {:?}", cache.ext_stats(), cache.device_table_info());
    // demand path with evictions: fetch_now syncs an epoch itself when it must reuse a draining slot
    let s = Stream::new().unwrap();
    for round in 0..3 {
        for e in 0..ne {
            let id = ExpertId::new(1, e);
            let r = cache.fetch_now(id, &s).unwrap();
            if let Some(ev) = &r.ready {
                ev.synchronize().unwrap();
            }
            cache.observe(1, &Routing { n_tokens: 1, top_k: 1, ids: vec![e as u16], weights: vec![1.0] });
            check(&cache);
            let _ = round;
        }
    }
    assert!(cache.worker_error().is_none());
    let (published, _, _, _) = cache.device_table_info().unwrap();
    assert!(published <= 4);
}
