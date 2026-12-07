//! moe-cache (M3): VRAM expert cache + PCIe prefetch scheduler + expert predictors +
//! routing traces and an offline simulator. See NOTES.md.
pub mod cache;
pub mod cross_layer;
pub mod ffi;
pub mod mock;
pub mod policy;
pub mod predictor;
pub mod sim;
pub mod trace;

pub use cache::{CacheConfig, EpochHandle, ExtStats, GpuExpertCache};
pub use cross_layer::{CrossLayerConfig, CrossLayerPredictor, CrossLayerWeights, LayerRouterWeights};
pub use predictor::{CombinedPredictor, DraftTokenPredictor, Predictor, RoutingObserver, TemporalPredictor};
pub use trace::{synth_trace, hot_set_from_trace, SynthParams, Trace, TraceHeader, TraceRecorder};
