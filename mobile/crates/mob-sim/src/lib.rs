//! mob-sim: trace-driven performance simulator for the moe-engine mobile targets.
//! See NOTES.md for how to build/run, and REPORT.md / DEVICES.md for results and sources.
pub mod budget;
pub mod cache;
pub mod calib;
pub mod device;
pub mod flash;
pub mod model;
pub mod sim;
pub mod trace;
#[cfg(test)]
mod tests;
