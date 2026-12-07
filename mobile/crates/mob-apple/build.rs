// Native builds (TARGET == HOST: Windows/Linux test hosts, or a Mac building for itself) compile the MSL kernels as
// host C++ through shim/msl_shim.hpp, so every Metal kernel can run on the CPU (cfg `mob_host_kernels`).
// Cross builds (e.g. `cargo check --target aarch64-apple-darwin` from Windows) skip the C++ part: the Metal path
// compiles the same MSL at runtime (newLibraryWithSource) or loads a metallib built by scripts/build_macos.sh.
use std::env;

fn main() {
    println!("cargo::rustc-check-cfg=cfg(mob_host_kernels)");
    for d in ["msl", "shim"] {
        println!("cargo::rerun-if-changed={d}");
    }
    let target = env::var("TARGET").unwrap();
    let host = env::var("HOST").unwrap();
    if target != host || env::var_os("MOB_APPLE_NO_HOST_KERNELS").is_some() {
        return;
    }
    // On a Mac the real Metal device is the target; the CPU shim (ucontext fibers are deprecated on macOS) is opt-in.
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") && env::var_os("MOB_APPLE_HOST_KERNELS").is_none() {
        return;
    }
    let mut b = cc::Build::new();
    b.cpp(true).file("shim/host_kernels.cpp").file("shim/shim_runtime.cpp").debug(false).opt_level(2);
    if env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        b.flag("/std:c++17").flag("/EHsc").flag("/utf-8").flag("/wd4244").flag("/wd4267").flag("/wd4305");
    } else {
        b.flag("-std=c++17").flag("-Wno-unused-parameter").flag("-Wno-unused-variable").flag("-Wno-sign-compare");
    }
    b.compile("mob_apple_host_kernels");
    println!("cargo::rustc-cfg=mob_host_kernels");
}
