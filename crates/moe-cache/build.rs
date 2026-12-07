fn main() {
    println!("cargo:rerun-if-changed=cuda/moe_cache_kernels.cu");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    cc::Build::new()
        .cuda(true)
        .cudart("none") // moe-api links cudart_static
        // cc adds nvcc -G (device debug, no optimisation) whenever cargo debuginfo is on
        // (dev profile and profile.release debug=1): keep device code optimised.
        .debug(false)
        .file("cuda/moe_cache_kernels.cu")
        .flag("-arch=sm_89")
        .flag("-Xcompiler=/utf-8")
        .flag("-O3")
        .warnings(false)
        .compile("moe_cache_kernels");
}
