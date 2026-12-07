fn main() {
    println!("cargo:rerun-if-changed=cuda/vision.cu");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    if std::env::var_os("CARGO_FEATURE_GPU").is_none() {
        return;
    }
    // NOTE: .debug(false) is required: otherwise cc passes -G to nvcc (device debug, ~100x slower kernels).
    cc::Build::new()
        .cuda(true)
        .debug(false)
        .opt_level(3)
        .flag("-arch=sm_89")
        .flag("-Xcompiler=/utf-8")
        .flag("-O3")
        .flag("-std=c++17")
        .flag("-lineinfo")
        .file("cuda/vision.cu")
        .compile("moe_vision_cuda");
}
