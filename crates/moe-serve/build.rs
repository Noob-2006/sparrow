fn main() {
    println!("cargo:rerun-if-changed=cuda/moe_serve_kernels.cu");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    cc::Build::new()
        .cuda(true)
        .debug(false)
        .opt_level(3)
        .file("cuda/moe_serve_kernels.cu")
        .flag("-arch=sm_89")
        .flag("-Xcompiler=/utf-8")
        .flag("-O3")
        .compile("moe_serve_kernels");
}
