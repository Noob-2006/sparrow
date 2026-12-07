fn main() {
    // ---- C++ CPU kernels (MSVC) ----
    println!("cargo:rerun-if-changed=cpp/moe_cpu.cpp");
    println!("cargo:rerun-if-changed=cpp/moe_cpu.h");
    cc::Build::new()
        .cpp(true)
        .opt_level(2)
        .file("cpp/moe_cpu.cpp")
        .flag("/O2")
        .flag("/arch:AVX2")
        .flag("/std:c++20")
        .flag("/utf-8")
        .flag("/EHsc")
        .warnings(false)
        .compile("moe_cpu_kernels");
    println!("cargo:rustc-link-lib=dylib=Synchronization"); // WaitOnAddress

    // ---- CUDA kernels (add/zero + mock reference expert kernels) ----
    println!("cargo:rerun-if-changed=cuda/moe_cpu_kernels.cu");
    cc::Build::new()
        .cuda(true)
        .debug(false)
        .cudart("none") // moe-api links cudart_static
        .file("cuda/moe_cpu_kernels.cu")
        .flag("-arch=sm_89")
        .flag("-Xcompiler=/utf-8")
        .flag("-O3")
        .warnings(false)
        .compile("moe_cpu_cuda");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
}
