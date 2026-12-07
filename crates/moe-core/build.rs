fn main() {
    let files = ["cuda/linear.cu", "cuda/elementwise.cu", "cuda/deltanet.cu", "cuda/attention.cu", "cuda/moe.cu", "cuda/fused.cu", "cuda/gemm8.cu", "cuda/dnchunk.cu"];
    let mut b = cc::Build::new();
    b.cuda(true)
        .cudart("static")
        .flag("-arch=sm_89")
        .flag("-O3")
        .flag("-Xcompiler=/utf-8")
        .flag("-Xcompiler=/MD")
        .flag("-std=c++17")
        .flag("-lineinfo")
        .warnings(false)
        .debug(false)
        .opt_level(2);
    for f in files {
        b.file(f);
        println!("cargo:rerun-if-changed={f}");
    }
    println!("cargo:rerun-if-changed=cuda/common.cuh");
    b.compile("moe_core_kernels");
}
