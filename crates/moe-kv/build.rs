fn main() {
    println!("cargo:rerun-if-changed=cuda/kv.cu");
    cc::Build::new()
        .cuda(true)
        .debug(false)
        .opt_level(3)
        .flag("-arch=sm_89")
        .flag("-Xcompiler=/utf-8")
        .flag("-O3")
        .flag("-std=c++17")
        .flag("-lineinfo")
        .file("cuda/kv.cu")
        .compile("moe_kv_cuda");
}
