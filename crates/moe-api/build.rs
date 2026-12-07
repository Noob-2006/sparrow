fn main() {
    let cuda = std::env::var("CUDA_PATH")
        .unwrap_or_else(|_| r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5".to_string());
    println!("cargo:rustc-link-search=native={cuda}\\lib\\x64");
    // Static runtime: no cudart DLL needed at run time. Every crate's kernels share this one runtime.
    println!("cargo:rustc-link-lib=static=cudart_static");
    println!("cargo:rustc-link-lib=dylib=cuda");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
}
