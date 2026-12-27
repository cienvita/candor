// Builds the C++ shim against a llama.cpp checkout that has been built with
// shared libraries. DESIGN.md section 4 pins the commit: fc504f91d.
use std::{env, path::PathBuf};

fn main() {
    let root = env::var("LLAMA_CPP_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(env::var("HOME").unwrap()).join("src/llama.cpp"));
    let lib = root.join("build/bin");
    println!("cargo:rerun-if-env-changed=LLAMA_CPP_DIR");
    println!("cargo:rerun-if-changed=src/shim.cpp");
    cc::Build::new()
        .cpp(true)
        .std("c++17")
        .file("src/shim.cpp")
        .include(root.join("include"))
        .include(root.join("ggml/include"))
        .compile("candor_shim");
    println!("cargo:rustc-link-search=native={}", lib.display());
    for l in ["llama", "ggml", "ggml-base"] {
        println!("cargo:rustc-link-lib=dylib={l}");
    }
    // Lets dependents add an rpath so the binary finds the shared libraries.
    println!("cargo:lib_dir={}", lib.display());
}
