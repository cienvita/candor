// Adds an rpath to the llama.cpp shared libraries that candor-engine links.
fn main() {
    if let Ok(dir) = std::env::var("DEP_CANDOR_SHIM_LIB_DIR") {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{dir}");
    }
}
