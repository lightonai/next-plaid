fn main() {
    // Match the 8 MiB main-thread stack that Linux and macOS give executables by
    // default. Windows defaults to a 1 MiB PE stack, which unoptimized debug
    // builds of `colgrep` can exhaust during clap CLI construction (issue #191).
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os == "windows" {
        let target_env = std::env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
        if target_env == "msvc" {
            println!("cargo:rustc-link-arg-bin=colgrep=/STACK:8388608");
        } else {
            println!("cargo:rustc-link-arg-bin=colgrep=-Wl,--stack,8388608");
        }
    }
}
