#![forbid(unsafe_code)]

use sha2::{Digest, Sha256};
use std::{
    env,
    error::Error,
    fs,
    path::{Path, PathBuf},
    process::Command,
};

fn entries(dir: &Path) -> std::io::Result<Vec<fs::DirEntry>> {
    let mut entries = fs::read_dir(dir)?.collect::<std::io::Result<Vec<_>>>()?;
    entries.sort_unstable_by_key(fs::DirEntry::file_name);
    Ok(entries)
}

fn sources(dir: &Path, files: &mut Vec<PathBuf>) -> std::io::Result<()> {
    println!("cargo:rerun-if-changed={}", dir.display());
    for entry in entries(dir)? {
        let path = entry.path();
        if entry.file_type()?.is_dir() {
            sources(&path, files)?;
        } else {
            files.push(path);
        }
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let manifest_dir =
        PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").ok_or("missing CARGO_MANIFEST_DIR")?);
    let root = manifest_dir
        .ancestors()
        .nth(2)
        .ok_or("expected a workspace member under crates/")?;
    let crates = root.join("crates");
    println!("cargo:rerun-if-changed={}", crates.display());
    let mut files = vec![
        root.join("Cargo.toml"),
        root.join("Cargo.lock"),
        manifest_dir.join("build.rs"),
    ];
    for entry in entries(&crates)? {
        if !entry.file_type()?.is_dir() {
            continue;
        }
        let manifest = entry.path().join("Cargo.toml");
        if manifest.try_exists()? {
            files.push(manifest);
        }
        let src = entry.path().join("src");
        if src.try_exists()? {
            sources(&src, &mut files)?;
        }
    }
    // Frame the UTF-8 relative path and file contents separately; use / on every target.
    let mut inputs = Vec::new();
    for path in files {
        let name = path
            .strip_prefix(root)?
            .to_str()
            .ok_or("non-UTF-8 source path")?
            .replace(std::path::MAIN_SEPARATOR, "/");
        inputs.push((name, path));
    }
    inputs.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    let mut hash = Sha256::new();
    for (name, path) in inputs {
        println!("cargo:rerun-if-changed={}", path.display());
        let contents = fs::read(path)?;
        hash.update((name.len() as u64).to_be_bytes());
        hash.update(name.as_bytes());
        hash.update((contents.len() as u64).to_be_bytes());
        hash.update(contents);
    }
    let rustc = Command::new(env::var_os("RUSTC").ok_or("missing RUSTC")?)
        .arg("-V")
        .output()?;
    if !rustc.status.success() {
        return Err("rustc -V failed".into());
    }
    println!("cargo:rustc-env=MARGOT_SOURCE_DIGEST={:x}", hash.finalize());
    // some arithmetic is fused only where the target has the instruction, so builds with
    // different features must not share a checkpoint.
    println!(
        "cargo:rustc-env=MARGOT_TARGET={} {}",
        env::var("TARGET")?,
        env::var("CARGO_CFG_TARGET_FEATURE").unwrap_or_default()
    );
    println!(
        "cargo:rustc-env=MARGOT_RUSTC_VERSION={}",
        std::str::from_utf8(&rustc.stdout)?.trim()
    );
    Ok(())
}
