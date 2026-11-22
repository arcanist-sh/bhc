//! Compile the e2e fixtures through the playground's in-browser path and run
//! them with wasmtime, as a measure of how close it is to `bhc --target=wasi`.
//!
//! Ignored by default (needs `wasmtime` on PATH). Run with
//! `cargo test -p bhc-playground --test compile_fixtures -- --ignored --nocapture`.

use std::path::{Path, PathBuf};
use std::process::Command;

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../bhc-e2e-tests/fixtures")
}

/// Single-module fixtures that the WASM e2e suite runs (no extra sources,
/// no stdin, no test.toml restricting backends to native).
fn wasm_fixtures() -> Vec<PathBuf> {
    let mut out = Vec::new();
    for tier in ["tier1_simple", "tier2_functions", "tier3_io"] {
        let Ok(entries) = std::fs::read_dir(fixtures().join(tier)) else {
            continue;
        };
        for entry in entries.flatten() {
            let dir = entry.path();
            let sources = std::fs::read_dir(&dir)
                .map(|d| {
                    d.flatten()
                        .filter(|e| e.path().extension().is_some_and(|x| x == "hs"))
                        .count()
                })
                .unwrap_or(0);
            let config = std::fs::read_to_string(dir.join("test.toml")).unwrap_or_default();
            if sources == 1
                && dir.join("main.hs").exists()
                && dir.join("expected.txt").exists()
                && !config.contains("backends")
                && !dir.join("stdin.txt").exists()
            {
                out.push(dir);
            }
        }
    }
    out.sort();
    out
}

#[test]
#[ignore = "needs wasmtime"]
fn playground_compiles_fixtures() {
    // The compiler recurses deeply; the CLI runs it on a large stack too.
    std::thread::Builder::new()
        .stack_size(512 * 1024 * 1024)
        .spawn(run_fixtures)
        .expect("thread")
        .join()
        .expect("fixture run panicked");
}

fn run_fixtures() {
    let work = std::env::temp_dir().join("bhc-playground-fixtures");
    std::fs::create_dir_all(&work).expect("work dir");
    let (mut pass, mut fail, mut no_compile) = (0, Vec::new(), Vec::new());
    for dir in wasm_fixtures() {
        let name = dir.strip_prefix(fixtures()).unwrap().display().to_string();
        let source = std::fs::read_to_string(dir.join("main.hs")).unwrap();
        let expected = std::fs::read_to_string(dir.join("expected.txt")).unwrap();
        match bhc_playground::compile::compile_to_wasm(&source) {
            Err(e) => no_compile.push(format!(
                "{name} [{}] {}",
                e.phase,
                e.rendered.lines().next().unwrap_or("")
            )),
            Ok(compiled) => {
                let module = work.join(format!("{}.wasm", name.replace('/', "_")));
                std::fs::write(&module, &compiled.wasm).unwrap();
                let out = Command::new("wasmtime")
                    .arg("run")
                    .arg("--dir")
                    .arg(&work)
                    .arg(&module)
                    .current_dir(&work)
                    .output()
                    .expect("wasmtime");
                if String::from_utf8_lossy(&out.stdout) == expected {
                    pass += 1;
                } else {
                    fail.push(name);
                }
            }
        }
    }
    println!(
        "playground compile: {pass} pass, {} wrong output, {} do not compile",
        fail.len(),
        no_compile.len()
    );
    for f in &fail {
        println!("  wrong: {f}");
    }
    for f in &no_compile {
        println!("  no compile: {f}");
    }
}
