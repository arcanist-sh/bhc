//! Deeply nested input must produce a diagnostic, not a stack overflow.

use bhc_parser::{parse_expr, parse_module};
use bhc_span::FileId;

const DEPTH: usize = 20_000;

/// The stack each test parses on: a main thread's default. The test
/// harness's own threads have 2 MiB, which 64 levels of debug-build parser
/// frames outgrew (the compiler parses on a 1 GiB thread); without the
/// depth cap, `DEPTH` levels overflow this too.
const STACK: usize = 8 * 1024 * 1024;

fn on_stack<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> T {
    std::thread::Builder::new()
        .stack_size(STACK)
        .spawn(f)
        .expect("spawn parser thread")
        .join()
        .expect("parser thread panicked")
}

#[test]
fn deeply_nested_parens_error_gracefully() {
    let src = format!("{}1{}", "(".repeat(DEPTH), ")".repeat(DEPTH));
    let diagnostics = on_stack(move || parse_expr(&src, FileId::new(0)).1);
    assert!(
        diagnostics.iter().any(|d| d.message.contains("nesting")),
        "expected a recursion-limit diagnostic, got: {diagnostics:?}"
    );
}

#[test]
fn deeply_nested_module_expr_errors_gracefully() {
    let src = format!("x = {}1{}\n", "(".repeat(DEPTH), ")".repeat(DEPTH));
    let diagnostics = on_stack(move || parse_module(&src, FileId::new(0)).1);
    assert!(
        !diagnostics.is_empty(),
        "expected diagnostics for deeply nested input"
    );
}
