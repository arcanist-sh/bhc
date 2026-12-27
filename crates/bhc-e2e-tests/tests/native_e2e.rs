//! Native backend E2E tests.
//!
//! These tests compile Haskell programs to native executables via LLVM
//! and verify correct output.

use bhc_e2e_tests::{discover_fixtures, format_failure_report, Backend, E2ERunner, Profile};

/// Run a single fixture test for native backend.
fn run_native_test(fixture_name: &str, profile: Profile) {
    let runner = E2ERunner::native(profile).keep_artifacts();
    let result = runner
        .run_fixture(fixture_name)
        .expect("Failed to run test");

    if !result.is_pass() && !result.is_skipped() {
        let fixture_path = bhc_e2e_tests::fixtures_dir().join(fixture_name);
        let test_case = bhc_e2e_tests::E2ETestCase::from_fixture(&fixture_path).unwrap();
        let report = format_failure_report(&test_case, Backend::Native, profile, &result, None);
        panic!("{}", report);
    }

    assert!(
        result.is_pass() || result.is_skipped(),
        "Test failed: {:?}",
        result
    );
}

/// Check that a program under `fixtures/rejected/` does not type-check, and
/// that the error says `needle`.
fn expect_rejected(file: &str, needle: &str) {
    let path = bhc_e2e_tests::fixtures_dir().join("rejected").join(file);
    let output = std::process::Command::new("cargo")
        // Cargo 1.100 prints lints of its own to stderr, even with --quiet.
        .env("CARGO_BUILD_WARNINGS", "allow")
        .args(["run", "--quiet", "-p", "bhc", "--", "check"])
        .arg(&path)
        .output()
        .expect("failed to run the compiler");
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        !output.status.success(),
        "{file} was accepted, expected an error containing `{needle}`:\n{text}"
    );
    assert!(
        text.contains(needle),
        "{file} was rejected, but not with `{needle}`:\n{text}"
    );
}

/// Equations with different numbers of arguments are an error (#97).
#[test]
fn test_rejected_equation_arity() {
    expect_rejected(
        "equation_arity.hs",
        "error[E0013]: equations for `f` have different numbers of arguments",
    );
}

/// A hundred small programs GHC rejects, in the style of GHC's own
/// `should_fail` tests (#97): each must be rejected by `bhc check` with the
/// error its first line pins (`-- expect: error[E0040]: No instance for …`),
/// and without crashing. When a change makes an error better, update the
/// pinned line; when it makes a program compile, that is a regression.
#[test]
fn test_rejected_corpus() {
    let dir = bhc_e2e_tests::fixtures_dir()
        .join("rejected")
        .join("corpus");
    let mut files: Vec<_> = std::fs::read_dir(&dir)
        .expect("the corpus directory")
        .map(|e| e.expect("a corpus entry").path())
        .filter(|p| p.extension().is_some_and(|e| e == "hs"))
        .collect();
    files.sort();
    assert_eq!(files.len(), 100, "the corpus has a hundred programs");
    let mut failures = Vec::new();
    for path in &files {
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        let source = std::fs::read_to_string(path).expect("a corpus program");
        let expected = source
            .lines()
            .next()
            .and_then(|l| l.strip_prefix("-- expect: "))
            .unwrap_or_else(|| panic!("{name} has no `-- expect:` line"));
        // Through `cargo run`, like the other tests: running
        // target/debug/bhc directly raced their rebuilds of it, and the
        // binary was briefly missing ("No such file or directory").
        let output = std::process::Command::new("cargo")
            .env("CARGO_BUILD_WARNINGS", "allow")
            .args(["run", "--quiet", "-p", "bhc", "--", "check"])
            .arg(path)
            .output()
            .expect("failed to run the compiler");
        let text = String::from_utf8_lossy(&output.stderr);
        let first = text.lines().find(|l| l.starts_with("error"));
        match output.status.code() {
            Some(0) => failures.push(format!("{name}: accepted")),
            Some(1) if first == Some(expected) => {}
            Some(1) => failures.push(format!(
                "{name}: expected `{expected}`, got `{}`",
                first.unwrap_or("no error line")
            )),
            code => failures.push(format!("{name}: exit status {code:?}\n{text}")),
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {} corpus programs:\n{}",
        failures.len(),
        files.len(),
        failures.join("\n")
    );
}

/// Compile `rejected/<file>` to an executable (so code generation runs) with
/// runtime stubs not allowed, and expect it to fail with `needle`.
fn expect_build_rejected(file: &str, needle: &str) {
    let path = bhc_e2e_tests::fixtures_dir().join("rejected").join(file);
    let out = tempfile::tempdir().expect("temporary directory");
    let output = std::process::Command::new("cargo")
        .env("CARGO_BUILD_WARNINGS", "allow")
        .args(["run", "--quiet", "-p", "bhc", "--"])
        .arg(&path)
        .arg("-o")
        .arg(out.path().join("program"))
        .env_remove("BHC_ALLOW_STUBS")
        .output()
        .expect("failed to run the compiler");
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        !output.status.success(),
        "{file} was built, expected an error containing `{needle}`:\n{text}"
    );
    assert!(
        text.contains(needle),
        "{file} was rejected, but not with `{needle}`:\n{text}"
    );
}

#[test]
fn test_rejected_method_without_instance() {
    expect_build_rejected(
        "method_without_instance.hs",
        // The type checker rejects it now, before code generation (#97).
        "No instance for `C [Char]`",
    );
}

#[test]
fn test_rejected_unimplemented_function() {
    expect_build_rejected(
        "unimplemented_function.hs",
        "`readProcess` is not implemented by bhc; the program cannot be compiled",
    );
}

// =============================================================================
// Programs the type checker must reject
// =============================================================================

#[test]
fn test_rejected_show_function() {
    expect_rejected("show_function.hs", "No instance for `Show (Int -> Int)`");
}

#[test]
fn test_rejected_compare_mismatched() {
    expect_rejected("compare_mismatched.hs", "type mismatch: expected `Int`");
}

#[test]
fn test_rejected_ordering_constructor_mismatched() {
    expect_rejected(
        "ordering_constructor_mismatched.hs",
        "type mismatch: expected `Ordering`, found `Char`",
    );
}

#[test]
fn test_rejected_do_ends_in_let() {
    expect_rejected(
        "do_ends_in_let.hs",
        "the last statement in a `do` block must be an expression",
    );
}

#[test]
fn test_rejected_pattern_binding_component_types() {
    expect_rejected(
        "pattern_binding_component_types.hs",
        "expected `[Bool]`, found `Int`",
    );
}

#[test]
fn test_rejected_foldable_use_then_another() {
    expect_rejected(
        "foldable_use_then_another.hs",
        "expected `Int`, found `Bool`",
    );
}

#[test]
fn test_rejected_sum_string() {
    expect_rejected("sum_string.hs", "No instance for `Num Char`");
}

#[test]
fn test_rejected_arithmetic_not_numbers() {
    let file = "arithmetic_not_numbers.hs";
    expect_rejected(file, "No instance for `Num Char`");
    expect_rejected(file, "No instance for `Num Bool`");
    expect_rejected(file, "No instance for `Num (");
    expect_rejected(file, "No instance for `Integral Char`");
}

#[test]
fn test_rejected_show_tuple_section() {
    expect_rejected("show_tuple_section.hs", "No instance for `Show (");
}

#[test]
fn test_rejected_compare_functions() {
    // The operand type is not fully resolved in the message (`t1 -> t1`).
    expect_rejected("compare_functions.hs", "No instance for `Eq (");
    expect_rejected(
        "compare_functions.hs",
        "No instance for `Ord (Bool -> Bool)`",
    );
}

#[test]
fn test_rejected_numeric_types_distinct() {
    let file = "numeric_types_distinct.hs";
    expect_rejected(file, "expected `Integer`, found `Int`");
    expect_rejected(file, "expected `Int`, found `Double`");
    expect_rejected(file, "expected `Int`, found `Integer`");
    expect_rejected(file, "No instance for `Integral Double`");
}

#[test]
fn test_rejected_missing_derived_instance() {
    let file = "missing_derived_instance.hs";
    expect_rejected(file, "No instance for `Show T`");
    expect_rejected(file, "No instance for `Eq T`");
    expect_rejected(file, "No instance for `Ord T`");
}

#[test]
fn test_rejected_ill_kinded() {
    let file = "ill_kinded.hs";
    expect_rejected(
        file,
        "`Maybe` expects an argument of kind `*`, but `Maybe` has kind `* -> *`",
    );
    expect_rejected(
        file,
        "`Maybe` has kind `* -> *`, but `C` expects a type of kind `*`",
    );
    expect_rejected(
        file,
        "`Maybe` has kind `* -> *`, but a type of kind `*` is expected",
    );
    expect_rejected(file, "`Int` has kind `*` and cannot be applied to `Int`");
    expect_rejected(
        file,
        "`T` expects an argument of kind `* -> *`, but `Int` has kind `*`",
    );
    expect_rejected(
        file,
        "`S` has kind `* -> *`, but a type of kind `*` is expected",
    );
}

#[test]
fn test_rejected_signature_too_general() {
    let file = "signature_too_general.hs";
    expect_rejected(
        file,
        "`constant` is less polymorphic than its signature `a -> a`",
    );
    expect_rejected(
        file,
        "`coerce` is less polymorphic than its signature `a -> b`",
    );
    expect_rejected(file, "`pick` is less polymorphic than its signature");
    expect_rejected(
        file,
        "`fromInt` is less polymorphic than its signature `Int -> a`",
    );
}

#[test]
fn test_rejected_literal_not_a_number() {
    let file = "literal_not_a_number.hs";
    expect_rejected(file, "No instance for `Num [");
    expect_rejected(file, "No instance for `Num (");
    expect_rejected(file, "No instance for `Num (IO ");
}

#[test]
fn test_rejected_instance_errors() {
    let file = "instance_errors.hs";
    expect_rejected(
        file,
        "`size` in `instance Size Int` does not have the type the class gives it",
    );
    expect_rejected(file, "`weight` is not a method of class `Size`");
    expect_rejected(file, "No instance for `Size Char`");
    expect_rejected(file, "No instance for `Box []`");
}

#[test]
fn test_rejected_signature_missing_constraint() {
    let file = "signature_missing_constraint.hs";
    expect_rejected(file, "No instance for `Num a` in `increment`");
    expect_rejected(file, "No instance for `Fractional a` in `half`");
}

/// Pattern warnings name the definition's or equation's file, line and
/// column, and the program still builds (#146).
#[test]
fn test_pattern_warnings_are_located() {
    let path = bhc_e2e_tests::fixtures_dir()
        .join("warnings")
        .join("patterns.hs");
    let out = tempfile::tempdir().expect("temporary directory");
    let output = std::process::Command::new("cargo")
        .env("CARGO_BUILD_WARNINGS", "allow")
        .args(["run", "--quiet", "-p", "bhc", "--"])
        .arg(&path)
        .arg("-o")
        .arg(out.path().join("program"))
        .output()
        .expect("failed to run the compiler");
    let text = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "patterns.hs did not build:\n{text}"
    );
    for needle in [
        "warning[W0040]: pattern match(es) are non-exhaustive in `isTrue`",
        "patterns.hs:4:1",
        "patterns not matched: False",
        "warning[W0041]: pattern match is redundant in `classify`",
        "patterns.hs:8:1",
    ] {
        assert!(text.contains(needle), "no `{needle}` in:\n{text}");
    }
}

/// Build `warnings/<file>` with `flags`, returning whether it built and its
/// standard error.
fn build_warnings_fixture(file: &str, flags: &[&str]) -> (bool, String) {
    let path = bhc_e2e_tests::fixtures_dir().join("warnings").join(file);
    let out = tempfile::tempdir().expect("temporary directory");
    let output = std::process::Command::new("cargo")
        .env("CARGO_BUILD_WARNINGS", "allow")
        .args(["run", "--quiet", "-p", "bhc", "--"])
        .args(flags)
        .arg(&path)
        .arg("-o")
        .arg(out.path().join("program"))
        .output()
        .expect("failed to run the compiler");
    (
        output.status.success(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

/// A generated record-field selector draws no non-exhaustive warning, as in
/// GHC: `width` of `Circle d | Rect { width, height }` warned W0040.
#[test]
fn test_record_selectors_no_warning() {
    let (ok, text) = build_warnings_fixture("record_selectors.hs", &[]);
    assert!(ok, "{text}");
    assert!(!text.contains("W0040"), "{text}");
}

/// The `-W` flags, read as GHC reads them: `-Wno-<name>` turns a warning
/// off, `-w` turns them all off, a later flag overrides an earlier one, and
/// `-Werror` fails the build when a warning is shown (#146).
#[test]
fn test_warning_flags() {
    let (ok, text) = build_warnings_fixture("patterns.hs", &["-Wno-incomplete-patterns"]);
    assert!(
        ok && !text.contains("W0040") && text.contains("W0041"),
        "{text}"
    );
    let (ok, text) = build_warnings_fixture("patterns.hs", &["-w"]);
    assert!(ok && !text.contains("warning"), "{text}");
    let (ok, text) = build_warnings_fixture("patterns.hs", &["-w", "-Wincomplete-patterns"]);
    assert!(
        ok && text.contains("W0040") && !text.contains("W0041"),
        "{text}"
    );
    let (ok, text) = build_warnings_fixture("patterns.hs", &["-Werror"]);
    assert!(
        !ok && text.contains("2 warnings treated as errors (-Werror)"),
        "{text}"
    );
    let (ok, _) = build_warnings_fixture("patterns.hs", &["-w", "-Werror"]);
    assert!(ok, "-Werror with every warning off still builds");
}

/// `--error-format=json` prints each diagnostic as one JSON object per line,
/// with its code, severity and located spans; the flag works after a
/// subcommand (#146).
#[test]
fn test_json_diagnostics() {
    let path = bhc_e2e_tests::fixtures_dir()
        .join("rejected")
        .join("semigroup_and_ambiguous.hs");
    let output = std::process::Command::new("cargo")
        .env("CARGO_BUILD_WARNINGS", "allow")
        .args([
            "run",
            "--quiet",
            "-p",
            "bhc",
            "--",
            "check",
            "--error-format=json",
        ])
        .arg(&path)
        .output()
        .expect("failed to run the compiler");
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    let diagnostics: Vec<serde_json::Value> = stderr
        .lines()
        .filter(|line| line.starts_with('{'))
        .map(|line| serde_json::from_str(line).expect("each line is JSON"))
        .collect();
    assert_eq!(diagnostics.len(), 4, "{stderr}");
    let semigroup = diagnostics
        .iter()
        .find(|d| d["message"] == "No instance for `Semigroup Bool`")
        .expect("the Semigroup Bool error");
    assert_eq!(semigroup["code"], "E0040");
    assert_eq!(semigroup["severity"], "error");
    assert_eq!(semigroup["spans"][0]["line_start"], 6);
    assert!(
        !stderr.contains("-->"),
        "no rendered text in JSON mode:\n{stderr}"
    );
}

/// A module's `OPTIONS_GHC` warning flags apply after the command line's,
/// and its `-Werror` fails the build on GHC's warnings (#146).
#[test]
fn test_options_ghc_warning_flags() {
    let (ok, text) = build_warnings_fixture("pragma_flags.hs", &["-w"]);
    assert!(ok, "{text}");
    assert!(
        text.contains("W0002") && text.contains("`pair :: a -> b -> (a, b)`"),
        "{text}"
    );
    assert!(!text.contains("W0040"), "{text}");
    let (ok, text) = build_warnings_fixture("pragma_werror.hs", &[]);
    assert!(
        !ok && text.contains("1 warning treated as an error (-Werror)"),
        "{text}"
    );
}

/// `-Wall` reports unused pattern variables, local bindings and top-level
/// bindings, and nothing that is used, starts with `_`, or is a record
/// field bound by `{..}` (#146).
#[test]
fn test_unused_binding_warnings() {
    let (ok, text) = build_warnings_fixture("unused.hs", &["-Wall"]);
    assert!(ok, "{text}");
    for needle in [
        "warning[W0012]: unused pattern variable `b`",
        "unused.hs:20:11",
        "warning[W0011]: unused local binding `extra`",
        "warning[W0011]: unused local binding `spare`",
        "warning[W0012]: unused pattern variable `v`",
        "warning[W0010]: unused top-level binding `unusedTop`",
    ] {
        assert!(text.contains(needle), "no `{needle}` in:\n{text}");
    }
    let unused = text.matches("]: unused ").count();
    assert_eq!(unused, 5, "exactly the five unused bindings:\n{text}");
    let (ok, text) = build_warnings_fixture("unused.hs", &["-Wall", "-Wno-unused-matches"]);
    assert!(
        ok && !text.contains("W0012") && text.contains("W0011"),
        "{text}"
    );
    let (ok, text) = build_warnings_fixture("unused.hs", &[]);
    assert!(ok && !text.contains("unused"), "off without -Wall:\n{text}");
}

/// `-Wall` reports top-level bindings without signatures, with the type
/// bhc inferred; without it they are not reported.
#[test]
fn test_missing_signatures_warning() {
    let (ok, text) = build_warnings_fixture("signatures.hs", &["-Wall"]);
    assert!(ok, "{text}");
    for needle in [
        "warning[W0002]: top-level binding with no type signature: `pair :: a -> b -> (a, b)`",
        "signatures.hs:5:1",
        "`lookupOr :: a -> b -> Map b a -> a`",
    ] {
        assert!(text.contains(needle), "no `{needle}` in:\n{text}");
    }
    assert!(!text.contains("`main ::"), "main has a signature:\n{text}");
    let (ok, text) = build_warnings_fixture("signatures.hs", &[]);
    assert!(ok && !text.contains("W0002"), "{text}");
}

/// Every rejected program's errors name a file, line and column, and no
/// internal `Debug` form of a span, type or type variable reaches the user
/// (#146).
#[test]
fn test_rejected_messages_are_readable() {
    let dir = bhc_e2e_tests::fixtures_dir().join("rejected");
    let mut checked = 0;
    for entry in std::fs::read_dir(&dir).expect("rejected fixtures") {
        let path = entry.expect("fixture").path();
        if path.extension().and_then(|e| e.to_str()) != Some("hs") {
            continue;
        }
        let output = std::process::Command::new("cargo")
            .env("CARGO_BUILD_WARNINGS", "allow")
            .args(["run", "--quiet", "-p", "bhc", "--", "check"])
            .arg(&path)
            .output()
            .expect("failed to run the compiler");
        let text = format!(
            "{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        for internal in ["FullSpan", "BytePos", "TyCon {", "Symbol(", "t10737"] {
            assert!(
                !text.contains(internal),
                "{} printed `{internal}`:\n{text}",
                path.display()
            );
        }
        checked += 1;
    }
    assert!(checked > 10, "only {checked} rejected fixtures found");
    expect_rejected(
        "semigroup_and_ambiguous.hs",
        "semigroup_and_ambiguous.hs:11:20",
    );
}

/// Programs under `fixtures/accepted/` type-check: guards against a class
/// check rejecting correct code.
#[test]
fn test_accepted_programs_check() {
    let dir = bhc_e2e_tests::fixtures_dir().join("accepted");
    for entry in std::fs::read_dir(&dir).expect("accepted fixtures") {
        let path = entry.expect("fixture").path();
        let output = std::process::Command::new("cargo")
            .env("CARGO_BUILD_WARNINGS", "allow")
            .args(["run", "--quiet", "-p", "bhc", "--", "check"])
            .arg(&path)
            .output()
            .expect("failed to run the compiler");
        assert!(
            output.status.success(),
            "{} was rejected:\n{}",
            path.display(),
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

#[test]
fn test_rejected_class_op_in_signature() {
    expect_rejected(
        "class_op_in_signature.hs",
        "error[E0040]: No instance for `Fractional Int`",
    );
}

/// `bhc explain` prints a code's explanation, lists the codes without one,
/// and fails for an unknown code (#146).
#[test]
fn test_explain_error_codes() {
    let explain = |args: &[&str]| {
        std::process::Command::new("cargo")
            .env("CARGO_BUILD_WARNINGS", "allow")
            .args(["run", "--quiet", "-p", "bhc", "--", "explain"])
            .args(args)
            .output()
            .expect("failed to run the compiler")
    };
    let one = explain(&["E0040"]);
    let text = String::from_utf8_lossy(&one.stdout);
    assert!(one.status.success() && text.contains("# E0040 - No instance for a class"));
    let all = explain(&[]);
    let text = String::from_utf8_lossy(&all.stdout);
    assert!(all.status.success() && text.contains("E0010  Definition less polymorphic"));
    assert!(!explain(&["E9999"]).status.success());
}

#[test]
fn test_rejected_semigroup_and_ambiguous() {
    let file = "semigroup_and_ambiguous.hs";
    expect_rejected(file, "No instance for `Semigroup Bool`");
    expect_rejected(file, "No instance for `Semigroup Int`");
    expect_rejected(file, "No instance for `Monoid Char`");
    expect_rejected(file, "No instance for `Num (t a)` in `container`");
}

#[test]
fn test_rejected_standard_class_operations() {
    let file = "standard_class_operations.hs";
    expect_rejected(file, "No instance for `Enum [Char]`");
    expect_rejected(file, "No instance for `Integral Char`");
    expect_rejected(file, "No instance for `Fractional Int`");
    expect_rejected(file, "No instance for `Integral Double`");
    expect_rejected(file, "No instance for `RealFrac Int`");
    expect_rejected(file, "No instance for `RealFloat Integer`");
}

/// The arrow notation bhc does not translate is refused rather than
/// mistranslated.
#[test]
fn test_rejected_arrow_notation() {
    expect_rejected(
        "arrow_command_application.hs",
        "expected an arrow command that bhc supports",
    );
}

// =============================================================================
// Tier 1: Simple Tests
// =============================================================================

#[test]
fn test_tier1_hello_native() {
    run_native_test("tier1_simple/hello", Profile::Default);
}

#[test]
fn test_tier1_arithmetic_native() {
    run_native_test("tier1_simple/arithmetic", Profile::Default);
}

#[test]
fn test_tier1_let_binding_native() {
    run_native_test("tier1_simple/let_binding", Profile::Default);
}

#[test]
fn test_tier1_list_range_native() {
    run_native_test("tier1_simple/list_range", Profile::Default);
}

#[test]
fn test_tier1_simplifier_basic_native() {
    run_native_test("tier1_simple/simplifier_basic", Profile::Default);
}

// =============================================================================
// Tier 2: Function Tests
// =============================================================================

#[test]
fn test_tier2_fibonacci_native() {
    run_native_test("tier2_functions/fibonacci", Profile::Default);
}

// `print` of compound values — lists, Maybe, Either, tuples, and lists of
// those — routes through the typed `show` machinery so elements/fields render
// recursively instead of printing raw pointers.
#[test]
fn test_tier2_show_recursive_native() {
    run_native_test("tier2_functions/show_recursive", Profile::Default);
}

// `print` of a user-defined ADT value (with derived Show) dispatches to its
// derived show function instead of printing the value's pointer.
#[test]
fn test_tier3_print_adt_native() {
    run_native_test("tier3_io/print_adt", Profile::Default);
}

// `show` of a user ADT *inside* a compound (list/Maybe/Either/tuple) recurses
// into the element via its derived Show (descriptor tag 14), with precedence.
#[test]
fn test_tier3_show_adt_nested_native() {
    run_native_test("tier3_io/show_adt_nested", Profile::Default);
}

// `print` of a String shows it quoted and escaped (unlike putStr/putStrLn).
#[test]
fn test_tier3_print_string_native() {
    run_native_test("tier3_io/print_string", Profile::Default);
}

// Double arithmetic through user functions (boxed Double args must be unboxed
// to f64, not int-added on their raw bits) and whole-number formatting (`6.0`).
#[test]
fn test_tier2_floats_native() {
    run_native_test("tier2_functions/floats", Profile::Default);
}

// Floating-point math builtins: sqrt and the truncate/floor/ceiling/round
// family, plus polymorphic abs/negate on Double. Exercises the math RTS
// declarations, f64 literal/coercion handling, and 6-decimal Double rendering.
// Laziness: an argument or constructor field the program never uses must not
// be evaluated. `expected.txt` for all four was generated by GHC, not written
// by hand — the point of the family is that Haskell decides, not BHC.
#[test]
fn test_tier2_lazy_unused_arg_native() {
    run_native_test("tier2_functions/lazy_unused_arg", Profile::Default);
}

#[test]
fn test_tier2_lazy_con_field_native() {
    run_native_test("tier2_functions/lazy_con_field", Profile::Default);
}

#[test]
fn test_tier2_lazy_const_native() {
    run_native_test("tier2_functions/lazy_const", Profile::Default);
}

#[test]
fn test_tier2_lazy_infinite_native() {
    run_native_test("tier2_functions/lazy_infinite", Profile::Default);
}

// Corecursive producers (`n : go (n + 1)`) and lazy iterate/repeat/cycle (#28).
#[test]
fn test_tier2_corecursive_lists_native() {
    run_native_test("tier2_functions/corecursive_lists", Profile::Default);
}

// List transformers over infinite lists resume lazily (#54).
#[test]
fn test_tier2_lazy_list_transformers_native() {
    run_native_test("tier2_functions/lazy_list_transformers", Profile::Default);
}

// A function with a lazy parameter that is ALSO used as a first-class value.
// Both sides of a call must agree that a parameter is a thunk, and an indirect
// call cannot agree — so escape analysis has to exclude this function and keep
// it eager. If that ever breaks, the indirect call passes a value where the
// callee forces a thunk, which corrupts silently rather than failing loudly.
#[test]
fn test_tier2_lazy_escaping_fn_native() {
    run_native_test("tier2_functions/lazy_escaping_fn", Profile::Default);
}

#[test]
fn test_tier2_float_math_native() {
    run_native_test("tier2_functions/float_math", Profile::Default);
}

// fromIntegral :: Int -> Double in Double contexts (sqrt, mixed arithmetic):
// the integer is converted with sitofp rather than reinterpreting its bits.
#[test]
fn test_tier2_from_integral_native() {
    run_native_test("tier2_functions/from_integral", Profile::Default);
}

// List prelude including all/any with a user-defined predicate whose Bool
// result is a tagged-int-as-pointer (must not be dereferenced as a heap ADT).
#[test]
fn test_tier2_list_prelude_native() {
    run_native_test("tier2_functions/list_prelude", Profile::Default);
}

#[test]
fn test_tier2_factorial_native() {
    run_native_test("tier2_functions/factorial", Profile::Default);
}

#[test]
fn test_tier2_guards_native() {
    run_native_test("tier2_functions/guards", Profile::Default);
}

#[test]
fn test_tier2_pattern_match_native() {
    run_native_test("tier2_functions/pattern_match", Profile::Default);
}

#[test]
fn test_tier2_where_bindings_native() {
    run_native_test("tier2_functions/where_bindings", Profile::Default);
}

#[test]
fn test_tier2_rational_native() {
    run_native_test("tier2_functions/rational", Profile::Default);
}

#[test]
fn test_tier2_mutual_recursion_native() {
    run_native_test("tier2_functions/mutual_recursion", Profile::Default);
}

#[test]
fn test_tier2_lambda_native() {
    run_native_test("tier2_functions/lambda", Profile::Default);
}

#[test]
fn test_tier2_case_expr_native() {
    run_native_test("tier2_functions/case_expr", Profile::Default);
}

#[test]
fn test_tier2_custom_adt_native() {
    run_native_test("tier2_functions/custom_adt", Profile::Default);
}

#[test]
fn test_tier2_higher_order_native() {
    run_native_test("tier2_functions/higher_order", Profile::Default);
}

#[test]
fn test_tier2_user_monad_native() {
    run_native_test("tier2_functions/user_monad", Profile::Default);
}

#[test]
fn test_tier2_numeric_literals_native() {
    run_native_test("tier2_functions/numeric_literals", Profile::Default);
}

// =============================================================================
// Tier 2: Multi-Module Tests
// =============================================================================

#[test]
fn test_tier2_imported_show_instance_native() {
    run_native_test("tier2_functions/imported_show_instance", Profile::Default);
}

#[test]
fn test_tier2_multimodule_basic_native() {
    run_native_test("tier2_functions/multimodule_basic", Profile::Default);
}

/// Class-polymorphic functions imported from another module, used at
/// Integer and Double (#57).
#[test]
fn test_tier2_multimodule_numeric_poly() {
    run_native_test("tier2_functions/multimodule_numeric_poly", Profile::Default);
}

/// `StateT` over a GND newtype monad imported from another module.
#[test]
fn test_tier2_multimodule_newtype_monad_native() {
    run_native_test(
        "tier2_functions/multimodule_newtype_monad",
        Profile::Default,
    );
}

#[test]
fn test_tier2_multimodule_text_field_native() {
    run_native_test("tier2_functions/multimodule_text_field", Profile::Default);
}

#[test]
fn test_tier2_multimodule_chain_native() {
    run_native_test("tier2_functions/multimodule_chain", Profile::Default);
}

#[test]
fn test_tier2_multimodule_name_collision_native() {
    run_native_test(
        "tier2_functions/multimodule_name_collision",
        Profile::Default,
    );
}

// =============================================================================
// Tier 3: IO Tests
// =============================================================================

#[test]
fn test_tier3_print_sequence_native() {
    run_native_test("tier3_io/print_sequence", Profile::Default);
}

#[test]
fn test_tier3_file_stats_native() {
    run_native_test("tier3_io/file_stats", Profile::Default);
}

#[test]
fn test_tier3_file_reverse_native() {
    run_native_test("tier3_io/file_reverse", Profile::Default);
}

#[test]
fn test_tier3_bracket_io_native() {
    run_native_test("tier3_io/bracket_io", Profile::Default);
}

#[test]
fn test_tier3_catch_file_error_native() {
    run_native_test("tier3_io/catch_file_error", Profile::Default);
}

#[test]
fn test_tier3_exception_test_native() {
    run_native_test("tier3_io/exception_test", Profile::Default);
}

#[test]
fn test_tier3_exception_hierarchy_native() {
    run_native_test("tier3_io/exception_hierarchy", Profile::Default);
}

#[test]
fn test_tier3_handle_io_native() {
    run_native_test("tier3_io/handle_io", Profile::Default);
}

#[test]
fn test_tier3_system_ops_native() {
    run_native_test("tier3_io/system_ops", Profile::Default);
}

#[test]
fn test_tier3_milestone_b_wordcount_native() {
    run_native_test("tier3_io/milestone_b_wordcount", Profile::Default);
}

#[test]
fn test_tier3_milestone_b_transform_native() {
    run_native_test("tier3_io/milestone_b_transform", Profile::Default);
}

#[test]
fn test_tier3_milestone_c_markdown_native() {
    run_native_test("tier3_io/milestone_c_markdown", Profile::Default);
}

#[test]
fn test_tier3_reader_t_native() {
    run_native_test("tier3_io/reader_t", Profile::Default);
}

#[test]
fn test_tier3_state_t_native() {
    run_native_test("tier3_io/state_t", Profile::Default);
}

#[test]
fn test_tier3_reader_alias_native() {
    run_native_test("tier3_io/reader_alias", Profile::Default);
}

#[test]
fn test_tier3_state_alias_native() {
    run_native_test("tier3_io/state_alias", Profile::Default);
}

#[test]
fn test_tier3_writer_alias_native() {
    run_native_test("tier3_io/writer_alias", Profile::Default);
}

#[test]
fn test_tier3_list_semigroup_native() {
    run_native_test("tier3_io/list_semigroup", Profile::Default);
}

#[test]
fn test_tier3_show_bound_adt_native() {
    run_native_test("tier3_io/show_bound_adt", Profile::Default);
}

#[test]
fn test_tier3_io_builtin_as_value_native() {
    run_native_test("tier3_io/io_builtin_as_value", Profile::Default);
}

#[test]
fn test_tier3_builtin_point_free_native() {
    run_native_test("tier3_io/builtin_point_free", Profile::Default);
}

#[test]
fn test_tier3_constrained_value_superclass_native() {
    run_native_test("tier3_io/constrained_value_superclass", Profile::Default);
}

#[test]
fn test_tier3_pattern_synonym_view_native() {
    run_native_test("tier3_io/pattern_synonym_view", Profile::Default);
}

#[test]
fn test_tier3_guard_falls_through_native() {
    run_native_test("tier3_io/guard_falls_through", Profile::Default);
}

#[test]
fn test_tier3_overapplied_partial_native() {
    run_native_test("tier3_io/overapplied_partial", Profile::Default);
}

#[test]
fn test_tier3_foldable_to_list_native() {
    run_native_test("tier3_io/foldable_to_list", Profile::Default);
}

#[test]
fn test_tier3_value_monad_do_native() {
    run_native_test("tier3_io/value_monad_do", Profile::Default);
}

#[test]
fn test_tier3_sort_by_comparator_native() {
    run_native_test("tier3_io/sort_by_comparator", Profile::Default);
}

#[test]
fn test_tier3_record_update_default_native() {
    run_native_test("tier3_io/record_update_default", Profile::Default);
}

#[test]
fn test_tier3_show_text_native() {
    run_native_test("tier3_io/show_text", Profile::Default);
}

#[test]
fn test_tier3_map_text_keys_native() {
    run_native_test("tier3_io/map_text_keys", Profile::Default);
}

#[test]
fn test_tier3_string_equality_native() {
    run_native_test("tier3_io/string_equality", Profile::Default);
}

#[test]
fn test_tier3_text_equality_native() {
    run_native_test("tier3_io/text_equality", Profile::Default);
}

#[test]
fn test_tier3_string_literal_case_native() {
    run_native_test("tier3_io/string_literal_case", Profile::Default);
}

#[test]
fn test_tier3_enum_compare_vars_native() {
    run_native_test("tier3_io/enum_compare_vars", Profile::Default);
}

#[test]
fn test_tier3_system_env_io_native() {
    run_native_test("tier3_io/system_env_io", Profile::Default);
}

/// Library transformers only (spec/BHC-BRIEF-0005): the builtin eager-mode
/// `StateT` loses the error value in the handler, a separate known gap.
#[test]
fn test_tier3_monad_error_statet_newtype_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/monad_error_statet_newtype", Profile::Default);
}

#[test]
fn test_tier3_lambda_pattern_fold_native() {
    run_native_test("tier3_io/lambda_pattern_fold", Profile::Default);
}

#[test]
fn test_tier3_fmap_default_native() {
    run_native_test("tier3_io/fmap_default", Profile::Default);
}

#[test]
fn test_tier3_text_concat_map_native() {
    run_native_test("tier3_io/text_concat_map", Profile::Default);
}

/// Library transformers only (closure IO model): eager mode's builtin
/// `fmap` cannot see the container inside a generic instance.
#[test]
fn test_tier3_traversable_instance_fmap_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/traversable_instance_fmap", Profile::Default);
}

#[test]
fn test_tier3_multiparam_default_identity_native() {
    run_native_test("tier3_io/multiparam_default_identity", Profile::Default);
}

#[test]
fn test_tier3_tuple_equality_native() {
    run_native_test("tier3_io/tuple_equality", Profile::Default);
}

#[test]
fn test_tier3_integer_conversions_native() {
    run_native_test("tier3_io/integer_conversions", Profile::Default);
}

/// Closure IO model only: eager mode erases the element type `(\\)` and the
/// list comparison need.
#[test]
fn test_tier3_list_difference_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/list_difference", Profile::Default);
}

/// Closure IO model only: eager mode does not resolve a dictionary whose
/// class argument is fixed only by a functional dependency.
#[test]
fn test_tier3_constrained_fn_composed_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/constrained_fn_composed", Profile::Default);
}

/// Closure IO model only (library transformers): eager mode's hard-coded
/// State cannot dispatch a method of a class generic in the state.
#[test]
fn test_tier3_monadstate_generic_state_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/monadstate_generic_state", Profile::Default);
}

/// Closure IO model only: eager mode erases the element types the
/// comparison needs.
#[test]
fn test_tier3_list_eq_by_contents_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/list_eq_by_contents", Profile::Default);
}

#[test]
fn test_tier3_case_qualified_scrutinee_native() {
    run_native_test("tier3_io/case_qualified_scrutinee", Profile::Default);
}

#[test]
fn test_tier3_nub_ord_reads_native() {
    run_native_test("tier3_io/nub_ord_reads", Profile::Default);
}

#[test]
fn test_tier3_local_multiclause_param_native() {
    run_native_test("tier3_io/local_multiclause_param", Profile::Default);
}

#[test]
fn test_tier3_text_prefix_ops_native() {
    run_native_test("tier3_io/text_prefix_ops", Profile::Default);
}

#[test]
fn test_tier3_text_group_by_native() {
    run_native_test("tier3_io/text_group_by", Profile::Default);
}

#[test]
fn test_tier3_text_literal_nested_pattern_native() {
    run_native_test("tier3_io/text_literal_nested_pattern", Profile::Default);
}

#[test]
fn test_tier3_recursive_parser_knot_native() {
    run_native_test("tier3_io/recursive_parser_knot", Profile::Default);
}

#[test]
fn test_tier3_local_named_like_method_native() {
    run_native_test("tier3_io/local_named_like_method", Profile::Default);
}

#[test]
fn test_tier3_digit_hex_native() {
    run_native_test("tier3_io/digit_hex", Profile::Default);
}

#[test]
fn test_tier3_bare_sequence_value_native() {
    run_native_test("tier3_io/bare_sequence_value", Profile::Default);
}

#[test]
fn test_tier3_monadplus_poly_builtin_native() {
    run_native_test("tier3_io/monadplus_poly_builtin", Profile::Default);
}

#[test]
fn test_tier3_monad_witness_builtin_native() {
    run_native_test("tier3_io/monad_witness_builtin", Profile::Default);
}

#[test]
fn test_tier3_elem_structural_native() {
    run_native_test("tier3_io/elem_structural", Profile::Default);
}

#[test]
fn test_tier3_monadfail_user_instance_native() {
    run_native_test("tier3_io/monadfail_user_instance", Profile::Default);
}

#[test]
fn test_tier3_lookup_structural_native() {
    run_native_test("tier3_io/lookup_structural", Profile::Default);
}

#[test]
fn test_tier3_instance_passes_own_dict_native() {
    run_native_test("tier3_io/instance_passes_own_dict", Profile::Default);
}

#[test]
fn test_tier3_guard_fallthrough_clauses_native() {
    run_native_test("tier3_io/guard_fallthrough_clauses", Profile::Default);
}

#[test]
fn test_tier3_text_literal_local_clauses_native() {
    run_native_test("tier3_io/text_literal_local_clauses", Profile::Default);
}

#[test]
fn test_tier3_pure_value_builtin_native() {
    run_native_test("tier3_io/pure_value_builtin", Profile::Default);
}

#[test]
fn test_tier3_map_char_key_local_native() {
    run_native_test("tier3_io/map_char_key_local", Profile::Default);
}

#[test]
fn test_tier3_set_enum_keys_native() {
    run_native_test("tier3_io/set_enum_keys", Profile::Default);
}

#[test]
fn test_tier3_view_pattern_fallthrough_native() {
    run_native_test("tier3_io/view_pattern_fallthrough", Profile::Default);
}

#[test]
fn test_tier3_as_pattern_order_native() {
    run_native_test("tier3_io/as_pattern_order", Profile::Default);
}

#[test]
fn test_tier3_eq_parametric_field_native() {
    run_native_test("tier3_io/eq_parametric_field", Profile::Default);
}

#[test]
fn test_tier3_multiparam_dict_inner_monad_native() {
    run_native_test("tier3_io/multiparam_dict_inner_monad", Profile::Default);
}

#[test]
fn test_tier3_instance_context_hop_native() {
    run_native_test("tier3_io/instance_context_hop", Profile::Default);
}

/// Closure IO model only: eager mode cannot yet run a user-defined state
/// transformer over a polymorphic inner monad at all.
#[test]
fn test_tier3_fundep_reader_list_env_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/fundep_reader_list_env", Profile::Default);
}

/// Closure IO model only: eager mode cannot yet run a user-defined state
/// transformer over a polymorphic inner monad at all.
#[test]
fn test_tier3_instance_context_bind_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/instance_context_bind", Profile::Default);
}

/// Closure IO model only: eager mode still generalizes local functions over
/// value-class variables.
#[test]
fn test_tier3_local_value_class_mono_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/local_value_class_mono", Profile::Default);
}

#[test]
fn test_tier3_foreign_import_io_native() {
    run_native_test("tier3_io/foreign_import_io", Profile::Default);
}

/// Closure IO model only: eager mode erases the types of pattern binders and
/// operators, so an Integer pattern field cannot be told from an Int.
#[test]
fn test_tier3_numeric_typing_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/numeric_typing", Profile::Default);
}

#[test]
fn test_tier3_monadplus_builtin_native() {
    run_native_test("tier3_io/monadplus_builtin", Profile::Default);
}

#[test]
fn test_tier3_handle_setters_native() {
    run_native_test("tier3_io/handle_setters", Profile::Default);
}

#[test]
fn test_tier3_ordering_eq_native() {
    run_native_test("tier3_io/ordering_eq", Profile::Default);
}

#[test]
fn test_tier3_bool_immediate_native() {
    run_native_test("tier3_io/bool_immediate", Profile::Default);
}

#[test]
fn test_tier3_bool_not_native() {
    run_native_test("tier3_io/bool_not", Profile::Default);
}

#[test]
fn test_tier3_applicative_seq_transformer_native() {
    run_native_test("tier3_io/applicative_seq_transformer", Profile::Default);
}

#[test]
fn test_tier3_applicative_seq_native() {
    run_native_test("tier3_io/applicative_seq", Profile::Default);
}

#[test]
fn test_tier3_show_bound_list_native() {
    run_native_test("tier3_io/show_bound_list", Profile::Default);
}

#[test]
fn test_tier3_list_monoid_native() {
    run_native_test("tier3_io/list_monoid", Profile::Default);
}

#[test]
fn test_tier3_concat_string_show_native() {
    run_native_test("tier3_io/concat_string_show", Profile::Default);
}

#[test]
fn test_tier3_monad_synonym_native() {
    run_native_test("tier3_io/monad_synonym", Profile::Default);
}

#[test]
fn test_tier3_state_t_string_native() {
    run_native_test("tier3_io/state_t_string", Profile::Default);
}

#[test]
fn test_tier3_state_t_case_native() {
    run_native_test("tier3_io/state_t_case", Profile::Default);
}

#[test]
#[ignore = "compiled binary waits on stdin at 0% CPU and never reads it — \
            pre-existing hang, reproduces at least back to 767df7b; fails \
            every CI leg (and once ate a 6h runner). Un-ignore when the \
            stdin-read path is fixed."]
fn test_tier3_milestone_d_csv_parser_native() {
    run_native_test("tier3_io/milestone_d_csv_parser", Profile::Default);
}

#[test]
fn test_tier3_milestone_e_json_native() {
    run_native_test("tier3_io/milestone_e_json", Profile::Default);
}

#[test]
fn test_tier3_text_basic_native() {
    run_native_test("tier3_io/text_basic", Profile::Default);
}

#[test]
fn test_tier3_bytestring_basic_native() {
    run_native_test("tier3_io/bytestring_basic", Profile::Default);
}

#[test]
fn test_tier3_text_encoding_native() {
    run_native_test("tier3_io/text_encoding", Profile::Default);
}

#[test]
fn test_tier3_except_t_native() {
    run_native_test("tier3_io/except_t", Profile::Default);
}

#[test]
fn test_tier3_writer_t_native() {
    run_native_test("tier3_io/writer_t", Profile::Default);
}

#[test]
fn test_tier3_monad_error_native() {
    run_native_test("tier3_io/monad_error", Profile::Default);
}

// Cross-transformer tests using MTL typeclasses (MonadReader, MonadState)
// NOTE: StateT-over-ReaderT is now supported. ReaderT-over-StateT requires additional work.
#[test]
fn test_tier3_cross_state_reader_native() {
    run_native_test("tier3_io/cross_state_reader", Profile::Default);
}

#[test]
fn test_tier3_cross_reader_state_native() {
    run_native_test("tier3_io/cross_reader_state", Profile::Default);
}

#[test]
fn test_tier3_cross_except_state_native() {
    run_native_test("tier3_io/cross_except_state", Profile::Default);
}

#[test]
fn test_tier3_cross_except_reader_native() {
    run_native_test("tier3_io/cross_except_reader", Profile::Default);
}

#[test]
fn test_tier3_cross_writer_state_native() {
    run_native_test("tier3_io/cross_writer_state", Profile::Default);
}

#[test]
fn test_tier3_cross_writer_reader_native() {
    run_native_test("tier3_io/cross_writer_reader", Profile::Default);
}

// Package import test - demonstrates importing from external package directories
#[test]
fn test_tier3_package_import_native() {
    run_native_test("tier3_io/package_import", Profile::Default);
}

// Data.Char predicates - isAlpha, isDigit, isSpace, toUpper, toLower, etc.
#[test]
fn test_tier3_char_predicates_native() {
    run_native_test("tier3_io/char_predicates", Profile::Default);
}

// Comparing values of a newtype that derives Eq and Ord
#[test]
fn test_tier3_newtype_derived_ord_native() {
    run_native_test("tier3_io/newtype_derived_ord", Profile::Default);
}

// mask's rank-2 restore, and showFFloat at a RealFloat type variable
#[test]
fn test_tier3_mask_restore_polymorphic_native() {
    run_native_test("tier3_io/mask_restore_polymorphic", Profile::Default);
}

// Higher-kinded declarations the kind checker accepts
#[test]
fn test_tier3_higher_kinds_native() {
    run_native_test("tier3_io/higher_kinds", Profile::Default);
}

// Enum and Bounded at Bool, Ordering, (), Char and Integer, and defaulted
// fractional values inside tuples, lists and Maybe
#[test]
fn test_tier3_standard_enum_numeric_native() {
    run_native_test("tier3_io/standard_enum_numeric", Profile::Default);
}

// sqrt, exp and the other Floating functions at Float
#[test]
fn test_tier3_floating_at_float_native() {
    run_native_test("tier3_io/floating_at_float", Profile::Default);
}

// atan2 by GHC's definition, at signed zeros and infinities
#[test]
fn test_tier3_atan2_ghc_native() {
    run_native_test("tier3_io/atan2_ghc", Profile::Default);
}

// Data.Functor.Identity's Show, Read, Foldable, numeric and other instances
#[test]
fn test_tier3_identity_instances_native() {
    run_native_test("tier3_io/identity_instances", Profile::Default);
}

// succ and pred at Double and Float, also through an Enum constraint
#[test]
fn test_tier3_succ_pred_fractional_native() {
    run_native_test("tier3_io/succ_pred_fractional", Profile::Default);
}

// Hand-written Show, Eq and Ord instances for a type with parameters
#[test]
fn test_tier3_instance_parameterized_type_native() {
    run_native_test("tier3_io/instance_parameterized_type", Profile::Default);
}

// Type-specialized show functions - showInt, showBool, showChar
#[test]
fn test_tier3_show_types_native() {
    run_native_test("tier3_io/show_types", Profile::Default);
}

#[test]
fn test_tier2_unsigned_numeric_generalization_native() {
    run_native_test(
        "tier2_functions/unsigned_numeric_generalization",
        Profile::Default,
    );
}

#[test]
fn test_tier2_nested_numeric_polymorphism_native() {
    run_native_test(
        "tier2_functions/nested_numeric_polymorphism",
        Profile::Default,
    );
}

#[test]
fn test_tier2_multi_var_numeric_native() {
    run_native_test("tier2_functions/multi_var_numeric", Profile::Default);
}

#[test]
fn test_tier2_user_integral_instance_native() {
    run_native_test("tier2_functions/user_integral_instance", Profile::Default);
}

/// `Fractional` dictionaries (spec/BHC-BRIEF-0011). Closure IO model only: the
/// eager model passes no numeric dictionaries.
#[test]
fn test_tier2_fractional_dictionaries_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier2_functions/fractional_dictionaries", Profile::Default);
}

/// `Real` and `Integral` dictionaries (spec/BHC-BRIEF-0011). Closure IO model only: the
/// eager model passes no numeric dictionaries.
#[test]
fn test_tier2_integral_dictionaries_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier2_functions/integral_dictionaries", Profile::Default);
}

#[test]
fn test_tier2_quantified_constraints_view_lambdas_native() {
    run_native_test(
        "tier2_functions/quantified_constraints_view_lambdas",
        Profile::Default,
    );
}

#[test]
fn test_tier2_polymorphic_power_native() {
    run_native_test("tier2_functions/polymorphic_power", Profile::Default);
}

/// Closure IO model only: Data.Fixed is bundled Haskell source.
#[test]
fn test_tier3_numeric_read_show_extras_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/numeric_read_show_extras", Profile::Default);
}

#[test]
fn test_tier3_monad_fail_generic_native() {
    run_native_test("tier3_io/monad_fail_generic", Profile::Default);
}

/// Closure IO model only: ReadP and ReadPrec are bundled Haskell source.
#[test]
fn test_tier3_readp_readprec_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/readp_readprec", Profile::Default);
}

#[test]
fn test_tier3_lazy_bytestring_internal_native() {
    run_native_test("tier3_io/lazy_bytestring_internal", Profile::Default);
}

/// Closure IO model only: GHC.Generics is bundled Haskell.
#[test]
fn test_tier2_generic_default_imported_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier2_functions/generic_default_imported", Profile::Default);
}

/// Closure IO model only: Show dictionaries are closure-model.
#[test]
fn test_tier2_show_dict_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier2_functions/show_dict", Profile::Default);
}

/// Closure IO model only: Eq and Ord dictionaries are closure-model.
#[test]
fn test_tier2_eq_ord_dict_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier2_functions/eq_ord_dict", Profile::Default);
}

/// Numeric specialization at Double/Float/Integer and enumerations.
#[test]
fn test_tier2_numeric_class_tyvars_native() {
    run_native_test("tier2_functions/numeric_class_tyvars", Profile::Default);
}

/// Derived Eq/Ord/Enum/Bounded of an imported type.
#[test]
fn test_tier2_imported_derived_eq_native() {
    run_native_test("tier2_functions/imported_derived_eq", Profile::Default);
}

/// A falling-through guard using its clause's where bindings.
#[test]
fn test_tier2_where_guard_fallthrough_native() {
    run_native_test("tier2_functions/where_guard_fallthrough", Profile::Default);
}

/// Two context dictionaries of one class told apart by annotations.
#[test]
fn test_tier2_two_context_dicts_native() {
    run_native_test("tier2_functions/two_context_dicts", Profile::Default);
}

/// Strict ByteString hGet/hGetContents and binary-mode file opening.
#[test]
fn test_tier3_bytestring_hget_native() {
    run_native_test("tier3_io/bytestring_hget", Profile::Default);
}

/// Closure IO model only: Default signatures at instances that define the method (GHC.Generics is bundled).
#[test]
fn test_tier3_default_sig_instances_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/default_sig_instances", Profile::Default);
}

/// Closure IO model only: Type.Reflection, GHC.Fingerprint, RuntimeRep (bundled modules).
#[test]
fn test_tier3_type_reflection_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/type_reflection", Profile::Default);
}

/// Closure IO model only: GHC's state-token primops (GHC.PrimState), the
/// IO/ST constructors, byte and boxed arrays, ForeignPtr, IsList.
#[test]
fn test_tier3_ghc_primops_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/ghc_primops", Profile::Default);
}

/// Closure IO model only: Integer/Natural/Text representation views,
/// data-family instance constructors, Set.foldl', StableName, isIEEE.
#[test]
fn test_tier3_bignum_text_views_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/bignum_text_views", Profile::Default);
}

/// Closure IO model only: Word#/Int# primops, bytestring's BS view, a
/// newtype instance.
#[test]
fn test_tier3_word_primops_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/word_primops", Profile::Default);
}

/// Closure IO model only: GHC.Foreign over the UTF-8/UTF-16 codecs, a
/// record pattern synonym, type application order, Data.Type.Coercion.
#[test]
fn test_tier3_text_codecs_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/text_codecs", Profile::Default);
}

/// Closure IO model only: ShortByteString through GHC's `SBS` constructor,
/// its full API, Eq/Show/Monoid, `assert`, Foreign.Marshal.Array.
#[test]
fn test_tier3_short_bytestring_view_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/short_bytestring_view", Profile::Default);
}

/// Closure IO model only: the ReadPrec stack, Read dictionaries at type
/// variables, showList as a ShowS, coerce and the comparison primops.
#[test]
fn test_tier3_read_prec_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/read_prec", Profile::Default);
}

/// Closure IO model only: liftM3.., Data.Void and other bundled base functions.
#[test]
fn test_tier3_base_gaps_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/base_gaps", Profile::Default);
}

/// Closure IO model only: Alternative in instance contexts is closure-model.
#[test]
fn test_tier3_alternative_dict_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/alternative_dict", Profile::Default);
}

/// Closure IO model only: Data.Functor.Classes is bundled Haskell.
#[test]
fn test_tier3_data_functor_classes_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/data_functor_classes", Profile::Default);
}

/// Closure IO model only: Alt and Arg come from the bundled modules.
#[test]
fn test_tier3_monoid_alt_arg_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/monoid_alt_arg", Profile::Default);
}

/// Closure IO model only: Data.Tree is bundled Haskell.
#[test]
fn test_tier3_data_tree_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/data_tree", Profile::Default);
}

/// Closure IO model only: GHC.Generics is bundled Haskell.
#[test]
fn test_tier3_generics_rep_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/generics_rep", Profile::Default);
}

/// Closure IO model only: Foreign.C.Types is bundled Haskell.
#[test]
fn test_tier3_foreign_c_types_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/foreign_c_types", Profile::Default);
}

#[test]
fn test_tier3_eq_ord_local_native() {
    run_native_test("tier3_io/eq_ord_local", Profile::Default);
}

/// Closure IO model only: it uses the bundled Data.Complex and Data.Array.
#[test]
fn test_tier3_eq_ord_targs_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/eq_ord_targs", Profile::Default);
}

#[test]
fn test_tier3_show_instance_local_native() {
    run_native_test("tier3_io/show_instance_local", Profile::Default);
}

/// Closure IO model only: it uses the bundled Data.Complex and Data.Array.
#[test]
fn test_tier3_show_instance_targs_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/show_instance_targs", Profile::Default);
}

#[test]
fn test_tier3_decode_encode_float_native() {
    run_native_test("tier3_io/decode_encode_float", Profile::Default);
}

/// Closure IO model only: Data.Array is bundled Haskell source.
#[test]
fn test_tier3_data_array_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/data_array", Profile::Default);
}

#[test]
fn test_tier3_storable_dictionary_native() {
    run_native_test("tier3_io/storable_dictionary", Profile::Default);
}

#[test]
fn test_tier3_short_bytestring_containers_native() {
    run_native_test("tier3_io/short_bytestring_containers", Profile::Default);
}

#[test]
fn test_tier3_bytestring_internals_native() {
    run_native_test("tier3_io/bytestring_internals", Profile::Default);
}

#[test]
fn test_tier3_foreign_ptr_storable_native() {
    run_native_test("tier3_io/foreign_ptr_storable", Profile::Default);
}

#[test]
fn test_tier3_read_precedence_native() {
    run_native_test("tier3_io/read_precedence", Profile::Default);
}

#[test]
fn test_tier2_data_bits_native() {
    run_native_test("tier2_functions/data_bits", Profile::Default);
}

#[test]
fn test_tier2_base_numeric_extras_native() {
    run_native_test("tier2_functions/base_numeric_extras", Profile::Default);
}

#[test]
fn test_tier3_show_precedence_native() {
    run_native_test("tier3_io/show_precedence", Profile::Default);
}

// Data.Text.IO - native Text file I/O
#[test]
fn test_tier3_text_io_native() {
    run_native_test("tier3_io/text_io", Profile::Default);
}

// Data.Text.Lazy - lazy text operations
#[test]
fn test_tier3_lazy_text_basic_native() {
    run_native_test("tier3_io/lazy_text_basic", Profile::Default);
}

// Data.ByteString.Lazy - lazy bytestring operations
#[test]
fn test_tier3_lazy_bytestring_basic_native() {
    run_native_test("tier3_io/lazy_bytestring_basic", Profile::Default);
}

// Show compound types
#[test]
fn test_tier3_show_string_native() {
    run_native_test("tier3_io/show_string", Profile::Default);
}

#[test]
fn test_tier3_show_list_native() {
    run_native_test("tier3_io/show_list", Profile::Default);
}

#[test]
fn test_tier3_show_maybe_native() {
    run_native_test("tier3_io/show_maybe", Profile::Default);
}

#[test]
fn test_tier3_show_either_native() {
    run_native_test("tier3_io/show_either", Profile::Default);
}

#[test]
fn test_tier3_show_tuple_native() {
    run_native_test("tier3_io/show_tuple", Profile::Default);
}

#[test]
fn test_tier3_show_unit_native() {
    run_native_test("tier3_io/show_unit", Profile::Default);
}

#[test]
fn test_tier3_numeric_ops_native() {
    run_native_test("tier3_io/numeric_ops", Profile::Default);
}

#[test]
fn test_tier3_divmod_native() {
    run_native_test("tier3_io/divmod", Profile::Default);
}

#[test]
fn test_tier3_ioref_basic_native() {
    run_native_test("tier3_io/ioref_basic", Profile::Default);
}

#[test]
fn test_tier3_data_maybe_native() {
    run_native_test("tier3_io/data_maybe", Profile::Default);
}

#[test]
fn test_tier3_data_either_native() {
    run_native_test("tier3_io/data_either", Profile::Default);
}

#[test]
fn test_tier3_guard_basic_native() {
    run_native_test("tier3_io/guard_basic", Profile::Default);
}

#[test]
fn test_tier3_when_unless_native() {
    run_native_test("tier3_io/when_unless", Profile::Default);
}

#[test]
fn test_tier3_mapm_basic_native() {
    run_native_test("tier3_io/mapm_basic", Profile::Default);
}

#[test]
fn test_tier3_any_all_native() {
    run_native_test("tier3_io/any_all", Profile::Default);
}

#[test]
fn test_tier3_scanr_basic_native() {
    run_native_test("tier3_io/scanr_basic", Profile::Default);
}

#[test]
fn test_tier3_unfoldr_basic_native() {
    run_native_test("tier3_io/unfoldr_basic", Profile::Default);
}

#[test]
fn test_tier3_zip3_basic_native() {
    run_native_test("tier3_io/zip3_basic", Profile::Default);
}

#[test]
fn test_tier3_take_iterate_native() {
    run_native_test("tier3_io/take_iterate", Profile::Default);
}

#[test]
fn test_tier3_intersect_basic_native() {
    run_native_test("tier3_io/intersect_basic", Profile::Default);
}

#[test]
fn test_tier3_max_min_and_or_native() {
    run_native_test("tier3_io/max_min_and_or", Profile::Default);
}

#[test]
fn test_tier3_elem_index_prefix_native() {
    run_native_test("tier3_io/elem_index_prefix", Profile::Default);
}

#[test]
fn test_tier3_tails_inits_native() {
    run_native_test("tier3_io/tails_inits", Profile::Default);
}

#[test]
fn test_tier3_ordering_basic_native() {
    run_native_test("tier3_io/ordering_basic", Profile::Default);
}

#[test]
fn test_tier3_monadic_combinators_native() {
    run_native_test("tier3_io/monadic_combinators", Profile::Default);
}

#[test]
fn test_tier3_user_monad_native() {
    run_native_test("tier3_io/user_monad", Profile::Default);
}

#[test]
fn test_tier3_mapm_user_monad_native() {
    run_native_test("tier3_io/mapm_user_monad", Profile::Default);
}

#[test]
fn test_tier3_applicative_via_ap_native() {
    run_native_test("tier3_io/applicative_via_ap", Profile::Default);
}

#[test]
fn test_tier3_char_predicates_ascii_native() {
    run_native_test("tier3_io/char_predicates_ascii", Profile::Default);
}

#[test]
fn test_tier3_zipwithm_basic_native() {
    run_native_test("tier3_io/zipwithm_basic", Profile::Default);
}

// System.FilePath operations
#[test]
fn test_tier3_filepath_basic_native() {
    run_native_test("tier3_io/filepath_basic", Profile::Default);
}

#[test]
fn test_tier3_filepath_split_join_native() {
    run_native_test("tier3_io/filepath_split_join", Profile::Default);
}

#[test]
fn test_tier3_try_io_error_native() {
    run_native_test("tier3_io/try_io_error", Profile::Default);
}

// System.Directory operations
#[test]
fn test_tier3_directory_ops_native() {
    run_native_test("tier3_io/directory_ops", Profile::Default);
}

// Data.Map operations
#[test]
fn test_tier3_map_basic_native() {
    run_native_test("tier3_io/map_basic", Profile::Default);
}

#[test]
fn test_tier3_map_complete_native() {
    run_native_test("tier3_io/map_complete", Profile::Default);
}

// Data.Set operations
#[test]
fn test_tier3_set_basic_native() {
    run_native_test("tier3_io/set_basic", Profile::Default);
}

// Data.IntMap + Data.IntSet operations
#[test]
fn test_tier3_intmap_intset_native() {
    run_native_test("tier3_io/intmap_intset", Profile::Default);
}

#[test]
fn test_tier3_sequence_basic_native() {
    run_native_test("tier3_io/sequence_basic", Profile::Default);
}

#[test]
fn test_tier3_string_read_native() {
    run_native_test("tier3_io/string_read", Profile::Default);
}

// E.30: List operations (splitAt, span, break, takeWhile, dropWhile, unzip)
#[test]
fn test_tier3_list_split_span_native() {
    run_native_test("tier3_io/list_split_span", Profile::Default);
}

#[test]
fn test_tier3_list_takewhile_dropwhile_native() {
    run_native_test("tier3_io/list_takewhile_dropwhile", Profile::Default);
}

#[test]
fn test_tier3_list_unzip_native() {
    run_native_test("tier3_io/list_unzip", Profile::Default);
}

// =============================================================================
// Discovery Tests
// =============================================================================

#[test]
fn test_discover_tier1_fixtures() {
    let fixtures = discover_fixtures("tier1_simple").expect("Failed to discover fixtures");
    assert!(!fixtures.is_empty(), "Should find tier1 fixtures");

    // Verify we found the expected fixtures
    let names: Vec<_> = fixtures.iter().map(|f| f.name.as_str()).collect();
    assert!(names.contains(&"hello"), "Should find hello fixture");
    assert!(
        names.contains(&"arithmetic"),
        "Should find arithmetic fixture"
    );
    assert!(
        names.contains(&"list_range"),
        "Should find list_range fixture"
    );
}

#[test]
fn test_discover_tier2_fixtures() {
    let fixtures = discover_fixtures("tier2_functions").expect("Failed to discover fixtures");
    assert!(!fixtures.is_empty(), "Should find tier2 fixtures");

    let names: Vec<_> = fixtures.iter().map(|f| f.name.as_str()).collect();
    assert!(
        names.contains(&"fibonacci"),
        "Should find fibonacci fixture"
    );
    assert!(names.contains(&"guards"), "Should find guards fixture");
    assert!(
        names.contains(&"pattern_match"),
        "Should find pattern_match fixture"
    );
    assert!(
        names.contains(&"where_bindings"),
        "Should find where_bindings fixture"
    );
    assert!(
        names.contains(&"mutual_recursion"),
        "Should find mutual_recursion fixture"
    );
}

// =============================================================================
// Deriving Tests (E.23)
// =============================================================================

#[test]
fn test_tier3_derive_show() {
    run_native_test("tier3_io/derive_show", Profile::Default);
}

#[test]
fn test_tier3_derive_read() {
    run_native_test("tier3_io/derive_read", Profile::Default);
}

#[test]
fn test_tier3_async_mask() {
    run_native_test("tier3_io/async_mask", Profile::Default);
}

#[test]
fn test_tier2_derive_eq() {
    run_native_test("tier2_functions/derive_eq", Profile::Default);
}

/// `f <$> x <*> y` must reach the user `Functor`/`Applicative` instance: the
/// functor value is `<$>`'s LAST operand, and dispatching on the first one
/// resolved `Functor` at a function type and fell back to the builtin fmap.
#[test]
fn test_tier2_applicative_user_instance() {
    run_native_test(
        "tier2_functions/applicative_user_instance",
        Profile::Default,
    );
}

/// `return $ return x` spans two monads, and `$` must not hide the head of
/// either `return`.
#[test]
fn test_tier2_nested_return_user_monads() {
    run_native_test(
        "tier2_functions/nested_return_user_monads",
        Profile::Default,
    );
}

/// `f =<< m` must reach the same instance as `m >>= f`.
#[test]
fn test_tier2_flipped_bind_user_monad() {
    run_native_test("tier2_functions/flipped_bind_user_monad", Profile::Default);
}

/// `deriving (Functor, Applicative, Monad)` on a newtype that carries a
/// parameter before the monad's own, and `liftA2` over it.
#[test]
fn test_tier2_gnd_newtype_extra_param() {
    run_native_test("tier2_functions/gnd_newtype_extra_param", Profile::Default);
}

/// Two constraints of one class in an instance context are told apart by
/// their types.
#[test]
fn test_tier2_same_class_dicts() {
    run_native_test("tier2_functions/same_class_dicts", Profile::Default);
}

/// `let` qualifiers in guards, closed by the guard's `=`, `->` or `,`.
#[test]
fn test_tier2_guard_let() {
    run_native_test("tier2_functions/guard_let", Profile::Default);
}

/// An instance head's variables scope over its methods, and a
/// multi-parameter class's call picks the dictionary for its own variable.
#[test]
fn test_tier2_scoped_instance_head() {
    run_native_test("tier2_functions/scoped_instance_head", Profile::Default);
}

/// Unboxed sums `(# a | b #)` in expressions, patterns and types.
#[test]
fn test_tier2_unboxed_sums() {
    run_native_test("tier2_functions/unboxed_sums", Profile::Default);
}

/// A local function's later parameters typed by their own position.
#[test]
fn test_tier2_local_param_types() {
    run_native_test("tier2_functions/local_param_types", Profile::Default);
}

/// An exception thrown through `Exception e =>` keeps its type (#174).
#[test]
fn test_tier3_polymorphic_throw_native() {
    run_native_test("tier3_io/polymorphic_throw", Profile::Default);
}

/// `==` on a Bool from a constructor field and a Bool argument (#160).
#[test]
fn test_tier2_bool_field_eq_native() {
    run_native_test("tier2_functions/bool_field_eq", Profile::Default);
}

/// Rational min/max/maximum and comparisons by value (#163).
#[test]
fn test_tier2_rational_ordering_native() {
    run_native_test("tier2_functions/rational_ordering", Profile::Default);
}

/// A local recursive binding that builds cyclic data (#182).
#[test]
fn test_tier2_cyclic_local_let_native() {
    run_native_test("tier2_functions/cyclic_local_let", Profile::Default);
}

/// A refutable list comprehension bound through `return` (#180).
#[test]
fn test_tier2_list_comp_bind_native() {
    run_native_test("tier2_functions/list_comp_bind", Profile::Default);
}

/// `import Prelude (Bool (..), …)` leaves out the Prelude's `null`/`span`.
#[test]
fn test_tier2_prelude_import_list_native() {
    run_native_test("tier2_functions/prelude_import_list", Profile::Default);
}

/// traverse/sequenceA at an Applicative with no Monad instance.
#[test]
fn test_tier2_applicative_traverse() {
    run_native_test("tier2_functions/applicative_traverse", Profile::Default);
}

/// Data.Foldable's `fold` at user and list Monoids.
#[test]
fn test_tier2_foldable_fold() {
    run_native_test("tier2_functions/foldable_fold", Profile::Default);
}

/// Closure IO model only: an imported constructor of a parameterless type
/// keeps its declared field types in a whole-program build.
#[test]
fn test_tier2_imported_monomorphic_fields_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test(
        "tier2_functions/imported_monomorphic_fields",
        Profile::Default,
    );
}

/// Closure IO model only (bundled transformers): Data.Functor.Constant;
/// GHC.Base's unsafeChr.
#[test]
fn test_tier3_constant_functor_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/constant_functor", Profile::Default);
}

/// Closure IO model only (bundled companions): ZipList and SPEC.
#[test]
fn test_tier3_ziplist_spec_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/ziplist_spec", Profile::Default);
}

/// A constraint on a type family application finds its instance at the
/// reduced type.
#[test]
fn test_tier2_family_constraint_dict_native() {
    run_native_test("tier2_functions/family_constraint_dict", Profile::Default);
}

/// A default method is checked at its declared type (#189).
#[test]
fn test_tier2_default_method_typed_native() {
    run_native_test("tier2_functions/default_method_typed", Profile::Default);
}

/// `_ = e` bindings in let, do-let and where.
#[test]
fn test_tier2_wildcard_binding_native() {
    run_native_test("tier2_functions/wildcard_binding", Profile::Default);
}

/// Injective type families: `= (r :: k) | r -> a`.
#[test]
fn test_tier2_injective_type_family_native() {
    run_native_test("tier2_functions/injective_type_family", Profile::Default);
}

/// An arithmetic sequence uses the Prelude's Enum methods.
#[test]
fn test_tier2_arith_seq_shadowed_enum_native() {
    run_native_test("tier2_functions/arith_seq_shadowed_enum", Profile::Default);
}

/// `import Data.Foldable as Foldable` keeps the Prelude's folds.
#[test]
fn test_tier2_foldable_alias_import_native() {
    run_native_test("tier2_functions/foldable_alias_import", Profile::Default);
}

/// `a, b :: T` record fields; a doc comment after an instance body.
#[test]
fn test_tier2_record_field_lists_native() {
    run_native_test("tier2_functions/record_field_lists", Profile::Default);
}

/// `F.sum`/`F.product`/… from a qualified `Data.Foldable` import.
#[test]
fn test_tier2_qualified_foldable_folds_native() {
    run_native_test("tier2_functions/qualified_foldable_folds", Profile::Default);
}

/// `Fail.fail` from a qualified `Control.Monad.Fail` import.
#[test]
fn test_tier2_qualified_monad_fail_native() {
    run_native_test("tier2_functions/qualified_monad_fail", Profile::Default);
}

/// An imported constructor replaces a same-named external-package stub.
#[test]
fn test_tier2_imported_over_stub_native() {
    run_native_test("tier2_functions/imported_over_stub", Profile::Default);
}

/// `foreign import capi` through generated C wrappers.
#[test]
fn test_tier3_capi_import_native() {
    run_native_test("tier3_io/capi_import", Profile::Default);
}

/// Closure IO model only (bundled STM): `return` under `<|>` deep in a
/// `do` block runs in STM (#175).
#[test]
fn test_tier3_stm_alternative_deep_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/stm_alternative_deep", Profile::Default);
}

/// Closure IO model only: a handler catches exceptions of its own type.
#[test]
fn test_tier3_typed_user_exceptions_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/typed_user_exceptions", Profile::Default);
}

/// Closure IO model only (bundled Data.Bifunctor): the Bifunctor class.
#[test]
fn test_tier3_bifunctor_class_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/bifunctor_class", Profile::Default);
}

/// Closure IO model only (companion imports): async's rawForkIO through
/// fork#, its async exception conversions, BlockedIndefinitelyOnMVar/STM.
#[test]
fn test_tier3_fork_primop_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/fork_primop", Profile::Default);
}

/// Closure IO model only (companion imports): deepseq's NFData1/NFData2,
/// Show2's liftShowList2.
#[test]
fn test_tier3_lifted_classes_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/lifted_classes", Profile::Default);
}

/// View patterns under as-patterns, a multi-way if in a guard, and
/// `import Prelude hiding` after a module's same-named import.
#[test]
fn test_tier2_view_pattern_scoping() {
    run_native_test("tier2_functions/view_pattern_scoping", Profile::Default);
}

/// Dispatch inside instance bodies: `mappend = (<>)` under a `Semigroup a`
/// constraint, and constructor-bound `Text` fields combined with `<>`.
#[test]
fn test_tier2_instance_method_alias() {
    run_native_test("tier2_functions/instance_method_alias", Profile::Default);
}

/// Point-free `fmap f . g` under only a base-monad `Monad m` constraint uses
/// the parser type's Functor, not `fmap` via the `Monad m` dictionary.
#[test]
fn test_tier2_point_free_fmap_transformer() {
    run_native_test(
        "tier2_functions/point_free_fmap_transformer",
        Profile::Default,
    );
}

/// A failing guard in a `case` alternative falls through to the next one.
#[test]
fn test_tier2_case_guard_fallthrough() {
    run_native_test("tier2_functions/case_guard_fallthrough", Profile::Default);
}

/// An explicitly recursive parser (`go n = p >> go n`) over a user monad that
/// defines only `>>=`: lazy self-calls, default `>>`, literal-pattern binders.
#[test]
fn test_tier2_recursive_parser_loop() {
    run_native_test("tier2_functions/recursive_parser_loop", Profile::Default);
}

/// Semigroup/Monoid instances written at a synonym over a user newtype named
/// `Many` (pandoc-types' `Inlines`): no list reading, superclass `(<>)` as a
/// value, and the instance bodies' own `mempty`/`(<>)` dispatch.
#[test]
fn test_tier2_newtype_monoid_synonym_instance() {
    run_native_test(
        "tier2_functions/newtype_monoid_synonym_instance",
        Profile::Default,
    );
}

/// `Data.Sequence.filter`/`dropWhileL`/`dropWhileR` with a named predicate
/// (closure code pointer, Bool result, PHI predecessor after the Bool test).
#[test]
fn test_tier2_seq_filter_drop_while() {
    run_native_test("tier2_functions/seq_filter_drop_while", Profile::Default);
}

/// A constrained `(Semigroup a, Monoid a) => Monoid (F s a)` instance over a
/// function newtype (pandoc's `Future`), used directly and via `Monoid m =>`.
#[test]
fn test_tier2_constrained_newtype_monoid() {
    run_native_test(
        "tier2_functions/constrained_newtype_monoid",
        Profile::Default,
    );
}

/// Inside `instance C m => C (T m)`, class methods used at `T m` come from the
/// instance being defined, not from the constraint dictionary for `m`.
#[test]
fn test_tier2_instance_body_own_class_dispatch() {
    run_native_test(
        "tier2_functions/instance_body_own_class_dispatch",
        Profile::Default,
    );
}

/// A `where`-bound helper called from a guard of a sole clause.
#[test]
fn test_tier2_where_helper_in_guard() {
    run_native_test("tier2_functions/where_helper_in_guard", Profile::Default);
}

/// `Data.Text.any`/`all` with a predicate that returns a boxed `False`.
#[test]
fn test_tier2_text_pred_boxed_bool() {
    run_native_test("tier2_functions/text_pred_boxed_bool", Profile::Default);
}

/// `show` of a tuple/`Either`/`Maybe` whose components are only known from
/// the TYPE (a variable or call, not a constructor application).
#[test]
fn test_tier2_show_compound_from_type() {
    run_native_test("tier2_functions/show_compound_from_type", Profile::Default);
}

/// `StateT` over a GND newtype monad whose representation is a transformer
/// stack (pandoc's `PandocIO` shape).
#[test]
fn test_tier2_statet_poly_dict() {
    run_native_test("tier2_functions/statet_poly_dict", Profile::Default);
}

#[test]
fn test_tier2_statet_guard_fallthrough() {
    run_native_test("tier2_functions/statet_guard_fallthrough", Profile::Default);
}

#[test]
fn test_tier2_statet_stes_when() {
    run_native_test("tier2_functions/statet_stes_when", Profile::Default);
}

#[test]
fn test_tier2_statet_poly_monad_helper() {
    run_native_test("tier2_functions/statet_poly_monad_helper", Profile::Default);
}

#[test]
fn test_tier2_poly_monad_evalstatet() {
    run_native_test("tier2_functions/poly_monad_evalstatet", Profile::Default);
}

#[test]
fn test_tier2_newtype_monoid_map() {
    run_native_test("tier2_functions/newtype_monoid_map", Profile::Default);
}

#[test]
fn test_tier2_newtype_monad_error() {
    run_native_test("tier2_functions/newtype_monad_error", Profile::Default);
}

#[test]
fn test_tier2_liftio_except_over_state() {
    run_native_test("tier2_functions/liftio_except_over_state", Profile::Default);
}

#[test]
fn test_tier2_instance_alias_homonym() {
    run_native_test("tier2_functions/instance_alias_homonym", Profile::Default);
}

#[test]
fn test_tier2_multimodule_poly_helper_in_statet() {
    run_native_test(
        "tier2_functions/multimodule_poly_helper_in_statet",
        Profile::Default,
    );
}

#[test]
fn test_tier2_statet_stes_runners() {
    run_native_test("tier2_functions/statet_stes_runners", Profile::Default);
}

#[test]
fn test_tier2_statet_stes_applicative() {
    run_native_test("tier2_functions/statet_stes_applicative", Profile::Default);
}

#[test]
fn test_tier2_applicative_partial_builtin() {
    run_native_test(
        "tier2_functions/applicative_partial_builtin",
        Profile::Default,
    );
}

#[test]
fn test_tier2_statet_over_newtype_monad() {
    run_native_test(
        "tier2_functions/statet_over_newtype_monad",
        Profile::Default,
    );
}

/// `print` of a case-alternative binder shows it at its solved type.
#[test]
fn test_tier2_show_case_binder() {
    run_native_test("tier2_functions/show_case_binder", Profile::Default);
}

/// `mapM` over `StateT s IO` runs each action in order.
#[test]
fn test_tier2_statet_mapm() {
    run_native_test("tier2_functions/statet_mapm", Profile::Default);
}

/// `deriving instance Monoid Blocks` where `Blocks` is a synonym of a newtype.
#[test]
fn test_tier2_standalone_derived_monoid_synonym() {
    run_native_test(
        "tier2_functions/standalone_derived_monoid_synonym",
        Profile::Default,
    );
}

/// A constrained function whose signature uses a parameter-dropping type
/// synonym resolves its dictionary at the synonym-expanded type.
#[test]
fn test_tier2_synonym_dict_resolution() {
    run_native_test("tier2_functions/synonym_dict_resolution", Profile::Default);
}

#[test]
fn test_tier2_layout_explicit_semicolons() {
    run_native_test(
        "tier2_functions/layout_explicit_semicolons",
        Profile::Default,
    );
}

/// Closure IO model only: eager mode cannot pass a constrained function as a
/// value (`fmap sequence . mapM f`) at all.
#[test]
fn test_tier2_nested_sequence_future() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier2_functions/nested_sequence_future", Profile::Default);
}

/// Closure IO model only: eager mode does not record the occurrence types
/// the rewrite keys on, so the combinators still stub there.
#[test]
fn test_tier2_arrow_function_combinators() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test(
        "tier2_functions/arrow_function_combinators",
        Profile::Default,
    );
}

#[test]
fn test_tier2_text_literal_field_pattern() {
    run_native_test(
        "tier2_functions/text_literal_field_pattern",
        Profile::Default,
    );
}

#[test]
fn test_tier2_prelude_pi() {
    run_native_test("tier2_functions/prelude_pi", Profile::Default);
}

#[test]
fn test_tier3_stdin_readln() {
    run_native_test("tier3_io/stdin_readln", Profile::Default);
}

#[test]
fn test_tier3_getline_env() {
    run_native_test("tier3_io/getline_env", Profile::Default);
}

#[test]
fn test_tier3_instance_builtin_alias() {
    run_native_test("tier3_io/instance_builtin_alias", Profile::Default);
}

#[test]
fn test_tier2_unboxed_tuples() {
    run_native_test("tier2_functions/unboxed_tuples", Profile::Default);
}

#[test]
fn test_tier3_derived_traverse() {
    run_native_test("tier3_io/derived_traverse", Profile::Default);
}

// Content-ordered boxed Map keys, a stored 0, `fmap` as a value (#25).
#[test]
fn test_tier3_map_key_order_and_values() {
    run_native_test("tier3_io/map_key_order_and_values", Profile::Default);
}

// `show`/`print` of a Map or Set renders `fromList [...]` (#55).
#[test]
fn test_tier3_show_map_set() {
    run_native_test("tier3_io/show_map_set", Profile::Default);
}

// Data.IntMap / Data.IntSet builtins have real types; show renders them (#56).
#[test]
fn test_tier3_intmap_intset_types() {
    run_native_test("tier3_io/intmap_intset_types", Profile::Default);
}

// Integer ranges, parity, min/max and show of Integer elements (#51).
#[test]
fn test_tier2_integer_ranges() {
    run_native_test("tier2_functions/integer_ranges", Profile::Default);
}

// `[n ..]` / `[a, b ..]` at Int are lazy and unbounded (#58).
#[test]
fn test_tier2_enum_from_lazy() {
    run_native_test("tier2_functions/enum_from_lazy", Profile::Default);
}

// zip3 / zipWith3 have their real types.
#[test]
fn test_tier2_zip3_types() {
    run_native_test("tier2_functions/zip3_types", Profile::Default);
}

// Data.Monoid newtypes from the bundled library (#52).
#[test]
fn test_tier2_data_monoid() {
    run_native_test("tier2_functions/data_monoid", Profile::Default);
}

// Data.Semigroup newtypes from the bundled library (#52).
#[test]
fn test_tier2_data_semigroup() {
    run_native_test("tier2_functions/data_semigroup", Profile::Default);
}

// Derived Show of newtypes, and of types imported from another module (#52).
#[test]
fn test_tier2_newtype_show_multimodule() {
    run_native_test("tier2_functions/newtype_show_multimodule", Profile::Default);
}

// DerivingVia through the monoid newtypes and through a user Show (#35).
#[test]
fn test_tier2_deriving_via_monoid() {
    run_native_test("tier2_functions/deriving_via_monoid", Profile::Default);
}

// Associated type reduced before instance resolution; user class method
// named like a builtin one (#34).
#[test]
fn test_tier2_assoc_type_literal() {
    run_native_test("tier2_functions/assoc_type_literal", Profile::Default);
}

// A GADT indexed at several types, matched by clauses and by case (#33).
#[test]
fn test_tier2_gadt_multi_index() {
    run_native_test("tier2_functions/gadt_multi_index", Profile::Default);
}

// Integer literals beyond 64 bits; Integer literal patterns (#57).
#[test]
fn test_tier2_integer_literals_wide() {
    run_native_test("tier2_functions/integer_literals_wide", Profile::Default);
}

// Defaulting does not overwrite a type an annotation already fixed (#57).
#[test]
fn test_tier2_integer_annotation_chains() {
    run_native_test(
        "tier2_functions/integer_annotation_chains",
        Profile::Default,
    );
}

// Derived Show of fields typed by a type parameter, nested and recursive,
// and across modules (#59).
#[test]
fn test_tier2_show_type_param_fields() {
    run_native_test("tier2_functions/show_type_param_fields", Profile::Default);
}

#[test]
fn test_tier3_deriving_via() {
    run_native_test("tier3_io/deriving_via", Profile::Default);
}

#[test]
fn test_tier2_derived_show_record() {
    run_native_test("tier2_functions/derived_show_record", Profile::Default);
}

#[test]
fn test_tier2_derived_show_parens() {
    run_native_test("tier2_functions/derived_show_parens", Profile::Default);
}

#[test]
fn test_tier3_derived_functor_print() {
    run_native_test("tier3_io/derived_functor_print", Profile::Default);
}

#[test]
fn test_tier3_maybe_either_applicative() {
    run_native_test("tier3_io/maybe_either_applicative", Profile::Default);
}

#[test]
fn test_tier2_numeric_folds() {
    run_native_test("tier2_functions/numeric_folds", Profile::Default);
}

#[test]
fn test_tier2_show_tuples_chars() {
    run_native_test("tier2_functions/show_tuples_chars", Profile::Default);
}

#[test]
fn test_tier2_show_as_value() {
    run_native_test("tier2_functions/show_as_value", Profile::Default);
}

#[test]
fn test_tier2_data_list_prelude_reexports_native() {
    run_native_test(
        "tier2_functions/data_list_prelude_reexports",
        Profile::Default,
    );
}

#[test]
fn test_tier2_kind_signatures() {
    run_native_test("tier2_functions/kind_signatures", Profile::Default);
}

#[test]
fn test_tier2_read_double_list() {
    run_native_test("tier2_functions/read_double_list", Profile::Default);
}

#[test]
fn test_tier2_data_map_strict() {
    run_native_test("tier2_functions/data_map_strict", Profile::Default);
}

#[test]
fn test_tier2_list_union() {
    run_native_test("tier2_functions/list_union", Profile::Default);
}

#[test]
fn test_tier2_mapm_pointfree_import() {
    run_native_test("tier2_functions/mapm_pointfree_import", Profile::Default);
}

#[test]
fn test_tier2_data_declared_after_use() {
    run_native_test("tier2_functions/data_declared_after_use", Profile::Default);
}

#[test]
fn test_tier2_intersperse_typed() {
    run_native_test("tier2_functions/intersperse_typed", Profile::Default);
}

#[test]
fn test_tier2_nonempty_cons() {
    run_native_test("tier2_functions/nonempty_cons", Profile::Default);
}

#[test]
fn test_tier2_unit_monoid() {
    run_native_test("tier2_functions/unit_monoid", Profile::Default);
}

#[test]
fn test_tier2_multimodule_qualified_con_collision() {
    run_native_test(
        "tier2_functions/multimodule_qualified_con_collision",
        Profile::Default,
    );
}

#[test]
fn test_tier2_partial_constructor_value() {
    run_native_test(
        "tier2_functions/partial_constructor_value",
        Profile::Default,
    );
}

#[test]
fn test_tier2_nested_where_multiclause() {
    run_native_test("tier2_functions/nested_where_multiclause", Profile::Default);
}

/// Closure IO model only: eager mode cannot pass a constrained function as a
/// value (`map totalWidth cells`) at all.
#[test]
fn test_tier2_let_alias_class_arg() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier2_functions/let_alias_class_arg", Profile::Default);
}

#[test]
fn test_tier3_derive_ord() {
    run_native_test("tier3_io/derive_ord", Profile::Default);
}

#[test]
fn test_tier3_list_by_ops_native() {
    run_native_test("tier3_io/list_by_ops", Profile::Default);
}

#[test]
fn test_tier3_data_function_native() {
    run_native_test("tier3_io/data_function", Profile::Default);
}

#[test]
fn test_tier3_tuple_functions_native() {
    run_native_test("tier3_io/tuple_functions", Profile::Default);
}

#[test]
fn test_tier3_enum_functions_native() {
    run_native_test("tier3_io/enum_functions", Profile::Default);
}

#[test]
fn test_tier3_fold_misc_native() {
    run_native_test("tier3_io/fold_misc", Profile::Default);
}

#[test]
fn test_tier3_flip_test_native() {
    run_native_test("tier3_io/flip_test", Profile::Default);
}

#[test]
fn test_tier3_show_double_native() {
    run_native_test("tier3_io/show_double", Profile::Default);
}

#[test]
fn test_tier3_map_maybe_native() {
    run_native_test("tier3_io/map_maybe", Profile::Default);
}

#[test]
fn test_tier3_show_nested_native() {
    run_native_test("tier3_io/show_nested", Profile::Default);
}

#[test]
fn test_tier3_show_nested_maybe_native() {
    run_native_test("tier3_io/show_nested_maybe", Profile::Default);
}

#[test]
fn test_tier3_show_nested_list_native() {
    run_native_test("tier3_io/show_nested_list", Profile::Default);
}

#[test]
fn test_tier3_overloaded_strings_native() {
    run_native_test("tier3_io/overloaded_strings", Profile::Default);
}

#[test]
fn test_tier3_record_basic_native() {
    run_native_test("tier3_io/record_basic", Profile::Default);
}

#[test]
fn test_tier3_record_update_native() {
    run_native_test("tier3_io/record_update", Profile::Default);
}

#[test]
fn test_tier3_record_pattern_native() {
    run_native_test("tier3_io/record_pattern", Profile::Default);
}

#[test]
fn test_tier3_record_multi_native() {
    run_native_test("tier3_io/record_multi", Profile::Default);
}

#[test]
fn test_tier3_record_wildcards_native() {
    run_native_test("tier3_io/record_wildcards", Profile::Default);
}

#[test]
fn test_tier3_record_field_types_native() {
    run_native_test("tier3_io/record_field_types", Profile::Default);
}

#[test]
fn test_tier3_view_patterns_native() {
    run_native_test("tier3_io/view_patterns", Profile::Default);
}

#[test]
fn test_tier3_multi_way_if_native() {
    run_native_test("tier3_io/multi_way_if", Profile::Default);
}

#[test]
fn test_tier3_tuple_sections_native() {
    run_native_test("tier3_io/tuple_sections", Profile::Default);
}

// E.36: Char Enum ranges
#[test]
fn test_tier3_char_ranges_native() {
    run_native_test("tier3_io/char_ranges", Profile::Default);
}

#[test]
fn test_tier3_char_enum_step_native() {
    run_native_test("tier3_io/char_enum_step", Profile::Default);
}

// E.37: Data.Char first-class predicates
#[test]
fn test_tier3_char_first_class_native() {
    run_native_test("tier3_io/char_first_class", Profile::Default);
}

// E.38: Manual typeclass instances
#[test]
fn test_tier3_manual_instances_native() {
    run_native_test("tier3_io/manual_instances", Profile::Default);
}

// Previously unregistered tests
#[test]
fn test_tier3_catch_test_native() {
    run_native_test("tier3_io/catch_test", Profile::Default);
}

#[test]
fn test_tier3_multi_bind_native() {
    run_native_test("tier3_io/multi_bind", Profile::Default);
}

#[test]
fn test_tier3_readfile_native() {
    run_native_test("tier3_io/readfile", Profile::Default);
}

// E.39: User-defined typeclasses with dictionary passing
#[test]
fn test_tier3_user_typeclass_native() {
    run_native_test("tier3_io/user_typeclass", Profile::Default);
}

#[test]
fn test_tier3_multi_method_class_native() {
    run_native_test("tier3_io/multi_method_class", Profile::Default);
}

// E.40: Higher-kinded dictionary passing for user-defined typeclasses
#[test]
fn test_tier3_hk_typeclass_native() {
    run_native_test("tier3_io/hk_typeclass", Profile::Default);
}

// E.41: Default methods and superclass constraints
#[test]
fn test_tier3_default_method_native() {
    run_native_test("tier3_io/default_method", Profile::Default);
}

#[test]
fn test_tier3_superclass_native() {
    run_native_test("tier3_io/superclass", Profile::Default);
}

// `return`/`pure` inside a binding constrained by a user class: the monad is
// the class's own type variable, so it appears only in the RESULT type and no
// argument carries it at runtime. The enclosing dictionary is the only route to
// the right `pure`, reached by hopping Tagged -> Monad -> Applicative.
#[test]
fn test_tier3_pure_via_superclass_native() {
    run_native_test("tier3_io/pure_via_superclass", Profile::Default);
}

// Dispatch driven by the RESULT type: a constrained value that is never the
// head of an application, and a nullary class method whose recorded occurrence
// pins the class parameter but leaves the element type a variable.
#[test]
fn test_tier3_result_type_dispatch_native() {
    run_native_test("tier3_io/result_type_dispatch", Profile::Default);
}

// Dictionary passing: a recursive function polymorphic over a user class. The
// dictionary cannot be inlined/specialized away, so it is passed at runtime and
// each call site resolves the right instance.
#[test]
fn test_tier3_dict_passing_native() {
    run_native_test("tier3_io/dict_passing", Profile::Default);
}

// A constrained function passed as a value to a higher-order function with a
// concrete parameter type: its dictionary is resolved from that expected type.
#[test]
fn test_tier3_dict_higher_order_native() {
    run_native_test("tier3_io/dict_higher_order", Profile::Default);
}

// A constrained function passed to a polymorphic higher-order function, where
// the instantiation is pinned by sibling value arguments rather than the
// callee's parameter type for it.
#[test]
fn test_tier3_dict_sibling_inferred_native() {
    run_native_test("tier3_io/dict_sibling_inferred", Profile::Default);
}

// E.42: Deriving for user-defined typeclasses (DeriveAnyClass)
#[test]
fn test_tier3_derive_any_class_native() {
    run_native_test("tier3_io/derive_any_class", Profile::Default);
}

#[test]
fn test_tier3_derive_any_class_multi_native() {
    run_native_test("tier3_io/derive_any_class_multi", Profile::Default);
}

// =============================================================================
// E.63: DeriveGeneric + NFData/DeepSeq
// =============================================================================

#[test]
fn test_tier3_derive_generic_native() {
    run_native_test("tier3_io/derive_generic", Profile::Default);
}

// =============================================================================
// GHC.Generics: Full from/to roundtrip
// =============================================================================

#[test]
fn test_tier3_generic_from_to_native() {
    run_native_test("tier3_io/generic_from_to", Profile::Default);
}

#[test]
fn test_tier3_generic_pattern_native() {
    run_native_test("tier3_io/generic_pattern", Profile::Default);
}

// =============================================================================
// E.43: Word Types
// =============================================================================

#[test]
fn test_tier3_word_types_native() {
    run_native_test("tier3_io/word_types", Profile::Default);
}

#[test]
fn test_tier3_word_conversion_native() {
    run_native_test("tier3_io/word_conversion", Profile::Default);
}

// =============================================================================
// E.44: Lazy Let-Bindings
// =============================================================================

#[test]
fn test_tier3_lazy_let_native() {
    run_native_test("tier3_io/lazy_let", Profile::Default);
}

// =============================================================================
// E.58: Lazy Let-Bindings (full)
// =============================================================================

#[test]
fn test_tier3_lazy_let_basic_native() {
    run_native_test("tier3_io/lazy_let_basic", Profile::Default);
}

#[test]
fn test_tier3_lazy_let_conditional_native() {
    run_native_test("tier3_io/lazy_let_conditional", Profile::Default);
}

// =============================================================================
// E.45: Integer (Arbitrary Precision)
// =============================================================================

#[test]
fn test_tier3_integer_basic_native() {
    run_native_test("tier3_io/integer_basic", Profile::Default);
}

#[test]
fn test_tier3_integer_large_native() {
    run_native_test("tier3_io/integer_large", Profile::Default);
}

// =============================================================================
// E.46: ScopedTypeVariables
// =============================================================================

#[test]
fn test_tier3_scoped_tyvars_basic_native() {
    run_native_test("tier3_io/scoped_tyvars_basic", Profile::Default);
}

#[test]
fn test_tier3_scoped_tyvars_list_native() {
    run_native_test("tier3_io/scoped_tyvars_list", Profile::Default);
}

#[test]
fn test_tier3_gnd_basic_native() {
    run_native_test("tier3_io/gnd_basic", Profile::Default);
}

#[test]
fn test_tier3_gnd_newtype_erasure_native() {
    run_native_test("tier3_io/gnd_newtype_erasure", Profile::Default);
}

// =============================================================================
// E.48: FlexibleInstances, FlexibleContexts, Instance Context Propagation
// =============================================================================

#[test]
fn test_tier3_flexible_instances_native() {
    run_native_test("tier3_io/flexible_instances", Profile::Default);
}

#[test]
fn test_tier3_instance_context_native() {
    run_native_test("tier3_io/instance_context", Profile::Default);
}

#[test]
fn test_tier3_instance_context_multi_native() {
    run_native_test("tier3_io/instance_context_multi", Profile::Default);
}

#[test]
fn test_tier3_multi_param_typeclass_native() {
    run_native_test("tier3_io/multi_param_typeclass", Profile::Default);
}

// E.50: FunctionalDependencies
#[test]
fn test_tier3_functional_deps_native() {
    run_native_test("tier3_io/functional_deps", Profile::Default);
}

// E.51: DeriveFunctor + fmap for pure types
#[test]
fn test_tier3_derive_functor_native() {
    run_native_test("tier3_io/derive_functor", Profile::Default);
}

// E.52: DeriveFoldable + foldr for user ADTs
#[test]
fn test_tier3_derive_foldable_native() {
    run_native_test("tier3_io/derive_foldable", Profile::Default);
}

// E.53: DeriveTraversable + traverse for user ADTs
#[test]
fn test_tier3_derive_traversable_native() {
    run_native_test("tier3_io/derive_traversable", Profile::Default);
}

#[test]
fn test_tier3_derive_enum_native() {
    run_native_test("tier3_io/derive_enum", Profile::Default);
}

// =============================================================================
// E.59: Tier 1 Extensions (LambdaCase, NamedFieldPuns, InstanceSigs,
//       EmptyDataDecls, StrictData)
// =============================================================================

#[test]
fn test_tier3_lambda_case_native() {
    run_native_test("tier3_io/lambda_case", Profile::Default);
}

#[test]
fn test_tier3_named_field_puns_native() {
    run_native_test("tier3_io/named_field_puns", Profile::Default);
}

#[test]
fn test_tier3_instance_sigs_native() {
    run_native_test("tier3_io/instance_sigs", Profile::Default);
}

#[test]
fn test_tier3_empty_data_decl_native() {
    run_native_test("tier3_io/empty_data_decl", Profile::Default);
}

#[test]
fn test_tier3_strict_fields_native() {
    run_native_test("tier3_io/strict_fields", Profile::Default);
}

#[test]
fn test_tier3_gadt_basic_native() {
    run_native_test("tier3_io/gadt_basic", Profile::Default);
}

#[test]
fn test_tier2_numeric_functions_as_values() {
    run_native_test(
        "tier2_functions/numeric_functions_as_values",
        Profile::Default,
    );
}

#[test]
fn test_tier2_numeric_functions_as_values_numeric_profile() {
    run_native_test(
        "tier2_functions/numeric_functions_as_values",
        Profile::Numeric,
    );
}

#[test]
fn test_tier3_derived_tree_eq_foldable_native() {
    run_native_test("tier3_io/derived_tree_eq_foldable", Profile::Default);
}

#[test]
fn test_tier3_map_keys_in_lambda_native() {
    run_native_test("tier3_io/map_keys_in_lambda", Profile::Default);
}

#[test]
fn test_tier3_read_derived_and_compound_native() {
    run_native_test("tier3_io/read_derived_and_compound", Profile::Default);
}

#[test]
fn test_tier3_set_map_and_filters_native() {
    run_native_test("tier3_io/set_map_and_filters", Profile::Default);
}

#[test]
fn test_tier3_show_exception_in_container_native() {
    run_native_test("tier3_io/show_exception_in_container", Profile::Default);
}

#[test]
fn test_tier3_bytestring_char8_native() {
    run_native_test("tier3_io/bytestring_char8", Profile::Default);
}

#[test]
fn test_tier3_user_functor_parser_native() {
    run_native_test("tier3_io/user_functor_parser", Profile::Default);
}

#[test]
fn test_tier3_assoc_type_and_string_instances_native() {
    run_native_test("tier3_io/assoc_type_and_string_instances", Profile::Default);
}

#[test]
fn test_tier2_float_values() {
    run_native_test("tier2_functions/float_values", Profile::Default);
}

#[test]
fn test_tier2_shadowed_prelude_names() {
    run_native_test("tier2_functions/shadowed_prelude_names", Profile::Default);
}

#[test]
fn test_tier2_prelude_numeric_functions() {
    run_native_test(
        "tier2_functions/prelude_numeric_functions",
        Profile::Default,
    );
}

#[test]
fn test_tier3_gadt_kind_signature_native() {
    run_native_test("tier3_io/gadt_kind_signature", Profile::Default);
}

#[test]
fn test_tier3_gadt_phantom_native() {
    run_native_test("tier3_io/gadt_phantom", Profile::Default);
}

// =============================================================================
// E.62: Pandoc Tier 1+2 Extensions
// =============================================================================

#[test]
fn test_tier3_strict_data_native() {
    run_native_test("tier3_io/strict_data", Profile::Default);
}

#[test]
fn test_tier3_existential_types_native() {
    run_native_test("tier3_io/existential_types", Profile::Default);
}

#[test]
fn test_tier3_pattern_guards_native() {
    run_native_test("tier3_io/pattern_guards", Profile::Default);
}

#[test]
fn test_tier3_standalone_deriving_native() {
    run_native_test("tier3_io/standalone_deriving", Profile::Default);
}

#[test]
fn test_tier3_pattern_synonyms_native() {
    run_native_test("tier3_io/pattern_synonyms", Profile::Default);
}

#[test]
fn test_tier3_pattern_import_native() {
    run_native_test("tier3_io/pattern_import", Profile::Default);
}

// =============================================================================
// E.61: TypeOperators
// =============================================================================

#[test]
fn test_tier3_type_operators_basic_native() {
    run_native_test("tier3_io/type_operators_basic", Profile::Default);
}

#[test]
fn test_tier3_type_operators_prefix_native() {
    run_native_test("tier3_io/type_operators_prefix", Profile::Default);
}

// =============================================================================
// E.64: EmptyCase, DefaultSignatures, OverloadedLists
// =============================================================================

#[test]
fn test_tier3_empty_case_native() {
    run_native_test("tier3_io/empty_case", Profile::Default);
}

#[test]
fn test_tier3_default_signatures_native() {
    run_native_test("tier3_io/default_signatures", Profile::Default);
}

#[test]
fn test_tier3_overloaded_lists_native() {
    run_native_test("tier3_io/overloaded_lists", Profile::Default);
}

// =============================================================================
// E.65: Layout Rule Verification
// =============================================================================

#[test]
fn test_tier3_layout_rule_native() {
    run_native_test("tier3_io/layout_rule", Profile::Default);
}

// =============================================================================
// E.67: CPP Preprocessing
// =============================================================================

#[test]
fn test_tier3_cpp_basic_native() {
    run_native_test("tier3_io/cpp_basic", Profile::Default);
}

#[test]
fn test_tier3_cpp_version_check_native() {
    run_native_test("tier3_io/cpp_version_check", Profile::Default);
}

#[test]
fn test_tier3_cpp_define_native() {
    run_native_test("tier3_io/cpp_define", Profile::Default);
}

#[test]
fn test_tier3_cpp_nested_native() {
    run_native_test("tier3_io/cpp_nested", Profile::Default);
}

// =============================================================================
// Standalone Type Families
// =============================================================================

#[test]
fn test_tier3_type_family_closed_native() {
    run_native_test("tier3_io/type_family_closed", Profile::Default);
}

#[test]
fn test_tier3_type_family_open_native() {
    run_native_test("tier3_io/type_family_open", Profile::Default);
}

#[test]
fn test_tier3_data_family_basic_native() {
    run_native_test("tier3_io/data_family_basic", Profile::Default);
}

// =============================================================================
// ByteString Builder
// =============================================================================

#[test]
fn test_tier3_builder_basic_native() {
    run_native_test("tier3_io/builder_basic", Profile::Default);
}

// =============================================================================
// FFI Tests
// =============================================================================

#[test]
fn test_tier3_foreign_import_native() {
    run_native_test("tier3_io/foreign_import", Profile::Default);
}

#[test]
fn test_tier3_type_applications_native() {
    run_native_test("tier3_io/type_applications", Profile::Default);
}

#[test]
fn test_tier3_deriving_strategies_native() {
    run_native_test("tier3_io/deriving_strategies", Profile::Default);
}

#[test]
fn test_tier3_context_keywords_native() {
    run_native_test("tier3_io/context_keywords", Profile::Default);
}

// =============================================================================
// Numeric Profile Tests (when applicable)
// =============================================================================

#[test]
#[ignore = "Numeric profile native compilation not yet implemented"]
fn test_tier1_arithmetic_numeric_profile() {
    run_native_test("tier1_simple/arithmetic", Profile::Numeric);
}

// =============================================================================
// Tier 4: Fusion (Numeric Profile)
// =============================================================================

/// `sum (map dbl xs)` with a named `dbl :: Int -> Int` fuses to a strict
/// `foldl'` (H26-SPEC 8.1 Pattern 3) and stays correct. This exercises the
/// typed-Core-IR path (spec/BHC-BRIEF-0002): the fusion gate reads the mapped
/// function's `Var` type, which lowering now populates from the type checker.
#[test]
fn test_tier4_sum_map_named_numeric() {
    run_native_test("tier4_fusion/sum_map_named", Profile::Numeric);
}

/// `foldl' (+) 0 (map (\x -> x*2) xs)` fuses to a single strict `foldl'`
/// (H26-SPEC 8.1 Pattern 4). Type-agnostic — `op`/`z` come from source — so it
/// fires even for a lambda mapper (which Pattern 3 cannot fuse) and stays
/// correct.
#[test]
fn test_tier4_foldl_map_lambda_numeric() {
    run_native_test("tier4_fusion/foldl_map_lambda", Profile::Numeric);
}

// writeFile/appendFile with computed strings, read back; `++` after a
// computed String (#40).
#[test]
fn test_tier3_io_error_predicates_native() {
    run_native_test("tier3_io/io_error_predicates", Profile::Default);
}

#[test]
fn test_tier3_bytestring_literals_native() {
    run_native_test("tier3_io/bytestring_literals", Profile::Default);
}

#[test]
fn test_tier3_fold_m_value_monads_native() {
    run_native_test("tier3_io/fold_m_value_monads", Profile::Default);
}

#[test]
fn test_tier3_container_equality_native() {
    run_native_test("tier3_io/container_equality", Profile::Default);
}

#[test]
fn test_tier3_thread_id_equality_native() {
    run_native_test("tier3_io/thread_id_equality", Profile::Default);
}

#[test]
fn test_tier3_max_min_compare_by_contents_native() {
    run_native_test("tier3_io/max_min_compare_by_contents", Profile::Default);
}

#[test]
fn test_tier3_overloaded_string_as_list_native() {
    run_native_test("tier3_io/overloaded_string_as_list", Profile::Default);
}

#[test]
fn test_tier3_derived_functor_over_seq_native() {
    run_native_test("tier3_io/derived_functor_over_seq", Profile::Default);
}

#[test]
fn test_tier3_method_at_synonym_instance_native() {
    run_native_test("tier3_io/method_at_synonym_instance", Profile::Default);
}

#[test]
fn test_tier3_explicit_from_string_native() {
    run_native_test("tier3_io/explicit_from_string", Profile::Default);
}

/// Closure IO model only: eager mode does not keep a local binding's
/// `IsString` variable monomorphic.
#[test]
fn test_tier3_let_overloaded_string_append_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/let_overloaded_string_append", Profile::Default);
}

#[test]
fn test_tier3_lazy_text_across_modules_native() {
    run_native_test("tier3_io/lazy_text_across_modules", Profile::Default);
}

#[test]
fn test_tier3_show_poly_across_modules_native() {
    run_native_test("tier3_io/show_poly_across_modules", Profile::Default);
}

/// Closure IO model only: eager mode generalizes the binding.
#[test]
fn test_tier3_let_user_class_method_value_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/let_user_class_method_value", Profile::Default);
}

#[test]
fn test_tier2_fallthrough_row_bindings_native() {
    run_native_test("tier2_functions/fallthrough_row_bindings", Profile::Default);
}

#[test]
fn test_tier3_literals_at_pattern_bound_text_native() {
    run_native_test("tier3_io/literals_at_pattern_bound_text", Profile::Default);
}

/// Closure IO model only: the default `walk` runs in the library `Identity`,
/// which eager mode does not carry a type through.
#[test]
fn test_tier3_fmap_operator_in_instance_method_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test(
        "tier3_io/fmap_operator_in_instance_method",
        Profile::Default,
    );
}

#[test]
fn test_tier3_imported_default_method_native() {
    run_native_test("tier3_io/imported_default_method", Profile::Default);
}

#[test]
fn test_tier3_text_over_lazy_list_native() {
    run_native_test("tier3_io/text_over_lazy_list", Profile::Default);
}

#[test]
fn test_tier3_with_file_native() {
    run_native_test("tier3_io/with_file", Profile::Default);
}

#[test]
fn test_tier3_on_predicate_native() {
    run_native_test("tier3_io/on_predicate", Profile::Default);
}

#[test]
fn test_tier3_prelude_constructor_ordering_native() {
    run_native_test("tier3_io/prelude_constructor_ordering", Profile::Default);
}

#[test]
fn test_tier3_user_num_instance_native() {
    run_native_test("tier3_io/user_num_instance", Profile::Default);
}

#[test]
fn test_tier3_incomplete_patterns_native() {
    run_native_test("tier3_io/incomplete_patterns", Profile::Default);
}

#[test]
fn test_tier3_file_io_errors_native() {
    run_native_test("tier3_io/file_io_errors", Profile::Default);
}

#[test]
fn test_tier3_file_append_roundtrip() {
    run_native_test("tier3_io/file_append_roundtrip", Profile::Default);
}

// getArgs and runtime String lists show quoted (#41).
#[test]
fn test_tier3_show_string_list() {
    run_native_test("tier3_io/show_string_list", Profile::Default);
}

// Class-polymorphic functions at Integer/Double/String get specialized
// copies (#57).
#[test]
fn test_tier2_class_polymorphic_numeric() {
    run_native_test(
        "tier2_functions/class_polymorphic_numeric",
        Profile::Default,
    );
}

// Local functions using builtin class methods, used at several types, and
// `Show a =>` at non-numeric types (#57).
#[test]
fn test_tier2_local_polymorphic_classes() {
    run_native_test(
        "tier2_functions/local_polymorphic_classes",
        Profile::Default,
    );
}

// Recursive/nested fields, Maybe/Either/IO/list monads, sequenceA (#53).
#[test]
fn test_tier3_derived_traverse_nested() {
    run_native_test("tier3_io/derived_traverse_nested", Profile::Default);
}

// concatMap/concat over a lazily bound list argument.
#[test]
fn test_tier2_concatmap_lazy_arg() {
    run_native_test("tier2_functions/concatmap_lazy_arg", Profile::Default);
}

// A user-defined monad, its operations passed to the generated traversal (#53).
#[test]
fn test_tier3_derived_traverse_user_monad() {
    run_native_test("tier3_io/derived_traverse_user_monad", Profile::Default);
}

#[test]
fn test_tier3_list_applicative_lift() {
    run_native_test("tier3_io/list_applicative_lift", Profile::Default);
}

#[test]
fn test_tier3_user_foldable_consumers() {
    run_native_test("tier3_io/user_foldable_consumers", Profile::Default);
}

// A hand-written `Traversable` instance used at Maybe, IO and lists (#66).
//
// Closure IO model only: the instance's `traverse` takes an `Applicative`
// dictionary, and the eager model does not pass monad-family dictionaries.
#[test]
fn test_tier3_hand_written_traversable() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/hand_written_traversable", Profile::Default);
}

// IO functions used as values (#68; the same fixture runs under WASM).
#[test]
fn test_tier3_io_function_values() {
    run_native_test("tier3_io/io_function_values", Profile::Default);
}

#[test]
fn test_tier3_polymorphic_monad_traverse() {
    run_native_test("tier3_io/polymorphic_monad_traverse", Profile::Default);
}

#[test]
fn test_tier3_transformer_lift_run_except_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/transformer_lift_run_except", Profile::Default);
}

/// Threads, `MVar`s and `Chan`s, under either IO model (#38, #75).
#[test]
fn test_tier3_concurrent_mvar_native() {
    run_native_test("tier3_io/concurrent_mvar", Profile::Default);
}

#[test]
fn test_tier3_concurrent_chan_native() {
    run_native_test("tier3_io/concurrent_chan", Profile::Default);
}

#[test]
fn test_tier3_concurrent_threads_native() {
    run_native_test("tier3_io/concurrent_threads", Profile::Default);
}

#[test]
fn test_tier3_forever_exception_native() {
    run_native_test("tier3_io/forever_exception", Profile::Default);
}

#[test]
fn test_tier3_exception_try_native() {
    run_native_test("tier3_io/exception_try", Profile::Default);
}

#[test]
fn test_tier3_exception_handlers_native() {
    run_native_test("tier3_io/exception_handlers", Profile::Default);
}

#[test]
fn test_tier3_functor_replace_kleisli_native() {
    run_native_test("tier3_io/functor_replace_kleisli", Profile::Default);
}

#[test]
fn test_tier3_monadic_list_results_native() {
    run_native_test("tier3_io/monadic_list_results", Profile::Default);
}

#[test]
fn test_tier3_runtime_errors_native() {
    run_native_test("tier3_io/runtime_errors", Profile::Default);
}

#[test]
fn test_tier2_integer_division_family_native() {
    run_native_test("tier2_functions/integer_division_family", Profile::Default);
}

#[test]
fn test_tier3_concurrent_async_exceptions_native() {
    run_native_test("tier3_io/concurrent_async_exceptions", Profile::Default);
}

#[test]
fn test_tier3_concurrent_throw_to_main_native() {
    run_native_test("tier3_io/concurrent_throw_to_main", Profile::Default);
}

#[test]
fn test_tier3_concurrent_preemption_native() {
    run_native_test("tier3_io/concurrent_preemption", Profile::Default);
}

#[test]
fn test_tier2_polymorphic_fold_accumulator_native() {
    run_native_test(
        "tier2_functions/polymorphic_fold_accumulator",
        Profile::Default,
    );
}

#[test]
fn test_tier2_derived_foldable_foldr_native() {
    run_native_test("tier2_functions/derived_foldable_foldr", Profile::Default);
}

#[test]
fn test_tier2_print_polymorphic_string_native() {
    run_native_test("tier2_functions/print_polymorphic_string", Profile::Default);
}

#[test]
fn test_tier3_mask_restore_native() {
    // Under the eager model an IO action passed to a user function runs at
    // the call, so `forkFinally'`'s failing action escapes its `try`.
    // `tier3_io/mask_restore_direct` covers `mask` itself in both models.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/mask_restore", Profile::Default);
}

#[test]
fn test_tier3_concurrent_mask_deferral_native() {
    // Its last case needs `restore` to unmask; under the eager model the
    // action given to `restore` has already run, masked, at the call.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/concurrent_mask_deferral", Profile::Default);
}

#[test]
fn test_tier3_concurrent_pure_preemption_native() {
    run_native_test("tier3_io/concurrent_pure_preemption", Profile::Default);
}

#[test]
fn test_tier3_mvar_lazy_contents_native() {
    run_native_test("tier3_io/mvar_lazy_contents", Profile::Default);
}

#[test]
fn test_tier3_monad_poly_recursive_bind_native() {
    run_native_test("tier3_io/monad_poly_recursive_bind", Profile::Default);
}

#[test]
fn test_tier2_caf_sharing_native() {
    run_native_test("tier2_functions/caf_sharing", Profile::Default);
}

#[test]
fn test_tier2_recursive_caf_lists_native() {
    run_native_test("tier2_functions/recursive_caf_lists", Profile::Default);
}

#[test]
fn test_tier3_trace_helpers_native() {
    run_native_test("tier3_io/trace_helpers", Profile::Default);
}

#[test]
fn test_tier2_maybe_show_results_native() {
    run_native_test("tier2_functions/maybe_show_results", Profile::Default);
}

#[test]
fn test_tier3_mask_restore_direct_native() {
    run_native_test("tier3_io/mask_restore_direct", Profile::Default);
}

#[test]
fn test_tier2_infix_constructor_lhs_native() {
    run_native_test("tier2_functions/infix_constructor_lhs", Profile::Default);
}

#[test]
fn test_tier2_reads_enum_native() {
    run_native_test("tier2_functions/reads_enum", Profile::Default);
}

#[test]
fn test_tier2_local_numeric_conversion_native() {
    run_native_test("tier2_functions/local_numeric_conversion", Profile::Default);
}

#[test]
fn test_tier2_sort_derived_ord_native() {
    run_native_test("tier2_functions/sort_derived_ord", Profile::Default);
}

#[test]
fn test_tier2_fold_curried_function_native() {
    run_native_test("tier2_functions/fold_curried_function", Profile::Default);
}

#[test]
fn test_tier2_hof_curried_function_native() {
    run_native_test("tier2_functions/hof_curried_function", Profile::Default);
}

#[test]
fn test_tier2_operator_partial_application_native() {
    run_native_test(
        "tier2_functions/operator_partial_application",
        Profile::Default,
    );
}

#[test]
fn test_tier2_ordering_by_contents_native() {
    run_native_test("tier2_functions/ordering_by_contents", Profile::Default);
}

#[test]
fn test_tier2_map_runtime_string_keys_native() {
    run_native_test("tier2_functions/map_runtime_string_keys", Profile::Default);
}

#[test]
fn test_tier2_show_fractional_defaults_native() {
    run_native_test("tier2_functions/show_fractional_defaults", Profile::Default);
}

#[test]
fn test_tier2_negation_precedence_native() {
    run_native_test("tier2_functions/negation_precedence", Profile::Default);
}

#[test]
fn test_tier2_list_eq_functions_native() {
    run_native_test("tier2_functions/list_eq_functions", Profile::Default);
}

#[test]
fn test_tier2_list_difference_native() {
    // Under the eager model the `deleteBy` lambda that `\\` lowers to does not
    // see its operands' boxed type and compares addresses (it did before, as
    // a `filter`, too).
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier2_functions/list_difference", Profile::Default);
}

#[test]
fn test_tier2_maybe_either_reexports_native() {
    run_native_test("tier2_functions/maybe_either_reexports", Profile::Default);
}

#[test]
fn test_tier2_map_key_traversals_native() {
    run_native_test("tier2_functions/map_key_traversals", Profile::Default);
}

#[test]
fn test_tier2_replicate_m_list_native() {
    run_native_test("tier2_functions/replicate_m_list", Profile::Default);
}

#[test]
fn test_tier2_numeric_show_native() {
    run_native_test("tier2_functions/numeric_show", Profile::Default);
}

#[test]
fn test_tier2_printf_basic_native() {
    run_native_test("tier2_functions/printf_basic", Profile::Default);
}

#[test]
fn test_tier2_enum_ranges_bounds_round_native() {
    run_native_test("tier2_functions/enum_ranges_bounds_round", Profile::Default);
}

#[test]
fn test_tier3_case_bound_doubles_native() {
    run_native_test("tier3_io/case_bound_doubles", Profile::Default);
}

#[test]
fn test_tier3_container_partial_keys_native() {
    run_native_test("tier3_io/container_partial_keys", Profile::Default);
}

#[test]
fn test_tier3_double_container_keys_native() {
    run_native_test("tier3_io/double_container_keys", Profile::Default);
}

#[test]
fn test_tier3_real_typed_builtins_native() {
    run_native_test("tier3_io/real_typed_builtins", Profile::Default);
}

#[test]
fn test_tier2_record_field_order_native() {
    run_native_test("tier2_functions/record_field_order", Profile::Default);
}

#[test]
fn test_tier2_backtick_con_pattern_native() {
    run_native_test("tier2_functions/backtick_con_pattern", Profile::Default);
}

#[test]
fn test_tier2_multimodule_shadowed_qualified_type_native() {
    run_native_test(
        "tier2_functions/multimodule_shadowed_qualified_type",
        Profile::Default,
    );
}

#[test]
fn test_tier2_multimodule_reexported_builtin_class_native() {
    run_native_test(
        "tier2_functions/multimodule_reexported_builtin_class",
        Profile::Default,
    );
}

#[test]
fn test_tier2_local_operator_shadows_method_native() {
    run_native_test(
        "tier2_functions/local_operator_shadows_method",
        Profile::Default,
    );
}

#[test]
fn test_tier2_as_pattern_guard_fallthrough_native() {
    run_native_test(
        "tier2_functions/as_pattern_guard_fallthrough",
        Profile::Default,
    );
}

#[test]
fn test_tier3_uncaught_error_in_string_native() {
    run_native_test("tier3_io/uncaught_error_in_string", Profile::Default);
}

#[test]
fn test_tier2_rational_in_containers_native() {
    run_native_test("tier2_functions/rational_in_containers", Profile::Default);
}

#[test]
fn test_tier2_compose_operator_native() {
    run_native_test("tier2_functions/compose_operator", Profile::Default);
}

/// Closure IO model only: the stm library is bundled as Haskell source under
/// the closure model; eager mode keeps the old builtin stubs.
#[test]
fn test_tier3_stm_basics_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/stm_basics", Profile::Default);
}

/// Closure IO model only: see `test_tier3_stm_basics_native`.
#[test]
fn test_tier3_stm_concurrent_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/stm_concurrent", Profile::Default);
}

/// Closure IO model only: eager mode runs `restore (error "…")`'s argument
/// while building it, so the error escapes before `restore` and the
/// enclosing `try` see an action.
#[test]
fn test_tier3_bottom_action_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/bottom_action", Profile::Default);
}

#[test]
fn test_tier2_equality_constraints_native() {
    run_native_test("tier2_functions/equality_constraints", Profile::Default);
}

#[test]
fn test_tier3_monad_fail_native() {
    run_native_test("tier3_io/monad_fail", Profile::Default);
}

/// Closure IO model only: the ST library is bundled as Haskell source under
/// the closure model; eager mode keeps the old builtin stubs.
#[test]
fn test_tier3_st_monad_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/st_monad", Profile::Default);
}

/// Closure IO model only: the transformers library is Haskell source under
/// the closure model (spec/BHC-BRIEF-0005).
#[test]
fn test_tier3_transformers_extra_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/transformers_extra", Profile::Default);
}

#[test]
fn test_tier3_call_stack_native() {
    run_native_test("tier3_io/call_stack", Profile::Default);
}

/// A hand-written `foldMap` takes its `Monoid` dictionary (#183).
#[test]
fn test_tier3_foldable_fold_map_native() {
    run_native_test("tier3_io/foldable_fold_map", Profile::Default);
}

/// Closure IO model only: the transformers library is Haskell source there.
#[test]
fn test_tier3_monad_trans_mptc_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/monad_trans_mptc", Profile::Default);
}

/// Closure IO model only: uses the stm library.
#[test]
fn test_tier3_base_compat_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/base_compat", Profile::Default);
}

/// Closure IO model only: Builder.Prim and Builder.Extra are bundled
/// Haskell source there.
#[test]
fn test_tier3_bytestring_builder_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/bytestring_builder", Profile::Default);
}

#[test]
fn test_tier3_sized_ints_and_casts_native() {
    run_native_test("tier3_io/sized_ints_and_casts", Profile::Default);
}

/// Closure IO model only: Data.Functor.Const is bundled Haskell source.
#[test]
fn test_tier3_base_extras_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/base_extras", Profile::Default);
}

/// The rest of `RealFloat`: floatRadix, floatDigits, floatRange, exponent,
/// significand and scaleFloat.
#[test]
fn test_tier2_real_float_methods_native() {
    run_native_test("tier2_functions/real_float_methods", Profile::Default);
}

/// `shift`, the rotations, `isSigned`, `bitSizeMaybe`, and `Bits` methods
/// at a type with its own instance.
#[test]
fn test_tier2_bits_shift_rotate_native() {
    run_native_test("tier2_functions/bits_shift_rotate", Profile::Default);
}

/// `stimes` (an instance's own, with its context's dictionary, and base's
/// default) and `sconcat` over a `NonEmpty`.
#[test]
fn test_tier2_semigroup_stimes_native() {
    run_native_test("tier2_functions/semigroup_stimes", Profile::Default);
}

/// An `SCC` pragma before an expression, and a parenthesised infix definition
/// with further arguments.
#[test]
fn test_tier2_parse_scc_paren_infix_native() {
    run_native_test("tier2_functions/parse_scc_paren_infix", Profile::Default);
}

/// `import M qualified as X`, and a `(.., P)` export subspecification.
#[test]
fn test_tier2_import_qualified_post_native() {
    run_native_test("tier2_functions/import_qualified_post", Profile::Default);
}

/// `sconcat` at a type variable with a `Semigroup` dictionary in scope.
#[test]
fn test_tier2_sconcat_at_variable_native() {
    run_native_test("tier2_functions/sconcat_at_variable", Profile::Default);
}

/// `Data.List`'s `generic*` functions at known integral types.
#[test]
fn test_tier2_data_list_generic_native() {
    run_native_test("tier2_functions/data_list_generic", Profile::Default);
}

/// The Prelude's folds through a qualified `Data.Foldable`.
#[test]
fn test_tier2_data_foldable_qualified_native() {
    run_native_test("tier2_functions/data_foldable_qualified", Profile::Default);
}

/// `fromIntegral`, `toInteger` and `realToFrac` at a type variable, in copies
/// specialized at `Integer` and at `Int`.
#[test]
fn test_tier2_polymorphic_conversions_native() {
    run_native_test("tier2_functions/polymorphic_conversions", Profile::Default);
}

/// A local helper polymorphic in several types, used at two in one function.
#[test]
fn test_tier2_local_helper_several_types_native() {
    run_native_test(
        "tier2_functions/local_helper_several_types",
        Profile::Default,
    );
}

/// A self-recursive local helper used at several numeric types.
#[test]
fn test_tier2_local_recursive_helper_types_native() {
    run_native_test(
        "tier2_functions/local_recursive_helper_types",
        Profile::Default,
    );
}

/// Types of one name from two modules (BHC-BRIEF-0012).
#[test]
fn test_tier2_same_named_types_native() {
    run_native_test("tier2_functions/same_named_types", Profile::Default);
}

/// `==` at lists, tuples, `Maybe` and `Either` of types with an `Eq`
/// instance. Closure IO model only: the eager one leaves some untyped.
#[test]
fn test_tier2_eq_in_containers_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier2_functions/eq_in_containers", Profile::Default);
}

/// Derived instances of types with fields written as type synonyms.
#[test]
fn test_tier2_derived_synonym_fields_native() {
    run_native_test("tier2_functions/derived_synonym_fields", Profile::Default);
}

/// `==` reaching maps, sets, `Ordering` and `Bool` inside other types, and
/// `nub`/`elem`/`lookup` over structured elements (output from GHC).
#[test]
fn test_tier2_eq_maps_nested_native() {
    run_native_test("tier2_functions/eq_maps_nested", Profile::Default);
}

/// Ordering of parameterized user types at known arguments (output from GHC).
#[test]
fn test_tier2_ord_parameterized_native() {
    run_native_test("tier2_functions/ord_parameterized", Profile::Default);
}

/// Ordering of maps and sets (output from GHC).
#[test]
fn test_tier2_ord_maps_sets_native() {
    run_native_test("tier2_functions/ord_maps_sets", Profile::Default);
}

/// Derived Eq and Ord of parameterized newtypes (output from GHC).
#[test]
fn test_tier2_newtype_parameterized_ord_native() {
    run_native_test(
        "tier2_functions/newtype_parameterized_ord",
        Profile::Default,
    );
}

/// Derived Show of infix constructors, and lookup at Bool and Integer keys
/// (output from GHC).
#[test]
fn test_tier2_show_infix_constructors_native() {
    run_native_test("tier2_functions/show_infix_constructors", Profile::Default);
}

/// Map keys and set elements ordered by their type's Ord (output from GHC).
#[test]
fn test_tier2_container_keys_by_ord_native() {
    run_native_test("tier2_functions/container_keys_by_ord", Profile::Default);
}

/// isPrefixOf and its family over structured elements (output from GHC).
/// Closure IO model only: the eager one leaves list literals untyped.
#[test]
fn test_tier2_list_prefix_structured_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier2_functions/list_prefix_structured", Profile::Default);
}

/// maximumBy/minimumBy imported by name from Data.List, printed directly;
/// sortOn by a tuple key and isPrefixOf with an unannotated first list
/// (output from GHC). Closure IO model only: the eager one leaves list
/// literals untyped.
#[test]
fn test_tier2_maximum_by_imported_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier2_functions/maximum_by_imported", Profile::Default);
}

/// Sized integers wrap at their width; a bignum `Integer` converts to
/// `Double` whole; one annotated list element types the list.
#[test]
fn test_tier2_sized_int_wrap_native() {
    run_native_test("tier2_functions/sized_int_wrap", Profile::Default);
}

/// `showsPrec` of a derived infix constructor by fixity; `Set` and `()`
/// Map keys through `fromList` and `fromListWith`.
#[test]
fn test_tier2_shows_prec_set_keys_native() {
    run_native_test("tier2_functions/shows_prec_set_keys", Profile::Default);
}

/// `compare`/`min`/`max`/`gcd`/`divMod` of lambda-bound `Integer`s, and
/// `min`/`max` passed as values at `Integer`.
#[test]
fn test_tier2_integer_compare_bound_native() {
    run_native_test("tier2_functions/integer_compare_bound", Profile::Default);
}

/// Foldable functions over `Maybe` and `Either`.
#[test]
fn test_tier2_foldable_maybe_either_native() {
    run_native_test("tier2_functions/foldable_maybe_either", Profile::Default);
}

/// `Data.List` functions written over the list builtins: `insertBy`,
/// `deleteFirstsBy`, `dropWhileEnd`, `findIndices`, `elemIndices`,
/// `isSubsequenceOf`, `uncons`, `subsequences`, `zip4`, `zipWith4`, `unsnoc`,
/// `singleton`, `iterate'`, `permutations`.
#[test]
fn test_tier2_list_library_functions_native() {
    run_native_test("tier2_functions/list_library_functions", Profile::Default);
}

/// Recursive local functions (self- and mutually recursive, multi-clause,
/// called from a closure); `init` and `last`.
#[test]
fn test_tier2_local_recursion_native() {
    run_native_test("tier2_functions/local_recursion", Profile::Default);
}

/// `uncons`/`unsnoc` of the strict `ByteString` (`Word8` and `Char8`) and of
/// `Text`.
#[test]
fn test_tier2_bytestring_text_uncons_native() {
    run_native_test("tier2_functions/bytestring_text_uncons", Profile::Default);
}

/// `toEnum` at the type it is used at: `Char`, `Int`, or one of two derived
/// enums, applied or passed to `map` (it called the module's one derived
/// `toEnum`, or failed with "bad argument").
#[test]
fn test_tier2_to_enum_result_type_native() {
    run_native_test("tier2_functions/to_enum_result_type", Profile::Default);
}

/// `Foldable` consumers and `fmap` over a `Data.Map`/`Data.Set` fold over
/// their values (they walked the tree as a list and crashed).
#[test]
fn test_tier2_foldable_map_set_native() {
    run_native_test("tier2_functions/foldable_map_set", Profile::Default);
}

/// `Data.Map`'s min/max, views, `partition`, `elemAt`, `restrictKeys`,
/// `withoutKeys`, `unionsWith`, `lookupLT`/…, and `toDescList` descending.
#[test]
fn test_tier2_data_map_extras_native() {
    run_native_test("tier2_functions/data_map_extras", Profile::Default);
}

/// `Num`/`Fractional` instances on a data type are used: methods, literals
/// at the type, the `-`/`recip` defaults, `sum`/`product`.
#[test]
fn test_tier2_user_num_data_instance_native() {
    run_native_test("tier2_functions/user_num_data_instance", Profile::Default);
}

/// `>>`/`*>` and `guard` statements at the list monad.
#[test]
fn test_tier2_list_monad_then_native() {
    run_native_test("tier2_functions/list_monad_then", Profile::Default);
}

/// A local recursive group of one value and functions referring to it.
#[test]
fn test_tier2_local_rec_value_group_native() {
    run_native_test("tier2_functions/local_rec_value_group", Profile::Default);
}

/// `comparing f <> comparing g`: `Semigroup` at functions returning
/// `Ordering`, and at `Ordering` itself, in both IO models.
#[test]
fn test_tier2_comparing_semigroup_native() {
    run_native_test("tier2_functions/comparing_semigroup", Profile::Default);
}

/// `Foldable` consumers as values at user containers (`fmap toList m`,
/// `map sum trees`, `map (any even) trees`) and a `foldMap`-only instance
/// whose `foldMap` calls `foldMap (foldMap f)`.
#[test]
fn test_tier2_foldable_consumer_values_native() {
    run_native_test("tier2_functions/foldable_consumer_values", Profile::Default);
}

/// Point-free traversals at a hand-written `Traversable` (`number = traverse
/// f`, `seqT = sequenceA`) in a user monad and in `Maybe`. Closure IO model
/// only, where user traversals are dictionary-passed.
#[test]
fn test_tier2_traversable_point_free_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier2_functions/traversable_point_free", Profile::Default);
}

/// A class default using its `Show` superclass (`class Show a => C a where
/// r = show`).
#[test]
fn test_tier2_superclass_default_show_native() {
    run_native_test("tier2_functions/superclass_default_show", Profile::Default);
}

/// Class defaults using `Show`/`Eq`/`Ord` superclasses. The eager IO model's
/// builtin `Eq`/`Ord` dictionaries are not evidence yet.
#[test]
fn test_tier2_superclass_defaults_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier2_functions/superclass_defaults", Profile::Default);
}

/// `maximum`/`minimum`/`sort` at an `Ord a =>` element, and in a class
/// default under an `Ord` superclass. Eager mode's derived `Ord` dictionaries
/// have no `max`/`min`.
#[test]
fn test_tier2_ord_dict_list_folds_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier2_functions/ord_dict_list_folds", Profile::Default);
}

/// `nub`/`elem`/`elemIndex`/`group`/set operations at an `Eq a =>` element,
/// and `readMaybe` at `Float`. Eager mode keeps the word-comparing builtins.
#[test]
fn test_tier2_eq_dict_list_functions_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier2_functions/eq_dict_list_functions", Profile::Default);
}

/// `printf "%s"` of a `String`-typed or `Text` argument; `readHex`/`readOct`/
/// `readDec` at `Int` and `Integer`.
#[test]
fn test_tier2_printf_strings_numeric_reads_native() {
    run_native_test(
        "tier2_functions/printf_strings_numeric_reads",
        Profile::Default,
    );
}

/// `instance Pretty a => Pretty [a] where pretty = prettyList`: the alias is
/// the element's `prettyList`, from the context's dictionary.
#[test]
fn test_tier2_instance_alias_context_method_native() {
    run_native_test(
        "tier2_functions/instance_alias_context_method",
        Profile::Default,
    );
}

/// The function instances of Functor/Applicative/Monad: `zip <*> tail`,
/// `(+) <$> (*2) <*> (+10)`, `>>=`, `*>`/`<*` and a `do` block over `(->) r`.
#[test]
fn test_tier2_function_monad_native() {
    run_native_test("tier2_functions/function_monad", Profile::Default);
}

/// Floating ranges, `subtract` at `Double`/`Integer`, tuple `minBound`/
/// `maxBound`, and which equal extremum `maximumBy`/`minimumBy` return.
#[test]
fn test_tier2_float_ranges_bounds_native() {
    run_native_test("tier2_functions/float_ranges_bounds", Profile::Default);
}

/// `fromInteger` in a `Num`-polymorphic body used at `Int` (the copy that
/// serves the machine-int types), `Double` and `Integer`.
#[test]
fn test_tier2_poly_from_integer_native() {
    run_native_test("tier2_functions/poly_from_integer", Profile::Default);
}

/// User `Num` instances with a numeric context (`Num a => Num (V a)`), and
/// `Data.Complex`. Closure IO model only: the eager model has neither the
/// numeric specialization such methods need nor the bundled `Data.Complex`.
#[test]
fn test_tier3_constrained_num_instance_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/constrained_num_instance", Profile::Default);
}

/// `MonadState`'s `state` (the eager model's built-in State had none).
#[test]
fn test_tier3_state_function_native() {
    run_native_test("tier3_io/state_function", Profile::Default);
}

/// A `State` computation whose initial state is an unannotated `[]`: the
/// `MonadState` fundep fixes the list's element type from the instance head.
/// Closure IO model only: the eager model's built-in State runs `mapM_`/`forM`
/// wrongly (a separate, known issue).
#[test]
fn test_tier3_state_untyped_initial_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/state_untyped_initial", Profile::Default);
}

/// `Data.Text`'s end-anchored functions (`dropWhileEnd`, `takeWhileEnd`,
/// `dropAround`) on OverloadedStrings literals.
#[test]
fn test_tier3_text_end_functions_native() {
    run_native_test("tier3_io/text_end_functions", Profile::Default);
}

/// A `Show` instance defining only `show` is not parenthesized inside another
/// value (`Just C 4`), one defining `showsPrec` keeps its own parentheses.
#[test]
fn test_tier3_show_only_instance_native() {
    run_native_test("tier3_io/show_only_instance", Profile::Default);
}

/// `Data.Map.foldMapWithKey`, and `print` of a list from a lambda applied in
/// place, whose result type is a variable in Core.
#[test]
fn test_tier3_map_fold_map_with_key_native() {
    run_native_test("tier3_io/map_fold_map_with_key", Profile::Default);
}

/// A local `Map` keyed by unannotated literals keeps its key type (the
/// monomorphism restriction), so its values print as strings.
#[test]
fn test_tier3_let_map_literal_keys_native() {
    run_native_test("tier3_io/let_map_literal_keys", Profile::Default);
}

/// `m ! k` on `Data.Map` (its arguments reached the lookup in the wrong
/// places, and every use crashed) and `Data.IntMap` (it was unbound).
#[test]
fn test_tier3_map_index_operator_native() {
    run_native_test("tier3_io/map_index_operator", Profile::Default);
}

/// `isLeft`, `isRight`, `isOctDigit`, `scanl`, `scanr`, `scanl1`, `scanr1`
/// and `unfoldr` at their GHC types (they had none, so a `Bool` printed as
/// a number and a `String` element as an address).
#[test]
fn test_tier3_builtin_schemes_scan_either_native() {
    run_native_test("tier3_io/builtin_schemes_scan_either", Profile::Default);
}

/// A throwing function's result read by a builtin (`fst`, `maybe`, `length`,
/// `show`) inside `try (evaluate ..)`: caught, where it segfaulted.
#[test]
fn test_tier3_try_evaluate_builtin_arg_native() {
    run_native_test("tier3_io/try_evaluate_builtin_arg", Profile::Default);
}

/// `void` at `Maybe`, lists and `Either` inside `main` (it was built at IO and
/// printed an address), and at IO.
#[test]
fn test_tier3_void_any_functor_native() {
    run_native_test("tier3_io/void_any_functor", Profile::Default);
}

/// `floor`, `ceiling`, `round`, `truncate` and `properFraction` of a
/// `Rational`, exactly (they read the ratio as a Double and answered 0).
#[test]
fn test_tier3_rational_rounding_native() {
    run_native_test("tier3_io/rational_rounding", Profile::Default);
}

/// `(==)`, `(/=)`, `(<)`, … passed as functions at non-scalar types (the
/// wrapper closure compared addresses: `groupBy (==)` grouped no strings).
#[test]
fn test_tier3_bare_comparison_operators_native() {
    run_native_test("tier3_io/bare_comparison_operators", Profile::Default);
}

/// `ArithException`'s constructors (`DivideByZero`, `Overflow`) as patterns
/// on a caught exception (they were not in scope).
#[test]
fn test_tier3_arith_exception_patterns_native() {
    run_native_test("tier3_io/arith_exception_patterns", Profile::Default);
}

/// `forever` at `Maybe`, `Either` or a list stops at `Nothing`, `Left` or
/// `[]` (it was looped or built as an IO action).
#[test]
fn test_tier3_forever_value_monads_native() {
    run_native_test("tier3_io/forever_value_monads", Profile::Default);
}

/// The value in `Right v` of a `try` whose exception type only a pattern
/// fixes has the action's result type (`print v` printed an address).
#[test]
fn test_tier3_try_result_types_native() {
    run_native_test("tier3_io/try_result_types", Profile::Default);
}

/// `realToFrac` from a `Float` rounds to single precision (it gave the
/// double the `Float` literal was held as).
#[test]
fn test_tier3_float_to_double_native() {
    run_native_test("tier3_io/float_to_double", Profile::Default);
}

/// `concat`, `and` and `or` at a derived `Foldable`, `Maybe` and
/// `Either`, with the other `Foldable` consumers.
#[test]
fn test_tier3_foldable_any_container_native() {
    run_native_test("tier3_io/foldable_any_container", Profile::Default);
}

/// A local function matching a numeric literal, at `Integer`, `Int` and
/// `Double`, recursive, with two arguments and with a defaulted result.
#[test]
fn test_tier3_local_literal_patterns_native() {
    run_native_test("tier3_io/local_literal_patterns", Profile::Default);
}

/// A `Float` through polymorphic functions, containers and class methods
/// prints as a `Float`, not as the bits of a `Double`.
#[test]
fn test_tier3_float_through_polymorphism_native() {
    run_native_test("tier3_io/float_through_polymorphism", Profile::Default);
}

/// An instance method written as a use of a function with a `Num`
/// constraint (`inRange = ranged`, as random's `uniformRM =
/// unsignedBitmaskWithRejectionRM`) has that variable at the instance's
/// type: it was defaulted to `Int` and the instance rejected.
#[test]
fn test_tier3_instance_method_num_use_native() {
    run_native_test("tier3_io/instance_method_num_use", Profile::Default);
}

/// A hand-written `Enum` instance's methods are used at its type: `succ (N
/// 9)` and `[N 3 .. N 5]` ran the builtins on the constructor and crashed.
#[test]
fn test_tier2_user_enum_instance_native() {
    run_native_test("tier2_functions/user_enum_instance", Profile::Default);
}

/// A call at `Word64` inside a function specialized at `Integer` passes a
/// `Num Word64` dictionary whose operations stay `Word64`'s: specialization
/// retyped them to the call's type and `+` ran as `Integer`'s.
#[test]
fn test_tier2_fixed_width_call_in_integral_copy_native() {
    run_native_test(
        "tier2_functions/fixed_width_call_in_integral_copy",
        Profile::Default,
    );
}

/// `Foldable`/`Functor` on pairs act on the second component; the list
/// builtins walked the pair as a cons cell.
#[test]
fn test_tier2_foldable_pair_native() {
    run_native_test("tier2_functions/foldable_pair", Profile::Default);
}

/// Closure IO model only (the eager model has no `Fractional` dictionaries):
/// a function with no signature using `/` or `recip` keeps its `Fractional`
/// constraint, so `avg [1,2,3,4]` is `2.5`, not `2`.
#[test]
fn test_tier2_inferred_fractional_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier2_functions/inferred_fractional", Profile::Default);
}

/// Integer literals (and literal patterns) out of a narrow type's range wrap
/// to its width: `300 :: Word8` is `44`.
#[test]
fn test_tier2_narrow_literal_wrap_native() {
    run_native_test("tier2_functions/narrow_literal_wrap", Profile::Default);
}

/// Closure IO model only (the eager model dispatches no user `Num`
/// instances and loads no `Natural`): `x ^ n` and `x ^^ n` with an exponent
/// of the program's own `Integral` type go through its `toInteger`.
#[test]
fn test_tier3_user_integral_exponent_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/user_integral_exponent", Profile::Default);
}

/// `fold` over any `Foldable` (Maybe, Either, Map, Set, pairs, user
/// instances), not only lists.
#[test]
fn test_tier2_fold_any_foldable_native() {
    run_native_test("tier2_functions/fold_any_foldable", Profile::Default);
}

/// `fromIntegral`/`realToFrac` into a type with its own `Num`/`Fractional`
/// instance call its `fromInteger`/`fromRational`.
#[test]
fn test_tier2_conversion_to_user_numeric_native() {
    run_native_test(
        "tier2_functions/conversion_to_user_numeric",
        Profile::Default,
    );
}

/// Closure IO model only (the eager model does not load `GHC.Num.Natural`):
/// `Natural` literals, arithmetic and its `Real`/`Enum`/`Integral`
/// instances. `print (5 :: Natural)` crashed.
#[test]
fn test_tier3_natural_instances_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/natural_instances", Profile::Default);
}

/// `(^)` at types the program gives its own `Num` instance (repeated
/// squaring over the instance's `*`), `Num`'s class default for `(-)`,
/// `fromInteger` at each builtin number, and `(^)` at `Double`/`Float`
/// rounding as GHC's does. Closure IO model only: under the eager model the
/// operator's recorded type is the application's, which does not say the
/// exponent's type.
#[test]
fn test_tier3_user_num_power_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/user_num_power", Profile::Default);
}

/// A local helper with its own constraint (`where sh :: Show b => b ->
/// String`) takes its own dictionary instead of the enclosing function's.
#[test]
fn test_tier3_local_constrained_helper_native() {
    run_native_test("tier3_io/local_constrained_helper", Profile::Default);
}

/// Local functions without signatures, generalized over a number type
/// (`where twice y = y + y`, `sumP = go 0`): each use passes its own type's
/// arithmetic, also with `Num` dictionaries on (spec/BHC-BRIEF-0011).
#[test]
fn test_tier3_local_numeric_helper_native() {
    run_native_test("tier3_io/local_numeric_helper", Profile::Default);
}

/// A user `Traversable` whose `traverse` recurses through a list, at `Maybe`
/// and at lists. Closure IO model only: under the eager model `Applicative`
/// is not dictionary-passed, so `traverse` gets no dictionary.
#[test]
fn test_tier3_user_traversable_rose_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/user_traversable_rose", Profile::Default);
}

/// `join` at lists, `Maybe`, `Either` and IO, with `Control.Monad` imported.
#[test]
fn test_tier2_join_any_monad_native() {
    run_native_test("tier2_functions/join_any_monad", Profile::Default);
}

/// Hand-written `showsPrec` of constrained Show instances under
/// `ScopedTypeVariables`, at element types other than `Int`.
#[test]
fn test_tier3_scoped_show_instance_native() {
    run_native_test("tier3_io/scoped_show_instance", Profile::Default);
}

/// `numerator`/`denominator` at `Integer`, beside a `fromRational` in a tuple.
#[test]
fn test_tier2_rational_integer_parts_native() {
    run_native_test("tier2_functions/rational_integer_parts", Profile::Default);
}

/// base's `ErrorCall msg` pattern, and `handle`/`catch` with a handler at
/// `ErrorCall` passing other exceptions on. Closure IO model only, like the
/// other typed handlers (eager `catch` does not see a pattern handler's type).
#[test]
fn test_tier3_error_call_pattern_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/error_call_pattern", Profile::Default);
}

/// `showEFloat`/`showGFloat`, `printf`'s `%e`/`%g`, `Double` printing.
#[test]
fn test_tier2_float_formats_native() {
    run_native_test("tier2_functions/float_formats", Profile::Default);
}

/// `readMaybe`/`reads` at `Double`, `fromRight`, `realToFrac` of a `Rational`.
#[test]
fn test_tier2_read_conversions_native() {
    run_native_test("tier2_functions/read_conversions", Profile::Default);
}

/// `max`/`min`/`compare`/`maximum` over comparison results (`Bool`).
#[test]
fn test_tier2_bool_ordering_native() {
    run_native_test("tier2_functions/bool_ordering", Profile::Default);
}

/// A hand-written parser's `many`/`some`/`optional` (base's defaults).
#[test]
fn test_tier2_alternative_defaults_native() {
    run_native_test("tier2_functions/alternative_defaults", Profile::Default);
}

/// Local values that refer to each other (`xs = 1 : ys; ys = 2 : xs`).
#[test]
fn test_tier2_local_rec_value_groups_native() {
    run_native_test("tier2_functions/local_rec_value_groups", Profile::Default);
}

/// `Data.Set`'s API (`split`, `lookupLT`, `elemAt`, …); `notMember` negates.
#[test]
fn test_tier2_set_library_native() {
    run_native_test("tier2_functions/set_library", Profile::Default);
}

/// The rest of `Data.Map`'s API (`split`, `insertWithKey`, `mapAccum`, …).
#[test]
fn test_tier2_map_library_native() {
    run_native_test("tier2_functions/map_library", Profile::Default);
}

/// `Data.IntMap` functions as their `Data.Map` namesakes at `Int` keys.
#[test]
fn test_tier2_intmap_library_native() {
    run_native_test("tier2_functions/intmap_library", Profile::Default);
}

/// `Semigroup`/`Monoid (Maybe t)` dictionaries for `Monoid m =>` functions.
#[test]
fn test_tier2_maybe_monoid_dict_native() {
    run_native_test("tier2_functions/maybe_monoid_dict", Profile::Default);
}

/// `import M hiding (T(..))` hides `T`'s field selectors too.
#[test]
fn test_tier2_import_hiding_fields_native() {
    run_native_test("tier2_functions/import_hiding_fields", Profile::Default);
}

/// `Data.Text` functions written as Core (`chunksOf`, `breakOn`, `zip`, …).
#[test]
fn test_tier2_text_library_native() {
    run_native_test("tier2_functions/text_library", Profile::Default);
}

/// `traverse_`/`for_` keep the element type and every element.
#[test]
fn test_tier2_traverse_elements_native() {
    run_native_test("tier2_functions/traverse_elements", Profile::Default);
}

/// `foldr f z` without its container at a user `Foldable`.
#[test]
fn test_tier2_foldr_partial_foldable_native() {
    run_native_test("tier2_functions/foldr_partial_foldable", Profile::Default);
}

/// `<>`/`mconcat`/`mempty` at `Maybe t` use the element's `<>`.
#[test]
fn test_tier2_maybe_semigroup_native() {
    run_native_test("tier2_functions/maybe_semigroup", Profile::Default);
}

/// A hand-written `showsPrec` receives the precedence (`showParen`).
#[test]
fn test_tier2_shows_prec_hand_written_native() {
    run_native_test("tier2_functions/shows_prec_hand_written", Profile::Default);
}

/// Local bindings named like builtins are the local definitions.
#[test]
fn test_tier2_local_shadows_builtin_native() {
    run_native_test("tier2_functions/local_shadows_builtin", Profile::Default);
}

/// `||`/`&&` short-circuit; `and`/`or` over comparison results.
#[test]
fn test_tier2_short_circuit_bool_native() {
    run_native_test("tier2_functions/short_circuit_bool", Profile::Default);
}

/// Backtick operators take base's and the module's fixities.
#[test]
fn test_tier2_backtick_fixity_native() {
    run_native_test("tier2_functions/backtick_fixity", Profile::Default);
}

/// `<*` in Maybe and Either.
#[test]
fn test_tier2_applicative_left_maybe_native() {
    run_native_test("tier2_functions/applicative_left_maybe", Profile::Default);
}

/// `Control.Monad.State`'s `state`, imported under a module-qualified name.
/// Closure IO model only: eager mode keeps its builtin transformers, which
/// have no `state`.
#[test]
fn test_tier2_monad_state_state_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier2_functions/monad_state_state", Profile::Default);
}

/// A multi-parameter class's default method returning through its `Monad`
/// superclass. Closure IO model only: it uses the library `StateT`.
#[test]
fn test_tier2_class_default_return_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier2_functions/class_default_return", Profile::Default);
}

/// `filterM`/`foldM`/`zipWithM`/`replicateM_` in Maybe, Either and lists.
#[test]
fn test_tier2_monadic_helpers_any_monad_native() {
    run_native_test(
        "tier2_functions/monadic_helpers_any_monad",
        Profile::Default,
    );
}

/// `comparing` with a composed or lambda key returning `Down`. Closure IO
/// model only: `Down` is a companion module, which eager mode does not load.
#[test]
fn test_tier2_comparing_down_key_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier2_functions/comparing_down_key", Profile::Default);
}

/// `showParen`/`showString`/`showChar` results typed `String` when printed.
#[test]
fn test_tier2_shows_combinators_typed_native() {
    run_native_test("tier2_functions/shows_combinators_typed", Profile::Default);
}

/// A self-referential list bound by `let`/`where` (`fibs`).
#[test]
fn test_tier2_local_cyclic_list_native() {
    run_native_test("tier2_functions/local_cyclic_list", Profile::Default);
}

/// `toRational` of `Int`/`Integer`/`Double`, `fromRational` to `Double`.
#[test]
fn test_tier2_rational_conversions_native() {
    run_native_test("tier2_functions/rational_conversions", Profile::Default);
}

/// `Word`/`Word64` unsigned: bounds, ordering, division, show, conversions,
/// containers, sections and a polymorphic `Integral` function.
#[test]
fn test_tier2_word64_unsigned_native() {
    run_native_test("tier2_functions/word64_unsigned", Profile::Default);
}

/// Closure IO model only (bundled Data.Proxy): `Proxy` through `Data.Data`.
#[test]
fn test_tier3_data_data_proxy_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/data_data_proxy", Profile::Default);
}

/// A module's own `toList`/`mapM_` are not taken for Foldable's.
#[test]
fn test_tier2_user_to_list_native() {
    run_native_test("tier2_functions/user_to_list", Profile::Default);
}

/// Higher-rank constrained arguments take their dictionaries.
#[test]
fn test_tier2_rank_n_constraints_native() {
    run_native_test("tier2_functions/rank_n_constraints", Profile::Default);
}

/// `-- ^` doc comments between positional constructor fields.
#[test]
fn test_tier2_positional_field_docs_native() {
    run_native_test("tier2_functions/positional_field_docs", Profile::Default);
}

/// A left section of a whole infix expression.
#[test]
fn test_tier2_left_section_expr_native() {
    run_native_test("tier2_functions/left_section_expr", Profile::Default);
}

/// A class method selected by visible type applications.
#[test]
fn test_tier2_type_app_method_native() {
    run_native_test("tier2_functions/type_app_method", Profile::Default);
}

/// An existential constructor whose variable sits inside a field's type,
/// built and matched in a function's arguments.
#[test]
fn test_tier2_existential_field_dict_native() {
    run_native_test("tier2_functions/existential_field_dict", Profile::Default);
}

/// `fromException` is `Just` only at the type a handler for it would catch.
#[test]
fn test_tier3_from_exception_types_native() {
    run_native_test("tier3_io/from_exception_types", Profile::Default);
}

/// Closure IO model only (bundled Control.Exception.Catches): `catches`.
#[test]
fn test_tier3_exception_catches_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/exception_catches", Profile::Default);
}

/// Closure IO model only (bundled GHC.Stack.SrcLoc): `SrcLoc`'s fields.
#[test]
fn test_tier3_srcloc_fields_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/srcloc_fields", Profile::Default);
}

/// `cast`, `gcast` and `gcast1` through `Typeable` dictionaries (#185).
#[test]
fn test_tier3_typeable_cast_native() {
    run_native_test("tier3_io/typeable_cast", Profile::Default);
}

/// Closure IO model only (eager mode has no `Proxy`/`proxy#`): `natVal` and
/// `natVal'` at literals, type families, `KnownNat` constraints and a
/// `KnownNat` superclass over an associated type.
#[test]
fn test_tier3_known_nat_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/known_nat", Profile::Default);
}

/// Closure IO model only (eager mode has no `Proxy`): `typeOf` and `typeRep`
/// render as GHC's `Show TypeRep`, with `Proxy`'s kind argument.
#[test]
fn test_tier3_typeable_rendering_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/typeable_rendering", Profile::Default);
}

/// Empty declarations in an explicit-brace class or instance body.
#[test]
fn test_tier2_brace_empty_decls_native() {
    run_native_test("tier2_functions/brace_empty_decls", Profile::Default);
}

/// Closure IO model only (bundled Data.Ord.Down): `Down` and `getDown`.
#[test]
fn test_tier3_ord_down_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/ord_down", Profile::Default);
}

/// A container module's own `length`, imported with the Prelude's hidden,
/// keeps its own type.
#[test]
fn test_tier3_container_length_import_native() {
    run_native_test("tier3_io/container_length_import", Profile::Default);
}

/// Closure IO model only (GHC.Exts' bundled IsList): an associated type
/// instance with a parenthesized head, and with `type instance`.
#[test]
fn test_tier2_assoc_type_paren_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier2_functions/assoc_type_paren", Profile::Default);
}

/// Closure IO model only (bundled Data.Word.ByteSwap): byteSwap16/32/64.
#[test]
fn test_tier3_word_byteswap_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/word_byteswap", Profile::Default);
}

/// Closure IO model only (bundled companions): WrappedMonad, stimesMonoid.
#[test]
fn test_tier3_wrapped_monad_stimes_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/wrapped_monad_stimes", Profile::Default);
}

/// Data.ByteString's folds.
#[test]
fn test_tier3_bytestring_folds_native() {
    run_native_test("tier3_io/bytestring_folds", Profile::Default);
}

/// Control.Monad's ap, qualified and at the list monad.
#[test]
fn test_tier2_qualified_ap_native() {
    run_native_test("tier2_functions/qualified_ap", Profile::Default);
}

/// mconcat at a type variable takes the Monoid dictionary in scope.
#[test]
fn test_tier2_mconcat_dict_native() {
    run_native_test("tier2_functions/mconcat_dict", Profile::Default);
}

/// A class method with variables of its own is checked at the class's type
/// in an instance.
#[test]
fn test_tier2_instance_method_own_vars_native() {
    run_native_test("tier2_functions/instance_method_own_vars", Profile::Default);
}

/// Closure IO model only (bundled Data.ByteString.Internal.View): the `PS`
/// constructor and pattern.
#[test]
fn test_tier3_bytestring_ps_native() {
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/bytestring_ps", Profile::Default);
}

/// Local names that shadow Prelude and Control.Exception ones (`try`).
#[test]
fn test_tier3_local_shadows_prelude_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/local_shadows_prelude", Profile::Default);
}

/// `fold` at a newtype with its own `foldr`, and Integral-counted repetition.
#[test]
fn test_tier3_foldable_newtype_fold_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/foldable_newtype_fold", Profile::Default);
}

/// `fromException`/`toException` from an `Exception` constraint reach an existential wrapper.
#[test]
fn test_tier3_exception_constraint_cast_native() {
    run_native_test("tier3_io/exception_constraint_cast", Profile::Default);
}

/// `genericTake`/`genericDrop`/`genericIndex`/`genericLength` at any numeric type.
#[test]
fn test_tier3_generic_list_functions_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/generic_list_functions", Profile::Default);
}

/// A pattern binding sees its own `where`.
#[test]
fn test_tier3_patbind_where_native() {
    run_native_test("tier3_io/patbind_where", Profile::Default);
}

/// Data.ByteString.Internal `create`, `createAndTrim`, `mallocByteString`, `unsafeCreate`.
#[test]
fn test_tier3_bytestring_internal_create_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/bytestring_internal_create", Profile::Default);
}

/// Arithmetic of a numeric newtype over another one wraps to the inner type.
#[test]
fn test_tier3_nested_num_newtypes_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/nested_num_newtypes", Profile::Default);
}

/// Integral and conversion methods of nested numeric newtypes.
#[test]
fn test_tier3_nested_num_newtypes_integral_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/nested_num_newtypes_integral", Profile::Default);
}

/// Data.Functor.Reverse folds from the other end.
#[test]
fn test_tier3_functor_reverse_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/functor_reverse", Profile::Default);
}

/// Instance contexts over an applied variable, `Show (f a) => Show (Rv f a)`.
#[test]
fn test_tier3_instance_context_applied_var_native() {
    run_native_test("tier3_io/instance_context_applied_var", Profile::Default);
}

/// `(Monad m, MonadPlus f) =>`: each method takes the dictionary of its own type.
#[test]
fn test_tier3_monad_and_monadplus_vars_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/monad_and_monadplus_vars", Profile::Default);
}

/// A class with a user superclass next to `Monad`, infix method definitions.
#[test]
fn test_tier3_user_superclass_parser_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/user_superclass_parser", Profile::Default);
}

/// `Alternative m =>` combinators at a user parser and at `Maybe`.
#[test]
fn test_tier3_alternative_combinators_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/alternative_combinators", Profile::Default);
}

/// A standalone type family in a class method; class defaults that are superclass methods.
#[test]
fn test_tier3_family_in_method_type_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/family_in_method_type", Profile::Default);
}

/// `>=>`, `mfilter` and `mzero` at a type variable.
#[test]
fn test_tier3_kleisli_monadplus_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/kleisli_monadplus", Profile::Default);
}

/// Two monads, or two applicatives, in one signature.
#[test]
fn test_tier3_two_monads_in_scope_native() {
    run_native_test("tier3_io/two_monads_in_scope", Profile::Default);
}

/// Operators of base and containers keep their fixities.
#[test]
fn test_tier3_base_operator_fixities_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/base_operator_fixities", Profile::Default);
}

/// `(Functor f, Monad m) =>`: `fmap` at `m` goes through `Monad m`.
#[test]
fn test_tier3_functor_and_monad_vars_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/functor_and_monad_vars", Profile::Default);
}

/// A function constrained by `Functor` alone gets its dictionary.
#[test]
fn test_tier3_functor_constraint_dict_native() {
    run_native_test("tier3_io/functor_constraint_dict", Profile::Default);
}

/// Two functor variables, one dictionary each.
#[test]
fn test_tier3_two_functor_vars_native() {
    run_native_test("tier3_io/two_functor_vars", Profile::Default);
}

/// Class defaults written as bare superclass methods.
#[test]
fn test_tier3_class_default_superclass_method_native() {
    run_native_test("tier3_io/class_default_superclass_method", Profile::Default);
}

/// A copy of a function at `Integer` still calls its helper at `Word64`.
#[test]
fn test_tier3_numeric_copy_occurrence_type_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/numeric_copy_occurrence_type", Profile::Default);
}

/// Operator fixities declared in another module, and `module Ops (module Ops)`.
#[test]
fn test_tier2_multimodule_fixities_native() {
    run_native_test("tier2_functions/multimodule_fixities", Profile::Default);
}

/// `%` from Data.Ratio has a `Ratio` result, so `/` on it is exact.
#[test]
fn test_tier3_ratio_arithmetic_native() {
    run_native_test("tier3_io/ratio_arithmetic", Profile::Default);
}

/// `Ratio Int` and functions over `Ratio a`.
#[test]
fn test_tier3_ratio_at_int_native() {
    run_native_test("tier3_io/ratio_at_int", Profile::Default);
}

/// Lazy, bang and list patterns at the start of a top-level definition.
#[test]
fn test_tier3_toplevel_pattern_starts_native() {
    run_native_test("tier3_io/toplevel_pattern_starts", Profile::Default);
}

/// `>=>` passed as a value.
#[test]
fn test_tier3_kleisli_as_value_native() {
    run_native_test("tier3_io/kleisli_as_value", Profile::Default);
}

/// Local functions calling each other at another type than their own.
#[test]
fn test_tier3_local_mutual_polymorphic_native() {
    run_native_test("tier3_io/local_mutual_polymorphic", Profile::Default);
}

/// `pure` passed as a value under an `Alternative` constraint.
#[test]
fn test_tier3_pure_as_value_alternative_native() {
    run_native_test("tier3_io/pure_as_value_alternative", Profile::Default);
}

/// A `do` block's local function whose clauses have guards and a `where`.
#[test]
fn test_tier3_do_let_clause_where_native() {
    run_native_test("tier3_io/do_let_clause_where", Profile::Default);
}

/// Every form of local function in a `do` block's `let`.
#[test]
fn test_tier3_do_let_local_functions_native() {
    run_native_test("tier3_io/do_let_local_functions", Profile::Default);
}

/// Local functions with several clauses in the `where` of a `case` alternative.
#[test]
fn test_tier3_case_alt_where_functions_native() {
    run_native_test("tier3_io/case_alt_where_functions", Profile::Default);
}

/// `L.insert`, `L.union` and `L.\\` stay `Data.List`'s when the bare names are `Data.Set`'s.
#[test]
fn test_tier3_set_and_list_operators_native() {
    run_native_test("tier3_io/set_and_list_operators", Profile::Default);
}

/// `Data.Map.difference`, `intersection` and `intersectionWith` over maps of different value types.
#[test]
fn test_tier3_map_difference_value_types_native() {
    run_native_test("tier3_io/map_difference_value_types", Profile::Default);
}

/// `<|>`, `many` and `optional` under `MonadPlus m =>`, and `optional` at `Maybe` and lists.
#[test]
fn test_tier3_alternative_under_monad_plus_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/alternative_under_monad_plus", Profile::Default);
}

/// `flip`, `uncurry`, `foldl` and others as values, given a composed function.
#[test]
fn test_tier3_builtins_with_composed_functions_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test(
        "tier3_io/builtins_with_composed_functions",
        Profile::Default,
    );
}

/// A permutation parser over existential branches, as parser-combinators writes it.
#[test]
fn test_tier3_existential_permutation_parser_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/existential_permutation_parser", Profile::Default);
}

/// The functions of `Control.Monad` at a hand-written parser.
#[test]
fn test_tier3_monad_functions_at_a_parser_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/monad_functions_at_a_parser", Profile::Default);
}

/// Monad transformers with `pure = T . return . Just` and `fmap = liftM`.
#[test]
fn test_tier3_hand_written_transformers_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/hand_written_transformers", Profile::Default);
}

/// `<*>`, `<*`, `>>=`, `void` … passed as values at `Maybe`, lists, `Either` and pairs.
#[test]
fn test_tier3_functor_operations_as_values_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/functor_operations_as_values", Profile::Default);
}

/// Functions over any functor or monad, at `Either`, functions and pairs.
#[test]
fn test_tier3_either_function_pair_dictionaries_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test(
        "tier3_io/either_function_pair_dictionaries",
        Profile::Default,
    );
}

/// Operator sections, tuple sections and `\case` at different types in one module.
#[test]
fn test_tier3_section_argument_types_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/section_argument_types", Profile::Default);
}

/// Every traversal of `Control.Monad` and `Data.Foldable` in a `Monad m =>` function.
#[test]
fn test_tier3_traversals_over_any_monad_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/traversals_over_any_monad", Profile::Default);
}

/// `foldrM`, `foldlM`, `foldM_`, `mapAndUnzipM`, `when` and `sequenceA_` at several monads.
#[test]
fn test_tier3_monadic_folds_over_containers_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/monadic_folds_over_containers", Profile::Default);
}

/// `foldM` over a `Map`, a `Set` and a `Maybe`.
#[test]
fn test_tier3_fold_m_over_map_and_set_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/fold_m_over_map_and_set", Profile::Default);
}

/// `void`, `join`, `ap` and `liftM` as values over any functor or monad.
#[test]
fn test_tier3_join_and_void_as_values_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/join_and_void_as_values", Profile::Default);
}

/// The combinators of `Control.Arrow` at functions, at `Kleisli` and at a state machine with its own instances.
#[test]
fn test_tier3_control_arrow_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/control_arrow", Profile::Default);
}

/// `Control.Category` at functions and at two instances of the program, folded over any `Foldable`.
#[test]
fn test_tier3_control_category_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/control_category", Profile::Default);
}

/// Instances and functions over `MonadPlus m =>`.
#[test]
fn test_tier3_monad_plus_instance_context_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/monad_plus_instance_context", Profile::Default);
}

/// Which pattern bindings force their right-hand side, with and without bangs.
#[test]
fn test_tier3_bang_and_lazy_pattern_bindings_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/bang_and_lazy_pattern_bindings", Profile::Default);
}

/// Tuples of lists that refer to each other.
#[test]
fn test_tier3_recursive_pattern_bindings_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/recursive_pattern_bindings", Profile::Default);
}

/// List functions leave the rest of the list alone once they have their answer.
#[test]
fn test_tier3_list_functions_stop_early_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/list_functions_stop_early", Profile::Default);
}

/// `zip`, `find`, `span`, `splitAt`, `isPrefixOf` … on lists with an undefined or infinite rest.
#[test]
fn test_tier3_short_circuit_list_functions_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/short_circuit_list_functions", Profile::Default);
}

/// `stimes` defined by instances and by default, with `Int` and `Integer` counts.
#[test]
fn test_tier3_stimes_count_types_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/stimes_count_types", Profile::Default);
}

/// `genericReplicate`, `genericTake` … at a type variable, also in an instance method.
#[test]
fn test_tier3_generic_list_functions_at_variables_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test(
        "tier3_io/generic_list_functions_at_variables",
        Profile::Default,
    );
}

/// The unchecked methods of `GHC.Ix`.
#[test]
fn test_tier3_ghc_ix_unsafe_index_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/ghc_ix_unsafe_index", Profile::Default);
}

/// `traverse`, `mapM`, `for` and `sequence` at `Map` and `IntMap`.
#[test]
fn test_tier3_traversals_of_maps_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/traversals_of_maps", Profile::Default);
}

/// `sequence`, `mapAccumL`, `mapAccumR` and `concatMap` at containers other than lists.
#[test]
fn test_tier3_traversals_of_containers_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/traversals_of_containers", Profile::Default);
}

/// Derived `Read` of operator constructors, in lists and in parentheses.
#[test]
fn test_tier3_derived_read_operators_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/derived_read_operators", Profile::Default);
}

/// Derived `Read` and `Show` of constructors declared infix.
#[test]
fn test_tier3_derived_read_infix_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/derived_read_infix", Profile::Default);
}

/// `Data.List.NonEmpty` with a `NonEmpty` type of its own.
#[test]
fn test_tier3_nonempty_functions_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/nonempty_functions", Profile::Default);
}

/// `Data.Foldable1`, with a hand-written instance.
#[test]
fn test_tier3_foldable1_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/foldable1", Profile::Default);
}

/// A program's own `concatMap` and `fromString`, beside comprehensions over strings.
#[test]
fn test_tier3_own_names_for_builtins_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/own_names_for_builtins", Profile::Default);
}

/// A `foldMap` with two recursive calls.
#[test]
fn test_tier3_foldmap_recursive_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/foldmap_recursive", Profile::Default);
}

/// `mapM`, `for` and `sequence` at `Map`s in `Maybe`, `Either` and `State`.
#[test]
fn test_tier3_traversals_at_monads_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/traversals_at_monads", Profile::Default);
}

/// `++` leaves an unevaluated second list alone.
#[test]
fn test_tier3_append_lazy_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/append_lazy", Profile::Default);
}

/// Lists defined by functions that read them, like `primes`.
#[test]
fn test_tier3_recursive_list_values_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/recursive_list_values", Profile::Default);
}

/// Dictionaries of a class method's own `Show`, `Eq`, `Ord` and `Read` constraints.
#[test]
fn test_tier3_method_own_constraints_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/method_own_constraints", Profile::Default);
}

/// `show` at `Int` beside a `Show b` dictionary.
#[test]
fn test_tier3_show_known_type_beside_variable_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/show_known_type_beside_variable", Profile::Default);
}

/// `show` of a tuple, list or `Maybe` that a class method returns.
#[test]
fn test_tier3_show_compound_method_result_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/show_compound_method_result", Profile::Default);
}

/// `read`, `readMaybe` and `reads` at a type variable and at types containing one.
#[test]
fn test_tier3_read_at_type_variable_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/read_at_type_variable", Profile::Default);
}

/// Derived `Read`/`Show` of an imported type, and an imported class whose
/// methods have constraints of their own and share a builtin's name.
#[test]
fn test_tier2_multimodule_methods_and_read_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test(
        "tier2_functions/multimodule_methods_and_read",
        Profile::Default,
    );
}

/// Record fields named by operators: declared, set, matched, shown and read.
#[test]
fn test_tier3_operator_record_fields_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/operator_record_fields", Profile::Default);
}

/// Constructors that hold a value with its `Show`, `Eq` or `Ord` evidence.
#[test]
fn test_tier3_existential_builtin_classes_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/existential_builtin_classes", Profile::Default);
}

/// GADT constructors with built-in class contexts.
#[test]
fn test_tier3_gadt_builtin_classes_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/gadt_builtin_classes", Profile::Default);
}

/// `cast` from the type a constructor hides.
#[test]
fn test_tier3_existential_typeable_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/existential_typeable", Profile::Default);
}

/// Methods of multi-parameter classes passed as values.
#[test]
fn test_tier3_class_method_as_value_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/class_method_as_value", Profile::Default);
}

/// `mempty` and `<>` through the superclass of a class with a functional dependency.
#[test]
fn test_tier3_fundep_monoid_superclass_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/fundep_monoid_superclass", Profile::Default);
}

/// `show`, `==` and `compare` of compound values through superclass evidence.
#[test]
fn test_tier3_superclass_show_ord_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/superclass_show_ord", Profile::Default);
}

/// `lookup` at a key known only by its `Eq` evidence.
#[test]
fn test_tier3_lookup_at_type_variable_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/lookup_at_type_variable", Profile::Default);
}

/// Lazy `ByteString` values as map keys, compared and shown.
#[test]
fn test_tier3_lazy_bytestring_keys_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/lazy_bytestring_keys", Profile::Default);
}

/// `==`, `compare` and `show` of lazy strings.
#[test]
fn test_tier3_lazy_string_comparison_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/lazy_string_comparison", Profile::Default);
}

/// Ordering operators at strict and lazy `ByteString`.
#[test]
fn test_tier3_bytestring_ordering_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/bytestring_ordering", Profile::Default);
}

/// The bytes of a `ByteString` are `Word8`, and wrap like it.
#[test]
fn test_tier3_bytestring_word8_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/bytestring_word8", Profile::Default);
}

/// The functions of the four `Data.ByteString` modules.
#[test]
fn test_tier3_bytestring_functions_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/bytestring_functions", Profile::Default);
}

/// The functions of `Data.Map`, `Data.Set` and their `Int` versions.
#[test]
fn test_tier3_container_functions_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/container_functions", Profile::Default);
}

/// `readInt` and `readInteger`, with overflow and signs.
#[test]
fn test_tier3_bytestring_read_int_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/bytestring_read_int", Profile::Default);
}

/// Maps and sets whose key type is known only by its `Ord` evidence.
#[test]
fn test_tier3_containers_at_ord_variable_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/containers_at_ord_variable", Profile::Default);
}

/// Each keyed operation of `Data.Map` and `Data.Set` under `Ord k =>`.
#[test]
fn test_tier3_map_operations_at_ord_variable_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/map_operations_at_ord_variable", Profile::Default);
}

/// `mapKeys` joins the keys it makes equal.
#[test]
fn test_tier3_map_keys_function_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/map_keys_function", Profile::Default);
}

/// An `error` a library function does not use is not raised.
#[test]
fn test_tier3_unused_error_arguments_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/unused_error_arguments", Profile::Default);
}

/// Functions with `Foldable t =>` at trees, maps, pairs, `Maybe` and newtypes.
#[test]
fn test_tier3_foldable_evidence_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/foldable_evidence", Profile::Default);
}

/// `mapM_`, `for_`, `traverse_`, `sequence_` and `foldM` over a container known only by its `Foldable` evidence.
#[test]
fn test_tier3_foldable_monadic_traversals_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/foldable_monadic_traversals", Profile::Default);
}

/// The `Data.Foldable` functions under `Foldable t =>`.
#[test]
fn test_tier3_foldable_functions_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/foldable_functions", Profile::Default);
}

/// `Foldable` evidence for an instance that has a context of its own.
#[test]
fn test_tier3_foldable_instance_context_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/foldable_instance_context", Profile::Default);
}

/// `xor` of `Data.Bits` beside the `xor` of `Data.List.NonEmpty`.
#[test]
fn test_tier3_primop_named_like_import_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/primop_named_like_import", Profile::Default);
}

/// `proc` notation over functions: application, `do`, `let`, `if`, `case` and operators between commands.
#[test]
fn test_tier3_arrow_notation_forms_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/arrow_notation_forms", Profile::Default);
}

/// `proc` notation over `Kleisli` and user-defined arrows.
#[test]
fn test_tier3_arrow_notation_arrows_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/arrow_notation_arrows", Profile::Default);
}

/// `.` and `id` of the Prelude inside an instance of `Category`.
#[test]
fn test_tier3_category_instance_prelude_compose_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test(
        "tier3_io/category_instance_prelude_compose",
        Profile::Default,
    );
}

/// Constructors through an alias of `Data.Maybe`, `Data.Ord`, `Data.Bool` and `Prelude`.
#[test]
fn test_tier3_qualified_constructor_aliases_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/qualified_constructor_aliases", Profile::Default);
}

/// Derived `Traversable` over each kind of field.
#[test]
fn test_tier3_traversable_derived_shapes_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/traversable_derived_shapes", Profile::Default);
}

/// Derived `Functor`, `Foldable` and `Traversable` of types with container variables.
#[test]
fn test_tier3_derived_container_variables_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/derived_container_variables", Profile::Default);
}

/// Functions and classes with `Traversable t =>`.
#[test]
fn test_tier3_traversable_evidence_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/traversable_evidence", Profile::Default);
}

/// Instances with two `Functor`, `Applicative` or `Monad` constraints.
#[test]
fn test_tier3_two_functor_contexts_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/two_functor_contexts", Profile::Default);
}

/// `Foldable` functions at an instance with a context.
#[test]
fn test_tier3_foldable_instance_context_uses_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/foldable_instance_context_uses", Profile::Default);
}

/// `traverse` and `mapM` at types whose derived instance is imported.
#[test]
fn test_tier2_multimodule_derived_traversable_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test(
        "tier2_functions/multimodule_derived_traversable",
        Profile::Default,
    );
}

/// Type synonyms with a context (`type Lens s a = forall f. Functor f => …`) in signatures.
#[test]
fn test_tier3_lens_synonyms_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/lens_synonyms", Profile::Default);
}

/// The selector of a field of type `forall a. Show a => a -> String`.
#[test]
fn test_tier3_rank_n_constrained_selector_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/rank_n_constrained_selector", Profile::Default);
}

/// Records with `forall` fields: construction, update, selectors and patterns.
#[test]
fn test_tier3_rank_n_record_fields_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/rank_n_record_fields", Profile::Default);
}

/// Records of polymorphic operations, and numeric lambdas for `forall a. Num a =>` arguments.
#[test]
fn test_tier3_rank_n_operation_records_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/rank_n_operation_records", Profile::Default);
}

/// Functions with a constraint given for a higher-rank argument.
#[test]
fn test_tier3_rank_n_evidence_arguments_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/rank_n_evidence_arguments", Profile::Default);
}

/// A recursive function at a newtype functor, unwrapped: the value, not its thunk.
#[test]
fn test_tier3_newtype_functor_unwrapped_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/newtype_functor_unwrapped", Profile::Default);
}

/// Functions over newtypes that return an argument as it is.
#[test]
fn test_tier3_newtype_returned_thunks_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier3_io/newtype_returned_thunks", Profile::Default);
}

/// A lens library, a class of lenses over it and their use, in three modules.
#[test]
fn test_tier2_multimodule_lens_library_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test("tier2_functions/multimodule_lens_library", Profile::Default);
}

/// The selectors of imported `forall` fields, of a newtype and of a record.
#[test]
fn test_tier2_multimodule_forall_fields_native() {
    // Needs the closure IO model.
    if std::env::var("BHC_IO_MODEL").as_deref() == Ok("eager") {
        return;
    }
    run_native_test(
        "tier2_functions/multimodule_forall_fields",
        Profile::Default,
    );
}
