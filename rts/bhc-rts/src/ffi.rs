//! C ABI entry points for the BHC Runtime System.
//!
//! These functions are called by compiled BHC programs. They provide
//! the interface between generated LLVM code and the Rust runtime.
//!
//! # Calling Convention
//!
//! All functions use the C calling convention and are `no_mangle` to
//! ensure stable symbol names for linking.

use std::ffi::{c_char, c_int, CStr, CString};
use std::ptr;
use std::sync::atomic::{AtomicI64, Ordering};

use crate::{global, init_default, Profile, RuntimeConfig};
use bhc_rts_alloc::object;

/// Abort the process with an RTS error message.
///
/// Used at FFI boundaries where unwinding into C is not an option and
/// continuing with corrupted state would be undefined behavior.
pub(crate) fn rts_abort(msg: &str) -> ! {
    eprintln!("BHC Runtime Error: {msg}");
    // A fatal runtime error names a symptom; the caller chain is what names
    // the cause. `capture()` honours RUST_BACKTRACE, so this costs nothing
    // unless someone asks for it.
    let bt = std::backtrace::Backtrace::capture();
    if bt.status() == std::backtrace::BacktraceStatus::Captured {
        eprintln!("stack backtrace:\n{bt}");
    }
    std::process::exit(1);
}

/// Initialize the BHC runtime system with default configuration.
///
/// This must be called before any other RTS functions.
/// It's safe to call multiple times; subsequent calls are no-ops.
///
/// # Safety
///
/// This function is safe to call from C code.
#[no_mangle]
pub extern "C" fn bhc_init() {
    // Try to initialize; if already initialized, this is a no-op
    let _ = std::panic::catch_unwind(|| {
        init_default();
    });
}

/// Initialize the BHC runtime system with a specific profile.
///
/// # Arguments
///
/// * `profile` - Profile identifier (0=Default, 1=Server, 2=Numeric, 3=Edge)
///
/// # Safety
///
/// This function is safe to call from C code.
#[no_mangle]
pub extern "C" fn bhc_init_with_profile(profile: c_int) {
    let profile = match profile {
        0 => Profile::Default,
        1 => Profile::Server,
        2 => Profile::Numeric,
        3 => Profile::Edge,
        _ => Profile::Default,
    };

    let _ = std::panic::catch_unwind(|| {
        crate::init(RuntimeConfig::for_profile(profile));
    });
}

/// Initialize the BHC runtime with command line arguments.
///
/// This is the standard entry point for compiled BHC programs.
///
/// # Arguments
///
/// * `argc` - Number of command line arguments
/// * `argv` - Array of command line argument strings
///
/// # Safety
///
/// `argv` must be a valid pointer to `argc` null-terminated strings.
#[no_mangle]
pub unsafe extern "C" fn bhc_rts_init(argc: c_int, argv: *const *const c_char) {
    // Parse command line arguments for RTS options
    // For now, just use defaults
    let _ = (argc, argv);
    bhc_init();
    install_internal_error_hook();
}

std::thread_local! {
    /// Whether this thread runs the program: the thread that started the
    /// runtime, and the thread [`crate::stack::bhc_run_main`] runs `main` on.
    static IS_PROGRAM_THREAD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Mark the current thread as one that runs the program, so a panic on it
/// is reported as an internal error.
pub(crate) fn mark_program_thread() {
    IS_PROGRAM_THREAD.with(|p| p.set(true));
}

/// Report a runtime panic on a program thread as one line and a bug
/// report hint, then end with status 1, instead of a Rust panic message,
/// a backtrace of runtime frames and an abort (#99). Such a panic is a bug
/// in bhc: what a Haskell program can cause goes through [`fatal`].
///
/// Panics on other threads (the scheduler's workers, which catch them) keep
/// Rust's handling. A backtrace is still printed when `RUST_BACKTRACE` asks.
fn install_internal_error_hook() {
    static INSTALLED: std::sync::Once = std::sync::Once::new();
    mark_program_thread();
    INSTALLED.call_once(install_hook);
}

fn install_hook() {
    let default = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        if !IS_PROGRAM_THREAD.with(|p| p.get()) {
            default(info);
            return;
        }
        use std::io::Write;
        let _ = std::io::stdout().flush();
        let payload = info.payload();
        let message = payload
            .downcast_ref::<&str>()
            .copied()
            .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
            .unwrap_or("runtime panic");
        let location = info
            .location()
            .map(|l| format!(" ({}:{})", l.file(), l.line()))
            .unwrap_or_default();
        let program = std::env::args().next().unwrap_or_else(|| "bhc".to_string());
        eprintln!(
            "{program}: internal error: {message}{location}\n\
             This is a bug in bhc; please report it at https://github.com/arcanist-sh/bhc/issues"
        );
        let bt = std::backtrace::Backtrace::capture();
        if bt.status() == std::backtrace::BacktraceStatus::Captured {
            eprintln!("stack backtrace:\n{bt}");
        }
        std::process::exit(1);
    }));
}

/// Shutdown the BHC runtime system.
///
/// This should be called after the Haskell program has completed.
/// It flushes buffers, runs finalizers, and releases resources.
///
/// # Safety
///
/// This function is safe to call from C code.
#[no_mangle]
pub extern "C" fn bhc_shutdown() {
    // The global runtime will be shutdown on process exit
    // For explicit shutdown, we could clear the global mutex
    if validate_objects() {
        report_validation();
    }
}

/// Exit the program with the given status code.
///
/// This is called by the generated code when the Haskell main returns.
///
/// # Safety
///
/// This function never returns - it terminates the process.
#[no_mangle]
pub extern "C" fn bhc_exit(status: c_int) -> ! {
    bhc_shutdown();
    std::process::exit(status)
}

/// Force a garbage collection.
///
/// # Safety
///
/// This function is safe to call from C code.
#[no_mangle]
pub extern "C" fn bhc_gc() {
    global().force_gc();
}

/// Allocate memory from the RTS heap.
///
/// # Arguments
///
/// * `size` - Number of bytes to allocate
///
/// # Returns
///
/// Pointer to allocated memory, or null on failure.
///
/// # Safety
///
/// The returned pointer must be freed using `bhc_free` or by GC.
#[no_mangle]
pub extern "C" fn bhc_alloc(size: usize) -> *mut u8 {
    // Pure code reaches no IO step, but it allocates: preempt it here.
    if crate::concurrent::bhc_preempt_requested.load(Ordering::Relaxed) != 0 {
        crate::concurrent::bhc_preempt();
    }
    // The global allocator must not be called with a zero-size layout
    if size == 0 {
        return 8 as *mut u8; // aligned dangling pointer; bhc_free ignores size 0
    }
    // A pointer increment in the thread's chunk, not a `malloc` per object.
    crate::bump::allocate(size)
}

/// Allocate zeroed memory from the RTS heap.
///
/// # Arguments
///
/// * `size` - Number of bytes to allocate
///
/// # Returns
///
/// Pointer to zero-initialized memory, or null on failure.
///
/// # Safety
///
/// The returned pointer must be freed using `bhc_free` or by GC.
#[no_mangle]
pub extern "C" fn bhc_alloc_zeroed(size: usize) -> *mut u8 {
    // The global allocator must not be called with a zero-size layout
    if size == 0 {
        return 8 as *mut u8; // aligned dangling pointer; bhc_free ignores size 0
    }
    let layout = std::alloc::Layout::from_size_align(size, 8).ok();
    match layout {
        Some(layout) => unsafe { std::alloc::alloc_zeroed(layout) },
        None => ptr::null_mut(),
    }
}

/// Free memory allocated by `bhc_alloc`.
///
/// # Arguments
///
/// * `ptr` - Pointer to memory to free
/// * `size` - Size of the allocation (must match the original size)
///
/// # Safety
///
/// `ptr` must have been returned by `bhc_alloc` with the same `size`,
/// or this is undefined behavior.
#[no_mangle]
pub unsafe extern "C" fn bhc_free(ptr: *mut u8, size: usize) {
    // Size-0 "allocations" are dangling sentinels from bhc_alloc; there is
    // nothing to deallocate (and dealloc with a zero-size layout is UB)
    // An object in a bump chunk is not the system allocator's to free; it
    // stays until there is a collector.
    if !ptr.is_null() && size > 0 && !crate::bump::owns(ptr) {
        if let Ok(layout) = std::alloc::Layout::from_size_align(size, 8) {
            unsafe { std::alloc::dealloc(ptr, layout) };
        }
    }
}

/// Print a string to stdout (for debugging).
///
/// # Arguments
///
/// * `s` - Null-terminated C string to print
///
/// # Safety
///
/// `s` must be a valid null-terminated string.
#[no_mangle]
pub unsafe extern "C" fn bhc_print_string(s: *const c_char) {
    if bhc_exception_pending() {
        return;
    }
    if !s.is_null() {
        let cstr = unsafe { CStr::from_ptr(s) };
        if let Ok(str) = cstr.to_str() {
            print!("{}", str);
        }
    }
}

/// Print a string to stdout with newline.
///
/// # Arguments
///
/// * `s` - Null-terminated C string to print
///
/// # Safety
///
/// `s` must be a valid null-terminated string.
#[no_mangle]
pub unsafe extern "C" fn bhc_print_string_ln(s: *const c_char) {
    if bhc_exception_pending() {
        return;
    }
    if !s.is_null() {
        let cstr = unsafe { CStr::from_ptr(s) };
        if let Ok(str) = cstr.to_str() {
            println!("{}", str);
        }
    }
}

/// Print an integer to stdout.
///
/// # Arguments
///
/// * `n` - Integer to print
///
/// # Safety
///
/// This function is safe to call from C code.
#[no_mangle]
pub extern "C" fn bhc_print_int(n: i64) {
    if bhc_exception_pending() {
        return;
    }
    print!("{}", n);
}

/// Print an integer to stdout with newline.
///
/// # Arguments
///
/// * `n` - Integer to print
///
/// # Safety
///
/// This function is safe to call from C code.
#[no_mangle]
pub extern "C" fn bhc_print_int_ln(n: i64) {
    if bhc_exception_pending() {
        return;
    }
    println!("{}", n);
}

/// Print a double to stdout.
///
/// # Arguments
///
/// * `d` - Double to print
///
/// # Safety
///
/// This function is safe to call from C code.
#[no_mangle]
pub extern "C" fn bhc_print_double(d: f64) {
    if bhc_exception_pending() {
        return;
    }
    print!("{}", format_double(d));
}

/// Format an `f32` like Haskell's `show` for a `Float`: the shortest digits
/// that read back as the same `f32`, with `format_double`'s layout rules.
fn format_float(n: f32) -> String {
    if !n.is_finite() || n == 0.0 {
        return format_double(f64::from(n));
    }
    if !(n.abs() >= 0.1 && n.abs() < 1e7) {
        // Scientific notation, from the f32's own shortest digits. Through
        // `format_double` the widened value showed its binary expansion:
        // `1.0e-3 :: Float` was `1.0000000474974513e-3`.
        let s = format!("{n:e}");
        let (mantissa, exponent) = s.split_once('e').unwrap_or((&s, "0"));
        return if mantissa.contains('.') {
            format!("{mantissa}e{exponent}")
        } else {
            format!("{mantissa}.0e{exponent}")
        };
    }
    // Widening to f64 would print the f32's exact binary value
    // (`1.100000023841858`); the f32's own shortest form is what GHC shows.
    let s = format!("{n}");
    if s.contains('.') {
        s
    } else {
        s + ".0"
    }
}

/// The shortest decimal digits of a positive finite `x` and its exponent
/// `e`, with `x = 0.d1 d2 … × 10^e` (Haskell's `floatToDigits 10`).
fn float_to_digits(x: f64) -> (Vec<u8>, i32) {
    if x == 0.0 {
        return (vec![0], 0);
    }
    let s = format!("{x:e}");
    let (mantissa, exp) = s.split_once('e').unwrap_or((&s, "0"));
    let exp: i32 = exp.parse().unwrap_or(0);
    let mut digits: Vec<u8> = mantissa
        .bytes()
        .filter(u8::is_ascii_digit)
        .map(|b| b - b'0')
        .collect();
    while digits.len() > 1 && digits.last() == Some(&0) {
        digits.pop();
    }
    (digits, exp + 1)
}

/// Haskell's `roundTo 10 d is` (GHC.Float): `is` rounded to `d` digits, half
/// to even when the dropped digits are exactly half, with the carry out of
/// the top digit.
fn round_to(d: usize, is: &[u8]) -> (u8, Vec<u8>) {
    fn go(n: usize, even: bool, xs: &[u8]) -> (u8, Vec<u8>) {
        match xs.split_first() {
            None => (0, vec![0; n]),
            Some((&x, rest)) if n == 0 => {
                let exactly_half = x == 5 && even && rest.iter().all(|&r| r == 0);
                (u8::from(x >= 5 && !exactly_half), Vec::new())
            }
            Some((&x, rest)) => {
                let (c, mut ds) = go(n - 1, x.is_multiple_of(2), rest);
                let i = c + x;
                if i == 10 {
                    ds.insert(0, 0);
                    (1, ds)
                } else {
                    ds.insert(0, i);
                    (0, ds)
                }
            }
        }
    }
    let (c, mut ds) = go(d, true, is);
    if c == 1 {
        ds.insert(0, 1);
    }
    (c, ds)
}

/// `Numeric.showFFloat`: fixed-point, never scientific, `decimals` digits
/// after the point (all of the shortest representation when `None`), with
/// GHC's half-up rounding of the decimal digits (`showFFloat (Just 2) 2.675`
/// is `2.68`, where rounding the binary value gives `2.67`).
fn format_ffloat(x: f64, decimals: Option<usize>) -> String {
    if x.is_nan() {
        return "NaN".to_string();
    }
    if x.is_infinite() {
        return if x > 0.0 { "Infinity" } else { "-Infinity" }.to_string();
    }
    if x < 0.0 || (x == 0.0 && x.is_sign_negative()) {
        return format!("-{}", format_ffloat(-x, decimals));
    }
    let digit = |d: &u8| char::from(b'0' + d);
    let (is, e) = float_to_digits(x);
    match decimals {
        None => {
            if e <= 0 {
                let zeros = "0".repeat((-e) as usize);
                format!("0.{zeros}{}", is.iter().map(digit).collect::<String>())
            } else {
                let e = e as usize;
                let mut int: String = is.iter().take(e).map(digit).collect();
                while int.len() < e {
                    int.push('0');
                }
                let frac: String = is.iter().skip(e).map(digit).collect();
                let frac = if frac.is_empty() {
                    "0".to_string()
                } else {
                    frac
                };
                format!("{int}.{frac}")
            }
        }
        Some(dec) => {
            if e >= 0 {
                let e = e as usize;
                let (ei, rounded) = round_to(dec + e, &is);
                let split = e + ei as usize;
                let text: String = rounded.iter().map(digit).collect();
                let (ls, rs) = text.split_at(split.min(text.len()));
                let ls = if ls.is_empty() { "0" } else { ls };
                if rs.is_empty() {
                    ls.to_string()
                } else {
                    format!("{ls}.{rs}")
                }
            } else {
                let mut padded = vec![0; (-e) as usize];
                padded.extend_from_slice(&is);
                let (ei, rounded) = round_to(dec, &padded);
                let ds: Vec<u8> = if ei > 0 {
                    rounded
                } else {
                    let mut v = vec![0];
                    v.extend(rounded);
                    v
                };
                let text: String = ds.iter().map(digit).collect();
                let (d, rest) = text.split_at(1);
                if rest.is_empty() {
                    d.to_string()
                } else {
                    format!("{d}.{rest}")
                }
            }
        }
    }
}

/// `Numeric.showEFloat`: one digit before the point and `decimals` after
/// it (all of the shortest representation when `None`), then `e` and the
/// exponent — GHC's `formatRealFloat FFExponent`, with its rounding.
fn format_efloat(x: f64, decimals: Option<usize>) -> String {
    if x.is_nan() {
        return "NaN".to_string();
    }
    if x.is_infinite() {
        return if x > 0.0 { "Infinity" } else { "-Infinity" }.to_string();
    }
    if x < 0.0 || (x == 0.0 && x.is_sign_negative()) {
        return format!("-{}", format_efloat(-x, decimals));
    }
    let digit = |d: &u8| char::from(b'0' + d);
    let (is, e) = float_to_digits(x);
    let zero = is == [0];
    match decimals {
        None => {
            if zero {
                return "0.0e0".to_string();
            }
            let rest: String = is.iter().skip(1).map(digit).collect();
            let rest = if rest.is_empty() {
                "0".to_string()
            } else {
                rest
            };
            format!("{}.{rest}e{}", digit(&is[0]), e - 1)
        }
        Some(0) => {
            if zero {
                return "0e0".to_string();
            }
            let (ei, rounded) = round_to(1, &is);
            format!("{}e{}", digit(&rounded[0]), e - 1 + i32::from(ei))
        }
        Some(dec) => {
            if zero {
                return format!("0.{}e0", "0".repeat(dec));
            }
            let (ei, mut rounded) = round_to(dec + 1, &is);
            if ei > 0 {
                rounded.pop();
            }
            let rest: String = rounded.iter().skip(1).map(digit).collect();
            format!("{}.{rest}e{}", digit(&rounded[0]), e - 1 + i32::from(ei))
        }
    }
}

/// GHC's `FFGeneric`: the exponent form outside `0.1 <= x < 10^7`, else
/// the fixed one (`printf`'s `%g`, `showGFloat`).
fn format_gfloat(x: f64, decimals: Option<usize>) -> String {
    if !x.is_finite() || x == 0.0 {
        return format_ffloat(x, decimals);
    }
    let (_, e) = float_to_digits(x.abs());
    if !(0..=7).contains(&e) {
        format_efloat(x, decimals)
    } else {
        format_ffloat(x, decimals)
    }
}

/// Prepend `s`'s characters to the BHC list `tail`.
///
/// # Safety
///
/// `tail` must be a BHC list (or a thunk evaluating to one).
unsafe fn chars_onto(s: &str, tail: *mut u8) -> *mut u8 {
    let mut list = tail;
    for c in s.chars().rev() {
        list = unsafe { alloc_cons(object::word_of_char(c as u32), list) };
    }
    list
}

/// `Numeric.showFFloat digits x suffix`: `digits` is a `Maybe Int`.
///
/// # Safety
///
/// `digits` must be a BHC `Maybe Int` (or a thunk evaluating to one) and
/// `suffix` a BHC character list.
#[no_mangle]
pub unsafe extern "C" fn bhc_show_ffloat(digits: *mut u8, x: f64, suffix: *mut u8) -> *mut u8 {
    unsafe {
        let m = bhc_force(digits);
        let decimals = if m.is_null() || object::tag(m) == 0 {
            None
        } else {
            let field = object::int_of(object::field(m, 0));
            Some(field.max(0) as usize)
        };
        chars_onto(&format_ffloat(x, decimals), suffix)
    }
}

/// `Numeric.showEFloat digits x suffix`: `digits` is a `Maybe Int`.
///
/// # Safety
///
/// `digits` must be a BHC `Maybe Int` (or a thunk evaluating to one) and
/// `suffix` a BHC character list.
#[no_mangle]
pub unsafe extern "C" fn bhc_show_efloat(digits: *mut u8, x: f64, suffix: *mut u8) -> *mut u8 {
    unsafe {
        let m = bhc_force(digits);
        let decimals = if m.is_null() || object::tag(m) == 0 {
            None
        } else {
            let field = object::int_of(object::field(m, 0));
            Some(field.max(0) as usize)
        };
        chars_onto(&format_efloat(x, decimals), suffix)
    }
}

/// `Numeric.showGFloat digits x suffix`: `digits` is a `Maybe Int`.
///
/// # Safety
///
/// `digits` must be a BHC `Maybe Int` (or a thunk evaluating to one) and
/// `suffix` a BHC character list.
#[no_mangle]
pub unsafe extern "C" fn bhc_show_gfloat(digits: *mut u8, x: f64, suffix: *mut u8) -> *mut u8 {
    unsafe {
        let m = bhc_force(digits);
        let decimals = if m.is_null() || object::tag(m) == 0 {
            None
        } else {
            let field = object::int_of(object::field(m, 0));
            Some(field.max(0) as usize)
        };
        chars_onto(&format_gfloat(x, decimals), suffix)
    }
}

/// `printf`'s `%e` (`generic` 0) and `%g` (`generic` 1), with `digits`
/// decimals, or the shortest digits when negative (GHC's `printf` formats
/// through `showEFloat`/`formatRealFloat`, not C's `printf`).
///
/// # Safety
///
/// Always safe; `unsafe` only for the list allocation.
#[no_mangle]
pub unsafe extern "C" fn bhc_printf_exp(digits: i64, x: f64, generic: i64) -> *mut u8 {
    let decimals = usize::try_from(digits).ok();
    let text = if generic != 0 {
        format_gfloat(x, decimals)
    } else {
        format_efloat(x, decimals)
    };
    unsafe { chars_onto(&text, alloc_nil()) }
}

/// `printf`'s `%.Nf`: `x` fixed-point with `digits` decimals (GHC's
/// rounding, as `showFFloat`). A negative `digits` is `%f` with no
/// precision, which GHC's `printf` formats with the shortest digits
/// (`showFFloat Nothing`): `3.14159`, not C's `3.141590`.
///
/// # Safety
///
/// Always safe; `unsafe` only for the list allocation.
#[no_mangle]
pub unsafe extern "C" fn bhc_printf_fixed(digits: i64, x: f64) -> *mut u8 {
    let decimals = usize::try_from(digits).ok();
    unsafe { chars_onto(&format_ffloat(x, decimals), alloc_nil()) }
}

/// `printf`'s field width: `text` padded to `width` characters, on the
/// right when `left` is set, else on the left with spaces or (`zero`, for a
/// number) zeros after any sign.
///
/// # Safety
///
/// `text` must be a BHC character list (or a thunk evaluating to one).
#[no_mangle]
pub unsafe extern "C" fn bhc_printf_pad(
    width: i64,
    left: i64,
    zero: i64,
    text: *mut u8,
) -> *mut u8 {
    unsafe {
        let mut chars: Vec<char> = Vec::new();
        let mut list = bhc_force(text);
        while object::tag(list) != 0 {
            let c = object::char_of(object::field(list, 0));
            chars.push(char::from_u32(c).unwrap_or('?'));
            list = bhc_force(object::field(list, 1));
        }
        let s: String = chars.into_iter().collect();
        let len = s.chars().count();
        let width = width.max(0) as usize;
        let padded = if len >= width {
            s
        } else if left != 0 {
            format!("{s}{}", " ".repeat(width - len))
        } else if zero != 0 {
            let (sign, digits) = match s.strip_prefix('-') {
                Some(rest) => ("-", rest.to_string()),
                None => ("", s.clone()),
            };
            format!("{sign}{}{digits}", "0".repeat(width - len))
        } else {
            format!("{}{s}", " ".repeat(width - len))
        };
        chars_onto(&padded, alloc_nil())
    }
}

/// A range of an enumeration's nullary constructors (each a tag box) for
/// `[x ..]`, `[x, y ..]` and `[x, y .. z]`: tags from `from`, stepping by
/// `then - from` (1 without `then`), while they stay within `to`.
///
/// # Safety
///
/// Always safe; `unsafe` only for the list allocation.
#[no_mangle]
pub unsafe extern "C" fn bhc_enum_ctor_range(
    from: i64,
    then: i64,
    has_then: i64,
    to: i64,
) -> *mut u8 {
    let step = if has_then != 0 { then - from } else { 1 };
    let mut tags = Vec::new();
    let mut t = from;
    if step == 0 {
        // `[x, x ..]` repeats `x` forever; give the one element rather than
        // hang building an infinite list eagerly.
        tags.push(t);
    } else {
        while (step > 0 && t <= to) || (step < 0 && t >= to) {
            tags.push(t);
            t += step;
        }
    }
    unsafe {
        let mut list = alloc_nil();
        for &tag in tags.iter().rev() {
            // A nullary constructor is its tag alone.
            let con = object::alloc_con(tag, &[]);
            list = alloc_cons(con, list);
        }
        list
    }
}

/// `Numeric.showHex n suffix` / `showOct`: `radix` is 16 or 8.
///
/// # Safety
///
/// `suffix` must be a BHC character list.
#[no_mangle]
pub unsafe extern "C" fn bhc_show_radix(n: i64, radix: i64, suffix: *mut u8) -> *mut u8 {
    let s = if radix == 8 {
        format!("{n:o}")
    } else {
        format!("{n:x}")
    };
    unsafe { chars_onto(&s, suffix) }
}

/// Format an `f64` the way Haskell's `show` does: whole numbers keep a trailing
/// `.0` (`show 6.0 == "6.0"`), and non-finite values use `Infinity` /
/// `-Infinity` / `NaN`. Shared by `print`/`show` of a `Double`.
fn format_double(n: f64) -> String {
    if n.is_infinite() {
        if n.is_sign_positive() {
            "Infinity".to_string()
        } else {
            "-Infinity".to_string()
        }
    } else if n.is_nan() {
        "NaN".to_string()
    } else if n == 0.0 {
        // Covers -0.0, whose magnitude would otherwise take the scientific
        // branch and render as `0.0e0`.
        if n.is_sign_negative() {
            "-0.0".to_string()
        } else {
            "0.0".to_string()
        }
    } else if n.abs() >= 0.1 && n.abs() < 1e7 {
        // Haskell's `show` for a Double is the SHORTEST decimal that reads back
        // as the same value, fixed-point while the magnitude is in [0.1, 10^7)
        // and scientific outside it. Rust's `{}` is also shortest-round-trip,
        // so it agrees digit for digit; only the trailing `.0` has to be added.
        //
        // This used to be `{n:.6}` — six fractional digits — which silently
        // truncated every Double: `sqrt 2` printed `1.414214` where Haskell
        // says `1.4142135623730951`. The comment justified it as "matching the
        // WASM backend and the conformance fixtures", but the fixtures had been
        // written to match this function, so the two agreed with each other and
        // neither agreed with Haskell. `ghc_differential.py` is what broke the
        // circle.
        let s = format!("{n}");
        if s.contains('.') {
            s
        } else {
            s + ".0"
        }
    } else {
        // Scientific: one digit before the point, and Haskell always writes a
        // fractional part, so `1e-3` becomes `1.0e-3`.
        let s = format!("{n:e}");
        match s.split_once('e') {
            Some((mantissa, exp)) if !mantissa.contains('.') => {
                format!("{mantissa}.0e{exp}")
            }
            _ => s,
        }
    }
}

/// Print a double to stdout with newline.
///
/// # Arguments
///
/// * `d` - Double to print
///
/// # Safety
///
/// This function is safe to call from C code.
#[no_mangle]
pub extern "C" fn bhc_print_double_ln(d: f64) {
    if bhc_exception_pending() {
        return;
    }
    println!("{}", format_double(d));
}

/// Print a single character (without newline).
///
/// # Arguments
///
/// * `c` - Character code to print (as i32)
///
/// # Safety
///
/// This function is safe to call from C code.
#[no_mangle]
pub extern "C" fn bhc_print_char(c: i32) {
    if bhc_exception_pending() {
        return;
    }
    if let Some(ch) = char::from_u32(c as u32) {
        print!("{}", ch);
    }
}

/// Print a boolean value (without newline).
///
/// # Arguments
///
/// * `b` - Boolean value (0 = False, non-zero = True)
///
/// # Safety
///
/// This function is safe to call from C code.
#[no_mangle]
pub extern "C" fn bhc_print_bool(b: i64) {
    if bhc_exception_pending() {
        return;
    }
    if b == 0 {
        print!("False");
    } else {
        print!("True");
    }
}

/// Print a boolean value (with newline).
///
/// # Arguments
///
/// * `b` - Boolean value (0 = False, non-zero = True)
///
/// # Safety
///
/// This function is safe to call from C code.
#[no_mangle]
pub extern "C" fn bhc_print_bool_ln(b: i64) {
    if bhc_exception_pending() {
        return;
    }
    if b == 0 {
        println!("False");
    } else {
        println!("True");
    }
}

/// Runtime panic handler.
///
/// Called when an unrecoverable error occurs.
///
/// # Arguments
///
/// * `msg` - Error message (null-terminated)
///
/// # Safety
///
/// This function never returns.
#[no_mangle]
pub unsafe extern "C" fn bhc_panic(msg: *const c_char) -> ! {
    let message = if msg.is_null() {
        "BHC runtime panic".to_string()
    } else {
        let cstr = unsafe { CStr::from_ptr(msg) };
        cstr.to_str().unwrap_or("BHC runtime panic").to_string()
    };
    fatal(&message)
}

/// End the program with a one-line message and status 1.
///
/// This used to be a Rust `panic!`. A panic cannot unwind out of a function
/// compiled code calls, so the process aborted with status 134 after a
/// backtrace of some thirty runtime frames, and the message was a line
/// somewhere above it (#99). The form here is that of an uncaught Haskell
/// exception: the program's name, then the message.
///
/// A backtrace is still printed when `RUST_BACKTRACE` asks for one.
fn fatal(message: &str) -> ! {
    use std::io::Write;
    // What the program printed so far comes first.
    let _ = std::io::stdout().flush();
    let program = std::env::args().next().unwrap_or_else(|| "bhc".to_string());
    // Code generation's stand-in for a function bhc does not implement.
    let missing = message
        .strip_prefix("stub: ")
        .and_then(|rest| rest.strip_suffix(" not implemented"));
    match missing {
        Some(name) => eprintln!(
            "{program}: `{name}` is not implemented by bhc; \
             the compiler warned about it when this program was built"
        ),
        None => eprintln!("{program}: {message}"),
    }
    let bt = std::backtrace::Backtrace::capture();
    if bt.status() == std::backtrace::BacktraceStatus::Captured {
        eprintln!("stack backtrace:\n{bt}");
    }
    std::process::exit(1);
}

/// Runtime error - same as panic but named for Haskell compatibility.
///
/// # Safety
///
/// The message pointer must be a valid null-terminated C string, or null.
///
/// This function never returns.
#[no_mangle]
pub unsafe extern "C" fn bhc_error(msg: *const c_char) -> ! {
    unsafe { bhc_panic(msg) }
}

/// Check if we're running in debug mode.
///
/// # Returns
///
/// 1 if debug mode is enabled, 0 otherwise.
///
/// # Safety
///
/// This function is safe to call from C code.
#[no_mangle]
pub extern "C" fn bhc_is_debug() -> c_int {
    if global().config().debug_mode {
        1
    } else {
        0
    }
}

/// Get the current profile.
///
/// # Returns
///
/// Profile identifier (0=Default, 1=Server, 2=Numeric, 3=Edge)
///
/// # Safety
///
/// This function is safe to call from C code.
#[no_mangle]
pub extern "C" fn bhc_get_profile() -> c_int {
    match global().config().profile {
        Profile::Default => 0,
        Profile::Server => 1,
        Profile::Numeric => 2,
        Profile::Edge => 3,
        Profile::Realtime => 4,
        Profile::Embedded => 5,
    }
}

// ============================================================================
// Thunk Support
// ============================================================================
//
// Thunks are heap objects representing suspended computations. Their
// layout is in `bhc_rts_alloc::object`.
//
// Thunk evaluation:
//   1. Check the state word
//   2. THUNK: set it to BLACKHOLE, call the code on the captured values,
//      store the value, set it to INDIRECTION
//   3. BLACKHOLE: wait if another thread owns it, else `<<loop>>`
//   4. INDIRECTION: return the stored value
//   5. Anything else is a constructor tag: the object is already a value
// ============================================================================

/// Thunk tag constant: unevaluated thunk
pub const BHC_TAG_THUNK: i64 = object::THUNK;

/// `obj` is a blackhole. Return once it is evaluated if another thread owns
/// it; abort with `<<loop>>` if this thread does, or if it can never finish.
fn wait_for_other_owner(obj: *mut u8, tag: &AtomicI64) {
    let owner = unsafe { object::thunk_owner(obj) };
    let others_evaluate_it = crate::concurrent::forked()
        && owner != crate::concurrent::current_thread()
        && crate::concurrent::wait_for_blackhole(|| {
            tag.load(Ordering::Acquire) == BHC_TAG_BLACKHOLE
        });
    if !others_evaluate_it {
        rts_abort("<<loop>> - circular reference in thunk evaluation");
    }
}

/// Thunk tag constant: blackhole (being evaluated, used to detect cycles)
pub const BHC_TAG_BLACKHOLE: i64 = object::BLACKHOLE;

/// Thunk tag constant: indirection (evaluated thunk, result cached at offset 8)
pub const BHC_TAG_INDIRECTION: i64 = object::INDIRECTION;

/// Force evaluation of a thunk to Weak Head Normal Form (WHNF).
///
/// # Arguments
///
/// * `obj` - Pointer to a heap object (thunk or value)
///
/// # Returns
///
/// Pointer to the evaluated value (same as input if already evaluated)
///
/// # Safety
///
/// `obj` must be a valid pointer to a BHC heap object with proper layout.
/// The tag field (i64 at offset 0) determines the object type.
#[no_mangle]
pub unsafe extern "C" fn bhc_force(obj: *mut u8) -> *mut u8 {
    if obj.is_null() {
        return obj;
    }
    if validate_objects() {
        validate_forced(obj);
    }

    // Debug aid (BHC_TRAP_CODE_OBJ): deliberately SIGSEGV — while the
    // caller's registers are still intact for a crash-probe dump — when the
    // forced object is misaligned, or is a raw CODE address (a function
    // pointer flowing as a value; TEXT-only heuristic: the RTS links near
    // the end of __TEXT, __DATA with its legitimate static CAF cells is
    // above). The Rust panic path would destroy the callee-saved register
    // chain before aborting, which is why this is a raw null read. The env
    // check is cached: reading it per call churns the very registers the
    // trap exists to preserve.
    {
        static TRAP_CODE_OBJ: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let trap = *TRAP_CODE_OBJ.get_or_init(|| std::env::var_os("BHC_TRAP_CODE_OBJ").is_some());
        if trap {
            let here = bhc_force as *const () as usize;
            let o = obj as usize;
            if o & 7 != 0 {
                // Report before trapping: a misaligned forcee is usually a raw
                // instruction address, and printing `bhc_force`'s own runtime
                // address alongside it gives the ASLR slide, which is what
                // turns the value into a symbol (`nm` address + slide).
                // `rts_abort` backtraces under RUST_BACKTRACE, and because it
                // is called from here the trace walks the GENERATED frames —
                // which is what names the Haskell function at fault.
                rts_abort(&format!(
                    "force: MISALIGNED object {o:#x} (bhc_force at {here:#x}); \
                     it is most likely a raw instruction address"
                ));
            }
            if o > here.saturating_sub(0x200_0000) && o < here + 0x40_0000 {
                rts_abort(&format!(
                    "force: CODE ADDRESS {o:#x} (bhc_force at {here:#x}); \
                     a function pointer is flowing as a value"
                ));
            }
        }
    }

    // Tag and result-slot accesses are atomic: if a thunk is ever shared
    // across tasks, plain loads/stores on these words would be a data race
    // (UB), and a torn update could dispatch on a garbage tag.
    let tag_atomic = unsafe { object::state(obj) };
    let mut tag = tag_atomic.load(Ordering::Acquire);

    // Another thread is evaluating this thunk (it was preempted in the
    // middle): wait until it is done. Blackholed by this thread, or with no
    // thread left to finish it, it is a `<<loop>>`.
    if tag == BHC_TAG_BLACKHOLE {
        wait_for_other_owner(obj, tag_atomic);
        tag = tag_atomic.load(Ordering::Acquire);
    }

    // Check for indirection (previously evaluated thunk) — must check before tag >= 0
    if tag == BHC_TAG_INDIRECTION {
        // Return the cached result (published with Release below)
        return unsafe { object::thunk_slot(obj) }.load(Ordering::Acquire);
    }

    if tag >= 0 {
        // Already evaluated (ADT or value), return as-is
        return obj;
    }

    if tag == BHC_TAG_BLACKHOLE {
        // Circular reference detected
        rts_abort("<<loop>> - circular reference in thunk evaluation");
    }

    if tag == BHC_TAG_THUNK {
        // Claim the thunk: only the thread that wins the CAS evaluates it
        if tag_atomic
            .compare_exchange(
                BHC_TAG_THUNK,
                BHC_TAG_BLACKHOLE,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_err()
        {
            // Lost the race: only one thread runs at a time, so it was not
            // lost to a parallel forcing.
            rts_abort("<<loop>> - circular reference in thunk evaluation");
        }

        // Record the owner, which a thread that meets the blackhole checks.
        // The word held the environment size, which nothing reads.
        unsafe { object::set_thunk_owner(obj, crate::concurrent::current_thread()) };

        // The code, and the captured values it runs over. We own the thunk
        // after winning the CAS, so nothing else writes the slot.
        let result_slot = unsafe { object::thunk_slot(obj) };
        let eval_fn_ptr = result_slot.load(Ordering::Relaxed).cast_const();
        let env_ptr = unsafe { object::thunk_env(obj) };

        // A thunk tag with no eval function is not a thunk: something built
        // an object whose first word happens to equal the thunk tag, and
        // jumping through word 1 lands at address 0. Name it instead.
        if eval_fn_ptr.is_null() {
            let w2 = unsafe { object::thunk_owner(obj) };
            rts_abort(&format!(
                "force: the object at {obj:p} is tagged as a thunk but has no eval \
                 function (word2={w2:#x}); it is most likely not a thunk"
            ));
        }

        // The eval function has signature: fn(env: *mut u8) -> *mut u8
        // It takes the environment array and returns the evaluated value
        let eval_fn: extern "C" fn(*mut u8) -> *mut u8 =
            unsafe { std::mem::transmute(eval_fn_ptr) };

        // Call the evaluation function with the environment
        let result = eval_fn(env_ptr);

        // BHC_DBG_FORCETEXT: a thunk that evaluates to a `Text` is the shape that reaches parsec's continuation
        // slot and crashes when called as a function. Print the thunk's
        // eval-fn address so it can be slide-symbolised to the Haskell binding
        // that BUILT the thunk — the continuation caller the crash backtrace
        // cannot reach (CPS unwinds the stack).
        if force_text_dbg()
            && !result.is_null()
            && (result as usize).is_multiple_of(8)
            && unsafe { object::tag(result) } == object::BYTES
        {
            let here = bhc_force as *const () as usize;
            eprintln!(
                "FORCETEXT thunk={obj:p} eval_fn={eval_fn_ptr:p} -> Text {result:p};                      bhc_force at {here:#x}"
            );
        }

        // Publish the result, then the INDIRECTION tag (both Release so a
        // reader that Acquire-loads the tag sees the result pointer)
        result_slot.store(result, Ordering::Release);
        tag_atomic.store(BHC_TAG_INDIRECTION, Ordering::Release);

        // TEMP DEBUG (BHC_TRAP_CODE_OBJ): a thunk that EVALUATES to a code
        // address — the eval fn identifies which expression yields a raw
        // function pointer as a value.
        {
            static TRAP2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            if *TRAP2.get_or_init(|| std::env::var_os("BHC_TRAP_CODE_OBJ").is_some()) {
                let here = bhc_force as *const () as usize;
                let r = result as usize;
                if r > here.saturating_sub(0x200_0000) && r < here + 0x40_0000 {
                    eprintln!(
                        "BHC_TRAP_CODE_OBJ: thunk {obj:?} eval_fn {eval_fn_ptr:?} -> code addr {r:#x} (bhc_force at {here:#x})"
                    );
                    unsafe { std::ptr::null::<u64>().read_volatile() };
                }
            }
        }

        return result;
    }

    // Unknown tag - return as-is
    obj
}

/// Check if an object is a thunk that needs forcing.
///
/// # Arguments
///
/// * `obj` - Pointer to a heap object
///
/// # Returns
///
/// 1 if the object is an unevaluated thunk, 0 otherwise
///
/// # Safety
///
/// `obj` must be a valid pointer to a BHC heap object.
#[no_mangle]
pub unsafe extern "C" fn bhc_is_thunk(obj: *const u8) -> c_int {
    if obj.is_null() {
        return 0;
    }

    let tag = unsafe { object::tag(obj) };
    if tag == BHC_TAG_THUNK {
        1
    } else {
        0
    }
}

// ============================================================================
// Runtime partial application (PAP)
// ============================================================================
//
// Codegen's `apply_closure_values` calls `bhc_pap_create_<k>` when a closure
// receives `k` arguments but its recorded physical arity `A` is larger.
// Calling the lifted function anyway would leave the missing argument
// registers as whatever garbage they held — pandoc's parsec error
// continuations captured a code address as a ParseError this way. The PAP is
// itself an ordinary closure:
//
//   [0]  fn ptr = RESUME[A - k]     (physical arity A - k)
//   [8]  arity  = A - k
//   [16] env[0] = the original closure
//   [24] env[1] = k
//   [32] env[2..] = the k captured argument words
//
// A later application of exactly `A - k` args (the apply switch's default
// branch) calls the resume, which reassembles one saturated call of the
// original closure. Fewer args pap the PAP again (env[0] chains); more args
// take the split path — resume with `A - k`, then apply the rest to the
// result.

/// Issue one call of `closure`'s function pointer with `args` value
/// arguments (plus the closure itself as the leading env parameter).
///
/// # Safety
///
/// `closure` must be a valid closure whose first word is a function taking
/// `args.len()` pointer arguments after the env pointer.
/// Whether `BHC_DBG_PAP` tracing is on.
///
/// Cached: `pap_call_closure` is on the hot path of every partial application,
/// and reading the environment there would allocate on each call.
/// `BHC_VALIDATE_OBJECTS`: check that everything `bhc_force` is handed is a
/// heap object, and say at exit what was not.
fn validate_objects() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| std::env::var_os("BHC_VALIDATE_OBJECTS").is_some())
}

/// What `BHC_VALIDATE_OBJECTS` has seen forced.
struct Validation {
    /// Heap objects: word 0 is a tag, a thunk state or a kind.
    objects: u64,
    /// Words that cannot be the address of an object: a scalar in a value
    /// word (#94).
    scalars: u64,
    /// Addresses whose word 0 is none of those, with a count per value of
    /// that word.
    unknown: u64,
    unknown_words: std::collections::BTreeMap<i64, u64>,
}

static VALIDATION: std::sync::Mutex<Validation> = std::sync::Mutex::new(Validation {
    objects: 0,
    scalars: 0,
    unknown: 0,
    unknown_words: std::collections::BTreeMap::new(),
});

/// Classify a value handed to `bhc_force`.
fn validate_forced(obj: *mut u8) {
    let address = obj as usize;
    let mut seen = VALIDATION.lock().unwrap_or_else(|e| e.into_inner());
    // Below the first page, or not word-aligned: not an object's address.
    if address < 0x1_0000 || !address.is_multiple_of(object::WORD) {
        seen.scalars += 1;
        return;
    }
    // SAFETY: `bhc_force` reads this word of whatever it is given.
    let word = unsafe { object::tag(obj) };
    if object::is_first_word(word) {
        seen.objects += 1;
    } else {
        seen.unknown += 1;
        *seen.unknown_words.entry(word).or_insert(0) += 1;
    }
}

/// Print what `BHC_VALIDATE_OBJECTS` saw.
fn report_validation() {
    let seen = VALIDATION.lock().unwrap_or_else(|e| e.into_inner());
    eprintln!(
        "BHC_VALIDATE_OBJECTS: forced {} heap objects, {} scalars, {} objects with an unknown first word",
        seen.objects, seen.scalars, seen.unknown
    );
    let mut words: Vec<(&i64, &u64)> = seen.unknown_words.iter().collect();
    words.sort_by(|a, b| b.1.cmp(a.1));
    for (word, count) in words.into_iter().take(10) {
        eprintln!("  first word {word:#x}: {count}");
    }
}

fn force_text_dbg() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| std::env::var_os("BHC_DBG_FORCETEXT").is_some())
}

fn pap_dbg() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| std::env::var_os("BHC_DBG_PAP").is_some())
}

unsafe fn pap_call_closure(closure: *mut u8, args: &[*mut u8]) -> *mut u8 {
    let fn_ptr = unsafe { object::closure_code(closure) };
    // BHC_DBG_PAP: the saturated call jumps through the closure's first word.
    // When that word is not a function pointer the jump lands somewhere
    // arbitrary and the crash report names only the caller, so print the
    // closure, the target and the arity before committing to the jump.
    // `pap_call_closure` is a TEXT address, so the gap between it and the
    // target is what distinguishes "plausible code" from "data read as code".
    if pap_dbg() {
        let here = pap_call_closure as *const () as usize;
        let t = fn_ptr as usize;
        let plausible = t != 0
            && t.is_multiple_of(4)
            && t > here.saturating_sub(0x400_0000)
            && t < here + 0x400_0000;
        let arity = unsafe { object::closure_arity(closure) };
        let argdesc: Vec<String> = args
            .iter()
            .map(|a| {
                let v = *a as usize;
                // A plausible heap object is 8-aligned and non-null; anything
                // else passed where a value belongs is what corrupts the callee.
                if v == 0 {
                    "null".to_string()
                } else if !v.is_multiple_of(8) {
                    format!("{v:#x}!misaligned")
                } else {
                    format!("{v:#x}")
                }
            })
            .collect();
        eprintln!(
            "PAP call closure={closure:p} fn={fn_ptr:p} arity={arity} nargs={}              slide_base={here:#x} args=[{}] {}",
            args.len(),
            argdesc.join(", "),
            if plausible { "" } else { "<-- NOT A CODE ADDRESS" }
        );
    }
    let c = closure;
    let a = args;
    macro_rules! arg_ty {
        ($idx:expr) => { *mut u8 };
    }
    macro_rules! call {
        ($($idx:expr),*) => {{
            let f: unsafe extern "C" fn(*mut u8 $(, arg_ty!($idx))*) -> *mut u8 =
                unsafe { std::mem::transmute(fn_ptr) };
            #[allow(unused_unsafe)]
            unsafe { f(c $(, a[$idx])*) }
        }};
    }
    match args.len() {
        0 => call!(),
        1 => call!(0),
        2 => call!(0, 1),
        3 => call!(0, 1, 2),
        4 => call!(0, 1, 2, 3),
        5 => call!(0, 1, 2, 3, 4),
        6 => call!(0, 1, 2, 3, 4, 5),
        7 => call!(0, 1, 2, 3, 4, 5, 6),
        8 => call!(0, 1, 2, 3, 4, 5, 6, 7),
        9 => call!(0, 1, 2, 3, 4, 5, 6, 7, 8),
        10 => call!(0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
        11 => call!(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10),
        12 => call!(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11),
        n => rts_abort(&format!("PAP: saturated call of {n} args unsupported")),
    }
}

/// A two-argument closure applied to both its arguments, whether its code
/// takes them together or one at a time.
///
/// # Safety
///
/// `closure` must be a function of two arguments, or a thunk of one.
pub(crate) unsafe fn apply_closure_2(closure: *mut u8, a: *mut u8, b: *mut u8) -> *mut u8 {
    // SAFETY: the caller guarantees a function value; a one-argument code
    // answers with the function of the second argument.
    unsafe {
        let closure = bhc_force(closure);
        if object::closure_arity(closure) == 1 {
            let rest = bhc_force(pap_call_closure(closure, &[a]));
            pap_call_closure(rest, &[b])
        } else {
            pap_call_closure(closure, &[a, b])
        }
    }
}

/// Shared body of the resume functions: read the captured callee + args from
/// the PAP env and issue the saturated call with the new args appended.
///
/// # Safety
///
/// `pap` must be a PAP built by `pap_create`.
unsafe fn pap_resume(pap: *mut u8, new_args: &[*mut u8]) -> *mut u8 {
    // A partial application captures its callee, the number of arguments
    // held, and those arguments.
    let callee = unsafe { object::closure_captured(pap, 0) };
    let k = unsafe { object::closure_captured(pap, 1) } as usize;
    let mut args: Vec<*mut u8> = Vec::with_capacity(k + new_args.len());
    for i in 0..k {
        args.push(unsafe { object::closure_captured(pap, 2 + i) });
    }
    args.extend_from_slice(new_args);
    unsafe { pap_call_closure(callee, &args) }
}

macro_rules! pap_resume_fns {
    ($(($name:ident, $($arg:ident),*)),* $(,)?) => {
        $(
            unsafe extern "C" fn $name(pap: *mut u8 $(, $arg: *mut u8)*) -> *mut u8 {
                unsafe { pap_resume(pap, &[$($arg),*]) }
            }
        )*
    };
}

pap_resume_fns!(
    (pap_resume_1, b1),
    (pap_resume_2, b1, b2),
    (pap_resume_3, b1, b2, b3),
    (pap_resume_4, b1, b2, b3, b4),
    (pap_resume_5, b1, b2, b3, b4, b5),
    (pap_resume_6, b1, b2, b3, b4, b5, b6),
    (pap_resume_7, b1, b2, b3, b4, b5, b6, b7),
);

/// Largest number of still-missing arguments a PAP can represent, i.e. the
/// highest arity in `pap_resume_fns!` below.
const MAX_PAP_REMAINING: usize = 7;

/// Resume function for a PAP with `m` remaining arguments (1-indexed).
fn pap_resume_table(m: usize) -> *const u8 {
    match m {
        1 => pap_resume_1 as *const u8,
        2 => pap_resume_2 as *const u8,
        3 => pap_resume_3 as *const u8,
        4 => pap_resume_4 as *const u8,
        5 => pap_resume_5 as *const u8,
        6 => pap_resume_6 as *const u8,
        7 => pap_resume_7 as *const u8,
        _ => rts_abort(&format!("PAP: {m} remaining args unsupported")),
    }
}

/// Shared body of the create entry points.
///
/// # Safety
///
/// `closure` must be a valid closure with its physical arity in word 1,
/// strictly greater than `args.len()`.
/// Report an object that reached a monadic bind where an action belongs.
///
/// A transformer's bind calls its action through the code pointer in word 0,
/// so a value that is not a closure — an ADT with tag 0, say — jumps to
/// whatever that word holds, usually address 0. Naming the object and its
/// first words, with a backtrace when `RUST_BACKTRACE` asks, is the
/// difference between a bare SIGSEGV and knowing which action was wrong.
///
/// # Safety
/// `site` must be a NUL-terminated string. `obj` is only dereferenced when it
/// is non-null and aligned.
#[no_mangle]
pub unsafe extern "C" fn bhc_bad_action(obj: *const u8, site: *const c_char) -> ! {
    let where_ = if site.is_null() {
        "<unknown>".to_string()
    } else {
        unsafe { CStr::from_ptr(site) }
            .to_string_lossy()
            .into_owned()
    };
    let mut detail = String::new();
    if !obj.is_null() && (obj as usize).is_multiple_of(8) && (obj as usize) > 0xffff {
        let words: Vec<String> = (0..6)
            .map(|i| {
                let w = unsafe { *(obj.add(i * 8) as *const usize) };
                format!("{w:#x}")
            })
            .collect();
        detail = format!(" words=[{}]", words.join(", "));
    }
    rts_abort(&format!(
        "{where_}: the action at {obj:p} is not a closure{detail}"
    ));
}

unsafe fn pap_create(closure: *mut u8, args: &[*mut u8]) -> *mut u8 {
    let arity = unsafe { object::closure_arity(closure) };
    let k = args.len();
    // A wild `arity` means `closure` is not a closure: codegen under-applied
    // something that has no arity word, and word 1 is whatever that object
    // happens to store. Reporting only the derived `m` (as this used to) sends
    // you looking for a 50-billion-argument function. Report the object.
    if arity < k || arity - k > MAX_PAP_REMAINING {
        let code = unsafe { object::closure_code(closure) } as usize;
        rts_abort(&format!(
            "PAP: applied {k} arg(s) to an object at {closure:p} whose arity word reads {arity} \
             (word0={code:#x}); it is most likely not a closure"
        ));
    }
    let m = arity - k;
    if pap_dbg() {
        let bad: Vec<String> = args
            .iter()
            .enumerate()
            .filter(|(_, a)| !(**a as usize).is_multiple_of(8) && !(*a).is_null())
            .map(|(i, a)| format!("arg{i}={:#x}", *a as usize))
            .collect();
        let cfn = unsafe { object::closure_code(closure) };
        if !bad.is_empty() {
            // Name the generated function that built this PAP. The captured
            // argument is what later reaches a slot expecting a heap object,
            // and the crash happens far from here, so the creation site is the
            // only place the culprit is still on the stack.
            eprintln!(
                "PAP create BACKTRACE:\n{}",
                std::backtrace::Backtrace::force_capture()
            );
        }
        eprintln!(
            "PAP create closure={closure:p} fn={cfn:p} arity={arity} k={k} m={m}{}",
            if bad.is_empty() {
                String::new()
            } else {
                format!("  MISALIGNED CAPTURED: {}", bad.join(", "))
            }
        );
    }
    // A closure taking the `m` missing arguments, over the callee, the
    // number of arguments held, and those arguments.
    let pap = bhc_alloc(object::closure_size(2 + k));
    // SAFETY: `pap` has room for the two fixed captures and `k` arguments.
    unsafe {
        object::init_closure(pap, pap_resume_table(m), m, &[closure, k as *mut u8]);
        for (i, a) in args.iter().enumerate() {
            object::set_closure_captured(pap, 2 + i, *a);
        }
    }
    pap
}

macro_rules! pap_create_fns {
    ($(($name:ident, $($arg:ident),*)),* $(,)?) => {
        $(
            /// Build a PAP for an under-applied closure (see module comment).
            ///
            /// # Safety
            ///
            /// `closure` must be a valid closure whose recorded arity exceeds
            /// the number of arguments passed here.
            #[no_mangle]
            pub unsafe extern "C" fn $name(closure: *mut u8 $(, $arg: *mut u8)*) -> *mut u8 {
                unsafe { pap_create(closure, &[$($arg),*]) }
            }
        )*
    };
}

pap_create_fns!(
    (bhc_pap_create_1, a1),
    (bhc_pap_create_2, a1, a2),
    (bhc_pap_create_3, a1, a2, a3),
    (bhc_pap_create_4, a1, a2, a3, a4),
    (bhc_pap_create_5, a1, a2, a3, a4, a5),
    (bhc_pap_create_6, a1, a2, a3, a4, a5, a6),
);

// ============================================================================
// Primitive Operations for Haskell Type Classes
// ============================================================================
//
// These functions implement the primitive operations used by Haskell
// type class instances (Eq, Ord, Num, etc.) for basic types.
//
// Conventions:
// - Bool: i32 where 0 = False, 1 = True
// - Ordering: i32 where -1 = LT, 0 = EQ, 1 = GT
// - Int: i64 (64-bit signed integer)
// - Integer: i64 (simplified, should be arbitrary precision)
// - Float: f32
// - Double: f64
// - Char: u32 (Unicode code point)
// ============================================================================

// ----------------------------------------------------------------------------
// Int Primitives
// ----------------------------------------------------------------------------

/// Int equality
#[no_mangle]
pub extern "C" fn bhc_eq_int(a: i64, b: i64) -> i32 {
    if a == b {
        1
    } else {
        0
    }
}

/// Int comparison (returns Ordering: -1=LT, 0=EQ, 1=GT)
#[no_mangle]
pub extern "C" fn bhc_compare_int(a: i64, b: i64) -> i32 {
    match a.cmp(&b) {
        std::cmp::Ordering::Less => -1,
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Greater => 1,
    }
}

/// Int less than
#[no_mangle]
pub extern "C" fn bhc_lt_int(a: i64, b: i64) -> i32 {
    if a < b {
        1
    } else {
        0
    }
}

/// Int less than or equal
#[no_mangle]
pub extern "C" fn bhc_le_int(a: i64, b: i64) -> i32 {
    if a <= b {
        1
    } else {
        0
    }
}

/// Int greater than
#[no_mangle]
pub extern "C" fn bhc_gt_int(a: i64, b: i64) -> i32 {
    if a > b {
        1
    } else {
        0
    }
}

/// Int greater than or equal
#[no_mangle]
pub extern "C" fn bhc_ge_int(a: i64, b: i64) -> i32 {
    if a >= b {
        1
    } else {
        0
    }
}

/// Int addition
#[no_mangle]
pub extern "C" fn bhc_add_int(a: i64, b: i64) -> i64 {
    a.wrapping_add(b)
}

/// Int subtraction
#[no_mangle]
pub extern "C" fn bhc_sub_int(a: i64, b: i64) -> i64 {
    a.wrapping_sub(b)
}

/// Int multiplication
#[no_mangle]
pub extern "C" fn bhc_mul_int(a: i64, b: i64) -> i64 {
    a.wrapping_mul(b)
}

/// Int negation
#[no_mangle]
pub extern "C" fn bhc_negate_int(a: i64) -> i64 {
    a.wrapping_neg()
}

/// Int quotient (truncated toward zero)
#[no_mangle]
pub extern "C" fn bhc_quot_int(a: i64, b: i64) -> i64 {
    if b == 0 {
        throw_arith("divide by zero");
        return 0;
    }
    a / b
}

/// Int remainder (truncated toward zero)
#[no_mangle]
pub extern "C" fn bhc_rem_int(a: i64, b: i64) -> i64 {
    if b == 0 {
        throw_arith("divide by zero");
        return 0;
    }
    a % b
}

/// Int division (rounded toward negative infinity)
#[no_mangle]
pub extern "C" fn bhc_div_int(a: i64, b: i64) -> i64 {
    if b == 0 {
        throw_arith("divide by zero");
        return 0;
    }
    let (quotient, remainder) = (a.wrapping_div(b), a.wrapping_rem(b));
    if remainder != 0 && (remainder ^ b) < 0 {
        quotient - 1
    } else {
        quotient
    }
}

/// Int modulus, with the sign of the divisor
#[no_mangle]
pub extern "C" fn bhc_mod_int(a: i64, b: i64) -> i64 {
    if b == 0 {
        throw_arith("divide by zero");
        return 0;
    }
    let remainder = a.wrapping_rem(b);
    if remainder != 0 && (remainder ^ b) < 0 {
        remainder + b
    } else {
        remainder
    }
}

/// Minimum Int value
#[no_mangle]
pub extern "C" fn bhc_min_int() -> i64 {
    i64::MIN
}

/// Maximum Int value
#[no_mangle]
pub extern "C" fn bhc_max_int() -> i64 {
    i64::MAX
}

/// Int to Integer (for now, just returns the same value)
#[no_mangle]
pub extern "C" fn bhc_int_to_integer(a: i64) -> i64 {
    a
}

/// Integer to Int (for now, just returns the same value)
#[no_mangle]
pub extern "C" fn bhc_integer_to_int(a: i64) -> i64 {
    a
}

/// GCD (Euclidean algorithm)
#[no_mangle]
pub extern "C" fn bhc_gcd(a: i64, b: i64) -> i64 {
    let mut x = a.abs();
    let mut y = b.abs();
    while y != 0 {
        let t = y;
        y = x % y;
        x = t;
    }
    x
}

/// LCM
#[no_mangle]
pub extern "C" fn bhc_lcm(a: i64, b: i64) -> i64 {
    if a == 0 || b == 0 {
        0
    } else {
        (a / bhc_gcd(a, b) * b).abs()
    }
}

// ============================================================
// Rational arithmetic (heap-allocated: tag(i64) + numerator(i64) + denominator(i64) = 24 bytes)
// ============================================================

/// Allocate a normalized Rational value on the heap.
/// Ensures denominator > 0 and gcd(|num|, denom) == 1.
fn rational_make_normalized(num: i64, denom: i64) -> *mut u8 {
    if denom == 0 {
        panic!("Rational: zero denominator");
    }
    let (n, d) = if denom < 0 {
        (-num, -denom)
    } else {
        (num, denom)
    };
    let g = bhc_gcd(n.abs(), d);
    let n = n / g;
    let d = d / g;
    // SAFETY: both fields are scalars held in the word, never dereferenced.
    unsafe { object::alloc_con(0, &[n as usize as *mut u8, d as usize as *mut u8]) }
}

/// Construct a Rational from numerator and denominator, normalizing via GCD.
#[no_mangle]
pub extern "C" fn bhc_rational_make(num: i64, denom: i64) -> *mut u8 {
    if denom == 0 {
        throw_arith("Ratio has zero denominator");
        return rational_make_normalized(0, 1);
    }
    rational_make_normalized(num, denom)
}

/// Read a Rational's (numerator, denominator), aborting on null.
///
/// A null pointer here means the generated code is broken; dereferencing
/// it would be UB, so abort with a diagnostic instead.
fn rational_parts(r: *const u8) -> (i64, i64) {
    if r.is_null() {
        rts_abort("Rational operation on null pointer");
    }
    // An operand can be a thunk (`go (n - 1) (acc + 1 / n)`).
    let r = unsafe { bhc_force(r.cast_mut()) };
    unsafe { (object::field(r, 0) as i64, object::field(r, 1) as i64) }
}

/// Extract numerator from a Rational.
///
/// # Safety
///
/// `r` must be a valid pointer to a Rational heap object created by
/// `bhc_rational_make` (null is tolerated and aborts with a diagnostic).
#[no_mangle]
pub unsafe extern "C" fn bhc_rational_numerator(r: *mut u8) -> i64 {
    rational_parts(r).0
}

/// Extract denominator from a Rational.
///
/// # Safety
///
/// `r` must be a valid pointer to a Rational heap object created by
/// `bhc_rational_make` (null is tolerated and aborts with a diagnostic).
#[no_mangle]
pub unsafe extern "C" fn bhc_rational_denominator(r: *mut u8) -> i64 {
    rational_parts(r).1
}

/// Rational addition: a/b + c/d = (a*d + b*c) / (b*d)
#[no_mangle]
pub extern "C" fn bhc_rational_add(a: *mut u8, b: *mut u8) -> *mut u8 {
    let (an, ad) = rational_parts(a);
    let (bn, bd) = rational_parts(b);
    rational_make_normalized(an * bd + bn * ad, ad * bd)
}

/// Rational subtraction: a/b - c/d = (a*d - b*c) / (b*d)
#[no_mangle]
pub extern "C" fn bhc_rational_sub(a: *mut u8, b: *mut u8) -> *mut u8 {
    let (an, ad) = rational_parts(a);
    let (bn, bd) = rational_parts(b);
    rational_make_normalized(an * bd - bn * ad, ad * bd)
}

/// Rational multiplication: (a/b) * (c/d) = (a*c) / (b*d)
#[no_mangle]
pub extern "C" fn bhc_rational_mul(a: *mut u8, b: *mut u8) -> *mut u8 {
    let (an, ad) = rational_parts(a);
    let (bn, bd) = rational_parts(b);
    rational_make_normalized(an * bn, ad * bd)
}

/// Rational division: (a/b) / (c/d) = (a*d) / (b*c)
#[no_mangle]
pub extern "C" fn bhc_rational_div(a: *mut u8, b: *mut u8) -> *mut u8 {
    let (an, ad) = rational_parts(a);
    let (bn, bd) = rational_parts(b);
    if bn == 0 {
        throw_arith("Ratio has zero denominator");
        return rational_make_normalized(0, 1);
    }
    rational_make_normalized(an * bd, ad * bn)
}

/// Rational negation: -(a/b)
#[no_mangle]
pub extern "C" fn bhc_rational_negate(r: *mut u8) -> *mut u8 {
    let (n, d) = rational_parts(r);
    rational_make_normalized(-n, d)
}

/// Rational absolute value: |a/b|
#[no_mangle]
pub extern "C" fn bhc_rational_abs(r: *mut u8) -> *mut u8 {
    let (n, d) = rational_parts(r);
    rational_make_normalized(n.abs(), d)
}

/// Rational signum: sign(a)/1
#[no_mangle]
pub extern "C" fn bhc_rational_signum(r: *mut u8) -> *mut u8 {
    let n = rational_parts(r).0;
    let s = if n > 0 {
        1
    } else if n < 0 {
        -1
    } else {
        0
    };
    rational_make_normalized(s, 1)
}

/// Rational equality: 1 if equal (both already normalized)
#[no_mangle]
pub extern "C" fn bhc_rational_eq(a: *mut u8, b: *mut u8) -> i64 {
    let (an, ad) = rational_parts(a);
    let (bn, bd) = rational_parts(b);
    if an == bn && ad == bd {
        1
    } else {
        0
    }
}

/// Rational comparison: -1/0/1 via cross-multiplication
#[no_mangle]
pub extern "C" fn bhc_rational_compare(a: *mut u8, b: *mut u8) -> i32 {
    let (an, ad) = rational_parts(a);
    let (bn, bd) = rational_parts(b);
    let left = an * bd;
    let right = bn * ad;
    match left.cmp(&right) {
        std::cmp::Ordering::Less => -1,
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Greater => 1,
    }
}

/// `maximum` (`want_max` 1) or `minimum` (0) of a `[Rational]`, by value.
#[no_mangle]
pub extern "C" fn bhc_rational_list_extreme(list: *mut u8, want_max: i64) -> *mut u8 {
    let mut best: *mut u8 = std::ptr::null_mut();
    let mut cur = unsafe { bhc_force(list) };
    while !cur.is_null() && unsafe { object::tag(cur) } == 1 {
        let head = unsafe { bhc_force(object::field(cur, 0)) };
        let better = best.is_null() || {
            let order = bhc_rational_compare(head, best);
            if want_max != 0 {
                order >= 0
            } else {
                order < 0
            }
        };
        if better {
            best = head;
        }
        cur = unsafe { bhc_force(object::field(cur, 1)) };
    }
    if best.is_null() {
        let which = if want_max != 0 { "maximum" } else { "minimum" };
        rts_abort(&format!("Prelude.{which}: empty list"));
    }
    best
}

/// Convert Int to Rational: n -> n/1
#[no_mangle]
pub extern "C" fn bhc_rational_from_int(n: i64) -> *mut u8 {
    rational_make_normalized(n, 1)
}

/// Convert a Double to the Rational it denotes exactly (`toRational`):
/// `0.75` is `3 % 4`, `0.1` is `3602879701896397 % 36028797018963968`.
/// A value whose exact fraction needs a numerator or denominator beyond
/// 64 bits (bhc's Rational is a pair of machine words) is rounded to the
/// nearest such fraction; NaN and the infinities give `0 % 1`.
#[no_mangle]
pub extern "C" fn bhc_rational_from_double(x: f64) -> *mut u8 {
    if !x.is_finite() || x == 0.0 {
        return rational_make_normalized(0, 1);
    }
    let bits = x.to_bits();
    let negative = bits >> 63 == 1;
    let exponent = ((bits >> 52) & 0x7ff) as i64;
    let fraction = bits & ((1u64 << 52) - 1);
    // x = mantissa * 2^power, mantissa < 2^53.
    let (mut mantissa, mut power) = if exponent == 0 {
        (fraction, -1074)
    } else {
        (fraction | (1u64 << 52), exponent - 1075)
    };
    while mantissa.is_multiple_of(2) && power < 0 {
        mantissa /= 2;
        power += 1;
    }
    let (num, den) = if power >= 0 {
        // An integer: exact while it fits.
        if power + 64 - i64::from(mantissa.leading_zeros()) > 63 {
            (i64::MAX, 1)
        } else {
            ((mantissa << power) as i64, 1)
        }
    } else if -power <= 62 {
        (mantissa as i64, 1i64 << -power)
    } else {
        // Too fine for a 64-bit denominator: drop low mantissa bits.
        let shift = -power - 62;
        if shift >= 64 {
            (0, 1)
        } else {
            ((mantissa >> shift) as i64, 1i64 << 62)
        }
    };
    rational_make_normalized(if negative { -num } else { num }, den)
}

/// Convert Rational to Double: num / denom as f64
#[no_mangle]
pub extern "C" fn bhc_rational_to_double(r: *mut u8) -> f64 {
    let (n, d) = rational_parts(r);
    n as f64 / d as f64
}

/// `floor` (mode 0), `ceiling` (1), `round` (2, half to even) or `truncate`
/// (3) of a Rational, exactly: the modes of `bhc_double_to_integer`.
#[no_mangle]
pub extern "C" fn bhc_rational_round(r: *mut u8, mode: i64) -> i64 {
    let (n, d) = rational_parts(r);
    let (n, d) = (i128::from(n), i128::from(d));
    // A normalized Rational's denominator is positive.
    let (n, d) = if d < 0 { (-n, -d) } else { (n, d) };
    let floor = n.div_euclid(d);
    let rem = n - floor * d;
    let q = match mode {
        0 => floor,
        1 => floor + i128::from(rem != 0),
        2 => match (2 * rem).cmp(&d) {
            std::cmp::Ordering::Less => floor,
            std::cmp::Ordering::Greater => floor + 1,
            std::cmp::Ordering::Equal => floor + floor.rem_euclid(2),
        },
        _ => n / d,
    };
    q as i64
}

/// `r ^ n` (`fractional` 0) or `r ^^ n` (1), which a negative exponent
/// inverts.
#[no_mangle]
pub extern "C" fn bhc_rational_pow(r: *mut u8, n: i64, fractional: i64) -> *mut u8 {
    let (num, den) = rational_parts(r);
    if n < 0 && fractional == 0 {
        let text = CString::new("Negative exponent").unwrap_or_default();
        bhc_throw(bhc_make_some_exception(
            EXC_TAG_ERROR_CALL,
            text.into_raw().cast(),
        ));
        return rational_make_normalized(0, 1);
    }
    let (mut base, mut left) = ((num, den), n.unsigned_abs());
    let mut power = (1i64, 1i64);
    while left > 0 {
        if left & 1 == 1 {
            power = (power.0.wrapping_mul(base.0), power.1.wrapping_mul(base.1));
        }
        left >>= 1;
        if left > 0 {
            base = (base.0.wrapping_mul(base.0), base.1.wrapping_mul(base.1));
        }
    }
    if n >= 0 {
        return rational_make_normalized(power.0, power.1);
    }
    if power.0 == 0 {
        throw_arith("Ratio has zero denominator");
        return rational_make_normalized(0, 1);
    }
    rational_make_normalized(power.1, power.0)
}

/// Rational reciprocal: (a/b) -> (b/a)
#[no_mangle]
pub extern "C" fn bhc_rational_recip(r: *mut u8) -> *mut u8 {
    let (n, d) = rational_parts(r);
    if n == 0 {
        panic!("Rational: reciprocal of zero");
    }
    rational_make_normalized(d, n)
}

/// Show Rational: "num % denom" format, heap-allocated string
#[no_mangle]
pub extern "C" fn bhc_rational_show(r: *mut u8) -> *mut c_char {
    let (n, d) = rational_parts(r);
    // GHC shows the numerator at precedence 8, so a negative one is
    // parenthesized: `(-1) % 2`.
    let s = if n < 0 {
        format!("({}) % {}", n, d)
    } else {
        format!("{} % {}", n, d)
    };
    let c_string = std::ffi::CString::new(s).unwrap();
    c_string.into_raw()
}

/// Create a new IORef (mutable reference cell)
#[no_mangle]
pub extern "C" fn bhc_new_ioref(val: *const u8) -> *mut u8 {
    Box::into_raw(Box::new(IORefObject {
        kind: object::IOREF,
        value: val,
    })) as *mut u8
}

/// An `IORef` on the heap: the kind word every heap object starts with,
/// then the value it holds.
#[repr(C)]
struct IORefObject {
    kind: i64,
    value: *const u8,
}

/// Read the value from an IORef
///
/// # Safety
///
/// `ref_ptr` must be a pointer returned by `bhc_new_ioref` (null is
/// tolerated and aborts with a diagnostic).
#[no_mangle]
pub unsafe extern "C" fn bhc_read_ioref(ref_ptr: *const u8) -> *const u8 {
    if ref_ptr.is_null() {
        rts_abort("readIORef on null reference");
    }
    unsafe { (*(ref_ptr as *const IORefObject)).value }
}

/// Write a value to an IORef
///
/// # Safety
///
/// `ref_ptr` must be a pointer returned by `bhc_new_ioref` (null is
/// tolerated and aborts with a diagnostic).
#[no_mangle]
pub unsafe extern "C" fn bhc_write_ioref(ref_ptr: *mut u8, val: *const u8) {
    if ref_ptr.is_null() {
        rts_abort("writeIORef on null reference");
    }
    unsafe {
        (*(ref_ptr as *mut IORefObject)).value = val;
    }
}

/// Show Int - returns a heap-allocated string
#[no_mangle]
pub extern "C" fn bhc_show_int(n: i64) -> *mut c_char {
    let s = format!("{}", n);
    let c_string = std::ffi::CString::new(s).unwrap();
    c_string.into_raw()
}

/// Show a `Word`/`Word64`: the 64-bit word read unsigned.
#[no_mangle]
pub extern "C" fn bhc_show_word64(n: i64) -> *mut c_char {
    let c_string = std::ffi::CString::new((n as u64).to_string()).unwrap();
    c_string.into_raw()
}

/// Show Bool - returns "True" or "False" as a heap-allocated string.
/// Takes the ADT tag: 0 = False, 1 = True.
#[no_mangle]
pub extern "C" fn bhc_show_bool(tag: i64) -> *mut c_char {
    let s = if tag != 0 { "True" } else { "False" };
    let c_string = std::ffi::CString::new(s).unwrap();
    c_string.into_raw()
}

/// Show Ordering - returns "LT", "EQ", or "GT" as a heap-allocated string.
/// Takes the ADT tag: 0 = LT, 1 = EQ, 2 = GT.
#[no_mangle]
pub extern "C" fn bhc_show_ordering(tag: i64) -> *mut c_char {
    let s = match tag {
        0 => "LT",
        1 => "EQ",
        2 => "GT",
        _ => "<invalid Ordering>",
    };
    let c_string = std::ffi::CString::new(s).unwrap();
    c_string.into_raw()
}

// ----------------------------------------------------------------------------
// Float Primitives
// ----------------------------------------------------------------------------

/// Float equality
#[no_mangle]
pub extern "C" fn bhc_eq_float(a: f32, b: f32) -> i32 {
    if a == b {
        1
    } else {
        0
    }
}

/// Float comparison
#[no_mangle]
pub extern "C" fn bhc_compare_float(a: f32, b: f32) -> i32 {
    match a.partial_cmp(&b) {
        Some(std::cmp::Ordering::Less) => -1,
        Some(std::cmp::Ordering::Equal) => 0,
        Some(std::cmp::Ordering::Greater) => 1,
        None => 0, // NaN comparison
    }
}

/// Float less than
#[no_mangle]
pub extern "C" fn bhc_lt_float(a: f32, b: f32) -> i32 {
    if a < b {
        1
    } else {
        0
    }
}

/// Float less than or equal
#[no_mangle]
pub extern "C" fn bhc_le_float(a: f32, b: f32) -> i32 {
    if a <= b {
        1
    } else {
        0
    }
}

/// Float greater than
#[no_mangle]
pub extern "C" fn bhc_gt_float(a: f32, b: f32) -> i32 {
    if a > b {
        1
    } else {
        0
    }
}

/// Float greater than or equal
#[no_mangle]
pub extern "C" fn bhc_ge_float(a: f32, b: f32) -> i32 {
    if a >= b {
        1
    } else {
        0
    }
}

/// Float addition
#[no_mangle]
pub extern "C" fn bhc_add_float(a: f32, b: f32) -> f32 {
    a + b
}

/// Float subtraction
#[no_mangle]
pub extern "C" fn bhc_sub_float(a: f32, b: f32) -> f32 {
    a - b
}

/// Float multiplication
#[no_mangle]
pub extern "C" fn bhc_mul_float(a: f32, b: f32) -> f32 {
    a * b
}

/// Float division
#[no_mangle]
pub extern "C" fn bhc_div_float(a: f32, b: f32) -> f32 {
    a / b
}

/// Float negation
#[no_mangle]
pub extern "C" fn bhc_negate_float(a: f32) -> f32 {
    -a
}

/// Float absolute value
#[no_mangle]
pub extern "C" fn bhc_abs_float(a: f32) -> f32 {
    a.abs()
}

/// Integer to Float
#[no_mangle]
pub extern "C" fn bhc_integer_to_float(a: i64) -> f32 {
    a as f32
}

// Transcendental functions for Float

/// Float exponential (`e^a`).
#[no_mangle]
pub extern "C" fn bhc_exp_float(a: f32) -> f32 {
    a.exp()
}

/// Float natural logarithm.
#[no_mangle]
pub extern "C" fn bhc_log_float(a: f32) -> f32 {
    a.ln()
}

/// Float square root.
#[no_mangle]
pub extern "C" fn bhc_sqrt_float(a: f32) -> f32 {
    a.sqrt()
}

/// Float power (`a` raised to `b`).
#[no_mangle]
pub extern "C" fn bhc_pow_float(a: f32, b: f32) -> f32 {
    a.powf(b)
}

/// Float sine (radians).
#[no_mangle]
pub extern "C" fn bhc_sin_float(a: f32) -> f32 {
    a.sin()
}

/// Float cosine (radians).
#[no_mangle]
pub extern "C" fn bhc_cos_float(a: f32) -> f32 {
    a.cos()
}

/// Float tangent (radians).
#[no_mangle]
pub extern "C" fn bhc_tan_float(a: f32) -> f32 {
    a.tan()
}

/// Float arcsine (radians).
#[no_mangle]
pub extern "C" fn bhc_asin_float(a: f32) -> f32 {
    a.asin()
}

/// Float arccosine (radians).
#[no_mangle]
pub extern "C" fn bhc_acos_float(a: f32) -> f32 {
    a.acos()
}

/// Float arctangent (radians).
#[no_mangle]
pub extern "C" fn bhc_atan_float(a: f32) -> f32 {
    a.atan()
}

/// Float hyperbolic sine.
#[no_mangle]
pub extern "C" fn bhc_sinh_float(a: f32) -> f32 {
    a.sinh()
}

/// Float hyperbolic cosine.
#[no_mangle]
pub extern "C" fn bhc_cosh_float(a: f32) -> f32 {
    a.cosh()
}

/// Float hyperbolic tangent.
#[no_mangle]
pub extern "C" fn bhc_tanh_float(a: f32) -> f32 {
    a.tanh()
}

/// Float inverse hyperbolic sine.
#[no_mangle]
pub extern "C" fn bhc_asinh_float(a: f32) -> f32 {
    a.asinh()
}

/// Float inverse hyperbolic cosine.
#[no_mangle]
pub extern "C" fn bhc_acosh_float(a: f32) -> f32 {
    a.acosh()
}

/// Float inverse hyperbolic tangent.
#[no_mangle]
pub extern "C" fn bhc_atanh_float(a: f32) -> f32 {
    a.atanh()
}

/// Truncate Float to Int
#[no_mangle]
pub extern "C" fn bhc_truncate_float(a: f32) -> i64 {
    a.trunc() as i64
}

/// Round Float to Int, half to even as Haskell's `round` (`round 2.5 == 2`).
#[no_mangle]
pub extern "C" fn bhc_round_float(a: f32) -> i64 {
    a.round_ties_even() as i64
}

/// Ceiling of Float
#[no_mangle]
pub extern "C" fn bhc_ceiling_float(a: f32) -> i64 {
    a.ceil() as i64
}

/// Floor of Float
#[no_mangle]
pub extern "C" fn bhc_floor_float(a: f32) -> i64 {
    a.floor() as i64
}

/// Show Float
#[no_mangle]
pub extern "C" fn bhc_show_float(n: f32) -> *mut c_char {
    // Haskell's layout (`3.0`, `1.0e-2`), not Rust's `{}` (`3`, `0.01`).
    let s = format_float(n);
    let c_string = std::ffi::CString::new(s).unwrap();
    c_string.into_raw()
}

// ----------------------------------------------------------------------------
// Double Primitives
// ----------------------------------------------------------------------------

/// Double equality
#[no_mangle]
pub extern "C" fn bhc_eq_double(a: f64, b: f64) -> i32 {
    if a == b {
        1
    } else {
        0
    }
}

/// Double comparison
#[no_mangle]
pub extern "C" fn bhc_compare_double(a: f64, b: f64) -> i32 {
    match a.partial_cmp(&b) {
        Some(std::cmp::Ordering::Less) => -1,
        Some(std::cmp::Ordering::Equal) => 0,
        Some(std::cmp::Ordering::Greater) => 1,
        None => 0, // NaN comparison
    }
}

/// Double less than
#[no_mangle]
pub extern "C" fn bhc_lt_double(a: f64, b: f64) -> i32 {
    if a < b {
        1
    } else {
        0
    }
}

/// Double less than or equal
#[no_mangle]
pub extern "C" fn bhc_le_double(a: f64, b: f64) -> i32 {
    if a <= b {
        1
    } else {
        0
    }
}

/// Double greater than
#[no_mangle]
pub extern "C" fn bhc_gt_double(a: f64, b: f64) -> i32 {
    if a > b {
        1
    } else {
        0
    }
}

/// Double greater than or equal
#[no_mangle]
pub extern "C" fn bhc_ge_double(a: f64, b: f64) -> i32 {
    if a >= b {
        1
    } else {
        0
    }
}

/// Double addition
#[no_mangle]
pub extern "C" fn bhc_add_double(a: f64, b: f64) -> f64 {
    a + b
}

/// Double subtraction
#[no_mangle]
pub extern "C" fn bhc_sub_double(a: f64, b: f64) -> f64 {
    a - b
}

/// Double multiplication
#[no_mangle]
pub extern "C" fn bhc_mul_double(a: f64, b: f64) -> f64 {
    a * b
}

/// Double division
#[no_mangle]
pub extern "C" fn bhc_div_double(a: f64, b: f64) -> f64 {
    a / b
}

/// Double negation
#[no_mangle]
pub extern "C" fn bhc_negate_double(a: f64) -> f64 {
    -a
}

/// Double absolute value
#[no_mangle]
pub extern "C" fn bhc_abs_double(a: f64) -> f64 {
    a.abs()
}

/// Integer to Double
#[no_mangle]
pub extern "C" fn bhc_integer_to_double(a: i64) -> f64 {
    a as f64
}

// Transcendental functions for Double

/// Double exponential (`e^a`).
#[no_mangle]
pub extern "C" fn bhc_exp_double(a: f64) -> f64 {
    a.exp()
}

/// Double natural logarithm.
#[no_mangle]
pub extern "C" fn bhc_log_double(a: f64) -> f64 {
    a.ln()
}

/// Double square root.
#[no_mangle]
pub extern "C" fn bhc_sqrt_double(a: f64) -> f64 {
    a.sqrt()
}

/// Double power (`a` raised to `b`).
#[no_mangle]
pub extern "C" fn bhc_pow_double(a: f64, b: f64) -> f64 {
    a.powf(b)
}

/// Double sine (radians).
#[no_mangle]
pub extern "C" fn bhc_sin_double(a: f64) -> f64 {
    a.sin()
}

/// Double cosine (radians).
#[no_mangle]
pub extern "C" fn bhc_cos_double(a: f64) -> f64 {
    a.cos()
}

/// Double tangent (radians).
#[no_mangle]
pub extern "C" fn bhc_tan_double(a: f64) -> f64 {
    a.tan()
}

/// Double arcsine (radians).
#[no_mangle]
pub extern "C" fn bhc_asin_double(a: f64) -> f64 {
    a.asin()
}

/// Double arccosine (radians).
#[no_mangle]
pub extern "C" fn bhc_acos_double(a: f64) -> f64 {
    a.acos()
}

/// Double arctangent (radians).
#[no_mangle]
pub extern "C" fn bhc_atan_double(a: f64) -> f64 {
    a.atan()
}

/// Double hyperbolic sine.
#[no_mangle]
pub extern "C" fn bhc_sinh_double(a: f64) -> f64 {
    a.sinh()
}

/// Double hyperbolic cosine.
#[no_mangle]
pub extern "C" fn bhc_cosh_double(a: f64) -> f64 {
    a.cosh()
}

/// Double hyperbolic tangent.
#[no_mangle]
pub extern "C" fn bhc_tanh_double(a: f64) -> f64 {
    a.tanh()
}

/// Double inverse hyperbolic sine.
#[no_mangle]
pub extern "C" fn bhc_asinh_double(a: f64) -> f64 {
    a.asinh()
}

/// Double inverse hyperbolic cosine.
#[no_mangle]
pub extern "C" fn bhc_acosh_double(a: f64) -> f64 {
    a.acosh()
}

/// Double inverse hyperbolic tangent.
#[no_mangle]
pub extern "C" fn bhc_atanh_double(a: f64) -> f64 {
    a.atanh()
}

/// Truncate Double to Int
#[no_mangle]
pub extern "C" fn bhc_truncate_double(a: f64) -> i64 {
    a.trunc() as i64
}

/// Round Double to Int, half to even as Haskell's `round` (`round 2.5 == 2`,
/// `round 3.5 == 4`); Rust's `round` goes half away from zero.
#[no_mangle]
pub extern "C" fn bhc_round_double(a: f64) -> i64 {
    a.round_ties_even() as i64
}

/// `x ^ n` at `Double` (or, with `single` set, at `Float`, each step
/// rounded to single precision), by GHC's repeated squaring (`GHC.Real`'s
/// `(^)`): the same multiplications in the same order, so the result rounds
/// as GHC's does. Multiplying an accumulator `n` times gave `1.1 ^ 5` as
/// `1.6105100000000008`, not `…06`. `n <= 0` answers 1.
#[no_mangle]
pub extern "C" fn bhc_double_pow_int(x: f64, n: i64, single: i64) -> f64 {
    let round = |v: f64| if single != 0 { f64::from(v as f32) } else { v };
    if n <= 0 {
        return 1.0;
    }
    let (mut x, mut y) = (round(x), n);
    // The product of the squares at the exponent's set bits, lowest first.
    let mut acc: Option<f64> = None;
    loop {
        if y & 1 == 1 {
            acc = Some(acc.map_or(x, |z| round(x * z)));
            if y == 1 {
                return acc.unwrap_or(x);
            }
        }
        x = round(x * x);
        y >>= 1;
    }
}

/// Ceiling of Double
#[no_mangle]
pub extern "C" fn bhc_ceiling_double(a: f64) -> i64 {
    a.ceil() as i64
}

/// A double rounded to an `Integer`: `mode` 0 = floor, 1 = ceiling,
/// 2 = round (half to even), 3 = truncate.
///
/// The machine-word rounding functions saturate at 64 bits, so `floor 1.0e20
/// :: Integer` was `9223372036854775807`. A NaN or an infinity has no integer
/// value; they answer 0 here (GHC answers an arbitrary huge number).
#[no_mangle]
pub extern "C" fn bhc_double_to_integer(a: f64, mode: i64) -> *mut u8 {
    use num_traits::FromPrimitive;
    let rounded = match mode {
        0 => a.floor(),
        1 => a.ceil(),
        2 => a.round_ties_even(),
        _ => a.trunc(),
    };
    let big = BigInt::from_f64(rounded).unwrap_or_default();
    new_integer(big)
}

/// Floor of Double
#[no_mangle]
pub extern "C" fn bhc_floor_double(a: f64) -> i64 {
    a.floor() as i64
}

/// Show Double — matches Haskell's `show` formatting for Double.
/// Whole numbers include a trailing `.0` (e.g., `1.0` not `1`).
#[no_mangle]
pub extern "C" fn bhc_show_double(n: f64) -> *mut c_char {
    let s = format_double(n);
    let c_string = std::ffi::CString::new(s).unwrap();
    c_string.into_raw()
}

// ----------------------------------------------------------------------------
// Char Primitives
// ----------------------------------------------------------------------------

/// Char equality
#[no_mangle]
pub extern "C" fn bhc_eq_char(a: u32, b: u32) -> i32 {
    if a == b {
        1
    } else {
        0
    }
}

/// Char comparison
#[no_mangle]
pub extern "C" fn bhc_compare_char(a: u32, b: u32) -> i32 {
    match a.cmp(&b) {
        std::cmp::Ordering::Less => -1,
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Greater => 1,
    }
}

/// Char less than
#[no_mangle]
pub extern "C" fn bhc_lt_char(a: u32, b: u32) -> i32 {
    if a < b {
        1
    } else {
        0
    }
}

/// Char less than or equal
#[no_mangle]
pub extern "C" fn bhc_le_char(a: u32, b: u32) -> i32 {
    if a <= b {
        1
    } else {
        0
    }
}

/// Char greater than
#[no_mangle]
pub extern "C" fn bhc_gt_char(a: u32, b: u32) -> i32 {
    if a > b {
        1
    } else {
        0
    }
}

/// Char greater than or equal
#[no_mangle]
pub extern "C" fn bhc_ge_char(a: u32, b: u32) -> i32 {
    if a >= b {
        1
    } else {
        0
    }
}

/// Char to Int (Unicode code point)
#[no_mangle]
pub extern "C" fn bhc_char_to_int(c: u32) -> i64 {
    c as i64
}

/// Int to Char (Unicode code point)
#[no_mangle]
pub extern "C" fn bhc_int_to_char(n: i64) -> u32 {
    n as u32
}

/// ASCII control-character names, as Haskell's `showLitChar` prints them.
const ASCII_CONTROL_NAMES: [&str; 32] = [
    "NUL", "SOH", "STX", "ETX", "EOT", "ENQ", "ACK", "a", "b", "t", "n", "v", "f", "r", "SO", "SI",
    "DLE", "DC1", "DC2", "DC3", "DC4", "NAK", "SYN", "ETB", "CAN", "EM", "SUB", "ESC", "FS", "GS",
    "RS", "US",
];

/// Append `ch` escaped as Haskell's `showLitChar` does, inside a string
/// literal (`in_string`) or a character literal. Returns whether a following
/// digit (or `H` after `\SO`) needs a `\&` separator.
fn push_hs_lit_char(out: &mut String, ch: char, in_string: bool) -> Option<char> {
    match ch {
        '\\' => out.push_str("\\\\"),
        '"' if in_string => out.push_str("\\\""),
        '\'' if !in_string => out.push_str("\\'"),
        '\x7f' => out.push_str("\\DEL"),
        c if (c as u32) < 0x20 => {
            out.push('\\');
            out.push_str(ASCII_CONTROL_NAMES[c as usize]);
            if c == '\x0e' {
                return Some('H');
            }
        }
        c if (c as u32) > 0x7f => {
            out.push_str(&format!("\\{}", c as u32));
            return Some('0');
        }
        c => out.push(c),
    }
    None
}

/// `show` for a `String`: quoted, escaped like Haskell (not Rust).
pub(crate) fn hs_show_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    let mut pending: Option<char> = None;
    for ch in s.chars() {
        // `"\1234" ++ "5"` must not read back as `\12345`.
        match pending {
            Some('0') if ch.is_ascii_digit() => out.push_str("\\&"),
            Some('H') if ch == 'H' => out.push_str("\\&"),
            _ => {}
        }
        pending = push_hs_lit_char(&mut out, ch, true);
    }
    out.push('"');
    out
}

/// `show` for a `Char`: single-quoted, escaped like Haskell.
pub(crate) fn hs_show_char(ch: char) -> String {
    let mut out = String::from("'");
    push_hs_lit_char(&mut out, ch, false);
    out.push('\'');
    out
}

/// Show Char - returns the character representation with quotes
#[no_mangle]
pub extern "C" fn bhc_show_char(c: u32) -> *mut c_char {
    let s = if let Some(ch) = char::from_u32(c) {
        hs_show_char(ch)
    } else {
        format!("'\\x{:x}'", c)
    };
    let c_string = std::ffi::CString::new(s).unwrap();
    c_string.into_raw()
}

// ----------------------------------------------------------------------------
// Show: Compound Types (String, List, Maybe, Either, Tuple, Unit)
// ----------------------------------------------------------------------------

/// Format a single element for compound show functions.
/// type_tag: 0=Int, 1=Double, 2=Float, 3=Bool, 4=Char, 5=String
unsafe fn show_elem(ptr: *const u8, type_tag: i64) -> String {
    unsafe {
        match type_tag {
            0 => {
                // Int in a value word
                let val = object::int_of(ptr);
                format!("{}", val)
            }
            1 => {
                // Double in a value word
                format_double(object::double_of(ptr))
            }
            2 => format_float(float_of(ptr)),
            3 => {
                // Bool: 0=False, 1=True — either boxed, or the tag itself
                // as a tagged immediate (what a comparison or `elem` answers
                // with). Dereferencing an immediate reads address 0.
                let tag = nullary_tag(ptr, 1);
                if tag != 0 {
                    "True".to_string()
                } else {
                    "False".to_string()
                }
            }
            4 => {
                // Char: stored as u32 via int-to-ptr
                let c = object::char_of(ptr);
                if let Some(ch) = char::from_u32(c) {
                    hs_show_char(ch)
                } else {
                    format!("'\\x{:x}'", c)
                }
            }
            5 => {
                // String: [Char] linked list, show with quotes
                let s = read_char_list(ptr);
                hs_show_string(&s)
            }
            _ => {
                // Default: the number the word stands for, a scalar or an
                // address.
                let val = object::order_key(ptr);
                format!("{}", val)
            }
        }
    }
}

/// Read the characters of a `Text` or `ByteString`, strict or lazy.
///
/// Reads the header through `bhc_rts_alloc::object`, so `show` can render a
/// Text without the runtime depending on the text library.
unsafe fn bhc_text_show_str(text: *const u8) -> String {
    // SAFETY: the caller guarantees a string of one of these types.
    let bytes = unsafe { string_bytes(text) };
    String::from_utf8_lossy(&bytes).into_owned()
}

/// The bytes of a `Text` or `ByteString`, strict or lazy, forced where needed.
unsafe fn string_bytes(text: *const u8) -> std::borrow::Cow<'static, [u8]> {
    // SAFETY: the caller guarantees a string of one of these types.
    unsafe { object::string_bytes(text, |o| bhc_force(o.cast_mut()).cast_const()) }
}

/// Show a `Data.Text.Text` — the string it holds, in quotes.
///
/// A Text is an opaque handle, so `show` on one used to print its ADDRESS.
///
/// # Safety
/// `text` must be null or a live `BhcText`.
#[no_mangle]
pub unsafe extern "C" fn bhc_show_text(text: *const u8) -> *mut c_char {
    let shown = hs_show_string(&unsafe { bhc_text_show_str(text) });
    CString::new(shown)
        .unwrap_or_else(|_| CString::new("\"\"").expect("static"))
        .into_raw()
}

/// Read the constructor tag of a nullary-constructor value.
///
/// `max_tag` is the largest tag the type has: at or below it the value cannot
/// be a heap address, so it IS the tag. Above it, the tag is the first word of
/// the boxed value.
unsafe fn nullary_tag(ptr: *const u8, max_tag: usize) -> i64 {
    let raw = ptr as usize;
    if raw <= max_tag {
        #[allow(clippy::cast_possible_wrap)]
        return raw as i64;
    }
    // In boxed mode the tag that generated code computed (the 0/1 of a
    // comparison) arrives in an `Int` box.
    unsafe {
        match object::tag(ptr) {
            object::BOXED_INT | object::BOXED_CHAR => *ptr.cast::<i64>().add(1),
            tag => tag,
        }
    }
}

/// Read a [Char] linked list into a Rust String.
/// List layout: Nil=[tag=0], Cons=[tag=1][head@+8][tail@+16]
unsafe fn read_char_list(mut list_ptr: *const u8) -> String {
    unsafe {
        let mut result = String::new();
        while !list_ptr.is_null() {
            let tag = object::tag(list_ptr);
            if tag == 0 {
                break; // Nil
            }
            // Cons: head at +8, tail at +16
            let head = object::field(list_ptr, 0).cast_const();
            let char_val = object::char_of(head);
            if let Some(ch) = char::from_u32(char_val) {
                result.push(ch);
            }
            list_ptr = bhc_force(object::field(list_ptr, 1));
        }
        result
    }
}

/// Compare a Haskell `String` against a NUL-terminated pattern.
///
/// A string LITERAL lowers to a cons list of `Char` (see `build_cons`), but a
/// string that came from the RTS is a C string, and codegen cannot always tell
/// which one a scrutinee is. The two are distinguishable at runtime: a list
/// cell's first word is its constructor tag, 0 (nil) or 1 (cons), and no
/// printable C string starts with those bytes. Anything else is read as a C
/// string.
///
/// Returns 1 when the two are equal, 0 otherwise.
///
/// # Safety
/// `list_ptr` must be null, a `[Char]` cons list, or a NUL-terminated string;
/// `pat` must be a NUL-terminated string.
#[no_mangle]
pub unsafe extern "C" fn bhc_string_eq_cstr(list_ptr: *const u8, pat: *const c_char) -> i64 {
    if pat.is_null() {
        return 0;
    }
    let want = match unsafe { CStr::from_ptr(pat) }.to_str() {
        Ok(s) => s,
        Err(_) => return 0,
    };
    if list_ptr.is_null() {
        // A null string is the empty one — `bhc_force` passes null through and
        // nil is sometimes elided.
        return i64::from(want.is_empty());
    }
    let tag = unsafe { object::tag(list_ptr) };
    if tag == 0 {
        return i64::from(want.is_empty());
    }
    if tag != 1 {
        // Not a list cell: read it as a C string.
        let got = match unsafe { CStr::from_ptr(list_ptr as *const c_char) }.to_str() {
            Ok(s) => s,
            Err(_) => return 0,
        };
        return i64::from(got == want);
    }
    let got = unsafe { read_char_list(list_ptr) };
    i64::from(got == want)
}

/// Compare two Haskell `String`s (`cast`'s `Typeable` representations,
/// hir-to-core's `typeable_rep`). Each is forced first and read as a `Char`
/// list, or as a C string when it is not a list cell (see
/// [`bhc_string_eq_cstr`]).
///
/// Returns 1 when the two are equal, 0 otherwise.
///
/// # Safety
///
/// Each pointer must be null, a `Char` list (or a thunk of one) or a
/// NUL-terminated C string.
#[no_mangle]
pub unsafe extern "C" fn bhc_string_eq(a: *mut u8, b: *mut u8) -> i64 {
    unsafe fn read(ptr: *mut u8) -> Option<String> {
        unsafe {
            let ptr = bhc_force(ptr);
            if ptr.is_null() {
                return Some(String::new());
            }
            match object::tag(ptr) {
                0 => Some(String::new()),
                1 => Some(read_char_list(ptr)),
                _ => CStr::from_ptr(ptr as *const c_char)
                    .to_str()
                    .ok()
                    .map(str::to_string),
            }
        }
    }
    match unsafe { (read(a), read(b)) } {
        (Some(x), Some(y)) => i64::from(x == y),
        _ => 0,
    }
}

/// Show String - wraps a `[Char]` list in quotes: "\"hello\""
#[no_mangle]
pub extern "C" fn bhc_show_string(list_ptr: *const u8) -> *mut c_char {
    let s = unsafe { read_char_list(list_ptr) };
    let shown = hs_show_string(&s);
    let c_string = CString::new(shown).unwrap();
    c_string.into_raw()
}

/// Show List - formats a `[a]` list as `[el1,el2,el3]`
/// Special case: elem_type_tag==4 (Char) formats as String: "\"abc\""
#[no_mangle]
pub extern "C" fn bhc_show_list(list_ptr: *const u8, elem_type_tag: i64) -> *mut c_char {
    // Special case: [Char] is shown as a String
    if elem_type_tag == 4 {
        return bhc_show_string(list_ptr);
    }

    let mut elems = Vec::new();
    let mut cur = list_ptr;
    unsafe {
        while !cur.is_null() {
            let tag = object::tag(cur);
            if tag == 0 {
                break; // Nil
            }
            let head = object::field(cur, 0).cast_const();
            elems.push(show_elem(head, elem_type_tag));
            cur = bhc_force(object::field(cur, 1));
        }
    }
    let shown = format!("[{}]", elems.join(","));
    let c_string = CString::new(shown).unwrap();
    c_string.into_raw()
}

/// Show Maybe - "Nothing" or "Just `<val>`"
#[no_mangle]
pub extern "C" fn bhc_show_maybe(maybe_ptr: *const u8, elem_type_tag: i64) -> *mut c_char {
    let tag = unsafe { object::tag(maybe_ptr) };
    let shown = if tag == 0 {
        "Nothing".to_string()
    } else {
        let val = unsafe { object::field(maybe_ptr, 0).cast_const() };
        format!("Just {}", unsafe { show_elem(val, elem_type_tag) })
    };
    let c_string = CString::new(shown).unwrap();
    c_string.into_raw()
}

/// Show Either - "Left `<val>`" or "Right `<val>`"
#[no_mangle]
pub extern "C" fn bhc_show_either(
    either_ptr: *const u8,
    left_type_tag: i64,
    right_type_tag: i64,
) -> *mut c_char {
    let tag = unsafe { object::tag(either_ptr) };
    let shown = if tag == 0 {
        let val = unsafe { object::field(either_ptr, 0).cast_const() };
        format!("Left {}", unsafe { show_elem(val, left_type_tag) })
    } else {
        let val = unsafe { object::field(either_ptr, 0).cast_const() };
        format!("Right {}", unsafe { show_elem(val, right_type_tag) })
    };
    let c_string = CString::new(shown).unwrap();
    c_string.into_raw()
}

/// Show Tuple2 - "(fst,snd)"
#[no_mangle]
pub extern "C" fn bhc_show_tuple2(
    tuple_ptr: *const u8,
    fst_type_tag: i64,
    snd_type_tag: i64,
) -> *mut c_char {
    let fst = unsafe { object::field(tuple_ptr, 0).cast_const() };
    let snd = unsafe { object::field(tuple_ptr, 1).cast_const() };
    let shown = format!("({},{})", unsafe { show_elem(fst, fst_type_tag) }, unsafe {
        show_elem(snd, snd_type_tag)
    });
    let c_string = CString::new(shown).unwrap();
    c_string.into_raw()
}

/// Show Unit - "()"
#[no_mangle]
pub extern "C" fn bhc_show_unit(_unit_ptr: *const u8) -> *mut c_char {
    let c_string = CString::new("()").unwrap();
    c_string.into_raw()
}

// ----------------------------------------------------------------------------
// Show: Recursive descriptor-based show (nested compound types)
// ----------------------------------------------------------------------------

/// Descriptor for recursive type-aware show.
/// Tag assignments:
///   0=Int, 1=Double, 2=Float, 3=Bool, 4=Char, 5=String, 6=Unit, 7=Ordering,
///   8=Text, 9=Integer (boxed BigInt)
///   10=List, 11=Maybe, 12=Tuple2, 13=Either
///   14=Adt (user type with derived Show): `child1` is repurposed to hold the
///      value's derived-show function pointer rather than a child descriptor.
///   15=Tuple of 3+ components: `child1` points to an array of component
///      descriptors and `child2` holds the component count (not a pointer).
///   16=Map, 17=Set: `child1` is the descriptor of an element of the
///      container's ascending list (a Tuple2 for Map) and `child2` holds the
///      container's to-list function pointer. Shown as `fromList [...]`.
///   18=type argument `i` of the enclosing derived show (`child1` holds `i`):
///      a placeholder in a TEMPLATE, replaced by `resolve_show_desc`. Shown
///      as an `Int` if it survives (no type arguments were known).
///   19=Adt with type arguments: `child1` holds the type's derived
///      `$derived_showt_*` function (`fn(env, targs, value) -> [Char]`) and
///      `child2` a null-terminated array of the type arguments' descriptors.
///   20=exception object (`IOException`, `ErrorCall`, `ArithException`, …):
///      shown by `bhc_show_exception`, never parenthesized.
///   23=Adt whose hand-written `Show` instance defines only `show`: as 14,
///   but never parenthesized, as base's default `showsPrec` gives it
///   24=a type constructor short of its last argument (`Maybe`, `Either e`):
///      `child1` is the descriptor of the full type with a hole (tag 25) in
///      that argument's place. Only ever a type argument.
///   25=the hole of the enclosing tag 24.
///   26=a type parameter applied to a type (`f a` in `Show (f a) => Show
///      (Reverse f a)`): `child1` describes the constructor (tag 18 until
///      filled) and `child2` the argument. `resolve_show_desc` applies it.
///   27=a `ByteString`, strict or lazy: its bytes are the characters 0 to 255.
#[repr(C)]
pub struct ShowTypeDesc {
    /// Type tag (see table above).
    pub tag: i64,
    /// First child descriptor (elem for List/Maybe, fst for Tuple2, left for
    /// Either). For tag 14 (Adt) this instead holds a derived-show fn pointer.
    pub child1: *const ShowTypeDesc,
    /// Second child descriptor (snd for Tuple2, right for Either).
    pub child2: *const ShowTypeDesc,
    /// For a user type (tags 14 and 19), its equality: `fn(env, a, b) ->
    /// Bool` for tag 14, `fn(env, targs, a, b) -> Bool` for tag 19 (its
    /// `$…_eqt_T`, BHC-BRIEF-0009). Null when not known; `eq_any` then
    /// compares the two words.
    pub eq_fn: *const (),
    /// Likewise its ordering, returning an `Ordering`. Null when not known.
    pub cmp_fn: *const (),
}

/// A `Float` held in a value word.
///
/// Compiled code computes a `Float` in double precision and stores those 64
/// bits, as it does a `Double`. Read as the low 32 bits of the word, every
/// `Float` in a list, tuple or `Maybe` was shown as `0.0` (#156). A word
/// whose upper half is clear cannot be such a double unless it is zero (the
/// double of any non-zero `f32` has exponent bits there), so that one is
/// taken as raw `f32` bits.
/// The `Float` in a value word. Boxed, a `Float` travels as a `Double`;
/// raw, it is one of the two bit patterns [`float_from_word`] tells apart.
///
/// # Safety
///
/// `word` must hold a `Float`.
unsafe fn float_of(word: *const u8) -> f32 {
    if object::boxed() {
        // SAFETY: in boxed mode the caller guarantees a box.
        unsafe { object::double_of(word) as f32 }
    } else {
        float_from_word(word as u64)
    }
}

fn float_from_word(bits: u64) -> f32 {
    if bits >> 32 == 0 {
        f32::from_bits(bits as u32)
    } else {
        f64::from_bits(bits) as f32
    }
}

/// Recursively show a value given its type descriptor.
unsafe fn show_any(ptr: *const u8, desc: &ShowTypeDesc) -> String {
    unsafe {
        match desc.tag {
            0 => {
                // Int: pointer-as-integer
                format!("{}", object::int_of(ptr))
            }
            // Word/Word64: the word read unsigned.
            22 => format!("{}", object::int_of(ptr) as u64),
            1 => {
                // Double in a value word
                format_double(object::double_of(ptr))
            }
            2 => format_float(float_of(ptr)),
            3 => {
                // Bool: 0=False, 1=True — either boxed, or the tag itself
                // as a tagged immediate (what a comparison or `elem` answers
                // with). Dereferencing an immediate reads address 0.
                let tag = nullary_tag(ptr, 1);
                if tag != 0 {
                    "True".to_string()
                } else {
                    "False".to_string()
                }
            }
            4 => {
                // Char: stored as u32 via int-to-ptr
                let c = object::char_of(ptr);
                if let Some(ch) = char::from_u32(c) {
                    hs_show_char(ch)
                } else {
                    format!("'\\x{:x}'", c)
                }
            }
            5 => {
                // String: [Char] linked list, show with quotes
                let s = read_char_list(ptr);
                hs_show_string(&s)
            }
            6 => "()".to_string(),
            27 => hs_show_string(
                &string_bytes(ptr)
                    .iter()
                    .map(|b| char::from(*b))
                    .collect::<String>(),
            ),
            8 => {
                // Text: an opaque handle, shown like the String it holds.
                let s = bhc_text_show_str(ptr);
                hs_show_string(&s)
            }
            9 => {
                // Integer: a boxed BigInt.
                integer(ptr).to_string()
            }
            7 => {
                // Ordering: 0=LT, 1=EQ, 2=GT (see Bool above for why this is
                // not a plain dereference).
                let tag = nullary_tag(ptr, 2);
                match tag {
                    0 => "LT".to_string(),
                    1 => "EQ".to_string(),
                    _ => "GT".to_string(),
                }
            }
            10 => {
                // List: recurse with child1 as element descriptor
                show_list_recursive(ptr, &*desc.child1)
            }
            11 => {
                // Maybe: recurse with child1 as element descriptor
                show_maybe_recursive(ptr, &*desc.child1)
            }
            12 => {
                // Tuple2: recurse with child1=fst, child2=snd descriptors
                show_tuple2_recursive(ptr, &*desc.child1, &*desc.child2)
            }
            13 => {
                // Either: recurse with child1=left, child2=right descriptors
                show_either_recursive(ptr, &*desc.child1, &*desc.child2)
            }
            15 => {
                // N-tuple: fields at 8, 16, … after the tag word.
                let count = desc.child2 as usize;
                let descs = desc.child1 as *const *const ShowTypeDesc;
                let parts: Vec<String> = (0..count)
                    .map(|i| {
                        let field = *(ptr.add(8 * (i + 1)) as *const *const u8);
                        show_any(field, &**descs.add(i))
                    })
                    .collect();
                format!("({})", parts.join(","))
            }
            14 | 23 => {
                // User-defined ADT: child1 is repurposed to hold the value's
                // derived `Show` function pointer (not a child descriptor).
                // Signature: extern "C" fn(env, value) -> [Char]. Call it and
                // read back the resulting char list.
                let raw = desc.child1 as *const ();
                let show_fn: extern "C" fn(*const u8, *const u8) -> *const u8 =
                    std::mem::transmute(raw);
                let result = show_fn(std::ptr::null(), ptr);
                read_char_list(result)
            }
            18 => format!("{}", object::order_key(ptr)),
            21 => {
                // Rational: `n % d`, as `bhc_rational_show` renders it.
                let c = bhc_rational_show(ptr.cast_mut());
                if c.is_null() {
                    "<rational>".to_string()
                } else {
                    CStr::from_ptr(c).to_string_lossy().into_owned()
                }
            }
            20 => {
                let text = bhc_show_exception(bhc_force(ptr as *mut u8));
                if text.is_null() {
                    "<<exception>>".to_string()
                } else {
                    CStr::from_ptr(text as *const c_char)
                        .to_string_lossy()
                        .into_owned()
                }
            }
            19 => {
                let raw = desc.child1 as *const ();
                let show_fn: extern "C" fn(*const u8, *const u8, *const u8) -> *const u8 =
                    std::mem::transmute(raw);
                let result = show_fn(std::ptr::null(), desc.child2 as *const u8, ptr);
                read_char_list(result)
            }
            16 | 17 => {
                // Map / Set: child2 holds the container's to-list function
                // (`bhc_map_to_assoc_list` / `bhc_set_to_list`), child1 the
                // descriptor of a list element (a pair for Map).
                let raw = desc.child2 as *const ();
                let to_list: extern "C" fn(*const u8) -> *const u8 = std::mem::transmute(raw);
                format!(
                    "fromList {}",
                    show_list_recursive(to_list(ptr), &*desc.child1)
                )
            }
            _ => format!("<tag {}>", desc.tag),
        }
    }
}

/// Show a value with parentheses if it's a constructor application at high precedence.
unsafe fn show_any_prec(ptr: *const u8, desc: &ShowTypeDesc, prec: i32) -> String {
    unsafe {
        let s = show_any(ptr, desc);
        // For a user ADT (tag 14) the derived show yields the rendered form;
        // a constructor *with arguments* (e.g. "Circle 5") needs parens at high
        // precedence, a nullary one ("Red") does not — detect via a space.
        // A user type shown as a negative number (a newtype over one, like
        // `CInt`) is parenthesized too, as GHC's `showsPrec` gives it.
        // A space at the top level, not just anywhere: an infix constructor's
        // `(-1) :+: Z` starts with a bracket and still needs them.
        let adt_needs_parens = (matches!(desc.tag, 14 | 19)
            && (has_top_level_space(&s) || (s.starts_with('-') && prec > 6)))
            || matches!(desc.tag, 16 | 17);
        // A negative number is shown in parentheses above precedence 6, as
        // GHC's `showsPrec` does (`Just (-3)`, not `Just -3`).
        if prec > 6 && matches!(desc.tag, 0..=2 | 9) && s.starts_with('-') {
            return format!("({})", s);
        }
        // A Ratio shows in parentheses above precedence 7 (`Just (3 % 4)`).
        if prec > 7 && desc.tag == 21 {
            return format!("({})", s);
        }
        if prec > 10 && (is_constructor_app(ptr, desc) || adt_needs_parens) {
            format!("({})", s)
        } else {
            s
        }
    }
}

/// Check if a value is a constructor application (Just x, Left x, Right x).
unsafe fn is_constructor_app(ptr: *const u8, desc: &ShowTypeDesc) -> bool {
    unsafe {
        match desc.tag {
            11 => {
                // Maybe: Just is a constructor app, Nothing is not
                object::tag(ptr) == 1
            }
            13 => {
                // Either: Left/Right are always constructor apps
                true
            }
            _ => false,
        }
    }
}

/// Recursively show a list, using the element descriptor for each element.
unsafe fn show_list_recursive(list_ptr: *const u8, elem_desc: &ShowTypeDesc) -> String {
    unsafe {
        // Special case: [Char] is shown as a String
        if elem_desc.tag == 4 {
            let s = read_char_list(list_ptr);
            return hs_show_string(&s);
        }

        let mut elems = Vec::new();
        let mut cur = list_ptr;
        while !cur.is_null() {
            let tag = object::tag(cur);
            if tag == 0 {
                break; // Nil
            }
            let head = object::field(cur, 0).cast_const();
            elems.push(show_any(head, elem_desc));
            cur = bhc_force(object::field(cur, 1));
        }
        format!("[{}]", elems.join(","))
    }
}

/// Recursively show a Maybe value.
unsafe fn show_maybe_recursive(maybe_ptr: *const u8, elem_desc: &ShowTypeDesc) -> String {
    unsafe {
        let tag = object::tag(maybe_ptr);
        if tag == 0 {
            "Nothing".to_string()
        } else {
            let val = object::field(maybe_ptr, 0).cast_const();
            format!("Just {}", show_any_prec(val, elem_desc, 11))
        }
    }
}

/// Recursively show a Tuple2 value.
unsafe fn show_tuple2_recursive(
    tuple_ptr: *const u8,
    fst_desc: &ShowTypeDesc,
    snd_desc: &ShowTypeDesc,
) -> String {
    unsafe {
        let fst = object::field(tuple_ptr, 0).cast_const();
        let snd = object::field(tuple_ptr, 1).cast_const();
        format!("({},{})", show_any(fst, fst_desc), show_any(snd, snd_desc))
    }
}

/// Recursively show an Either value.
unsafe fn show_either_recursive(
    either_ptr: *const u8,
    left_desc: &ShowTypeDesc,
    right_desc: &ShowTypeDesc,
) -> String {
    unsafe {
        let tag = object::tag(either_ptr);
        if tag == 0 {
            let val = object::field(either_ptr, 0).cast_const();
            format!("Left {}", show_any_prec(val, left_desc, 11))
        } else {
            let val = object::field(either_ptr, 0).cast_const();
            format!("Right {}", show_any_prec(val, right_desc, 11))
        }
    }
}

/// What [`fill_show_desc`] puts in a descriptor.
#[derive(Clone, Copy)]
enum DescFill {
    /// Type-argument placeholders (tag 18), from a null-terminated array.
    Targs(*const *const ShowTypeDesc),
    /// The hole of a partly applied type (tag 25).
    Hole(*const ShowTypeDesc),
}

/// A copy of `desc` with every type-argument placeholder (tag 18) replaced by
/// the descriptor in `targs` (a null-terminated array; null means none are
/// known, and placeholders stay). Unchanged sub-descriptors are shared;
/// replaced ones are leaked, like every other runtime allocation.
unsafe fn resolve_show_desc(
    desc: *const ShowTypeDesc,
    targs: *const *const ShowTypeDesc,
) -> *const ShowTypeDesc {
    if targs.is_null() {
        return desc;
    }
    unsafe { fill_show_desc(desc, DescFill::Targs(targs)) }
}

/// The length of a null-terminated descriptor array (0 for null).
unsafe fn desc_array_len(array: *const *const ShowTypeDesc) -> usize {
    let mut n = 0;
    unsafe {
        while !array.is_null() && !(*array.add(n)).is_null() {
            n += 1;
        }
    }
    n
}

/// The descriptor of a type constructor applied to one more argument.
unsafe fn apply_show_desc(
    constructor: *const ShowTypeDesc,
    arg: *const ShowTypeDesc,
) -> *const ShowTypeDesc {
    unsafe {
        let c = &*constructor;
        let (tag, child1, child2) = match c.tag {
            24 => return fill_show_desc(c.child1, DescFill::Hole(arg)),
            19 => {
                let args = c.child2 as *const *const ShowTypeDesc;
                let mut all: Vec<*const ShowTypeDesc> =
                    (0..desc_array_len(args)).map(|i| *args.add(i)).collect();
                all.push(arg);
                all.push(std::ptr::null());
                let all = Box::leak(all.into_boxed_slice()).as_ptr();
                (19, c.child1, all as *const ShowTypeDesc)
            }
            _ => (26, constructor, arg),
        };
        Box::leak(Box::new(ShowTypeDesc {
            tag,
            child1,
            child2,
            eq_fn: c.eq_fn,
            cmp_fn: c.cmp_fn,
        }))
    }
}

/// A copy of `desc` with the placeholders `fill` names replaced.
unsafe fn fill_show_desc(desc: *const ShowTypeDesc, fill: DescFill) -> *const ShowTypeDesc {
    unsafe fn fill_array(
        array: *const *const ShowTypeDesc,
        len: usize,
        fill: DescFill,
        terminate: bool,
    ) -> *const *const ShowTypeDesc {
        let mut out: Vec<*const ShowTypeDesc> = (0..len)
            .map(|i| unsafe { fill_show_desc(*array.add(i), fill) })
            .collect();
        if terminate {
            out.push(std::ptr::null());
        }
        Box::leak(out.into_boxed_slice()).as_ptr()
    }
    unsafe {
        if desc.is_null() {
            return desc;
        }
        let d = &*desc;
        let (child1, child2) = match d.tag {
            18 => {
                let DescFill::Targs(targs) = fill else {
                    return desc;
                };
                let index = d.child1 as usize;
                return if index < desc_array_len(targs) {
                    *targs.add(index)
                } else {
                    desc
                };
            }
            25 => {
                return match fill {
                    DescFill::Hole(arg) => arg,
                    DescFill::Targs(_) => desc,
                }
            }
            // Its hole is its own, not the one being filled.
            24 => match fill {
                DescFill::Hole(_) => return desc,
                DescFill::Targs(_) => (fill_show_desc(d.child1, fill), d.child2),
            },
            26 => {
                return apply_show_desc(
                    fill_show_desc(d.child1, fill),
                    fill_show_desc(d.child2, fill),
                )
            }
            10 | 11 | 16 | 17 => (fill_show_desc(d.child1, fill), d.child2),
            12 | 13 => (
                fill_show_desc(d.child1, fill),
                fill_show_desc(d.child2, fill),
            ),
            15 => {
                let count = d.child2 as usize;
                let comps = d.child1 as *const *const ShowTypeDesc;
                (
                    fill_array(comps, count, fill, false) as *const ShowTypeDesc,
                    d.child2,
                )
            }
            19 => {
                let args = d.child2 as *const *const ShowTypeDesc;
                let n = desc_array_len(args);
                (
                    d.child1,
                    fill_array(args, n, fill, true) as *const ShowTypeDesc,
                )
            }
            _ => return desc,
        };
        Box::leak(Box::new(ShowTypeDesc {
            tag: d.tag,
            child1,
            child2,
            eq_fn: d.eq_fn,
            cmp_fn: d.cmp_fn,
        }))
    }
}

/// Show `ptr` by a descriptor TEMPLATE whose type-argument placeholders are
/// filled from `targs`: a field of a derived show whose type mentions the
/// type's parameters (`data D a = D a`; `$derived_showt_D`'s `targs`).
#[no_mangle]
pub extern "C" fn bhc_show_with_targs(
    ptr: *const u8,
    template: *const ShowTypeDesc,
    targs: *const *const ShowTypeDesc,
) -> *mut c_char {
    let desc = unsafe { resolve_show_desc(template, targs) };
    bhc_show_with_desc(ptr, desc)
}

/// A descriptor TEMPLATE (its `$targ<i>` placeholders) filled from a
/// null-terminated array of descriptors: a builtin-class dictionary at a type
/// with type variables (`Show (Maybe a)`, BHC-BRIEF-0011) is built from the
/// variables' dictionaries' descriptors at run time.
#[no_mangle]
pub extern "C" fn bhc_desc_resolve(
    template: *const ShowTypeDesc,
    targs: *const *const ShowTypeDesc,
) -> *const ShowTypeDesc {
    unsafe { resolve_show_desc(template, targs) }
}

/// `show x` by a descriptor (a builtin `Show` dictionary's method).
#[no_mangle]
pub extern "C" fn bhc_show_by_desc(
    ptr: *const u8,
    desc: *const ShowTypeDesc,
    prec: i64,
) -> *mut c_char {
    let prec = i32::try_from(prec).unwrap_or(i32::MAX);
    let result = unsafe { show_any_prec(ptr, &*desc, prec) };
    CString::new(result).unwrap().into_raw()
}

/// [`bhc_show_with_targs`] at a precedence: `showsPrec d e` in a
/// hand-written instance over a parameterized type (BHC-BRIEF-0008), where
/// `e`'s type mentions the type's parameters.
#[no_mangle]
pub extern "C" fn bhc_show_with_targs_prec(
    ptr: *const u8,
    template: *const ShowTypeDesc,
    targs: *const *const ShowTypeDesc,
    prec: i64,
) -> *mut c_char {
    let desc = unsafe { resolve_show_desc(template, targs) };
    let prec = i32::try_from(prec).unwrap_or(i32::MAX);
    let result = unsafe { show_any_prec(ptr, &*desc, prec) };
    CString::new(result).unwrap().into_raw()
}

/// An operand of a derived infix constructor's `show`, shown at precedence
/// `prec` (the constructor's fixity plus one), as base's derived `showsPrec`
/// does: parenthesized when it is itself an infix application binding less
/// tightly than `prec`, or a negative number and `prec` is above 6.
///
/// `shown` is the operand's plain `show`. `fixities` lists the infix
/// constructors of the type being shown as `op prec` pairs, one per line; a
/// top-level operator not listed is taken to be `infixl 9`.
///
/// # Safety
///
/// `shown` and `fixities` are NUL-terminated strings.
#[no_mangle]
pub unsafe extern "C" fn bhc_show_infix_operand(
    shown: *const c_char,
    prec: i64,
    fixities: *const c_char,
) -> *mut c_char {
    // SAFETY: the caller guarantees NUL-terminated strings.
    let text = unsafe { std::ffi::CStr::from_ptr(shown) }
        .to_string_lossy()
        .into_owned();
    let table = unsafe { std::ffi::CStr::from_ptr(fixities) }
        .to_string_lossy()
        .into_owned();
    let fixity_of = |op: &str| -> i64 {
        table
            .lines()
            .filter_map(|l| l.split_once(' '))
            .find(|(o, _)| *o == op)
            .and_then(|(_, p)| p.trim().parse().ok())
            .unwrap_or(9)
    };
    // An application (`Just 1`, `fromList [..]`, a record) at precedence 11.
    let applied = prec > 10 && has_top_level_space(&text);
    let needs = (prec > 6 && text.starts_with('-'))
        || applied
        || top_level_operator_fixity(&text).is_some_and(|op| fixity_of(&op) < prec);
    let out = if needs { format!("({text})") } else { text };
    CString::new(out).unwrap_or_default().into_raw()
}

/// Whether `text` has a space outside brackets and literals.
fn has_top_level_space(text: &str) -> bool {
    let mut depth = 0i32;
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        match c {
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth -= 1,
            '"' | '\'' => {
                let quote = c;
                while let Some(d) = chars.next() {
                    if d == '\\' {
                        chars.next();
                    } else if d == quote {
                        break;
                    }
                }
            }
            ' ' if depth == 0 => return true,
            _ => {}
        }
    }
    false
}

/// The first operator at the top level of `text` (outside brackets and
/// literals), between spaces, that starts with `:` or is a backquoted name.
fn top_level_operator_fixity(text: &str) -> Option<String> {
    let mut depth = 0i32;
    let mut chars = text.char_indices().peekable();
    let mut at_space = false;
    while let Some((i, c)) = chars.next() {
        match c {
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth -= 1,
            '"' | '\'' => {
                // Skip the literal, with its escapes.
                let quote = c;
                while let Some((_, d)) = chars.next() {
                    if d == '\\' {
                        chars.next();
                    } else if d == quote {
                        break;
                    }
                }
            }
            ':' | '`' if depth == 0 && at_space => {
                let rest = &text[i..];
                let op: String = if c == '`' {
                    rest.chars().take_while(|&d| d != ' ').collect()
                } else {
                    rest.chars()
                        .take_while(|d| "!#$%&*+./<=>?@\\^|-~:".contains(*d))
                        .collect()
                };
                if rest[op.len()..].starts_with(' ') {
                    return Some(op);
                }
            }
            _ => {}
        }
        at_space = c == ' ';
    }
    None
}

// ----------------------------------------------------------------------------
// Eq and Ord by descriptor (BHC-BRIEF-0009)
// ----------------------------------------------------------------------------

/// `a == b` at the type `desc` describes: a value of a derived or
/// hand-written instance's head variable, whose type compiled code knows only
/// through the instance's `targs`. The structure follows [`show_any`].
///
/// # Safety
///
/// `a` and `b` are values of the type `desc` describes.
unsafe fn eq_any(a: *const u8, b: *const u8, desc: &ShowTypeDesc) -> bool {
    unsafe { compare_any_with(a, b, desc, true) == std::cmp::Ordering::Equal }
}

/// `compare a b` at the type `desc` describes (see [`eq_any`]).
///
/// # Safety
///
/// As for [`eq_any`].
unsafe fn compare_any(a: *const u8, b: *const u8, desc: &ShowTypeDesc) -> std::cmp::Ordering {
    unsafe { compare_any_with(a, b, desc, false) }
}

/// The shared walk. With `eq_only`, a user type is compared by its equality
/// (answering `Equal` or `Less` for unequal), so a type with `Eq` and no
/// `Ord` is still usable for `==`.
unsafe fn compare_any_with(
    a: *const u8,
    b: *const u8,
    desc: &ShowTypeDesc,
    eq_only: bool,
) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    // Not forced: a value at a type-variable position may be a raw scalar,
    // which `bhc_force` cannot tell from a pointer (as in `show_any`).
    unsafe {
        match desc.tag {
            0 => object::int_of(a).cmp(&object::int_of(b)),
            1 => object::double_of(a)
                .partial_cmp(&object::double_of(b))
                .unwrap_or(Ordering::Less),
            2 => float_of(a)
                .partial_cmp(&float_of(b))
                .unwrap_or(Ordering::Less),
            3 => nullary_tag(a, 1).cmp(&nullary_tag(b, 1)),
            4 => object::char_of(a).cmp(&object::char_of(b)),
            // A String compares by code point; UTF-8 byte order agrees.
            5 => read_char_list(a).cmp(&read_char_list(b)),
            6 => Ordering::Equal,
            7 => nullary_tag(a, 2).cmp(&nullary_tag(b, 2)),
            8 | 27 => string_bytes(a).cmp(&string_bytes(b)),
            9 => integer(a).cmp(integer(b)),
            10 => compare_lists(a, b, &*desc.child1, eq_only),
            11 => {
                // Nothing (tag 0) < Just.
                let (ta, tb) = (object::tag(a), object::tag(b));
                if ta != tb || ta == 0 {
                    return ta.cmp(&tb);
                }
                compare_any_with(
                    object::field(a, 0),
                    object::field(b, 0),
                    &*desc.child1,
                    eq_only,
                )
            }
            12 => compare_any_with(
                object::field(a, 0),
                object::field(b, 0),
                &*desc.child1,
                eq_only,
            )
            .then_with(|| {
                compare_any_with(
                    object::field(a, 1),
                    object::field(b, 1),
                    &*desc.child2,
                    eq_only,
                )
            }),
            13 => {
                // Left (tag 0) < Right.
                let (ta, tb) = (object::tag(a), object::tag(b));
                if ta != tb {
                    return ta.cmp(&tb);
                }
                let side = if ta == 0 { desc.child1 } else { desc.child2 };
                compare_any_with(object::field(a, 0), object::field(b, 0), &*side, eq_only)
            }
            15 => {
                let count = desc.child2 as usize;
                let descs = desc.child1 as *const *const ShowTypeDesc;
                for i in 0..count {
                    let o = compare_any_with(
                        object::field(a, i),
                        object::field(b, i),
                        &**descs.add(i),
                        eq_only,
                    );
                    if o != Ordering::Equal {
                        return o;
                    }
                }
                Ordering::Equal
            }
            14 | 19 | 23 => compare_user(a, b, desc, eq_only),
            // A map or set: its ascending list, as base orders them. Compared
            // as words, a `Map (Map Int Int) v` was ordered by address.
            16 | 17 => {
                let to_list: extern "C" fn(*const u8) -> *const u8 =
                    std::mem::transmute(desc.child2 as *const ());
                compare_lists(to_list(a), to_list(b), &*desc.child1, eq_only)
            }
            22 => (object::int_of(a) as u64).cmp(&(object::int_of(b) as u64)),
            21 => match bhc_rational_compare(a.cast_mut(), b.cast_mut()) {
                -1 => Ordering::Less,
                0 => Ordering::Equal,
                _ => Ordering::Greater,
            },
            // Unknown, or a placeholder with no type argument: the words.
            _ => object::order_key(a).cmp(&object::order_key(b)),
        }
    }
}

/// Two lists, element by element, then by length.
unsafe fn compare_lists(
    mut a: *const u8,
    mut b: *const u8,
    elem: &ShowTypeDesc,
    eq_only: bool,
) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    unsafe {
        loop {
            let (ta, tb) = (object::tag(a), object::tag(b));
            match (ta == 0, tb == 0) {
                (true, true) => return Ordering::Equal,
                (true, false) => return Ordering::Less,
                (false, true) => return Ordering::Greater,
                (false, false) => {}
            }
            let o = compare_any_with(object::field(a, 0), object::field(b, 0), elem, eq_only);
            if o != Ordering::Equal {
                return o;
            }
            a = bhc_force(object::field(a, 1)).cast_const();
            b = bhc_force(object::field(b, 1)).cast_const();
        }
    }
}

/// A user type by its own `==` / `compare` (the descriptor's `eq_fn` and
/// `cmp_fn`); with neither known, by the words.
unsafe fn compare_user(
    a: *const u8,
    b: *const u8,
    desc: &ShowTypeDesc,
    eq_only: bool,
) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    let targs = desc.child2.cast::<*const ShowTypeDesc>();
    let from_tag = |t: i64| match t {
        0 => Ordering::Less,
        1 => Ordering::Equal,
        _ => Ordering::Greater,
    };
    unsafe {
        if !desc.cmp_fn.is_null() && !eq_only {
            let r = if desc.tag == 19 {
                let f: extern "C" fn(
                    *const u8,
                    *const *const ShowTypeDesc,
                    *const u8,
                    *const u8,
                ) -> *const u8 = std::mem::transmute(desc.cmp_fn);
                f(std::ptr::null(), targs, a, b)
            } else {
                let f: extern "C" fn(*const u8, *const u8, *const u8) -> *const u8 =
                    std::mem::transmute(desc.cmp_fn);
                f(std::ptr::null(), a, b)
            };
            return from_tag(nullary_tag(r, 2));
        }
        if !desc.eq_fn.is_null() {
            let r = if desc.tag == 19 {
                let f: extern "C" fn(
                    *const u8,
                    *const *const ShowTypeDesc,
                    *const u8,
                    *const u8,
                ) -> *const u8 = std::mem::transmute(desc.eq_fn);
                f(std::ptr::null(), targs, a, b)
            } else {
                let f: extern "C" fn(*const u8, *const u8, *const u8) -> *const u8 =
                    std::mem::transmute(desc.eq_fn);
                f(std::ptr::null(), a, b)
            };
            return if nullary_tag(r, 1) != 0 {
                Ordering::Equal
            } else {
                Ordering::Less
            };
        }
        object::order_key(a).cmp(&object::order_key(b))
    }
}

/// `a == b` by a descriptor TEMPLATE filled from `targs`: a value of a
/// type parameter inside an `Eq` instance (BHC-BRIEF-0009). 1 or 0.
#[no_mangle]
pub extern "C" fn bhc_eq_with_targs(
    a: *const u8,
    b: *const u8,
    template: *const ShowTypeDesc,
    targs: *const *const ShowTypeDesc,
) -> i64 {
    let desc = unsafe { resolve_show_desc(template, targs) };
    i64::from(unsafe { eq_any(a, b, &*desc) })
}

/// `compare a b` by a descriptor template filled from `targs`, as the
/// `Ordering` constructor tag: 0 `LT`, 1 `EQ`, 2 `GT`.
#[no_mangle]
pub extern "C" fn bhc_compare_with_targs(
    a: *const u8,
    b: *const u8,
    template: *const ShowTypeDesc,
    targs: *const *const ShowTypeDesc,
) -> i64 {
    let desc = unsafe { resolve_show_desc(template, targs) };
    match unsafe { compare_any(a, b, &*desc) } {
        std::cmp::Ordering::Less => 0,
        std::cmp::Ordering::Equal => 1,
        std::cmp::Ordering::Greater => 2,
    }
}

/// Show any value using a recursive type descriptor.
/// This is the main entry point for nested compound type show.
#[no_mangle]
pub extern "C" fn bhc_show_with_desc(ptr: *const u8, desc: *const ShowTypeDesc) -> *mut c_char {
    let result = unsafe { show_any(ptr, &*desc) };
    let c_str = CString::new(result).unwrap();
    c_str.into_raw()
}

// ----------------------------------------------------------------------------
// Math: atan2 for Float and Double
// ----------------------------------------------------------------------------

/// atan2 for Float, by the definition GHC's `RealFloat` uses rather than the C
/// library's `atan2`: the two differ in the last digit (`atan2 1 2`) and at
/// infinities, where `atan (y / x)` is NaN.
#[no_mangle]
pub extern "C" fn bhc_atan2_float(y: f32, x: f32) -> f32 {
    let negative_zero = |v: f32| v == 0.0 && v.is_sign_negative();
    if x > 0.0 {
        (y / x).atan()
    } else if x == 0.0 && y > 0.0 {
        std::f32::consts::FRAC_PI_2
    } else if x < 0.0 && y > 0.0 {
        std::f32::consts::PI + (y / x).atan()
    } else if (x <= 0.0 && y < 0.0)
        || (x < 0.0 && negative_zero(y))
        || (negative_zero(x) && negative_zero(y))
    {
        -bhc_atan2_float(-y, x)
    } else if y == 0.0 && (x < 0.0 || negative_zero(x)) {
        std::f32::consts::PI
    } else if x == 0.0 && y == 0.0 {
        y
    } else {
        x + y
    }
}

/// atan2 for Double, by the definition GHC's `RealFloat` uses rather than the C
/// library's `atan2`: the two differ in the last digit (`atan2 1 2`) and at
/// infinities, where `atan (y / x)` is NaN.
#[no_mangle]
pub extern "C" fn bhc_atan2_double(y: f64, x: f64) -> f64 {
    let negative_zero = |v: f64| v == 0.0 && v.is_sign_negative();
    if x > 0.0 {
        (y / x).atan()
    } else if x == 0.0 && y > 0.0 {
        std::f64::consts::FRAC_PI_2
    } else if x < 0.0 && y > 0.0 {
        std::f64::consts::PI + (y / x).atan()
    } else if (x <= 0.0 && y < 0.0)
        || (x < 0.0 && negative_zero(y))
        || (negative_zero(x) && negative_zero(y))
    {
        -bhc_atan2_double(-y, x)
    } else if y == 0.0 && (x < 0.0 || negative_zero(x)) {
        std::f64::consts::PI
    } else if x == 0.0 && y == 0.0 {
        y
    } else {
        x + y
    }
}

/// Signum for Int
#[no_mangle]
pub extern "C" fn bhc_signum_int(a: i64) -> i64 {
    match a.cmp(&0) {
        std::cmp::Ordering::Less => -1,
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Greater => 1,
    }
}

/// Abs for Int
#[no_mangle]
pub extern "C" fn bhc_abs_int(a: i64) -> i64 {
    a.wrapping_abs()
}

/// Signum for Float
#[no_mangle]
pub extern "C" fn bhc_signum_float(a: f32) -> f32 {
    if a > 0.0 {
        1.0
    } else if a < 0.0 {
        -1.0
    } else {
        0.0
    }
}

/// Signum for Double
#[no_mangle]
pub extern "C" fn bhc_signum_double(a: f64) -> f64 {
    if a > 0.0 {
        1.0
    } else if a < 0.0 {
        -1.0
    } else {
        0.0
    }
}

// ----------------------------------------------------------------------------
// IO: getLine, readFile, writeFile, appendFile
// ----------------------------------------------------------------------------

/// Read a line from stdin (FFI)
/// Returns a heap-allocated null-terminated C string, or null on error/EOF.
#[no_mangle]
pub extern "C" fn bhc_getLine() -> *mut c_char {
    let mut line = String::new();
    match crate::concurrent::outside_baton(|| std::io::stdin().read_line(&mut line)) {
        Ok(0) => {
            // Like GHC: reading past the end of stdin is an IO error.
            eprintln!("Prelude.getLine: end of file");
            std::process::exit(1);
        }
        Ok(_) => {
            // Remove trailing newline
            if line.ends_with('\n') {
                line.pop();
                if line.ends_with('\r') {
                    line.pop();
                }
            }
            match std::ffi::CString::new(line) {
                Ok(cstr) => cstr.into_raw(),
                Err(_) => ptr::null_mut(),
            }
        }
        Err(_) => ptr::null_mut(),
    }
}

/// Read a single character from stdin. Returns char code as i64.
#[no_mangle]
pub extern "C" fn bhc_getChar() -> i64 {
    use std::io::Read;
    let mut buf = [0u8; 1];
    match crate::concurrent::outside_baton(|| std::io::stdin().read(&mut buf)) {
        Ok(1) => buf[0] as i64,
        _ => -1, // EOF or error
    }
}

/// Check if stdin is at EOF. Returns 1 for EOF, 0 otherwise.
#[no_mangle]
pub extern "C" fn bhc_isEOF() -> i64 {
    use std::io::BufRead;
    crate::concurrent::outside_baton(|| {
        let stdin = std::io::stdin();
        let mut handle = stdin.lock();
        match handle.fill_buf() {
            Ok(buf) => i64::from(buf.is_empty()),
            Err(_) => 1,
        }
    })
}

/// Read all of stdin as a null-terminated C string.
#[no_mangle]
pub extern "C" fn bhc_getContents() -> *mut c_char {
    use std::io::Read;
    let mut contents = String::new();
    match crate::concurrent::outside_baton(|| std::io::stdin().read_to_string(&mut contents)) {
        Ok(_) => CString::new(contents).map_or(ptr::null_mut(), |cs| cs.into_raw()),
        Err(_) => ptr::null_mut(),
    }
}

// ----------------------------------------------------------------------------
// File IO: readFile, writeFile, appendFile
// ----------------------------------------------------------------------------

/// Compute the length of a C string (wrapper around strlen).
/// Used by `length` when applied to raw C strings (e.g. from readFile).
#[no_mangle]
pub extern "C" fn bhc_string_length(s: *const c_char) -> i64 {
    if s.is_null() {
        return 0;
    }
    unsafe { CStr::from_ptr(s) }.to_bytes().len() as i64
}

/// Raise the `IOException` of a file operation that failed, worded as GHC
/// words it: `<path>: openFile: does not exist (No such file or directory)`.
/// Returns what a runtime function returns while an exception is pending.
fn throw_io_error(path: &str, operation: &str, error: &std::io::Error) -> *mut u8 {
    use std::io::ErrorKind;
    let kind = match error.kind() {
        ErrorKind::NotFound => "does not exist",
        ErrorKind::PermissionDenied => "permission denied",
        ErrorKind::AlreadyExists => "already exists",
        ErrorKind::InvalidData => "invalid argument",
        _ => "failed",
    };
    // The system's own wording, without Rust's "(os error N)" suffix.
    let detail = error.to_string();
    let detail = detail.split(" (os error").next().unwrap_or(&detail);
    let message = format!("{path}: {operation}: {kind} ({detail})");
    let payload = CString::new(message).map_or(ptr::null_mut(), |cs| cs.into_raw());
    bhc_throw(bhc_make_some_exception(
        EXC_TAG_IO_EXCEPTION,
        payload as *mut u8,
    ))
}

/// Whether an `IOException` is of a kind, for `isDoesNotExistError` and its
/// siblings in `System.IO.Error`. Returns 1 or 0.
///
/// An `IOException` here is its message, worded as GHC words it
/// (`<location>: <kind> (<detail>)`, or `user error (<text>)`), so the kind
/// is read from the message.
///
/// `kind`: 0 does not exist, 1 already exists, 2 permission denied,
/// 3 user error, 4 end of file, 5 resource exhausted, 6 resource busy,
/// 7 illegal operation.
#[no_mangle]
pub extern "C" fn bhc_io_error_is(exc: *mut u8, kind: i64) -> i64 {
    const PHRASES: [&str; 8] = [
        "does not exist",
        "already exists",
        "permission denied",
        "user error",
        "end of file",
        "resource exhausted",
        "resource busy",
        "illegal operation",
    ];
    let Some(phrase) = usize::try_from(kind).ok().and_then(|k| PHRASES.get(k)) else {
        return 0;
    };
    if exc.is_null() || bhc_exc_get_tag(exc) != EXC_TAG_IO_EXCEPTION {
        return 0;
    }
    let payload = bhc_exc_get_payload(exc);
    if payload.is_null() {
        return 0;
    }
    // SAFETY: an IO exception's payload is the NUL-terminated message
    // `bhc_make_some_exception` was given (see `bhc_show_exception`).
    let message = unsafe { CStr::from_ptr(payload as *const c_char) }.to_string_lossy();
    // The kind is what stands before the parenthesised detail: at the start
    // of the message, or after the `: ` that ends the location.
    let Some(head) = message.split(" (").next() else {
        return 0;
    };
    i64::from(head == *phrase || head.ends_with(&format!(": {phrase}")))
}

/// `throw_io_error` for a library that has only the OS error code: the
/// text library, which does not link the runtime, is handed this function
/// at startup (`bhc_text_set_io_error_hook`).
///
/// # Safety
///
/// `path` and `operation` must be NUL-terminated strings.
#[no_mangle]
pub unsafe extern "C" fn bhc_throw_io_error_code(
    path: *const c_char,
    operation: *const c_char,
    os_error: i32,
) -> *mut u8 {
    let text = |s: *const c_char| {
        if s.is_null() {
            String::new()
        } else {
            // SAFETY: the caller guarantees a NUL-terminated string.
            unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned()
        }
    };
    let error = if os_error == 0 {
        std::io::Error::other("unknown error")
    } else {
        std::io::Error::from_raw_os_error(os_error)
    };
    throw_io_error(&text(path), &text(operation), &error)
}

/// Read entire file contents into a heap-allocated C string.
/// Raises an `IOException` if the file cannot be read.
#[no_mangle]
pub extern "C" fn bhc_readFile(path: *const c_char) -> *mut c_char {
    if path.is_null() {
        return ptr::null_mut();
    }
    let path_str = unsafe { CStr::from_ptr(path) }.to_str().unwrap_or("");
    match std::fs::read_to_string(path_str) {
        Ok(contents) => CString::new(contents).map_or(ptr::null_mut(), |cs| cs.into_raw()),
        Err(e) => throw_io_error(path_str, "openFile", &e) as *mut c_char,
    }
}

/// Write a C string to a file, replacing its contents. Raises an
/// `IOException` if the file cannot be written.
#[no_mangle]
pub extern "C" fn bhc_writeFile(path: *const c_char, content: *const c_char) {
    if bhc_exception_pending() {
        return;
    }
    if path.is_null() || content.is_null() {
        return;
    }
    let p = unsafe { CStr::from_ptr(path) }.to_str().unwrap_or("");
    let c = unsafe { CStr::from_ptr(content) }.to_str().unwrap_or("");
    if let Err(e) = std::fs::write(p, c) {
        throw_io_error(p, "withFile", &e);
    }
}

/// Append a C string to a file, creating it if needed. Raises an
/// `IOException` if the file cannot be written.
#[no_mangle]
pub extern "C" fn bhc_appendFile(path: *const c_char, content: *const c_char) {
    if bhc_exception_pending() {
        return;
    }
    if path.is_null() || content.is_null() {
        return;
    }
    let p = unsafe { CStr::from_ptr(path) }.to_str().unwrap_or("");
    let c = unsafe { CStr::from_ptr(content) }.to_str().unwrap_or("");
    use std::io::Write;
    let appended = std::fs::OpenOptions::new()
        .append(true)
        .create(true)
        .open(p)
        .and_then(|mut f| f.write_all(c.as_bytes()));
    if let Err(e) = appended {
        throw_io_error(p, "withFile", &e);
    }
}

// ----------------------------------------------------------------------------
// String split/join: lines, words, unlines, unwords
// ----------------------------------------------------------------------------

/// Allocate `head : tail`.
pub(crate) unsafe fn alloc_cons(head: *mut u8, tail: *mut u8) -> *mut u8 {
    // SAFETY: forwarded to the caller; see `bhc_rts_alloc::object`.
    unsafe { object::cons(head, tail) }
}

/// Allocate `[]`.
pub(crate) unsafe fn alloc_nil() -> *mut u8 {
    // SAFETY: no fields to vouch for.
    unsafe { object::nil() }
}

/// `reads :: String -> [(Int, String)]`, at `Int` only: optional leading
/// whitespace, an optional `-`, then decimal digits. `[(n, rest)]` on
/// success, `[]` otherwise. bhc has no `Read` dictionaries, so the builtin
/// answers at the type every use in pandoc needs (list numbers via
/// `safeRead`). The list spine is forced, since a closure-model string can
/// arrive lazily; the elements are immediate characters.
///
/// # Safety
///
/// `str_list` must be a BHC list of characters (or a thunk evaluating to one).
#[no_mangle]
pub unsafe extern "C" fn bhc_reads_int(str_list: *mut u8) -> *mut u8 {
    unsafe {
        let tag = |p: *mut u8| object::tag(p);
        let field = |p: *mut u8, i: usize| object::field(p, i);
        let mut cells: Vec<*mut u8> = Vec::new();
        let mut list = bhc_force(str_list);
        while tag(list) != 0 {
            cells.push(list);
            list = bhc_force(field(list, 1));
        }
        let chars: Vec<i64> = cells
            .iter()
            .map(|&c| i64::from(object::char_of(field(c, 0))))
            .collect();
        let is_space = |c: i64| c == 32 || c == 9 || c == 10 || c == 13;
        let mut i = 0;
        while i < chars.len() && is_space(chars[i]) {
            i += 1;
        }
        let negative = i < chars.len() && chars[i] == '-' as i64;
        let digits_start = if negative { i + 1 } else { i };
        let mut j = digits_start;
        let mut n: i64 = 0;
        while j < chars.len() && (('0' as i64)..=('9' as i64)).contains(&chars[j]) {
            n = n.wrapping_mul(10).wrapping_add(chars[j] - '0' as i64);
            j += 1;
        }
        if j == digits_start {
            return alloc_nil();
        }
        if negative {
            n = -n;
        }
        // The rest of the input is the original list from the first unread cell.
        let rest = if j < cells.len() {
            cells[j]
        } else {
            alloc_nil()
        };
        let pair = object::alloc_con(object::TUPLE, &[object::word_of_int(n), rest]);
        alloc_cons(pair, alloc_nil())
    }
}

/// `reads :: String -> [(T, String)]` at an enumeration `T` with derived
/// `Read`: optional leading whitespace, then an identifier token that is
/// exactly one of the constructor names. `names` lists them, newline
/// separated, in tag order. `[(con, rest)]` on success, `[]` otherwise
/// (`reads "Greenish"` does not match `Green`, as `lex` reads the whole
/// token).
///
/// # Safety
///
/// `str_list` must be a BHC list of characters (or a thunk evaluating to
/// one), and `names` a NUL-terminated string.
#[no_mangle]
pub unsafe extern "C" fn bhc_reads_enum(str_list: *mut u8, names: *const c_char) -> *mut u8 {
    unsafe {
        let tag = |p: *mut u8| object::tag(p);
        let field = |p: *mut u8, i: usize| object::field(p, i);
        let mut cells: Vec<*mut u8> = Vec::new();
        let mut list = bhc_force(str_list);
        while tag(list) != 0 {
            cells.push(list);
            list = bhc_force(field(list, 1));
        }
        let chars: Vec<i64> = cells
            .iter()
            .map(|&c| i64::from(object::char_of(field(c, 0))))
            .collect();
        let as_char = |c: i64| u32::try_from(c).ok().and_then(char::from_u32);
        let mut i = 0;
        while i < chars.len() && as_char(chars[i]).is_some_and(char::is_whitespace) {
            i += 1;
        }
        let start = i;
        if !as_char(chars.get(i).copied().unwrap_or(-1))
            .is_some_and(|c| c.is_alphabetic() || c == '_')
        {
            return alloc_nil();
        }
        while i < chars.len()
            && as_char(chars[i]).is_some_and(|c| c.is_alphanumeric() || c == '_' || c == '\'')
        {
            i += 1;
        }
        let token: String = chars[start..i].iter().filter_map(|&c| as_char(c)).collect();
        let names = CStr::from_ptr(names).to_str().unwrap_or("");
        let Some(con_tag) = names.split('\n').position(|n| n == token) else {
            return alloc_nil();
        };
        let rest = if i < cells.len() {
            cells[i]
        } else {
            alloc_nil()
        };
        // A nullary constructor is its tag alone.
        let con = object::alloc_con(con_tag as i64, &[]);
        let pair = object::alloc_con(object::TUPLE, &[con, rest]);
        alloc_cons(pair, alloc_nil())
    }
}

/// Print a newline to stdout
#[no_mangle]
pub extern "C" fn bhc_print_newline() {
    if bhc_exception_pending() {
        return;
    }
    println!();
}

// ----------------------------------------------------------------------------
// String Memory Management
// ----------------------------------------------------------------------------

/// Free a string allocated by show functions
///
/// # Safety
///
/// `s` must be either null or a pointer previously returned by one of this
/// crate's string-producing FFI functions (i.e. created via `CString::into_raw`).
/// It must not have been freed already, and must not be used after this call.
#[no_mangle]
pub unsafe extern "C" fn bhc_free_string(s: *mut c_char) {
    if !s.is_null() {
        let _ = unsafe { std::ffi::CString::from_raw(s) };
    }
}

// ============================================================================
// Exception Handling
// ============================================================================
//
// BHC exceptions use thread-local storage to communicate exception state
// between bhc_throw and bhc_catch. This avoids unwinding across extern "C"
// boundaries, which is undefined behavior.
//
// Protocol:
//   1. bhc_catch saves the current exception state, calls the action.
//   2. If bhc_throw is called, it stores the exception pointer in TLS
//      and returns a sentinel null value.
//   3. bhc_catch checks TLS after the action returns; if an exception
//      was thrown, it invokes the handler.
//
// bhc_evaluate: Forces a value to WHNF (currently a no-op).
// bhc_mask/bhc_unmask: Async exception masking stubs.
// ============================================================================

use std::cell::Cell;

thread_local! {
    /// Thread-local exception state. `None` means no exception is pending.
    /// `Some(ptr)` means bhc_throw was called with the given exception pointer.
    static BHC_EXCEPTION: Cell<Option<*mut u8>> = const { Cell::new(None) };

    /// How many exception scopes (`catch`, `try`, `finally`, `bracket`'s use,
    /// `onException`, a forked thread's body) this thread is inside. At 0 a
    /// thrown exception can only end the program, so `bhc_throw` reports it
    /// at once instead of returning the sentinel into code that may read
    /// through it.
    static BHC_HANDLER_DEPTH: Cell<usize> = const { Cell::new(0) };

    /// Thread-local async exception masking state.
    /// 0 = Unmasked, 1 = MaskedInterruptible, 2 = MaskedUninterruptible.
    static BHC_MASK_STATE: Cell<i64> = const { Cell::new(0) };
}

/// Sentinel return value used by bhc_throw to indicate an exception was thrown.
/// bhc_catch checks for pending exceptions after the action returns.
const BHC_EXCEPTION_SENTINEL: *mut u8 = ptr::null_mut();

/// Whether a Haskell exception is currently pending — thrown (recorded in
/// `BHC_EXCEPTION` by `bhc_throw`/`error`) but not yet caught or reported.
///
/// bhc's exception model returns a sentinel instead of unwinding the stack, so
/// IO actions sequenced after a throw via `>>`/`>>=` still execute. To emulate
/// the short-circuit GHC gets from unwinding, the effectful IO primitives below
/// consult this and no-op while an exception is pending; the top-level
/// `bhc_handle_uncaught_exception` then reports it and exits non-zero. (Mirrors
/// the WASM backend's exception guard on its output functions.)
#[inline]
fn bhc_exception_pending() -> bool {
    BHC_EXCEPTION.with(|cell| cell.get().is_some())
}

/// Run `f` as an exception scope: an exception thrown inside it returns the
/// sentinel to the scope's owner instead of ending the program.
pub(crate) fn with_handler_scope<R>(f: impl FnOnce() -> R) -> R {
    BHC_HANDLER_DEPTH.with(|d| d.set(d.get() + 1));
    let result = f();
    BHC_HANDLER_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
    result
}

/// Make the rest of this (forked) thread an exception scope.
pub(crate) fn enter_thread_handler_scope() {
    BHC_HANDLER_DEPTH.with(|d| d.set(d.get() + 1));
}

/// Whether a Haskell exception is pending on this thread, for the concurrency
/// primitives, which must not block while one propagates.
pub(crate) fn exception_pending() -> bool {
    bhc_exception_pending()
}

/// Raise `exception` in this thread, for `throwTo`. An exception that is
/// already propagating wins.
pub(crate) fn raise_async(exception: *mut u8) {
    if !bhc_exception_pending() {
        bhc_throw(exception);
    }
}

/// A new `ThreadKilled`, which `killThread` throws.
pub(crate) fn thread_killed() -> *mut u8 {
    let text = CString::new(THREAD_KILLED_TEXT)
        .unwrap_or_default()
        .into_raw() as *mut u8;
    bhc_make_some_exception(EXC_TAG_ASYNC_EXCEPTION, text)
}

/// How `ThreadKilled` shows.
const THREAD_KILLED_TEXT: &str = "thread killed";

/// Whether `exc` is `ThreadKilled`, which ends a forked thread silently.
fn is_thread_killed(exc: *mut u8) -> bool {
    if bhc_exc_get_tag(exc) != EXC_TAG_ASYNC_EXCEPTION {
        return false;
    }
    let text = bhc_exc_get_payload(exc);
    !text.is_null()
        && unsafe { CStr::from_ptr(text as *const c_char) }.to_bytes()
            == THREAD_KILLED_TEXT.as_bytes()
}

/// End a forked thread's pending exception: report it on stderr and clear it.
/// Unlike [`bhc_handle_uncaught_exception`], the program keeps running. As in
/// GHC, `ThreadKilled` is not reported.
pub(crate) fn report_thread_exception() {
    let Some(exc) = BHC_EXCEPTION.with(|cell| cell.replace(None)) else {
        return;
    };
    if is_thread_killed(exc) {
        return;
    }
    let program = std::env::args().next().unwrap_or_else(|| "bhc".to_string());
    let msg_ptr = bhc_show_exception(exc);
    if msg_ptr.is_null() {
        eprintln!("{program}: <<exception>>");
    } else {
        eprintln!(
            "{program}: {}",
            unsafe { CStr::from_ptr(msg_ptr as *const c_char) }.to_string_lossy()
        );
    }
}

/// `Debug.Trace`: write `message` and a newline to stderr. Stdout is flushed
/// first, so a trace lands between the lines printed around it.
///
/// # Safety
///
/// `message` must be null or a NUL-terminated C string.
#[no_mangle]
pub unsafe extern "C" fn bhc_trace_message(message: *const c_char) {
    let _ = std::io::stdout().flush();
    let text = if message.is_null() {
        std::borrow::Cow::Borrowed("")
    } else {
        unsafe { CStr::from_ptr(message) }.to_string_lossy()
    };
    eprintln!("{text}");
}

/// 1 if a Haskell exception is pending on this thread, else 0. Unlike
/// [`bhc_exception_check`] it is not a preemption point, so pure code (a
/// memoized CAF deciding whether to cache its value) can ask.
#[no_mangle]
pub extern "C" fn bhc_exception_is_pending() -> i64 {
    i64::from(bhc_exception_pending())
}

/// C-ABI probe for compiled code: 1 if a Haskell exception is pending
/// (thrown and not yet caught), else 0. Codegen emits this check at
/// IO-bind boundaries so a thrown sentinel short-circuits the rest of a
/// do-chain instead of flowing into value code and being dereferenced.
#[no_mangle]
pub extern "C" fn bhc_exception_check() -> i64 {
    crate::concurrent::safe_point();
    i64::from(bhc_exception_pending())
}

// ============================================================================
// SomeException — Tagged Exception Type
// ============================================================================
//
// SomeException is a 2-word struct: [type_tag: i64, payload: *mut u8]
// The tag identifies the exception type for type-filtered catch:
//   0 = SomeException (catch-all)
//   1 = IOException
//   2 = ErrorCall
// The payload is the original exception value (typically a C-string message).
// ============================================================================

/// Exception type tag for catch-all (SomeException).
const EXC_TAG_SOME_EXCEPTION: i64 = 0;
/// Exception type tag for IOException.
const EXC_TAG_IO_EXCEPTION: i64 = 1;
/// Exception type tag for ErrorCall.
const EXC_TAG_ERROR_CALL: i64 = 2;
/// A handler for `SomeException`: catches everything, and is given the whole
/// exception object, which `show` can read whatever was thrown.
const EXC_TAG_WHOLE_EXCEPTION: i64 = 3;
/// `ArithException`, with its text as a C-string payload.
const EXC_TAG_ARITH_EXCEPTION: i64 = 4;
/// `AsyncException` (`ThreadKilled`), with its text as a C-string payload.
const EXC_TAG_ASYNC_EXCEPTION: i64 = 5;
/// Tags of exceptions of a program's own types begin here (codegen's
/// `user_exception_tag`: the base plus a hash of the type's name).
const EXC_TAG_USER_BASE: i64 = 1 << 32;

/// Throw an `ArithException`. The caller returns a placeholder, which the pending
/// exception stops from being used, as with every other throw.
fn throw_arith(message: &str) {
    let text = CString::new(message).unwrap_or_default().into_raw() as *mut u8;
    bhc_throw(bhc_make_some_exception(EXC_TAG_ARITH_EXCEPTION, text));
}

/// The value a handler or `Left` receives for `exc`. An `IOException` or
/// `ErrorCall` is the exception object itself, so it can be shown and rethrown;
/// any other thrown value is unwrapped to what was thrown.
fn exception_value(exc: *mut u8, type_tag: i64) -> *mut u8 {
    let tag = bhc_exc_get_tag(exc);
    if type_tag == EXC_TAG_WHOLE_EXCEPTION
        || tag == EXC_TAG_IO_EXCEPTION
        || tag == EXC_TAG_ERROR_CALL
        || tag == EXC_TAG_ARITH_EXCEPTION
        || tag == EXC_TAG_ASYNC_EXCEPTION
    {
        exc
    } else {
        bhc_exc_get_payload(exc)
    }
}

/// Whether a handler for `type_tag` catches `exc`.
fn exception_matches(exc: *mut u8, type_tag: i64) -> bool {
    type_tag == EXC_TAG_SOME_EXCEPTION
        || type_tag == EXC_TAG_WHOLE_EXCEPTION
        || bhc_exc_get_tag(exc) == type_tag
        // A handler for a program's own exception type also takes one thrown
        // where its type was not known (tag 0), as every handler used to.
        || (type_tag >= EXC_TAG_USER_BASE && bhc_exc_get_tag(exc) == EXC_TAG_SOME_EXCEPTION)
}

/// `fromException` at the type whose handler tag is `type_tag`: the value a
/// handler for that type would be given, or null when such a handler would
/// not catch `exc` (the same test as `catch`).
#[no_mangle]
pub extern "C" fn bhc_from_exception(exc: *mut u8, type_tag: i64) -> *mut u8 {
    if exc.is_null() {
        return std::ptr::null_mut();
    }
    if exception_matches(exc, type_tag) {
        exception_value(exc, type_tag)
    } else {
        std::ptr::null_mut()
    }
}

/// Allocate a SomeException struct with the given type tag and payload.
///
/// The struct is heap-allocated as 16 bytes: [i64 tag, *mut u8 payload].
///
/// # Arguments
///
/// * `type_tag` - Exception type tag (0=SomeException, 1=IOException, 2=ErrorCall).
/// * `payload` - Pointer to the exception payload (typically a C-string message).
///
/// # Returns
///
/// Pointer to the allocated SomeException struct.
#[no_mangle]
pub extern "C" fn bhc_make_some_exception(type_tag: i64, payload: *mut u8) -> *mut u8 {
    make_exception(type_tag, payload, ptr::null())
}

/// [`bhc_make_some_exception`] for a value of a program's own exception type,
/// with the show descriptor of its type (null when its `Show` cannot be
/// called from the RTS). `show` of the `SomeException`, `displayException`
/// and the message of an uncaught one then show the value, as GHC's do; they
/// printed `<<exception>>`.
#[no_mangle]
pub extern "C" fn bhc_make_user_exception(
    type_tag: i64,
    payload: *mut u8,
    desc: *const ShowTypeDesc,
) -> *mut u8 {
    make_exception(type_tag, payload, desc)
}

/// An exception object, registered in [`exception_objects`] with `desc`.
fn make_exception(type_tag: i64, payload: *mut u8, desc: *const ShowTypeDesc) -> *mut u8 {
    // An exception is laid out as a one-field constructor whose tag is its
    // type tag.
    // SAFETY: the payload is the caller's to vouch for.
    let exc = unsafe { object::alloc_con(type_tag, &[payload]) };
    exception_objects()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(exc as usize, desc as usize);
    exc
}

/// Every exception object [`bhc_make_some_exception`] built, with the address
/// of its value's show descriptor (0 when there is none). A heap object is
/// never freed (the allocator does not collect), so an address in the map
/// stays an exception object. A thrown value that is not one of these (a
/// raw value from `throw`) is not in it, so its layout is never guessed at.
fn exception_objects() -> &'static std::sync::Mutex<std::collections::HashMap<usize, usize>> {
    static OBJECTS: std::sync::OnceLock<std::sync::Mutex<std::collections::HashMap<usize, usize>>> =
        std::sync::OnceLock::new();
    OBJECTS.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
}

/// The exception object to throw for `value` when the thrower's type is not
/// known (`throwIO e` under `Exception e =>`): `value` itself when it already
/// is one (an `IOException` from `userError`, an `ErrorCall`, a wrapped user
/// exception), else `value` wrapped as an untyped exception (#174).
#[no_mangle]
pub extern "C" fn bhc_exception_from_value(value: *mut u8) -> *mut u8 {
    let known = exception_objects()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .contains_key(&(value as usize));
    if known {
        value
    } else {
        bhc_make_some_exception(EXC_TAG_SOME_EXCEPTION, value)
    }
}

/// `toException value` where the type is a variable, from its `Exception`
/// dictionary: `value` itself when it already is an exception object, else
/// `value` wrapped with its type's handler tag and show descriptor. A type
/// with no tag (`type_tag` negative) is wrapped as an untyped exception.
#[no_mangle]
pub extern "C" fn bhc_to_exception(
    type_tag: i64,
    desc: *const ShowTypeDesc,
    value: *mut u8,
) -> *mut u8 {
    let known = exception_objects()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .contains_key(&(value as usize));
    if known {
        value
    } else if type_tag >= EXC_TAG_USER_BASE {
        bhc_make_user_exception(type_tag, value, desc)
    } else {
        bhc_make_some_exception(EXC_TAG_SOME_EXCEPTION, value)
    }
}

/// The text of `userError msg`, as GHC shows it: `user error (msg)`.
///
/// # Safety
///
/// `msg` must be a valid NUL-terminated C string.
#[no_mangle]
pub unsafe extern "C" fn bhc_user_error_text(msg: *const c_char) -> *mut u8 {
    let msg = unsafe { CStr::from_ptr(msg) }.to_string_lossy();
    CString::new(format!("user error ({msg})"))
        .map(|text| text.into_raw() as *mut u8)
        .unwrap_or(ptr::null_mut())
}

/// Get the type tag from a SomeException pointer.
///
/// # Arguments
///
/// * `exc` - Pointer to a SomeException struct.
///
/// # Returns
///
/// The exception type tag (0=SomeException, 1=IOException, 2=ErrorCall).
#[no_mangle]
pub extern "C" fn bhc_exc_get_tag(exc: *mut u8) -> i64 {
    if exc.is_null() {
        return EXC_TAG_SOME_EXCEPTION;
    }
    unsafe { object::tag(exc) }
}

/// Get the payload from a SomeException pointer.
///
/// # Arguments
///
/// * `exc` - Pointer to a SomeException struct.
///
/// # Returns
///
/// The payload pointer from the exception.
#[no_mangle]
pub extern "C" fn bhc_exc_get_payload(exc: *mut u8) -> *mut u8 {
    if exc.is_null() {
        return ptr::null_mut();
    }
    unsafe { object::field(exc, 0) }
}

/// Get a human-readable string representation of a SomeException.
///
/// # Arguments
///
/// * `exc` - Pointer to a SomeException struct.
///
/// # Returns
///
/// A heap-allocated C-string describing the exception.
#[no_mangle]
pub extern "C" fn bhc_show_exception(exc: *mut u8) -> *mut u8 {
    if exc.is_null() {
        let msg = CString::new("<<unknown exception>>").unwrap();
        return msg.into_raw() as *mut u8;
    }
    let tag = bhc_exc_get_tag(exc);
    let payload = bhc_exc_get_payload(exc);

    // Only IO exceptions and `ErrorCall` are constructed by
    // `bhc_make_some_exception` with a C-string payload; for those the payload
    // is safe to read as a NUL-terminated string. Anything else reaching the
    // top-level handler is a raw Haskell exception value thrown via
    // `throw`/`throwError` (e.g. pandoc's `PandocError`): its first word is the
    // value's own constructor tag, not one of ours, and its "payload" slot is an
    // arbitrary boxed field — dereferencing it as a C-string walks off into
    // unmapped memory and segfaults the handler (which is how an uncaught
    // `PandocError` crashed instead of reporting). Report those generically
    // rather than guessing at a layout we do not own.
    let msg = match tag {
        EXC_TAG_IO_EXCEPTION
        | EXC_TAG_ERROR_CALL
        | EXC_TAG_ARITH_EXCEPTION
        | EXC_TAG_ASYNC_EXCEPTION => {
            if payload.is_null() {
                "<null>".to_string()
            } else {
                unsafe { CStr::from_ptr(payload as *const c_char) }
                    .to_str()
                    .unwrap_or("<invalid utf8>")
                    .to_string()
            }
        }
        _ => {
            let desc = exception_objects()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(&(exc as usize))
                .copied()
                .unwrap_or(0) as *const ShowTypeDesc;
            if desc.is_null() {
                "<<exception>>".to_string()
            } else {
                // SAFETY: `desc` is the descriptor compiled code built for
                // the type of the value it wrapped in this object.
                unsafe { show_any(bhc_force(payload), &*desc) }
            }
        }
    };

    CString::new(msg)
        .map(|cs| cs.into_raw() as *mut u8)
        .unwrap_or(ptr::null_mut())
}

/// Handle an uncaught Haskell exception at the top level.
///
/// `error`, `throwIO`, and friends record the thrown exception in thread-local
/// storage and return a sentinel rather than unwinding. Generated code calls
/// this after `main` returns: if an exception is still pending (it escaped all
/// `catch` scopes), print it to stderr and terminate with a non-zero status,
/// mirroring GHC's behavior for an uncaught exception. If nothing is pending it
/// returns and normal shutdown proceeds.
#[no_mangle]
pub extern "C" fn bhc_handle_uncaught_exception() {
    let pending = BHC_EXCEPTION.with(|cell| cell.replace(None));
    if let Some(exc) = pending {
        let msg_ptr = bhc_show_exception(exc);
        let msg = if msg_ptr.is_null() {
            "<<exception>>".to_string()
        } else {
            unsafe { CStr::from_ptr(msg_ptr as *const c_char) }
                .to_str()
                .unwrap_or("<invalid utf8>")
                .to_string()
        };
        let program = std::env::args().next().unwrap_or_else(|| "bhc".to_string());
        eprintln!("{program}: {msg}");
        bhc_shutdown();
        std::process::exit(1);
    }
}

/// Type-filtered exception catch.
///
/// Runs `action_fn(action_env)`. If an exception is thrown, checks its type tag
/// against `type_tag`. If they match (or `type_tag == 0` for catch-all), invokes
/// the handler with the exception payload. If the tag doesn't match, re-throws.
///
/// # Arguments
///
/// * `action_fn` - Function pointer for the IO action.
/// * `action_env` - Environment/closure pointer for the action.
/// * `handler_fn` - Function pointer for the exception handler.
/// * `handler_env` - Environment/closure pointer for the handler.
/// * `type_tag` - Exception type to catch (0=all, 1=IOException, 2=ErrorCall).
///
/// # Returns
///
/// The result of either the action or the handler.
#[no_mangle]
pub extern "C" fn bhc_catch_typed(
    action_fn: extern "C" fn(*mut u8) -> *mut u8,
    action_env: *mut u8,
    handler_fn: extern "C" fn(*mut u8, *mut u8) -> *mut u8,
    handler_env: *mut u8,
    type_tag: i64,
) -> *mut u8 {
    // Save any pre-existing exception state
    let saved = BHC_EXCEPTION.with(|cell| cell.replace(None));

    // Run the action
    let result = with_handler_scope(|| action_fn(action_env));

    // Check if an exception was thrown during the action
    let thrown = BHC_EXCEPTION.with(|cell| cell.replace(None));

    match thrown {
        Some(exc_ptr) => {
            // Get the tag of the thrown exception
            if exception_matches(exc_ptr, type_tag) {
                handler_fn(handler_env, exception_value(exc_ptr, type_tag))
            } else {
                // Tag doesn't match — re-throw the exception
                rethrow(exc_ptr)
            }
        }
        None => {
            // No exception — restore saved state and return result
            if saved.is_some() {
                BHC_EXCEPTION.with(|cell| cell.set(saved));
            }
            result
        }
    }
}

/// Allocate a one-field constructor cell `[i64 tag, field]` — `Left x` (tag 0)
/// or `Right x` (tag 1) of `Either`.
unsafe fn alloc_con1(tag: i64, field: *mut u8) -> *mut u8 {
    // SAFETY: forwarded to the caller; see `bhc_rts_alloc::object`.
    unsafe { object::alloc_con(tag, &[field]) }
}

/// Run an IO action and reify a matching exception as `Left`:
/// `tryIOError :: IO a -> IO (Either IOError a)` with `type_tag` 1.
///
/// Returns `Right result` when the action completes, `Left payload` when it
/// throws an exception whose tag matches `type_tag` (0 matches any), and
/// re-throws (returning the sentinel with the exception still pending) for
/// any other exception — the same filtering as [`bhc_catch_typed`].
#[no_mangle]
pub extern "C" fn bhc_try_typed(
    action_fn: extern "C" fn(*mut u8) -> *mut u8,
    action_env: *mut u8,
    type_tag: i64,
) -> *mut u8 {
    let saved = BHC_EXCEPTION.with(|cell| cell.replace(None));
    let result = with_handler_scope(|| action_fn(action_env));
    let thrown = BHC_EXCEPTION.with(|cell| cell.replace(None));
    match thrown {
        Some(exc_ptr) => {
            if exception_matches(exc_ptr, type_tag) {
                unsafe { alloc_con1(0, exception_value(exc_ptr, type_tag)) }
            } else {
                rethrow(exc_ptr)
            }
        }
        None => {
            if saved.is_some() {
                BHC_EXCEPTION.with(|cell| cell.set(saved));
            }
            unsafe { alloc_con1(1, result) }
        }
    }
}

/// Throw a Haskell exception.
///
/// Stores the exception pointer in thread-local storage and aborts the
/// current computation by returning a sentinel value. When called from
/// within a bhc_catch scope, the catch handler will be invoked.
///
/// # Arguments
///
/// * `exception_ptr` - Pointer to the Haskell exception value on the heap.
///
/// # Safety
///
/// `exception_ptr` must be a valid pointer to a heap-allocated Haskell value.
/// This function diverges (never returns normally to the caller) by using
/// longjmp-style control flow via the RTS.
#[no_mangle]
pub extern "C" fn bhc_throw(exception_ptr: *mut u8) -> *mut u8 {
    rethrow(exception_ptr)
}

/// Make `exception` the pending one and return the sentinel, or, outside
/// every exception scope, report it and end the program as GHC does for an
/// uncaught exception. Returning the sentinel there left it to flow into
/// code that reads through it: `putStrLn (f x)` with `f x` hitting `error`
/// segfaulted in the print loop instead of printing the message.
fn rethrow(exception: *mut u8) -> *mut u8 {
    BHC_EXCEPTION.with(|cell| cell.set(Some(exception)));
    if BHC_HANDLER_DEPTH.with(Cell::get) == 0 && !cfg!(test) {
        bhc_handle_uncaught_exception();
    }
    BHC_EXCEPTION_SENTINEL
}

/// Catch a Haskell exception (catch-all).
///
/// Delegates to `bhc_catch_typed` with `type_tag = 0` (SomeException),
/// which catches all exception types.
///
/// # Arguments
///
/// * `action_fn` - Function pointer for the IO action to run.
/// * `action_env` - Environment/closure pointer for the action.
/// * `handler_fn` - Function pointer for the exception handler.
/// * `handler_env` - Environment/closure pointer for the handler.
///
/// # Returns
///
/// The result of either the action or the handler.
///
/// # Safety
///
/// All function pointers and environment pointers must be valid.
#[no_mangle]
pub extern "C" fn bhc_catch(
    action_fn: extern "C" fn(*mut u8) -> *mut u8,
    action_env: *mut u8,
    handler_fn: extern "C" fn(*mut u8, *mut u8) -> *mut u8,
    handler_env: *mut u8,
) -> *mut u8 {
    bhc_catch_typed(
        action_fn,
        action_env,
        handler_fn,
        handler_env,
        EXC_TAG_SOME_EXCEPTION,
    )
}

/// Force a value to Weak Head Normal Form.
///
/// Currently a no-op since BHC eagerly evaluates to WHNF.
/// This exists for `Control.Exception.evaluate` support.
///
/// # Arguments
///
/// * `val` - Pointer to the value to evaluate.
///
/// # Returns
///
/// The same pointer (value is already in WHNF).
#[no_mangle]
pub extern "C" fn bhc_evaluate(val: *mut u8) -> *mut u8 {
    val
}

/// Execute an IO action with guaranteed cleanup.
///
/// Runs `action_fn(action_env)`. Regardless of whether the action succeeds
/// or throws, `cleanup_fn(cleanup_env)` is always executed afterward.
/// If the action threw an exception, the exception is re-thrown after cleanup.
///
/// Implements Haskell's `finally :: IO a -> IO b -> IO a`.
///
/// # Arguments
///
/// * `action_fn` - Function pointer for the IO action.
/// * `action_env` - Environment/closure pointer for the action.
/// * `cleanup_fn` - Function pointer for the cleanup action.
/// * `cleanup_env` - Environment/closure pointer for the cleanup.
///
/// # Returns
///
/// The result of the action if no exception occurred.
#[no_mangle]
pub extern "C" fn bhc_finally(
    action_fn: extern "C" fn(*mut u8) -> *mut u8,
    action_env: *mut u8,
    cleanup_fn: extern "C" fn(*mut u8) -> *mut u8,
    cleanup_env: *mut u8,
) -> *mut u8 {
    // Save any pre-existing exception state
    let saved = BHC_EXCEPTION.with(|cell| cell.replace(None));

    // Run the action
    let result = with_handler_scope(|| action_fn(action_env));

    // Check if an exception was thrown
    let thrown = BHC_EXCEPTION.with(|cell| cell.replace(None));

    // Always run cleanup
    let _ = cleanup_fn(cleanup_env);

    match thrown {
        Some(exc_ptr) => {
            // Exception was thrown — re-throw after cleanup
            rethrow(exc_ptr)
        }
        None => {
            // No exception — restore saved state and return result
            if saved.is_some() {
                BHC_EXCEPTION.with(|cell| cell.set(saved));
            }
            result
        }
    }
}

/// Execute an IO action, running a handler only if an exception occurs.
///
/// Runs `action_fn(action_env)`. If the action throws an exception,
/// `handler_fn(handler_env)` is executed before re-throwing the exception.
/// Unlike `catch`, the exception is always re-thrown.
///
/// Implements Haskell's `onException :: IO a -> IO b -> IO a`.
///
/// # Arguments
///
/// * `action_fn` - Function pointer for the IO action.
/// * `action_env` - Environment/closure pointer for the action.
/// * `handler_fn` - Function pointer for the exception handler.
/// * `handler_env` - Environment/closure pointer for the handler.
///
/// # Returns
///
/// The result of the action if no exception occurred.
#[no_mangle]
pub extern "C" fn bhc_on_exception(
    action_fn: extern "C" fn(*mut u8) -> *mut u8,
    action_env: *mut u8,
    handler_fn: extern "C" fn(*mut u8) -> *mut u8,
    handler_env: *mut u8,
) -> *mut u8 {
    // Save any pre-existing exception state
    let saved = BHC_EXCEPTION.with(|cell| cell.replace(None));

    // Run the action
    let result = with_handler_scope(|| action_fn(action_env));

    // Check if an exception was thrown
    let thrown = BHC_EXCEPTION.with(|cell| cell.replace(None));

    match thrown {
        Some(exc_ptr) => {
            // Exception was thrown — run handler, then re-throw
            let _ = handler_fn(handler_env);
            rethrow(exc_ptr)
        }
        None => {
            // No exception — restore saved state and return result
            if saved.is_some() {
                BHC_EXCEPTION.with(|cell| cell.set(saved));
            }
            result
        }
    }
}

/// Acquire-use-release pattern with guaranteed cleanup.
///
/// Runs `acquire_fn(acquire_env)` to get a resource, then
/// `use_fn(use_env, resource)` to use it, and always runs
/// `release_fn(release_env, resource)` afterward (even on exception).
///
/// Implements Haskell's `bracket :: IO a -> (a -> IO b) -> (a -> IO c) -> IO c`.
///
/// # Arguments
///
/// * `acquire_fn` - Function pointer that acquires the resource.
/// * `acquire_env` - Environment/closure pointer for acquire.
/// * `release_fn` - Function pointer that releases the resource (takes env + resource).
/// * `release_env` - Environment/closure pointer for release.
/// * `use_fn` - Function pointer that uses the resource (takes env + resource).
/// * `use_env` - Environment/closure pointer for use.
///
/// # Returns
///
/// The result of use_fn if no exception occurred.
#[no_mangle]
pub extern "C" fn bhc_bracket(
    acquire_fn: extern "C" fn(*mut u8) -> *mut u8,
    acquire_env: *mut u8,
    release_fn: extern "C" fn(*mut u8, *mut u8) -> *mut u8,
    release_env: *mut u8,
    use_fn: extern "C" fn(*mut u8, *mut u8) -> *mut u8,
    use_env: *mut u8,
) -> *mut u8 {
    // Acquire the resource
    let resource = acquire_fn(acquire_env);

    // Check if acquire threw
    let acquire_thrown = BHC_EXCEPTION.with(|cell| cell.replace(None));
    if let Some(exc_ptr) = acquire_thrown {
        return rethrow(exc_ptr);
    }

    // Use the resource
    let result = with_handler_scope(|| use_fn(use_env, resource));

    // Check if use threw
    let use_thrown = BHC_EXCEPTION.with(|cell| cell.replace(None));

    // Always release (even on exception)
    let _ = release_fn(release_env, resource);

    match use_thrown {
        Some(exc_ptr) => {
            // Use threw — re-throw after release
            rethrow(exc_ptr)
        }
        None => result,
    }
}

/// Set this thread's async exception masking state, and let the scheduler
/// know: it defers an exception thrown to a masked thread and raises it once
/// the thread unmasks.
fn set_mask_state(state: i64) {
    BHC_MASK_STATE.with(|cell| cell.set(state));
    crate::concurrent::mask_changed(state);
}

/// This thread's async exception masking state.
pub(crate) fn current_mask_state() -> i64 {
    BHC_MASK_STATE.with(|cell| cell.get())
}

/// Start a forked thread in its parent's masking state. The scheduler records
/// it for the thread itself.
pub(crate) fn init_mask_state(state: i64) {
    BHC_MASK_STATE.with(|cell| cell.set(state));
}

/// Masking state constants matching Haskell's MaskingState constructors.
const MASK_UNMASKED: i64 = 0;
const MASK_INTERRUPTIBLE: i64 = 1;
const MASK_UNINTERRUPTIBLE: i64 = 2;

/// Get the current async exception masking state.
///
/// Returns 0 (Unmasked), 1 (MaskedInterruptible), or 2 (MaskedUninterruptible).
#[no_mangle]
pub extern "C" fn bhc_get_masking_state() -> i64 {
    BHC_MASK_STATE.with(|cell| cell.get())
}

/// `System.Posix.Terminal.queryTerminal :: Fd -> IO Bool` — whether the file
/// descriptor refers to a terminal. Returns 1 (True) or 0 (False). Only the
/// standard descriptors are recognised; any other fd answers False (pandoc only
/// ever asks about stdout, to decide whether to colourise diagnostics).
#[no_mangle]
pub extern "C" fn bhc_query_terminal(fd: i64) -> i64 {
    use std::io::IsTerminal;
    let is_tty = match fd {
        0 => std::io::stdin().is_terminal(),
        1 => std::io::stdout().is_terminal(),
        2 => std::io::stderr().is_terminal(),
        _ => false,
    };
    i64::from(is_tty)
}

/// Set the async exception masking state.
#[no_mangle]
pub extern "C" fn bhc_set_masking_state(state: i64) {
    set_mask_state(state);
}

// ----------------------------------------------------------------------------
// `mask` under the closure IO model
// ----------------------------------------------------------------------------
//
// Under the closure model an IO expression evaluates to an action closure
// (`{code, arity, env...}`, run by calling `code(closure)`), so `mask`'s body
// must be RUN inside the masked region, not merely evaluated there. Codegen
// brackets the run with `bhc_mask_enter`/`bhc_mask_exit` and hands the body a
// `restore` built by `bhc_make_restore`.

/// Allocate a closure the runtime itself provides the code for.
///
/// # Safety
///
/// `code` must take the closure and then `arity` arguments.
unsafe fn alloc_closure(code: *const u8, arity: usize, captured: &[*mut u8]) -> *mut u8 {
    let closure = bhc_alloc(object::closure_size(captured.len()));
    // SAFETY: `closure` has room for the header and the captured values.
    unsafe { object::init_closure(closure, code, arity, captured) };
    closure
}

/// The `restore` function `mask` passes to its body: a one-argument function
/// closure over the masking state to restore.
fn restore_fn(
    code: unsafe extern "C" fn(*mut u8, *mut u8) -> *mut u8,
    saved_state: i64,
) -> *mut u8 {
    // SAFETY: `code` takes the closure and one argument; the captured value
    // is a scalar in the word.
    unsafe { alloc_closure(code as *const u8, 1, &[saved_state as usize as *mut u8]) }
}

/// Run an IO action closure.
///
/// # Safety
///
/// `action` must be an evaluated IO action closure, or null: an action that
/// threw while it was evaluated (`restore (error "…")`) is the exception
/// sentinel, which is passed on.
unsafe fn run_action_closure(action: *mut u8) -> *mut u8 {
    if action.is_null() {
        return ptr::null_mut();
    }
    // SAFETY: an action's code takes the closure alone.
    unsafe {
        let code: unsafe extern "C" fn(*mut u8) -> *mut u8 =
            std::mem::transmute(object::closure_code(action));
        code(action)
    }
}

/// Enter a masked region: set the masking state to `state` and return the
/// previous one, which `bhc_mask_exit` restores.
#[no_mangle]
pub extern "C" fn bhc_mask_enter(state: i64) -> i64 {
    let old = BHC_MASK_STATE.with(|cell| cell.get());
    set_mask_state(state);
    old
}

/// Leave a masked region entered with `bhc_mask_enter`.
#[no_mangle]
pub extern "C" fn bhc_mask_exit(old_state: i64) {
    set_mask_state(old_state);
}

/// The `restore` function for a `mask` entered from `saved_state`.
#[no_mangle]
pub extern "C" fn bhc_make_restore(saved_state: i64) -> *mut u8 {
    restore_fn(restore_apply, saved_state)
}

/// Apply `restore` to an action: build the action that runs it unmasked (or
/// under whatever state `mask` was entered from).
///
/// # Safety
///
/// `closure` must be a `restore` closure from `bhc_make_restore`.
unsafe extern "C" fn restore_apply(closure: *mut u8, inner: *mut u8) -> *mut u8 {
    // SAFETY: a `restore` closure captures the saved masking state. The
    // action built here runs `inner` under it: it captures both.
    unsafe {
        let saved_state = object::closure_captured(closure, 0);
        alloc_closure(restore_run as *const u8, 0, &[inner, saved_state])
    }
}

/// Run a `restore action`: the inner action under the saved masking state,
/// then the current state again.
///
/// # Safety
///
/// `action` must be a closure from `restore_apply`, whose first captured
/// value is an IO action closure or a thunk evaluating to one.
unsafe extern "C" fn restore_run(action: *mut u8) -> *mut u8 {
    let (inner, saved_state) = unsafe {
        (
            object::closure_captured(action, 0),
            object::closure_captured(action, 1) as usize as i64,
        )
    };
    let current = BHC_MASK_STATE.with(|cell| cell.get());
    set_mask_state(saved_state);
    let result = unsafe { run_action_closure(bhc_force(inner)) };
    set_mask_state(current);
    result
}

/// Mask asynchronous exceptions (simple form, for `mask_`).
///
/// Saves the current masking state, sets it to MaskedInterruptible,
/// runs the action, then restores the previous state.
#[no_mangle]
pub extern "C" fn bhc_mask(
    action_fn: extern "C" fn(*mut u8) -> *mut u8,
    action_env: *mut u8,
) -> *mut u8 {
    let old_state = BHC_MASK_STATE.with(|cell| cell.get());
    set_mask_state(MASK_INTERRUPTIBLE);
    let result = action_fn(action_env);
    set_mask_state(old_state);
    result
}

/// Unmask asynchronous exceptions (restore function for `mask`).
///
/// Saves the current masking state, sets it to the given state,
/// runs the action, then restores the previous state.
#[no_mangle]
pub extern "C" fn bhc_unmask(
    action_fn: extern "C" fn(*mut u8) -> *mut u8,
    action_env: *mut u8,
) -> *mut u8 {
    let old_state = BHC_MASK_STATE.with(|cell| cell.get());
    set_mask_state(MASK_UNMASKED);
    let result = action_fn(action_env);
    set_mask_state(old_state);
    result
}

/// Mask with uninterruptible state (simple form, for `uninterruptibleMask_`).
#[no_mangle]
pub extern "C" fn bhc_uninterruptible_mask(
    action_fn: extern "C" fn(*mut u8) -> *mut u8,
    action_env: *mut u8,
) -> *mut u8 {
    let old_state = BHC_MASK_STATE.with(|cell| cell.get());
    set_mask_state(MASK_UNINTERRUPTIBLE);
    let result = action_fn(action_env);
    set_mask_state(old_state);
    result
}

/// Run a `mask`/`uninterruptibleMask` body under the eager IO model.
///
/// `body` is the body's function closure, `(IO a -> IO a) -> IO b`, called
/// with a `restore` closure (`fn(closure, arg)`, the closure convention).
/// Under the eager model calling it runs it, so the masking state is set
/// around the call.
fn mask_with_restore_eager(body: *mut u8, state: i64) -> *mut u8 {
    let old_state = BHC_MASK_STATE.with(|cell| cell.get());
    set_mask_state(state);
    let restore = restore_fn(restore_apply_eager, old_state);
    let result = unsafe {
        let code: unsafe extern "C" fn(*mut u8, *mut u8) -> *mut u8 =
            std::mem::transmute(object::closure_code(body));
        code(body, restore)
    };
    set_mask_state(old_state);
    result
}

/// `restore` under the eager IO model. An IO argument has already run by
/// the time a function receives it (the eager model evaluates arguments),
/// so `restore` can only pass its result through: the action ran under the
/// masked state rather than the restored one.
///
/// # Safety
///
/// Called through the closure convention with a `restore` closure.
unsafe extern "C" fn restore_apply_eager(_closure: *mut u8, result: *mut u8) -> *mut u8 {
    result
}

/// Mask with restore function (for `mask`) under the eager IO model.
///
/// The first argument is ignored (kept for the declared signature); `body`
/// is the body's function closure.
#[no_mangle]
pub extern "C" fn bhc_mask_with_restore(_body_fn: *mut u8, body: *mut u8) -> *mut u8 {
    mask_with_restore_eager(body, MASK_INTERRUPTIBLE)
}

/// Uninterruptible mask with restore function (for `uninterruptibleMask`)
/// under the eager IO model.
#[no_mangle]
pub extern "C" fn bhc_uninterruptible_mask_with_restore(
    _body_fn: *mut u8,
    body: *mut u8,
) -> *mut u8 {
    mask_with_restore_eager(body, MASK_UNINTERRUPTIBLE)
}

// ============================================================================
// Handle-based IO
// ============================================================================
//
// Handles use sentinel pointers for standard streams:
//   1 = stdin, 2 = stdout, 3 = stderr
// Real file handles are heap-allocated BhcHandle structs leaked as *mut u8.
// ============================================================================

use std::io::{Read, Seek, Write};

use bhc_rts_alloc::handle::{
    Handle as BhcHandle, STDERR as HANDLE_STDERR, STDIN as HANDLE_STDIN, STDOUT as HANDLE_STDOUT,
};

/// The standard streams' handles. They are heap objects like an opened
/// file's handle, told apart by the stream they name.
static STDIN_HANDLE: BhcHandle = BhcHandle::standard(HANDLE_STDIN);
static STDOUT_HANDLE: BhcHandle = BhcHandle::standard(HANDLE_STDOUT);
static STDERR_HANDLE: BhcHandle = BhcHandle::standard(HANDLE_STDERR);

/// Which stream a handle is: 0 for an opened file (or null), otherwise one
/// of the `HANDLE_STD*` numbers.
fn handle_stream(handle: *mut u8) -> usize {
    // SAFETY: every handle compiled code holds came from this module.
    unsafe { bhc_rts_alloc::handle::stream(handle) }
}

/// Whether `handle` is one of the standard streams.
fn is_sentinel(handle: *mut u8) -> bool {
    handle_stream(handle) != 0
}

fn get_bhc_handle(handle: *mut u8) -> Option<&'static mut BhcHandle> {
    if handle.is_null() || is_sentinel(handle) {
        None
    } else {
        Some(unsafe { &mut *(handle as *mut BhcHandle) })
    }
}

// ----------------------------------------------------------------------------
// Standard handle accessors
// ----------------------------------------------------------------------------

/// The stdin handle.
#[no_mangle]
pub extern "C" fn bhc_stdin() -> *mut u8 {
    std::ptr::addr_of!(STDIN_HANDLE) as *mut u8
}

/// Whether `handle` is the stdin handle.
pub(crate) fn is_stdin_handle(handle: *mut u8) -> bool {
    handle_stream(handle) == HANDLE_STDIN
}

/// The stdout handle.
#[no_mangle]
pub extern "C" fn bhc_stdout() -> *mut u8 {
    std::ptr::addr_of!(STDOUT_HANDLE) as *mut u8
}

/// The stderr handle.
#[no_mangle]
pub extern "C" fn bhc_stderr() -> *mut u8 {
    std::ptr::addr_of!(STDERR_HANDLE) as *mut u8
}

// ----------------------------------------------------------------------------
// File open / close
// ----------------------------------------------------------------------------

/// Open a file and return a handle pointer.
///
/// Mode: 0=ReadMode, 1=WriteMode, 2=AppendMode, 3=ReadWriteMode.
/// Raises an `IOException` if the file cannot be opened.
///
/// # Safety
///
/// `path` must be either null or a pointer to a valid, NUL-terminated C string
/// that remains valid for the duration of the call.
#[no_mangle]
pub unsafe extern "C" fn bhc_open_file(path: *const c_char, mode: c_int) -> *mut u8 {
    if path.is_null() {
        return ptr::null_mut();
    }
    let path_str = match unsafe { CStr::from_ptr(path) }.to_str() {
        Ok(s) => s,
        Err(_) => return ptr::null_mut(),
    };

    let (file_result, readable, writable) = match mode {
        0 => (std::fs::File::open(path_str), true, false),
        1 => (std::fs::File::create(path_str), false, true),
        2 => (
            std::fs::OpenOptions::new()
                .append(true)
                .create(true)
                .open(path_str),
            false,
            true,
        ),
        3 => (
            std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open(path_str),
            true,
            true,
        ),
        _ => return ptr::null_mut(),
    };

    match file_result {
        Ok(file) => {
            let handle = Box::new(BhcHandle::on_file(file, readable, writable));
            Box::into_raw(handle) as *mut u8
        }
        Err(e) => throw_io_error(path_str, "openFile", &e),
    }
}

/// Close a handle. No-op for standard stream sentinels.
///
/// # Safety
///
/// `handle` must be null, a standard-stream sentinel returned by `bhc_stdin`/
/// `bhc_stdout`/`bhc_stderr`, or a non-null handle previously returned by
/// `bhc_open_file`. A non-sentinel handle must point to a live `BhcHandle`.
#[no_mangle]
pub unsafe extern "C" fn bhc_close_handle(handle: *mut u8) {
    if handle.is_null() || is_sentinel(handle) {
        return;
    }
    let bh = unsafe { &mut *(handle as *mut BhcHandle) };
    bh.file = None;
    bh.closed = true;
    // Note: We intentionally don't free the BhcHandle here to avoid
    // use-after-free if code still holds a reference. The memory will
    // be reclaimed on process exit.
}

// ----------------------------------------------------------------------------
// Reading
// ----------------------------------------------------------------------------

/// Read a single character from a handle.
/// Returns the character code, or -1 on EOF/error.
///
/// # Safety
///
/// `handle` must be null, a standard-stream sentinel, or a non-null handle
/// previously returned by `bhc_open_file` that points to a live `BhcHandle`.
#[no_mangle]
pub unsafe extern "C" fn bhc_hGetChar(handle: *mut u8) -> c_int {
    let h = handle_stream(handle);
    if h == HANDLE_STDIN {
        let mut buf = [0u8; 1];
        match crate::concurrent::outside_baton(|| std::io::stdin().read(&mut buf)) {
            Ok(1) => buf[0] as c_int,
            _ => -1,
        }
    } else if let Some(bh) = get_bhc_handle(handle) {
        if let Some(ref mut f) = bh.file {
            let mut buf = [0u8; 1];
            match f.read(&mut buf) {
                Ok(1) => buf[0] as c_int,
                _ => -1,
            }
        } else {
            -1
        }
    } else {
        -1
    }
}

/// Read a line from a handle. Returns a heap-allocated C string, or null on EOF/error.
/// Reads byte-by-byte to avoid BufReader consuming ahead of the file position.
///
/// # Safety
///
/// `handle` must be null, a standard-stream sentinel, or a non-null handle
/// previously returned by `bhc_open_file` that points to a live `BhcHandle`.
#[no_mangle]
pub unsafe extern "C" fn bhc_hGetLine(handle: *mut u8) -> *mut c_char {
    let h = handle_stream(handle);

    if h == HANDLE_STDIN {
        let mut line = String::new();
        match crate::concurrent::outside_baton(|| std::io::stdin().read_line(&mut line)) {
            Ok(0) => return ptr::null_mut(),
            Ok(_) => {
                if line.ends_with('\n') {
                    line.pop();
                    if line.ends_with('\r') {
                        line.pop();
                    }
                }
                return CString::new(line).map_or(ptr::null_mut(), |cs| cs.into_raw());
            }
            Err(_) => return ptr::null_mut(),
        }
    }

    if let Some(bh) = get_bhc_handle(handle) {
        if let Some(ref mut f) = bh.file {
            let mut line = Vec::new();
            let mut buf = [0u8; 1];
            let mut bytes_read = 0usize;
            loop {
                match f.read(&mut buf) {
                    Ok(0) => break, // EOF
                    Ok(_) => {
                        bytes_read += 1;
                        if buf[0] == b'\n' {
                            break;
                        }
                        line.push(buf[0]);
                    }
                    Err(_) => break,
                }
            }
            // If nothing was read at all, we're at EOF
            if bytes_read == 0 {
                return ptr::null_mut();
            }
            // Remove trailing \r if present
            if line.last() == Some(&b'\r') {
                line.pop();
            }
            match CString::new(line) {
                Ok(cs) => cs.into_raw(),
                Err(_) => ptr::null_mut(),
            }
        } else {
            ptr::null_mut()
        }
    } else {
        ptr::null_mut()
    }
}

/// Read all remaining contents from a handle. Returns heap-allocated C string.
///
/// # Safety
///
/// `handle` must be null, a standard-stream sentinel, or a non-null handle
/// previously returned by `bhc_open_file` that points to a live `BhcHandle`.
#[no_mangle]
pub unsafe extern "C" fn bhc_hGetContents(handle: *mut u8) -> *mut c_char {
    let h = handle_stream(handle);
    let mut contents = String::new();

    let result = if h == HANDLE_STDIN {
        crate::concurrent::outside_baton(|| std::io::stdin().read_to_string(&mut contents))
    } else if let Some(bh) = get_bhc_handle(handle) {
        if let Some(ref mut f) = bh.file {
            f.read_to_string(&mut contents)
        } else {
            return ptr::null_mut();
        }
    } else {
        return ptr::null_mut();
    };

    match result {
        Ok(_) => CString::new(contents).map_or(ptr::null_mut(), |cs| cs.into_raw()),
        Err(_) => ptr::null_mut(),
    }
}

/// Check if a handle is at EOF. Returns 1 if EOF, 0 otherwise.
///
/// # Safety
///
/// `handle` must be null, a standard-stream sentinel, or a non-null handle
/// previously returned by `bhc_open_file` that points to a live `BhcHandle`.
#[no_mangle]
pub unsafe extern "C" fn bhc_hIsEOF(handle: *mut u8) -> c_int {
    if let Some(bh) = get_bhc_handle(handle) {
        if let Some(ref mut f) = bh.file {
            let mut buf = [0u8; 1];
            match f.read(&mut buf) {
                Ok(0) => 1,
                Ok(_) => {
                    // We read a byte, seek back
                    let _ = f.seek(std::io::SeekFrom::Current(-1));
                    0
                }
                Err(_) => 1,
            }
        } else {
            1
        }
    } else {
        0 // stdin: can't easily check EOF
    }
}

// ----------------------------------------------------------------------------
// Writing
// ----------------------------------------------------------------------------

/// Write a string to a handle.
///
/// # Safety
///
/// `handle` must be null, a standard-stream sentinel, or a non-null handle
/// previously returned by `bhc_open_file` that points to a live `BhcHandle`.
/// `s` must be either null or a pointer to a valid, NUL-terminated C string.
#[no_mangle]
pub unsafe extern "C" fn bhc_hPutStr(handle: *mut u8, s: *const c_char) {
    if s.is_null() {
        return;
    }
    let str_val = match unsafe { CStr::from_ptr(s) }.to_str() {
        Ok(s) => s,
        Err(_) => return,
    };

    let h = handle_stream(handle);
    if h == HANDLE_STDOUT {
        let _ = std::io::stdout().write_all(str_val.as_bytes());
    } else if h == HANDLE_STDERR {
        let _ = std::io::stderr().write_all(str_val.as_bytes());
    } else if let Some(bh) = get_bhc_handle(handle) {
        if let Some(ref mut f) = bh.file {
            let _ = f.write_all(str_val.as_bytes());
        }
    }
}

/// Write a single character to a handle.
///
/// # Safety
///
/// `handle` must be null, a standard-stream sentinel, or a non-null handle
/// previously returned by `bhc_open_file` that points to a live `BhcHandle`.
#[no_mangle]
pub unsafe extern "C" fn bhc_hPutChar(handle: *mut u8, c: c_int) {
    let ch = match char::from_u32(c as u32) {
        Some(ch) => ch,
        None => return,
    };
    let mut buf = [0u8; 4];
    let s = ch.encode_utf8(&mut buf);

    let h = handle_stream(handle);
    if h == HANDLE_STDOUT {
        let _ = std::io::stdout().write_all(s.as_bytes());
    } else if h == HANDLE_STDERR {
        let _ = std::io::stderr().write_all(s.as_bytes());
    } else if let Some(bh) = get_bhc_handle(handle) {
        if let Some(ref mut f) = bh.file {
            let _ = f.write_all(s.as_bytes());
        }
    }
}

/// Flush a handle's output buffer.
///
/// # Safety
///
/// `handle` must be null, a standard-stream sentinel, or a non-null handle
/// previously returned by `bhc_open_file` that points to a live `BhcHandle`.
#[no_mangle]
pub unsafe extern "C" fn bhc_hFlush(handle: *mut u8) {
    let h = handle_stream(handle);
    if h == HANDLE_STDOUT {
        let _ = std::io::stdout().flush();
    } else if h == HANDLE_STDERR {
        let _ = std::io::stderr().flush();
    } else if let Some(bh) = get_bhc_handle(handle) {
        if let Some(ref mut f) = bh.file {
            let _ = f.flush();
        }
    }
}

// ----------------------------------------------------------------------------
// Handle properties
// ----------------------------------------------------------------------------

/// Check if a handle is open. Returns 1 if open, 0 otherwise.
#[no_mangle]
pub extern "C" fn bhc_hIsOpen(handle: *mut u8) -> c_int {
    if is_sentinel(handle) {
        return 1; // std handles are always open
    }
    if let Some(bh) = get_bhc_handle(handle) {
        if bh.closed {
            0
        } else {
            1
        }
    } else {
        0
    }
}

/// Check if a handle is closed. Returns 1 if closed, 0 otherwise.
#[no_mangle]
pub extern "C" fn bhc_hIsClosed(handle: *mut u8) -> c_int {
    if is_sentinel(handle) {
        return 0;
    }
    if let Some(bh) = get_bhc_handle(handle) {
        if bh.closed {
            1
        } else {
            0
        }
    } else {
        1
    }
}

/// Check if a handle is readable. Returns 1 if readable, 0 otherwise.
#[no_mangle]
pub extern "C" fn bhc_hIsReadable(handle: *mut u8) -> c_int {
    let h = handle_stream(handle);
    if h == HANDLE_STDIN {
        return 1;
    }
    if h == HANDLE_STDOUT || h == HANDLE_STDERR {
        return 0;
    }
    if let Some(bh) = get_bhc_handle(handle) {
        if bh.readable {
            1
        } else {
            0
        }
    } else {
        0
    }
}

/// Check if a handle is writable. Returns 1 if writable, 0 otherwise.
#[no_mangle]
pub extern "C" fn bhc_hIsWritable(handle: *mut u8) -> c_int {
    let h = handle_stream(handle);
    if h == HANDLE_STDIN {
        return 0;
    }
    if h == HANDLE_STDOUT || h == HANDLE_STDERR {
        return 1;
    }
    if let Some(bh) = get_bhc_handle(handle) {
        if bh.writable {
            1
        } else {
            0
        }
    } else {
        0
    }
}

/// Check if a handle is seekable. Returns 1 if seekable, 0 otherwise.
#[no_mangle]
pub extern "C" fn bhc_hIsSeekable(handle: *mut u8) -> c_int {
    if is_sentinel(handle) {
        return 0; // std streams are not seekable
    }
    if let Some(bh) = get_bhc_handle(handle) {
        if bh.closed {
            return 0;
        }
        if let Some(ref mut f) = bh.file {
            // Try seeking to current position to test seekability
            match f.stream_position() {
                Ok(_) => 1,
                Err(_) => 0,
            }
        } else {
            0
        }
    } else {
        0
    }
}

/// Set buffering mode for a handle. mode: 0=NoBuffering, 1=LineBuffering, 2=BlockBuffering.
/// Currently a no-op stub since Rust handles buffering internally.
#[no_mangle]
pub extern "C" fn bhc_hSetBuffering(_handle: *mut u8, _mode: c_int) {
    // Stub: Rust's BufWriter/BufReader handle buffering.
}

/// Get buffering mode for a handle. Returns 0=NoBuffering, 1=LineBuffering, 2=BlockBuffering.
/// Currently returns 2 (BlockBuffering) as default.
#[no_mangle]
pub extern "C" fn bhc_hGetBuffering(_handle: *mut u8) -> c_int {
    2 // BlockBuffering
}

/// Seek within a handle.
/// mode: 0=AbsoluteSeek, 1=RelativeSeek, 2=SeekFromEnd.
///
/// # Safety
///
/// `handle` must be null, a standard-stream sentinel, or a non-null handle
/// previously returned by `bhc_open_file` that points to a live `BhcHandle`.
#[no_mangle]
pub unsafe extern "C" fn bhc_hSeek(handle: *mut u8, mode: c_int, offset: i64) {
    if is_sentinel(handle) {
        return;
    }
    if let Some(bh) = get_bhc_handle(handle) {
        if let Some(ref mut f) = bh.file {
            let seek_from = match mode {
                0 => std::io::SeekFrom::Start(offset as u64),
                1 => std::io::SeekFrom::Current(offset),
                2 => std::io::SeekFrom::End(offset),
                _ => return,
            };
            let _ = f.seek(seek_from);
        }
    }
}

/// Get the current position in a handle. Returns -1 on error.
///
/// # Safety
///
/// `handle` must be null, a standard-stream sentinel, or a non-null handle
/// previously returned by `bhc_open_file` that points to a live `BhcHandle`.
#[no_mangle]
pub unsafe extern "C" fn bhc_hTell(handle: *mut u8) -> i64 {
    if is_sentinel(handle) {
        return -1;
    }
    if let Some(bh) = get_bhc_handle(handle) {
        if let Some(ref mut f) = bh.file {
            match f.stream_position() {
                Ok(pos) => pos as i64,
                Err(_) => -1,
            }
        } else {
            -1
        }
    } else {
        -1
    }
}

// ----------------------------------------------------------------------------
// System / filesystem operations
// ----------------------------------------------------------------------------

/// Check if a file exists. Returns 1 if it exists, 0 otherwise.
///
/// # Safety
///
/// `path` must be either null or a pointer to a valid, NUL-terminated C string.
#[no_mangle]
pub unsafe extern "C" fn bhc_exists(path: *const c_char) -> c_int {
    if path.is_null() {
        return 0;
    }
    let path_str = match unsafe { CStr::from_ptr(path) }.to_str() {
        Ok(s) => s,
        Err(_) => return 0,
    };
    if std::path::Path::new(path_str).exists() {
        1
    } else {
        0
    }
}

/// Check if a path is a directory. Returns 1 if directory, 0 otherwise.
///
/// # Safety
///
/// `path` must be either null or a pointer to a valid, NUL-terminated C string.
#[no_mangle]
pub unsafe extern "C" fn bhc_is_directory(path: *const c_char) -> c_int {
    if path.is_null() {
        return 0;
    }
    let path_str = match unsafe { CStr::from_ptr(path) }.to_str() {
        Ok(s) => s,
        Err(_) => return 0,
    };
    if std::path::Path::new(path_str).is_dir() {
        1
    } else {
        0
    }
}

/// Look up an environment variable as a heap-allocated C string, or null if
/// it is not set.
///
/// # Safety
///
/// `name` must be either null or a pointer to a valid, NUL-terminated C string.
unsafe fn env_var_cstring(name: *const c_char) -> *mut c_char {
    if name.is_null() {
        return ptr::null_mut();
    }
    let name_str = match unsafe { CStr::from_ptr(name) }.to_str() {
        Ok(s) => s,
        Err(_) => return ptr::null_mut(),
    };
    match std::env::var(name_str) {
        Ok(val) => CString::new(val).map_or(ptr::null_mut(), |cs| cs.into_raw()),
        Err(_) => ptr::null_mut(),
    }
}

/// `getEnv`: the variable's value as a heap-allocated C string. An unset
/// variable is an IO error, as in GHC.
///
/// # Safety
///
/// `name` must be either null or a pointer to a valid, NUL-terminated C string.
#[no_mangle]
pub unsafe extern "C" fn bhc_get_env(name: *const c_char) -> *mut c_char {
    let value = unsafe { env_var_cstring(name) };
    if value.is_null() {
        let shown = if name.is_null() {
            String::new()
        } else {
            unsafe { CStr::from_ptr(name) }
                .to_string_lossy()
                .into_owned()
        };
        eprintln!("{shown}: getEnv: does not exist (no environment variable)");
        std::process::exit(1);
    }
    value
}

/// Lookup an environment variable. Returns heap-allocated C string, or null for Nothing.
///
/// # Safety
///
/// `name` must be either null or a pointer to a valid, NUL-terminated C string.
#[no_mangle]
pub unsafe extern "C" fn bhc_lookupEnv(name: *const c_char) -> *mut c_char {
    // null encodes Nothing
    unsafe { env_var_cstring(name) }
}

/// Get command line arguments as a cons-cell list of C strings.
#[no_mangle]
pub extern "C" fn bhc_get_args() -> *mut u8 {
    // `getArgs` excludes the program name, and each element is a Haskell
    // `String`. Returning `std::env::args()` verbatim as C strings gave
    // pandoc its own name as an input file and crashed anything that read
    // one as a list.
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut list = unsafe { alloc_nil() };
    for arg in args.iter().rev() {
        list = unsafe { alloc_cons(alloc_hs_string(arg), list) };
    }
    list
}

/// Data.Unique: process-unique monotonically increasing id.
/// `hashUnique` is the identity on this representation.
#[no_mangle]
pub extern "C" fn bhc_new_unique() -> i64 {
    static UNIQUE_COUNTER: AtomicI64 = AtomicI64::new(1);
    UNIQUE_COUNTER.fetch_add(1, Ordering::Relaxed)
}

// C-string variants of lines/words/unlines/unwords. Codegen's
// `lower_builtin_{lines,words,unlines,unwords}` convert [Char] to C strings
// and call THESE; bhc-base exports same-named cons-list versions
// (`bhc_string_*`), and before the rename the linker happened to resolve the
// externs to this crate's copies purely by archive order — deleting them
// silently switched resolution to the incompatible bhc-base versions and
// crashed every file-IO e2e fixture.
/// Split a C string by `'\n'`, returning a cons-cell list of C strings.
#[no_mangle]
pub extern "C" fn bhc_cstr_lines(s: *const c_char) -> *mut u8 {
    if s.is_null() {
        return unsafe { alloc_nil() };
    }
    let rust_str = unsafe { CStr::from_ptr(s) }.to_str().unwrap_or("");
    // Match Haskell semantics: lines "a\nb\n" == ["a", "b"]
    // split('\n') would produce ["a", "b", ""], so filter trailing empty.
    let mut parts: Vec<&str> = rust_str.split('\n').collect();
    if parts.last() == Some(&"") {
        parts.pop();
    }
    let mut list = unsafe { alloc_nil() };
    for part in parts.iter().rev() {
        let cs = CString::new(*part).unwrap_or_default();
        list = unsafe { alloc_cons(cs.into_raw() as *mut u8, list) };
    }
    list
}

/// Split a C string by whitespace, returning a cons-cell list of C strings.
#[no_mangle]
pub extern "C" fn bhc_cstr_words(s: *const c_char) -> *mut u8 {
    if s.is_null() {
        return unsafe { alloc_nil() };
    }
    let rust_str = unsafe { CStr::from_ptr(s) }.to_str().unwrap_or("");
    let parts: Vec<&str> = rust_str.split_whitespace().collect();
    let mut list = unsafe { alloc_nil() };
    for part in parts.iter().rev() {
        let cs = CString::new(*part).unwrap_or_default();
        list = unsafe { alloc_cons(cs.into_raw() as *mut u8, list) };
    }
    list
}

/// Traverse a cons-cell list, collecting each head as a string.
fn collect_list_strings(list: *const u8) -> Vec<String> {
    let mut parts = Vec::new();
    let mut cur = list;
    while !cur.is_null() {
        let tag = unsafe { object::tag(cur) };
        if tag == 0 {
            break;
        }
        let head = unsafe { object::field(cur, 0).cast::<c_char>().cast_const() };
        if !head.is_null() {
            let s = unsafe { CStr::from_ptr(head) }.to_str().unwrap_or("");
            parts.push(s.to_string());
        }
        cur = unsafe { bhc_force(object::field(cur, 1)) };
    }
    parts
}

/// Join a cons-cell list of C strings, appending `'\n'` after each element.
/// Matches Haskell semantics: unlines ["a","b","c"] == "a\nb\nc\n"
#[no_mangle]
pub extern "C" fn bhc_cstr_unlines(list: *const u8) -> *mut c_char {
    let parts = collect_list_strings(list);
    let mut joined = String::new();
    for part in &parts {
        joined.push_str(part);
        joined.push('\n');
    }
    CString::new(joined).map_or(ptr::null_mut(), |cs| cs.into_raw())
}

/// Build a Haskell `String` from a Rust one: a cons list whose heads are the
/// char codes stored IN the pointer slot, which is how codegen reads `[Char]`
/// (`lower_print_char_list` does `ptr_to_int` on each head).
///
/// The environment entry points used to hand back raw C strings, and every
/// consumer — `putStrLn`, `++`, `length` — walked them as cons cells.
unsafe fn alloc_hs_string(s: &str) -> *mut u8 {
    unsafe {
        let mut list = alloc_nil();
        for ch in s.chars().rev() {
            list = alloc_cons(object::word_of_char(ch as u32), list);
        }
        list
    }
}

/// Build a cons-cell list of C strings from Rust strings.
fn cstr_list_from(parts: &[String]) -> *mut u8 {
    let mut list = unsafe { alloc_nil() };
    for part in parts.iter().rev() {
        let cs = CString::new(part.as_str()).unwrap_or_default();
        list = unsafe { alloc_cons(cs.into_raw() as *mut u8, list) };
    }
    list
}

/// `System.FilePath.Posix.splitPath`: each component keeps its trailing
/// separators, and a leading run of separators is its own component.
///
/// `splitPath "/usr/local/bin" == ["/","usr/","local/","bin"]`,
/// `splitPath "a//b/" == ["a//","b/"]`, `splitPath "" == []`.
fn posix_split_path(path: &str) -> Vec<String> {
    let mut parts = Vec::new();
    let mut rest = path;
    let lead = rest.len() - rest.trim_start_matches('/').len();
    if lead > 0 {
        parts.push(rest[..lead].to_string());
        rest = &rest[lead..];
    }
    while !rest.is_empty() {
        let name_end = rest.find('/').unwrap_or(rest.len());
        let seps = rest[name_end..].len() - rest[name_end..].trim_start_matches('/').len();
        parts.push(rest[..name_end + seps].to_string());
        rest = &rest[name_end + seps..];
    }
    parts
}

/// `System.FilePath.Posix.splitDirectories`: `splitPath` with trailing
/// separators dropped, except that a root component stays `"/"`.
///
/// `splitDirectories "/usr/local/bin" == ["/","usr","local","bin"]`,
/// `splitDirectories "a//b/" == ["a","b"]`.
fn posix_split_directories(path: &str) -> Vec<String> {
    posix_split_path(path)
        .into_iter()
        .map(|part| {
            let trimmed = part.trim_end_matches('/');
            if trimmed.is_empty() {
                "/".to_string()
            } else {
                trimmed.to_string()
            }
        })
        .collect()
}

/// `System.FilePath.Posix.joinPath = foldr combine ""`, where `combine a b`
/// is `b` when `b` is absolute, and otherwise joins with exactly one `'/'`
/// unless `a` already ends in one (empty operands are identities).
fn posix_join_path(parts: &[String]) -> String {
    parts.iter().rev().fold(String::new(), |acc, part| {
        if acc.starts_with('/') || part.is_empty() {
            acc
        } else if acc.is_empty() {
            part.clone()
        } else if part.ends_with('/') {
            format!("{part}{acc}")
        } else {
            format!("{part}/{acc}")
        }
    })
}

/// `splitPath` over a C string, returning a cons-cell list of C strings.
#[no_mangle]
pub extern "C" fn bhc_cstr_split_path(s: *const c_char) -> *mut u8 {
    if s.is_null() {
        return unsafe { alloc_nil() };
    }
    let path = unsafe { CStr::from_ptr(s) }.to_str().unwrap_or("");
    cstr_list_from(&posix_split_path(path))
}

/// `splitDirectories` over a C string, returning a cons-cell list of C strings.
#[no_mangle]
pub extern "C" fn bhc_cstr_split_directories(s: *const c_char) -> *mut u8 {
    if s.is_null() {
        return unsafe { alloc_nil() };
    }
    let path = unsafe { CStr::from_ptr(s) }.to_str().unwrap_or("");
    cstr_list_from(&posix_split_directories(path))
}

/// `joinPath` over a cons-cell list of C strings.
#[no_mangle]
pub extern "C" fn bhc_cstr_join_path(list: *const u8) -> *mut c_char {
    let joined = posix_join_path(&collect_list_strings(list));
    CString::new(joined).map_or(ptr::null_mut(), |cs| cs.into_raw())
}

/// Join a cons-cell list of C strings with `' '`.
#[no_mangle]
pub extern "C" fn bhc_cstr_unwords(list: *const u8) -> *mut c_char {
    let parts = collect_list_strings(list);
    let joined = parts.join(" ");
    CString::new(joined).map_or(ptr::null_mut(), |cs| cs.into_raw())
}

/// Get the program name. Returns heap-allocated C string.
#[no_mangle]
pub extern "C" fn bhc_get_prog_name() -> *mut u8 {
    // A Haskell `String`, not a C string: `getProgName >>= putStrLn` walked
    // the C string as cons cells and segfaulted.
    let full = std::env::args().next().unwrap_or_else(|| "bhc".to_string());
    let base = full.rsplit('/').next().unwrap_or(&full).to_string();
    unsafe { alloc_hs_string(&base) }
}

/// Get the current working directory. Returns heap-allocated C string.
#[no_mangle]
pub extern "C" fn bhc_get_current_directory() -> *mut c_char {
    match std::env::current_dir() {
        Ok(path) => {
            let s = path.to_string_lossy().into_owned();
            CString::new(s).map_or(ptr::null_mut(), |cs| cs.into_raw())
        }
        Err(_) => ptr::null_mut(),
    }
}

/// Decodes a possibly-null C string, lossily.
///
/// # Safety
///
/// `s` must be either null or a pointer to a valid, NUL-terminated C string.
unsafe fn cstr_to_string(s: *const c_char) -> Option<String> {
    if s.is_null() {
        return None;
    }
    Some(unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned())
}

/// `getXdgDirectory` — the XDG base directory for `tag`, with `suffix` appended.
///
/// `tag` follows directory's `XdgDirectory` constructor order: 0 `XdgData`,
/// 1 `XdgConfig`, 2 `XdgCache`, 3 `XdgState`. Each honours its `XDG_*_HOME`
/// environment variable and otherwise falls back to the specified default
/// under `$HOME`. Returns null when `$HOME` is not set and the variable is
/// absent, which is the case pandoc's `defaultUserDataDir` treats as "no
/// user data directory".
///
/// # Safety
///
/// `suffix` must be either null or a pointer to a valid, NUL-terminated C string.
#[no_mangle]
pub unsafe extern "C" fn bhc_get_xdg_directory(tag: i64, suffix: *const c_char) -> *mut c_char {
    let (var, default) = match tag {
        1 => ("XDG_CONFIG_HOME", ".config"),
        2 => ("XDG_CACHE_HOME", ".cache"),
        3 => ("XDG_STATE_HOME", ".local/state"),
        _ => ("XDG_DATA_HOME", ".local/share"),
    };
    let base = match std::env::var(var) {
        Ok(v) if !v.is_empty() => v,
        _ => match std::env::var("HOME") {
            Ok(home) if !home.is_empty() => format!("{home}/{default}"),
            _ => return ptr::null_mut(),
        },
    };
    let path = match unsafe { cstr_to_string(suffix) } {
        Some(sfx) if !sfx.is_empty() => format!("{base}/{sfx}"),
        _ => base,
    };
    CString::new(path).map_or(ptr::null_mut(), |cs| cs.into_raw())
}

/// `getAppUserDataDirectory` — `$HOME/.<name>`, the unix spelling.
///
/// # Safety
///
/// `name` must be either null or a pointer to a valid, NUL-terminated C string.
#[no_mangle]
pub unsafe extern "C" fn bhc_get_app_user_data_directory(name: *const c_char) -> *mut c_char {
    let home = match std::env::var("HOME") {
        Ok(h) if !h.is_empty() => h,
        _ => return ptr::null_mut(),
    };
    let path = match unsafe { cstr_to_string(name) } {
        Some(n) if !n.is_empty() => format!("{home}/.{n}"),
        _ => home,
    };
    CString::new(path).map_or(ptr::null_mut(), |cs| cs.into_raw())
}

/// Create a directory (and parents). No-op on error.
///
/// # Safety
///
/// `path` must be either null or a pointer to a valid, NUL-terminated C string.
#[no_mangle]
pub unsafe extern "C" fn bhc_create_directory(path: *const c_char) {
    if path.is_null() {
        return;
    }
    let path_str = match unsafe { CStr::from_ptr(path) }.to_str() {
        Ok(s) => s,
        Err(_) => return,
    };
    let _ = std::fs::create_dir_all(path_str);
}

/// Remove a file. No-op on error.
///
/// # Safety
///
/// `path` must be either null or a pointer to a valid, NUL-terminated C string.
#[no_mangle]
pub unsafe extern "C" fn bhc_remove_file(path: *const c_char) {
    if path.is_null() {
        return;
    }
    let path_str = match unsafe { CStr::from_ptr(path) }.to_str() {
        Ok(s) => s,
        Err(_) => return,
    };
    let _ = std::fs::remove_file(path_str);
}

/// List directory entries as a cons-cell list of C strings.
///
/// # Safety
///
/// `path` must be either null or a pointer to a valid, NUL-terminated C string.
#[no_mangle]
pub unsafe extern "C" fn bhc_list_directory(path: *const c_char) -> *mut u8 {
    if path.is_null() {
        return unsafe { alloc_nil() };
    }
    let path_str = match unsafe { CStr::from_ptr(path) }.to_str() {
        Ok(s) => s,
        Err(_) => return unsafe { alloc_nil() },
    };
    match std::fs::read_dir(path_str) {
        Ok(entries) => {
            let mut names: Vec<String> = entries
                .filter_map(|e| e.ok())
                .map(|e| e.file_name().to_string_lossy().into_owned())
                .collect();
            names.sort(); // deterministic order for tests
            let mut list = unsafe { alloc_nil() };
            for name in names.iter().rev() {
                let cs = CString::new(name.as_str()).unwrap_or_default();
                list = unsafe { alloc_cons(cs.into_raw() as *mut u8, list) };
            }
            list
        }
        Err(_) => unsafe { alloc_nil() },
    }
}

// ----------------------------------------------------------------------------
// System.FilePath operations
// ----------------------------------------------------------------------------

/// Join two path components (Haskell's `</>` operator).
/// Returns heap-allocated C string.
///
/// # Safety
///
/// `base` and `path` must each be either null or a pointer to a valid,
/// NUL-terminated C string.
#[no_mangle]
pub unsafe extern "C" fn bhc_combine(base: *const c_char, path: *const c_char) -> *mut c_char {
    let base_str = if base.is_null() {
        ""
    } else {
        unsafe { CStr::from_ptr(base) }.to_str().unwrap_or_default()
    };
    let path_str = if path.is_null() {
        ""
    } else {
        unsafe { CStr::from_ptr(path) }.to_str().unwrap_or_default()
    };
    let result = std::path::Path::new(base_str)
        .join(path_str)
        .to_string_lossy()
        .into_owned();
    CString::new(result).unwrap_or_default().into_raw()
}

/// Get the file name component of a path (e.g., "/usr/local/bin/ghc" -> "ghc").
///
/// # Safety
///
/// `path` must be either null or a pointer to a valid, NUL-terminated C string.
#[no_mangle]
pub unsafe extern "C" fn bhc_take_file_name(path: *const c_char) -> *mut c_char {
    if path.is_null() {
        return CString::new("").unwrap_or_default().into_raw();
    }
    let path_str = match unsafe { CStr::from_ptr(path) }.to_str() {
        Ok(s) => s,
        Err(_) => return CString::new("").unwrap_or_default().into_raw(),
    };
    let result = std::path::Path::new(path_str)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("");
    CString::new(result).unwrap_or_default().into_raw()
}

/// Get the directory component of a path (e.g., "/usr/local/bin/ghc" -> "/usr/local/bin").
///
/// # Safety
///
/// `path` must be either null or a pointer to a valid, NUL-terminated C string.
#[no_mangle]
pub unsafe extern "C" fn bhc_take_directory(path: *const c_char) -> *mut c_char {
    if path.is_null() {
        return CString::new(".").unwrap_or_default().into_raw();
    }
    let path_str = match unsafe { CStr::from_ptr(path) }.to_str() {
        Ok(s) => s,
        Err(_) => return CString::new(".").unwrap_or_default().into_raw(),
    };
    let result = std::path::Path::new(path_str)
        .parent()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|| ".".to_string());
    CString::new(result).unwrap_or_default().into_raw()
}

/// Get the extension of a path WITH leading dot (e.g., "report.tar.gz" -> ".gz").
/// Returns empty string if no extension.
///
/// # Safety
///
/// `path` must be either null or a pointer to a valid, NUL-terminated C string.
#[no_mangle]
pub unsafe extern "C" fn bhc_take_extension(path: *const c_char) -> *mut c_char {
    if path.is_null() {
        return CString::new("").unwrap_or_default().into_raw();
    }
    let path_str = match unsafe { CStr::from_ptr(path) }.to_str() {
        Ok(s) => s,
        Err(_) => return CString::new("").unwrap_or_default().into_raw(),
    };
    let result = match std::path::Path::new(path_str)
        .extension()
        .and_then(|s| s.to_str())
    {
        Some(ext) => format!(".{}", ext),
        None => String::new(),
    };
    CString::new(result).unwrap_or_default().into_raw()
}

/// Drop the extension from a path (e.g., "report.tar.gz" -> "report.tar").
///
/// # Safety
///
/// `path` must be either null or a pointer to a valid, NUL-terminated C string.
#[no_mangle]
pub unsafe extern "C" fn bhc_drop_extension(path: *const c_char) -> *mut c_char {
    if path.is_null() {
        return CString::new("").unwrap_or_default().into_raw();
    }
    let path_str = match unsafe { CStr::from_ptr(path) }.to_str() {
        Ok(s) => s,
        Err(_) => return CString::new("").unwrap_or_default().into_raw(),
    };
    let p = std::path::Path::new(path_str);
    let result = match (p.parent(), p.file_stem()) {
        (Some(parent), Some(stem)) if !parent.as_os_str().is_empty() => {
            parent.join(stem).to_string_lossy().into_owned()
        }
        (_, Some(stem)) => stem.to_string_lossy().into_owned(),
        _ => path_str.to_string(),
    };
    CString::new(result).unwrap_or_default().into_raw()
}

/// Get the base name without extension (e.g., "/path/to/file.txt" -> "file").
///
/// # Safety
///
/// `path` must be either null or a pointer to a valid, NUL-terminated C string.
#[no_mangle]
pub unsafe extern "C" fn bhc_take_base_name(path: *const c_char) -> *mut c_char {
    if path.is_null() {
        return CString::new("").unwrap_or_default().into_raw();
    }
    let path_str = match unsafe { CStr::from_ptr(path) }.to_str() {
        Ok(s) => s,
        Err(_) => return CString::new("").unwrap_or_default().into_raw(),
    };
    let result = std::path::Path::new(path_str)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("");
    CString::new(result).unwrap_or_default().into_raw()
}

/// Replace the extension of a path (e.g., replaceExtension "file.txt" ".md" -> "file.md").
/// The new extension may or may not have a leading dot.
///
/// # Safety
///
/// `path` and `ext` must each be either null or a pointer to a valid,
/// NUL-terminated C string.
#[no_mangle]
pub unsafe extern "C" fn bhc_replace_extension(
    path: *const c_char,
    ext: *const c_char,
) -> *mut c_char {
    if path.is_null() {
        return CString::new("").unwrap_or_default().into_raw();
    }
    let path_str = match unsafe { CStr::from_ptr(path) }.to_str() {
        Ok(s) => s,
        Err(_) => return CString::new("").unwrap_or_default().into_raw(),
    };
    let ext_str = if ext.is_null() {
        ""
    } else {
        unsafe { CStr::from_ptr(ext) }.to_str().unwrap_or_default()
    };
    let new_ext = ext_str.trim_start_matches('.');
    let result = std::path::Path::new(path_str)
        .with_extension(new_ext)
        .to_string_lossy()
        .into_owned();
    CString::new(result).unwrap_or_default().into_raw()
}

/// Check if a path is absolute. Returns 1 if absolute, 0 if relative.
///
/// # Safety
///
/// `path` must be either null or a pointer to a valid, NUL-terminated C string.
#[no_mangle]
pub unsafe extern "C" fn bhc_is_absolute(path: *const c_char) -> c_int {
    if path.is_null() {
        return 0;
    }
    let path_str = match unsafe { CStr::from_ptr(path) }.to_str() {
        Ok(s) => s,
        Err(_) => return 0,
    };
    std::path::Path::new(path_str).is_absolute() as c_int
}

/// Check if a path is relative. Returns 1 if relative, 0 if absolute.
///
/// # Safety
///
/// `path` must be either null or a pointer to a valid, NUL-terminated C string.
#[no_mangle]
pub unsafe extern "C" fn bhc_is_relative(path: *const c_char) -> c_int {
    if path.is_null() {
        return 1;
    }
    let path_str = match unsafe { CStr::from_ptr(path) }.to_str() {
        Ok(s) => s,
        Err(_) => return 1,
    };
    std::path::Path::new(path_str).is_relative() as c_int
}

/// Check if a path has an extension. Returns 1 if it has one, 0 otherwise.
///
/// # Safety
///
/// `path` must be either null or a pointer to a valid, NUL-terminated C string.
#[no_mangle]
pub unsafe extern "C" fn bhc_has_extension(path: *const c_char) -> c_int {
    if path.is_null() {
        return 0;
    }
    let path_str = match unsafe { CStr::from_ptr(path) }.to_str() {
        Ok(s) => s,
        Err(_) => return 0,
    };
    std::path::Path::new(path_str).extension().is_some() as c_int
}

// ----------------------------------------------------------------------------
// System.Directory additional operations
// ----------------------------------------------------------------------------

/// Set the current working directory.
///
/// # Safety
///
/// `path` must be either null or a pointer to a valid, NUL-terminated C string.
#[no_mangle]
pub unsafe extern "C" fn bhc_set_current_directory(path: *const c_char) {
    if path.is_null() {
        return;
    }
    let path_str = match unsafe { CStr::from_ptr(path) }.to_str() {
        Ok(s) => s,
        Err(_) => return,
    };
    let _ = std::env::set_current_dir(path_str);
}

/// Remove a directory (must be empty).
///
/// # Safety
///
/// `path` must be either null or a pointer to a valid, NUL-terminated C string.
#[no_mangle]
pub unsafe extern "C" fn bhc_remove_directory(path: *const c_char) {
    if path.is_null() {
        return;
    }
    let path_str = match unsafe { CStr::from_ptr(path) }.to_str() {
        Ok(s) => s,
        Err(_) => return,
    };
    let _ = std::fs::remove_dir(path_str);
}

/// Rename (move) a file.
///
/// # Safety
///
/// `src` and `dst` must each be either null or a pointer to a valid,
/// NUL-terminated C string.
#[no_mangle]
pub unsafe extern "C" fn bhc_rename_file(src: *const c_char, dst: *const c_char) {
    if src.is_null() || dst.is_null() {
        return;
    }
    let src_str = match unsafe { CStr::from_ptr(src) }.to_str() {
        Ok(s) => s,
        Err(_) => return,
    };
    let dst_str = match unsafe { CStr::from_ptr(dst) }.to_str() {
        Ok(s) => s,
        Err(_) => return,
    };
    let _ = std::fs::rename(src_str, dst_str);
}

/// Copy a file.
///
/// # Safety
///
/// `src` and `dst` must each be either null or a pointer to a valid,
/// NUL-terminated C string.
#[no_mangle]
pub unsafe extern "C" fn bhc_copy_file(src: *const c_char, dst: *const c_char) {
    if src.is_null() || dst.is_null() {
        return;
    }
    let src_str = match unsafe { CStr::from_ptr(src) }.to_str() {
        Ok(s) => s,
        Err(_) => return,
    };
    let dst_str = match unsafe { CStr::from_ptr(dst) }.to_str() {
        Ok(s) => s,
        Err(_) => return,
    };
    let _ = std::fs::copy(src_str, dst_str);
}

/// Exit with success (code 0).
#[no_mangle]
pub extern "C" fn bhc_exit_success() -> ! {
    bhc_shutdown();
    std::process::exit(0)
}

/// Exit with failure (code 1).
#[no_mangle]
pub extern "C" fn bhc_exit_failure() -> ! {
    bhc_shutdown();
    std::process::exit(1)
}

// =============================================================================
// Arbitrary-Precision Integer (num-bigint)
// =============================================================================

use num_bigint::BigInt;

/// An `Integer` on the heap: the kind word every heap object starts with,
/// then the number.
#[repr(C)]
struct IntegerObject {
    kind: i64,
    value: BigInt,
}

/// Allocate an `Integer`.
fn new_integer(value: BigInt) -> *mut u8 {
    Box::into_raw(Box::new(IntegerObject {
        kind: object::INTEGER,
        value,
    })) as *mut u8
}

/// The number in an `Integer` object.
///
/// # Safety
///
/// `ptr` must come from [`new_integer`].
unsafe fn integer<'a>(ptr: *const u8) -> &'a BigInt {
    // SAFETY: the caller guarantees an `IntegerObject`.
    unsafe { &(*(ptr as *const IntegerObject)).value }
}

/// Create an `Integer` from an i64 value.
#[no_mangle]
pub extern "C" fn bhc_integer_from_i64(n: i64) -> *mut u8 {
    new_integer(BigInt::from(n))
}

/// Create an `Integer` from a `Word`/`Word64`: the word read unsigned.
#[no_mangle]
pub extern "C" fn bhc_integer_from_u64(n: i64) -> *mut u8 {
    new_integer(BigInt::from(n as u64))
}

/// `getPOSIXTime`: seconds since the Unix epoch, with the fraction, as the
/// boxed `Double` word (a `POSIXTime` is a `Double` here).
#[no_mangle]
pub extern "C" fn bhc_get_posix_time() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// `getCPUTime`: the CPU time this process has used, in picoseconds, as an
/// `Integer`.
#[no_mangle]
pub extern "C" fn bhc_get_cpu_time() -> *mut u8 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `ts` is a valid timespec for clock_gettime to fill.
    let ok = unsafe { libc::clock_gettime(libc::CLOCK_PROCESS_CPUTIME_ID, &mut ts) } == 0;
    let picos = if ok {
        BigInt::from(ts.tv_sec) * 1_000_000_000_000_i64 + BigInt::from(ts.tv_nsec) * 1_000_i64
    } else {
        BigInt::from(0)
    };
    new_integer(picos)
}

/// Create an `Integer` from a C string representation.
#[no_mangle]
pub extern "C" fn bhc_integer_from_str(s: *const c_char) -> *mut u8 {
    let c_str = unsafe { CStr::from_ptr(s) };
    let str_val = c_str.to_str().unwrap_or("0");
    let big = str_val.parse::<BigInt>().unwrap_or_default();
    new_integer(big)
}

/// Convert a BigInt to i64, keeping its low 64 bits two's-complement as
/// `fromInteger :: Integer -> Int` does (`2^64 + 5` gives 5).
#[no_mangle]
pub extern "C" fn bhc_integer_to_i64(ptr: *const u8) -> i64 {
    let big = unsafe { integer(ptr) };
    use num_traits::ToPrimitive;
    if let Some(v) = big.to_i64() {
        return v;
    }
    use num_integer::Integer;
    let low = big.mod_floor(&(BigInt::from(1u8) << 64usize));
    low.to_u64().unwrap_or(0) as i64
}

/// Convert a BigInt to the nearest f64 (`fromInteger :: Integer -> Double`).
/// Beyond the f64 range the result is an infinity, as in GHC.
#[no_mangle]
pub extern "C" fn bhc_integer_to_f64(ptr: *const u8) -> f64 {
    let big = unsafe { integer(ptr) };
    use num_traits::ToPrimitive;
    big.to_f64().unwrap_or(f64::NAN)
}

/// Add two BigInts.
#[no_mangle]
pub extern "C" fn bhc_integer_add(a: *const u8, b: *const u8) -> *mut u8 {
    let a = unsafe { integer(a) };
    let b = unsafe { integer(b) };
    new_integer(a + b)
}

/// Subtract two BigInts.
#[no_mangle]
pub extern "C" fn bhc_integer_sub(a: *const u8, b: *const u8) -> *mut u8 {
    let a = unsafe { integer(a) };
    let b = unsafe { integer(b) };
    new_integer(a - b)
}

/// Multiply two BigInts.
#[no_mangle]
pub extern "C" fn bhc_integer_mul(a: *const u8, b: *const u8) -> *mut u8 {
    let a = unsafe { integer(a) };
    let b = unsafe { integer(b) };
    new_integer(a * b)
}

/// Divide two BigInts (floor division, like Haskell's `div`).
#[no_mangle]
pub extern "C" fn bhc_integer_div(a: *const u8, b: *const u8) -> *mut u8 {
    let a = unsafe { integer(a) };
    let b = unsafe { integer(b) };
    use num_traits::Zero;
    if b.is_zero() {
        throw_arith("divide by zero");
        return new_integer(BigInt::from(0));
    }
    use num_integer::Integer;
    new_integer(a.div_floor(b))
}

/// Modulo of two BigInts (floor mod, like Haskell's `mod`).
#[no_mangle]
pub extern "C" fn bhc_integer_mod(a: *const u8, b: *const u8) -> *mut u8 {
    let a = unsafe { integer(a) };
    let b = unsafe { integer(b) };
    use num_traits::Zero;
    if b.is_zero() {
        throw_arith("divide by zero");
        return new_integer(BigInt::from(0));
    }
    use num_integer::Integer;
    new_integer(a.mod_floor(b))
}

/// Truncating quotient of two BigInts (Haskell's `quot`).
#[no_mangle]
pub extern "C" fn bhc_integer_quot(a: *const u8, b: *const u8) -> *mut u8 {
    let a = unsafe { integer(a) };
    let b = unsafe { integer(b) };
    use num_traits::Zero;
    if b.is_zero() {
        throw_arith("divide by zero");
        return new_integer(BigInt::from(0));
    }
    new_integer(a / b)
}

/// Truncating remainder of two BigInts (Haskell's `rem`).
#[no_mangle]
pub extern "C" fn bhc_integer_rem(a: *const u8, b: *const u8) -> *mut u8 {
    let a = unsafe { integer(a) };
    let b = unsafe { integer(b) };
    use num_traits::Zero;
    if b.is_zero() {
        throw_arith("divide by zero");
        return new_integer(BigInt::from(0));
    }
    new_integer(a % b)
}

/// Negate a BigInt.
#[no_mangle]
pub extern "C" fn bhc_integer_negate(a: *const u8) -> *mut u8 {
    let a = unsafe { integer(a) };
    new_integer(-a)
}

/// Absolute value of a BigInt.
#[no_mangle]
pub extern "C" fn bhc_integer_abs(a: *const u8) -> *mut u8 {
    let a = unsafe { integer(a) };
    use num_traits::Signed;
    new_integer(a.abs())
}

/// Signum of a BigInt (-1, 0, or 1).
#[no_mangle]
pub extern "C" fn bhc_integer_signum(a: *const u8) -> *mut u8 {
    let a = unsafe { integer(a) };
    use num_traits::Signed;
    new_integer(a.signum())
}

/// GCD of two BigInts.
#[no_mangle]
pub extern "C" fn bhc_integer_gcd(a: *const u8, b: *const u8) -> *mut u8 {
    let a = unsafe { integer(a) };
    let b = unsafe { integer(b) };
    use num_integer::Integer;
    new_integer(a.gcd(b))
}

/// Least common multiple of two BigInts, non-negative like `lcm`.
#[no_mangle]
pub extern "C" fn bhc_integer_lcm(a: *const u8, b: *const u8) -> *mut u8 {
    let a = unsafe { integer(a) };
    let b = unsafe { integer(b) };
    use num_integer::Integer;
    new_integer(a.lcm(b))
}

/// Equality check for two BigInts.
#[no_mangle]
pub extern "C" fn bhc_integer_eq(a: *const u8, b: *const u8) -> i64 {
    let a = unsafe { integer(a) };
    let b = unsafe { integer(b) };
    if a == b {
        1
    } else {
        0
    }
}

/// Less-than comparison for two BigInts.
#[no_mangle]
pub extern "C" fn bhc_integer_lt(a: *const u8, b: *const u8) -> i64 {
    let a = unsafe { integer(a) };
    let b = unsafe { integer(b) };
    if a < b {
        1
    } else {
        0
    }
}

/// Less-than-or-equal comparison for two BigInts.
#[no_mangle]
pub extern "C" fn bhc_integer_le(a: *const u8, b: *const u8) -> i64 {
    let a = unsafe { integer(a) };
    let b = unsafe { integer(b) };
    if a <= b {
        1
    } else {
        0
    }
}

/// Greater-than comparison for two BigInts.
#[no_mangle]
pub extern "C" fn bhc_integer_gt(a: *const u8, b: *const u8) -> i64 {
    let a = unsafe { integer(a) };
    let b = unsafe { integer(b) };
    if a > b {
        1
    } else {
        0
    }
}

/// Greater-than-or-equal comparison for two BigInts.
#[no_mangle]
pub extern "C" fn bhc_integer_ge(a: *const u8, b: *const u8) -> i64 {
    let a = unsafe { integer(a) };
    let b = unsafe { integer(b) };
    if a >= b {
        1
    } else {
        0
    }
}

/// Compare two BigInts, returning Ordering tag (0=LT, 1=EQ, 2=GT).
#[no_mangle]
pub extern "C" fn bhc_integer_compare(a: *const u8, b: *const u8) -> i64 {
    let a = unsafe { integer(a) };
    let b = unsafe { integer(b) };
    match a.cmp(b) {
        std::cmp::Ordering::Less => 0,
        std::cmp::Ordering::Equal => 1,
        std::cmp::Ordering::Greater => 2,
    }
}

/// 1 if the BigInt is even, else 0 (`even`/`odd` at `Integer`).
#[no_mangle]
pub extern "C" fn bhc_integer_is_even(a: *const u8) -> i64 {
    let a = unsafe { integer(a) };
    use num_integer::Integer;
    i64::from(a.is_even())
}

/// A thunk for the rest of an unbounded `Integer` range: `[tag -1,
/// eval_fn, env_size 2, next, step]`, forced by `bhc_force` into
/// `next : <thunk for next + step>`.
fn integer_enum_thunk(next: BigInt, step: *const u8) -> *mut u8 {
    extern "C" fn resume(env: *mut u8) -> *mut u8 {
        unsafe {
            let cur = *(env as *const *const u8);
            let step = *(env.add(8) as *const *const u8);
            let next = integer(cur) + integer(step);
            alloc_cons(cur as *mut u8, integer_enum_thunk(next, step))
        }
    }
    unsafe {
        let size = object::thunk_size(2);
        let obj = std::alloc::alloc(std::alloc::Layout::from_size_align_unchecked(size, 8));
        let next = new_integer(next);
        object::init_thunk(obj, resume as *const u8, &[next, step.cast_mut()]);
        obj
    }
}

/// `[from, from + step ..]` at `Integer`, produced lazily.
fn integer_enum_unbounded(from: BigInt, step: BigInt) -> *mut u8 {
    let step = new_integer(step).cast_const();
    let next = &from + unsafe { integer(step) };
    let head = new_integer(from);
    unsafe { alloc_cons(head, integer_enum_thunk(next, step)) }
}

/// `[from, from + step .. to]` at `Integer`, Haskell's `enumFromThenTo`:
/// counts up to `to` for a positive step, down to it for a negative one,
/// and repeats `from` forever for a zero step when `from <= to`.
fn integer_enum_bounded(from: &BigInt, step: BigInt, to: &BigInt) -> *mut u8 {
    use num_traits::{Signed, Zero};
    if step.is_zero() {
        if from <= to {
            return integer_enum_unbounded(from.clone(), step);
        }
        return unsafe { alloc_nil() };
    }
    let mut elems = Vec::new();
    let mut x = from.clone();
    while if step.is_positive() {
        &x <= to
    } else {
        &x >= to
    } {
        let next = &x + &step;
        elems.push(new_integer(x));
        x = next;
    }
    let mut list = unsafe { alloc_nil() };
    for e in elems.into_iter().rev() {
        list = unsafe { alloc_cons(e, list) };
    }
    list
}

/// A thunk for the rest of an unbounded `Int` range: `[tag -1, eval_fn,
/// env_size 2, next, step]`, forced into `next : <thunk for next + step>`.
/// Elements are machine ints carried in pointer bits, as codegen boxes them.
fn int_enum_thunk(next: i64, step: i64) -> *mut u8 {
    extern "C" fn resume(env: *mut u8) -> *mut u8 {
        unsafe {
            let cur = *(env as *const i64);
            let step = *(env.add(8) as *const i64);
            alloc_cons(
                object::word_of_int(cur),
                int_enum_thunk(cur.wrapping_add(step), step),
            )
        }
    }
    unsafe {
        let size = object::thunk_size(2);
        let obj = std::alloc::alloc(std::alloc::Layout::from_size_align_unchecked(size, 8));
        // The captured values are the two scalars themselves.
        let captured = [next as usize as *mut u8, step as usize as *mut u8];
        object::init_thunk(obj, resume as *const u8, &captured);
        obj
    }
}

/// `enumFrom`/`enumFromThen` at `Int` (and the other types codegen carries
/// as machine ints): `[from, from + step ..]`, produced lazily.
#[no_mangle]
pub extern "C" fn bhc_enum_from_step_int(from: i64, step: i64) -> *mut u8 {
    unsafe {
        alloc_cons(
            object::word_of_int(from),
            int_enum_thunk(from.wrapping_add(step), step),
        )
    }
}

/// `enumFrom` at `Integer`: `[from ..]`, lazily.
#[no_mangle]
pub extern "C" fn bhc_enum_from_integer(from: *const u8) -> *mut u8 {
    let from = unsafe { integer(from) };
    integer_enum_unbounded(from.clone(), BigInt::from(1))
}

/// `enumFromThen` at `Integer`: `[from, then ..]`, lazily.
#[no_mangle]
pub extern "C" fn bhc_enum_from_then_integer(from: *const u8, then: *const u8) -> *mut u8 {
    let from = unsafe { integer(from) };
    let then = unsafe { integer(then) };
    integer_enum_unbounded(from.clone(), then - from)
}

/// `enumFromTo` at `Integer`: `[from .. to]`.
#[no_mangle]
pub extern "C" fn bhc_enum_from_to_integer(from: *const u8, to: *const u8) -> *mut u8 {
    let from = unsafe { integer(from) };
    let to = unsafe { integer(to) };
    integer_enum_bounded(from, BigInt::from(1), to)
}

/// `enumFromThenTo` at `Integer`: `[from, then .. to]`.
#[no_mangle]
pub extern "C" fn bhc_enum_from_then_to_integer(
    from: *const u8,
    then: *const u8,
    to: *const u8,
) -> *mut u8 {
    let from = unsafe { integer(from) };
    let then = unsafe { integer(then) };
    let to = unsafe { integer(to) };
    integer_enum_bounded(from, then - from, to)
}

/// `maximum` (`want_max` 1) or `minimum` (0) of a `[Integer]`.
#[no_mangle]
pub extern "C" fn bhc_integer_list_extreme(list: *mut u8, want_max: i64) -> *mut u8 {
    let mut best: *mut u8 = std::ptr::null_mut();
    let mut cur = unsafe { bhc_force(list) };
    while !cur.is_null() && unsafe { object::tag(cur) } == 1 {
        let head = unsafe { object::field(cur, 0) };
        let better = best.is_null() || {
            let (h, b) = unsafe { (integer(head), integer(best)) };
            if want_max != 0 {
                h > b
            } else {
                h < b
            }
        };
        if better {
            best = head;
        }
        cur = unsafe { bhc_force(object::field(cur, 1)) };
    }
    if best.is_null() {
        let which = if want_max != 0 { "maximum" } else { "minimum" };
        rts_abort(&format!("Prelude.{which}: empty list"));
    }
    best
}

/// Show a BigInt as a C string.
#[no_mangle]
pub extern "C" fn bhc_integer_show(ptr: *const u8) -> *mut c_char {
    let big = unsafe { integer(ptr) };
    let s = big.to_string();
    let c_string = CString::new(s).unwrap_or_else(|_| CString::new("0").unwrap());
    c_string.into_raw()
}

#[cfg(test)]
mod tests {
    #[test]
    fn atan2_follows_ghc() {
        use super::bhc_atan2_double;
        use std::f64::consts::{FRAC_PI_2, PI};
        assert_eq!(bhc_atan2_double(1.0, 2.0), 0.5f64.atan());
        assert_eq!(bhc_atan2_double(1.0, 0.0), FRAC_PI_2);
        assert_eq!(bhc_atan2_double(-1.0, 0.0), -FRAC_PI_2);
        assert_eq!(bhc_atan2_double(0.0, -1.0), PI);
        assert_eq!(bhc_atan2_double(-0.0, -1.0), -PI);
        assert_eq!(bhc_atan2_double(0.0, -0.0), PI);
        assert!(bhc_atan2_double(-0.0, 0.0).is_sign_negative());
        assert!(bhc_atan2_double(f64::NAN, 1.0).is_nan());
        assert!(bhc_atan2_double(f64::INFINITY, f64::INFINITY).is_nan());
    }

    #[test]
    fn haskell_show_escaping() {
        use super::{hs_show_char, hs_show_string};
        // Expected values are GHC's `show` output.
        assert_eq!(hs_show_string("it's"), r#""it's""#);
        assert_eq!(hs_show_string("say \"hi\"\n"), r#""say \"hi\"\n""#);
        assert_eq!(hs_show_string("a\\b\tc"), r#""a\\b\tc""#);
        assert_eq!(hs_show_string("caf\u{e9}"), r#""caf\233""#);
        assert_eq!(hs_show_string("\u{e9}1"), r#""\233\&1""#);
        assert_eq!(hs_show_string("\u{e}H"), r#""\SO\&H""#);
        assert_eq!(hs_show_string("\u{7f}\u{0}"), r#""\DEL\NUL""#);
        assert_eq!(hs_show_char('a'), "'a'");
        assert_eq!(hs_show_char('\''), r"'\''");
        assert_eq!(hs_show_char('"'), "'\"'");
        assert_eq!(hs_show_char('\n'), r"'\n'");
    }

    use super::*;

    fn strs(parts: &[&str]) -> Vec<String> {
        parts.iter().map(|s| (*s).to_string()).collect()
    }

    #[test]
    fn test_posix_split_path() {
        assert_eq!(
            posix_split_path("/usr/local/bin"),
            strs(&["/", "usr/", "local/", "bin"])
        );
        assert_eq!(posix_split_path("a//b/"), strs(&["a//", "b/"]));
        assert_eq!(
            posix_split_path("data/translations/en.yaml"),
            strs(&["data/", "translations/", "en.yaml"])
        );
        assert!(posix_split_path("").is_empty());
    }

    #[test]
    fn test_posix_split_directories() {
        assert_eq!(
            posix_split_directories("/usr/local/bin"),
            strs(&["/", "usr", "local", "bin"])
        );
        assert_eq!(posix_split_directories("a//b/"), strs(&["a", "b"]));
        assert_eq!(posix_split_directories("./x"), strs(&[".", "x"]));
    }

    #[test]
    fn test_posix_join_path() {
        assert_eq!(posix_join_path(&strs(&["/", "usr", "bin"])), "/usr/bin");
        assert_eq!(posix_join_path(&strs(&["a/", "b"])), "a/b");
        assert_eq!(posix_join_path(&strs(&["a", "/abs", "c"])), "/abs/c");
        assert_eq!(posix_join_path(&strs(&["a", "", "c"])), "a/c");
        assert_eq!(posix_join_path(&[]), "");
        // round trip
        let p = "data/translations/en.yaml";
        assert_eq!(posix_join_path(&posix_split_directories(p)), p);
    }

    #[test]
    fn test_bhc_init() {
        bhc_init();
        // Should not panic on re-init
        bhc_init();
    }

    #[test]
    fn test_bhc_print_int() {
        bhc_print_int(42);
        bhc_print_int_ln(42);
    }

    #[test]
    fn test_bhc_print_double() {
        bhc_print_double(2.5);
        bhc_print_double_ln(2.5);
    }

    #[test]
    fn test_bhc_alloc_free() {
        let ptr = bhc_alloc(1024);
        assert!(!ptr.is_null());
        unsafe { bhc_free(ptr, 1024) };
    }

    #[test]
    fn test_bhc_alloc_zeroed() {
        let ptr = bhc_alloc_zeroed(1024);
        assert!(!ptr.is_null());
        // Check that memory is zeroed
        let slice = unsafe { std::slice::from_raw_parts(ptr, 1024) };
        assert!(slice.iter().all(|&b| b == 0));
        unsafe { bhc_free(ptr, 1024) };
    }

    // Tests for Int primitives
    #[test]
    fn test_int_eq() {
        assert_eq!(bhc_eq_int(42, 42), 1);
        assert_eq!(bhc_eq_int(42, 43), 0);
    }

    #[test]
    fn test_int_compare() {
        assert_eq!(bhc_compare_int(1, 2), -1); // LT
        assert_eq!(bhc_compare_int(2, 2), 0); // EQ
        assert_eq!(bhc_compare_int(3, 2), 1); // GT
    }

    #[test]
    fn test_int_arithmetic() {
        assert_eq!(bhc_add_int(2, 3), 5);
        assert_eq!(bhc_sub_int(5, 3), 2);
        assert_eq!(bhc_mul_int(4, 5), 20);
        assert_eq!(bhc_negate_int(42), -42);
        assert_eq!(bhc_quot_int(7, 3), 2);
        assert_eq!(bhc_rem_int(7, 3), 1);
        assert_eq!(bhc_div_int(-7, 3), -3); // Euclidean division
        assert_eq!(bhc_mod_int(-7, 3), 2); // Euclidean modulus
    }

    #[test]
    fn test_int_bounds() {
        assert_eq!(bhc_min_int(), i64::MIN);
        assert_eq!(bhc_max_int(), i64::MAX);
    }

    // Tests for Float primitives
    #[test]
    fn test_float_arithmetic() {
        assert!((bhc_add_float(1.5, 2.5) - 4.0).abs() < 0.001);
        assert!((bhc_sub_float(5.0, 2.0) - 3.0).abs() < 0.001);
        assert!((bhc_mul_float(2.0, 3.0) - 6.0).abs() < 0.001);
        assert!((bhc_div_float(6.0, 2.0) - 3.0).abs() < 0.001);
    }

    #[test]
    fn test_float_transcendentals() {
        assert!((bhc_sqrt_float(4.0) - 2.0).abs() < 0.001);
        assert!((bhc_sin_float(0.0)).abs() < 0.001);
        assert!((bhc_cos_float(0.0) - 1.0).abs() < 0.001);
        assert!((bhc_exp_float(0.0) - 1.0).abs() < 0.001);
        assert!((bhc_log_float(1.0)).abs() < 0.001);
    }

    // Tests for Double primitives
    #[test]
    fn test_double_arithmetic() {
        assert!((bhc_add_double(1.5, 2.5) - 4.0).abs() < 0.0001);
        assert!((bhc_sub_double(5.0, 2.0) - 3.0).abs() < 0.0001);
        assert!((bhc_mul_double(2.0, 3.0) - 6.0).abs() < 0.0001);
        assert!((bhc_div_double(6.0, 2.0) - 3.0).abs() < 0.0001);
    }

    #[test]
    fn test_double_rounding() {
        assert_eq!(bhc_truncate_double(3.7), 3);
        assert_eq!(bhc_truncate_double(-3.7), -3);
        assert_eq!(bhc_round_double(3.5), 4);
        assert_eq!(bhc_ceiling_double(3.1), 4);
        assert_eq!(bhc_floor_double(3.9), 3);
    }

    // Tests for Char primitives
    #[test]
    fn test_char_eq() {
        assert_eq!(bhc_eq_char('a' as u32, 'a' as u32), 1);
        assert_eq!(bhc_eq_char('a' as u32, 'b' as u32), 0);
    }

    #[test]
    fn test_char_conversion() {
        assert_eq!(bhc_char_to_int('A' as u32), 65);
        assert_eq!(bhc_int_to_char(65), 'A' as u32);
    }

    // Tests for Show functions
    #[test]
    fn test_show_int() {
        let s = bhc_show_int(42);
        let cstr = unsafe { std::ffi::CStr::from_ptr(s) };
        assert_eq!(cstr.to_str().unwrap(), "42");
        unsafe { bhc_free_string(s) };
    }

    // Tests for exception handling
    #[test]
    fn test_bhc_evaluate() {
        let val = 42usize as *mut u8;
        let result = bhc_evaluate(val);
        assert_eq!(result, val);
    }

    #[test]
    fn test_bhc_catch_no_exception() {
        extern "C" fn action(_env: *mut u8) -> *mut u8 {
            42usize as *mut u8
        }
        extern "C" fn handler(_env: *mut u8, _exc: *mut u8) -> *mut u8 {
            99usize as *mut u8
        }
        let result = bhc_catch(action, ptr::null_mut(), handler, ptr::null_mut());
        assert_eq!(result as usize, 42);
    }

    #[test]
    fn test_bhc_catch_with_exception() {
        extern "C" fn action(_env: *mut u8) -> *mut u8 {
            let exc = bhc_make_some_exception(EXC_TAG_SOME_EXCEPTION, 77usize as *mut u8);
            bhc_throw(exc)
        }
        extern "C" fn handler(_env: *mut u8, exc: *mut u8) -> *mut u8 {
            // Handler receives the payload (not the SomeException wrapper)
            exc
        }
        let result = bhc_catch(action, ptr::null_mut(), handler, ptr::null_mut());
        assert_eq!(result as usize, 77);
    }

    #[test]
    fn test_exception_pending_reflects_state() {
        // `bhc_exception_pending` gates the effectful IO primitives so actions
        // sequenced after `error`/`throwIO` no-op until the exception is caught
        // or reported. It must track the thread-local exception state exactly.
        assert!(!bhc_exception_pending());
        BHC_EXCEPTION.with(|c| c.set(Some(std::ptr::dangling_mut::<u8>())));
        assert!(bhc_exception_pending());
        BHC_EXCEPTION.with(|c| c.set(None));
        assert!(!bhc_exception_pending());
    }

    #[test]
    fn test_exception_pending_cleared_after_catch() {
        // After `bhc_catch` handles a thrown exception, nothing is pending, so
        // the guard stops suppressing output (recovered programs print again).
        extern "C" fn thrower(_env: *mut u8) -> *mut u8 {
            bhc_throw(bhc_make_some_exception(
                EXC_TAG_SOME_EXCEPTION,
                std::ptr::dangling_mut::<u8>(),
            ))
        }
        extern "C" fn handler(_env: *mut u8, _exc: *mut u8) -> *mut u8 {
            ptr::null_mut()
        }
        let _ = bhc_catch(thrower, ptr::null_mut(), handler, ptr::null_mut());
        assert!(!bhc_exception_pending());
    }

    #[test]
    fn test_bhc_mask_runs_action() {
        extern "C" fn action(_env: *mut u8) -> *mut u8 {
            123usize as *mut u8
        }
        let result = bhc_mask(action, ptr::null_mut());
        assert_eq!(result as usize, 123);
    }

    #[test]
    fn test_bhc_unmask_runs_action() {
        extern "C" fn action(_env: *mut u8) -> *mut u8 {
            456usize as *mut u8
        }
        let result = bhc_unmask(action, ptr::null_mut());
        assert_eq!(result as usize, 456);
    }

    #[test]
    fn test_bhc_finally_no_exception() {
        extern "C" fn action(_env: *mut u8) -> *mut u8 {
            42usize as *mut u8
        }
        extern "C" fn cleanup(_env: *mut u8) -> *mut u8 {
            // Cleanup runs but result is ignored
            99usize as *mut u8
        }
        let result = bhc_finally(action, ptr::null_mut(), cleanup, ptr::null_mut());
        assert_eq!(result as usize, 42);
    }

    #[test]
    fn test_bhc_finally_with_exception() {
        extern "C" fn action(_env: *mut u8) -> *mut u8 {
            let exc = bhc_make_some_exception(EXC_TAG_SOME_EXCEPTION, 77usize as *mut u8);
            bhc_throw(exc)
        }
        extern "C" fn cleanup(_env: *mut u8) -> *mut u8 {
            ptr::null_mut()
        }
        // finally should re-throw; verify exception is pending
        let result = bhc_finally(action, ptr::null_mut(), cleanup, ptr::null_mut());
        assert_eq!(result, BHC_EXCEPTION_SENTINEL);
        // Exception should be pending in TLS as SomeException
        let exc = BHC_EXCEPTION.with(|cell| cell.replace(None));
        let exc_ptr = exc.unwrap();
        assert_eq!(bhc_exc_get_payload(exc_ptr) as usize, 77);
    }

    #[test]
    fn test_bhc_on_exception_no_exception() {
        extern "C" fn action(_env: *mut u8) -> *mut u8 {
            42usize as *mut u8
        }
        extern "C" fn handler(_env: *mut u8) -> *mut u8 {
            panic!("handler should not be called");
        }
        let result = bhc_on_exception(action, ptr::null_mut(), handler, ptr::null_mut());
        assert_eq!(result as usize, 42);
    }

    #[test]
    fn test_bhc_on_exception_with_exception() {
        extern "C" fn action(_env: *mut u8) -> *mut u8 {
            let exc = bhc_make_some_exception(EXC_TAG_SOME_EXCEPTION, 77usize as *mut u8);
            bhc_throw(exc)
        }
        static mut HANDLER_CALLED: bool = false;
        extern "C" fn handler(_env: *mut u8) -> *mut u8 {
            unsafe {
                HANDLER_CALLED = true;
            }
            ptr::null_mut()
        }
        unsafe {
            HANDLER_CALLED = false;
        }
        let result = bhc_on_exception(action, ptr::null_mut(), handler, ptr::null_mut());
        assert_eq!(result, BHC_EXCEPTION_SENTINEL);
        assert!(unsafe { HANDLER_CALLED });
        // Exception should be pending in TLS as SomeException (re-thrown)
        let exc = BHC_EXCEPTION.with(|cell| cell.replace(None));
        let exc_ptr = exc.unwrap();
        assert_eq!(bhc_exc_get_payload(exc_ptr) as usize, 77);
    }

    #[test]
    fn test_bhc_bracket_no_exception() {
        static mut RELEASED: bool = false;
        extern "C" fn acquire(_env: *mut u8) -> *mut u8 {
            10usize as *mut u8
        }
        extern "C" fn release(_env: *mut u8, _resource: *mut u8) -> *mut u8 {
            unsafe {
                RELEASED = true;
            }
            ptr::null_mut()
        }
        extern "C" fn use_fn(_env: *mut u8, resource: *mut u8) -> *mut u8 {
            // Return resource + 32
            ((resource as usize) + 32) as *mut u8
        }
        unsafe {
            RELEASED = false;
        }
        let result = bhc_bracket(
            acquire,
            ptr::null_mut(),
            release,
            ptr::null_mut(),
            use_fn,
            ptr::null_mut(),
        );
        assert_eq!(result as usize, 42);
        assert!(unsafe { RELEASED });
    }

    #[test]
    fn test_bhc_bracket_use_throws() {
        static mut RELEASED: bool = false;
        extern "C" fn acquire(_env: *mut u8) -> *mut u8 {
            10usize as *mut u8
        }
        extern "C" fn release(_env: *mut u8, _resource: *mut u8) -> *mut u8 {
            unsafe {
                RELEASED = true;
            }
            ptr::null_mut()
        }
        extern "C" fn use_fn(_env: *mut u8, _resource: *mut u8) -> *mut u8 {
            let exc = bhc_make_some_exception(EXC_TAG_SOME_EXCEPTION, 77usize as *mut u8);
            bhc_throw(exc)
        }
        unsafe {
            RELEASED = false;
        }
        let result = bhc_bracket(
            acquire,
            ptr::null_mut(),
            release,
            ptr::null_mut(),
            use_fn,
            ptr::null_mut(),
        );
        assert_eq!(result, BHC_EXCEPTION_SENTINEL);
        // Release must have been called even though use threw
        assert!(unsafe { RELEASED });
        // Exception should be pending in TLS as SomeException
        let exc = BHC_EXCEPTION.with(|cell| cell.replace(None));
        let exc_ptr = exc.unwrap();
        assert_eq!(bhc_exc_get_payload(exc_ptr) as usize, 77);
    }

    #[test]
    fn test_bhc_catch_typed_matching_tag() {
        extern "C" fn action(_env: *mut u8) -> *mut u8 {
            let exc = bhc_make_some_exception(EXC_TAG_IO_EXCEPTION, 88usize as *mut u8);
            bhc_throw(exc)
        }
        // An `IOException` reaches its handler whole, so it can be shown.
        extern "C" fn handler(_env: *mut u8, exc: *mut u8) -> *mut u8 {
            bhc_exc_get_payload(exc)
        }
        // Catch IOException — should match
        let result = bhc_catch_typed(
            action,
            ptr::null_mut(),
            handler,
            ptr::null_mut(),
            EXC_TAG_IO_EXCEPTION,
        );
        assert_eq!(result as usize, 88);
    }

    #[test]
    fn test_bhc_catch_typed_non_matching_tag() {
        extern "C" fn action(_env: *mut u8) -> *mut u8 {
            let exc = bhc_make_some_exception(EXC_TAG_IO_EXCEPTION, 88usize as *mut u8);
            bhc_throw(exc)
        }
        extern "C" fn handler(_env: *mut u8, _exc: *mut u8) -> *mut u8 {
            99usize as *mut u8
        }
        // Catch ErrorCall — should NOT match IOException
        let result = bhc_catch_typed(
            action,
            ptr::null_mut(),
            handler,
            ptr::null_mut(),
            EXC_TAG_ERROR_CALL,
        );
        assert_eq!(result, BHC_EXCEPTION_SENTINEL);
        // Exception should be re-thrown in TLS
        let exc = BHC_EXCEPTION.with(|cell| cell.replace(None));
        assert!(exc.is_some());
    }

    #[test]
    fn test_bhc_catch_typed_catch_all() {
        extern "C" fn action(_env: *mut u8) -> *mut u8 {
            let exc = bhc_make_some_exception(EXC_TAG_ERROR_CALL, 55usize as *mut u8);
            bhc_throw(exc)
        }
        // An `ErrorCall` reaches its handler whole, so it can be shown.
        extern "C" fn handler(_env: *mut u8, exc: *mut u8) -> *mut u8 {
            bhc_exc_get_payload(exc)
        }
        // Catch all (tag=0) — should match any exception type
        let result = bhc_catch_typed(
            action,
            ptr::null_mut(),
            handler,
            ptr::null_mut(),
            EXC_TAG_SOME_EXCEPTION,
        );
        assert_eq!(result as usize, 55);
    }

    #[test]
    fn test_bhc_make_some_exception() {
        let exc = bhc_make_some_exception(EXC_TAG_IO_EXCEPTION, 42usize as *mut u8);
        assert!(!exc.is_null());
        assert_eq!(bhc_exc_get_tag(exc), EXC_TAG_IO_EXCEPTION);
        assert_eq!(bhc_exc_get_payload(exc) as usize, 42);
    }

    #[test]
    fn test_show_char() {
        let s = bhc_show_char('a' as u32);
        let cstr = unsafe { std::ffi::CStr::from_ptr(s) };
        assert_eq!(cstr.to_str().unwrap(), "'a'");
        unsafe { bhc_free_string(s) };
    }

    // Tests for handle-based IO
    #[test]
    fn test_std_handle_sentinels() {
        let stdin = bhc_stdin();
        let stdout = bhc_stdout();
        let stderr = bhc_stderr();
        assert_eq!(handle_stream(stdin), HANDLE_STDIN);
        assert_eq!(handle_stream(stdout), HANDLE_STDOUT);
        assert_eq!(handle_stream(stderr), HANDLE_STDERR);
        // Each is a heap object, not a number in a pointer's place.
        for handle in [stdin, stdout, stderr] {
            assert_eq!(unsafe { object::tag(handle) }, object::HANDLE);
        }
        assert!(is_sentinel(stdin));
        assert!(is_sentinel(stdout));
        assert!(is_sentinel(stderr));
    }

    #[test]
    fn test_handle_properties_std() {
        let stdin = bhc_stdin();
        let stdout = bhc_stdout();
        assert_eq!(bhc_hIsOpen(stdin), 1);
        assert_eq!(bhc_hIsClosed(stdin), 0);
        assert_eq!(bhc_hIsReadable(stdin), 1);
        assert_eq!(bhc_hIsWritable(stdin), 0);
        assert_eq!(bhc_hIsSeekable(stdin), 0);
        assert_eq!(bhc_hIsOpen(stdout), 1);
        assert_eq!(bhc_hIsReadable(stdout), 0);
        assert_eq!(bhc_hIsWritable(stdout), 1);
    }

    #[test]
    fn test_open_close_file() {
        // Create a temp file
        let tmp = std::env::temp_dir().join("bhc_test_open_close.txt");
        std::fs::write(&tmp, "hello").unwrap();
        let path = CString::new(tmp.to_str().unwrap()).unwrap();

        let handle = unsafe { bhc_open_file(path.as_ptr(), 0) }; // ReadMode
        assert!(!handle.is_null());
        assert!(!is_sentinel(handle));
        assert_eq!(bhc_hIsOpen(handle), 1);
        assert_eq!(bhc_hIsReadable(handle), 1);
        assert_eq!(bhc_hIsWritable(handle), 0);

        unsafe { bhc_close_handle(handle) };
        assert_eq!(bhc_hIsClosed(handle), 1);
        assert_eq!(bhc_hIsOpen(handle), 0);

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn test_file_read_write() {
        let tmp = std::env::temp_dir().join("bhc_test_rw.txt");
        let path = CString::new(tmp.to_str().unwrap()).unwrap();

        // Write
        let wh = unsafe { bhc_open_file(path.as_ptr(), 1) }; // WriteMode
        assert!(!wh.is_null());
        let content = CString::new("line1\nline2\n").unwrap();
        unsafe { bhc_hPutStr(wh, content.as_ptr()) };
        unsafe { bhc_hFlush(wh) };
        unsafe { bhc_close_handle(wh) };

        // Read line by line
        let rh = unsafe { bhc_open_file(path.as_ptr(), 0) }; // ReadMode
        assert!(!rh.is_null());
        let line1 = unsafe { bhc_hGetLine(rh) };
        assert!(!line1.is_null());
        let l1 = unsafe { CStr::from_ptr(line1) }.to_str().unwrap();
        assert_eq!(l1, "line1");
        unsafe { bhc_free_string(line1) };

        let line2 = unsafe { bhc_hGetLine(rh) };
        assert!(!line2.is_null());
        let l2 = unsafe { CStr::from_ptr(line2) }.to_str().unwrap();
        assert_eq!(l2, "line2");
        unsafe { bhc_free_string(line2) };

        unsafe { bhc_close_handle(rh) };
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn test_exists_and_is_directory() {
        let tmp = std::env::temp_dir().join("bhc_test_exists.txt");
        std::fs::write(&tmp, "x").unwrap();
        let path = CString::new(tmp.to_str().unwrap()).unwrap();

        assert_eq!(unsafe { bhc_exists(path.as_ptr()) }, 1);
        assert_eq!(unsafe { bhc_is_directory(path.as_ptr()) }, 0);

        let dir_path = CString::new(std::env::temp_dir().to_str().unwrap()).unwrap();
        assert_eq!(unsafe { bhc_is_directory(dir_path.as_ptr()) }, 1);

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn test_get_prog_name() {
        // A Haskell `String` now: a cons list, not a C string.
        let name = bhc_get_prog_name();
        assert!(!name.is_null());
        assert_eq!(unsafe { object::tag(name) }, 1, "a non-empty cons cell");
    }

    #[test]
    fn test_get_current_directory() {
        let dir = bhc_get_current_directory();
        assert!(!dir.is_null());
        unsafe { bhc_free_string(dir) };
    }

    #[test]
    fn test_get_args() {
        let args = bhc_get_args();
        assert!(!args.is_null());
        // At minimum there should be the program name
        let tag = unsafe { object::tag(args) };
        assert!(tag == 0 || tag == 1); // nil or cons
    }

    #[test]
    fn test_seek_tell() {
        let tmp = std::env::temp_dir().join("bhc_test_seek.txt");
        std::fs::write(&tmp, "abcdef").unwrap();
        let path = CString::new(tmp.to_str().unwrap()).unwrap();

        let h = unsafe { bhc_open_file(path.as_ptr(), 0) }; // ReadMode
        assert!(!h.is_null());

        // Tell should start at 0
        assert_eq!(unsafe { bhc_hTell(h) }, 0);

        // Seek to position 3
        unsafe { bhc_hSeek(h, 0, 3) }; // AbsoluteSeek
        assert_eq!(unsafe { bhc_hTell(h) }, 3);

        // Read char at position 3 should be 'd'
        let ch = unsafe { bhc_hGetChar(h) };
        assert_eq!(ch, b'd' as c_int);

        unsafe { bhc_close_handle(h) };
        let _ = std::fs::remove_file(&tmp);
    }
}

#[cfg(test)]
mod ffloat_tests {
    use super::format_ffloat;

    #[test]
    fn show_ffloat_matches_ghc() {
        assert_eq!(format_ffloat(1.23456, Some(2)), "1.23");
        assert_eq!(format_ffloat(2.675, Some(2)), "2.68");
        assert_eq!(format_ffloat(0.001234, Some(3)), "0.001");
        assert_eq!(format_ffloat(0.0016, Some(3)), "0.002");
        assert_eq!(format_ffloat(9.999, Some(2)), "10.00");
        assert_eq!(format_ffloat(1.5, Some(0)), "2");
        assert_eq!(format_ffloat(-2.5, Some(1)), "-2.5");
        assert_eq!(format_ffloat(3.0, None), "3.0");
        assert_eq!(format_ffloat(0.01, None), "0.01");
        assert_eq!(format_ffloat(1e22, None), "10000000000000000000000.0");
        assert_eq!(format_ffloat(123.456, Some(1)), "123.5");
        assert_eq!(format_ffloat(0.0, Some(2)), "0.00");
        // Exactly half rounds to even, as GHC's roundTo.
        assert_eq!(format_ffloat(2.25, Some(1)), "2.2");
        assert_eq!(format_ffloat(2.35, Some(1)), "2.4");
        assert_eq!(format_ffloat(0.5, Some(0)), "0");
        assert_eq!(format_ffloat(2.5, Some(0)), "2");
    }
}

// ----------------------------------------------------------------------------
// Value representation (#94)
// ----------------------------------------------------------------------------

/// Tell the runtime how the program holds scalars in value words: nonzero
/// for boxed. Called once by the compiled program's `main`, before any
/// Haskell code runs.
#[no_mangle]
pub extern "C" fn bhc_rts_set_value_rep(boxed: i32) {
    bhc_rts_alloc::object::set_boxed(boxed != 0);
}

/// The value word for an `Int` (or a `Char`, as its code point) in boxed
/// mode. Generated code calls this only when built for boxed values.
#[no_mangle]
pub extern "C" fn bhc_box_int(value: i64) -> *mut u8 {
    bhc_rts_alloc::object::word_of_int(value)
}

/// The value word for a `Double`, given its bits, in boxed mode.
#[no_mangle]
pub extern "C" fn bhc_box_double(bits: i64) -> *mut u8 {
    bhc_rts_alloc::object::word_of_double(f64::from_bits(bits as u64))
}

/// The scalar in a value word in boxed mode, as its bits: the `Int`, the
/// code point, or the bits of the `Double` in the box.
///
/// Any other object is read as its address. Generated code reads words of
/// types it does not know this way to compare two values, and for a value
/// that is not a scalar that has always been a comparison of identity:
/// reading a constructor as its tag made any two `Str`s equal.
///
/// # Safety
///
/// `word` must be null or point to a heap object.
#[no_mangle]
pub unsafe extern "C" fn bhc_unbox(word: *const u8) -> i64 {
    use bhc_rts_alloc::object;
    if word.is_null() {
        return 0;
    }
    // SAFETY: the caller guarantees a heap object; a thunk is forced first.
    unsafe {
        let word = bhc_force(word.cast_mut()).cast_const();
        match object::tag(word) {
            object::BOXED_INT | object::BOXED_CHAR | object::BOXED_DOUBLE => {
                *word.cast::<i64>().add(1)
            }
            _ => word as i64,
        }
    }
}

/// The value of a word that is a suspended computation, or a scalar's own
/// bits, or any other object, when the code at hand cannot know which.
///
/// Generated code suspends an argument of type `f a` that calls back into the
/// function being defined (`fmap g (go (n - 1))`): for a parser that is what
/// makes the recursion finite. At `newtype K a b = K a` the same word is
/// where an `Int` would be, and reading the thunk as one gave its address.
///
/// A word is taken for a thunk when it points into the heap at an object
/// with a thunk's header. An `Int` equal to the address of a live thunk
/// would be mistaken for it; built for boxed values the question does not
/// arise (#94).
///
/// # Safety
///
/// `word` may be anything; if it is the address of a thunk, forcing it runs
/// Haskell code.
#[no_mangle]
pub unsafe extern "C" fn bhc_force_word(word: *mut u8) -> *mut u8 {
    let address = word as usize;
    if address & 7 != 0 || !crate::bump::in_chunk(address) {
        return word;
    }
    // SAFETY: an aligned address within a chunk is readable.
    match unsafe { object::tag(word) } {
        BHC_TAG_THUNK | BHC_TAG_BLACKHOLE | BHC_TAG_INDIRECTION => {
            // SAFETY: the header is a thunk's. Its value may be a thunk too.
            unsafe { bhc_force_word(bhc_force(word)) }
        }
        _ => word,
    }
}

/// The tag of a value of an enumeration (`Bool`, `Ordering`, a type whose
/// constructors carry nothing) in boxed mode: the constructor's tag, or the
/// number in the box generated code made from a comparison.
///
/// # Safety
///
/// `word` must be null or point to a heap object.
#[no_mangle]
pub unsafe extern "C" fn bhc_enum_tag(word: *const u8) -> i64 {
    use bhc_rts_alloc::object;
    if word.is_null() {
        return 0;
    }
    // SAFETY: the caller guarantees a heap object; a thunk is forced first.
    unsafe {
        let word = bhc_force(word.cast_mut()).cast_const();
        match object::tag(word) {
            object::BOXED_INT | object::BOXED_CHAR | object::BOXED_DOUBLE => {
                *word.cast::<i64>().add(1)
            }
            tag => tag,
        }
    }
}

/// The mantissa and exponent of `decodeFloat`, as in base: `x = m * 2^e`
/// with `|m|` in `[2^(d-1), 2^d)` for the type's `d` digits (53 for
/// `Double`, 24 for `Float`, `single != 0`), and `(0, 0)` for zero. A
/// `Float` arrives widened to `f64`; its value is exact in `f32`.
fn decode_float_parts(x: f64, single: i64) -> (i64, i64) {
    if x == 0.0 || !x.is_finite() {
        // base gives an unspecified pair for NaN and infinity; zero is (0, 0).
        return (0, 0);
    }
    let (bits, mant_bits, exp_bits, bias) = if single != 0 {
        ((x as f32).to_bits() as u64, 23u32, 8u32, 127i64)
    } else {
        (x.to_bits(), 52u32, 11u32, 1023i64)
    };
    let negative = bits >> (mant_bits + exp_bits) & 1 == 1;
    let raw_exp = ((bits >> mant_bits) & ((1u64 << exp_bits) - 1)) as i64;
    let raw_mant = bits & ((1u64 << mant_bits) - 1);
    let (mut m, mut e) = if raw_exp == 0 {
        (raw_mant, 1 - bias - mant_bits as i64)
    } else {
        (
            raw_mant | (1u64 << mant_bits),
            raw_exp - bias - mant_bits as i64,
        )
    };
    // A subnormal is normalised so the mantissa has the full digits.
    while m & (1u64 << mant_bits) == 0 {
        m <<= 1;
        e -= 1;
    }
    let m = m as i64;
    (if negative { -m } else { m }, e)
}

/// `decodeFloat`'s mantissa, as an `Integer`.
#[no_mangle]
pub extern "C" fn bhc_decode_float_mantissa(x: f64, single: i64) -> *mut u8 {
    new_integer(BigInt::from(decode_float_parts(x, single).0))
}

/// `decodeFloat`'s exponent.
#[no_mangle]
pub extern "C" fn bhc_decode_float_exponent(x: f64, single: i64) -> i64 {
    decode_float_parts(x, single).1
}

/// `encodeFloat m e`: `m * 2^e`, rounded to the type (`single != 0` for
/// `Float`). The scaling is done in steps so an intermediate power of two
/// does not overflow or underflow before the mantissa is applied.
#[no_mangle]
pub extern "C" fn bhc_encode_float(m: *const u8, e: i64, single: i64) -> f64 {
    use num_traits::ToPrimitive;
    let big = unsafe { integer(m) };
    // Keep the mantissa's top 64 bits; the rest only matters for rounding
    // a mantissa longer than any float, which base also rounds.
    let shift = big.bits().saturating_sub(64) as i64;
    let top = (big >> shift as usize).to_f64().unwrap_or(0.0);
    let mut r = top;
    let mut e = e + shift;
    while e > 0 {
        let step = e.min(1000);
        r *= 2f64.powi(step as i32);
        e -= step;
    }
    while e < 0 {
        let step = (-e).min(1000);
        r /= 2f64.powi(step as i32);
        e += step;
    }
    if single != 0 {
        (r as f32) as f64
    } else {
        r
    }
}

/// `m * 2^e` for a mantissa that fits a float exactly, scaled in steps so an
/// intermediate power of two does not overflow or underflow, rounded to the
/// type (`single != 0` for `Float`).
fn scale_mantissa(m: i64, mut e: i64, single: i64) -> f64 {
    let mut r = m as f64;
    while e > 0 {
        let step = e.min(1000);
        r *= 2f64.powi(step as i32);
        e -= step;
    }
    while e < 0 {
        let step = (-e).min(1000);
        r /= 2f64.powi(step as i32);
        e += step;
    }
    if single != 0 {
        (r as f32) as f64
    } else {
        r
    }
}

/// The digits of the type: 24 for `Float` (`single != 0`), 53 for `Double`.
fn float_digits(single: i64) -> i64 {
    if single != 0 {
        24
    } else {
        53
    }
}

/// `exponent x`, as in base: `0` for zero, else `e + floatDigits x` with
/// `(m, e) = decodeFloat x`.
#[no_mangle]
pub extern "C" fn bhc_float_exponent(x: f64, single: i64) -> i64 {
    let (m, e) = decode_float_parts(x, single);
    if m == 0 {
        0
    } else {
        e + float_digits(single)
    }
}

/// `significand x`, as in base: `encodeFloat m (negate (floatDigits x))`,
/// the mantissa scaled into `[0.5, 1)`, with its sign.
#[no_mangle]
pub extern "C" fn bhc_float_significand(x: f64, single: i64) -> f64 {
    let (m, _) = decode_float_parts(x, single);
    scale_mantissa(m, -float_digits(single), single)
}

/// `scaleFloat k x`, as in base: `x` itself for zero, NaN and infinity,
/// else `x * 2^k` with `k` clamped to the type's exponent range plus its
/// digits, so a huge `k` saturates rather than wrapping.
#[no_mangle]
pub extern "C" fn bhc_scale_float(k: i64, x: f64, single: i64) -> f64 {
    if k == 0 || x == 0.0 || !x.is_finite() {
        return x;
    }
    let (lo, hi) = if single != 0 {
        (-125, 128)
    } else {
        (-1021, 1024)
    };
    let bound = hi - lo + 4 * float_digits(single);
    let (m, e) = decode_float_parts(x, single);
    scale_mantissa(m, e + k.clamp(-bound, bound), single)
}

#[cfg(test)]
mod decode_float_tests {
    use super::decode_float_parts;

    #[test]
    fn decodes_like_base() {
        // GHC: decodeFloat (1.0 :: Double) == (4503599627370496, -52)
        assert_eq!(decode_float_parts(1.0, 0), (4503599627370496, -52));
        assert_eq!(decode_float_parts(-0.75, 0), (-6755399441055744, -53));
        // GHC: decodeFloat (1.0 :: Float) == (8388608, -23)
        assert_eq!(decode_float_parts(1.0, 1), (8388608, -23));
        assert_eq!(decode_float_parts(0.0, 0), (0, 0));
        // The smallest subnormal Double, 2^-1074.
        assert_eq!(
            decode_float_parts(f64::from_bits(1), 0),
            (4503599627370496, -1126)
        );
    }

    #[test]
    fn real_float_helpers_like_base() {
        use super::{bhc_float_exponent, bhc_float_significand, bhc_scale_float};
        // GHC: exponent 8.0 == 4, significand 8.0 == 0.5, exponent 0 == 0.
        assert_eq!(bhc_float_exponent(8.0, 0), 4);
        assert_eq!(bhc_float_exponent(0.0, 0), 0);
        assert_eq!(bhc_float_significand(8.0, 0), 0.5);
        assert_eq!(bhc_float_significand(-3.0, 1), -0.75);
        // GHC: scaleFloat 3 1.5 == 12.0; a huge k saturates to infinity.
        assert_eq!(bhc_scale_float(3, 1.5, 0), 12.0);
        assert_eq!(bhc_scale_float(i64::MAX, 1.0, 0), f64::INFINITY);
        assert_eq!(bhc_scale_float(-5, 0.0, 0), 0.0);
    }
}

#[cfg(test)]
mod efloat_tests {
    use super::{format_efloat, format_gfloat};

    #[test]
    fn efloat_matches_ghc() {
        assert_eq!(format_efloat(1234.5, None), "1.2345e3");
        assert_eq!(format_efloat(1234.5, Some(2)), "1.23e3");
        assert_eq!(format_efloat(0.0001, None), "1.0e-4");
        assert_eq!(format_efloat(9.99, Some(1)), "1.0e1");
        assert_eq!(format_efloat(0.0, None), "0.0e0");
        assert_eq!(format_efloat(-2.5, Some(0)), "-2e0");
        assert_eq!(format_efloat(5.0, None), "5.0e0");
    }

    #[test]
    fn gfloat_switches_at_ghcs_bounds() {
        assert_eq!(format_gfloat(0.0001, None), "1.0e-4");
        assert_eq!(format_gfloat(123.5, None), "123.5");
        assert_eq!(format_gfloat(1.0e8, None), "1.0e8");
    }
}
