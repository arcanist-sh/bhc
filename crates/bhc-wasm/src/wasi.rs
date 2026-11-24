//! WASI (WebAssembly System Interface) support.
//!
//! This module provides WASI imports and runtime functions needed for
//! standalone WASM execution with wasmtime, wasmer, or other WASI runtimes.

use crate::codegen::{WasmFunc, WasmFuncType, WasmGlobal, WasmImport, WasmImportKind};
use crate::{WasmInstr, WasmType};

/// Marker bit set in the length word of a length-prefixed string (`pstr`),
/// distinguishing it from a cons-cell `[Char]` (whose first word is the `:`
/// tag `1`). String length is small, so bit 30 is always free.
pub const PSTR_MARKER: i32 = 0x4000_0000;
/// Mask to recover the true length from a `pstr` length word.
pub const PSTR_LEN_MASK: i32 = 0x3FFF_FFFF;

/// Generate the standard WASI imports needed for basic I/O.
///
/// Returns a list of imports for:
/// - `fd_write`: Write to a file descriptor (used for stdout/stderr)
/// - `proc_exit`: Exit the process with a status code
/// - `fd_read`: Read from a file descriptor
/// - `args_sizes_get`: Get command line argument sizes
/// - `args_get`: Get command line arguments
/// - `environ_sizes_get`: Get environment variable sizes
/// - `environ_get`: Get environment variables
pub fn generate_wasi_imports() -> Vec<WasmImport> {
    vec![
        // fd_write(fd: i32, iovs: i32, iovs_len: i32, nwritten: i32) -> i32
        // Writes data to a file descriptor
        WasmImport {
            module: "wasi_snapshot_preview1".to_string(),
            name: "fd_write".to_string(),
            kind: WasmImportKind::Func(WasmFuncType::new(
                vec![WasmType::I32, WasmType::I32, WasmType::I32, WasmType::I32],
                vec![WasmType::I32],
            )),
        },
        // proc_exit(code: i32)
        // Terminates the process
        WasmImport {
            module: "wasi_snapshot_preview1".to_string(),
            name: "proc_exit".to_string(),
            kind: WasmImportKind::Func(WasmFuncType::new(vec![WasmType::I32], vec![])),
        },
        // fd_read(fd: i32, iovs: i32, iovs_len: i32, nread: i32) -> i32
        // Reads data from a file descriptor
        WasmImport {
            module: "wasi_snapshot_preview1".to_string(),
            name: "fd_read".to_string(),
            kind: WasmImportKind::Func(WasmFuncType::new(
                vec![WasmType::I32, WasmType::I32, WasmType::I32, WasmType::I32],
                vec![WasmType::I32],
            )),
        },
        // args_sizes_get(argc: i32, argv_buf_size: i32) -> i32
        // Returns the number of arguments and total buffer size needed
        WasmImport {
            module: "wasi_snapshot_preview1".to_string(),
            name: "args_sizes_get".to_string(),
            kind: WasmImportKind::Func(WasmFuncType::new(
                vec![WasmType::I32, WasmType::I32],
                vec![WasmType::I32],
            )),
        },
        // args_get(argv: i32, argv_buf: i32) -> i32
        // Fills argv with pointers to argument strings, argv_buf with the strings
        WasmImport {
            module: "wasi_snapshot_preview1".to_string(),
            name: "args_get".to_string(),
            kind: WasmImportKind::Func(WasmFuncType::new(
                vec![WasmType::I32, WasmType::I32],
                vec![WasmType::I32],
            )),
        },
        // environ_sizes_get(environc: i32, environ_buf_size: i32) -> i32
        // Returns the number of environment variables and total buffer size needed
        WasmImport {
            module: "wasi_snapshot_preview1".to_string(),
            name: "environ_sizes_get".to_string(),
            kind: WasmImportKind::Func(WasmFuncType::new(
                vec![WasmType::I32, WasmType::I32],
                vec![WasmType::I32],
            )),
        },
        // environ_get(environ: i32, environ_buf: i32) -> i32
        // Fills environ with pointers to env var strings, environ_buf with the strings
        WasmImport {
            module: "wasi_snapshot_preview1".to_string(),
            name: "environ_get".to_string(),
            kind: WasmImportKind::Func(WasmFuncType::new(
                vec![WasmType::I32, WasmType::I32],
                vec![WasmType::I32],
            )),
        },
        // path_open(dirfd, dirflags, path, path_len, oflags,
        //           fs_rights_base: u64, fs_rights_inheriting: u64,
        //           fdflags, opened_fd_out) -> errno
        // Opens a file relative to a preopened directory fd. Backs host-backed
        // readFile/writeFile (requires a `--dir` preopen at runtime).
        WasmImport {
            module: "wasi_snapshot_preview1".to_string(),
            name: "path_open".to_string(),
            kind: WasmImportKind::Func(WasmFuncType::new(
                vec![
                    WasmType::I32, // dirfd
                    WasmType::I32, // dirflags
                    WasmType::I32, // path ptr
                    WasmType::I32, // path len
                    WasmType::I32, // oflags
                    WasmType::I64, // fs_rights_base
                    WasmType::I64, // fs_rights_inheriting
                    WasmType::I32, // fdflags
                    WasmType::I32, // opened_fd out ptr
                ],
                vec![WasmType::I32],
            )),
        },
        // fd_close(fd) -> errno
        WasmImport {
            module: "wasi_snapshot_preview1".to_string(),
            name: "fd_close".to_string(),
            kind: WasmImportKind::Func(WasmFuncType::new(vec![WasmType::I32], vec![WasmType::I32])),
        },
    ]
}

/// Index of fd_write in imports (assuming it's the first function import).
pub const FD_WRITE_IDX: u32 = 0;
/// Index of proc_exit in imports.
pub const PROC_EXIT_IDX: u32 = 1;
/// Index of fd_read in imports.
pub const FD_READ_IDX: u32 = 2;
/// Index of args_sizes_get in imports.
pub const ARGS_SIZES_GET_IDX: u32 = 3;
/// Index of args_get in imports.
pub const ARGS_GET_IDX: u32 = 4;
/// Index of environ_sizes_get in imports.
pub const ENVIRON_SIZES_GET_IDX: u32 = 5;
/// Index of environ_get in imports.
pub const ENVIRON_GET_IDX: u32 = 6;
/// Index of path_open in imports.
pub const PATH_OPEN_IDX: u32 = 7;
/// Index of fd_close in imports.
pub const FD_CLOSE_IDX: u32 = 8;

/// The file descriptor of the first `--dir` preopen. WASI runtimes assign
/// preopened directories starting at fd 3; a program run with `--dir=.` gets the
/// current directory here. Host-backed file IO opens paths relative to it.
const PREOPEN_FD: i32 = 3;
/// `path_open` scratch: 4-byte cell receiving the opened file descriptor.
const FILE_FD_OUT: i32 = 1036;
/// `lookupflags`: follow symlinks during path resolution.
const LOOKUP_SYMLINK_FOLLOW: i32 = 1;
/// `oflags` bit: create the file if it does not exist.
const OFLAGS_CREAT: i32 = 1;
/// `oflags` bit: truncate the file to zero length on open.
const OFLAGS_TRUNC: i32 = 8;
/// `rights` bit for `fd_read` (minimal rights requested for reads).
const RIGHTS_FD_READ: i64 = 2;
/// `rights` bit for `fd_write` (minimal rights requested for writes).
const RIGHTS_FD_WRITE: i64 = 64;

/// Stdout file descriptor.
pub const STDOUT_FD: i32 = 1;
/// Stderr file descriptor.
pub const STDERR_FD: i32 = 2;

/// Emit an early-return guard at the start of a void output function: if the
/// pending-exception flag is set, the effect is suppressed (the eager-IO
/// exception model — effects no-op while an exception is propagating).
fn emit_exn_guard(func: &mut WasmFunc, exn_flag_idx: Option<u32>) {
    let Some(idx) = exn_flag_idx else { return };
    func.emit(WasmInstr::GlobalGet(idx));
    func.emit(WasmInstr::If(None));
    func.emit(WasmInstr::Return);
    func.emit(WasmInstr::End);
}

/// Generate the heap pointer global variable.
///
/// Generate `make_rational(a, b) -> ptr`: build a normalized `Ratio Int`
/// (`[num | den]`, 8 bytes) from a raw numerator/denominator. The denominator is
/// made positive and the pair is reduced by their gcd (Euclid).
pub fn generate_make_rational(alloc_idx: u32) -> WasmFunc {
    let mut func = WasmFunc::new(WasmFuncType::new(
        vec![WasmType::I32, WasmType::I32], // a (num), b (den)
        vec![WasmType::I32],                // pointer to [num|den]
    ));
    func.name = Some("make_rational".to_string());
    func.exported = true;
    let a = 0;
    let b = 1;
    let x = func.add_local(WasmType::I32);
    let y = func.add_local(WasmType::I32);
    let t = func.add_local(WasmType::I32);
    let ptr = func.add_local(WasmType::I32);

    // Make the denominator positive: if b < 0 then a = -a, b = -b.
    func.emit(WasmInstr::LocalGet(b));
    func.emit(WasmInstr::I32Const(0));
    func.emit(WasmInstr::I32LtS);
    func.emit(WasmInstr::If(None));
    func.emit(WasmInstr::I32Const(0));
    func.emit(WasmInstr::LocalGet(a));
    func.emit(WasmInstr::I32Sub);
    func.emit(WasmInstr::LocalSet(a));
    func.emit(WasmInstr::I32Const(0));
    func.emit(WasmInstr::LocalGet(b));
    func.emit(WasmInstr::I32Sub);
    func.emit(WasmInstr::LocalSet(b));
    func.emit(WasmInstr::End);

    // x = |a|
    func.emit(WasmInstr::LocalGet(a));
    func.emit(WasmInstr::I32Const(0));
    func.emit(WasmInstr::I32LtS);
    func.emit(WasmInstr::If(Some(WasmType::I32)));
    func.emit(WasmInstr::I32Const(0));
    func.emit(WasmInstr::LocalGet(a));
    func.emit(WasmInstr::I32Sub);
    func.emit(WasmInstr::Else);
    func.emit(WasmInstr::LocalGet(a));
    func.emit(WasmInstr::End);
    func.emit(WasmInstr::LocalSet(x));
    // y = b
    func.emit(WasmInstr::LocalGet(b));
    func.emit(WasmInstr::LocalSet(y));

    // Euclid: while y != 0 { t = y; y = x % y; x = t }. x ends as gcd(|a|, b).
    func.emit(WasmInstr::Block(None));
    func.emit(WasmInstr::Loop(None));
    func.emit(WasmInstr::LocalGet(y));
    func.emit(WasmInstr::I32Eqz);
    func.emit(WasmInstr::BrIf(1));
    func.emit(WasmInstr::LocalGet(y));
    func.emit(WasmInstr::LocalSet(t));
    func.emit(WasmInstr::LocalGet(x));
    func.emit(WasmInstr::LocalGet(y));
    func.emit(WasmInstr::I32RemS);
    func.emit(WasmInstr::LocalSet(y));
    func.emit(WasmInstr::LocalGet(t));
    func.emit(WasmInstr::LocalSet(x));
    func.emit(WasmInstr::Br(0));
    func.emit(WasmInstr::End); // loop
    func.emit(WasmInstr::End); // block

    // Guard against a zero gcd (0 % 0): treat as 1.
    func.emit(WasmInstr::LocalGet(x));
    func.emit(WasmInstr::I32Eqz);
    func.emit(WasmInstr::If(None));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::LocalSet(x));
    func.emit(WasmInstr::End);

    // ptr = alloc(8); [ptr] = a/x; [ptr+4] = b/x.
    func.emit(WasmInstr::I32Const(8));
    func.emit(WasmInstr::Call(alloc_idx));
    func.emit(WasmInstr::LocalSet(ptr));
    func.emit(WasmInstr::LocalGet(ptr));
    func.emit(WasmInstr::LocalGet(a));
    func.emit(WasmInstr::LocalGet(x));
    func.emit(WasmInstr::I32DivS);
    func.emit(WasmInstr::I32Store(2, 0));
    func.emit(WasmInstr::LocalGet(ptr));
    func.emit(WasmInstr::LocalGet(b));
    func.emit(WasmInstr::LocalGet(x));
    func.emit(WasmInstr::I32DivS);
    func.emit(WasmInstr::I32Store(2, 4));
    func.emit(WasmInstr::LocalGet(ptr));
    func.emit(WasmInstr::End);
    func
}

/// This global tracks the current end of the heap for allocation.
/// Initial value points after static data (e.g., at 64KB = 65536).
pub fn generate_heap_pointer_global() -> WasmGlobal {
    WasmGlobal {
        name: Some("heap_ptr".to_string()),
        ty: WasmType::I32,
        mutable: true,
        init: WasmInstr::I32Const(65536), // Start heap at 64KB
    }
}

/// Generate a simple bump allocator function.
///
/// This implements: `alloc(size: i32) -> i32`
/// Returns a pointer to allocated memory by bumping the heap pointer.
pub fn generate_alloc_function(heap_ptr_global: u32) -> WasmFunc {
    let mut func = WasmFunc::new(WasmFuncType::new(vec![WasmType::I32], vec![WasmType::I32]));
    func.name = Some("alloc".to_string());
    func.exported = true;
    func.export_name = Some("alloc".to_string());

    let result_local = func.add_local(WasmType::I32); // returned (old) heap pointer
    let new_top_local = func.add_local(WasmType::I32); // bumped, 8-byte-aligned top

    // result = heap_ptr (the object's start, returned to the caller)
    func.emit(WasmInstr::GlobalGet(heap_ptr_global));
    func.emit(WasmInstr::LocalTee(result_local));

    // new_top = align8(heap_ptr + size)
    func.emit(WasmInstr::LocalGet(0)); // size parameter
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::I32Const(7));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::I32Const(-8)); // ~7
    func.emit(WasmInstr::I32And);
    func.emit(WasmInstr::LocalTee(new_top_local));
    func.emit(WasmInstr::GlobalSet(heap_ptr_global));

    // Grow linear memory on demand: if the new top exceeds the current size,
    // grow by enough whole pages so the allocation's bytes are backed.
    // current bytes = memory.size() * 65536
    func.emit(WasmInstr::LocalGet(new_top_local));
    func.emit(WasmInstr::MemorySize);
    func.emit(WasmInstr::I32Const(16));
    func.emit(WasmInstr::I32Shl);
    func.emit(WasmInstr::I32GtU);
    func.emit(WasmInstr::If(None));
    // pages = ceil((new_top - current_bytes) / 65536)
    func.emit(WasmInstr::LocalGet(new_top_local));
    func.emit(WasmInstr::MemorySize);
    func.emit(WasmInstr::I32Const(16));
    func.emit(WasmInstr::I32Shl);
    func.emit(WasmInstr::I32Sub);
    func.emit(WasmInstr::I32Const(0xFFFF)); // 65535
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::I32Const(16));
    func.emit(WasmInstr::I32ShrU);
    func.emit(WasmInstr::MemoryGrow);
    func.emit(WasmInstr::Drop); // ignore result; a failed grow traps on later access
    func.emit(WasmInstr::End);

    // Return the object's start.
    func.emit(WasmInstr::LocalGet(result_local));
    func.emit(WasmInstr::End);

    func
}

/// Generate the print_i32 function for debugging.
///
/// Prints an i32 value to stdout using WASI fd_write.
/// Uses memory at a fixed offset for the iovec structure.
pub fn generate_print_i32(fd_write_idx: u32, exn_flag_idx: Option<u32>) -> WasmFunc {
    let mut func = WasmFunc::new(WasmFuncType::new(vec![WasmType::I32], vec![]));
    func.name = Some("print_i32".to_string());
    func.exported = true;

    emit_exn_guard(&mut func, exn_flag_idx);

    // Convert i32 to decimal string in memory
    // Use fixed memory locations:
    // - 0-16: scratch space for number string
    // - 16-24: iovec structure

    let num_local = func.add_local(WasmType::I32); // number to print
    let ptr_local = func.add_local(WasmType::I32); // string pointer
    let len_local = func.add_local(WasmType::I32); // string length
    let digit_local = func.add_local(WasmType::I32);
    let is_neg_local = func.add_local(WasmType::I32);

    // Store parameter in local
    func.emit(WasmInstr::LocalGet(0));
    func.emit(WasmInstr::LocalSet(num_local));

    // Start at end of buffer (position 15)
    func.emit(WasmInstr::I32Const(15));
    func.emit(WasmInstr::LocalSet(ptr_local));

    // Initialize length to 0
    func.emit(WasmInstr::I32Const(0));
    func.emit(WasmInstr::LocalSet(len_local));

    // Check if negative
    func.emit(WasmInstr::LocalGet(num_local));
    func.emit(WasmInstr::I32Const(0));
    func.emit(WasmInstr::I32LtS);
    func.emit(WasmInstr::LocalSet(is_neg_local));

    // If negative, negate
    func.emit(WasmInstr::LocalGet(is_neg_local));
    func.emit(WasmInstr::If(None));
    func.emit(WasmInstr::I32Const(0));
    func.emit(WasmInstr::LocalGet(num_local));
    func.emit(WasmInstr::I32Sub);
    func.emit(WasmInstr::LocalSet(num_local));
    func.emit(WasmInstr::End);

    // Handle zero case
    func.emit(WasmInstr::LocalGet(num_local));
    func.emit(WasmInstr::I32Eqz);
    func.emit(WasmInstr::If(None));
    // Store '0' at position 15
    func.emit(WasmInstr::LocalGet(ptr_local));
    func.emit(WasmInstr::I32Const(48)); // '0'
    func.emit(WasmInstr::I32Store8(0, 0));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::LocalSet(len_local));
    // Decrement ptr to maintain invariant: ptr points one before first digit
    // (the post-loop adjustment at the end adds 1 back)
    func.emit(WasmInstr::LocalGet(ptr_local));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::I32Sub);
    func.emit(WasmInstr::LocalSet(ptr_local));
    func.emit(WasmInstr::Else);

    // Convert digits loop
    func.emit(WasmInstr::Block(None)); // break target
    func.emit(WasmInstr::Loop(None)); // continue target

    // Get digit: num % 10
    func.emit(WasmInstr::LocalGet(num_local));
    func.emit(WasmInstr::I32Const(10));
    func.emit(WasmInstr::I32RemU);
    func.emit(WasmInstr::I32Const(48)); // '0'
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::LocalSet(digit_local));

    // Store digit (single byte)
    func.emit(WasmInstr::LocalGet(ptr_local));
    func.emit(WasmInstr::LocalGet(digit_local));
    func.emit(WasmInstr::I32Store8(0, 0));

    // num = num / 10
    func.emit(WasmInstr::LocalGet(num_local));
    func.emit(WasmInstr::I32Const(10));
    func.emit(WasmInstr::I32DivU);
    func.emit(WasmInstr::LocalSet(num_local));

    // ptr--
    func.emit(WasmInstr::LocalGet(ptr_local));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::I32Sub);
    func.emit(WasmInstr::LocalSet(ptr_local));

    // len++
    func.emit(WasmInstr::LocalGet(len_local));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::LocalSet(len_local));

    // if num > 0, continue
    func.emit(WasmInstr::LocalGet(num_local));
    func.emit(WasmInstr::I32Const(0));
    func.emit(WasmInstr::I32GtU);
    func.emit(WasmInstr::BrIf(0)); // branch to loop

    func.emit(WasmInstr::End); // end loop
    func.emit(WasmInstr::End); // end block
    func.emit(WasmInstr::End); // end if (not zero)

    // Adjust ptr to point to start of string
    func.emit(WasmInstr::LocalGet(ptr_local));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::LocalSet(ptr_local));

    // If negative, add '-' prefix
    func.emit(WasmInstr::LocalGet(is_neg_local));
    func.emit(WasmInstr::If(None));
    // Decrement ptr and store '-'
    func.emit(WasmInstr::LocalGet(ptr_local));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::I32Sub);
    func.emit(WasmInstr::LocalTee(ptr_local));
    func.emit(WasmInstr::I32Const(45)); // '-'
    func.emit(WasmInstr::I32Store8(0, 0));
    func.emit(WasmInstr::LocalGet(len_local));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::LocalSet(len_local));
    func.emit(WasmInstr::End);

    // Set up iovec at memory offset 16
    // iovec.buf = ptr
    func.emit(WasmInstr::I32Const(16));
    func.emit(WasmInstr::LocalGet(ptr_local));
    func.emit(WasmInstr::I32Store(4, 0));

    // iovec.len = len
    func.emit(WasmInstr::I32Const(20));
    func.emit(WasmInstr::LocalGet(len_local));
    func.emit(WasmInstr::I32Store(4, 0));

    // Call fd_write(stdout, iovec_ptr, 1, nwritten_ptr)
    func.emit(WasmInstr::I32Const(STDOUT_FD)); // fd = stdout
    func.emit(WasmInstr::I32Const(16)); // iovs = 16
    func.emit(WasmInstr::I32Const(1)); // iovs_len = 1
    func.emit(WasmInstr::I32Const(24)); // nwritten = 24
    func.emit(WasmInstr::Call(fd_write_idx));
    func.emit(WasmInstr::Drop); // ignore return value

    // Print newline
    func.emit(WasmInstr::I32Const(0));
    func.emit(WasmInstr::I32Const(10)); // '\n'
    func.emit(WasmInstr::I32Store8(0, 0));
    func.emit(WasmInstr::I32Const(16));
    func.emit(WasmInstr::I32Const(0));
    func.emit(WasmInstr::I32Store(4, 0));
    func.emit(WasmInstr::I32Const(20));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::I32Store(4, 0));
    func.emit(WasmInstr::I32Const(STDOUT_FD));
    func.emit(WasmInstr::I32Const(16));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::I32Const(24));
    func.emit(WasmInstr::Call(fd_write_idx));
    func.emit(WasmInstr::Drop);

    func.emit(WasmInstr::End);

    func
}

/// Generate a print_str function for printing string literals.
///
/// Takes a pointer and length, prints to stdout.
pub fn generate_print_str(fd_write_idx: u32, exn_flag_idx: Option<u32>) -> WasmFunc {
    let mut func = WasmFunc::new(WasmFuncType::new(
        vec![WasmType::I32, WasmType::I32], // ptr, len
        vec![],
    ));
    func.name = Some("print_str".to_string());
    func.exported = true;

    emit_exn_guard(&mut func, exn_flag_idx);

    // Set up iovec at memory offset 16
    // iovec.buf = param 0 (ptr)
    func.emit(WasmInstr::I32Const(16));
    func.emit(WasmInstr::LocalGet(0)); // ptr
    func.emit(WasmInstr::I32Store(4, 0));

    // iovec.len = param 1 (len)
    func.emit(WasmInstr::I32Const(20));
    func.emit(WasmInstr::LocalGet(1)); // len
    func.emit(WasmInstr::I32Store(4, 0));

    // Call fd_write(stdout, iovec_ptr, 1, nwritten_ptr)
    func.emit(WasmInstr::I32Const(STDOUT_FD));
    func.emit(WasmInstr::I32Const(16));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::I32Const(24));
    func.emit(WasmInstr::Call(fd_write_idx));
    func.emit(WasmInstr::Drop);

    func.emit(WasmInstr::End);

    func
}

/// Generate a print_str_ln function that prints a string followed by a newline.
///
/// Takes a pointer and length, prints the string then a `\n` to stdout.
/// The newline byte is stored in a data segment at `newline_offset`.
pub fn generate_print_str_ln(
    fd_write_idx: u32,
    newline_offset: u32,
    exn_flag_idx: Option<u32>,
) -> WasmFunc {
    let mut func = WasmFunc::new(WasmFuncType::new(
        vec![WasmType::I32, WasmType::I32], // ptr, len
        vec![],
    ));
    func.name = Some("print_str_ln".to_string());
    func.exported = true;

    emit_exn_guard(&mut func, exn_flag_idx);

    // --- Print the string ---
    // Set up iovec at memory offset 16: iovec.buf = param 0 (ptr)
    func.emit(WasmInstr::I32Const(16));
    func.emit(WasmInstr::LocalGet(0)); // ptr
    func.emit(WasmInstr::I32Store(4, 0));

    // iovec.len = param 1 (len)
    func.emit(WasmInstr::I32Const(20));
    func.emit(WasmInstr::LocalGet(1)); // len
    func.emit(WasmInstr::I32Store(4, 0));

    // Call fd_write(stdout, iovec_ptr, 1, nwritten_ptr)
    func.emit(WasmInstr::I32Const(STDOUT_FD));
    func.emit(WasmInstr::I32Const(16));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::I32Const(24));
    func.emit(WasmInstr::Call(fd_write_idx));
    func.emit(WasmInstr::Drop);

    // --- Print newline ---
    // Set up iovec: iovec.buf = newline_offset
    func.emit(WasmInstr::I32Const(16));
    func.emit(WasmInstr::I32Const(newline_offset as i32));
    func.emit(WasmInstr::I32Store(4, 0));

    // iovec.len = 1
    func.emit(WasmInstr::I32Const(20));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::I32Store(4, 0));

    // Call fd_write(stdout, iovec_ptr, 1, nwritten_ptr)
    func.emit(WasmInstr::I32Const(STDOUT_FD));
    func.emit(WasmInstr::I32Const(16));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::I32Const(24));
    func.emit(WasmInstr::Call(fd_write_idx));
    func.emit(WasmInstr::Drop);

    func.emit(WasmInstr::End);

    func
}

/// Generate a `print_double` function that renders an `f64` to stdout.
///
/// Render an `f64` as a length-prefixed string `[len | bytes...]` in freshly
/// allocated memory, returning the pointer. This is the string-producing
/// counterpart used by `show`/`print` for doubles.
///
/// The value is rounded to 6 fractional digits, then trailing zeros are
/// stripped (keeping at least one), giving GHC-style output for terminating
/// decimals (e.g. `5.5`, `6.0`, `0.25`).
///
/// Scratch memory: the decimal string is built backward in `[0, 32)`, then
/// copied into the allocated block.
pub fn generate_double_to_str(alloc_idx: u32) -> WasmFunc {
    let mut func = WasmFunc::new(WasmFuncType::new(vec![WasmType::F64], vec![WasmType::I32]));
    func.name = Some("double_to_str".to_string());
    func.exported = true;

    let neg = func.add_local(WasmType::I32);
    let scaled = func.add_local(WasmType::I64);
    let ip = func.add_local(WasmType::I64);
    let frac = func.add_local(WasmType::I32);
    let ndigits = func.add_local(WasmType::I32);
    let ptr = func.add_local(WasmType::I32);
    let len = func.add_local(WasmType::I32);
    let result = func.add_local(WasmType::I32);
    let i = func.add_local(WasmType::I32);

    // neg = v < 0
    func.emit(WasmInstr::LocalGet(0));
    func.emit(WasmInstr::F64Const(0.0));
    func.emit(WasmInstr::F64Lt);
    func.emit(WasmInstr::LocalSet(neg));

    // scaled = round(|v| * 1_000_000) as i64
    func.emit(WasmInstr::LocalGet(0));
    func.emit(WasmInstr::F64Abs);
    func.emit(WasmInstr::F64Const(1_000_000.0));
    func.emit(WasmInstr::F64Mul);
    func.emit(WasmInstr::F64Nearest);
    func.emit(WasmInstr::I64TruncF64S);
    func.emit(WasmInstr::LocalSet(scaled));

    // ip = scaled / 1_000_000
    func.emit(WasmInstr::LocalGet(scaled));
    func.emit(WasmInstr::I64Const(1_000_000));
    func.emit(WasmInstr::I64DivU);
    func.emit(WasmInstr::LocalSet(ip));

    // frac = (scaled % 1_000_000) as i32
    func.emit(WasmInstr::LocalGet(scaled));
    func.emit(WasmInstr::I64Const(1_000_000));
    func.emit(WasmInstr::I64RemU);
    func.emit(WasmInstr::I32WrapI64);
    func.emit(WasmInstr::LocalSet(frac));

    // ndigits = 6
    func.emit(WasmInstr::I32Const(6));
    func.emit(WasmInstr::LocalSet(ndigits));

    // Strip trailing zeros: while ndigits > 1 && frac % 10 == 0 { frac /= 10; ndigits -= 1 }
    func.emit(WasmInstr::Block(None));
    func.emit(WasmInstr::Loop(None));
    func.emit(WasmInstr::LocalGet(ndigits));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::I32GtS);
    func.emit(WasmInstr::LocalGet(frac));
    func.emit(WasmInstr::I32Const(10));
    func.emit(WasmInstr::I32RemU);
    func.emit(WasmInstr::I32Eqz);
    func.emit(WasmInstr::I32And);
    func.emit(WasmInstr::I32Eqz);
    func.emit(WasmInstr::BrIf(1)); // break when condition false
    func.emit(WasmInstr::LocalGet(frac));
    func.emit(WasmInstr::I32Const(10));
    func.emit(WasmInstr::I32DivU);
    func.emit(WasmInstr::LocalSet(frac));
    func.emit(WasmInstr::LocalGet(ndigits));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::I32Sub);
    func.emit(WasmInstr::LocalSet(ndigits));
    func.emit(WasmInstr::Br(0));
    func.emit(WasmInstr::End);
    func.emit(WasmInstr::End);

    // ptr = 31 (build backward), len = 0
    func.emit(WasmInstr::I32Const(31));
    func.emit(WasmInstr::LocalSet(ptr));
    func.emit(WasmInstr::I32Const(0));
    func.emit(WasmInstr::LocalSet(len));

    // Emit `ndigits` fractional digits (least significant first, going backward).
    func.emit(WasmInstr::Block(None));
    func.emit(WasmInstr::Loop(None));
    func.emit(WasmInstr::LocalGet(ndigits));
    func.emit(WasmInstr::I32Eqz);
    func.emit(WasmInstr::BrIf(1));
    func.emit(WasmInstr::LocalGet(ptr));
    func.emit(WasmInstr::LocalGet(frac));
    func.emit(WasmInstr::I32Const(10));
    func.emit(WasmInstr::I32RemU);
    func.emit(WasmInstr::I32Const(48));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::I32Store8(0, 0));
    func.emit(WasmInstr::LocalGet(frac));
    func.emit(WasmInstr::I32Const(10));
    func.emit(WasmInstr::I32DivU);
    func.emit(WasmInstr::LocalSet(frac));
    func.emit(WasmInstr::LocalGet(ptr));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::I32Sub);
    func.emit(WasmInstr::LocalSet(ptr));
    func.emit(WasmInstr::LocalGet(len));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::LocalSet(len));
    func.emit(WasmInstr::LocalGet(ndigits));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::I32Sub);
    func.emit(WasmInstr::LocalSet(ndigits));
    func.emit(WasmInstr::Br(0));
    func.emit(WasmInstr::End);
    func.emit(WasmInstr::End);

    // Emit '.'
    func.emit(WasmInstr::LocalGet(ptr));
    func.emit(WasmInstr::I32Const(46)); // '.'
    func.emit(WasmInstr::I32Store8(0, 0));
    func.emit(WasmInstr::LocalGet(ptr));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::I32Sub);
    func.emit(WasmInstr::LocalSet(ptr));
    func.emit(WasmInstr::LocalGet(len));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::LocalSet(len));

    // Emit the integer part (at least one digit).
    func.emit(WasmInstr::LocalGet(ip));
    func.emit(WasmInstr::I64Eqz);
    func.emit(WasmInstr::If(None));
    // ip == 0 -> single '0'
    func.emit(WasmInstr::LocalGet(ptr));
    func.emit(WasmInstr::I32Const(48));
    func.emit(WasmInstr::I32Store8(0, 0));
    func.emit(WasmInstr::LocalGet(ptr));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::I32Sub);
    func.emit(WasmInstr::LocalSet(ptr));
    func.emit(WasmInstr::LocalGet(len));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::LocalSet(len));
    func.emit(WasmInstr::Else);
    func.emit(WasmInstr::Block(None));
    func.emit(WasmInstr::Loop(None));
    func.emit(WasmInstr::LocalGet(ip));
    func.emit(WasmInstr::I64Eqz);
    func.emit(WasmInstr::BrIf(1));
    func.emit(WasmInstr::LocalGet(ptr));
    func.emit(WasmInstr::LocalGet(ip));
    func.emit(WasmInstr::I64Const(10));
    func.emit(WasmInstr::I64RemU);
    func.emit(WasmInstr::I32WrapI64);
    func.emit(WasmInstr::I32Const(48));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::I32Store8(0, 0));
    func.emit(WasmInstr::LocalGet(ip));
    func.emit(WasmInstr::I64Const(10));
    func.emit(WasmInstr::I64DivU);
    func.emit(WasmInstr::LocalSet(ip));
    func.emit(WasmInstr::LocalGet(ptr));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::I32Sub);
    func.emit(WasmInstr::LocalSet(ptr));
    func.emit(WasmInstr::LocalGet(len));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::LocalSet(len));
    func.emit(WasmInstr::Br(0));
    func.emit(WasmInstr::End);
    func.emit(WasmInstr::End);
    func.emit(WasmInstr::End); // end if

    // Emit '-' if negative.
    func.emit(WasmInstr::LocalGet(neg));
    func.emit(WasmInstr::If(None));
    func.emit(WasmInstr::LocalGet(ptr));
    func.emit(WasmInstr::I32Const(45)); // '-'
    func.emit(WasmInstr::I32Store8(0, 0));
    func.emit(WasmInstr::LocalGet(ptr));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::I32Sub);
    func.emit(WasmInstr::LocalSet(ptr));
    func.emit(WasmInstr::LocalGet(len));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::LocalSet(len));
    func.emit(WasmInstr::End);

    // String starts at ptr + 1.
    func.emit(WasmInstr::LocalGet(ptr));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::LocalSet(ptr));

    // result = alloc(4 + len); [result] = len
    func.emit(WasmInstr::I32Const(4));
    func.emit(WasmInstr::LocalGet(len));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::Call(alloc_idx));
    func.emit(WasmInstr::LocalSet(result));
    func.emit(WasmInstr::LocalGet(result));
    func.emit(WasmInstr::LocalGet(len));
    func.emit(WasmInstr::I32Const(PSTR_MARKER));
    func.emit(WasmInstr::I32Or);
    func.emit(WasmInstr::I32Store(2, 0));

    // copy len bytes: result[4+i] = scratch[ptr+i]
    func.emit(WasmInstr::I32Const(0));
    func.emit(WasmInstr::LocalSet(i));
    func.emit(WasmInstr::Block(None));
    func.emit(WasmInstr::Loop(None));
    func.emit(WasmInstr::LocalGet(i));
    func.emit(WasmInstr::LocalGet(len));
    func.emit(WasmInstr::I32GeU);
    func.emit(WasmInstr::BrIf(1));
    func.emit(WasmInstr::LocalGet(result));
    func.emit(WasmInstr::I32Const(4));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::LocalGet(i));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::LocalGet(ptr));
    func.emit(WasmInstr::LocalGet(i));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::I32Load8U(0, 0));
    func.emit(WasmInstr::I32Store8(0, 0));
    func.emit(WasmInstr::LocalGet(i));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::LocalSet(i));
    func.emit(WasmInstr::Br(0));
    func.emit(WasmInstr::End);
    func.emit(WasmInstr::End);

    func.emit(WasmInstr::LocalGet(result));
    func.emit(WasmInstr::End);
    func
}

/// Generate an `int_to_str` function: render an i32 as a length-prefixed
/// string `[len | bytes...]` in freshly allocated memory, returning the pointer.
///
/// Digits are built backward into scratch `[0, 32)`, then copied into the
/// allocated block. This is the string-producing counterpart of `print_i32`,
/// used by `show`.
pub fn generate_int_to_str(alloc_idx: u32) -> WasmFunc {
    let mut func = WasmFunc::new(WasmFuncType::new(vec![WasmType::I32], vec![WasmType::I32]));
    func.name = Some("int_to_str".to_string());
    func.exported = true;

    let num = func.add_local(WasmType::I32);
    let ptr = func.add_local(WasmType::I32); // scratch cursor
    let len = func.add_local(WasmType::I32);
    let is_neg = func.add_local(WasmType::I32);
    let result = func.add_local(WasmType::I32);
    let i = func.add_local(WasmType::I32);

    func.emit(WasmInstr::LocalGet(0));
    func.emit(WasmInstr::LocalSet(num));
    func.emit(WasmInstr::I32Const(31));
    func.emit(WasmInstr::LocalSet(ptr));
    func.emit(WasmInstr::I32Const(0));
    func.emit(WasmInstr::LocalSet(len));

    // is_neg = num < 0; if so negate
    func.emit(WasmInstr::LocalGet(num));
    func.emit(WasmInstr::I32Const(0));
    func.emit(WasmInstr::I32LtS);
    func.emit(WasmInstr::LocalSet(is_neg));
    func.emit(WasmInstr::LocalGet(is_neg));
    func.emit(WasmInstr::If(None));
    func.emit(WasmInstr::I32Const(0));
    func.emit(WasmInstr::LocalGet(num));
    func.emit(WasmInstr::I32Sub);
    func.emit(WasmInstr::LocalSet(num));
    func.emit(WasmInstr::End);

    // Digit loop (at least one digit): do { d = num%10; store; num/=10 } while num>0
    func.emit(WasmInstr::Block(None));
    func.emit(WasmInstr::Loop(None));
    func.emit(WasmInstr::LocalGet(ptr));
    func.emit(WasmInstr::LocalGet(num));
    func.emit(WasmInstr::I32Const(10));
    func.emit(WasmInstr::I32RemU);
    func.emit(WasmInstr::I32Const(48));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::I32Store8(0, 0));
    func.emit(WasmInstr::LocalGet(num));
    func.emit(WasmInstr::I32Const(10));
    func.emit(WasmInstr::I32DivU);
    func.emit(WasmInstr::LocalSet(num));
    func.emit(WasmInstr::LocalGet(ptr));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::I32Sub);
    func.emit(WasmInstr::LocalSet(ptr));
    func.emit(WasmInstr::LocalGet(len));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::LocalSet(len));
    func.emit(WasmInstr::LocalGet(num));
    func.emit(WasmInstr::I32Const(0));
    func.emit(WasmInstr::I32GtU);
    func.emit(WasmInstr::BrIf(0));
    func.emit(WasmInstr::End);
    func.emit(WasmInstr::End);

    // '-' prefix if negative
    func.emit(WasmInstr::LocalGet(is_neg));
    func.emit(WasmInstr::If(None));
    func.emit(WasmInstr::LocalGet(ptr));
    func.emit(WasmInstr::I32Const(45));
    func.emit(WasmInstr::I32Store8(0, 0));
    func.emit(WasmInstr::LocalGet(ptr));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::I32Sub);
    func.emit(WasmInstr::LocalSet(ptr));
    func.emit(WasmInstr::LocalGet(len));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::LocalSet(len));
    func.emit(WasmInstr::End);

    // start of string is ptr + 1
    func.emit(WasmInstr::LocalGet(ptr));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::LocalSet(ptr));

    // result = alloc(4 + len); [result] = len
    func.emit(WasmInstr::I32Const(4));
    func.emit(WasmInstr::LocalGet(len));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::Call(alloc_idx));
    func.emit(WasmInstr::LocalSet(result));
    func.emit(WasmInstr::LocalGet(result));
    func.emit(WasmInstr::LocalGet(len));
    func.emit(WasmInstr::I32Const(PSTR_MARKER));
    func.emit(WasmInstr::I32Or);
    func.emit(WasmInstr::I32Store(2, 0));

    // copy len bytes: result[4+i] = scratch[ptr+i]
    func.emit(WasmInstr::I32Const(0));
    func.emit(WasmInstr::LocalSet(i));
    func.emit(WasmInstr::Block(None));
    func.emit(WasmInstr::Loop(None));
    func.emit(WasmInstr::LocalGet(i));
    func.emit(WasmInstr::LocalGet(len));
    func.emit(WasmInstr::I32GeU);
    func.emit(WasmInstr::BrIf(1));
    func.emit(WasmInstr::LocalGet(result));
    func.emit(WasmInstr::I32Const(4));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::LocalGet(i));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::LocalGet(ptr));
    func.emit(WasmInstr::LocalGet(i));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::I32Load8U(0, 0));
    func.emit(WasmInstr::I32Store8(0, 0));
    func.emit(WasmInstr::LocalGet(i));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::LocalSet(i));
    func.emit(WasmInstr::Br(0));
    func.emit(WasmInstr::End);
    func.emit(WasmInstr::End);

    func.emit(WasmInstr::LocalGet(result));
    func.emit(WasmInstr::End);
    func
}

/// Generate `file_read_host(path) -> content | 0`: open `path` relative to the
/// first `--dir` preopen (fd 3) and read its entire contents into a
/// length-prefixed string `[len | bytes...]`. Returns 0 if the file cannot be
/// opened — no preopen (program run without `--dir`) or the path is absent — so
/// the caller can fall back to the in-memory table or raise. The read loop
/// mirrors `read_all` but over the opened fd; the fd is closed before returning.
pub fn generate_file_read_host(
    path_open_idx: u32,
    fd_read_idx: u32,
    fd_close_idx: u32,
    alloc_idx: u32,
    heap_ptr_global: u32,
) -> WasmFunc {
    let mut func = WasmFunc::new(WasmFuncType::new(vec![WasmType::I32], vec![WasmType::I32]));
    func.name = Some("file_read_host".to_string());
    func.exported = true;

    let fd = func.add_local(WasmType::I32);
    let buf = func.add_local(WasmType::I32);
    let count = func.add_local(WasmType::I32);
    let cap = func.add_local(WasmType::I32);
    let want = func.add_local(WasmType::I32);
    let n = func.add_local(WasmType::I32);

    // path_open(PREOPEN_FD, SYMLINK_FOLLOW, path+4, len, oflags=0 (read existing),
    //           RIGHTS_FD_READ, RIGHTS_FD_READ, fdflags=0, &FILE_FD_OUT)
    func.emit(WasmInstr::I32Const(PREOPEN_FD));
    func.emit(WasmInstr::I32Const(LOOKUP_SYMLINK_FOLLOW));
    func.emit(WasmInstr::LocalGet(0));
    func.emit(WasmInstr::I32Const(4));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::LocalGet(0));
    func.emit(WasmInstr::I32Load(2, 0));
    func.emit(WasmInstr::I32Const(PSTR_LEN_MASK));
    func.emit(WasmInstr::I32And);
    func.emit(WasmInstr::I32Const(0)); // oflags: open existing for read
    func.emit(WasmInstr::I64Const(RIGHTS_FD_READ));
    func.emit(WasmInstr::I64Const(RIGHTS_FD_READ));
    func.emit(WasmInstr::I32Const(0)); // fdflags
    func.emit(WasmInstr::I32Const(FILE_FD_OUT));
    func.emit(WasmInstr::Call(path_open_idx));
    // errno != 0 -> return 0 (open failed)
    func.emit(WasmInstr::If(None));
    func.emit(WasmInstr::I32Const(0));
    func.emit(WasmInstr::Return);
    func.emit(WasmInstr::End);
    // fd = [FILE_FD_OUT]
    func.emit(WasmInstr::I32Const(FILE_FD_OUT));
    func.emit(WasmInstr::I32Load(2, 0));
    func.emit(WasmInstr::LocalSet(fd));

    // buf = alloc(READ_CHUNK); cap = READ_CHUNK - 4; count = 0
    func.emit(WasmInstr::I32Const(READ_CHUNK));
    func.emit(WasmInstr::Call(alloc_idx));
    func.emit(WasmInstr::LocalSet(buf));
    func.emit(WasmInstr::I32Const(READ_CHUNK - 4));
    func.emit(WasmInstr::LocalSet(cap));
    func.emit(WasmInstr::I32Const(0));
    func.emit(WasmInstr::LocalSet(count));

    func.emit(WasmInstr::Block(None));
    func.emit(WasmInstr::Loop(None));
    // Grow the reservation when full (contiguous chunk; only the bump matters).
    func.emit(WasmInstr::LocalGet(count));
    func.emit(WasmInstr::LocalGet(cap));
    func.emit(WasmInstr::I32GeU);
    func.emit(WasmInstr::If(None));
    func.emit(WasmInstr::I32Const(READ_CHUNK));
    func.emit(WasmInstr::Call(alloc_idx));
    func.emit(WasmInstr::Drop);
    func.emit(WasmInstr::LocalGet(cap));
    func.emit(WasmInstr::I32Const(READ_CHUNK));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::LocalSet(cap));
    func.emit(WasmInstr::End);
    // want = cap - count
    func.emit(WasmInstr::LocalGet(cap));
    func.emit(WasmInstr::LocalGet(count));
    func.emit(WasmInstr::I32Sub);
    func.emit(WasmInstr::LocalSet(want));
    // iovec.ptr = buf + 4 + count
    func.emit(WasmInstr::I32Const(READ_IOVEC_PTR));
    func.emit(WasmInstr::LocalGet(buf));
    func.emit(WasmInstr::I32Const(4));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::LocalGet(count));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::I32Store(2, 0));
    // iovec.len = want
    func.emit(WasmInstr::I32Const(READ_IOVEC_LEN));
    func.emit(WasmInstr::LocalGet(want));
    func.emit(WasmInstr::I32Store(2, 0));
    // fd_read(fd, iovec, 1, &nread); break on error
    func.emit(WasmInstr::LocalGet(fd));
    func.emit(WasmInstr::I32Const(READ_IOVEC_PTR));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::I32Const(READ_NREAD));
    func.emit(WasmInstr::Call(fd_read_idx));
    func.emit(WasmInstr::BrIf(1));
    // n = nread; if n == 0 (EOF) break
    func.emit(WasmInstr::I32Const(READ_NREAD));
    func.emit(WasmInstr::I32Load(2, 0));
    func.emit(WasmInstr::LocalSet(n));
    func.emit(WasmInstr::LocalGet(n));
    func.emit(WasmInstr::I32Eqz);
    func.emit(WasmInstr::BrIf(1));
    // count += n
    func.emit(WasmInstr::LocalGet(count));
    func.emit(WasmInstr::LocalGet(n));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::LocalSet(count));
    func.emit(WasmInstr::Br(0));
    func.emit(WasmInstr::End); // loop
    func.emit(WasmInstr::End); // block

    // Close the fd (ignore errno).
    func.emit(WasmInstr::LocalGet(fd));
    func.emit(WasmInstr::Call(fd_close_idx));
    func.emit(WasmInstr::Drop);

    // [buf] = count | marker
    func.emit(WasmInstr::LocalGet(buf));
    func.emit(WasmInstr::LocalGet(count));
    func.emit(WasmInstr::I32Const(PSTR_MARKER));
    func.emit(WasmInstr::I32Or);
    func.emit(WasmInstr::I32Store(2, 0));
    // Reclaim the unused tail: heap_ptr = align8(buf + 4 + count).
    func.emit(WasmInstr::LocalGet(buf));
    func.emit(WasmInstr::I32Const(4));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::LocalGet(count));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::I32Const(7));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::I32Const(-8));
    func.emit(WasmInstr::I32And);
    func.emit(WasmInstr::GlobalSet(heap_ptr_global));

    func.emit(WasmInstr::LocalGet(buf));
    func.emit(WasmInstr::End);
    func
}

/// Generate `file_write_host(path, content)`: create/truncate `path` relative to
/// the first `--dir` preopen (fd 3) and write `content`'s bytes. Best-effort: if
/// `path_open` fails (no preopen), it returns without error so the caller's
/// in-memory table still holds the write. Requires `--dir` at runtime to persist.
pub fn generate_file_write_host(
    path_open_idx: u32,
    fd_write_idx: u32,
    fd_close_idx: u32,
) -> WasmFunc {
    file_host_writer(
        "file_write_host",
        OFLAGS_CREAT | OFLAGS_TRUNC,
        0,
        path_open_idx,
        fd_write_idx,
        fd_close_idx,
    )
}

/// Generate `file_append_host(path, content)`: like
/// [`generate_file_write_host`], but the file is opened without truncation
/// and in append mode, so `appendFile` extends what is on disk (#40).
pub fn generate_file_append_host(
    path_open_idx: u32,
    fd_write_idx: u32,
    fd_close_idx: u32,
) -> WasmFunc {
    file_host_writer(
        "file_append_host",
        OFLAGS_CREAT,
        FDFLAGS_APPEND,
        path_open_idx,
        fd_write_idx,
        fd_close_idx,
    )
}

/// WASI `fdflags` bit for append mode.
const FDFLAGS_APPEND: i32 = 1;

/// A host-file writer: `path_open` with `oflags`/`fdflags`, write the whole
/// `pstr` content, close. Best-effort: without a `--dir` preopen it returns.
fn file_host_writer(
    name: &str,
    oflags: i32,
    fdflags: i32,
    path_open_idx: u32,
    fd_write_idx: u32,
    fd_close_idx: u32,
) -> WasmFunc {
    let mut func = WasmFunc::new(WasmFuncType::new(
        vec![WasmType::I32, WasmType::I32], // path, content
        vec![],
    ));
    func.name = Some(name.to_string());
    func.exported = true;
    let fd = func.add_local(WasmType::I32);

    // path_open(PREOPEN_FD, SYMLINK_FOLLOW, path+4, len, CREAT|TRUNC,
    //           RIGHTS_FD_WRITE, RIGHTS_FD_WRITE, fdflags=0, &FILE_FD_OUT)
    func.emit(WasmInstr::I32Const(PREOPEN_FD));
    func.emit(WasmInstr::I32Const(LOOKUP_SYMLINK_FOLLOW));
    func.emit(WasmInstr::LocalGet(0));
    func.emit(WasmInstr::I32Const(4));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::LocalGet(0));
    func.emit(WasmInstr::I32Load(2, 0));
    func.emit(WasmInstr::I32Const(PSTR_LEN_MASK));
    func.emit(WasmInstr::I32And);
    func.emit(WasmInstr::I32Const(oflags));
    func.emit(WasmInstr::I64Const(RIGHTS_FD_WRITE));
    func.emit(WasmInstr::I64Const(RIGHTS_FD_WRITE));
    func.emit(WasmInstr::I32Const(fdflags));
    func.emit(WasmInstr::I32Const(FILE_FD_OUT));
    func.emit(WasmInstr::Call(path_open_idx));
    // errno != 0 -> give up (no host FS); in-memory table still has the write
    func.emit(WasmInstr::If(None));
    func.emit(WasmInstr::Return);
    func.emit(WasmInstr::End);
    // fd = [FILE_FD_OUT]
    func.emit(WasmInstr::I32Const(FILE_FD_OUT));
    func.emit(WasmInstr::I32Load(2, 0));
    func.emit(WasmInstr::LocalSet(fd));
    // iovec.ptr = content + 4
    func.emit(WasmInstr::I32Const(READ_IOVEC_PTR));
    func.emit(WasmInstr::LocalGet(1));
    func.emit(WasmInstr::I32Const(4));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::I32Store(2, 0));
    // iovec.len = [content] & MASK
    func.emit(WasmInstr::I32Const(READ_IOVEC_LEN));
    func.emit(WasmInstr::LocalGet(1));
    func.emit(WasmInstr::I32Load(2, 0));
    func.emit(WasmInstr::I32Const(PSTR_LEN_MASK));
    func.emit(WasmInstr::I32And);
    func.emit(WasmInstr::I32Store(2, 0));
    // fd_write(fd, iovec, 1, &nwritten)
    func.emit(WasmInstr::LocalGet(fd));
    func.emit(WasmInstr::I32Const(READ_IOVEC_PTR));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::I32Const(READ_NREAD));
    func.emit(WasmInstr::Call(fd_write_idx));
    func.emit(WasmInstr::Drop);
    // fd_close(fd)
    func.emit(WasmInstr::LocalGet(fd));
    func.emit(WasmInstr::Call(fd_close_idx));
    func.emit(WasmInstr::Drop);
    func.emit(WasmInstr::End);
    func
}

/// Generate `file_write(path, content)`: persist `content` to the host
/// filesystem (best-effort, via `file_write_host`) AND store it in the in-memory
/// file table, replacing any existing entry. Paths are compared by pointer
/// (interned string literals share a pointer). Each node is
/// `[path | content | next]` (12 bytes). The in-memory table guarantees
/// `writeFile`→`readFile` round-trips even without a `--dir` preopen.
pub fn generate_file_write(
    alloc_idx: u32,
    file_table_idx: u32,
    file_write_host_idx: u32,
) -> WasmFunc {
    let mut func = WasmFunc::new(WasmFuncType::new(
        vec![WasmType::I32, WasmType::I32], // path, content
        vec![],
    ));
    func.name = Some("file_write".to_string());
    func.exported = true;
    let cur = func.add_local(WasmType::I32);
    let node = func.add_local(WasmType::I32);

    // Persist to the host filesystem first (no-op without a --dir preopen).
    func.emit(WasmInstr::LocalGet(0));
    func.emit(WasmInstr::LocalGet(1));
    func.emit(WasmInstr::Call(file_write_host_idx));

    func.emit(WasmInstr::GlobalGet(file_table_idx));
    func.emit(WasmInstr::LocalSet(cur));
    func.emit(WasmInstr::Block(None)); // depth 1: break => not found => prepend
    func.emit(WasmInstr::Loop(None)); // depth 0
    func.emit(WasmInstr::LocalGet(cur));
    func.emit(WasmInstr::I32Eqz);
    func.emit(WasmInstr::BrIf(1)); // cur == 0 -> exit to prepend
    func.emit(WasmInstr::LocalGet(cur));
    func.emit(WasmInstr::I32Load(2, 0)); // node.path
    func.emit(WasmInstr::LocalGet(0)); // path
    func.emit(WasmInstr::I32Eq);
    func.emit(WasmInstr::If(None));
    func.emit(WasmInstr::LocalGet(cur));
    func.emit(WasmInstr::LocalGet(1)); // content
    func.emit(WasmInstr::I32Store(2, 4)); // node.content = content
    func.emit(WasmInstr::Return);
    func.emit(WasmInstr::End);
    func.emit(WasmInstr::LocalGet(cur));
    func.emit(WasmInstr::I32Load(2, 8)); // node.next
    func.emit(WasmInstr::LocalSet(cur));
    func.emit(WasmInstr::Br(0));
    func.emit(WasmInstr::End); // loop
    func.emit(WasmInstr::End); // block
                               // Prepend a new node {path, content, old head}.
    func.emit(WasmInstr::I32Const(12));
    func.emit(WasmInstr::Call(alloc_idx));
    func.emit(WasmInstr::LocalSet(node));
    func.emit(WasmInstr::LocalGet(node));
    func.emit(WasmInstr::LocalGet(0));
    func.emit(WasmInstr::I32Store(2, 0));
    func.emit(WasmInstr::LocalGet(node));
    func.emit(WasmInstr::LocalGet(1));
    func.emit(WasmInstr::I32Store(2, 4));
    func.emit(WasmInstr::LocalGet(node));
    func.emit(WasmInstr::GlobalGet(file_table_idx));
    func.emit(WasmInstr::I32Store(2, 8));
    func.emit(WasmInstr::LocalGet(node));
    func.emit(WasmInstr::GlobalSet(file_table_idx));
    func.emit(WasmInstr::End);
    func
}

/// Generate `file_read(path) -> content`: look up the in-memory file table by
/// pointer. A missing path raises (sets `exn_flag`) and returns a dummy 0 —
/// modelling "file not found".
pub fn generate_file_read(
    file_table_idx: u32,
    exn_flag_idx: u32,
    file_read_host_idx: u32,
) -> WasmFunc {
    let mut func = WasmFunc::new(WasmFuncType::new(
        vec![WasmType::I32], // path
        vec![WasmType::I32], // content
    ));
    func.name = Some("file_read".to_string());
    func.exported = true;
    let cur = func.add_local(WasmType::I32);
    let hostres = func.add_local(WasmType::I32);

    func.emit(WasmInstr::GlobalGet(file_table_idx));
    func.emit(WasmInstr::LocalSet(cur));
    func.emit(WasmInstr::Block(None)); // depth 1: break => not found
    func.emit(WasmInstr::Loop(None)); // depth 0
    func.emit(WasmInstr::LocalGet(cur));
    func.emit(WasmInstr::I32Eqz);
    func.emit(WasmInstr::BrIf(1)); // cur == 0 -> not found
    func.emit(WasmInstr::LocalGet(cur));
    func.emit(WasmInstr::I32Load(2, 0)); // node.path
    func.emit(WasmInstr::LocalGet(0)); // path
    func.emit(WasmInstr::I32Eq);
    func.emit(WasmInstr::If(None));
    func.emit(WasmInstr::LocalGet(cur));
    func.emit(WasmInstr::I32Load(2, 4)); // node.content
    func.emit(WasmInstr::Return);
    func.emit(WasmInstr::End);
    func.emit(WasmInstr::LocalGet(cur));
    func.emit(WasmInstr::I32Load(2, 8)); // node.next
    func.emit(WasmInstr::LocalSet(cur));
    func.emit(WasmInstr::Br(0));
    func.emit(WasmInstr::End); // loop
    func.emit(WasmInstr::End); // block
                               // Not in the in-memory table: try the host filesystem.
    func.emit(WasmInstr::LocalGet(0)); // path
    func.emit(WasmInstr::Call(file_read_host_idx));
    func.emit(WasmInstr::LocalTee(hostres));
    func.emit(WasmInstr::If(None)); // host read succeeded (nonzero) -> return it
    func.emit(WasmInstr::LocalGet(hostres));
    func.emit(WasmInstr::Return);
    func.emit(WasmInstr::End);
    // Host miss too: raise and return a dummy value.
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::GlobalSet(exn_flag_idx));
    func.emit(WasmInstr::I32Const(0));
    func.emit(WasmInstr::End);
    func
}

/// Emit: copy the NUL-terminated C string at local `src` into a freshly
/// allocated `pstr`, leaving its pointer in local `out`. `len` and `k` are
/// scratch locals.
fn emit_cstr_to_pstr(func: &mut WasmFunc, alloc_idx: u32, src: u32, len: u32, k: u32, out: u32) {
    // len = strlen(src)
    func.emit(WasmInstr::I32Const(0));
    func.emit(WasmInstr::LocalSet(len));
    func.emit(WasmInstr::Block(None));
    func.emit(WasmInstr::Loop(None));
    func.emit(WasmInstr::LocalGet(src));
    func.emit(WasmInstr::LocalGet(len));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::I32Load8U(0, 0));
    func.emit(WasmInstr::I32Eqz);
    func.emit(WasmInstr::BrIf(1));
    func.emit(WasmInstr::LocalGet(len));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::LocalSet(len));
    func.emit(WasmInstr::Br(0));
    func.emit(WasmInstr::End);
    func.emit(WasmInstr::End);
    // out = alloc(4 + len); [out] = len | PSTR_MARKER
    func.emit(WasmInstr::LocalGet(len));
    func.emit(WasmInstr::I32Const(4));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::Call(alloc_idx));
    func.emit(WasmInstr::LocalSet(out));
    func.emit(WasmInstr::LocalGet(out));
    func.emit(WasmInstr::LocalGet(len));
    func.emit(WasmInstr::I32Const(PSTR_MARKER));
    func.emit(WasmInstr::I32Or);
    func.emit(WasmInstr::I32Store(2, 0));
    // copy the bytes
    func.emit(WasmInstr::I32Const(0));
    func.emit(WasmInstr::LocalSet(k));
    func.emit(WasmInstr::Block(None));
    func.emit(WasmInstr::Loop(None));
    func.emit(WasmInstr::LocalGet(k));
    func.emit(WasmInstr::LocalGet(len));
    func.emit(WasmInstr::I32GeS);
    func.emit(WasmInstr::BrIf(1));
    func.emit(WasmInstr::LocalGet(out));
    func.emit(WasmInstr::LocalGet(k));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::LocalGet(src));
    func.emit(WasmInstr::LocalGet(k));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::I32Load8U(0, 0));
    func.emit(WasmInstr::I32Store8(0, 4));
    func.emit(WasmInstr::LocalGet(k));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::LocalSet(k));
    func.emit(WasmInstr::Br(0));
    func.emit(WasmInstr::End);
    func.emit(WasmInstr::End);
}

/// Emit: fetch the program arguments into heap buffers, leaving `argc` and
/// the `argv` pointer array in locals.
fn emit_fetch_args(func: &mut WasmFunc, alloc_idx: u32, argc: u32, argv: u32, scratch: u32) {
    // scratch = alloc(8); args_sizes_get(scratch, scratch + 4)
    func.emit(WasmInstr::I32Const(8));
    func.emit(WasmInstr::Call(alloc_idx));
    func.emit(WasmInstr::LocalSet(scratch));
    func.emit(WasmInstr::LocalGet(scratch));
    func.emit(WasmInstr::LocalGet(scratch));
    func.emit(WasmInstr::I32Const(4));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::Call(ARGS_SIZES_GET_IDX));
    func.emit(WasmInstr::Drop);
    func.emit(WasmInstr::LocalGet(scratch));
    func.emit(WasmInstr::I32Load(2, 0));
    func.emit(WasmInstr::LocalSet(argc));
    // argv = alloc(argc * 4 + 4); buf = alloc(bufsize + 1)
    func.emit(WasmInstr::LocalGet(argc));
    func.emit(WasmInstr::I32Const(4));
    func.emit(WasmInstr::I32Mul);
    func.emit(WasmInstr::I32Const(4));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::Call(alloc_idx));
    func.emit(WasmInstr::LocalSet(argv));
    func.emit(WasmInstr::LocalGet(argv));
    func.emit(WasmInstr::LocalGet(scratch));
    func.emit(WasmInstr::I32Load(2, 4));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::Call(alloc_idx));
    func.emit(WasmInstr::Call(ARGS_GET_IDX));
    func.emit(WasmInstr::Drop);
}

/// Generate `get_args() -> [String]`: the program arguments after the program
/// name, as a cons list of `pstr`s (`getArgs`, #41).
pub fn generate_get_args(alloc_idx: u32) -> WasmFunc {
    let mut func = WasmFunc::new(WasmFuncType::new(vec![], vec![WasmType::I32]));
    func.name = Some("get_args".to_string());
    func.exported = true;
    let argc = func.add_local(WasmType::I32);
    let argv = func.add_local(WasmType::I32);
    let scratch = func.add_local(WasmType::I32);
    let i = func.add_local(WasmType::I32);
    let src = func.add_local(WasmType::I32);
    let len = func.add_local(WasmType::I32);
    let k = func.add_local(WasmType::I32);
    let s = func.add_local(WasmType::I32);
    let list = func.add_local(WasmType::I32);
    let cell = func.add_local(WasmType::I32);

    emit_fetch_args(&mut func, alloc_idx, argc, argv, scratch);
    // Build the list back to front: i = argc - 1 down to 1.
    func.emit(WasmInstr::I32Const(0));
    func.emit(WasmInstr::LocalSet(list));
    func.emit(WasmInstr::LocalGet(argc));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::I32Sub);
    func.emit(WasmInstr::LocalSet(i));
    func.emit(WasmInstr::Block(None));
    func.emit(WasmInstr::Loop(None));
    func.emit(WasmInstr::LocalGet(i));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::I32LtS);
    func.emit(WasmInstr::BrIf(1));
    // src = argv[i]
    func.emit(WasmInstr::LocalGet(argv));
    func.emit(WasmInstr::LocalGet(i));
    func.emit(WasmInstr::I32Const(4));
    func.emit(WasmInstr::I32Mul);
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::I32Load(2, 0));
    func.emit(WasmInstr::LocalSet(src));
    emit_cstr_to_pstr(&mut func, alloc_idx, src, len, k, s);
    // cell = [1 | s | list]; list = cell
    func.emit(WasmInstr::I32Const(12));
    func.emit(WasmInstr::Call(alloc_idx));
    func.emit(WasmInstr::LocalSet(cell));
    func.emit(WasmInstr::LocalGet(cell));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::I32Store(2, 0));
    func.emit(WasmInstr::LocalGet(cell));
    func.emit(WasmInstr::LocalGet(s));
    func.emit(WasmInstr::I32Store(2, 4));
    func.emit(WasmInstr::LocalGet(cell));
    func.emit(WasmInstr::LocalGet(list));
    func.emit(WasmInstr::I32Store(2, 8));
    func.emit(WasmInstr::LocalGet(cell));
    func.emit(WasmInstr::LocalSet(list));
    func.emit(WasmInstr::LocalGet(i));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::I32Sub);
    func.emit(WasmInstr::LocalSet(i));
    func.emit(WasmInstr::Br(0));
    func.emit(WasmInstr::End);
    func.emit(WasmInstr::End);
    func.emit(WasmInstr::LocalGet(list));
    func.emit(WasmInstr::End);
    func
}

/// Generate `get_prog_name() -> String`: `argv[0]` after its last `/`, as
/// GHC's `getProgName` (#41). Empty when there is no `argv[0]`.
pub fn generate_get_prog_name(alloc_idx: u32) -> WasmFunc {
    let mut func = WasmFunc::new(WasmFuncType::new(vec![], vec![WasmType::I32]));
    func.name = Some("get_prog_name".to_string());
    func.exported = true;
    let argc = func.add_local(WasmType::I32);
    let argv = func.add_local(WasmType::I32);
    let scratch = func.add_local(WasmType::I32);
    let src = func.add_local(WasmType::I32);
    let len = func.add_local(WasmType::I32);
    let k = func.add_local(WasmType::I32);
    let out = func.add_local(WasmType::I32);
    let c = func.add_local(WasmType::I32);

    emit_fetch_args(&mut func, alloc_idx, argc, argv, scratch);
    // No argv[0]: the empty string (an empty C string in the scratch block).
    func.emit(WasmInstr::LocalGet(argc));
    func.emit(WasmInstr::I32Eqz);
    func.emit(WasmInstr::If(None));
    func.emit(WasmInstr::LocalGet(scratch));
    func.emit(WasmInstr::I32Const(0));
    func.emit(WasmInstr::I32Store8(0, 0));
    func.emit(WasmInstr::LocalGet(scratch));
    func.emit(WasmInstr::LocalSet(src));
    func.emit(WasmInstr::Else);
    func.emit(WasmInstr::LocalGet(argv));
    func.emit(WasmInstr::I32Load(2, 0));
    func.emit(WasmInstr::LocalSet(src));
    func.emit(WasmInstr::End);
    // Skip past every '/': walk the string, moving the start after each.
    func.emit(WasmInstr::LocalGet(src));
    func.emit(WasmInstr::LocalSet(k));
    func.emit(WasmInstr::Block(None));
    func.emit(WasmInstr::Loop(None));
    func.emit(WasmInstr::LocalGet(k));
    func.emit(WasmInstr::I32Load8U(0, 0));
    func.emit(WasmInstr::LocalTee(c));
    func.emit(WasmInstr::I32Eqz);
    func.emit(WasmInstr::BrIf(1));
    func.emit(WasmInstr::LocalGet(c));
    func.emit(WasmInstr::I32Const(b'/' as i32));
    func.emit(WasmInstr::I32Eq);
    func.emit(WasmInstr::If(None));
    func.emit(WasmInstr::LocalGet(k));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::LocalSet(src));
    func.emit(WasmInstr::End);
    func.emit(WasmInstr::LocalGet(k));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::LocalSet(k));
    func.emit(WasmInstr::Br(0));
    func.emit(WasmInstr::End);
    func.emit(WasmInstr::End);
    emit_cstr_to_pstr(&mut func, alloc_idx, src, len, k, out);
    func.emit(WasmInstr::LocalGet(out));
    func.emit(WasmInstr::End);
    func
}

/// Generate `file_append(path, content)`: append `content` to the host file
/// (best-effort, via `file_append_host`) AND to the in-memory file table entry
/// (via `concat_str`), creating either if it is absent.
pub fn generate_file_append(
    alloc_idx: u32,
    concat_str_idx: u32,
    file_table_idx: u32,
    file_append_host_idx: u32,
) -> WasmFunc {
    let mut func = WasmFunc::new(WasmFuncType::new(
        vec![WasmType::I32, WasmType::I32], // path, content
        vec![],
    ));
    func.name = Some("file_append".to_string());
    func.exported = true;
    let cur = func.add_local(WasmType::I32);
    let node = func.add_local(WasmType::I32);

    // Persist to the host filesystem first (no-op without a --dir preopen);
    // it used to update only the table, so the file on disk never grew (#40).
    func.emit(WasmInstr::LocalGet(0));
    func.emit(WasmInstr::LocalGet(1));
    func.emit(WasmInstr::Call(file_append_host_idx));

    func.emit(WasmInstr::GlobalGet(file_table_idx));
    func.emit(WasmInstr::LocalSet(cur));
    func.emit(WasmInstr::Block(None));
    func.emit(WasmInstr::Loop(None));
    func.emit(WasmInstr::LocalGet(cur));
    func.emit(WasmInstr::I32Eqz);
    func.emit(WasmInstr::BrIf(1));
    func.emit(WasmInstr::LocalGet(cur));
    func.emit(WasmInstr::I32Load(2, 0));
    func.emit(WasmInstr::LocalGet(0));
    func.emit(WasmInstr::I32Eq);
    func.emit(WasmInstr::If(None));
    // node.content = concat_str(node.content, content)
    func.emit(WasmInstr::LocalGet(cur)); // store address
    func.emit(WasmInstr::LocalGet(cur));
    func.emit(WasmInstr::I32Load(2, 4)); // old content
    func.emit(WasmInstr::LocalGet(1)); // new content
    func.emit(WasmInstr::Call(concat_str_idx));
    func.emit(WasmInstr::I32Store(2, 4));
    func.emit(WasmInstr::Return);
    func.emit(WasmInstr::End);
    func.emit(WasmInstr::LocalGet(cur));
    func.emit(WasmInstr::I32Load(2, 8));
    func.emit(WasmInstr::LocalSet(cur));
    func.emit(WasmInstr::Br(0));
    func.emit(WasmInstr::End); // loop
    func.emit(WasmInstr::End); // block
                               // Absent: prepend a new node {path, content, old head}.
    func.emit(WasmInstr::I32Const(12));
    func.emit(WasmInstr::Call(alloc_idx));
    func.emit(WasmInstr::LocalSet(node));
    func.emit(WasmInstr::LocalGet(node));
    func.emit(WasmInstr::LocalGet(0));
    func.emit(WasmInstr::I32Store(2, 0));
    func.emit(WasmInstr::LocalGet(node));
    func.emit(WasmInstr::LocalGet(1));
    func.emit(WasmInstr::I32Store(2, 4));
    func.emit(WasmInstr::LocalGet(node));
    func.emit(WasmInstr::GlobalGet(file_table_idx));
    func.emit(WasmInstr::I32Store(2, 8));
    func.emit(WasmInstr::LocalGet(node));
    func.emit(WasmInstr::GlobalSet(file_table_idx));
    func.emit(WasmInstr::End);
    func
}

/// Generate a `print_pstr` function that prints a length-prefixed string.
///
/// The parameter points to a `[len: i32 | bytes...]` block (the runtime
/// representation of a `String` value); the bytes start at `ptr + 4`. No
/// newline is appended.
pub fn generate_print_pstr(fd_write_idx: u32, exn_flag_idx: Option<u32>) -> WasmFunc {
    let mut func = WasmFunc::new(WasmFuncType::new(vec![WasmType::I32], vec![]));
    func.name = Some("print_pstr".to_string());
    func.exported = true;

    emit_exn_guard(&mut func, exn_flag_idx);

    // iovec.buf = ptr + 4
    func.emit(WasmInstr::I32Const(16));
    func.emit(WasmInstr::LocalGet(0));
    func.emit(WasmInstr::I32Const(4));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::I32Store(4, 0));

    // iovec.len = load len at ptr (masking off the pstr marker bit)
    func.emit(WasmInstr::I32Const(20));
    func.emit(WasmInstr::LocalGet(0));
    func.emit(WasmInstr::I32Load(2, 0));
    func.emit(WasmInstr::I32Const(PSTR_LEN_MASK));
    func.emit(WasmInstr::I32And);
    func.emit(WasmInstr::I32Store(4, 0));

    // fd_write(stdout, 16, 1, 24)
    func.emit(WasmInstr::I32Const(STDOUT_FD));
    func.emit(WasmInstr::I32Const(16));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::I32Const(24));
    func.emit(WasmInstr::Call(fd_write_idx));
    func.emit(WasmInstr::Drop);

    func.emit(WasmInstr::End);
    func
}

/// Generate a `concat_str` function that concatenates two length-prefixed
/// strings into a freshly allocated one, returning the new pointer.
///
/// Each argument points to `[len: i32 | bytes...]`. The result is
/// `[lenA + lenB | bytesA ++ bytesB]`.
pub fn generate_concat_str(fd_write_idx: u32, alloc_idx: u32) -> WasmFunc {
    let _ = fd_write_idx;
    let mut func = WasmFunc::new(WasmFuncType::new(
        vec![WasmType::I32, WasmType::I32], // a, b
        vec![WasmType::I32],                // result pointer
    ));
    func.name = Some("concat_str".to_string());
    func.exported = true;

    let len_a = func.add_local(WasmType::I32);
    let len_b = func.add_local(WasmType::I32);
    let result = func.add_local(WasmType::I32);
    let i = func.add_local(WasmType::I32);

    // len_a = [a], len_b = [b]  (masking off the pstr marker bit)
    func.emit(WasmInstr::LocalGet(0));
    func.emit(WasmInstr::I32Load(2, 0));
    func.emit(WasmInstr::I32Const(PSTR_LEN_MASK));
    func.emit(WasmInstr::I32And);
    func.emit(WasmInstr::LocalSet(len_a));
    func.emit(WasmInstr::LocalGet(1));
    func.emit(WasmInstr::I32Load(2, 0));
    func.emit(WasmInstr::I32Const(PSTR_LEN_MASK));
    func.emit(WasmInstr::I32And);
    func.emit(WasmInstr::LocalSet(len_b));

    // result = alloc(4 + len_a + len_b)
    func.emit(WasmInstr::I32Const(4));
    func.emit(WasmInstr::LocalGet(len_a));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::LocalGet(len_b));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::Call(alloc_idx));
    func.emit(WasmInstr::LocalSet(result));

    // [result] = (len_a + len_b) | marker
    func.emit(WasmInstr::LocalGet(result));
    func.emit(WasmInstr::LocalGet(len_a));
    func.emit(WasmInstr::LocalGet(len_b));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::I32Const(PSTR_MARKER));
    func.emit(WasmInstr::I32Or);
    func.emit(WasmInstr::I32Store(2, 0));

    // Copy bytes of a: for i in 0..len_a { result[4+i] = a[4+i] }
    func.emit(WasmInstr::I32Const(0));
    func.emit(WasmInstr::LocalSet(i));
    func.emit(WasmInstr::Block(None));
    func.emit(WasmInstr::Loop(None));
    func.emit(WasmInstr::LocalGet(i));
    func.emit(WasmInstr::LocalGet(len_a));
    func.emit(WasmInstr::I32GeU);
    func.emit(WasmInstr::BrIf(1));
    // dst addr = result + 4 + i
    func.emit(WasmInstr::LocalGet(result));
    func.emit(WasmInstr::I32Const(4));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::LocalGet(i));
    func.emit(WasmInstr::I32Add);
    // src byte = a[4 + i]
    func.emit(WasmInstr::LocalGet(0));
    func.emit(WasmInstr::I32Const(4));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::LocalGet(i));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::I32Load8U(0, 0));
    func.emit(WasmInstr::I32Store8(0, 0));
    func.emit(WasmInstr::LocalGet(i));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::LocalSet(i));
    func.emit(WasmInstr::Br(0));
    func.emit(WasmInstr::End);
    func.emit(WasmInstr::End);

    // Copy bytes of b: for i in 0..len_b { result[4 + len_a + i] = b[4 + i] }
    func.emit(WasmInstr::I32Const(0));
    func.emit(WasmInstr::LocalSet(i));
    func.emit(WasmInstr::Block(None));
    func.emit(WasmInstr::Loop(None));
    func.emit(WasmInstr::LocalGet(i));
    func.emit(WasmInstr::LocalGet(len_b));
    func.emit(WasmInstr::I32GeU);
    func.emit(WasmInstr::BrIf(1));
    // dst addr = result + 4 + len_a + i
    func.emit(WasmInstr::LocalGet(result));
    func.emit(WasmInstr::I32Const(4));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::LocalGet(len_a));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::LocalGet(i));
    func.emit(WasmInstr::I32Add);
    // src byte = b[4 + i]
    func.emit(WasmInstr::LocalGet(1));
    func.emit(WasmInstr::I32Const(4));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::LocalGet(i));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::I32Load8U(0, 0));
    func.emit(WasmInstr::I32Store8(0, 0));
    func.emit(WasmInstr::LocalGet(i));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::LocalSet(i));
    func.emit(WasmInstr::Br(0));
    func.emit(WasmInstr::End);
    func.emit(WasmInstr::End);

    // return result
    func.emit(WasmInstr::LocalGet(result));
    func.emit(WasmInstr::End);
    func
}

/// Generate `append_list`: concatenate two cons-lists (list `++`).
///
/// Each list is `nil` (the value 0) or a cons cell `[tag=1 | head | tail]`
/// (12 bytes). Copies the spine of the first list, pointing the last cell's
/// tail at the second list; returns the new list (or `b` if `a` is empty).
pub fn generate_append_list(alloc_idx: u32) -> WasmFunc {
    let mut func = WasmFunc::new(WasmFuncType::new(
        vec![WasmType::I32, WasmType::I32], // a, b
        vec![WasmType::I32],
    ));
    func.name = Some("append_list".to_string());
    func.exported = true;

    let result = func.add_local(WasmType::I32);
    let last = func.add_local(WasmType::I32);
    let cur = func.add_local(WasmType::I32);
    let cell = func.add_local(WasmType::I32);

    func.emit(WasmInstr::I32Const(0));
    func.emit(WasmInstr::LocalSet(result));
    func.emit(WasmInstr::I32Const(0));
    func.emit(WasmInstr::LocalSet(last));
    func.emit(WasmInstr::LocalGet(0));
    func.emit(WasmInstr::LocalSet(cur));

    func.emit(WasmInstr::Block(None));
    func.emit(WasmInstr::Loop(None));
    // nil (cur == 0) -> done
    func.emit(WasmInstr::LocalGet(cur));
    func.emit(WasmInstr::I32Eqz);
    func.emit(WasmInstr::BrIf(1));
    // cell = alloc(12); cell.tag = 1; cell.head = cur.head; cell.tail = 0
    func.emit(WasmInstr::I32Const(12));
    func.emit(WasmInstr::Call(alloc_idx));
    func.emit(WasmInstr::LocalSet(cell));
    func.emit(WasmInstr::LocalGet(cell));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::I32Store(2, 0));
    func.emit(WasmInstr::LocalGet(cell));
    func.emit(WasmInstr::LocalGet(cur));
    func.emit(WasmInstr::I32Load(2, 4));
    func.emit(WasmInstr::I32Store(2, 4));
    func.emit(WasmInstr::LocalGet(cell));
    func.emit(WasmInstr::I32Const(0));
    func.emit(WasmInstr::I32Store(2, 8));
    // link: if last == 0 { result = cell } else { last.tail = cell }
    func.emit(WasmInstr::LocalGet(last));
    func.emit(WasmInstr::I32Eqz);
    func.emit(WasmInstr::If(None));
    func.emit(WasmInstr::LocalGet(cell));
    func.emit(WasmInstr::LocalSet(result));
    func.emit(WasmInstr::Else);
    func.emit(WasmInstr::LocalGet(last));
    func.emit(WasmInstr::LocalGet(cell));
    func.emit(WasmInstr::I32Store(2, 8));
    func.emit(WasmInstr::End);
    func.emit(WasmInstr::LocalGet(cell));
    func.emit(WasmInstr::LocalSet(last));
    // cur = cur.tail
    func.emit(WasmInstr::LocalGet(cur));
    func.emit(WasmInstr::I32Load(2, 8));
    func.emit(WasmInstr::LocalSet(cur));
    func.emit(WasmInstr::Br(0));
    func.emit(WasmInstr::End);
    func.emit(WasmInstr::End);

    // attach b: empty a -> b; else last.tail = b, return result
    func.emit(WasmInstr::LocalGet(last));
    func.emit(WasmInstr::I32Eqz);
    func.emit(WasmInstr::If(Some(WasmType::I32)));
    func.emit(WasmInstr::LocalGet(1));
    func.emit(WasmInstr::Else);
    func.emit(WasmInstr::LocalGet(last));
    func.emit(WasmInstr::LocalGet(1));
    func.emit(WasmInstr::I32Store(2, 8));
    func.emit(WasmInstr::LocalGet(result));
    func.emit(WasmInstr::End);
    func.emit(WasmInstr::End);
    func
}

/// Generate `reverse_list`: reverse a cons-list by prepending each element.
pub fn generate_reverse_list(alloc_idx: u32) -> WasmFunc {
    let mut func = WasmFunc::new(WasmFuncType::new(vec![WasmType::I32], vec![WasmType::I32]));
    func.name = Some("reverse_list".to_string());
    func.exported = true;

    let rev = func.add_local(WasmType::I32);
    let cur = func.add_local(WasmType::I32);
    let cell = func.add_local(WasmType::I32);

    func.emit(WasmInstr::I32Const(0));
    func.emit(WasmInstr::LocalSet(rev));
    func.emit(WasmInstr::LocalGet(0));
    func.emit(WasmInstr::LocalSet(cur));

    func.emit(WasmInstr::Block(None));
    func.emit(WasmInstr::Loop(None));
    func.emit(WasmInstr::LocalGet(cur));
    func.emit(WasmInstr::I32Eqz);
    func.emit(WasmInstr::BrIf(1));
    // cell = alloc(12); tag=1; head=cur.head; tail=rev
    func.emit(WasmInstr::I32Const(12));
    func.emit(WasmInstr::Call(alloc_idx));
    func.emit(WasmInstr::LocalSet(cell));
    func.emit(WasmInstr::LocalGet(cell));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::I32Store(2, 0));
    func.emit(WasmInstr::LocalGet(cell));
    func.emit(WasmInstr::LocalGet(cur));
    func.emit(WasmInstr::I32Load(2, 4));
    func.emit(WasmInstr::I32Store(2, 4));
    func.emit(WasmInstr::LocalGet(cell));
    func.emit(WasmInstr::LocalGet(rev));
    func.emit(WasmInstr::I32Store(2, 8));
    func.emit(WasmInstr::LocalGet(cell));
    func.emit(WasmInstr::LocalSet(rev));
    // cur = cur.tail
    func.emit(WasmInstr::LocalGet(cur));
    func.emit(WasmInstr::I32Load(2, 8));
    func.emit(WasmInstr::LocalSet(cur));
    func.emit(WasmInstr::Br(0));
    func.emit(WasmInstr::End);
    func.emit(WasmInstr::End);

    func.emit(WasmInstr::LocalGet(rev));
    func.emit(WasmInstr::End);
    func
}

/// Offset where the newline byte is stored in the data segment.
pub const NEWLINE_DATA_OFFSET: u32 = 1020;

/// Fixed scratch for `fd_read`: an 8-byte iovec followed by a 4-byte `nread`
/// slot. Placed in the WASI scratch area (after the newline byte at 1020 and
/// before user string data at 2048), clear of the `fd_write` iovec at 16-24.
const READ_IOVEC_PTR: i32 = 1024;
const READ_IOVEC_LEN: i32 = 1028;
const READ_NREAD: i32 = 1032;

/// Maximum bytes read by a single `read_line` call. Longer lines are truncated.
const MAX_LINE: i32 = 8192;

/// Stdin file descriptor.
const STDIN_FD: i32 = 0;

/// Generate a `read_line` function: read one line from stdin, returning a
/// length-prefixed string `[len: i32 | bytes...]` (the runtime `String`
/// representation) with the trailing newline removed. This backs `getLine`.
///
/// Strategy: reserve a `MAX_LINE` buffer with `alloc`, read one byte at a time
/// via `fd_read` until newline or EOF, then roll the heap pointer back to the
/// exact bytes used (the buffer is the most recent allocation, so the unused
/// tail is reclaimed). Reserving up front guarantees the destination memory is
/// backed (grown) before `fd_read` writes to it. A trailing `\r` is stripped so
/// CRLF input behaves. On immediate EOF an empty string is returned.
pub fn generate_read_line(fd_read_idx: u32, alloc_idx: u32, heap_ptr_global: u32) -> WasmFunc {
    let mut func = WasmFunc::new(WasmFuncType::new(vec![], vec![WasmType::I32]));
    func.name = Some("read_line".to_string());
    func.exported = true;

    let buf = func.add_local(WasmType::I32); // result buffer base ([len|bytes])
    let count = func.add_local(WasmType::I32); // bytes read so far (excl. newline)
    let byte = func.add_local(WasmType::I32); // last byte read

    // buf = alloc(4 + MAX_LINE); count = 0
    func.emit(WasmInstr::I32Const(4 + MAX_LINE));
    func.emit(WasmInstr::Call(alloc_idx));
    func.emit(WasmInstr::LocalSet(buf));
    func.emit(WasmInstr::I32Const(0));
    func.emit(WasmInstr::LocalSet(count));

    // Read loop.
    func.emit(WasmInstr::Block(None));
    func.emit(WasmInstr::Loop(None));

    // if count >= MAX_LINE break
    func.emit(WasmInstr::LocalGet(count));
    func.emit(WasmInstr::I32Const(MAX_LINE));
    func.emit(WasmInstr::I32GeU);
    func.emit(WasmInstr::BrIf(1));

    // iovec.ptr = buf + 4 + count
    func.emit(WasmInstr::I32Const(READ_IOVEC_PTR));
    func.emit(WasmInstr::LocalGet(buf));
    func.emit(WasmInstr::I32Const(4));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::LocalGet(count));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::I32Store(2, 0));
    // iovec.len = 1
    func.emit(WasmInstr::I32Const(READ_IOVEC_LEN));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::I32Store(2, 0));

    // fd_read(stdin, iovec, 1, nread); break on error (nonzero errno)
    func.emit(WasmInstr::I32Const(STDIN_FD));
    func.emit(WasmInstr::I32Const(READ_IOVEC_PTR));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::I32Const(READ_NREAD));
    func.emit(WasmInstr::Call(fd_read_idx));
    func.emit(WasmInstr::BrIf(1));

    // if nread == 0 (EOF) break
    func.emit(WasmInstr::I32Const(READ_NREAD));
    func.emit(WasmInstr::I32Load(2, 0));
    func.emit(WasmInstr::I32Eqz);
    func.emit(WasmInstr::BrIf(1));

    // byte = load8(buf + 4 + count)
    func.emit(WasmInstr::LocalGet(buf));
    func.emit(WasmInstr::I32Const(4));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::LocalGet(count));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::I32Load8U(0, 0));
    func.emit(WasmInstr::LocalSet(byte));
    // if byte == '\n' break (newline excluded)
    func.emit(WasmInstr::LocalGet(byte));
    func.emit(WasmInstr::I32Const(10));
    func.emit(WasmInstr::I32Eq);
    func.emit(WasmInstr::BrIf(1));
    // count++
    func.emit(WasmInstr::LocalGet(count));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::LocalSet(count));
    func.emit(WasmInstr::Br(0));
    func.emit(WasmInstr::End); // loop
    func.emit(WasmInstr::End); // block

    // Strip a trailing '\r' (CRLF input).
    func.emit(WasmInstr::LocalGet(count));
    func.emit(WasmInstr::I32Const(0));
    func.emit(WasmInstr::I32GtU);
    func.emit(WasmInstr::If(None));
    func.emit(WasmInstr::LocalGet(buf));
    func.emit(WasmInstr::I32Const(4));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::LocalGet(count));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::I32Sub);
    func.emit(WasmInstr::I32Load8U(0, 0));
    func.emit(WasmInstr::I32Const(13));
    func.emit(WasmInstr::I32Eq);
    func.emit(WasmInstr::If(None));
    func.emit(WasmInstr::LocalGet(count));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::I32Sub);
    func.emit(WasmInstr::LocalSet(count));
    func.emit(WasmInstr::End);
    func.emit(WasmInstr::End);

    // [buf] = count | marker (the string length)
    func.emit(WasmInstr::LocalGet(buf));
    func.emit(WasmInstr::LocalGet(count));
    func.emit(WasmInstr::I32Const(PSTR_MARKER));
    func.emit(WasmInstr::I32Or);
    func.emit(WasmInstr::I32Store(2, 0));

    // Reclaim the unused tail: heap_ptr = align8(buf + 4 + count).
    func.emit(WasmInstr::LocalGet(buf));
    func.emit(WasmInstr::I32Const(4));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::LocalGet(count));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::I32Const(7));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::I32Const(-8));
    func.emit(WasmInstr::I32And);
    func.emit(WasmInstr::GlobalSet(heap_ptr_global));

    func.emit(WasmInstr::LocalGet(buf));
    func.emit(WasmInstr::End);
    func
}

/// Generate a `parse_int` function: parse a length-prefixed string into an
/// `i32`. Skips leading spaces, accepts an optional leading `-`, then consumes
/// decimal digits until a non-digit. This backs `readLn`/`read` at type `Int`.
pub fn generate_parse_int() -> WasmFunc {
    let mut func = WasmFunc::new(WasmFuncType::new(vec![WasmType::I32], vec![WasmType::I32]));
    func.name = Some("parse_int".to_string());
    func.exported = true;

    // param 0 = pstr
    let len = func.add_local(WasmType::I32);
    let i = func.add_local(WasmType::I32);
    let acc = func.add_local(WasmType::I32);
    let neg = func.add_local(WasmType::I32);
    let byte = func.add_local(WasmType::I32);

    // len = [pstr] (masking off the pstr marker bit); i = acc = neg = 0
    func.emit(WasmInstr::LocalGet(0));
    func.emit(WasmInstr::I32Load(2, 0));
    func.emit(WasmInstr::I32Const(PSTR_LEN_MASK));
    func.emit(WasmInstr::I32And);
    func.emit(WasmInstr::LocalSet(len));
    func.emit(WasmInstr::I32Const(0));
    func.emit(WasmInstr::LocalSet(i));
    func.emit(WasmInstr::I32Const(0));
    func.emit(WasmInstr::LocalSet(acc));
    func.emit(WasmInstr::I32Const(0));
    func.emit(WasmInstr::LocalSet(neg));

    // Skip leading spaces.
    func.emit(WasmInstr::Block(None));
    func.emit(WasmInstr::Loop(None));
    func.emit(WasmInstr::LocalGet(i));
    func.emit(WasmInstr::LocalGet(len));
    func.emit(WasmInstr::I32GeU);
    func.emit(WasmInstr::BrIf(1));
    func.emit(WasmInstr::LocalGet(0));
    func.emit(WasmInstr::I32Const(4));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::LocalGet(i));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::I32Load8U(0, 0));
    func.emit(WasmInstr::LocalSet(byte));
    func.emit(WasmInstr::LocalGet(byte));
    func.emit(WasmInstr::I32Const(32));
    func.emit(WasmInstr::I32Ne);
    func.emit(WasmInstr::BrIf(1));
    func.emit(WasmInstr::LocalGet(i));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::LocalSet(i));
    func.emit(WasmInstr::Br(0));
    func.emit(WasmInstr::End);
    func.emit(WasmInstr::End);

    // Optional leading '-'.
    func.emit(WasmInstr::LocalGet(i));
    func.emit(WasmInstr::LocalGet(len));
    func.emit(WasmInstr::I32LtU);
    func.emit(WasmInstr::If(None));
    func.emit(WasmInstr::LocalGet(0));
    func.emit(WasmInstr::I32Const(4));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::LocalGet(i));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::I32Load8U(0, 0));
    func.emit(WasmInstr::I32Const(45)); // '-'
    func.emit(WasmInstr::I32Eq);
    func.emit(WasmInstr::If(None));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::LocalSet(neg));
    func.emit(WasmInstr::LocalGet(i));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::LocalSet(i));
    func.emit(WasmInstr::End);
    func.emit(WasmInstr::End);

    // Digit loop: acc = acc*10 + (byte - '0').
    func.emit(WasmInstr::Block(None));
    func.emit(WasmInstr::Loop(None));
    func.emit(WasmInstr::LocalGet(i));
    func.emit(WasmInstr::LocalGet(len));
    func.emit(WasmInstr::I32GeU);
    func.emit(WasmInstr::BrIf(1));
    func.emit(WasmInstr::LocalGet(0));
    func.emit(WasmInstr::I32Const(4));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::LocalGet(i));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::I32Load8U(0, 0));
    func.emit(WasmInstr::LocalSet(byte));
    func.emit(WasmInstr::LocalGet(byte));
    func.emit(WasmInstr::I32Const(48));
    func.emit(WasmInstr::I32LtS);
    func.emit(WasmInstr::BrIf(1));
    func.emit(WasmInstr::LocalGet(byte));
    func.emit(WasmInstr::I32Const(57));
    func.emit(WasmInstr::I32GtS);
    func.emit(WasmInstr::BrIf(1));
    func.emit(WasmInstr::LocalGet(acc));
    func.emit(WasmInstr::I32Const(10));
    func.emit(WasmInstr::I32Mul);
    func.emit(WasmInstr::LocalGet(byte));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::I32Const(48));
    func.emit(WasmInstr::I32Sub);
    func.emit(WasmInstr::LocalSet(acc));
    func.emit(WasmInstr::LocalGet(i));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::LocalSet(i));
    func.emit(WasmInstr::Br(0));
    func.emit(WasmInstr::End);
    func.emit(WasmInstr::End);

    // Apply sign.
    func.emit(WasmInstr::LocalGet(neg));
    func.emit(WasmInstr::If(None));
    func.emit(WasmInstr::I32Const(0));
    func.emit(WasmInstr::LocalGet(acc));
    func.emit(WasmInstr::I32Sub);
    func.emit(WasmInstr::LocalSet(acc));
    func.emit(WasmInstr::End);

    func.emit(WasmInstr::LocalGet(acc));
    func.emit(WasmInstr::End);
    func
}

/// Bytes read per `fd_read` reservation in `read_all`. A multiple of 8 so
/// successive bump allocations stay contiguous with no alignment gaps.
const READ_CHUNK: i32 = 4096;

/// Generate a `read_all` function: read all of stdin until EOF into a
/// length-prefixed string `[len: i32 | bytes...]`. This backs `getContents`
/// (and `interact`, which feeds the result through a function then to stdout).
///
/// The buffer grows by whole `READ_CHUNK` reservations. Each reservation is a
/// fresh bump allocation; since nothing else allocates during the read and the
/// chunk size is 8-aligned, the reservations are contiguous, so the string
/// bytes form one block starting at `buf + 4`. `fd_read` fills the remaining
/// capacity each call. At EOF the heap pointer is rolled back to the exact
/// bytes used (the buffer is the most recent allocation).
pub fn generate_read_all(fd_read_idx: u32, alloc_idx: u32, heap_ptr_global: u32) -> WasmFunc {
    let mut func = WasmFunc::new(WasmFuncType::new(vec![], vec![WasmType::I32]));
    func.name = Some("read_all".to_string());
    func.exported = true;

    let buf = func.add_local(WasmType::I32); // result base ([len|bytes])
    let count = func.add_local(WasmType::I32); // bytes read so far
    let cap = func.add_local(WasmType::I32); // data capacity reserved so far
    let want = func.add_local(WasmType::I32); // free capacity for this read
    let n = func.add_local(WasmType::I32); // bytes read this call

    // buf = alloc(READ_CHUNK); cap = READ_CHUNK - 4 (header); count = 0
    func.emit(WasmInstr::I32Const(READ_CHUNK));
    func.emit(WasmInstr::Call(alloc_idx));
    func.emit(WasmInstr::LocalSet(buf));
    func.emit(WasmInstr::I32Const(READ_CHUNK - 4));
    func.emit(WasmInstr::LocalSet(cap));
    func.emit(WasmInstr::I32Const(0));
    func.emit(WasmInstr::LocalSet(count));

    func.emit(WasmInstr::Block(None));
    func.emit(WasmInstr::Loop(None));

    // Grow the reservation when full (contiguous chunk; only the bump matters).
    func.emit(WasmInstr::LocalGet(count));
    func.emit(WasmInstr::LocalGet(cap));
    func.emit(WasmInstr::I32GeU);
    func.emit(WasmInstr::If(None));
    func.emit(WasmInstr::I32Const(READ_CHUNK));
    func.emit(WasmInstr::Call(alloc_idx));
    func.emit(WasmInstr::Drop);
    func.emit(WasmInstr::LocalGet(cap));
    func.emit(WasmInstr::I32Const(READ_CHUNK));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::LocalSet(cap));
    func.emit(WasmInstr::End);

    // want = cap - count
    func.emit(WasmInstr::LocalGet(cap));
    func.emit(WasmInstr::LocalGet(count));
    func.emit(WasmInstr::I32Sub);
    func.emit(WasmInstr::LocalSet(want));
    // iovec.ptr = buf + 4 + count
    func.emit(WasmInstr::I32Const(READ_IOVEC_PTR));
    func.emit(WasmInstr::LocalGet(buf));
    func.emit(WasmInstr::I32Const(4));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::LocalGet(count));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::I32Store(2, 0));
    // iovec.len = want
    func.emit(WasmInstr::I32Const(READ_IOVEC_LEN));
    func.emit(WasmInstr::LocalGet(want));
    func.emit(WasmInstr::I32Store(2, 0));

    // fd_read(stdin, iovec, 1, nread); break on error
    func.emit(WasmInstr::I32Const(STDIN_FD));
    func.emit(WasmInstr::I32Const(READ_IOVEC_PTR));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::I32Const(READ_NREAD));
    func.emit(WasmInstr::Call(fd_read_idx));
    func.emit(WasmInstr::BrIf(1));

    // n = nread; if n == 0 (EOF) break
    func.emit(WasmInstr::I32Const(READ_NREAD));
    func.emit(WasmInstr::I32Load(2, 0));
    func.emit(WasmInstr::LocalSet(n));
    func.emit(WasmInstr::LocalGet(n));
    func.emit(WasmInstr::I32Eqz);
    func.emit(WasmInstr::BrIf(1));
    // count += n
    func.emit(WasmInstr::LocalGet(count));
    func.emit(WasmInstr::LocalGet(n));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::LocalSet(count));
    func.emit(WasmInstr::Br(0));
    func.emit(WasmInstr::End); // loop
    func.emit(WasmInstr::End); // block

    // [buf] = count | marker
    func.emit(WasmInstr::LocalGet(buf));
    func.emit(WasmInstr::LocalGet(count));
    func.emit(WasmInstr::I32Const(PSTR_MARKER));
    func.emit(WasmInstr::I32Or);
    func.emit(WasmInstr::I32Store(2, 0));

    // Reclaim the unused tail: heap_ptr = align8(buf + 4 + count).
    func.emit(WasmInstr::LocalGet(buf));
    func.emit(WasmInstr::I32Const(4));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::LocalGet(count));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::I32Const(7));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::I32Const(-8));
    func.emit(WasmInstr::I32And);
    func.emit(WasmInstr::GlobalSet(heap_ptr_global));

    func.emit(WasmInstr::LocalGet(buf));
    func.emit(WasmInstr::End);
    func
}

/// Generate a `show_char` function: render a `Char` (its code, an i32) the
/// way `show` does, as a length-prefixed string in single quotes with `'`,
/// `\\`, newline, tab and carriage return escaped (`show '\\''` is
/// `"'\\\\''"`; a `"` is not escaped, unlike in `show_string`).
pub fn generate_show_char(alloc_idx: u32) -> WasmFunc {
    let mut func = WasmFunc::new(WasmFuncType::new(vec![WasmType::I32], vec![WasmType::I32]));
    func.name = Some("show_char".to_string());
    func.exported = true;

    // param 0 = the character
    let out = func.add_local(WasmType::I32);
    let pos = func.add_local(WasmType::I32);
    let esc = func.add_local(WasmType::I32);

    // out = alloc(4 header + up to 4 bytes); pos = out + 4
    func.emit(WasmInstr::I32Const(8));
    func.emit(WasmInstr::Call(alloc_idx));
    func.emit(WasmInstr::LocalTee(out));
    func.emit(WasmInstr::I32Const(4));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::LocalSet(pos));
    emit_store_byte_advance(&mut func, pos, 39); // '\''
    func.emit(WasmInstr::I32Const(0));
    func.emit(WasmInstr::LocalSet(esc));
    emit_esc_case(&mut func, 0, esc, 39, 39); // '\'' -> \'
    emit_esc_case(&mut func, 0, esc, 92, 92); // '\\' -> \\
    emit_esc_case(&mut func, 0, esc, 10, 110); // \n
    emit_esc_case(&mut func, 0, esc, 9, 116); // \t
    emit_esc_case(&mut func, 0, esc, 13, 114); // \r
                                               // if esc != 0 { '\\' ; esc } else { c }
    func.emit(WasmInstr::LocalGet(esc));
    func.emit(WasmInstr::If(None));
    emit_store_byte_advance(&mut func, pos, 92);
    func.emit(WasmInstr::LocalGet(pos));
    func.emit(WasmInstr::LocalGet(esc));
    func.emit(WasmInstr::I32Store8(0, 0));
    func.emit(WasmInstr::Else);
    func.emit(WasmInstr::LocalGet(pos));
    func.emit(WasmInstr::LocalGet(0));
    func.emit(WasmInstr::I32Store8(0, 0));
    func.emit(WasmInstr::End);
    func.emit(WasmInstr::LocalGet(pos));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::LocalSet(pos));
    emit_store_byte_advance(&mut func, pos, 39);
    // [out] = (pos - out - 4) | marker
    func.emit(WasmInstr::LocalGet(out));
    func.emit(WasmInstr::LocalGet(pos));
    func.emit(WasmInstr::LocalGet(out));
    func.emit(WasmInstr::I32Sub);
    func.emit(WasmInstr::I32Const(4));
    func.emit(WasmInstr::I32Sub);
    func.emit(WasmInstr::I32Const(PSTR_MARKER));
    func.emit(WasmInstr::I32Or);
    func.emit(WasmInstr::I32Store(2, 0));
    func.emit(WasmInstr::LocalGet(out));
    func.emit(WasmInstr::End);
    func
}

/// Generate a `show_string` function: render a length-prefixed `String` the way
/// `show` does — wrapped in double quotes with `"`, `\`, newline, tab and
/// carriage-return escaped. Backs `print`/`show` of a `String` (which, unlike
/// `putStr`, quotes). Returns a new length-prefixed string.
///
/// Reserves a worst-case buffer (every byte escaped to two), fills it, then
/// rolls the heap pointer back to the exact bytes used.
pub fn generate_show_string(alloc_idx: u32, heap_ptr_global: u32) -> WasmFunc {
    let mut func = WasmFunc::new(WasmFuncType::new(vec![WasmType::I32], vec![WasmType::I32]));
    func.name = Some("show_string".to_string());
    func.exported = true;

    // param 0 = input pstr
    let inlen = func.add_local(WasmType::I32);
    let out = func.add_local(WasmType::I32); // result base
    let i = func.add_local(WasmType::I32); // input index
    let pos = func.add_local(WasmType::I32); // output cursor (absolute address)
    let b = func.add_local(WasmType::I32); // current byte
    let esc = func.add_local(WasmType::I32); // escape's second char, 0 if none

    // inlen = [param0] (masking off the pstr marker bit)
    func.emit(WasmInstr::LocalGet(0));
    func.emit(WasmInstr::I32Load(2, 0));
    func.emit(WasmInstr::I32Const(PSTR_LEN_MASK));
    func.emit(WasmInstr::I32And);
    func.emit(WasmInstr::LocalSet(inlen));
    // out = alloc(6 + 2*inlen)   (4 header + 2 quotes + worst-case escapes)
    func.emit(WasmInstr::I32Const(6));
    func.emit(WasmInstr::LocalGet(inlen));
    func.emit(WasmInstr::I32Const(2));
    func.emit(WasmInstr::I32Mul);
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::Call(alloc_idx));
    func.emit(WasmInstr::LocalSet(out));
    // pos = out + 4; write opening quote
    func.emit(WasmInstr::LocalGet(out));
    func.emit(WasmInstr::I32Const(4));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::LocalSet(pos));
    emit_store_byte_advance(&mut func, pos, 34); // '"'
                                                 // i = 0
    func.emit(WasmInstr::I32Const(0));
    func.emit(WasmInstr::LocalSet(i));

    func.emit(WasmInstr::Block(None));
    func.emit(WasmInstr::Loop(None));
    // if i >= inlen break
    func.emit(WasmInstr::LocalGet(i));
    func.emit(WasmInstr::LocalGet(inlen));
    func.emit(WasmInstr::I32GeU);
    func.emit(WasmInstr::BrIf(1));
    // b = load8(param0 + 4 + i)
    func.emit(WasmInstr::LocalGet(0));
    func.emit(WasmInstr::I32Const(4));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::LocalGet(i));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::I32Load8U(0, 0));
    func.emit(WasmInstr::LocalSet(b));
    // esc = 0, then set per special byte
    func.emit(WasmInstr::I32Const(0));
    func.emit(WasmInstr::LocalSet(esc));
    emit_esc_case(&mut func, b, esc, 34, 34); // '"'  -> \"
    emit_esc_case(&mut func, b, esc, 92, 92); // '\\' -> \\
    emit_esc_case(&mut func, b, esc, 10, 110); // \n  -> \n
    emit_esc_case(&mut func, b, esc, 9, 116); // \t   -> \t
    emit_esc_case(&mut func, b, esc, 13, 114); // \r  -> \r
                                               // if esc != 0 { '\' ; esc } else { b }
    func.emit(WasmInstr::LocalGet(esc));
    func.emit(WasmInstr::If(None));
    emit_store_byte_advance(&mut func, pos, 92); // '\'
    func.emit(WasmInstr::LocalGet(pos));
    func.emit(WasmInstr::LocalGet(esc));
    func.emit(WasmInstr::I32Store8(0, 0));
    func.emit(WasmInstr::LocalGet(pos));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::LocalSet(pos));
    func.emit(WasmInstr::Else);
    func.emit(WasmInstr::LocalGet(pos));
    func.emit(WasmInstr::LocalGet(b));
    func.emit(WasmInstr::I32Store8(0, 0));
    func.emit(WasmInstr::LocalGet(pos));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::LocalSet(pos));
    func.emit(WasmInstr::End);
    // i++
    func.emit(WasmInstr::LocalGet(i));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::LocalSet(i));
    func.emit(WasmInstr::Br(0));
    func.emit(WasmInstr::End); // loop
    func.emit(WasmInstr::End); // block

    // closing quote
    emit_store_byte_advance(&mut func, pos, 34);
    // [out] = (pos - (out + 4)) | marker
    func.emit(WasmInstr::LocalGet(out));
    func.emit(WasmInstr::LocalGet(pos));
    func.emit(WasmInstr::LocalGet(out));
    func.emit(WasmInstr::I32Sub);
    func.emit(WasmInstr::I32Const(4));
    func.emit(WasmInstr::I32Sub);
    func.emit(WasmInstr::I32Const(PSTR_MARKER));
    func.emit(WasmInstr::I32Or);
    func.emit(WasmInstr::I32Store(2, 0));
    // heap_ptr = align8(pos)
    func.emit(WasmInstr::LocalGet(pos));
    func.emit(WasmInstr::I32Const(7));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::I32Const(-8));
    func.emit(WasmInstr::I32And);
    func.emit(WasmInstr::GlobalSet(heap_ptr_global));

    func.emit(WasmInstr::LocalGet(out));
    func.emit(WasmInstr::End);
    func
}

/// Emit `mem[pos] = byte; pos += 1` for the absolute-address cursor `pos`.
fn emit_store_byte_advance(func: &mut WasmFunc, pos: u32, byte: i32) {
    func.emit(WasmInstr::LocalGet(pos));
    func.emit(WasmInstr::I32Const(byte));
    func.emit(WasmInstr::I32Store8(0, 0));
    func.emit(WasmInstr::LocalGet(pos));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::LocalSet(pos));
}

/// Emit `if b == byte { esc = escaped }` (the escape's second character).
fn emit_esc_case(func: &mut WasmFunc, b: u32, esc: u32, byte: i32, escaped: i32) {
    func.emit(WasmInstr::LocalGet(b));
    func.emit(WasmInstr::I32Const(byte));
    func.emit(WasmInstr::I32Eq);
    func.emit(WasmInstr::If(None));
    func.emit(WasmInstr::I32Const(escaped));
    func.emit(WasmInstr::LocalSet(esc));
    func.emit(WasmInstr::End);
}

/// Generate the _start function that calls main.
///
/// This is the WASI entry point. It calls the Haskell main function
/// and then calls proc_exit with 0.
pub fn generate_start_function(main_func_idx: u32, proc_exit_idx: u32) -> WasmFunc {
    let mut func = WasmFunc::new(WasmFuncType::new(vec![], vec![]));
    func.name = Some("_start".to_string());
    func.exported = true;
    func.export_name = Some("_start".to_string());

    // Call main
    func.emit(WasmInstr::Call(main_func_idx));

    // Drop result if main returns something
    func.emit(WasmInstr::Drop);

    // Call proc_exit(0)
    func.emit(WasmInstr::I32Const(0));
    func.emit(WasmInstr::Call(proc_exit_idx));

    func.emit(WasmInstr::End);

    func
}

/// Generate a simple main that just returns 0.
///
/// This is a placeholder main function.
pub fn generate_placeholder_main() -> WasmFunc {
    let mut func = WasmFunc::new(WasmFuncType::new(vec![], vec![WasmType::I32]));
    func.name = Some("main".to_string());

    func.emit(WasmInstr::I32Const(0));
    func.emit(WasmInstr::End);

    func
}

/// Generate a main that prints "Hello, World!".
///
/// This is useful for testing the WASM pipeline.
pub fn generate_hello_main(print_str_idx: u32, string_offset: u32, string_len: u32) -> WasmFunc {
    let mut func = WasmFunc::new(WasmFuncType::new(vec![], vec![WasmType::I32]));
    func.name = Some("main".to_string());

    // Call print_str(string_offset, string_len)
    func.emit(WasmInstr::I32Const(string_offset as i32));
    func.emit(WasmInstr::I32Const(string_len as i32));
    func.emit(WasmInstr::Call(print_str_idx));

    // Return 0
    func.emit(WasmInstr::I32Const(0));
    func.emit(WasmInstr::End);

    func
}

/// The "Hello, World!\n" string bytes.
pub const HELLO_WORLD_STRING: &[u8] = b"Hello, World!\n";

/// Offset where the hello world string is stored in memory.
pub const HELLO_WORLD_OFFSET: u32 = 1024;

/// Memory offset for storing argc (argument count).
pub const ARGC_OFFSET: u32 = 256;
/// Memory offset for storing argv buffer size.
pub const ARGV_BUF_SIZE_OFFSET: u32 = 260;
/// Memory offset for storing argv pointers array.
pub const ARGV_OFFSET: u32 = 512;
/// Memory offset for storing argv string buffer.
pub const ARGV_BUF_OFFSET: u32 = 2048;

/// Memory offset for storing environc (environment variable count).
pub const ENVIRONC_OFFSET: u32 = 264;
/// Memory offset for storing environ buffer size.
pub const ENVIRON_BUF_SIZE_OFFSET: u32 = 268;
/// Memory offset for storing environ pointers array.
pub const ENVIRON_OFFSET: u32 = 768;
/// Memory offset for storing environ string buffer.
pub const ENVIRON_BUF_OFFSET: u32 = 4096;

/// Generate a function to initialize command-line arguments.
///
/// This calls args_sizes_get and args_get to populate memory with argv.
/// After calling, argc is at ARGC_OFFSET and argv pointers start at ARGV_OFFSET.
pub fn generate_init_args(args_sizes_get_idx: u32, args_get_idx: u32) -> WasmFunc {
    let mut func = WasmFunc::new(WasmFuncType::new(vec![], vec![]));
    func.name = Some("__init_args".to_string());

    // Call args_sizes_get(argc_ptr, argv_buf_size_ptr)
    func.emit(WasmInstr::I32Const(ARGC_OFFSET as i32));
    func.emit(WasmInstr::I32Const(ARGV_BUF_SIZE_OFFSET as i32));
    func.emit(WasmInstr::Call(args_sizes_get_idx));
    func.emit(WasmInstr::Drop); // ignore errno

    // Call args_get(argv_ptr, argv_buf_ptr)
    func.emit(WasmInstr::I32Const(ARGV_OFFSET as i32));
    func.emit(WasmInstr::I32Const(ARGV_BUF_OFFSET as i32));
    func.emit(WasmInstr::Call(args_get_idx));
    func.emit(WasmInstr::Drop); // ignore errno

    func.emit(WasmInstr::End);
    func
}

/// Generate a function to get the argument count (argc).
///
/// Returns the number of command-line arguments.
pub fn generate_get_argc() -> WasmFunc {
    let mut func = WasmFunc::new(WasmFuncType::new(vec![], vec![WasmType::I32]));
    func.name = Some("get_argc".to_string());
    func.exported = true;

    // Load argc from memory
    func.emit(WasmInstr::I32Const(ARGC_OFFSET as i32));
    func.emit(WasmInstr::I32Load(4, 0));
    func.emit(WasmInstr::End);

    func
}

/// Generate a function to get an argument by index.
///
/// get_argv(index: i32) -> i32 (pointer to null-terminated string)
pub fn generate_get_argv() -> WasmFunc {
    let mut func = WasmFunc::new(WasmFuncType::new(vec![WasmType::I32], vec![WasmType::I32]));
    func.name = Some("get_argv".to_string());
    func.exported = true;

    // Load argv[index]: argv_base + index * 4
    func.emit(WasmInstr::I32Const(ARGV_OFFSET as i32));
    func.emit(WasmInstr::LocalGet(0)); // index
    func.emit(WasmInstr::I32Const(4));
    func.emit(WasmInstr::I32Mul);
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::I32Load(4, 0)); // load pointer
    func.emit(WasmInstr::End);

    func
}

/// Generate a function to initialize environment variables.
///
/// This calls environ_sizes_get and environ_get to populate memory.
/// After calling, environc is at ENVIRONC_OFFSET and environ pointers start at ENVIRON_OFFSET.
pub fn generate_init_environ(environ_sizes_get_idx: u32, environ_get_idx: u32) -> WasmFunc {
    let mut func = WasmFunc::new(WasmFuncType::new(vec![], vec![]));
    func.name = Some("__init_environ".to_string());

    // Call environ_sizes_get(environc_ptr, environ_buf_size_ptr)
    func.emit(WasmInstr::I32Const(ENVIRONC_OFFSET as i32));
    func.emit(WasmInstr::I32Const(ENVIRON_BUF_SIZE_OFFSET as i32));
    func.emit(WasmInstr::Call(environ_sizes_get_idx));
    func.emit(WasmInstr::Drop); // ignore errno

    // Call environ_get(environ_ptr, environ_buf_ptr)
    func.emit(WasmInstr::I32Const(ENVIRON_OFFSET as i32));
    func.emit(WasmInstr::I32Const(ENVIRON_BUF_OFFSET as i32));
    func.emit(WasmInstr::Call(environ_get_idx));
    func.emit(WasmInstr::Drop); // ignore errno

    func.emit(WasmInstr::End);
    func
}

/// Generate a function to get the environment variable count.
///
/// Returns the number of environment variables.
pub fn generate_get_environc() -> WasmFunc {
    let mut func = WasmFunc::new(WasmFuncType::new(vec![], vec![WasmType::I32]));
    func.name = Some("get_environc".to_string());
    func.exported = true;

    // Load environc from memory
    func.emit(WasmInstr::I32Const(ENVIRONC_OFFSET as i32));
    func.emit(WasmInstr::I32Load(4, 0));
    func.emit(WasmInstr::End);

    func
}

/// Generate a function to get an environment variable by index.
///
/// get_environ(index: i32) -> i32 (pointer to null-terminated "KEY=VALUE" string)
pub fn generate_get_environ() -> WasmFunc {
    let mut func = WasmFunc::new(WasmFuncType::new(vec![WasmType::I32], vec![WasmType::I32]));
    func.name = Some("get_environ".to_string());
    func.exported = true;

    // Load environ[index]: environ_base + index * 4
    func.emit(WasmInstr::I32Const(ENVIRON_OFFSET as i32));
    func.emit(WasmInstr::LocalGet(0)); // index
    func.emit(WasmInstr::I32Const(4));
    func.emit(WasmInstr::I32Mul);
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::I32Load(4, 0)); // load pointer
    func.emit(WasmInstr::End);

    func
}

/// Generate a function to look up an environment variable by name.
///
/// getenv(name_ptr: i32, name_len: i32) -> i32 (pointer to value or 0 if not found)
/// Note: This is a simple linear search. For better performance, use a hash map.
pub fn generate_getenv() -> WasmFunc {
    let mut func = WasmFunc::new(WasmFuncType::new(
        vec![WasmType::I32, WasmType::I32], // name_ptr, name_len
        vec![WasmType::I32],                // value_ptr or 0
    ));
    func.name = Some("getenv".to_string());
    func.exported = true;

    let i_local = func.add_local(WasmType::I32); // loop counter
    let count_local = func.add_local(WasmType::I32); // environc
    let env_ptr_local = func.add_local(WasmType::I32); // current environ string ptr
    let j_local = func.add_local(WasmType::I32); // char comparison index
    let match_local = func.add_local(WasmType::I32); // match flag

    // Load environc
    func.emit(WasmInstr::I32Const(ENVIRONC_OFFSET as i32));
    func.emit(WasmInstr::I32Load(4, 0));
    func.emit(WasmInstr::LocalSet(count_local));

    // i = 0
    func.emit(WasmInstr::I32Const(0));
    func.emit(WasmInstr::LocalSet(i_local));

    // Outer loop: iterate through environ entries
    func.emit(WasmInstr::Block(None)); // break target for outer loop
    func.emit(WasmInstr::Loop(None)); // continue target for outer loop

    // if i >= count, break
    func.emit(WasmInstr::LocalGet(i_local));
    func.emit(WasmInstr::LocalGet(count_local));
    func.emit(WasmInstr::I32GeU);
    func.emit(WasmInstr::BrIf(1)); // break outer block

    // Get environ[i] pointer
    func.emit(WasmInstr::I32Const(ENVIRON_OFFSET as i32));
    func.emit(WasmInstr::LocalGet(i_local));
    func.emit(WasmInstr::I32Const(4));
    func.emit(WasmInstr::I32Mul);
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::I32Load(4, 0));
    func.emit(WasmInstr::LocalSet(env_ptr_local));

    // Compare name with env entry (up to name_len chars, then check for '=')
    // j = 0, match = 1
    func.emit(WasmInstr::I32Const(0));
    func.emit(WasmInstr::LocalSet(j_local));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::LocalSet(match_local));

    // Inner loop: compare characters
    func.emit(WasmInstr::Block(None)); // break for inner loop
    func.emit(WasmInstr::Loop(None));

    // if j >= name_len, break (done comparing)
    func.emit(WasmInstr::LocalGet(j_local));
    func.emit(WasmInstr::LocalGet(1)); // name_len
    func.emit(WasmInstr::I32GeU);
    func.emit(WasmInstr::BrIf(1));

    // if name[j] != env[j], set match = 0 and break
    func.emit(WasmInstr::LocalGet(0)); // name_ptr
    func.emit(WasmInstr::LocalGet(j_local));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::I32Load8U(0, 0)); // name[j]

    func.emit(WasmInstr::LocalGet(env_ptr_local));
    func.emit(WasmInstr::LocalGet(j_local));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::I32Load8U(0, 0)); // env[j]

    func.emit(WasmInstr::I32Ne);
    func.emit(WasmInstr::If(None));
    func.emit(WasmInstr::I32Const(0));
    func.emit(WasmInstr::LocalSet(match_local));
    func.emit(WasmInstr::Br(2)); // break inner block
    func.emit(WasmInstr::End);

    // j++
    func.emit(WasmInstr::LocalGet(j_local));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::LocalSet(j_local));

    func.emit(WasmInstr::Br(0)); // continue inner loop
    func.emit(WasmInstr::End); // end inner loop
    func.emit(WasmInstr::End); // end inner block

    // Check if match and env[name_len] == '='
    func.emit(WasmInstr::LocalGet(match_local));
    func.emit(WasmInstr::If(None));

    func.emit(WasmInstr::LocalGet(env_ptr_local));
    func.emit(WasmInstr::LocalGet(1)); // name_len
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::I32Load8U(0, 0));
    func.emit(WasmInstr::I32Const(61)); // '='
    func.emit(WasmInstr::I32Eq);
    func.emit(WasmInstr::If(None));

    // Found! Return pointer to value (after '=')
    func.emit(WasmInstr::LocalGet(env_ptr_local));
    func.emit(WasmInstr::LocalGet(1)); // name_len
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::I32Const(1)); // skip '='
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::Return);

    func.emit(WasmInstr::End); // end '=' check
    func.emit(WasmInstr::End); // end match check

    // i++
    func.emit(WasmInstr::LocalGet(i_local));
    func.emit(WasmInstr::I32Const(1));
    func.emit(WasmInstr::I32Add);
    func.emit(WasmInstr::LocalSet(i_local));

    func.emit(WasmInstr::Br(0)); // continue outer loop
    func.emit(WasmInstr::End); // end outer loop
    func.emit(WasmInstr::End); // end outer block

    // Not found, return 0
    func.emit(WasmInstr::I32Const(0));
    func.emit(WasmInstr::End);

    func
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_generate_wasi_imports() {
        let imports = generate_wasi_imports();
        assert_eq!(imports.len(), 9);
        assert_eq!(imports[0].name, "fd_write");
        assert_eq!(imports[1].name, "proc_exit");
        assert_eq!(imports[2].name, "fd_read");
        assert_eq!(imports[3].name, "args_sizes_get");
        assert_eq!(imports[4].name, "args_get");
        assert_eq!(imports[5].name, "environ_sizes_get");
        assert_eq!(imports[6].name, "environ_get");
        assert_eq!(imports[7].name, "path_open");
        assert_eq!(imports[8].name, "fd_close");
    }

    #[test]
    fn test_generate_alloc() {
        let func = generate_alloc_function(0);
        assert_eq!(func.name.as_deref(), Some("alloc"));
        assert!(func.exported);
        assert!(!func.body.is_empty());
    }

    #[test]
    fn test_generate_print_i32() {
        let func = generate_print_i32(0, None);
        assert_eq!(func.name.as_deref(), Some("print_i32"));
        assert!(func.exported);
    }

    #[test]
    fn test_generate_start() {
        let func = generate_start_function(5, 1);
        assert_eq!(func.name.as_deref(), Some("_start"));
        assert!(func.exported);
        // Should contain call to main and proc_exit
        let calls: Vec<_> = func
            .body
            .iter()
            .filter(|i| matches!(i, WasmInstr::Call(_)))
            .collect();
        assert_eq!(calls.len(), 2);
    }

    #[test]
    fn test_generate_init_args() {
        let func = generate_init_args(ARGS_SIZES_GET_IDX, ARGS_GET_IDX);
        assert_eq!(func.name.as_deref(), Some("__init_args"));
        // Should contain 2 calls (args_sizes_get, args_get)
        let calls: Vec<_> = func
            .body
            .iter()
            .filter(|i| matches!(i, WasmInstr::Call(_)))
            .collect();
        assert_eq!(calls.len(), 2);
    }

    #[test]
    fn test_generate_get_argc() {
        let func = generate_get_argc();
        assert_eq!(func.name.as_deref(), Some("get_argc"));
        assert!(func.exported);
    }

    #[test]
    fn test_generate_get_argv() {
        let func = generate_get_argv();
        assert_eq!(func.name.as_deref(), Some("get_argv"));
        assert!(func.exported);
    }

    #[test]
    fn test_generate_init_environ() {
        let func = generate_init_environ(ENVIRON_SIZES_GET_IDX, ENVIRON_GET_IDX);
        assert_eq!(func.name.as_deref(), Some("__init_environ"));
        // Should contain 2 calls (environ_sizes_get, environ_get)
        let calls: Vec<_> = func
            .body
            .iter()
            .filter(|i| matches!(i, WasmInstr::Call(_)))
            .collect();
        assert_eq!(calls.len(), 2);
    }

    #[test]
    fn test_generate_get_environc() {
        let func = generate_get_environc();
        assert_eq!(func.name.as_deref(), Some("get_environc"));
        assert!(func.exported);
    }

    #[test]
    fn test_generate_get_environ() {
        let func = generate_get_environ();
        assert_eq!(func.name.as_deref(), Some("get_environ"));
        assert!(func.exported);
    }

    #[test]
    fn test_generate_getenv() {
        let func = generate_getenv();
        assert_eq!(func.name.as_deref(), Some("getenv"));
        assert!(func.exported);
        // Function should have proper signature (2 params, 1 result)
        assert_eq!(func.ty.params.len(), 2);
        assert_eq!(func.ty.results.len(), 1);
    }
}
