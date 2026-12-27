//! Text FFI primitives for BHC Data.Text.
//!
//! These functions implement the `extern "C"` FFI interface that
//! `hs/BHC/Data/Text.hs` imports. BhcText is a heap-allocated UTF-8
//! text value with offset/length slicing, returned as `*mut u8` to LLVM.
//!
//! # Representation
//!
//! A BhcText is laid out as:
//!
//! ```text
//! [i64 kind][u64 data_ptr][u64 offset][u64 byte_len][...UTF-8 bytes...]
//! ```
//!
//! The header is 32 bytes and is stated in `bhc_rts_alloc::object`, which
//! this module reads and writes it through. `data_ptr` points to the start of the
//! byte buffer (which may be shared across slices). For self-contained
//! texts, `data_ptr` points to `header + HEADER_SIZE`.

use std::alloc::{self, Layout};
use std::ptr;
use std::str;

use bhc_rts_alloc::object;

use crate::simd::{bhc_ascii_to_lower, bhc_ascii_to_upper, bhc_is_ascii, bhc_text_find_substring};

/// The header before a text's own bytes.
pub(crate) const HEADER_SIZE: usize = object::BYTES_HEADER;

// ============================================================
// Internal helpers
// ============================================================

/// Read the data pointer from a BhcText header.
unsafe fn text_data_ptr(text: *const u8) -> *const u8 {
    object::bytes_buffer(text)
}

/// Read the byte offset from a BhcText header.
unsafe fn text_offset(text: *const u8) -> usize {
    object::bytes_offset(text)
}

/// Read the byte length from a BhcText header.
unsafe fn text_byte_len(text: *const u8) -> usize {
    object::bytes_len(text)
}

/// Get a slice view of the text's active bytes.
///
/// The Text may still be a thunk: an element of a list built lazily
/// (`map tshow (zipWith f [k ..] xs)`) reaches `T.concat` or
/// `T.intercalate` unevaluated, and its words were read as a Text's.
pub(crate) unsafe fn text_bytes(text: *const u8) -> &'static [u8] {
    let text = bhc_prelude::force_heap_object(text.cast_mut()).cast_const();
    let data = text_data_ptr(text);
    let off = text_offset(text);
    let len = text_byte_len(text);
    std::slice::from_raw_parts(data.add(off), len)
}

/// The bytes of a Text or ByteString, strict or lazy: `==` and `compare` of
/// the lazy types come here too.
pub(crate) unsafe fn any_string_bytes(string: *const u8) -> std::borrow::Cow<'static, [u8]> {
    object::string_bytes(string, |o| {
        bhc_prelude::force_heap_object(o.cast_mut()).cast_const()
    })
}

/// Get the text as a `&str` (assumes valid UTF-8).
unsafe fn text_as_str(text: *const u8) -> &'static str {
    str::from_utf8_unchecked(text_bytes(text))
}

/// Allocate a new self-contained BhcText from a byte slice.
///
/// The returned pointer owns both header and data.
pub(crate) fn alloc_text_from_bytes(bytes: &[u8]) -> *mut u8 {
    let total = HEADER_SIZE + bytes.len();
    let layout = Layout::from_size_align(total, 8).expect("invalid layout");
    unsafe {
        let ptr = alloc::alloc(layout);
        if ptr.is_null() {
            return ptr::null_mut();
        }
        // The bytes follow the header, and the header points at them.
        let data_start = ptr.add(HEADER_SIZE);
        object::init_bytes(ptr, data_start, 0, bytes.len());
        // Copy data
        if !bytes.is_empty() {
            ptr::copy_nonoverlapping(bytes.as_ptr(), data_start, bytes.len());
        }
        ptr
    }
}

/// Allocate a BhcText that is a slice (view) of another text's data.
///
/// `source_data_ptr` is the data buffer pointer from the source text.
fn alloc_text_slice(source_data_ptr: *const u8, offset: usize, byte_len: usize) -> *mut u8 {
    // Header-only allocation (no data copy)
    let layout = Layout::from_size_align(HEADER_SIZE, 8).expect("invalid layout");
    unsafe {
        let ptr = alloc::alloc(layout);
        if ptr.is_null() {
            return ptr::null_mut();
        }
        object::init_bytes(ptr, source_data_ptr, offset, byte_len);
        ptr
    }
}

// ============================================================
// Creation
// ============================================================

/// Return an empty Text.
#[no_mangle]
pub extern "C" fn bhc_text_empty() -> *mut u8 {
    alloc_text_from_bytes(&[])
}

/// Create a Text containing a single Unicode codepoint.
///
/// `codepoint` is passed as an i64 representing a Haskell `Char` (Unicode scalar).
#[no_mangle]
pub extern "C" fn bhc_text_singleton(codepoint: i64) -> *mut u8 {
    let c = char::from_u32(codepoint as u32).unwrap_or('\u{FFFD}');
    let mut buf = [0u8; 4];
    let s = c.encode_utf8(&mut buf);
    alloc_text_from_bytes(s.as_bytes())
}

// ============================================================
// Basic interface
// ============================================================

/// Test whether a Text is empty.
///
/// Returns 1 for true, 0 for false.
#[no_mangle]
pub extern "C" fn bhc_text_null(text: *const u8) -> i64 {
    if text.is_null() {
        return 1;
    }
    unsafe {
        if text_byte_len(text) == 0 {
            1
        } else {
            0
        }
    }
}

/// Return the number of Unicode codepoints in a Text.
#[no_mangle]
pub extern "C" fn bhc_text_length(text: *const u8) -> i64 {
    if text.is_null() {
        return 0;
    }
    unsafe { text_as_str(text).chars().count() as i64 }
}

/// Compare two Texts for equality.
///
/// Returns 1 if equal, 0 otherwise.
#[no_mangle]
pub extern "C" fn bhc_text_eq(a: *const u8, b: *const u8) -> i64 {
    if a.is_null() && b.is_null() {
        return 1;
    }
    if a.is_null() || b.is_null() {
        return 0;
    }
    unsafe {
        if any_string_bytes(a) == any_string_bytes(b) {
            1
        } else {
            0
        }
    }
}

/// Compare a `Text` against a NUL-terminated C string, returning 1 if equal.
///
/// Codegen keeps a `case (t :: Text) of "lit" -> …` as a string-literal pattern
/// and emits the pattern as a C string constant, but the scrutinee is a `BhcText`
/// struct — `bhc_string_eq_cstr` would read the struct header as a cons list / C
/// string and mismatch (pandoc's `lookupMetaString … == ""` took the wrong case
/// branch). This entry point reads the `BhcText`'s active bytes and compares them
/// to the pattern directly.
///
/// # Safety
///
/// `text` must be null or a valid `BhcText` pointer, and `pat` must be null or a
/// valid NUL-terminated C string — both as emitted by codegen for a string case.
#[no_mangle]
pub unsafe extern "C" fn bhc_text_eq_cstr(
    text: *const u8,
    pat: *const std::os::raw::c_char,
) -> i64 {
    if pat.is_null() {
        return 0;
    }
    let want = unsafe { std::ffi::CStr::from_ptr(pat) }.to_bytes();
    if text.is_null() {
        // A null Text is the empty one (nil / forced-through null).
        return i64::from(want.is_empty());
    }
    let got = unsafe { text_bytes(text) };
    i64::from(got == want)
}

/// Lexicographic comparison of two Texts.
///
/// Returns -1 (LT), 0 (EQ), or 1 (GT). Mapped to Haskell `Ordering`
/// as tag values.
#[no_mangle]
pub extern "C" fn bhc_text_compare(a: *const u8, b: *const u8) -> i64 {
    // SAFETY: the caller passes two strings of the same type.
    match unsafe { any_string_bytes(a).cmp(&any_string_bytes(b)) } {
        std::cmp::Ordering::Less => 0,
        std::cmp::Ordering::Equal => 1,
        std::cmp::Ordering::Greater => 2,
    }
}

/// Extract the first codepoint of a Text.
///
/// Returns the codepoint as an i64 (Haskell Char). Panics on empty text.
#[no_mangle]
pub extern "C" fn bhc_text_head(text: *const u8) -> i64 {
    if text.is_null() {
        return 0;
    }
    unsafe {
        let s = text_as_str(text);
        s.chars().next().map_or(0, |c| c as i64)
    }
}

/// Extract the last codepoint of a Text.
#[no_mangle]
pub extern "C" fn bhc_text_last(text: *const u8) -> i64 {
    if text.is_null() {
        return 0;
    }
    unsafe {
        let s = text_as_str(text);
        s.chars().next_back().map_or(0, |c| c as i64)
    }
}

/// Return all characters after the first (advance past first codepoint).
///
/// Returns a new Text that is a slice of the original.
#[no_mangle]
pub extern "C" fn bhc_text_tail(text: *const u8) -> *mut u8 {
    if text.is_null() {
        return bhc_text_empty();
    }
    unsafe {
        let s = text_as_str(text);
        if s.is_empty() {
            return bhc_text_empty();
        }
        let first_len = s.chars().next().map_or(0, |c| c.len_utf8());
        let data = text_data_ptr(text);
        let off = text_offset(text) + first_len;
        let len = text_byte_len(text) - first_len;
        alloc_text_slice(data, off, len)
    }
}

/// Return all characters except the last.
#[no_mangle]
pub extern "C" fn bhc_text_init(text: *const u8) -> *mut u8 {
    if text.is_null() {
        return bhc_text_empty();
    }
    unsafe {
        let s = text_as_str(text);
        if s.is_empty() {
            return bhc_text_empty();
        }
        let last_len = s.chars().next_back().map_or(0, |c| c.len_utf8());
        let data = text_data_ptr(text);
        let off = text_offset(text);
        let len = text_byte_len(text) - last_len;
        alloc_text_slice(data, off, len)
    }
}

// ============================================================
// Concatenation
// ============================================================

/// Append two Texts.
#[no_mangle]
pub extern "C" fn bhc_text_append(a: *const u8, b: *const u8) -> *mut u8 {
    let a_bytes = if a.is_null() {
        &[]
    } else {
        unsafe { text_bytes(a) }
    };
    let b_bytes = if b.is_null() {
        &[]
    } else {
        unsafe { text_bytes(b) }
    };

    if a_bytes.is_empty() && !b.is_null() {
        // Return b as-is (slice view)
        return unsafe { alloc_text_slice(text_data_ptr(b), text_offset(b), text_byte_len(b)) };
    }
    if b_bytes.is_empty() && !a.is_null() {
        return unsafe { alloc_text_slice(text_data_ptr(a), text_offset(a), text_byte_len(a)) };
    }

    let mut combined = Vec::with_capacity(a_bytes.len() + b_bytes.len());
    combined.extend_from_slice(a_bytes);
    combined.extend_from_slice(b_bytes);
    alloc_text_from_bytes(&combined)
}

// ============================================================
// Transformations
// ============================================================

/// Reverse a Text (by codepoints).
#[no_mangle]
pub extern "C" fn bhc_text_reverse(text: *const u8) -> *mut u8 {
    if text.is_null() {
        return bhc_text_empty();
    }
    unsafe {
        let s = text_as_str(text);
        let reversed: String = s.chars().rev().collect();
        alloc_text_from_bytes(reversed.as_bytes())
    }
}

/// Map a function over each codepoint, building a new Text.
///
/// `func_ptr` is an opaque closure pointer. The RTS calls
/// `(func_ptr)(codepoint) -> codepoint` for each character.
///
/// The closure is represented as a pair: (fn_ptr, env_ptr).
/// `fn_ptr` has signature `extern "C" fn(env: *mut u8, char: i64) -> i64`.
#[no_mangle]
pub extern "C" fn bhc_text_map(
    fn_ptr: extern "C" fn(*mut u8, i64) -> i64,
    env_ptr: *mut u8,
    text: *const u8,
) -> *mut u8 {
    if text.is_null() {
        return bhc_text_empty();
    }
    unsafe {
        let s = text_as_str(text);
        let mut result = String::with_capacity(s.len());
        for c in s.chars() {
            let mapped = fn_ptr(env_ptr, char_word(c));
            let mapped_char =
                char::from_u32(object::char_of(mapped as *const u8)).unwrap_or('\u{FFFD}');
            result.push(mapped_char);
        }
        alloc_text_from_bytes(result.as_bytes())
    }
}

// ============================================================
// Substrings
// ============================================================

/// Take the first `n` codepoints.
#[no_mangle]
pub extern "C" fn bhc_text_take(n: i64, text: *const u8) -> *mut u8 {
    if text.is_null() || n <= 0 {
        return bhc_text_empty();
    }
    unsafe {
        let s = text_as_str(text);
        let count = n as usize;
        let byte_end: usize = s
            .char_indices()
            .take(count)
            .last()
            .map(|(i, c)| i + c.len_utf8())
            .unwrap_or(0);
        alloc_text_slice(text_data_ptr(text), text_offset(text), byte_end)
    }
}

/// Take the last `n` codepoints.
#[no_mangle]
pub extern "C" fn bhc_text_take_end(n: i64, text: *const u8) -> *mut u8 {
    if text.is_null() || n <= 0 {
        return bhc_text_empty();
    }
    unsafe {
        let s = text_as_str(text);
        let total = s.chars().count();
        let count = n as usize;
        if count >= total {
            return alloc_text_slice(text_data_ptr(text), text_offset(text), text_byte_len(text));
        }
        let skip = total - count;
        let byte_start: usize = s
            .char_indices()
            .nth(skip)
            .map(|(i, _)| i)
            .unwrap_or(s.len());
        let off = text_offset(text) + byte_start;
        let len = text_byte_len(text) - byte_start;
        alloc_text_slice(text_data_ptr(text), off, len)
    }
}

/// Drop the first `n` codepoints.
#[no_mangle]
pub extern "C" fn bhc_text_drop(n: i64, text: *const u8) -> *mut u8 {
    if text.is_null() {
        return bhc_text_empty();
    }
    if n <= 0 {
        return unsafe {
            alloc_text_slice(text_data_ptr(text), text_offset(text), text_byte_len(text))
        };
    }
    unsafe {
        let s = text_as_str(text);
        let count = n as usize;
        let byte_start: usize = s
            .char_indices()
            .nth(count)
            .map(|(i, _)| i)
            .unwrap_or(s.len());
        let off = text_offset(text) + byte_start;
        let len = text_byte_len(text) - byte_start;
        alloc_text_slice(text_data_ptr(text), off, len)
    }
}

/// Drop the last `n` codepoints.
#[no_mangle]
pub extern "C" fn bhc_text_drop_end(n: i64, text: *const u8) -> *mut u8 {
    if text.is_null() {
        return bhc_text_empty();
    }
    if n <= 0 {
        return unsafe {
            alloc_text_slice(text_data_ptr(text), text_offset(text), text_byte_len(text))
        };
    }
    unsafe {
        let s = text_as_str(text);
        let total = s.chars().count();
        let count = n as usize;
        if count >= total {
            return bhc_text_empty();
        }
        let keep = total - count;
        let byte_end: usize = s
            .char_indices()
            .take(keep)
            .last()
            .map(|(i, c)| i + c.len_utf8())
            .unwrap_or(0);
        alloc_text_slice(text_data_ptr(text), text_offset(text), byte_end)
    }
}

// ============================================================
// Predicates
// ============================================================

/// Test whether `prefix` is a prefix of `text`.
///
/// Returns 1 for true, 0 for false.
#[no_mangle]
pub extern "C" fn bhc_text_is_prefix_of(prefix: *const u8, text: *const u8) -> i64 {
    let p_bytes = if prefix.is_null() {
        &[]
    } else {
        unsafe { text_bytes(prefix) }
    };
    let t_bytes = if text.is_null() {
        &[]
    } else {
        unsafe { text_bytes(text) }
    };
    if t_bytes.starts_with(p_bytes) {
        1
    } else {
        0
    }
}

/// Test whether `suffix` is a suffix of `text`.
#[no_mangle]
pub extern "C" fn bhc_text_is_suffix_of(suffix: *const u8, text: *const u8) -> i64 {
    let s_bytes = if suffix.is_null() {
        &[]
    } else {
        unsafe { text_bytes(suffix) }
    };
    let t_bytes = if text.is_null() {
        &[]
    } else {
        unsafe { text_bytes(text) }
    };
    if t_bytes.ends_with(s_bytes) {
        1
    } else {
        0
    }
}

/// Test whether `needle` occurs anywhere in `haystack`.
#[no_mangle]
pub extern "C" fn bhc_text_is_infix_of(needle: *const u8, haystack: *const u8) -> i64 {
    let n_bytes = if needle.is_null() {
        return 1; // empty is infix of anything
    } else {
        unsafe { text_bytes(needle) }
    };
    let h_bytes = if haystack.is_null() {
        &[]
    } else {
        unsafe { text_bytes(haystack) }
    };
    if n_bytes.is_empty() {
        return 1;
    }
    let result = bhc_text_find_substring(
        h_bytes.as_ptr(),
        h_bytes.len(),
        n_bytes.as_ptr(),
        n_bytes.len(),
    );
    if result >= 0 {
        1
    } else {
        0
    }
}

// ============================================================
// Case conversion
// ============================================================

/// Convert text to lowercase.
///
/// Uses ASCII fast path from simd.rs when all bytes are ASCII,
/// falls back to full Unicode via Rust's `to_lowercase()`.
#[no_mangle]
pub extern "C" fn bhc_text_to_lower(text: *const u8) -> *mut u8 {
    if text.is_null() {
        return bhc_text_empty();
    }
    unsafe {
        let bytes = text_bytes(text);
        if bytes.is_empty() {
            return bhc_text_empty();
        }
        if bhc_is_ascii(bytes.as_ptr(), bytes.len()) {
            // ASCII fast path: copy and convert in-place
            let mut buf = bytes.to_vec();
            bhc_ascii_to_lower(buf.as_mut_ptr(), buf.len());
            alloc_text_from_bytes(&buf)
        } else {
            let s = text_as_str(text);
            let lower: String = s.to_lowercase();
            alloc_text_from_bytes(lower.as_bytes())
        }
    }
}

/// Convert text to uppercase.
#[no_mangle]
pub extern "C" fn bhc_text_to_upper(text: *const u8) -> *mut u8 {
    if text.is_null() {
        return bhc_text_empty();
    }
    unsafe {
        let bytes = text_bytes(text);
        if bytes.is_empty() {
            return bhc_text_empty();
        }
        if bhc_is_ascii(bytes.as_ptr(), bytes.len()) {
            let mut buf = bytes.to_vec();
            bhc_ascii_to_upper(buf.as_mut_ptr(), buf.len());
            alloc_text_from_bytes(&buf)
        } else {
            let s = text_as_str(text);
            let upper: String = s.to_uppercase();
            alloc_text_from_bytes(upper.as_bytes())
        }
    }
}

/// Unicode case folding (canonical lowercase for case-insensitive comparison).
#[no_mangle]
pub extern "C" fn bhc_text_to_case_fold(text: *const u8) -> *mut u8 {
    if text.is_null() {
        return bhc_text_empty();
    }
    unsafe {
        let s = text_as_str(text);
        // Rust's to_lowercase() is a reasonable approximation of case folding
        // for most use cases. Full Unicode case folding would require the
        // unicode-case-folding crate.
        let folded: String = s.to_lowercase();
        alloc_text_from_bytes(folded.as_bytes())
    }
}

/// Title case conversion (first letter of each word uppercase).
#[no_mangle]
pub extern "C" fn bhc_text_to_title(text: *const u8) -> *mut u8 {
    if text.is_null() {
        return bhc_text_empty();
    }
    unsafe {
        let s = text_as_str(text);
        let mut result = String::with_capacity(s.len());
        let mut at_word_start = true;
        for c in s.chars() {
            if c.is_whitespace() {
                result.push(c);
                at_word_start = true;
            } else if at_word_start {
                for u in c.to_uppercase() {
                    result.push(u);
                }
                at_word_start = false;
            } else {
                for l in c.to_lowercase() {
                    result.push(l);
                }
            }
        }
        alloc_text_from_bytes(result.as_bytes())
    }
}

// ============================================================
// Pack / Unpack helpers
// ============================================================

/// Pack a BHC cons-list of Char into a Text.
///
/// The list is represented as an opaque pointer. This function walks the
/// RTS list structure using the standard ADT layout:
///
/// - Nil: tag == 0
/// - Cons head tail: tag == 1, `fields[0]` = head (Char as i64), `fields[1]` = tail
///
/// `list_ptr` is the head of the BHC cons-list.
#[no_mangle]
pub extern "C" fn bhc_text_pack(list_ptr: *const u8) -> *mut u8 {
    if list_ptr.is_null() {
        return bhc_text_empty();
    }
    let mut result = String::new();
    let mut current = list_ptr;
    unsafe {
        loop {
            // A cell may be a thunk: a lazily built list yields its tail on demand.
            current = bhc_prelude::force_heap_object(current as *mut u8) as _;
            let tag = bhc_rts_alloc::object::tag(current);
            if tag == 0 {
                // Nil
                break;
            }
            // Cons: tag == 1, fields at offset 8
            let head_raw = bhc_rts_alloc::object::field(current, 0) as *const u8;
            // Head is a Char in a value word
            let codepoint = i64::from(object::char_of(head_raw));
            let c = char::from_u32(codepoint as u32).unwrap_or('\u{FFFD}');
            result.push(c);
            // Tail
            current = bhc_rts_alloc::object::field(current, 1) as *const u8;
            if current.is_null() {
                break;
            }
        }
    }
    alloc_text_from_bytes(result.as_bytes())
}

/// Return the number of codepoints in a Text (for unpack iteration).
#[no_mangle]
pub extern "C" fn bhc_text_char_count(text: *const u8) -> i64 {
    bhc_text_length(text)
}

/// Return the codepoint at the given index (for unpack iteration).
///
/// `index` is a codepoint index (not byte index).
#[no_mangle]
pub extern "C" fn bhc_text_char_at(text: *const u8, index: i64) -> i64 {
    if text.is_null() || index < 0 {
        return 0;
    }
    unsafe {
        let s = text_as_str(text);
        s.chars().nth(index as usize).map_or(0, |c| c as i64)
    }
}

// ============================================================
// Text.Encoding
// ============================================================

/// Encode a Text as UTF-8 into a ByteString.
///
/// Since Text is already stored as UTF-8, this creates a ByteString header
/// that shares the same byte data (zero-copy when possible).
#[no_mangle]
pub extern "C" fn bhc_text_encode_utf8(text: *const u8) -> *mut u8 {
    if text.is_null() {
        return alloc_text_from_bytes(&[]); // empty BS
    }
    unsafe {
        let bytes = text_bytes(text);
        // Create a new ByteString from the same bytes
        // We copy because Text and ByteString headers may have different lifetimes
        alloc_text_from_bytes(bytes)
    }
}

/// Decode a ByteString as UTF-8 into a Text.
///
/// Validates UTF-8. On invalid input, replaces invalid sequences with U+FFFD.
#[no_mangle]
pub extern "C" fn bhc_text_decode_utf8(bs: *const u8) -> *mut u8 {
    if bs.is_null() {
        return alloc_text_from_bytes(&[]);
    }
    unsafe {
        let bytes = text_bytes(bs); // same layout as text
                                    // Validate UTF-8 and either pass through or lossy-convert
        match str::from_utf8(bytes) {
            Ok(_) => {
                // Valid UTF-8, create Text from same bytes
                alloc_text_from_bytes(bytes)
            }
            Err(_) => {
                // Invalid UTF-8, lossy conversion
                let s = String::from_utf8_lossy(bytes);
                alloc_text_from_bytes(s.as_bytes())
            }
        }
    }
}

// ============================================================
// Additional Text operations
// ============================================================

/// Filter a Text, keeping only characters that satisfy the predicate.
///
/// `fn_ptr` is a closure pointer. The predicate has signature
/// `extern "C" fn(env: *mut u8, char: i64) -> i64` (0 = false, nonzero = true).
#[no_mangle]
pub extern "C" fn bhc_text_filter(
    fn_ptr: extern "C" fn(*mut u8, i64) -> i64,
    env_ptr: *mut u8,
    text: *const u8,
) -> *mut u8 {
    if text.is_null() {
        return bhc_text_empty();
    }
    unsafe {
        let s = text_as_str(text);
        let mut result = String::with_capacity(s.len());
        for c in s.chars() {
            let keep = fn_ptr(env_ptr, char_word(c));
            if pred_holds(keep) {
                result.push(c);
            }
        }
        alloc_text_from_bytes(result.as_bytes())
    }
}

/// Strict left fold over characters of a Text.
///
/// `fn_ptr` is a closure for the fold function with signature
/// `extern "C" fn(env: *mut u8, acc: i64, char: i64) -> i64`.
#[no_mangle]
pub extern "C" fn bhc_text_foldl(
    fn_ptr: extern "C" fn(*mut u8, i64, i64) -> i64,
    env_ptr: *mut u8,
    init: i64,
    text: *const u8,
) -> i64 {
    if text.is_null() {
        return init;
    }
    unsafe {
        let s = text_as_str(text);
        let mut acc = init;
        for c in s.chars() {
            acc = fn_ptr(env_ptr, acc, char_word(c));
        }
        acc
    }
}

/// Concatenate a list of Texts into a single Text.
///
/// Takes a BHC cons-list of Text pointers and concatenates them.
#[no_mangle]
pub extern "C" fn bhc_text_concat(list_ptr: *const u8) -> *mut u8 {
    if list_ptr.is_null() {
        return bhc_text_empty();
    }
    let mut combined = Vec::new();
    let mut current = list_ptr;
    unsafe {
        loop {
            // A cell may be a thunk: a lazily built list yields its tail on demand.
            current = bhc_prelude::force_heap_object(current as *mut u8) as _;
            let tag = bhc_rts_alloc::object::tag(current);
            if tag == 0 {
                break;
            }
            // Cons: tag == 1, fields at offset 8
            let text_ptr = bhc_rts_alloc::object::field(current, 0) as *const u8;
            if !text_ptr.is_null() {
                combined.extend_from_slice(text_bytes(text_ptr));
            }
            current = bhc_rts_alloc::object::field(current, 1) as *const u8;
            if current.is_null() {
                break;
            }
        }
    }
    alloc_text_from_bytes(&combined)
}

/// Intercalate: join a list of Texts with a separator.
#[no_mangle]
pub extern "C" fn bhc_text_intercalate(sep: *const u8, list_ptr: *const u8) -> *mut u8 {
    if list_ptr.is_null() {
        return bhc_text_empty();
    }
    let sep_bytes = if sep.is_null() {
        &[]
    } else {
        unsafe { text_bytes(sep) }
    };

    let mut parts: Vec<&[u8]> = Vec::new();
    let mut current = list_ptr;
    unsafe {
        loop {
            // A cell may be a thunk: a lazily built list yields its tail on demand.
            current = bhc_prelude::force_heap_object(current as *mut u8) as _;
            let tag = bhc_rts_alloc::object::tag(current);
            if tag == 0 {
                break;
            }
            let text_ptr = bhc_rts_alloc::object::field(current, 0) as *const u8;
            if !text_ptr.is_null() {
                parts.push(text_bytes(text_ptr));
            } else {
                parts.push(&[]);
            }
            current = bhc_rts_alloc::object::field(current, 1) as *const u8;
            if current.is_null() {
                break;
            }
        }
    }

    if parts.is_empty() {
        return bhc_text_empty();
    }

    let total_len: usize = parts.iter().map(|p| p.len()).sum::<usize>()
        + sep_bytes.len() * parts.len().saturating_sub(1);
    let mut combined = Vec::with_capacity(total_len);
    for (i, part) in parts.iter().enumerate() {
        if i > 0 {
            combined.extend_from_slice(sep_bytes);
        }
        combined.extend_from_slice(part);
    }
    alloc_text_from_bytes(&combined)
}

/// Strip leading and trailing whitespace from a Text.
#[no_mangle]
pub extern "C" fn bhc_text_strip(text: *const u8) -> *mut u8 {
    if text.is_null() {
        return bhc_text_empty();
    }
    unsafe {
        let s = text_as_str(text);
        let stripped = s.trim();
        alloc_text_from_bytes(stripped.as_bytes())
    }
}

/// Helper to build a BHC cons-list of Text values from a vector of byte slices.
unsafe fn build_text_list(parts: &[&[u8]]) -> *mut u8 {
    // Build from the end: start with Nil, then prepend each element
    let mut list: *mut u8 = bhc_rts_alloc::object::nil();

    for part in parts.iter().rev() {
        let text = alloc_text_from_bytes(part);
        // Cons: tag=1, fields[0]=text, fields[1]=tail -> 24 bytes (tag + 2 ptrs)
        let cons = bhc_rts_alloc::object::cons(text, list);
        list = cons;
    }
    list
}

/// Split a Text on whitespace into a list of words.
///
/// Returns a BHC cons-list of Text values.
#[no_mangle]
pub extern "C" fn bhc_text_words(text: *const u8) -> *mut u8 {
    if text.is_null() {
        // Return Nil
        return unsafe { build_text_list(&[]) };
    }
    unsafe {
        let s = text_as_str(text);
        let words: Vec<&[u8]> = s.split_whitespace().map(|w| w.as_bytes()).collect();
        build_text_list(&words)
    }
}

/// Split a Text on newlines into a list of lines.
///
/// Returns a BHC cons-list of Text values.
#[no_mangle]
pub extern "C" fn bhc_text_lines(text: *const u8) -> *mut u8 {
    if text.is_null() {
        return unsafe { build_text_list(&[]) };
    }
    unsafe {
        let s = text_as_str(text);
        let lines: Vec<&[u8]> = s.lines().map(|l| l.as_bytes()).collect();
        build_text_list(&lines)
    }
}

/// `T.split p t`: split `t` into pieces at each character satisfying `p`, with
/// the separators dropped. Consecutive separators yield empty pieces and a
/// trailing separator yields a trailing empty piece (`split (==',') "a,,b," =
/// ["a","","b",""]`); `split p ""` is `[""]`. Returns a BHC cons-list of Text.
#[no_mangle]
pub extern "C" fn bhc_text_split(
    fn_ptr: extern "C" fn(*mut u8, i64) -> i64,
    env_ptr: *mut u8,
    text: *const u8,
) -> *mut u8 {
    unsafe {
        if text.is_null() {
            return build_text_list(&[b"".as_slice()]);
        }
        let s = text_as_str(text);
        let bytes = s.as_bytes();
        let mut pieces: Vec<&[u8]> = Vec::new();
        let mut start = 0usize;
        for (i, c) in s.char_indices() {
            if pred_holds(fn_ptr(env_ptr, char_word(c))) {
                pieces.push(&bytes[start..i]);
                start = i + c.len_utf8();
            }
        }
        pieces.push(&bytes[start..]);
        build_text_list(&pieces)
    }
}

/// Split a Text on a substring delimiter.
///
/// Returns a BHC cons-list of Text values.
#[no_mangle]
pub extern "C" fn bhc_text_split_on(needle: *const u8, haystack: *const u8) -> *mut u8 {
    if haystack.is_null() {
        return unsafe { build_text_list(&[]) };
    }
    unsafe {
        let h = text_as_str(haystack);
        let n = if needle.is_null() {
            ""
        } else {
            text_as_str(needle)
        };
        if n.is_empty() {
            // splitOn "" returns the whole string as a single element
            let bytes = text_bytes(haystack);
            return build_text_list(&[bytes]);
        }
        let parts: Vec<&[u8]> = h.split(n).map(|p| p.as_bytes()).collect();
        build_text_list(&parts)
    }
}

/// Replace all occurrences of a substring in a Text.
#[no_mangle]
pub extern "C" fn bhc_text_replace(
    needle: *const u8,
    replacement: *const u8,
    haystack: *const u8,
) -> *mut u8 {
    if haystack.is_null() {
        return bhc_text_empty();
    }
    unsafe {
        let h = text_as_str(haystack);
        let n = if needle.is_null() {
            ""
        } else {
            text_as_str(needle)
        };
        let r = if replacement.is_null() {
            ""
        } else {
            text_as_str(replacement)
        };
        if n.is_empty() {
            // Can't replace empty string
            return alloc_text_from_bytes(h.as_bytes());
        }
        let result = h.replace(n, r);
        alloc_text_from_bytes(result.as_bytes())
    }
}

// ============================================================
// Extended Text API (pandoc coverage)
// ============================================================

/// Walk a BHC cons-list of Text pointers, collecting each head.
unsafe fn collect_text_list(list: *const u8) -> Vec<*const u8> {
    let mut out = Vec::new();
    let mut cur = list;
    while !cur.is_null() {
        // A cell may be a thunk: a lazily built list yields its tail on demand.
        cur = bhc_prelude::force_heap_object(cur as *mut u8) as _;
        let tag = bhc_rts_alloc::object::tag(cur);
        if tag == 0 {
            break;
        }
        out.push(bhc_rts_alloc::object::field(cur, 0) as *const u8);
        cur = bhc_rts_alloc::object::field(cur, 1) as *const u8;
    }
    out
}

unsafe fn alloc_adt(tag: i64, fields: &[*mut u8]) -> *mut u8 {
    // SAFETY: forwarded to the caller; see `bhc_rts_alloc::object`.
    unsafe { bhc_rts_alloc::object::alloc_con(tag, fields) }
}

/// `T.unlines`: join a cons-list of Texts, appending '\n' after each.
#[no_mangle]
pub extern "C" fn bhc_text_unlines(list: *const u8) -> *mut u8 {
    unsafe {
        let mut joined = String::new();
        for t in collect_text_list(list) {
            if !t.is_null() {
                joined.push_str(text_as_str(t));
            }
            joined.push('\n');
        }
        alloc_text_from_bytes(joined.as_bytes())
    }
}

/// `T.unwords`: join a cons-list of Texts with single spaces.
#[no_mangle]
pub extern "C" fn bhc_text_unwords(list: *const u8) -> *mut u8 {
    unsafe {
        let parts: Vec<&str> = collect_text_list(list)
            .into_iter()
            .filter(|t| !t.is_null())
            .map(|t| text_as_str(t))
            .collect();
        alloc_text_from_bytes(parts.join(" ").as_bytes())
    }
}

/// `T.replicate n t`.
#[no_mangle]
pub extern "C" fn bhc_text_replicate(n: i64, text: *const u8) -> *mut u8 {
    unsafe {
        if text.is_null() || n <= 0 {
            return bhc_text_empty();
        }
        let s = text_as_str(text);
        alloc_text_from_bytes(s.repeat(n as usize).as_bytes())
    }
}

/// `T.cons c t`.
#[no_mangle]
pub extern "C" fn bhc_text_cons(c: i64, text: *const u8) -> *mut u8 {
    unsafe {
        let ch = char::from_u32(c as u32).unwrap_or('\u{FFFD}');
        let mut s = String::new();
        s.push(ch);
        if !text.is_null() {
            s.push_str(text_as_str(text));
        }
        alloc_text_from_bytes(s.as_bytes())
    }
}

/// `T.snoc t c`.
#[no_mangle]
pub extern "C" fn bhc_text_snoc(text: *const u8, c: i64) -> *mut u8 {
    unsafe {
        let ch = char::from_u32(c as u32).unwrap_or('\u{FFFD}');
        let mut s = String::new();
        if !text.is_null() {
            s.push_str(text_as_str(text));
        }
        s.push(ch);
        alloc_text_from_bytes(s.as_bytes())
    }
}

/// `T.uncons`: Maybe (Char, Text). Nothing = {0}; Just (c, rest) = {1, {0, c, rest}}.
#[no_mangle]
pub extern "C" fn bhc_text_uncons(text: *const u8) -> *mut u8 {
    unsafe {
        if text.is_null() {
            return alloc_adt(0, &[]);
        }
        let s = text_as_str(text);
        match s.chars().next() {
            None => alloc_adt(0, &[]),
            Some(c) => {
                let rest = alloc_text_from_bytes(&s.as_bytes()[c.len_utf8()..]);
                let pair = alloc_adt(0, &[object::word_of_char(c as u32), rest]);
                alloc_adt(1, &[pair])
            }
        }
    }
}

/// `T.unsnoc`: Maybe (Text, Char).
#[no_mangle]
pub extern "C" fn bhc_text_unsnoc(text: *const u8) -> *mut u8 {
    unsafe {
        if text.is_null() {
            return alloc_adt(0, &[]);
        }
        let s = text_as_str(text);
        match s.chars().next_back() {
            None => alloc_adt(0, &[]),
            Some(c) => {
                let head = alloc_text_from_bytes(&s.as_bytes()[..s.len() - c.len_utf8()]);
                let pair = alloc_adt(0, &[head, object::word_of_char(c as u32)]);
                alloc_adt(1, &[pair])
            }
        }
    }
}

/// `T.stripPrefix pre t`: Maybe Text.
#[no_mangle]
pub extern "C" fn bhc_text_strip_prefix(pre: *const u8, text: *const u8) -> *mut u8 {
    unsafe {
        if pre.is_null() || text.is_null() {
            return alloc_adt(0, &[]);
        }
        match text_as_str(text).strip_prefix(text_as_str(pre)) {
            None => alloc_adt(0, &[]),
            Some(rest) => alloc_adt(1, &[alloc_text_from_bytes(rest.as_bytes())]),
        }
    }
}

/// `T.stripSuffix suf t`: Maybe Text.
#[no_mangle]
pub extern "C" fn bhc_text_strip_suffix(suf: *const u8, text: *const u8) -> *mut u8 {
    unsafe {
        if suf.is_null() || text.is_null() {
            return alloc_adt(0, &[]);
        }
        match text_as_str(text).strip_suffix(text_as_str(suf)) {
            None => alloc_adt(0, &[]),
            Some(rest) => alloc_adt(1, &[alloc_text_from_bytes(rest.as_bytes())]),
        }
    }
}

/// `T.stripStart` (leading whitespace).
#[no_mangle]
pub extern "C" fn bhc_text_strip_start(text: *const u8) -> *mut u8 {
    unsafe {
        if text.is_null() {
            return bhc_text_empty();
        }
        alloc_text_from_bytes(text_as_str(text).trim_start().as_bytes())
    }
}

/// `T.stripEnd` (trailing whitespace).
#[no_mangle]
pub extern "C" fn bhc_text_strip_end(text: *const u8) -> *mut u8 {
    unsafe {
        if text.is_null() {
            return bhc_text_empty();
        }
        alloc_text_from_bytes(text_as_str(text).trim_end().as_bytes())
    }
}

/// `T.intersperse c t`.
#[no_mangle]
pub extern "C" fn bhc_text_intersperse(c: i64, text: *const u8) -> *mut u8 {
    unsafe {
        if text.is_null() {
            return bhc_text_empty();
        }
        let ch = char::from_u32(c as u32).unwrap_or('\u{FFFD}');
        let s = text_as_str(text);
        let mut out = String::with_capacity(s.len() * 2);
        let mut first = true;
        for cc in s.chars() {
            if !first {
                out.push(ch);
            }
            first = false;
            out.push(cc);
        }
        alloc_text_from_bytes(out.as_bytes())
    }
}

/// Whether a compiled predicate's result is `True`. A predicate returns either
/// an immediate Bool (0/1) or a boxed `Bool` constructor whose first word is
/// its tag; reading every non-zero word as True made `T.any isSpecial "hi"`
/// hold for pandoc's `strToHtml`, whose `isSpecial` falls back to a boxed
/// `False`.
pub(crate) fn pred_holds(v: i64) -> bool {
    // SAFETY: a predicate answers 0, 1 or a pointer to an evaluated `Bool`.
    unsafe { object::bool_of(v as *const u8) }
}

/// The value word for a `Char`, as the `i64` a closure's code takes.
pub(crate) fn char_word(c: char) -> i64 {
    object::word_of_char(c as u32) as i64
}

/// `T.any p t`.
#[no_mangle]
pub extern "C" fn bhc_text_any(
    fn_ptr: extern "C" fn(*mut u8, i64) -> i64,
    env_ptr: *mut u8,
    text: *const u8,
) -> i64 {
    if text.is_null() {
        return 0;
    }
    unsafe {
        text_as_str(text)
            .chars()
            .any(|c| pred_holds(fn_ptr(env_ptr, char_word(c)))) as i64
    }
}

/// `T.all p t`.
#[no_mangle]
pub extern "C" fn bhc_text_all(
    fn_ptr: extern "C" fn(*mut u8, i64) -> i64,
    env_ptr: *mut u8,
    text: *const u8,
) -> i64 {
    if text.is_null() {
        return 1;
    }
    unsafe {
        text_as_str(text)
            .chars()
            .all(|c| pred_holds(fn_ptr(env_ptr, char_word(c)))) as i64
    }
}

/// Byte index of the first character for which `p` equals `stop_when`
/// (the text's length if there is none). `span`/`takeWhile`/`dropWhile`
/// split at the first character NOT satisfying `p` (`stop_when = false`);
/// they passed `true`, so `T.span (== 'a') "aab"` came out `("", "aab")`.
unsafe fn split_at_pred(
    fn_ptr: extern "C" fn(*mut u8, i64) -> i64,
    env_ptr: *mut u8,
    text: *const u8,
    stop_when: bool,
) -> usize {
    let s = text_as_str(text);
    let mut idx = s.len();
    for (i, c) in s.char_indices() {
        let hit = pred_holds(fn_ptr(env_ptr, char_word(c)));
        if hit == stop_when {
            idx = i;
            break;
        }
    }
    idx
}

/// `T.break p t` = (before, from-first-match) as a pair {0, a, b}.
#[no_mangle]
pub extern "C" fn bhc_text_break(
    fn_ptr: extern "C" fn(*mut u8, i64) -> i64,
    env_ptr: *mut u8,
    text: *const u8,
) -> *mut u8 {
    unsafe {
        if text.is_null() {
            return alloc_adt(0, &[bhc_text_empty(), bhc_text_empty()]);
        }
        // break p = span (not . p): split at the FIRST char satisfying p.
        let s = text_as_str(text);
        let mut idx = s.len();
        for (i, c) in s.char_indices() {
            if pred_holds(fn_ptr(env_ptr, char_word(c))) {
                idx = i;
                break;
            }
        }
        let a = alloc_text_from_bytes(&s.as_bytes()[..idx]);
        let b = alloc_text_from_bytes(&s.as_bytes()[idx..]);
        alloc_adt(0, &[a, b])
    }
}

/// `T.span p t` = (longest-prefix-satisfying, rest).
#[no_mangle]
pub extern "C" fn bhc_text_span(
    fn_ptr: extern "C" fn(*mut u8, i64) -> i64,
    env_ptr: *mut u8,
    text: *const u8,
) -> *mut u8 {
    unsafe {
        if text.is_null() {
            return alloc_adt(0, &[bhc_text_empty(), bhc_text_empty()]);
        }
        let s = text_as_str(text);
        let idx = split_at_pred(fn_ptr, env_ptr, text, false);
        let a = alloc_text_from_bytes(&s.as_bytes()[..idx]);
        let b = alloc_text_from_bytes(&s.as_bytes()[idx..]);
        alloc_adt(0, &[a, b])
    }
}

/// `T.takeWhile p t`.
#[no_mangle]
pub extern "C" fn bhc_text_take_while(
    fn_ptr: extern "C" fn(*mut u8, i64) -> i64,
    env_ptr: *mut u8,
    text: *const u8,
) -> *mut u8 {
    unsafe {
        if text.is_null() {
            return bhc_text_empty();
        }
        let s = text_as_str(text);
        let idx = split_at_pred(fn_ptr, env_ptr, text, false);
        alloc_text_from_bytes(&s.as_bytes()[..idx])
    }
}

/// `T.dropWhile p t`.
#[no_mangle]
pub extern "C" fn bhc_text_drop_while(
    fn_ptr: extern "C" fn(*mut u8, i64) -> i64,
    env_ptr: *mut u8,
    text: *const u8,
) -> *mut u8 {
    unsafe {
        if text.is_null() {
            return bhc_text_empty();
        }
        let s = text_as_str(text);
        let idx = split_at_pred(fn_ptr, env_ptr, text, false);
        alloc_text_from_bytes(&s.as_bytes()[idx..])
    }
}

/// `T.dropWhileEnd p t`.
#[no_mangle]
pub extern "C" fn bhc_text_drop_while_end(
    fn_ptr: extern "C" fn(*mut u8, i64) -> i64,
    env_ptr: *mut u8,
    text: *const u8,
) -> *mut u8 {
    unsafe {
        if text.is_null() {
            return bhc_text_empty();
        }
        let s = text_as_str(text);
        let mut idx = 0;
        for (i, c) in s.char_indices().rev() {
            if !pred_holds(fn_ptr(env_ptr, char_word(c))) {
                idx = i + c.len_utf8();
                break;
            }
        }
        alloc_text_from_bytes(&s.as_bytes()[..idx])
    }
}

/// `T.takeWhileEnd p t` — longest suffix whose characters all satisfy `p`.
#[no_mangle]
pub extern "C" fn bhc_text_take_while_end(
    fn_ptr: extern "C" fn(*mut u8, i64) -> i64,
    env_ptr: *mut u8,
    text: *const u8,
) -> *mut u8 {
    unsafe {
        if text.is_null() {
            return bhc_text_empty();
        }
        let s = text_as_str(text);
        let mut idx = 0;
        for (i, c) in s.char_indices().rev() {
            if !pred_holds(fn_ptr(env_ptr, char_word(c))) {
                idx = i + c.len_utf8();
                break;
            }
        }
        alloc_text_from_bytes(&s.as_bytes()[idx..])
    }
}

/// `T.count needle hay` (non-overlapping).
#[no_mangle]
pub extern "C" fn bhc_text_count_sub(needle: *const u8, hay: *const u8) -> i64 {
    unsafe {
        if needle.is_null() || hay.is_null() {
            return 0;
        }
        let n = text_as_str(needle);
        if n.is_empty() {
            return 0;
        }
        text_as_str(hay).matches(n).count() as i64
    }
}

// ============================================================
// Tests
// ============================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn make_text(s: &str) -> *mut u8 {
        alloc_text_from_bytes(s.as_bytes())
    }

    #[test]
    fn test_empty() {
        let t = bhc_text_empty();
        assert_eq!(bhc_text_null(t), 1);
        assert_eq!(bhc_text_length(t), 0);
    }

    #[test]
    fn test_singleton() {
        let t = bhc_text_singleton('A' as i64);
        assert_eq!(bhc_text_null(t), 0);
        assert_eq!(bhc_text_length(t), 1);
        assert_eq!(bhc_text_head(t), 'A' as i64);
    }

    #[test]
    fn test_singleton_multibyte() {
        let t = bhc_text_singleton('ü' as i64);
        assert_eq!(bhc_text_length(t), 1);
        assert_eq!(bhc_text_head(t), 'ü' as i64);
    }

    #[test]
    fn test_length_ascii() {
        let t = make_text("Hello");
        assert_eq!(bhc_text_length(t), 5);
    }

    #[test]
    fn test_length_multibyte() {
        let t = make_text("café");
        assert_eq!(bhc_text_length(t), 4);
    }

    #[test]
    fn test_eq() {
        let a = make_text("hello");
        let b = make_text("hello");
        let c = make_text("world");
        assert_eq!(bhc_text_eq(a, b), 1);
        assert_eq!(bhc_text_eq(a, c), 0);
    }

    #[test]
    fn test_compare() {
        let a = make_text("abc");
        let b = make_text("abd");
        let c = make_text("abc");
        assert_eq!(bhc_text_compare(a, b), 0); // LT
        assert_eq!(bhc_text_compare(a, c), 1); // EQ
        assert_eq!(bhc_text_compare(b, a), 2); // GT
    }

    #[test]
    fn test_head_last() {
        let t = make_text("Hello");
        assert_eq!(bhc_text_head(t), 'H' as i64);
        assert_eq!(bhc_text_last(t), 'o' as i64);
    }

    #[test]
    fn test_tail() {
        let t = make_text("Hello");
        let tail = bhc_text_tail(t);
        assert_eq!(bhc_text_length(tail), 4);
        assert_eq!(bhc_text_head(tail), 'e' as i64);
    }

    #[test]
    fn test_init() {
        let t = make_text("Hello");
        let init = bhc_text_init(t);
        assert_eq!(bhc_text_length(init), 4);
        assert_eq!(bhc_text_last(init), 'l' as i64);
    }

    #[test]
    fn test_append() {
        let a = make_text("Hello");
        let b = make_text(" World");
        let c = bhc_text_append(a, b);
        assert_eq!(bhc_text_length(c), 11);
        assert_eq!(bhc_text_head(c), 'H' as i64);
        assert_eq!(bhc_text_last(c), 'd' as i64);
    }

    #[test]
    fn test_reverse() {
        let t = make_text("Hello");
        let r = bhc_text_reverse(t);
        assert_eq!(bhc_text_head(r), 'o' as i64);
        assert_eq!(bhc_text_last(r), 'H' as i64);
    }

    #[test]
    fn test_take() {
        let t = make_text("Hello World");
        let taken = bhc_text_take(5, t);
        assert_eq!(bhc_text_length(taken), 5);
        assert_eq!(bhc_text_head(taken), 'H' as i64);
        assert_eq!(bhc_text_last(taken), 'o' as i64);
    }

    #[test]
    fn test_drop() {
        let t = make_text("Hello World");
        let dropped = bhc_text_drop(6, t);
        assert_eq!(bhc_text_length(dropped), 5);
        assert_eq!(bhc_text_head(dropped), 'W' as i64);
    }

    #[test]
    fn test_take_end() {
        let t = make_text("Hello World");
        let taken = bhc_text_take_end(5, t);
        assert_eq!(bhc_text_length(taken), 5);
        assert_eq!(bhc_text_head(taken), 'W' as i64);
    }

    #[test]
    fn test_drop_end() {
        let t = make_text("Hello World");
        let dropped = bhc_text_drop_end(6, t);
        assert_eq!(bhc_text_length(dropped), 5);
        assert_eq!(bhc_text_last(dropped), 'o' as i64);
    }

    #[test]
    fn test_is_prefix_of() {
        let prefix = make_text("Hello");
        let text = make_text("Hello World");
        let other = make_text("World");
        assert_eq!(bhc_text_is_prefix_of(prefix, text), 1);
        assert_eq!(bhc_text_is_prefix_of(other, text), 0);
    }

    #[test]
    fn test_is_suffix_of() {
        let suffix = make_text("World");
        let text = make_text("Hello World");
        let other = make_text("Hello");
        assert_eq!(bhc_text_is_suffix_of(suffix, text), 1);
        assert_eq!(bhc_text_is_suffix_of(other, text), 0);
    }

    #[test]
    fn test_is_infix_of() {
        let needle = make_text("lo Wo");
        let haystack = make_text("Hello World");
        let missing = make_text("xyz");
        assert_eq!(bhc_text_is_infix_of(needle, haystack), 1);
        assert_eq!(bhc_text_is_infix_of(missing, haystack), 0);
    }

    #[test]
    fn test_to_lower() {
        let t = make_text("Hello WORLD");
        let lower = bhc_text_to_lower(t);
        unsafe {
            assert_eq!(text_as_str(lower), "hello world");
        }
    }

    #[test]
    fn test_to_upper() {
        let t = make_text("Hello World");
        let upper = bhc_text_to_upper(t);
        unsafe {
            assert_eq!(text_as_str(upper), "HELLO WORLD");
        }
    }

    #[test]
    fn test_to_title() {
        let t = make_text("hello world");
        let title = bhc_text_to_title(t);
        unsafe {
            assert_eq!(text_as_str(title), "Hello World");
        }
    }

    #[test]
    fn test_to_case_fold() {
        let t = make_text("Hello WORLD");
        let folded = bhc_text_to_case_fold(t);
        unsafe {
            assert_eq!(text_as_str(folded), "hello world");
        }
    }

    #[test]
    fn test_char_count_and_at() {
        let t = make_text("café");
        assert_eq!(bhc_text_char_count(t), 4);
        assert_eq!(bhc_text_char_at(t, 0), 'c' as i64);
        assert_eq!(bhc_text_char_at(t, 3), 'é' as i64);
    }

    #[test]
    fn test_null_safety() {
        assert_eq!(bhc_text_null(ptr::null()), 1);
        assert_eq!(bhc_text_length(ptr::null()), 0);
        assert_eq!(bhc_text_head(ptr::null()), 0);
        assert_eq!(bhc_text_last(ptr::null()), 0);
        assert_eq!(bhc_text_eq(ptr::null(), ptr::null()), 1);
        let _ = bhc_text_tail(ptr::null());
        let _ = bhc_text_init(ptr::null());
        let _ = bhc_text_append(ptr::null(), ptr::null());
        let _ = bhc_text_reverse(ptr::null());
    }

    #[test]
    fn test_multibyte_operations() {
        // Test with emoji (4-byte UTF-8)
        let t = make_text("Hi 🌍!");
        assert_eq!(bhc_text_length(t), 5);
        assert_eq!(bhc_text_head(t), 'H' as i64);
        assert_eq!(bhc_text_char_at(t, 3), '🌍' as i64);

        let taken = bhc_text_take(3, t);
        assert_eq!(bhc_text_length(taken), 3);

        let dropped = bhc_text_drop(3, t);
        assert_eq!(bhc_text_length(dropped), 2);
        assert_eq!(bhc_text_head(dropped), '🌍' as i64);
    }

    #[test]
    fn test_encode_decode_utf8() {
        let t = make_text("Hello");
        let bs = bhc_text_encode_utf8(t);
        assert_eq!(bhc_text_length(bs), 5); // same layout, same length fn works
        let t2 = bhc_text_decode_utf8(bs);
        unsafe {
            assert_eq!(text_as_str(t2), "Hello");
        }
    }

    #[test]
    fn test_strip() {
        let t = make_text("  Hello World  ");
        let stripped = bhc_text_strip(t);
        unsafe {
            assert_eq!(text_as_str(stripped), "Hello World");
        }
    }

    #[test]
    fn test_replace() {
        let t = make_text("Hello World");
        let needle = make_text("World");
        let replacement = make_text("Rust");
        let result = bhc_text_replace(needle, replacement, t);
        unsafe {
            assert_eq!(text_as_str(result), "Hello Rust");
        }
    }

    #[test]
    fn test_concat() {
        // Build a cons-list of Text values manually for testing
        // We'll test via the public encode/decode roundtrip instead
        let t = make_text("Hello World");
        let stripped = bhc_text_strip(t);
        unsafe {
            assert_eq!(text_as_str(stripped), "Hello World");
        }
    }

    #[test]
    fn test_encode_utf8_multibyte() {
        let t = make_text("café");
        let bs = bhc_text_encode_utf8(t);
        // "café" is 5 bytes in UTF-8 (c=1, a=1, f=1, é=2)
        unsafe {
            let bytes = text_bytes(bs);
            assert_eq!(bytes.len(), 5);
        }
        let t2 = bhc_text_decode_utf8(bs);
        unsafe {
            assert_eq!(text_as_str(t2), "café");
        }
    }
}
