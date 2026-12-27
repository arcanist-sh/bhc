//! BHC Containers Library - Rust FFI support for LLVM codegen
//!
//! Provides C-callable functions for container operations used by
//! generated LLVM code. Containers are opaque heap-allocated objects.
//!
//! At the LLVM level, all values are pointer-sized (`*mut u8`).
//! Map/Set use i64-cast pointer comparison for key ordering.

#![warn(missing_docs)]
#![allow(unsafe_code)]

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
use std::sync::{Arc, Mutex};

mod persistent;

// ========================================================================
// Opaque container types
// ========================================================================

/// A `Map`: a persistent ordered map (see [`persistent`]), so that an insert
/// or delete, which starts from a copy of the map, shares the old map's
/// nodes instead of copying every entry.
type RtsMap = persistent::Map<Key, *mut u8>;

/// A `Set`: a persistent ordered set, for the same reason.
type RtsSet = persistent::Set<Key>;

/// A container on the heap: the kind word every heap object starts with
/// (`bhc_rts_alloc::object`), then the collection.
#[repr(C)]
struct Owned<T> {
    kind: i64,
    value: T,
}

/// A collection compiled code holds a pointer to.
trait Kinded {
    /// Word 0 of the object.
    const KIND: i64;
}

impl Kinded for RtsMap {
    const KIND: i64 = bhc_rts_alloc::object::MAP;
}

impl Kinded for RtsSet {
    const KIND: i64 = bhc_rts_alloc::object::SET;
}

/// Allocate a container object. It is never freed: there is no collector.
fn new_object<T: Kinded>(value: T) -> *mut u8 {
    Box::into_raw(Box::new(Owned {
        kind: T::KIND,
        value,
    })) as *mut u8
}

/// The collection in a container object.
///
/// # Safety
///
/// `object` must come from [`new_object`] at the same `T`.
unsafe fn payload<T: Kinded>(object: *const u8) -> *const T {
    // SAFETY: the caller guarantees an `Owned<T>`.
    unsafe { std::ptr::addr_of!((*(object as *const Owned<T>)).value) }
}

/// The collection in a container object, to change in place.
///
/// # Safety
///
/// As for [`payload`], and nothing else may hold a reference into it.
unsafe fn payload_mut<T: Kinded>(object: *mut u8) -> *mut T {
    // SAFETY: the caller guarantees an `Owned<T>`.
    unsafe { std::ptr::addr_of_mut!((*(object as *mut Owned<T>)).value) }
}

/// A Map key or Set element: the machine word codegen passes, plus the
/// content of an interned boxed key (see [`bhc_container_key`]).
///
/// Keys with content order by it — `[Char]` and `Text` by their UTF-8
/// bytes, which is code-point order like Haskell's `Ord`, and enumeration
/// constructors by tag — so `toList` on a `Map String v` is in key order
/// (#25). Keys without content (an `Int`, or a boxed key no caller has
/// canonicalized) order as machine words, as before. Interning gives equal
/// content one machine word, so equality stays word equality.
#[derive(Clone, Debug)]
struct Key {
    raw: i64,
    content: Option<Arc<[u8]>>,
    /// The comparison of a key compared by its type ([`KIND_COMPARED`]).
    compared: Option<Comparator>,
}

/// How keys of one type compare: `cmp(a, b, desc, null)` answers the
/// `Ordering` tag (0 = LT, 1 = EQ, 2 = GT). The RTS's `bhc_compare_with_targs`
/// and the type's descriptor, as compiled code passes them; held as
/// addresses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Comparator {
    cmp: usize,
    desc: usize,
}

impl Comparator {
    fn compare(self, a: i64, b: i64) -> Ordering {
        type CmpFn = extern "C" fn(*const u8, *const u8, *const u8, *const u8) -> i64;
        // SAFETY: `cmp` is the address of a function of that type, and `a`
        // and `b` are values of the type `desc` describes (see
        // `bhc_container_key_comparator`).
        let f: CmpFn = unsafe { std::mem::transmute(self.cmp) };
        match f(
            a as *const u8,
            b as *const u8,
            self.desc as *const u8,
            std::ptr::null(),
        ) {
            0 => Ordering::Less,
            1 => Ordering::Equal,
            _ => Ordering::Greater,
        }
    }
}

impl Key {
    /// The key for machine word `raw`, with its content if it was interned.
    fn of(raw: i64) -> Key {
        let content = if ANY_INTERNED.load(AtomicOrdering::Acquire) {
            let guard = match INTERNED_CONTENT.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard.as_ref().and_then(|t| t.get(&raw).cloned())
        } else {
            None
        };
        let compared = if ANY_COMPARED.load(AtomicOrdering::Acquire) {
            let guard = match COMPARED_KEYS.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard.as_ref().and_then(|t| t.get(&raw).copied())
        } else {
            None
        };
        Key {
            raw,
            content,
            compared,
        }
    }
}

impl Ord for Key {
    fn cmp(&self, other: &Self) -> Ordering {
        // Keys of one container are of one type, so either key's comparator
        // decides: each call site has a descriptor of its own, and a key
        // compiled code could not type (`M.lookup (UA 1) m`, its constructor
        // untyped by then) has none.
        if let Some(c) = self.compared.or(other.compared) {
            return c.compare(self.raw, other.raw);
        }
        match (&self.content, &other.content) {
            (Some(a), Some(b)) => a.cmp(b).then(self.raw.cmp(&other.raw)),
            // Keys without content order as the scalars they are (an `Int`,
            // a `Char`), or by address. `order_key` is that number: the
            // word itself, or in boxed mode what the box holds.
            // SAFETY: a key is a value word codegen passed.
            (None, None) => unsafe {
                bhc_rts_alloc::object::order_key(self.raw as *const u8)
                    .cmp(&bhc_rts_alloc::object::order_key(other.raw as *const u8))
            },
            (None, Some(b)) => word_vs_double_content(self.raw, b).unwrap_or(Ordering::Less),
            (Some(a), None) => {
                word_vs_double_content(other.raw, a).map_or(Ordering::Greater, Ordering::reverse)
            }
        }
    }
}

impl PartialOrd for Key {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Key {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Key {}

// ========================================================================
// Key canonicalization
// ========================================================================

/// Interned canonical keys: (kind, content) -> the first pointer seen for it.
///
/// The KIND is part of the key because the canonical pointer is read back
/// under it: a `Text` "a" and a `[Char]` "a" have the same content but
/// different representations, and canonicalizing a container twice — which
/// `bhc_map_canon` does — has to be idempotent.
type InternTable = HashMap<(i64, Vec<u8>), i64>;
static INTERNED_KEYS: Mutex<Option<InternTable>> = Mutex::new(None);

/// The content of each interned key, by its canonical machine word, so a
/// [`Key`] can order by content.
static INTERNED_CONTENT: Mutex<Option<HashMap<i64, Arc<[u8]>>>> = Mutex::new(None);

/// Whether any key has been interned; until then no key has content and
/// [`Key::of`] skips the table.
static ANY_INTERNED: AtomicBool = AtomicBool::new(false);

/// The key kind of keys compared by their type: [`bhc_container_key`] records
/// the key with the comparator compiled code set last
/// ([`bhc_container_key_comparator`]).
const KIND_COMPARED: i64 = 5;

/// The comparator for the next keys of [`KIND_COMPARED`].
static PENDING_COMPARATOR: Mutex<Option<Comparator>> = Mutex::new(None);

/// Keys compared by their type, by machine word.
static COMPARED_KEYS: Mutex<Option<HashMap<i64, Comparator>>> = Mutex::new(None);

/// Whether any key has been recorded in [`COMPARED_KEYS`].
static ANY_COMPARED: AtomicBool = AtomicBool::new(false);

/// Set the comparator for the keys compiled code passes next with kind
/// `KIND_COMPARED`: `cmp` is the RTS's `bhc_compare_with_targs`, `desc` the
/// key type's descriptor. A map or set of keys ordered by more than their
/// machine word (`Integer`, tuples, user types) was ordered by address, so
/// equal keys did not meet and `toList` came out in allocation order.
#[no_mangle]
pub extern "C" fn bhc_container_key_comparator(cmp: *const u8, desc: *const u8) {
    let mut guard = match PENDING_COMPARATOR.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    *guard = (!cmp.is_null() && !desc.is_null()).then_some(Comparator {
        cmp: cmp as usize,
        desc: desc as usize,
    });
}

/// The key kind a lazy `Text` is interned under. Compiled code passes kind 1
/// for it where it reads the kind from the key expression (`M.lookup (L.pack
/// "k") m`), and a strict `Text` of the same content is another object, so
/// the two must not share a canonical pointer.
const KIND_LAZY_TEXT: i64 = 6;

/// Read the bytes of a `Text` key, and whether it is a strict one.
///
/// A lazy `Text` is a list of chunks, not a `BhcText`. Read as one, its
/// buffer, offset and length were the first chunk, the rest of the list and
/// the word after the object: a crash on Linux, and elsewhere keys that met
/// or missed by what that word held.
unsafe fn text_key_bytes(text: *const u8) -> (Vec<u8>, bool) {
    use bhc_rts_alloc::object;
    // SAFETY: the caller guarantees a `Text`, strict or lazy, whose first
    // word tells them apart, or a thunk for one.
    if unsafe { object::tag(text) } != object::BYTES {
        let force =
            |o: *const u8| unsafe { bhc_prelude::force_heap_object(o.cast_mut()).cast_const() };
        let value = force(text);
        let strict = !value.is_null() && unsafe { object::tag(value) } == object::BYTES;
        let bytes = unsafe { object::string_bytes(value, force) };
        return (bytes.into_owned(), strict);
    }
    // SAFETY: a strict `Text`.
    let (data, off, len) = unsafe {
        (
            object::bytes_buffer(text),
            object::bytes_offset(text),
            object::bytes_len(text),
        )
    };
    if data.is_null() || len > (1 << 30) {
        return (Vec::new(), true);
    }
    (
        unsafe { std::slice::from_raw_parts(data.add(off), len) }.to_vec(),
        true,
    )
}

/// Read the bytes of a `[Char]` cons list. Layout: nil = `[0]`,
/// cons = `[1][head][tail]`.
unsafe fn char_list_key_bytes(mut p: *const u8) -> Vec<u8> {
    let mut out = Vec::new();
    let mut guard = 0usize;
    while !p.is_null() {
        let tag = unsafe { bhc_rts_alloc::object::tag(p) };
        if tag != 1 {
            break;
        }
        // SAFETY: an element of a `[Char]` is a `Char` in a value word.
        let head = unsafe { bhc_rts_alloc::object::char_of(bhc_rts_alloc::object::field(p, 0)) };
        if let Some(ch) = char::from_u32(head) {
            let mut buf = [0u8; 4];
            out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
        }
        p = unsafe { bhc_prelude::force_heap_object(bhc_rts_alloc::object::field(p, 1)) };
        guard += 1;
        if guard > (1 << 24) {
            break;
        }
    }
    out
}

/// Kind 3 carries, above these bits, the first tag of a constructor that has
/// fields: `3 | threshold << ENUM_KIND_SHIFT`.
const ENUM_KIND_MASK: i64 = 0xFFFF;
const ENUM_KIND_SHIFT: i64 = 16;

/// The first byte of a `Double` key's content. No other content starts with
/// it: text and string contents are UTF-8, where `0xFF` never occurs, and an
/// enumeration's is eight bytes, not nine.
const DOUBLE_KEY_MARKER: u8 = 0xFF;

/// A `Double`'s bits as eight bytes whose byte order is the numbers' order:
/// the sign bit flipped for a positive number, every bit for a negative one.
fn double_order_bytes(bits: i64) -> [u8; 8] {
    let bits = bits as u64;
    let ordered = if bits >> 63 == 1 {
        !bits
    } else {
        bits | (1 << 63)
    };
    ordered.to_be_bytes()
}

/// Kind 4: the content of a `Double` (or `Float`) key, [`DOUBLE_KEY_MARKER`]
/// then [`double_order_bytes`]. As machine words, the bit patterns of
/// negative doubles sort in reverse (#157).
fn double_key_bytes(bits: i64) -> Vec<u8> {
    let mut out = Vec::with_capacity(9);
    out.push(DOUBLE_KEY_MARKER);
    out.extend_from_slice(&double_order_bytes(bits));
    out
}

/// How a key with no content compares with a `Double` key's content: as the
/// double its word holds. `0.0` is that key (its bits are the word 0, which
/// is never interned, or `Int` key 0 would get a content too).
fn word_vs_double_content(raw: i64, content: &[u8]) -> Option<Ordering> {
    match content {
        [DOUBLE_KEY_MARKER, rest @ ..] if rest.len() == 8 => {
            // SAFETY: a key is a value word codegen passed.
            let bits = unsafe { bhc_rts_alloc::object::order_key(raw as *const u8) };
            Some(double_order_bytes(bits).as_slice().cmp(rest))
        }
        _ => None,
    }
}

/// The constructor tag of a nullary-constructor value (`[tag]`).
unsafe fn enum_key_bytes(p: *const u8) -> Vec<u8> {
    let tag = unsafe { bhc_rts_alloc::object::tag(p) };
    // Big-endian, so byte order is numeric order (constructor order).
    tag.to_be_bytes().to_vec()
}

/// Canonicalize a container key so that equal CONTENTS become the same key.
///
/// A Map or Set orders its keys as machine words, which is right for an `Int`
/// and wrong for anything boxed: two equal `Text`s are two different handles,
/// so `M.lookup k (M.fromList [(k, v)])` answered `Nothing` for every `Map
/// Text v` in pandoc. Interning gives every equal content the first pointer
/// ever seen for it, which restores lookup, membership and deletion.
///
/// `kind` says how to read the key, and codegen only passes a non-zero one
/// where it knows the key's type — an unknown key keeps today's behaviour
/// rather than risking a dereference of a large integer.
///
/// `Key` orders interned keys by their content, so `toList` on a
/// boxed-key map is in key order.
///
/// # Safety
/// For `kind` 1 the key must be a live `Text`, strict or lazy (a lazy one is
/// interned under [`KIND_LAZY_TEXT`]); for `kind` 2 a `[Char]`
/// cons list; for `kind` 3 a constructor of a type whose field-less
/// constructors all have tags below the threshold in the kind's upper bits
/// (pandoc's `Set Extension`). Kinds 0 and 4 (a `Double`, the word being
/// its bits) do not dereference.
#[no_mangle]
pub unsafe extern "C" fn bhc_container_key(kind: i64, raw: i64) -> i64 {
    if kind == KIND_COMPARED {
        let pending = match PENDING_COMPARATOR.lock() {
            Ok(g) => *g,
            Err(poisoned) => *poisoned.into_inner(),
        };
        if let Some(comparator) = pending {
            let mut guard = match COMPARED_KEYS.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard
                .get_or_insert_with(HashMap::new)
                .insert(raw, comparator);
            ANY_COMPARED.store(true, AtomicOrdering::Release);
        }
        return raw;
    }
    if kind & ENUM_KIND_MASK == 4 {
        // `0.0` and `-0.0` are equal, and `0.0` (the word 0) stays as it is.
        if raw == 0 || raw == i64::MIN {
            return 0;
        }
    } else if kind == 0 || raw == 0 {
        return raw;
    }
    let ptr = raw as *const u8;
    let mut kind = kind;
    let bytes = match kind & ENUM_KIND_MASK {
        4 => double_key_bytes(raw),
        1 => {
            // SAFETY: kind 1 is a `Text`.
            let (bytes, strict) = unsafe { text_key_bytes(ptr) };
            if !strict {
                kind = KIND_LAZY_TEXT;
            }
            bytes
        }
        2 => unsafe { char_list_key_bytes(ptr) },
        3 => {
            // Tags below the threshold are the type's field-less
            // constructors; a constructor with fields keeps its address.
            let threshold = kind >> ENUM_KIND_SHIFT;
            if unsafe { bhc_rts_alloc::object::tag(ptr) } >= threshold {
                return raw;
            }
            unsafe { enum_key_bytes(ptr) }
        }
        _ => return raw,
    };
    let mut guard = match INTERNED_KEYS.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    let table = guard.get_or_insert_with(InternTable::new);
    let key = (kind, bytes);
    if let Some(&canonical) = table.get(&key) {
        return canonical;
    }
    let content: Arc<[u8]> = key.1.clone().into();
    table.insert(key, raw);
    drop(guard);
    let mut content_guard = match INTERNED_CONTENT.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    content_guard
        .get_or_insert_with(HashMap::new)
        .insert(raw, content);
    ANY_INTERNED.store(true, AtomicOrdering::Release);
    raw
}

/// Container objects already re-keyed, so the walk happens once each.
static CANONICALIZED: Mutex<Option<HashSet<usize>>> = Mutex::new(None);

/// Whether `ptr` still needs re-keying, marking it done.
fn claim_for_canon(ptr: *const u8) -> bool {
    let mut guard = match CANONICALIZED.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    guard.get_or_insert_with(HashSet::new).insert(ptr as usize)
}

/// Re-key a map so its boxed keys compare by content.
///
/// `fromList` cannot always see what kind of key it is building with — the
/// list's element type is often erased by the time Core reaches codegen —
/// while the operation that later looks a key up usually can, from the map's
/// own type. So the map is re-keyed on first use by a caller that knows,
/// in place: replacing each key with its canonical form preserves the map's
/// contents, and doing it to a shared map is what makes every alias agree.
///
/// # Safety
/// `map_ptr` must be null or a live `RtsMap` whose keys match `kind`.
#[no_mangle]
pub unsafe extern "C" fn bhc_map_canon(map_ptr: *mut u8, kind: i64) {
    if map_ptr.is_null() || kind == 0 || !claim_for_canon(map_ptr) {
        return;
    }
    let m = unsafe { &mut *payload_mut::<RtsMap>(map_ptr) };
    let entries: Vec<(i64, *mut u8)> = m.iter().map(|(k, v)| (k.raw, *v)).collect();
    let mut rekeyed = RtsMap::new();
    for (k, v) in entries {
        rekeyed.insert(Key::of(unsafe { bhc_container_key(kind, k) }), v);
    }
    *m = rekeyed;
}

/// Re-key a set so its boxed elements compare by content. See
/// [`bhc_map_canon`].
///
/// # Safety
/// `set_ptr` must be null or a live `RtsSet` whose elements match `kind`.
#[no_mangle]
pub unsafe extern "C" fn bhc_set_canon(set_ptr: *mut u8, kind: i64) {
    if set_ptr.is_null() || kind == 0 || !claim_for_canon(set_ptr) {
        return;
    }
    let s = unsafe { &mut *payload_mut::<RtsSet>(set_ptr) };
    let elems: Vec<i64> = s.iter().map(|k| k.raw).collect();
    let mut rekeyed = RtsSet::new();
    for e in elems {
        rekeyed.insert(Key::of(unsafe { bhc_container_key(kind, e) }));
    }
    *s = rekeyed;
}

// ========================================================================
// Equality
// ========================================================================

/// The `Bool` an equality closure returned: the tag itself in the word
/// (0 or 1), or a `Bool` object.
unsafe fn closure_said_true(result: *mut u8) -> bool {
    let word = result as usize;
    if word <= 1 {
        word != 0
    } else {
        // SAFETY: anything else is a pointer to a `Bool` constructor.
        unsafe { bhc_rts_alloc::object::tag(result) != 0 }
    }
}

/// `==` on two maps: the same keys, each with an equal value. Returns 1 or 0.
///
/// Keys are compared as the maps order them. Values are compared with
/// `value_eq`, a closure taking two values, or as machine words when it is
/// null (right for values that are scalars in the word).
///
/// # Safety
///
/// `map1` and `map2` must each be null or a map from this crate, and
/// `value_eq` null or a two-argument closure returning a `Bool`.
#[no_mangle]
pub unsafe extern "C" fn bhc_map_eq(map1: *mut u8, map2: *mut u8, value_eq: *mut u8) -> i64 {
    let empty = RtsMap::new();
    // SAFETY: the caller guarantees maps from this crate.
    let (m1, m2) = unsafe {
        (
            if map1.is_null() {
                &empty
            } else {
                &*payload::<RtsMap>(map1)
            },
            if map2.is_null() {
                &empty
            } else {
                &*payload::<RtsMap>(map2)
            },
        )
    };
    if m1.len() != m2.len() {
        return 0;
    }
    let equal = m1.iter().zip(m2.iter()).all(|((k1, v1), (k2, v2))| {
        if k1.cmp(k2) != Ordering::Equal {
            return false;
        }
        if value_eq.is_null() {
            // SAFETY: a map's values are value words.
            return unsafe {
                bhc_rts_alloc::object::order_key(*v1) == bhc_rts_alloc::object::order_key(*v2)
            };
        }
        // SAFETY: the caller guarantees a closure of two arguments.
        unsafe {
            let code: extern "C" fn(*mut u8, *mut u8, *mut u8) -> *mut u8 =
                std::mem::transmute(bhc_rts_alloc::object::closure_code(value_eq));
            closure_said_true(code(value_eq, *v1, *v2))
        }
    });
    i64::from(equal)
}

/// `==` on two sets: the same elements, compared as the sets order them.
/// Returns 1 or 0.
///
/// # Safety
///
/// `set1` and `set2` must each be null or a set from this crate.
#[no_mangle]
pub unsafe extern "C" fn bhc_set_eq(set1: *mut u8, set2: *mut u8) -> i64 {
    let empty = RtsSet::new();
    // SAFETY: the caller guarantees sets from this crate.
    let (s1, s2) = unsafe {
        (
            if set1.is_null() {
                &empty
            } else {
                &*payload::<RtsSet>(set1)
            },
            if set2.is_null() {
                &empty
            } else {
                &*payload::<RtsSet>(set2)
            },
        )
    };
    let equal = s1.len() == s2.len()
        && s1
            .iter()
            .zip(s2.iter())
            .all(|(a, b)| a.cmp(b) == Ordering::Equal);
    i64::from(equal)
}

/// The `Ordering` a comparison closure returned: the tag in the word (0 = LT,
/// 1 = EQ, 2 = GT) or an `Ordering` object.
unsafe fn closure_ordering(result: *mut u8) -> Ordering {
    let word = result as usize;
    let tag = if word <= 2 {
        word
    } else {
        // SAFETY: anything else is a pointer to an `Ordering` constructor.
        unsafe { bhc_rts_alloc::object::tag(result) as usize }
    };
    match tag {
        0 => Ordering::Less,
        1 => Ordering::Equal,
        _ => Ordering::Greater,
    }
}

/// The `Ordering` tag of `o` (0 = LT, 1 = EQ, 2 = GT).
fn ordering_tag(o: Ordering) -> i64 {
    match o {
        Ordering::Less => 0,
        Ordering::Equal => 1,
        Ordering::Greater => 2,
    }
}

/// `compare` on two maps: their ascending `(key, value)` lists compared
/// lexicographically, as base's `Ord (Map k v)`. Returns the `Ordering` tag.
///
/// Values are compared with `value_cmp`, a two-argument closure returning an
/// `Ordering`, or as the scalars they are when it is null.
///
/// # Safety
///
/// As for [`bhc_map_eq`], with `value_cmp` null or a closure of two
/// arguments returning an `Ordering`.
#[no_mangle]
pub unsafe extern "C" fn bhc_map_compare(map1: *mut u8, map2: *mut u8, value_cmp: *mut u8) -> i64 {
    let empty = RtsMap::new();
    // SAFETY: the caller guarantees maps from this crate.
    let (m1, m2) = unsafe {
        (
            if map1.is_null() {
                &empty
            } else {
                &*payload::<RtsMap>(map1)
            },
            if map2.is_null() {
                &empty
            } else {
                &*payload::<RtsMap>(map2)
            },
        )
    };
    let mut left = m1.iter();
    let mut right = m2.iter();
    loop {
        let step = match (left.next(), right.next()) {
            (None, None) => return ordering_tag(Ordering::Equal),
            (None, Some(_)) => return ordering_tag(Ordering::Less),
            (Some(_), None) => return ordering_tag(Ordering::Greater),
            (Some((k1, v1)), Some((k2, v2))) => k1.cmp(k2).then_with(|| {
                if value_cmp.is_null() {
                    // SAFETY: a map's values are value words.
                    return unsafe {
                        bhc_rts_alloc::object::order_key(*v1)
                            .cmp(&bhc_rts_alloc::object::order_key(*v2))
                    };
                }
                // SAFETY: the caller guarantees a closure of two arguments.
                unsafe {
                    let code: extern "C" fn(*mut u8, *mut u8, *mut u8) -> *mut u8 =
                        std::mem::transmute(bhc_rts_alloc::object::closure_code(value_cmp));
                    closure_ordering(code(value_cmp, *v1, *v2))
                }
            }),
        };
        if step != Ordering::Equal {
            return ordering_tag(step);
        }
    }
}

/// `compare` on two sets: their ascending element lists compared
/// lexicographically. Returns the `Ordering` tag.
///
/// # Safety
///
/// As for [`bhc_set_eq`].
#[no_mangle]
pub unsafe extern "C" fn bhc_set_compare(set1: *mut u8, set2: *mut u8) -> i64 {
    let empty = RtsSet::new();
    // SAFETY: the caller guarantees sets from this crate.
    let (s1, s2) = unsafe {
        (
            if set1.is_null() {
                &empty
            } else {
                &*payload::<RtsSet>(set1)
            },
            if set2.is_null() {
                &empty
            } else {
                &*payload::<RtsSet>(set2)
            },
        )
    };
    // Lexicographic, a shorter prefix first, as `[a]`'s `compare`.
    ordering_tag(s1.iter().cmp(s2.iter()))
}

// ========================================================================
// Data.Map operations
// ========================================================================

/// Create an empty map.
#[no_mangle]
pub extern "C" fn bhc_map_empty() -> *mut u8 {
    new_object(RtsMap::new())
}

/// Create a singleton map.
#[no_mangle]
pub extern "C" fn bhc_map_singleton(key: i64, value: *mut u8) -> *mut u8 {
    let mut m = RtsMap::new();
    m.insert(Key::of(key), value);
    new_object(m)
}

/// Check if map is empty. Returns 1 if null, 0 otherwise.
///
/// # Safety
///
/// `map_ptr` must either be null or point to a live `RtsMap` previously
/// returned by one of the `bhc_map_*` constructors. The pointee must remain
/// valid and not be mutated concurrently for the duration of the call.
#[no_mangle]
pub unsafe extern "C" fn bhc_map_null(map_ptr: *mut u8) -> i64 {
    if map_ptr.is_null() {
        return 1;
    }
    let m = &*payload::<RtsMap>(map_ptr);
    if m.is_empty() {
        1
    } else {
        0
    }
}

/// Get the size of a map.
///
/// # Safety
///
/// `map_ptr` must either be null or point to a live `RtsMap` previously
/// returned by one of the `bhc_map_*` constructors. The pointee must remain
/// valid and not be mutated concurrently for the duration of the call.
#[no_mangle]
pub unsafe extern "C" fn bhc_map_size(map_ptr: *mut u8) -> i64 {
    if map_ptr.is_null() {
        return 0;
    }
    let m = &*payload::<RtsMap>(map_ptr);
    m.len() as i64
}

/// Check if a key is a member of the map. Returns 1 if member, 0 otherwise.
///
/// # Safety
///
/// `map_ptr` must either be null or point to a live `RtsMap` previously
/// returned by one of the `bhc_map_*` constructors. The pointee must remain
/// valid and not be mutated concurrently for the duration of the call.
#[no_mangle]
pub unsafe extern "C" fn bhc_map_member(key: i64, map_ptr: *mut u8) -> i64 {
    if map_ptr.is_null() {
        return 0;
    }
    let m = &*payload::<RtsMap>(map_ptr);
    if m.contains_key(&Key::of(key)) {
        1
    } else {
        0
    }
}

/// Lookup a key in the map. Returns the value pointer or null if not found.
/// The caller must wrap in Just/Nothing.
///
/// # Safety
///
/// `map_ptr` must either be null or point to a live `RtsMap` previously
/// returned by one of the `bhc_map_*` constructors. The pointee must remain
/// valid and not be mutated concurrently for the duration of the call. The
/// returned value pointer is borrowed from the map and is only valid while the
/// map remains live.
#[no_mangle]
pub unsafe extern "C" fn bhc_map_lookup(key: i64, map_ptr: *mut u8) -> *mut u8 {
    if map_ptr.is_null() {
        return ptr::null_mut();
    }
    let m = &*payload::<RtsMap>(map_ptr);
    match m.get(&Key::of(key)) {
        Some(&v) => v,
        None => ptr::null_mut(),
    }
}

/// Find with default: return the value for key, or default if not found.
///
/// # Safety
///
/// `map_ptr` must either be null or point to a live `RtsMap` previously
/// returned by one of the `bhc_map_*` constructors. The pointee must remain
/// valid and not be mutated concurrently for the duration of the call. The
/// `default` pointer is returned unchanged when the key is absent.
#[no_mangle]
pub unsafe extern "C" fn bhc_map_find_with_default(
    default: *mut u8,
    key: i64,
    map_ptr: *mut u8,
) -> *mut u8 {
    if map_ptr.is_null() {
        return default;
    }
    let m = &*payload::<RtsMap>(map_ptr);
    match m.get(&Key::of(key)) {
        Some(&v) => v,
        None => default,
    }
}

/// Insert a key-value pair into the map. Returns a new map (COW).
///
/// # Safety
///
/// `map_ptr` must either be null or point to a live `RtsMap` previously
/// returned by one of the `bhc_map_*` constructors. The pointee must remain
/// valid and not be mutated concurrently for the duration of the call; it is
/// cloned rather than mutated, so the input map is left intact.
#[no_mangle]
pub unsafe extern "C" fn bhc_map_insert(key: i64, value: *mut u8, map_ptr: *mut u8) -> *mut u8 {
    let mut m = if map_ptr.is_null() {
        RtsMap::new()
    } else {
        (*payload::<RtsMap>(map_ptr)).clone()
    };
    m.insert(Key::of(key), value);
    new_object(m)
}

/// Delete a key from the map. Returns a new map (COW).
///
/// # Safety
///
/// `map_ptr` must either be null or point to a live `RtsMap` previously
/// returned by one of the `bhc_map_*` constructors. The pointee must remain
/// valid and not be mutated concurrently for the duration of the call; it is
/// cloned rather than mutated, so the input map is left intact.
#[no_mangle]
pub unsafe extern "C" fn bhc_map_delete(key: i64, map_ptr: *mut u8) -> *mut u8 {
    if map_ptr.is_null() {
        return bhc_map_empty();
    }
    let mut m = (*payload::<RtsMap>(map_ptr)).clone();
    m.remove(&Key::of(key));
    new_object(m)
}

/// Union of two maps (left-biased). Returns a new map.
///
/// # Safety
///
/// `map1` and `map2` must each be either null or point to a live `RtsMap`
/// previously returned by one of the `bhc_map_*` constructors. Both pointees
/// must remain valid and not be mutated concurrently for the duration of the
/// call; they are read/cloned, not mutated.
#[no_mangle]
pub unsafe extern "C" fn bhc_map_union(map1: *mut u8, map2: *mut u8) -> *mut u8 {
    let mut result = if map1.is_null() {
        RtsMap::new()
    } else {
        (*payload::<RtsMap>(map1)).clone()
    };
    if !map2.is_null() {
        let m2 = &*payload::<RtsMap>(map2);
        for (k, &v) in m2.iter() {
            if !result.contains_key(k) {
                result.insert(k.clone(), v);
            }
        }
    }
    new_object(result)
}

/// Intersection of two maps (left-biased). Returns a new map.
///
/// # Safety
///
/// `map1` and `map2` must each be either null or point to a live `RtsMap`
/// previously returned by one of the `bhc_map_*` constructors. Both pointees
/// must remain valid and not be mutated concurrently for the duration of the
/// call; they are read/cloned, not mutated.
#[no_mangle]
pub unsafe extern "C" fn bhc_map_intersection(map1: *mut u8, map2: *mut u8) -> *mut u8 {
    if map1.is_null() || map2.is_null() {
        return bhc_map_empty();
    }
    let m1 = &*payload::<RtsMap>(map1);
    let m2 = &*payload::<RtsMap>(map2);
    let result: RtsMap = m1
        .iter()
        .filter(|(k, _)| m2.contains_key(k))
        .map(|(k, &v)| (k.clone(), v))
        .collect();
    new_object(result)
}

/// Difference of two maps. Returns a new map with keys in m1 but not m2.
///
/// # Safety
///
/// `map1` and `map2` must each be either null or point to a live `RtsMap`
/// previously returned by one of the `bhc_map_*` constructors. Both pointees
/// must remain valid and not be mutated concurrently for the duration of the
/// call; they are read/cloned, not mutated.
#[no_mangle]
pub unsafe extern "C" fn bhc_map_difference(map1: *mut u8, map2: *mut u8) -> *mut u8 {
    if map1.is_null() {
        return bhc_map_empty();
    }
    if map2.is_null() {
        return new_object((*payload::<RtsMap>(map1)).clone());
    }
    let m1 = &*payload::<RtsMap>(map1);
    let m2 = &*payload::<RtsMap>(map2);
    let result: RtsMap = m1
        .iter()
        .filter(|(k, _)| !m2.contains_key(k))
        .map(|(k, &v)| (k.clone(), v))
        .collect();
    new_object(result)
}

/// Get the keys of a map as a count + array.
/// Returns the number of keys. Writes key array to `out_keys` if non-null.
///
/// # Safety
///
/// `map_ptr` must either be null or point to a live `RtsMap` previously
/// returned by one of the `bhc_map_*` constructors. The pointee must remain
/// valid and not be mutated concurrently for the duration of the call.
#[no_mangle]
pub unsafe extern "C" fn bhc_map_keys_count(map_ptr: *mut u8) -> i64 {
    if map_ptr.is_null() {
        return 0;
    }
    let m = &*payload::<RtsMap>(map_ptr);
    m.len() as i64
}

/// Get a key at index from the map (for iteration).
///
/// # Safety
///
/// `map_ptr` must either be null or point to a live `RtsMap` previously
/// returned by one of the `bhc_map_*` constructors. The pointee must remain
/// valid and not be mutated concurrently for the duration of the call.
/// Out-of-range `index` values yield 0 rather than reading out of bounds.
#[no_mangle]
pub unsafe extern "C" fn bhc_map_key_at(map_ptr: *mut u8, index: i64) -> i64 {
    if map_ptr.is_null() {
        return 0;
    }
    let m = &*payload::<RtsMap>(map_ptr);
    m.keys().nth(index as usize).map(|k| k.raw).unwrap_or(0)
}

/// Get a value at index from the map (for iteration).
///
/// # Safety
///
/// `map_ptr` must either be null or point to a live `RtsMap` previously
/// returned by one of the `bhc_map_*` constructors. The pointee must remain
/// valid and not be mutated concurrently for the duration of the call.
/// Out-of-range `index` values yield null. The returned value pointer is
/// borrowed from the map and is only valid while the map remains live.
#[no_mangle]
pub unsafe extern "C" fn bhc_map_value_at(map_ptr: *mut u8, index: i64) -> *mut u8 {
    if map_ptr.is_null() {
        return ptr::null_mut();
    }
    let m = &*payload::<RtsMap>(map_ptr);
    m.values()
        .nth(index as usize)
        .copied()
        .unwrap_or(ptr::null_mut())
}

/// Check if map1 is a submap of map2.
///
/// # Safety
///
/// `map1` and `map2` must each be either null or point to a live `RtsMap`
/// previously returned by one of the `bhc_map_*` constructors. Both pointees
/// must remain valid and not be mutated concurrently for the duration of the
/// call.
#[no_mangle]
pub unsafe extern "C" fn bhc_map_is_submap_of(map1: *mut u8, map2: *mut u8) -> i64 {
    if map1.is_null() {
        return 1;
    }
    if map2.is_null() {
        return 0;
    }
    let m1 = &*payload::<RtsMap>(map1);
    let m2 = &*payload::<RtsMap>(map2);
    if m1.keys().all(|k| m2.contains_key(k)) {
        1
    } else {
        0
    }
}

// ========================================================================
// Data.Set operations
// ========================================================================

/// Create an empty set.
#[no_mangle]
pub extern "C" fn bhc_set_empty() -> *mut u8 {
    new_object(RtsSet::new())
}

/// Create a singleton set.
#[no_mangle]
pub extern "C" fn bhc_set_singleton(value: i64) -> *mut u8 {
    let mut s = RtsSet::new();
    s.insert(Key::of(value));
    new_object(s)
}

/// Check if set is empty.
///
/// # Safety
///
/// `set_ptr` must either be null or point to a live `RtsSet` previously
/// returned by one of the `bhc_set_*` constructors. The pointee must remain
/// valid and not be mutated concurrently for the duration of the call.
#[no_mangle]
pub unsafe extern "C" fn bhc_set_null(set_ptr: *mut u8) -> i64 {
    if set_ptr.is_null() {
        return 1;
    }
    let s = &*payload::<RtsSet>(set_ptr);
    if s.is_empty() {
        1
    } else {
        0
    }
}

/// Get the size of a set.
///
/// # Safety
///
/// `set_ptr` must either be null or point to a live `RtsSet` previously
/// returned by one of the `bhc_set_*` constructors. The pointee must remain
/// valid and not be mutated concurrently for the duration of the call.
#[no_mangle]
pub unsafe extern "C" fn bhc_set_size(set_ptr: *mut u8) -> i64 {
    if set_ptr.is_null() {
        return 0;
    }
    let s = &*payload::<RtsSet>(set_ptr);
    s.len() as i64
}

/// Check if a value is a member of the set.
///
/// # Safety
///
/// `set_ptr` must either be null or point to a live `RtsSet` previously
/// returned by one of the `bhc_set_*` constructors. The pointee must remain
/// valid and not be mutated concurrently for the duration of the call.
#[no_mangle]
pub unsafe extern "C" fn bhc_set_member(value: i64, set_ptr: *mut u8) -> i64 {
    if set_ptr.is_null() {
        return 0;
    }
    let s = &*payload::<RtsSet>(set_ptr);
    if s.contains(&Key::of(value)) {
        1
    } else {
        0
    }
}

/// Insert a value into the set. Returns a new set (COW).
///
/// # Safety
///
/// `set_ptr` must either be null or point to a live `RtsSet` previously
/// returned by one of the `bhc_set_*` constructors. The pointee must remain
/// valid and not be mutated concurrently for the duration of the call; it is
/// cloned rather than mutated, so the input set is left intact.
#[no_mangle]
pub unsafe extern "C" fn bhc_set_insert(value: i64, set_ptr: *mut u8) -> *mut u8 {
    let mut s = if set_ptr.is_null() {
        RtsSet::new()
    } else {
        (*payload::<RtsSet>(set_ptr)).clone()
    };
    s.insert(Key::of(value));
    new_object(s)
}

/// Delete a value from the set. Returns a new set (COW).
///
/// # Safety
///
/// `set_ptr` must either be null or point to a live `RtsSet` previously
/// returned by one of the `bhc_set_*` constructors. The pointee must remain
/// valid and not be mutated concurrently for the duration of the call; it is
/// cloned rather than mutated, so the input set is left intact.
#[no_mangle]
pub unsafe extern "C" fn bhc_set_delete(value: i64, set_ptr: *mut u8) -> *mut u8 {
    if set_ptr.is_null() {
        return bhc_set_empty();
    }
    let mut s = (*payload::<RtsSet>(set_ptr)).clone();
    s.remove(&Key::of(value));
    new_object(s)
}

/// Union of two sets. Returns a new set.
///
/// # Safety
///
/// `set1` and `set2` must each be either null or point to a live `RtsSet`
/// previously returned by one of the `bhc_set_*` constructors. Both pointees
/// must remain valid and not be mutated concurrently for the duration of the
/// call; they are read/cloned, not mutated.
#[no_mangle]
pub unsafe extern "C" fn bhc_set_union(set1: *mut u8, set2: *mut u8) -> *mut u8 {
    let s1 = if set1.is_null() {
        RtsSet::new()
    } else {
        (*payload::<RtsSet>(set1)).clone()
    };
    let empty = RtsSet::new();
    let s2 = if set2.is_null() {
        &empty
    } else {
        &*payload::<RtsSet>(set2)
    };
    let result: RtsSet = s1.union(s2).cloned().collect();
    new_object(result)
}

/// Intersection of two sets. Returns a new set.
///
/// # Safety
///
/// `set1` and `set2` must each be either null or point to a live `RtsSet`
/// previously returned by one of the `bhc_set_*` constructors. Both pointees
/// must remain valid and not be mutated concurrently for the duration of the
/// call; they are read/cloned, not mutated.
#[no_mangle]
pub unsafe extern "C" fn bhc_set_intersection(set1: *mut u8, set2: *mut u8) -> *mut u8 {
    if set1.is_null() || set2.is_null() {
        return bhc_set_empty();
    }
    let s1 = &*payload::<RtsSet>(set1);
    let s2 = &*payload::<RtsSet>(set2);
    let result: RtsSet = s1.intersection(s2).cloned().collect();
    new_object(result)
}

/// Difference of two sets. Returns a new set.
///
/// # Safety
///
/// `set1` and `set2` must each be either null or point to a live `RtsSet`
/// previously returned by one of the `bhc_set_*` constructors. Both pointees
/// must remain valid and not be mutated concurrently for the duration of the
/// call; they are read/cloned, not mutated.
#[no_mangle]
pub unsafe extern "C" fn bhc_set_difference(set1: *mut u8, set2: *mut u8) -> *mut u8 {
    if set1.is_null() {
        return bhc_set_empty();
    }
    if set2.is_null() {
        return new_object((*payload::<RtsSet>(set1)).clone());
    }
    let s1 = &*payload::<RtsSet>(set1);
    let s2 = &*payload::<RtsSet>(set2);
    let result: RtsSet = s1.difference(s2).cloned().collect();
    new_object(result)
}

/// Check if set1 is a subset of set2.
///
/// # Safety
///
/// `set1` and `set2` must each be either null or point to a live `RtsSet`
/// previously returned by one of the `bhc_set_*` constructors. Both pointees
/// must remain valid and not be mutated concurrently for the duration of the
/// call.
#[no_mangle]
pub unsafe extern "C" fn bhc_set_is_subset_of(set1: *mut u8, set2: *mut u8) -> i64 {
    if set1.is_null() {
        return 1;
    }
    if set2.is_null() {
        return 0;
    }
    let s1 = &*payload::<RtsSet>(set1);
    let s2 = &*payload::<RtsSet>(set2);
    if s1.is_subset(s2) {
        1
    } else {
        0
    }
}

/// Check if set1 is a proper subset of set2.
///
/// # Safety
///
/// `set1` and `set2` must each be either null or point to a live `RtsSet`
/// previously returned by one of the `bhc_set_*` constructors. Both pointees
/// must remain valid and not be mutated concurrently for the duration of the
/// call.
#[no_mangle]
pub unsafe extern "C" fn bhc_set_is_proper_subset_of(set1: *mut u8, set2: *mut u8) -> i64 {
    if set1.is_null() {
        return if set2.is_null() { 0 } else { 1 };
    }
    if set2.is_null() {
        return 0;
    }
    let s1 = &*payload::<RtsSet>(set1);
    let s2 = &*payload::<RtsSet>(set2);
    if s1.is_subset(s2) && s1.len() < s2.len() {
        1
    } else {
        0
    }
}

/// Get count of elements in set (for iteration).
///
/// # Safety
///
/// `set_ptr` must either be null or point to a live `RtsSet` previously
/// returned by one of the `bhc_set_*` constructors. The pointee must remain
/// valid and not be mutated concurrently for the duration of the call.
#[no_mangle]
pub unsafe extern "C" fn bhc_set_elem_count(set_ptr: *mut u8) -> i64 {
    if set_ptr.is_null() {
        return 0;
    }
    let s = &*payload::<RtsSet>(set_ptr);
    s.len() as i64
}

/// Get element at index from the set (for iteration).
///
/// # Safety
///
/// `set_ptr` must either be null or point to a live `RtsSet` previously
/// returned by one of the `bhc_set_*` constructors. The pointee must remain
/// valid and not be mutated concurrently for the duration of the call.
/// Out-of-range `index` values yield 0 rather than reading out of bounds.
#[no_mangle]
pub unsafe extern "C" fn bhc_set_elem_at(set_ptr: *mut u8, index: i64) -> i64 {
    if set_ptr.is_null() {
        return 0;
    }
    let s = &*payload::<RtsSet>(set_ptr);
    s.iter().nth(index as usize).map(|k| k.raw).unwrap_or(0)
}

/// The map's entries as an ascending `[(k, v)]` cons list of pairs
/// (`[i64 tag=0, ptr fst, ptr snd]`). `show` of a Map reaches this through
/// its descriptor, so the RTS needs no link-time dependency on this crate.
///
/// # Safety
///
/// `map_ptr` must either be null or point to a live `RtsMap` previously
/// returned by one of the `bhc_map_*` constructors.
#[no_mangle]
pub unsafe extern "C" fn bhc_map_to_assoc_list(map_ptr: *mut u8) -> *mut u8 {
    let mut list = seq_nil();
    if map_ptr.is_null() {
        return list;
    }
    let m = &*payload::<RtsMap>(map_ptr);
    for (k, v) in m.iter_rev() {
        let pair =
            bhc_rts_alloc::object::alloc_con(bhc_rts_alloc::object::TUPLE, &[k.raw as *mut u8, *v]);
        list = seq_cons_cell(pair, list);
    }
    list
}

/// The set's elements as an ascending cons list.
///
/// # Safety
///
/// `set_ptr` must either be null or point to a live `RtsSet` previously
/// returned by one of the `bhc_set_*` constructors.
#[no_mangle]
pub unsafe extern "C" fn bhc_set_to_list(set_ptr: *mut u8) -> *mut u8 {
    let mut list = seq_nil();
    if set_ptr.is_null() {
        return list;
    }
    let s = &*payload::<RtsSet>(set_ptr);
    for k in s.iter_rev() {
        list = seq_cons_cell(k.raw as *mut u8, list);
    }
    list
}

/// Find the minimum element of a set. Returns 0 if empty.
///
/// # Safety
///
/// `set_ptr` must either be null or point to a live `RtsSet` previously
/// returned by one of the `bhc_set_*` constructors. The pointee must remain
/// valid and not be mutated concurrently for the duration of the call.
#[no_mangle]
pub unsafe extern "C" fn bhc_set_find_min(set_ptr: *mut u8) -> i64 {
    if set_ptr.is_null() {
        return 0;
    }
    let s = &*payload::<RtsSet>(set_ptr);
    s.iter().next().map(|k| k.raw).unwrap_or(0)
}

/// Find the maximum element of a set. Returns 0 if empty.
///
/// # Safety
///
/// `set_ptr` must either be null or point to a live `RtsSet` previously
/// returned by one of the `bhc_set_*` constructors. The pointee must remain
/// valid and not be mutated concurrently for the duration of the call.
#[no_mangle]
pub unsafe extern "C" fn bhc_set_find_max(set_ptr: *mut u8) -> i64 {
    if set_ptr.is_null() {
        return 0;
    }
    let s = &*payload::<RtsSet>(set_ptr);
    s.last().map(|k| k.raw).unwrap_or(0)
}

/// Delete the minimum element. Returns a new set.
///
/// # Safety
///
/// `set_ptr` must either be null or point to a live `RtsSet` previously
/// returned by one of the `bhc_set_*` constructors. The pointee must remain
/// valid and not be mutated concurrently for the duration of the call; it is
/// cloned rather than mutated, so the input set is left intact.
#[no_mangle]
pub unsafe extern "C" fn bhc_set_delete_min(set_ptr: *mut u8) -> *mut u8 {
    if set_ptr.is_null() {
        return bhc_set_empty();
    }
    let mut s = (*payload::<RtsSet>(set_ptr)).clone();
    s.pop_first();
    new_object(s)
}

/// Delete the maximum element. Returns a new set.
///
/// # Safety
///
/// `set_ptr` must either be null or point to a live `RtsSet` previously
/// returned by one of the `bhc_set_*` constructors. The pointee must remain
/// valid and not be mutated concurrently for the duration of the call; it is
/// cloned rather than mutated, so the input set is left intact.
#[no_mangle]
pub unsafe extern "C" fn bhc_set_delete_max(set_ptr: *mut u8) -> *mut u8 {
    if set_ptr.is_null() {
        return bhc_set_empty();
    }
    let mut s = (*payload::<RtsSet>(set_ptr)).clone();
    s.pop_last();
    new_object(s)
}

// ========================================================================
// Data.IntMap operations (identical to Map since Map also uses i64 keys)
// ========================================================================

/// Create an empty IntMap.
#[no_mangle]
pub extern "C" fn bhc_intmap_empty() -> *mut u8 {
    bhc_map_empty()
}

/// Create a singleton IntMap.
#[no_mangle]
pub extern "C" fn bhc_intmap_singleton(key: i64, value: *mut u8) -> *mut u8 {
    bhc_map_singleton(key, value)
}

/// Check if IntMap is empty.
///
/// # Safety
///
/// `map_ptr` must either be null or point to a live `RtsMap` previously
/// returned by one of the `bhc_intmap_*`/`bhc_map_*` constructors and must
/// remain valid for the duration of the call.
#[no_mangle]
pub unsafe extern "C" fn bhc_intmap_null(map_ptr: *mut u8) -> i64 {
    bhc_map_null(map_ptr)
}

/// Get IntMap size.
///
/// # Safety
///
/// `map_ptr` must either be null or point to a live `RtsMap` previously
/// returned by one of the `bhc_intmap_*`/`bhc_map_*` constructors and must
/// remain valid for the duration of the call.
#[no_mangle]
pub unsafe extern "C" fn bhc_intmap_size(map_ptr: *mut u8) -> i64 {
    bhc_map_size(map_ptr)
}

/// Check IntMap membership.
///
/// # Safety
///
/// `map_ptr` must either be null or point to a live `RtsMap` previously
/// returned by one of the `bhc_intmap_*`/`bhc_map_*` constructors and must
/// remain valid for the duration of the call.
#[no_mangle]
pub unsafe extern "C" fn bhc_intmap_member(key: i64, map_ptr: *mut u8) -> i64 {
    bhc_map_member(key, map_ptr)
}

/// IntMap lookup.
///
/// # Safety
///
/// `map_ptr` must either be null or point to a live `RtsMap` previously
/// returned by one of the `bhc_intmap_*`/`bhc_map_*` constructors and must
/// remain valid for the duration of the call. The returned value pointer is
/// borrowed from the map and is only valid while the map remains live.
#[no_mangle]
pub unsafe extern "C" fn bhc_intmap_lookup(key: i64, map_ptr: *mut u8) -> *mut u8 {
    bhc_map_lookup(key, map_ptr)
}

/// IntMap findWithDefault.
///
/// # Safety
///
/// `map_ptr` must either be null or point to a live `RtsMap` previously
/// returned by one of the `bhc_intmap_*`/`bhc_map_*` constructors and must
/// remain valid for the duration of the call. The `default` pointer is
/// returned unchanged when the key is absent.
#[no_mangle]
pub unsafe extern "C" fn bhc_intmap_find_with_default(
    default: *mut u8,
    key: i64,
    map_ptr: *mut u8,
) -> *mut u8 {
    bhc_map_find_with_default(default, key, map_ptr)
}

/// IntMap insert.
///
/// # Safety
///
/// `map_ptr` must either be null or point to a live `RtsMap` previously
/// returned by one of the `bhc_intmap_*`/`bhc_map_*` constructors and must
/// remain valid for the duration of the call. The input map is cloned, not
/// mutated.
#[no_mangle]
pub unsafe extern "C" fn bhc_intmap_insert(key: i64, value: *mut u8, map_ptr: *mut u8) -> *mut u8 {
    bhc_map_insert(key, value, map_ptr)
}

/// IntMap delete.
///
/// # Safety
///
/// `map_ptr` must either be null or point to a live `RtsMap` previously
/// returned by one of the `bhc_intmap_*`/`bhc_map_*` constructors and must
/// remain valid for the duration of the call. The input map is cloned, not
/// mutated.
#[no_mangle]
pub unsafe extern "C" fn bhc_intmap_delete(key: i64, map_ptr: *mut u8) -> *mut u8 {
    bhc_map_delete(key, map_ptr)
}

/// IntMap union.
///
/// # Safety
///
/// `map1` and `map2` must each be either null or point to a live `RtsMap`
/// previously returned by one of the `bhc_intmap_*`/`bhc_map_*` constructors
/// and must remain valid for the duration of the call.
#[no_mangle]
pub unsafe extern "C" fn bhc_intmap_union(map1: *mut u8, map2: *mut u8) -> *mut u8 {
    bhc_map_union(map1, map2)
}

/// IntMap intersection.
///
/// # Safety
///
/// `map1` and `map2` must each be either null or point to a live `RtsMap`
/// previously returned by one of the `bhc_intmap_*`/`bhc_map_*` constructors
/// and must remain valid for the duration of the call.
#[no_mangle]
pub unsafe extern "C" fn bhc_intmap_intersection(map1: *mut u8, map2: *mut u8) -> *mut u8 {
    bhc_map_intersection(map1, map2)
}

/// IntMap difference.
///
/// # Safety
///
/// `map1` and `map2` must each be either null or point to a live `RtsMap`
/// previously returned by one of the `bhc_intmap_*`/`bhc_map_*` constructors
/// and must remain valid for the duration of the call.
#[no_mangle]
pub unsafe extern "C" fn bhc_intmap_difference(map1: *mut u8, map2: *mut u8) -> *mut u8 {
    bhc_map_difference(map1, map2)
}

/// IntMap keys count.
///
/// # Safety
///
/// `map_ptr` must either be null or point to a live `RtsMap` previously
/// returned by one of the `bhc_intmap_*`/`bhc_map_*` constructors and must
/// remain valid for the duration of the call.
#[no_mangle]
pub unsafe extern "C" fn bhc_intmap_keys_count(map_ptr: *mut u8) -> i64 {
    bhc_map_keys_count(map_ptr)
}

/// IntMap key at index.
///
/// # Safety
///
/// `map_ptr` must either be null or point to a live `RtsMap` previously
/// returned by one of the `bhc_intmap_*`/`bhc_map_*` constructors and must
/// remain valid for the duration of the call.
#[no_mangle]
pub unsafe extern "C" fn bhc_intmap_key_at(map_ptr: *mut u8, index: i64) -> i64 {
    bhc_map_key_at(map_ptr, index)
}

/// IntMap value at index.
///
/// # Safety
///
/// `map_ptr` must either be null or point to a live `RtsMap` previously
/// returned by one of the `bhc_intmap_*`/`bhc_map_*` constructors and must
/// remain valid for the duration of the call. The returned value pointer is
/// borrowed from the map and is only valid while the map remains live.
#[no_mangle]
pub unsafe extern "C" fn bhc_intmap_value_at(map_ptr: *mut u8, index: i64) -> *mut u8 {
    bhc_map_value_at(map_ptr, index)
}

// ========================================================================
// Data.IntSet operations (identical to Set)
// ========================================================================

/// Create an empty IntSet.
#[no_mangle]
pub extern "C" fn bhc_intset_empty() -> *mut u8 {
    bhc_set_empty()
}

/// Create a singleton IntSet.
#[no_mangle]
pub extern "C" fn bhc_intset_singleton(value: i64) -> *mut u8 {
    bhc_set_singleton(value)
}

/// Check if IntSet is empty.
///
/// # Safety
///
/// `set_ptr` must either be null or point to a live `RtsSet` previously
/// returned by one of the `bhc_intset_*`/`bhc_set_*` constructors and must
/// remain valid for the duration of the call.
#[no_mangle]
pub unsafe extern "C" fn bhc_intset_null(set_ptr: *mut u8) -> i64 {
    bhc_set_null(set_ptr)
}

/// Get IntSet size.
///
/// # Safety
///
/// `set_ptr` must either be null or point to a live `RtsSet` previously
/// returned by one of the `bhc_intset_*`/`bhc_set_*` constructors and must
/// remain valid for the duration of the call.
#[no_mangle]
pub unsafe extern "C" fn bhc_intset_size(set_ptr: *mut u8) -> i64 {
    bhc_set_size(set_ptr)
}

/// Check IntSet membership.
///
/// # Safety
///
/// `set_ptr` must either be null or point to a live `RtsSet` previously
/// returned by one of the `bhc_intset_*`/`bhc_set_*` constructors and must
/// remain valid for the duration of the call.
#[no_mangle]
pub unsafe extern "C" fn bhc_intset_member(value: i64, set_ptr: *mut u8) -> i64 {
    bhc_set_member(value, set_ptr)
}

/// IntSet insert.
///
/// # Safety
///
/// `set_ptr` must either be null or point to a live `RtsSet` previously
/// returned by one of the `bhc_intset_*`/`bhc_set_*` constructors and must
/// remain valid for the duration of the call. The input set is cloned, not
/// mutated.
#[no_mangle]
pub unsafe extern "C" fn bhc_intset_insert(value: i64, set_ptr: *mut u8) -> *mut u8 {
    bhc_set_insert(value, set_ptr)
}

/// IntSet delete.
///
/// # Safety
///
/// `set_ptr` must either be null or point to a live `RtsSet` previously
/// returned by one of the `bhc_intset_*`/`bhc_set_*` constructors and must
/// remain valid for the duration of the call. The input set is cloned, not
/// mutated.
#[no_mangle]
pub unsafe extern "C" fn bhc_intset_delete(value: i64, set_ptr: *mut u8) -> *mut u8 {
    bhc_set_delete(value, set_ptr)
}

/// IntSet union.
///
/// # Safety
///
/// `set1` and `set2` must each be either null or point to a live `RtsSet`
/// previously returned by one of the `bhc_intset_*`/`bhc_set_*` constructors
/// and must remain valid for the duration of the call.
#[no_mangle]
pub unsafe extern "C" fn bhc_intset_union(set1: *mut u8, set2: *mut u8) -> *mut u8 {
    bhc_set_union(set1, set2)
}

/// IntSet intersection.
///
/// # Safety
///
/// `set1` and `set2` must each be either null or point to a live `RtsSet`
/// previously returned by one of the `bhc_intset_*`/`bhc_set_*` constructors
/// and must remain valid for the duration of the call.
#[no_mangle]
pub unsafe extern "C" fn bhc_intset_intersection(set1: *mut u8, set2: *mut u8) -> *mut u8 {
    bhc_set_intersection(set1, set2)
}

/// IntSet difference.
///
/// # Safety
///
/// `set1` and `set2` must each be either null or point to a live `RtsSet`
/// previously returned by one of the `bhc_intset_*`/`bhc_set_*` constructors
/// and must remain valid for the duration of the call.
#[no_mangle]
pub unsafe extern "C" fn bhc_intset_difference(set1: *mut u8, set2: *mut u8) -> *mut u8 {
    bhc_set_difference(set1, set2)
}

/// IntSet isSubsetOf.
///
/// # Safety
///
/// `set1` and `set2` must each be either null or point to a live `RtsSet`
/// previously returned by one of the `bhc_intset_*`/`bhc_set_*` constructors
/// and must remain valid for the duration of the call.
#[no_mangle]
pub unsafe extern "C" fn bhc_intset_is_subset_of(set1: *mut u8, set2: *mut u8) -> i64 {
    bhc_set_is_subset_of(set1, set2)
}

/// IntSet element count.
///
/// # Safety
///
/// `set_ptr` must either be null or point to a live `RtsSet` previously
/// returned by one of the `bhc_intset_*`/`bhc_set_*` constructors and must
/// remain valid for the duration of the call.
#[no_mangle]
pub unsafe extern "C" fn bhc_intset_elem_count(set_ptr: *mut u8) -> i64 {
    bhc_set_elem_count(set_ptr)
}

/// IntSet element at index.
///
/// # Safety
///
/// `set_ptr` must either be null or point to a live `RtsSet` previously
/// returned by one of the `bhc_intset_*`/`bhc_set_*` constructors and must
/// remain valid for the duration of the call.
#[no_mangle]
pub unsafe extern "C" fn bhc_intset_elem_at(set_ptr: *mut u8, index: i64) -> i64 {
    bhc_set_elem_at(set_ptr, index)
}

// ========================================================================
// Data.Sequence operations (cons-list-backed)
// ========================================================================
//
// A Seq is represented as an ordinary bhc cons list: nil is `[i64 tag=0]` and
// cons is `[i64 tag=1, ptr head, ptr tail]` (24 bytes) — the SAME layout as
// `[a]`. pandoc's Builder types (`Inlines`/`Blocks` = `Many (Seq a)`) reach
// their elements through the GENERIC `Foldable`/`toList`, which walks a cons
// list; an earlier opaque `Vec`-backed Seq could not be consumed that way and
// crashed (see the `foldable_to_list` fixture). Keeping a Seq list-shaped makes
// every Seq-specific primop and every generic Foldable/list use agree on one
// representation, so `fromList`/`toList` are the identity and a Seq flows
// wherever a list is expected.

/// Allocate a nil cons cell `[i64 tag=0]` (24 bytes, matching the cons layout).
fn seq_nil() -> *mut u8 {
    // A nil the size of a cons cell, as it has always been allocated here.
    // SAFETY: the two padding words are never read.
    unsafe {
        bhc_rts_alloc::object::alloc_con(
            bhc_rts_alloc::object::NIL,
            &[std::ptr::null_mut(), std::ptr::null_mut()],
        )
    }
}

/// Allocate a cons cell `[i64 tag=1, ptr head, ptr tail]` (24 bytes).
fn seq_cons_cell(head: *mut u8, tail: *mut u8) -> *mut u8 {
    // SAFETY: forwarded to the caller.
    unsafe { bhc_rts_alloc::object::cons(head, tail) }
}

/// Walk a Seq (cons list) into a Vec of its element pointers.
///
/// # Safety
/// `seq_ptr` must be null or a valid bhc cons list (tag 0 nil / tag 1 cons).
unsafe fn seq_to_vec(seq_ptr: *mut u8) -> Vec<*mut u8> {
    let mut v = Vec::new();
    let mut cur = seq_ptr;
    while !cur.is_null() && bhc_rts_alloc::object::tag(cur) != 0 {
        v.push(bhc_rts_alloc::object::field(cur, 0));
        cur = bhc_rts_alloc::object::field(cur, 1);
    }
    v
}

/// Build a Seq (cons list) from a slice of element pointers.
fn vec_to_seq(v: &[*mut u8]) -> *mut u8 {
    let mut acc = seq_nil();
    for &e in v.iter().rev() {
        acc = seq_cons_cell(e, acc);
    }
    acc
}

/// Walk to the element at `idx` (borrowed), or null if out of range.
///
/// # Safety
/// `seq_ptr` must be null or a valid bhc cons list.
unsafe fn seq_nth(seq_ptr: *mut u8, idx: i64) -> *mut u8 {
    if idx < 0 {
        return ptr::null_mut();
    }
    let mut cur = seq_ptr;
    let mut i = idx;
    while !cur.is_null() && bhc_rts_alloc::object::tag(cur) != 0 {
        if i == 0 {
            return bhc_rts_alloc::object::field(cur, 0);
        }
        i -= 1;
        cur = bhc_rts_alloc::object::field(cur, 1);
    }
    ptr::null_mut()
}

/// Create an empty sequence.
#[no_mangle]
pub extern "C" fn bhc_seq_empty() -> *mut u8 {
    seq_nil()
}

/// Create a singleton sequence.
#[no_mangle]
pub extern "C" fn bhc_seq_singleton(elem: *mut u8) -> *mut u8 {
    seq_cons_cell(elem, seq_nil())
}

/// Check if sequence is empty. Returns 1 if empty, 0 otherwise.
///
/// # Safety
/// `seq_ptr` must be null or a valid bhc cons list, valid for the call.
#[no_mangle]
pub unsafe extern "C" fn bhc_seq_null(seq_ptr: *mut u8) -> i64 {
    if seq_ptr.is_null() || bhc_rts_alloc::object::tag(seq_ptr) == 0 {
        1
    } else {
        0
    }
}

/// Get the length of a sequence.
///
/// # Safety
/// `seq_ptr` must be null or a valid bhc cons list, valid for the call.
#[no_mangle]
pub unsafe extern "C" fn bhc_seq_length(seq_ptr: *mut u8) -> i64 {
    let mut n = 0i64;
    let mut cur = seq_ptr;
    while !cur.is_null() && bhc_rts_alloc::object::tag(cur) != 0 {
        n += 1;
        cur = bhc_rts_alloc::object::field(cur, 1);
    }
    n
}

/// Index into a sequence; out-of-range yields null.
///
/// # Safety
/// `seq_ptr` must be null or a valid bhc cons list, valid for the call. The
/// returned pointer is borrowed from the sequence.
#[no_mangle]
pub unsafe extern "C" fn bhc_seq_index(seq_ptr: *mut u8, idx: i64) -> *mut u8 {
    seq_nth(seq_ptr, idx)
}

/// Lookup by index, returning null if out-of-bounds (for Maybe wrapping).
///
/// # Safety
/// `seq_ptr` must be null or a valid bhc cons list, valid for the call. The
/// returned pointer is borrowed from the sequence.
#[no_mangle]
pub unsafe extern "C" fn bhc_seq_lookup(idx: i64, seq_ptr: *mut u8) -> *mut u8 {
    seq_nth(seq_ptr, idx)
}

/// Prepend an element (`<|`). O(1) — shares the tail.
///
/// # Safety
/// `seq_ptr` must be null or a valid bhc cons list, valid for the call.
#[no_mangle]
pub unsafe extern "C" fn bhc_seq_cons(elem: *mut u8, seq_ptr: *mut u8) -> *mut u8 {
    let tail = if seq_ptr.is_null() {
        seq_nil()
    } else {
        seq_ptr
    };
    seq_cons_cell(elem, tail)
}

/// Append an element (`|>`). Returns a new sequence.
///
/// # Safety
/// `seq_ptr` must be null or a valid bhc cons list, valid for the call.
#[no_mangle]
pub unsafe extern "C" fn bhc_seq_snoc(seq_ptr: *mut u8, elem: *mut u8) -> *mut u8 {
    let mut v = seq_to_vec(seq_ptr);
    v.push(elem);
    vec_to_seq(&v)
}

/// Concatenate two sequences (`><`). Shares the spine of `seq2`.
///
/// # Safety
/// `seq1` and `seq2` must each be null or a valid bhc cons list, valid for the
/// call.
#[no_mangle]
pub unsafe extern "C" fn bhc_seq_append(seq1: *mut u8, seq2: *mut u8) -> *mut u8 {
    let v1 = seq_to_vec(seq1);
    let mut acc = if seq2.is_null() { seq_nil() } else { seq2 };
    for &e in v1.iter().rev() {
        acc = seq_cons_cell(e, acc);
    }
    acc
}

/// Take first n elements. Returns a new sequence.
///
/// # Safety
/// `seq_ptr` must be null or a valid bhc cons list, valid for the call.
#[no_mangle]
pub unsafe extern "C" fn bhc_seq_take(n: i64, seq_ptr: *mut u8) -> *mut u8 {
    let v = seq_to_vec(seq_ptr);
    let take_n = (n.max(0) as usize).min(v.len());
    vec_to_seq(&v[..take_n])
}

/// Drop first n elements. Returns a new sequence.
///
/// # Safety
/// `seq_ptr` must be null or a valid bhc cons list, valid for the call.
#[no_mangle]
pub unsafe extern "C" fn bhc_seq_drop(n: i64, seq_ptr: *mut u8) -> *mut u8 {
    let v = seq_to_vec(seq_ptr);
    let drop_n = (n.max(0) as usize).min(v.len());
    vec_to_seq(&v[drop_n..])
}

/// Reverse a sequence. Returns a new sequence.
///
/// # Safety
/// `seq_ptr` must be null or a valid bhc cons list, valid for the call.
#[no_mangle]
pub unsafe extern "C" fn bhc_seq_reverse(seq_ptr: *mut u8) -> *mut u8 {
    let mut v = seq_to_vec(seq_ptr);
    v.reverse();
    vec_to_seq(&v)
}

/// Update element at index. Out-of-range leaves it unchanged.
///
/// # Safety
/// `seq_ptr` must be null or a valid bhc cons list, valid for the call.
#[no_mangle]
pub unsafe extern "C" fn bhc_seq_update(idx: i64, elem: *mut u8, seq_ptr: *mut u8) -> *mut u8 {
    let mut v = seq_to_vec(seq_ptr);
    let i = idx as usize;
    if idx >= 0 && i < v.len() {
        v[i] = elem;
    }
    vec_to_seq(&v)
}

/// Insert element at index (clamped to length). Returns a new sequence.
///
/// # Safety
/// `seq_ptr` must be null or a valid bhc cons list, valid for the call.
#[no_mangle]
pub unsafe extern "C" fn bhc_seq_insert_at(idx: i64, elem: *mut u8, seq_ptr: *mut u8) -> *mut u8 {
    let mut v = seq_to_vec(seq_ptr);
    let i = (idx.max(0) as usize).min(v.len());
    v.insert(i, elem);
    vec_to_seq(&v)
}

/// Delete element at index. Out-of-range leaves it unchanged.
///
/// # Safety
/// `seq_ptr` must be null or a valid bhc cons list, valid for the call.
#[no_mangle]
pub unsafe extern "C" fn bhc_seq_delete_at(idx: i64, seq_ptr: *mut u8) -> *mut u8 {
    let mut v = seq_to_vec(seq_ptr);
    let i = idx as usize;
    if idx >= 0 && i < v.len() {
        v.remove(i);
    }
    vec_to_seq(&v)
}

/// Get element count (for toList iteration). Same as length.
///
/// # Safety
/// `seq_ptr` must be null or a valid bhc cons list, valid for the call.
#[no_mangle]
pub unsafe extern "C" fn bhc_seq_elem_count(seq_ptr: *mut u8) -> i64 {
    bhc_seq_length(seq_ptr)
}

/// Get element at index (for toList iteration). Same as index.
///
/// # Safety
/// `seq_ptr` must be null or a valid bhc cons list, valid for the call. The
/// returned pointer is borrowed from the sequence.
#[no_mangle]
pub unsafe extern "C" fn bhc_seq_elem_at(seq_ptr: *mut u8, idx: i64) -> *mut u8 {
    seq_nth(seq_ptr, idx)
}

/// Replicate: create a sequence of n copies of an element.
#[no_mangle]
pub extern "C" fn bhc_seq_replicate(n: i64, elem: *mut u8) -> *mut u8 {
    let count = if n < 0 { 0 } else { n as usize };
    let mut acc = seq_nil();
    for _ in 0..count {
        acc = seq_cons_cell(elem, acc);
    }
    acc
}

/// ViewL tag: 0 if empty, 1 if non-empty.
///
/// # Safety
/// `seq_ptr` must be null or a valid bhc cons list, valid for the call.
#[no_mangle]
pub unsafe extern "C" fn bhc_seq_viewl_tag(seq_ptr: *mut u8) -> i64 {
    if seq_ptr.is_null() || bhc_rts_alloc::object::tag(seq_ptr) == 0 {
        0
    } else {
        1
    }
}

/// ViewL head: first element, or null if empty.
///
/// # Safety
/// `seq_ptr` must be null or a valid bhc cons list, valid for the call. The
/// returned pointer is borrowed from the sequence.
#[no_mangle]
pub unsafe extern "C" fn bhc_seq_viewl_head(seq_ptr: *mut u8) -> *mut u8 {
    if seq_ptr.is_null() || bhc_rts_alloc::object::tag(seq_ptr) == 0 {
        ptr::null_mut()
    } else {
        bhc_rts_alloc::object::field(seq_ptr, 0)
    }
}

/// ViewL tail: all elements after the first. O(1) — shares the tail spine.
///
/// # Safety
/// `seq_ptr` must be null or a valid bhc cons list, valid for the call.
#[no_mangle]
pub unsafe extern "C" fn bhc_seq_viewl_tail(seq_ptr: *mut u8) -> *mut u8 {
    if seq_ptr.is_null() || bhc_rts_alloc::object::tag(seq_ptr) == 0 {
        seq_nil()
    } else {
        bhc_rts_alloc::object::field(seq_ptr, 1)
    }
}

/// ViewR tag: 0 if empty, 1 if non-empty.
///
/// # Safety
/// `seq_ptr` must be null or a valid bhc cons list, valid for the call.
#[no_mangle]
pub unsafe extern "C" fn bhc_seq_viewr_tag(seq_ptr: *mut u8) -> i64 {
    if seq_ptr.is_null() || bhc_rts_alloc::object::tag(seq_ptr) == 0 {
        0
    } else {
        1
    }
}

/// ViewR last: last element, or null if empty.
///
/// # Safety
/// `seq_ptr` must be null or a valid bhc cons list, valid for the call. The
/// returned pointer is borrowed from the sequence.
#[no_mangle]
pub unsafe extern "C" fn bhc_seq_viewr_last(seq_ptr: *mut u8) -> *mut u8 {
    let v = seq_to_vec(seq_ptr);
    v.last().copied().unwrap_or(ptr::null_mut())
}

/// ViewR init: all elements except the last. Returns a new sequence.
///
/// # Safety
/// `seq_ptr` must be null or a valid bhc cons list, valid for the call.
#[no_mangle]
pub unsafe extern "C" fn bhc_seq_viewr_init(seq_ptr: *mut u8) -> *mut u8 {
    let v = seq_to_vec(seq_ptr);
    if v.is_empty() {
        seq_nil()
    } else {
        vec_to_seq(&v[..v.len() - 1])
    }
}

/// Tell this library how the program holds scalars in value words: nonzero
/// for boxed (#94). Called once by the compiled program's `main`, before
/// any Haskell code runs. Each runtime library has its own copy of the
/// switch.
#[no_mangle]
pub extern "C" fn bhc_containers_set_value_rep(boxed: i32) {
    bhc_rts_alloc::object::set_boxed(boxed != 0);
}
