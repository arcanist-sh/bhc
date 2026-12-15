//! List operations
//!
//! C-callable RTS functions for list manipulation used by
//! LLVM-generated code. Lists are represented as heap-allocated
//! ADT nodes with Nil (tag=0) and Cons (tag=1, head, tail) layout.

use std::collections::HashSet;

// ---------------------------------------------------------------------------
// ADT helpers (internal)
// ---------------------------------------------------------------------------

/// Read the tag (i64) at offset 0 of an ADT node.
unsafe fn get_tag(ptr: *mut u8) -> i64 {
    // SAFETY: forwarded to the caller; see `bhc_rts_alloc::object`.
    unsafe { bhc_rts_alloc::object::tag(ptr) }
}

/// Read field at `index` (0-based) starting at offset 8.
unsafe fn get_field(ptr: *mut u8, index: usize) -> *mut u8 {
    // SAFETY: forwarded to the caller; see `bhc_rts_alloc::object`.
    unsafe { bhc_rts_alloc::object::field(ptr, index) }
}

/// Allocate a Nil node (tag=0, 8 bytes).
unsafe fn alloc_nil() -> *mut u8 {
    // SAFETY: forwarded to the caller; see `bhc_rts_alloc::object`.
    unsafe { bhc_rts_alloc::object::nil() }
}

/// Allocate a Cons node (tag=1, head at offset 8, tail at offset 16).
unsafe fn alloc_cons(head: *mut u8, tail: *mut u8) -> *mut u8 {
    // SAFETY: forwarded to the caller; see `bhc_rts_alloc::object`.
    unsafe { bhc_rts_alloc::object::cons(head, tail) }
}

// ---------------------------------------------------------------------------
// Bool / Maybe / Tuple helpers (internal)
// ---------------------------------------------------------------------------

/// Extract bool from either tagged-int-as-pointer (0/1 from ==, <, >)
/// or Bool ADT (heap pointer with tag 0=False, 1=True from even, odd, etc.).
/// Heap pointers are always >> 1 so we can distinguish the two representations.
unsafe fn extract_bool(val: *mut u8) -> bool {
    bhc_rts_alloc::object::bool_of(val)
}

/// Call a 2-arg equality closure and extract the Bool result.
/// BHC closures are flat: fn(env, arg1, arg2) -> result.
unsafe fn extract_ordering(val: *mut u8) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    let raw = val as i64;
    // `compare` answers with an `Ordering` — LT=0, EQ=1, GT=2 — either boxed
    // or as a tagged immediate. Reading the ADDRESS of a boxed one as a signed
    // ordering made every comparison "greater", so `sortBy compare` left its
    // list exactly as it found it.
    let tag = if (0..=2).contains(&raw) {
        raw
    } else {
        get_tag(val)
    };
    match tag {
        0 => Ordering::Less,
        1 => Ordering::Equal,
        _ => Ordering::Greater,
    }
}

unsafe fn call_eq_closure(eq_fn: *mut u8, a: *mut u8, b: *mut u8) -> bool {
    let fn_ptr: extern "C" fn(*mut u8, *mut u8, *mut u8) -> *mut u8 =
        std::mem::transmute(bhc_rts_alloc::object::closure_code(eq_fn));
    extract_bool(fn_ptr(eq_fn, a, b))
}

/// Allocate Nothing ADT (tag=0, 8 bytes).
unsafe fn alloc_nothing() -> *mut u8 {
    // SAFETY: forwarded to the caller; see `bhc_rts_alloc::object`.
    unsafe { bhc_rts_alloc::object::alloc_con(bhc_rts_alloc::object::NOTHING, &[]) }
}

/// Allocate Just x ADT (tag=1, field at offset 8, 16 bytes).
unsafe fn alloc_just(value: *mut u8) -> *mut u8 {
    // SAFETY: forwarded to the caller; see `bhc_rts_alloc::object`.
    unsafe { bhc_rts_alloc::object::alloc_con(bhc_rts_alloc::object::JUST, &[value]) }
}

/// Allocate a 2-tuple (tag=0, fst at offset 8, snd at offset 16, 24 bytes).
unsafe fn alloc_tuple(fst: *mut u8, snd: *mut u8) -> *mut u8 {
    // SAFETY: forwarded to the caller; see `bhc_rts_alloc::object`.
    unsafe { bhc_rts_alloc::object::alloc_con(bhc_rts_alloc::object::TUPLE, &[fst, snd]) }
}

// ---------------------------------------------------------------------------
// Conversion helpers (internal)
// ---------------------------------------------------------------------------

/// Collect a linked list into a `Vec<*mut u8>`.
unsafe fn list_to_vec(mut list: *mut u8) -> Vec<*mut u8> {
    let mut vec = Vec::new();
    loop {
        if get_tag(list) == 0 {
            break;
        }
        vec.push(get_field(list, 0));
        list = bhc_prelude::force_heap_object(get_field(list, 1));
    }
    vec
}

/// Build a linked list from a slice, preserving order.
unsafe fn vec_to_list(slice: &[*mut u8]) -> *mut u8 {
    let mut result = alloc_nil();
    for &elem in slice.iter().rev() {
        result = alloc_cons(elem, result);
    }
    result
}

// ---------------------------------------------------------------------------
// Exported functions
// ---------------------------------------------------------------------------

/// Sort a linked list by comparing elements as `i64` (pointer cast).
///
/// Converts to `Vec`, sorts, and rebuilds a new list.
///
/// # Safety
///
/// `list` must be a valid pointer to a BHC list ADT node (Nil tag=0 or
/// Cons tag=1 with head at offset 8 and tail at offset 16), and every
/// tail in the chain must likewise be a valid list node.
#[no_mangle]
pub unsafe extern "C" fn bhc_list_sort(list: *mut u8) -> *mut u8 {
    let mut vec = list_to_vec(list);
    vec.sort_by_key(|&e| bhc_rts_alloc::object::order_key(e));
    vec_to_list(&vec)
}

/// Sort a linked list using a comparison closure.
///
/// `cmp_fn` is a pointer to a closure struct whose first field
/// (offset 0) is the code pointer with signature
/// `extern "C" fn(*mut u8, *mut u8, *mut u8) -> *mut u8`.
/// The return value encodes Ordering as LT=-1, EQ=0, GT=1 cast to
/// `*mut u8`.
///
/// # Safety
///
/// `list` must be a valid BHC list ADT node chain. `cmp_fn` must be a
/// valid pointer to a BHC closure whose first field (offset 0) is a code
/// pointer of type `extern "C" fn(*mut u8, *mut u8, *mut u8) -> *mut u8`
/// that returns a value usable as an `i64` ordering.
#[no_mangle]
pub unsafe extern "C" fn bhc_list_sort_by(cmp_fn: *mut u8, list: *mut u8) -> *mut u8 {
    let fn_ptr: extern "C" fn(*mut u8, *mut u8, *mut u8) -> *mut u8 =
        std::mem::transmute(bhc_rts_alloc::object::closure_code(cmp_fn));

    let mut vec = list_to_vec(list);
    vec.sort_by(|&a, &b| extract_ordering(fn_ptr(cmp_fn, a, b)));
    vec_to_list(&vec)
}

/// The greatest (`want_max`) or least element of a non-empty list under a
/// comparison closure, as `maximum`/`minimum` at a type with a derived `Ord`.
/// Like `foldr1 max`, the LAST of equal maxima and the FIRST of equal minima.
///
/// # Safety
///
/// As for [`bhc_list_sort_by`]; `list` must be non-empty (an empty one
/// returns null).
#[no_mangle]
pub unsafe extern "C" fn bhc_list_extreme_by(
    cmp_fn: *mut u8,
    list: *mut u8,
    want_max: i64,
) -> *mut u8 {
    let fn_ptr: extern "C" fn(*mut u8, *mut u8, *mut u8) -> *mut u8 =
        std::mem::transmute(bhc_rts_alloc::object::closure_code(cmp_fn));
    let vec = list_to_vec(list);
    let mut best = match vec.first() {
        Some(&e) => e,
        None => return std::ptr::null_mut(),
    };
    for &e in &vec[1..] {
        let ord = extract_ordering(fn_ptr(cmp_fn, e, best));
        let better = if want_max != 0 {
            ord != std::cmp::Ordering::Less
        } else {
            ord == std::cmp::Ordering::Less
        };
        if better {
            best = e;
        }
    }
    best
}

/// Remove duplicate elements from a list (by `i64` value comparison).
///
/// Preserves the order of first occurrences.
///
/// # Safety
///
/// `list` must be a valid BHC list ADT node chain.
#[no_mangle]
pub unsafe extern "C" fn bhc_list_nub(list: *mut u8) -> *mut u8 {
    let vec = list_to_vec(list);
    let mut seen = HashSet::new();
    let deduped: Vec<*mut u8> = vec
        .into_iter()
        .filter(|&e| seen.insert(bhc_rts_alloc::object::order_key(e)))
        .collect();
    vec_to_list(&deduped)
}

/// Group consecutive equal elements into sublists.
///
/// `group [1,1,2,2,2,3] = [[1,1],[2,2,2],[3]]`
///
/// # Safety
///
/// `list` must be a valid BHC list ADT node chain.
#[no_mangle]
pub unsafe extern "C" fn bhc_list_group(list: *mut u8) -> *mut u8 {
    let vec = list_to_vec(list);
    if vec.is_empty() {
        return alloc_nil();
    }

    let mut groups: Vec<Vec<*mut u8>> = Vec::new();
    let mut current_group: Vec<*mut u8> = vec![vec[0]];

    for &elem in &vec[1..] {
        if bhc_rts_alloc::object::order_key(elem)
            == bhc_rts_alloc::object::order_key(*current_group.last().unwrap())
        {
            current_group.push(elem);
        } else {
            groups.push(std::mem::take(&mut current_group));
            current_group.push(elem);
        }
    }
    groups.push(current_group);

    // Build list of lists: convert each group to a sublist, then wrap
    let sublists: Vec<*mut u8> = groups.iter().map(|g| vec_to_list(g)).collect();
    vec_to_list(&sublists)
}

/// Concatenate a list of lists with a separator list between each.
///
/// `intercalate ", " ["a","b","c"] = "a, b, c"` (for general lists).
///
/// # Safety
///
/// `sep` must be a valid BHC list ADT node chain, and `lists` must be a
/// valid list whose every element is itself a valid list node chain.
#[no_mangle]
pub unsafe extern "C" fn bhc_list_intercalate(sep: *mut u8, lists: *mut u8) -> *mut u8 {
    let sep_vec = list_to_vec(sep);
    let outer = list_to_vec(lists);

    if outer.is_empty() {
        return alloc_nil();
    }

    let mut result: Vec<*mut u8> = Vec::new();
    for (i, &sublist_ptr) in outer.iter().enumerate() {
        if i > 0 {
            result.extend_from_slice(&sep_vec);
        }
        let sublist = list_to_vec(sublist_ptr);
        result.extend_from_slice(&sublist);
    }
    vec_to_list(&result)
}

/// Transpose a list of lists.
///
/// `transpose [[1,2],[3,4],[5,6]] = [[1,3,5],[2,4,6]]`
///
/// Follows Haskell semantics: rows of different lengths are handled
/// by skipping missing elements (shorter rows are ignored once
/// exhausted).
///
/// # Safety
///
/// `lists` must be a valid BHC list ADT node chain whose every element is
/// itself a valid list node chain.
#[no_mangle]
pub unsafe extern "C" fn bhc_list_transpose(lists: *mut u8) -> *mut u8 {
    let rows: Vec<Vec<*mut u8>> = list_to_vec(lists)
        .into_iter()
        .map(|row_ptr| list_to_vec(row_ptr))
        .collect();

    if rows.is_empty() {
        return alloc_nil();
    }

    let max_cols = rows.iter().map(|r| r.len()).max().unwrap_or(0);
    let mut columns: Vec<Vec<*mut u8>> = Vec::with_capacity(max_cols);

    for col in 0..max_cols {
        let column: Vec<*mut u8> = rows
            .iter()
            .filter_map(|row| row.get(col).copied())
            .collect();
        columns.push(column);
    }

    let sublists: Vec<*mut u8> = columns.iter().map(|c| vec_to_list(c)).collect();
    vec_to_list(&sublists)
}

/// Sort a list using a key-extraction closure (decorate-sort-undecorate).
///
/// `sortOn f xs` sorts `xs` by comparing `f x` values as `i64`.
/// `key_fn` is a 1-arg closure: `fn(env, elem) -> key`.
///
/// # Safety
///
/// `list` must be a valid BHC list ADT node chain. `key_fn` must be a
/// valid pointer to a BHC closure whose first field (offset 0) is a code
/// pointer of type `extern "C" fn(*mut u8, *mut u8) -> *mut u8` whose
/// result is usable as an `i64` sort key.
#[no_mangle]
pub unsafe extern "C" fn bhc_list_sort_on(key_fn: *mut u8, list: *mut u8) -> *mut u8 {
    let fn_ptr: extern "C" fn(*mut u8, *mut u8) -> *mut u8 =
        std::mem::transmute(bhc_rts_alloc::object::closure_code(key_fn));

    let vec = list_to_vec(list);
    let mut decorated: Vec<(i64, *mut u8)> = vec
        .iter()
        .map(|&elem| {
            let key = fn_ptr(key_fn, elem);
            (bhc_rts_alloc::object::order_key(key), elem)
        })
        .collect();
    decorated.sort_by_key(|&(k, _)| k);
    let sorted: Vec<*mut u8> = decorated.into_iter().map(|(_, e)| e).collect();
    vec_to_list(&sorted)
}

/// Remove duplicates using a custom equality closure.
///
/// `nubBy eq xs` keeps the first occurrence of each element,
/// removing later elements for which `eq earlier later` is True.
///
/// # Safety
///
/// `list` must be a valid BHC list ADT node chain. `eq_fn` must be a
/// valid pointer to a BHC closure whose first field (offset 0) is a code
/// pointer of type `extern "C" fn(*mut u8, *mut u8, *mut u8) -> *mut u8`
/// returning a BHC Bool.
#[no_mangle]
pub unsafe extern "C" fn bhc_list_nub_by(eq_fn: *mut u8, list: *mut u8) -> *mut u8 {
    let vec = list_to_vec(list);
    let mut result: Vec<*mut u8> = Vec::new();
    for &elem in &vec {
        let already = result
            .iter()
            .any(|&kept| call_eq_closure(eq_fn, kept, elem));
        if !already {
            result.push(elem);
        }
    }
    vec_to_list(&result)
}

/// Group consecutive elements using a custom equality closure.
///
/// `groupBy eq xs` groups consecutive elements where `eq a b` is True.
///
/// # Safety
///
/// `list` must be a valid BHC list ADT node chain. `eq_fn` must be a
/// valid pointer to a BHC closure whose first field (offset 0) is a code
/// pointer of type `extern "C" fn(*mut u8, *mut u8, *mut u8) -> *mut u8`
/// returning a BHC Bool.
#[no_mangle]
pub unsafe extern "C" fn bhc_list_group_by(eq_fn: *mut u8, list: *mut u8) -> *mut u8 {
    let vec = list_to_vec(list);
    if vec.is_empty() {
        return alloc_nil();
    }

    let mut groups: Vec<Vec<*mut u8>> = Vec::new();
    let mut current_group: Vec<*mut u8> = vec![vec[0]];

    for &elem in &vec[1..] {
        if call_eq_closure(eq_fn, *current_group.last().unwrap(), elem) {
            current_group.push(elem);
        } else {
            groups.push(std::mem::take(&mut current_group));
            current_group.push(elem);
        }
    }
    groups.push(current_group);

    let sublists: Vec<*mut u8> = groups.iter().map(|g| vec_to_list(g)).collect();
    vec_to_list(&sublists)
}

/// Delete the first element matching by a custom equality closure.
///
/// `deleteBy eq x xs` removes the first `y` in `xs` where `eq x y` is True.
///
/// # Safety
///
/// `list` must be a valid BHC list ADT node chain. `eq_fn` must be a
/// valid pointer to a BHC closure whose first field (offset 0) is a code
/// pointer of type `extern "C" fn(*mut u8, *mut u8, *mut u8) -> *mut u8`
/// returning a BHC Bool. `val` is passed through to `eq_fn` unchanged.
#[no_mangle]
pub unsafe extern "C" fn bhc_list_delete_by(
    eq_fn: *mut u8,
    val: *mut u8,
    list: *mut u8,
) -> *mut u8 {
    let vec = list_to_vec(list);
    let mut result: Vec<*mut u8> = Vec::new();
    let mut found = false;
    for &elem in &vec {
        if !found && call_eq_closure(eq_fn, val, elem) {
            found = true;
        } else {
            result.push(elem);
        }
    }
    vec_to_list(&result)
}

/// Union of two lists using a custom equality closure.
///
/// `unionBy eq xs ys = xs ++ [y | y <- ys, not (any (eq y) xs')]`
/// where `xs'` grows as elements from `ys` are added.
///
/// # Safety
///
/// `xs` and `ys` must each be a valid BHC list ADT node chain. `eq_fn`
/// must be a valid pointer to a BHC closure whose first field (offset 0)
/// is a code pointer of type
/// `extern "C" fn(*mut u8, *mut u8, *mut u8) -> *mut u8` returning a BHC
/// Bool.
#[no_mangle]
pub unsafe extern "C" fn bhc_list_union_by(eq_fn: *mut u8, xs: *mut u8, ys: *mut u8) -> *mut u8 {
    let xs_vec = list_to_vec(xs);
    let ys_vec = list_to_vec(ys);
    let mut result = xs_vec.clone();
    for &y in &ys_vec {
        let already = result.iter().any(|&x| call_eq_closure(eq_fn, x, y));
        if !already {
            result.push(y);
        }
    }
    vec_to_list(&result)
}

/// Intersection of two lists using a custom equality closure.
///
/// `intersectBy eq xs ys = [x | x <- xs, any (eq x) ys]`
///
/// # Safety
///
/// `xs` and `ys` must each be a valid BHC list ADT node chain. `eq_fn`
/// must be a valid pointer to a BHC closure whose first field (offset 0)
/// is a code pointer of type
/// `extern "C" fn(*mut u8, *mut u8, *mut u8) -> *mut u8` returning a BHC
/// Bool.
#[no_mangle]
pub unsafe extern "C" fn bhc_list_intersect_by(
    eq_fn: *mut u8,
    xs: *mut u8,
    ys: *mut u8,
) -> *mut u8 {
    let xs_vec = list_to_vec(xs);
    let ys_vec = list_to_vec(ys);
    let result: Vec<*mut u8> = xs_vec
        .into_iter()
        .filter(|&x| ys_vec.iter().any(|&y| call_eq_closure(eq_fn, x, y)))
        .collect();
    vec_to_list(&result)
}

/// `sequence` in the list monad: every list made of one element from each
/// list, in order (`sequence [[1, 2], [3]] = [[1, 3], [2, 3]]`).
///
/// # Safety
///
/// `lists` must be a BHC list of BHC lists.
#[no_mangle]
pub unsafe extern "C" fn bhc_list_sequence(lists: *mut u8) -> *mut u8 {
    let mut combos: Vec<Vec<*mut u8>> = vec![Vec::new()];
    for list in list_to_vec(lists) {
        let elems = list_to_vec(bhc_prelude::force_heap_object(list));
        let mut next = Vec::with_capacity(combos.len() * elems.len());
        for combo in &combos {
            for &e in &elems {
                let mut c = combo.clone();
                c.push(e);
                next.push(c);
            }
        }
        combos = next;
    }
    let rows: Vec<*mut u8> = combos.iter().map(|c| vec_to_list(c)).collect();
    vec_to_list(&rows)
}

/// Whether `val` is in `list` under an equality closure (`elem` at a type
/// whose values are boxed). Returns 1 or 0.
///
/// # Safety
///
/// As for [`bhc_list_nub_by`].
#[no_mangle]
pub unsafe extern "C" fn bhc_list_elem_by(eq_fn: *mut u8, val: *mut u8, list: *mut u8) -> i64 {
    i64::from(
        list_to_vec(list)
            .iter()
            .any(|&e| call_eq_closure(eq_fn, val, e)),
    )
}

/// Whether two element slices are equal under an equality closure.
unsafe fn slices_equal_by(eq_fn: *mut u8, xs: &[*mut u8], ys: &[*mut u8]) -> bool {
    xs.len() == ys.len()
        && xs
            .iter()
            .zip(ys)
            .all(|(&x, &y)| call_eq_closure(eq_fn, x, y))
}

/// `isPrefixOf` under an equality closure. Returns 1 or 0.
///
/// # Safety
///
/// As for [`bhc_list_nub_by`].
#[no_mangle]
pub unsafe extern "C" fn bhc_list_is_prefix_of_by(
    eq_fn: *mut u8,
    prefix: *mut u8,
    list: *mut u8,
) -> i64 {
    let (p, l) = (list_to_vec(prefix), list_to_vec(list));
    i64::from(p.len() <= l.len() && slices_equal_by(eq_fn, &p, &l[..p.len()]))
}

/// `isSuffixOf` under an equality closure. Returns 1 or 0.
///
/// # Safety
///
/// As for [`bhc_list_nub_by`].
#[no_mangle]
pub unsafe extern "C" fn bhc_list_is_suffix_of_by(
    eq_fn: *mut u8,
    suffix: *mut u8,
    list: *mut u8,
) -> i64 {
    let (s, l) = (list_to_vec(suffix), list_to_vec(list));
    i64::from(s.len() <= l.len() && slices_equal_by(eq_fn, &s, &l[l.len() - s.len()..]))
}

/// `isInfixOf` under an equality closure. Returns 1 or 0.
///
/// # Safety
///
/// As for [`bhc_list_nub_by`].
#[no_mangle]
pub unsafe extern "C" fn bhc_list_is_infix_of_by(
    eq_fn: *mut u8,
    needle: *mut u8,
    list: *mut u8,
) -> i64 {
    let (n, l) = (list_to_vec(needle), list_to_vec(list));
    if n.is_empty() {
        return 1;
    }
    i64::from(l.len() >= n.len() && l.windows(n.len()).any(|w| slices_equal_by(eq_fn, &n, w)))
}

/// `stripPrefix` under an equality closure: `Just` the rest, or `Nothing`.
///
/// # Safety
///
/// As for [`bhc_list_nub_by`].
#[no_mangle]
pub unsafe extern "C" fn bhc_list_strip_prefix_by(
    eq_fn: *mut u8,
    prefix: *mut u8,
    list: *mut u8,
) -> *mut u8 {
    let (p, l) = (list_to_vec(prefix), list_to_vec(list));
    if p.len() <= l.len() && slices_equal_by(eq_fn, &p, &l[..p.len()]) {
        alloc_just(vec_to_list(&l[p.len()..]))
    } else {
        alloc_nothing()
    }
}

/// `xs \\ ys` under an equality closure: each element of `ys` removes the
/// first equal element of `xs`.
///
/// # Safety
///
/// As for [`bhc_list_nub_by`].
#[no_mangle]
pub unsafe extern "C" fn bhc_list_difference_by(
    eq_fn: *mut u8,
    xs: *mut u8,
    ys: *mut u8,
) -> *mut u8 {
    let mut result = list_to_vec(xs);
    for y in list_to_vec(ys) {
        if let Some(i) = result.iter().position(|&x| call_eq_closure(eq_fn, x, y)) {
            result.remove(i);
        }
    }
    vec_to_list(&result)
}

/// The code of an equality closure on `[Char]` (`eq_fn` for the `*_by`
/// functions at `String`): equal when the two lists hold the same
/// characters. Returns a Bool immediate (0 or 1).
///
/// # Safety
///
/// `a` and `b` must be BHC character lists (or thunks evaluating to them).
unsafe extern "C" fn char_list_eq_code(_closure: *mut u8, a: *mut u8, b: *mut u8) -> *mut u8 {
    let a = list_to_vec(bhc_prelude::force_heap_object(a));
    let b = list_to_vec(bhc_prelude::force_heap_object(b));
    use bhc_rts_alloc::object;
    let equal = a.len() == b.len()
        && a.iter()
            .zip(&b)
            .all(|(x, y)| object::char_of(*x) == object::char_of(*y));
    object::word_of_bool(equal)
}

/// A closure comparing `[Char]` values, for the `*_by` list functions at
/// `String` (`nub`, `group`, `elem`, … compared the lists' addresses).
#[no_mangle]
pub extern "C" fn bhc_string_eq_closure() -> *mut u8 {
    use bhc_rts_alloc::object;
    let words = vec![0usize; object::closure_size(0) / object::WORD].into_boxed_slice();
    let closure = Box::into_raw(words).cast::<u8>();
    // SAFETY: `closure` has room for a closure that captures nothing, and
    // the code takes the closure and two arguments.
    unsafe { object::init_closure(closure, char_list_eq_code as *const u8, 2, &[]) };
    closure
}

/// Strip a prefix from a list, returning `Just remainder` or `Nothing`.
///
/// Elements are compared as `i64` (pointer cast).
///
/// # Safety
///
/// `prefix` and `list` must each be a valid BHC list ADT node chain.
#[no_mangle]
pub unsafe extern "C" fn bhc_list_strip_prefix(prefix: *mut u8, list: *mut u8) -> *mut u8 {
    let mut p = prefix;
    let mut l = list;
    loop {
        if get_tag(p) == 0 {
            // Prefix exhausted — return Just remaining
            return alloc_just(l);
        }
        if get_tag(l) == 0 {
            // List exhausted before prefix — return Nothing
            return alloc_nothing();
        }
        let p_head = get_field(p, 0);
        let l_head = get_field(l, 0);
        if bhc_rts_alloc::object::order_key(p_head) != bhc_rts_alloc::object::order_key(l_head) {
            return alloc_nothing();
        }
        p = bhc_prelude::force_heap_object(get_field(p, 1));
        l = bhc_prelude::force_heap_object(get_field(l, 1));
    }
}

/// Insert an element into a sorted list at the correct position.
///
/// Elements are compared as `i64` (pointer cast).
/// `insert 3 [1,2,4,5] = [1,2,3,4,5]`
///
/// # Safety
///
/// `list` must be a valid BHC list ADT node chain. `val` is compared as
/// an `i64` (pointer cast) and inserted unchanged.
#[no_mangle]
pub unsafe extern "C" fn bhc_list_insert(val: *mut u8, list: *mut u8) -> *mut u8 {
    let vec = list_to_vec(list);
    let v = bhc_rts_alloc::object::order_key(val);
    let pos = vec
        .iter()
        .position(|&e| bhc_rts_alloc::object::order_key(e) > v)
        .unwrap_or(vec.len());
    let mut result = vec;
    result.insert(pos, val);
    vec_to_list(&result)
}

/// Left-to-right accumulating map.
///
/// `mapAccumL f acc xs` calls `f acc x` for each element left-to-right.
/// The closure returns a 2-tuple `(new_acc, y)`. Returns `(final_acc, ys)`.
/// `f` is a 2-arg closure: `fn(env, acc, x) -> tuple`.
///
/// # Safety
///
/// `list` must be a valid BHC list ADT node chain. `f` must be a valid
/// pointer to a BHC closure whose first field (offset 0) is a code
/// pointer of type `extern "C" fn(*mut u8, *mut u8, *mut u8) -> *mut u8`
/// that returns a valid 2-tuple ADT node. `acc` is the initial
/// accumulator passed through unchanged.
#[no_mangle]
pub unsafe extern "C" fn bhc_list_map_accum_l(f: *mut u8, acc: *mut u8, list: *mut u8) -> *mut u8 {
    let fn_ptr: extern "C" fn(*mut u8, *mut u8, *mut u8) -> *mut u8 =
        std::mem::transmute(bhc_rts_alloc::object::closure_code(f));

    let vec = list_to_vec(list);
    let mut current_acc = acc;
    let mut ys: Vec<*mut u8> = Vec::with_capacity(vec.len());

    for &x in &vec {
        let tuple = fn_ptr(f, current_acc, x);
        current_acc = get_field(tuple, 0);
        ys.push(get_field(tuple, 1));
    }

    let ys_list = vec_to_list(&ys);
    alloc_tuple(current_acc, ys_list)
}

/// Right-to-left accumulating map.
///
/// `mapAccumR f acc xs` calls `f acc x` for each element right-to-left.
/// The closure returns a 2-tuple `(new_acc, y)`. Returns `(final_acc, ys)`.
/// `f` is a 2-arg closure: `fn(env, acc, x) -> tuple`.
///
/// # Safety
///
/// `list` must be a valid BHC list ADT node chain. `f` must be a valid
/// pointer to a BHC closure whose first field (offset 0) is a code
/// pointer of type `extern "C" fn(*mut u8, *mut u8, *mut u8) -> *mut u8`
/// that returns a valid 2-tuple ADT node. `acc` is the initial
/// accumulator passed through unchanged.
#[no_mangle]
pub unsafe extern "C" fn bhc_list_map_accum_r(f: *mut u8, acc: *mut u8, list: *mut u8) -> *mut u8 {
    let fn_ptr: extern "C" fn(*mut u8, *mut u8, *mut u8) -> *mut u8 =
        std::mem::transmute(bhc_rts_alloc::object::closure_code(f));

    let vec = list_to_vec(list);
    let mut current_acc = acc;
    let mut ys: Vec<*mut u8> = Vec::with_capacity(vec.len());

    for &x in vec.iter().rev() {
        let tuple = fn_ptr(f, current_acc, x);
        current_acc = get_field(tuple, 0);
        ys.push(get_field(tuple, 1));
    }

    ys.reverse();
    let ys_list = vec_to_list(&ys);
    alloc_tuple(current_acc, ys_list)
}

/// The `k`th element of a floating range from `from` by `step`: base's
/// `numericEnumFrom`/`numericEnumFromThen` compute `from + k * step` (with
/// `k` counted in the element type), not a running sum, so the error does
/// not accumulate.
fn double_range_elem(from: f64, step: f64, k: f64) -> f64 {
    from + k * step
}

/// `[from, from + step ..]` while the element is on the near side of
/// `limit` (at most it for a rising range, at least it for a falling one).
fn double_range_bounded(from: f64, step: f64, limit: f64) -> *mut u8 {
    let mut elems: Vec<*mut u8> = Vec::new();
    let mut k = 0.0;
    loop {
        let x = double_range_elem(from, step, k);
        let within = if step >= 0.0 { x <= limit } else { x >= limit };
        if !within {
            break;
        }
        elems.push(bhc_rts_alloc::object::word_of_double(x));
        k += 1.0;
    }
    unsafe { vec_to_list(&elems) }
}

/// `enumFromTo :: Double -> Double -> [Double]`: `[from, from + 1 ..]` while
/// the element is at most `to + 1/2`, as Haskell's `numericEnumFromTo`.
/// Elements are boxed as their bit patterns, like every `Double` value.
#[no_mangle]
pub extern "C" fn bhc_enum_from_to_double(from: f64, to: f64) -> *mut u8 {
    double_range_bounded(from, 1.0, to + 0.5)
}

/// `enumFromThenTo` at `Double`/`Float`: base's `numericEnumFromThenTo`,
/// `[from, then ..]` while within `to` plus half a step.
#[no_mangle]
pub extern "C" fn bhc_enum_from_then_to_double(from: f64, then: f64, to: f64) -> *mut u8 {
    let step = then - from;
    double_range_bounded(from, step, to + step / 2.0)
}

/// A thunk for the rest of an unbounded floating range: `[tag -1, eval_fn,
/// env_size 3, from, step, k]` (the three as `f64` bits), forced into
/// `from + k * step : <thunk for k + 1>`.
fn double_enum_thunk(from: f64, step: f64, k: f64) -> *mut u8 {
    extern "C" fn resume(env: *mut u8) -> *mut u8 {
        // SAFETY: `env` is the captured-values area `double_enum_thunk`
        // filled with three words.
        unsafe {
            let from = f64::from_bits(*(env as *const u64));
            let step = f64::from_bits(*(env.add(8) as *const u64));
            let k = f64::from_bits(*(env.add(16) as *const u64));
            alloc_cons(
                bhc_rts_alloc::object::word_of_double(double_range_elem(from, step, k)),
                double_enum_thunk(from, step, k + 1.0),
            )
        }
    }
    let size = bhc_rts_alloc::object::thunk_size(3);
    // SAFETY: a fresh allocation of the thunk's size, initialised whole by
    // `init_thunk`; the captured words are plain bit patterns.
    unsafe {
        let obj = std::alloc::alloc(std::alloc::Layout::from_size_align_unchecked(size, 8));
        let captured = [
            from.to_bits() as usize as *mut u8,
            step.to_bits() as usize as *mut u8,
            k.to_bits() as usize as *mut u8,
        ];
        bhc_rts_alloc::object::init_thunk(obj, resume as *const u8, &captured);
        obj
    }
}

/// `enumFrom` (`step` 1) and `enumFromThen` (`step` = `then - from`) at
/// `Double`/`Float`: `[from, from + step ..]`, produced lazily.
#[no_mangle]
pub extern "C" fn bhc_enum_from_step_double(from: f64, step: f64) -> *mut u8 {
    // The head cell is built eagerly: callers take the result as a list in
    // weak head normal form, as with `bhc_enum_from_step_int`.
    // SAFETY: `alloc_cons` takes a boxed head word and a list (here a thunk).
    unsafe {
        alloc_cons(
            bhc_rts_alloc::object::word_of_double(double_range_elem(from, step, 0.0)),
            double_enum_thunk(from, step, 1.0),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    unsafe fn collect_f64(list: *mut u8) -> Vec<f64> {
        list_to_vec(list)
            .into_iter()
            .map(|p| bhc_rts_alloc::object::double_of(p))
            .collect()
    }

    #[test]
    fn double_ranges_follow_base() {
        unsafe {
            assert_eq!(
                collect_f64(bhc_enum_from_then_to_double(1.0, 1.5, 3.0)),
                vec![1.0, 1.5, 2.0, 2.5, 3.0]
            );
            assert_eq!(
                collect_f64(bhc_enum_from_then_to_double(3.0, 2.5, 1.0)),
                vec![3.0, 2.5, 2.0, 1.5, 1.0]
            );
            // `[1.5 .. 3.0]` overshoots by up to half a step, as in base.
            assert_eq!(
                collect_f64(bhc_enum_from_to_double(1.5, 3.0)),
                vec![1.5, 2.5, 3.5]
            );
            assert_eq!(
                collect_f64(bhc_enum_from_then_to_double(0.1, 0.2, 0.5)),
                vec![0.1, 0.2, 0.1 + 2.0 * 0.1, 0.1 + 3.0 * 0.1, 0.1 + 4.0 * 0.1]
            );
        }
    }

    unsafe fn make_list(elems: &[i64]) -> *mut u8 {
        let ptrs: Vec<*mut u8> = elems
            .iter()
            .map(|&v| bhc_rts_alloc::object::word_of_int(v))
            .collect();
        vec_to_list(&ptrs)
    }

    unsafe fn collect_i64(list: *mut u8) -> Vec<i64> {
        list_to_vec(list)
            .into_iter()
            .map(|p| bhc_rts_alloc::object::int_of(p))
            .collect()
    }

    unsafe fn collect_nested(list: *mut u8) -> Vec<Vec<i64>> {
        list_to_vec(list)
            .into_iter()
            .map(|sub| collect_i64(sub))
            .collect()
    }

    #[test]
    fn test_sort_empty() {
        unsafe {
            let list = alloc_nil();
            let sorted = bhc_list_sort(list);
            assert_eq!(collect_i64(sorted), Vec::<i64>::new());
        }
    }

    #[test]
    fn test_sort() {
        unsafe {
            let list = make_list(&[3, 1, 4, 1, 5, 9, 2, 6]);
            let sorted = bhc_list_sort(list);
            assert_eq!(collect_i64(sorted), vec![1, 1, 2, 3, 4, 5, 6, 9]);
        }
    }

    #[test]
    fn test_nub() {
        unsafe {
            let list = make_list(&[1, 2, 3, 2, 1, 4]);
            let deduped = bhc_list_nub(list);
            assert_eq!(collect_i64(deduped), vec![1, 2, 3, 4]);
        }
    }

    #[test]
    fn test_nub_empty() {
        unsafe {
            let list = alloc_nil();
            let deduped = bhc_list_nub(list);
            assert_eq!(collect_i64(deduped), Vec::<i64>::new());
        }
    }

    #[test]
    fn test_group() {
        unsafe {
            let list = make_list(&[1, 1, 2, 2, 2, 3]);
            let groups = bhc_list_group(list);
            assert_eq!(
                collect_nested(groups),
                vec![vec![1, 1], vec![2, 2, 2], vec![3]]
            );
        }
    }

    #[test]
    fn test_group_empty() {
        unsafe {
            let list = alloc_nil();
            let groups = bhc_list_group(list);
            assert_eq!(collect_nested(groups), Vec::<Vec<i64>>::new());
        }
    }

    #[test]
    fn test_intercalate() {
        unsafe {
            // intercalate [0] [[1,2],[3,4],[5,6]] = [1,2,0,3,4,0,5,6]
            let sep = make_list(&[0]);
            let a = make_list(&[1, 2]);
            let b = make_list(&[3, 4]);
            let c = make_list(&[5, 6]);
            let lists = vec_to_list(&[a, b, c]);
            let result = bhc_list_intercalate(sep, lists);
            assert_eq!(collect_i64(result), vec![1, 2, 0, 3, 4, 0, 5, 6]);
        }
    }

    #[test]
    fn test_transpose() {
        unsafe {
            // transpose [[1,2],[3,4],[5,6]] = [[1,3,5],[2,4,6]]
            let a = make_list(&[1, 2]);
            let b = make_list(&[3, 4]);
            let c = make_list(&[5, 6]);
            let lists = vec_to_list(&[a, b, c]);
            let result = bhc_list_transpose(lists);
            assert_eq!(collect_nested(result), vec![vec![1, 3, 5], vec![2, 4, 6]]);
        }
    }

    #[test]
    fn test_transpose_ragged() {
        unsafe {
            // transpose [[1,2,3],[4]] = [[1,4],[2],[3]]
            let a = make_list(&[1, 2, 3]);
            let b = make_list(&[4]);
            let lists = vec_to_list(&[a, b]);
            let result = bhc_list_transpose(lists);
            assert_eq!(collect_nested(result), vec![vec![1, 4], vec![2], vec![3]]);
        }
    }
}
