# BHC-BRIEF-0009: Eq and Ord evidence for hand-written instances

**Status:** Accepted (option A); implemented 2026-11-26
**Follows:** BHC-BRIEF-0008 (the same gap for `Show`, fixed by descriptors)

## The gap

```haskell
data C a = C a
instance Eq a => Eq (C a) where
  C x == C y = x == y
instance Ord a => Ord (C a) where
  compare (C x) (C y) = compare x y

main = print (C "ab" == C "ab", compare (C "b") (C "a"))
-- GHC: (True,GT)      bhc: (False,LT)
```

Measured 2026-11-26. Inside a hand-written instance, `==`/`compare` at a
head variable has no type, so it compares the two values' addresses. That is
right for an `Int` and wrong for anything boxed: a `String`, `Text`, a tuple,
`Maybe`, a `Double`. `Data.Array`'s `Ord` (compare of `assocs`) and
`Data.Complex`'s `Eq` are such instances, and so is most user code that
writes `Eq`/`Ord` by hand for a container.

Derived instances had the same gap: `data P a = P a deriving Eq` compared
`P "ab" == P "ab"` as `False`, because a derived `==` compares a
parameter-typed field without its type.

Ordinary `Eq s =>`/`Ord s =>` functions mostly work: specialization copies
them at the call's type. One case still fails, `eqP (Just [1.5 :: Double])
(Just [1.5])` (`False`). An instance is reached through codegen's dispatch
on the type's head (`derived_eq_fns`, `derived_compare_fns`), which knows the
type arguments but passes none.

## What exists

- Show has descriptor-driven printing (`ShowTypeDesc`, `show_any_prec`),
  and since BHC-BRIEF-0008 hand-written instances receive the type
  arguments' descriptors (`$instance_showt_T`).
- Equality and ordering have no such path. The runtime has one function per
  type (`bhc_eq_int`, `bhc_eq_double`, `bhc_eq_char`, `bhc_integer_eq`, …).
  Lists and derived types are handled by codegen-generated code, and derived
  instances compare through `$derived_eq_T` / `$derived_compare_T`.
  `order_key` covers one descriptor tag only.

## Options

**A. Descriptor-driven Eq/Ord (the BHC-BRIEF-0008 shape).** Runtime
`bhc_eq_with_desc(a, b, desc)` and `bhc_compare_with_desc(a, b, desc)` over
the descriptor tags (scalars, String/Text/Integer, list, Maybe, Either,
tuples, Map/Set). For a user type, a descriptor carries its equality and
comparison functions as well as its show, either as extra slots or as a
parallel table keyed by the show function. A hand-written instance gets
`$instance_eqt_T` / `$instance_comparet_T`, its `==`/`compare` at head
variables rewritten to `$eq_field targs a b` / `$compare_field targs a b`.
This works for imported instances and for every caller.
Cost: a second descriptor interpreter in the runtime, about the size of
`show_any`, and a descriptor format change, which also touches WASM.

**B. Specialize instance methods at their use types.** As numeric and
dictionary specialization already copy `Eq s =>` functions: at `C String ==
C String`, copy `$instance_==_C` with `a := String` and let ordinary
type-directed lowering do the rest. No runtime change. It does not reach an
instance defined in another module (its body is not available to the
importer), and the number of copies grows with the number of use types.

**C. Make Eq/Ord dictionary-passed for these instances.** bhc does this
already for user classes and `MonadFail`/`Storable`. Builtin dictionaries
for every type would need building (`resolve_dictionary` hooks), and each
codegen fast path that assumes direct dispatch would need auditing. This is
the largest change and the most faithful to GHC.

## Recommendation

A. It is the same mechanism BHC-BRIEF-0008 just put in place for `Show`, it
covers imported instances, and the runtime cost is paid only where a
descriptor reaches a type variable. B is a useful fallback for local
instances if A proves too broad.

## Order and tests

1. Runtime: `bhc_eq_with_desc` / `bhc_compare_with_desc` for the existing
   descriptor tags, plus equality and comparison slots for user types.
   Unit tests per tag.
2. Codegen: build those descriptors where `==`/`compare` already dispatches
   on a type with arguments. Derived types first (`$derived_eq_T` as the
   slot).
3. hir-to-core: `$instance_eqt_T` / `$instance_comparet_T` as in
   BHC-BRIEF-0008.
4. Fixture against GHC: the program above, `Data.Array`'s `compare`,
   `Data.Complex`'s `==`, an imported instance.

Each step runs native e2e in both IO models, the pandoc chain, and WASM.

## Implementation status (2026-11-26)

Option A is in, with fixtures `tier3_io/eq_ord_local` (both IO models) and
`tier3_io/eq_ord_targs` (closure model; imported, `Complex`, `Array`).

- **Runtime.** `ShowTypeDesc` gained `eq_fn` and `cmp_fn`. `eq_any` and
  `compare_any` walk a descriptor as `show_any` does, without forcing
  (a type-variable value may be a raw scalar). `bhc_eq_with_targs` and
  `bhc_compare_with_targs` resolve a template against `targs` first.
- **Derived.** A parameterized type also gets `$derived_eqt_T` /
  `$derived_comparet_T`, whose parameter-typed fields (recursive ones
  included) compare through `$eq_field` / `$compare_field`.
- **Hand-written.** `$instance_eqt_T` from `==`, and `$instance_comparet_T`
  from `compare`, built like `$instance_showt_T`. typeck checks the bodies
  of `Eq`/`Ord` instances against their method shapes. An instance that
  defines only `/=` or `<=` gets no targs form yet.
- **Codegen.** User-type descriptors carry the type's functions.
  `==`/`/=`/`<`/`<=`/`>`/`>=` and `compare` at a type containing such a type
  go through the runtime with the full descriptor. They step aside when the
  operand type still has unresolved variables: the eager IO model does not
  type `==` at a derived type, and keeps the old behaviour there.
