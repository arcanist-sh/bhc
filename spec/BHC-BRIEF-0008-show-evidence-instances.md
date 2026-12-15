# BHC-BRIEF-0008: Show evidence for hand-written instances

**Status:** Proposed (2026-11-26); step 1 implemented 2026-11-26
**Motivation:** a hand-written instance over a parameterized type cannot
show its parameters. Found with `Data.Array` (BHC-BRIEF-0007 work).

## The gap

```haskell
data C a = C a
instance Show a => Show (C a) where
  show (C x) = "C " ++ show x

main = print (C (1.5 :: Double))   -- bhc: C 4609434218613702656
```

bhc compiles the builtin `Show` by type, not by dictionary: `show e`
dispatches on `e`'s type at the occurrence. Inside the instance, `x :: a`
has no type, so `show x` falls to the untyped fallback. That is right for an
`Int` and wrong for anything else. A `Double` shows its bits, a `Char` its
code point, and a pair or `String` its address. `Data.Array`'s
`showsPrec 11 (assocs a)` is that case. The same holds for `Eq`/`Ord`:
`compare` at a type variable compares addresses.

Ordinary `Show a =>` functions are not affected: numeric/dictionary
specialization copies them at each call's type. An instance is reached
through `print`'s dispatch on the type's head (`derived_show_fns`), which
has the type arguments but passes none, and an imported instance cannot be
specialized in the importing module.

Derived instances already solve this (#59). A parameterized type's derived
show is `$derived_showt_T :: targs -> T a… -> String`. `targs` is a runtime
array of show descriptors for the type arguments. A field whose type
mentions a parameter (spelled `$targ<i>`) is shown by `$show_field targs f`,
which hands the RTS a descriptor template with the placeholders filled from
`targs` (`resolve_show_desc`, `bhc_show_with_targs`). A caller that knows
the type arguments builds a tag-19 descriptor (`showt` function plus
argument descriptors); one that does not passes `$null_targs`, and the old
behaviour remains.

## Proposal

Give a hand-written `Show` instance over `T v1 … vn` the same shape.

1. **Type the bodies.** typeck checks a `show` method against `T … ->
   String`, as it already does for `showsPrec`/`showList`
   (`show_method_shape`). It records its fresh copies of the head's
   variables in `sig_var_origins` (copy id → head variable), so lowering can
   tell which parameter an occurrence's type mentions.
2. **Lower a `showt` form.** For such an instance, hir-to-core also emits
   `$instance_showt_T = \targs x -> …`, the instance's show (`show x`, or
   `showsPrec 0 x ""` when only `showsPrec` is written) lowered with
   `targs` in scope:
   - `show e`, when `e`'s type mentions a head variable, becomes
     `$show_field targs e`, with the variables marked `$targ<i>`;
   - `showsPrec d e` becomes `$show_field_prec targs d e` (new: the
     precedence-aware form of the same RTS call, `show_any_prec`), applied
     with `++`.

   `$instance_show_T x = $instance_showt_T $null_targs x` keeps the
   existing calling convention for dictionaries and other callers.
3. **Dispatch to it.** Codegen registers `$instance_showt_T` (local and
   imported) where it registers `$derived_showt_T`. `print`/`show` at
   `T Double` then builds the tag-19 descriptor, and recursion through
   `T a` inside the body (a tree's subtrees) resolves through the same
   templates.

What is not covered: a `Show a =>` helper function called from inside the
instance (it gets no descriptor, as today), and `showList` overrides.

## Eq and Ord

The same shortfall, a step later: `==`/`compare` at a type variable. The
RTS has descriptor-driven show only. The analogous fix needs descriptor-
driven equality and ordering (`order_key` exists for one tag). This is
step 2 and needs its own design. Out of scope here.

## Order and tests

1. Show, steps 1–3 above. Fixture against GHC: `C Double`, `C Char`,
   `C (Int, String)`, a recursive `Tree a` with `showsPrec`, an instance
   imported from another module, `Data.Array` at pair and `Char` indices
   and `String` elements. Then `data_array` can show them.
2. Eq/Ord evidence (separate brief).

Each step runs native e2e in both IO models, the pandoc chain, and WASM.

## Risks

- **Checking `show` bodies changes their dispatch.** Until now an unchecked
  `show` body's inner calls had no types. With types, a call may dispatch
  differently, presumably better, but pandoc's instances must be checked by
  the chain. Body errors stay dropped, as for `showsPrec`.
- **Two lowerings of one body.** The `showt` form lowers the method a second
  time with fresh variables. That doubles the code of each such instance,
  but only for instances over parameterized types.

## Implementation status (2026-11-26)

Step 1 is in, with fixtures `tier3_io/show_instance_local` (both IO
models) and `tier3_io/show_instance_targs` (closure model, with the bundled
`Complex` and `Array` and an imported instance). It covers instances with no
dictionary-passed context (`inst_constraints` empty), which is every
instance whose context is only `Show`. The marked type rides on a reflexive
`Cast`, because the simplifier inlined a typed `let` away.

Found on the way: a data constructor exported to a module of the same
build carried no type, so the importer gave each field its own variable.
`data_con_scheme` (driver) now exports it. That is why `Complex Double`
literals were wrong independently of `Show`.
