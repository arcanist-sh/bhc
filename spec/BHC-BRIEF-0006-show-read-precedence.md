# BHC-BRIEF-0006: `Show` and `Read` with precedence

**Status:** Accepted (2026-11-23); steps 1, 2 and 4a implemented 2026-11-24,
see "Implementation status" at the end
**Motivation:** the compatibility index. `colour` (blocks 7 packages),
`splitmix` (9) and `base-orphans` (6, plus `data-default` behind it) stop on
`showsPrec`, `readsPrec` or `readPrec_to_S`. Hand-written `Show` and `Read`
instances in terms of precedence are the normal style in Hackage packages,
so this blocks far more than these three as the index moves on.

## What works today

- `show`, `print`, derived `Show` (with correct parentheses for fields:
  `Just (N (-1))`), and instances that define `show`.
- `read`, `reads` and derived `Read`.

## What does not

Measured on the integration branch after 0.2.34:

| Program | Result |
|---|---|
| `instance Show V where showsPrec d (V a b) = …`, then `print (V 1 2)` | prints an empty line |
| the same, `print (Just (V 3 4))` | prints an address |
| `showsPrec 11 x` as a function | `cannot find showsPrec` |
| `shows x` | `cannot find shows` |
| `showParen True (showString "x") ""` | code generation: `showParen` not implemented |
| `showChar 'a' (showString "bc" "")` | runtime crash |
| `instance Read P where readsPrec d = readParen (d > 10) …` | `cannot find readsPrec` |

## Why

`Show` is registered in hir-to-core as a class with the single method `show`
(`context.rs`, "Register Show class"), and its builtin instances bind `show`
by fixed DefId (`register_builtin_instance("Show", &int_ty, &[(92, "show")])`).
`showsPrec` and `showList` are not methods, so:

- an instance that defines only `showsPrec` has no `show`, and `print`, which
  dispatches to `$instance_show_T`, finds nothing;
- `showsPrec` used as a function resolves to nothing, because no builtin or
  class method has that name.

Derived `Show` generates `show` only, and gives fields their parentheses by
a textual test on the shown field (`paren_if_compound`: a space or a leading
`-`, unless bracketed or quoted). That test is right for derived types, but
it cannot serve a user's `showsPrec`, which chooses its own parentheses from
`d`.

The `ShowS` combinators (`shows`, `showString`, `showChar`, `showParen`,
`showSpace`) are partly builtins and partly missing, and the builtins do not
agree with each other on the `ShowS` representation (`String -> String`).

`Read` has the same shape: no `readsPrec`/`readList` methods, no
`readParen`, `lex` exists only inside derived `Read`.

## Proposal

### 1. `Show` gets its three methods, with GHC's defaults

```haskell
class Show a where
  showsPrec :: Int -> a -> ShowS
  show      :: a -> String
  showList  :: [a] -> ShowS
  showsPrec _ x s = show x ++ s
  show x          = showsPrec 0 x ""
  showList        = showListWith (showsPrec 0)   -- "[a,b]"
```

The class registry entry gains `showsPrec` and `showList`, with defaults.
An instance that defines either `show` or `showsPrec` then has both. The
builtin dispatch that calls `$instance_show_T` keeps working, now also for
`showsPrec`-only instances.

Builtin instances (`Int`, `Double`, `Char`, `Bool`, …) get a `showsPrec` that
is GHC's: a negative number is parenthesized when `d > 6`, anything else is
`show x ++ s`. This is one new codegen builtin (or a Haskell definition over
`show`), registered with the existing builtin instances. It must be added
without shifting the fixed DefIds the builtin instances use: new builtins go
in the fixed ranges, not into bhc-lower's sequential name list.

Derived `Show` additionally generates `showsPrec d x = showParen (d > 10 &&
<constructor has fields>) (…)`, built from the same pieces it uses today,
so that `showsPrec 11 (Just 3)` is `"(Just 3)"`. Its `show` becomes
`showsPrec 0 x ""`, and `paren_if_compound` is retired in favour of calling
the field type's `showsPrec 11`.

### 2. The `ShowS` combinators are ordinary Haskell

`shows`, `showString`, `showChar`, `showParen`, `showSpace`,
`showCommaSpace` and `showListWith` move to a bundled `Text.Show` (and
`GHC.Show`) module, written in Haskell as in base, and `Prelude` re-exports
the Prelude ones. Like stm and ST, they are compiled with the program, and
under `-c` from the library package (#179). The builtin versions go.

### 3. `Read`, the same way, in two steps

- **3a.** `readsPrec`/`readList` become methods with GHC's defaults; `reads`,
  `readParen` and `lex` become bundled Haskell. Builtin instances use the
  existing parsers. Derived `Read` generates `readsPrec`. This covers
  `splitmix` and the common hand-written instances.
- **3b.** `ReadPrec` (`Text.Read`'s `readPrec`, `readPrec_to_S`, `lexP`,
  `parens`, `prec`, `step`) as a bundled library over `ReadS`. `base-orphans`
  needs `readPrec_to_S`; much newer code writes `readPrec`. This is larger
  and comes after 3a.

## Order and tests

1. `Show` methods and defaults, builtin `showsPrec`; fixture with a
   `showsPrec`-only instance, `Just`/list/negative nesting, against GHC.
2. Combinators as Haskell; fixture exercising each, against GHC.
3. Derived `showsPrec`; the existing derived-`Show` fixtures must not change.
4. Read 3a, then 3b, each with fixtures against GHC.

Each step is verified like any change (native e2e in both IO models, the
pandoc chain, WASM). Pandoc's writers print through `show` heavily, so the
chain is the main regression check for steps 1 and 3.

## Risks

- **Fixed DefIds.** The builtin instances bind methods by small fixed DefIds
  that come from the order of bhc-lower's builtin name list. Adding a name to
  that list shifts them silently. New builtins must use the fixed ranges.
- **The eager IO model** keeps its current `Show`; the changes are gated on
  the closure model, as the library work has been.
- **WASM** has its own `show` (#165–#167, #171): it is left alone here.

## Implementation status (2026-11-24)

Steps 1 and 2 are in, with fixture `tier3_io/show_precedence`, in a narrower
form than proposed:

- `showsPrec`, `shows` and `showSpace` are builtins at fixed DefIds
  12220–12222. A saturated `showsPrec d x` / `shows x` is lowered at the call
  site (hir-to-core `try_lower_shows_prec`): to the instance's own
  `showsPrec` where `x`'s type has one, otherwise to `show x` parenthesized
  as GHC does (a negative when `d > 6`, an application when `d > 10`).
- An instance that defines `showsPrec` and not `show` gets `show x =
  showsPrec 0 x ""` (`default_show_binding`). The type checker checks the
  bodies of `showsPrec`/`showList` for their recorded types only.
- `showString`, `showChar`, `showSpace` and `showParen` are lowered to
  string functions (`lower_show_combinator`), not bundled Haskell: `Show`
  is not dictionary-passed in bhc, so a Haskell `shows` could not reach the
  instance. `showChar` is now base's `Char -> ShowS`.
- Not done: `showList` as a method (lists still show through `show`),
  `showCommaSpace`/`showListWith`, and step 3 (derived `showsPrec`).

Step 4a is in, with fixture `tier3_io/read_precedence`:

- `readsPrec`, `readParen` and `lex` are builtins at fixed DefIds
  12223–12225. `lex` is the runtime's (`bhc_lex`, Haskell 2010's lexemes);
  `readParen` is base's definition in Core, its parentheses matched by
  `bhc_lex_expect`.
- `readsPrec` at a type with a hand-written instance is that instance's;
  otherwise it is `reads` at the type through the generic reader, ignoring
  the precedence (more permissive than GHC: `readsPrec 11 "-4"` reads).
- `read`/`reads`/`readMaybe` at a hand-written instance's type use its
  `readsPrec 0`; `read` takes the first parse whose remainder is white space.
- The type checker checks `readsPrec`/`readList` bodies for their types.
- Not done: `readList` as a method, step 3 (derived `showsPrec`), 4b
  (`ReadPrec`).
