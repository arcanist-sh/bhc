# BHC-BRIEF-0011: Dictionaries for builtin classes at type variables

**Status:** Accepted (2026-11-27); steps 1 (Show), 2 (Eq, Ord) and 3 (Alternative) implemented 2026-11-27, `Read` 2026-11-28; `Num` 2026-12-12 (on by default 2026-12-14); `Fractional` 2026-12-14 and `Real`/`Integral` 2026-12-15 (on by default 2026-12-15)
**Follows:** BHC-BRIEF-0008 and -0009 (descriptor evidence for Show/Eq/Ord
instances). This is option C of -0009, which that brief set aside.

## The gap

bhc compiles the builtin classes (`Show`, `Eq`, `Ord`, `Alternative`, …) by
type. A use such as `show x` is lowered from `x`'s type at the occurrence:
the `Int` printer, the derived `$derived_show_T`, a descriptor-driven RTS
walk, and so on. Their constraints are not passed as dictionaries. Where the
type is a type variable, nothing says what to call:

```haskell
-- Data.Functor.Classes: showsPrec passed as a VALUE at `a`.
showsPrec1 :: (Show1 f, Show a) => Int -> f a -> ShowS
showsPrec1 = liftShowsPrec showsPrec showList          -- bhc: stub

-- A user class's instance with a Show context (generic show).
instance Show c => GShow (K1 i c) where
  gshow (K1 c) = show c                                 -- bhc: `c` untyped

-- An Alternative context in an instance.
instance Alternative f => Semigroup (Alt f a) where
  Alt a <> Alt b = Alt (a <|> b)                        -- bhc: stub
```

Measured 2026-11-27. These block `Data.Functor.Classes` (and with it
`transformers-compat` and much of the transformer ecosystem), generic show
and read, and `Alt`. They also cause the remaining wrong answers noted in
BHC-BRIEF-0009 (`compare` on an imported hand-written-`Ord` type).

What covers part of it today:

- **Specialization** copies a local `Show a =>` function at each call's
  type, so ordinary functions work within a module. It cannot reach a
  library function compiled on its own (`-c`), or an instance method.
- **Descriptors** (BHC-BRIEF-0008/0009) give hand-written and derived
  `Show`/`Eq`/`Ord` instances their type arguments at run time. They do not
  cover a user class's instance, or a builtin method used as a value.

## Proposal

Pass the builtin classes as dictionaries exactly where their argument is a
type variable, as bhc already does for user classes, `MonadFail` and
`Storable` (`constraint_is_dict_passed`). Every concrete-type use keeps its
existing type-directed lowering, so the fast paths and pandoc's behaviour at
concrete types are unchanged.

1. **Which constraints.** `Show`, `Eq`, `Ord`, `Read`, `Alternative`,
   `Num`, `Integral`, `Fractional`, `Enum`, `Bounded`, on a type variable,
   in a binding's or an instance's context (closure IO model). A
   constraint on a concrete type is solved statically as now.
2. **Dictionaries for builtin types.** `resolve_dictionary` builds them, as
   `storable_dict` does for `Storable`. Each method field is the
   type-directed lowering at that type, eta-expanded: `Show Int` is
   `(\d x -> showsPrec d (x :: Int), \x -> show (x :: Int), …)`. For a user
   type, the fields are its instance's methods (derived or hand-written),
   and its own context's dictionaries are applied.
3. **Uses at a type variable.** A builtin method whose class argument is a
   type variable with a dictionary in scope selects from it
   (`select_method_from_dict`). That includes a method used as a value
   (`liftShowsPrec showsPrec`). The occurrence typing from
   BHC-BRIEF-0009's `lookup_dict_at_occurrence` chooses among several.
4. **Call sites.** A call to a binding whose scheme has such a constraint
   passes the dictionary, built at a concrete type or passed through from
   the caller's own context. Callee and caller agree through the shared
   predicate, as user classes do.
5. **Interfaces.** Nothing new: schemes already carry their constraints,
   and the predicate decides from the constraint.

## Order and tests

1. `Show` alone. Fixture against GHC: a library `Show a =>` function used
   from another module, `showsPrec` as a value, a user-class instance with
   a `Show` context. Then `Data.Functor.Classes` (parked) with
   `showsPrec1`.
2. `Eq`, `Ord`, then `Read`. Fixture: `eq1`, `compare1`, a generic `Eq`
   through `Rep`.
3. `Alternative` (`Alt f` in general), then the numeric classes.
4. The descriptor paths of BHC-BRIEF-0008/0009 stay. Once dictionaries
   cover their cases, they can be retired one by one, each its own change.

Each step runs native e2e in both IO models, the pandoc chain, and WASM.

## Risks

- **Pandoc.** It has many `Show a =>`/`Eq a =>`/`Ord a =>` helpers that
  work today through specialization. After the change they take a
  dictionary. The behaviour should be the same or better, but every one is
  a changed calling convention. This is the main risk, and why the classes
  go one at a time, starting with `Show`.
- **Specialization interplay.** Numeric/dictionary specialization copies a
  binding at a concrete type and must then drop the dictionary parameter
  (the copy is concrete). It already does this for user classes.
- **Superclasses.** `Ord a` must yield `Eq a` (`Ord`'s dictionary holds
  `Eq`'s). The builtin dictionary layout must agree with the class
  registry's for the builtin classes, which today exist mostly by name.
- **Performance.** Code polymorphic in these classes gets an indirect call
  per method use. Concrete code is unaffected.
- **Eager IO model.** Out of scope, as for the other dictionary-passed
  classes.

## Implementation status (2026-11-27)

Step 1 (`Show`) is in, with fixtures `tier2_functions/show_dict` and
`tier3_io/data_functor_classes` (closure IO model).

The dictionaries are descriptor-backed rather than per-type method tables.
A `Show` dictionary is `(showsPrec, show, showList, $desc)`: the methods
show through the RTS by the descriptor `$desc`
(`bhc_show_by_desc`), which is static at a concrete type (`$type_desc`)
and, at a type with variables, a template filled at run time from the
variables' dictionaries' descriptors (`$desc_resolve_N`,
`bhc_desc_resolve`). That covers `Show (Maybe a)` and user types (whose
descriptors call their derived or hand-written show) with no instance
lookup. Builder: `dictionary::show_dict_expr`. Hooks:
`LowerContext::show_desc_dict` (resolution with scope) and
`DictContext::get_dictionary` (concrete types).

A `Show` constraint is dictionary-passed when its argument is a type
variable (`constraint_is_dict_passed`, typeck's `instantiate`). In an
instance context it is, except in `Show`/`Eq`/`Ord`/`Read` instances
(`instance_context_needs_dict_param`), which keep the descriptor `targs`
of BHC-BRIEF-0008/0009: `print` calls their methods with no dictionary.
`show`/`showsPrec`/`showList`/`shows`/`print` at a type with variables
select from the dictionary (`lower_show_at_type_var`).

Also fixed: dispatch read an imported constructor application's type from
the constructor's scheme with its variables open (`Box t` for `Box True`);
the resolved type now wins (`try_infer_arg_type`).

### Step 2: `Eq` and `Ord`

The same scheme, fixture `tier2_functions/eq_ord_dict`. An `Eq` dictionary
is `(==, /=, $desc)`; an `Ord` dictionary is `(EqDict, compare, <, <=, >,
>=, min, max, $desc)`, its `Eq` superclass first as the class registry lays
superclasses out. The methods compare through the RTS descriptor
comparison of BHC-BRIEF-0009 (`bhc_eq_with_targs`/`bhc_compare_with_targs`, as
the codegen builtins `$eq_desc`, `$compare_desc`, `$lt_desc`, …); `min` and
`max` are built from `$le_desc`. Builder: `dictionary::desc_dict_expr`, shared
with `Show`. An `Eq a` with only an `Ord a` in scope comes from the
superclass. A variable's descriptor is taken from whichever of its
`Show`/`Ord`/`Eq` dictionaries is in scope. Uses at a type with variables:
`lower_eq_ord_at_type_var`.

### `Read` (2026-11-28)

A `Read` dictionary is `readsPrec` at its type (padded to a pair, as every
one-method dictionary is): at a concrete type, the type-directed
`readsPrec` (`expr::reads_prec_at`: a hand-written instance's method, or
the runtime reader by type description). There are no descriptors to read
by, so a type with variables and no dictionary of its own reads by the
`Read` dictionary in scope (`LowerContext::read_dict`). `readsPrec` and
`reads` at a type variable select from the dictionary
(`lower_read_at_type_var`). `Read` instances keep their `targs`, as `Show`'s
do. `readPrec`/`readListPrec` are functions over `readsPrec`
(`GHC.Read.Prec`), so `ReadPrec` parsers written as base's work at any type
(fixture `tier3_io/read_prec`).

### Step 3: `Alternative`

`Alternative f =>` functions were already dictionary-passed (the monad
witness). What was missing was the instance context: `instance Alternative
f => Semigroup (Alt f a)` had no dictionary parameter, so its `<|>` was a
stub. `constraint_needs_dict_param` now counts `Alternative` under the
closure IO model, as it counts `Functor`. At `Maybe` and lists, which have
no instance declarations, `construct_dictionary` falls back to the written-out
dictionaries of `builtin_dicts` (`value_monad_dict_with`) before a null
placeholder. `Data.Monoid`'s `Alt` is now base's single `Alternative f =>`
instance pair instead of one per type, under the closure IO model; the
eager model, which passes no such dictionary, keeps the per-type instances
(the bundled source chooses by the predefined CPP macro `__BHC_IO_CLOSURE__`).
Fixture `tier3_io/alternative_dict`.

Also fixed: a multi-file program importing a bundled module (`Data.Monoid`)
compiled it as a builtin, so `getAlt` was a stub; the bundled directory is
now searched (`imported_library_modules`).

The numeric classes are not done.

### The numeric classes: not dictionaries (yet)

Measured 2026-11-28, the numeric failures at type variables were gaps in
numeric specialization (`bhc-core/src/numeric_specialize.rs`), which copies
a `Num a =>` binding, a library's too, at each numeric type it is used at.
Fixed there instead: `sum` in a copy, `divMod`-family uses, and the
checker's types in a copy (fixture `tier2_functions/numeric_class_tyvars`).
Dictionaries for `Num`/`Fractional`/`Integral` remain the general fix (user
`Num` types at a variable, polymorphic recursion, several variables in an
imported body) and are not started. Known gap: an imported `(Enum a,
Bounded a) =>` body at `Bool` or `Ordering`, whose builtins carry no type
in the library's Core (`Var::checked_ty` is not serialized).

### `Num` dictionaries (2026-12-12; on by default 2026-12-14)

`Num` is dictionary-passed at a type variable under the closure IO model,
unless `BHC_NUM_DICTS=0` turns it off (`bhc_types::num_dicts_enabled`, read
by the checker and the lowering alike). It was brought up behind
`BHC_NUM_DICTS=1`:

- A builtin number's dictionary holds each method typed at the number
  (`builtin_num_dict`), forcing an `Integer` operand first (`$!`).
- `+ - * negate abs signum fromInteger subtract` and integer literals at a
  variable with a dictionary are selected from it (`lower_num_at_type_var`,
  `lower_lit_at`), by that variable's dictionary only.
- A class method's own `Num a` (`csum :: Num a => f a -> a`) and an
  instance context's (`instance Num a => Num (Poly a)`) keep their variable
  rigid in the method; a `Num` method, literal, `sum` or `product` at such an
  instance's type is taken from its dictionary.
- `Num`'s class defaults for `-` and `negate` fill a dictionary's missing
  slots; `^` over a dictionary or a user instance is GHC's repeated
  squaring (`ghc_power`).

With it on, the native e2e suite passes, 741 of 741 (2026-12-13). Getting
there took:

- a local helper with its own constraint (`where pw :: Num b => b -> Int ->
  b`) taking its own dictionaries, as a top-level function does (it used
  the enclosing function's, a bug for `Show` and `Eq` too);
- a `Num` method at a signature variable with no dictionary of its own
  (`a` in `(Integral a, Num b) => a -> b`) not taking another variable's;
- `Num` at a newtype over a builtin number whose instance is
  newtype-derived in another module (`CBool`) using the number's
  dictionary (`ClassRegistry::num_newtype_reps`).

The pandoc chain (221 of 221) and the HTML writer comparison (19 of 21, as
without it) pass with it on as well (2026-12-13). The default stayed
off for one gap, closed 2026-12-14: an UNSIGNED local function whose
arithmetic is `Num`-constrained. The checker generalized it (`where twice y
= y + y` was `forall t. t -> t`) but kept no `Num t` on its scheme, since
the builtin operations carry no constraint (`(+) :: a -> a -> a`), so its
arithmetic resolved through whatever `Num` dictionary was in scope: `g ::
Num a => a -> (a, Int); g v = (twice v, twice 3)` crashed at `twice 3`.

Now, as in GHC, the checker reads the let group's uses of the standard
classes' operations (`TyCtxt::class_op_uses`) and, for a quantified
variable with a `Num` use, moves its `Num`, `Eq`, `Ord` and `Show`
constraints onto the local's scheme (out of the pending set, so defaulting
no longer fixes it) and records the scheme (`abstract_local_num_constraints`).
A variable that also carries another class (`Integral`, `Fractional`, …) is
left as before, and so is a local that matches one of its variables against
an integer literal (`isZ 0 = True`): a literal pattern is not compiled
through the dictionary (`TyCtxt::literal_pattern_tys`). So is one that
calls a function with class constraints of its own: those leave nothing
pending, so they could not be abstracted with the rest (pandoc's JATS and
DocBook readers' `toWidth`, whose `n <- safeRead …` also needs `Read`, failed
in code generation). Only a binding
written with arguments is abstracted (its lambda spans the binding): `f =
(,10)` stays monomorphic, as the monomorphism restriction says. Each use
of such a local emits its `Num` constraint at the instantiated type, and a
value binding that uses one stays monomorphic too (`total = count xs + 0`,
else `count`'s result type was never solved). The lowering abstracts such a local over its dictionaries
as it does a signed one (`local_dict_constraints`), and at a call site a
`Num` variable bound to the enclosing signature's own variable is not
overridden by a literal argument's type (`sumP = go 0` had passed `Int`'s
dictionary). Fixture `tier3_io/local_numeric_helper`.

With that, the whole suite passes with it on (native e2e 742 of 742, the
pandoc chain 221 of 221, the HTML writer comparison 19 of 21 as without
it), and it is the default since 2026-12-14.

### `Fractional` dictionaries (2026-12-14; on by default 2026-12-15)

`Fractional` is dictionary-passed at a type variable with `Num`, unless
`BHC_FRAC_DICTS=0` turns it off (`bhc_types::fractional_dicts_enabled`). It
was brought up behind `BHC_FRAC_DICTS=1`. The checker and the
lowering ask one question for both classes,
`bhc_types::numeric_class_dict_passed`, wherever `Num` alone was named.

- A `Fractional` dictionary is its `Num` dictionary, then `/`, `recip`,
  `fromRational` (superclass first, as `Ord` holds `Eq`). A builtin
  fractional type's is written out (`builtin_fractional_dict`, `Double` and
  `Float`); a user instance's missing `/` or `recip` is the class default,
  with `*` and `fromInteger` from the `Num` field.
- At a variable, `/`, `recip`, `fromRational` and `realToFrac` (from a
  concrete source) are selected from the variable's `Fractional` dictionary
  (`lower_fractional_at_type_var`), and a fractional literal is its
  `fromRational (toRational d)`. A `Num` method at a variable with only a
  `Fractional` dictionary takes the dictionary's first field
  (`LowerContext::lookup_superclass_dict_for_var_exact`, or, for a class
  method's own constraint, which is registered without its variable, the
  `Fractional` dictionary in scope).
- At a type whose instance has a dictionary-taking context (`instance
  Fractional a => Fractional (V a)`), a `Fractional` method or a literal is
  taken from that instance's dictionary.
- With it, `sum`/`product` over a list and `fromIntegral` from a concrete
  integral type at a `Num` variable go through the dictionary too (also
  with only `Num` dictionaries).

Fixture `tier2_functions/fractional_dictionaries` (closure IO model only). On
by default since 2026-12-15, together with `Real` and `Integral` (below). With it on, native e2e passes 742 of 742, the pandoc chain 221
of 221 and the HTML writer comparison 19 of 21, as without it.

Open: `realToFrac` from a type variable needs `Real`'s `toRational`, which
is not dictionary-passed (`toF :: (Real r, Fractional a) => r -> a`); it
comes with `Integral`, whose superclasses are `Real` and `Enum`. `Integral`
(and `Real`) are not started; a user `Integral` instance's methods are not
dispatched to even at a concrete type (`toInteger` on one crashes).

At a concrete type that is fixed (2026-12-14): a user `Integral`/`Real`
instance's methods are type-checked against their class shapes
(`numeric_method_shape`) and dispatched to (`lower_user_numeric_method`),
the missing ones by `Integral`'s class defaults (`quot`/`rem` from
`quotRem`, `div`/`mod` from `divMod`, else through `Integer`), and
`fromIntegral`/`realToFrac`/`even`/`odd`/`gcd`/`lcm` from such a type go
through its `toInteger`/`toRational`. Fixture
`tier2_functions/user_integral_instance`. Under the eager model a
`let`-bound `divMod` of one is still not dispatched, nor is `^` at a user
`Num` type (both as before).

### `Real` and `Integral` dictionaries (2026-12-15; on by default 2026-12-15)

`Real` and `Integral` are dictionary-passed at a type variable with `Num`,
unless `BHC_INT_DICTS=0` turns them off (`bhc_types::integral_dicts_enabled`),
through the same `numeric_class_dict_passed` question. The lowering registers
the two classes only then. They were brought up behind `BHC_INT_DICTS=1`.

- A `Real` dictionary is its `Num` dictionary, its `Ord` dictionary, then
  `toRational`; an `Integral` dictionary is its `Real` dictionary, then
  `quot`, `rem`, `div`, `mod`, `quotRem`, `divMod`, `toInteger`. `Enum`,
  `Integral`'s other superclass, is not dictionary-passed and has no field.
  A builtin number's are written out (`builtin_real_dict`,
  `builtin_integral_dict`; the `Ord` field is the descriptor-backed one). A
  user instance's missing methods are `Integral`'s class defaults (halves of
  `quotRem`/`divMod`, or through `Integer`).
- At a variable (`lower_integral_at_type_var`): the methods are selected from
  the dictionary; `fromIntegral`, `even`, `odd`, `gcd` and `lcm` go through
  its `toInteger`, `toRational`/`realToFrac` through the `Real` dictionary
  (its own, or the `Integral` one's first field), the target's conversion
  from its dictionary, a builtin, or its instance. `Num` methods and literals
  reach `Num` two fields down, `==`/`<` reach `Ord` (`Real`'s second field)
  and `Eq` inside it.
- A subclass dictionary found for an unresolved variable is used only if it
  is registered for that variable (or without one): `b`'s `Integral` in
  `(Integral b, Fractional a) => …` is not `a`'s, nor is the enclosing
  `Integral i`'s that of a local `scale x = x / 4`.
- `resolve_dictionary` extracts a superclass through several levels
  (`Num a` from `Integral a`), so a local abstracted over its own `Num`
  (`go` in `sumTo :: Integral a => a -> a`) is passed `a`'s.
- Integer literal patterns at such a variable are tested with the
  dictionary's `==` against its `fromInteger n` (`dictionary_literal_chain`,
  `dictionary_literal_test`): top-level clauses (`collatz 1 = 0`), case
  expressions (``case n `mod` 3 of 0 -> …``, and the `case` a local
  multi-clause function becomes), and literals nested in a constructor
  pattern. A local with a literal pattern is now abstracted over its
  dictionaries, and its pattern's variable gets an `Eq` constraint
  (`cnt 0 = 0` is `(Eq t, Num t, Num u) => t -> u`).

Fixture `tier2_functions/integral_dictionaries` (closure IO model only). Native e2e passes 745 of 745 with both switches (the two switched
fixtures included) and 743 of 743 with `BHC_INT_DICTS` alone; with both, the
pandoc chain is 221 of 221, `MDV2` relinks and runs, and the HTML writer
comparison is 19 of 21, as without them. With them `toF :: (Real r,
Fractional a) => r -> a` matches GHC.

Open: `Enum` is not dictionary-passed (`[1 .. n]` at a user `Integral`
type); `^`'s exponent at a user type; the eager IO model passes no numeric
dictionaries.

On by default since 2026-12-15, with `Fractional`'s: native e2e passes 745
of 745 (the eager model, which passes no numeric dictionaries, as before),
the pandoc chain 221 of 221 and the HTML writer comparison 19 of 21; with
`BHC_FRAC_DICTS=0 BHC_INT_DICTS=0` the rest of the suite passes too (743 of
743).
