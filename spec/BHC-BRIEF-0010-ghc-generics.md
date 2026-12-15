# BHC-BRIEF-0010: GHC.Generics

**Status:** Accepted (2026-11-26); steps 1–2 implemented 2026-11-26
**Motivation:** the compatibility index. `data-default` (blocks 4) stops at
`instance GDefault U1` ("expected `U1 a`, found `U1`"), and
`transformers-compat` (a dependency of much of the transformer ecosystem)
stops at `from1`. `aeson`, `hashable` and `deepseq`'s generic defaults use
the same machinery.

## What exists

- `GHC.Generics` is a name table. Its types are placeholders of kind `*`
  without parameters (typeck `builtins.rs`, DefIds 12400–12430): `U1 :: U1`,
  `K1 :: a -> K1`, `M1 :: a -> M1`. So `instance GDefault U1` cannot be
  written at the right kind, and `K1 i a`, `M1 i c f` do not exist.
- `deriving Generic` generates `$derived_from_T` / `$derived_to_T`, which
  build and take apart `M1`/`K1`/`:*:`/`L1`/`R1` values. It emits no `Rep`
  instance and no metadata, so nothing can compute `Rep T`, and code that is
  generic over `Rep a` has no instance to resolve.
- typeck has associated type families with reduction (BHC Phase 9.10),
  user-class dictionary passing with instance contexts, and (per the
  `data-default` error) parses `default` method signatures.

## Proposal

### 1. The representation types as Haskell

A bundled `GHC.Generics` module, as GHC's: `V1 p`, `U1 p`, `Par1 p`,
`Rec1 f p`, `K1 i c p`, `M1 i c f p`, `(f :+: g) p`, `(f :*: g) p`,
`(f :.: g) p`, the tags `R`, `D`, `C`, `S`, the synonyms `Rec0`, `D1`, `C1`,
`S1`, and

```haskell
class Generic a where
  type Rep a :: Type -> Type
  from :: a -> Rep a x
  to   :: Rep a x -> a

class Generic1 f where
  type Rep1 f :: k -> Type
  from1 :: f a -> Rep1 f a
  to1   :: Rep1 f a -> f a
```

with `Functor`, `Eq`, `Show` instances where base has them. The
placeholders in typeck and bhc-lower go.

### 2. Metadata without type-level strings

GHC describes constructors with promoted type-level metadata
(`'MetaData "T" "M" "pkg" 'False`) read back through `KnownSymbol`. bhc has
no type-level strings, so this follows GHC before 8.0. Deriving emits empty
types per data type, constructor and field, with instances of the metadata
classes:

```haskell
data MD_T; data MC_T_A; data MS_T_A_0
instance Datatype MD_T where datatypeName _ = "T"; moduleName _ = "M"
instance Constructor MC_T_A where conName _ = "A"; conIsRecord _ = …
instance Selector MS_T_A_0 where selName _ = "field"
```

`Datatype`, `Constructor` and `Selector` keep base's methods
(`datatypeName`, `moduleName`, `packageName`, `isNewtype`, `conName`,
`conFixity`, `conIsRecord`, `selName`, …), so code that reads metadata
works unchanged. Code that pattern-matches on `'MetaData …` at the type
level does not; that is rare outside generic-programming libraries.

### 3. Deriving emits `Rep`

`deriving Generic` adds the associated `type Rep T = D1 MD_T (C1 MC_T_A
(S1 MS_T_A_0 (Rec0 Int) :*: …) :+: …)`, balanced as GHC balances sums and
products, plus the metadata of §2. `from`/`to` keep their current shape,
retyped to the real constructors. `deriving Generic1` adds `Rep1`, with
`Par1`/`Rec1`/`:.:` for the last parameter.

### 4. Dispatch

With real types, `GDefault (Rep T)` reduces to a concrete nest of
representation types. The existing dictionary construction (an instance's
context resolved recursively) builds its dictionary. Runtime
representations: `M1`, `K1`, `Par1`, `Rec1` and `Comp1` are newtypes, so
identity at run time; `U1`, `:*:`, `L1`/`R1` are ordinary constructors.

## Order and tests

1. The module, §1, with the placeholders removed. `data-default`'s
   `Internal` module type-checks.
2. Deriving, §2–3. Fixture against GHC: a generic `GDefault` and a generic
   show (`conName`, `selName`) over a sum, a product and a record.
   `data-default` builds and `def :: T` works.
3. `Generic1` (§3). `transformers-compat` builds.

Each step runs native e2e in both IO models, the pandoc chain, and WASM.
Pandoc derives `Generic` in many types and stubs its consumers, so step 2
is where it can regress.

## Risks

- **Kind polymorphism.** `Rep1 f :: k -> Type` and `M1 i c (f :: k -> Type)`
  are poly-kinded in base. bhc's kinds are simple, so they are written at
  `Type -> Type` (enough for `Generic1` of ordinary functors).
- **Compile time and code size.** Every `deriving Generic` grows by its
  `Rep` type and metadata instances. Pandoc derives it on many types.
- **Type-family reduction depth.** A large `Rep` is a deep type. If
  reduction or unification is slow on it, sums and products may need to
  stay balanced (as above) rather than right-nested.

## Implementation status (2026-11-26)

Steps 1 and 2 are in, with fixture `tier3_io/generics_rep` (closure IO
model).

- **Module.** `GHC.Generics` is bundled Haskell. Under the closure model
  the placeholders are no longer bound; the eager model keeps them.
- **Rep.** The metadata is carried in type names (`$MD|T|Module|newtype`,
  `$MC|Con|infix|record`, `$MS|field`), not in generated declarations.
  `bhc_hir::generic_rep` builds `Rep T`, shared by typeck (the derived
  instance's associated type) and hir-to-core (`reduce_generic_rep` before
  dictionary resolution). The `Datatype`/`Constructor`/`Selector`
  dictionaries are built from the names (`generic_metadata_dict`).
- **Dispatch.** `Generic` is dictionary-passed. Unification no longer
  decomposes an over-applied family (`Rep a x`), the lenient method matcher
  skips `Rep`, and instance contexts with two dictionaries of one class map
  their occurrences to the head's variables.
- **DefaultSignatures** were needed for the generic default and are
  implemented (parser → `ValueDef.sig` → `default_constraints`).
- **Not yet.** `Generic1` (step 3). A `Show c` context inside a user-class
  instance (`instance Show c => GShow (K1 i c)`) has no evidence of `c`, as
  BHC-BRIEF-0008 noted for helpers. Under `-c`, a bundled module's builtin-class
  instances (`Monoid Any`) are not found; that blocks `data-default`, and
  predates this work.
