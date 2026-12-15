# BHC-BRIEF-0012: Type identity for same-named types

**Status:** whole-program builds and multi-file `check` implemented 2026-12-03; `-c` is open

## The gap

A type constructor is its bare name (`TyCon { name, kind }`). Two modules
that each declare a `Tok` therefore declare one type, as far as the checker
and code generation can tell.

Measured at cec89309, with `data Tok = TA Int | TB` in `X1` and `data Tok =
Num Int | Sym Char` in `X2`:

- Code generation's ten derived-method tables (`derived_show_fns`,
  `derived_eq_fns`, …) are keyed by that name. In a whole-program build,
  `print t2` with `t2 = Sym 'x'` from `X2` prints `TB`; comparisons run the
  other type's code too.
- Under `-c`, derived methods of a name that two interfaces define are not
  declared (cec89309), so such a type keeps the older fallback, which
  compares addresses.
- The checker unifies the two: see "Soundness" below.

In the pandoc sources and the dependencies the chain builds, 43 type names
are declared more than once (a textual count of top-level `data`/`newtype`
lines).

## Soundness

`f :: X1.Tok -> String` applied to `X2.Sym 'x'` must be rejected. It is
accepted: see the repro under "Tests".

## Proposal

Give a colliding type a module-qualified internal name, and leave every other
type's name as it is.

1. **When.** A declared type whose name another visible module also declares.
   Under `-c` a module is compiled before its importers exist, so "colliding"
   cannot be decided at the declaration. The decision has to be the
   importer's, or every declared type has to be qualified.
2. **Two shapes.**
   - *Importer renames.* A module seeing two `Tok`s gives each a distinct
     internal `TyCon` name (`X1.Tok`, `X2.Tok`), in the interface converter
     (`bhc-interface/src/convert.rs`) and `lower_type`
     (`bhc-lower/src/lower.rs`). Non-colliding programs are unchanged.
   - *Everything qualified.* `TyCon` gains an optional defining module, part
     of its equality. It is correct by construction, but touches every
     builtin comparison by name.
   The first is recommended to start with.
3. **Derived methods.** The tables are keyed by the internal name; the driver
   knows each symbol's module (`CompiledSymbol.llvm_name`).
4. **Messages** print the bare name unless two types share it.

## Risks

- Names are compared as text: about 186 places match on `Ty::Con(c)` and
  `c.name.as_str()` in one line (75 in hir-to-core, 56 in codegen). Most name
  builtin types, which never collide with a qualified name. Those that look
  up a user type by name must be found.
- A type re-exported by several modules must keep one identity: the
  declaring module, not the importing path.
- A library's saved bodies (`.bhc`) carry bare names. Copied into an importer
  that sees a collision, they need the same renaming.
- A user type with a builtin's name (`Map`, `Text`, `Seq`) is a collision
  with a builtin, and is out of scope for the first step.

## Order and tests

1. Checker and lowering. Test: the rejected program above; `X1.Tok` and
   `X2.Tok` used together.
2. Derived tables, whole-program, then `-c` (dropping cec89309's filter).
   Tests: the `print t2` program, two `Cell`s with `==` and `compare`.
3. Saved bodies.

Each step runs native e2e in both IO models, the pandoc chain with the ext
comparison, and WASM. The ext comparison is the one that caught the earlier
attempt.

## Implementation status (2026-12-03)

Whole-program builds: the driver has every module's source, so the collision
is known at the declaration after all. `bhc-driver/src/type_identity.rs`
resolves each module's type names through its imports and exports and renames
the colliding data types and newtypes to `Tok'X1` and `Tok'X2`. The parser
applies the renames where it builds a type (`bhc_parser::with_type_renames`),
and `rename_heads` to declaration heads and import and export lists, so the
checker, interfaces and derived-method tables see two names. This replaces
"importer renames" for these builds and needs no change to any table.

Open:

- `-c`, where the importer has only interfaces and saved bodies. cec89309's
  filter stays there.
- Collisions with a bundled library module's type (`Data.Functor.Sum` and
  `Data.Monoid`'s `Sum`) or a builtin.
- A single file whose imports bhc finds itself is not given the renames.
- `bhc check` with `--package-dir` roots is not given the renames.
- A class or synonym is not renamed, nor is a data family.
- The new name is visible where a type's name is shown (`typeOf`, generic
  metadata, error messages).
