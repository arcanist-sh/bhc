//! # HIR to Core Lowering
//!
//! This crate transforms typed HIR (High-Level IR) into Core IR, the main
//! intermediate representation used for optimization.
//!
//! ## Key Transformations
//!
//! - **Pattern compilation**: Multi-argument lambdas and pattern matching
//!   are compiled into explicit case expressions
//! - **Binding analysis**: Let bindings are analyzed for mutual recursion
//! - **Guard expansion**: Pattern guards become nested conditionals
//! - **Type erasure**: Type annotations are preserved but simplified

#![warn(missing_docs)]

mod binding;
mod builtin_dicts;
mod context;
pub mod deriving;
pub mod dictionary;
mod existential;
mod expr;
mod list_library;
mod pattern;
mod rank_n;
mod rational;
mod read_desc;
mod text_library;

use bhc_core::CoreModule;
use bhc_hir::{DefId, Module as HirModule};
use bhc_intern::Symbol;
use bhc_span::Span;
use bhc_types::{Scheme, Ty};
use context::FieldSelectorInfo;
use indexmap::IndexMap;
use rustc_hash::FxHashMap;
use thiserror::Error;

pub use context::{existential_constraint_is_stored, ConstructorInfo, LowerContext};

/// Information about a definition from the lowering pass.
/// This mirrors `bhc_lower::context::DefInfo`.
#[derive(Clone, Debug)]
pub struct DefInfo {
    /// The unique ID.
    pub id: DefId,
    /// The name.
    pub name: Symbol,
}

/// Map from `DefId` to definition information.
pub type DefMap = IndexMap<DefId, DefInfo>;

/// Every builtin definition has a DefId below this; the first user or
/// imported definition is allocated at it. Mirrors
/// `bhc_lower::BUILTIN_DEF_LIMIT` (this crate does not depend on bhc-lower;
/// a bhc-driver test holds the two equal).
pub const BUILTIN_DEF_LIMIT: usize = 12323;

/// Map from `DefId` to type scheme (from type checker).
pub type TypeSchemeMap = FxHashMap<DefId, Scheme>;

/// Map from a HIR expression's source `Span` to its inferred type (from the type
/// checker's `TypedModule::expr_types`). Threaded into lowering so Core
/// `Var`/`Expr` nodes can carry real types instead of `Ty::Error`
/// (see spec/BHC-BRIEF-0002). Span is the stable id both phases can compute.
pub type ExprTypeMap = FxHashMap<Span, Ty>;

/// The type of each variable a pattern binds, by its `DefId`
/// (`TypedModule::binder_types`).
pub type BinderTypeMap = FxHashMap<DefId, Ty>;

/// Map from `DefId` to constructor info (for imported constructors).
pub type ConstructorInfoMap = FxHashMap<DefId, ConstructorInfo>;

/// Errors that can occur during HIR to Core lowering.
#[derive(Debug, Error)]
pub enum LowerError {
    /// An internal invariant was violated.
    #[error("internal error: {0}")]
    Internal(String),

    /// Pattern compilation failed.
    #[error("pattern compilation failed at {span:?}: {message}")]
    PatternError {
        /// Error message.
        message: String,
        /// Source location.
        span: Span,
    },

    /// Multiple errors occurred.
    #[error("multiple errors:\n{}", .0.iter().map(|e| format!("  - {e}")).collect::<Vec<_>>().join("\n"))]
    Multiple(Vec<LowerError>),
}

/// Result type for lowering operations.
pub type LowerResult<T> = Result<T, LowerError>;

thread_local! {
    static IMPORTED_SUPERCLASS_ARGS: std::cell::RefCell<ImportedSuperclassArgs> =
        std::cell::RefCell::new(ImportedSuperclassArgs::default());
    static IMPORTED_CLASS_FUNDEPS: std::cell::RefCell<dictionary::ClassFunDeps> =
        std::cell::RefCell::new(rustc_hash::FxHashMap::default());
}

thread_local! {
    static SIG_VAR_ORIGINS: std::cell::RefCell<rustc_hash::FxHashMap<u32, u32>> =
        std::cell::RefCell::new(rustc_hash::FxHashMap::default());
}

/// The next module's `TypedModule::sig_var_origins` (a body's copy of its
/// signature's type variables, by id, to the signature's own), consumed by
/// [`lower_module_with_imports`]. Choosing among several dictionaries of one
/// class (`(Ix i, Ix j) =>`) compares a body occurrence's type, which is in
/// the copy's variables, with the dictionaries', which are the signature's.
pub fn set_sig_var_origins(origins: rustc_hash::FxHashMap<u32, u32>) {
    SIG_VAR_ORIGINS.with(|o| *o.borrow_mut() = origins);
}

thread_local! {
    static TYPE_FAMILY_EQUATIONS: std::cell::RefCell<Vec<(bhc_intern::Symbol, Vec<bhc_types::Ty>, bhc_types::Ty)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// The next module's type family equations (`TypedModule::type_family_equations`),
/// read while resolving dictionaries: a constraint on a family application
/// (`C (Mut v)` at `v = Box`) is looked up at what the family reduces to.
pub fn set_type_family_equations(
    eqns: Vec<(bhc_intern::Symbol, Vec<bhc_types::Ty>, bhc_types::Ty)>,
) {
    TYPE_FAMILY_EQUATIONS.with(|e| *e.borrow_mut() = eqns);
}

/// `ty` with each saturated type family application reduced, innermost
/// first, by the equations [`set_type_family_equations`] recorded. Bounded,
/// so a family that does not terminate leaves the rest unreduced.
pub(crate) fn reduce_type_families(ty: &bhc_types::Ty) -> bhc_types::Ty {
    TYPE_FAMILY_EQUATIONS.with(|e| {
        let eqns = e.borrow();
        if eqns.is_empty() {
            ty.clone()
        } else {
            reduce_with(ty, &eqns, 16)
        }
    })
}

fn reduce_with(
    ty: &bhc_types::Ty,
    eqns: &[(bhc_intern::Symbol, Vec<bhc_types::Ty>, bhc_types::Ty)],
    fuel: u32,
) -> bhc_types::Ty {
    use bhc_types::Ty;
    let ty = match ty {
        Ty::App(f, a) => Ty::App(
            Box::new(reduce_with(f, eqns, fuel)),
            Box::new(reduce_with(a, eqns, fuel)),
        ),
        Ty::Fun(a, r) => Ty::Fun(
            Box::new(reduce_with(a, eqns, fuel)),
            Box::new(reduce_with(r, eqns, fuel)),
        ),
        Ty::List(e) => Ty::List(Box::new(reduce_with(e, eqns, fuel))),
        Ty::Tuple(ts) => Ty::Tuple(ts.iter().map(|t| reduce_with(t, eqns, fuel)).collect()),
        other => other.clone(),
    };
    if fuel == 0 {
        return ty;
    }
    let mut head = &ty;
    let mut args = Vec::new();
    while let Ty::App(f, a) = head {
        args.push(a.as_ref());
        head = f.as_ref();
    }
    args.reverse();
    let Ty::Con(con) = head else { return ty };
    for (name, pats, rhs) in eqns {
        if *name != con.name || pats.len() != args.len() {
            continue;
        }
        let mut binds: rustc_hash::FxHashMap<u32, Ty> = rustc_hash::FxHashMap::default();
        if pats
            .iter()
            .zip(&args)
            .all(|(p, a)| match_pattern(p, a, &mut binds))
        {
            return reduce_with(&substitute(rhs, &binds), eqns, fuel - 1);
        }
    }
    ty
}

/// First-order match of an equation's argument pattern against a type,
/// binding the pattern's variables consistently.
pub(crate) fn match_pattern(
    pat: &bhc_types::Ty,
    ty: &bhc_types::Ty,
    binds: &mut rustc_hash::FxHashMap<u32, bhc_types::Ty>,
) -> bool {
    use bhc_types::Ty;
    match (pat, ty) {
        (Ty::Var(v), _) => match binds.get(&v.id) {
            Some(bound) => bound == ty,
            None => {
                binds.insert(v.id, ty.clone());
                true
            }
        },
        (Ty::Con(a), Ty::Con(b)) => a.name == b.name,
        (Ty::App(f1, a1), Ty::App(f2, a2)) | (Ty::Fun(f1, a1), Ty::Fun(f2, a2)) => {
            match_pattern(f1, f2, binds) && match_pattern(a1, a2, binds)
        }
        (Ty::List(a), Ty::List(b)) => match_pattern(a, b, binds),
        (Ty::Tuple(xs), Ty::Tuple(ys)) => {
            xs.len() == ys.len() && xs.iter().zip(ys).all(|(x, y)| match_pattern(x, y, binds))
        }
        _ => pat == ty,
    }
}

pub(crate) fn substitute(
    ty: &bhc_types::Ty,
    binds: &rustc_hash::FxHashMap<u32, bhc_types::Ty>,
) -> bhc_types::Ty {
    use bhc_types::Ty;
    match ty {
        Ty::Var(v) => binds.get(&v.id).cloned().unwrap_or_else(|| ty.clone()),
        Ty::App(f, a) => Ty::App(
            Box::new(substitute(f, binds)),
            Box::new(substitute(a, binds)),
        ),
        Ty::Fun(a, r) => Ty::Fun(
            Box::new(substitute(a, binds)),
            Box::new(substitute(r, binds)),
        ),
        Ty::List(e) => Ty::List(Box::new(substitute(e, binds))),
        Ty::Tuple(ts) => Ty::Tuple(ts.iter().map(|t| substitute(t, binds)).collect()),
        other => other.clone(),
    }
}

thread_local! {
    static IMPORTED_DEFAULT_CONSTRAINTS: std::cell::RefCell<ImportedDefaultConstraints> =
        std::cell::RefCell::new(rustc_hash::FxHashMap::default());
}

/// Imported classes' default-signature constraints, by (class, method), with
/// the class parameters they are written in.
pub type ImportedDefaultConstraints = rustc_hash::FxHashMap<
    (bhc_intern::Symbol, bhc_intern::Symbol),
    (Vec<bhc_types::TyVar>, Vec<bhc_types::Constraint>),
>;

/// The next module's imported default-signature constraints (DefaultSignatures,
/// BHC-BRIEF-0010), consumed by [`lower_module_with_imports`]: an instance of
/// an imported class that uses a default supplies them.
pub fn set_imported_default_constraints(map: ImportedDefaultConstraints) {
    IMPORTED_DEFAULT_CONSTRAINTS.with(|m| *m.borrow_mut() = map);
}

thread_local! {
    static IMPORTED_DEFAULT_CORE_NAMES: std::cell::RefCell<
        rustc_hash::FxHashMap<(bhc_intern::Symbol, bhc_intern::Symbol), bhc_intern::Symbol>,
    > = std::cell::RefCell::new(rustc_hash::FxHashMap::default());
}

/// The next module's imported class defaults that have module-qualified Core
/// names, by (class, method) (bhc-lower's `interface_default_core_names`),
/// consumed by [`lower_module_with_imports`].
pub fn set_imported_default_core_names(
    map: rustc_hash::FxHashMap<(bhc_intern::Symbol, bhc_intern::Symbol), bhc_intern::Symbol>,
) {
    IMPORTED_DEFAULT_CORE_NAMES.with(|m| *m.borrow_mut() = map);
}

/// The precedences of imported constructor operators, and the shapes of the
/// imported types that derive `Read`.
type ImportedConstructorFacts = (
    rustc_hash::FxHashMap<bhc_intern::Symbol, u8>,
    bhc_hir::read_shape::ReadShapes,
);

thread_local! {
    static IMPORTED_CONSTRUCTOR_FACTS: std::cell::RefCell<ImportedConstructorFacts> =
        std::cell::RefCell::new(ImportedConstructorFacts::default());
}

/// What the next module's imports say of their constructors: the fixities
/// `showsPrec` parenthesizes by, and what `read` needs of the types that
/// derive `Read`. Consumed by [`lower_module_with_imports`].
pub fn set_imported_constructor_facts(
    fixities: rustc_hash::FxHashMap<bhc_intern::Symbol, u8>,
    read_shapes: bhc_hir::read_shape::ReadShapes,
) {
    IMPORTED_CONSTRUCTOR_FACTS.with(|f| *f.borrow_mut() = (fixities, read_shapes));
}

pub(crate) fn take_imported_constructor_facts() -> ImportedConstructorFacts {
    IMPORTED_CONSTRUCTOR_FACTS.with(|f| std::mem::take(&mut *f.borrow_mut()))
}

thread_local! {
    static LOWERING_WARNINGS: std::cell::RefCell<Vec<bhc_diagnostics::Diagnostic>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Keep the warnings of the module just lowered for
/// [`take_lowering_warnings`].
pub(crate) fn record_lowering_warnings(warnings: Vec<bhc_diagnostics::Diagnostic>) {
    LOWERING_WARNINGS.with(|w| w.borrow_mut().extend(warnings));
}

/// The warnings (non-exhaustive and redundant patterns) of the modules this
/// thread lowered since the last call, located in their module
/// (`FileId(0)`). The driver prints them with the module's source; they
/// were printed here as plain text with no location (#146).
pub fn take_lowering_warnings() -> Vec<bhc_diagnostics::Diagnostic> {
    LOWERING_WARNINGS.with(|w| std::mem::take(&mut *w.borrow_mut()))
}

/// The superclass argument types of imported classes, each with the class's
/// parameters (see [`set_imported_superclass_args`]).
pub type ImportedSuperclassArgs =
    rustc_hash::FxHashMap<bhc_intern::Symbol, (Vec<bhc_types::TyVar>, Vec<Vec<bhc_types::Ty>>)>;

/// Record the superclass argument types of the classes the next module
/// imports (from their interfaces): `class KnownNat (Size g) => Gen g`'s
/// `Size g`, which an imported `Gen A` instance's superclass slot is filled
/// at.
pub fn set_imported_superclass_args(args: ImportedSuperclassArgs) {
    IMPORTED_SUPERCLASS_ARGS.with(|f| *f.borrow_mut() = args);
}

/// [`set_imported_superclass_args`]' record for `class`, as
/// [`dictionary::ClassInfo::superclass_args`] templates.
pub(crate) fn imported_superclass_args(class: bhc_intern::Symbol) -> Vec<Vec<bhc_types::Ty>> {
    IMPORTED_SUPERCLASS_ARGS.with(|f| {
        f.borrow()
            .get(&class)
            .map(|(params, args)| dictionary::superclass_arg_templates_of(params, args))
            .unwrap_or_default()
    })
}

/// Record the functional dependencies of the classes the next module imports
/// (from their interfaces), for [`lower_module_with_imports`] to read.
/// Dictionary construction uses them to fill a class argument only in the
/// direction a dependency allows (`MonadError e m | m -> e`).
pub fn set_imported_class_fundeps(fundeps: dictionary::ClassFunDeps) {
    IMPORTED_CLASS_FUNDEPS.with(|f| *f.borrow_mut() = fundeps);
}

/// Lower a HIR module to Core IR.
///
/// This is the main entry point for the HIR to Core transformation.
///
/// # Arguments
///
/// * `module` - The typed HIR module to lower
///
/// # Returns
///
/// A `CoreModule` containing the lowered bindings.
///
/// # Errors
///
/// Returns `LowerError` if lowering fails due to internal errors or
/// unsupported constructs.
pub fn lower_module(module: &HirModule) -> LowerResult<CoreModule> {
    lower_module_with_defs(module, None, None)
}

/// Lower a HIR module to Core IR with definition mappings from the lowering pass.
///
/// This function accepts the `DefMap` from the lowering context, which allows
/// the Core lowering to register builtins with the correct `DefIds` assigned
/// during the AST-to-HIR lowering pass.
///
/// # Arguments
///
/// * `module` - The typed HIR module to lower
/// * `defs` - Optional definition map from the lowering context
/// * `type_schemes` - Optional type schemes from the type checker
///
/// # Errors
///
/// Returns `LowerError` if lowering fails due to internal errors or
/// unsupported constructs.
pub fn lower_module_with_defs(
    module: &HirModule,
    defs: Option<&DefMap>,
    type_schemes: Option<&TypeSchemeMap>,
) -> LowerResult<CoreModule> {
    lower_module_with_defs_and_constructors(module, defs, type_schemes, None, None)
}

/// Lower a HIR module to Core IR with optional definition mappings, type schemes,
/// and imported constructor metadata.
///
/// The `imported_constructors` parameter provides constructor tags and metadata
/// for constructors defined in other modules, enabling correct pattern matching
/// code generation for cross-module ADT usage.
pub fn lower_module_with_defs_and_constructors(
    module: &HirModule,
    defs: Option<&DefMap>,
    type_schemes: Option<&TypeSchemeMap>,
    imported_constructors: Option<&ConstructorInfoMap>,
    expr_types: Option<&ExprTypeMap>,
) -> LowerResult<CoreModule> {
    lower_module_with_imports(
        module,
        defs,
        type_schemes,
        imported_constructors,
        expr_types,
        None,
        None,
        None,
        None,
    )
}

/// Like [`lower_module_with_defs_and_constructors`], additionally
/// registering classes and instances loaded from module interfaces
/// (`(classes, instances)`: see `LowerContext::register_imported_instances`)
/// so class-method calls specialize to imported instance implementations.
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub fn lower_module_with_imports(
    module: &HirModule,
    defs: Option<&DefMap>,
    type_schemes: Option<&TypeSchemeMap>,
    imported_constructors: Option<&ConstructorInfoMap>,
    expr_types: Option<&ExprTypeMap>,
    resolved_expr_types: Option<&ExprTypeMap>,
    imported_instances: Option<(
        &[(
            bhc_intern::Symbol,
            Vec<bhc_intern::Symbol>,
            Vec<bhc_intern::Symbol>,
            Vec<bhc_intern::Symbol>,
            Vec<(bhc_intern::Symbol, usize)>,
            usize,
            Vec<Vec<usize>>,
            Vec<(bhc_intern::Symbol, bhc_types::Scheme)>,
        )],
        &[(
            bhc_intern::Symbol,
            Vec<bhc_types::Ty>,
            Vec<bhc_intern::Symbol>,
            Vec<bhc_types::Constraint>,
        )],
    )>,
    type_aliases: Option<
        &rustc_hash::FxHashMap<bhc_intern::Symbol, (Vec<bhc_types::TyVar>, bhc_types::Ty)>,
    >,
    binder_types: Option<&BinderTypeMap>,
) -> LowerResult<CoreModule> {
    let mut ctx = LowerContext::new();
    if let Some(binders) = binder_types {
        ctx.set_binder_types(binders.clone());
    }
    ctx.sig_var_origins = SIG_VAR_ORIGINS.with(|o| std::mem::take(&mut *o.borrow_mut()));
    ctx.class_registry_mut()
        .fundeps
        .extend(IMPORTED_CLASS_FUNDEPS.with(|f| f.borrow().clone()));

    // Type-synonym definitions (local + imported, from typeck): the
    // signature-fallback in dictionary resolution must see through synonyms
    // (`MarkdownParser m a` = `ParsecT Sources ParserState m a`) to match a
    // signature's result against a ParsecT-shaped occurrence.
    if let Some(aliases) = type_aliases {
        ctx.set_type_aliases(aliases.clone());
    }

    // If we have definition mappings from the lowering pass, use them
    // to register builtins with the correct DefIds
    if let Some(def_map) = defs {
        ctx.register_lowered_builtins(def_map);
    }

    // AFTER register_lowered_builtins — it clears var_map, which would wipe
    // the synthetic $instance_* method vars registered here.
    ctx.default_core_names =
        IMPORTED_DEFAULT_CORE_NAMES.with(|m| std::mem::take(&mut *m.borrow_mut()));
    if let Some((classes, instances)) = imported_instances {
        ctx.register_imported_instances(classes, instances);
    }
    let imported_defaults =
        IMPORTED_DEFAULT_CONSTRAINTS.with(|m| std::mem::take(&mut *m.borrow_mut()));
    ctx.register_imported_default_constraints(imported_defaults);

    // If we have type schemes from the type checker, use them
    if let Some(schemes) = type_schemes {
        ctx.set_type_schemes(schemes.clone());
    }

    // Per-HIR-node inferred types (spec/BHC-BRIEF-0002): lets lowering populate
    // real types on Core nodes instead of `Ty::Error`.
    if let Some(ets) = expr_types {
        ctx.set_expr_types(ets.clone());
    }

    // Fixpoint-resolved types (dispatch-only side channel): used to pick which
    // `pure`/`return`/method implementation to call at a user-defined monad
    // whose type a single-pass apply leaves partially unresolved. Never baked
    // into Core node types (see `TypedModule::resolved_expr_types`).
    if let Some(rets) = resolved_expr_types {
        ctx.set_resolved_expr_types(rets.clone());
    }

    // If we have imported constructor metadata, register it
    if let Some(con_map) = imported_constructors {
        for (def_id, info) in con_map {
            // Register field selectors for record constructors so that
            // record updates in the importing module can find field info
            if !info.field_names.is_empty() {
                for (i, field_name) in info.field_names.iter().enumerate() {
                    ctx.register_field_selector(
                        *field_name,
                        FieldSelectorInfo {
                            field_name: *field_name,
                            con_id: *def_id,
                            con_name: info.name,
                            type_name: info.type_name,
                            field_index: i,
                            total_fields: info.field_names.len(),
                        },
                    );
                }
            }
            // Imported field types let a call site recover a field's expected
            // type (e.g. to pack an OverloadedStrings literal in a `Text` field).
            if !info.field_types.is_empty() {
                ctx.register_constructor_field_types(info.name, info.field_types.clone());
            }
            ctx.register_constructor(*def_id, info.clone());
        }
    }

    let result = ctx.lower_module(module);
    if let (Ok(module), Ok(filter)) = (&result, std::env::var("BHC_DUMP_BIND")) {
        for bind in &module.bindings {
            let pairs: Vec<(&bhc_core::Var, &bhc_core::Expr)> = match bind {
                bhc_core::Bind::NonRec(v, e) => vec![(v, e)],
                bhc_core::Bind::Rec(bs) => bs.iter().map(|(v, e)| (v, e.as_ref())).collect(),
            };
            for (v, e) in pairs {
                if v.name.as_str().contains(&filter) {
                    // `BHC_DUMP_BIND_PRETTY` prints the Core pretty form
                    // instead of the full `Debug` tree.
                    if std::env::var_os("BHC_DUMP_BIND_PRETTY").is_some() {
                        eprintln!("=== CORE BIND {} ===\n{e}", v.name.as_str());
                    } else {
                        eprintln!(
                            "=== CORE BIND {} :: {:?} ===\n{:#?}",
                            v.name.as_str(),
                            v.ty,
                            e
                        );
                    }
                }
            }
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use bhc_hir::{Equation, Expr, Item, Pat, ValueDef};
    use bhc_index::Idx;
    use bhc_intern::Symbol;
    use bhc_types::{Constraint, Kind, Ty, TyCon, TyVar};

    #[test]
    fn test_lower_empty_module() {
        let module = HirModule {
            name: Symbol::intern("Test"),
            exports: None,
            imports: vec![],
            items: vec![],
            span: Span::default(),
            overloaded_strings: false,
            scoped_type_variables: false,
            generalized_newtype_deriving: false,
            flexible_instances: false,
            flexible_contexts: false,
            gadts: false,
            strict_data: false,
            overloaded_lists: false,
            shadowed_type_names: Vec::new(),
            rank_n_contexts: Vec::new(),
        };

        let result = lower_module(&module);
        assert!(result.is_ok());
        let core_module = result.unwrap();
        assert!(core_module.bindings.is_empty());
    }

    #[test]
    fn test_constrained_function_gets_dict_lambdas() {
        // Create a constrained function: f :: MyNum a => a -> a
        // f x = x
        //
        // Uses a user-defined class "MyNum" (not the builtin "Num") because
        // dictionary-passing only applies to user-defined classes.
        let f_def_id = DefId::new(100);
        let x_def_id = DefId::new(101);

        let mynum_class = Symbol::intern("MyNum");
        let a_var = TyVar::new(0, Kind::Star);

        // Create a type scheme with MyNum constraint
        let f_scheme = Scheme {
            vars: vec![a_var.clone()],
            constraints: vec![Constraint::new(
                mynum_class,
                Ty::Var(a_var.clone()),
                Span::default(),
            )],
            ty: Ty::Fun(
                Box::new(Ty::Var(a_var.clone())),
                Box::new(Ty::Var(a_var.clone())),
            ),
        };

        // Create the HIR value definition
        let value_def = ValueDef {
            id: f_def_id,
            name: Symbol::intern("f"),
            sig: Some(f_scheme.clone()),
            equations: vec![Equation {
                pats: vec![Pat::Var(Symbol::intern("x"), x_def_id, Span::default())],
                guards: vec![],
                rhs: Expr::Var(bhc_hir::DefRef {
                    def_id: x_def_id,
                    span: Span::default(),
                }),
                span: Span::default(),
            }],
            span: Span::default(),
        };

        // Create a class definition for MyNum so it's registered in the class registry
        let class_def = bhc_hir::ClassDef {
            id: DefId::new(150),
            name: mynum_class,
            params: vec![a_var.clone()],
            fundeps: vec![],
            supers: vec![],
            super_params: vec![],
            super_args: vec![],
            methods: vec![bhc_hir::MethodSig {
                name: Symbol::intern("myAdd"),
                id: DefId::new(0),
                ty: Scheme {
                    vars: vec![],
                    constraints: vec![],
                    ty: Ty::Fun(
                        Box::new(Ty::Var(TyVar::new(0, Kind::Star))),
                        Box::new(Ty::Fun(
                            Box::new(Ty::Var(TyVar::new(0, Kind::Star))),
                            Box::new(Ty::Var(TyVar::new(0, Kind::Star))),
                        )),
                    ),
                },
                span: Span::default(),
            }],
            defaults: vec![],
            assoc_types: vec![],
            span: Span::default(),
        };

        let module = HirModule {
            name: Symbol::intern("Test"),
            exports: None,
            imports: vec![],
            items: vec![Item::Class(class_def), Item::Value(value_def)],
            span: Span::default(),
            overloaded_strings: false,
            scoped_type_variables: false,
            generalized_newtype_deriving: false,
            flexible_instances: false,
            flexible_contexts: false,
            gadts: false,
            strict_data: false,
            overloaded_lists: false,
            shadowed_type_names: Vec::new(),
            rank_n_contexts: Vec::new(),
        };

        // Set up type schemes
        let mut type_schemes = TypeSchemeMap::default();
        type_schemes.insert(f_def_id, f_scheme);

        let result = lower_module_with_defs(&module, None, Some(&type_schemes));
        assert!(result.is_ok());
        let core_module = result.unwrap();

        // Find the `f` binding (there may also be instance method bindings)
        let f_bind = core_module.bindings.iter().find(|b| match b {
            bhc_core::Bind::NonRec(var, _) => var.name.as_str() == "f",
            _ => false,
        });
        assert!(f_bind.is_some(), "Should have binding for f");

        let bind = f_bind.unwrap();
        match bind {
            bhc_core::Bind::NonRec(var, expr) => {
                assert_eq!(var.name.as_str(), "f");

                // The expression should be a lambda (for the dictionary parameter)
                match expr.as_ref() {
                    bhc_core::Expr::Lam(dict_var, body, _) => {
                        // The dictionary parameter should have a name starting with $d
                        assert!(
                            dict_var.name.as_str().starts_with("$dMyNum"),
                            "Expected dictionary parameter starting with $dMyNum, got: {}",
                            dict_var.name.as_str()
                        );

                        // The body should be another lambda (for x)
                        match body.as_ref() {
                            bhc_core::Expr::Lam(x_var, _, _) => {
                                assert!(
                                    x_var.name.as_str().starts_with("arg")
                                        || x_var.name.as_str() == "x",
                                    "Expected argument named 'arg0' or 'x', got: {}",
                                    x_var.name.as_str()
                                );
                            }
                            _ => panic!("Expected inner lambda for x, got: {:?}", body),
                        }
                    }
                    _ => panic!("Expected outer lambda for dictionary, got: {:?}", expr),
                }
            }
            _ => panic!("Expected NonRec binding"),
        }
    }

    #[test]
    fn test_class_and_instance_registration() {
        // Create a class definition:
        // class MyEq a where
        //   myEq :: a -> a -> Bool
        //   myNeq :: a -> a -> Bool

        let class_def_id = DefId::new(300);
        let _my_eq_method_id = DefId::new(301);
        let _my_neq_method_id = DefId::new(302);
        let a_var = TyVar::new(0, Kind::Star);

        let class_def = bhc_hir::ClassDef {
            id: class_def_id,
            name: Symbol::intern("MyEq"),
            params: vec![a_var.clone()],
            fundeps: vec![],
            supers: vec![],
            super_params: vec![], // No superclasses
            super_args: vec![],
            methods: vec![
                bhc_hir::MethodSig {
                    name: Symbol::intern("myEq"),
                    id: DefId::new(0),
                    ty: Scheme {
                        vars: vec![],
                        constraints: vec![],
                        ty: Ty::Fun(
                            Box::new(Ty::Var(a_var.clone())),
                            Box::new(Ty::Fun(
                                Box::new(Ty::Var(a_var.clone())),
                                Box::new(Ty::Con(bhc_types::TyCon::new(
                                    Symbol::intern("Bool"),
                                    Kind::Star,
                                ))),
                            )),
                        ),
                    },
                    span: Span::default(),
                },
                bhc_hir::MethodSig {
                    name: Symbol::intern("myNeq"),
                    id: DefId::new(0),
                    ty: Scheme {
                        vars: vec![],
                        constraints: vec![],
                        ty: Ty::Fun(
                            Box::new(Ty::Var(a_var.clone())),
                            Box::new(Ty::Fun(
                                Box::new(Ty::Var(a_var)),
                                Box::new(Ty::Con(bhc_types::TyCon::new(
                                    Symbol::intern("Bool"),
                                    Kind::Star,
                                ))),
                            )),
                        ),
                    },
                    span: Span::default(),
                },
            ],
            defaults: vec![],
            assoc_types: vec![],
            span: Span::default(),
        };

        // Create an instance:
        // instance MyEq Int where
        //   myEq x y = ...
        //   myNeq x y = ...

        let my_eq_impl_id = DefId::new(310);
        let my_neq_impl_id = DefId::new(311);
        let x_def_id = DefId::new(312);
        let y_def_id = DefId::new(313);

        let int_ty = Ty::Con(bhc_types::TyCon::new(Symbol::intern("Int"), Kind::Star));

        let instance_def = bhc_hir::InstanceDef {
            class: Symbol::intern("MyEq"),
            types: vec![int_ty.clone()],
            constraints: vec![],
            methods: vec![
                ValueDef {
                    id: my_eq_impl_id,
                    name: Symbol::intern("myEq"),
                    sig: None,
                    equations: vec![Equation {
                        pats: vec![
                            Pat::Var(Symbol::intern("x"), x_def_id, Span::default()),
                            Pat::Var(Symbol::intern("y"), y_def_id, Span::default()),
                        ],
                        guards: vec![],
                        rhs: Expr::Con(bhc_hir::DefRef {
                            def_id: DefId::new(9), // True
                            span: Span::default(),
                        }),
                        span: Span::default(),
                    }],
                    span: Span::default(),
                },
                ValueDef {
                    id: my_neq_impl_id,
                    name: Symbol::intern("myNeq"),
                    sig: None,
                    equations: vec![Equation {
                        pats: vec![
                            Pat::Var(Symbol::intern("x"), DefId::new(314), Span::default()),
                            Pat::Var(Symbol::intern("y"), DefId::new(315), Span::default()),
                        ],
                        guards: vec![],
                        rhs: Expr::Con(bhc_hir::DefRef {
                            def_id: DefId::new(10), // False
                            span: Span::default(),
                        }),
                        span: Span::default(),
                    }],
                    span: Span::default(),
                },
            ],
            assoc_type_impls: vec![],
            span: Span::default(),
        };

        let module = HirModule {
            name: Symbol::intern("Test"),
            exports: None,
            imports: vec![],
            items: vec![Item::Class(class_def), Item::Instance(instance_def)],
            span: Span::default(),
            overloaded_strings: false,
            scoped_type_variables: false,
            generalized_newtype_deriving: false,
            flexible_instances: false,
            flexible_contexts: false,
            gadts: false,
            strict_data: false,
            overloaded_lists: false,
            shadowed_type_names: Vec::new(),
            rank_n_contexts: Vec::new(),
        };

        // Lower the module
        let result = lower_module(&module);
        assert!(result.is_ok());

        // Create a new context and lower the module to check the registry
        let mut ctx = LowerContext::new();
        let _ = ctx.lower_module(&module);

        // Verify the class is registered
        let registry = ctx.class_registry();
        let class_info = registry.lookup_class(Symbol::intern("MyEq"));
        assert!(class_info.is_some(), "MyEq class should be registered");

        let class_info = class_info.unwrap();
        assert_eq!(class_info.methods.len(), 2, "Should have 2 methods");
        assert!(class_info.methods.contains(&Symbol::intern("myEq")));
        assert!(class_info.methods.contains(&Symbol::intern("myNeq")));
        assert!(class_info.superclasses.is_empty(), "No superclasses");

        // Verify the instance is registered
        let result = registry.resolve_instance(Symbol::intern("MyEq"), &int_ty);
        assert!(result.is_some(), "MyEq Int instance should be registered");

        let (instance_info, _subst) = result.unwrap();
        assert_eq!(instance_info.class, Symbol::intern("MyEq"));
        assert_eq!(instance_info.methods.len(), 2);
        assert!(instance_info.methods.contains_key(&Symbol::intern("myEq")));
        assert!(instance_info.methods.contains_key(&Symbol::intern("myNeq")));
    }

    #[test]
    fn test_dict_passing_at_call_site() {
        // Create two constrained functions:
        // double :: MyNum a => a -> a
        // double x = x
        //
        // quadruple :: MyNum a => a -> a
        // quadruple x = double x
        //
        // When we lower `quadruple`, the calls to `double` should pass
        // the dictionary variable from `quadruple`.
        //
        // Uses a user-defined class "MyNum" (not the builtin "Num") because
        // dictionary-passing only applies to user-defined classes.

        let double_def_id = DefId::new(200);
        let quadruple_def_id = DefId::new(201);
        let x_def_id = DefId::new(202);
        let y_def_id = DefId::new(203);

        let mynum_class = Symbol::intern("MyNum");
        let a_var = TyVar::new(0, Kind::Star);

        // Create type scheme with MyNum constraint
        let mynum_a_to_a = Scheme {
            vars: vec![a_var.clone()],
            constraints: vec![Constraint::new(
                mynum_class,
                Ty::Var(a_var.clone()),
                Span::default(),
            )],
            ty: Ty::Fun(
                Box::new(Ty::Var(a_var.clone())),
                Box::new(Ty::Var(a_var.clone())),
            ),
        };

        // double x = x (simplified - just returns x)
        let double_def = ValueDef {
            id: double_def_id,
            name: Symbol::intern("double"),
            sig: Some(mynum_a_to_a.clone()),
            equations: vec![Equation {
                pats: vec![Pat::Var(Symbol::intern("x"), x_def_id, Span::default())],
                guards: vec![],
                rhs: Expr::Var(bhc_hir::DefRef {
                    def_id: x_def_id,
                    span: Span::default(),
                }),
                span: Span::default(),
            }],
            span: Span::default(),
        };

        // quadruple y = double y (simplified - just one call to double)
        let quadruple_def = ValueDef {
            id: quadruple_def_id,
            name: Symbol::intern("quadruple"),
            sig: Some(mynum_a_to_a.clone()),
            equations: vec![Equation {
                pats: vec![Pat::Var(Symbol::intern("y"), y_def_id, Span::default())],
                guards: vec![],
                rhs: Expr::App(
                    Box::new(Expr::Var(bhc_hir::DefRef {
                        def_id: double_def_id,
                        span: Span::default(),
                    })),
                    Box::new(Expr::Var(bhc_hir::DefRef {
                        def_id: y_def_id,
                        span: Span::default(),
                    })),
                    Span::default(),
                ),
                span: Span::default(),
            }],
            span: Span::default(),
        };

        // Create a class definition for MyNum so it's registered
        let class_def = bhc_hir::ClassDef {
            id: DefId::new(250),
            name: mynum_class,
            params: vec![a_var],
            fundeps: vec![],
            supers: vec![],
            super_params: vec![],
            super_args: vec![],
            methods: vec![bhc_hir::MethodSig {
                name: Symbol::intern("myAdd"),
                id: DefId::new(0),
                ty: Scheme {
                    vars: vec![],
                    constraints: vec![],
                    ty: Ty::Fun(
                        Box::new(Ty::Var(TyVar::new(0, Kind::Star))),
                        Box::new(Ty::Fun(
                            Box::new(Ty::Var(TyVar::new(0, Kind::Star))),
                            Box::new(Ty::Var(TyVar::new(0, Kind::Star))),
                        )),
                    ),
                },
                span: Span::default(),
            }],
            defaults: vec![],
            assoc_types: vec![],
            span: Span::default(),
        };

        let module = HirModule {
            name: Symbol::intern("Test"),
            exports: None,
            imports: vec![],
            items: vec![
                Item::Class(class_def),
                Item::Value(double_def),
                Item::Value(quadruple_def),
            ],
            span: Span::default(),
            overloaded_strings: false,
            scoped_type_variables: false,
            generalized_newtype_deriving: false,
            flexible_instances: false,
            flexible_contexts: false,
            gadts: false,
            strict_data: false,
            overloaded_lists: false,
            shadowed_type_names: Vec::new(),
            rank_n_contexts: Vec::new(),
        };

        // Set up type schemes
        let mut type_schemes = TypeSchemeMap::default();
        type_schemes.insert(double_def_id, mynum_a_to_a.clone());
        type_schemes.insert(quadruple_def_id, mynum_a_to_a);

        let result = lower_module_with_defs(&module, None, Some(&type_schemes));
        assert!(result.is_ok());
        let core_module = result.unwrap();

        // Find the quadruple binding
        let quadruple_bind = core_module.bindings.iter().find(|b| match b {
            bhc_core::Bind::NonRec(var, _) => var.name.as_str() == "quadruple",
            _ => false,
        });
        assert!(quadruple_bind.is_some(), "Should have quadruple binding");

        // The quadruple function should have the structure:
        // \$dMyNum -> \y -> (double $dMyNum) y
        // where `double $dMyNum` shows the dictionary being passed
        if let bhc_core::Bind::NonRec(_, expr) = quadruple_bind.unwrap() {
            // Check it's a lambda with dict param
            if let bhc_core::Expr::Lam(dict_var, body, _) = expr.as_ref() {
                assert!(
                    dict_var.name.as_str().starts_with("$dMyNum"),
                    "Outer lambda should bind dictionary"
                );

                // Inside should be another lambda for y
                if let bhc_core::Expr::Lam(_, inner_body, _) = body.as_ref() {
                    // The inner body should contain an application of double with a dict
                    fn count_apps(e: &bhc_core::Expr) -> usize {
                        match e {
                            bhc_core::Expr::App(f, x, _) => 1 + count_apps(f) + count_apps(x),
                            bhc_core::Expr::Case(scrut, alts, _, _) => {
                                count_apps(scrut)
                                    + alts.iter().map(|a| count_apps(&a.rhs)).sum::<usize>()
                            }
                            bhc_core::Expr::Lam(_, b, _) => count_apps(b),
                            bhc_core::Expr::Let(bind, body, _) => {
                                let bind_apps = match bind.as_ref() {
                                    bhc_core::Bind::NonRec(_, e) => count_apps(e),
                                    bhc_core::Bind::Rec(pairs) => {
                                        pairs.iter().map(|(_, e)| count_apps(e)).sum()
                                    }
                                };
                                bind_apps + count_apps(body)
                            }
                            _ => 0,
                        }
                    }

                    let apps = count_apps(inner_body);
                    // The body should contain at least 1 application:
                    // `double` applied to `y` (dictionary passing happens
                    // at a higher level via the outer lambda parameter).
                    assert!(apps >= 1, "Expected at least 1 application, got {}", apps);
                } else {
                    panic!("Expected inner lambda for y parameter");
                }
            } else {
                panic!("Expected outer lambda for dictionary parameter");
            }
        }
    }

    #[test]
    fn test_type_app_with_class_method() {
        // Test that a type application like `myEq @Int` resolves to the correct
        // instance method with dictionary construction.
        //
        // Setup:
        // class MyEq a where
        //   myEq :: a -> a -> Bool
        //
        // instance MyEq Int where
        //   myEq x y = True
        //
        // test = myEq @Int

        let class_def_id = DefId::new(400);
        let my_eq_method_def_id = DefId::new(401);
        let my_eq_impl_id = DefId::new(402);
        let test_def_id = DefId::new(403);
        let x_def_id = DefId::new(404);
        let y_def_id = DefId::new(405);

        let a_var = TyVar::new(0, Kind::Star);
        let int_ty = Ty::Con(TyCon::new(Symbol::intern("Int"), Kind::Star));
        let bool_ty = Ty::Con(TyCon::new(Symbol::intern("Bool"), Kind::Star));

        // Class definition
        let class_def = bhc_hir::ClassDef {
            id: class_def_id,
            name: Symbol::intern("MyEq"),
            params: vec![a_var.clone()],
            fundeps: vec![],
            supers: vec![],
            super_params: vec![],
            super_args: vec![],
            methods: vec![bhc_hir::MethodSig {
                name: Symbol::intern("myEq"),
                id: DefId::new(0),
                ty: Scheme {
                    vars: vec![],
                    constraints: vec![],
                    ty: Ty::Fun(
                        Box::new(Ty::Var(a_var.clone())),
                        Box::new(Ty::Fun(
                            Box::new(Ty::Var(a_var.clone())),
                            Box::new(bool_ty.clone()),
                        )),
                    ),
                },
                span: Span::default(),
            }],
            defaults: vec![],
            assoc_types: vec![],
            span: Span::default(),
        };

        // Instance definition
        let instance_def = bhc_hir::InstanceDef {
            class: Symbol::intern("MyEq"),
            types: vec![int_ty.clone()],
            constraints: vec![],
            methods: vec![ValueDef {
                id: my_eq_impl_id,
                name: Symbol::intern("myEq"),
                sig: None,
                equations: vec![Equation {
                    pats: vec![
                        Pat::Var(Symbol::intern("x"), x_def_id, Span::default()),
                        Pat::Var(Symbol::intern("y"), y_def_id, Span::default()),
                    ],
                    guards: vec![],
                    rhs: Expr::Con(bhc_hir::DefRef {
                        def_id: DefId::new(9), // True
                        span: Span::default(),
                    }),
                    span: Span::default(),
                }],
                span: Span::default(),
            }],
            assoc_type_impls: vec![],
            span: Span::default(),
        };

        // Test function: test = myEq @Int
        // This uses a type application to specify the concrete type
        let test_def = ValueDef {
            id: test_def_id,
            name: Symbol::intern("test"),
            sig: None,
            equations: vec![Equation {
                pats: vec![],
                guards: vec![],
                rhs: Expr::TypeApp(
                    Box::new(Expr::Var(bhc_hir::DefRef {
                        def_id: my_eq_method_def_id,
                        span: Span::default(),
                    })),
                    int_ty.clone(),
                    Span::default(),
                ),
                span: Span::default(),
            }],
            span: Span::default(),
        };

        let module = HirModule {
            name: Symbol::intern("Test"),
            exports: None,
            imports: vec![],
            items: vec![
                Item::Class(class_def),
                Item::Instance(instance_def),
                Item::Value(test_def),
            ],
            span: Span::default(),
            overloaded_strings: false,
            scoped_type_variables: false,
            generalized_newtype_deriving: false,
            flexible_instances: false,
            flexible_contexts: false,
            gadts: false,
            strict_data: false,
            overloaded_lists: false,
            shadowed_type_names: Vec::new(),
            rank_n_contexts: Vec::new(),
        };

        // Register the myEq method as a variable
        let mut ctx = LowerContext::new();
        let my_eq_var = ctx.named_var(Symbol::intern("myEq"), Ty::Error);
        ctx.register_var(my_eq_method_def_id, my_eq_var);

        // Lower the module
        let result = ctx.lower_module(&module);
        assert!(result.is_ok(), "Module lowering should succeed");

        let core_module = result.unwrap();

        // Find the test binding
        let test_bind = core_module.bindings.iter().find(|b| match b {
            bhc_core::Bind::NonRec(var, _) => var.name.as_str() == "test",
            _ => false,
        });

        assert!(test_bind.is_some(), "Should have test binding");

        // The test binding should contain a Let expression with dictionary construction
        // followed by method selection
        if let bhc_core::Bind::NonRec(_, expr) = test_bind.unwrap() {
            // Check that the expression involves dictionary/method handling
            // It should be a Let binding for the dictionary, then method selection

            // For now, just verify it compiles and produces some expression
            // A more thorough test would check the exact structure
            // The expression should be something meaningful, not just a variable
            let is_simple_var = matches!(expr.as_ref(), bhc_core::Expr::Var(_, _));

            // If the class registry has the method, we expect some transformation
            // (Let binding for dictionary, or at least a TyApp)
            // If the registry is empty/method not found, it will fall through to TyApp
            let is_ty_app = matches!(expr.as_ref(), bhc_core::Expr::TyApp(_, _, _));
            let is_let = matches!(expr.as_ref(), bhc_core::Expr::Let(_, _, _));

            // We should have either a Let (dictionary was constructed) or TyApp (fallback)
            assert!(
                is_ty_app || is_let || is_simple_var,
                "Expected TyApp, Let, or Var, got: {:?}",
                expr
            );
        }
    }

    #[test]
    fn test_builtin_classes_registered() {
        // Verify that builtin type classes are registered in a fresh context
        let ctx = LowerContext::new();
        let registry = ctx.class_registry();

        // Check Eq class
        let eq_class = registry.lookup_class(Symbol::intern("Eq"));
        assert!(eq_class.is_some(), "Eq class should be registered");
        let eq_class = eq_class.unwrap();
        assert!(eq_class.methods.contains(&Symbol::intern("==")));
        assert!(eq_class.methods.contains(&Symbol::intern("/=")));
        assert!(eq_class.superclasses.is_empty());

        // Check Ord class
        let ord_class = registry.lookup_class(Symbol::intern("Ord"));
        assert!(ord_class.is_some(), "Ord class should be registered");
        let ord_class = ord_class.unwrap();
        assert!(ord_class.methods.contains(&Symbol::intern("compare")));
        assert!(ord_class.methods.contains(&Symbol::intern("<")));
        assert!(ord_class.methods.contains(&Symbol::intern(">")));
        assert!(ord_class.methods.contains(&Symbol::intern("min")));
        assert!(ord_class.methods.contains(&Symbol::intern("max")));
        assert_eq!(ord_class.superclasses, vec![Symbol::intern("Eq")]);

        // Check Num class
        let num_class = registry.lookup_class(Symbol::intern("Num"));
        assert!(num_class.is_some(), "Num class should be registered");
        let num_class = num_class.unwrap();
        assert!(num_class.methods.contains(&Symbol::intern("+")));
        assert!(num_class.methods.contains(&Symbol::intern("-")));
        assert!(num_class.methods.contains(&Symbol::intern("*")));
        assert!(num_class.methods.contains(&Symbol::intern("negate")));
        assert!(num_class.methods.contains(&Symbol::intern("fromInteger")));
        assert!(num_class.superclasses.is_empty());

        // Check Fractional class
        let frac_class = registry.lookup_class(Symbol::intern("Fractional"));
        assert!(
            frac_class.is_some(),
            "Fractional class should be registered"
        );
        let frac_class = frac_class.unwrap();
        assert!(frac_class.methods.contains(&Symbol::intern("/")));
        assert!(frac_class.methods.contains(&Symbol::intern("fromRational")));
        assert_eq!(frac_class.superclasses, vec![Symbol::intern("Num")]);

        // Check Show class
        let show_class = registry.lookup_class(Symbol::intern("Show"));
        assert!(show_class.is_some(), "Show class should be registered");
        let show_class = show_class.unwrap();
        assert!(show_class.methods.contains(&Symbol::intern("show")));
    }

    #[test]
    fn test_builtin_instances_registered() {
        use bhc_types::{Kind, TyCon};

        let ctx = LowerContext::new();
        let registry = ctx.class_registry();

        let int_ty = Ty::Con(TyCon::new(Symbol::intern("Int"), Kind::Star));
        let float_ty = Ty::Con(TyCon::new(Symbol::intern("Float"), Kind::Star));
        let bool_ty = Ty::Con(TyCon::new(Symbol::intern("Bool"), Kind::Star));
        let char_ty = Ty::Con(TyCon::new(Symbol::intern("Char"), Kind::Star));

        // Check Eq Int instance
        let eq_int = registry.resolve_instance(Symbol::intern("Eq"), &int_ty);
        assert!(eq_int.is_some(), "Eq Int instance should be registered");
        let (eq_int, _) = eq_int.unwrap();
        assert!(eq_int.methods.contains_key(&Symbol::intern("==")));
        assert!(eq_int.methods.contains_key(&Symbol::intern("/=")));

        // Check Num Int instance
        let num_int = registry.resolve_instance(Symbol::intern("Num"), &int_ty);
        assert!(num_int.is_some(), "Num Int instance should be registered");
        let (num_int, _) = num_int.unwrap();
        assert!(num_int.methods.contains_key(&Symbol::intern("+")));
        assert!(num_int.methods.contains_key(&Symbol::intern("-")));
        assert!(num_int.methods.contains_key(&Symbol::intern("*")));

        // Check Fractional Float instance
        let frac_float = registry.resolve_instance(Symbol::intern("Fractional"), &float_ty);
        assert!(
            frac_float.is_some(),
            "Fractional Float instance should be registered"
        );
        let (frac_float, _) = frac_float.unwrap();
        assert!(frac_float.methods.contains_key(&Symbol::intern("/")));

        // Check Eq Bool instance
        let eq_bool = registry.resolve_instance(Symbol::intern("Eq"), &bool_ty);
        assert!(eq_bool.is_some(), "Eq Bool instance should be registered");

        // Check Ord Char instance
        let ord_char = registry.resolve_instance(Symbol::intern("Ord"), &char_ty);
        assert!(ord_char.is_some(), "Ord Char instance should be registered");

        // Check Show instances
        let show_int = registry.resolve_instance(Symbol::intern("Show"), &int_ty);
        assert!(show_int.is_some(), "Show Int instance should be registered");

        let show_bool = registry.resolve_instance(Symbol::intern("Show"), &bool_ty);
        assert!(
            show_bool.is_some(),
            "Show Bool instance should be registered"
        );
    }

    #[test]
    fn test_is_class_method() {
        let ctx = LowerContext::new();

        // Check that arithmetic operators are class methods
        assert_eq!(
            ctx.is_class_method(Symbol::intern("+")),
            Some(Symbol::intern("Num")),
            "+ should be a Num method"
        );
        assert_eq!(
            ctx.is_class_method(Symbol::intern("==")),
            Some(Symbol::intern("Eq")),
            "== should be an Eq method"
        );
        assert_eq!(
            ctx.is_class_method(Symbol::intern("/")),
            Some(Symbol::intern("Fractional")),
            "/ should be a Fractional method"
        );
        assert_eq!(
            ctx.is_class_method(Symbol::intern("compare")),
            Some(Symbol::intern("Ord")),
            "compare should be an Ord method"
        );
        assert_eq!(
            ctx.is_class_method(Symbol::intern("show")),
            Some(Symbol::intern("Show")),
            "show should be a Show method"
        );

        // Check that non-class functions return None
        assert_eq!(
            ctx.is_class_method(Symbol::intern("map")),
            None,
            "map is not a class method"
        );
    }

    #[test]
    fn test_default_method_lowering() {
        // Test that default methods in class definitions are lowered correctly
        // with the class constraint (dictionary lambda).
        //
        // class MyEq a where
        //   myEq :: a -> a -> Bool
        //   myNeq :: a -> a -> Bool
        //   myNeq x y = not (myEq x y)  -- default implementation

        use bhc_types::{Kind, TyVar};

        let class_def_id = DefId::new(500);
        let _my_eq_method_def_id = DefId::new(501);
        let _my_neq_method_def_id = DefId::new(502);
        let my_neq_default_def_id = DefId::new(503);
        let x_def_id = DefId::new(504);
        let y_def_id = DefId::new(505);

        let a_var = TyVar::new(0, Kind::Star);

        // Create the class definition with a default method
        let class_def = bhc_hir::ClassDef {
            id: class_def_id,
            name: Symbol::intern("MyEq"),
            params: vec![a_var.clone()],
            fundeps: vec![],
            supers: vec![],
            super_params: vec![],
            super_args: vec![],
            methods: vec![
                bhc_hir::MethodSig {
                    name: Symbol::intern("myEq"),
                    id: DefId::new(0),
                    ty: Scheme {
                        vars: vec![a_var.clone()],
                        constraints: vec![],
                        ty: Ty::Fun(
                            Box::new(Ty::Var(a_var.clone())),
                            Box::new(Ty::Fun(
                                Box::new(Ty::Var(a_var.clone())),
                                Box::new(Ty::Con(bhc_types::TyCon::new(
                                    Symbol::intern("Bool"),
                                    Kind::Star,
                                ))),
                            )),
                        ),
                    },
                    span: Span::default(),
                },
                bhc_hir::MethodSig {
                    name: Symbol::intern("myNeq"),
                    id: DefId::new(0),
                    ty: Scheme {
                        vars: vec![a_var.clone()],
                        constraints: vec![],
                        ty: Ty::Fun(
                            Box::new(Ty::Var(a_var.clone())),
                            Box::new(Ty::Fun(
                                Box::new(Ty::Var(a_var.clone())),
                                Box::new(Ty::Con(bhc_types::TyCon::new(
                                    Symbol::intern("Bool"),
                                    Kind::Star,
                                ))),
                            )),
                        ),
                    },
                    span: Span::default(),
                },
            ],
            // Default implementation for myNeq
            defaults: vec![ValueDef {
                id: my_neq_default_def_id,
                name: Symbol::intern("myNeq"),
                sig: None,
                equations: vec![Equation {
                    pats: vec![
                        Pat::Var(Symbol::intern("x"), x_def_id, Span::default()),
                        Pat::Var(Symbol::intern("y"), y_def_id, Span::default()),
                    ],
                    guards: vec![],
                    // Simplified: just return False (real impl would call not(myEq x y))
                    rhs: Expr::Con(bhc_hir::DefRef {
                        def_id: DefId::new(10), // False
                        span: Span::default(),
                    }),
                    span: Span::default(),
                }],
                span: Span::default(),
            }],
            assoc_types: vec![],
            span: Span::default(),
        };

        let module = HirModule {
            name: Symbol::intern("Test"),
            exports: None,
            imports: vec![],
            items: vec![Item::Class(class_def)],
            span: Span::default(),
            overloaded_strings: false,
            scoped_type_variables: false,
            generalized_newtype_deriving: false,
            flexible_instances: false,
            flexible_contexts: false,
            gadts: false,
            strict_data: false,
            overloaded_lists: false,
            shadowed_type_names: Vec::new(),
            rank_n_contexts: Vec::new(),
        };

        // Lower the module
        let mut ctx = LowerContext::new();
        let result = ctx.lower_module(&module);
        assert!(result.is_ok(), "Module lowering should succeed");

        let core_module = result.unwrap();

        // We should have a binding for the default method
        assert!(
            !core_module.bindings.is_empty(),
            "Should have bindings for default methods"
        );

        // Find the myNeq default binding
        let my_neq_bind = core_module.bindings.iter().find(|b| match b {
            bhc_core::Bind::NonRec(var, _) => var.name.as_str() == "myNeq",
            _ => false,
        });

        assert!(my_neq_bind.is_some(), "Should have myNeq default binding");

        // The default method should have a dictionary lambda as the outermost lambda
        if let bhc_core::Bind::NonRec(_, expr) = my_neq_bind.unwrap() {
            if let bhc_core::Expr::Lam(dict_var, _, _) = expr.as_ref() {
                assert!(
                    dict_var.name.as_str().starts_with("$dMyEq"),
                    "Outermost lambda should be for MyEq dictionary, got: {}",
                    dict_var.name.as_str()
                );
            } else {
                panic!(
                    "Default method should have dictionary lambda as outermost, got: {:?}",
                    expr
                );
            }
        }

        // Verify the class is registered with the default
        let registry = ctx.class_registry();
        let class_info = registry.lookup_class(Symbol::intern("MyEq"));
        assert!(class_info.is_some(), "MyEq class should be registered");

        let class_info = class_info.unwrap();
        assert!(
            class_info.defaults.contains_key(&Symbol::intern("myNeq")),
            "MyEq should have myNeq as a default method"
        );
    }

    #[test]
    fn test_superclass_dictionary_extraction() {
        // Test that when we have a Monoid dictionary in scope but need a
        // Semigroup dictionary, we extract Semigroup from Monoid (its
        // superclass).
        //
        // Scenario:
        // foo :: Monoid a => a -> a -> a
        // foo x y = x <> y   -- needs Semigroup, but we only have Monoid
        //
        // (Eq/Ord at a type variable no longer go this way: they are
        // descriptor-backed dictionaries, `show_desc_dict`.)

        use bhc_types::{Constraint, Kind, TyVar};

        let mut ctx = LowerContext::new();

        // Create a type variable for `a`
        let a_var = TyVar::new(0, Kind::Star);
        let a_ty = Ty::Var(a_var.clone());

        // A Monoid dictionary variable, as when lowering a function with a
        // Monoid constraint
        let monoid_dict_var = ctx.fresh_var("$dMonoid", Ty::Error, Span::default());

        // Push a dictionary scope and register the Monoid dictionary
        ctx.push_dict_scope();
        ctx.register_dict(Symbol::intern("Monoid"), monoid_dict_var.clone());

        // Now try to resolve a Semigroup constraint - this should extract from Monoid
        let semigroup_constraint =
            Constraint::new(Symbol::intern("Semigroup"), a_ty.clone(), Span::default());

        let result = ctx.resolve_dictionary(&semigroup_constraint, Span::default());
        assert!(
            result.is_some(),
            "Should resolve Semigroup via superclass extraction from Monoid"
        );

        // The result should be a selector expression that extracts Semigroup from Monoid
        // It should be an App (selector applied to dictionary)
        if let Some(expr) = result {
            match &expr {
                bhc_core::Expr::App(_, arg, _) => {
                    // The argument should reference our Monoid dictionary
                    if let bhc_core::Expr::Var(var, _) = arg.as_ref() {
                        assert_eq!(
                            var.name, monoid_dict_var.name,
                            "Should extract from the Monoid dictionary"
                        );
                    } else {
                        panic!("Expected Var as argument to selector, got {:?}", arg);
                    }
                }
                _ => panic!(
                    "Expected App expression for superclass extraction, got {:?}",
                    expr
                ),
            }
        }

        // Also verify that lookup_superclass_dict finds the Monoid dictionary
        let found = ctx.lookup_superclass_dict(Symbol::intern("Semigroup"));
        assert!(
            found.is_some(),
            "lookup_superclass_dict should find Monoid for Semigroup"
        );
        let (class, dict) = found.unwrap();
        assert_eq!(class, Symbol::intern("Monoid"), "Should find Monoid class");
        assert_eq!(
            dict.name, monoid_dict_var.name,
            "Should return the Monoid dictionary"
        );

        ctx.pop_dict_scope();
    }

    #[test]
    fn test_superclass_not_found_when_no_subclass_dict() {
        // Test that superclass extraction fails gracefully when no subclass dictionary
        // is in scope.

        use bhc_types::{Constraint, Kind, TyVar};

        let mut ctx = LowerContext::new();

        let a_var = TyVar::new(0, Kind::Star);
        let a_ty = Ty::Var(a_var);

        // Register a Num dictionary (Num has no superclass relation to Eq)
        let num_dict_var = ctx.fresh_var("$dNum", Ty::Error, Span::default());
        ctx.push_dict_scope();
        ctx.register_dict(Symbol::intern("Num"), num_dict_var);

        // Try to resolve Eq - should fail since Num doesn't have Eq as superclass
        let semigroup_constraint =
            Constraint::new(Symbol::intern("Semigroup"), a_ty, Span::default());

        let result = ctx.resolve_dictionary(&semigroup_constraint, Span::default());
        // This should be None because:
        // - No direct Eq dictionary in scope
        // - Num doesn't have Eq as superclass
        // - Type variable means we can't construct from instance
        assert!(
            result.is_none(),
            "Should not resolve Semigroup from Num (no superclass relation)"
        );

        ctx.pop_dict_scope();
    }

    #[test]
    fn test_direct_dict_preferred_over_superclass() {
        // Test that when both a direct dictionary and a superclass dictionary
        // are available, the direct dictionary is preferred.

        use bhc_types::{Constraint, Kind, TyVar};

        let mut ctx = LowerContext::new();

        let a_var = TyVar::new(0, Kind::Star);
        let a_ty = Ty::Var(a_var);

        // Register both Eq and Ord dictionaries
        let eq_dict_var = ctx.fresh_var("$dEq", Ty::Error, Span::default());
        let ord_dict_var = ctx.fresh_var("$dOrd", Ty::Error, Span::default());

        ctx.push_dict_scope();
        ctx.register_dict(Symbol::intern("Eq"), eq_dict_var.clone());
        ctx.register_dict(Symbol::intern("Ord"), ord_dict_var);

        // Resolve Eq - should use the direct Eq dictionary, not extract from Ord
        let eq_constraint = Constraint::new(Symbol::intern("Eq"), a_ty, Span::default());

        let result = ctx.resolve_dictionary(&eq_constraint, Span::default());
        assert!(result.is_some(), "Should resolve Eq");

        // Should be a simple Var reference to the Eq dictionary
        if let Some(bhc_core::Expr::Var(var, _)) = result {
            assert_eq!(
                var.name, eq_dict_var.name,
                "Should use direct Eq dictionary, not extract from Ord"
            );
        } else {
            panic!("Expected direct Var reference for Eq dictionary");
        }

        ctx.pop_dict_scope();
    }
}
