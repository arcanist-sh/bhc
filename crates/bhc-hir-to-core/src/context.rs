//! Lowering context for HIR to Core transformation.
//!
//! The `LowerContext` tracks state during the lowering process, including:
//! - Fresh variable generation
//! - Error collection
//! - Type environment
//! - Constructor metadata for ADTs

use bhc_core::{self as core, Bind, CoreConstructor, CoreModule, Var, VarId};
use bhc_hir::{DefId, Item, Module as HirModule, ValueDef};
use bhc_index::Idx;
use bhc_intern::Symbol;
use bhc_span::Span;
use bhc_types::{Constraint, Kind, Scheme, Ty, TyCon, TyVar};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::deriving::{DerivedInstance, DerivingContext};
use crate::dictionary::{ClassInfo, ClassRegistry, DictContext, InstanceInfo};

/// Metadata about a data constructor.
///
/// This stores information needed to generate correct pattern matching code,
/// particularly the constructor's tag (position within its data type).
#[derive(Clone, Debug)]
pub struct ConstructorInfo {
    /// The name of the constructor.
    pub name: Symbol,
    /// The name of the data type this constructor belongs to.
    pub type_name: Symbol,
    /// The constructor's tag (0-based index within the data type's constructor list).
    pub tag: u32,
    /// The number of fields this constructor has.
    pub arity: u32,
    /// Field names for record constructors (in canonical order).
    /// Empty for positional constructors.
    pub field_names: Vec<Symbol>,
    /// Whether this constructor is a newtype constructor (identity at runtime).
    pub is_newtype: bool,
    /// Number of existential dictionary fields prepended to the constructor.
    /// These are implicit fields that carry typeclass dictionaries for
    /// existential type variables (e.g., `forall a. C a => MkT a` has 1 dict field).
    pub existential_dict_count: u32,
    /// Class names for existential dictionary fields (in order).
    pub existential_classes: Vec<Symbol>,
    /// The constraints those dictionary fields are for, with the
    /// declaration's type variables (`Exception e`), matched against a
    /// construction's type to build the dictionaries.
    pub existential_context: Vec<Constraint>,
    /// Declared field types, in positional order. Populated for imported
    /// constructors from their interface so a call site can recover a field's
    /// expected type (e.g. to pack an OverloadedStrings literal in a `Text`
    /// field). Empty when unknown; builtin/synthetic constructors leave it so.
    pub field_types: Vec<Ty>,
}

/// Metadata about a record field selector function.
///
/// This stores information needed to generate field access code.
#[derive(Clone, Debug)]
pub struct FieldSelectorInfo {
    /// The field name.
    pub field_name: Symbol,
    /// The constructor's `DefId`.
    pub con_id: DefId,
    /// The constructor's name.
    pub con_name: Symbol,
    /// The data type name.
    pub type_name: Symbol,
    /// The field's index within the constructor (0-based).
    pub field_index: usize,
    /// The total number of fields in the constructor.
    pub total_fields: usize,
}

use crate::expr::lower_expr;
use crate::{LowerError, LowerResult, TypeSchemeMap};

/// Context for the HIR to Core lowering pass.
pub struct LowerContext {
    /// Counter for generating fresh variable names.
    fresh_counter: u32,

    /// The module's operator fixities (`infixr 5 :+:`), as the text table
    /// `bhc_show_infix_operand` reads (`op prec` per line): `showsPrec d`
    /// parenthesizes an infix constructor's text by them.
    pub(crate) fixity_table: String,

    /// The data types and newtypes of this module that derive `Read`, by
    /// name: what `read` at one of them is described from
    /// ([`crate::read_desc`]).
    pub(crate) read_shapes: bhc_hir::read_shape::ReadShapes,

    /// Mapping from HIR `DefIds` to Core variables.
    var_map: FxHashMap<DefId, Var>,

    /// Type schemes from the type checker (`DefId` -> Scheme).
    type_schemes: TypeSchemeMap,

    /// Per-HIR-node inferred types from the type checker, keyed by source `Span`
    /// (spec/BHC-BRIEF-0002). Threaded in by the driver and populated by typeck's
    /// `infer_expr` (Path A). Read via `expr_ty_opt(span)` so lowering can give
    /// Core nodes real types; ~100% coverage measured on real-expression nodes.
    expr_types: crate::ExprTypeMap,

    /// Fixpoint-resolved per-node types, a dispatch-only side channel keyed by
    /// `Span`. Read via `resolved_expr_ty_opt(span)` to choose which method to
    /// call at a user-defined monad; never used to type a Core node. Empty
    /// unless threaded from `TypedModule::resolved_expr_types`.
    resolved_expr_types: crate::ExprTypeMap,
    /// The type checker's `sig_var_origins` for this module
    /// (`crate::set_sig_var_origins`).
    pub(crate) sig_var_origins: FxHashMap<u32, u32>,
    /// Imported class defaults with module-qualified Core names, by (class,
    /// method) (`crate::set_imported_default_core_names`).
    pub(crate) default_core_names: FxHashMap<(Symbol, Symbol), Symbol>,
    /// While lowering a hand-written Show instance's `$instance_showt_T`
    /// (BHC-BRIEF-0008): its `targs` parameter, and the position among the
    /// head type's arguments of each head variable (by id).
    pub(crate) show_targs: Option<(Var, FxHashMap<u32, usize>)>,
    /// The module being lowered (the metadata of a derived `Rep`).
    module_name: Symbol,

    /// The type of each pattern-bound variable, from the checker
    /// (`TypedModule::binder_types`). Read only to give a binder its
    /// [`Var::checked_ty`].
    binder_types: crate::BinderTypeMap,

    /// The type a CALLER expects a sub-expression to have, keyed by `Span`.
    ///
    /// Typeck records an occurrence's type as it inferred it, and for a parser
    /// nested inside another argument that is a row of bare variables:
    /// `readWithM (try (id pB))` leaves `pB` at `ParsecT ?s ?u ?m Int`, so its
    /// own `Stream ?s ?m Char` constraint resolves to nothing and the slot
    /// becomes a null placeholder the parser is then run through. The concrete
    /// stream type is only known one level out, at `readWithM`'s parameter —
    /// `lower_value_arg` pushes it inward here, so the leaf can refine what
    /// typeck recorded. Read via `expected_ty_opt`; a hint never replaces a
    /// recorded type, it only substitutes that type's variables.
    expected_arg_tys: crate::ExprTypeMap,
    /// Head spans of applications of a method with method-level dictionaries
    /// that are being lowered right now: the outermost application supplies
    /// those dictionaries once, so the nested lowering of the same spine (and
    /// of its head `Var`) must not.
    pub(crate) method_level_active: FxHashSet<Span>,
    /// Spans of variables being lowered as the HEAD of an application; a
    /// constrained function anywhere else is a value and takes its
    /// dictionaries at the occurrence (closure IO model).
    pub(crate) app_head_spans: FxHashSet<Span>,
    /// Let `select_method_via_superclass` hop through a multi-parameter
    /// class's superclass slot (see `bind_via_scope_monad`).
    pub(crate) allow_multi_param_hop: bool,

    /// Constructor metadata (`DefId` -> `ConstructorInfo`).
    /// This maps constructor `DefIds` to their metadata including tag and type.
    constructor_map: FxHashMap<DefId, ConstructorInfo>,
    /// Constructor names shared by more than one data type, computed on
    /// first use and reset whenever a constructor is registered.
    ambiguous_con_names: Option<FxHashSet<Symbol>>,
    /// Declared field types per constructor name, from user data declarations.
    /// Threaded into `CoreConstructor::field_types` for codegen `show` dispatch.
    constructor_field_types: FxHashMap<Symbol, Vec<Ty>>,
    /// Concrete field types of variables bound by constructor patterns
    /// (`Str t1` binds `t1 :: Text`). Dispatch-only: typeck records no
    /// occurrence types inside instance method bodies, so this is the only
    /// way `t1 <> t2` there learns it is at `Text`. Never copied onto the
    /// Core `Var`, whose type codegen reads for widths.
    pattern_binder_tys: FxHashMap<DefId, Ty>,

    /// Field selector metadata (field name -> `FieldSelectorInfo`).
    /// This maps field names to their selector information for generating field access code.
    field_selector_map: FxHashMap<Symbol, FieldSelectorInfo>,

    /// Stack of in-scope dictionary variables.
    ///
    /// When lowering a constrained function like `f :: Num a => a -> a`,
    /// we push the dictionary variable `$dNum` onto this stack before lowering
    /// the body. When we encounter a reference to another constrained function
    /// that requires the same constraint, we can look up the dictionary here.
    ///
    /// Each entry maps constraint class names to their dictionary variables.
    dict_scope: Vec<FxHashMap<Symbol, Var>>,
    /// The constrained TYPE each in-scope dictionary is for, where known.
    ///
    /// `dict_scope` is keyed by CLASS ALONE, so a lookup happily returns a
    /// dictionary for a DIFFERENT type. Harmless while at most one dictionary
    /// per class is ever in scope, but a binding constrained over its own monad
    /// puts a `Monad m` dictionary in scope for someone else's INNER monad —
    /// parsec's `getPosition :: Monad m => ParsecT s u m SourcePos` then ran its
    /// do-block's `>>=` out of that dictionary instead of ParsecT's, and every
    /// parser started from a garbage state. Kept in lockstep with `dict_scope`.
    dict_scope_ty: Vec<FxHashMap<Symbol, Vec<Ty>>>,
    /// EVERY dictionary registered in each scope, with the constraint
    /// arguments it is for (empty when unknown). `dict_scope` keeps one
    /// dictionary per CLASS, so a binding constrained by several instances of
    /// one class — pandoc's `queryBlock :: (Walkable a Citation, Walkable a
    /// [Block], …, Walkable a [Inline], Monoid c) => …` — saw only the last.
    /// Kept in lockstep with `dict_scope`.
    dict_scope_all: Vec<Vec<(Symbol, Vec<Ty>, Var)>>,

    /// Registry of type classes and instances for dictionary construction.
    class_registry: ClassRegistry,

    /// Accumulated errors.
    errors: Vec<LowerError>,

    /// Accumulated warnings (non-fatal diagnostics), located in the module
    /// being lowered (`FileId(0)`).
    warnings: Vec<bhc_diagnostics::Diagnostic>,

    /// Whether `GeneralizedNewtypeDeriving` is enabled for the current module.
    pub generalized_newtype_deriving: bool,

    /// Collected foreign import declarations for the Core module.
    foreign_imports: Vec<core::ForeignImport>,

    /// Stack of monad types for resolving return/pure in do-notation lambdas.
    /// Pushed when lowering >>=/>>'s lambda argument for non-builtin monads.
    monad_type_stack: Vec<Ty>,

    /// The type of the instance whose method bodies are currently being lowered
    /// (e.g. `ParsecT s u m` for `instance Alternative (ParsecT s u m)`). Set
    /// while lowering instance methods so a bare monad-family method used as a
    /// value — a point-free `(<|>) = mplus` — resolves to that type's instance
    /// method instead of stubbing as a builtin.
    current_instance_type: Option<Ty>,
    /// All the types of the instance being lowered (`[s, CatchT m]` for
    /// `MonadState s (CatchT m)`); `current_instance_type` is the first.
    current_instance_types: Vec<Ty>,
    /// The class of the instance whose method bodies are being lowered
    /// (paired with `current_instance_type`).
    current_instance_class: Option<Symbol>,
    /// The class whose default method body is being lowered: its own
    /// dictionary's superclasses are the body's monad (`return` in a
    /// `class Monad m => MonadState s m` default).
    current_default_class: Option<Symbol>,
    /// The context constraints of the instance whose method is being lowered.
    /// Their dictionaries are registered untyped (see
    /// `lower_instance_method_with_constraints`); this keeps what each is for,
    /// so a superclass hop can still be refused for another monad.
    current_instance_context: Vec<Constraint>,
    /// Span of the class-method reference that IS an instance method's whole
    /// body — the alias in `mappend = (<>)` or `(<*>) = ap`. That reference
    /// means the method at the instance's own type, never the element
    /// dictionary an instance constraint (`Semigroup a`) puts in scope.
    instance_alias_span: Option<Span>,
    /// The declared scheme TYPE of the top-level binding currently being
    /// lowered. An occurrence's typeck-recorded type inside a signed binding
    /// can keep the signature's instantiation VARIABLES (`optional (char 'z')`
    /// inside `poly :: Monad m => ParsecT String () m SourcePos` records
    /// `ParsecT s u m (Maybe Char)`); matching the occurrence's result against
    /// this signature's result pins them (`s := [Char]`, `u := ()`), so the
    /// Stream dictionary resolves instead of being silently omitted.
    current_binding_sig: Option<Ty>,
    /// The instantiated declared type of the instance method about to be
    /// lowered (see `instance_method_sig`); consumed by the lowering entry.
    instance_method_sig_override: Option<Ty>,
    /// The instance method's type at the instance while its whole body is an
    /// alias (`fileExists = IO.fileExists`): the alias reference's own type,
    /// which typeck does not record at its span.
    instance_alias_ty: Option<Ty>,
    /// DefIds of the methods of classes declared in this module. Their
    /// schemes need not carry the class constraint, so they are recognised
    /// by identity in [`Self::class_method_of_def`].
    local_method_defs: FxHashSet<DefId>,
    /// The module's own top-level value definitions. A name-based rewrite of
    /// a library function must leave alone a program's own definition of the
    /// same name.
    local_value_defs: FxHashSet<DefId>,
    /// The module's higher-rank constrained arguments by (owner, position),
    /// and the variables bound from them (see `crate::rank_n`).
    rank_n: FxHashMap<(DefId, usize), bhc_hir::RankNContext>,
    rank_n_binders: FxHashMap<DefId, bhc_hir::RankNContext>,
    /// The selectors of higher-rank constrained fields
    /// (`crate::rank_n::collect_selectors`).
    rank_n_selectors: FxHashMap<DefId, bhc_hir::RankNContext>,

    /// Head type constructors of instances that arrived through a module
    /// interface, keyed by class — `(Monad, ParsecT)` when compiling a module
    /// that *imports* parsec.
    ///
    /// This distinguishes a use site from the instance's own implementation.
    /// Dispatching a method inside the module that defines the instance would
    /// rewrite the generic implementation into a call to itself; only a
    /// consumer may dispatch. See the signature fallback in
    /// `lower_app`'s monad-family case.
    imported_instance_heads: FxHashSet<(Symbol, Symbol)>,
    /// Type-synonym definitions (name -> (params, rhs)), local + imported,
    /// threaded from typeck. Declared signatures keep synonyms unexpanded
    /// (`MarkdownParser m a`); dictionary resolution expands them before
    /// matching against constructor-shaped occurrence types.
    type_aliases: FxHashMap<Symbol, (Vec<bhc_types::TyVar>, Ty)>,
    /// The synonyms a program declares, without [`APPROXIMATED_TYPES`]: the
    /// ones deriving sees through.
    declared_aliases: FxHashMap<Symbol, (Vec<bhc_types::TyVar>, Ty)>,
    /// Depth of superclass-dispatched bind operand lowering (see
    /// `select_method_via_superclass` and expr.rs Case 3a').
    superclass_bind_depth: usize,
    /// The dictionary variables of each existential constructor occurrence in
    /// a pattern, by the constructor's span (see [`crate::existential`]).
    pub(crate) existential_dict_vars: FxHashMap<Span, Vec<Var>>,

    /// This module's data types with a stock-derived `Traversable`, by name.
    /// A traversal over one at a known monad is lowered to a generated
    /// function for that monad (see `expr::derived_traversal_fn`): the
    /// derived instance itself has no `Applicative` to dispatch on (#53).
    pub(crate) derived_traversables: FxHashMap<Symbol, DerivedTraversable>,
    /// Generated traversal functions, by type name and monad kind, so each
    /// is built once and a recursive field calls the function being built.
    pub(crate) traversal_specs: FxHashMap<(Symbol, String), Var>,
    /// The bindings of those functions, appended to the module's bindings.
    pub(crate) traversal_spec_binds: Vec<Bind>,
}

/// A data type with a stock-derived `Traversable`: what a generated
/// traversal needs to rebuild each constructor.
#[derive(Clone, Debug)]
pub(crate) struct DerivedTraversable {
    /// The type's last parameter, the one `traverse` maps over.
    pub param: bhc_types::TyVar,
    /// Each constructor's id, name, tag and declared field types.
    pub cons: Vec<(DefId, Symbol, u32, Vec<Ty>)>,
}

/// The head of a type application (`StateT` in `StateT s m a`).
fn applied_head(t: &Ty) -> &Ty {
    match t {
        Ty::App(f, _) => applied_head(f),
        other => other,
    }
}

/// A monad transformer applied to its arguments (`StateT s m`, `ReaderT r m`).
pub(crate) fn transformer_headed(t: &Ty) -> bool {
    // Library transformers are ordinary user types (spec/BHC-BRIEF-0005).
    if bhc_types::io_closure_mode() {
        return false;
    }
    let mut head = t;
    while let Ty::App(f, _) = head {
        head = f;
    }
    matches!(head, Ty::Con(c) if matches!(
        c.name.as_str(),
        "StateT" | "ReaderT" | "ExceptT" | "WriterT" | "RWST" | "MaybeT"
    ))
}

impl LowerContext {
    /// Create a new lowering context.
    #[must_use]
    pub fn new() -> Self {
        let mut ctx = Self {
            fixity_table: String::new(),
            // Fresh VarIds share one namespace with DefId-derived VarIds
            // (`VarId::new(def_id.index())`), the deriving context (50000+),
            // and RTS builtins (1_000_000+). Starting at 100 collided with
            // DefIds in any module with >100 defs: two distinct variables got
            // the same VarId, and codegen's env lookups crossed function
            // boundaries ("Referring to an argument in another function" —
            // ImageSize's pWebpSize captured webpSize's argument). 200_000 is
            // above any realistic DefId count (~11k today) and deriving usage,
            // and below the builtin range.
            fresh_counter: 200_000,
            read_shapes: FxHashMap::default(),
            var_map: FxHashMap::default(),
            type_schemes: FxHashMap::default(),
            expr_types: FxHashMap::default(),
            resolved_expr_types: FxHashMap::default(),
            sig_var_origins: FxHashMap::default(),
            default_core_names: FxHashMap::default(),
            show_targs: None,
            module_name: Symbol::intern("Main"),
            binder_types: FxHashMap::default(),
            expected_arg_tys: FxHashMap::default(),
            method_level_active: FxHashSet::default(),
            app_head_spans: FxHashSet::default(),
            allow_multi_param_hop: false,
            constructor_map: FxHashMap::default(),
            ambiguous_con_names: None,
            constructor_field_types: FxHashMap::default(),
            pattern_binder_tys: FxHashMap::default(),
            field_selector_map: FxHashMap::default(),
            dict_scope: vec![FxHashMap::default()], // Start with empty root scope
            dict_scope_ty: vec![FxHashMap::default()],
            dict_scope_all: vec![Vec::new()],
            class_registry: ClassRegistry::new(),
            errors: Vec::new(),
            warnings: Vec::new(),
            generalized_newtype_deriving: false,
            foreign_imports: Vec::new(),
            monad_type_stack: Vec::new(),
            current_instance_type: None,
            current_instance_types: Vec::new(),
            current_binding_sig: None,
            instance_method_sig_override: None,
            instance_alias_ty: None,
            local_method_defs: FxHashSet::default(),
            local_value_defs: FxHashSet::default(),
            rank_n: FxHashMap::default(),
            rank_n_binders: FxHashMap::default(),
            rank_n_selectors: FxHashMap::default(),
            imported_instance_heads: FxHashSet::default(),
            type_aliases: FxHashMap::default(),
            declared_aliases: FxHashMap::default(),
            current_instance_class: None,
            current_default_class: None,
            current_instance_context: Vec::new(),
            instance_alias_span: None,
            superclass_bind_depth: 0,
            existential_dict_vars: FxHashMap::default(),
            derived_traversables: FxHashMap::default(),
            traversal_specs: FxHashMap::default(),
            traversal_spec_binds: Vec::new(),
        };
        ctx.register_builtins();
        ctx.register_builtin_constructors();
        ctx.register_builtin_classes();
        ctx
    }

    /// Set the type schemes from the type checker.
    pub fn set_type_schemes(&mut self, schemes: TypeSchemeMap) {
        self.type_schemes = schemes;
    }

    /// Record a LOCAL binding's declared scheme, so its occurrences get
    /// their dictionaries applied the way a top-level callee's do. The
    /// scheme table is otherwise filled for top-level definitions only.
    pub(crate) fn insert_local_scheme(&mut self, def_id: DefId, scheme: Scheme) {
        self.type_schemes.insert(def_id, scheme);
    }

    /// Set the per-HIR-node inferred types from the type checker
    /// (spec/BHC-BRIEF-0002).
    pub fn set_expr_types(&mut self, expr_types: crate::ExprTypeMap) {
        self.expr_types = expr_types;
    }

    /// Set the checker's types for pattern-bound variables.
    pub fn set_binder_types(&mut self, binders: crate::BinderTypeMap) {
        self.binder_types = binders;
    }

    /// Set the fixpoint-resolved per-node types (dispatch-only side channel).
    /// See `resolved_expr_ty_opt` (the private reader this map feeds).
    pub fn set_resolved_expr_types(&mut self, resolved: crate::ExprTypeMap) {
        self.resolved_expr_types = resolved;
    }

    /// Look up a HIR expression's inferred type by its source `Span`, returning
    /// `None` if absent (spec/BHC-BRIEF-0002). Populated by typeck as of Path A;
    /// used to give Core nodes real types instead of `Ty::Error`.
    #[must_use]
    pub(crate) fn expr_ty_opt(&self, span: bhc_span::Span) -> Option<Ty> {
        self.expr_types.get(&span).cloned()
    }

    /// Like [`expr_ty_opt`](Self::expr_ty_opt), but from the fixpoint-resolved
    /// map (`TypedModule::resolved_expr_types`). Use this ONLY to decide which
    /// method/instance to dispatch to (e.g. `return`/`pure` at a user-defined
    /// monad whose type a single-pass apply leaves partially unresolved) — never
    /// to type a Core node, since the fuller resolution regresses codegen width
    /// inference. Falls back to `expr_ty_opt` when the resolved map is empty
    /// (e.g. lowering paths that don't thread it).
    #[must_use]
    pub(crate) fn resolved_expr_ty_opt(&self, span: bhc_span::Span) -> Option<Ty> {
        self.resolved_expr_types
            .get(&span)
            .cloned()
            .or_else(|| self.expr_ty_opt(span))
    }

    /// Record the type a caller expects the expression at `span` to have. See
    /// [`expected_arg_tys`](Self::expected_arg_tys).
    pub(crate) fn record_expected_ty(&mut self, span: bhc_span::Span, ty: Ty) {
        self.expected_arg_tys.insert(span, ty);
    }

    /// Drop the expected type recorded for `span`.
    pub(crate) fn forget_expected_ty(&mut self, span: bhc_span::Span) {
        self.expected_arg_tys.remove(&span);
    }

    /// The caller's expected type for the expression at `span`, if one was
    /// pushed inward.
    #[must_use]
    pub(crate) fn expected_ty_opt(&self, span: bhc_span::Span) -> Option<Ty> {
        self.expected_arg_tys.get(&span).cloned()
    }

    /// Look up the type for a definition from the type checker.
    ///
    /// Returns the monomorphic type from the scheme, or `Ty::Error` if not found.
    #[must_use]
    pub fn lookup_type(&self, def_id: DefId) -> Ty {
        self.type_schemes
            .get(&def_id)
            .map_or(Ty::Error, |scheme| scheme.ty.clone())
    }

    /// Look up the full type scheme for a definition, including constraints.
    ///
    /// Returns the complete scheme if found, or None if not found.
    #[must_use]
    pub fn lookup_scheme(&self, def_id: DefId) -> Option<&Scheme> {
        self.type_schemes.get(&def_id)
    }

    /// Register builtin constructor metadata.
    ///
    /// This sets up the constructor tags for builtin types (Bool, Maybe, Either, etc.)
    /// so pattern matching generates correct code.
    fn register_builtin_constructors(&mut self) {
        // Bool: False = 0, True = 1
        let bool_sym = Symbol::intern("Bool");
        self.constructor_map.insert(
            DefId::new(9),
            ConstructorInfo {
                name: Symbol::intern("True"),
                type_name: bool_sym,
                tag: 1,
                arity: 0,
                field_names: vec![],
                is_newtype: false,
                existential_dict_count: 0,
                existential_classes: vec![],
                existential_context: Vec::new(),
                field_types: Vec::new(),
            },
        );
        self.constructor_map.insert(
            DefId::new(10),
            ConstructorInfo {
                name: Symbol::intern("False"),
                type_name: bool_sym,
                tag: 0,
                arity: 0,
                field_names: vec![],
                is_newtype: false,
                existential_dict_count: 0,
                existential_classes: vec![],
                existential_context: Vec::new(),
                field_types: Vec::new(),
            },
        );

        // Maybe: Nothing = 0, Just = 1
        let maybe_sym = Symbol::intern("Maybe");
        self.constructor_map.insert(
            DefId::new(11),
            ConstructorInfo {
                name: Symbol::intern("Nothing"),
                type_name: maybe_sym,
                tag: 0,
                arity: 0,
                field_names: vec![],
                is_newtype: false,
                existential_dict_count: 0,
                existential_classes: vec![],
                existential_context: Vec::new(),
                field_types: Vec::new(),
            },
        );
        self.constructor_map.insert(
            DefId::new(12),
            ConstructorInfo {
                name: Symbol::intern("Just"),
                type_name: maybe_sym,
                tag: 1,
                arity: 1,
                field_names: vec![],
                is_newtype: false,
                existential_dict_count: 0,
                existential_classes: vec![],
                existential_context: Vec::new(),
                field_types: Vec::new(),
            },
        );

        // Either: Left = 0, Right = 1
        let either_sym = Symbol::intern("Either");
        self.constructor_map.insert(
            DefId::new(13),
            ConstructorInfo {
                name: Symbol::intern("Left"),
                type_name: either_sym,
                tag: 0,
                arity: 1,
                field_names: vec![],
                is_newtype: false,
                existential_dict_count: 0,
                existential_classes: vec![],
                existential_context: Vec::new(),
                field_types: Vec::new(),
            },
        );
        self.constructor_map.insert(
            DefId::new(14),
            ConstructorInfo {
                name: Symbol::intern("Right"),
                type_name: either_sym,
                tag: 1,
                arity: 1,
                field_names: vec![],
                is_newtype: false,
                existential_dict_count: 0,
                existential_classes: vec![],
                existential_context: Vec::new(),
                field_types: Vec::new(),
            },
        );

        // List: [] = 0, : = 1
        let list_sym = Symbol::intern("List");
        self.constructor_map.insert(
            DefId::new(15),
            ConstructorInfo {
                name: Symbol::intern("[]"),
                type_name: list_sym,
                tag: 0,
                arity: 0,
                field_names: vec![],
                is_newtype: false,
                existential_dict_count: 0,
                existential_classes: vec![],
                existential_context: Vec::new(),
                field_types: Vec::new(),
            },
        );
        self.constructor_map.insert(
            DefId::new(16),
            ConstructorInfo {
                name: Symbol::intern(":"),
                type_name: list_sym,
                tag: 1,
                arity: 2,
                field_names: vec![],
                is_newtype: false,
                existential_dict_count: 0,
                existential_classes: vec![],
                existential_context: Vec::new(),
                field_types: Vec::new(),
            },
        );

        // Unit: () = 0
        let unit_sym = Symbol::intern("Unit");
        self.constructor_map.insert(
            DefId::new(17),
            ConstructorInfo {
                name: Symbol::intern("()"),
                type_name: unit_sym,
                tag: 0,
                arity: 0,
                field_names: vec![],
                is_newtype: false,
                existential_dict_count: 0,
                existential_classes: vec![],
                existential_context: Vec::new(),
                field_types: Vec::new(),
            },
        );

        // The lazy ByteString's constructors (DefIds 12231-12232): the
        // runtime's lazy ByteString is `Empty` (tag 0) or `Chunk strict rest`
        // (tag 1), exactly a data type's layout.
        let strict_bs = Ty::Con(TyCon::new(Symbol::intern("ByteString"), Kind::Star));
        let lazy_bs = Ty::Con(TyCon::new(Symbol::intern("LazyByteString"), Kind::Star));
        for (id, name, tag, arity, field_types) in [
            (12231, "Data.ByteString.Lazy.Internal.Empty", 0, 0, vec![]),
            (
                12232,
                "Data.ByteString.Lazy.Internal.Chunk",
                1,
                2,
                vec![strict_bs, lazy_bs],
            ),
        ] {
            self.constructor_map.insert(
                DefId::new(id),
                ConstructorInfo {
                    name: Symbol::intern(name),
                    type_name: Symbol::intern("LazyByteString"),
                    tag,
                    arity,
                    field_names: vec![],
                    is_newtype: false,
                    existential_dict_count: 0,
                    existential_classes: vec![],
                    existential_context: Vec::new(),
                    field_types,
                },
            );
        }

        // GHC.Generics representation constructors (DefIds 12410-12415)
        let sum_sym = Symbol::intern(":+:");
        self.constructor_map.insert(
            DefId::new(12410),
            ConstructorInfo {
                name: Symbol::intern("U1"),
                type_name: Symbol::intern("U1"),
                tag: 0,
                arity: 0,
                field_names: vec![],
                is_newtype: false,
                existential_dict_count: 0,
                existential_classes: vec![],
                existential_context: Vec::new(),
                field_types: Vec::new(),
            },
        );
        self.constructor_map.insert(
            DefId::new(12411),
            ConstructorInfo {
                name: Symbol::intern("K1"),
                type_name: Symbol::intern("K1"),
                tag: 0,
                arity: 1,
                field_names: vec![],
                is_newtype: false,
                existential_dict_count: 0,
                existential_classes: vec![],
                existential_context: Vec::new(),
                field_types: Vec::new(),
            },
        );
        self.constructor_map.insert(
            DefId::new(12412),
            ConstructorInfo {
                name: Symbol::intern("M1"),
                type_name: Symbol::intern("M1"),
                tag: 0,
                arity: 1,
                field_names: vec![],
                is_newtype: false,
                existential_dict_count: 0,
                existential_classes: vec![],
                existential_context: Vec::new(),
                field_types: Vec::new(),
            },
        );
        self.constructor_map.insert(
            DefId::new(12413),
            ConstructorInfo {
                name: Symbol::intern("L1"),
                type_name: sum_sym,
                tag: 0,
                arity: 1,
                field_names: vec![],
                is_newtype: false,
                existential_dict_count: 0,
                existential_classes: vec![],
                existential_context: Vec::new(),
                field_types: Vec::new(),
            },
        );
        self.constructor_map.insert(
            DefId::new(12414),
            ConstructorInfo {
                name: Symbol::intern("R1"),
                type_name: sum_sym,
                tag: 1,
                arity: 1,
                field_names: vec![],
                is_newtype: false,
                existential_dict_count: 0,
                existential_classes: vec![],
                existential_context: Vec::new(),
                field_types: Vec::new(),
            },
        );
        self.constructor_map.insert(
            DefId::new(12415),
            ConstructorInfo {
                name: Symbol::intern(":*:"),
                type_name: Symbol::intern(":*:"),
                tag: 0,
                arity: 2,
                field_names: vec![],
                is_newtype: false,
                existential_dict_count: 0,
                existential_classes: vec![],
                existential_context: Vec::new(),
                field_types: Vec::new(),
            },
        );
    }

    /// Register builtin operators and constructors.
    ///
    /// `DefIds` must match the allocation order in bhc-lower and bhc-typeck.
    fn register_builtins(&mut self) {
        // DefIds 0-8: Types (not values, skip)
        // DefIds 9-14: Data constructors (True, False, Nothing, Just, Left, Right)
        let constructors = [
            (9, "True"),
            (10, "False"),
            (11, "Nothing"),
            (12, "Just"),
            (13, "Left"),
            (14, "Right"),
            (15, "[]"),
            (16, ":"),
            (17, "()"),
        ];

        for (id, name) in constructors {
            let def_id = DefId::new(id);
            let var = Var {
                name: Symbol::intern(name),
                id: VarId::new(id),
                ty: Ty::Error, // Types resolved during evaluation,
                checked_ty: Ty::Error,
            };
            self.var_map.insert(def_id, var);
        }

        // The lazy ByteString's constructors (fixed DefIds 12231-12232).
        for (id, name) in [
            (12231, "Data.ByteString.Lazy.Internal.Empty"),
            (12232, "Data.ByteString.Lazy.Internal.Chunk"),
        ] {
            let def_id = DefId::new(id);
            let var = Var {
                name: Symbol::intern(name),
                id: VarId::new(id),
                ty: Ty::Error,
                checked_ty: Ty::Error,
            };
            self.var_map.insert(def_id, var);
        }

        // GHC.Generics representation constructors (fixed DefIds 12410-12415)
        let generics_cons = [
            (12410, "U1"),
            (12411, "K1"),
            (12412, "M1"),
            (12413, "L1"),
            (12414, "R1"),
            (12415, ":*:"),
        ];
        for (id, name) in generics_cons {
            let def_id = DefId::new(id);
            let var = Var {
                name: Symbol::intern(name),
                id: VarId::new(id),
                ty: Ty::Error,
                checked_ty: Ty::Error,
            };
            self.var_map.insert(def_id, var);
        }

        // DefIds 18+: Operators and functions
        // Order must match bhc-lower/src/context.rs define_builtins
        let operators = [
            // Arithmetic operators (18-26)
            "+",
            "-",
            "*",
            "/",
            "div",
            "mod",
            "^",
            "^^",
            "**",
            // Comparison operators (27-32)
            "==",
            "/=",
            "<",
            "<=",
            ">",
            ">=",
            // Boolean operators (33-34)
            "&&",
            "||",
            // List operators (35-37)
            ":",
            "append",
            "!!",
            // Function composition (38-39)
            ".",
            "$",
            // Monadic operators (40-41)
            ">>=",
            ">>",
            // Applicative operators (42-45)
            "<*>",
            "<$>",
            "*>",
            "<*",
            // Alternative operator (46)
            "<|>",
            // Monadic operations (47-48)
            "return",
            "pure",
            // List operations (49-62)
            "map",
            "filter",
            "foldr",
            "foldl",
            "foldl'",
            "concatMap",
            "head",
            "tail",
            "length",
            "null",
            "reverse",
            "take",
            "drop",
            "elem",
            // More list operations (63-70)
            "sum",
            "product",
            "and",
            "or",
            "any",
            "all",
            "maximum",
            "minimum",
            // Zip operations (71-72)
            "zip",
            "zipWith",
            // Prelude functions (73-79)
            "id",
            "const",
            "flip",
            "error",
            "undefined",
            "seq",
            // Numeric operations (80-88)
            "fromInteger",
            "fromRational",
            "negate",
            "abs",
            "signum",
            "sqrt",
            "exp",
            "log",
            "sin",
            "cos",
            "tan",
            // Comparison (89-90)
            "compare",
            "min",
            "max",
            // Show (91)
            "show",
            // Boolean (92-93)
            "not",
            "otherwise",
        ];

        // Start after constructors (id 18).
        for (offset, name) in operators.into_iter().enumerate() {
            let id = 18 + offset;
            let def_id = DefId::new(id);
            let var = Var {
                name: Symbol::intern(name),
                id: VarId::new(id),
                ty: Ty::Error, // Types resolved during evaluation,
                checked_ty: Ty::Error,
            };
            self.var_map.insert(def_id, var);
        }

        // IO monad method implementations (DefIds 150-154)
        // These are referenced by dictionary construction for Functor/Applicative/Monad IO
        let io_methods: [(usize, &str); 5] = [
            (150, "fmap"),
            (151, "pure"),
            (152, "<*>"),
            (153, ">>="),
            (154, ">>"),
        ];
        for (method_id, name) in io_methods {
            let def_id = DefId::new(method_id);
            let var = Var {
                name: Symbol::intern(name),
                id: VarId::new(method_id),
                ty: Ty::Error,
                checked_ty: Ty::Error,
            };
            self.var_map.insert(def_id, var);
        }

        // Identity type + methods (DefIds 10000-10006)
        let identity_methods: [(usize, &str); 7] = [
            (10000, "Identity"),
            (10001, "runIdentity"),
            (10002, "Identity.fmap"),
            (10003, "Identity.pure"),
            (10004, "Identity.<*>"),
            (10005, "Identity.>>="),
            (10006, "Identity.>>"),
        ];
        for (method_id, name) in identity_methods {
            let def_id = DefId::new(method_id);
            let var = Var {
                name: Symbol::intern(name),
                id: VarId::new(method_id),
                ty: Ty::Error,
                checked_ty: Ty::Error,
            };
            self.var_map.insert(def_id, var);
        }

        // MonadTrans/MonadIO class methods + IO MonadIO instance (DefIds 10010-10012)
        let class_methods: [(usize, &str); 3] =
            [(10010, "lift"), (10011, "liftIO"), (10012, "IO.liftIO")];
        for (method_id, name) in class_methods {
            let def_id = DefId::new(method_id);
            let var = Var {
                name: Symbol::intern(name),
                id: VarId::new(method_id),
                ty: Ty::Error,
                checked_ty: Ty::Error,
            };
            self.var_map.insert(def_id, var);
        }

        // ReaderT type + instances + operations (DefIds 10020-10031)
        let reader_t_methods: [(usize, &str); 12] = [
            (10020, "ReaderT"),
            (10021, "runReaderT"),
            (10022, "ReaderT.fmap"),
            (10023, "ReaderT.pure"),
            (10024, "ReaderT.<*>"),
            (10025, "ReaderT.>>="),
            (10026, "ReaderT.>>"),
            (10027, "ReaderT.lift"),
            (10028, "ReaderT.liftIO"),
            (10029, "ask"),
            (10030, "asks"),
            (10031, "local"),
        ];
        for (method_id, name) in reader_t_methods {
            let def_id = DefId::new(method_id);
            let var = Var {
                name: Symbol::intern(name),
                id: VarId::new(method_id),
                ty: Ty::Error,
                checked_ty: Ty::Error,
            };
            self.var_map.insert(def_id, var);
        }

        // StateT type + instances + operations (DefIds 10040-10055)
        let state_t_methods: [(usize, &str); 15] = [
            (10040, "StateT"),
            (10041, "runStateT"),
            (10042, "StateT.fmap"),
            (10043, "StateT.pure"),
            (10044, "StateT.<*>"),
            (10045, "StateT.>>="),
            (10046, "StateT.>>"),
            (10047, "StateT.lift"),
            (10048, "StateT.liftIO"),
            (10049, "get"),
            (10050, "put"),
            (10051, "modify"),
            (10053, "gets"),
            (10054, "evalStateT"),
            (10055, "execStateT"),
        ];
        for (method_id, name) in state_t_methods {
            let def_id = DefId::new(method_id);
            let var = Var {
                name: Symbol::intern(name),
                id: VarId::new(method_id),
                ty: Ty::Error,
                checked_ty: Ty::Error,
            };
            self.var_map.insert(def_id, var);
        }
    }

    /// Register built-in type classes and their instances.
    ///
    /// This sets up the type class hierarchy (Eq, Ord, Num, etc.) and
    /// registers instances for built-in types (Int, Float, Bool, Char).
    fn register_builtin_classes(&mut self) {
        // Helper to create a type constructor
        let make_ty = |name: &str| -> Ty { Ty::Con(TyCon::new(Symbol::intern(name), Kind::Star)) };

        // === Register Eq class ===
        // Methods: == (/=)
        // DefIds: == is 27, /= is 28
        let eq_class = ClassInfo {
            name: Symbol::intern("Eq"),
            param_count: 1,
            // With the descriptor (BHC-BRIEF-0011) under the closure IO model.
            methods: if crate::dictionary::builtin_show_dicts_enabled() {
                crate::dictionary::EQ_DICT_METHODS
                    .iter()
                    .map(|m| Symbol::intern(m))
                    .collect()
            } else {
                vec![Symbol::intern("=="), Symbol::intern("/=")]
            },
            method_types: FxHashMap::default(),
            superclasses: vec![],
            superclass_params: vec![],
            superclass_args: Vec::new(),
            defaults: FxHashMap::default(),
            assoc_types: vec![],
        };
        self.class_registry.register_class(eq_class);

        // === Register Ord class ===
        // Methods: compare, <, <=, >, >=, min, max
        // DefIds: < is 29, <= is 30, > is 31, >= is 32, compare is 89, min is 90, max is 91
        let ord_class = ClassInfo {
            name: Symbol::intern("Ord"),
            param_count: 1,
            methods: if crate::dictionary::builtin_show_dicts_enabled() {
                crate::dictionary::ORD_DICT_METHODS
                    .iter()
                    .map(|m| Symbol::intern(m))
                    .collect()
            } else {
                vec![
                    Symbol::intern("compare"),
                    Symbol::intern("<"),
                    Symbol::intern("<="),
                    Symbol::intern(">"),
                    Symbol::intern(">="),
                    Symbol::intern("min"),
                    Symbol::intern("max"),
                ]
            },
            method_types: FxHashMap::default(),
            superclasses: vec![Symbol::intern("Eq")],
            superclass_params: vec![],
            superclass_args: Vec::new(),
            defaults: FxHashMap::default(),
            assoc_types: vec![],
        };
        self.class_registry.register_class(ord_class);

        // === Register Num class ===
        // Methods: +, -, *, negate, abs, signum, fromInteger
        // DefIds: + is 18, - is 19, * is 20, negate is 82, abs is 83, signum is 84, fromInteger is 80
        let num_class = ClassInfo {
            name: Symbol::intern("Num"),
            param_count: 1,
            methods: vec![
                Symbol::intern("+"),
                Symbol::intern("-"),
                Symbol::intern("*"),
                Symbol::intern("negate"),
                Symbol::intern("abs"),
                Symbol::intern("signum"),
                Symbol::intern("fromInteger"),
            ],
            method_types: FxHashMap::default(),
            superclasses: vec![],
            superclass_params: vec![],
            superclass_args: Vec::new(),
            defaults: FxHashMap::default(),
            assoc_types: vec![],
        };
        self.class_registry.register_class(num_class);

        // === Register Fractional class ===
        // Methods: /, recip, fromRational
        // DefIds: / is 21, fromRational is 81
        let fractional_class = ClassInfo {
            name: Symbol::intern("Fractional"),
            param_count: 1,
            methods: vec![
                Symbol::intern("/"),
                Symbol::intern("recip"),
                Symbol::intern("fromRational"),
            ],
            method_types: FxHashMap::default(),
            superclasses: vec![Symbol::intern("Num")],
            superclass_params: vec![],
            superclass_args: Vec::new(),
            defaults: FxHashMap::default(),
            assoc_types: vec![],
        };
        self.class_registry.register_class(fractional_class);

        // === Register Real and Integral (BHC-BRIEF-0011) ===
        // Only when they are dictionary-passed: their dictionaries are
        // `(Num, Ord, toRational)` and `(Real, quot, …, toInteger)`;
        // `Integral`'s `Enum` superclass has no field.
        if bhc_types::integral_dicts_enabled() {
            let class = |name: &str, methods: &[&str], superclasses: &[&str]| ClassInfo {
                name: Symbol::intern(name),
                param_count: 1,
                methods: methods.iter().map(|m| Symbol::intern(m)).collect(),
                method_types: FxHashMap::default(),
                superclasses: superclasses.iter().map(|c| Symbol::intern(c)).collect(),
                superclass_params: vec![],
                superclass_args: Vec::new(),
                defaults: FxHashMap::default(),
                assoc_types: vec![],
            };
            self.class_registry.register_class(class(
                "Real",
                crate::dictionary::REAL_METHODS,
                &["Num", "Ord"],
            ));
            self.class_registry.register_class(class(
                "Integral",
                crate::dictionary::INTEGRAL_METHODS,
                &["Real"],
            ));
        }

        // === Register Show class ===
        // Methods: show
        // DefIds: show is 92
        // Under the closure IO model a Show dictionary is descriptor-backed
        // (BHC-BRIEF-0011): `showsPrec`, `show`, `showList` over a descriptor,
        // which it carries as `$desc` for the dictionaries built from it.
        let show_methods: Vec<Symbol> = if crate::dictionary::builtin_show_dicts_enabled() {
            crate::dictionary::SHOW_DICT_METHODS
                .iter()
                .map(|m| Symbol::intern(m))
                .collect()
        } else {
            vec![Symbol::intern("show")]
        };
        let show_class = ClassInfo {
            name: Symbol::intern("Show"),
            param_count: 1,
            methods: show_methods,
            method_types: FxHashMap::default(),
            superclasses: vec![],
            superclass_params: vec![],
            superclass_args: Vec::new(),
            defaults: FxHashMap::default(),
            assoc_types: vec![],
        };
        self.class_registry.register_class(show_class);

        // === Register Read class ===
        // Under the closure IO model a `Read` constraint on a type variable
        // is dictionary-passed (BHC-BRIEF-0011): the dictionary holds
        // `readsPrec` at its type.
        if crate::dictionary::builtin_show_dicts_enabled() {
            self.class_registry.register_class(ClassInfo {
                name: Symbol::intern("Read"),
                param_count: 1,
                methods: crate::dictionary::READ_DICT_METHODS
                    .iter()
                    .map(|m| Symbol::intern(m))
                    .collect(),
                method_types: FxHashMap::default(),
                superclasses: vec![],
                superclass_params: vec![],
                superclass_args: Vec::new(),
                defaults: FxHashMap::default(),
                assoc_types: vec![],
            });
        }

        // === Register instances for Int ===
        let int_ty = make_ty("Int");
        self.register_builtin_instance("Eq", &int_ty, &[(27, "=="), (28, "/=")]);
        self.register_builtin_instance(
            "Ord",
            &int_ty,
            &[
                (89, "compare"),
                (29, "<"),
                (30, "<="),
                (31, ">"),
                (32, ">="),
                (90, "min"),
                (91, "max"),
            ],
        );
        self.register_builtin_instance(
            "Num",
            &int_ty,
            &[
                (18, "+"),
                (19, "-"),
                (20, "*"),
                (82, "negate"),
                (83, "abs"),
                (84, "signum"),
                (80, "fromInteger"),
            ],
        );
        self.register_builtin_instance("Show", &int_ty, &[(92, "show")]);

        // === Register instances for Float ===
        let float_ty = make_ty("Float");
        self.register_builtin_instance("Eq", &float_ty, &[(27, "=="), (28, "/=")]);
        self.register_builtin_instance(
            "Ord",
            &float_ty,
            &[
                (89, "compare"),
                (29, "<"),
                (30, "<="),
                (31, ">"),
                (32, ">="),
                (90, "min"),
                (91, "max"),
            ],
        );
        self.register_builtin_instance(
            "Num",
            &float_ty,
            &[
                (18, "+"),
                (19, "-"),
                (20, "*"),
                (82, "negate"),
                (83, "abs"),
                (84, "signum"),
                (80, "fromInteger"),
            ],
        );
        self.register_builtin_instance(
            "Fractional",
            &float_ty,
            &[(21, "/"), (81, "fromRational"), (21, "recip")],
        );
        self.register_builtin_instance("Show", &float_ty, &[(92, "show")]);

        // === Register instances for Bool ===
        let bool_ty = make_ty("Bool");
        self.register_builtin_instance("Eq", &bool_ty, &[(27, "=="), (28, "/=")]);
        self.register_builtin_instance(
            "Ord",
            &bool_ty,
            &[
                (89, "compare"),
                (29, "<"),
                (30, "<="),
                (31, ">"),
                (32, ">="),
                (90, "min"),
                (91, "max"),
            ],
        );
        self.register_builtin_instance("Show", &bool_ty, &[(92, "show")]);

        // === Register instances for Char ===
        let char_ty = make_ty("Char");
        self.register_builtin_instance("Eq", &char_ty, &[(27, "=="), (28, "/=")]);
        self.register_builtin_instance(
            "Ord",
            &char_ty,
            &[
                (89, "compare"),
                (29, "<"),
                (30, "<="),
                (31, ">"),
                (32, ">="),
                (90, "min"),
                (91, "max"),
            ],
        );
        self.register_builtin_instance("Show", &char_ty, &[(92, "show")]);

        // === Register instances for Rational ===
        let rational_ty = make_ty("Rational");
        self.register_builtin_instance("Eq", &rational_ty, &[(27, "=="), (28, "/=")]);
        self.register_builtin_instance(
            "Ord",
            &rational_ty,
            &[
                (89, "compare"),
                (29, "<"),
                (30, "<="),
                (31, ">"),
                (32, ">="),
                (90, "min"),
                (91, "max"),
            ],
        );
        self.register_builtin_instance(
            "Num",
            &rational_ty,
            &[
                (18, "+"),
                (19, "-"),
                (20, "*"),
                (82, "negate"),
                (83, "abs"),
                (84, "signum"),
                (80, "fromInteger"),
            ],
        );
        self.register_builtin_instance(
            "Fractional",
            &rational_ty,
            &[(21, "/"), (81, "fromRational")],
        );
        self.register_builtin_instance("Show", &rational_ty, &[(92, "show")]);

        // === Register Functor class ===
        // Methods: fmap, <$ (fmap is also known as <$>, DefId 43). `<$` is
        // dispatched by rewriting to `fmap (const x)` when the instance has no
        // `$instance_<$` of its own (parsec's ParsecT relies on the default).
        let functor_class = ClassInfo {
            name: Symbol::intern("Functor"),
            param_count: 1,
            methods: vec![Symbol::intern("fmap"), Symbol::intern("<$")],
            method_types: FxHashMap::default(),
            superclasses: vec![],
            superclass_params: vec![],
            superclass_args: Vec::new(),
            defaults: FxHashMap::default(),
            assoc_types: vec![],
        };
        self.class_registry.register_class(functor_class);

        // === Register Applicative class ===
        // Methods: pure, <*>
        // Superclass: Functor
        let applicative_class = ClassInfo {
            name: Symbol::intern("Applicative"),
            param_count: 1,
            // `*>`/`<*` appended so a point-free instance alias (parsec's
            // `(>>) = (Applicative.*>)`) resolves them as class methods and
            // dispatches to the named instance method
            // (`$instance_*>_ParsecT`). Appending keeps existing method
            // indices unchanged; builtin monads still take the codegen fast
            // path (dispatch falls through when no named instance exists).
            methods: vec![
                Symbol::intern("pure"),
                Symbol::intern("<*>"),
                Symbol::intern("*>"),
                Symbol::intern("<*"),
            ],
            method_types: FxHashMap::default(),
            superclasses: vec![Symbol::intern("Functor")],
            superclass_params: vec![],
            superclass_args: Vec::new(),
            defaults: FxHashMap::default(),
            assoc_types: vec![],
        };
        self.class_registry.register_class(applicative_class);

        // === Register Monad class ===
        // Methods: >>=, >>
        // Superclass: Applicative
        let monad_class = ClassInfo {
            name: Symbol::intern("Monad"),
            param_count: 1,
            methods: vec![Symbol::intern(">>="), Symbol::intern(">>")],
            method_types: FxHashMap::default(),
            superclasses: vec![Symbol::intern("Applicative")],
            superclass_params: vec![],
            superclass_args: Vec::new(),
            defaults: FxHashMap::default(),
            assoc_types: vec![],
        };
        self.class_registry.register_class(monad_class);

        // === Register Alternative class ===
        // Methods: <|>, empty. Dispatch resolves to a named instance method
        // (`$instance_<|>_ParsecT`), so the method-index layout does not
        // matter here. A bare `empty`/`mzero` occurrence dispatches via its
        // typeck-recorded result type (`monad_head_of_method_occurrence`);
        // when no named instance exists it falls through to the builtin as
        // before. Superclass: Applicative.
        let alternative_class = ClassInfo {
            name: Symbol::intern("Alternative"),
            param_count: 1,
            methods: vec![Symbol::intern("<|>"), Symbol::intern("empty")],
            method_types: FxHashMap::default(),
            superclasses: vec![Symbol::intern("Applicative")],
            superclass_params: vec![],
            superclass_args: Vec::new(),
            defaults: FxHashMap::default(),
            assoc_types: vec![],
        };
        self.class_registry.register_class(alternative_class);

        // `traverse` reaches an instance through `lower_user_traversal`; the
        // class is here for its dictionary's slots, whose superclasses give
        // `fmap` and the folds under `Traversable t =>`.
        if crate::dictionary::foldable_dicts_enabled() {
            self.class_registry.register_class(ClassInfo {
                name: Symbol::intern("Traversable"),
                param_count: 1,
                methods: vec![Symbol::intern("traverse")],
                method_types: FxHashMap::default(),
                superclasses: vec![Symbol::intern("Functor"), Symbol::intern("Foldable")],
                superclass_params: vec![],
                superclass_args: Vec::new(),
                defaults: FxHashMap::default(),
                assoc_types: vec![],
            });
        }

        // === Register Semigroup / Monoid classes ===
        // Dispatch resolves to named instance methods; `mconcat` with no
        // dedicated instance method is rewritten to `foldr mappend mempty`
        // at the dispatch site (its class default).
        let semigroup_class = ClassInfo {
            name: Symbol::intern("Semigroup"),
            param_count: 1,
            methods: vec![Symbol::intern("<>")],
            method_types: FxHashMap::default(),
            superclasses: vec![],
            superclass_params: vec![],
            superclass_args: Vec::new(),
            defaults: FxHashMap::default(),
            assoc_types: vec![],
        };
        self.class_registry.register_class(semigroup_class);
        let monoid_class = ClassInfo {
            name: Symbol::intern("Monoid"),
            param_count: 1,
            methods: vec![
                Symbol::intern("mempty"),
                Symbol::intern("mappend"),
                Symbol::intern("mconcat"),
            ],
            method_types: FxHashMap::default(),
            superclasses: vec![Symbol::intern("Semigroup")],
            superclass_params: vec![],
            superclass_args: Vec::new(),
            defaults: FxHashMap::default(),
            assoc_types: vec![],
        };
        self.class_registry.register_class(monoid_class);

        // `Default` (data-default). The class is declared in an external package
        // bhc never sees; only pandoc's `instance Default ReaderOptions where
        // def = …` reaches us. Registering the class here lets those instances
        // bind against it and lets `def` (a result-type-determined value method,
        // exactly like `mempty`) dispatch to the concrete instance instead of
        // stubbing. See MONAD_FAMILY_CLASSES / the `is_value_class` set.
        let default_class = ClassInfo {
            name: Symbol::intern("Default"),
            param_count: 1,
            methods: vec![Symbol::intern("def")],
            method_types: FxHashMap::default(),
            superclasses: vec![],
            superclass_params: vec![],
            superclass_args: Vec::new(),
            defaults: FxHashMap::default(),
            assoc_types: vec![],
        };
        self.class_registry.register_class(default_class);

        // Builtin `Semigroup Text` / `Monoid Text` instances: Text is a
        // builtin type with no Haskell instance declaration anywhere, so
        // dispatch at the concrete type would otherwise find nothing and
        // lower `t <> u` to an unresolved-method error closure (pandoc's
        // ensureFinalNewlines hit exactly that at runtime). Route the
        // methods at vars named for the codegen Text builtins.
        {
            let text_ty = Ty::Con(bhc_types::TyCon::new(
                Symbol::intern("Text"),
                bhc_types::Kind::Star,
            ));
            self.register_builtin_text_instance_vars();
            let append_id = DefId::new(790_000);
            let empty_id = DefId::new(790_001);
            let concat_id = DefId::new(790_002);
            let mut sg_methods = FxHashMap::default();
            sg_methods.insert(Symbol::intern("<>"), append_id);
            self.class_registry
                .register_instance(crate::dictionary::InstanceInfo {
                    class: Symbol::intern("Semigroup"),
                    instance_types: vec![text_ty.clone()],
                    methods: sg_methods,
                    superclass_instances: Vec::new(),
                    assoc_type_impls: FxHashMap::default(),
                    instance_constraints: Vec::new(),
                });
            let mut mo_methods = FxHashMap::default();
            mo_methods.insert(Symbol::intern("mempty"), empty_id);
            mo_methods.insert(Symbol::intern("mappend"), append_id);
            mo_methods.insert(Symbol::intern("mconcat"), concat_id);
            self.class_registry
                .register_instance(crate::dictionary::InstanceInfo {
                    class: Symbol::intern("Monoid"),
                    instance_types: vec![text_ty],
                    methods: mo_methods,
                    superclass_instances: vec![Ty::Con(bhc_types::TyCon::new(
                        Symbol::intern("Text"),
                        bhc_types::Kind::Star,
                    ))],
                    assoc_type_impls: FxHashMap::default(),
                    instance_constraints: Vec::new(),
                });
        }

        // `Semigroup Builder` / `Monoid Builder`: `<>`, `mempty` and
        // `mconcat` on bytestring's `Builder` lowered to a stub, so code
        // that builds output with `Builder` (binary, aeson) did not compile.
        {
            let builder_ty = Ty::Con(bhc_types::TyCon::new(
                Symbol::intern("Builder"),
                bhc_types::Kind::Star,
            ));
            let mut sg_methods = FxHashMap::default();
            sg_methods.insert(Symbol::intern("<>"), DefId::new(790_019));
            self.class_registry
                .register_instance(crate::dictionary::InstanceInfo {
                    class: Symbol::intern("Semigroup"),
                    instance_types: vec![builder_ty.clone()],
                    methods: sg_methods,
                    superclass_instances: Vec::new(),
                    assoc_type_impls: FxHashMap::default(),
                    instance_constraints: Vec::new(),
                });
            let mut mo_methods = FxHashMap::default();
            mo_methods.insert(Symbol::intern("mempty"), DefId::new(790_020));
            mo_methods.insert(Symbol::intern("mappend"), DefId::new(790_019));
            mo_methods.insert(Symbol::intern("mconcat"), DefId::new(790_021));
            self.class_registry
                .register_instance(crate::dictionary::InstanceInfo {
                    class: Symbol::intern("Monoid"),
                    instance_types: vec![builder_ty.clone()],
                    methods: mo_methods,
                    superclass_instances: vec![builder_ty],
                    assoc_type_impls: FxHashMap::default(),
                    instance_constraints: Vec::new(),
                });
        }

        // `Semigroup`/`Monoid` of the strict `ByteString` and of
        // `ShortByteString`: `<>` and `mempty` on either lowered to a stub
        // (os-string's `(bInp, mempty)`).
        for name in ["ByteString", "ShortByteString"] {
            let ty = Ty::Con(bhc_types::TyCon::new(
                Symbol::intern(name),
                bhc_types::Kind::Star,
            ));
            let mut sg_methods = FxHashMap::default();
            sg_methods.insert(Symbol::intern("<>"), DefId::new(790_022));
            self.class_registry
                .register_instance(crate::dictionary::InstanceInfo {
                    class: Symbol::intern("Semigroup"),
                    instance_types: vec![ty.clone()],
                    methods: sg_methods,
                    superclass_instances: Vec::new(),
                    assoc_type_impls: FxHashMap::default(),
                    instance_constraints: Vec::new(),
                });
            let mut mo_methods = FxHashMap::default();
            mo_methods.insert(Symbol::intern("mempty"), DefId::new(790_023));
            mo_methods.insert(Symbol::intern("mappend"), DefId::new(790_022));
            self.class_registry
                .register_instance(crate::dictionary::InstanceInfo {
                    class: Symbol::intern("Monoid"),
                    instance_types: vec![ty.clone()],
                    methods: mo_methods,
                    superclass_instances: vec![ty],
                    assoc_type_impls: FxHashMap::default(),
                    instance_constraints: Vec::new(),
                });
        }

        // `Semigroup ()` / `Monoid ()`. A writer of `()` — pandoc's
        // `AnnotatedTable` runs `RWS ([ColSpec], Int) () RowNumber` — combines
        // its output with `<>` and starts from `mempty` at `()`, and with no
        // instance both lowered to a `<>` stub (the RWS bind segfaulted).
        // `()` is spelled both as the empty tuple and as the `()` constructor.
        for unit_ty in [
            Ty::Tuple(Vec::new()),
            Ty::Con(bhc_types::TyCon::new(
                Symbol::intern("()"),
                bhc_types::Kind::Star,
            )),
        ] {
            let mut sg_methods = FxHashMap::default();
            sg_methods.insert(Symbol::intern("<>"), DefId::new(790_014));
            self.class_registry
                .register_instance(crate::dictionary::InstanceInfo {
                    class: Symbol::intern("Semigroup"),
                    instance_types: vec![unit_ty.clone()],
                    methods: sg_methods,
                    superclass_instances: Vec::new(),
                    assoc_type_impls: FxHashMap::default(),
                    instance_constraints: Vec::new(),
                });
            let mut mo_methods = FxHashMap::default();
            mo_methods.insert(Symbol::intern("mempty"), DefId::new(790_015));
            mo_methods.insert(Symbol::intern("mappend"), DefId::new(790_014));
            mo_methods.insert(Symbol::intern("mconcat"), DefId::new(790_016));
            self.class_registry
                .register_instance(crate::dictionary::InstanceInfo {
                    class: Symbol::intern("Monoid"),
                    instance_types: vec![unit_ty.clone()],
                    methods: mo_methods,
                    superclass_instances: vec![unit_ty],
                    assoc_type_impls: FxHashMap::default(),
                    instance_constraints: Vec::new(),
                });
        }

        // `Semigroup (Maybe a)`. bhc had no instance, so pandoc's option
        // parser — `optInputFiles opts <> mbArgs` — lowered `<>` to an
        // unresolved method and segfaulted. The Nothing cases are exact; two
        // `Just`s need the ELEMENT's instance and abort with a message.
        {
            let maybe_head = Ty::App(
                Box::new(Ty::Con(bhc_types::TyCon::new(
                    Symbol::intern("Maybe"),
                    bhc_types::Kind::Arrow(
                        Box::new(bhc_types::Kind::Star),
                        Box::new(bhc_types::Kind::Star),
                    ),
                ))),
                Box::new(Ty::Var(bhc_types::TyVar::new_star(0xFFF7_0005))),
            );
            let mut sg_methods = FxHashMap::default();
            sg_methods.insert(Symbol::intern("<>"), DefId::new(790_012));
            self.class_registry
                .register_instance(crate::dictionary::InstanceInfo {
                    class: Symbol::intern("Semigroup"),
                    instance_types: vec![maybe_head],
                    methods: sg_methods,
                    superclass_instances: Vec::new(),
                    assoc_type_impls: FxHashMap::default(),
                    instance_constraints: Vec::new(),
                });
        }

        // Lists get builtin `Semigroup` and `Monoid` instances.
        // Without this, `"ab" <> "cd"` and `[1,2] <> [3]` lowered to an
        // unresolved-method stub. `mappend` and `mconcat` would work too, but
        // registering the Monoid instance also exposes `mempty`, and `mempty`
        // at a list type does not currently produce an empty list —
        // `length (mempty :: [Int])` answers 5. A loud stub for the Monoid
        // methods beats a silent wrong answer for `mempty`.
        {
            let list_head = Ty::List(Box::new(Ty::Var(bhc_types::TyVar::new_star(0xFFF7_0004))));
            let mut sg_methods = FxHashMap::default();
            sg_methods.insert(Symbol::intern("<>"), DefId::new(790_009));
            self.class_registry
                .register_instance(crate::dictionary::InstanceInfo {
                    class: Symbol::intern("Semigroup"),
                    instance_types: vec![list_head.clone()],
                    methods: sg_methods,
                    superclass_instances: Vec::new(),
                    assoc_type_impls: FxHashMap::default(),
                    instance_constraints: Vec::new(),
                });
            let mut mo_methods = FxHashMap::default();
            mo_methods.insert(Symbol::intern("mempty"), DefId::new(790_010));
            mo_methods.insert(Symbol::intern("mappend"), DefId::new(790_009));
            mo_methods.insert(Symbol::intern("mconcat"), DefId::new(790_011));
            self.class_registry
                .register_instance(crate::dictionary::InstanceInfo {
                    class: Symbol::intern("Monoid"),
                    instance_types: vec![list_head.clone()],
                    methods: mo_methods,
                    superclass_instances: vec![list_head],
                    assoc_type_impls: FxHashMap::default(),
                    instance_constraints: Vec::new(),
                });
        }

        // A builtin `Functor []` instance, so a `Functor t` dictionary can be
        // built at the list type: under the closure IO model a context's
        // `Traversable t` supplies one (`with_functor_from_traversable`), and
        // pandoc-types' generic `Walkable a (t b)` maps lists through it.
        {
            // Keyed at the list CONSTRUCTOR (`Functor`'s parameter has kind
            // `* -> *`): matching an instance head `t b` against `[x]` binds
            // `t` to `[]`.
            let list_head = Ty::Con(bhc_types::TyCon::new(
                Symbol::intern("[]"),
                bhc_types::Kind::Arrow(
                    Box::new(bhc_types::Kind::Star),
                    Box::new(bhc_types::Kind::Star),
                ),
            ));
            let mut fn_methods = FxHashMap::default();
            fn_methods.insert(Symbol::intern("fmap"), DefId::new(790_013));
            self.class_registry
                .register_instance(crate::dictionary::InstanceInfo {
                    class: Symbol::intern("Functor"),
                    instance_types: vec![list_head.clone()],
                    methods: fn_methods,
                    superclass_instances: Vec::new(),
                    assoc_type_impls: FxHashMap::default(),
                    instance_constraints: Vec::new(),
                });
            // `Applicative []`: without it `fs <*> xs` at a list resolved no
            // instance, stayed the bare builtin, and codegen called the list
            // of functions as a closure (#63).
            let mut ap_methods = FxHashMap::default();
            ap_methods.insert(Symbol::intern("pure"), DefId::new(790_017));
            ap_methods.insert(Symbol::intern("<*>"), DefId::new(790_018));
            self.class_registry
                .register_instance(crate::dictionary::InstanceInfo {
                    class: Symbol::intern("Applicative"),
                    instance_types: vec![list_head.clone()],
                    methods: ap_methods,
                    superclass_instances: vec![list_head],
                    assoc_type_impls: FxHashMap::default(),
                    instance_constraints: Vec::new(),
                });
        }

        // Builtin `Semigroup`/`Monoid` instances for the container builtins
        // Set and Map (same reasoning as Text above): `mempty :: Set a` has
        // no Haskell instance anywhere, so pandoc's
        // `emptyExtensions = Extensions mempty` lowered to a garbage-valued
        // stub and `Set.member` walked it (Rust BTreeSet panic). Route the
        // methods at the codegen container builtins; left-biased
        // `Data.Map.union` matches the Monoid (Map k v) contract.
        {
            let star_to_star =
                bhc_types::Kind::Arrow(Box::new(bhc_types::Kind::Star), Box::new(Kind::Star));
            let set_head = Ty::App(
                Box::new(Ty::Con(bhc_types::TyCon::new(
                    Symbol::intern("Set"),
                    star_to_star.clone(),
                ))),
                Box::new(Ty::Var(bhc_types::TyVar::new_star(0xFFF7_0001))),
            );
            let map_head = Ty::App(
                Box::new(Ty::App(
                    Box::new(Ty::Con(bhc_types::TyCon::new(
                        Symbol::intern("Map"),
                        bhc_types::Kind::Arrow(Box::new(Kind::Star), Box::new(star_to_star)),
                    ))),
                    Box::new(Ty::Var(bhc_types::TyVar::new_star(0xFFF7_0002))),
                )),
                Box::new(Ty::Var(bhc_types::TyVar::new_star(0xFFF7_0003))),
            );
            for (head, union_id, empty_id, unions_id) in [
                (set_head, 790_003, 790_004, 790_005),
                (map_head, 790_006, 790_007, 790_008),
            ] {
                let mut sg_methods = FxHashMap::default();
                sg_methods.insert(Symbol::intern("<>"), DefId::new(union_id));
                self.class_registry
                    .register_instance(crate::dictionary::InstanceInfo {
                        class: Symbol::intern("Semigroup"),
                        instance_types: vec![head.clone()],
                        methods: sg_methods,
                        superclass_instances: Vec::new(),
                        assoc_type_impls: FxHashMap::default(),
                        instance_constraints: Vec::new(),
                    });
                let mut mo_methods = FxHashMap::default();
                mo_methods.insert(Symbol::intern("mempty"), DefId::new(empty_id));
                mo_methods.insert(Symbol::intern("mappend"), DefId::new(union_id));
                mo_methods.insert(Symbol::intern("mconcat"), DefId::new(unions_id));
                self.class_registry
                    .register_instance(crate::dictionary::InstanceInfo {
                        class: Symbol::intern("Monoid"),
                        instance_types: vec![head.clone()],
                        methods: mo_methods,
                        superclass_instances: vec![head],
                        assoc_type_impls: FxHashMap::default(),
                        instance_constraints: Vec::new(),
                    });
            }
        }

        // === Register MonadPlus class ===
        // Methods: mplus, mzero (dispatched like `empty` above; parsec's
        // `choice ps = foldr (<|>) mzero ps` needs the bare `mzero` resolved
        // to `$instance_mzero_ParsecT`). Superclasses: Monad and Alternative,
        // whose `<|>`, `empty`, `many` and `optional` a `MonadPlus m =>`
        // function uses without naming it (parser-combinators'
        // `Control.Monad.Combinators`).
        let monad_plus_class = ClassInfo {
            name: Symbol::intern("MonadPlus"),
            param_count: 1,
            methods: vec![Symbol::intern("mplus"), Symbol::intern("mzero")],
            method_types: FxHashMap::default(),
            superclasses: vec![Symbol::intern("Monad"), Symbol::intern("Alternative")],
            superclass_params: vec![],
            superclass_args: Vec::new(),
            defaults: FxHashMap::default(),
            assoc_types: vec![],
        };
        self.class_registry.register_class(monad_plus_class);

        // === Register Storable class === (spec/BHC-BRIEF-0007)
        // Dictionary-passed, so `getPtr :: Storable a => Int -> Get a`
        // (binary) peeks at whatever type it is used at. A builtin type's
        // dictionary is built from its layout (`storable_dict`); a user
        // instance's as any class's.
        let storable_class = ClassInfo {
            name: Symbol::intern("Storable"),
            param_count: 1,
            methods: STORABLE_METHODS.iter().map(|m| Symbol::intern(m)).collect(),
            method_types: FxHashMap::default(),
            superclasses: vec![],
            superclass_params: vec![],
            superclass_args: Vec::new(),
            defaults: FxHashMap::default(),
            assoc_types: vec![],
        };
        self.class_registry.register_class(storable_class);

        // === Register MonadFail class ===
        // Method: fail. Superclass: Monad. Without it `fail` was no class's
        // method, so `Prelude.fail "…"` in a parsec parser never reached
        // `instance MonadFail (ParsecT s u m)` and ran the builtin stub
        // (pandoc's `oneOfStrings`, on any `<` or `&` in markdown).
        let monad_fail_class = ClassInfo {
            name: Symbol::intern("MonadFail"),
            param_count: 1,
            methods: vec![Symbol::intern("fail")],
            method_types: FxHashMap::default(),
            superclasses: vec![Symbol::intern("Monad")],
            superclass_params: vec![],
            superclass_args: Vec::new(),
            defaults: FxHashMap::default(),
            assoc_types: vec![],
        };
        self.class_registry.register_class(monad_fail_class);

        // === Register IO instances for Functor/Applicative/Monad ===
        // IO has kind * -> *, so we construct it as a type application
        let io_kind = Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star));
        let io_ty = Ty::Con(TyCon::new(Symbol::intern("IO"), io_kind));

        // IO's Functor/Applicative/Monad methods live in the same reserved
        // range as the other builtin monads (10000+), NOT at 150-154.
        // `DictContext::method_reference` consults the module's var_map before
        // its own name table, and DefIds that low are real module exports —
        // 150-154 land on `Control.Exception`'s `throwIO`/`bracket`/`bracket_`,
        // so an IO dictionary built from them had those in its method slots.
        self.register_builtin_instance("Functor", &io_ty, &[(10060, "fmap")]);
        self.register_builtin_instance("Applicative", &io_ty, &[(10061, "pure"), (10062, "<*>")]);
        self.register_builtin_instance("Monad", &io_ty, &[(10063, ">>="), (10064, ">>")]);

        // Under the closure IO model MonadTrans/MonadIO, Identity and the
        // transformers, with all their instances, are the Haskell library in
        // stdlib/bhc-transformers/hs (spec/BHC-BRIEF-0005).
        if bhc_types::io_closure_mode() {
            return;
        }

        // === Register MonadTrans class ===
        // Methods: lift
        let monad_trans_class = ClassInfo {
            name: Symbol::intern("MonadTrans"),
            param_count: 1,
            methods: vec![Symbol::intern("lift")],
            method_types: FxHashMap::default(),
            superclasses: vec![],
            superclass_params: vec![],
            superclass_args: Vec::new(),
            defaults: FxHashMap::default(),
            assoc_types: vec![],
        };
        self.class_registry.register_class(monad_trans_class);

        // === Register MonadIO class ===
        // Methods: liftIO
        // Superclass: Monad
        let monad_io_class = ClassInfo {
            name: Symbol::intern("MonadIO"),
            param_count: 1,
            methods: vec![Symbol::intern("liftIO")],
            method_types: FxHashMap::default(),
            superclasses: vec![Symbol::intern("Monad")],
            superclass_params: vec![],
            superclass_args: Vec::new(),
            defaults: FxHashMap::default(),
            assoc_types: vec![],
        };
        self.class_registry.register_class(monad_io_class);

        // MonadIO IO: liftIO = id (DefId 10012)
        self.register_builtin_instance("MonadIO", &io_ty, &[(10012, "liftIO")]);

        // === Register Identity type and instances ===
        let identity_kind = Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star));
        let identity_ty = Ty::Con(TyCon::new(Symbol::intern("Identity"), identity_kind));

        self.register_builtin_instance("Functor", &identity_ty, &[(10002, "fmap")]);
        self.register_builtin_instance(
            "Applicative",
            &identity_ty,
            &[(10003, "pure"), (10004, "<*>")],
        );
        self.register_builtin_instance("Monad", &identity_ty, &[(10005, ">>="), (10006, ">>")]);

        // === Register ReaderT instances ===
        // ReaderT r m is represented as a partially applied type constructor
        // For codegen, we match on the name "ReaderT" rather than the full type
        let reader_t_kind = Kind::Arrow(
            Box::new(Kind::Star),
            Box::new(Kind::Arrow(
                Box::new(Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star))),
                Box::new(Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star))),
            )),
        );
        let reader_t_ty = Ty::Con(TyCon::new(Symbol::intern("ReaderT"), reader_t_kind));

        self.register_builtin_instance("Functor", &reader_t_ty, &[(10022, "fmap")]);
        self.register_builtin_instance(
            "Applicative",
            &reader_t_ty,
            &[(10023, "pure"), (10024, "<*>")],
        );
        self.register_builtin_instance("Monad", &reader_t_ty, &[(10025, ">>="), (10026, ">>")]);
        self.register_builtin_instance("MonadTrans", &reader_t_ty, &[(10027, "lift")]);
        self.register_builtin_instance("MonadIO", &reader_t_ty, &[(10028, "liftIO")]);

        // === Register StateT instances ===
        let state_t_kind = Kind::Arrow(
            Box::new(Kind::Star),
            Box::new(Kind::Arrow(
                Box::new(Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star))),
                Box::new(Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star))),
            )),
        );
        let state_t_ty = Ty::Con(TyCon::new(Symbol::intern("StateT"), state_t_kind));

        // === Register ExceptT instances ===
        // Only fmap/pure/>>= — the methods with a value form in codegen's
        // `lower_builtin_direct`. `<*>` and `>>` are deliberately left out so
        // `missing_method_field` fills them with a deferred-error lambda; a
        // registered method with no value form aborts with `unknown builtin`
        // the moment the dictionary is BUILT, which is worse.
        let except_t_kind = Kind::Arrow(
            Box::new(Kind::Star),
            Box::new(Kind::Arrow(
                Box::new(Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star))),
                Box::new(Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star))),
            )),
        );
        let except_t_ty = Ty::Con(TyCon::new(Symbol::intern("ExceptT"), except_t_kind));
        self.register_builtin_instance("Functor", &except_t_ty, &[(10080, "fmap")]);
        self.register_builtin_instance("Applicative", &except_t_ty, &[(10081, "pure")]);
        self.register_builtin_instance("Monad", &except_t_ty, &[(10083, ">>=")]);

        self.register_builtin_instance("Functor", &state_t_ty, &[(10042, "fmap")]);
        self.register_builtin_instance(
            "Applicative",
            &state_t_ty,
            &[(10043, "pure"), (10044, "<*>")],
        );
        self.register_builtin_instance("Monad", &state_t_ty, &[(10045, ">>="), (10046, ">>")]);
        self.register_builtin_instance("MonadTrans", &state_t_ty, &[(10047, "lift")]);
        self.register_builtin_instance("MonadIO", &state_t_ty, &[(10048, "liftIO")]);
    }

    /// Helper to register a builtin instance with method `DefIds`.
    fn register_builtin_instance(
        &mut self,
        class_name: &str,
        instance_type: &Ty,
        methods: &[(usize, &str)],
    ) {
        let mut method_map = FxHashMap::default();
        for (def_id, name) in methods {
            method_map.insert(Symbol::intern(name), DefId::new(*def_id));
        }

        // For superclass instances, use the same instance type
        let class_info = self.class_registry.lookup_class(Symbol::intern(class_name));
        let superclass_instances = class_info
            .map(|c| {
                c.superclasses
                    .iter()
                    .map(|_| instance_type.clone())
                    .collect()
            })
            .unwrap_or_default();

        let instance_info = InstanceInfo {
            class: Symbol::intern(class_name),
            instance_types: vec![instance_type.clone()],
            methods: method_map,
            superclass_instances,
            assoc_type_impls: FxHashMap::default(),
            instance_constraints: vec![],
        };

        self.class_registry.register_instance(instance_info);
    }

    /// A descriptor-backed `Show` dictionary (BHC-BRIEF-0011) at a type that
    /// is not a bare type variable: concrete, from its static descriptor, or
    /// with type variables, from their in-scope dictionaries' descriptors.
    /// `None` for another class, or when a variable's dictionary is missing.
    fn show_desc_dict(&mut self, constraint: &Constraint, span: Span) -> Option<core::Expr> {
        if !crate::dictionary::is_desc_dict_class(constraint.class.as_str())
            || !crate::dictionary::builtin_show_dicts_enabled()
        {
            return None;
        }
        let ty = constraint.args.first()?.clone();
        // A bare variable: its dictionary in scope, or else the unknown
        // type's. A Show dictionary must always be there: a caller that
        // could not build one passed a null placeholder, and parsec's `eof`
        // (`Show t =>`) crashed on it in pandoc.
        if let Ty::Var(_) = ty {
            let want = [self.to_signature_vars(&ty)];
            if let Ok(Some(d)) = self.lookup_dict_for(constraint.class, &want) {
                return Some(core::Expr::Var(d, span));
            }
            if self.lookup_dict(constraint.class).is_some() {
                return None;
            }
            // `Eq a` from an `Ord a` in scope.
            if constraint.class.as_str() == "Eq" {
                if let Some(d) = self.dict_in_scope_or_via_superclass(constraint.class, span) {
                    return Some(d);
                }
            }
        }
        let desc = self.type_desc_expr(&ty, span)?;
        let mut fresh = |n: &str| self.fresh_var(n, Ty::Error, span);
        crate::dictionary::desc_dict_expr(constraint.class.as_str(), desc, &mut fresh, span)
    }

    /// A `Read` dictionary (BHC-BRIEF-0011): for a bare variable, its
    /// dictionary in scope; for any other type, `readsPrec` at the type.
    /// `None` leaves a variable with some other `Read` dictionary in scope to
    /// the general lookup.
    fn read_dict(&mut self, constraint: &Constraint, span: Span) -> Option<core::Expr> {
        if constraint.class.as_str() != "Read" || !crate::dictionary::builtin_show_dicts_enabled() {
            return None;
        }
        let ty = constraint.args.first()?.clone();
        if let Ty::Var(_) = ty {
            let want = [self.to_signature_vars(&ty)];
            if let Ok(Some(d)) = self.lookup_dict_for(constraint.class, &want) {
                return Some(core::Expr::Var(d, span));
            }
        }
        // A variable with no dictionary of its own, or a type the
        // occurrence left unknown (`x <- step readPrec` in a `Read a =>`
        // parser, whose `x` only a later constructor pins), reads by the
        // dictionary in scope: the unknown type has no reader of its own.
        if matches!(ty, Ty::Var(_) | Ty::Error) {
            if let Some(d) = self.lookup_dict(constraint.class) {
                return Some(core::Expr::Var(d.clone(), span));
            }
        }
        let reads_prec = crate::expr::reads_prec_at(self, ty, span)?;
        Some(crate::dictionary::read_dict_expr(reads_prec, span))
    }

    /// The descriptor of `ty` as a Core value: its static descriptor when it
    /// has no type variables, else a template filled at run time from the
    /// in-scope `Show` dictionaries' descriptors of its variables.
    pub(crate) fn type_desc_expr(&mut self, ty: &Ty, span: Span) -> Option<core::Expr> {
        let vars = ty.free_vars();
        if vars.is_empty() {
            return Some(crate::dictionary::type_desc_of(ty.clone(), span));
        }
        // More variables than the resolve primitives take, or no dictionary
        // for one of them: the unknown type's descriptor stands in.
        if vars.len() > 4 {
            return Some(crate::dictionary::type_desc_of(Ty::Error, span));
        }
        let mut descs = Vec::new();
        for v in &vars {
            let want = [self.to_signature_vars(&Ty::Var(v.clone()))];
            // Any of the descriptor-backed classes' dictionaries describes
            // the variable: one known to be for it first.
            let mut desc = self.known_var_desc(&want[0], span);
            for class in ["Show", "Ord", "Eq"] {
                if desc.is_some() {
                    break;
                }
                let class = Symbol::intern(class);
                let dict = match self.lookup_dict_for(class, &want) {
                    Ok(Some(d)) => Some(d),
                    _ => self.lookup_dict(class).cloned(),
                };
                if let Some(d) = dict {
                    desc = self.select_method_from_dict(&d, class, Symbol::intern("$desc"), span);
                }
            }
            descs.push(desc.unwrap_or_else(|| crate::dictionary::type_desc_of(Ty::Error, span)));
        }
        let marked = crate::dictionary::mark_vars(ty, &vars);
        Some(crate::dictionary::desc_resolve(marked, descs, span))
    }

    /// The descriptor of the type variable `var` (the signature's own) out of
    /// a dictionary known to be for it, in scope itself or as a superclass
    /// (`class (Ord k, Show k) => Key k`).
    pub(crate) fn known_var_desc(&mut self, var: &Ty, span: Span) -> Option<core::Expr> {
        ["Show", "Ord", "Eq"].into_iter().find_map(|class| {
            let class = Symbol::intern(class);
            let dict = self.dict_known_for_var(class, var, span)?;
            let dv = self.fresh_var("$desc_dict", Ty::Error, span);
            let desc = self.select_method_from_dict(&dv, class, Symbol::intern("$desc"), span)?;
            Some(core::Expr::Let(
                Box::new(Bind::NonRec(dv, Box::new(dict))),
                Box::new(desc),
                span,
            ))
        })
    }

    /// Whether a dictionary in scope describes one of `ty`'s type variables.
    pub(crate) fn described_in_scope(&mut self, ty: &Ty, span: Span) -> bool {
        ty.free_vars().into_iter().any(|v| {
            let v = self.to_signature_vars(&Ty::Var(v));
            self.known_var_desc(&v, span).is_some()
        })
    }

    /// The `Storable` dictionary of a builtin type: its methods, in
    /// [`STORABLE_METHODS`] order, at the type's layout. `None` for another
    /// class or a type without a builtin layout (a user instance is built as
    /// any instance is).
    fn storable_dict(&mut self, constraint: &Constraint, span: Span) -> Option<core::Expr> {
        if constraint.class.as_str() != "Storable" {
            return None;
        }
        let elem = constraint.args.first()?.clone();
        let mut fields = Vec::new();
        for method in STORABLE_METHODS {
            fields.push(crate::expr::storable_method_at(self, method, &elem, span)?);
        }
        let tuple = core::Expr::Var(
            Var {
                name: Symbol::intern(&format!("({})", ",".repeat(fields.len() - 1))),
                id: VarId::new(0),
                ty: Ty::Error,
                checked_ty: Ty::Error,
            },
            span,
        );
        Some(fields.into_iter().fold(tuple, |acc, f| {
            core::Expr::App(Box::new(acc), Box::new(f), span)
        }))
    }

    /// The `MonadFail IO` dictionary, `(Monad IO dictionary, fail)` with
    /// `fail s = ioError (userError s)`, as `MonadFail IO` is. `None` for any
    /// other constraint.
    fn io_monad_fail_dict(&mut self, constraint: &Constraint, span: Span) -> Option<core::Expr> {
        if constraint.class.as_str() != "MonadFail" {
            return None;
        }
        let arg = constraint.args.first()?;
        if !matches!(arg, Ty::Con(c) if c.name.as_str() == "IO") {
            return None;
        }
        let monad = Constraint::new(Symbol::intern("Monad"), arg.clone(), span);
        let monad_dict = self.resolve_dictionary(&monad, span)?;
        let named = |name: &str| {
            core::Expr::Var(
                Var {
                    name: Symbol::intern(name),
                    id: VarId::new(0),
                    ty: Ty::Error,
                    checked_ty: Ty::Error,
                },
                span,
            )
        };
        let app = |f: core::Expr, x: core::Expr| core::Expr::App(Box::new(f), Box::new(x), span);
        let message = self.fresh_var("$fail_msg", Ty::Error, span);
        let fail = core::Expr::Lam(
            message.clone(),
            Box::new(app(
                named("ioError"),
                app(named("userError"), core::Expr::Var(message, span)),
            )),
            span,
        );
        Some(app(app(named("(,)"), monad_dict), fail))
    }

    /// Register builtins using `DefIds` from the lowering pass.
    ///
    /// This replaces the hardcoded `DefIds` with the actual `DefIds` assigned
    /// during AST-to-HIR lowering, ensuring consistency across passes.
    pub fn register_lowered_builtins(&mut self, defs: &crate::DefMap) {
        // Clear the existing hardcoded builtins
        self.var_map.clear();

        // Register all definitions from the lowering pass
        for (_def_id, def_info) in defs {
            // A list comprehension's `concatMap` has a name of its own only
            // for its type.
            let name = match def_info.name.as_str() {
                "GHC.List.concatMap" => Symbol::intern("concatMap"),
                _ => def_info.name,
            };
            let var = Var {
                name,
                id: VarId::new(def_info.id.index()),
                ty: Ty::Error, // Types resolved during evaluation,
                checked_ty: Ty::Error,
            };
            self.var_map.insert(def_info.id, var);
        }

        // The builtin Eq/Ord/Num/Show instances name their methods by small
        // hardcoded DefIds that predate the current builtin numbering (`show`
        // was 92, which is now `++`), so a dictionary built from them held
        // the wrong functions: `sh = show` in `instance Sh Bool` ran `++`
        // (#30). Point each stale slot at the builtin of the method's name.
        const HARDCODED_METHOD_IDS: usize = 1000;
        let mut builtin_by_name: FxHashMap<Symbol, DefId> = FxHashMap::default();
        for def_info in defs.values() {
            builtin_by_name
                .entry(def_info.name)
                .and_modify(|id| {
                    if def_info.id.index() < id.index() {
                        *id = def_info.id;
                    }
                })
                .or_insert(def_info.id);
        }
        let var_map = &self.var_map;
        self.class_registry.remap_instance_methods(|name, def_id| {
            if def_id.index() >= HARDCODED_METHOD_IDS
                || var_map.get(&def_id).is_some_and(|v| v.name == name)
            {
                return def_id;
            }
            builtin_by_name.get(&name).copied().unwrap_or(def_id)
        });

        // The clear above wiped the synthetic method vars behind the builtin
        // `Semigroup Text` / `Monoid Text` instances (DefIds 790_000–790_002,
        // registered at context construction); restore them so dictionary
        // construction still finds `Data.Text.append`/`empty`/`concat`
        // instead of falling back to a bare `<>` stub.
        self.register_builtin_text_instance_vars();
    }

    /// (Re-)register the vars backing the builtin Text/Set/Map
    /// Semigroup/Monoid instance methods under their fixed DefIds.
    fn register_builtin_text_instance_vars(&mut self) {
        for (offset, builtin) in [
            "Data.Text.append",
            "Data.Text.empty",
            "Data.Text.concat",
            "Data.Set.union",
            "Data.Set.empty",
            "Data.Set.unions",
            "Data.Map.union",
            "Data.Map.empty",
            "Data.Map.unions",
            "Data.List.append",
            "Data.List.empty",
            "Data.List.concat",
            "Data.Maybe.append",
            // 790_013: list `fmap` (the builtin `Functor []` instance).
            "map",
            // 790_014–790_016: the builtin `Semigroup ()` / `Monoid ()`.
            "Data.Unit.append",
            "Data.Unit.empty",
            "Data.Unit.concat",
            // 790_017–790_018: the builtin `Applicative []`.
            "Data.List.pure",
            "Data.List.ap",
            // 790_019–790_021: the builtin `Semigroup Builder` /
            // `Monoid Builder` (bytestring's `Builder`).
            "Data.ByteString.Builder.append",
            "Data.ByteString.Builder.empty",
            "Data.ByteString.Builder.mconcat",
            // 790_022–790_023: the builtin `Semigroup`/`Monoid` of the strict
            // `ByteString` and of `ShortByteString` (a strict ByteString at
            // run time); `mconcat` is the class default.
            "Data.ByteString.append",
            "Data.ByteString.empty",
        ]
        .iter()
        .enumerate()
        {
            let def_id = DefId::new(790_000 + offset);
            let var = self.named_var(Symbol::intern(builtin), Ty::Error);
            self.register_var(def_id, var);
        }
    }

    /// Generate a fresh variable with the given base name.
    ///
    /// The name will be mangled with a counter to ensure uniqueness.
    /// For top-level bindings that need to preserve their original name,
    /// use `named_var` instead.
    pub fn fresh_var(&mut self, base: &str, ty: Ty, _span: Span) -> Var {
        let name = Symbol::intern(&format!("{}_{}", base, self.fresh_counter));
        self.fresh_counter += 1;
        let checked_ty = bhc_core::fresh_checked_ty(base, &ty);
        Var {
            name,
            id: VarId::new(self.fresh_counter as usize),
            ty,
            checked_ty,
        }
    }

    /// Create a variable with a specific name (preserving the original name).
    ///
    /// Use this for top-level bindings where the name must be preserved
    /// for external visibility (e.g., `main`).
    pub fn named_var(&mut self, name: Symbol, ty: Ty) -> Var {
        self.fresh_counter += 1;
        let checked_ty = bhc_core::fresh_checked_ty(name.as_str(), &ty);
        Var {
            name,
            id: VarId::new(self.fresh_counter as usize),
            ty,
            checked_ty,
        }
    }

    /// Generate a fresh variable ID.
    pub fn fresh_id(&mut self) -> VarId {
        self.fresh_counter += 1;
        VarId::new(self.fresh_counter as usize)
    }

    /// Record an error.
    pub fn error(&mut self, err: LowerError) {
        self.errors.push(err);
    }

    /// Check if any errors have been recorded.
    #[must_use]
    pub fn has_errors(&self) -> bool {
        !self.errors.is_empty()
    }

    /// Take all recorded errors.
    pub fn take_errors(&mut self) -> Vec<LowerError> {
        std::mem::take(&mut self.errors)
    }

    /// Record a warning about the source at `span`, with `label` under it
    /// and `note` after it.
    /// The `code` names the warning's `-W` flag (`W0040`,
    /// `-Wincomplete-patterns`).
    pub fn warn_at(&mut self, code: &str, span: Span, message: String, label: &str, note: String) {
        let full = bhc_span::FullSpan::new(bhc_span::FileId::new(0), span);
        self.warnings.push(
            bhc_diagnostics::Diagnostic::warning(message)
                .with_code(code)
                .with_label(full, label)
                .with_note(note),
        );
    }

    /// Take all recorded warnings.
    pub fn take_warnings(&mut self) -> Vec<bhc_diagnostics::Diagnostic> {
        std::mem::take(&mut self.warnings)
    }

    /// Whether `type_name` is a newtype (its constructor is erased at runtime).
    #[must_use]
    pub(crate) fn is_newtype_name(&self, type_name: Symbol) -> bool {
        self.constructor_map
            .values()
            .any(|c| c.is_newtype && c.type_name == type_name)
    }

    /// Get all constructors for a given type name.
    ///
    /// Returns a vector of `(tag, name, arity)` tuples sorted by tag.
    #[must_use]
    pub fn constructors_for_type_name(&self, type_name: Symbol) -> Vec<(u32, Symbol, u32)> {
        let mut cons: Vec<(u32, Symbol, u32)> = self
            .constructor_map
            .values()
            .filter(|info| info.type_name == type_name)
            .map(|info| (info.tag, info.name, info.arity))
            .collect();
        cons.sort_by_key(|(tag, _, _)| *tag);
        cons.dedup_by_key(|(tag, _, _)| *tag);
        cons
    }

    /// Register a derived instance AND make its method variables resolvable
    /// right away.
    ///
    /// The instance's method table holds the deriving context's own ids, and a
    /// dictionary built from it resolves each one through `var_map`. Until
    /// something registered those variables, the lookup missed and
    /// `method_reference` fell back to the bare method NAME — `fmap`, `pure` —
    /// which codegen takes for the builtin. In a library module that is
    /// exactly what happened: `liftA2 (<>)` in pandoc's `Semigroup (Future s
    /// a)` built its `Applicative Future` dictionary from the builtin `pure`
    /// and `<*>`, and the parser's inlines came back as `0x1`. The same source
    /// compiled as `Main` worked, which is what pinned it to registration
    /// order. A slot already taken is left alone.
    fn register_derived_instance(
        &mut self,
        derived: crate::deriving::DerivedInstance,
        bindings: &mut Vec<Bind>,
    ) {
        for b in &derived.bindings {
            let vars: Vec<&Var> = match b {
                Bind::NonRec(v, _) => vec![v],
                Bind::Rec(bs) => bs.iter().map(|(v, _)| v).collect(),
            };
            for v in vars {
                self.var_map
                    .entry(DefId::new(v.id.index()))
                    .or_insert_with(|| v.clone());
            }
        }
        self.class_registry.register_instance(derived.instance);
        bindings.extend(derived.bindings);
    }

    /// Imported classes' default-signature constraints (BHC-BRIEF-0010),
    /// rewritten into the parameters the registry knows the class by (or
    /// recording these as its parameters when it knows none).
    pub(crate) fn register_imported_default_constraints(
        &mut self,
        map: crate::ImportedDefaultConstraints,
    ) {
        for ((class, method), (params, constraints)) in map {
            let known = self.class_registry.class_params.get(&class).cloned();
            let constraints = match known {
                Some(own) if own.len() == params.len() => {
                    let mut s = bhc_types::Subst::new();
                    for (p, q) in params.iter().zip(&own) {
                        s.insert(p, Ty::Var(q.clone()));
                    }
                    constraints
                        .iter()
                        .map(|c| Constraint {
                            args: c.args.iter().map(|a| s.apply(a)).collect(),
                            ..c.clone()
                        })
                        .collect()
                }
                _ => {
                    self.class_registry.class_params.insert(class, params);
                    constraints
                }
            };
            self.class_registry
                .default_constraints
                .entry((class, method))
                .or_insert(constraints);
        }
    }

    /// A derived `Generic` instance's `Rep` (BHC-BRIEF-0010), as typeck
    /// gives it (`bhc_hir::generic_rep`), so a dictionary wanted at `Rep T`
    /// can be resolved at the representation (`reduce_generic_rep`). Under
    /// the closure IO model only, where GHC.Generics is real.
    fn give_generic_rep(
        &self,
        derived: &mut crate::deriving::DerivedInstance,
        type_name: Symbol,
        cons: &[bhc_hir::ConDef],
        is_newtype: bool,
    ) {
        if derived.instance.class.as_str() == "Generic" && bhc_types::io_closure_mode() {
            derived.instance.assoc_type_impls.insert(
                Symbol::intern("Rep"),
                bhc_hir::generic_rep(self.module_name, type_name, cons, is_newtype),
            );
        }
    }

    /// `ty` with each `Rep T …` replaced by `T`'s generic representation
    /// (`dictionary::reduce_generic_rep`).
    pub(crate) fn reduce_generic_rep(&self, ty: &Ty) -> Ty {
        crate::dictionary::reduce_generic_rep(&self.class_registry, ty)
    }

    /// Register a HIR definition with a Core variable.
    ///
    /// The variable takes the type the checker gave the definition, where it
    /// gave one that is not a scheme over type variables of its own: that is
    /// the type of every occurrence, and what says how the value is held.
    pub fn register_var(&mut self, def_id: DefId, mut var: Var) {
        if matches!(var.checked_ty, Ty::Error) {
            if let Some(ty) = self.binder_types.get(&def_id) {
                var.checked_ty = ty.clone();
            } else if let Some(scheme) = self.type_schemes.get(&def_id) {
                if scheme.vars.is_empty() {
                    var.checked_ty = scheme.ty.clone();
                }
            }
        }
        self.var_map.insert(def_id, var);
    }

    /// Look up the Core variable for a HIR definition.
    #[must_use]
    pub fn lookup_var(&self, def_id: DefId) -> Option<&Var> {
        self.var_map.get(&def_id)
    }

    /// Register a data constructor with its metadata.
    pub fn register_constructor(&mut self, def_id: DefId, info: ConstructorInfo) {
        self.ambiguous_con_names = None;
        if let (true, [field]) = (info.is_newtype, info.field_types.as_slice()) {
            self.register_num_newtype_rep(info.type_name, field);
        }
        self.constructor_map.insert(def_id, info);
    }

    /// Record the number, or the parameterless type that may lead to one, a
    /// newtype holds (`ClassRegistry::num_newtype_reps`).
    fn register_num_newtype_rep(&mut self, type_name: Symbol, field: &Ty) {
        let field = self.expand_type_aliases(field);
        if matches!(field, Ty::Con(_)) {
            self.class_registry
                .num_newtype_reps
                .insert(type_name, field);
        }
    }

    /// Record an imported constructor's declared field types, keyed by name, so
    /// a call site can recover the expected type of each argument. Local data
    /// and newtype declarations populate the same map as they are lowered.
    pub fn register_constructor_field_types(&mut self, name: Symbol, tys: Vec<Ty>) {
        self.constructor_field_types.insert(name, tys);
    }

    /// The declared field types of a constructor, by name, if known.
    #[must_use]
    pub(crate) fn constructor_field_types(&self, name: Symbol) -> Option<&Vec<Ty>> {
        self.constructor_field_types.get(&name)
    }

    /// Record the field type a constructor pattern gives a binder.
    pub(crate) fn record_pattern_binder_ty(&mut self, def_id: DefId, ty: Ty) {
        self.pattern_binder_tys.insert(def_id, ty);
    }

    /// The field type a constructor pattern gave this binder, if recorded.
    #[must_use]
    pub(crate) fn pattern_binder_ty(&self, def_id: DefId) -> Option<&Ty> {
        self.pattern_binder_tys.get(&def_id)
    }

    /// Look up constructor metadata for a given `DefId`.
    #[must_use]
    pub fn lookup_constructor(&self, def_id: DefId) -> Option<&ConstructorInfo> {
        self.constructor_map.get(&def_id)
    }

    /// Look up constructor info by name (for decision tree lowering where `DefId` isn't available).
    #[must_use]
    pub fn lookup_constructor_by_name(&self, name: Symbol) -> Option<&ConstructorInfo> {
        self.constructor_map.values().find(|info| info.name == name)
    }

    /// Whether constructors of more than one data type are known under `name`.
    pub fn constructor_name_is_ambiguous(&mut self, name: Symbol) -> bool {
        if self.ambiguous_con_names.is_none() {
            // A constructor is identified by its type's (unqualified) name
            // AND its arity: pandoc's Definition `Cell` and AnnotatedTable's
            // `Cell` are both constructors of a type named `Cell`.
            let mut types_of: FxHashMap<Symbol, (Symbol, u32)> = FxHashMap::default();
            let mut ambiguous = FxHashSet::default();
            for info in self.constructor_map.values() {
                let s = info.type_name.as_str();
                let t = (
                    Symbol::intern(s.rsplit('.').next().unwrap_or(s)),
                    info.arity,
                );
                match types_of.get(&info.name) {
                    None => {
                        types_of.insert(info.name, t);
                    }
                    Some(prev) if *prev != t => {
                        ambiguous.insert(info.name);
                    }
                    Some(_) => {}
                }
            }
            self.ambiguous_con_names = Some(ambiguous);
        }
        self.ambiguous_con_names
            .as_ref()
            .is_some_and(|set| set.contains(&name))
    }

    /// Look up constructor info by `DefId`, falling back to the constructor's
    /// name. A cross-module reference to a constructor can carry a different
    /// `DefId` than the one it was registered under (in the defining module), so
    /// the direct `DefId` lookup misses; the by-name fallback then finds the
    /// canonical metadata — crucially its position-based `tag` — keeping
    /// construction and matching agreed on the same tag across modules.
    #[must_use]
    pub fn lookup_constructor_or_by_name(&self, def_id: DefId) -> Option<&ConstructorInfo> {
        self.lookup_constructor(def_id).or_else(|| {
            let v = self.lookup_var(def_id)?;
            // Two imported data types can both have a constructor of this
            // name (pandoc's `Block`'s `Table` and the HTML writer's
            // `qualified AnnotatedTable as Ann`'s `Table`). The reference's
            // own type names its data type: prefer the candidate whose type
            // that is. An arbitrary first match gave `Block`'s `Table`
            // `Ann.Table`'s tag 0, so a table matched no alternative.
            let result_head = |t: &Ty| -> Option<Symbol> {
                let mut t = t;
                loop {
                    match t {
                        Ty::Forall(_, b) => t = b,
                        Ty::Fun(_, r) => t = r,
                        Ty::App(f, _) => t = f,
                        Ty::Con(tc) => return Some(tc.name),
                        _ => return None,
                    }
                }
            };
            let unqualified = |n: Symbol| -> Symbol {
                let s = n.as_str();
                Symbol::intern(s.rsplit('.').next().unwrap_or(s))
            };
            if let Some(type_name) = result_head(&v.ty).map(unqualified) {
                if let Some(info) = self
                    .constructor_map
                    .values()
                    .find(|info| info.name == v.name && unqualified(info.type_name) == type_name)
                {
                    return Some(info);
                }
            }
            self.lookup_constructor_by_name(v.name)
        })
    }

    /// Register a field selector function.
    pub fn register_field_selector(&mut self, field_name: Symbol, info: FieldSelectorInfo) {
        self.field_selector_map.insert(field_name, info);
    }

    /// Look up field selector metadata for a given field name.
    #[must_use]
    pub fn lookup_field_selector(&self, field_name: Symbol) -> Option<&FieldSelectorInfo> {
        self.field_selector_map.get(&field_name)
    }

    /// Push a new dictionary scope.
    pub fn push_dict_scope(&mut self) {
        self.dict_scope.push(FxHashMap::default());
        self.dict_scope_ty.push(FxHashMap::default());
        self.dict_scope_all.push(Vec::new());
    }

    /// Pop the current dictionary scope.
    pub fn pop_dict_scope(&mut self) {
        if self.dict_scope.len() > 1 {
            self.dict_scope.pop();
            self.dict_scope_ty.pop();
            self.dict_scope_all.pop();
        }
    }

    /// Register a dictionary variable for a constraint in the current scope.
    pub fn register_dict(&mut self, class_name: Symbol, dict_var: Var) {
        if let Some(scope) = self.dict_scope.last_mut() {
            scope.insert(class_name, dict_var.clone());
        }
        if let Some(all) = self.dict_scope_all.last_mut() {
            all.push((class_name, Vec::new(), dict_var));
        }
    }

    /// Register a dictionary along with the TYPE it is for, so a later lookup
    /// can tell whether it is the right dictionary and not merely the right
    /// class. See `dict_scope_ty`.
    ///
    /// Whether hopping to `needed`'s dictionary through an in-scope `holder`
    /// dictionary is the RIGHT hop for the binding being lowered.
    ///
    /// A multi-parameter class's superclass constrains one specific
    /// parameter — `class Monad m => Stream s m t` is about `m` — so the hop
    /// only makes sense in a binding that works in that parameter.
    /// parsec's `runPT` is such a place: its do-block genuinely runs in `m`,
    /// which is why selecting its `>>=` through `Stream`'s superclass is
    /// correct there. Any ParsecT-level binding under the same constraint is
    /// not, and taking the hop there ran the parser in the wrong monad —
    /// silently, as wrong answers rather than crashes.
    ///
    /// Refuses whenever anything is unknown, which leaves the historical
    /// "skip multi-parameter classes entirely" behaviour in place.
    fn superclass_hop_matches(&self, holder: Symbol, needed: Symbol) -> bool {
        let Some(info) = self.class_registry.lookup_class(holder) else {
            return false;
        };
        // In the class's own default method, its dictionary IS the body's
        // monad: `state f = get >>= … >> return a` of `class Monad m =>
        // MonadState s m`. There is no signature to decide from, and the
        // `return` stayed a bare builtin that returned its argument raw.
        if self.current_default_class == Some(holder)
            && info
                .superclasses
                .iter()
                .any(|s| *s == needed || self.superclass_field_path(*s, needed, 0).is_some())
        {
            return true;
        }
        // `needed` may be reached TRANSITIVELY — `return` is Applicative's
        // `pure`, two hops from a `Stream` dictionary — so find the DIRECT
        // superclass that leads to it and use that one's parameter.
        let Some(idx) = info
            .superclasses
            .iter()
            .position(|s| *s == needed || self.superclass_field_path(*s, needed, 0).is_some())
        else {
            return false;
        };
        let Some(param) = info
            .superclass_params
            .get(idx)
            .and_then(|p| p.first())
            .copied()
        else {
            return false;
        };
        // An instance method's dictionaries are registered untyped (see
        // `lower_instance_method_with_constraints`); the constraint they were
        // made for still says what they are about. random's `instance
        // UniformRange Double` takes `StatefulGen g m` from the method's own
        // signature, and its `pure $! …` was the builtin, returning a raw
        // Double where a `StateGenM` action belonged.
        let from_context = || {
            let mut of_class = self
                .current_instance_context
                .iter()
                .filter(|c| c.class == holder);
            match (of_class.next(), of_class.next()) {
                (Some(c), None) => c.args.get(param).cloned(),
                _ => None,
            }
        };
        let Some(constrained) = self
            .lookup_dict_args(holder)
            .and_then(|a| a.get(param))
            .cloned()
            .or_else(from_context)
        else {
            return false;
        };
        // Decide from the ENCLOSING BINDING's signature, not from the
        // occurrence's recorded type.
        //
        // The occurrence route cannot work: comparing type-variable HEADS
        // treats any two variables as equal, so every occurrence whose monad
        // typeck left unresolved matches — and a parser library is full of
        // those. Comparing variable IDENTITY fails the other way, because an
        // occurrence's inference variables are not the signature's.
        //
        // The signature route has neither problem. `runPT :: Stream s m t =>
        // … -> m (Either ParseError a)` returns in `m`, the very parameter
        // the superclass constrains, so its do-block wants the hop. A
        // ParsecT-level binding under the same constraint returns in
        // `ParsecT s u m`, so it does not. Both the signature and the
        // constraint come from one declaration, so their variables ARE the
        // same objects and identity is meaningful here.
        fn result_of(t: &Ty) -> &Ty {
            match t {
                Ty::Fun(_, r) => result_of(r),
                other => other,
            }
        }
        fn head(ty: &Ty) -> &Ty {
            match ty {
                Ty::App(f, _) => head(f),
                other => other,
            }
        }
        let Some(sig) = self.current_binding_sig() else {
            return false;
        };
        let sig_monad = head(result_of(sig));

        matches!(
            (head(&constrained), sig_monad),
            (Ty::Var(a), Ty::Var(b)) if a.id == b.id
        )
    }

    /// The type a `holder` dictionary's superclass path to `needed` is ABOUT.
    ///
    /// `class Monad m => Stream s m t`'s `Monad` superclass constrains `m`, so
    /// the answer is whatever `m` is bound to in the holder's own constraint
    /// arguments. A single-parameter holder has only one thing it can be
    /// about, which matters because `superclass_params` is recorded where a
    /// class is DECLARED — an imported class like `PandocMonad` arrives
    /// without it.
    fn superclass_constrained_ty(&self, holder: Symbol, needed: Symbol) -> Option<Ty> {
        let info = self.class_registry.lookup_class(holder)?;
        let idx = info
            .superclasses
            .iter()
            .position(|s| *s == needed || self.superclass_field_path(*s, needed, 0).is_some())?;
        let param = info
            .superclass_params
            .get(idx)
            .and_then(|p| p.first())
            .copied()
            .or(if info.param_count == 1 { Some(0) } else { None })?;
        self.lookup_dict_args(holder)
            .and_then(|a| a.get(param))
            .cloned()
    }

    /// Whether the OCCURRENCE being lowered rules out taking `holder`'s
    /// superclass hop to `needed`.
    ///
    /// The enclosing binding's signature is the wrong thing to ask (see
    /// `superclass_hop_matches`): a `ParsecT`-level binding can still contain
    /// sub-expressions that work in `m`, and a binding in `m` can contain an
    /// inline parser that works in `ParsecT`. What settles it is the monad
    /// THIS occurrence works in, which typeck records span-keyed.
    ///
    /// Used only to REFUSE, and only when the occurrence's monad is a concrete
    /// constructor while the hop's dictionary is about something else. A type
    /// variable never refuses anything — typeck leaves plenty of them
    /// unresolved in a parser library, and reading those as agreement is the
    /// mistake that kept every earlier scoping of this guard wrong in one
    /// direction or the other.
    fn occurrence_refutes_hop(&self, holder: Symbol, needed: Symbol, span: Span) -> bool {
        if !self.is_monad_family_class(needed) {
            return false;
        }
        fn result_of(t: &Ty) -> &Ty {
            match t {
                Ty::Fun(_, r) => result_of(r),
                other => other,
            }
        }
        fn head(ty: &Ty) -> &Ty {
            match ty {
                Ty::App(f, _) => head(f),
                other => other,
            }
        }
        let dbg = std::env::var("BHC_DBG_HOP").is_ok();
        let Some(occ) = self
            .resolved_expr_ty_opt(span)
            .or_else(|| self.expr_ty_opt(span))
        else {
            if dbg {
                eprintln!("[hop] {holder} -> {needed} @ {span:?}: no occurrence type");
            }
            return false;
        };
        let occ_head = head(result_of(&occ)).clone();
        // No hop at all (the dictionary in scope IS of the needed class): it
        // is for its own recorded type. `w :: Monad m => m Int; w =
        // evalStateT (do …) 7` has only `Monad m` in scope, and the do-block's
        // `>>=` at `StateT Int m` must not be taken from it.
        let constrained = if holder == needed {
            self.lookup_dict_ty(holder).cloned()
        } else {
            self.superclass_constrained_ty(holder, needed)
        };
        // An instance context's dictionary is registered untyped, but the
        // context says what it is for: in `instance Monad m => HasQuoteContext
        // ParserState m`, `getQuoteContext = stateQuoteContext <$> getState`
        // maps over a ParsecT, and hopping from `Monad m` to its Functor ran
        // `m`'s fmap on a parser (every smart-quote parse crashed).
        let constrained = constrained.or_else(|| self.instance_context_var_arg(holder));
        if dbg {
            eprintln!(
                "[hop] {holder} -> {needed} @ {span:?}: occ_head={occ_head:?} constrained={constrained:?}"
            );
        }
        let Ty::Con(occ_con) = &occ_head else {
            return false;
        };
        match constrained.as_ref().map(head) {
            Some(Ty::Var(_)) => true,
            Some(Ty::Con(c)) => c.name != occ_con.name,
            _ => false,
        }
    }

    /// The dictionaries currently in scope, with the constraint arguments each
    /// is for, in the shape `DictContext` wants for filling superclass slots.
    fn scope_dicts_for_construction(&self) -> Vec<(Symbol, Vec<Ty>, Var)> {
        let mut out = Vec::new();
        for scope in self.dict_scope.iter().rev() {
            for (class, var) in scope {
                if out.iter().any(|(c, _, _)| c == class) {
                    continue; // innermost wins
                }
                // The arguments this dictionary was registered with: an
                // existential pattern's has none, and the enclosing
                // signature's of the same class are not its.
                let args = self
                    .dict_scope_all
                    .iter()
                    .flatten()
                    .find(|(_, _, v)| v.id == var.id)
                    .map(|(_, args, _)| args.clone())
                    .or_else(|| self.lookup_dict_args(*class).map(<[Ty]>::to_vec))
                    .unwrap_or_default();
                out.push((*class, args, var.clone()));
            }
        }
        // Every OTHER dictionary of an already-listed class, after the ones
        // above so a lookup by class alone is unchanged: an instance's own
        // constraint matched by argument can then find `Walkable a Blk` even
        // when `Walkable a [Inl]` was registered after it.
        for scope in self.dict_scope_all.iter().rev() {
            for (class, args, var) in scope.iter().rev() {
                if !out.iter().any(|(_, _, v)| v.id == var.id) {
                    out.push((*class, args.clone(), var.clone()));
                }
            }
        }
        out
    }

    /// The `Typeable` dictionaries in scope for
    /// [`crate::dictionary::typeable_rep`]: those a binding is constrained by,
    /// then those selected out of one as a superclass (`Typeable g` of
    /// `class (…, Typeable g) => SeedGen g`).
    pub(crate) fn typeable_scope(&self, span: Span) -> Vec<(Symbol, Vec<Ty>, core::Expr)> {
        let mut scope =
            crate::dictionary::typeable_scope_of_vars(&self.scope_dicts_for_construction(), span);
        for (ty, var, path) in self.superclass_dicts_for_var(Symbol::intern("Typeable")) {
            let expr = superclass_selection(&var, &path, span);
            scope.push((Symbol::intern("Typeable"), vec![ty], expr));
        }
        scope
    }

    /// The `KnownNat` dictionary for `ty` (in the signature's variables): the
    /// number when `ty` is a literal, else one in scope, else the superclass
    /// slot of a dictionary in scope whose class has `KnownNat` at `ty`
    /// (`size :: Gen g => Int` with `class KnownNat (Size g) => Gen g`).
    pub(crate) fn known_nat_dict(&self, ty: &Ty, span: Span) -> Option<core::Expr> {
        let scope = self.scope_dicts_for_construction();
        if let Some(e) = crate::dictionary::known_nat_value(ty, &scope, span) {
            return Some(e);
        }
        let want = crate::reduce_type_families(ty);
        for (class, args, var) in &scope {
            let Some(info) = self.class_registry.lookup_class(*class) else {
                continue;
            };
            for i in 0..info.superclasses.len() {
                let Some(arg) = crate::dictionary::known_nat_superclass_arg(info, i, args) else {
                    continue;
                };
                if crate::reduce_type_families(&arg) != want {
                    continue;
                }
                let sel = Var {
                    name: Symbol::intern(&format!("$sel_{i}")),
                    id: VarId::new(i),
                    ty: Ty::Error,
                    checked_ty: Ty::Error,
                };
                return Some(core::Expr::App(
                    Box::new(core::Expr::Var(sel, span)),
                    Box::new(core::Expr::Var(var.clone(), span)),
                    span,
                ));
            }
        }
        None
    }

    /// The dictionaries reachable from one in scope by SUPERCLASS selection,
    /// as (superclass, arguments, base dictionary, field-index path).
    ///
    /// `scope_dicts_for_construction` above only reports the classes a binding
    /// is constrained by directly. That is not enough to fill an instance's own
    /// constraint slot when the constraint sits ABOVE the one in scope:
    /// `myRead :: PandocMonad m => …` builds `Stream Sources m Char`, whose
    /// `Monad m` slot has no instance to come from while `m` is a variable, and
    /// no `Monad` dictionary is in scope either — only `PandocMonad`, which has
    /// Monad among its superclasses.
    ///
    /// Only single-parameter hops are offered. Which class parameter a
    /// superclass of a multi-parameter class constrains is recorded separately
    /// (`superclass_params`), and guessing it here would hand the slot a
    /// dictionary for the wrong type — worse than leaving it null.
    fn scope_super_dicts_for_construction(&self) -> Vec<(Symbol, Vec<Ty>, Var, Vec<usize>)> {
        let mut out: Vec<(Symbol, Vec<Ty>, Var, Vec<usize>)> = Vec::new();
        for scope in self.dict_scope.iter().rev() {
            for (class, var) in scope {
                let Some(args) = self.lookup_dict_args(*class) else {
                    continue;
                };
                if args.len() != 1 {
                    continue;
                }
                let args = args.to_vec();
                for (sup, path) in self.superclass_reachable(*class, 0) {
                    if sup == *class {
                        continue;
                    }
                    let single_param = self
                        .class_registry
                        .lookup_class(sup)
                        .map_or(sup.as_str() == "Foldable", |c| c.param_count == 1);
                    // A DIRECT multi-parameter superclass (`PandocMonad m`'s
                    // `MonadError PandocError m`) is offered too, recorded at
                    // the holder's own argument; consumers match it on their
                    // constraint's last argument (`dict_in_scope_by_head`).
                    if !single_param && path.len() != 1 {
                        continue;
                    }
                    if out.iter().any(|(c, _, _, _)| *c == sup) {
                        continue; // innermost, shallowest wins
                    }
                    out.push((sup, args.clone(), var.clone(), path));
                }
            }
        }
        // Multi-parameter dictionaries, whose superclass constrains a
        // parameter that is not the first: `class Monad m => Stream s m t`
        // records `superclass_params = [[1]]`, so a `Stream s m a` in scope
        // does carry the `Monad m` its uses need. Skipping these left parsec's
        // `getState :: Monad m => …` with no dictionary inside any
        // `Stream s m a =>` binding, and its continuation argument landed in
        // the dictionary's slot.
        //
        // Offered AFTER the single-parameter hops so an exact single-parameter
        // match still wins, and only for a DIRECT superclass — a longer chain
        // would need each hop's parameter mapping, and guessing one is worse
        // than leaving the slot empty.
        for scope in self.dict_scope.iter().rev() {
            for (class, var) in scope {
                let Some(args) = self.lookup_dict_args(*class) else {
                    continue;
                };
                if args.len() < 2 {
                    continue;
                }
                let Some(info) = self.class_registry.lookup_class(*class) else {
                    continue;
                };
                let supers = info.superclasses.clone();
                let super_params = info.superclass_params.clone();
                for (i, sup) in supers.iter().enumerate() {
                    if *sup == *class || out.iter().any(|(c, _, _, _)| c == sup) {
                        continue;
                    }
                    let single_param = self
                        .class_registry
                        .lookup_class(*sup)
                        .is_some_and(|c| c.param_count == 1);
                    if !single_param {
                        continue;
                    }
                    let Some([idx]) = super_params.get(i).map(Vec::as_slice) else {
                        continue;
                    };
                    let Some(arg) = args.get(*idx) else {
                        continue;
                    };
                    out.push((*sup, vec![arg.clone()], var.clone(), vec![i]));
                }
            }
        }
        out
    }

    /// A dictionary for `class` from one in scope — the dictionary itself, or
    /// one of its superclasses selected out of it.
    ///
    /// A constrained VALUE gets its dictionaries at its use site, and only
    /// from `lookup_dict`, which sees a binding's OWN constraints. parsec's
    /// `getState :: Monad m => ParsecT s u m u` used inside a `PandocMonad m
    /// =>` function found no `Monad` there — `PandocMonad` has it as a
    /// superclass — so `getState` was emitted with its dictionary missing and
    /// its first value argument landed in the dictionary's slot.
    pub(crate) fn dict_in_scope_or_via_superclass(
        &self,
        class: Symbol,
        span: Span,
    ) -> Option<core::Expr> {
        if let Some(v) = self.lookup_dict(class) {
            return Some(core::Expr::Var(v.clone(), span));
        }
        let (_, _, base, path) = self
            .scope_super_dicts_for_construction()
            .into_iter()
            .find(|(c, _, _, _)| *c == class)?;
        let mut expr = core::Expr::Var(base, span);
        for idx in path {
            let sel = Var {
                name: Symbol::intern(&format!("$sel_{idx}")),
                id: VarId::new(idx),
                ty: Ty::Error,
                checked_ty: Ty::Error,
            };
            expr = core::Expr::App(Box::new(core::Expr::Var(sel, span)), Box::new(expr), span);
        }
        Some(expr)
    }

    /// Every class reachable from `from` by superclass edges, with the
    /// field-index path taken to get there. Breadth-first, so the shallowest
    /// path to a class is the one reported.
    fn superclass_reachable(&self, from: Symbol, depth: usize) -> Vec<(Symbol, Vec<usize>)> {
        let mut out = Vec::new();
        if depth > 8 {
            return out;
        }
        let Some(info) = self.class_registry.lookup_class(from) else {
            return out;
        };
        let sups: Vec<Symbol> = info.superclasses.clone();
        for (i, sup) in sups.iter().enumerate() {
            if !out.iter().any(|(c, _): &(Symbol, Vec<usize>)| c == sup) {
                out.push((*sup, vec![i]));
            }
        }
        for (i, sup) in sups.iter().enumerate() {
            for (deeper, mut rest) in self.superclass_reachable(*sup, depth + 1) {
                if out.iter().any(|(c, _): &(Symbol, Vec<usize>)| *c == deeper) {
                    continue;
                }
                let mut path = vec![i];
                path.append(&mut rest);
                out.push((deeper, path));
            }
        }
        out
    }

    /// A dictionary expression for `class_name` from the dictionaries in scope:
    /// the dictionary itself when one is in scope for exactly these arguments,
    /// else a superclass selection from one that is.
    ///
    /// `anyChar`'s leading `Monad m` is wholly a type variable, so no instance
    /// can be selected for it at all — but inside a `Monad m =>` binding the
    /// binding's own dictionary is precisely it. `want` must match what the
    /// in-scope dictionary is recorded for: parsec's internals have several
    /// distinct type variables live at once, and matching on the class alone
    /// hands back a dictionary for a different one.
    #[must_use]
    pub fn dict_expr_for_class(
        &self,
        class_name: Symbol,
        want: &[Ty],
        span: Span,
    ) -> Option<core::Expr> {
        let args_match = |have: Option<&[Ty]>| {
            have.is_some_and(|h| {
                h.len() == want.len()
                    && h.iter().zip(want).all(|(a, b)| match (a, b) {
                        // Two variables line up: the dictionary the binding
                        // received IS the one for its own type variable, even
                        // though the occurrence carries a freshly instantiated
                        // id rather than the signature's.
                        (Ty::Var(_), Ty::Var(_)) => true,
                        _ => a == b,
                    })
            })
        };
        if let [ty] = want {
            if let Some(dict) = self.dict_for_exact_var(class_name, ty, span) {
                return Some(dict);
            }
        }
        if let Some(var) = self.lookup_dict(class_name) {
            if args_match(self.lookup_dict_args(class_name)) {
                return Some(core::Expr::Var(var.clone(), span));
            }
            return None;
        }
        let mut best: Option<(Var, Vec<usize>)> = None;
        for scope in self.dict_scope.iter().rev() {
            for (have, var) in scope {
                if !args_match(self.lookup_dict_args(*have)) {
                    continue;
                }
                if let Some(path) = self.superclass_field_path(*have, class_name, 0) {
                    if path.is_empty() {
                        continue;
                    }
                    if best.as_ref().is_none_or(|(_, b)| path.len() < b.len()) {
                        best = Some((var.clone(), path));
                    }
                }
            }
        }
        let (var, path) = best?;
        let mut cur = core::Expr::Var(var, span);
        for idx in path {
            let sel = Var {
                name: Symbol::intern(&format!("$sel_{idx}")),
                id: VarId::new(0),
                ty: Ty::Error,
                checked_ty: Ty::Error,
            };
            cur = core::Expr::App(Box::new(core::Expr::Var(sel, span)), Box::new(cur), span);
        }
        Some(cur)
    }

    /// The in-scope dictionary for `class_name` at this very type variable,
    /// given or through a superclass: in `(Functor f, Monad m) => …` a
    /// `Functor m` is the one inside `Monad m`, not `f`'s.
    pub(crate) fn dict_for_exact_var(
        &self,
        class_name: Symbol,
        ty: &Ty,
        span: Span,
    ) -> Option<core::Expr> {
        let Ty::Var(wanted) = self.to_signature_vars(ty) else {
            return None;
        };
        self.dict_scope_all
            .iter()
            .rev()
            .flat_map(|scope| scope.iter().rev())
            .find(|(class, args, _)| {
                *class == class_name
                    && matches!(args.as_slice(), [a] if matches!(
                        self.to_signature_vars(a),
                        Ty::Var(v) if v.id == wanted.id
                    ))
            })
            .map(|(_, _, var)| core::Expr::Var(var.clone(), span))
            .or_else(|| self.lookup_superclass_dict_for_var_exact(class_name, ty, span))
    }

    /// Register a dictionary along with the constraint arguments it is for.
    ///
    /// Records the FULL argument list, not just the first type: a superclass
    /// of a multi-parameter class is about a specific parameter (`class Monad
    /// m => Stream s m t` is about `m`, index 1), so deciding whether that
    /// superclass hop applies needs the argument at that index.
    pub fn register_dict_at(&mut self, class_name: Symbol, args: Vec<Ty>, dict_var: Var) {
        self.register_dict(class_name, dict_var);
        if let Some(entry) = self
            .dict_scope_all
            .last_mut()
            .and_then(|all| all.last_mut())
        {
            entry.1.clone_from(&args);
        }
        if let Some(scope) = self.dict_scope_ty.last_mut() {
            scope.insert(class_name, args);
        }
    }

    /// The in-scope dictionary for `class` whose recorded arguments fit
    /// `want`. Arguments are compared structurally with type variables
    /// matching anything, and a dictionary registered without arguments fits
    /// anything; the candidate with the most concrete agreement wins,
    /// innermost first on ties. A candidate that DISAGREES somewhere is never
    /// returned.
    ///
    /// `Ok(None)`: dictionaries of the class are in scope but none fits — the
    /// dictionary must be built from an instance instead. `Err(())`: none of
    /// the class is in scope at all.
    ///
    /// The wanted types are a body's copies of its signature's variables,
    /// which are compared as the signature's own: in `instance (GSum arity a,
    /// GSum arity b) => GSum arity (a :+: b)` (hashable) the `L1 x` branch's
    /// `hashSum` at `a` otherwise tied with `b`'s dictionary and took it.
    pub(crate) fn lookup_dict_for(&self, class: Symbol, want: &[Ty]) -> Result<Option<Var>, ()> {
        let want: Vec<Ty> = want.iter().map(|t| self.to_signature_vars(t)).collect();
        self.lookup_dict_for_sig(class, &want)
    }

    fn lookup_dict_for_sig(&self, class: Symbol, want: &[Ty]) -> Result<Option<Var>, ()> {
        fn fits(a: &Ty, b: &Ty, score: &mut usize) -> bool {
            match (a, b) {
                // A variable never equals an application it occurs in: inside
                // pandoc's `instance (MonadTrans t, PandocMonad m, Monad (t m))
                // => PandocMonad (t m)`, `lift`'s `Monad m` is not the
                // `Monad (t m)` in scope, and taking it ran StateT's `>>=` on
                // a PandocIO action.
                (Ty::Var(v), t @ Ty::App(..)) | (t @ Ty::App(..), Ty::Var(v))
                    if occurs_in(v, t) =>
                {
                    false
                }
                // An in-scope dictionary is for a RIGID variable of the
                // enclosing signature, which a transformer type never equals:
                // inside `w :: PandocMonad m => …` the `PandocMonad (StateT Int
                // m)` that `translateTerm` needs under `evalStateT` is NOT the
                // `PandocMonad m` parameter. Taking it ran the StateT-level
                // helper on PandocIO's methods.
                (Ty::Var(_), t) if transformer_headed(t) => false,
                // The same variable is the best fit: inside `f :: (Ix i, Ix j)
                // => …` both dictionaries fit an untyped match, and the tie
                // went to the last registered, so `rangeSize` at `i` used
                // `Ix j`'s (a segfault in `ixmap`). A different variable still
                // fits: the wanted type may be an unresolved one.
                (Ty::Var(x), Ty::Var(y)) => {
                    if x.id == y.id {
                        *score += 2;
                    }
                    true
                }
                (Ty::Var(_), _) | (_, Ty::Var(_)) | (Ty::Error, _) | (_, Ty::Error) => true,
                (Ty::Con(x), Ty::Con(y)) => {
                    *score += 1;
                    x.name == y.name
                }
                (Ty::App(f1, a1), Ty::App(f2, a2)) | (Ty::Fun(f1, a1), Ty::Fun(f2, a2)) => {
                    fits(f1, f2, score) && fits(a1, a2, score)
                }
                (Ty::List(x), Ty::List(y)) => {
                    *score += 1;
                    fits(x, y, score)
                }
                (Ty::Tuple(xs), Ty::Tuple(ys)) => {
                    xs.len() == ys.len() && xs.iter().zip(ys).all(|(x, y)| fits(x, y, score))
                }
                (Ty::Prim(x), Ty::Prim(y)) => x == y,
                _ => false,
            }
        }
        fn occurs_in(v: &bhc_types::TyVar, t: &Ty) -> bool {
            match t {
                Ty::Var(w) => w.id == v.id,
                Ty::App(f, a) | Ty::Fun(f, a) => occurs_in(v, f) || occurs_in(v, a),
                Ty::List(x) => occurs_in(v, x),
                Ty::Tuple(xs) => xs.iter().any(|x| occurs_in(v, x)),
                _ => false,
            }
        }
        let candidates: Vec<&(Symbol, Vec<Ty>, Var)> = self
            .dict_scope_all
            .iter()
            .rev()
            .flat_map(|scope| scope.iter().rev())
            .filter(|(c, _, _)| *c == class)
            .collect();
        if candidates.is_empty() {
            return Err(());
        }
        let mut best: Option<(usize, &Var)> = None;
        for (_, args, var) in candidates {
            let mut score = 0;
            let ok = args.is_empty()
                || want.is_empty()
                || (args.len() == want.len()
                    && args.iter().zip(want).all(|(a, w)| fits(a, w, &mut score)));
            if ok && best.is_none_or(|(b, _)| score > b) {
                best = Some((score, var));
            }
        }
        Ok(best.map(|(_, v)| v.clone()))
    }

    /// The in-scope `class` dictionary registered for exactly the type
    /// variable `ty` (after mapping to the enclosing signature's variables).
    /// Unlike `lookup_dict_for`, another variable's dictionary never fits:
    /// inside `go :: (Integral a, Num b) => a -> b` the only `Num`
    /// dictionary is `b`'s, and `a`'s arithmetic is not done with it.
    pub(crate) fn lookup_dict_for_var_exact(&self, class: Symbol, ty: &Ty) -> Option<Var> {
        let Ty::Var(want) = self.to_signature_vars(ty) else {
            return None;
        };
        self.dict_scope_all
            .iter()
            .rev()
            .flat_map(|scope| scope.iter().rev())
            .find(|(c, args, _)| {
                *c == class
                    && matches!(args.as_slice(), [a] if matches!(
                        self.to_signature_vars(a),
                        Ty::Var(v) if v.id == want.id
                    ))
            })
            .map(|(_, _, v)| v.clone())
    }

    /// The innermost dictionary of `class` registered without its argument
    /// type, as an instance method's own are.
    pub(crate) fn lookup_untyped_dict(&self, class: Symbol) -> Option<Var> {
        self.dict_scope_all
            .iter()
            .rev()
            .flat_map(|scope| scope.iter().rev())
            .find(|(c, args, _)| *c == class && args.is_empty())
            .map(|(_, _, v)| v.clone())
    }

    /// Whether a functor's dictionary in scope is a class's that has
    /// `Applicative` further up: a user class (`(>>-) = (>>=)` as a default
    /// method of `class Monad m => MonadLogic m`), or `Alternative` and
    /// `MonadPlus` (`maybe empty pure v` under `Alternative m`). The paths by
    /// class name look only for the method's own class and its usual
    /// subclasses.
    pub(crate) fn functor_var_of_subclass_in_scope(&self) -> bool {
        let functor = Symbol::intern("Functor");
        self.dict_scope_all
            .iter()
            .flatten()
            .any(|(class, args, _)| {
                args.len() == 1
                    && (self.is_user_class(*class)
                        || matches!(class.as_str(), "Alternative" | "MonadPlus" | "Traversable"))
                    && self.superclass_field_path(*class, functor, 0).is_some()
            })
    }

    /// Whether the dictionaries in scope are for more than one functor type
    /// variable: `(Monad m, Monad n) => …`, or `(Monad m, MonadPlus f) => …`.
    /// Then a monad-family method must take the dictionary its own type names,
    /// not the innermost one.
    pub(crate) fn several_functor_vars_in_scope(&self) -> bool {
        let functor = Symbol::intern("Functor");
        let mut seen: Option<u32> = None;
        for (class, args, _) in self.dict_scope_all.iter().flatten() {
            let [arg] = args.as_slice() else { continue };
            if self.superclass_field_path(*class, functor, 0).is_none() {
                continue;
            }
            let Ty::Var(v) = self.to_signature_vars(arg) else {
                continue;
            };
            match seen {
                Some(id) if id != v.id => return true,
                _ => seen = Some(v.id),
            }
        }
        false
    }

    /// A `class` dictionary for exactly the type variable `ty` taken through
    /// the superclass fields of another in-scope dictionary for it: `Num a`
    /// from `Fractional a`'s first field (BHC-BRIEF-0011). The shortest path
    /// wins, innermost first.
    pub(crate) fn lookup_superclass_dict_for_var_exact(
        &self,
        class: Symbol,
        ty: &Ty,
        span: Span,
    ) -> Option<core::Expr> {
        let Ty::Var(want) = self.to_signature_vars(ty) else {
            return None;
        };
        let mut best: Option<(&Var, Vec<usize>)> = None;
        for (have, args, var) in self
            .dict_scope_all
            .iter()
            .rev()
            .flat_map(|scope| scope.iter().rev())
        {
            if *have == class
                || !matches!(args.as_slice(), [a] if matches!(
                    self.to_signature_vars(a),
                    Ty::Var(v) if v.id == want.id
                ))
            {
                continue;
            }
            if let Some(path) = self.superclass_field_path(*have, class, 0) {
                if !path.is_empty() && best.as_ref().is_none_or(|(_, b)| path.len() < b.len()) {
                    best = Some((var, path));
                }
            }
        }
        let (var, path) = best?;
        let mut cur = core::Expr::Var(var.clone(), span);
        for idx in path {
            let sel = Var {
                name: Symbol::intern(&format!("$sel_{idx}")),
                id: VarId::new(0),
                ty: Ty::Error,
                checked_ty: Ty::Error,
            };
            cur = core::Expr::App(Box::new(core::Expr::Var(sel, span)), Box::new(cur), span);
        }
        Some(cur)
    }

    /// The first argument of the enclosing instance's context constraint on
    /// `class_name`, when it is a type variable (`m` in `instance Monad m =>
    /// HasQuoteContext ParserState m`). Those dictionaries are registered
    /// untyped; this says which monad they are for.
    #[must_use]
    pub(crate) fn instance_context_var_arg(&self, class_name: Symbol) -> Option<Ty> {
        self.current_instance_context
            .iter()
            .find(|c| c.class == class_name)
            .and_then(|c| c.args.first().cloned())
            .filter(|t| matches!(t, Ty::Var(_)))
    }

    /// The constraint arguments an in-scope dictionary for `class_name` is
    /// for, if recorded.
    #[must_use]
    pub fn lookup_dict_args(&self, class_name: Symbol) -> Option<&[Ty]> {
        for scope in self.dict_scope_ty.iter().rev() {
            if let Some(args) = scope.get(&class_name) {
                return Some(args.as_slice());
            }
        }
        None
    }

    /// The first constraint argument, i.e. the type a single-parameter class's
    /// dictionary is for.
    #[must_use]
    pub fn lookup_dict_ty(&self, class_name: Symbol) -> Option<&Ty> {
        self.lookup_dict_args(class_name).and_then(|a| a.first())
    }

    /// The in-scope dictionary for a method occurrence of `class_name`.
    /// With one dictionary of the class in scope, that one; with several
    /// (`f :: (Ix i, Ix j) => …`), the one whose recorded type fits the
    /// class parameters read off the occurrence, as for a multi-parameter
    /// class. [`Self::lookup_dict`] alone returned the last registered, so
    /// `rangeSize` at `i` selected from `Ix j`'s dictionary.
    pub(crate) fn lookup_dict_at_occurrence(
        &self,
        class_name: Symbol,
        method_def: DefId,
        span: Span,
    ) -> Option<Var> {
        let several = self
            .dict_scope_all
            .iter()
            .flat_map(|scope| scope.iter())
            .filter(|(c, _, _)| *c == class_name)
            .nth(1)
            .is_some();
        if several {
            if let Some(want) = self.class_params_from_occurrence_any(class_name, method_def, span)
            {
                let want: Vec<Ty> = want.iter().map(|t| self.to_signature_vars(t)).collect();
                if let Ok(Some(var)) = self.lookup_dict_for(class_name, &want) {
                    return Some(var);
                }
            }
        }
        self.lookup_dict(class_name).cloned()
    }

    /// The in-scope dictionary of `class_name` registered for exactly the
    /// type variables the occurrence of `method_def` at `span` is at, when
    /// several of that class are in scope. `None` when the occurrence is not
    /// at bare type variables or no registered dictionary has them.
    pub(crate) fn lookup_dict_exact_at_occurrence(
        &self,
        class_name: Symbol,
        method_def: DefId,
        span: Span,
    ) -> Option<Var> {
        let mut entries = self
            .dict_scope_all
            .iter()
            .rev()
            .flat_map(|scope| scope.iter().rev())
            .filter(|(c, _, _)| *c == class_name);
        entries.clone().nth(1)?;
        let want: Vec<Ty> = self
            .class_params_from_occurrence_any(class_name, method_def, span)?
            .iter()
            .map(|t| self.to_signature_vars(t))
            .collect();
        if want.is_empty() || !want.iter().all(|t| matches!(t, Ty::Var(_))) {
            return None;
        }
        entries
            .find(|(_, args, _)| {
                args.len() == want.len()
                    && args.iter().zip(&want).all(|(a, w)| match (a, w) {
                        (Ty::Var(x), Ty::Var(y)) => x.id == y.id,
                        _ => false,
                    })
            })
            .map(|(_, _, var)| var.clone())
    }

    /// [`Self::to_signature_vars`] for other modules of the crate.
    pub(crate) fn to_signature_vars_pub(&self, ty: &Ty) -> Ty {
        self.to_signature_vars(ty)
    }

    /// `ty` with a body's copies of its signature's type variables replaced
    /// by the signature's own (`sig_var_origins`).
    fn to_signature_vars(&self, ty: &Ty) -> Ty {
        match ty {
            // Through copies of copies (a where-bound helper inside an
            // instance method is checked against a copy of the method's
            // copy), to the signature's own variable.
            Ty::Var(v) => {
                let mut id = v.id;
                for _ in 0..16 {
                    match self.sig_var_origins.get(&id) {
                        Some(&next) if next != id => id = next,
                        _ => break,
                    }
                }
                Ty::Var(bhc_types::TyVar {
                    id,
                    kind: v.kind.clone(),
                })
            }
            Ty::App(f, a) => Ty::App(
                Box::new(self.to_signature_vars(f)),
                Box::new(self.to_signature_vars(a)),
            ),
            Ty::Fun(a, r) => Ty::Fun(
                Box::new(self.to_signature_vars(a)),
                Box::new(self.to_signature_vars(r)),
            ),
            Ty::List(x) => Ty::List(Box::new(self.to_signature_vars(x))),
            Ty::Tuple(xs) => Ty::Tuple(xs.iter().map(|x| self.to_signature_vars(x)).collect()),
            other => other.clone(),
        }
    }

    /// Look up a dictionary variable for a constraint class.
    ///
    /// Searches from innermost to outermost scope.
    #[must_use]
    pub fn lookup_dict(&self, class_name: Symbol) -> Option<&Var> {
        for scope in self.dict_scope.iter().rev() {
            if let Some(var) = scope.get(&class_name) {
                return Some(var);
            }
        }
        None
    }

    /// An in-scope dictionary whose class has `needed` as a DIRECT superclass
    /// about a parameter that is `want` itself — the same type, by variable
    /// identity or structure. `None` when no holder's parameter is known to
    /// be `want`, leaving the decision to [`Self::lookup_superclass_dict`].
    fn lookup_superclass_dict_for(&self, needed: Symbol, want: &Ty) -> Option<(Symbol, Var)> {
        for scope in self.dict_scope_all.iter().rev() {
            for (class, args, var) in scope.iter().rev() {
                let Some(info) = self.class_registry.lookup_class(*class) else {
                    continue;
                };
                let Some(idx) = info.superclasses.iter().position(|s| *s == needed) else {
                    continue;
                };
                let Some(arg) = info
                    .superclass_params
                    .get(idx)
                    .and_then(|p| p.first())
                    .and_then(|param| args.get(*param))
                else {
                    continue;
                };
                if arg == want {
                    return Some((*class, var.clone()));
                }
            }
        }
        None
    }

    /// Find an in-scope dictionary whose class has the given class as a superclass.
    ///
    /// For example, if we need an `Eq` dictionary but only have `Ord` in scope,
    /// this will find the `Ord` dictionary since `Ord` has `Eq` as a superclass.
    ///
    /// Returns `(subclass_name, dict_var)` if found.
    #[must_use]
    pub fn lookup_superclass_dict(&self, needed_class: Symbol) -> Option<(Symbol, &Var)> {
        for scope in self.dict_scope.iter().rev() {
            for (class_name, dict_var) in scope {
                // Check if this class has the needed class as a superclass
                if let Some(class_info) = self.class_registry.lookup_class(*class_name) {
                    if class_info.superclasses.contains(&needed_class) {
                        return Some((*class_name, dict_var));
                    }
                }
            }
        }
        None
    }

    /// Get all dictionary variables that match the given constraints.
    ///
    /// Returns dictionary variables in the same order as the constraints.
    #[must_use]
    pub fn lookup_dicts_for_constraints(&self, constraints: &[Constraint]) -> Vec<Option<Var>> {
        constraints
            .iter()
            .map(|c| self.lookup_dict(c.class).cloned())
            .collect()
    }

    /// Set the class registry for dictionary construction.
    pub fn set_class_registry(&mut self, registry: ClassRegistry) {
        self.class_registry = registry;
    }

    /// Get a reference to the class registry.
    #[must_use]
    pub fn class_registry(&self) -> &ClassRegistry {
        &self.class_registry
    }

    /// Mutable access to the class registry.
    pub fn class_registry_mut(&mut self) -> &mut ClassRegistry {
        &mut self.class_registry
    }

    /// The builtin `Exception` class's dictionary at the constraint's type
    /// ([`crate::dictionary::exception_dict`]): from scope at a variable that
    /// has one there, else built, including at a type not pinned yet.
    fn builtin_exception_dict(
        &mut self,
        constraint: &Constraint,
        span: Span,
    ) -> Option<core::Expr> {
        if !crate::dictionary::is_builtin_exception_class(&self.class_registry, constraint) {
            return None;
        }
        let ty = self.to_signature_vars(&self.expand_type_aliases(&constraint.args[0]));
        if matches!(ty, Ty::Var(_)) {
            if let Some(dict) = self.lookup_dict_for_var_exact(constraint.class, &ty) {
                return Some(core::Expr::Var(dict, span));
            }
        }
        let show = Constraint::new(Symbol::intern("Show"), ty.clone(), span);
        let show = self.show_desc_dict(&show, span);
        let scope = self.typeable_scope(span);
        Some(crate::dictionary::exception_dict(&ty, &scope, show, span))
    }

    /// The `Exception` dictionary in scope for the type variable `ty`: the
    /// one registered at it, else one registered without a type (an
    /// existential pattern's, `\(Handler h) -> …`).
    pub(crate) fn exception_dict_for_var(&self, ty: &Ty) -> Option<Var> {
        let exception = Symbol::intern("Exception");
        self.lookup_dict_for_var_exact(exception, ty).or_else(|| {
            self.dict_scope_all
                .iter()
                .rev()
                .flat_map(|scope| scope.iter().rev())
                .find(|(c, args, _)| *c == exception && args.is_empty())
                .map(|(_, _, v)| v.clone())
        })
    }

    /// Try to resolve a dictionary for a constraint.
    ///
    /// Resolution order:
    /// 1. Direct lookup: Check if we have an in-scope dictionary for the class
    /// 2. Superclass extraction: Check if we have a dictionary for a subclass
    ///    (e.g., have Ord, need Eq - extract Eq from Ord)
    /// 3. Instance construction: For concrete types, construct from an instance
    ///
    /// Returns the dictionary expression and any bindings that need to be added.
    pub fn resolve_dictionary(
        &mut self,
        constraint: &Constraint,
        span: Span,
    ) -> Option<core::Expr> {
        // A constraint on a type family application, at what it reduces to:
        // `C (Mut v)` with `v = Box` is looked up as `C MBox`.
        let family_reduced;
        let constraint = {
            let args: Vec<Ty> = constraint
                .args
                .iter()
                .map(crate::reduce_type_families)
                .collect();
            if args == constraint.args {
                constraint
            } else {
                family_reduced = Constraint {
                    args,
                    ..constraint.clone()
                };
                &family_reduced
            }
        };
        // `GDefault (Rep T)`: at T's representation (BHC-BRIEF-0010).
        let reduced;
        let constraint = if constraint.args.iter().any(mentions_generic_rep) {
            reduced = Constraint {
                args: constraint
                    .args
                    .iter()
                    .map(|a| self.reduce_generic_rep(a))
                    .collect(),
                ..constraint.clone()
            };
            &reduced
        } else {
            constraint
        };
        if let [ty @ Ty::Var(_)] = constraint.args.as_slice() {
            if let Some(dict) = self.dict_for_exact_var(constraint.class, ty, span) {
                return Some(dict);
            }
        }
        // `Exception`: typeck knows base's own instances (`IOException`,
        // `ErrorCall`, …), the registry does not, and without a dictionary a
        // call to `thr :: Exception e => e -> IO a` lost its argument slot and
        // never threw (#174). The class has no methods here, so its
        // dictionary is the empty one a user instance gets.
        if constraint.class.as_str() == "Typeable" {
            if let Some(arg) = constraint.args.first() {
                let scope = self.typeable_scope(span);
                let arg = self.to_signature_vars(&self.expand_type_aliases(arg));
                return crate::dictionary::typeable_rep(&arg, &scope, span)
                    .map(|rep| rep.into_expr(span));
            }
        }
        if constraint.class.as_str() == "KnownNat" {
            if let Some(arg) = constraint.args.first() {
                let arg = self.to_signature_vars(&self.expand_type_aliases(arg));
                return self.known_nat_dict(&arg, span);
            }
        }
        if matches!(constraint.class.as_str(), "Foldable" | "Traversable")
            && crate::dictionary::foldable_dicts_enabled()
        {
            let ty = self.to_signature_vars(&self.expand_type_aliases(constraint.args.first()?));
            if matches!(ty, Ty::Var(_)) {
                if let Some(var) = self.lookup_untyped_dict(constraint.class) {
                    return Some(core::Expr::Var(var, span));
                }
            }
            let constraint = Constraint::new(constraint.class, ty, span);
            let mut dict_ctx =
                DictContext::new_with_var_map(&self.class_registry, self.var_map.clone())
                    .with_aliases(&self.type_aliases);
            dict_ctx.set_scope_dicts(self.scope_dicts_for_construction());
            dict_ctx.set_scope_super_dicts(self.scope_super_dicts_for_construction());
            let dict = dict_ctx.get_dictionary(&constraint, span)?;
            return Some(
                dict_ctx
                    .take_bindings()
                    .into_iter()
                    .rev()
                    .fold(dict, |body, bind| {
                        core::Expr::Let(Box::new(bind), Box::new(body), span)
                    }),
            );
        }
        if let Some(dict) = self.builtin_exception_dict(constraint, span) {
            return Some(dict);
        }
        // The builtin value monads (`Maybe`, lists) have no instances to
        // build a monad-family dictionary from; it is written out instead.
        if crate::dictionary::monad_witness_enabled() {
            if let Some(dict) = crate::builtin_dicts::value_monad_dict(self, constraint, span) {
                return Some(dict);
            }
            if let Some(dict) = self.io_monad_fail_dict(constraint, span) {
                return Some(dict);
            }
        }
        if let Some(dict) = self.storable_dict(constraint, span) {
            return Some(dict);
        }
        if matches!(constraint.class.as_str(), "Real" | "Integral")
            && bhc_types::integral_dicts_enabled()
        {
            let real = constraint.class.as_str() == "Real";
            if let Some(t) = constraint
                .args
                .first()
                .map(|t| self.expand_type_aliases(t))
                .filter(|t| {
                    if real {
                        crate::dictionary::builtin_num_type(t)
                    } else {
                        crate::dictionary::builtin_integral_type(t)
                    }
                })
            {
                let mut fresh = |n: &str, ty: Ty| self.fresh_var(n, ty, span);
                let dict = if real {
                    crate::dictionary::builtin_real_dict(&t, &mut fresh, span)
                } else {
                    crate::dictionary::builtin_integral_dict(&t, &mut fresh, span)
                };
                if dict.is_some() {
                    return dict;
                }
            }
        }
        if constraint.class.as_str() == "Fractional" && bhc_types::fractional_dicts_enabled() {
            if let Some(t) = constraint
                .args
                .first()
                .map(|t| self.expand_type_aliases(t))
                .filter(crate::dictionary::builtin_fractional_type)
            {
                let mut fresh = |n: &str, ty: Ty| self.fresh_var(n, ty, span);
                return Some(crate::dictionary::builtin_fractional_dict(
                    &t, &mut fresh, span,
                ));
            }
        }
        if constraint.class.as_str() == "Num" && crate::dictionary::num_dicts_enabled() {
            if let Some(t) = constraint
                .args
                .first()
                .map(|t| self.expand_type_aliases(t))
                .filter(crate::dictionary::builtin_num_type)
            {
                let mut fresh = |n: &str, ty: Ty| self.fresh_var(n, ty, span);
                return Some(crate::dictionary::builtin_num_dict(&t, &mut fresh, span));
            }
            // A newtype over a builtin number with a method-less (newtype-
            // derived) instance — `CBool` from `Foreign.C.Types`, whose
            // derived dictionary stays in that module — is that number at
            // runtime, so its dictionary is the number's.
            if let Some(t) = constraint
                .args
                .first()
                .map(|t| self.expand_type_aliases(t))
                .and_then(|t| self.class_registry.num_newtype_rep(&t))
            {
                let mut fresh = |n: &str, ty: Ty| self.fresh_var(n, ty, span);
                return Some(crate::dictionary::builtin_num_dict(&t, &mut fresh, span));
            }
        }
        if let Some(dict) = self.show_desc_dict(constraint, span) {
            return Some(dict);
        }
        if let Some(dict) = self.read_dict(constraint, span) {
            return Some(dict);
        }
        // 0. A fully concrete constraint names its instance directly. The
        // in-scope lookup below matches by CLASS alone and can hand back a
        // dictionary for a DIFFERENT type: readMarkdown's `ToSources a`
        // context dict is the Text instance, but its readWithM call site
        // instantiates `ToSources Sources` — passing the Text dict made
        // `toSources` walk a Sources ADT as UTF-8 bytes. When every
        // constraint argument is pinned and the instance is constructible,
        // build the instance dictionary; fall through on failure.
        if !constraint.args.is_empty() && constraint.args.iter().all(|ty| !has_type_variables(ty)) {
            let mut dict_ctx =
                DictContext::new_with_var_map(&self.class_registry, self.var_map.clone())
                    .with_aliases(&self.type_aliases);
            dict_ctx.set_scope_dicts(self.scope_dicts_for_construction());
            dict_ctx.set_scope_super_dicts(self.scope_super_dicts_for_construction());
            if let Some(dict_expr) = dict_ctx.get_dictionary(constraint, span) {
                let bindings = dict_ctx.take_bindings();
                let mut result = dict_expr;
                for bind in bindings.into_iter().rev() {
                    result = core::Expr::Let(Box::new(bind), Box::new(result), span);
                }
                return Some(result);
            }
        }

        // 0b. EXPERIMENT (BHC_MONAD_WITNESS): the builtin monad instances are
        // registered under the BARE type constructor (`Con StateT`), because
        // codegen matches them by name rather than by shape. A use site's type
        // is applied — `StateT Int IO` — and `types_match` never matches a
        // bare `Con` pattern against an `App`, so step 0 above always misses.
        // Retry at the head constructor.
        if crate::dictionary::monad_witness_enabled()
            && matches!(
                constraint.class.as_str(),
                "Monad" | "Applicative" | "Functor"
            )
        {
            fn head_con(ty: &Ty) -> Option<&TyCon> {
                match ty {
                    Ty::Con(tc) => Some(tc),
                    Ty::App(f, _) => head_con(f),
                    _ => None,
                }
            }
            /// The layer directly beneath a transformer, as a method-name
            /// suffix. `ExceptT e (StateT s m)` -> `_st`; anything else has no
            /// distinct representation to select.
            fn inner_layer_suffix(ty: &Ty) -> Option<&'static str> {
                // `T a m` is App(App(Con T, a), m): the inner monad is the
                // outer argument of the two-argument application.
                let Ty::App(f, inner) = ty else {
                    return None;
                };
                let is_except_t = matches!(f.as_ref(), Ty::App(g, _)
                    if matches!(head_con(g), Some(tc) if tc.name.as_str() == "ExceptT"));
                if !is_except_t {
                    return None;
                }
                match head_con(inner)?.name.as_str() {
                    "StateT" => Some("_st"),
                    _ => None,
                }
            }
            if let Some(tc) = constraint.args.first().and_then(head_con) {
                let head_constraint =
                    Constraint::new(constraint.class, Ty::Con(tc.clone()), constraint.span);
                if head_constraint.args != constraint.args {
                    let mut dict_ctx =
                        DictContext::new_with_var_map(&self.class_registry, self.var_map.clone())
                            .with_aliases(&self.type_aliases);
                    dict_ctx.set_scope_dicts(self.scope_dicts_for_construction());
                    dict_ctx.set_scope_super_dicts(self.scope_super_dicts_for_construction());
                    // Resolution matches on the bare head, which throws away
                    // the layer beneath a transformer — but ExceptT's methods
                    // differ between `ExceptT e (StateT s m)` and plain
                    // `ExceptT e m`. Recover it from the full type here, where
                    // it is still available, and let it pick the method
                    // representation (`ExceptT_st.pure` vs `ExceptT.pure`).
                    dict_ctx.set_transformer_variant(
                        constraint.args.first().and_then(inner_layer_suffix),
                    );
                    if let Some(dict_expr) = dict_ctx.get_dictionary(&head_constraint, span) {
                        let bindings = dict_ctx.take_bindings();
                        let mut result = dict_expr;
                        for bind in bindings.into_iter().rev() {
                            result = core::Expr::Let(Box::new(bind), Box::new(result), span);
                        }
                        return Some(result);
                    }
                }
            }
        }

        // 0c. Under the closure IO model (spec/BHC-BRIEF-0005), a constraint
        // whose type has a concrete HEAD is answered by that head's instance,
        // its context from the dictionaries in scope — before any in-scope
        // dictionary of the class, which is for a different monad: `one ::
        // Monad n => n Int` used at `StateT S m` inside a `Monad m =>`
        // binding took the binding's own `Monad m` dictionary.
        // Not when a parameter is still a bare variable (`Walkable ?a [Cell]`):
        // instance construction would then search pandoc's generic
        // `Walkable a (t b)` without end.
        //
        // A bare variable that also occurs inside another argument is
        // determined by it (`MonadState u (StateT u Identity)` in a function
        // generic in its state `u`), and does not open that search.
        let bare_var_undetermined = constraint.args.iter().any(|t| match t {
            Ty::Var(v) => !constraint
                .args
                .iter()
                .any(|o| !matches!(o, Ty::Var(_)) && o.free_vars().iter().any(|w| w.id == v.id)),
            _ => false,
        });
        if bhc_types::io_closure_mode()
            && constraint
                .args
                .last()
                .is_some_and(|t| matches!(applied_head(t), Ty::Con(_)))
            && !bare_var_undetermined
        {
            let mut dict_ctx =
                DictContext::new_with_var_map(&self.class_registry, self.var_map.clone())
                    .with_aliases(&self.type_aliases);
            dict_ctx.set_scope_dicts(self.scope_dicts_for_construction());
            dict_ctx.set_scope_super_dicts(self.scope_super_dicts_for_construction());
            if let Some(dict_expr) = dict_ctx.get_dictionary(constraint, span) {
                let bindings = dict_ctx.take_bindings();
                let mut result = dict_expr;
                for bind in bindings.into_iter().rev() {
                    result = core::Expr::Let(Box::new(bind), Box::new(result), span);
                }
                return Some(result);
            }
        }

        // 1. Next, try to find an in-scope dictionary variable directly. With
        // several of the class in scope, only one whose arguments fit.
        match self.lookup_dict_for(constraint.class, &constraint.args) {
            Ok(Some(dict_var)) => return Some(core::Expr::Var(dict_var, span)),
            Ok(None) => {}
            Err(()) => {
                if let Some(dict_var) = self.lookup_dict(constraint.class) {
                    return Some(core::Expr::Var(dict_var.clone(), span));
                }
            }
        }

        // 1b. Superclass extraction from a dictionary whose superclass is
        // about the wanted type. The class-only search below takes any
        // holder: wanting `Monad m` with `MonadError e (t m)` and
        // `PandocMonad m` in scope, it could hand back `Monad (t m)`.
        if let [want] = constraint.args.as_slice() {
            // In the enclosing signature's variables, which the dictionaries
            // in scope are registered at (`sumSize :: Tagged a` inside
            // `instance (GSum a, GSum b) => GSum (S2 a b)`).
            let want = self.to_signature_vars(want);
            if let Some((holder, dict_var)) =
                self.lookup_superclass_dict_for(constraint.class, &want)
            {
                if let Some(superclass_expr) = crate::dictionary::select_superclass(
                    &dict_var,
                    holder,
                    constraint.class,
                    &self.class_registry,
                    span,
                ) {
                    return Some(superclass_expr);
                }
            }
        }

        // 1c. The same through several superclass levels: `Num a` inside
        // `Integral a`'s `Real` field (BHC-BRIEF-0011), for a local such as
        // `go` in `sumTo :: Integral a => a -> a` that takes `a`'s `Num`.
        if bhc_types::integral_dicts_enabled() {
            if let [want] = constraint.args.as_slice() {
                if matches!(want, Ty::Var(_)) {
                    if let Some(dict) =
                        self.lookup_superclass_dict_for_var_exact(constraint.class, want, span)
                    {
                        return Some(dict);
                    }
                }
            }
        }

        // 2. Try superclass extraction: if we have Ord but need Eq, extract Eq from Ord
        if let Some((subclass, dict_var)) = self.lookup_superclass_dict(constraint.class) {
            // We found a dictionary for a class that has our needed class as a superclass
            // Extract the superclass dictionary
            if let Some(superclass_expr) = crate::dictionary::select_superclass(
                dict_var,
                subclass,
                constraint.class,
                &self.class_registry,
                span,
            ) {
                return Some(superclass_expr);
            }
        }

        // 3. If not in scope, try to construct from an instance
        // (only works for concrete types — all args must be concrete)
        if !constraint.args.is_empty() && constraint.args.iter().all(|ty| !has_type_variables(ty)) {
            // Create a DictContext with var_map so method_reference uses correct names
            let mut dict_ctx =
                DictContext::new_with_var_map(&self.class_registry, self.var_map.clone())
                    .with_aliases(&self.type_aliases);
            dict_ctx.set_scope_dicts(self.scope_dicts_for_construction());
            dict_ctx.set_scope_super_dicts(self.scope_super_dicts_for_construction());
            let dict_expr = dict_ctx.get_dictionary(constraint, span)?;

            // If the dictionary construction generated bindings, wrap the
            // expression in let bindings
            let bindings = dict_ctx.take_bindings();
            if bindings.is_empty() {
                return Some(dict_expr);
            }

            // Wrap in let bindings (innermost first)
            let mut result = dict_expr;
            for bind in bindings.into_iter().rev() {
                result = core::Expr::Let(Box::new(bind), Box::new(result), span);
            }
            return Some(result);
        }

        // 4. Partially-concrete multi-parameter constraint with NO in-scope
        // dictionary: construct from a structurally matching instance. The
        // canonical case is `Stream Sources m Char` at readWithM's runParserT
        // call — `s`/`t` are pinned but `m` is the caller's own type variable,
        // so steps 0 and 3 (all-concrete guards) never fire, and there is no
        // in-scope `Stream` dict for step 1. Instance matching binds the
        // instance's `m` to our variable; `construct_dictionary` already
        // null-placeholders superclass/context slots it cannot resolve at a
        // polymorphic type. Ordering matters: this runs AFTER the in-scope
        // lookup, so constrained functions that carry their own dictionary
        // keep passing it along (the validated fast path).
        // The same applies to a single-parameter constraint at a transformer
        // over the caller's variable (`PandocMonad (StateT Int m)`): build the
        // transformer's instance, its own `PandocMonad m` context coming from
        // the in-scope dictionary.
        let partially_concrete = constraint.args.iter().any(|ty| !has_type_variables(ty))
            || constraint.args.first().is_some_and(transformer_headed);
        if (constraint.args.len() > 1 || constraint.args.first().is_some_and(transformer_headed))
            && partially_concrete
        {
            let mut dict_ctx =
                DictContext::new_with_var_map(&self.class_registry, self.var_map.clone())
                    .with_aliases(&self.type_aliases);
            dict_ctx.set_scope_dicts(self.scope_dicts_for_construction());
            dict_ctx.set_scope_super_dicts(self.scope_super_dicts_for_construction());
            if let Some(dict_expr) = dict_ctx.get_dictionary(constraint, span) {
                let bindings = dict_ctx.take_bindings();
                let mut result = dict_expr;
                for bind in bindings.into_iter().rev() {
                    result = core::Expr::Let(Box::new(bind), Box::new(result), span);
                }
                return Some(result);
            }
        }

        None
    }

    /// Whether the class registry has an instance of `class_name` at `ty`.
    pub fn has_registered_instance(&self, class_name: Symbol, ty: &Ty) -> bool {
        self.class_registry
            .resolve_instance(class_name, &self.expand_type_aliases(ty))
            .is_some()
    }

    /// Resolve a class method call at a concrete type.
    ///
    /// When a class method (like `(+)` from `Num`) is called at a concrete type
    /// (like `Int`), we need to:
    /// 1. Construct the dictionary for that instance (e.g., `Num Int`)
    /// 2. Select the method from the dictionary
    ///
    /// Returns the method selection expression with any necessary let bindings.
    pub fn resolve_method_at_concrete_type(
        &mut self,
        method_name: Symbol,
        class_name: Symbol,
        concrete_type: &Ty,
        span: Span,
    ) -> Option<core::Expr> {
        // Instance heads are registered synonym-expanded; an enclosing
        // instance written at `Inlines` must look up `Many Inline`, or the
        // lookup falls to a permissive candidate (`Max a`) with no methods.
        let constraint = Constraint::new(class_name, self.expand_type_aliases(concrete_type), span);

        // Construct the dictionary with var_map for correct method names
        let mut dict_ctx =
            DictContext::new_with_var_map(&self.class_registry, self.var_map.clone())
                .with_aliases(&self.type_aliases);
        dict_ctx.set_scope_dicts(self.scope_dicts_for_construction());
        dict_ctx.set_scope_super_dicts(self.scope_super_dicts_for_construction());
        let dict_expr = dict_ctx.get_dictionary(&constraint, span)?;
        let bindings = dict_ctx.take_bindings();

        // Create a fresh variable to hold the dictionary
        let dict_var = self.fresh_var(&format!("$d{}", class_name.as_str()), Ty::Error, span);

        // Select the method from the dictionary
        let method_expr = crate::dictionary::select_method(
            &dict_var,
            class_name,
            method_name,
            &self.class_registry,
            span,
        )?;

        // Build the let expression:
        // let $dict = <dict_expr> in <method_expr>
        let dict_bind = Bind::NonRec(dict_var, Box::new(dict_expr));

        // If there are additional bindings from nested dictionary construction,
        // wrap them around the whole thing
        let mut result = core::Expr::Let(Box::new(dict_bind), Box::new(method_expr), span);
        for bind in bindings.into_iter().rev() {
            result = core::Expr::Let(Box::new(bind), Box::new(result), span);
        }

        Some(result)
    }

    /// An instance's own definition of `method` at `ty`, applied to the
    /// dictionaries of the instance's context: one per constraint its
    /// methods take a dictionary for (the filter they were wrapped with), in
    /// order. For a method that is not a slot of the class's dictionary
    /// (`stimes` of bhc's one-method `Semigroup`), which no dictionary
    /// selection reaches. `None` when there is no such instance or method.
    pub fn instance_own_method(
        &mut self,
        class_name: Symbol,
        method: Symbol,
        ty: &Ty,
        span: Span,
    ) -> Option<core::Expr> {
        let ty = self.expand_type_aliases(ty);
        let (inst, subst) = self.class_registry.resolve_instance(class_name, &ty)?;
        let id = *inst.methods.get(&method)?;
        let constraints: Vec<Constraint> = inst
            .instance_constraints
            .iter()
            .filter(|c| {
                self.class_registry
                    .instance_context_needs_dict_param(inst.class, c.class)
            })
            .map(|c| Constraint {
                class: c.class,
                args: c.args.iter().map(|a| subst.apply(a)).collect(),
                span,
            })
            .collect();
        let mut result = core::Expr::Var(self.lookup_var(id)?.clone(), span);
        if constraints.is_empty() {
            return Some(result);
        }
        let mut dict_ctx =
            DictContext::new_with_var_map(&self.class_registry, self.var_map.clone())
                .with_aliases(&self.type_aliases);
        dict_ctx.set_scope_dicts(self.scope_dicts_for_construction());
        dict_ctx.set_scope_super_dicts(self.scope_super_dicts_for_construction());
        // A slot no dictionary can fill (`Bits Int`: a builtin class bhc
        // lowers by type, not by dictionary) gets the null placeholder, as
        // dictionary construction gives it; dropping it would shift every
        // argument.
        for constraint in &constraints {
            let dict = dict_ctx
                .get_dictionary(constraint, span)
                .unwrap_or_else(|| null_dict_placeholder(constraint.class, &[], span));
            result = core::Expr::App(Box::new(result), Box::new(dict), span);
        }
        for bind in dict_ctx.take_bindings().into_iter().rev() {
            result = core::Expr::Let(Box::new(bind), Box::new(result), span);
        }
        Some(result)
    }

    /// Resolve a class method call at multiple concrete types (multi-param classes).
    ///
    /// Similar to `resolve_method_at_concrete_type` but takes multiple types
    /// for multi-param type classes like `instance Convertible Int String`.
    pub fn resolve_method_at_concrete_types(
        &mut self,
        method_name: Symbol,
        class_name: Symbol,
        concrete_types: &[Ty],
        span: Span,
    ) -> Option<core::Expr> {
        let expanded: Vec<Ty> = concrete_types
            .iter()
            .map(|t| self.expand_type_aliases(t))
            .collect();
        let constraint = Constraint::new_multi(class_name, expanded, span);

        let mut dict_ctx =
            DictContext::new_with_var_map(&self.class_registry, self.var_map.clone())
                .with_aliases(&self.type_aliases);
        dict_ctx.set_scope_dicts(self.scope_dicts_for_construction());
        dict_ctx.set_scope_super_dicts(self.scope_super_dicts_for_construction());
        let dict_expr = dict_ctx.get_dictionary(&constraint, span)?;
        let bindings = dict_ctx.take_bindings();

        let dict_var = self.fresh_var(&format!("$d{}", class_name.as_str()), Ty::Error, span);

        let method_expr = crate::dictionary::select_method(
            &dict_var,
            class_name,
            method_name,
            &self.class_registry,
            span,
        )?;

        let dict_bind = Bind::NonRec(dict_var, Box::new(dict_expr));
        let mut result = core::Expr::Let(Box::new(dict_bind), Box::new(method_expr), span);
        for bind in bindings.into_iter().rev() {
            result = core::Expr::Let(Box::new(bind), Box::new(result), span);
        }

        Some(result)
    }

    /// Get the parameter count for a class (1 for single-param, 2+ for multi-param).
    #[must_use]
    pub fn class_param_count(&self, class_name: Symbol) -> usize {
        self.class_registry
            .lookup_class(class_name)
            .map_or(1, |c| c.param_count)
    }

    /// Select a method via superclass dictionary extraction.
    ///
    /// When a function has a `MyOrd a =>` constraint but calls `myEqual` (a method
    /// of superclass `MyEq`), we need to:
    /// 1. Extract the `MyEq` dictionary from the `MyOrd` dictionary
    /// 2. Select `myEqual` from the extracted `MyEq` dictionary
    ///
    /// Returns the method expression if successful, or None if no superclass path exists.
    pub fn select_method_via_superclass(
        &mut self,
        needed_class: Symbol,
        method_name: Symbol,
        span: Span,
    ) -> Option<core::Expr> {
        // `return` is not a slot in the builtin Monad layout ([>>=, >>]) —
        // it IS Applicative's `pure`, one more superclass hop away. Left
        // unmapped, the selection fails and the fallback lowers `return` as
        // IDENTITY — a do-block continuation then returns a raw value where
        // an action is expected.
        let (needed_class, method_name) = match method_name.as_str() {
            "return" | "pure" => (Symbol::intern("Applicative"), Symbol::intern("pure")),
            "liftA" | "liftM" | "<$>" => (Symbol::intern("Functor"), Symbol::intern("fmap")),
            _ => (needed_class, method_name),
        };

        // Find an in-scope dictionary whose class reaches `needed_class`
        // through the superclass graph (TRANSITIVELY — `MyC ⊃ Monad ⊃
        // Applicative` needs two hops for `pure`), recording the field-index
        // path. Compose the selections DIRECTLY (`$sel_j ($sel_i $d)`): a
        // Let-bound intermediate got lowered as a lazy thunk that failed to
        // capture the enclosing dict param and forced to null.
        let mut found: Option<(Var, Vec<usize>)> = None;
        'outer: for scope in self.dict_scope.iter().rev() {
            for (class_name, dict_var) in scope {
                // Only SINGLE-PARAM classes: a multi-param class's monad
                // superclass slot is a known placeholder (`Stream s m t`'s
                // `Monad m` is deliberately unconstructed — the builtin
                // fast-path world), and selecting through it crashed parsec's
                // `runPT` at runtime.
                let single_param = self
                    .class_registry
                    .lookup_class(*class_name)
                    .is_some_and(|c| c.param_count == 1);
                // `allow_multi_param_hop` is set only by the closure IO model's
                // last-resort bind (`bind_via_scope_monad`), where the slot is
                // a real dictionary and the alternative is IO's bind.
                if !single_param
                    && !self.allow_multi_param_hop
                    && !self.superclass_hop_matches(*class_name, needed_class)
                {
                    continue;
                }
                if self.occurrence_refutes_hop(*class_name, needed_class, span) {
                    continue;
                }
                if let Some(path) = self.superclass_field_path(*class_name, needed_class, 0) {
                    found = Some((dict_var.clone(), path));
                    break 'outer;
                }
            }
        }
        let (dict_var, path) = found?;
        if path.is_empty() {
            // The dict IS the needed class — plain method selection.
            return self.select_method_from_dict(&dict_var, needed_class, method_name, span);
        }
        let info = self.class_registry.lookup_class(needed_class)?;
        let method_index = info.methods.iter().position(|m| *m == method_name)?;
        let field_index = info.superclasses.len() + method_index;
        // Walk the superclass chain, binding each intermediate dictionary
        // in a Let — the codegen thunk for the Let CAPTURES the enclosing
        // dict param and the method application is emitted correctly (the
        // pushed baseline reaching pandoc's titleBlock uses this form).
        // Direct `$sel_j ($sel_i $d)` composition makes codegen DROP the
        // method application entirely.
        let mut hops: Vec<(Var, core::Expr)> = Vec::new();
        let mut cur = core::Expr::Var(dict_var, span);
        let n_hops = path.len();
        for (hi, idx) in path.into_iter().enumerate() {
            let sel = Var {
                name: Symbol::intern(&format!("$sel_{idx}")),
                id: VarId::new(idx),
                ty: Ty::Error,
                checked_ty: Ty::Error,
            };
            let super_expr =
                core::Expr::App(Box::new(core::Expr::Var(sel, span)), Box::new(cur), span);
            // Name the FINAL extracted superclass dictionary by its class
            // (`$super<needed_class>`, e.g. `$superMonad`). The monomorphizer
            // resolves a do-block `>>=`/`>>` selected via a class's `Monad`
            // superclass — `$sel_1/$sel_2 $superMonad` — to the plain builtin
            // (which codegen routes by the concrete transformer stack), exactly
            // as it already does for a direct `$dMonad` selection. Without the
            // class in the name the selection stays a read through the (often
            // null-placeholder) superclass slot and the specialized writer
            // clone bails. Intermediate hops keep the bare `$super` name.
            let temp = if hi + 1 == n_hops {
                self.fresh_var(&format!("$super{}", needed_class.as_str()), Ty::Error, span)
            } else {
                self.fresh_var("$super", Ty::Error, span)
            };
            cur = core::Expr::Var(temp.clone(), span);
            hops.push((temp, super_expr));
        }
        let sel_var = Var {
            name: Symbol::intern(&format!("$sel_{field_index}")),
            id: VarId::new(field_index),
            ty: Ty::Error,
            checked_ty: Ty::Error,
        };
        let mut result = core::Expr::App(
            Box::new(core::Expr::Var(sel_var, span)),
            Box::new(cur),
            span,
        );
        for (temp, super_expr) in hops.into_iter().rev() {
            result = core::Expr::Let(
                Box::new(Bind::NonRec(temp, Box::new(super_expr))),
                Box::new(result),
                span,
            );
        }
        Some(result)
    }

    /// Field-index path from `from`'s dictionary to (a dictionary of) `to`
    /// through superclass slots; empty when `from == to`.
    fn superclass_field_path(&self, from: Symbol, to: Symbol, depth: usize) -> Option<Vec<usize>> {
        if from == to {
            return Some(Vec::new());
        }
        if depth > 8 {
            return None;
        }
        let info = self.class_registry.lookup_class(from)?;
        for (i, sup) in info.superclasses.iter().enumerate() {
            if let Some(mut rest) = self.superclass_field_path(*sup, to, depth + 1) {
                let mut path = vec![i];
                path.append(&mut rest);
                return Some(path);
            }
        }
        None
    }

    /// Select a method from a dictionary.
    ///
    /// Given a dictionary variable and a method name, returns an expression
    /// that extracts that method from the dictionary.
    #[must_use]
    pub fn select_method_from_dict(
        &self,
        dict_var: &Var,
        class: Symbol,
        method_name: Symbol,
        span: Span,
    ) -> Option<core::Expr> {
        crate::dictionary::select_method(dict_var, class, method_name, &self.class_registry, span)
    }

    /// [`Self::is_class_method`] for a particular REFERENCE: `None` when the
    /// definition only shares the method's name.
    ///
    /// The registry is keyed by bare name, so pandoc's
    /// `Text.Pandoc.Class.IO.fileExists :: (PandocMonad m, MonadIO m) =>
    /// FilePath -> m Bool` — a plain function with the same name as the
    /// `PandocMonad` method it implements — was lowered as a method call,
    /// dispatched on its `FilePath` argument, and reached the generic
    /// `PandocMonad (t m)` instance (`fileExists = IO.fileExists` in the
    /// `PandocIO` instance then called itself through it). A method's own
    /// scheme constrains its class variable by its class alone; a second
    /// class on the same variable, or (for a user class) constraints that
    /// never mention the class, mark a homonym.
    #[must_use]
    pub fn class_method_of_def(&self, def_id: DefId, method_name: Symbol) -> Option<Symbol> {
        let mut class = self.is_class_method(method_name)?;
        // Several classes declare the name (`lift`: transformers'
        // `MonadTrans` and Template Haskell's `Lift`): the one the
        // reference's own scheme is constrained by is its class.
        if let Some(scheme) = self.lookup_scheme(def_id) {
            if !scheme.constraints.iter().any(|c| c.class == class) {
                if let Some(other) = self
                    .class_registry
                    .classes
                    .iter()
                    .filter(|(_, info)| info.methods.contains(&method_name))
                    .map(|(name, _)| *name)
                    .find(|name| scheme.constraints.iter().any(|c| c.class == *name))
                {
                    class = other;
                }
            }
        }
        if self.local_method_defs.contains(&def_id) {
            return Some(class);
        }
        // A top-level value of this module is never a method, whatever class
        // shares its name: pretty defines its own `(<>)` (hiding Prelude's)
        // and `instance Semigroup (Doc a) where (<>) = (HughesPJ.<>)`, and
        // dispatching the plain function through Semigroup made that
        // instance call itself forever.
        if self.local_value_defs.contains(&def_id) {
            return None;
        }
        let Some(scheme) = self.lookup_scheme(def_id) else {
            // Typeck gives every method of a user class a scheme; a reference
            // without one is an untyped stub that only shares the name.
            let homonym = self.is_user_class(class);
            if homonym && std::env::var_os("BHC_DBG_HOMONYM").is_some() {
                eprintln!(
                    "HOMONYM {} (class {}) no scheme",
                    method_name.as_str(),
                    class.as_str()
                );
            }
            return (!homonym).then_some(class);
        };
        let Some(own) = scheme.constraints.iter().find(|c| c.class == class) else {
            // A user class's method always carries its class in the scheme
            // typeck gives it. One that does not is a homonym: `Impl.fetch ::
            // MonadIO m => …` beside `class Store m where fetch :: …`, or
            // `Data.Time.getCurrentTime` (a stub) in pandoc's
            // `getCurrentTime = liftIO Data.Time.getCurrentTime`, which was
            // dispatched to the generic `PandocMonad (t m)` instance with null
            // dictionaries. Builtin monad-family schemes are registered
            // without their class, so they keep the old answer.
            let homonym = self.is_user_class(class);
            if homonym && std::env::var_os("BHC_DBG_HOMONYM").is_some() {
                eprintln!(
                    "HOMONYM {} (class {}) {:?}",
                    method_name.as_str(),
                    class.as_str(),
                    scheme
                );
            }
            return (!homonym).then_some(class);
        };
        let own_vars: Vec<&TyVar> = own
            .args
            .iter()
            .filter_map(|a| match a {
                Ty::Var(v) => Some(v),
                _ => None,
            })
            .collect();
        // A method's recorded scheme can carry its class's SUPERCLASSES on the
        // same variable (parsec's `Stream s m t` methods mention `Monad m`);
        // only a class outside that closure marks a homonym.
        let supers = self.superclass_closure(class);
        // Nor do the method's OWN constraints: `getQuoteContext :: Stream s m
        // t => ParsecT s st m QuoteContext` in `class HasQuoteContext st m`
        // mentions the class's `m` through `Stream`, and taking that for a
        // homonym left the method a plain constrained value — its class
        // dictionary passed as an argument, and a stub at runtime.
        let method_level: Vec<Symbol> = self
            .class_registry
            .method_level
            .get(&(class, method_name))
            .map(|s| s.constraints.iter().map(|c| c.class).collect())
            .unwrap_or_default();
        let homonym = !own_vars.is_empty()
            && scheme.constraints.iter().any(|c| {
                c.class != class
                    && !supers.contains(&c.class)
                    && !method_level.contains(&c.class)
                    && c.args
                        .iter()
                        .any(|a| matches!(a, Ty::Var(v) if own_vars.contains(&v)))
            });
        if homonym && std::env::var_os("BHC_DBG_HOMONYM").is_some() {
            eprintln!(
                "HOMONYM {} (class {}) {:?}",
                method_name.as_str(),
                class.as_str(),
                scheme
            );
        }
        (!homonym).then_some(class)
    }

    /// Every superclass of `class`, transitively (not including `class`).
    fn superclass_closure(&self, class: Symbol) -> FxHashSet<Symbol> {
        let mut seen = FxHashSet::default();
        let mut todo = vec![class];
        while let Some(c) = todo.pop() {
            if let Some(info) = self.class_registry.classes.get(&c) {
                for &sup in &info.superclasses {
                    if seen.insert(sup) {
                        todo.push(sup);
                    }
                }
            }
        }
        seen
    }

    /// Check if a symbol is a class method.
    ///
    /// Returns the class name if the symbol is a method of some class.
    #[must_use]
    pub fn is_class_method(&self, method_name: Symbol) -> Option<Symbol> {
        // Several classes can declare a method of the same name: a user
        // `class Bag b where empty :: b` beside the builtin `Alternative`'s
        // `empty` (#34). The registry is a hash map, so taking the first hit
        // picked either at random; a class the program declares shadows a
        // builtin homonym, and ties go by name so the answer is stable.
        self.class_registry
            .classes
            .iter()
            .filter(|(_, info)| info.methods.contains(&method_name))
            .map(|(name, _)| *name)
            .min_by_key(|name| (!self.is_user_class(*name), name.as_str().to_string()))
    }

    /// Check if a class belongs to the monad family (Functor, Applicative, Monad).
    ///
    /// These classes use codegen fast paths for builtin monads (IO, `StateT`, etc.)
    /// but need dictionary dispatch for user-defined monads. This is distinct from
    /// `is_user_class` because these classes ARE builtin but their instances can be
    /// user-defined.
    #[must_use]
    pub fn is_monad_family_class(&self, class_name: Symbol) -> bool {
        crate::dictionary::MONAD_FAMILY_CLASSES.contains(&class_name.as_str())
    }

    /// Check if a type is a builtin monad that uses codegen fast paths.
    ///
    /// Returns true for IO, `StateT`, `ReaderT`, `ExceptT`, `WriterT`, and Identity
    /// (all of which have hardcoded codegen). Returns false for user-defined
    /// monads that need dictionary dispatch.
    #[must_use]
    pub fn is_builtin_monad_type(ty: &Ty) -> bool {
        // Walk to the HEAD constructor: a transformer takes its parameters
        // before the inner monad, so `StateT Int App` is `(StateT Int) App`
        // and stopping one application deep never saw `StateT`. `return` at
        // that type then fell back to the enclosing signature's monad and
        // dispatched to the INNER monad's `pure` (an `App` action where a
        // `StateT` action was needed).
        let mut head = ty;
        while let Ty::App(f, _) = head {
            head = f.as_ref();
        }
        let type_name = match head {
            Ty::Con(tc) => Some(tc.name.as_str()),
            _ => None,
        };
        match type_name {
            Some("IO") => true,
            // Library monads under the closure IO model (spec/BHC-BRIEF-0005).
            Some(n) if bhc_types::is_library_transformer_name(n) => false,
            t => matches!(
                t,
                Some("StateT" | "ReaderT" | "ExceptT" | "WriterT" | "Identity")
            ),
        }
    }

    /// Push a monad type onto the context stack.
    ///
    /// Used when lowering the lambda argument of `>>=`/`>>` for a non-builtin monad,
    /// so that `return`/`pure` inside the lambda body can resolve via dictionary dispatch.
    pub fn push_monad_type(&mut self, ty: Ty) {
        self.monad_type_stack.push(ty);
    }

    /// Pop the most recent monad type from the context stack.
    pub fn pop_monad_type(&mut self) {
        self.monad_type_stack.pop();
    }

    /// Get the current monad type from the context stack, if any.
    #[must_use]
    pub fn current_monad_type(&self) -> Option<&Ty> {
        self.monad_type_stack.last()
    }

    /// The type of the instance whose method bodies are currently being lowered,
    /// used to resolve a bare monad-family method in a point-free method body.
    pub(crate) fn current_instance_type(&self) -> Option<&Ty> {
        self.current_instance_type.as_ref()
    }

    /// The declared type of the top-level binding currently being lowered
    /// (see the field doc).
    pub(crate) fn current_binding_sig(&self) -> Option<&Ty> {
        self.current_binding_sig.as_ref()
    }

    /// Whether `class` has an instance at `head` that arrived through a module
    /// interface — i.e. this module is a CONSUMER of the instance rather than
    /// the module implementing it (see `imported_instance_heads`).
    pub(crate) fn has_imported_instance(&self, class: Symbol, head: Symbol) -> bool {
        self.imported_instance_heads.contains(&(class, head))
    }

    /// Whether `class_name` has an instance whose head matches `ty` — accepting
    /// a FUNCTION-typed `ty`, unlike `head_is_concrete_with_instance` which
    /// requires a `Ty::Con` head. Used to gate the function-instance-head
    /// dispatch fallback: only override the primary dispatch type with the
    /// receiver's type when the receiver actually names an instance (e.g.
    /// `Attributable (Markup -> Markup)`).
    pub(crate) fn has_instance_for(&self, class_name: Symbol, ty: &Ty) -> bool {
        self.class_registry
            .resolve_instance(class_name, ty)
            .is_some()
    }

    /// Narrow the binding signature to a local (`let`/`where`) binding while
    /// its right-hand side is lowered, returning the previous value to hand
    /// back to [`Self::restore_current_binding_sig`]. A `None` argument leaves
    /// the enclosing definition's signature in place, which is still better
    /// context than nothing.
    pub(crate) fn set_current_binding_sig(&mut self, ty: Option<Ty>) -> Option<Ty> {
        match ty {
            Some(ty) => self.current_binding_sig.replace(ty),
            None => self.current_binding_sig.clone(),
        }
    }

    /// Restore the signature saved by [`Self::set_current_binding_sig`].
    pub(crate) fn restore_current_binding_sig(&mut self, saved: Option<Ty>) {
        self.current_binding_sig = saved;
    }

    /// Install the type-synonym definitions threaded from typeck.
    pub fn set_type_aliases(&mut self, aliases: FxHashMap<Symbol, (Vec<bhc_types::TyVar>, Ty)>) {
        self.declared_aliases = aliases
            .iter()
            .filter(|(name, _)| !APPROXIMATED_TYPES.contains(&name.as_str()))
            .map(|(name, def)| (*name, def.clone()))
            .collect();
        self.type_aliases = aliases;
    }

    /// Expand type synonyms in `ty` (recursively, depth-capped): the head of
    /// an application spine naming a registered alias with enough arguments
    /// is replaced by the alias body with its parameters substituted.
    pub(crate) fn expand_type_aliases(&self, ty: &Ty) -> Ty {
        expand_aliases_in(&self.type_aliases, ty, 0, true)
    }

    /// `data_def` with the type synonyms in its fields expanded, for deriving:
    /// a field written `Syn` (`type Syn = Uniq`) was shown and compared as a
    /// type nothing is known of, an address. `String` stays as it is.
    fn with_expanded_fields(&self, data_def: &bhc_hir::DataDef) -> bhc_hir::DataDef {
        let mut def = data_def.clone();
        for con in &mut def.cons {
            self.expand_con_fields(&mut con.fields);
        }
        def
    }

    /// [`Self::with_expanded_fields`] for a newtype.
    fn with_expanded_field(&self, newtype_def: &bhc_hir::NewtypeDef) -> bhc_hir::NewtypeDef {
        let mut def = newtype_def.clone();
        self.expand_con_fields(&mut def.con.fields);
        def
    }

    fn expand_con_fields(&self, fields: &mut bhc_hir::ConFields) {
        let expand = |t: &mut Ty| *t = expand_aliases_in(&self.declared_aliases, t, 0, false);
        match fields {
            bhc_hir::ConFields::Positional(tys) => tys.iter_mut().for_each(expand),
            bhc_hir::ConFields::Named(fs) => fs.iter_mut().for_each(|f| expand(&mut f.ty)),
        }
    }

    /// Whether the reference at `span` is a whole-body instance method alias.
    pub(crate) fn is_instance_alias(&self, span: Span) -> bool {
        self.instance_alias_span == Some(span)
    }

    /// The instance-level type of the alias reference at `span`, when that
    /// reference is a whole-body instance method alias.
    pub(crate) fn instance_alias_ty(&self, span: Span) -> Option<&Ty> {
        self.instance_alias_ty
            .as_ref()
            .filter(|_| self.is_instance_alias(span))
    }

    pub(crate) fn current_instance_class(&self) -> Option<Symbol> {
        self.current_instance_class
    }

    pub(crate) fn superclass_bind_depth(&self) -> usize {
        self.superclass_bind_depth
    }

    pub(crate) fn enter_superclass_bind(&mut self) {
        self.superclass_bind_depth += 1;
    }

    pub(crate) fn exit_superclass_bind(&mut self) {
        self.superclass_bind_depth = self.superclass_bind_depth.saturating_sub(1);
    }

    /// Check if a class name is a user-defined class (not a builtin like Eq, Ord, Show, etc.).
    ///
    /// This is used to determine whether dictionary-passing should be used for a class.
    /// Builtin classes (Eq, Ord, Num, Show, etc.) are dispatched via hardcoded codegen,
    /// while user-defined classes use the dictionary-passing transformation.
    #[must_use]
    pub fn is_user_class(&self, class_name: Symbol) -> bool {
        let name_str = class_name.as_str();
        !crate::dictionary::is_builtin_class_name(name_str)
            && self.class_registry.lookup_class(class_name).is_some()
    }

    /// Whether this constraint becomes a runtime dictionary parameter on the
    /// binding that declares it — and therefore must be supplied at every call
    /// site.
    ///
    /// Callee and caller MUST agree here. A binding that takes a dictionary its
    /// callers do not pass has every later argument shifted one slot; a caller
    /// that passes one the binding never bound has the same problem in reverse.
    /// Both sides go through this predicate for exactly that reason.
    ///
    /// Under `BHC_MONAD_WITNESS`, a binding polymorphic in its MONAD needs a
    /// witness too: codegen otherwise picks `return` from the ambient
    /// transformer layer, which for such a binding is `IO`, whose `return` is
    /// identity. Only when the class parameter really is a variable — a
    /// concrete `Monad IO` constraint has nothing to dispatch.
    /// Whether a class method's OWN constraint (`Monoid c` in `query ::
    /// Monoid c => …`) becomes a dictionary parameter of every instance's
    /// implementation of that method — and therefore an argument at every
    /// use. Definition and use sites both go through this predicate.
    ///
    /// User classes and the value classes (at a type variable) count; the
    /// monad family does not, so `walkM`'s `Monad m` keeps the codegen path it
    /// has always had.
    pub(crate) fn method_level_is_dict_passed(&self, c: &Constraint) -> bool {
        if !method_level_dicts_enabled() {
            return false;
        }
        self.constraint_is_dict_passed(c)
            // Under the closure IO model the monad family is dictionary-passed
            // too (spec/BHC-BRIEF-0005): the transformers library's `lift ::
            // Monad m => m a -> t m a` binds in the inner monad through it.
            || (bhc_types::io_closure_mode()
                && matches!(c.class.as_str(), "Functor" | "Applicative" | "Monad"))
    }

    /// The dictionary-passed method-level constraints of `class.method`, in
    /// declaration order, with the method's declared scheme. `None` when it
    /// has none.
    pub(crate) fn method_level_dict_constraints(
        &self,
        class: Symbol,
        method: Symbol,
    ) -> Option<(bhc_types::Scheme, Vec<Constraint>)> {
        let scheme = self.class_registry.method_level.get(&(class, method))?;
        let cs: Vec<Constraint> = scheme
            .constraints
            .iter()
            .filter(|c| self.method_level_is_dict_passed(c))
            .cloned()
            .collect();
        (!cs.is_empty()).then(|| (scheme.clone(), cs))
    }

    /// Fill in a constraint's VARIABLE argument positions from the instances
    /// of the class, when every candidate agrees.
    ///
    /// A method-level constraint can mention a variable the method's type does
    /// not: `getOption :: Stream s m t => (ReaderOptions -> b) -> ParsecT s st
    /// m b` says nothing about `t`, so a use site instantiates `Stream Sources
    /// ?m ?t` — which matches no instance head, because one-way matching
    /// rejects the instance's concrete `Char` against a variable. Completing
    /// `?t := Char` from the only `Stream Sources` instance makes the
    /// dictionary constructible. Agreement is required, for the same reason
    /// fundep completion requires it: several candidates mean the position is
    /// genuinely undetermined here.
    pub(crate) fn complete_constraint_args(&self, class: Symbol, args: &[Ty]) -> Option<Vec<Ty>> {
        if !args.iter().any(has_type_variables) || args.iter().all(has_type_variables) {
            return None;
        }
        let instances = match self.class_registry.instances.get(&class) {
            Some(is) => is,
            None => {
                if ml_dbg() {
                    eprintln!("[ml] complete {class}: NO instances registered");
                }
                return None;
            }
        };
        if ml_dbg() {
            eprintln!(
                "[ml] complete {class} {args:?}: candidates {:?}",
                instances
                    .iter()
                    .map(|i| i.instance_types.clone())
                    .collect::<Vec<_>>()
            );
        }
        let mut proposal: Option<Vec<Ty>> = None;
        for inst in instances {
            if inst.instance_types.len() != args.len() {
                continue;
            }
            // Every position we DO know must agree with this instance. A bare
            // variable on either side is a wildcard, but a STRUCTURE that
            // merely contains variables is not: parsec's `Stream [tok] m tok`
            // must not qualify as a candidate for `Stream Sources ?m ?t`, or
            // it disagrees with the Sources instance about `?t` and the
            // completion is abandoned.
            if !args
                .iter()
                .zip(&inst.instance_types)
                .all(|(a, i)| ty_compatible(i, a))
            {
                continue;
            }
            let filled: Vec<Ty> = args
                .iter()
                .zip(&inst.instance_types)
                .map(|(a, i)| {
                    if has_type_variables(a) && !has_type_variables(i) {
                        i.clone()
                    } else {
                        a.clone()
                    }
                })
                .collect();
            match &proposal {
                Some(prev) if *prev != filled => return None, // candidates disagree
                _ => proposal = Some(filled),
            }
        }
        proposal.filter(|p| p != args)
    }

    /// The dictionaries a USE of `class.method` must pass for its method-level
    /// constraints, instantiated by matching the declared type against the
    /// occurrence type recorded at `occ_span`. A constraint left at a
    /// variable takes the dictionary in scope; one that resolves to nothing
    /// gets a null placeholder so the argument count still lines up.
    pub(crate) fn method_level_dicts_at(
        &mut self,
        class: Symbol,
        method: Symbol,
        occ_span: Span,
    ) -> Option<Vec<core::Expr>> {
        let (scheme, cs) = self.method_level_dict_constraints(class, method)?;
        let subst = match self.resolved_expr_ty_opt(occ_span) {
            Some(occ) => {
                let occ = self.expand_type_aliases(&occ);
                bhc_types::types_match(&scheme.ty, &occ).unwrap_or_else(|| {
                    let mut s = bhc_types::Subst::new();
                    crate::expr::match_ty(&scheme.ty, &occ, &mut s);
                    s
                })
            }
            None => bhc_types::Subst::new(),
        };
        let instance_alignment = self.align_with_instance_type(occ_span);
        let dbg = ml_dbg();
        let mut dicts = Vec::with_capacity(cs.len());
        for c in cs {
            let args: Vec<Ty> = c
                .args
                .iter()
                .map(|a| instance_alignment.apply(&subst.apply(a)))
                .collect();
            let inst = Constraint::new_multi(c.class, args, occ_span);
            let exact = match inst.args.as_slice() {
                [want @ Ty::Var(_)] => self.dict_known_for_var(inst.class, want, occ_span),
                _ => None,
            };
            let dict = exact
                .or_else(|| self.resolve_dictionary(&inst, occ_span))
                .or_else(|| {
                    let filled = self.complete_constraint_args(inst.class, &inst.args)?;
                    self.resolve_dictionary(
                        &Constraint::new_multi(inst.class, filled, occ_span),
                        occ_span,
                    )
                });
            if dbg {
                eprintln!(
                    "[ml] {class}.{method}: {} {:?} -> {}",
                    inst.class,
                    inst.args,
                    if dict.is_some() {
                        "dict"
                    } else {
                        "NULL placeholder"
                    }
                );
            }
            dicts.push(
                dict.unwrap_or_else(|| null_dict_placeholder(inst.class, &inst.args, occ_span)),
            );
        }
        Some(dicts)
    }

    /// Inside an instance for a variable application (`instance … =>
    /// PandocMonad (t m)`), the variables of an occurrence whose monad has
    /// that same shape, mapped to the instance's own. Type checking leaves a
    /// method occurrence in an instance body at fresh variables
    /// (`lift :: v1 a -> v0 v1 a`) not unified with the instance head, so
    /// `lift`'s `Monad v1` could not be told apart from the context's
    /// `Monad (t m)`. Empty unless both sides are such applications.
    fn align_with_instance_type(&self, occ_span: Span) -> bhc_types::Subst {
        let mut subst = bhc_types::Subst::new();
        let (Some(inst), Some(mut occ)) = (
            self.current_instance_type().cloned(),
            self.resolved_expr_ty_opt(occ_span),
        ) else {
            return subst;
        };
        while let Ty::Fun(_, ret) = occ {
            occ = *ret;
        }
        // The occurrence's result is `monad a`; the instance type is `monad`.
        let Ty::App(occ_monad, _) = occ else {
            return subst;
        };
        fn var_spine(t: &Ty, out: &mut Vec<bhc_types::TyVar>) -> bool {
            match t {
                Ty::Var(v) => {
                    out.push(v.clone());
                    true
                }
                Ty::App(f, a) => var_spine(f, out) && var_spine(a, out),
                _ => false,
            }
        }
        let (mut from, mut to) = (Vec::new(), Vec::new());
        if !matches!(inst, Ty::App(..))
            || !var_spine(&occ_monad, &mut from)
            || !var_spine(&inst, &mut to)
            || from.len() != to.len()
        {
            return subst;
        }
        for (f, t) in from.into_iter().zip(to) {
            if f.id != t.id {
                subst.insert(&f, Ty::Var(t));
            }
        }
        subst
    }

    /// A dictionary of `class` KNOWN to be for the variable `want`: one
    /// registered with exactly that argument, or the superclass of one whose
    /// superclass is about it (`Monad m` out of `PandocMonad m`). The general
    /// lookup lets a dictionary registered without arguments fit any
    /// variable, which picks the instance context's `Monad (t m)` for `m`.
    pub(crate) fn dict_known_for_var(
        &self,
        class: Symbol,
        want: &Ty,
        span: Span,
    ) -> Option<core::Expr> {
        let direct = self
            .dict_scope_all
            .iter()
            .rev()
            .flat_map(|scope| scope.iter().rev())
            .find(|(c, args, _)| *c == class && args.as_slice() == std::slice::from_ref(want))
            .map(|(_, _, v)| v.clone());
        if let Some(v) = direct {
            return Some(core::Expr::Var(v, span));
        }
        self.superclass_dicts_for_var(class)
            .into_iter()
            .filter(|(ty, _, _)| ty == want)
            .min_by_key(|(_, _, path)| path.len())
            .map(|(_, var, path)| superclass_selection(&var, &path, span))
    }

    /// The dictionaries of `class` held by those in scope as superclasses, at
    /// any depth: the type each is for, the variable in scope and the
    /// superclass slots to follow, innermost first. `class Monoid v => Measured
    /// v a` holds a `Semigroup v`, in the first slot of its `Monoid v`.
    fn superclass_dicts_for_var(&self, class: Symbol) -> Vec<(Ty, Var, Vec<usize>)> {
        let mut out = Vec::new();
        for (holder, args, var) in self
            .dict_scope_all
            .iter()
            .rev()
            .flat_map(|scope| scope.iter().rev())
        {
            let Some(info) = self.class_registry.lookup_class(*holder) else {
                continue;
            };
            for (i, sup) in info.superclasses.iter().enumerate() {
                // A builtin class does not say which parameter a superclass is
                // about: it has one.
                let param = match info.superclass_params.get(i) {
                    Some(params) => params.first().copied(),
                    None => (args.len() == 1).then_some(0),
                };
                let Some(arg) = param.and_then(|param| args.get(param)) else {
                    continue;
                };
                if *sup == class {
                    out.push((arg.clone(), var.clone(), vec![i]));
                    continue;
                }
                let single_param = self
                    .class_registry
                    .lookup_class(*sup)
                    .is_some_and(|c| c.param_count == 1);
                if !single_param {
                    continue;
                }
                if let Some((_, rest)) = self
                    .superclass_reachable(*sup, 0)
                    .into_iter()
                    .find(|(c, _)| *c == class)
                {
                    let path = std::iter::once(i).chain(rest).collect();
                    out.push((arg.clone(), var.clone(), path));
                }
            }
        }
        out
    }

    pub(crate) fn constraint_is_dict_passed(&self, c: &Constraint) -> bool {
        self.is_user_class(c.class) || builtin_constraint_is_dict_passed(c)
    }

    /// Try to derive an instance for a user-defined typeclass (`DeriveAnyClass`).
    ///
    /// Creates an empty instance (no method bindings) that relies entirely on
    /// default method implementations from the class definition. This mirrors
    /// GHC's `DeriveAnyClass` extension.
    /// Newtype deriving under the closure IO model (spec/BHC-BRIEF-0005):
    /// the instance's dictionary is the wrapped type's.
    ///
    /// For `newtype App a = App (ExceptT String (StateT Int IO) a) deriving
    /// (MonadError String)` this builds the `MonadError String (ExceptT
    /// String (StateT Int IO))` dictionary once and makes each method of
    /// `MonadError String App` select its slot from it. A newtype is
    /// representationally its field, so no wrapping is needed. The wrapped
    /// type needs a concrete head; when its dictionary cannot be built (it
    /// needs a context dictionary), `None`, and the caller falls back to the
    /// other derivations.
    fn derive_newtype_via_wrapped(
        &mut self,
        deriv_ctx: &mut DerivingContext,
        newtype_def: &bhc_hir::NewtypeDef,
        clause: &bhc_hir::DerivingClause,
    ) -> Option<DerivedInstance> {
        let field = match &newtype_def.con.fields {
            bhc_hir::ConFields::Positional(tys) => tys.first()?.clone(),
            bhc_hir::ConFields::Named(fields) => fields.first()?.ty.clone(),
        };
        // A parameterless newtype deriving a user class (`newtype StdGen =
        // StdGen SMGen deriving (RandomGen)` in random): the instance is the
        // field type's, in either IO model (a user class is always
        // dictionary-passed). It was derived empty, and every method raised
        // "No implementation for method".
        if newtype_def.params.is_empty()
            && self.is_user_class(clause.class)
            && !has_type_variables(&field)
            && !clause.args.iter().any(has_type_variables)
        {
            let field = self.expand_type_aliases(&field);
            return self.derive_instance_from_target(deriv_ctx, newtype_def, clause, field, &[]);
        }
        if !bhc_types::io_closure_mode()
            || matches!(
                clause.class.as_str(),
                "Eq" | "Ord"
                    | "Show"
                    | "Read"
                    | "Enum"
                    | "Bounded"
                    | "Ix"
                    | "Generic"
                    | "NFData"
                    | "Foldable"
                    | "Traversable"
            )
        {
            return None;
        }
        // A parameterless newtype over a builtin number (`newtype CBool =
        // CBool Word8 deriving Num`) with dictionary-passed `Num`: the
        // instance is the wrapped number's, or its dictionary was built from
        // the method-less derived instance and `0 :: CBool` raised "No
        // implementation for method 'fromInteger'".
        if newtype_def.params.is_empty()
            && clause.class.as_str() == "Num"
            && crate::dictionary::num_dicts_enabled()
            && (crate::dictionary::builtin_num_type(&field)
                // Over another number with an instance of its own, such as a
                // newtype (`newtype Fd = Fd CInt deriving Num`).
                || (!has_type_variables(&field)
                    && self
                        .class_registry
                        .resolve_instance(clause.class, &self.expand_type_aliases(&field))
                        .is_some()))
        {
            self.class_registry
                .derived_num_newtypes
                .insert(newtype_def.name);
            return self.derive_instance_from_target(deriv_ctx, newtype_def, clause, field, &[]);
        }
        let (last, init) = newtype_def.params.split_last()?;
        let Ty::App(wrapped, arg) = field else {
            return None;
        };
        // `Future s a = Future (Reader s a)`: the instance is `ReaderT`'s.
        let wrapped = Box::new(self.expand_type_aliases(&wrapped));
        // The wrapped type needs a concrete head; variables under it are
        // fine when its instance needs no dictionary for them: pandoc's
        // `Future s` wraps `Reader s` = `ReaderT s Identity`, whose `Monad`
        // dictionary is the same for every `s`. One that does need a context
        // dictionary fails to construct below and falls back.
        if !matches!(arg.as_ref(), Ty::Var(v) if v.id == last.id)
            || !matches!(applied_head(&wrapped), Ty::Con(_))
            || clause.args.iter().any(has_type_variables)
        {
            return None;
        }
        self.derive_instance_from_target(deriv_ctx, newtype_def, clause, *wrapped, init)
    }

    /// `deriving C via V` on a newtype (#35): `C`'s methods at the newtype are
    /// `V`'s, since the newtype and `V` share a representation. Only for a
    /// class over types of kind `*` (`Semigroup`, `Monoid`, `Num`, …): the
    /// instance head is the newtype applied to all its parameters.
    fn derive_newtype_via_type(
        &mut self,
        deriv_ctx: &mut DerivingContext,
        newtype_def: &bhc_hir::NewtypeDef,
        clause: &bhc_hir::DerivingClause,
        via: &Ty,
    ) -> Option<DerivedInstance> {
        if matches!(
            clause.class.as_str(),
            "Functor"
                | "Applicative"
                | "Monad"
                | "Foldable"
                | "Traversable"
                | "Alternative"
                | "MonadPlus"
        ) || has_type_variables(via)
            || clause.args.iter().any(has_type_variables)
        {
            return None;
        }
        let via = self.expand_type_aliases(via);
        self.derive_instance_from_target(deriv_ctx, newtype_def, clause, via, &newtype_def.params)
    }

    /// An instance of `clause`'s class at the newtype whose methods select
    /// from the class's dictionary at `target` (the wrapped type for
    /// `GeneralizedNewtypeDeriving`, the via type for `DerivingVia`).
    /// `head_params` are the newtype parameters the instance head applies.
    fn derive_instance_from_target(
        &mut self,
        deriv_ctx: &mut DerivingContext,
        newtype_def: &bhc_hir::NewtypeDef,
        clause: &bhc_hir::DerivingClause,
        target: Ty,
        head_params: &[TyVar],
    ) -> Option<DerivedInstance> {
        let init = head_params;
        let class_info = self.class_registry.lookup_class(clause.class)?.clone();
        let span = newtype_def.span;
        let mut wrapped_args = clause.args.clone();
        wrapped_args.push(target);
        let dict = self.resolve_dictionary(
            &Constraint::new_multi(clause.class, wrapped_args, span),
            span,
        )?;

        let head = init.iter().fold(
            Ty::Con(TyCon::new(newtype_def.name, Kind::star_to_star())),
            |acc, p| Ty::App(Box::new(acc), Box::new(Ty::Var(p.clone()))),
        );
        // `String` written in the clause is keyed as `[Char]`: the registry
        // retries a `String` occurrence as the list, not the reverse.
        let mut instance_types: Vec<Ty> = clause
            .args
            .iter()
            .map(crate::dictionary::string_as_char_list)
            .collect();
        instance_types.push(head.clone());
        let enc = instance_types
            .iter()
            .map(type_name_for_instance)
            .collect::<Vec<_>>()
            .join("_");

        let dict_var = deriv_ctx
            .named_instance_var(&format!("$gnd_{}_{enc}", clause.class.as_str()), Ty::Error);
        let mut bindings = vec![Bind::NonRec(dict_var.clone(), Box::new(dict))];
        let mut methods = FxHashMap::default();
        let first_method_slot = class_info.superclasses.len();
        for (i, method) in class_info.methods.iter().enumerate() {
            let slot = first_method_slot + i;
            let var = deriv_ctx
                .named_instance_var(&format!("$instance_{}_{enc}", method.as_str()), Ty::Error);
            let selector = Var {
                name: Symbol::intern(&format!("$sel_{slot}")),
                id: VarId::new(slot),
                ty: Ty::Error,
                checked_ty: Ty::Error,
            };
            let selected = core::Expr::App(
                Box::new(core::Expr::Var(selector, span)),
                Box::new(core::Expr::Var(dict_var.clone(), span)),
                span,
            );
            // Eta-expanded to the method's arity (its method-level
            // dictionaries first): an importing module calls the symbol
            // directly with that many arguments, and the interface records
            // the arity from the Core lambdas — a bare selection is recorded
            // as a nullary value and a direct call then reads garbage.
            let value_arity = class_info
                .method_types
                .get(method)
                .map(|scheme| {
                    let mut n = 0;
                    let mut t = &scheme.ty;
                    while let Ty::Fun(_, r) = t {
                        n += 1;
                        t = r.as_ref();
                    }
                    n
                })
                .filter(|n| *n > 0)
                .or_else(|| builtin_class_method_arity(*method))
                .unwrap_or(0);
            let dict_arity = self
                .method_level_dict_constraints(clause.class, *method)
                .map_or(0, |(_, cs)| cs.len());
            let params: Vec<Var> = (0..dict_arity + value_arity)
                .map(|i| self.fresh_var(&format!("eta{i}"), Ty::Error, span))
                .collect();
            let applied = params.iter().fold(selected, |acc, p| {
                core::Expr::App(
                    Box::new(acc),
                    Box::new(core::Expr::Var(p.clone(), span)),
                    span,
                )
            });
            let body = params
                .into_iter()
                .rev()
                .fold(applied, |acc, p| core::Expr::Lam(p, Box::new(acc), span));
            methods.insert(*method, DefId::new(var.id.index()));
            bindings.push(Bind::NonRec(var, Box::new(body)));
        }
        Some(DerivedInstance {
            instance: InstanceInfo {
                class: clause.class,
                instance_types,
                methods,
                superclass_instances: vec![head; first_method_slot],
                assoc_type_impls: FxHashMap::default(),
                instance_constraints: vec![],
            },
            bindings,
        })
    }

    fn try_derive_any_class(
        &self,
        type_name: Symbol,
        params: &[TyVar],
        class_name: Symbol,
        _span: Span,
    ) -> Option<DerivedInstance> {
        if !self.is_user_class(class_name) {
            return None;
        }

        // Build instance type (e.g., `Color` or `Maybe a`)
        let base = Ty::Con(TyCon::new(type_name, Kind::Star));
        let instance_type = if params.is_empty() {
            base
        } else {
            params.iter().fold(base, |acc, param| {
                Ty::App(Box::new(acc), Box::new(Ty::Var(param.clone())))
            })
        };

        let instance = InstanceInfo {
            class: class_name,
            instance_types: vec![instance_type],
            methods: FxHashMap::default(),
            superclass_instances: vec![],
            assoc_type_impls: FxHashMap::default(),
            instance_constraints: vec![],
        };

        Some(DerivedInstance {
            instance,
            bindings: vec![],
        })
    }

    /// Register a type class definition in the class registry.
    fn register_class_def(&mut self, class_def: &bhc_hir::ClassDef) {
        // A default signature's own constraints (DefaultSignatures,
        // BHC-BRIEF-0010): those other than the class's on its parameter.
        for d in &class_def.defaults {
            let Some(sig) = &d.sig else {
                continue;
            };
            // Those the method's own signature carries as well (`RandomGen g`
            // in random's `default randomR :: (RandomGen g, UniformRange a)
            // => …`) are the method-level dictionaries a call passes; taken
            // twice, the instance's dictionary put `UniformRange`'s where
            // `RandomGen`'s goes and `randomR` returned an address.
            let method_own: Vec<&Constraint> = class_def
                .methods
                .iter()
                .find(|m| m.name == d.name)
                .map(|m| m.ty.constraints.iter().collect())
                .unwrap_or_default();
            let own: Vec<Constraint> = sig
                .constraints
                .iter()
                .filter(|c| c.class != class_def.name)
                .filter(|c| {
                    !method_own
                        .iter()
                        .any(|m| m.class == c.class && m.args == c.args)
                })
                .cloned()
                .collect();
            if !own.is_empty() {
                self.class_registry
                    .default_constraints
                    .insert((class_def.name, d.name), own);
            }
        }
        use crate::dictionary::AssocTypeInfo;

        let mut method_types = FxHashMap::default();
        let mut method_names = Vec::new();

        // Collect method signatures
        for method_sig in &class_def.methods {
            method_names.push(method_sig.name);
            method_types.insert(method_sig.name, method_sig.ty.clone());
            // The HIR signature's constraints are the method's OWN (the class
            // constraint is implicit), sharing variables with its type.
            if method_sig
                .ty
                .constraints
                .iter()
                .any(|c| c.class != class_def.name)
            {
                let mut scheme = method_sig.ty.clone();
                scheme.constraints.retain(|c| c.class != class_def.name);
                self.class_registry
                    .method_level
                    .insert((class_def.name, method_sig.name), scheme);
            }
        }

        // Collect default method DefIds
        let mut defaults = FxHashMap::default();
        for default_def in &class_def.defaults {
            defaults.insert(default_def.name, default_def.id);
        }

        // Collect associated type declarations
        let assoc_types: Vec<AssocTypeInfo> = class_def
            .assoc_types
            .iter()
            .map(|assoc| AssocTypeInfo {
                name: assoc.name,
                params: assoc.params.clone(),
                kind: assoc.kind.clone(),
                default: assoc.default.clone(),
            })
            .collect();

        self.class_registry
            .class_params
            .insert(class_def.name, class_def.params.clone());
        if !class_def.fundeps.is_empty() {
            self.class_registry.fundeps.insert(
                class_def.name,
                class_def
                    .fundeps
                    .iter()
                    .map(|d| (d.from.clone(), d.to.clone()))
                    .collect(),
            );
        }

        let class_info = ClassInfo {
            name: class_def.name,
            param_count: class_def.params.len(),
            methods: method_names,
            method_types,
            superclasses: class_def.supers.clone(),
            superclass_params: class_def.super_params.clone(),
            superclass_args: crate::dictionary::superclass_arg_templates(class_def),
            defaults,
            assoc_types,
        };

        self.class_registry.register_class(class_info);
    }

    /// Register a type class instance definition in the class registry.
    fn register_instance_def(&mut self, instance_def: &bhc_hir::InstanceDef) {
        // Collect method implementations
        let mut methods = FxHashMap::default();
        for method_def in &instance_def.methods {
            methods.insert(method_def.name, method_def.id);

            // Register the method implementation as a variable, but only
            // if not already registered (the first pass may have registered
            // it with a $instance_ prefix name for codegen detection).
            if self.lookup_var(method_def.id).is_none() {
                let var = self.named_var(method_def.name, Ty::Error);
                self.register_var(method_def.id, var);
            }
        }
        // A `Show` instance that defines `showsPrec` but not `show` gets
        // GHC's default `show x = showsPrec 0 x ""` (BHC-BRIEF-0006): `print`
        // dispatches to `show`, and found none (an empty line, or an address
        // inside `Just`). The binding is emitted with the instance's methods
        // (`lower_module`); its DefId is derived from `showsPrec`'s.
        if let Some(show_def) = Self::default_show_def(instance_def) {
            let enc = instance_def
                .types
                .iter()
                .map(type_name_for_instance)
                .collect::<Vec<_>>()
                .join("_");
            let var = self.named_var(Symbol::intern(&format!("$instance_show_{enc}")), Ty::Error);
            self.register_var(show_def, var);
            methods.insert(Symbol::intern("show"), show_def);
        }

        // If the class isn't registered — an EXTERNAL class like Data.Default's
        // `Default`, which has no local `class` decl in this module, only this
        // instance — synthesize a minimal class registration from the instance's
        // method names. Without it, `is_class_method`/`is_user_class` don't
        // recognize `def`, so `def :: T` never dispatches by result type and
        // falls through to the unimplemented-external stub (a null value), which
        // then breaks e.g. `def{ field = x }` record updates. Mirrors the
        // synthesis in `register_imported_instances`.
        if self
            .class_registry
            .lookup_class(instance_def.class)
            .is_none()
        {
            let method_names: Vec<Symbol> = instance_def.methods.iter().map(|m| m.name).collect();
            self.class_registry
                .register_class(crate::dictionary::ClassInfo {
                    name: instance_def.class,
                    param_count: instance_def.types.len().max(1),
                    methods: method_names,
                    method_types: FxHashMap::default(),
                    superclasses: Vec::new(),
                    superclass_params: vec![],
                    superclass_args: Vec::new(),
                    defaults: FxHashMap::default(),
                    assoc_types: Vec::new(),
                });
        }

        // Collect associated type implementations
        let mut assoc_type_impls = FxHashMap::default();
        for assoc_impl in &instance_def.assoc_type_impls {
            assoc_type_impls.insert(assoc_impl.name, assoc_impl.rhs.clone());
        }

        // Use all instance types (supports multi-param type classes).
        // Synonym-expanded: `instance Monoid Inlines` (Inlines = Many Inline)
        // must match an occurrence at `Many Inline`; left as written, lookup
        // missed it and the dictionary was silently dropped or fell back to
        // the list instance.
        let instance_types: Vec<Ty> = instance_def
            .types
            .iter()
            .map(|t| self.expand_type_aliases(t))
            .collect();
        let first_type = instance_types.first().cloned().unwrap_or(Ty::Error);

        // For superclass instances, use the CLASS's superclass list (not the
        // instance's constraints, which may be empty).
        //
        // Which instance type satisfies a given superclass comes from the
        // class's recorded parameter mapping: `class Monad m => Stream s m t`
        // says its superclass is about parameter 1, so `instance Stream
        // Sources m Char` must offer `m` — not `Sources`. Falling back to the
        // first type when the mapping is unknown keeps single-parameter
        // classes working exactly as before.
        let superclass_instances = if let Some(class_info) =
            self.class_registry.lookup_class(instance_def.class)
        {
            class_info
                .superclasses
                .iter()
                .enumerate()
                .map(|(i, _)| {
                    if let Some(arg) =
                        crate::dictionary::known_nat_superclass_arg(class_info, i, &instance_types)
                    {
                        return arg;
                    }
                    class_info
                        .superclass_params
                        .get(i)
                        .and_then(|params| params.first())
                        .and_then(|&p| instance_types.get(p))
                        .cloned()
                        .unwrap_or_else(|| first_type.clone())
                })
                .collect()
        } else {
            // Builtin class not in registry — fall back to instance constraints
            instance_def
                .constraints
                .iter()
                .map(|_| first_type.clone())
                .collect()
        };

        let instance_info = InstanceInfo {
            class: instance_def.class,
            instance_types,
            methods,
            superclass_instances,
            assoc_type_impls,
            instance_constraints: instance_def.constraints.clone(),
        };

        self.class_registry.register_instance(instance_info);
    }

    /// Select a `MonadTrans` method — in practice `lift` — from the instance
    /// for the transformer this occurrence lifts INTO, matched by head
    /// constructor.
    ///
    /// `lift` is otherwise lowered from the ambient transformer layer, and a
    /// user transformer is not one of those layers: a `ParsecT` action falls
    /// back to `TransformerLayer::IO`, where lift is IDENTITY. So `lift
    /// getCommonState` inside a parser yields the bare action and parsec's
    /// bind then runs THAT as a parser. parsec's own
    /// `$instance_lift_ParsecT` was compiled and present the whole time;
    /// nothing ever reached it.
    ///
    /// The transformer comes from the OCCURRENCE's own type — `m a -> ParsecT
    /// s u m a` — because an inline parser passed as an argument has no
    /// binding of its own to ask, and the enclosing one returns in the
    /// CALLER's monad. Matching on the head is what makes this work where
    /// `select_method_by_result_type` cannot: `MonadTrans`'s instance head is
    /// a constructor applied to its own variables, so the occurrence type is
    /// never fully concrete.
    ///
    /// The builtin transformers are deliberately left alone — their `lift` has
    /// a codegen fast path that knows each layer's representation.
    pub(crate) fn select_monad_trans_method(
        &mut self,
        method: Symbol,
        span: Span,
    ) -> Option<core::Expr> {
        fn head_con(ty: &Ty) -> Option<&bhc_types::TyCon> {
            match ty {
                Ty::Con(tc) => Some(tc),
                Ty::App(f, _) => head_con(f),
                _ => None,
            }
        }
        fn result_of(t: &Ty) -> &Ty {
            match t {
                Ty::Fun(_, r) => result_of(r),
                other => other,
            }
        }
        let occ = self
            .resolved_expr_ty_opt(span)
            .or_else(|| self.expr_ty_opt(span));
        let head = occ
            .as_ref()
            .and_then(|t| head_con(result_of(t)))
            .map(|c| c.name)
            .or_else(|| {
                self.current_binding_sig()
                    .and_then(|s| head_con(result_of(s)))
                    .map(|c| c.name)
            })
            // An instance method's own type is the CLASS's generic one, whose
            // head is a variable, and typeck records nothing for a `lift` in
            // that position. The enclosing instance says which transformer:
            // pandoc writes `getCommonState = lift getCommonState` in
            // `instance PandocMonad m => PandocMonad (ParsecT s st m)`, and
            // without this the `lift` stayed a builtin at the ambient layer —
            // where it is the identity — so every parser that asked for the
            // common state ran a PandocIO action instead.
            .or_else(|| {
                self.current_instance_type()
                    .and_then(head_con)
                    .map(|c| c.name)
            })
            // A multi-parameter class names the transformer in a later
            // parameter: `instance MonadState s m => MonadState s (CatchT m)`
            // (exceptions' `get = lift get`). Take the first instance type
            // whose head has a `MonadTrans` instance.
            .or_else(|| {
                let instances = self
                    .class_registry
                    .instances
                    .get(&Symbol::intern("MonadTrans"))?;
                self.current_instance_types
                    .iter()
                    .filter_map(|t| head_con(t).map(|c| c.name))
                    .find(|name| {
                        instances.iter().any(|i| {
                            i.instance_types
                                .first()
                                .and_then(head_con)
                                .is_some_and(|c| c.name == *name)
                        })
                    })
            })?;
        if head.as_str() == "IO"
            || (!bhc_types::io_closure_mode()
                && matches!(head.as_str(), "StateT" | "ReaderT" | "ExceptT" | "WriterT"))
        {
            return None;
        }
        let instances = self
            .class_registry
            .instances
            .get(&Symbol::intern("MonadTrans"))?;
        let inst = instances.iter().find(|i| {
            i.instance_types
                .first()
                .and_then(head_con)
                .is_some_and(|c| c.name == head)
        })?;
        let def_id = inst.methods.get(&method).copied()?;
        // An instance imported from a module of the same whole-program build
        // may have no var registered under its method's DefId; its symbol is
        // still `$instance_{method}_{head}`.
        let var = self.lookup_var(def_id).cloned().or_else(|| {
            let head_ty = inst.instance_types.first()?;
            Some(Var {
                name: Symbol::intern(&format!(
                    "$instance_{}_{}",
                    method.as_str(),
                    type_name_for_instance(head_ty)
                )),
                id: VarId::new(def_id.index()),
                ty: Ty::Error,
                checked_ty: Ty::Error,
            })
        })?;
        let lifted = core::Expr::Var(var, span);
        // Under the closure IO model `lift`'s `Monad m` is an ordinary
        // method-level dictionary, supplied by `lower_app_with_method_level`.
        if method.as_str() != "lift" || bhc_types::io_closure_mode() {
            return Some(lifted);
        }
        // `lift :: Monad m => m a -> t m a` carries its own `Monad m`, and a
        // user instance's `lift` is compiled taking it first (see the
        // instance lowering): parsec's `lift amb = ParsecT $ \s … -> do a <-
        // amb; …` binds in the INNER monad, and with no dictionary that bind
        // was the builtin, which guessed a layer and ran a PandocIO action
        // as something else. The inner monad is the transformer's last
        // argument in the occurrence's result type `t m a`.
        fn inner_monad(t: &Ty) -> Option<Ty> {
            match t {
                Ty::App(tm, _) => match tm.as_ref() {
                    Ty::App(_, m) => Some(m.as_ref().clone()),
                    _ => None,
                },
                _ => None,
            }
        }
        let m = occ
            .as_ref()
            .and_then(|t| inner_monad(result_of(t)))
            .unwrap_or_else(|| Ty::Var(bhc_types::TyVar::new_star(u32::MAX - 7)));
        let monad = Symbol::intern("Monad");
        let constraint = Constraint::new(monad, m.clone(), span);
        let dict = self
            .resolve_dictionary(&constraint, span)
            .or_else(|| {
                self.lookup_dict(monad)
                    .map(|v| core::Expr::Var(v.clone(), span))
            })
            .unwrap_or_else(|| null_dict_placeholder(monad, &[m], span));
        Some(core::Expr::App(Box::new(lifted), Box::new(dict), span))
    }

    /// Resolve a class-method reference by the RESULT type recorded for its
    /// use site. Nullary/result-position methods (`def :: Default a => a`)
    /// have no argument to drive specialization and no dictionary in scope;
    /// the type checker's span-keyed `expr_types` carries the resolved type
    /// (`WriterOptions` at `writeHtml5String def doc`), which picks the
    /// instance directly. Only fires when that type is fully concrete —
    /// a type variable would unify-match an arbitrary instance.
    /// Fill the bare-variable parameters of a multi-parameter constraint from
    /// the one instance its other parameters select — what a functional
    /// dependency does. `put` at `MonadState ?s (StateT Int m)` is answered by
    /// `MonadState s (StateT s m)`, so `?s` is `Int`; matched as it stands,
    /// the instance would bind `s` to both `?s` and `Int` and fail. The type
    /// checker improves the constraint, but the occurrence's recorded type can
    /// still carry the variable.
    fn improve_by_unique_instance(&self, class_name: Symbol, types: Vec<Ty>) -> Vec<Ty> {
        if !bhc_types::io_closure_mode() || !types.iter().any(|t| matches!(t, Ty::Var(_))) {
            return types;
        }
        let Some(instances) = self.class_registry.instances.get(&class_name) else {
            return types;
        };
        let fixed: Vec<usize> = (0..types.len())
            .filter(|&i| !matches!(types[i], Ty::Var(_)))
            .collect();
        // Only in the direction the class's dependencies allow: `MonadError
        // e m | m -> e` fills `e` from `m`, never `m` from `e` (which picked
        // a newtype's own instance for `throwError` at a StateT over it).
        let determined = self.class_registry.determined_positions(class_name, &fixed);
        if determined.as_ref().is_some_and(|d| {
            (0..types.len()).any(|i| matches!(types[i], Ty::Var(_)) && !d.contains(&i))
        }) {
            return types;
        }
        let mut found: Option<(&crate::dictionary::InstanceInfo, bhc_types::Subst)> = None;
        for inst in instances {
            if inst.instance_types.len() != types.len() {
                continue;
            }
            let pats: Vec<Ty> = fixed
                .iter()
                .map(|&i| inst.instance_types[i].clone())
                .collect();
            let targets: Vec<Ty> = fixed.iter().map(|&i| types[i].clone()).collect();
            if let Some(subst) = bhc_types::types_match_multi(&pats, &targets) {
                // The same instance can be registered more than once (from
                // each interface that brings it in, with fresh variables);
                // only a DIFFERENT head is ambiguous.
                if let Some((prev, _)) = &found {
                    let enc = |tys: &[Ty]| -> Vec<String> {
                        tys.iter().map(type_name_for_instance).collect()
                    };
                    if enc(&prev.instance_types) != enc(&inst.instance_types) {
                        return types;
                    }
                    continue;
                }
                found = Some((inst, subst));
            }
        }
        let Some((inst, subst)) = found else {
            return types;
        };
        types
            .iter()
            .zip(&inst.instance_types)
            .map(|(t, pat)| match t {
                Ty::Var(_) => subst.apply(pat),
                other => other.clone(),
            })
            .collect()
    }

    pub(crate) fn select_method_by_result_type(
        &mut self,
        class_name: Symbol,
        method: Symbol,
        method_def_id: DefId,
        span: Span,
    ) -> Option<bhc_core::Expr> {
        fn ty_is_concrete(ty: &Ty) -> bool {
            match ty {
                Ty::Var(_) | Ty::Error => false,
                Ty::Con(_) | Ty::Prim(_) => true,
                Ty::App(f, a) => ty_is_concrete(f) && ty_is_concrete(a),
                Ty::Fun(a, b) => ty_is_concrete(a) && ty_is_concrete(b),
                Ty::List(t) => ty_is_concrete(t),
                Ty::Tuple(ts) => ts.iter().all(ty_is_concrete),
                _ => false,
            }
        }
        let dbg = crate::expr::dispatch_dbg();
        // A multi-parameter class selects its instance by ALL parameters:
        // `getx :: m s` of `class MonadSt s m | m -> s` used at `StT Int IO
        // Int` is `MonadSt Int (StT Int IO)`. The single-parameter paths below
        // read only the first parameter and looked for `MonadSt Int`.
        //
        // A parameter typeck left unresolved is fine when another one selects
        // the instance (a functional dependency `m -> s`): the first `getx` of
        // `getx >>= \_ -> getx` discards its state, so `s` stays a variable
        // while `m` is the concrete stack. Instance matching binds it.
        if self.class_param_count(class_name) > 1 {
            let types = self
                .class_params_from_occurrence_any(class_name, method_def_id, span)
                .filter(|tys| tys.iter().any(crate::expr::has_concrete_head))?;
            if dbg {
                eprintln!("[dispatch] {method}: multi-param instance types = {types:?}");
            }
            let types = self.improve_by_unique_instance(class_name, types);
            if !self.params_pinned_by_fundeps(class_name, &types) {
                return None;
            }
            return self.resolve_method_at_concrete_types(method, class_name, &types, span);
        }
        // Prefer the fully-substituted resolved channel: the single-pass
        // `expr_types` map can leave nested variables unsubstituted
        // (`getB`'s occurrence read as `(t -> t') -> t''`), and dispatch on
        // an unresolved type silently fails to the stub path.
        let ty = match self
            .resolved_expr_ty_opt(span)
            .or_else(|| self.expr_ty_opt(span))
        {
            Some(t) => t,
            None => {
                if dbg {
                    eprintln!("[dispatch] {method}: no expr type at {span:?}");
                }
                return None;
            }
        };
        // Instances are keyed by the type they are declared at, so a synonym
        // in the occurrence must be expanded first: blaze's `!` at `Html ->
        // Html` found no `Attributable (MarkupM () -> MarkupM ())`, and the
        // fallback read the instance off the last argument instead (`section
        // ! a ! b $ x` took the instance for markup and called the result).
        let ty = self.expand_type_aliases(&ty);
        if dbg {
            eprintln!("[dispatch] {method}: occ ty = {ty:?}");
        }
        // Direct: for nullary/def-like methods the recorded type IS the
        // class parameter's instantiation. Not for a builtin-class method that
        // TAKES arguments: there the recorded type is the method's own function
        // type, and `<>` used as a value (`app2 (<>) x y`, `foldr (<>)`,
        // `liftA2 (<>)`) resolved `Semigroup ([Inline] -> [Inline] -> [Inline])`
        // — which the permissive pass answered with a method-less instance, so
        // the value passed around was `error "No implementation for method"`.
        // User classes keep the rule: a function-headed instance is legitimate
        // there (`instance Attributable (Html -> Html)`).
        let takes_args = builtin_class_method_arity(method).is_some_and(|n| n > 0);
        // Nor when the class parameter is a type CONSTRUCTOR applied in the
        // method's type (`getCommonState :: m CommonState`): the recorded
        // `PandocIO CommonState` is then not the parameter, and the generic
        // `instance … => PandocMonad (t m)` matched it as `t := PandocIO, m :=
        // CommonState`. The scheme match below reads `m := PandocIO`.
        let param_applied = self.class_param_applied_in_method(class_name, method);
        // An imported class carries only arrow skeletons, so also try the
        // application's HEAD first: for a monad-like class that is the
        // parameter, and for a value class (`Monoid (Map k v)`) the bare head
        // has no instance and the full type below still answers.
        if let Ty::App(head, _) = &ty {
            if ty_is_concrete(head) && !matches!(ty, Ty::Fun(..)) && !takes_args {
                if let Some(expr) = self.method_at_instance_type(class_name, method, head, span) {
                    return Some(expr);
                }
            }
        }
        if ty_is_concrete(&ty) && !param_applied && !(takes_args && matches!(ty, Ty::Fun(..))) {
            if let Some(expr) = self.method_at_instance_type(class_name, method, &ty, span) {
                return Some(expr);
            }
        }
        // Scheme-match: for methods whose class parameter appears in neither
        // an argument nor the result head (`getOption :: (ReaderOptions -> b)
        // -> ParsecT s st m b`), the recorded type is the full OCCURRENCE
        // type. Match the method's declared scheme against it and read the
        // class param's instantiation off the implicit class constraint
        // (`st := ParserState`), then resolve the instance at that type.
        let scheme = match self.lookup_scheme(method_def_id) {
            Some(s) => s.clone(),
            None => {
                if dbg {
                    eprintln!("[dispatch] {method}: no scheme for {method_def_id:?}");
                }
                return None;
            }
        };
        if dbg {
            eprintln!(
                "[dispatch] {method}: scheme ty = {:?}, constraints = {:?}",
                scheme.ty, scheme.constraints
            );
        }
        // A method's scheme as typeck stores it for its DefId has the class
        // constraint cleared (`register_class` keeps only the shape) and its
        // variables renamed, so nothing in it marks the class parameter. The
        // class registry's own method type is written in the class's
        // parameter variables; match that instead.
        let (scheme, constraint_arg) = match scheme
            .constraints
            .iter()
            .find(|c| c.class == class_name)
            .and_then(|c| c.args.first())
            .cloned()
        {
            Some(arg) => (scheme, arg),
            None => {
                let param = self
                    .class_registry
                    .class_params
                    .get(&class_name)
                    .and_then(|ps| ps.first())
                    .cloned()?;
                let declared = self
                    .class_registry
                    .lookup_class(class_name)?
                    .method_types
                    .get(&method)?
                    .clone();
                (declared, Ty::Var(param))
            }
        };
        // `types_match` is all-or-nothing, and typeck routinely records an
        // occurrence only partially resolved: the nullary `tag :: m Int` used
        // at `MyM` comes back as `MyM ?594`, whose element position defeats the
        // match even though the class parameter — the only part that selects an
        // instance — is pinned to `MyM`. Rejecting that dropped the method to
        // the stub path and aborted at runtime. Fall back to the lenient
        // one-way matcher, which records what it can and ignores positions it
        // cannot align; the concreteness check on `inst_ty` just below is what
        // actually gates dispatch.
        let subst = bhc_types::types_match(&scheme.ty, &ty).unwrap_or_else(|| {
            if dbg {
                eprintln!("[dispatch] {method}: types_match failed, trying lenient match");
            }
            let mut s = bhc_types::Subst::new();
            crate::expr::match_ty(&scheme.ty, &ty, &mut s);
            s
        });
        let inst_ty = subst.apply(&constraint_arg);
        if dbg {
            eprintln!("[dispatch] {method}: inst_ty = {inst_ty:?}");
        }
        // A TRANSFORMER instance is named by its head: `instance PandocMonad m
        // => PandocMonad (ParsecT s st m)` is selected by `ParsecT` alone, and
        // its arguments are variables by construction. Requiring every
        // argument concrete rejected `ParsecT Sources ParserState ?m`, so
        // pandoc's `getCommonState` inside a parser fell back to the
        // dictionary for the ENCLOSING monad and handed the parser an
        // ExceptT-over-StateT action to run. The instance match below is what
        // actually gates dispatch; a variable-HEADED type still cannot select.
        if !ty_is_concrete(&inst_ty) && !head_is_concrete_with_instance(self, class_name, &inst_ty)
        {
            return None;
        }
        self.method_at_instance_type(class_name, method, &inst_ty, span)
    }

    /// Whether `class_name`'s first parameter occurs APPLIED to an argument in
    /// the declared type of `method` (`m a` in a monad-like class).
    fn class_param_applied_in_method(&self, class_name: Symbol, method: Symbol) -> bool {
        fn applied(ty: &Ty, id: u32) -> bool {
            match ty {
                Ty::App(f, a) => {
                    matches!(f.as_ref(), Ty::Var(v) if v.id == id)
                        || applied(f, id)
                        || applied(a, id)
                }
                Ty::Fun(a, b) => applied(a, id) || applied(b, id),
                Ty::List(t) => applied(t, id),
                Ty::Tuple(ts) => ts.iter().any(|t| applied(t, id)),
                _ => false,
            }
        }
        let Some(param) = self
            .class_registry
            .class_params
            .get(&class_name)
            .and_then(|ps| ps.first())
        else {
            return false;
        };
        self.class_registry
            .lookup_class(class_name)
            .and_then(|c| c.method_types.get(&method))
            .is_some_and(|scheme| applied(&scheme.ty, param.id))
    }

    /// Whether the concrete parameters of a multi-parameter class use pin the
    /// rest, so an instance can be chosen soundly: either the class's
    /// functional dependencies determine every variable position from the
    /// concrete ones, or exactly ONE instance matches the concrete ones.
    /// `MonadError [PandocError, ?m]` is neither (`m -> e`, not `e -> m`, and
    /// every StateT/ExceptT/newtype instance matches `e = PandocError`):
    /// resolving it took `PandocIO`'s instance inside a function polymorphic
    /// in its monad. `Stream [[Char], ?m, ?t]` matches only `Stream [tok] m
    /// tok`, which stays generic in `m`.
    pub(crate) fn params_pinned_by_fundeps(&self, class_name: Symbol, types: &[Ty]) -> bool {
        let fixed: Vec<usize> = (0..types.len())
            .filter(|&i| !matches!(types[i], Ty::Var(_)))
            .collect();
        if fixed.len() == types.len() {
            return true;
        }
        self.completion_allowed(class_name, &fixed, types)
    }

    /// Whether completing the parameters of `class_name` at positions other
    /// than `known` (whose types are `types[i]` for `i` in `known`) is sound:
    /// the class's dependencies determine them, or a single instance matches
    /// the known positions. With no recorded dependencies and no instances,
    /// `true` (the previous behaviour).
    pub(crate) fn completion_allowed(
        &self,
        class_name: Symbol,
        known: &[usize],
        types: &[Ty],
    ) -> bool {
        let count = self.class_param_count(class_name);
        if let Some(determined) = self.class_registry.determined_positions(class_name, known) {
            if (0..count).all(|i| known.contains(&i) || determined.contains(&i)) {
                return true;
            }
        }
        let Some(instances) = self.class_registry.instances.get(&class_name) else {
            return true;
        };
        let pats_of = |inst: &crate::dictionary::InstanceInfo| -> Option<Vec<Ty>> {
            known
                .iter()
                .map(|&i| inst.instance_types.get(i).cloned())
                .collect()
        };
        let targets: Vec<Ty> = known
            .iter()
            .filter_map(|&i| types.get(i).cloned())
            .collect();
        let mut seen: Vec<Vec<String>> = Vec::new();
        for inst in instances {
            let Some(pats) = pats_of(inst) else { continue };
            if bhc_types::types_match_multi(&pats, &targets).is_none() {
                continue;
            }
            let enc: Vec<String> = inst
                .instance_types
                .iter()
                .map(type_name_for_instance)
                .collect();
            if !seen.contains(&enc) {
                seen.push(enc);
            }
        }
        seen.len() <= 1
    }

    /// Every class parameter of a MULTI-parameter class at one use of its
    /// method, read by matching the method's declared scheme against the
    /// occurrence type typeck recorded at `span`. `query getLevel bs` in
    /// pandoc (`Walkable a b`, `query :: Monoid c => (a -> c) -> b -> c`) pins
    /// `a := Block` from INSIDE the first argument's type and `b := [Block]`
    /// from the second — the argument types themselves (`Block -> Min Int`,
    /// `[Block]`) are not the class parameters. `None` unless every parameter
    /// has a concrete head.
    pub(crate) fn class_params_from_occurrence(
        &self,
        class_name: Symbol,
        method_def_id: DefId,
        span: Span,
    ) -> Option<Vec<Ty>> {
        self.class_params_from_occurrence_any(class_name, method_def_id, span)
            .filter(|tys| tys.iter().all(crate::expr::has_concrete_head))
    }

    /// [`class_params_from_occurrence`](Self::class_params_from_occurrence)
    /// without the concreteness requirement: parameters may still be
    /// variables (the enclosing binding's own `a`).
    pub(crate) fn class_params_from_occurrence_any(
        &self,
        class_name: Symbol,
        method_def_id: DefId,
        span: Span,
    ) -> Option<Vec<Ty>> {
        let occ = self.expand_type_aliases(&self.resolved_expr_ty_opt(span)?);
        // The method's scheme carries the class constraint naming the
        // parameters. A method WITH a class default can be recorded without
        // it (the default's own binding); then read the parameters off the
        // class declaration: its declared method type is written in them.
        let from_scheme = self.lookup_scheme(method_def_id).and_then(|scheme| {
            let params = scheme
                .constraints
                .iter()
                .find(|c| c.class == class_name)?
                .args
                .clone();
            Some((scheme.ty.clone(), params))
        });
        let (method_ty, params) = match from_scheme {
            Some(found) => found,
            None => {
                let method = self.lookup_var(method_def_id)?.name;
                let bare = Symbol::intern(method.as_str().rsplit('.').next().unwrap_or(""));
                let declared = self
                    .class_registry
                    .lookup_class(class_name)?
                    .method_types
                    .get(&bare)?
                    .ty
                    .clone();
                let params: Vec<Ty> = self
                    .class_registry
                    .class_params
                    .get(&class_name)?
                    .iter()
                    .map(|v| Ty::Var(v.clone()))
                    .collect();
                (declared, params)
            }
        };
        let subst = bhc_types::types_match(&method_ty, &occ).unwrap_or_else(|| {
            let mut s = bhc_types::Subst::new();
            crate::expr::match_ty(&method_ty, &occ, &mut s);
            s
        });
        let tys: Vec<Ty> = params
            .iter()
            .map(|p| self.expand_type_aliases(&subst.apply(p)))
            .collect();
        if crate::expr::dispatch_dbg() {
            eprintln!("[dispatch-multi] {class_name}: occ={occ:?} params={tys:?}");
        }
        Some(tys)
    }

    /// Resolve `method` of `class_name` at a concrete instance type: prefer
    /// the instance's own implementation var; otherwise construct the
    /// dictionary (which applies class DEFAULTS to a partial dict) and
    /// select the method from it.
    /// A value-class method (`mempty`, `<>`, …) at a NEWTYPE, taken from the
    /// newtype's representation: newtypes are erased, so `deriving (Semigroup,
    /// Monoid)` on `newtype Translations = Translations (Map Term Text)` IS
    /// `Map`'s instance. Without this, `mempty :: Translations` found no
    /// method and stayed the bare builtin, which `Map.lookup` then walked as a
    /// map — pandoc's `translateTerm` crashed on its first lookup.
    pub(crate) fn value_method_at_newtype_rep(
        &mut self,
        class_name: Symbol,
        method: Symbol,
        span: Span,
    ) -> Option<bhc_core::Expr> {
        fn result_of(t: &Ty) -> &Ty {
            match t {
                Ty::Fun(_, r) => result_of(r),
                other => other,
            }
        }
        let occ = self
            .resolved_expr_ty_opt(span)
            .or_else(|| self.expr_ty_opt(span))?;
        let mut head = result_of(&occ);
        while let Ty::App(f, _) = head {
            head = f;
        }
        let Ty::Con(tc) = head else {
            return None;
        };
        let con_name = self
            .constructor_map
            .values()
            .find(|c| c.is_newtype && c.type_name == tc.name)
            .map(|c| c.name)?;
        let rep = match self.constructor_field_types(con_name)?.as_slice() {
            [rep] => rep.clone(),
            _ => return None,
        };
        self.method_at_instance_type(class_name, method, &rep, span)
    }

    fn method_at_instance_type(
        &mut self,
        class_name: Symbol,
        method: Symbol,
        inst_ty: &Ty,
        span: Span,
    ) -> Option<bhc_core::Expr> {
        let (own_method, own_constraints) = {
            let (instance, subst) = self.class_registry.resolve_instance(class_name, inst_ty)?;
            let cs: Vec<Constraint> = instance
                .instance_constraints
                .iter()
                .filter(|c| {
                    self.class_registry
                        .instance_context_needs_dict_param(class_name, c.class)
                })
                .map(|c| {
                    Constraint::new_multi(
                        c.class,
                        c.args.iter().map(|a| subst.apply(a)).collect(),
                        span,
                    )
                })
                .collect();
            (instance.methods.get(&method).copied(), cs)
        };
        if let Some(def_id) = own_method {
            let var = self.lookup_var(def_id)?.clone();
            let mut result = bhc_core::Expr::Var(var, span);
            // A CONSTRAINED instance compiles each of its methods behind one
            // lambda per constraint: `instance (Semigroup a, Monoid a) =>
            // Monoid (Future s a)` makes `$instance_mempty_Future_v_v` a
            // two-dictionary function. Selecting it bare handed `runF` a
            // closure where pandoc's `block` expected a `Future`, and every
            // block it parsed jumped through it. A slot is never skipped —
            // one that cannot be resolved gets a null placeholder, the same
            // way dictionary CONSTRUCTION treats it.
            for c in own_constraints {
                // The instance head names the type through whatever synonym the
                // use site wrote — `Blocks` is `Many Block`, and no instance
                // matches the synonym.
                let c = Constraint::new_multi(
                    c.class,
                    c.args.iter().map(|a| self.expand_type_aliases(a)).collect(),
                    span,
                );
                let dict = self
                    .resolve_dictionary(&c, span)
                    .unwrap_or_else(|| null_dict_placeholder(c.class, &c.args, span));
                result = bhc_core::Expr::App(Box::new(result), Box::new(dict), span);
            }
            return Some(result);
        }
        // Instance omits the method (class default): go through dictionary
        // construction, which fills the slot by applying the default fn to a
        // partial dict.
        self.resolve_method_at_concrete_type(method, class_name, inst_ty, span)
    }

    /// Register classes and instances loaded from module interfaces so
    /// class-method calls on concrete types specialize to
    /// `$instance_{method}_{TypeEnc}` variables — codegen resolves those
    /// names against module-qualified externs (e.g. `toSources` on Text in
    /// a dependent of Text.Pandoc.Sources dispatches to the extern
    /// `Text.Pandoc.Sources.$instance_toSources_Text` instead of a stub).
    /// Synthetic DefIds start far above real HIR DefIds.
    #[allow(clippy::type_complexity)]
    pub fn register_imported_instances(
        &mut self,
        classes: &[(
            Symbol,
            Vec<Symbol>,
            Vec<Symbol>,
            Vec<Symbol>,
            Vec<(Symbol, usize)>,
            usize,
            Vec<Vec<usize>>,
            Vec<(Symbol, Scheme)>,
        )],
        instances: &[(Symbol, Vec<Ty>, Vec<Symbol>, Vec<Constraint>)],
    ) {
        let mut next_default_id: usize = 800_000;
        for (
            class_name,
            method_names,
            superclass_names,
            defaulted_names,
            method_arities,
            param_count,
            superclass_param_indices,
            method_level,
        ) in classes
        {
            if self.class_registry.lookup_class(*class_name).is_some() {
                continue; // local declaration wins
            }
            for (method, scheme) in method_level {
                self.class_registry
                    .method_level
                    .insert((*class_name, *method), scheme.clone());
            }
            // Class-body defaults: the defining module exports the default
            // as a top-level dict-taking fn named after the method; register
            // a var with that bare name so codegen resolves it against the
            // module-qualified extern from `interface_symbols`
            // (`Text.Pandoc.Parsing.Capabilities.getOption`). Dictionary
            // construction then applies it to the partial dict when an
            // instance omits the method — the cross-module analogue of the
            // same-module `construct_dictionary` defaults path.
            let mut defaults = FxHashMap::default();
            for method in defaulted_names {
                let def_id = DefId::new(next_default_id);
                next_default_id += 1;
                // A default named like a codegen builtin is the module-
                // qualified extern (`Data.Bifunctor.first`), else the builtin.
                let core = self
                    .default_core_names
                    .get(&(*class_name, *method))
                    .copied()
                    .unwrap_or(*method);
                let var = self.named_var(core, Ty::Error);
                self.register_var(def_id, var);
                defaults.insert(*method, def_id);
            }
            // Arrow-skeleton method types: only the ARROW COUNT of the
            // declared method type survives the interface (as `(name, n)`
            // pairs); rebuild `Fun(Error, … Error)` chains so consumers that
            // need the arity (`eta_expand_point_free_method`) can count
            // arrows the same way as for locally-declared classes.
            let mut method_types = FxHashMap::default();
            for (mname, arrows) in method_arities {
                let mut t = Ty::Error;
                for _ in 0..*arrows {
                    t = Ty::Fun(Box::new(Ty::Error), Box::new(t));
                }
                method_types.insert(*mname, bhc_types::Scheme::mono(t));
            }
            self.class_registry
                .register_class(crate::dictionary::ClassInfo {
                    name: *class_name,
                    // The REAL parameter count from the interface: the
                    // superclass-selection guard keys on it, and hardcoding 1
                    // let dispatch walk through a multi-param class's
                    // deliberately-null superclass slot (Stream's Monad).
                    param_count: (*param_count).max(1),
                    methods: method_names.clone(),
                    method_types,
                    // Carry the class's superclasses: `select_method` places
                    // methods after `superclasses.len()` slots, so an importing
                    // module must agree with the defining module on the count
                    // or it selects the wrong dictionary field.
                    superclasses: superclass_names.clone(),
                    superclass_params: superclass_param_indices.clone(),
                    superclass_args: crate::imported_superclass_args(*class_name),
                    defaults,
                    assoc_types: Vec::new(),
                });
        }

        let mut next_id: usize = 900_000;
        for (class, types, method_names, constraints) in instances {
            // Remember that this instance came from an interface, so a method
            // use site can tell itself apart from the instance's own module.
            if let Some(head) = types.first().and_then(head_type_con_name) {
                self.imported_instance_heads.insert((*class, head));
            }
            // Externally-defined class (Default): no interface declares it,
            // so synthesize a minimal registration from the instance's own
            // method list — otherwise `def` isn't recognized as a class
            // method and never specializes.
            if self.class_registry.lookup_class(*class).is_none() {
                self.class_registry
                    .register_class(crate::dictionary::ClassInfo {
                        name: *class,
                        param_count: 1,
                        methods: method_names.clone(),
                        method_types: FxHashMap::default(),
                        superclasses: Vec::new(),
                        superclass_params: vec![],
                        superclass_args: Vec::new(),
                        defaults: FxHashMap::default(),
                        assoc_types: Vec::new(),
                    });
            }
            let inst_type_name = if types.is_empty() {
                "Unknown".to_string()
            } else {
                types
                    .iter()
                    .map(type_name_for_instance)
                    .collect::<Vec<_>>()
                    .join("_")
            };
            let mut methods = FxHashMap::default();
            for method in method_names {
                let def_id = DefId::new(next_id);
                next_id += 1;
                let instance_name =
                    Symbol::intern(&format!("$instance_{}_{}", method, inst_type_name));
                let var = self.named_var(instance_name, Ty::Error);
                self.register_var(def_id, var);
                methods.insert(*method, def_id);
            }
            // Superclass instances are at the same type (single-param classes:
            // `Monad N` needs `Applicative N`, which needs `Functor N`). Without
            // these, dictionary construction for an imported `Applicative`/`Monad`
            // instance fails on the superclass slot (construct_dictionary reads
            // `superclass_instances.get(i)?`) and `pure`/`>>=` never dispatch —
            // the cross-module analogue of the same-type superclass wiring the
            // derivers set locally.
            // Matching uses synonym-expanded heads (see register_instance_def);
            // the method symbols above keep the spelling the defining module
            // used.
            let types: Vec<Ty> = types.iter().map(|t| self.expand_type_aliases(t)).collect();
            // A multi-parameter class's superclass is at the parameter it is
            // applied to: `class Monad m => MonadState s m` needs `Monad` at
            // the instance's SECOND type (`StateT s m`), not its first (`s`).
            let superclass_instances: Vec<Ty> =
                match (types.first(), self.class_registry.lookup_class(*class)) {
                    (Some(first), Some(cls)) => (0..cls.superclasses.len())
                        .map(|i| {
                            if let Some(arg) =
                                crate::dictionary::known_nat_superclass_arg(cls, i, &types)
                            {
                                return arg;
                            }
                            match cls.superclass_params.get(i).map(Vec::as_slice) {
                                Some(&[j]) => types.get(j).unwrap_or(first).clone(),
                                _ => first.clone(),
                            }
                        })
                        .collect(),
                    _ => Vec::new(),
                };
            self.class_registry
                .register_instance(crate::dictionary::InstanceInfo {
                    class: *class,
                    instance_types: types.clone(),
                    methods,
                    superclass_instances,
                    assoc_type_impls: FxHashMap::default(),
                    // An instance's OWN constraints give its methods a
                    // dictionary parameter each. Dropping them here (as this
                    // did, unconditionally) left consumers building the
                    // dictionary with a BARE method while the defining module
                    // had compiled it expecting the dictionary — parsec's
                    // `instance Monad m => Stream [tok] m tok` then had
                    // `tokenPrimEx` apply the stream into `uncons`'s dictionary
                    // slot and every token read failed.
                    instance_constraints: constraints.clone(),
                });
        }
    }

    /// Register a local `data` declaration's constructors (vars, field
    /// selectors, tags). Called for every data declaration BEFORE any value is
    /// lowered: a value above its type's declaration (pandoc's HTML writer
    /// matches `TablePart` in `tablePartToHtml`, declared further down) was
    /// lowered with no constructor info, so its `case` switched on made-up
    /// tags and matched nothing.
    fn register_data_constructors(&mut self, data_def: &bhc_hir::DataDef) {
        // Register data constructors with their metadata
        // The tag is the 0-based position in the constructor list
        for (tag, con) in data_def.cons.iter().enumerate() {
            let var = self.named_var(con.name, Ty::Error);
            self.register_var(con.id, var);

            // Calculate arity and field names based on field type
            let (arity, field_names) = match &con.fields {
                bhc_hir::ConFields::Positional(fields) => (fields.len() as u32, vec![]),
                bhc_hir::ConFields::Named(fields) => {
                    // Register field selector functions
                    for field in fields {
                        // The accessor is emitted as a separate value
                        // binding (id == field.id) and its var is
                        // already registered by the pre-pass over all
                        // items. Do NOT overwrite it with a fresh var
                        // here: a value that forward-references the
                        // accessor (a field used above its `data`
                        // declaration, e.g. Text.Parsec's
                        // `unknownError s = … statePos s` above
                        // `data State`) is lowered before this Data
                        // item and would then reference the pre-pass
                        // var while the accessor binding uses the
                        // fresh one — an undeclared, stubbed selector.
                        if self.lookup_var(field.id).is_none() {
                            let selector_var = self.named_var(field.name, Ty::Error);
                            self.register_var(field.id, selector_var);
                        }
                        // Also register field metadata for later lookup
                        self.register_field_selector(
                            field.name,
                            FieldSelectorInfo {
                                field_name: field.name,
                                con_id: con.id,
                                con_name: con.name,
                                type_name: data_def.name,
                                field_index: fields
                                    .iter()
                                    .position(|f| f.id == field.id)
                                    .unwrap_or(0),
                                total_fields: fields.len(),
                            },
                        );
                    }
                    let names: Vec<Symbol> = fields.iter().map(|f| f.name).collect();
                    (fields.len() as u32, names)
                }
            };

            // Record declared field types (already `bhc_types::Ty`)
            // so codegen can recover a pattern-bound field's type for
            // `show`/`print` dispatch (otherwise erased).
            let field_tys: Vec<Ty> = match &con.fields {
                bhc_hir::ConFields::Positional(tys) => tys.clone(),
                bhc_hir::ConFields::Named(fs) => fs.iter().map(|f| f.ty.clone()).collect(),
            };
            self.constructor_field_types
                .insert(con.name, field_tys.clone());

            // Register constructor metadata
            let existential_context: Vec<Constraint> = con
                .existential_context
                .iter()
                .filter(|c| existential_constraint_is_stored(c))
                .cloned()
                .collect();
            let existential_classes: Vec<Symbol> =
                existential_context.iter().map(|c| c.class).collect();
            let existential_dict_count = existential_context.len() as u32;
            // Arity includes dict fields for existential constructors
            let total_arity = arity + existential_dict_count;
            self.register_constructor(
                con.id,
                ConstructorInfo {
                    name: con.name,
                    type_name: data_def.name,
                    tag: tag as u32,
                    arity: total_arity,
                    field_names,
                    is_newtype: false,
                    existential_dict_count,
                    existential_classes,
                    existential_context,
                    field_types: field_tys.clone(),
                },
            );
        }
    }

    /// Record `data_def` in [`Self::derived_traversables`] when it derives
    /// `Traversable` (stock) over a last type parameter.
    fn register_derived_traversable(&mut self, data_def: &bhc_hir::DataDef) {
        let stock = data_def.deriving.iter().any(|clause| {
            clause.class.as_str() == "Traversable"
                && matches!(
                    clause.strategy,
                    bhc_hir::DerivingStrategy::Stock | bhc_hir::DerivingStrategy::Default
                )
        });
        let Some(param) = data_def.params.last() else {
            return;
        };
        if !stock || data_def.cons.iter().any(|c| !c.existential_vars.is_empty()) {
            return;
        }
        let cons = data_def
            .cons
            .iter()
            .enumerate()
            .map(|(tag, con)| {
                let fields = match &con.fields {
                    bhc_hir::ConFields::Positional(tys) => tys.clone(),
                    bhc_hir::ConFields::Named(fs) => fs.iter().map(|f| f.ty.clone()).collect(),
                };
                (con.id, con.name, tag as u32, fields)
            })
            .collect();
        self.derived_traversables.insert(
            data_def.name,
            DerivedTraversable {
                param: param.clone(),
                cons,
            },
        );
    }

    /// Register a local `newtype`'s constructor; see
    /// [`register_data_constructors`](Self::register_data_constructors).
    fn register_newtype_constructor(&mut self, newtype_def: &bhc_hir::NewtypeDef) {
        // Register the newtype constructor
        let var = self.named_var(newtype_def.con.name, Ty::Error);
        self.register_var(newtype_def.con.id, var);

        // Register constructor metadata for codegen (newtype = identity)
        let arity = match &newtype_def.con.fields {
            bhc_hir::ConFields::Positional(fields) => fields.len() as u32,
            bhc_hir::ConFields::Named(fields) => fields.len() as u32,
        };
        let field_names = match &newtype_def.con.fields {
            bhc_hir::ConFields::Positional(_) => vec![],
            bhc_hir::ConFields::Named(fields) => fields.iter().map(|f| f.name).collect(),
        };
        // What the newtype WRAPS. Codegen reads this to find the
        // transformer layer of a monad defined as a newtype —
        // pandoc's `newtype Future s a = Future (Reader s a)`
        // derives its Monad, so `return x :: Future s a` must
        // build the Reader closure `runF` calls. Data declarations
        // record the same thing further down.
        let field_tys: Vec<Ty> = match &newtype_def.con.fields {
            bhc_hir::ConFields::Positional(tys) => tys.clone(),
            bhc_hir::ConFields::Named(fs) => fs.iter().map(|f| f.ty.clone()).collect(),
        };
        if let [field] = field_tys.as_slice() {
            self.register_num_newtype_rep(newtype_def.name, field);
        }
        self.constructor_field_types
            .insert(newtype_def.con.name, field_tys);
        self.register_constructor(
            newtype_def.con.id,
            ConstructorInfo {
                name: newtype_def.con.name,
                type_name: newtype_def.name,
                tag: 0,
                arity,
                field_names,
                is_newtype: true,
                existential_dict_count: 0,
                existential_classes: vec![],
                existential_context: Vec::new(),
                field_types: Vec::new(),
            },
        );
    }

    /// The DefId of the `show` a `Show` instance gets from its `showsPrec`,
    /// when it defines `showsPrec` and not `show`.
    fn default_show_def(instance_def: &bhc_hir::InstanceDef) -> Option<DefId> {
        if instance_def.class.as_str() != "Show"
            || instance_def
                .methods
                .iter()
                .any(|m| m.name.as_str() == "show")
        {
            return None;
        }
        let shows_prec = instance_def
            .methods
            .iter()
            .find(|m| m.name.as_str() == "showsPrec")?;
        Some(DefId::new(970_000_000 + shows_prec.id.index()))
    }

    /// `show = \$d.. x -> showsPrec $d.. 0 x ""` for an instance with a
    /// `showsPrec` and no `show`: the instance's dictionary parameters (one
    /// per context constraint, as every method of the instance takes them)
    /// are passed through to `showsPrec`.
    fn default_show_binding(
        &mut self,
        instance_def: &bhc_hir::InstanceDef,
        dict_params: usize,
    ) -> Option<Bind> {
        let show_def = Self::default_show_def(instance_def)?;
        let show_var = self.lookup_var(show_def)?.clone();
        let shows_prec = instance_def
            .methods
            .iter()
            .find(|m| m.name.as_str() == "showsPrec")?;
        let shows_prec_var = self.lookup_var(shows_prec.id)?.clone();
        let span = shows_prec.span;
        let dicts: Vec<Var> = (0..dict_params)
            .map(|i| self.fresh_var(&format!("$dshow{i}"), Ty::Error, span))
            .collect();
        let x = self.fresh_var("$show_x", Ty::Error, span);
        let app = |f: core::Expr, a: core::Expr| core::Expr::App(Box::new(f), Box::new(a), span);
        let mut call = core::Expr::Var(shows_prec_var, span);
        for d in &dicts {
            call = app(call, core::Expr::Var(d.clone(), span));
        }
        call = app(
            call,
            core::Expr::Lit(core::Literal::Int(0), Ty::Error, span),
        );
        call = app(call, core::Expr::Var(x.clone(), span));
        let nil = core::Expr::Var(
            Var {
                name: Symbol::intern("[]"),
                id: VarId::new(0),
                ty: Ty::Error,
                checked_ty: Ty::Error,
            },
            span,
        );
        call = app(call, nil);
        let mut body = core::Expr::Lam(x, Box::new(call), span);
        for d in dicts.into_iter().rev() {
            body = core::Expr::Lam(d, Box::new(body), span);
        }
        Some(Bind::NonRec(show_var, Box::new(body)))
    }

    /// `$instance_showt_T = \targs x -> …` for a hand-written `Show` instance
    /// over a parameterized type (BHC-BRIEF-0008): the instance's show (its
    /// `show`, or `showsPrec 0 x ""`) lowered a second time with `targs` in
    /// scope, so a `show`/`showsPrec` of a value whose type mentions the
    /// head's variables shows it through their descriptors
    /// (`lower_show_with_targs`). Codegen dispatches `print` at known type
    /// arguments to it, as to a derived `$derived_showt_T`. `None` for any
    /// other instance.
    ///
    /// Likewise `$instance_eqt_T = \targs a b -> …` from an `Eq` instance's
    /// `==`, and `$instance_comparet_T` from an `Ord` instance's `compare`
    /// (BHC-BRIEF-0009): their `==`/`/=`/`compare` at the head's variables
    /// compare through `targs`, and codegen's descriptor for `T` carries
    /// them, so the RTS reaches them from `C "ab" == C "ab"`.
    fn instance_targs_binding(
        &mut self,
        instance_def: &bhc_hir::InstanceDef,
    ) -> LowerResult<Option<Bind>> {
        let class = instance_def.class.as_str();
        if !matches!(class, "Show" | "Eq" | "Ord") || instance_def.types.len() != 1 {
            return Ok(None);
        }
        // The head's arguments, by position; only variable ones are marked.
        let mut args = Vec::new();
        let mut head = &instance_def.types[0];
        while let Ty::App(f, a) = head {
            args.push(a.as_ref());
            head = f.as_ref();
        }
        args.reverse();
        if !matches!(head, Ty::Con(_)) {
            return Ok(None);
        }
        let positions: FxHashMap<u32, usize> = args
            .iter()
            .enumerate()
            .filter_map(|(i, a)| match a {
                Ty::Var(v) => Some((v.id, i)),
                _ => None,
            })
            .collect();
        if positions.is_empty() {
            return Ok(None);
        }
        let wanted: &[&str] = match class {
            "Show" => &["show", "showsPrec"],
            "Eq" => &["=="],
            _ => &["compare"],
        };
        let method = wanted
            .iter()
            .find_map(|w| instance_def.methods.iter().find(|m| m.name.as_str() == *w));
        let Some(method) = method else {
            return Ok(None);
        };
        let span = method.span;
        let enc = type_name_for_instance(&instance_def.types[0]);
        let targs = self.fresh_var("$targs", Ty::Error, span);
        let outer = self.show_targs.replace((targs.clone(), positions));
        let lowered = self.lower_value_def(method);
        self.show_targs = outer;
        let Some(Bind::NonRec(_, body)) = lowered? else {
            return Ok(None);
        };
        let x = self.fresh_var("$show_x", Ty::Error, span);
        let app = |f: core::Expr, a: core::Expr| core::Expr::App(Box::new(f), Box::new(a), span);
        if class != "Show" {
            // `\targs a b -> method a b`
            let y = self.fresh_var("$cmp_y", Ty::Error, span);
            let call = app(
                app(*body, core::Expr::Var(x.clone(), span)),
                core::Expr::Var(y.clone(), span),
            );
            let kind = if class == "Eq" { "eqt" } else { "comparet" };
            let var = self.named_var(
                Symbol::intern(&format!("$instance_{kind}_{enc}")),
                Ty::Error,
            );
            let lam = core::Expr::Lam(
                targs,
                Box::new(core::Expr::Lam(
                    x,
                    Box::new(core::Expr::Lam(y, Box::new(call), span)),
                    span,
                )),
                span,
            );
            return Ok(Some(Bind::NonRec(var, Box::new(lam))));
        }
        let call = if method.name.as_str() == "show" {
            app(*body, core::Expr::Var(x.clone(), span))
        } else {
            let nil = core::Expr::Var(
                Var {
                    name: Symbol::intern("[]"),
                    id: VarId::new(0),
                    ty: Ty::Error,
                    checked_ty: Ty::Error,
                },
                span,
            );
            app(
                app(
                    app(
                        *body,
                        core::Expr::Lit(core::Literal::Int(0), Ty::Error, span),
                    ),
                    core::Expr::Var(x.clone(), span),
                ),
                nil,
            )
        };
        let showt_var =
            self.named_var(Symbol::intern(&format!("$instance_showt_{enc}")), Ty::Error);
        let showt = core::Expr::Lam(
            targs,
            Box::new(core::Expr::Lam(x, Box::new(call), span)),
            span,
        );
        Ok(Some(Bind::NonRec(showt_var, Box::new(showt))))
    }

    /// The higher-rank constrained argument `arg` of `owner`, if recorded.
    pub(crate) fn rank_n_context(
        &self,
        owner: DefId,
        arg: usize,
    ) -> Option<&bhc_hir::RankNContext> {
        self.rank_n.get(&(owner, arg))
    }

    /// The record for a variable bound from a higher-rank constrained
    /// argument, if `def_id` is one.
    pub(crate) fn rank_n_binder(&self, def_id: DefId) -> Option<bhc_hir::RankNContext> {
        self.rank_n_binders.get(&def_id).cloned()
    }

    /// The record for the selector of a higher-rank constrained field, if
    /// `def_id` is one.
    pub(crate) fn rank_n_selector(&self, def_id: DefId) -> Option<bhc_hir::RankNContext> {
        self.rank_n_selectors.get(&def_id).cloned()
    }

    /// The dictionary for `constraint`, from its instance or the
    /// dictionaries in scope, with any bindings its construction needs.
    pub(crate) fn build_dictionary(
        &mut self,
        constraint: &Constraint,
        span: Span,
    ) -> Option<core::Expr> {
        let constraint = Constraint::new_multi(
            constraint.class,
            constraint
                .args
                .iter()
                .map(|a| self.expand_type_aliases(a))
                .collect(),
            span,
        );
        let mut dict_ctx =
            DictContext::new_with_var_map(&self.class_registry, self.var_map.clone())
                .with_aliases(&self.type_aliases);
        dict_ctx.set_scope_dicts(self.scope_dicts_for_construction());
        dict_ctx.set_scope_super_dicts(self.scope_super_dicts_for_construction());
        let mut dict = dict_ctx.get_dictionary(&constraint, span)?;
        for bind in dict_ctx.take_bindings().into_iter().rev() {
            dict = core::Expr::Let(Box::new(bind), Box::new(dict), span);
        }
        Some(dict)
    }

    /// Whether `def_id` is a top-level value the module being lowered defines.
    /// Whether `def_id` is a variable bound inside an expression (a `let`/
    /// `where` binding, a lambda or `case` binder): the checker gives every
    /// such binder a type in `binder_types`, and no builtin one.
    pub(crate) fn is_local_binder(&self, def_id: DefId) -> bool {
        self.binder_types.contains_key(&def_id)
    }
    pub(crate) fn is_local_value_def(&self, def_id: DefId) -> bool {
        self.local_value_defs.contains(&def_id)
    }

    /// Lower a HIR module to Core.
    pub fn lower_module(&mut self, module: &HirModule) -> LowerResult<CoreModule> {
        crate::dictionary::reset_fresh_dict_vars();
        self.module_name = module.name;
        // A synonym this module itself declares is one, whatever its name;
        // a data type of a synonym's name is not.
        for item in &module.items {
            match item {
                Item::TypeAlias(alias) => {
                    self.declared_aliases
                        .insert(alias.name, (alias.params.clone(), alias.ty.clone()));
                }
                Item::Data(d) => {
                    self.declared_aliases.remove(&d.name);
                }
                Item::Newtype(n) => {
                    self.declared_aliases.remove(&n.name);
                }
                _ => {}
            }
        }
        crate::pattern::set_pattern_error_module(module.name);
        // Propagate extension flags
        self.generalized_newtype_deriving = module.generalized_newtype_deriving;
        self.rank_n = module
            .rank_n_contexts
            .iter()
            .map(|rc| ((rc.owner, rc.arg), rc.clone()))
            .collect();
        self.rank_n_binders = crate::rank_n::collect_binders(module, &self.rank_n);
        self.rank_n_selectors = crate::rank_n::collect_selectors(&self.rank_n);

        // First pass: collect all top-level definitions and create Core variables
        // We use named_var here to preserve the original names for external visibility
        for item in &module.items {
            match item {
                Item::Value(value_def) => {
                    self.local_value_defs.insert(value_def.id);
                    // Look up the type from the type checker
                    let ty = self.lookup_type(value_def.id);
                    let var = self.named_var(value_def.name, ty);
                    self.register_var(value_def.id, var);
                }
                Item::Class(class_def) => {
                    // Register the class in the class registry FIRST so that
                    // is_class_method() works when lowering value definitions
                    // that reference class methods.
                    self.register_class_def(class_def);

                    // Register variables for class methods so that references
                    // to them (via DefRef) can be resolved during lowering.
                    for method_sig in &class_def.methods {
                        let ty = self.lookup_type(method_sig.id);
                        let var = self.named_var(method_sig.name, ty);
                        self.register_var(method_sig.id, var);
                        self.local_method_defs.insert(method_sig.id);
                    }

                    // Also register variables for default method implementations
                    for default_def in &class_def.defaults {
                        let ty = self.lookup_type(default_def.id);
                        let var = self.named_var(default_def.name, ty);
                        self.register_var(default_def.id, var);
                    }
                }
                Item::Instance(instance_def) => {
                    // Register the instance in the class registry FIRST so that
                    // dictionary construction works when lowering value definitions.
                    self.register_instance_def(instance_def);

                    // Pre-register instance method variables so they can be
                    // referenced during the lowering pass.
                    // Use $instance_{method}_{TypeName} naming convention
                    // so codegen can detect and dispatch manual instance methods.
                    // For multi-param classes, join all type names with "_".
                    let inst_type_name = if instance_def.types.is_empty() {
                        "Unknown".to_string()
                    } else {
                        instance_def
                            .types
                            .iter()
                            .map(type_name_for_instance)
                            .collect::<Vec<_>>()
                            .join("_")
                    };
                    for method_def in &instance_def.methods {
                        let ty = self.lookup_type(method_def.id);
                        let instance_name = Symbol::intern(&format!(
                            "$instance_{}_{}",
                            method_def.name, inst_type_name
                        ));
                        let var = self.named_var(instance_name, ty);
                        self.register_var(method_def.id, var);
                    }
                }
                Item::Foreign(foreign) => {
                    // Pre-register foreign import variables so they're available
                    // when lowering expressions that reference them.
                    let ty = foreign.ty.ty.clone();
                    let var = self.named_var(foreign.name, ty);
                    self.register_var(foreign.id, var);
                }
                _ => {}
            }
        }

        // Second pass: lower all items
        let mut bindings = Vec::new();
        let mut deriv_ctx = DerivingContext::new();
        // The imported constructors' fixities, under the module's own.
        let (mut fixities, imported_shapes) = crate::take_imported_constructor_facts();
        fixities.extend(module.operator_precedences());
        self.fixity_table = crate::deriving::constructor_fixity_table(&fixities);
        // A type of this module that hides an imported one of its name is
        // read as its own, or not at all.
        self.read_shapes = imported_shapes;
        for item in &module.items {
            match item {
                Item::Data(d) => drop(self.read_shapes.remove(&d.name)),
                Item::Newtype(n) => drop(self.read_shapes.remove(&n.name)),
                _ => {}
            }
        }
        self.read_shapes.extend(module.read_shapes());
        deriv_ctx.set_fixities(fixities);

        // Pre-scan which data types derive Eq/Ord (stock-style) so a derived
        // comparison can recurse into a field of a sibling user ADT via that
        // type's own `$derived_eq_/$derived_compare_` — only safe for types
        // whose binding is generated here. Newtypes are intentionally excluded
        // (they derive via the identity path).
        {
            let mut local_eq = rustc_hash::FxHashSet::default();
            let mut local_ord = rustc_hash::FxHashSet::default();
            for item in &module.items {
                if let Item::Data(data_def) = item {
                    for clause in &data_def.deriving {
                        if matches!(
                            clause.strategy,
                            bhc_hir::DerivingStrategy::Stock
                                | bhc_hir::DerivingStrategy::Default
                                | bhc_hir::DerivingStrategy::Newtype
                        ) {
                            match clause.class.as_str() {
                                "Eq" => {
                                    local_eq.insert(data_def.name);
                                }
                                "Ord" => {
                                    // `$derived_eq_` is keyed off an explicit
                                    // `Eq` clause (always present for a valid
                                    // `Ord` deriver), handled by the arm above.
                                    local_ord.insert(data_def.name);
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
            deriv_ctx.set_local_derives(local_eq, local_ord);
        }

        for item in &module.items {
            match item {
                Item::Data(data_def) => {
                    self.register_data_constructors(data_def);
                    self.register_derived_traversable(data_def);
                }
                Item::Newtype(newtype_def) => {
                    self.register_newtype_constructor(newtype_def);
                }
                // A data family instance's constructors are registered as a
                // data type's, under the family's name: unregistered, a
                // nullary one used as a value (`k = HashArgs0`, hashable) was
                // an unknown variable.
                Item::DataFamilyInst(inst) => {
                    let as_data = bhc_hir::DataDef {
                        id: inst.cons.first().map_or(DefId::new(0), |c| c.id),
                        name: inst.family_name,
                        params: Vec::new(),
                        cons: inst.cons.clone(),
                        is_gadt: false,
                        deriving: Vec::new(),
                        span: inst.span,
                    };
                    self.register_data_constructors(&as_data);
                }
                _ => {}
            }
        }

        for item in &module.items {
            match item {
                Item::Value(value_def) => {
                    if let Some(bind) = self.lower_value_def(value_def)? {
                        bindings.push(bind);
                    }
                }
                Item::Data(data_def) => {
                    // Constructors were registered by the pre-pass
                    // (`register_data_constructors`), before any value was
                    // lowered.
                    // Process deriving clauses with strategy dispatch
                    if !data_def.deriving.is_empty() {
                        let derived_instances: Vec<_> = data_def
                            .deriving
                            .iter()
                            .filter_map(|clause| {
                                let class_name = clause.class;
                                match &clause.strategy {
                                    bhc_hir::DerivingStrategy::Stock
                                    | bhc_hir::DerivingStrategy::Default => deriv_ctx
                                        .derive_for_data(
                                            &self.with_expanded_fields(data_def),
                                            class_name,
                                        )
                                        .or_else(|| {
                                            self.try_derive_any_class(
                                                data_def.name,
                                                &data_def.params,
                                                class_name,
                                                data_def.span,
                                            )
                                        }),
                                    bhc_hir::DerivingStrategy::Anyclass
                                    | bhc_hir::DerivingStrategy::Via(_) => self
                                        .try_derive_any_class(
                                            data_def.name,
                                            &data_def.params,
                                            class_name,
                                            data_def.span,
                                        )
                                        .or_else(|| {
                                            deriv_ctx.derive_empty_instance(
                                                data_def.name,
                                                &data_def.params,
                                                class_name,
                                            )
                                        }),
                                    bhc_hir::DerivingStrategy::Newtype => {
                                        // Newtype strategy on a data type: fall back to stock
                                        deriv_ctx
                                            .derive_for_data(
                                                &self.with_expanded_fields(data_def),
                                                class_name,
                                            )
                                            .or_else(|| {
                                                self.try_derive_any_class(
                                                    data_def.name,
                                                    &data_def.params,
                                                    class_name,
                                                    data_def.span,
                                                )
                                            })
                                    }
                                }
                            })
                            .collect();
                        for mut derived in derived_instances {
                            self.give_generic_rep(
                                &mut derived,
                                data_def.name,
                                &data_def.cons,
                                false,
                            );
                            self.register_derived_instance(derived, &mut bindings);
                        }
                    }
                }
                Item::Newtype(newtype_def) => {
                    // Registered by the pre-pass (`register_newtype_constructor`).
                    // Process deriving clauses with strategy dispatch
                    if !newtype_def.deriving.is_empty() {
                        let derived_instances: Vec<_> = newtype_def
                            .deriving
                            .iter()
                            .filter_map(|clause| {
                                let class_name = clause.class;
                                if let Some(derived) = self.derive_newtype_via_wrapped(
                                    &mut deriv_ctx,
                                    newtype_def,
                                    clause,
                                ) {
                                    return Some(derived);
                                }
                                if let bhc_hir::DerivingStrategy::Via(via) = &clause.strategy {
                                    if class_name.as_str() == "Show" && !has_type_variables(via) {
                                        let via = self.expand_type_aliases(via);
                                        return deriv_ctx.derive_show_via(newtype_def, &via);
                                    }
                                    if let Some(derived) = self.derive_newtype_via_type(
                                        &mut deriv_ctx,
                                        newtype_def,
                                        clause,
                                        via,
                                    ) {
                                        return Some(derived);
                                    }
                                }
                                match &clause.strategy {
                                    bhc_hir::DerivingStrategy::Stock => {
                                        // Stock: use built-in newtype derivation
                                        deriv_ctx
                                            .derive_for_newtype(
                                                &self.with_expanded_field(newtype_def),
                                                class_name,
                                            )
                                            .or_else(|| {
                                                self.try_derive_any_class(
                                                    newtype_def.name,
                                                    &newtype_def.params,
                                                    class_name,
                                                    newtype_def.span,
                                                )
                                            })
                                    }
                                    bhc_hir::DerivingStrategy::Newtype
                                    | bhc_hir::DerivingStrategy::Via(_) => {
                                        // GND / DerivingVia: empty instance (inner type's
                                        // dictionary works directly since newtypes are erased)
                                        deriv_ctx
                                            .derive_empty_instance(
                                                newtype_def.name,
                                                &newtype_def.params,
                                                class_name,
                                            )
                                            .or_else(|| {
                                                self.try_derive_any_class(
                                                    newtype_def.name,
                                                    &newtype_def.params,
                                                    class_name,
                                                    newtype_def.span,
                                                )
                                            })
                                    }
                                    bhc_hir::DerivingStrategy::Anyclass => self
                                        .try_derive_any_class(
                                            newtype_def.name,
                                            &newtype_def.params,
                                            class_name,
                                            newtype_def.span,
                                        )
                                        .or_else(|| {
                                            deriv_ctx.derive_empty_instance(
                                                newtype_def.name,
                                                &newtype_def.params,
                                                class_name,
                                            )
                                        }),
                                    bhc_hir::DerivingStrategy::Default => {
                                        // Default heuristic: try stock first, then anyclass
                                        deriv_ctx
                                            .derive_for_newtype(
                                                &self.with_expanded_field(newtype_def),
                                                class_name,
                                            )
                                            .or_else(|| {
                                                self.try_derive_any_class(
                                                    newtype_def.name,
                                                    &newtype_def.params,
                                                    class_name,
                                                    newtype_def.span,
                                                )
                                            })
                                    }
                                }
                            })
                            .collect();
                        for mut derived in derived_instances {
                            self.give_generic_rep(
                                &mut derived,
                                newtype_def.name,
                                std::slice::from_ref(&newtype_def.con),
                                true,
                            );
                            self.register_derived_instance(derived, &mut bindings);
                        }
                    }
                }
                Item::TypeAlias(_) => {
                    // Type aliases don't produce bindings
                }
                Item::Class(class_def) => {
                    // Class already registered in first pass (register_class_def)

                    // Lower default method implementations
                    // Default methods need the class constraint, so we lower them specially
                    for default_def in &class_def.defaults {
                        if let Some(bind) = self.lower_default_method(class_def, default_def)? {
                            bindings.push(bind);
                        }
                    }
                }
                Item::Instance(instance_def) => {
                    // Instance already registered in first pass (register_instance_def)

                    // Check if this instance has constraints that need
                    // dictionary parameters (e.g., `Describable a =>
                    // Describable (Box a)`). Monad-family/value classes count
                    // too: `instance Monoid a => Monoid (Future s a)` has
                    // `mempty = return mempty`, whose inner `mempty` must
                    // select from the CONSTRAINT dictionary — without the dict
                    // lambda it mis-dispatched back to the Future instance and
                    // looped forever. The filter MUST be the shared
                    // `constraint_needs_dict_param` predicate so the lambda
                    // arity matches `construct_dictionary`'s `constraint_dicts`.
                    let inst_constraints: Vec<Constraint> =
                        crate::dictionary::with_functor_from_traversable(&instance_def.constraints)
                            .into_iter()
                            .filter(|c| {
                                self.class_registry
                                    .instance_context_needs_dict_param(instance_def.class, c.class)
                            })
                            .collect();

                    // Lower instance method bodies to Core bindings.
                    // Each method in the instance provides an implementation that
                    // the evaluator needs to find.
                    //
                    // Record the instance type so a bare monad-family method used
                    // as a value in a point-free method body (parsec's
                    // `instance Alternative (ParsecT …) where (<|>) = mplus`)
                    // resolves to this type's instance method.
                    let prev_instance_type = self.current_instance_type.take();
                    self.current_instance_type = instance_def.types.first().cloned();
                    let prev_instance_types = std::mem::replace(
                        &mut self.current_instance_types,
                        instance_def.types.clone(),
                    );
                    let prev_instance_class = self.current_instance_class.take();
                    self.current_instance_class = Some(instance_def.class);
                    for method_def in &instance_def.methods {
                        // The method's OWN constraints (`query :: Monoid c =>
                        // …`) follow the instance's: dictionary construction
                        // applies only the instance's, and each USE of the
                        // method supplies these (`method_level_dicts_at`).
                        let mut method_level: Vec<Constraint> = self
                            .method_level_dict_constraints(instance_def.class, method_def.name)
                            .map(|(_, cs)| cs)
                            .unwrap_or_default();
                        for c in &mut method_level {
                            for arg in &mut c.args {
                                if let Ty::Var(v) = arg {
                                    *v = bhc_types::method_var_in_instance(v, &instance_def.types);
                                }
                            }
                        }
                        let own_level = method_level.len();
                        // `lift :: Monad m => m a -> t m a`: the body binds in
                        // the inner monad, so a user transformer's `lift`
                        // takes that `Monad m` first. `select_monad_trans_method`
                        // supplies it at every use.
                        // A hand-written `traverse` takes its `Applicative f`
                        // (typeck checks it at `Applicative f => …`); every
                        // traversal of the type passes it
                        // (`lower_user_traversal`, #66).
                        // At the variable typeck checked it at: with the
                        // `Functor` of the container in scope as well
                        // (`instance Traversable f => Traversable (W f)`),
                        // a placeholder left `W <$> traverse g x` mapping
                        // through the container's.
                        if bhc_types::io_closure_mode()
                            && instance_def.class.as_str() == "Traversable"
                            && method_def.name.as_str() == "traverse"
                        {
                            let applicative = Symbol::intern("Applicative");
                            let checked = self.lookup_scheme(method_def.id).and_then(|scheme| {
                                scheme
                                    .constraints
                                    .iter()
                                    .find(|c| c.class == applicative)
                                    .and_then(|c| c.args.first().cloned())
                            });
                            let applicative_ty = checked.unwrap_or_else(|| {
                                Ty::Var(bhc_types::TyVar::new(
                                    u32::MAX - 8,
                                    bhc_types::Kind::star_to_star(),
                                ))
                            });
                            method_level.push(Constraint::new(
                                applicative,
                                applicative_ty,
                                method_def.span,
                            ));
                        }
                        // A hand-written `foldMap` takes its `Monoid m` the same
                        // way (typeck checks it at `Monoid m => …`, #183);
                        // `lower_user_fold_map` passes it at every use, under
                        // either IO model (`Monoid` is always dictionary-passed;
                        // gating this on the closure model left the eager
                        // model's method one argument short of its callers).
                        // `fold` takes it too, though nothing calls an
                        // instance's own `fold` (`lower_fold_via_monoid`
                        // folds its elements): its body needs a dictionary
                        // to compile.
                        if instance_def.class.as_str() == "Foldable"
                            && matches!(method_def.name.as_str(), "foldMap" | "fold")
                        {
                            method_level.push(Constraint::new(
                                Symbol::intern("Monoid"),
                                Ty::Var(bhc_types::TyVar::new_star(u32::MAX - 9)),
                                method_def.span,
                            ));
                        }
                        // A hand-written `stimes` takes the `Integral b` of
                        // its count; `lower_sconcat_stimes` passes it.
                        if instance_def.class.as_str() == "Semigroup"
                            && method_def.name.as_str() == "stimes"
                            && bhc_types::numeric_class_dict_passed("Integral")
                        {
                            method_level.push(Constraint::new(
                                Symbol::intern("Integral"),
                                Ty::Var(bhc_types::TyVar::new_star(u32::MAX - 10)),
                                method_def.span,
                            ));
                        }
                        if !bhc_types::io_closure_mode()
                            && instance_def.class.as_str() == "MonadTrans"
                            && method_def.name.as_str() == "lift"
                        {
                            method_level.push(Constraint::new(
                                Symbol::intern("Monad"),
                                Ty::Var(bhc_types::TyVar::new_star(u32::MAX - 7)),
                                method_def.span,
                            ));
                        }
                        self.instance_alias_span = match method_def.equations.as_slice() {
                            [eq] if eq.pats.is_empty() && eq.guards.is_empty() => match &eq.rhs {
                                bhc_hir::Expr::Var(r) => Some(r.span),
                                _ => None,
                            },
                            _ => None,
                        };
                        self.instance_method_sig_override = self.instance_method_sig(
                            instance_def.class,
                            method_def.name,
                            &instance_def.types,
                        );
                        // The class's own signature at the instance, or — for a
                        // class from another module, whose signatures the
                        // registry may lack — typeck's scheme for the method.
                        self.instance_alias_ty = self.instance_alias_span.and_then(|_| {
                            self.instance_method_sig_override.clone().or_else(|| {
                                self.lookup_scheme(method_def.id)
                                    .filter(|s| s.vars.is_empty() && s.constraints.is_empty())
                                    .map(|s| s.ty.clone())
                            })
                        });
                        let lowered = if inst_constraints.is_empty() && method_level.is_empty() {
                            // No instance constraints — lower normally
                            // (`lower_value_def` eta-expands point-free
                            // bodies to the declared arity).
                            self.lower_value_def(method_def)?
                        } else {
                            // Instance has user-class constraints — wrap method body
                            // with dict lambdas so dictionary construction can apply them.
                            let first_own = inst_constraints.len();
                            let all: Vec<Constraint> = inst_constraints
                                .iter()
                                .cloned()
                                .chain(method_level)
                                .collect();
                            self.lower_instance_method_with_constraints(
                                method_def,
                                &all,
                                first_own..first_own + own_level,
                            )?
                        };
                        self.instance_method_sig_override = None;
                        self.instance_alias_span = None;
                        self.instance_alias_ty = None;
                        if let Some(mut bind) = lowered {
                            if let Some(inst_ty) = self.current_instance_type.clone() {
                                annotate_monad_head_tys(&mut bind, &inst_ty);
                            }
                            bindings.push(bind);
                        }
                    }
                    if let Some(bind) =
                        self.default_show_binding(instance_def, inst_constraints.len())
                    {
                        bindings.push(bind);
                    }
                    if inst_constraints.is_empty() {
                        if let Some(bind) = self.instance_targs_binding(instance_def)? {
                            bindings.push(bind);
                        }
                    }
                    self.current_instance_type = prev_instance_type;
                    self.current_instance_types = prev_instance_types;
                    self.current_instance_class = prev_instance_class;
                }
                Item::Fixity(_) => {
                    // Fixity declarations are only used during parsing
                }
                Item::Foreign(foreign) => {
                    // The Haskell name is a wrapper around the C call, so the
                    // import is an ordinary top-level function: another
                    // module that imports it (primitive's `setWordArray#`
                    // from Data.Primitive.Internal.Operations) links against
                    // the wrapper. The C call itself is `$ffi$<name>`.
                    let wrapper = self.lookup_var(foreign.id).cloned().unwrap_or_else(|| {
                        let ty = foreign.ty.ty.clone();
                        self.named_var(foreign.name, ty)
                    });
                    let ty = foreign.ty.ty.clone();
                    let var = self.named_var(
                        Symbol::intern(&format!("$ffi${}", foreign.name.as_str())),
                        ty.clone(),
                    );
                    let mut params = Vec::new();
                    let mut cur = &ty;
                    while let Ty::Fun(arg, rest) = cur {
                        params.push(self.fresh_var("$ffi_arg", arg.as_ref().clone(), foreign.span));
                        cur = rest.as_ref();
                    }
                    let mut body = core::Expr::Var(var.clone(), foreign.span);
                    for p in &params {
                        body = core::Expr::App(
                            Box::new(body),
                            Box::new(core::Expr::Var(p.clone(), foreign.span)),
                            foreign.span,
                        );
                    }
                    for p in params.into_iter().rev() {
                        body = core::Expr::Lam(p, Box::new(body), foreign.span);
                    }
                    bindings.push(Bind::NonRec(wrapper, Box::new(body)));

                    // Map calling convention
                    let convention = match foreign.convention {
                        bhc_hir::ForeignConvention::CCall => core::ForeignConv::CCall,
                        bhc_hir::ForeignConvention::StdCall => core::ForeignConv::StdCall,
                        bhc_hir::ForeignConvention::JavaScript => core::ForeignConv::CCall,
                    };

                    // Map safety
                    let safety = match foreign.safety {
                        bhc_hir::ForeignSafety::Safe => core::ForeignSafety::Safe,
                        bhc_hir::ForeignSafety::Unsafe => core::ForeignSafety::Unsafe,
                        bhc_hir::ForeignSafety::Interruptible => core::ForeignSafety::Interruptible,
                    };

                    // Collect the foreign import for codegen
                    self.foreign_imports.push(core::ForeignImport {
                        haskell_name: foreign.name,
                        c_name: foreign.foreign_name,
                        var,
                        convention,
                        safety,
                    });
                }
                Item::StandaloneDeriving(sd) => {
                    // Look up the data type by name in the module items
                    // and derive the requested class for it.
                    let class_name = sd.class;
                    let type_name = sd.type_name;

                    // Search for matching data or newtype definition
                    let mut found = false;
                    for other_item in &module.items {
                        match other_item {
                            Item::Data(data_def) if data_def.name == type_name => {
                                if let Some(derived) = deriv_ctx
                                    .derive_for_data(
                                        &self.with_expanded_fields(data_def),
                                        class_name,
                                    )
                                    .or_else(|| {
                                        self.try_derive_any_class(
                                            data_def.name,
                                            &data_def.params,
                                            class_name,
                                            data_def.span,
                                        )
                                    })
                                {
                                    self.register_derived_instance(derived, &mut bindings);
                                }
                                found = true;
                                break;
                            }
                            Item::Newtype(newtype_def) if newtype_def.name == type_name => {
                                if let Some(derived) = deriv_ctx
                                    .derive_for_newtype(
                                        &self.with_expanded_field(newtype_def),
                                        class_name,
                                    )
                                    .or_else(|| {
                                        self.try_derive_any_class(
                                            newtype_def.name,
                                            &newtype_def.params,
                                            class_name,
                                            newtype_def.span,
                                        )
                                    })
                                {
                                    self.register_derived_instance(derived, &mut bindings);
                                }
                                found = true;
                                break;
                            }
                            _ => {}
                        }
                    }
                    if !found {
                        // `deriving instance Monoid Blocks` names a SYNONYM of
                        // a newtype (`type Blocks = Many Block`).
                        self.derive_value_class_via_synonym(module, sd, &mut bindings);
                    }
                }
                Item::PatternSynonym(_) => {
                    // Pattern synonyms are fully handled during AST→HIR lowering.
                    // No Core bindings needed.
                }
                Item::TypeFamily(_)
                | Item::TypeFamilyInst(_)
                | Item::DataFamily(_)
                | Item::DataFamilyInst(_) => {
                    // Type/data families are purely type-level; no Core bindings needed.
                    // Data family instance constructors are handled through the normal
                    // constructor registration path during codegen.
                }
            }
        }

        // Check for errors
        if self.has_errors() {
            return Err(LowerError::Multiple(self.take_errors()));
        }

        // Hand the warnings to the driver, which prints them with their
        // source (`take_lowering_warnings`).
        let warnings = self.take_warnings();
        crate::record_lowering_warnings(warnings);

        // Collect constructor metadata for codegen
        let constructors: Vec<CoreConstructor> = self
            .constructor_map
            .values()
            .map(|info| CoreConstructor {
                name: info.name.as_str().to_string(),
                tag: info.tag,
                arity: info.arity,
                type_name: Some(info.type_name.as_str().to_string()),
                is_newtype: info.is_newtype,
                field_types: self
                    .constructor_field_types
                    .get(&info.name)
                    .cloned()
                    .unwrap_or_default(),
            })
            .collect();

        let foreign_imports = std::mem::take(&mut self.foreign_imports);

        bindings.append(&mut self.traversal_spec_binds);
        lazify_recursive_parser_calls(&mut bindings);
        lazify_self_recursive_monadic_args(&mut bindings);
        expand_transformer_synonyms(&mut bindings, &self.type_aliases);

        let core_module = CoreModule {
            name: module.name,
            bindings,
            exports: vec![],
            foreign_imports,
            overloaded_strings: module.overloaded_strings,
            constructors,
        };
        // BHC_REP_COVERAGE: how many binders have a known representation
        // (#94, #95). A number to watch while the checker's types are
        // threaded through, not a diagnostic for users.
        if std::env::var_os("BHC_REP_COVERAGE").is_some() {
            // What this module's newtypes and synonyms stand for: a newtype
            // is erased, so its binder is whatever its field is.
            let mut expansions: bhc_core::TypeExpansions = self.type_aliases.clone();
            for item in &module.items {
                let Item::Newtype(newtype_def) = item else {
                    continue;
                };
                let field = match &newtype_def.con.fields {
                    bhc_hir::ConFields::Positional(tys) => tys.first().cloned(),
                    bhc_hir::ConFields::Named(fields) => fields.first().map(|f| f.ty.clone()),
                };
                if let Some(field) = field {
                    expansions.insert(newtype_def.name, (newtype_def.params.clone(), field));
                }
            }
            let coverage = bhc_core::rep_coverage::binder_rep_coverage(&core_module, &expansions);
            eprintln!(
                "rep-coverage {}: {} binders, {:.1}% known ({} scalar, {} lifted, {} polymorphic, {} unknown)",
                core_module.name.as_str(),
                coverage.total(),
                coverage.known_percent(),
                coverage.scalar,
                coverage.lifted,
                coverage.polymorphic,
                coverage.unknown
            );
            // `BHC_REP_COVERAGE=names`: where the unknown ones come from.
            if std::env::var("BHC_REP_COVERAGE").as_deref() == Ok("names") {
                let names = bhc_core::rep_coverage::unknown_binder_names(&core_module);
                let shown: Vec<String> = names
                    .iter()
                    .take(25)
                    .map(|(name, count)| format!("{name}:{count}"))
                    .collect();
                eprintln!("rep-coverage unknown by name: {}", shown.join(" "));
            }
        }
        Ok(core_module)
    }

    /// Standalone-derive `Semigroup`/`Monoid` for a synonym of a local newtype
    /// (pandoc-types' `deriving instance Monoid Blocks`, `Blocks = Many
    /// Block`). The newtype is erased at runtime, so each method is the field
    /// type's own instance method at the instantiated field type. The method
    /// symbols are `$instance_{method}_{Synonym}`, the name an importing
    /// module reconstructs from the interface's instance head. Previously the
    /// declaration was dropped (no data/newtype is named `Blocks`), and
    /// importers fell onto the `Inlines` instance.
    fn derive_value_class_via_synonym(
        &mut self,
        module: &HirModule,
        sd: &bhc_hir::StandaloneDeriving,
        bindings: &mut Vec<Bind>,
    ) {
        let methods: &[&str] = match sd.class.as_str() {
            "Semigroup" => &["<>"],
            "Monoid" => &["mempty", "mappend"],
            _ => return,
        };
        let Some((alias_params, rhs)) = self.type_aliases.get(&sd.type_name).cloned() else {
            return;
        };
        if !alias_params.is_empty() {
            return;
        }
        let mut head = &rhs;
        let mut args: Vec<Ty> = Vec::new();
        while let Ty::App(f, a) = head {
            args.push(a.as_ref().clone());
            head = f.as_ref();
        }
        args.reverse();
        let Ty::Con(head_con) = head else {
            return;
        };
        let Some(nt) = module.items.iter().find_map(|item| match item {
            Item::Newtype(nt) if nt.name == head_con.name => Some(nt),
            _ => None,
        }) else {
            return;
        };
        if nt.params.len() != args.len() {
            return;
        }
        let field_ty = match &nt.con.fields {
            bhc_hir::ConFields::Positional(tys) if tys.len() == 1 => tys[0].clone(),
            bhc_hir::ConFields::Named(fs) if fs.len() == 1 => fs[0].ty.clone(),
            _ => return,
        };
        let mut subst = bhc_types::Subst::new();
        for (p, a) in nt.params.iter().zip(&args) {
            subst.insert(p, a.clone());
        }
        let field_ty = subst.apply(&field_ty);

        let span = sd.span;
        let mut method_ids = FxHashMap::default();
        let mut new_binds = Vec::new();
        for m in methods {
            let method = Symbol::intern(m);
            let Some(body) =
                self.resolve_method_at_concrete_type(method, sd.class, &field_ty, span)
            else {
                return;
            };
            let name = format!("$instance_{}_{}", m, sd.type_name.as_str());
            let var = self.named_var(Symbol::intern(&name), Ty::Error);
            method_ids.insert(method, DefId::new(var.id.index()));
            new_binds.push(Bind::NonRec(var, Box::new(body)));
        }
        let superclass_instances = self
            .class_registry
            .lookup_class(sd.class)
            .map(|cls| vec![rhs.clone(); cls.superclasses.len()])
            .unwrap_or_default();
        let derived = crate::deriving::DerivedInstance {
            instance: crate::dictionary::InstanceInfo {
                class: sd.class,
                instance_types: vec![self.expand_type_aliases(&rhs)],
                methods: method_ids,
                superclass_instances,
                assoc_type_impls: FxHashMap::default(),
                instance_constraints: Vec::new(),
            },
            bindings: new_binds,
        };
        self.register_derived_instance(derived, bindings);
    }

    /// Lower a value definition to a Core binding.
    fn lower_value_def(&mut self, value_def: &ValueDef) -> LowerResult<Option<Bind>> {
        // A composition-valued binding with fewer patterns than its type has
        // arrows (`many1TillChar p = fmap T.pack . many1Till p`) must be
        // eta-expanded at the HIR level: once the composition is LOWERED, the
        // partial `fmap T.pack` inside it is a dead value the method-dispatch
        // machinery can no longer see (it lowered to a broken builtin
        // partial). Rewriting `rhs` to `fmap T.pack (many1Till p $eta)`
        // BEFORE lowering lets the ordinary App-chain dispatch handle it.
        let rewritten;
        let value_def = match self.hir_eta_expand_composition(value_def) {
            Some(v) => {
                rewritten = v;
                &rewritten
            }
            None => value_def,
        };
        let join_rewritten;
        let value_def = match self.hir_rewrite_join(value_def) {
            Some(v) => {
                join_rewritten = v;
                &join_rewritten
            }
            None => value_def,
        };
        let mut var = self
            .lookup_var(value_def.id)
            .cloned()
            .ok_or_else(|| LowerError::Internal("missing variable for value def".into()))?;
        // Codegen derives this binding's transformer layer from its TYPE, and
        // a monad written through a synonym hides the transformer behind the
        // synonym's own constructor: `type S = StateT Int IO; go :: S Int`
        // arrives as `App(Con S, Int)`, no layer is detected, and `return`
        // compiles at the ambient IO layer — where it is IDENTITY — so
        // `evalStateT` is handed a raw value instead of a state function.
        // `current_binding_sig` is expanded just below for the same reason.
        var.ty = self.expand_type_aliases(&var.ty);

        // Record the binding's declared type so occurrence-type gaps inside
        // the body can be repaired against the signature (see
        // `current_binding_sig`). Saved/restored because value defs nest.
        let saved_binding_sig = self.current_binding_sig.take();
        // Expand type synonyms ONCE here, not per occurrence: the fallback in
        // dictionary resolution reads this on a hot path.
        let declared = self.lookup_scheme(value_def.id).map(|s| s.ty.clone());
        let override_sig = self.instance_method_sig_override.take();
        self.current_binding_sig = declared
            .filter(|t| !matches!(t, Ty::Error))
            .or(override_sig)
            .map(|t| self.expand_type_aliases(&t));

        // Check if the definition has user-defined class constraints.
        // Only user-defined classes use dictionary-passing; builtin classes
        // (Eq, Ord, Num, Show, etc.) are dispatched via hardcoded codegen.
        let scheme = self.lookup_scheme(value_def.id);
        let user_constraints: Vec<_> = scheme
            .map(|s| {
                s.constraints
                    .iter()
                    .filter(|c| self.constraint_is_dict_passed(c))
                    .cloned()
                    .collect()
            })
            .unwrap_or_default();

        // If there are user-defined class constraints, create dictionary variables
        // and push them into scope BEFORE compiling the body.
        let dict_vars: Vec<(Symbol, Var)> = user_constraints
            .iter()
            .map(|c| {
                let dict_var = self.make_dict_var(c);
                (c.class, dict_var)
            })
            .collect();

        // Push a new dictionary scope and register all dictionaries
        if !dict_vars.is_empty() {
            self.push_dict_scope();
            for ((class_name, dict_var), constraint) in dict_vars.iter().zip(&user_constraints) {
                if constraint.args.is_empty() {
                    self.register_dict(*class_name, dict_var.clone());
                } else {
                    self.register_dict_at(*class_name, constraint.args.clone(), dict_var.clone());
                }
            }
        }

        // Push the declared RESULT type into each equation's right-hand side.
        // A binding's own signature is the only place the concrete stream type
        // appears in `myOLS mb = try (maybe anyOrderedListMarker … mb)`:
        // nothing CALLS this parser at a known type inside the module, so
        // without the hint `anyOrderedListMarker`'s `Stream` dictionary
        // resolves to a null placeholder and the parser is run through it.
        if let Some(sig) = self.current_binding_sig.clone() {
            self.push_sig_into_equations(value_def, &sig);
        }

        // Compile equations to a single expression (now with dictionaries in scope)
        let mut body = self.compile_equations(value_def)?;

        // Pop the dictionary scope
        if !dict_vars.is_empty() {
            self.pop_dict_scope();
        }

        // Align Core arity with the declared type for point-free bindings
        // (`lookupEnv = fmap … . liftIO . …`): the interface records the Core
        // lambda count as the symbol's arity, and importers apply/CAF-call
        // based on it — a 0-lambda function-typed binding makes every
        // importer evaluate it with no arguments (see
        // `eta_expand_point_free_method`).
        //
        // Not a record field SELECTOR: importers declare and call one as a
        // 1-ary function (the field value), so expanding `runStateT` to its
        // type's two arrows made `runStateT m s` in another module pass one
        // argument to a two-parameter definition — the state was a garbage
        // register and the result was off by one application.
        let is_selector = self
            .constructor_map
            .values()
            .any(|c| c.field_names.contains(&value_def.name));
        if !is_selector {
            body = self.eta_expand_point_free_method(body, value_def);
            if let Some(sig) = self.current_binding_sig.clone() {
                Self::type_eta_params(&mut body, &sig);
            }
        }

        // If there are constraints, wrap the body in dictionary lambdas.
        // For example, a function `f :: Num a => a -> a` becomes:
        //   f = \$dNum -> \x -> ... (using $dNum for Num operations)
        if !dict_vars.is_empty() {
            // Add dictionary parameters in reverse order so the first
            // constraint gets the outermost lambda
            for (_, dict_var) in dict_vars.into_iter().rev() {
                body = core::Expr::Lam(dict_var, Box::new(body), value_def.span);
            }
        }

        self.current_binding_sig = saved_binding_sig;
        Ok(Some(Bind::NonRec(var, Box::new(body))))
    }

    /// Lower an instance method that has instance-level constraints.
    ///
    /// For example, in:
    /// ```text
    /// instance Describable a => Describable (Box a) where
    ///   describe (Box x) = "Box(" ++ describe x ++ ")"
    /// ```
    ///
    /// The `describe` method needs a `Describable a` dictionary to call `describe x`.
    /// We wrap the method body: `\$dDescribable -> \(Box x) -> "Box(" ++ describe x ++ ")"`
    /// so that dictionary construction can apply the constraint dict.
    /// Push a binding's declared type into each equation's right-hand side
    /// as the expected type (after peeling one arrow per pattern).
    fn push_sig_into_equations(&mut self, value_def: &ValueDef, sig: &Ty) {
        for eq in &value_def.equations {
            let mut result = sig;
            let mut peeled = 0;
            while peeled < eq.pats.len() {
                let Ty::Fun(_, ret) = result else { break };
                result = ret.as_ref();
                peeled += 1;
            }
            if peeled == eq.pats.len() {
                let result = result.clone();
                crate::expr::propagate_expected_ty(self, &eq.rhs, &result, 0);
            }
        }
    }

    /// The declared type of `class.method` at an instance head: the class's
    /// parameters replaced by the instance's types. Inside `instance Walkable
    /// Inl Blk where query = queryBlk`, this says `queryBlk` is used at
    /// `(Inl -> c) -> Blk -> c` — the only thing that pins `queryBlk`'s
    /// `Walkable a Blk` to `a := Inl`, since typeck records the occurrence
    /// with `a` free. Local classes only (an imported class's method types are
    /// arrow skeletons).
    fn instance_method_sig(&self, class: Symbol, method: Symbol, inst_types: &[Ty]) -> Option<Ty> {
        let params = self.class_registry.class_params.get(&class)?;
        let scheme = self
            .class_registry
            .lookup_class(class)?
            .method_types
            .get(&method)?;
        if params.len() != inst_types.len() {
            return None;
        }
        let mut subst = bhc_types::Subst::new();
        for (p, t) in params.iter().zip(inst_types) {
            subst.insert(p, t.clone());
        }
        Some(subst.apply(&scheme.ty))
    }

    fn lower_instance_method_with_constraints(
        &mut self,
        method_def: &ValueDef,
        inst_constraints: &[Constraint],
        method_level: std::ops::Range<usize>,
    ) -> LowerResult<Option<Bind>> {
        let var = self
            .lookup_var(method_def.id)
            .cloned()
            .ok_or_else(|| LowerError::Internal("missing variable for instance method".into()))?;

        // Create dict variables for each instance constraint
        let dict_vars: Vec<(Symbol, Var)> = inst_constraints
            .iter()
            .map(|c| {
                let dict_var = self.make_dict_var(c);
                (c.class, dict_var)
            })
            .collect();

        // Push dict scope so the method body can reference constraint dicts
        self.push_dict_scope();
        // Registered WITHOUT their argument types, as always: a recorded type
        // makes `in_scope_dict_matches` compare monad heads, and an instance's
        // `Monad m` would stop answering for the instance's own `ParsecT`.
        //
        // Except a constraint on the instance's OWN class: in `instance
        // PandocMonad m => PandocMonad (ParsecT s st m)` that dictionary is for
        // `m`, and with no recorded type it answered every `getsCommonState`
        // and do-block `>>=` in the body — `trace` ran ParsecT actions through
        // ExceptT-over-StateT's bind. Typed, an occurrence at the instance
        // head falls through to the enclosing instance.
        let own_class = self.current_instance_class;
        let traversable_instance = own_class.is_some_and(|c| c.as_str() == "Traversable");
        for (i, ((class_name, dict_var), c)) in dict_vars.iter().zip(inst_constraints).enumerate() {
            if method_level.contains(&i) {
                self.register_method_dict(c, dict_var);
                continue;
            }
            // Several constraints of one class (`instance (SumSize a, SumSize
            // b) => …`) are told apart only by their types: registered
            // untyped, `sumSize :: Tagged a` took `b`'s, the last one.
            let several_of_class = inst_constraints
                .iter()
                .filter(|o| o.class == *class_name)
                .nth(1)
                .is_some();
            // Not the Functor/Applicative/Monad family: their instance bodies
            // (`fmap f (R g) = R (fmap f . g)`) use the inner dictionary at
            // occurrences typeck leaves unrecorded, which a typed entry would
            // refuse. With two of one class (`instance (Functor f, Functor g)
            // => Functor (Two f g)`) there is no choice: untyped, the last
            // one answered for both, and `fmap` at `f` ran `g`'s.
            // A `traverse` whose context has a functor (`instance Traversable
            // f => Traversable (W f)`) runs in another, its own `Applicative`
            // argument: `W <$> traverse g x` took the container's `fmap`.
            // These bodies are checked, so their occurrences are recorded.
            let two_functors = traversable_instance && inst_constraints.len() > 1;
            if (Some(*class_name) == own_class || several_of_class || two_functors)
                && !c.args.is_empty()
                && (two_functors || several_of_class || !self.is_monad_family_class(*class_name))
            {
                self.register_dict_at(*class_name, c.args.clone(), dict_var.clone());
            } else {
                self.register_dict(*class_name, dict_var.clone());
            }
        }

        // The instance head pins the class parameters inside the body — the
        // same signature push `lower_value_def` does (typeck records none for
        // an instance method).
        let saved_binding_sig = self.current_binding_sig.take();
        self.current_binding_sig = self
            .instance_method_sig_override
            .take()
            .map(|t| self.expand_type_aliases(&t));
        if let Some(sig) = self.current_binding_sig.clone() {
            self.push_sig_into_equations(method_def, &sig);
        }
        let saved_context = std::mem::replace(
            &mut self.current_instance_context,
            inst_constraints.to_vec(),
        );

        // Compile the method body (now with constraint dicts in scope)
        let body = self.compile_equations(method_def);
        let instance_sig = std::mem::replace(&mut self.current_binding_sig, saved_binding_sig);
        self.current_instance_context = saved_context;
        let mut body = body?;

        self.pop_dict_scope();

        body = self.eta_expand_point_free_method(body, method_def);
        // Eta-expanded parameters of a point-free method (`sh = show`) take
        // the instance's argument types, so a builtin applied to them is
        // dispatched at the instance type (#30).
        if let Some(sig) = instance_sig {
            Self::type_eta_params(&mut body, &sig);
        }

        // Wrap body with dict lambdas (outermost first)
        for (_, dict_var) in dict_vars.into_iter().rev() {
            body = core::Expr::Lam(dict_var, Box::new(body), method_def.span);
        }

        Ok(Some(Bind::NonRec(var, Box::new(body))))
    }

    /// HIR-level eta expansion for COMPOSITION-valued bindings whose type
    /// has more arrows than the equation has patterns (see `lower_value_def`).
    /// Returns a rewritten ValueDef, or None when not applicable.
    /// Rewrite `join m` to `m >>= \x -> x` at the HIR level.
    ///
    /// `join` is an external constrained function with no implementation; as
    /// a bare occurrence it stubs at runtime (parsec's `notFollowedBy' p =
    /// try $ join $ do … <|> …` — the stub's garbage return propagated as a
    /// null through pandoc's many1TillChar). Rewriting to an ordinary bind
    /// application BEFORE lowering rides the whole existing `>>=` dispatch
    /// machinery (concrete fast paths, generic-m superclass selection,
    /// operand-type dispatch) — a Core-level synthesis via manual dictionary
    /// selection was tried and mis-selected.
    fn hir_rewrite_join(&mut self, value_def: &ValueDef) -> Option<ValueDef> {
        // Cheap pre-scan: does any equation reference a var named `join`?
        fn mentions_join(ctx: &LowerContext, e: &bhc_hir::Expr) -> bool {
            use bhc_hir::Expr as E;
            match e {
                E::Var(r) => ctx.lookup_var(r.def_id).is_some_and(|v| {
                    v.name.as_str() == "join" && !ctx.local_value_defs.contains(&r.def_id)
                }),
                E::App(f, a, _) => mentions_join(ctx, f) || mentions_join(ctx, a),
                E::Lam(_, b, _) => mentions_join(ctx, b),
                E::Let(_, b, _) => mentions_join(ctx, b),
                E::Case(s, alts, _) => {
                    mentions_join(ctx, s) || alts.iter().any(|a| mentions_join(ctx, &a.rhs))
                }
                E::If(c, t, f, _) => {
                    mentions_join(ctx, c) || mentions_join(ctx, t) || mentions_join(ctx, f)
                }
                E::Tuple(es, _) | E::List(es, _) => es.iter().any(|e| mentions_join(ctx, e)),
                _ => false,
            }
        }
        if !value_def
            .equations
            .iter()
            .any(|eq| mentions_join(self, &eq.rhs))
        {
            return None;
        }
        let bind_id = self.find_var_id_by_name(">>=")?;

        fn rewrite(ctx: &mut LowerContext, e: &mut bhc_hir::Expr, bind_id: DefId) {
            use bhc_hir::Expr as E;
            // Recurse first so nested joins rewrite too.
            match e {
                E::App(f, a, _) => {
                    rewrite(ctx, f, bind_id);
                    rewrite(ctx, a, bind_id);
                }
                E::Lam(_, b, _) => rewrite(ctx, b, bind_id),
                E::Let(_, b, _) => rewrite(ctx, b, bind_id),
                E::Case(s, alts, _) => {
                    rewrite(ctx, s, bind_id);
                    for alt in alts {
                        rewrite(ctx, &mut alt.rhs, bind_id);
                    }
                }
                E::If(c, t, f, _) => {
                    rewrite(ctx, c, bind_id);
                    rewrite(ctx, t, bind_id);
                    rewrite(ctx, f, bind_id);
                }
                E::Tuple(es, _) | E::List(es, _) => {
                    for x in es {
                        rewrite(ctx, x, bind_id);
                    }
                }
                _ => {}
            }
            // Then rewrite `join m` heads — both the direct application and
            // the `$`-applied form `join $ m` (join as `$`'s left argument),
            // which is parsec's actual shape (`try $ join $ do ... <|> ...`).
            if let E::App(f, m, span) = e {
                let is_join = matches!(f.as_ref(), E::Var(r) if ctx
                    .lookup_var(r.def_id)
                    .is_some_and(|v| v.name.as_str() == "join" && !ctx.local_value_defs.contains(&r.def_id)));
                let is_dollar_join = matches!(f.as_ref(), E::App(g, h, _)
                    if matches!(g.as_ref(), E::Var(r) if ctx
                        .lookup_var(r.def_id)
                        .is_some_and(|v| v.name.as_str() == "$"))
                    && matches!(h.as_ref(), E::Var(r) if ctx
                        .lookup_var(r.def_id)
                        .is_some_and(|v| v.name.as_str() == "join" && !ctx.local_value_defs.contains(&r.def_id))));
                if is_join || is_dollar_join {
                    let span = *span;
                    let n = ctx.fresh_counter;
                    ctx.fresh_counter += 1;
                    let x_id = DefId::new(1_700_000 + n as usize);
                    let x_name = Symbol::intern("$join_x");
                    let ident = E::Lam(
                        vec![bhc_hir::Pat::Var(x_name, x_id, span)],
                        Box::new(E::Var(bhc_hir::DefRef { def_id: x_id, span })),
                        span,
                    );
                    let bind_var = E::Var(bhc_hir::DefRef {
                        def_id: bind_id,
                        span,
                    });
                    let inner = std::mem::replace(m.as_mut(), E::Tuple(vec![], span));
                    *e = E::App(
                        Box::new(E::App(Box::new(bind_var), Box::new(inner), span)),
                        Box::new(ident),
                        span,
                    );
                }
            }
        }

        let mut vd = value_def.clone();
        for eq in &mut vd.equations {
            let mut rhs = eq.rhs.clone();
            rewrite(self, &mut rhs, bind_id);
            eq.rhs = rhs;
        }
        Some(vd)
    }

    /// Find a registered variable's `DefId` by name (linear scan; used for
    /// low-frequency rewrites only).
    fn find_var_id_by_name(&self, name: &str) -> Option<DefId> {
        self.var_map
            .iter()
            .find(|(_, v)| v.name.as_str() == name)
            .map(|(id, _)| *id)
    }

    fn hir_eta_expand_composition(&mut self, value_def: &ValueDef) -> Option<ValueDef> {
        fn arrows(mut t: &Ty) -> usize {
            let mut n = 0;
            while let Ty::Fun(_, r) = t {
                n += 1;
                t = r.as_ref();
            }
            n
        }
        if value_def.equations.len() != 1 {
            return None;
        }
        let eq = value_def.equations.first()?;
        // The RHS must be a `.`-composition chain (head of the App spine is
        // the composition operator).
        fn is_dot_var(ctx: &LowerContext, e: &bhc_hir::Expr) -> bool {
            if let bhc_hir::Expr::Var(dr) = e {
                ctx.lookup_var(dr.def_id)
                    .is_some_and(|v| v.name.as_str() == ".")
            } else {
                false
            }
        }
        fn is_composition(ctx: &LowerContext, e: &bhc_hir::Expr) -> bool {
            if let bhc_hir::Expr::App(f, _, _) = e {
                if let bhc_hir::Expr::App(g, _, _) = f.as_ref() {
                    return is_dot_var(ctx, g);
                }
            }
            false
        }
        if std::env::var("BHC_DBG_HETA").is_ok() {
            let head_desc = if let bhc_hir::Expr::App(f, _, _) = &eq.rhs {
                if let bhc_hir::Expr::App(g, _, _) = f.as_ref() {
                    if let bhc_hir::Expr::Var(dr) = g.as_ref() {
                        format!(
                            "inner-head var {:?} -> {:?}",
                            dr.def_id,
                            self.lookup_var(dr.def_id).map(|v| v.name.as_str())
                        )
                    } else {
                        "inner-head not var".to_string()
                    }
                } else {
                    "f not app".to_string()
                }
            } else {
                "rhs not app".to_string()
            };
            eprintln!(
                "[heta] {}: pats={} comp={} {}",
                value_def.name,
                eq.pats.len(),
                is_composition(self, &eq.rhs),
                head_desc
            );
        }
        if !is_composition(self, &eq.rhs) {
            return None;
        }
        let arrow_count = value_def
            .sig
            .as_ref()
            .map(|s| arrows(&s.ty))
            .filter(|n| *n > 0)
            .or_else(|| {
                self.lookup_scheme(value_def.id)
                    .map(|s| arrows(&s.ty))
                    .filter(|n| *n > 0)
            })
            .unwrap_or(0);
        let npats = eq.pats.len();
        if arrow_count <= npats {
            return None;
        }
        let missing = arrow_count - npats;
        // The scheme's arrow types, so the fresh params carry their CONCRETE
        // types (`$heta :: ParsecT [Char] () Identity Char`) — downstream
        // argument-type inference pins dictionary resolution from them.
        let param_tys: Vec<Ty> = {
            let mut tys = Vec::new();
            let mut t = self
                .lookup_scheme(value_def.id)
                .map(|s| s.ty.clone())
                .or_else(|| value_def.sig.as_ref().map(|s| s.ty.clone()))
                .unwrap_or(Ty::Error);
            while let Ty::Fun(a, r) = t {
                tys.push(*a);
                t = *r;
            }
            tys
        };
        // Fresh params: synthetic DefIds in a range distinct from real HIR
        // ids and the other synthetic ranges.
        let mut new_pats = eq.pats.clone();
        let mut rhs = eq.rhs.clone();
        for i in 0..missing {
            let pty = param_tys.get(npats + i).cloned().unwrap_or(Ty::Error);
            if std::env::var("BHC_DBG_HETA").is_ok() {
                eprintln!("[heta] {} param {}: {:?}", value_def.name, npats + i, pty);
            }
            let v = self.fresh_var("$heta", pty, eq.span);
            let def_id = DefId::new(1_700_000 + v.id.index());
            self.register_var(def_id, v.clone());
            new_pats.push(bhc_hir::Pat::Var(v.name, def_id, eq.span));
            let arg = bhc_hir::Expr::Var(bhc_hir::DefRef {
                def_id,
                span: eq.span,
            });
            rhs = if i == 0 {
                // Unroll the composition chain: `(f . g) x` → `f (g x)`.
                // Each new App takes the span of the composition node it
                // replaces, which typeck typed (`f . g :: a -> c`): with the
                // equation's span instead, a method in `f` (`fmap T.pack .
                // count n`) had no occurrence type, and its dispatch hopped
                // through the BASE monad's `Monad m` dictionary.
                fn unroll(
                    ctx: &LowerContext,
                    e: bhc_hir::Expr,
                    arg: bhc_hir::Expr,
                    span: bhc_span::Span,
                ) -> bhc_hir::Expr {
                    if let bhc_hir::Expr::App(f, g, comp_span) = &e {
                        if let bhc_hir::Expr::App(dot, lhs, _) = f.as_ref() {
                            if is_dot_var(ctx, dot) {
                                let inner = unroll(ctx, g.as_ref().clone(), arg, span);
                                return bhc_hir::Expr::App(
                                    Box::new(lhs.as_ref().clone()),
                                    Box::new(inner),
                                    *comp_span,
                                );
                            }
                        }
                    }
                    bhc_hir::Expr::App(Box::new(e), Box::new(arg), span)
                }
                unroll(self, rhs, arg, eq.span)
            } else {
                bhc_hir::Expr::App(Box::new(rhs), Box::new(arg), eq.span)
            };
        }
        let mut new_eq = eq.clone();
        new_eq.pats = new_pats;
        new_eq.rhs = rhs;
        let mut out = value_def.clone();
        out.equations = vec![new_eq];
        Some(out)
    }

    /// Eta-expand a point-free instance-method body to its type's arrow count.
    ///
    /// A point-free method binding (`lookupEnv = IO.lookupEnv`) compiles to a
    /// 0-lambda Core bind, so the interface records arity 0 and an importing
    /// module EVALUATES the dictionary slot as a CAF — calling a function
    /// that expects its value arguments with none, which reads garbage
    /// registers (pandoc's PandocMonad PandocIO dict crashed in
    /// `bhc_text_char_count`). Eta-expanding makes the Core arity match how
    /// call sites must apply it. Arrow count comes from the explicit
    /// signature, the typeck scheme, or the RHS occurrence type, in that
    /// order; a 0-arrow (value-typed) method is left alone — it IS a CAF.
    fn eta_expand_point_free_method(
        &mut self,
        body: core::Expr,
        method_def: &ValueDef,
    ) -> core::Expr {
        // Count existing value lambdas: a PARTIALLY point-free binding
        // (`many1TillChar p = fmap T.pack . many1Till p` — one lambda, two
        // arrows) needs the REMAINING arity expanded under them, or its
        // recorded arity under-counts and callers mis-apply.
        let existing = {
            let mut n = 0;
            let mut e = &body;
            while let core::Expr::Lam(_, b, _) = e {
                n += 1;
                e = b.as_ref();
            }
            n
        };
        fn arrows(mut t: &Ty) -> usize {
            let mut n = 0;
            while let Ty::Fun(_, r) = t {
                n += 1;
                t = r.as_ref();
            }
            n
        }
        let dbg = std::env::var("BHC_DBG_ETA").is_ok();
        if dbg {
            let sig_a = method_def.sig.as_ref().map(|s| arrows(&s.ty));
            let sch_a = self.lookup_scheme(method_def.id).map(|s| arrows(&s.ty));
            let occ = method_def
                .equations
                .first()
                .map(|e| e.rhs.span())
                .and_then(|sp| {
                    self.resolved_expr_ty_opt(sp)
                        .or_else(|| self.expr_ty_opt(sp))
                });
            eprintln!(
                "[eta] {}: sig={sig_a:?} scheme={sch_a:?} occ={occ:?}",
                method_def.name
            );
        }
        let arrow_count = method_def
            .sig
            .as_ref()
            .map(|s| arrows(&s.ty))
            .filter(|n| *n > 0)
            .or_else(|| {
                self.lookup_scheme(method_def.id)
                    .map(|s| arrows(&s.ty))
                    .filter(|n| *n > 0)
            })
            .or_else(|| {
                let rhs_span = method_def.equations.first()?.rhs.span();
                self.resolved_expr_ty_opt(rhs_span)
                    .or_else(|| self.expr_ty_opt(rhs_span))
                    .map(|t| arrows(&t))
                    .filter(|n| *n > 0)
            })
            .or_else(|| {
                // The class's declared method signature (local classes carry
                // real schemes; imported classes carry arrow-skeletons from
                // the interface's method arities).
                let class = self.is_class_method(method_def.name)?;
                let info = self.class_registry.lookup_class(class)?;
                info.method_types
                    .get(&method_def.name)
                    .map(|s| arrows(&s.ty))
                    .filter(|n| *n > 0)
            })
            .or_else(|| {
                // A BUILTIN class declares no method types anywhere, so a
                // point-free method of one looks NULLARY: `instance Applicative
                // Box where pure = Box "p"` stayed a partial application of the
                // constructor, and codegen resolves a constructor reference by
                // name — "stub: Box not implemented". These arities are fixed by
                // the class definitions, so they can simply be stated.
                self.is_class_method(method_def.name)
                    .and(builtin_class_method_arity(method_def.name))
            })
            .unwrap_or(0);
        if arrow_count <= existing {
            return body;
        }
        let missing = arrow_count - existing;
        // Applying an argument to a `.`-composition chain unrolls it
        // (`(f . g . h) x` → `f (g (h x))`): the inner partial applications
        // (`map (*2)`, `filter pos`, builtin Text partials) become SATURATED
        // calls that codegen's builtin paths handle — left as a chain, each
        // builtin-as-value falls to a runtime stub.
        fn apply_unrolling_composition(
            body: core::Expr,
            arg: core::Expr,
            span: Span,
        ) -> core::Expr {
            // A `where`-group wraps the composition in a Let — apply inside.
            if let core::Expr::Let(bind, inner, lspan) = body {
                return core::Expr::Let(
                    bind,
                    Box::new(apply_unrolling_composition(*inner, arg, span)),
                    lspan,
                );
            }
            if let core::Expr::App(f, g, _) = &body {
                if let core::Expr::App(dot, lhs, _) = f.as_ref() {
                    if let core::Expr::Var(v, _) = dot.as_ref() {
                        if v.name.as_str() == "." {
                            let inner = apply_unrolling_composition(g.as_ref().clone(), arg, span);
                            return core::Expr::App(
                                Box::new(lhs.as_ref().clone()),
                                Box::new(inner),
                                span,
                            );
                        }
                    }
                }
            }
            core::Expr::App(Box::new(body), Box::new(arg), span)
        }
        let params: Vec<Var> = (0..missing)
            .map(|i| self.fresh_var(&format!("$eta{i}"), Ty::Error, method_def.span))
            .collect();
        // Descend the EXISTING lambdas; expand the missing arity under them.
        fn expand_under(
            body: core::Expr,
            params: &[Var],
            span: Span,
            unroll: &dyn Fn(core::Expr, core::Expr, Span) -> core::Expr,
        ) -> core::Expr {
            if let core::Expr::Lam(v, inner, lspan) = body {
                return core::Expr::Lam(
                    v,
                    Box::new(expand_under(*inner, params, span, unroll)),
                    lspan,
                );
            }
            // Every argument goes inside a wrapping `let` (a dictionary
            // binding), so `(let d = … in (==) x) y` becomes a saturated
            // `let d = … in (==) x y` rather than a partial `==` under a let.
            let mut b = body;
            for p in params {
                let arg = core::Expr::Var(p.clone(), span);
                b = unroll(b, arg, span);
            }
            for p in params.iter().rev() {
                b = core::Expr::Lam(p.clone(), Box::new(b), span);
            }
            b
        }
        expand_under(body, &params, method_def.span, &apply_unrolling_composition)
    }

    /// Give untyped `$eta` parameters of a method's leading lambdas the
    /// argument types of `sig`, at the binder and at every use.
    fn type_eta_params(body: &mut core::Expr, sig: &Ty) {
        let mut sig = sig;
        while let Ty::Forall(_, inner) = sig {
            sig = inner;
        }
        let mut expr = body;
        while let (core::Expr::Lam(param, inner, _), Ty::Fun(arg_ty, rest)) = (expr, sig) {
            if param.name.as_str().starts_with("$eta") && matches!(param.ty, Ty::Error) {
                param.ty = (**arg_ty).clone();
                crate::expr::retype_var_uses(inner, param.id, arg_ty);
            }
            expr = inner.as_mut();
            sig = rest.as_ref();
        }
    }

    /// Lower a default method implementation from a class definition.
    ///
    /// Default methods are special because they implicitly have the class constraint.
    /// For example, in:
    /// ```text
    /// class Eq a where
    ///   (==) :: a -> a -> Bool
    ///   (/=) :: a -> a -> Bool
    ///   x /= y = not (x == y)  -- default
    /// ```
    ///
    /// The default `/=` has an implicit `Eq a` constraint. When lowered, it becomes:
    /// ```text
    /// $default_neq = \$dEq -> \x -> \y -> not (($sel_0 $dEq) x y)
    /// ```
    /// where `$sel_0` selects `(==)` from the Eq dictionary.
    fn lower_default_method(
        &mut self,
        class_def: &bhc_hir::ClassDef,
        default_def: &ValueDef,
    ) -> LowerResult<Option<Bind>> {
        let var = self
            .lookup_var(default_def.id)
            .cloned()
            .ok_or_else(|| LowerError::Internal("missing variable for default method".into()))?;

        // Default methods have the class constraint.
        // Create a constraint for the class with its type parameter.
        // The type parameter is from the class definition.
        let class_constraint = if let Some(type_param) = class_def.params.first() {
            Constraint::new(
                class_def.name,
                Ty::Var(type_param.clone()),
                default_def.span,
            )
        } else {
            // Class with no type parameters - unusual but handle it
            Constraint::new(class_def.name, Ty::Error, default_def.span)
        };

        // Create dictionary variable for the class constraint
        let dict_var = self.make_dict_var(&class_constraint);

        // The method's own constraints come after the class dictionary, the
        // same order an instance's implementation takes them in.
        let method_level: Vec<(Constraint, Var)> = self
            .method_level_dict_constraints(class_def.name, default_def.name)
            .map(|(_, cs)| cs)
            .unwrap_or_default()
            .into_iter()
            .map(|c| {
                let var = self.make_dict_var(&c);
                (c, var)
            })
            .collect();

        // A default signature's own constraints (`(Generic a, GDefault
        // (Rep a)) =>`), taken before the method's: dictionary construction
        // applies them (`default_constraints`), a call passes the method's.
        let signature_level: Vec<(Constraint, Var)> = self
            .class_registry
            .default_constraints
            .get(&(class_def.name, default_def.name))
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .map(|c| {
                let var = self.make_dict_var(&c);
                (c, var)
            })
            .collect();

        // Push dictionary scope and register the class dictionary
        self.push_dict_scope();
        // For the class's own parameters, so that a superclass method used bare
        // (`(>>-) = (>>=)`) finds the dictionary its type names.
        let params = class_def.params.iter().cloned().map(Ty::Var).collect();
        self.register_dict_at(class_def.name, params, dict_var.clone());
        for (c, var) in &method_level {
            self.register_method_dict(c, var);
        }
        for (c, var) in &signature_level {
            self.register_dict_at(c.class, c.args.clone(), var.clone());
        }

        // Compile the default method body (now with class dictionary in scope)
        let prev_default_class = self.current_default_class.replace(class_def.name);
        let body = self.compile_equations(default_def);
        self.current_default_class = prev_default_class;
        let mut body = body?;

        // Pop the dictionary scope
        self.pop_dict_scope();

        // Wrap body in dictionary lambdas: class dictionary outermost, then
        // the default signature's (the instance's dictionary applies them
        // when it is built), then the method's own (passed at each call).
        for (_, var) in method_level.into_iter().rev() {
            body = core::Expr::Lam(var, Box::new(body), default_def.span);
        }
        for (_, var) in signature_level.into_iter().rev() {
            body = core::Expr::Lam(var, Box::new(body), default_def.span);
        }
        body = core::Expr::Lam(dict_var, Box::new(body), default_def.span);

        Ok(Some(Bind::NonRec(var, Box::new(body))))
    }

    /// Register the dictionary of a method's own constraint `c`.
    ///
    /// A `Show`/`Eq`/`Ord`/`Read`-like one is for its variable alone: in `com
    /// a b = show (val a) ++ show b` under `Show b`, the first `show` is at
    /// `Int`. The other classes stay untyped, as an instance's own are.
    fn register_method_dict(&mut self, c: &Constraint, dict: &Var) {
        if self.constraint_is_dict_passed(c)
            && !self.is_user_class(c.class)
            && !self.is_monad_family_class(c.class)
            && !matches!(c.class.as_str(), "Semigroup" | "Monoid")
            && !bhc_types::numeric_class_dict_passed(c.class.as_str())
        {
            self.register_dict_at(c.class, c.args.clone(), dict.clone());
        } else {
            self.register_dict(c.class, dict.clone());
        }
    }

    /// The class whose default method body is being lowered, if any.
    pub fn current_default_class(&self) -> Option<Symbol> {
        self.current_default_class
    }

    /// Create a dictionary variable for a type class constraint.
    ///
    /// The naming convention is `$d<ClassName>` to avoid conflicts with
    /// user-defined variables.
    pub(crate) fn make_dict_var(&mut self, constraint: &bhc_types::Constraint) -> Var {
        let dict_name = format!("$d{}", constraint.class.as_str());
        self.fresh_var(&dict_name, Ty::Error, constraint.span)
    }

    /// Compile multiple equations into a single Core expression.
    ///
    /// For simple definitions like `f = e`, this just lowers the expression.
    /// For pattern-matching definitions like:
    /// ```haskell
    /// f 0 = 1
    /// f n = n * f (n-1)
    /// ```
    /// This compiles to a lambda with a case expression.
    fn compile_equations(&mut self, value_def: &ValueDef) -> LowerResult<core::Expr> {
        if value_def.equations.is_empty() {
            return Err(LowerError::Internal(
                "value definition with no equations".into(),
            ));
        }

        // Simple case: single equation with no patterns
        if value_def.equations.len() == 1 && value_def.equations[0].pats.is_empty() {
            let eq = &value_def.equations[0];
            return lower_expr(self, &eq.rhs);
        }

        // Complex case: multiple equations or patterns
        // Figure out how many arguments the function takes
        let arity = value_def.equations[0].pats.len();

        if arity == 0 {
            // Multiple equations with no arguments - this is an error
            // but we'll just use the first one
            return lower_expr(self, &value_def.equations[0].rhs);
        }

        // Generate fresh variables for each argument.
        // Try to extract parameter types from the function's type signature
        // so that type-directed method resolution can use them.
        let mut param_types: Vec<Ty> = Vec::new();
        // A LOCAL binding has no entry in the scheme table — that is filled for
        // top-level definitions — but `preregister_bindings` does put its type
        // on the binder itself. Without this fallback a `let`-bound function's
        // parameters were `Ty::Error` however it was annotated, so
        // `let d x y = sqrt (x*x + y*y) :: Double` multiplied two boxed doubles
        // on the INTEGER path and printed 0.0, while the identical definition
        // at top level was correct.
        let signature = self
            .lookup_scheme(value_def.id)
            .map(|scheme| scheme.ty.clone())
            .or_else(|| self.lookup_var(value_def.id).map(|v| v.ty.clone()))
            .filter(|ty| !matches!(ty, Ty::Error));
        if let Some(mut ty) = signature {
            for _ in 0..arity {
                if let Ty::Fun(arg_ty, ret_ty) = ty {
                    param_types.push(arg_ty.as_ref().clone());
                    ty = ret_ty.as_ref().clone();
                } else {
                    break;
                }
            }
        }
        let args: Vec<Var> = (0..arity)
            .map(|i| {
                let ty = param_types.get(i).cloned().unwrap_or(Ty::Error);
                self.fresh_var(&format!("arg{i}"), ty, value_def.span)
            })
            .collect();

        // Use decision tree compilation for all multi-equation pattern matching
        let case_expr = self.compile_pattern_match_expr(value_def, &args)?;

        // Wrap in lambdas
        let mut result = case_expr;
        for arg in args.into_iter().rev() {
            result = core::Expr::Lam(arg, Box::new(result), value_def.span);
        }

        Ok(result)
    }

    /// Make a tuple expression from variables.
    /// Compile pattern matching for multiple equations using decision trees.
    ///
    /// Returns a Core expression (case tree) that performs the pattern dispatch.
    fn compile_pattern_match_expr(
        &mut self,
        value_def: &ValueDef,
        args: &[Var],
    ) -> LowerResult<core::Expr> {
        use crate::pattern::compile_match_to_expr;
        compile_match_to_expr(self, value_def, args)
    }
}

impl Default for LowerContext {
    fn default() -> Self {
        Self::new()
    }
}

/// Check if a type contains type variables.
pub(crate) fn has_type_variables(ty: &Ty) -> bool {
    match ty {
        Ty::Var(_) => true,
        Ty::Con(_) | Ty::Prim(_) | Ty::Error => false,
        Ty::App(f, a) | Ty::Fun(f, a) => has_type_variables(f) || has_type_variables(a),
        Ty::Tuple(tys) => tys.iter().any(has_type_variables),
        Ty::List(elem) => has_type_variables(elem),
        Ty::Forall(_, body) => has_type_variables(body),
        Ty::Nat(_) | Ty::TyList(_) => false,
    }
}

/// Extract a human-readable type name from a `Ty` for instance naming.
///
/// Handles flexible instance heads like `Ty::App(Box, a)` → `"Box_a"`,
/// `Ty::List(a)` → `"List_a"`, `Ty::Con(Int)` → `"Int"`, etc.
/// The name of a type's head constructor, walking through applications:
/// `ParsecT s u m` yields `ParsecT`. A variable-headed type has none.
fn head_type_con_name(ty: &Ty) -> Option<Symbol> {
    let mut head = ty;
    while let Ty::App(f, _) = head {
        head = f.as_ref();
    }
    match head {
        Ty::Con(con) => Some(con.name),
        _ => None,
    }
}

pub(crate) fn type_name_for_instance(ty: &Ty) -> String {
    match ty {
        Ty::Con(con) => con.name.as_str().to_string(),
        Ty::App(f, a) => {
            format!(
                "{}_{}",
                type_name_for_instance(f),
                type_name_for_instance(a)
            )
        }
        Ty::List(elem) => format!("List_{}", type_name_for_instance(elem)),
        // A type variable in an instance head is universally quantified — its
        // fresh VarId is assigned per-compilation and differs between the
        // producing and consuming modules. Encoding it by id (`v148` vs
        // `v90174`) made the instance symbol for a multi-parameter head like
        // `ParsecT s u m` mismatch across modules → the consumer stubbed
        // `$instance_pure_ParsecT_v9017x` while the producer defined
        // `$instance_pure_ParsecT_v14x`. Encode all instance-head type
        // variables canonically so both sides agree. (Single `Con` heads like
        // `MyIO` are unaffected — they have no variable in the head.)
        Ty::Var(_) => "v".to_string(),
        Ty::Fun(from, to) => {
            format!(
                "Fun_{}_{}",
                type_name_for_instance(from),
                type_name_for_instance(to)
            )
        }
        Ty::Tuple(elems) => {
            let names: Vec<String> = elems.iter().map(type_name_for_instance).collect();
            format!("Tup_{}", names.join("_"))
        }
        _ => "Unknown".to_string(),
    }
}

/// Make a function's saturated SELF-call lazy where it is an argument of a
/// Monad/Applicative/Alternative method: `go n = p >> go n`.
///
/// Arguments are evaluated eagerly, so building `go 1`'s parser value called
/// `go 1` again before `>>` ever ran, and the recursion never bottomed out —
/// pandoc's `inBalancedBrackets` (reached from `referenceKey` on every
/// paragraph) and any explicitly recursive parser loop overflowed the stack.
/// A method of these classes takes monadic VALUES (heap closures for a user
/// monad), and the apply/force paths evaluate a thunk on first use, so the
/// wrapped call is safe there. `lazify_recursive_parser_calls` covers only
/// dictionary-arity parser CAFs; this covers functions with value
/// parameters, top-level and `let rec`-bound (`where go …`).
///
/// Only method selections from a dictionary (`$sel_N $dMonad…`) and
/// `$instance_<method>_…` heads count: a BUILTIN `>>` may be an effectful
/// monad (IO) whose actions run when evaluated, and deferring one there
/// would reorder or drop effects.
fn lazify_self_recursive_monadic_args(bindings: &mut [Bind]) {
    use rustc_hash::FxHashMap;

    if std::env::var("BHC_NO_LAZIFY").is_ok() {
        return;
    }

    const METHODS: &[&str] = &[">>", ">>=", "*>", "<*", "<|>", "<*>", "mplus"];

    fn lam_arity(mut e: &core::Expr) -> usize {
        let mut n = 0;
        while let core::Expr::Lam(_, body, _) = e {
            n += 1;
            e = body;
        }
        n
    }
    fn has_value_param(mut e: &core::Expr) -> bool {
        while let core::Expr::Lam(v, body, _) = e {
            if !v.name.as_str().starts_with("$d") {
                return true;
            }
            e = body;
        }
        false
    }
    fn is_monadic_method(head: &core::Expr) -> bool {
        match head {
            core::Expr::Var(v, _) => v
                .name
                .as_str()
                .strip_prefix("$instance_")
                .and_then(|rest| rest.split('_').next())
                .is_some_and(|m| METHODS.contains(&m)),
            core::Expr::App(f, d, _) => {
                matches!(f.as_ref(), core::Expr::Var(s, _) if s.name.as_str().starts_with("$sel_"))
                    && matches!(d.as_ref(), core::Expr::Var(dv, _) if {
                        let n = dv.name.as_str();
                        n.contains("Monad") || n.contains("Applicative") || n.contains("Alternative")
                    })
            }
            // A dictionary built in place: `let $dictMonad_… = … in $sel_N …`.
            core::Expr::Let(_, body, _) => is_monadic_method(body),
            _ => false,
        }
    }
    fn is_saturated_cons(e: &core::Expr) -> bool {
        matches!(e, core::Expr::App(f, _, _)
            if matches!(f.as_ref(), core::Expr::App(c, _, _)
                if matches!(c.as_ref(), core::Expr::Var(v, _) if v.name.as_str() == ":")))
    }
    // Keyed by VarId, never by name: pandoc's Markdown reader defines its own
    // `str` and also calls the imported `B.str`, and a name key wrapped
    // `B.str result` as a "self-call" — the Future then held an unforced
    // thunk where `B.toList` read a Seq.
    fn wrap_if_self_call(e: &mut core::Expr, selfs: &FxHashMap<VarId, usize>) {
        let mut head = &*e;
        let mut len = 0;
        while let core::Expr::App(f, _, _) = head {
            head = f;
            len += 1;
        }
        let saturated_self = matches!(head, core::Expr::Var(v, _)
            if len > 0 && selfs.get(&v.id) == Some(&len));
        if saturated_self {
            let span = e.span();
            let inner =
                std::mem::replace(e, core::Expr::Lit(core::Literal::Int(0), Ty::Error, span));
            *e = core::Expr::Lazy(Box::new(inner), span);
        }
    }
    fn rw_spine(e: &mut core::Expr, monadic: bool, selfs: &FxHashMap<VarId, usize>) {
        if let core::Expr::App(f, a, _) = e {
            if monadic {
                wrap_if_self_call(a, selfs);
            }
            rw(a, selfs);
            rw_spine(f, monadic, selfs);
        } else {
            rw(e, selfs);
        }
    }
    fn rw(e: &mut core::Expr, selfs: &FxHashMap<VarId, usize>) {
        match e {
            core::Expr::App(..) => {
                let monadic = {
                    let mut h = &*e;
                    while let core::Expr::App(f, _, _) = h {
                        h = f;
                    }
                    is_monadic_method(h)
                };
                // `n : go (n + 1)`: a self-call in a cons tail is a
                // corecursive producer; evaluating it eagerly never returns.
                // List traversals force tails (`extract_list_tail`), so a
                // thunk there is safe.
                if is_saturated_cons(e) {
                    if let core::Expr::App(_, tail, _) = e {
                        wrap_if_self_call(tail, selfs);
                    }
                }
                rw_spine(e, monadic, selfs);
            }
            core::Expr::Lam(_, b, _) | core::Expr::TyLam(_, b, _) => rw(b, selfs),
            core::Expr::Let(bind, body, _) => match bind.as_mut() {
                Bind::NonRec(_, r) => {
                    rw(r, selfs);
                    rw(body, selfs);
                }
                Bind::Rec(ps) => {
                    let mut inner = selfs.clone();
                    for (v, r) in ps.iter() {
                        if has_value_param(r) {
                            inner.insert(v.id, lam_arity(r));
                        }
                    }
                    for (_, r) in ps.iter_mut() {
                        rw(r, &inner);
                    }
                    rw(body, &inner);
                }
            },
            core::Expr::Case(scrut, alts, _, _) => {
                rw(scrut, selfs);
                for alt in alts {
                    rw(&mut alt.rhs, selfs);
                }
            }
            core::Expr::Lazy(b, _) | core::Expr::Cast(b, _, _) | core::Expr::Tick(_, b, _) => {
                rw(b, selfs)
            }
            _ => {}
        }
    }

    for bind in bindings.iter_mut() {
        let pairs: Vec<(&Var, &mut Box<core::Expr>)> = match bind {
            Bind::NonRec(v, e) => vec![(&*v, e)],
            Bind::Rec(ps) => ps.iter_mut().map(|(v, e)| (&*v, e)).collect(),
        };
        for (v, e) in pairs {
            let mut selfs = FxHashMap::default();
            if has_value_param(e) {
                selfs.insert(v.id, lam_arity(e));
            }
            rw(e.as_mut(), &selfs);
        }
    }
}

/// Break mutual-recursion cycles among top-level PARSER-SHAPED bindings by
/// making cycle-internal calls lazy.
///
/// pandoc's Markdown reader has `block` → `codeBlockFenced` → … →
/// `yamlMetaBlock'` → `parseBlocks` → `block`, where every member is a
/// dictionary-taking function (`\$dPandocMonad -> parser-value`). Building
/// one member's parser VALUE eagerly calls the next member around the cycle,
/// which never terminates (stack overflow in `bhc_force`'s blackhole CAS).
/// The nullary-CAF thunking in codegen cannot see these — they have a
/// (dict) lambda.
///
/// Nodes: top-level bindings whose lambda params are all dictionaries
/// (`$d…`-named), including nullary ones. For every SCC with a cycle,
/// wrap each APPLIED reference to a fellow member inside a member's body in
/// `Expr::Lazy` — codegen thunks it, and the apply/force paths evaluate on
/// first use, exactly like the nullary-CAF thunks.
fn lazify_recursive_parser_calls(bindings: &mut [Bind]) {
    use rustc_hash::{FxHashMap, FxHashSet};

    if std::env::var("BHC_NO_LAZIFY").is_ok() {
        return;
    }

    fn dict_param_count(mut e: &core::Expr) -> Option<usize> {
        let mut n = 0;
        while let core::Expr::Lam(v, body, _) = e {
            if !v.name.as_str().starts_with("$d") {
                return None;
            }
            n += 1;
            e = body;
        }
        Some(n)
    }

    // Collect candidate nodes. Keyed by VarId, never by name: pandoc's
    // Markdown reader defines its own `str` and also calls the imported
    // `B.str`, and a name key made `str` look self-recursive and wrapped the
    // `B.str` call in a thunk nobody forced.
    let mut node_ids: FxHashSet<VarId> = FxHashSet::default();
    let mut arities: FxHashMap<VarId, usize> = FxHashMap::default();
    let mut exprs: Vec<(VarId, &core::Expr)> = Vec::new();
    let mut names: FxHashMap<VarId, Symbol> = FxHashMap::default();
    for bind in bindings.iter() {
        let pairs: Vec<(&Var, &core::Expr)> = match bind {
            Bind::NonRec(v, e) => vec![(v, e.as_ref())],
            Bind::Rec(ps) => ps.iter().map(|(v, e)| (v, e.as_ref())).collect(),
        };
        for (v, e) in pairs {
            if let Some(n) = dict_param_count(e) {
                node_ids.insert(v.id);
                arities.insert(v.id, n);
                exprs.push((v.id, e));
                names.insert(v.id, v.name);
            }
        }
    }
    if node_ids.len() < 2 {
        return;
    }

    // Edges among candidates via referenced VarIds. Top-level ids are unique,
    // so no local binder can shadow one and scoping can be ignored.
    fn referenced_ids(e: &core::Expr, out: &mut FxHashSet<VarId>) {
        match e {
            core::Expr::Var(v, _) => {
                out.insert(v.id);
            }
            core::Expr::App(f, a, _) => {
                referenced_ids(f, out);
                referenced_ids(a, out);
            }
            core::Expr::Lam(_, b, _)
            | core::Expr::TyLam(_, b, _)
            | core::Expr::TyApp(b, _, _)
            | core::Expr::Lazy(b, _)
            | core::Expr::Cast(b, _, _)
            | core::Expr::Tick(_, b, _) => referenced_ids(b, out),
            core::Expr::Let(bind, body, _) => {
                match bind.as_ref() {
                    Bind::NonRec(_, r) => referenced_ids(r, out),
                    Bind::Rec(ps) => {
                        for (_, r) in ps {
                            referenced_ids(r, out);
                        }
                    }
                }
                referenced_ids(body, out);
            }
            core::Expr::Case(scrut, alts, _, _) => {
                referenced_ids(scrut, out);
                for alt in alts {
                    referenced_ids(&alt.rhs, out);
                }
            }
            _ => {}
        }
    }
    let ids_vec: Vec<VarId> = exprs.iter().map(|(n, _)| *n).collect();
    let mut deps: Vec<Vec<usize>> = Vec::with_capacity(exprs.len());
    for (_, e) in &exprs {
        let mut fvs = FxHashSet::default();
        referenced_ids(e, &mut fvs);
        let d: Vec<usize> = ids_vec
            .iter()
            .enumerate()
            .filter(|(_, n)| fvs.contains(n))
            .map(|(j, _)| j)
            .collect();
        deps.push(d);
    }

    // Tarjan SCC (iterative).
    let n = exprs.len();
    let mut index = vec![usize::MAX; n];
    let mut low = vec![0usize; n];
    let mut on_stack = vec![false; n];
    let mut stack: Vec<usize> = Vec::new();
    let mut counter = 0usize;
    let mut cycle_members: FxHashSet<VarId> = FxHashSet::default();
    let mut call_stack: Vec<(usize, usize)> = Vec::new();
    for start in 0..n {
        if index[start] != usize::MAX {
            continue;
        }
        call_stack.push((start, 0));
        index[start] = counter;
        low[start] = counter;
        counter += 1;
        stack.push(start);
        on_stack[start] = true;
        while let Some(&mut (node, ref mut ei)) = call_stack.last_mut() {
            if *ei < deps[node].len() {
                let next = deps[node][*ei];
                *ei += 1;
                if index[next] == usize::MAX {
                    call_stack.push((next, 0));
                    index[next] = counter;
                    low[next] = counter;
                    counter += 1;
                    stack.push(next);
                    on_stack[next] = true;
                } else if on_stack[next] && index[next] < low[node] {
                    low[node] = index[next];
                }
            } else {
                call_stack.pop();
                if let Some(&(parent, _)) = call_stack.last() {
                    if low[node] < low[parent] {
                        low[parent] = low[node];
                    }
                }
                if low[node] == index[node] {
                    let mut comp = Vec::new();
                    while let Some(top) = stack.pop() {
                        on_stack[top] = false;
                        comp.push(top);
                        if top == node {
                            break;
                        }
                    }
                    let self_loop = comp.len() == 1 && deps[comp[0]].contains(&comp[0]);
                    if comp.len() > 1 || self_loop {
                        for m in comp {
                            cycle_members.insert(ids_vec[m]);
                        }
                    }
                }
            }
        }
    }
    if cycle_members.is_empty() {
        return;
    }
    if std::env::var("BHC_DBG_CAFS").is_ok() {
        let mut member_names: Vec<&str> =
            cycle_members.iter().map(|id| names[id].as_str()).collect();
        member_names.sort_unstable();
        eprintln!("[lazify] parser cycle members: {:?}", member_names);
    }

    // Rewrite applied references to cycle members inside cycle members.
    fn spine_head_id(e: &core::Expr) -> Option<(VarId, usize)> {
        fn go(e: &core::Expr, len: usize) -> Option<(VarId, usize)> {
            match e {
                core::Expr::App(f, _, _) => go(f, len + 1),
                core::Expr::Var(v, _) => Some((v.id, len)),
                _ => None,
            }
        }
        go(e, 0)
    }
    fn rewrite(e: &mut core::Expr, members: &FxHashSet<VarId>, arities: &FxHashMap<VarId, usize>) {
        // Wrap an EXACT dict-arity cycle-member call — the "construct the
        // parser value" form. Over-applications (the CPS parser value applied
        // to state/continuations) must stay eager: wrapping them captures raw
        // char/int arguments in a thunk env, which the eval path derefs as
        // pointers (crashed forcing 0xd = '\r').
        if let core::Expr::App(..) = e {
            if let Some((h, len)) = spine_head_id(e) {
                if members.contains(&h) && arities.get(&h) == Some(&len) {
                    let span = match e {
                        core::Expr::App(_, _, s) => *s,
                        _ => unreachable!(),
                    };
                    let inner = std::mem::replace(
                        e,
                        core::Expr::Lit(core::Literal::Int(0), Ty::Error, span),
                    );
                    *e = core::Expr::Lazy(Box::new(inner), span);
                    return;
                }
            }
        }
        match e {
            core::Expr::App(f, a, _) => {
                rewrite(f, members, arities);
                rewrite(a, members, arities);
            }
            core::Expr::Lam(_, b, _) | core::Expr::TyLam(_, b, _) => rewrite(b, members, arities),
            core::Expr::Let(bind, body, _) => {
                match bind.as_mut() {
                    Bind::NonRec(_, r) => rewrite(r, members, arities),
                    Bind::Rec(ps) => {
                        for (_, r) in ps {
                            rewrite(r, members, arities);
                        }
                    }
                }
                rewrite(body, members, arities);
            }
            core::Expr::Case(scrut, alts, _, _) => {
                rewrite(scrut, members, arities);
                for alt in alts {
                    rewrite(&mut alt.rhs, members, arities);
                }
            }
            core::Expr::Lazy(b, _) | core::Expr::Cast(b, _, _) | core::Expr::Tick(_, b, _) => {
                rewrite(b, members, arities)
            }
            _ => {}
        }
    }
    for bind in bindings.iter_mut() {
        let pairs: Vec<(&Var, &mut Box<core::Expr>)> = match bind {
            Bind::NonRec(v, e) => vec![(&*v, e)],
            Bind::Rec(ps) => ps.iter_mut().map(|(v, e)| (&*v, e)).collect(),
        };
        for (v, e) in pairs {
            if cycle_members.contains(&v.id) {
                rewrite(e.as_mut(), &cycle_members, &arities);
            }
        }
    }
}

/// Whether `ty`'s HEAD is a type constructor for which `class_name` has an
/// instance. See the concreteness gate in `select_method_by_result_type`.
fn head_is_concrete_with_instance(ctx: &LowerContext, class_name: Symbol, ty: &Ty) -> bool {
    fn head(t: &Ty) -> &Ty {
        match t {
            Ty::App(f, _) => head(f),
            other => other,
        }
    }
    let Ty::Con(_) = head(ty) else {
        return false;
    };
    ctx.class_registry
        .resolve_instance(class_name, ty)
        .is_some()
}

/// Give an instance method's bare `return`/`pure`/`>>=`/`>>` heads the
/// INSTANCE's type as their result.
///
/// Typeck records nothing for them — an instance method body is the one place
/// with no other source of the monad — so codegen chose the ambient layer,
/// where `return` is the identity. `instance Monoid (Future s a)` writing
/// `mempty = return mempty` then handed `runF` a plain list, and every block
/// pandoc parsed called it as a function. Only an untyped head is touched, so
/// a recorded type always wins.
fn annotate_monad_head_tys(bind: &mut Bind, inst_ty: &Ty) {
    fn go(e: &mut core::Expr, inst_ty: &Ty) {
        match e {
            core::Expr::Var(v, _) => {
                if matches!(v.name.as_str(), "return" | "pure" | ">>=" | ">>")
                    && matches!(v.ty, Ty::Error)
                {
                    v.ty = Ty::Fun(Box::new(Ty::Error), Box::new(inst_ty.clone()));
                }
            }
            core::Expr::App(f, a, _) => {
                go(f, inst_ty);
                go(a, inst_ty);
            }
            core::Expr::Lam(_, body, _) => go(body, inst_ty),
            core::Expr::Let(b, body, _) => {
                match b.as_mut() {
                    Bind::NonRec(_, rhs) => go(rhs, inst_ty),
                    Bind::Rec(bs) => {
                        for (_, rhs) in bs {
                            go(rhs, inst_ty);
                        }
                    }
                }
                go(body, inst_ty);
            }
            core::Expr::Case(scrut, alts, _, _) => {
                go(scrut, inst_ty);
                for alt in alts {
                    go(&mut alt.rhs, inst_ty);
                }
            }
            _ => {}
        }
    }
    match bind {
        Bind::NonRec(_, rhs) => go(rhs, inst_ty),
        Bind::Rec(bs) => {
            for (_, rhs) in bs {
                go(rhs, inst_ty);
            }
        }
    }
}

/// The stand-in for a dictionary that did not resolve.
///
/// It reaches the runtime as the tagged small integer `0x1`, which is why so
/// many crashes in this campaign read `word0=0x1` or "misaligned pointer …
/// is 0x1" — a class method selected out of it, or a constrained parser run
/// through it. Nothing warns by default (dead code resolves nothing, and
/// warning on it would bury the pandoc sweep); `BHC_DBG_NULLDICT=1` prints the
/// The arity of a method of a BUILTIN class, which no interface declares and no
/// local `class` statement either. Only the methods whose arity is fixed by the
/// class definition and unambiguous; `mempty` and the like are deliberately
/// absent, being nullary.
fn builtin_class_method_arity(name: Symbol) -> Option<usize> {
    Some(match name.as_str() {
        "pure" | "return" | "mconcat" => 1,
        "fmap" | "<$>" | "<$" | "<*>" | "*>" | "<*" | ">>=" | ">>" | "=<<" | "<|>" | "mplus"
        | "mappend" | "<>" => 2,
        _ => return None,
    })
}

/// class, the types it was wanted at, and the span instead.
pub(crate) fn null_dict_placeholder(class: Symbol, args: &[Ty], span: Span) -> core::Expr {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *ON.get_or_init(|| std::env::var_os("BHC_DBG_NULLDICT").is_some()) {
        let tys: Vec<String> = args.iter().map(crate::expr::dbg_ty).collect();
        eprintln!(
            "[null-dict] {} [{}] at {:?}",
            class.as_str(),
            tys.join(", "),
            span
        );
    }
    core::Expr::Lit(core::Literal::Int(0), Ty::Error, span)
}

/// The dictionary reached from `var` by following superclass slots.
fn superclass_selection(var: &Var, path: &[usize], span: Span) -> core::Expr {
    path.iter()
        .fold(core::Expr::Var(var.clone(), span), |dict, slot| {
            let selector = Var {
                name: Symbol::intern(&format!("$sel_{slot}")),
                id: VarId::new(*slot),
                ty: Ty::Error,
                checked_ty: Ty::Error,
            };
            core::Expr::App(
                Box::new(core::Expr::Var(selector, span)),
                Box::new(dict),
                span,
            )
        })
}

/// Whether a constraint of a builtin class is passed as a dictionary: the part
/// of [`LowerContext::constraint_is_dict_passed`] that needs no class
/// registry.
fn builtin_constraint_is_dict_passed(c: &Constraint) -> bool {
    (crate::dictionary::is_desc_dict_class(c.class.as_str())
                && crate::dictionary::builtin_show_dicts_enabled()
                && matches!(c.args.first(), Some(Ty::Var(_))))
            || (c.class.as_str() == "Read"
                && crate::dictionary::builtin_show_dicts_enabled()
                && matches!(c.args.first(), Some(Ty::Var(_))))
            || (c.class.as_str() == "Storable" && matches!(c.args.first(), Some(Ty::Var(_))))
            // A type's runtime representation, for `cast` (#185).
            || (c.class.as_str() == "Typeable" && matches!(c.args.first(), Some(Ty::Var(_))))
            // The type-level number (`natVal`).
            || (c.class.as_str() == "KnownNat" && !c.args.is_empty())
            // The list of a container's elements.
            || (matches!(c.class.as_str(), "Foldable" | "Traversable")
                && crate::dictionary::foldable_dicts_enabled()
                && matches!(c.args.first(), Some(Ty::Var(_))))
            || (crate::dictionary::monad_witness_enabled()
                && matches!(
                    c.class.as_str(),
                    "Functor" | "Monad" | "Applicative" | "MonadPlus" | "Alternative" | "MonadFail"
                )
                && matches!(c.args.first(), Some(Ty::Var(_))))
            || (value_class_dicts_enabled()
                && matches!(c.class.as_str(), "Semigroup" | "Monoid")
                && matches!(c.args.first(), Some(Ty::Var(_))))
            || (bhc_types::numeric_class_dict_passed(c.class.as_str())
                && matches!(c.args.first(), Some(Ty::Var(_))))
}

/// Whether an existential constructor stores a dictionary for this constraint
/// of its context. The module declaring the constructor and those importing it
/// decide it alike, or they disagree on where its fields are.
#[must_use]
pub fn existential_constraint_is_stored(c: &Constraint) -> bool {
    !c.args.is_empty()
        && (!crate::dictionary::is_builtin_class_name(c.class.as_str())
            || builtin_constraint_is_dict_passed(c))
}

/// Whether a binding polymorphic in a `Semigroup`/`Monoid` VALUE type takes
/// that class's dictionary. Without one, `<>`/`mempty`/`mconcat` inside
/// `qsum :: Monoid c => …` fell back to the codegen builtins, which assume a
/// list — so pandoc's `query` over `Min Int` (section levels) or `Text`
/// (`stringify`) walked the values as cons cells. `BHC_VALUE_CLASS_DICTS=0`
/// opts out.
pub(crate) fn value_class_dicts_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !matches!(std::env::var("BHC_VALUE_CLASS_DICTS").as_deref(), Ok("0")))
}

/// Whether class methods' own constraints are dictionary-passed (see
/// `LowerContext::method_level_is_dict_passed`). `BHC_METHOD_LEVEL_DICTS=0`
/// opts out.
pub(crate) fn method_level_dicts_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !matches!(std::env::var("BHC_METHOD_LEVEL_DICTS").as_deref(), Ok("0")))
}

/// Whether `BHC_DBG_ML` tracing is on, read once.
pub(crate) fn ml_dbg() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("BHC_DBG_ML").is_some())
}

/// Whether an instance head position can match what a constraint wants, with a
/// bare type variable on either side matching anything. Structural: `[tok]`
/// does not match `Sources`, even though it contains a variable.
fn ty_compatible(inst: &Ty, want: &Ty) -> bool {
    match (inst, want) {
        (Ty::Var(_), _) | (_, Ty::Var(_)) | (Ty::Error, _) | (_, Ty::Error) => true,
        (Ty::Con(a), Ty::Con(b)) => a.name == b.name,
        (Ty::Prim(a), Ty::Prim(b)) => a == b,
        (Ty::App(f1, a1), Ty::App(f2, a2)) | (Ty::Fun(f1, a1), Ty::Fun(f2, a2)) => {
            ty_compatible(f1, f2) && ty_compatible(a1, a2)
        }
        (Ty::List(a), Ty::List(b)) => ty_compatible(a, b),
        (Ty::Tuple(xs), Ty::Tuple(ys)) => {
            xs.len() == ys.len() && xs.iter().zip(ys).all(|(x, y)| ty_compatible(x, y))
        }
        _ => false,
    }
}

/// Expand the synonyms of `aliases` in `ty` (recursively, depth-capped): the
/// head of an application spine naming an alias with enough arguments is
/// replaced by the alias body with its parameters substituted. With
/// `expand_string`, the language's own `String` becomes `[Char]` too.
/// The names the type checker registers as synonyms without a declaration
/// (`bhc-typeck`'s `lib.rs`): a library's, or an approximation (`Seq a` as a
/// list). As a field's type one of these may as well be a data type of its
/// own, here or in an imported module, so deriving leaves it.
const APPROXIMATED_TYPES: &[&str] = &[
    "Attr",
    "Attribute",
    "CString",
    "CStringLen",
    "ColSpec",
    "Html",
    "Markup",
    "NonEmpty",
    "Parsec",
    "ReadS",
    "Seq",
    "ShowS",
    "SourceLine",
    "String",
    "SyntaxMap",
    "Target",
    "Token",
];

pub(crate) fn expand_aliases_in(
    aliases: &FxHashMap<Symbol, (Vec<bhc_types::TyVar>, Ty)>,
    ty: &Ty,
    depth: u32,
    expand_string: bool,
) -> Ty {
    if depth > 16 {
        return ty.clone();
    }
    // Collect the application spine.
    let mut head = ty;
    let mut args: Vec<&Ty> = Vec::new();
    while let Ty::App(f, a) = head {
        args.push(a.as_ref());
        head = f.as_ref();
    }
    args.reverse();
    if let Ty::Con(tc) = head {
        // `String` is a synonym of the language itself, declared in no
        // module, so it never reaches the alias map. Left unexpanded it
        // matches neither `[Char]` in an occurrence type nor the
        // `Stream [tok] m tok` instance head, and a parser declared
        // `ParsecT String () m Char` ends up passed with NO dictionaries.
        if expand_string
            && tc.name.as_str() == "String"
            && args.is_empty()
            && !aliases.contains_key(&tc.name)
        {
            return Ty::List(Box::new(Ty::Con(bhc_types::TyCon::new(
                Symbol::intern("Char"),
                bhc_types::Kind::Star,
            ))));
        }
        if let Some((params, rhs)) = aliases.get(&tc.name) {
            if params.len() <= args.len() {
                let mut s = bhc_types::Subst::new();
                for (p, a) in params.iter().zip(&args) {
                    s.insert(p, (*a).clone());
                }
                let expanded = s.apply(rhs);
                let rebuilt = args[params.len()..].iter().fold(expanded, |acc, a| {
                    Ty::App(Box::new(acc), Box::new((*a).clone()))
                });
                return expand_aliases_in(aliases, &rebuilt, depth + 1, expand_string);
            }
        }
    }
    match ty {
        Ty::App(f, a) => Ty::App(
            Box::new(expand_aliases_in(aliases, f, depth + 1, expand_string)),
            Box::new(expand_aliases_in(aliases, a, depth + 1, expand_string)),
        ),
        Ty::Fun(a, b) => Ty::Fun(
            Box::new(expand_aliases_in(aliases, a, depth + 1, expand_string)),
            Box::new(expand_aliases_in(aliases, b, depth + 1, expand_string)),
        ),
        Ty::List(t) => Ty::List(Box::new(expand_aliases_in(
            aliases,
            t,
            depth + 1,
            expand_string,
        ))),
        Ty::Tuple(ts) => Ty::Tuple(
            ts.iter()
                .map(|t| expand_aliases_in(aliases, t, depth + 1, expand_string))
                .collect(),
        ),
        other => other.clone(),
    }
}

/// Expand, in every type a Core module carries for codegen, the synonyms whose
/// body is a builtin monad transformer — `type Inner = ExceptT String (StateT
/// Int IO)`.
///
/// Codegen picks a transformer's implementation from the TYPE of the action
/// (`evalStateT m s` reads `m`'s inner monad), and a synonym's own name tells
/// it nothing: `StateT Int Inner Int` ran as `StateT Int IO`, applying the
/// computation to one state where the ExceptT-over-StateT stack expects two.
/// Only these synonyms are expanded: expanding every synonym (`String` among
/// them) changes the representation codegen infers for unrelated values.
pub(crate) fn expand_transformer_synonyms(
    bindings: &mut [Bind],
    aliases: &FxHashMap<Symbol, (Vec<bhc_types::TyVar>, Ty)>,
) {
    fn head_name(ty: &Ty) -> Option<&str> {
        let mut head = ty;
        while let Ty::App(f, _) = head {
            head = f.as_ref();
        }
        match head {
            Ty::Con(c) => Some(c.name.as_str()),
            _ => None,
        }
    }
    // Library transformers need no codegen representation hints.
    if bhc_types::io_closure_mode() {
        return;
    }
    let transformer: FxHashMap<Symbol, (Vec<bhc_types::TyVar>, Ty)> = aliases
        .iter()
        .filter(|(_, (_, rhs))| {
            let body = expand_aliases_in(aliases, rhs, 0, false);
            matches!(
                head_name(&body),
                Some("StateT" | "ReaderT" | "ExceptT" | "WriterT")
            )
        })
        .map(|(k, v)| (*k, v.clone()))
        .collect();
    if transformer.is_empty() {
        return;
    }
    let fix = |ty: &mut Ty| *ty = expand_aliases_in(&transformer, ty, 0, false);
    fn walk_bind(b: &mut Bind, fix: &dyn Fn(&mut Ty)) {
        match b {
            Bind::NonRec(v, e) => {
                fix(&mut v.ty);
                walk_expr(e, fix);
            }
            Bind::Rec(pairs) => {
                for (v, e) in pairs {
                    fix(&mut v.ty);
                    walk_expr(e, fix);
                }
            }
        }
    }
    fn walk_expr(e: &mut core::Expr, fix: &dyn Fn(&mut Ty)) {
        use core::Expr as E;
        match e {
            E::Var(v, _) => fix(&mut v.ty),
            E::Lit(..) | E::Type(..) | E::Coercion(..) => {}
            E::App(f, a, _) => {
                walk_expr(f, fix);
                walk_expr(a, fix);
            }
            E::TyApp(f, t, _) => {
                walk_expr(f, fix);
                fix(t);
            }
            E::Lam(v, body, _) => {
                fix(&mut v.ty);
                walk_expr(body, fix);
            }
            E::TyLam(_, body, _) | E::Lazy(body, _) | E::Cast(body, _, _) | E::Tick(_, body, _) => {
                walk_expr(body, fix);
            }
            E::Let(b, body, _) => {
                walk_bind(b, fix);
                walk_expr(body, fix);
            }
            E::Case(scrut, alts, ty, _) => {
                walk_expr(scrut, fix);
                fix(ty);
                for alt in alts {
                    for v in &mut alt.binders {
                        fix(&mut v.ty);
                    }
                    walk_expr(&mut alt.rhs, fix);
                }
            }
        }
    }
    for b in bindings {
        walk_bind(b, &fix);
    }
}

/// Spell every list type as `Ty::List`. A resolved type can carry the
/// constructor form `[] a` (`App(Con "[]", a)`) where instance heads and
/// declared types use `Ty::List`, and the two never match: `MonadReader
/// ([] Int, Int) (RWST ([Int], Int) …)` found no instance, so `asks` ran
/// without a dictionary. Only for matching a scheme to find dictionaries:
/// monad-head dispatch recognises the list monad by its `[]` constructor.
pub(crate) fn canonical_list_spelling(ty: &Ty) -> Ty {
    match ty {
        Ty::App(f, a) => {
            if let Ty::Con(tc) = f.as_ref() {
                if tc.name.as_str() == "[]" {
                    return Ty::List(Box::new(canonical_list_spelling(a)));
                }
            }
            Ty::App(
                Box::new(canonical_list_spelling(f)),
                Box::new(canonical_list_spelling(a)),
            )
        }
        Ty::Fun(a, r) => Ty::Fun(
            Box::new(canonical_list_spelling(a)),
            Box::new(canonical_list_spelling(r)),
        ),
        Ty::List(e) => Ty::List(Box::new(canonical_list_spelling(e))),
        Ty::Tuple(es) => Ty::Tuple(es.iter().map(canonical_list_spelling).collect()),
        Ty::Forall(vs, b) => Ty::Forall(vs.clone(), Box::new(canonical_list_spelling(b))),
        other => other.clone(),
    }
}
/// The methods of `Storable`, in its dictionary's order.
pub(crate) const STORABLE_METHODS: &[&str] = &[
    "sizeOf",
    "alignment",
    "peekElemOff",
    "pokeElemOff",
    "peekByteOff",
    "pokeByteOff",
    "peek",
    "poke",
];

/// Whether `ty` mentions GHC.Generics' `Rep` (as a type constructor).
fn mentions_generic_rep(ty: &Ty) -> bool {
    match ty {
        Ty::Con(c) => c.name.as_str() == "Rep",
        Ty::App(f, a) | Ty::Fun(f, a) => mentions_generic_rep(f) || mentions_generic_rep(a),
        Ty::List(x) => mentions_generic_rep(x),
        Ty::Tuple(xs) => xs.iter().any(mentions_generic_rep),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fresh_var() {
        let mut ctx = LowerContext::new();
        let v1 = ctx.fresh_var("x", Ty::Error, Span::default());
        let v2 = ctx.fresh_var("x", Ty::Error, Span::default());
        assert_ne!(v1.id, v2.id);
    }
}
