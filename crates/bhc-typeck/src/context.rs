//! Type checking context and state management.
//!
//! This module provides the main type checking context [`TyCtxt`] which
//! manages all state during type inference including:
//!
//! - Fresh type variable generation
//! - Substitution accumulation
//! - Type environment management
//! - Diagnostic collection

use bhc_diagnostics::{Diagnostic, DiagnosticHandler, FullSpan};
use bhc_hir::{
    Binding, ClassDef, ConFields, DataDef, DefId, Equation, InstanceDef, Item, Module, NewtypeDef,
    Pat, ValueDef,
};
use bhc_intern::Symbol;
use bhc_span::{FileId, Span};
use bhc_types::{Constraint, Kind, Scheme, Subst, Ty, TyCon, TyVar};
use rustc_hash::FxHashMap;

use crate::binding_groups::BindingGroup;
use crate::builtins::{Builtins, BUILTIN_TYVAR_F, BUILTIN_TYVAR_M};
use crate::diagnostics;
use crate::env::{ClassInfo, InstanceInfo, TypeEnv};
use crate::TypedModule;

/// Whether `name` is one of the standard integral types.
fn is_integral_type_name(name: &str) -> bool {
    matches!(
        name,
        "Int"
            | "Integer"
            | "Word"
            | "Natural"
            | "Int8"
            | "Int16"
            | "Int32"
            | "Int64"
            | "Word8"
            | "Word16"
            | "Word32"
            | "Word64"
    )
}

/// A standard class and its superclasses, or `None` for any other class.
fn standard_class_closure(class: &str) -> Option<&'static [&'static str]> {
    Some(match class {
        "Eq" => &["Eq"],
        "Ord" => &["Ord", "Eq"],
        "Show" => &["Show"],
        "Enum" => &["Enum"],
        "Bounded" => &["Bounded"],
        "Num" => &["Num"],
        "Real" => &["Real", "Num", "Ord", "Eq"],
        "Integral" => &["Integral", "Real", "Enum", "Num", "Ord", "Eq"],
        "Fractional" => &["Fractional", "Num"],
        "Floating" => &["Floating", "Fractional", "Num"],
        "RealFrac" => &["RealFrac", "Real", "Fractional", "Num", "Ord", "Eq"],
        "RealFloat" => &[
            "RealFloat",
            "RealFrac",
            "Floating",
            "Real",
            "Fractional",
            "Num",
            "Ord",
            "Eq",
        ],
        _ => return None,
    })
}

/// The type of `mask`'s `restore` argument, `forall a. IO a -> IO a`.
pub(crate) fn rank2_restore(io_con: TyCon) -> Ty {
    let a = TyVar::new_star(0xFFFF_0010);
    let io_a = Ty::App(Box::new(Ty::Con(io_con)), Box::new(Ty::Var(a.clone())));
    Ty::Forall(vec![a], Box::new(Ty::fun(io_a.clone(), io_a)))
}

/// Names for a signature's type variables in an error message, `a`, `b`, …
/// in order of appearance: the variables themselves carry only ids.
pub(crate) fn signature_variable_names(vars: &[TyVar]) -> FxHashMap<u32, String> {
    vars.iter()
        .enumerate()
        .map(|(i, v)| {
            let name = match u8::try_from(i) {
                Ok(i) if i < 26 => char::from(b'a' + i).to_string(),
                _ => format!("t{i}"),
            };
            (v.id, name)
        })
        .collect()
}

/// `ty` with the named type variables written as their names, for printing.
pub(crate) fn rename_vars(ty: &Ty, names: &FxHashMap<u32, String>) -> Ty {
    match ty {
        Ty::Var(v) => names.get(&v.id).map_or_else(
            || ty.clone(),
            |name| Ty::Con(TyCon::new(Symbol::intern(name), v.kind.clone())),
        ),
        Ty::App(a, b) => Ty::App(
            Box::new(rename_vars(a, names)),
            Box::new(rename_vars(b, names)),
        ),
        Ty::Fun(a, b) => Ty::Fun(
            Box::new(rename_vars(a, names)),
            Box::new(rename_vars(b, names)),
        ),
        Ty::List(e) => Ty::List(Box::new(rename_vars(e, names))),
        Ty::Tuple(es) => Ty::Tuple(es.iter().map(|e| rename_vars(e, names)).collect()),
        Ty::Forall(vs, body) => Ty::Forall(vs.clone(), Box::new(rename_vars(body, names))),
        other => other.clone(),
    }
}

/// Extract the name of the head type constructor of a type, for recognizing
/// container types regardless of how many arguments are applied.
///
/// Examples: `[]` and `[a]` → `"[]"`, `Maybe` → `"Maybe"`, `Either e` and
/// `Either e a` → `"Either"`, `(a, b)` → `"(,)"`. Returns `None` for type
/// variables, functions, and other non-constructor-headed types.
fn container_head_name(ty: &Ty) -> Option<&str> {
    match ty {
        Ty::Con(tycon) => Some(tycon.name.as_str()),
        Ty::List(_) => Some("[]"),
        Ty::Tuple(_) => Some("(,)"),
        Ty::App(f, _) => container_head_name(f),
        _ => None,
    }
}

/// The first id [`TyVarGen`] hands out.
///
/// A type variable written in the source is identified by its name's
/// interned symbol (`a` in every signature is one id), and symbols are
/// numbered from 0. Fresh inference variables counted from 0 too, so the
/// 44th fresh variable of a module was the same variable as every `a`:
/// solving it solved the signatures' `a` (#97). Fresh ids start above any
/// symbol and below the builtin schemes' reserved ids (`0xFFFF_0000`).
pub const FIRST_FRESH_TYVAR: u32 = 0x4000_0000;

/// Generator for fresh type variables.
///
/// Produces unique type variable IDs during type inference.
#[derive(Debug)]
pub struct TyVarGen {
    next_id: u32,
}

impl Default for TyVarGen {
    fn default() -> Self {
        Self {
            next_id: FIRST_FRESH_TYVAR,
        }
    }
}

impl TyVarGen {
    /// Create a new type variable generator.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Generate a fresh type variable with kind `*`.
    #[must_use]
    pub fn fresh(&mut self) -> TyVar {
        let id = self.next_id;
        self.next_id += 1;
        TyVar::new_star(id)
    }

    /// Generate a fresh type variable with the given kind.
    #[must_use]
    pub fn fresh_with_kind(&mut self, kind: Kind) -> TyVar {
        let id = self.next_id;
        self.next_id += 1;
        TyVar::new(id, kind)
    }
}

/// The main type checking context.
///
/// This struct holds all state needed during type inference for a module.
/// It manages type variables, substitutions, the type environment, and
/// error diagnostics.
#[derive(Debug)]
pub struct TyCtxt {
    /// Generator for fresh type variables.
    ty_var_gen: TyVarGen,

    /// Current substitution (accumulated unification results).
    pub(crate) subst: Subst,

    /// Type environment (bindings in scope).
    pub(crate) env: TypeEnv,

    /// The names of the let/where group being generalized. Their own
    /// monomorphic entries in the innermost scope must not count as the
    /// environment pinning their types.
    pub(crate) generalizing: Vec<Symbol>,

    /// Type variables a local let/where binding was generalized over. Each
    /// use instantiates them afresh, with its own constraints, so a pending
    /// constraint on the original variable is not ambiguous and must not be
    /// defaulted: `let h x = x + 1` defaulted to `Int` there left `h`'s Core
    /// binder at `Int -> Int` though it is used at `Integer` (#57).
    pub(crate) local_generalized_vars: rustc_hash::FxHashSet<TyVar>,
    /// The quantified variables of the unsigned top-level FUNCTION being
    /// generalized: their class constraints go into its scheme. Skipping
    /// their defaulting but dropping the constraint (#187) gave `k x y = 1`
    /// the scheme `a -> b -> c`, with no dictionary for `Num c`, so `k () ()
    /// + 0.5` printed `0.5` and `k () () :: Integer` crashed.
    function_generalized_vars: rustc_hash::FxHashSet<TyVar>,
    /// See [`crate::TypedModule::sig_var_origins`].
    pub(crate) sig_var_origins: rustc_hash::FxHashMap<u32, u32>,
    /// The type variables of the signature being checked (their ids under
    /// the current substitution). A constraint on one is not defaulted: it
    /// must come from the signature's context
    /// ([`TyCtxt::check_signature_context`]).
    rigid_vars: rustc_hash::FxHashSet<u32>,

    /// Diagnostic handler for error collection.
    diag: DiagnosticHandler,

    /// Built-in types (Int, Bool, etc.).
    pub(crate) builtins: Builtins,

    /// Current file ID for error reporting.
    pub(crate) file_id: FileId,

    /// Inferred types for expressions, keyed by source `Span` (spec/BHC-BRIEF-0002).
    pub(crate) expr_types: FxHashMap<Span, Ty>,
    /// The types inside GADT branches that only the branch's refinements
    /// settle (see [`Self::in_gadt_branch`]).
    branch_expr_types: FxHashMap<Span, Ty>,

    /// Type schemes for definitions (`DefId` -> Scheme).
    pub(crate) def_schemes: FxHashMap<DefId, Scheme>,

    /// The builtin `$`, so a local binding's uses can tell `f $ x` (an
    /// application of `f`) from `f` passed as a value.
    pub(crate) dollar_def: Option<DefId>,
    /// The builtin numeric conversions (`fromInteger`, `fromIntegral`,
    /// `realToFrac`, `truncate`, …), whose result type a local value binding
    /// must not generalize (see the monomorphism restriction in `infer`).
    pub(crate) numeric_conversion_defs: rustc_hash::FxHashSet<DefId>,

    /// The builtin operations of `Show`, `Eq`, `Ord` and the numeric classes
    /// whose schemes carry no class constraint (`show :: a -> String`), with
    /// their class and whether the class applies to the result rather than
    /// the first argument (`sum :: t a -> a`).
    pub(crate) class_op_defs: FxHashMap<DefId, (&'static str, bool)>,
    /// For each occurrence of one of those, the type the class applies to,
    /// checked once the module is solved
    /// ([`Self::check_class_ops_not_at_functions`]).
    pub(crate) class_op_uses: Vec<(&'static str, Ty, bhc_span::Span)>,
    /// The type of each integer literal pattern, in order: a local function
    /// matching one is not abstracted over its `Num` dictionary
    /// (`infer::abstract_local_num_constraints`).
    pub(crate) literal_pattern_tys: Vec<Ty>,
    /// Local functions given `Num` constraints by
    /// `infer::abstract_local_num_constraints`: each use emits them at its
    /// instantiated types, as the constraints were pending before.
    pub(crate) local_num_abstracted: rustc_hash::FxHashSet<DefId>,
    /// The type variables of a local function that its body computes with as
    /// fractional numbers, which its scheme does not say: each use asks for
    /// `Fractional` there.
    pub(crate) local_fractional_vars: FxHashMap<DefId, Vec<u32>>,
    /// Where `Fractional` was asked for in place of its subclass `Floating`,
    /// `RealFrac` or `RealFloat`, which is not dictionary-passed: the class
    /// an error there names.
    pub(crate) fractional_asked_as: FxHashMap<bhc_span::Span, Symbol>,
    /// The source names of the module's definitions, for messages about a
    /// `DefId` (an unbound variable printed as `DefId(1234)`, #146).
    pub(crate) def_names: FxHashMap<DefId, Symbol>,
    /// The operands of the fractional operations among `class_op_uses`
    /// (`/`, `**`, `sqrt`, `round`, ...). A `Num` variable that is one of
    /// them defaults to `Double`: the builtin types carry no `Fractional`
    /// constraint, so `(2 ** 3, n)` defaulted `2 ** 3` to `Int`.
    pub(crate) fractional_operands: Vec<Ty>,
    /// The builtin `try`'s definitions. Its scheme is `a -> b`, so it can
    /// also stand for Parsec's `try`; an application to an `IO x` action is
    /// given `IO (Either e x)` where it stands (see `infer_expr`).
    pub(crate) exception_try_defs: rustc_hash::FxHashSet<DefId>,
    /// Applications of `try` whose monad was not yet known: (argument
    /// type, result type, span), refined when their binding is checked.
    pub(crate) pending_try_apps: Vec<(Ty, Ty, Span)>,
    /// The data types and newtypes this module declares, each with the
    /// classes a standalone `deriving instance` gives it. Their instances
    /// are all visible here, so a `Show`, `Eq` or `Ord` operation at one of
    /// them with no instance is an error.
    pub(crate) local_types: FxHashMap<Symbol, Vec<Symbol>>,
    /// The methods of the single-parameter classes this module declares,
    /// with their class: a use is recorded in [`Self::class_method_uses`].
    pub(crate) local_class_methods: FxHashMap<DefId, Symbol>,
    /// The classes this module declares. Only their method lists are known
    /// to be complete: an imported class's interface may list fewer.
    pub(crate) local_classes: rustc_hash::FxHashSet<Symbol>,
    /// Each use of one of those methods: its class, the type the class
    /// variable takes there, and where. Instances are selected in Core
    /// lowering and the method's constraint is not solved here, so these
    /// are checked once the module is solved
    /// ([`Self::check_class_method_instances`]).
    pub(crate) class_method_uses: Vec<(Symbol, Ty, Span)>,
    /// Instance methods already reported as wrong: instances are registered
    /// twice (before and with their binding group), and each error is
    /// reported once.
    reported_instance_methods: rustc_hash::FxHashSet<Span>,
    /// Whether the module contains an expression lowering already reported
    /// as an error, which is typed `Ty::Error` without a type error.
    pub(crate) saw_error_expr: bool,
    /// Whether instance methods are being checked: their signatures are the
    /// class's, specialised by the checker, not ones the program wrote, so
    /// they are not held to [`Self::check_signature_variables_rigid`].
    checking_instance_methods: bool,
    /// The type an instance method checked without a signature must have
    /// (the class's method type at the instance, its variables fresh): set
    /// by the instance checker, taken by [`Self::check_value_def`], and
    /// unified with the body's type before its constraints are solved.
    instance_method_hint: Option<Ty>,
    /// While an instance's methods are checked: this instance's copies of
    /// the head variables its context gives a dictionary-passed `Num`
    /// (`instance Num a => Num (Poly a)`, BHC-BRIEF-0011). They stay rigid
    /// in each method: defaulted, the method's inner `+` at `Poly a` was
    /// `Poly Int`'s, whatever the dictionary passed.
    instance_num_context: Vec<Ty>,
    /// While a binding is inferred: equalities between an irreducible type
    /// family application whose arguments are not solved yet and another
    /// type, retried once the binding's signature is unified (see
    /// `unify::defer_family_equality`). `None` outside a binding.
    pub(crate) deferred_family_eqs: Option<Vec<(Ty, Ty, Span)>>,

    /// DefIds that have explicit type signatures — their schemes should not
    /// be modified by the finalization substitution step (the type variables
    /// are universally quantified, not unification variables).
    pub(crate) explicit_sig_defs: std::collections::HashSet<DefId>,

    /// Maps constructor DefId to named field definitions (name, type) pairs.
    /// Used for record construction type checking with out-of-order fields.
    pub(crate) con_field_defs: FxHashMap<DefId, Vec<(Symbol, Ty)>>,

    /// Collected type class constraints during inference.
    /// These are solved after inference completes or defaulted if ambiguous.
    pub(crate) constraints: Vec<Constraint>,

    /// Arguments of constraints of dictionary-passed classes that are not
    /// solved by the checker (imported classes): recorded at instantiation
    /// so a local binding mentioning them is not generalized over them
    /// (closure IO model; see `infer`'s local generalization).
    pub(crate) dict_constraint_args: Vec<Ty>,

    /// Given constraints from existential pattern matches.
    /// When pattern matching on an existential constructor, the existential
    /// constraints become available as evidence in the alternative body.
    /// These suppress matching "wanted" constraints from being emitted.
    pub(crate) given_constraints: Vec<Constraint>,

    /// Whether {-# LANGUAGE OverloadedStrings #-} is enabled.
    pub(crate) overloaded_strings: bool,

    /// Whether {-# LANGUAGE OverloadedLists #-} is enabled.
    pub(crate) overloaded_lists: bool,

    /// Whether {-# LANGUAGE ScopedTypeVariables #-} is enabled.
    pub(crate) scoped_type_variables: bool,

    /// Scoped type variables: maps forall-bound variable ID → fresh unification type.
    /// When ScopedTypeVariables is enabled, forall-bound vars from explicit signatures
    /// are available in expression/pattern type annotations within the function body.
    pub(crate) scoped_type_vars: FxHashMap<u32, Ty>,

    /// Classes defined by user code (from HIR ClassDef items).
    /// Constraints for these classes flow through dict-passing.
    /// Builtin classes (Show, Eq, Monad, MonadState, etc.) are handled by codegen.
    pub(crate) user_defined_classes: rustc_hash::FxHashSet<Symbol>,
    /// Declared field types of imported parameterless records (closure IO
    /// model), used by record updates: field name -> (record type, type).
    pub(crate) record_field_types: FxHashMap<Symbol, (Symbol, Ty)>,

    /// Type names that are GADTs (have constructors with explicit return types).
    /// Used to enable save/restore of substitution in case expressions.
    pub(crate) gadt_types: rustc_hash::FxHashSet<Symbol>,

    /// Interface schemes of imported constrained values, by name. An
    /// imported class's methods arrive here (with the class constraint),
    /// which is the only record of their types: imported user classes are
    /// not registered as `ClassInfo`s.
    pub(crate) imported_constrained_schemes: FxHashMap<Symbol, Vec<Scheme>>,

    /// Maps field name → Vec<(constructor DefId, accessor DefId)>.
    /// Used for FieldAccess to find which constructor a field belongs to
    /// and look up the accessor function's type scheme.
    pub(crate) field_name_to_con: FxHashMap<Symbol, Vec<(DefId, DefId)>>,

    /// Maps type constructor name → `Vec<DefId>` (constructor DefIds).
    /// Used for RecordUpdate to find constructors of the record type.
    pub(crate) type_to_data_cons: FxHashMap<Symbol, Vec<DefId>>,

    /// User-defined type aliases: maps alias name → (params, rhs type).
    /// Used during unification to expand type aliases transparently.
    /// E.g., `type Fallible a = Either Failure a` stores
    /// `"Fallible" → ([a], Either Failure a)`.
    pub(crate) type_aliases: FxHashMap<Symbol, (Vec<bhc_types::TyVar>, Ty)>,
}

/// A scheme's printed form with its type variables numbered by first
/// appearance, so two copies differing only in variable ids compare equal.
fn alpha_key(scheme: &Scheme) -> String {
    let text = format!("{:?}|{:?}", scheme.constraints, scheme.ty);
    let mut ids: FxHashMap<String, usize> = FxHashMap::default();
    let mut out = String::with_capacity(text.len());
    let mut rest = text.as_str();
    while let Some(pos) = rest.find("id: ") {
        out.push_str(&rest[..pos + 4]);
        rest = &rest[pos + 4..];
        let end = rest
            .find(|c: char| !c.is_ascii_digit())
            .unwrap_or(rest.len());
        let next = ids.len();
        let n = *ids.entry(rest[..end].to_string()).or_insert(next);
        out.push_str(&n.to_string());
        rest = &rest[end..];
    }
    out.push_str(rest);
    out
}

/// `IO ty`.
fn io_of(ctx: &TyCtxt, ty: Ty) -> Ty {
    Ty::App(Box::new(Ty::Con(ctx.builtins.io_con.clone())), Box::new(ty))
}

/// `name a`, for a type constructor of one argument (`MVar a`, `Chan a`).
fn unary_con(name: &str, a: &TyVar) -> Ty {
    Ty::App(
        Box::new(Ty::Con(TyCon::new(
            Symbol::intern(name),
            Kind::star_to_star(),
        ))),
        Box::new(Ty::Var(a.clone())),
    )
}

impl TyCtxt {
    /// Create a new type checking context for the given file.
    #[must_use]
    pub fn new(file_id: FileId) -> Self {
        Self {
            ty_var_gen: TyVarGen::new(),
            subst: Subst::new(),
            env: TypeEnv::new(),
            generalizing: Vec::new(),
            local_generalized_vars: rustc_hash::FxHashSet::default(),
            function_generalized_vars: rustc_hash::FxHashSet::default(),
            sig_var_origins: rustc_hash::FxHashMap::default(),
            rigid_vars: rustc_hash::FxHashSet::default(),
            diag: DiagnosticHandler::new(),
            builtins: Builtins::default(),
            file_id,
            expr_types: FxHashMap::default(),
            branch_expr_types: FxHashMap::default(),
            def_schemes: FxHashMap::default(),
            dollar_def: None,
            numeric_conversion_defs: rustc_hash::FxHashSet::default(),
            class_op_defs: FxHashMap::default(),
            class_op_uses: Vec::new(),
            literal_pattern_tys: Vec::new(),
            local_num_abstracted: rustc_hash::FxHashSet::default(),
            local_fractional_vars: FxHashMap::default(),
            fractional_asked_as: FxHashMap::default(),
            def_names: FxHashMap::default(),
            fractional_operands: Vec::new(),
            exception_try_defs: rustc_hash::FxHashSet::default(),
            pending_try_apps: Vec::new(),
            local_types: FxHashMap::default(),
            local_class_methods: FxHashMap::default(),
            local_classes: rustc_hash::FxHashSet::default(),
            class_method_uses: Vec::new(),
            reported_instance_methods: rustc_hash::FxHashSet::default(),
            saw_error_expr: false,
            checking_instance_methods: false,
            instance_method_hint: None,
            instance_num_context: Vec::new(),
            deferred_family_eqs: None,
            dict_constraint_args: Vec::new(),
            explicit_sig_defs: std::collections::HashSet::new(),
            con_field_defs: FxHashMap::default(),
            constraints: Vec::new(),
            given_constraints: Vec::new(),
            overloaded_strings: false,
            overloaded_lists: false,
            scoped_type_variables: false,
            scoped_type_vars: FxHashMap::default(),
            user_defined_classes: rustc_hash::FxHashSet::default(),
            record_field_types: FxHashMap::default(),
            gadt_types: rustc_hash::FxHashSet::default(),
            imported_constrained_schemes: FxHashMap::default(),
            field_name_to_con: FxHashMap::default(),
            type_to_data_cons: FxHashMap::default(),
            type_aliases: FxHashMap::default(),
        }
    }

    /// Generate a fresh type variable with kind `*`.
    pub fn fresh_ty_var(&mut self) -> TyVar {
        self.ty_var_gen.fresh()
    }

    /// Generate a fresh type (`Ty::Var`) with kind `*`.
    pub fn fresh_ty(&mut self) -> Ty {
        Ty::Var(self.fresh_ty_var())
    }

    /// Generate a fresh type variable with the given kind.
    pub fn fresh_ty_var_with_kind(&mut self, kind: Kind) -> TyVar {
        self.ty_var_gen.fresh_with_kind(kind)
    }

    /// Apply the current substitution to a type.
    #[must_use]
    pub fn apply_subst(&self, ty: &Ty) -> Ty {
        self.subst.apply(ty)
    }

    /// Push scoped type variables from a signature's forall-bound vars.
    ///
    /// When ScopedTypeVariables is enabled, forall-bound type variables from
    /// an explicit signature are available in expression/pattern annotations
    /// within the function body.
    ///
    /// `subst` maps the scheme's bound variable IDs → fresh unification types.
    pub(crate) fn push_scoped_type_vars(&mut self, subst: &FxHashMap<u32, Ty>) {
        for (var_id, ty) in subst {
            self.scoped_type_vars.insert(*var_id, ty.clone());
        }
    }

    /// Remove scoped type variables (when exiting function scope).
    pub(crate) fn pop_scoped_type_vars(&mut self, var_ids: &[u32]) {
        for var_id in var_ids {
            self.scoped_type_vars.remove(var_id);
        }
    }

    /// Resolve scoped type variables in a type.
    ///
    /// Walks the type and replaces any `Ty::Var(v)` where `v.id` matches
    /// a scoped type variable with the corresponding fresh unification type.
    pub(crate) fn resolve_scoped_type_vars(&self, ty: &Ty) -> Ty {
        if self.scoped_type_vars.is_empty() {
            return ty.clone();
        }
        crate::instantiate::substitute(ty, &self.scoped_type_vars)
    }

    /// Emit a type class constraint.
    ///
    /// Constraints are collected during type inference and solved later.
    /// For example, `emit_constraint("Num", ty, span)` records that `ty`
    /// must have a `Num` instance.
    pub fn emit_constraint(&mut self, class: Symbol, ty: Ty, span: bhc_span::Span) {
        self.constraints.push(Constraint::new(class, ty, span));
    }

    /// Emit a type class constraint with multiple type arguments.
    ///
    /// Used for multi-parameter type classes and for emitting constraints
    /// from type schemes during instantiation.
    pub fn emit_constraint_multi(&mut self, class: Symbol, args: Vec<Ty>, span: bhc_span::Span) {
        // Check if this constraint is satisfied by a given constraint
        // from an existential pattern match. If so, don't emit it as wanted.
        if self.is_satisfied_by_given(class, &args) {
            return;
        }
        self.constraints
            .push(Constraint::new_multi(class, args, span));
    }

    /// Ask for `Fractional` at the type that `class`, `Fractional` itself or a
    /// subclass that is not dictionary-passed, is needed at.
    pub(crate) fn emit_fractional_constraint(
        &mut self,
        class: Symbol,
        args: Vec<Ty>,
        span: bhc_span::Span,
    ) {
        if class.as_str() != "Fractional" {
            self.fractional_asked_as.entry(span).or_insert(class);
        }
        self.emit_constraint_multi(Symbol::intern("Fractional"), args, span);
    }

    /// The class an error about the unsolved `constraint` names: the one the
    /// program used, where its superclass was asked for instead.
    fn reported_class(&self, constraint: &Constraint) -> Symbol {
        if constraint.class.as_str() != "Fractional" {
            return constraint.class;
        }
        self.fractional_asked_as
            .get(&constraint.span)
            .copied()
            .unwrap_or(constraint.class)
    }

    /// Whether [`Self::check_class_ops_not_at_functions`] will report the
    /// unsolved `constraint`, asked for in place of a subclass by a use of
    /// one of that class's methods. Its message says more.
    fn reported_as_class_op(&self, constraint: &Constraint) -> bool {
        let class = self.reported_class(constraint);
        class != constraint.class
            && self.class_op_uses.iter().any(|(used, operand, span)| {
                *span == constraint.span
                    && *used == class.as_str()
                    && self.is_plainly_not_numeric(used, &self.subst.apply_resolved(operand))
            })
    }

    /// Check if a constraint is satisfied by a given constraint from an
    /// existential pattern match.
    fn is_satisfied_by_given(&self, class: Symbol, args: &[Ty]) -> bool {
        let resolved_args: Vec<Ty> = args.iter().map(|t| self.subst.apply(t)).collect();
        self.given_constraints.iter().any(|gc| {
            gc.class == class
                && gc.args.len() == resolved_args.len()
                && gc.args.iter().zip(resolved_args.iter()).all(|(a, b)| {
                    let ga = self.subst.apply(a);
                    ga == *b
                })
        })
    }

    /// Add a given constraint from an existential pattern match.
    pub fn push_given_constraint(&mut self, class: Symbol, args: Vec<Ty>, span: bhc_span::Span) {
        self.given_constraints
            .push(Constraint::new_multi(class, args, span));
    }

    /// Get the current number of given constraints (for scoped save/restore).
    pub fn given_constraints_len(&self) -> usize {
        self.given_constraints.len()
    }

    /// Restore given constraints to a previous length (scoped pop).
    pub fn restore_given_constraints(&mut self, len: usize) {
        self.given_constraints.truncate(len);
    }

    /// Check if a class was defined by user code (not a builtin).
    ///
    /// Only user-defined class constraints are emitted during instantiation
    /// for dict-passing. Builtin classes (Show, Eq, Monad, MonadState, etc.)
    /// are handled by codegen and their constraints are not emitted.
    pub fn is_user_defined_class(&self, class: Symbol) -> bool {
        self.user_defined_classes.contains(&class)
    }

    /// Apply the current substitution to all collected constraints.
    pub fn apply_subst_to_constraints(&mut self) {
        self.constraints = self
            .constraints
            .iter()
            .map(|c| Constraint {
                class: c.class,
                args: c.args.iter().map(|t| self.subst.apply(t)).collect(),
                span: c.span,
            })
            .collect();
    }

    /// Propagate superclass constraints.
    ///
    /// For each constraint `C ty` where class C has superclasses S1, S2, ...,
    /// this generates additional constraints `S1 ty`, `S2 ty`, etc.
    ///
    /// For example, if we have `Ord a` and `Ord` has superclass `Eq`,
    /// this will also generate `Eq a`.
    fn propagate_superclass_constraints(&mut self) {
        let mut new_constraints = Vec::new();
        let mut seen = rustc_hash::FxHashSet::default();

        // Track which (class, type) pairs we've already processed
        for c in &self.constraints {
            seen.insert((c.class, c.args.clone()));
        }

        // Process constraints and generate superclass constraints
        let mut worklist: Vec<Constraint> = self.constraints.clone();

        while let Some(constraint) = worklist.pop() {
            // Look up the class to get its superclasses
            let supers = match self.env.lookup_class(constraint.class) {
                Some(info) => info.supers.clone(),
                None => continue, // Unknown class, skip
            };

            // Generate a constraint for each superclass
            for super_class in supers {
                let key = (super_class, constraint.args.clone());
                if !seen.contains(&key) {
                    seen.insert(key);
                    let new_constraint = Constraint {
                        class: super_class,
                        args: constraint.args.clone(),
                        span: constraint.span,
                    };
                    new_constraints.push(new_constraint.clone());
                    worklist.push(new_constraint); // Process transitively
                }
            }
        }

        // Add all new constraints
        self.constraints.extend(new_constraints);
    }

    /// Report a use of a method of a class this module declares at a type
    /// no instance of the class covers: `m True` with only `instance C Int`
    /// compiled (#97).
    ///
    /// Conservative: a type whose head is still a variable is skipped, and
    /// so is a class with an instance at a bare type variable or at an
    /// instance head with the same constructor (whose context the checker
    /// does not need to see to accept it).
    pub fn check_class_method_instances(&mut self) {
        for (class, arg, span) in std::mem::take(&mut self.class_method_uses) {
            let arg = self.subst.apply_resolved(&arg);
            let head = match &arg {
                Ty::Fun(..) => "->",
                other => match container_head_name(other) {
                    Some(head) => head,
                    None => continue,
                },
            };
            // Only a data type's head says which instances can apply: a type
            // family application (`StyleId a`) or an imported synonym may be
            // anything.
            let is_data_type = matches!(
                head,
                "->" | "[]"
                    | "(,)"
                    | "()"
                    | "Int"
                    | "Integer"
                    | "Double"
                    | "Float"
                    | "Char"
                    | "Bool"
                    | "Word"
                    | "Ordering"
                    | "Maybe"
                    | "Either"
                    | "IO"
            ) || self.local_types.contains_key(&Symbol::intern(head));
            if !is_data_type {
                continue;
            }
            let covered = self.env.lookup_instances(class).is_some_and(|instances| {
                instances.iter().any(|inst| match inst.types.first() {
                    Some(Ty::Var(_)) | None => true,
                    Some(Ty::Fun(..)) => head == "->",
                    Some(t) => container_head_name(t) == Some(head),
                })
            });
            if covered {
                continue;
            }
            let names = signature_variable_names(&arg.free_vars());
            let shown = crate::diagnostics::pretty_ty(&rename_vars(&arg, &names));
            let shown = if shown.contains(' ') && !shown.starts_with(['(', '[']) {
                format!("({shown})")
            } else {
                shown
            };
            let diag = Diagnostic::error(format!("No instance for `{} {shown}`", class.as_str()))
                .with_code("E0040")
                .with_label(self.full_span(span), format!("used here at `{shown}`"))
                .with_note(format!(
                    "the class `{}` has no instance for `{shown}`",
                    class.as_str()
                ));
            self.emit_error(diag);
        }
    }

    /// Reject `show`, `print`, `==`, `<`, … used at a function type, and
    /// arithmetic used at a type that is plainly not a number.
    ///
    /// The builtin schemes of these operations have no class constraint
    /// (`show :: a -> String`), so nothing else objects to `print id` or to
    /// `f == g`: the program compiled and printed an empty line. Until the
    /// standard classes are real classes with instances, this catches the
    /// one case that can never have an instance. It sees the type an
    /// occurrence ends up at in this module; a function reaching `show`
    /// through another polymorphic function is not caught.
    ///
    /// The arithmetic schemes are as loose (`(+) :: a -> a -> a`,
    /// `sum :: t a -> a`), so `sum "abc"` and `'a' + 'b'` compiled and
    /// added character codes. `Char`, `Bool`, `()`, a tuple and a list have
    /// no numeric instance unless the program declares one.
    pub fn check_class_ops_not_at_functions(&mut self) {
        for (class, operand, span) in std::mem::take(&mut self.class_op_uses) {
            // Through chains of variables: `apply` resolves one step, and
            // `half n = n / 2` at `n :: Int` was checked at a variable.
            let operand = self.subst.apply_resolved(&operand);
            // A function is a `Semigroup` and a `Monoid` when its result is
            // (`comparing fst <> compare`, as pandoc's Ipynb writer does), so
            // only the other classes have no instance at a function.
            let is_function =
                matches!(operand, Ty::Fun(..)) && !matches!(class, "Semigroup" | "Monoid");
            if let Some(name) = self.local_type_without_instance(class, &operand) {
                let diag = Diagnostic::error(format!("No instance for `{class} {name}`"))
                    .with_code("E0040")
                    .with_label(
                        self.full_span(span),
                        format!("used here at the type `{name}`"),
                    )
                    .with_note(format!(
                        "add `deriving ({class})` to the declaration of `{name}`, \
                         or write an `instance {class} {name}`"
                    ));
                self.emit_error(diag);
                continue;
            }
            if !is_function && !self.is_plainly_not_numeric(class, &operand) {
                continue;
            }
            // A function type is printed in its own parentheses.
            let shown = crate::diagnostics::pretty_ty(&operand);
            let shown = if matches!(operand, Ty::App(..)) {
                format!("({shown})")
            } else {
                shown
            };
            let (label, note) = if is_function {
                (
                    format!("used here at the function type `{shown}`"),
                    format!("a function has no `{class}` instance; maybe an argument is missing"),
                )
            } else {
                (
                    format!("used here at the type `{shown}`"),
                    if matches!(class, "Semigroup" | "Monoid") {
                        if matches!(shown.as_str(), "Bool" | "Char") {
                            format!("`{shown}` has no `{class}` instance")
                        } else {
                            format!(
                                "a number has no `{class}` instance; wrap it in `Sum` or \
                                 `Product` to choose one"
                            )
                        }
                    } else if class == "Enum" {
                        format!("`{shown}` is not an enumeration: it has no `Enum` instance")
                    } else if matches!(shown.as_str(), "Float" | "Double") {
                        format!("`{shown}` is not an integral type: it has no `{class}` instance")
                    } else if is_integral_type_name(&shown) {
                        format!(
                            "`{shown}` is an integral type: it has no `{class}` instance; \
                             convert it with `fromIntegral` first"
                        )
                    } else {
                        format!("`{shown}` is not a number: it has no `{class}` instance")
                    },
                )
            };
            let diag = Diagnostic::error(format!("No instance for `{class} {shown}`"))
                .with_code("E0040")
                .with_label(self.full_span(span), label)
                .with_note(note);
            self.emit_error(diag);
        }
    }

    /// The name of `ty`'s type constructor when it is a type this module
    /// declares and nothing gives it an instance of `class` (`Show`, `Eq` or
    /// `Ord`): no deriving clause, standalone deriving or instance
    /// declaration for any application of it. `print A` for a `data T = A`
    /// without `deriving Show` compiled and printed nothing (#97).
    fn local_type_without_instance(&self, class: &str, ty: &Ty) -> Option<Symbol> {
        if !matches!(class, "Show" | "Eq" | "Ord") {
            return None;
        }
        let name = Symbol::intern(container_head_name(ty)?);
        let standalone = self.local_types.get(&name)?;
        let class = Symbol::intern(class);
        if standalone.contains(&class) {
            return None;
        }
        let has_instance = self.env.lookup_instances(class).is_some_and(|instances| {
            instances
                .iter()
                .any(|inst| inst.types.first().and_then(container_head_name) == Some(name.as_str()))
        });
        (!has_instance).then_some(name)
    }

    /// Whether `class` is a numeric class and `ty` is built by a constructor
    /// that has no numeric instance: a list, a tuple, a function, or a
    /// standard non-numeric type such as `Maybe` or `IO`, with no instance
    /// of any numeric class the program declares for it.
    fn is_non_numeric_constructor(&self, class: Symbol, ty: &Ty) -> bool {
        if !matches!(class.as_str(), "Num" | "Fractional" | "Integral") {
            return false;
        }
        let head = match ty {
            Ty::List(_) => "[]",
            Ty::Tuple(_) => "(,)",
            Ty::Fun(..) => "->",
            Ty::App(..) => match container_head_name(ty) {
                Some(
                    head @ ("Maybe" | "Either" | "IO" | "Map" | "Set" | "IntMap" | "Seq"
                    | "NonEmpty"),
                ) => head,
                _ => return false,
            },
            _ => return false,
        };
        let declared = ["Num", "Fractional", "Integral"].iter().any(|c| {
            self.env
                .lookup_instances(Symbol::intern(c))
                .is_some_and(|instances| {
                    instances.iter().any(|inst| {
                        inst.types.first().is_some_and(|t| match t {
                            Ty::Fun(..) => head == "->",
                            Ty::Tuple(_) => head == "(,)",
                            other => container_head_name(other) == Some(head),
                        })
                    })
                })
        });
        !declared
    }

    /// Whether `ty` is a builtin type with no instance of the standard class
    /// `class` (a numeric class or `Enum`), and the program declares none
    /// for it.
    fn is_plainly_not_numeric(&self, class: &str, ty: &Ty) -> bool {
        const NUMERIC: [&str; 7] = [
            "Num",
            "Real",
            "Fractional",
            "Integral",
            "Floating",
            "RealFrac",
            "RealFloat",
        ];
        let declared = |classes: &[&str]| {
            classes
                .iter()
                .any(|c| self.env.resolve_instance(Symbol::intern(c), ty).is_some())
        };
        if matches!(class, "Semigroup" | "Monoid") {
            // A number, `Bool` or `Char` has no instance: `True <> False`
            // and `(1 :: Int) <> 2` type-checked and then failed in code
            // generation with "`<>` is not implemented by bhc".
            let Ty::Con(con) = ty else {
                return false;
            };
            let name = con.name.as_str();
            let no_instance =
                matches!(name, "Bool" | "Char" | "Float" | "Double") || is_integral_type_name(name);
            return no_instance && !declared(&[class]);
        }
        if class == "Enum" {
            // `()` is the empty tuple, and it is an enumeration.
            let not_enum = match ty {
                Ty::Tuple(elems) => !elems.is_empty(),
                Ty::List(_) => true,
                _ => false,
            };
            return not_enum && !declared(&["Enum"]);
        }
        if !NUMERIC.contains(&class) {
            return false;
        }
        let not_a_number = match ty {
            Ty::Tuple(_) | Ty::List(_) => true,
            Ty::Con(con) => matches!(con.name.as_str(), "Char" | "Bool" | "()"),
            _ => false,
        };
        // The other numeric classes' operations are also `Num` ones; an
        // instance of any of them is the program saying the type is a number.
        if not_a_number && !declared(&NUMERIC) {
            return true;
        }
        let Ty::Con(con) = ty else {
            return false;
        };
        match class {
            // A floating-point type is a number but not an integral one:
            // `fromIntegral (1.5 :: Double)` printed 1.5.
            "Integral" => matches!(con.name.as_str(), "Float" | "Double"),
            // An integral type is not a fractional one: `(2 :: Int) / 3`
            // compiled and divided as integers (#97).
            "Fractional" | "Floating" | "RealFrac" | "RealFloat" => {
                is_integral_type_name(con.name.as_str()) && !declared(&[class])
            }
            _ => false,
        }
    }

    /// A string literal under OverloadedStrings that is used as a list is a
    /// list of `Char`: the only list instance of `IsString` is
    /// `(a ~ Char) => IsString [a]`. Without this the element stayed a type
    /// variable when nothing else fixed it (`zip [1 ..] "ab"`), and `print`
    /// of the pairs showed the characters as numbers.
    ///
    /// Looks at the constraints from `start` on, already under the current
    /// substitution.
    fn improve_string_literal_lists(&mut self, start: usize) {
        let char_ty = self.builtins.char_ty.clone();
        let elements: Vec<(Ty, Span)> = self.constraints[start..]
            .iter()
            .filter(|c| c.class.as_str() == "IsString")
            .filter_map(|c| match c.args.first() {
                Some(Ty::List(elem)) if matches!(elem.as_ref(), Ty::Var(_)) => {
                    Some((elem.as_ref().clone(), c.span))
                }
                _ => None,
            })
            .collect();
        if elements.is_empty() {
            return;
        }
        for (elem, span) in elements {
            self.unify(&elem, &char_ty, span);
        }
        for c in self.constraints[start..].iter_mut() {
            c.args = c.args.iter().map(|t| self.subst.apply(t)).collect();
        }
    }

    /// Solve collected constraints using instance resolution.
    ///
    /// For each constraint:
    /// 1. Apply current substitution to get the concrete type
    /// 2. Propagate superclass constraints
    /// 3. Apply functional dependency improvement
    /// 4. Look up an instance for the class and type
    /// 5. If found, the constraint is satisfied
    /// 6. If not found and type is a variable, try defaulting
    /// 7. If not found and type is concrete, emit an error
    pub fn solve_constraints(&mut self) {
        // First apply substitution to all constraints
        self.apply_subst_to_constraints();
        self.improve_string_literal_lists(0);

        // Propagate superclass constraints: if we have `Ord a`, also generate `Eq a`
        self.propagate_superclass_constraints();

        // Apply functional dependency improvement
        // This may add new substitutions based on fundeps
        self.apply_fundep_improvement();

        // Re-apply substitution after fundep improvement
        self.apply_subst_to_constraints();

        // Take constraints to avoid borrow conflicts
        let mut constraints = std::mem::take(&mut self.constraints);
        self.add_numeric_instance_contexts(&mut constraints);

        // Sort constraints so more-specific numeric classes (Fractional, Floating)
        // are solved before less-specific ones (Num, Integral). This ensures that
        // a variable with both `Num a` and `Fractional a` constraints defaults to
        // Double (from Fractional) rather than Int (from Num).
        constraints.sort_by_key(|c| match c.class.as_str() {
            "Fractional" | "Floating" | "RealFrac" | "RealFloat" => 0,
            "Real" | "Integral" | "Enum" | "Bounded" => 1,
            "Num" | "Ord" | "Eq" | "Show" | "Read" => 2,
            _ => 3,
        });

        // Collect results: (constraint, needs_error)
        let mut results: Vec<(Constraint, bool)> = Vec::new();

        for constraint in constraints {
            if constraint.args.is_empty() {
                continue;
            }

            // Apply substitution to all constraint arguments, and reduce an
            // argument that is a type family application: `insert 1 b` at
            // `Elem IntBag` asks for `Num (Elem IntBag)`, which is `Num Int`
            // (#34).
            let args: Vec<Ty> = constraint
                .args
                .iter()
                .map(|t| crate::unify::try_reduce_type_family(self, &self.subst.apply_resolved(t)))
                .collect();

            // Try to solve the constraint
            if self.try_solve_constraint_recursive(&constraint.class, &args, 0) {
                continue;
            }

            // Check for built-in numeric types that satisfy common classes (single-arg only)
            if args.len() == 1 && self.is_builtin_instance(constraint.class, &args[0]) {
                continue;
            }

            // If all args are type variables, try defaulting (single-arg only)
            if args.len() == 1 {
                if let Ty::Var(ref v) = args[0] {
                    if self.local_generalized_vars.contains(v) {
                        continue;
                    }
                    if self.try_default_constraint(constraint.class, v) {
                        continue;
                    }
                }
            }

            // Could not solve - record for later error reporting
            results.push((constraint, true));
        }

        // Emit errors for unsolved constraints
        for (constraint, _needs_error) in results {
            if self.reported_as_class_op(&constraint) {
                continue;
            }
            let ty = self.subst.apply(&constraint.args[0]);
            let class = self.reported_class(&constraint);
            diagnostics::emit_no_instance(self, class, &ty, constraint.span);
        }
    }

    /// Solve constraints accumulated since `start_idx`, returning unsolved ones.
    ///
    /// Unlike `solve_constraints()`, this does NOT emit errors for unsolved
    /// constraints. Instead, it returns them so they can be incorporated into
    /// a type scheme via `generalize_with_constraints()`.
    ///
    /// Constraints before `start_idx` are left untouched.
    pub fn solve_constraints_partition(&mut self, start_idx: usize) -> Vec<Constraint> {
        // Apply functional dependency improvement before solving.
        // This may add new substitutions based on fundeps (e.g., `a -> b` in
        // `class C a b | a -> b` determines `b` when `a` is known).
        self.apply_fundep_improvement();

        // Apply substitution to the new constraints (including any from fundep improvement)
        for c in self.constraints[start_idx..].iter_mut() {
            c.args = c.args.iter().map(|t| self.subst.apply(t)).collect();
        }
        self.improve_string_literal_lists(start_idx);

        // Extract only the new constraints (leave earlier ones in place)
        let mut new_constraints: Vec<Constraint> = self.constraints.drain(start_idx..).collect();
        self.add_numeric_instance_contexts(&mut new_constraints);

        // Sort so more-specific numeric classes (Fractional) are solved before
        // less-specific ones (Num), preventing premature defaulting to Int.
        new_constraints.sort_by_key(|c| match c.class.as_str() {
            "Fractional" | "Floating" | "RealFrac" | "RealFloat" => 0,
            "Real" | "Integral" | "Enum" | "Bounded" => 1,
            "Num" | "Ord" | "Eq" | "Show" | "Read" => 2,
            _ => 3,
        });

        let mut unsolved = Vec::new();

        for constraint in new_constraints {
            if constraint.args.is_empty() {
                continue;
            }

            // Apply substitution to all constraint arguments, and reduce an
            // argument that is a type family application: `insert 1 b` at
            // `Elem IntBag` asks for `Num (Elem IntBag)`, which is `Num Int`
            // (#34).
            let args: Vec<Ty> = constraint
                .args
                .iter()
                .map(|t| crate::unify::try_reduce_type_family(self, &self.subst.apply_resolved(t)))
                .collect();

            // Try to solve the constraint
            if self.try_solve_constraint_recursive(&constraint.class, &args, 0) {
                continue;
            }

            // Check for built-in instances (single-arg only)
            if args.len() == 1 && self.is_builtin_instance(constraint.class, &args[0]) {
                continue;
            }

            // If all args are type variables, try defaulting (single-arg only)
            if args.len() == 1 {
                if let Ty::Var(v) = self.subst.apply_resolved(&args[0]) {
                    if self.rigid_vars.contains(&v.id) {
                        unsolved.push(Constraint::new_multi(
                            constraint.class,
                            args,
                            constraint.span,
                        ));
                        continue;
                    }
                }
                // Kept on the generalized variable as resolved: `x / 2 + 1`
                // asked for `Fractional` at the `/`'s own variable, bound to
                // the function's only later, and generalization keeps only
                // constraints that mention a quantified variable, so
                // `Fractional` was dropped and `r x = x / 2 + 1` ran its `/`
                // at `Integer`.
                if let Ty::Var(resolved) = self.subst.apply_resolved(&args[0]) {
                    if self.function_generalized_vars.contains(&resolved) {
                        unsolved.push(Constraint::new_multi(
                            constraint.class,
                            vec![Ty::Var(resolved)],
                            constraint.span,
                        ));
                        continue;
                    }
                }
                if let Ty::Var(ref v) = args[0] {
                    if self.local_generalized_vars.contains(v) {
                        continue;
                    }
                    if self.try_default_constraint(constraint.class, v) {
                        continue;
                    }
                }
            }

            // A numeric class at a list, tuple, function or other plainly
            // non-numeric constructor can never be solved, type variables
            // or not: `length 1` asks for `Num [a]`.
            if let [arg] = args.as_slice() {
                if self.is_non_numeric_constructor(constraint.class, arg) {
                    if self.reported_as_class_op(&constraint) {
                        continue;
                    }
                    let names = signature_variable_names(&arg.free_vars());
                    let shown = crate::diagnostics::pretty_ty(&rename_vars(arg, &names));
                    let shown = if shown.contains(' ') && !shown.starts_with(['[', '(']) {
                        format!("({shown})")
                    } else {
                        shown
                    };
                    let class = self.reported_class(&constraint);
                    let diag = Diagnostic::error(format!("No instance for `{class} {shown}`"))
                        .with_code("E0040")
                        .with_label(
                            self.full_span(constraint.span),
                            format!("this needs `{shown}` to be a number"),
                        )
                        .with_note(format!(
                            "`{shown}` has no `{class}` instance; maybe a numeric literal is \
                             used where another kind of value is expected"
                        ));
                    self.emit_error(diag);
                    continue;
                }
            }

            // Check if the constraint is on concrete types (no type variables).
            // If so, it's an unsolvable error, not a deferred constraint.
            let has_type_vars = args.iter().any(|t| !t.free_vars().is_empty());
            if !has_type_vars {
                // A concrete constraint typeck couldn't solve. Before reporting
                // it, check whether typeck is even the authority on this class.
                // Imported classes (e.g. blaze's `ToValue`, loaded from a
                // `.bhi`) register NO ClassInfo and NO instances in the typeck
                // env — their dictionaries are resolved later, in hir-to-core.
                // A variable-typed constraint for such a class is already
                // deferred (pushed to `unsolved`); a CONCRETE one — as produced
                // by `toValue @Text` — must be deferred the same way, or typeck
                // wrongly reports "No instance" for a class it cannot see. Only
                // classes typeck genuinely tracks (builtin classes, or a class
                // with a registered ClassInfo/instances) stay hard errors here,
                // so `Num Bool` and unsatisfiable same-module user-class
                // constraints are still caught.
                let class_untracked = !is_typeck_builtin_class(constraint.class.as_str())
                    && self.env.lookup_class(constraint.class).is_none()
                    && self.env.lookup_instances(constraint.class).is_none();
                if !class_untracked {
                    if self.reported_as_class_op(&constraint) {
                        continue;
                    }
                    // Concrete constraint that can't be solved — this is a type
                    // error (e.g., Num Bool from `if 42 then ...`)
                    let args_str = args
                        .iter()
                        .map(|t| {
                            let shown = crate::diagnostics::pretty_ty(t);
                            if shown.contains(' ') && !shown.starts_with(['(', '[']) {
                                format!("({shown})")
                            } else {
                                shown
                            }
                        })
                        .collect::<Vec<_>>()
                        .join(" ");
                    let diag = Diagnostic::error(format!(
                        "No instance for `{} {}`",
                        self.reported_class(&constraint).as_str(),
                        args_str
                    ))
                    .with_code("E0040")
                    .with_label(
                        self.full_span(constraint.span),
                        "no instance matches these types",
                    );
                    self.diag.emit(diag);
                    continue;
                }
                // Untracked (imported) class: fall through and defer to
                // hir-to-core, which owns dictionary resolution for it.
            }

            // Constraint involves type variables and can't be resolved yet —
            // return it for generalization into the type scheme
            unsolved.push(Constraint::new_multi(
                constraint.class,
                args,
                constraint.span,
            ));
        }

        unsolved
    }

    /// Add what the instances that solve numeric `constraints` ask of type
    /// variables in their turn: `W 1 / W 4` needs `Fractional (W a)`, and
    /// through `instance Fractional a => Fractional (W a)` needs `Fractional
    /// a`. Without it `a` had only the literals' `Num` and defaulted to
    /// `Int`. Rigid variables are left out: what is known of them is given.
    fn add_numeric_instance_contexts(&self, constraints: &mut Vec<Constraint>) {
        let numeric = |class: Symbol| {
            matches!(
                class.as_str(),
                "Num" | "Real" | "Integral" | "Fractional" | "Floating" | "RealFrac" | "RealFloat"
            )
        };
        // An instance's context is smaller than its head; the bound is for
        // `UndecidableInstances`.
        const MAX_ADDED: usize = 1000;
        let asked = constraints.len();
        let mut next = 0;
        while next < constraints.len() && constraints.len() < asked + MAX_ADDED {
            let constraint = &constraints[next];
            next += 1;
            let [arg] = constraint.args.as_slice() else {
                continue;
            };
            if !numeric(constraint.class) {
                continue;
            }
            let arg = self.subst.apply_resolved(arg);
            if !matches!(arg, Ty::App(..)) || arg.free_vars().is_empty() {
                continue;
            }
            let (class, span) = (constraint.class, constraint.span);
            let Some((instance, subst)) = self
                .env
                .resolve_instance_multi(class, std::slice::from_ref(&arg))
            else {
                continue;
            };
            let added: Vec<Constraint> = instance
                .context
                .iter()
                .filter(|c| numeric(c.class) && c.args.len() == 1)
                .map(|c| {
                    let arg = self.subst.apply_resolved(&subst.apply(&c.args[0]));
                    Constraint::new_multi(c.class, vec![arg], span)
                })
                .filter(|c| match &c.args[0] {
                    Ty::Var(v) => !self.rigid_vars.contains(&v.id),
                    other => !other.free_vars().is_empty(),
                })
                .collect();
            constraints.extend(added);
        }
    }

    /// Try to solve a constraint recursively, checking instance contexts.
    ///
    /// For multi-parameter typeclasses like `MonadReader r m`, this resolves
    /// instances and recursively checks their context constraints.
    ///
    /// For example, to solve `MonadReader String (StateT Int (ReaderT String IO))`:
    /// 1. Find instance `MonadReader r m => MonadReader r (StateT s m)`
    /// 2. Match: r = String, s = Int, m = ReaderT String IO
    /// 3. Recursively solve context: `MonadReader String (ReaderT String IO)`
    /// 4. Find direct instance `Monad m => MonadReader r (ReaderT r m)`
    /// 5. Match: r = String, m = IO
    /// 6. Recursively solve context: `Monad IO` (builtin - satisfied)
    fn try_solve_constraint_recursive(&self, class: &Symbol, args: &[Ty], depth: usize) -> bool {
        // Prevent infinite recursion
        if depth > 50 {
            return false;
        }
        // Instance heads are matched structurally, so a synonym in the
        // constraint (`MonadError [Char] (ExceptT String IO)`) must be
        // expanded first or it never meets `MonadError e (ExceptT e m)`.
        let expanded: Vec<Ty>;
        let args = if crate::io_closure_mode() {
            expanded = args
                .iter()
                .map(|a| crate::unify::expand_aliases_deep(self, a))
                .collect();
            expanded.as_slice()
        } else {
            args
        };

        // Handle single-argument constraints with existing resolve_instance
        if args.len() == 1 {
            if self.env.resolve_instance(*class, &args[0]).is_some() {
                return true;
            }
            // Also check built-in instances
            if self.is_builtin_instance(*class, &args[0]) {
                return true;
            }
        }

        // Check for built-in multi-argument instances (IO is always a Monad)
        if self.is_builtin_instance_multi(*class, args) {
            return true;
        }

        // Try to resolve with multi-arg instance matching
        if let Some((inst, subst)) = self.env.resolve_instance_multi(*class, args) {
            // Found a matching instance. Now check the instance context.
            // Each context constraint must also be satisfiable.
            for ctx in &inst.context {
                let specialized_args: Vec<Ty> = ctx.args.iter().map(|t| subst.apply(t)).collect();
                if !self.try_solve_constraint_recursive(&ctx.class, &specialized_args, depth + 1) {
                    return false;
                }
            }
            return true;
        }

        false
    }

    /// Check if a multi-argument constraint has a built-in instance.
    fn is_builtin_instance_multi(&self, class: Symbol, args: &[Ty]) -> bool {
        let class_name = class.as_str();

        match class_name {
            // E.63: Generic/NFData satisfied by any concrete type
            "Generic" | "NFData" if args.len() == 1 => !matches!(&args[0], Ty::Var(_)),
            // base's own exception types are `Exception`s: os-string's
            // `trySafe @SomeException` asked for `Exception SomeException`.
            "Exception" if args.len() == 1 => matches!(&args[0], Ty::Con(c) if matches!(
                c.name.as_str(),
                "SomeException" | "SomeAsyncException" | "AsyncException" | "IOException"
                    | "ErrorCall" | "ArithException" | "ArrayException" | "AssertionFailed"
                    | "PatternMatchFail" | "BlockedIndefinitelyOnMVar"
                    | "BlockedIndefinitelyOnSTM" | "Deadlock" | "ExitCode"
            )),
            // Monad IO is always satisfied; also State, Reader, Writer, RWS
            "Monad" if args.len() == 1 => {
                if let Ty::Con(tycon) = &args[0] {
                    if tycon.name.as_str() == "IO" {
                        return true;
                    }
                }
                // Check for partially applied type constructors: State s, Reader r, Writer w, RWS r w s, etc.
                if let Ty::App(f, _) = &args[0] {
                    if let Ty::Con(tycon) = f.as_ref() {
                        let name = tycon.name.as_str();
                        if bhc_types::is_library_transformer_name(name) {
                            // A library instance answers (spec/BHC-BRIEF-0005).
                            return false;
                        }
                        if matches!(
                            name,
                            "State"
                                | "StateT"
                                | "Reader"
                                | "ReaderT"
                                | "Writer"
                                | "WriterT"
                                | "RWS"
                                | "RWST"
                                | "ST"
                                | "Identity"
                                | "Maybe"
                                | "Either"
                        ) {
                            return true;
                        }
                    }
                    // Check for nested applications like StateT s IO, ReaderT r IO, etc.
                    if let Ty::App(ff, _) = f.as_ref() {
                        if let Ty::Con(tycon) = ff.as_ref() {
                            let name = tycon.name.as_str();
                            if bhc_types::is_library_transformer_name(name) {
                                return false;
                            }
                            if matches!(
                                name,
                                "StateT"
                                    | "ReaderT"
                                    | "WriterT"
                                    | "RWST"
                                    | "ExceptT"
                                    | "Either"
                                    | "RWS"
                            ) {
                                return true;
                            }
                        }
                    }
                }
                // Also check nested transformer applications that bottom out in IO
                !crate::io_closure_mode() && self.monad_bottoms_out_in_io(&args[0])
            }
            // Monoid instances
            "Monoid" if args.len() == 1 => {
                // [a] is a Monoid
                if let Ty::List(_) = &args[0] {
                    return true;
                }
                // String is a Monoid
                if let Ty::Con(tycon) = &args[0] {
                    if tycon.name.as_str() == "String" {
                        return true;
                    }
                }
                false
            }
            _ => false,
        }
    }

    /// Check if a monad type bottoms out in IO (e.g., StateT s IO, ReaderT r (StateT s IO), etc.)
    fn monad_bottoms_out_in_io(&self, ty: &Ty) -> bool {
        match ty {
            Ty::Con(tycon) if tycon.name.as_str() == "IO" => true,
            Ty::App(f, _) => {
                // Check if this is a transformer application T x m
                // We need to recursively check m
                match f.as_ref() {
                    Ty::App(_, inner_m) => self.monad_bottoms_out_in_io(inner_m),
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// Check if a type has a built-in instance for a class.
    fn is_builtin_instance(&self, class: Symbol, ty: &Ty) -> bool {
        let class_name = class.as_str();

        // E.63: Generic and NFData are satisfied by any concrete type
        // (Generic is a stub class; NFData is a no-op in strict runtime)
        if matches!(class_name, "Generic" | "NFData") {
            return !matches!(ty, Ty::Var(_));
        }

        // In check mode, be permissive for IsString, Semigroup, Monoid, and Hashable
        // on any concrete type constructor. This handles type aliases like
        // MimeType = Text, FilePath = String, Extensions, etc. that may have
        // derived or newtype-derived instances that BHC cannot resolve.
        if matches!(class_name, "IsString" | "Semigroup" | "Monoid" | "Hashable") {
            match ty {
                Ty::Con(_) | Ty::App(_, _) | Ty::List(_) | Ty::Tuple(_) => return true,
                _ => {}
            }
        }

        // The standard higher-kinded classes (Functor/Foldable/Traversable/...)
        // come from `base`, which BHC does not compile from source, so their
        // instances for the ubiquitous container constructors are never in the
        // instance environment. Recognize them here: without this, the widely
        // used generic instance
        //   instance (Foldable t, Traversable t, C a b) => C a (t b)
        // (e.g. pandoc-types `Walkable a (t b)`) can never resolve when
        // `t ~ []`, because its `Foldable t`/`Traversable t` context specializes
        // to `Foldable []`/`Traversable []` and fails, producing a spurious
        // `No instance for C a [b]`. Match by the head type constructor so both
        // bare (`[]`, `Maybe`) and partially-applied (`Either e`, `Map k`) forms
        // are accepted.
        if matches!(
            class_name,
            "Functor"
                | "Foldable"
                | "Traversable"
                | "Applicative"
                | "Monad"
                | "Alternative"
                | "MonadPlus"
                | "MonadFail"
        ) {
            if let Some(head) = container_head_name(ty) {
                if bhc_types::is_library_transformer_name(head) {
                    return false;
                }
                if matches!(
                    head,
                    "[]" | "Maybe"
                        | "Identity"
                        | "NonEmpty"
                        | "Seq"
                        | "IO"
                        | "Either"
                        | "Map"
                        | "IntMap"
                        | "(,)"
                ) {
                    return true;
                }
            }
        }

        // `Ratio a` (= `Rational` at `Integer`) is a base numeric type with
        // the full numeric tower. It surfaced once local signatures reached
        // typeck: pandoc's `getOffset :: Ratio Integer -> Text` does
        // `(proportion - 1) * (-100 % 2)` and `round`.
        if matches!(
            class_name,
            "Num" | "Fractional" | "Real" | "RealFrac" | "Eq" | "Ord" | "Show"
        ) {
            let is_ratio = match ty {
                Ty::App(f, _) => matches!(f.as_ref(), Ty::Con(tc) if tc.name.as_str() == "Ratio"),
                Ty::Con(tc) => tc.name.as_str() == "Rational",
                _ => false,
            };
            if is_ratio {
                return true;
            }
        }

        match ty {
            Ty::Con(tycon) => {
                let type_name = tycon.name.as_str();
                // Normalize qualified type names (e.g., "T.Text" -> "Text")
                let normalized = if type_name.contains('.') {
                    type_name.rsplit('.').next().unwrap_or(type_name)
                } else {
                    type_name
                };
                matches!(
                    (class_name, normalized),
                    // Num instances
                    ("Num", "Int") | ("Num", "Float") | ("Num", "Double") | ("Num", "Integer") |
                    ("Num", "Word") | ("Num", "Word8") | ("Num", "Word16") | ("Num", "Word32") | ("Num", "Word64") |
                    ("Num", "Int8") | ("Num", "Int16") | ("Num", "Int32") | ("Num", "Int64") |
                    ("Num", "RowSpan") | ("Num", "ColSpan") | ("Num", "RowHeadColumns") |
                    ("Num", "RowNumber") | ("Num", "ColNumber") |
                    // Eq instances
                    ("Eq", "Int") | ("Eq", "Float") | ("Eq", "Double") | ("Eq", "Bool") |
                    ("Eq", "Char") | ("Eq", "String") | ("Eq", "Integer") |
                    ("Eq", "Text") | ("Eq", "ByteString") |
                    ("Eq", "Word") | ("Eq", "Word8") | ("Eq", "Word16") | ("Eq", "Word32") | ("Eq", "Word64") |
                    ("Eq", "Int8") | ("Eq", "Int16") | ("Eq", "Int32") | ("Eq", "Int64") |
                    ("Eq", "RowSpan") | ("Eq", "ColSpan") | ("Eq", "RowHeadColumns") |
                    ("Eq", "RowNumber") | ("Eq", "ColNumber") |
                    ("Eq", "Alignment") | ("Eq", "ColWidth") |
                    ("Eq", "Inline") | ("Eq", "Block") | ("Eq", "Pandoc") | ("Eq", "Meta") |
                    ("Eq", "MetaValue") | ("Eq", "Format") | ("Eq", "QuoteType") | ("Eq", "MathType") |
                    ("Eq", "ListNumberStyle") | ("Eq", "ListNumberDelim") | ("Eq", "CitationMode") |
                    ("Eq", "QName") | ("Eq", "Attr") | ("Eq", "Element") | ("Eq", "Content") |
                    ("Eq", "CData") | ("Eq", "CDataKind") |
                    // Ord instances
                    ("Ord", "Int") | ("Ord", "Float") | ("Ord", "Double") | ("Ord", "Char") | ("Ord", "Integer") |
                    ("Ord", "Text") | ("Ord", "ByteString") |
                    ("Ord", "Word") | ("Ord", "Word8") | ("Ord", "Word16") | ("Ord", "Word32") | ("Ord", "Word64") |
                    ("Ord", "Int8") | ("Ord", "Int16") | ("Ord", "Int32") | ("Ord", "Int64") |
                    ("Ord", "RowSpan") | ("Ord", "ColSpan") | ("Ord", "RowHeadColumns") |
                    ("Ord", "RowNumber") | ("Ord", "ColNumber") |
                    ("Ord", "Alignment") | ("Ord", "Inline") | ("Ord", "Block") |
                    ("Ord", "QName") | ("Ord", "Attr") | ("Ord", "Element") | ("Ord", "Content") |
                    ("Ord", "CData") | ("Ord", "CDataKind") |
                    // Show instances
                    ("Show", "Int") | ("Show", "Float") | ("Show", "Double") | ("Show", "Bool") |
                    ("Show", "Char") | ("Show", "String") | ("Show", "Integer") |
                    ("Show", "Text") | ("Show", "ByteString") |
                    ("Show", "Word") | ("Show", "Word8") | ("Show", "Word16") | ("Show", "Word32") | ("Show", "Word64") |
                    ("Show", "Int8") | ("Show", "Int16") | ("Show", "Int32") | ("Show", "Int64") |
                    ("Show", "RowSpan") | ("Show", "ColSpan") | ("Show", "RowHeadColumns") |
                    ("Show", "Inline") | ("Show", "Block") | ("Show", "Pandoc") | ("Show", "Meta") |
                    ("Show", "Alignment") | ("Show", "ColWidth") |
                    ("Show", "QName") | ("Show", "Attr") | ("Show", "Element") | ("Show", "Content") |
                    ("Show", "CData") | ("Show", "CDataKind") |
                    // Read instances
                    ("Read", "Int") | ("Read", "Float") | ("Read", "Double") |
                    ("Read", "Char") | ("Read", "String") | ("Read", "Integer") |
                    // Fractional instances
                    ("Fractional", "Float") | ("Fractional", "Double") |
                    // IsString instances
                    ("IsString", "String") | ("IsString", "[Char]") |
                    ("IsString", "Text") | ("IsString", "ByteString") |
                    ("IsString", "Doc") |
                    // IsList instances (OverloadedLists)
                    ("IsList", "[]") |
                    // Enum/Bounded instances for Word types and Integer
                    ("Enum", "Integer") |
                    ("Enum", "RowSpan") | ("Enum", "ColSpan") | ("Enum", "RowHeadColumns") |
                    ("Enum", "Word") | ("Enum", "Word8") | ("Enum", "Word16") | ("Enum", "Word32") | ("Enum", "Word64") |
                    ("Enum", "Int8") | ("Enum", "Int16") | ("Enum", "Int32") | ("Enum", "Int64") |
                    ("Bounded", "Word") | ("Bounded", "Word8") | ("Bounded", "Word16") | ("Bounded", "Word32") | ("Bounded", "Word64") |
                    ("Bounded", "Int8") | ("Bounded", "Int16") | ("Bounded", "Int32") | ("Bounded", "Int64") |
                    // Real instances, as in base. A use site asks for them
                    // (`half (7 :: Int)` under `Integral a =>` asks for
                    // `Integral Int`, and `Real` through it) since the
                    // dictionary-passed numeric classes are wanted there.
                    ("Real", "Int") | ("Real", "Integer") | ("Real", "Float") | ("Real", "Double") |
                    ("Real", "Word") | ("Real", "Word8") | ("Real", "Word16") | ("Real", "Word32") | ("Real", "Word64") |
                    ("Real", "Int8") | ("Real", "Int16") | ("Real", "Int32") | ("Real", "Int64") |
                    // Integral instances
                    ("Integral", "Int") | ("Integral", "Integer") |
                    ("Integral", "Word") | ("Integral", "Word8") | ("Integral", "Word16") | ("Integral", "Word32") | ("Integral", "Word64") |
                    ("Integral", "Int8") | ("Integral", "Int16") | ("Integral", "Int32") | ("Integral", "Int64")
                )
            }
            // List instances: Eq [a], Ord [a], Show [a] if element type has the instance
            // IsString [Char] is always valid (String = [Char])
            Ty::List(elem) => {
                if class_name == "IsString" {
                    matches!(elem.as_ref(), Ty::Con(tc) if tc.name.as_str() == "Char")
                } else if class_name == "IsList" {
                    true // [a] is always an IsList instance
                } else {
                    matches!(class_name, "Eq" | "Ord" | "Show" | "Read")
                        && self.is_builtin_instance(class, elem)
                }
            }
            // Tuple instances: Eq (a, b), Ord (a, b), Show (a, b), Read (a, b) if all elements have the instance
            Ty::Tuple(elems) => {
                matches!(class_name, "Eq" | "Ord" | "Show" | "Read")
                    && elems
                        .iter()
                        .all(|elem| self.is_builtin_instance(class, elem))
            }
            // Maybe instances: handled via App pattern
            // Either instances: handled via App pattern
            Ty::App(con, arg) => {
                // Check for Maybe a, Either a b, etc.
                if let Ty::Con(tycon) = con.as_ref() {
                    let type_name = tycon.name.as_str();
                    match (class_name, type_name) {
                        // Maybe a has Eq, Ord, Show, Read if a does
                        ("Eq", "Maybe")
                        | ("Ord", "Maybe")
                        | ("Show", "Maybe")
                        | ("Read", "Maybe") => self.is_builtin_instance(class, arg),
                        // IO a has Show (for debugging)
                        ("Show", "IO") => true,
                        // Doc a is an IsString instance
                        ("IsString", "Doc") => true,
                        _ => false,
                    }
                } else if let Ty::App(inner_con, inner_arg) = con.as_ref() {
                    // Handle Either a b (nested application)
                    if let Ty::Con(tycon) = inner_con.as_ref() {
                        let type_name = tycon.name.as_str();
                        match (class_name, type_name) {
                            // Either a b has Eq, Ord, Show if both a and b do
                            ("Eq", "Either") | ("Ord", "Either") | ("Show", "Either") => {
                                self.is_builtin_instance(class, inner_arg)
                                    && self.is_builtin_instance(class, arg)
                            }
                            _ => false,
                        }
                    } else {
                        false
                    }
                } else {
                    false
                }
            }
            // Type variables can satisfy constraints in some contexts
            // (deferred to constraint solving)
            Ty::Var(_) => false,
            _ => false,
        }
    }

    /// Whether `var` is the operand of a fractional operation
    /// ([`TyCtxt::fractional_operands`]).
    fn is_fractional_operand(&self, var: &TyVar) -> bool {
        self.fractional_operands
            .iter()
            .any(|t| matches!(self.subst.apply_resolved(t), Ty::Var(ref v) if v == var))
    }

    /// Try to default a type variable to satisfy a constraint.
    ///
    /// Following Haskell's defaulting rules:
    /// - Num defaults to Int (or Integer in standard Haskell)
    /// - Fractional defaults to Double
    fn try_default_constraint(&mut self, class: Symbol, var: &TyVar) -> bool {
        // A variable that is already bound is not ambiguous. A caller holding
        // a constraint argument from before a later unification passed one,
        // and overwriting its binding cut the chain to the real type:
        // `2 ^ 64 + 5 :: Integer` defaulted the sum back to `Int` after the
        // annotation had fixed it (#57). Not defaulting leaves the constraint
        // to be checked at the variable's real type.
        if !matches!(self.subst.apply(&Ty::Var(var.clone())), Ty::Var(ref v) if v == var) {
            return false;
        }
        let class_name = class.as_str();

        let default_ty = match class_name {
            "Num" if self.is_fractional_operand(var) => Some(self.builtins.double_ty.clone()),
            "Num" | "Integral" | "Enum" | "Bounded" => {
                // Default to Int
                Some(self.builtins.int_ty.clone())
            }
            "Fractional" | "Floating" | "RealFrac" | "RealFloat" => {
                // Default to Double, as Haskell's `default (Integer, Double)`.
                // `Float` made `show 3.0` take the Float path and print "0".
                Some(self.builtins.double_ty.clone())
            }
            "IsString" => {
                // Default to String ([Char]), matching GHC behavior
                Some(self.builtins.string_ty.clone())
            }
            "IsList" => {
                // Default to list type, matching GHC behavior
                // Create [Int] as a reasonable default, but the element
                // type will be constrained by the literal elements anyway
                Some(Ty::List(Box::new(self.builtins.int_ty.clone())))
            }
            "Eq" | "Ord" | "Show" | "Read" => {
                // These don't have defaults - leave ambiguous
                None
            }
            _ => None,
        };

        if let Some(ty) = default_ty {
            self.subst.insert(var, ty);
            true
        } else {
            false
        }
    }

    /// Apply functional dependency improvement to constraints.
    ///
    /// For each constraint `C t1 t2 ... tn` where class C has fundeps:
    /// - For each fundep `from_indices -> to_indices`:
    ///   - If all types at `from_indices` are ground (no unresolved type vars)
    ///   - Find instances where those types match
    ///   - Unify the constraint's types at `to_indices` with the instance's types
    ///
    /// This allows type inference to propagate information through fundeps.
    /// For example, if we have:
    ///   class Convert a b | a -> b
    ///   instance Convert Int String
    /// And constraint `Convert Int ?x`, fundep improvement will unify `?x` with `String`.
    fn apply_fundep_improvement(&mut self) {
        // Iterate until no more improvements can be made
        let mut changed = true;
        let mut iterations = 0;
        const MAX_ITERATIONS: usize = 100; // Prevent infinite loops
                                           // Constraints already improved through an instance (closure model),
                                           // by class and arguments, so each adds its context only once.
        let mut improved: rustc_hash::FxHashSet<String> = rustc_hash::FxHashSet::default();

        while changed && iterations < MAX_ITERATIONS {
            changed = false;
            iterations += 1;

            // Apply current substitution to constraints
            self.apply_subst_to_constraints();

            // Clone constraints to avoid borrow issues
            let constraints = self.constraints.clone();

            for constraint in &constraints {
                // Look up the class to get its fundeps
                let class_info = match self.env.lookup_class(constraint.class) {
                    Some(info) => info.clone(),
                    None => continue, // Unknown class, skip
                };

                if class_info.fundeps.is_empty() {
                    continue; // No fundeps for this class
                }

                // Get the constraint's type arguments (after substitution)
                let args: Vec<Ty> = constraint
                    .args
                    .iter()
                    .map(|t| self.subst.apply(t))
                    .collect();

                // For each fundep, check if we can improve
                for fundep in &class_info.fundeps {
                    // Check if all "from" types are ground
                    let from_types: Vec<&Ty> =
                        fundep.from.iter().filter_map(|&i| args.get(i)).collect();

                    if from_types.iter().any(|t| self.contains_unresolved_var(t)) {
                        // Not all "from" types are ground yet. Under the
                        // closure model the instance whose head matches them
                        // already fixes the "to" types it determines:
                        // `MonadState [Int] (StateT [t] Identity)` (from
                        // `execState (modify (++ [1])) []`) is `t ~ Int`.
                        if crate::io_closure_mode()
                            && self.improve_by_instance_head(
                                &args,
                                fundep,
                                constraint.class,
                                constraint.span,
                            )
                        {
                            changed = true;
                        }
                        continue;
                    }

                    if crate::io_closure_mode() {
                        if self.improve_by_instance(constraint, &args, fundep, &mut improved) {
                            changed = true;
                        }
                        continue;
                    }

                    // Find matching instances
                    if let Some(instances) = self.env.lookup_instances(constraint.class) {
                        for inst in instances {
                            // Check if this instance matches on the "from" positions
                            let inst_matches = fundep.from.iter().all(|&i| {
                                match (args.get(i), inst.types.get(i)) {
                                    (Some(arg_ty), Some(inst_ty)) => {
                                        self.types_match_for_fundep(arg_ty, inst_ty)
                                    }
                                    _ => false,
                                }
                            });

                            if inst_matches {
                                // Unify the "to" positions
                                for &to_idx in &fundep.to {
                                    // If arg_ty is a type variable, unify it with inst_ty
                                    if let (Some(Ty::Var(v)), Some(inst_ty)) =
                                        (args.get(to_idx), inst.types.get(to_idx))
                                    {
                                        if !self.subst.contains(v) {
                                            self.subst.insert(v, inst_ty.clone());
                                            changed = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// One fundep improvement step through the instance that matches the
    /// constraint's determining positions, instantiated properly.
    ///
    /// The instance head is matched one-way against the ground `from`
    /// arguments; its remaining variables get fresh unification variables;
    /// the `to` arguments are unified with the instantiated head; and the
    /// instance's context constraints of fundep classes are added, so the
    /// improvement continues through them. `MonadSt ?s (RdT Int (StT Int
    /// IO))` matches `instance MonadSt s m => MonadSt s (RdT r m)`, adds
    /// `MonadSt ?s' (StT Int IO)` with `?s ~ ?s'`, and that one pins `Int`.
    /// The legacy step (closure IO model off) substitutes the instance's own,
    /// uninstantiated variable and ignores the context.
    fn improve_by_instance(
        &mut self,
        constraint: &Constraint,
        args: &[Ty],
        fundep: &crate::env::FunDep,
        improved: &mut rustc_hash::FxHashSet<String>,
    ) -> bool {
        let args: Vec<Ty> = args
            .iter()
            .map(|a| crate::unify::expand_aliases_deep(self, a))
            .collect();
        let args = args.as_slice();
        let key = format!("{}{:?}", constraint.class.as_str(), args);
        if improved.contains(&key) {
            return false;
        }
        let Some(instances) = self
            .env
            .lookup_instances(constraint.class)
            .map(<[_]>::to_vec)
        else {
            return false;
        };
        for inst in &instances {
            let mut theta: FxHashMap<u32, Ty> = FxHashMap::default();
            let matches = fundep
                .from
                .iter()
                .all(|&i| match (inst.types.get(i), args.get(i)) {
                    (Some(pat), Some(arg)) => fundep_match_one_way(pat, arg, &mut theta),
                    _ => false,
                });
            if !matches {
                continue;
            }
            improved.insert(key);
            let mut inst_vars: Vec<TyVar> = inst.types.iter().flat_map(Ty::free_vars).collect();
            for c in &inst.context {
                inst_vars.extend(c.args.iter().flat_map(Ty::free_vars));
            }
            let mut subst = Subst::new();
            for v in inst_vars {
                let t = match theta.get(&v.id) {
                    Some(t) => t.clone(),
                    None => {
                        let fresh = self.fresh_ty();
                        theta.insert(v.id, fresh.clone());
                        fresh
                    }
                };
                subst.insert(&v, t);
            }
            for &to in &fundep.to {
                if let (Some(arg), Some(inst_ty)) = (args.get(to), inst.types.get(to)) {
                    let want = subst.apply(inst_ty);
                    self.unify(arg, &want, constraint.span);
                }
            }
            for c in &inst.context {
                let has_fundeps = self
                    .env
                    .lookup_class(c.class)
                    .is_some_and(|ci| !ci.fundeps.is_empty());
                if has_fundeps {
                    self.constraints.push(Constraint {
                        class: c.class,
                        args: c.args.iter().map(|t| subst.apply(t)).collect(),
                        span: constraint.span,
                    });
                }
            }
            return true;
        }
        false
    }

    /// Fundep improvement through an instance head that matches the
    /// constraint's not yet ground `from` arguments (closure IO model).
    ///
    /// The head is matched one-way, so a match stays a match however the
    /// arguments' variables are solved later. Only an instance whose head
    /// fixes every variable of the `to` positions is used, and its context
    /// is not added: the ground step of [`Self::improve_by_instance`] does
    /// that once the arguments are known. Returns whether the unification
    /// changed anything, so the improvement loop reaches a fixpoint.
    fn improve_by_instance_head(
        &mut self,
        args: &[Ty],
        fundep: &crate::env::FunDep,
        class: Symbol,
        span: Span,
    ) -> bool {
        let args: Vec<Ty> = args
            .iter()
            .map(|a| crate::unify::expand_aliases_deep(self, a))
            .collect();
        // A bare variable in a `from` position would match any head.
        if fundep
            .from
            .iter()
            .any(|&i| matches!(args.get(i), Some(Ty::Var(_)) | None))
        {
            return false;
        }
        let Some(instances) = self.env.lookup_instances(class).map(<[_]>::to_vec) else {
            return false;
        };
        let mut found: Option<(Ty, Ty)> = None;
        for inst in &instances {
            let mut theta: FxHashMap<u32, Ty> = FxHashMap::default();
            let matches = fundep
                .from
                .iter()
                .all(|&i| match (inst.types.get(i), args.get(i)) {
                    (Some(pat), Some(arg)) => fundep_match_one_way(pat, arg, &mut theta),
                    _ => false,
                });
            if !matches {
                continue;
            }
            for &to in &fundep.to {
                let (Some(arg), Some(inst_ty)) = (args.get(to), inst.types.get(to)) else {
                    return false;
                };
                if inst_ty
                    .free_vars()
                    .iter()
                    .any(|v| !theta.contains_key(&v.id))
                {
                    return false;
                }
                let mut subst = Subst::new();
                for v in inst_ty.free_vars() {
                    subst.insert(&v, theta[&v.id].clone());
                }
                if found.is_some() {
                    // More than one instance (or `to` position): leave it to
                    // the ground step.
                    return false;
                }
                found = Some((arg.clone(), subst.apply(inst_ty)));
            }
        }
        let Some((arg, want)) = found else {
            return false;
        };
        if self.subst.apply_resolved(&arg) == self.subst.apply_resolved(&want) {
            return false;
        }
        self.unify(&arg, &want, span);
        // A failed unification (a genuine fundep conflict, reported) changed
        // nothing to iterate on.
        self.subst.apply_resolved(&arg) == self.subst.apply_resolved(&want)
    }

    /// Check if a type contains any unresolved type variables.
    fn contains_unresolved_var(&self, ty: &Ty) -> bool {
        match ty {
            Ty::Var(v) => !self.subst.contains(v),
            Ty::Con(_) | Ty::Prim(_) | Ty::Error | Ty::Nat(_) | Ty::TyList(_) => false,
            Ty::App(f, a) => self.contains_unresolved_var(f) || self.contains_unresolved_var(a),
            Ty::Fun(a, b) => self.contains_unresolved_var(a) || self.contains_unresolved_var(b),
            Ty::Tuple(elems) => elems.iter().any(|t| self.contains_unresolved_var(t)),
            Ty::List(elem) => self.contains_unresolved_var(elem),
            Ty::Forall(_, body) => self.contains_unresolved_var(body),
        }
    }

    /// Check if two types match for fundep purposes.
    /// This is a structural match that treats type constructors as equal if names match.
    fn types_match_for_fundep(&self, ty1: &Ty, ty2: &Ty) -> bool {
        match (ty1, ty2) {
            (Ty::Con(c1), Ty::Con(c2)) => c1.name == c2.name,
            (Ty::App(f1, a1), Ty::App(f2, a2)) => {
                self.types_match_for_fundep(f1, f2) && self.types_match_for_fundep(a1, a2)
            }
            (Ty::Fun(a1, b1), Ty::Fun(a2, b2)) => {
                self.types_match_for_fundep(a1, a2) && self.types_match_for_fundep(b1, b2)
            }
            (Ty::Tuple(e1), Ty::Tuple(e2)) => {
                e1.len() == e2.len()
                    && e1
                        .iter()
                        .zip(e2.iter())
                        .all(|(t1, t2)| self.types_match_for_fundep(t1, t2))
            }
            (Ty::List(e1), Ty::List(e2)) => self.types_match_for_fundep(e1, e2),
            (Ty::Prim(p1), Ty::Prim(p2)) => p1 == p2,
            (Ty::Nat(n1), Ty::Nat(n2)) => n1 == n2,
            _ => false,
        }
    }

    /// Build the Pandoc `Attr` type: `(Text, [Text], [(Text, Text)])`.
    fn pandoc_attr_ty(&self) -> Ty {
        let text = self.builtins.text_ty.clone();
        Ty::Tuple(vec![
            text.clone(),
            Ty::List(Box::new(text.clone())),
            Ty::List(Box::new(Ty::Tuple(vec![text.clone(), text]))),
        ])
    }

    /// Build the Pandoc `ColSpec` type: `(Alignment, ColWidth)`.
    fn pandoc_colspec_ty(&self) -> Ty {
        Ty::Tuple(vec![
            Ty::Con(TyCon::new(Symbol::intern("Alignment"), Kind::Star)),
            Ty::Con(TyCon::new(Symbol::intern("ColWidth"), Kind::Star)),
        ])
    }

    /// Register built-in types in the environment.
    pub fn register_builtins(&mut self) {
        self.builtins = Builtins::new();

        // Register type constructors
        self.env.register_type_con(self.builtins.int_con.clone());
        self.env.register_type_con(self.builtins.float_con.clone());
        self.env.register_type_con(self.builtins.char_con.clone());
        self.env.register_type_con(self.builtins.bool_con.clone());
        self.env.register_type_con(self.builtins.string_con.clone());
        self.env.register_type_con(self.builtins.list_con.clone());
        self.env.register_type_con(self.builtins.maybe_con.clone());
        self.env.register_type_con(self.builtins.either_con.clone());
        self.env.register_type_con(self.builtins.io_con.clone());

        // Register Integer type constructor
        self.env
            .register_type_con(self.builtins.integer_con.clone());

        // Register Word type constructors
        self.env.register_type_con(self.builtins.word_con.clone());
        self.env.register_type_con(self.builtins.word8_con.clone());
        self.env.register_type_con(self.builtins.word16_con.clone());
        self.env.register_type_con(self.builtins.word32_con.clone());
        self.env.register_type_con(self.builtins.word64_con.clone());

        // Register Rational type constructor
        self.env
            .register_type_con(self.builtins.rational_con.clone());

        // Register shape-indexed tensor type constructors
        self.env.register_type_con(self.builtins.tensor_con.clone());
        self.env
            .register_type_con(self.builtins.dyn_tensor_con.clone());
        self.env
            .register_type_con(self.builtins.shape_witness_con.clone());

        // Register built-in data constructors
        self.builtins.register_data_cons(&mut self.env);

        // Register primitive operators (+, -, *, etc.)
        self.builtins.register_primitive_ops(&mut self.env);

        // Register dynamic tensor operations (toDynamic, fromDynamic, etc.)
        self.builtins.register_dyn_tensor_ops(&mut self.env);
    }

    /// Register builtins using the DefIds from the lowering pass.
    ///
    /// The lowering pass assigns DefIds to builtin functions and constructors.
    /// This method registers those builtins in the type environment with the
    /// correct DefIds so that type checking can find them.
    pub fn register_lowered_builtins(
        &mut self,
        defs: &crate::DefMap,
        local_value_ids: &rustc_hash::FxHashSet<DefId>,
    ) {
        use bhc_lower::DefKind;
        self.def_names
            .extend(defs.iter().map(|(id, info)| (*id, info.name)));
        use bhc_types::TyVar;

        // Type variables for polymorphic types
        let a = TyVar::new_star(0xFFFF_0000);
        let b = TyVar::new_star(0xFFFF_0001);
        let c = TyVar::new_star(0xFFFF_0002);

        // First pass: register data constructors
        for (_def_id, def_info) in defs.iter() {
            // Only process constructor kinds
            if !matches!(
                def_info.kind,
                DefKind::Constructor | DefKind::StubConstructor
            ) {
                continue;
            }

            let name = def_info.name.as_str();
            let mut is_builtin_con = true;
            let scheme = match name {
                // Bool constructors
                "True" | "False" => Scheme::mono(self.builtins.bool_ty.clone()),

                // Ordering constructors. Without a scheme here each was one
                // type variable for the whole module: `max LT 3` and
                // `[LT, 'a']` compiled, and `print (max LT EQ)` printed an
                // address, the argument's type unknown.
                "LT" | "EQ" | "GT" => Scheme::mono(self.builtins.ordering_ty.clone()),

                // Maybe constructors
                "Nothing" => {
                    // Nothing :: Maybe a
                    let maybe_a = Ty::App(
                        Box::new(Ty::Con(self.builtins.maybe_con.clone())),
                        Box::new(Ty::Var(a.clone())),
                    );
                    Scheme::poly(vec![a.clone()], maybe_a)
                }
                "Just" => {
                    // Just :: a -> Maybe a
                    let maybe_a = Ty::App(
                        Box::new(Ty::Con(self.builtins.maybe_con.clone())),
                        Box::new(Ty::Var(a.clone())),
                    );
                    Scheme::poly(vec![a.clone()], Ty::fun(Ty::Var(a.clone()), maybe_a))
                }

                // Either constructors
                "Left" => {
                    // Left :: a -> Either a b
                    let either_ab = Ty::App(
                        Box::new(Ty::App(
                            Box::new(Ty::Con(self.builtins.either_con.clone())),
                            Box::new(Ty::Var(a.clone())),
                        )),
                        Box::new(Ty::Var(b.clone())),
                    );
                    Scheme::poly(
                        vec![a.clone(), b.clone()],
                        Ty::fun(Ty::Var(a.clone()), either_ab),
                    )
                }
                "Right" => {
                    // Right :: b -> Either a b
                    let either_ab = Ty::App(
                        Box::new(Ty::App(
                            Box::new(Ty::Con(self.builtins.either_con.clone())),
                            Box::new(Ty::Var(a.clone())),
                        )),
                        Box::new(Ty::Var(b.clone())),
                    );
                    Scheme::poly(
                        vec![a.clone(), b.clone()],
                        Ty::fun(Ty::Var(b.clone()), either_ab),
                    )
                }

                // List constructors
                "[]" => {
                    // [] :: [a]
                    let list_a = Ty::List(Box::new(Ty::Var(a.clone())));
                    Scheme::poly(vec![a.clone()], list_a)
                }
                ":" => {
                    // (:) :: a -> [a] -> [a]
                    let list_a = Ty::List(Box::new(Ty::Var(a.clone())));
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(Ty::Var(a.clone()), Ty::fun(list_a.clone(), list_a)),
                    )
                }

                // Unit constructor
                "()" => Scheme::mono(Ty::unit()),

                // Tuple constructors
                "(,)" => {
                    // (,) :: a -> b -> (a, b)
                    Scheme::poly(
                        vec![a.clone(), b.clone()],
                        Ty::fun(
                            Ty::Var(a.clone()),
                            Ty::fun(
                                Ty::Var(b.clone()),
                                Ty::Tuple(vec![Ty::Var(a.clone()), Ty::Var(b.clone())]),
                            ),
                        ),
                    )
                }
                "(,,)" => {
                    // (,,) :: a -> b -> c -> (a, b, c)
                    let c = TyVar::new_star(0xFFFF_0002);
                    Scheme::poly(
                        vec![a.clone(), b.clone(), c.clone()],
                        Ty::fun(
                            Ty::Var(a.clone()),
                            Ty::fun(
                                Ty::Var(b.clone()),
                                Ty::fun(
                                    Ty::Var(c.clone()),
                                    Ty::Tuple(vec![
                                        Ty::Var(a.clone()),
                                        Ty::Var(b.clone()),
                                        Ty::Var(c.clone()),
                                    ]),
                                ),
                            ),
                        ),
                    )
                }
                // Tuple constructors of arity 4..7. Without these, the on-the-fly
                // constructor (`ensure_tuple_constructor`) hit the arity fallback,
                // which gives the result type `Tuple4 a b c d` (a bare `Con`) with
                // field vars UNRELATED to the tuple components — so a tuple pattern
                // did not tie its bound variables to the corresponding component
                // types. That surfaced when a where/let-bound MULTI-CLAUSE function
                // desugars to `\args -> case (a,..) of (p,..) -> ..` (a 4-tuple
                // scrutinee + tuple patterns), e.g. Writers.AnnotatedTable's
                // `annotateBodySection` (`expected ColNumber, found [(RowSpan,
                // ColSpec)]`). Each must be `a1 -> .. -> an -> (a1, .., an)`.
                "(,,,)" | "(,,,,)" | "(,,,,,)" | "(,,,,,,)" => {
                    let arity = name.matches(',').count() + 1;
                    let vars: Vec<TyVar> = (0..arity)
                        .map(|i| TyVar::new_star(0xFFFF_0000 + i as u32))
                        .collect();
                    let tuple_ty = Ty::Tuple(vars.iter().map(|v| Ty::Var(v.clone())).collect());
                    let con_ty = vars
                        .iter()
                        .rev()
                        .fold(tuple_ty, |acc, v| Ty::fun(Ty::Var(v.clone()), acc));
                    Scheme::poly(vars, con_ty)
                }

                // `NonEmpty`'s constructor where there is no bundled
                // `Data.List.NonEmpty` and the type is a list (`lib.rs`).
                ":|" if !bhc_types::io_closure_mode() => {
                    let list_a = Ty::List(Box::new(Ty::Var(a.clone())));
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(Ty::Var(a.clone()), Ty::fun(list_a.clone(), list_a)),
                    )
                }

                // Text.Pandoc.Definition (pandoc-types) constructors
                // Only match these for stub constructors — user-defined constructors
                // with the same name (e.g. CodeBlock in a local module) should use
                // the generic handler based on arity.
                // Inline type and constructors
                "Str" if def_info.kind == DefKind::StubConstructor => {
                    // Str :: Text -> Inline
                    let inline_con = TyCon::new(Symbol::intern("Inline"), Kind::Star);
                    let inline_ty = Ty::Con(inline_con);
                    Scheme::mono(Ty::fun(self.builtins.text_ty.clone(), inline_ty))
                }
                "Space" | "SoftBreak" | "LineBreak"
                    if def_info.kind == DefKind::StubConstructor =>
                {
                    // Space :: Inline, SoftBreak :: Inline, LineBreak :: Inline
                    let inline_con = TyCon::new(Symbol::intern("Inline"), Kind::Star);
                    Scheme::mono(Ty::Con(inline_con))
                }
                "Emph" | "Underline" | "Strong" | "Strikeout" | "Superscript" | "Subscript"
                | "SmallCaps"
                    if def_info.kind == DefKind::StubConstructor =>
                {
                    // Emph :: [Inline] -> Inline, etc.
                    let inline_con = TyCon::new(Symbol::intern("Inline"), Kind::Star);
                    let inline_ty = Ty::Con(inline_con.clone());
                    let list_inline = Ty::List(Box::new(Ty::Con(inline_con)));
                    Scheme::mono(Ty::fun(list_inline, inline_ty))
                }
                "Span" if def_info.kind == DefKind::StubConstructor => {
                    // Span :: Attr -> [Inline] -> Inline
                    // Attr = (Text, [Text], [(Text, Text)])
                    let inline_con = TyCon::new(Symbol::intern("Inline"), Kind::Star);
                    let inline_ty = Ty::Con(inline_con.clone());
                    let list_inline = Ty::List(Box::new(Ty::Con(inline_con)));
                    let attr_ty = self.pandoc_attr_ty();
                    Scheme::mono(Ty::fun(attr_ty, Ty::fun(list_inline, inline_ty)))
                }
                "Code" if def_info.kind == DefKind::StubConstructor => {
                    // Code :: Attr -> Text -> Inline
                    let inline_con = TyCon::new(Symbol::intern("Inline"), Kind::Star);
                    let inline_ty = Ty::Con(inline_con);
                    let attr_ty = self.pandoc_attr_ty();
                    Scheme::mono(Ty::fun(
                        attr_ty,
                        Ty::fun(self.builtins.text_ty.clone(), inline_ty),
                    ))
                }
                "RawInline" if def_info.kind == DefKind::StubConstructor => {
                    // RawInline :: Format -> Text -> Inline
                    let inline_con = TyCon::new(Symbol::intern("Inline"), Kind::Star);
                    let inline_ty = Ty::Con(inline_con);
                    let format_ty = Ty::Con(TyCon::new(Symbol::intern("Format"), Kind::Star));
                    Scheme::mono(Ty::fun(
                        format_ty,
                        Ty::fun(self.builtins.text_ty.clone(), inline_ty),
                    ))
                }
                "Link" | "Image" if def_info.kind == DefKind::StubConstructor => {
                    // Link :: Attr -> [Inline] -> Target -> Inline
                    // Target = (Text, Text)
                    let inline_con = TyCon::new(Symbol::intern("Inline"), Kind::Star);
                    let inline_ty = Ty::Con(inline_con.clone());
                    let list_inline = Ty::List(Box::new(Ty::Con(inline_con)));
                    let attr_ty = self.pandoc_attr_ty();
                    let target_ty = Ty::Tuple(vec![
                        self.builtins.text_ty.clone(),
                        self.builtins.text_ty.clone(),
                    ]);
                    Scheme::mono(Ty::fun(
                        attr_ty,
                        Ty::fun(list_inline, Ty::fun(target_ty, inline_ty)),
                    ))
                }
                "Note" if def_info.kind == DefKind::StubConstructor => {
                    // Note :: [Block] -> Inline
                    let inline_con = TyCon::new(Symbol::intern("Inline"), Kind::Star);
                    let inline_ty = Ty::Con(inline_con);
                    let block_con = TyCon::new(Symbol::intern("Block"), Kind::Star);
                    let list_block = Ty::List(Box::new(Ty::Con(block_con)));
                    Scheme::mono(Ty::fun(list_block, inline_ty))
                }
                "Math" if def_info.kind == DefKind::StubConstructor => {
                    // Math :: MathType -> Text -> Inline
                    let inline_con = TyCon::new(Symbol::intern("Inline"), Kind::Star);
                    let inline_ty = Ty::Con(inline_con);
                    let mathtype_ty = Ty::Con(TyCon::new(Symbol::intern("MathType"), Kind::Star));
                    Scheme::mono(Ty::fun(
                        mathtype_ty,
                        Ty::fun(self.builtins.text_ty.clone(), inline_ty),
                    ))
                }
                "Quoted" if def_info.kind == DefKind::StubConstructor => {
                    // Quoted :: QuoteType -> [Inline] -> Inline
                    let inline_con = TyCon::new(Symbol::intern("Inline"), Kind::Star);
                    let inline_ty = Ty::Con(inline_con.clone());
                    let list_inline = Ty::List(Box::new(Ty::Con(inline_con)));
                    let quotetype_ty = Ty::Con(TyCon::new(Symbol::intern("QuoteType"), Kind::Star));
                    Scheme::mono(Ty::fun(quotetype_ty, Ty::fun(list_inline, inline_ty)))
                }
                // Block type and constructors
                "Plain" | "Para" if def_info.kind == DefKind::StubConstructor => {
                    // Plain :: [Inline] -> Block, Para :: [Inline] -> Block
                    let block_con = TyCon::new(Symbol::intern("Block"), Kind::Star);
                    let block_ty = Ty::Con(block_con);
                    let inline_con = TyCon::new(Symbol::intern("Inline"), Kind::Star);
                    let list_inline = Ty::List(Box::new(Ty::Con(inline_con)));
                    Scheme::mono(Ty::fun(list_inline, block_ty))
                }
                "Node" if def_info.kind == DefKind::StubConstructor => {
                    // Data.Tree.Node :: forall a. a -> [Tree a] -> Tree a.
                    // Data.Tree is stubbed, so without this `Node` gets the
                    // generic fresh-result fallback (`a -> [b] -> c`) and
                    // construction like `Node x [] :: Tree a` fails.
                    let a = TyVar::new_star(0xFFF0_0001);
                    let tree_con = TyCon::new(
                        Symbol::intern("Tree"),
                        Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star)),
                    );
                    let tree_a = Ty::App(Box::new(Ty::Con(tree_con)), Box::new(Ty::Var(a.clone())));
                    let list_tree_a = Ty::List(Box::new(tree_a.clone()));
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(Ty::Var(a.clone()), Ty::fun(list_tree_a, tree_a)),
                    )
                }
                "LineBlock" if def_info.kind == DefKind::StubConstructor => {
                    // LineBlock :: [[Inline]] -> Block
                    let block_con = TyCon::new(Symbol::intern("Block"), Kind::Star);
                    let block_ty = Ty::Con(block_con);
                    let inline_con = TyCon::new(Symbol::intern("Inline"), Kind::Star);
                    let list_list_inline =
                        Ty::List(Box::new(Ty::List(Box::new(Ty::Con(inline_con)))));
                    Scheme::mono(Ty::fun(list_list_inline, block_ty))
                }
                "CodeBlock" if def_info.kind == DefKind::StubConstructor => {
                    // CodeBlock :: Attr -> Text -> Block
                    let block_con = TyCon::new(Symbol::intern("Block"), Kind::Star);
                    let block_ty = Ty::Con(block_con);
                    let attr_ty = self.pandoc_attr_ty();
                    Scheme::mono(Ty::fun(
                        attr_ty,
                        Ty::fun(self.builtins.text_ty.clone(), block_ty),
                    ))
                }
                "RawBlock" if def_info.kind == DefKind::StubConstructor => {
                    // RawBlock :: Format -> Text -> Block
                    let block_con = TyCon::new(Symbol::intern("Block"), Kind::Star);
                    let block_ty = Ty::Con(block_con);
                    let format_ty = Ty::Con(TyCon::new(Symbol::intern("Format"), Kind::Star));
                    Scheme::mono(Ty::fun(
                        format_ty,
                        Ty::fun(self.builtins.text_ty.clone(), block_ty),
                    ))
                }
                "BlockQuote" if def_info.kind == DefKind::StubConstructor => {
                    // BlockQuote :: [Block] -> Block
                    let block_con = TyCon::new(Symbol::intern("Block"), Kind::Star);
                    let block_ty = Ty::Con(block_con.clone());
                    let list_block = Ty::List(Box::new(Ty::Con(block_con)));
                    Scheme::mono(Ty::fun(list_block, block_ty))
                }
                "BulletList" if def_info.kind == DefKind::StubConstructor => {
                    // BulletList :: [[Block]] -> Block
                    let block_con = TyCon::new(Symbol::intern("Block"), Kind::Star);
                    let block_ty = Ty::Con(block_con.clone());
                    let list_list_block =
                        Ty::List(Box::new(Ty::List(Box::new(Ty::Con(block_con)))));
                    Scheme::mono(Ty::fun(list_list_block, block_ty))
                }
                "Header" if def_info.kind == DefKind::StubConstructor => {
                    // Header :: Int -> Attr -> [Inline] -> Block
                    let block_con = TyCon::new(Symbol::intern("Block"), Kind::Star);
                    let block_ty = Ty::Con(block_con);
                    let inline_con = TyCon::new(Symbol::intern("Inline"), Kind::Star);
                    let list_inline = Ty::List(Box::new(Ty::Con(inline_con)));
                    let attr_ty = self.pandoc_attr_ty();
                    Scheme::mono(Ty::fun(
                        self.builtins.int_ty.clone(),
                        Ty::fun(attr_ty, Ty::fun(list_inline, block_ty)),
                    ))
                }
                "HorizontalRule" if def_info.kind == DefKind::StubConstructor => {
                    let block_con = TyCon::new(Symbol::intern("Block"), Kind::Star);
                    Scheme::mono(Ty::Con(block_con))
                }
                "Div" if def_info.kind == DefKind::StubConstructor => {
                    // Div :: Attr -> [Block] -> Block
                    let block_con = TyCon::new(Symbol::intern("Block"), Kind::Star);
                    let block_ty = Ty::Con(block_con.clone());
                    let list_block = Ty::List(Box::new(Ty::Con(block_con)));
                    let attr_ty = self.pandoc_attr_ty();
                    Scheme::mono(Ty::fun(attr_ty, Ty::fun(list_block, block_ty)))
                }
                "Figure" if def_info.kind == DefKind::StubConstructor => {
                    // Figure :: Attr -> Caption -> [Block] -> Block
                    let block_con = TyCon::new(Symbol::intern("Block"), Kind::Star);
                    let block_ty = Ty::Con(block_con.clone());
                    let list_block = Ty::List(Box::new(Ty::Con(block_con)));
                    let attr_ty = self.pandoc_attr_ty();
                    let caption_ty = Ty::Con(TyCon::new(Symbol::intern("Caption"), Kind::Star));
                    Scheme::mono(Ty::fun(
                        attr_ty,
                        Ty::fun(caption_ty, Ty::fun(list_block, block_ty)),
                    ))
                }
                // Pandoc type constructors
                "Pandoc" if def_info.kind == DefKind::StubConstructor => {
                    // Pandoc :: Meta -> [Block] -> Pandoc
                    let pandoc_con = TyCon::new(Symbol::intern("Pandoc"), Kind::Star);
                    let pandoc_ty = Ty::Con(pandoc_con);
                    let meta_ty = Ty::Con(TyCon::new(Symbol::intern("Meta"), Kind::Star));
                    let block_con = TyCon::new(Symbol::intern("Block"), Kind::Star);
                    let list_block = Ty::List(Box::new(Ty::Con(block_con)));
                    Scheme::mono(Ty::fun(meta_ty, Ty::fun(list_block, pandoc_ty)))
                }
                "Meta" if def_info.kind == DefKind::StubConstructor => {
                    // Meta :: Map Text MetaValue -> Meta
                    let meta_con = TyCon::new(Symbol::intern("Meta"), Kind::Star);
                    let meta_ty = Ty::Con(meta_con);
                    let metavalue_ty = Ty::Con(TyCon::new(Symbol::intern("MetaValue"), Kind::Star));
                    let map_con = TyCon::new(
                        Symbol::intern("Map"),
                        Kind::Arrow(
                            Box::new(Kind::Star),
                            Box::new(Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star))),
                        ),
                    );
                    let map_ty = Ty::App(
                        Box::new(Ty::App(
                            Box::new(Ty::Con(map_con)),
                            Box::new(self.builtins.text_ty.clone()),
                        )),
                        Box::new(metavalue_ty),
                    );
                    Scheme::mono(Ty::fun(map_ty, meta_ty))
                }
                // Format constructor
                "Format" if def_info.kind == DefKind::StubConstructor => {
                    // Format :: Text -> Format
                    let format_con = TyCon::new(Symbol::intern("Format"), Kind::Star);
                    Scheme::mono(Ty::fun(self.builtins.text_ty.clone(), Ty::Con(format_con)))
                }
                // MetaValue constructors
                "MetaMap" if def_info.kind == DefKind::StubConstructor => {
                    let mv_con = TyCon::new(Symbol::intern("MetaValue"), Kind::Star);
                    let mv_ty = Ty::Con(mv_con);
                    let map_con = TyCon::new(
                        Symbol::intern("Map"),
                        Kind::Arrow(
                            Box::new(Kind::Star),
                            Box::new(Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star))),
                        ),
                    );
                    let map_ty = Ty::App(
                        Box::new(Ty::App(
                            Box::new(Ty::Con(map_con)),
                            Box::new(self.builtins.text_ty.clone()),
                        )),
                        Box::new(mv_ty.clone()),
                    );
                    Scheme::mono(Ty::fun(map_ty, mv_ty))
                }
                "MetaList" if def_info.kind == DefKind::StubConstructor => {
                    let mv_con = TyCon::new(Symbol::intern("MetaValue"), Kind::Star);
                    let mv_ty = Ty::Con(mv_con.clone());
                    Scheme::mono(Ty::fun(Ty::List(Box::new(Ty::Con(mv_con))), mv_ty))
                }
                "MetaBool" if def_info.kind == DefKind::StubConstructor => {
                    let mv_con = TyCon::new(Symbol::intern("MetaValue"), Kind::Star);
                    Scheme::mono(Ty::fun(self.builtins.bool_ty.clone(), Ty::Con(mv_con)))
                }
                "MetaString" if def_info.kind == DefKind::StubConstructor => {
                    let mv_con = TyCon::new(Symbol::intern("MetaValue"), Kind::Star);
                    Scheme::mono(Ty::fun(self.builtins.text_ty.clone(), Ty::Con(mv_con)))
                }
                "MetaInlines" if def_info.kind == DefKind::StubConstructor => {
                    let mv_con = TyCon::new(Symbol::intern("MetaValue"), Kind::Star);
                    let inline_con = TyCon::new(Symbol::intern("Inline"), Kind::Star);
                    Scheme::mono(Ty::fun(
                        Ty::List(Box::new(Ty::Con(inline_con))),
                        Ty::Con(mv_con),
                    ))
                }
                "MetaBlocks" if def_info.kind == DefKind::StubConstructor => {
                    let mv_con = TyCon::new(Symbol::intern("MetaValue"), Kind::Star);
                    let block_con = TyCon::new(Symbol::intern("Block"), Kind::Star);
                    Scheme::mono(Ty::fun(
                        Ty::List(Box::new(Ty::Con(block_con))),
                        Ty::Con(mv_con),
                    ))
                }
                // RowSpan, ColSpan, RowHeadColumns newtypes (used in AnnotatedTable, GridTable)
                "RowSpan" | "ColSpan" | "RowHeadColumns"
                    if def_info.kind == DefKind::StubConstructor =>
                {
                    // RowSpan :: Int -> RowSpan, etc.
                    let con = TyCon::new(Symbol::intern(name), Kind::Star);
                    Scheme::mono(Ty::fun(self.builtins.int_ty.clone(), Ty::Con(con)))
                }
                // Row, Cell, etc. from pandoc-types
                "Row" if def_info.kind == DefKind::StubConstructor => {
                    // Row :: Attr -> [Cell] -> Row
                    let row_con = TyCon::new(Symbol::intern("Row"), Kind::Star);
                    let cell_con = TyCon::new(Symbol::intern("Cell"), Kind::Star);
                    let attr_ty = self.pandoc_attr_ty();
                    Scheme::mono(Ty::fun(
                        attr_ty,
                        Ty::fun(Ty::List(Box::new(Ty::Con(cell_con))), Ty::Con(row_con)),
                    ))
                }
                "Cell" if def_info.kind == DefKind::StubConstructor => {
                    // Cell :: Attr -> Alignment -> RowSpan -> ColSpan -> [Block] -> Cell
                    let cell_con = TyCon::new(Symbol::intern("Cell"), Kind::Star);
                    let cell_ty = Ty::Con(cell_con);
                    let attr_ty = self.pandoc_attr_ty();
                    let alignment_ty = Ty::Con(TyCon::new(Symbol::intern("Alignment"), Kind::Star));
                    let rowspan_ty = Ty::Con(TyCon::new(Symbol::intern("RowSpan"), Kind::Star));
                    let colspan_ty = Ty::Con(TyCon::new(Symbol::intern("ColSpan"), Kind::Star));
                    let block_con = TyCon::new(Symbol::intern("Block"), Kind::Star);
                    let list_block = Ty::List(Box::new(Ty::Con(block_con)));
                    Scheme::mono(Ty::fun(
                        attr_ty,
                        Ty::fun(
                            alignment_ty,
                            Ty::fun(
                                rowspan_ty,
                                Ty::fun(colspan_ty, Ty::fun(list_block, cell_ty)),
                            ),
                        ),
                    ))
                }
                // Alignment constructors
                "AlignLeft" | "AlignRight" | "AlignCenter" | "AlignDefault"
                    if def_info.kind == DefKind::StubConstructor =>
                {
                    Scheme::mono(Ty::Con(TyCon::new(Symbol::intern("Alignment"), Kind::Star)))
                }
                // MathType constructors
                "DisplayMath" | "InlineMath" if def_info.kind == DefKind::StubConstructor => {
                    Scheme::mono(Ty::Con(TyCon::new(Symbol::intern("MathType"), Kind::Star)))
                }
                // QuoteType constructors
                "SingleQuote" | "DoubleQuote" if def_info.kind == DefKind::StubConstructor => {
                    Scheme::mono(Ty::Con(TyCon::new(Symbol::intern("QuoteType"), Kind::Star)))
                }
                // ListNumberStyle constructors
                "DefaultStyle" | "Example" | "Decimal" | "LowerRoman" | "UpperRoman"
                | "LowerAlpha" | "UpperAlpha"
                    if def_info.kind == DefKind::StubConstructor =>
                {
                    Scheme::mono(Ty::Con(TyCon::new(
                        Symbol::intern("ListNumberStyle"),
                        Kind::Star,
                    )))
                }
                // ListNumberDelim constructors
                "DefaultDelim" | "Period" | "OneParen" | "TwoParens"
                    if def_info.kind == DefKind::StubConstructor =>
                {
                    Scheme::mono(Ty::Con(TyCon::new(
                        Symbol::intern("ListNumberDelim"),
                        Kind::Star,
                    )))
                }
                // Table constructor (the big one)
                "Table" if def_info.kind == DefKind::StubConstructor => {
                    // Table :: Attr -> Caption -> [ColSpec] -> TableHead -> [TableBody] -> TableFoot -> Block
                    let block_con = TyCon::new(Symbol::intern("Block"), Kind::Star);
                    let block_ty = Ty::Con(block_con);
                    let attr_ty = self.pandoc_attr_ty();
                    let caption_ty = Ty::Con(TyCon::new(Symbol::intern("Caption"), Kind::Star));
                    let colspec_ty = self.pandoc_colspec_ty();
                    let list_colspec = Ty::List(Box::new(colspec_ty));
                    let tablehead_ty = Ty::Con(TyCon::new(Symbol::intern("TableHead"), Kind::Star));
                    let tablebody_ty = Ty::Con(TyCon::new(Symbol::intern("TableBody"), Kind::Star));
                    let list_tablebody = Ty::List(Box::new(tablebody_ty));
                    let tablefoot_ty = Ty::Con(TyCon::new(Symbol::intern("TableFoot"), Kind::Star));
                    Scheme::mono(Ty::fun(
                        attr_ty,
                        Ty::fun(
                            caption_ty,
                            Ty::fun(
                                list_colspec,
                                Ty::fun(
                                    tablehead_ty,
                                    Ty::fun(list_tablebody, Ty::fun(tablefoot_ty, block_ty)),
                                ),
                            ),
                        ),
                    ))
                }
                "TableHead" if def_info.kind == DefKind::StubConstructor => {
                    // TableHead :: Attr -> [Row] -> TableHead
                    let th_con = TyCon::new(Symbol::intern("TableHead"), Kind::Star);
                    let row_con = TyCon::new(Symbol::intern("Row"), Kind::Star);
                    let attr_ty = self.pandoc_attr_ty();
                    Scheme::mono(Ty::fun(
                        attr_ty,
                        Ty::fun(Ty::List(Box::new(Ty::Con(row_con))), Ty::Con(th_con)),
                    ))
                }
                "TableBody" if def_info.kind == DefKind::StubConstructor => {
                    // TableBody :: Attr -> RowHeadColumns -> [Row] -> [Row] -> TableBody
                    let tb_con = TyCon::new(Symbol::intern("TableBody"), Kind::Star);
                    let row_con = TyCon::new(Symbol::intern("Row"), Kind::Star);
                    let attr_ty = self.pandoc_attr_ty();
                    let rhc_ty = Ty::Con(TyCon::new(Symbol::intern("RowHeadColumns"), Kind::Star));
                    let list_row = Ty::List(Box::new(Ty::Con(row_con)));
                    Scheme::mono(Ty::fun(
                        attr_ty,
                        Ty::fun(
                            rhc_ty,
                            Ty::fun(list_row.clone(), Ty::fun(list_row, Ty::Con(tb_con))),
                        ),
                    ))
                }
                "TableFoot" if def_info.kind == DefKind::StubConstructor => {
                    // TableFoot :: Attr -> [Row] -> TableFoot
                    let tf_con = TyCon::new(Symbol::intern("TableFoot"), Kind::Star);
                    let row_con = TyCon::new(Symbol::intern("Row"), Kind::Star);
                    let attr_ty = self.pandoc_attr_ty();
                    Scheme::mono(Ty::fun(
                        attr_ty,
                        Ty::fun(Ty::List(Box::new(Ty::Con(row_con))), Ty::Con(tf_con)),
                    ))
                }
                "Caption" if def_info.kind == DefKind::StubConstructor => {
                    // Caption :: Maybe [Inline] -> [Block] -> Caption
                    let caption_con = TyCon::new(Symbol::intern("Caption"), Kind::Star);
                    let inline_con = TyCon::new(Symbol::intern("Inline"), Kind::Star);
                    let block_con = TyCon::new(Symbol::intern("Block"), Kind::Star);
                    let maybe_short = Ty::App(
                        Box::new(Ty::Con(self.builtins.maybe_con.clone())),
                        Box::new(Ty::List(Box::new(Ty::Con(inline_con)))),
                    );
                    let list_block = Ty::List(Box::new(Ty::Con(block_con)));
                    Scheme::mono(Ty::fun(
                        maybe_short,
                        Ty::fun(list_block, Ty::Con(caption_con)),
                    ))
                }
                // ColWidth constructors
                "ColWidth" if def_info.kind == DefKind::StubConstructor => {
                    // ColWidth :: Double -> ColWidth
                    let cw_con = TyCon::new(Symbol::intern("ColWidth"), Kind::Star);
                    let double_ty = Ty::Con(TyCon::new(Symbol::intern("Double"), Kind::Star));
                    Scheme::mono(Ty::fun(double_ty, Ty::Con(cw_con)))
                }
                "ColWidthDefault" if def_info.kind == DefKind::StubConstructor => {
                    Scheme::mono(Ty::Con(TyCon::new(Symbol::intern("ColWidth"), Kind::Star)))
                }
                // OrderedList, DefinitionList, Cite
                "OrderedList" if def_info.kind == DefKind::StubConstructor => {
                    // OrderedList :: ListAttributes -> [[Block]] -> Block
                    // ListAttributes = (Int, ListNumberStyle, ListNumberDelim)
                    let block_con = TyCon::new(Symbol::intern("Block"), Kind::Star);
                    let block_ty = Ty::Con(block_con.clone());
                    let list_list_block =
                        Ty::List(Box::new(Ty::List(Box::new(Ty::Con(block_con)))));
                    let list_attrs = Ty::Tuple(vec![
                        self.builtins.int_ty.clone(),
                        Ty::Con(TyCon::new(Symbol::intern("ListNumberStyle"), Kind::Star)),
                        Ty::Con(TyCon::new(Symbol::intern("ListNumberDelim"), Kind::Star)),
                    ]);
                    Scheme::mono(Ty::fun(list_attrs, Ty::fun(list_list_block, block_ty)))
                }
                "DefinitionList" if def_info.kind == DefKind::StubConstructor => {
                    // DefinitionList :: [([Inline], [[Block]])] -> Block
                    let block_con = TyCon::new(Symbol::intern("Block"), Kind::Star);
                    let block_ty = Ty::Con(block_con.clone());
                    let inline_con = TyCon::new(Symbol::intern("Inline"), Kind::Star);
                    let item = Ty::Tuple(vec![
                        Ty::List(Box::new(Ty::Con(inline_con))),
                        Ty::List(Box::new(Ty::List(Box::new(Ty::Con(block_con))))),
                    ]);
                    Scheme::mono(Ty::fun(Ty::List(Box::new(item)), block_ty))
                }
                "Cite" if def_info.kind == DefKind::StubConstructor => {
                    // Cite :: [Citation] -> [Inline] -> Inline
                    let inline_con = TyCon::new(Symbol::intern("Inline"), Kind::Star);
                    let inline_ty = Ty::Con(inline_con.clone());
                    let list_inline = Ty::List(Box::new(Ty::Con(inline_con)));
                    let citation_ty = Ty::Con(TyCon::new(Symbol::intern("Citation"), Kind::Star));
                    Scheme::mono(Ty::fun(
                        Ty::List(Box::new(citation_ty)),
                        Ty::fun(list_inline, inline_ty),
                    ))
                }
                // CitationMode constructors
                "AuthorInText" | "SuppressAuthor" | "NormalCitation"
                    if def_info.kind == DefKind::StubConstructor =>
                {
                    Scheme::mono(Ty::Con(TyCon::new(
                        Symbol::intern("CitationMode"),
                        Kind::Star,
                    )))
                }
                // Many newtype (used by Blocks/Inlines)
                "Many" if def_info.kind == DefKind::StubConstructor => {
                    // Many :: Seq a -> Many a
                    let a = TyVar::new_star(0xFFFF_0000);
                    let many_con = TyCon::new(
                        Symbol::intern("Many"),
                        Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star)),
                    );
                    let seq_con = TyCon::new(
                        Symbol::intern("Seq"),
                        Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star)),
                    );
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(
                            Ty::App(Box::new(Ty::Con(seq_con)), Box::new(Ty::Var(a.clone()))),
                            Ty::App(Box::new(Ty::Con(many_con)), Box::new(Ty::Var(a))),
                        ),
                    )
                }
                // RowNumber / ColNumber newtypes
                "RowNumber" | "ColNumber" if def_info.kind == DefKind::StubConstructor => {
                    let con = TyCon::new(Symbol::intern(name), Kind::Star);
                    Scheme::mono(Ty::fun(self.builtins.int_ty.clone(), Ty::Con(con)))
                }
                // Data.Monoid newtypes: Any, All
                "Any" if def_info.kind == DefKind::StubConstructor => {
                    let any_con = TyCon::new(Symbol::intern("Any"), Kind::Star);
                    Scheme::mono(Ty::fun(self.builtins.bool_ty.clone(), Ty::Con(any_con)))
                }
                "All" if def_info.kind == DefKind::StubConstructor => {
                    let all_con = TyCon::new(Symbol::intern("All"), Kind::Star);
                    Scheme::mono(Ty::fun(self.builtins.bool_ty.clone(), Ty::Con(all_con)))
                }
                // NOTE: `Null` deliberately has NO curated arm. It used to be
                // pinned to `Block` (pandoc-types <1.23's no-content block), but
                // Data.Aeson's `Null :: Value` hits the same stub name —
                // Readers.Metadata's case over a `Value` scrutinee then failed
                // with `expected Value, found Block`. The generic fallback
                // (`forall a. a`, instantiated fresh per use) serves both.

                // Text.Pandoc.XML.Light.QName is an external record type stubbed
                // by name only, so the generic fallback gives it a bare fresh-var
                // scheme with no field defs — which makes RECORD construction
                // (`QName{ qName = .., qURI = .., qPrefix = .. }`) infer as a
                // partial function instead of `QName`. Register its real
                // constructor scheme AND field definitions here so record syntax
                // resolves (positional `QName a b c` already worked permissively).
                "QName" | "Text.Pandoc.XML.Light.QName" | "Text.Pandoc.XML.Light.Types.QName" => {
                    let text = self.builtins.text_ty.clone();
                    let maybe_con = self.builtins.maybe_con.clone();
                    let maybe_text = Ty::App(Box::new(Ty::Con(maybe_con)), Box::new(text.clone()));
                    let qname_con = TyCon::new(Symbol::intern("QName"), Kind::Star);
                    self.con_field_defs.insert(
                        def_info.id,
                        vec![
                            (Symbol::intern("qName"), text.clone()),
                            (Symbol::intern("qURI"), maybe_text.clone()),
                            (Symbol::intern("qPrefix"), maybe_text.clone()),
                        ],
                    );
                    Scheme::mono(Ty::fun(
                        text,
                        Ty::fun(maybe_text.clone(), Ty::fun(maybe_text, Ty::Con(qname_con))),
                    ))
                }

                // Text.DocTemplates.Context :: Map Text (Val a) -> Context a
                // A newtype with a single field, stubbed by name only (the
                // doctemplates package is not loaded). Without this the arity
                // fallback below gave it the wrong shape, so `Context m` (as in
                // Writers.Shared's getField/setField/defField) stayed unapplied:
                // `expected (Context a), found (Map Text .. -> ..)`.
                "Context" | "Text.DocTemplates.Context" | "Text.DocTemplates.Internal.Context" => {
                    let a = TyVar::new_star(0xFFFF_0000);
                    let star_to_star = Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star));
                    let context_con = TyCon::new(Symbol::intern("Context"), star_to_star.clone());
                    let val_con = TyCon::new(Symbol::intern("Val"), star_to_star);
                    let map_con = TyCon::new(
                        Symbol::intern("Map"),
                        Kind::Arrow(
                            Box::new(Kind::Star),
                            Box::new(Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star))),
                        ),
                    );
                    // Map Text (Val a)
                    let val_a = Ty::App(Box::new(Ty::Con(val_con)), Box::new(Ty::Var(a.clone())));
                    let map_text_val = Ty::App(
                        Box::new(Ty::App(
                            Box::new(Ty::Con(map_con)),
                            Box::new(self.builtins.text_ty.clone()),
                        )),
                        Box::new(val_a),
                    );
                    // Context a
                    let context_a =
                        Ty::App(Box::new(Ty::Con(context_con)), Box::new(Ty::Var(a.clone())));
                    Scheme::poly(vec![a.clone()], Ty::fun(map_text_val, context_a))
                }

                // Text.Pandoc.XML.Light `Content` constructors. These have
                // curated schemes in the by-name builtin match too, but that only
                // reaches expression uses; the DefId-keyed registration here must
                // also carry the right scheme, otherwise the arity fallback below
                // gives a *different* (wrong-arity) scheme for the same
                // constructor. Using `Elem` as both a pattern and an expression in
                // one clause (`unwrapContent (Elem e) = map Elem (..)` in
                // Readers.Docx.Parse) then unified the two, producing an infinite
                // type (`t occurs in (Element -> t)`).
                "Elem" | "Text.Pandoc.XML.Light.Elem" | "Text.Pandoc.XML.Light.Types.Elem" => {
                    let element_con = TyCon::new(Symbol::intern("Element"), Kind::Star);
                    let content_con = TyCon::new(Symbol::intern("Content"), Kind::Star);
                    Scheme::mono(Ty::fun(Ty::Con(element_con), Ty::Con(content_con)))
                }
                "CRef" | "Text.Pandoc.XML.Light.CRef" | "Text.Pandoc.XML.Light.Types.CRef" => {
                    let content_con = TyCon::new(Symbol::intern("Content"), Kind::Star);
                    Scheme::mono(Ty::fun(self.builtins.text_ty.clone(), Ty::Con(content_con)))
                }
                // Djot.AST.Node :: Pos -> Attr -> a -> Node a. The djot AST node
                // is polymorphic in its content (`Node Block` vs `Node Inline`);
                // the stub gave it a monomorphic scheme, so `convertBlock`'s
                // `D.Node _ _ bl :: D.Node D.Block` and `convertInline`'s
                // `D.Node D.Inline` shared the parameter (`expected D.Block,
                // found D.Inline`). Pos/Attr fields are left permissive. The
                // result type con is `D.Node` (how the alias-qualified type is
                // interned in signatures).
                "Djot.AST.Node" | "D.Node" => {
                    let a = TyVar::new_star(0xFFFF_0000);
                    let p = TyVar::new_star(0xFFFF_0001);
                    let q = TyVar::new_star(0xFFFF_0002);
                    let node_con = TyCon::new(
                        Symbol::intern("D.Node"),
                        Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star)),
                    );
                    let node_a = Ty::App(Box::new(Ty::Con(node_con)), Box::new(Ty::Var(a.clone())));
                    Scheme::poly(
                        vec![a.clone(), p.clone(), q.clone()],
                        Ty::fun(Ty::Var(p), Ty::fun(Ty::Var(q), Ty::fun(Ty::Var(a), node_a))),
                    )
                }

                // Citeproc's `Citation a` record constructor (citationId /
                // citationNoteNumber / citationItems). Distinct from pandoc-types'
                // nullary-typed `Citation` — the StubConstructor guard keeps the
                // real one on its data-driven scheme. Readers.EndNote builds it
                // with record syntax against `m (Citeproc.Citation Text)`; the
                // arity fallback's bare `Citation` result can't unify with the
                // applied, alias-qualified type con in that signature.
                "Citeproc.Citation" | "Citation" if def_info.kind == DefKind::StubConstructor => {
                    let a = TyVar::new_star(0xFFFF_0000);
                    let p = TyVar::new_star(0xFFFF_0001);
                    let q = TyVar::new_star(0xFFFF_0002);
                    let r = TyVar::new_star(0xFFFF_0003);
                    let citation_con = TyCon::new(
                        Symbol::intern("Citeproc.Citation"),
                        Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star)),
                    );
                    let citation_a = Ty::App(
                        Box::new(Ty::Con(citation_con)),
                        Box::new(Ty::Var(a.clone())),
                    );
                    self.con_field_defs.insert(
                        def_info.id,
                        vec![
                            (Symbol::intern("citationId"), Ty::Var(p.clone())),
                            (Symbol::intern("citationNoteNumber"), Ty::Var(q.clone())),
                            (Symbol::intern("citationItems"), Ty::Var(r.clone())),
                        ],
                    );
                    Scheme::poly(
                        vec![a.clone(), p.clone(), q.clone(), r.clone()],
                        Ty::fun(
                            Ty::Var(p),
                            Ty::fun(Ty::Var(q), Ty::fun(Ty::Var(r), citation_a)),
                        ),
                    )
                }

                // Text.HTML.TagSoup `Tag str` constructors. Same split-registration
                // hazard as `Elem`/`CRef`: without a DefId-keyed scheme the arity
                // fallback disagrees with the pattern side, so using e.g. `TagText`
                // as both a pattern and an expression in one clause
                // (SelfContained's `\case TagText s -> TagText . toText <$> ..`)
                // produced an infinite type. `str` is polymorphic; the attribute
                // list is left permissive (`[b]`).
                "TagText"
                | "Text.HTML.TagSoup.TagText"
                | "TagClose"
                | "Text.HTML.TagSoup.TagClose"
                | "TagComment"
                | "Text.HTML.TagSoup.TagComment"
                | "TagWarning"
                | "Text.HTML.TagSoup.TagWarning" => {
                    // TagText/TagClose/TagComment/TagWarning :: str -> Tag str
                    let a = TyVar::new_star(0xFFFF_0000);
                    let tag_con = TyCon::new(
                        Symbol::intern("Tag"),
                        Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star)),
                    );
                    let tag_a = Ty::App(Box::new(Ty::Con(tag_con)), Box::new(Ty::Var(a.clone())));
                    Scheme::poly(vec![a.clone()], Ty::fun(Ty::Var(a.clone()), tag_a))
                }
                "TagOpen" | "Text.HTML.TagSoup.TagOpen" => {
                    // TagOpen :: str -> [Attribute str] -> Tag str
                    let a = TyVar::new_star(0xFFFF_0000);
                    let b = TyVar::new_star(0xFFFF_0001);
                    let tag_con = TyCon::new(
                        Symbol::intern("Tag"),
                        Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star)),
                    );
                    let tag_a = Ty::App(Box::new(Ty::Con(tag_con)), Box::new(Ty::Var(a.clone())));
                    let attrs = Ty::List(Box::new(Ty::Var(b.clone())));
                    Scheme::poly(
                        vec![a.clone(), b.clone()],
                        Ty::fun(Ty::Var(a.clone()), Ty::fun(attrs, tag_a)),
                    )
                }

                // For imported constructors that aren't known builtins,
                // create a function type based on the constructor's arity.
                // Mark as non-builtin so we only register by DefId (not by name),
                // avoiding name collisions between same-named constructors from
                // different modules.
                _ => {
                    is_builtin_con = false;
                    // The interface's own scheme when it carried one. The
                    // synthesis below gives every field a FRESH variable
                    // unrelated to the result's parameters, so
                    // `NoArg :: a -> ArgDescr a` arrives as `b -> ArgDescr a`
                    // and a lambda checked against it keeps a free type. It is
                    // still computed, for its side effects.
                    let iface_scheme = def_info.type_scheme.clone();
                    let synthesized =
                        if let (Some(arity), Some(type_con_name), Some(type_param_count)) = (
                            def_info.arity,
                            def_info.type_con_name,
                            def_info.type_param_count,
                        ) {
                            // Build proper polymorphic type: forall a1 .. an b1 .. bm. b1 -> b2 -> ... -> bm -> TypeCon a1 .. an
                            // where a1..an are result type params and b1..bm are field type params

                            // Create result type parameters (a1 .. an)
                            let result_type_params: Vec<TyVar> = (0..type_param_count)
                                .map(|i| TyVar::new_star(0xFFFE_0000 + i as u32))
                                .collect();

                            // Create field type parameters (b1 .. bm) - these must also be quantified
                            let field_type_params: Vec<TyVar> = (0..arity)
                                .map(|i| TyVar::new_star(0xFFFF_0000 + i as u32))
                                .collect();

                            // Build the result type: TypeCon a1 a2 ... an
                            let kind = Self::compute_type_con_kind(type_param_count);
                            let type_con = TyCon::new(type_con_name, kind);
                            let result_ty =
                                result_type_params
                                    .iter()
                                    .fold(Ty::Con(type_con), |acc, param| {
                                        Ty::App(Box::new(acc), Box::new(Ty::Var(param.clone())))
                                    });

                            // Build the constructor type: b1 -> b2 -> ... -> bm -> ResultType
                            // Build from inside out: result <- bm <- bm-1 <- ... <- b1
                            let field_types: Vec<Ty> = field_type_params
                                .iter()
                                .map(|tv| Ty::Var(tv.clone()))
                                .collect();

                            let mut con_ty = result_ty;
                            for field_ty in field_types.iter().rev() {
                                con_ty = Ty::fun(field_ty.clone(), con_ty);
                            }

                            // Track constructor → type mapping for RecordUpdate
                            self.type_to_data_cons
                                .entry(type_con_name)
                                .or_default()
                                .push(def_info.id);

                            // If we have field names, register field definitions for record construction
                            // Note: we don't store the field types here since they're quantified
                            // and will be instantiated fresh each time. We only need the names.
                            if let Some(ref field_names) = def_info.field_names {
                                let field_defs: Vec<(Symbol, Ty)> = field_names
                                    .iter()
                                    .zip(field_types.iter())
                                    .map(|(name, ty)| (*name, ty.clone()))
                                    .collect();
                                self.con_field_defs.insert(def_info.id, field_defs);
                            }

                            // Combine all type parameters: result params + field params
                            let all_params: Vec<TyVar> = result_type_params
                                .into_iter()
                                .chain(field_type_params)
                                .collect();

                            Scheme::poly(all_params, con_ty)
                        } else if let Some(arity) = def_info.arity {
                            // No type info, fall back to fresh type variables
                            let result = self.fresh_ty();
                            let mut con_ty = result;
                            for _ in 0..arity {
                                let arg = self.fresh_ty();
                                con_ty = Ty::fun(arg, con_ty);
                            }
                            Scheme::mono(con_ty)
                        } else {
                            // No arity info: a PROPERLY POLYMORPHIC `forall a. a`, so
                            // each use instantiates its own fresh var. A `mono(fresh)`
                            // here would share ONE free var across every use of the
                            // constructor, so using the same arity-less stub con as a
                            // pattern (e.g. `Text (CData _ s _)`, arity 1) and as an
                            // expression (`Text $ CData …`) pins that single var two
                            // ways and conflicts (`expected (t -> t), found Content`
                            // in Text.Pandoc.Readers.JATS).
                            let v = TyVar::new_star(0xFFFF_0000);
                            Scheme::poly(vec![v.clone()], Ty::Var(v))
                        };
                    iface_scheme.unwrap_or(synthesized)
                }
            };

            // Register the constructor with its DefId from the lowering pass.
            // For known builtins, register by both name and DefId (needed for
            // by-name lookups in builtins.rs). For user-defined constructors,
            // only register by DefId to avoid name collisions between
            // same-named constructors from different modules (e.g., Types.CedarEngine
            // arity 0 vs Cedar.CedarEngine arity 3).
            if is_builtin_con {
                self.env
                    .register_data_con(def_info.id, def_info.name, scheme);
            } else {
                self.env
                    .register_data_con_by_id(def_info.id, def_info.name, scheme);
            }
        }

        // Helper to create common type schemes
        let num_binop = || {
            // a -> a -> a (polymorphic, allows Int, Integer, Float, Double)
            Scheme::poly(
                vec![a.clone()],
                Ty::fun(
                    Ty::Var(a.clone()),
                    Ty::fun(Ty::Var(a.clone()), Ty::Var(a.clone())),
                ),
            )
        };

        let cmp_binop = || {
            // a -> a -> Bool (for Ord types, polymorphic like eq_binop)
            Scheme::poly(
                vec![a.clone()],
                Ty::fun(
                    Ty::Var(a.clone()),
                    Ty::fun(Ty::Var(a.clone()), self.builtins.bool_ty.clone()),
                ),
            )
        };

        let eq_binop = || {
            // a -> a -> Bool (for Eq types, polymorphic)
            Scheme::poly(
                vec![a.clone()],
                Ty::fun(
                    Ty::Var(a.clone()),
                    Ty::fun(Ty::Var(a.clone()), self.builtins.bool_ty.clone()),
                ),
            )
        };

        // Systemic re-alignment for the bhc-lower ↔ bhc-typeck builtin-list drift.
        //
        // `Builtins::register_primitive_ops` registers each builtin scheme at a
        // DefId it GUESSES by index (`next_id + position`), assuming its `ops`
        // list is in the same order as bhc-lower's `builtin_funcs`. The two lists
        // have drifted, so a builtin's *real* lowering DefId frequently carries
        // an unrelated op's scheme (this is how `optional` ended up typed as
        // `[Char] -> Bool` and `getModificationTime` as `Map String a -> Maybe a`).
        //
        // `register_value` also records every op *by name* (in the outermost
        // env scope), so here — where we have the real lowering DefId for each
        // name — we re-register each known builtin at its REAL DefId using the
        // name-keyed scheme. The curated `match name` below then overrides
        // specific names that need a different scheme (e.g. `optional`).
        for (_def_id, def_info) in defs.iter() {
            if matches!(
                def_info.kind,
                DefKind::PatVar
                    | DefKind::ImportedValue
                    | DefKind::Constructor
                    | DefKind::StubConstructor
            ) {
                continue;
            }
            // Never override a value the module defines itself.
            if local_value_ids.contains(&def_info.id) {
                continue;
            }
            // Only re-align when this DefId ALREADY carries a scheme from the
            // index-based pass — i.e. a *collision*, where the drift landed some
            // other op's scheme on this builtin's real DefId. Builtins whose real
            // DefId is unclaimed take the permissive fresh-var path (second pass)
            // and must be left alone: forcing their (often wrong/incomplete)
            // ops-table scheme on them regresses widely (measured 2026-07-21:
            // dropping this guard cascades via pandoc-types Builder.hs → 93→76).
            if self.env.lookup_def_id(def_info.id).is_none() {
                continue;
            }
            if let Some(scheme) = self.env.lookup_by_name(def_info.name).cloned() {
                self.env.insert_global(def_info.id, scheme);
            }
        }

        if let Some((id, _)) = defs.iter().find(|(_, d)| d.name.as_str() == "$") {
            self.dollar_def = Some(*id);
        }
        self.class_op_defs =
            defs.iter()
                // The Prelude's own: not a name this module defines, a pattern
                // variable, or a value another module's interface gave a type.
                .filter(|(id, d)| {
                    !local_value_ids.contains(id)
                        && !matches!(d.kind, DefKind::PatVar | DefKind::ImportedValue)
                        && d.type_scheme.is_none()
                })
                .filter_map(|(id, d)| {
                    let class = match d.name.as_str() {
                        "show" | "print" => ("Show", false),
                        "==" | "/=" => ("Eq", false),
                        "<" | "<=" | ">" | ">=" | "compare" | "max" | "min" => ("Ord", false),
                        "maximum" | "minimum" => ("Ord", true),
                        "+" | "-" | "*" | "negate" | "abs" | "signum" => ("Num", false),
                        "sum" | "product" => ("Num", true),
                        "/" | "recip" => ("Fractional", false),
                        "fromIntegral" | "toInteger" | "even" | "odd" | "div" | "mod" | "quot"
                        | "rem" | "divMod" | "quotRem" | "gcd" | "lcm" => ("Integral", false),
                        "sqrt" | "exp" | "log" | "sin" | "cos" | "tan" | "asin" | "acos"
                        | "atan" | "sinh" | "cosh" | "tanh" | "asinh" | "acosh" | "atanh"
                        | "logBase" | "**" => ("Floating", false),
                        "atan2" | "isNaN" | "isInfinite" | "isIEEE" | "isDenormalized"
                        | "isNegativeZero" | "floatRadix" | "floatDigits" | "floatRange"
                        | "exponent" | "significand" => ("RealFloat", false),
                        "truncate" | "round" | "floor" | "ceiling" => ("RealFrac", false),
                        "succ" | "pred" | "fromEnum" => ("Enum", false),
                        "toEnum" => ("Enum", true),
                        "<>" | "mappend" => ("Semigroup", false),
                        "mconcat" | "mempty" => ("Monoid", true),
                        "realToFrac" | "toRational" => ("Real", false),
                        _ => return None,
                    };
                    Some((*id, class))
                })
                .collect();
        self.numeric_conversion_defs = defs
            .iter()
            .filter(|(_, d)| {
                matches!(
                    d.name.as_str(),
                    "fromInteger"
                        | "fromIntegral"
                        | "realToFrac"
                        | "truncate"
                        | "round"
                        | "floor"
                        | "ceiling"
                )
            })
            .map(|(id, _)| *id)
            .collect();

        // For each def in the lowering pass's def map, register it with a type
        for (_def_id, def_info) in defs.iter() {
            // Skip pattern variables (function parameters, let-bound vars) —
            // they should never be registered as global builtins.
            // Also skip imported values from other modules in the same compilation
            // unit — they should get their type scheme from the registry (second pass),
            // not hardcoded Prelude types (e.g., Cache.lookup != Prelude.lookup).
            if matches!(def_info.kind, DefKind::PatVar | DefKind::ImportedValue) {
                continue;
            }
            // Skip names the module defines itself (top-level values, class
            // and instance methods) — the user's definition shadows any
            // same-named Prelude builtin, so it must not get the hardcoded
            // builtin scheme. Its type comes from inference or its signature.
            if local_value_ids.contains(&def_info.id) {
                continue;
            }
            // A value loaded from a module interface carries the scheme its
            // module inferred; it is not a builtin, whatever its name. A class
            // method `getModificationTime :: String -> m Int` imported from a
            // `.bhi` took System.Directory's `FilePath -> IO UTCTime` here,
            // and every `P.getModificationTime` use was typed at IO.
            if def_info.type_scheme.is_some()
                && bhc_index::Idx::index(def_info.id) >= bhc_lower::BUILTIN_DEF_LIMIT
            {
                continue;
            }
            // Under the closure IO model a transformer name is a library
            // definition (spec/BHC-BRIEF-0005); its type comes from the
            // library, never from the curated builtin schemes below.
            if bhc_types::is_library_transformer_name(
                def_info.name.as_str().rsplit('.').next().unwrap_or(""),
            ) {
                continue;
            }
            let raw_name = def_info.name.as_str();
            // Normalize ByteString variant module names so they share type signatures,
            // EXCEPT for Char8-specific functions that need Char instead of Word8/Int.
            let normalized_name;
            let _is_char8 = raw_name.starts_with("Data.ByteString.Char8.")
                || raw_name.starts_with("Data.ByteString.Lazy.Char8.");
            let name = if let Some(fn_name) = raw_name.strip_prefix("Data.ByteString.Char8.") {
                // Char8 functions that use Char where strict ByteString uses Word8/Int
                // are handled separately below — don't normalize them.
                match fn_name {
                    "pack" | "unpack" | "head" | "last" | "singleton" | "cons" | "snoc"
                    | "uncons" | "unsnoc" | "map" | "filter" | "elem" | "notElem" | "find"
                    | "intercalate" | "concatMap" | "any" | "all" | "foldr" | "foldl"
                    | "foldr'" | "foldl'" | "index" => raw_name,
                    _ => {
                        normalized_name =
                            raw_name.replacen("Data.ByteString.Char8.", "Data.ByteString.", 1);
                        normalized_name.as_str()
                    }
                }
            } else if let Some(fn_name) = raw_name.strip_prefix("Data.ByteString.Lazy.Char8.") {
                match fn_name {
                    "pack" | "unpack" | "head" | "last" | "singleton" | "cons" | "snoc"
                    | "uncons" | "map" | "filter" | "elem" | "notElem" | "find" | "intercalate"
                    | "concatMap" | "any" | "all" | "foldr" | "foldl" | "foldr'" | "foldl'" => {
                        raw_name
                    }
                    _ => {
                        normalized_name = raw_name.replacen(
                            "Data.ByteString.Lazy.Char8.",
                            "Data.ByteString.Lazy.",
                            1,
                        );
                        normalized_name.as_str()
                    }
                }
            } else {
                raw_name
            };
            // The ByteString the module at hand is about.
            let lazy_bytes = raw_name.starts_with("Data.ByteString.Lazy.");
            let bytes_ty = || {
                if lazy_bytes {
                    self.builtins.lazy_bs_ty.clone()
                } else {
                    self.builtins.bytestring_ty.clone()
                }
            };
            // An `IntMap` function the IntMap schemes below do not list takes
            // `Data.Map`'s scheme at `Int` keys: hir-to-core lowers it as the
            // `Map` one (the two share a runtime representation).
            let via_map = raw_name
                .strip_prefix("Data.IntMap.")
                .filter(|op| bhc_types::container_library::INTMAP_VIA_MAP.contains(op));
            let map_name;
            let name = match via_map {
                Some(op) => {
                    map_name = format!("Data.Map.{op}");
                    map_name.as_str()
                }
                None => name,
            };
            if matches!(name, "try" | "Control.Exception.try") {
                self.exception_try_defs.insert(def_info.id);
            }
            // `Set e`, as `Data.Set.fromList` and the other Set schemes
            // below spell it.
            let set_of = |elem: Ty| {
                Ty::App(
                    Box::new(Ty::Con(TyCon::new(
                        Symbol::intern("Set"),
                        Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star)),
                    ))),
                    Box::new(elem),
                )
            };
            let scheme = match name {
                // Arithmetic operators
                // (^) :: (Num a, Integral b) => a -> b -> a (and (^^) alike)
                "^" | "^^" => {
                    let e = TyVar::new_star(0xFFFF_0001);
                    Scheme::poly(
                        vec![a.clone(), e.clone()],
                        Ty::fun(Ty::Var(a.clone()), Ty::fun(Ty::Var(e), Ty::Var(a.clone()))),
                    )
                }
                "+" | "-" | "*" | "/" | "div" | "mod" | "**" => num_binop(),
                // Comparison operators
                "==" | "/=" => eq_binop(),
                "<" | "<=" | ">" | ">=" => cmp_binop(),
                // Boolean operators
                "&&" | "||" => Scheme::mono(Ty::fun(
                    self.builtins.bool_ty.clone(),
                    Ty::fun(self.builtins.bool_ty.clone(), self.builtins.bool_ty.clone()),
                )),
                // List cons
                ":" => {
                    let list_a = Ty::List(Box::new(Ty::Var(a.clone())));
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(Ty::Var(a.clone()), Ty::fun(list_a.clone(), list_a)),
                    )
                }
                // List append
                "++" => {
                    let list_a = Ty::List(Box::new(Ty::Var(a.clone())));
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(list_a.clone(), Ty::fun(list_a.clone(), list_a)),
                    )
                }
                // List indexing
                "!!" => {
                    let list_a = Ty::List(Box::new(Ty::Var(a.clone())));
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(
                            list_a,
                            Ty::fun(self.builtins.int_ty.clone(), Ty::Var(a.clone())),
                        ),
                    )
                }
                // Function composition
                "." => {
                    let c = TyVar::new_star(0xFFFF_0002);
                    Scheme::poly(
                        vec![a.clone(), b.clone(), c.clone()],
                        Ty::fun(
                            Ty::fun(Ty::Var(b.clone()), Ty::Var(c.clone())),
                            Ty::fun(
                                Ty::fun(Ty::Var(a.clone()), Ty::Var(b.clone())),
                                Ty::fun(Ty::Var(a.clone()), Ty::Var(c.clone())),
                            ),
                        ),
                    )
                }
                // Function application
                "$" => Scheme::poly(
                    vec![a.clone(), b.clone()],
                    Ty::fun(
                        Ty::fun(Ty::Var(a.clone()), Ty::Var(b.clone())),
                        Ty::fun(Ty::Var(a.clone()), Ty::Var(b.clone())),
                    ),
                ),
                // Monadic operators (polymorphic over monad m)
                // (>>) :: m a -> m b -> m b
                ">>" => {
                    let m_kind = Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star));
                    let m = TyVar::new(BUILTIN_TYVAR_M, m_kind);
                    let ma = Ty::App(Box::new(Ty::Var(m.clone())), Box::new(Ty::Var(a.clone())));
                    let mb = Ty::App(Box::new(Ty::Var(m.clone())), Box::new(Ty::Var(b.clone())));
                    Scheme::poly(
                        vec![m.clone(), a.clone(), b.clone()],
                        Ty::fun(ma, Ty::fun(mb.clone(), mb)),
                    )
                }
                // (>>=) :: m a -> (a -> m b) -> m b
                ">>=" => {
                    let m_kind = Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star));
                    let m = TyVar::new(BUILTIN_TYVAR_M, m_kind);
                    let ma = Ty::App(Box::new(Ty::Var(m.clone())), Box::new(Ty::Var(a.clone())));
                    let mb = Ty::App(Box::new(Ty::Var(m.clone())), Box::new(Ty::Var(b.clone())));
                    Scheme::poly(
                        vec![m.clone(), a.clone(), b.clone()],
                        Ty::fun(ma, Ty::fun(Ty::fun(Ty::Var(a.clone()), mb.clone()), mb)),
                    )
                }
                // (=<<) :: (a -> m b) -> m a -> m b (flipped >>=)
                "=<<" => {
                    let m_kind = Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star));
                    let m = TyVar::new(BUILTIN_TYVAR_M, m_kind);
                    let ma = Ty::App(Box::new(Ty::Var(m.clone())), Box::new(Ty::Var(a.clone())));
                    let mb = Ty::App(Box::new(Ty::Var(m.clone())), Box::new(Ty::Var(b.clone())));
                    Scheme::poly(
                        vec![m.clone(), a.clone(), b.clone()],
                        Ty::fun(Ty::fun(Ty::Var(a.clone()), mb.clone()), Ty::fun(ma, mb)),
                    )
                }
                // return :: a -> m a
                "return" => {
                    let m_kind = Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star));
                    let m = TyVar::new(BUILTIN_TYVAR_M, m_kind);
                    let ma = Ty::App(Box::new(Ty::Var(m.clone())), Box::new(Ty::Var(a.clone())));
                    Scheme::poly(vec![m, a.clone()], Ty::fun(Ty::Var(a.clone()), ma))
                }
                // pure :: a -> f a
                "pure" => {
                    let f_kind = Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star));
                    let f = TyVar::new(BUILTIN_TYVAR_F, f_kind);
                    let fa = Ty::App(Box::new(Ty::Var(f.clone())), Box::new(Ty::Var(a.clone())));
                    Scheme::poly(vec![f, a.clone()], Ty::fun(Ty::Var(a.clone()), fa))
                }
                // fmap / <$> :: (a -> b) -> f a -> f b
                "fmap" | "<$>" => {
                    let f_kind = Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star));
                    let f = TyVar::new(BUILTIN_TYVAR_F, f_kind);
                    let fa = Ty::App(Box::new(Ty::Var(f.clone())), Box::new(Ty::Var(a.clone())));
                    let fb = Ty::App(Box::new(Ty::Var(f.clone())), Box::new(Ty::Var(b.clone())));
                    Scheme::poly(
                        vec![f, a.clone(), b.clone()],
                        Ty::fun(
                            Ty::fun(Ty::Var(a.clone()), Ty::Var(b.clone())),
                            Ty::fun(fa, fb),
                        ),
                    )
                }
                // <*> :: f (a -> b) -> f a -> f b
                "<*>" => {
                    let f_kind = Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star));
                    let f = TyVar::new(BUILTIN_TYVAR_F, f_kind);
                    let fab = Ty::App(
                        Box::new(Ty::Var(f.clone())),
                        Box::new(Ty::fun(Ty::Var(a.clone()), Ty::Var(b.clone()))),
                    );
                    let fa = Ty::App(Box::new(Ty::Var(f.clone())), Box::new(Ty::Var(a.clone())));
                    let fb = Ty::App(Box::new(Ty::Var(f.clone())), Box::new(Ty::Var(b.clone())));
                    Scheme::poly(vec![f, a.clone(), b.clone()], Ty::fun(fab, Ty::fun(fa, fb)))
                }
                // map :: (a -> b) -> [a] -> [b]
                "map" => {
                    let list_a = Ty::List(Box::new(Ty::Var(a.clone())));
                    let list_b = Ty::List(Box::new(Ty::Var(b.clone())));
                    Scheme::poly(
                        vec![a.clone(), b.clone()],
                        Ty::fun(
                            Ty::fun(Ty::Var(a.clone()), Ty::Var(b.clone())),
                            Ty::fun(list_a, list_b),
                        ),
                    )
                }
                // filter :: (a -> Bool) -> [a] -> [a]
                "filter" => {
                    let list_a = Ty::List(Box::new(Ty::Var(a.clone())));
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(
                            Ty::fun(Ty::Var(a.clone()), self.builtins.bool_ty.clone()),
                            Ty::fun(list_a.clone(), list_a),
                        ),
                    )
                }
                // head :: [a] -> a
                "head" => {
                    let list_a = Ty::List(Box::new(Ty::Var(a.clone())));
                    Scheme::poly(vec![a.clone()], Ty::fun(list_a, Ty::Var(a.clone())))
                }
                // tail :: [a] -> [a]
                "tail" | "reverse" => {
                    let list_a = Ty::List(Box::new(Ty::Var(a.clone())));
                    Scheme::poly(vec![a.clone()], Ty::fun(list_a.clone(), list_a))
                }
                // length :: Foldable t => t a -> Int. Any container, like
                // `elem` (#63): a user Foldable's container becomes a list
                // through its `foldr` in hir-to-core
                // (`lower_foldable_consumer`). The unifier decomposes a list
                // as `App([], a)`, so list uses still unify.
                "length" => {
                    let t = TyVar::new(0xFFFD_0002, Kind::star_to_star());
                    let ta = Ty::App(Box::new(Ty::Var(t.clone())), Box::new(Ty::Var(a.clone())));
                    Scheme::poly(
                        vec![a.clone(), t],
                        Ty::fun(ta, self.builtins.int_ty.clone()),
                    )
                }
                // null :: Foldable t => t a -> Bool
                "null" => {
                    let t = TyVar::new(0xFFFD_0002, Kind::star_to_star());
                    let ta = Ty::App(Box::new(Ty::Var(t.clone())), Box::new(Ty::Var(a.clone())));
                    Scheme::poly(
                        vec![a.clone(), t],
                        Ty::fun(ta, self.builtins.bool_ty.clone()),
                    )
                }
                // take, drop :: Int -> [a] -> [a]
                "take" | "drop" => {
                    let list_a = Ty::List(Box::new(Ty::Var(a.clone())));
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(
                            self.builtins.int_ty.clone(),
                            Ty::fun(list_a.clone(), list_a),
                        ),
                    )
                }
                // sum, product :: [Int] -> Int
                "sum" | "product" => {
                    // (Foldable t, Num a) => t a -> a (polymorphic — not
                    // pinned to Int, else `sum [2.0,3.0] :: Double` fails).
                    // Any container, as `length`.
                    let t = TyVar::new(0xFFFD_0002, Kind::star_to_star());
                    let ta = Ty::App(Box::new(Ty::Var(t.clone())), Box::new(Ty::Var(a.clone())));
                    Scheme::poly(vec![a.clone(), t], Ty::fun(ta, Ty::Var(a.clone())))
                }
                // foldl :: (b -> a -> b) -> b -> t a -> b
                // Any `t a` container, so DeriveFoldable types work — codegen
                // dispatches by expression structure (E.52). The element is
                // the function's `a`: an unrelated container type left it to
                // default to Int, and `foldl (+) 0` over `[Double]` or
                // `[Integer]` added machine ints (#18, #22).
                "foldl" | "foldl'" => {
                    let t = TyVar::new(0xFFFF_00F3, Kind::star_to_star());
                    let ta = Ty::App(Box::new(Ty::Var(t.clone())), Box::new(Ty::Var(a.clone())));
                    Scheme::poly(
                        vec![a.clone(), b.clone(), t],
                        Ty::fun(
                            Ty::fun(
                                Ty::Var(b.clone()),
                                Ty::fun(Ty::Var(a.clone()), Ty::Var(b.clone())),
                            ),
                            Ty::fun(Ty::Var(b.clone()), Ty::fun(ta, Ty::Var(b.clone()))),
                        ),
                    )
                }
                // foldr :: (a -> b -> b) -> b -> t a -> b (see foldl)
                "foldr" => {
                    let t = TyVar::new(0xFFFF_00F3, Kind::star_to_star());
                    let ta = Ty::App(Box::new(Ty::Var(t.clone())), Box::new(Ty::Var(a.clone())));
                    Scheme::poly(
                        vec![a.clone(), b.clone(), t],
                        Ty::fun(
                            Ty::fun(
                                Ty::Var(a.clone()),
                                Ty::fun(Ty::Var(b.clone()), Ty::Var(b.clone())),
                            ),
                            Ty::fun(Ty::Var(b.clone()), Ty::fun(ta, Ty::Var(b.clone()))),
                        ),
                    )
                }
                // zipWith :: (a -> b -> c) -> [a] -> [b] -> [c]
                "zipWith" => {
                    let list_a = Ty::List(Box::new(Ty::Var(a.clone())));
                    let list_b = Ty::List(Box::new(Ty::Var(b.clone())));
                    let list_c = Ty::List(Box::new(Ty::Var(c.clone())));
                    Scheme::poly(
                        vec![a.clone(), b.clone(), c.clone()],
                        Ty::fun(
                            Ty::fun(
                                Ty::Var(a.clone()),
                                Ty::fun(Ty::Var(b.clone()), Ty::Var(c.clone())),
                            ),
                            Ty::fun(list_a, Ty::fun(list_b, list_c)),
                        ),
                    )
                }
                // zip :: [a] -> [b] -> [(a, b)]
                "zip" => {
                    let list_a = Ty::List(Box::new(Ty::Var(a.clone())));
                    let list_b = Ty::List(Box::new(Ty::Var(b.clone())));
                    let pair_ab = Ty::Tuple(vec![Ty::Var(a.clone()), Ty::Var(b.clone())]);
                    let list_pair = Ty::List(Box::new(pair_ab));
                    Scheme::poly(
                        vec![a.clone(), b.clone()],
                        Ty::fun(list_a, Ty::fun(list_b, list_pair)),
                    )
                }
                // zip3 :: [a] -> [b] -> [c] -> [(a, b, c)]
                // zipWith3 :: (a -> b -> c -> d) -> [a] -> [b] -> [c] -> [d]
                // unzip3 :: [(a, b, c)] -> ([a], [b], [c])
                // (their name-keyed schemes drift onto the wrong DefIds)
                "zip3" | "zipWith3" | "unzip3" => {
                    let d = TyVar::new_star(0xFFFF_0003);
                    let list = |t: &TyVar| Ty::List(Box::new(Ty::Var(t.clone())));
                    let triple = Ty::Tuple(vec![
                        Ty::Var(a.clone()),
                        Ty::Var(b.clone()),
                        Ty::Var(c.clone()),
                    ]);
                    let lists = |r: Ty| Ty::fun(list(&a), Ty::fun(list(&b), Ty::fun(list(&c), r)));
                    let (vars, ty) = match name {
                        "zip3" => (
                            vec![a.clone(), b.clone(), c.clone()],
                            lists(Ty::List(Box::new(triple))),
                        ),
                        "zipWith3" => {
                            let f = Ty::fun(
                                Ty::Var(a.clone()),
                                Ty::fun(
                                    Ty::Var(b.clone()),
                                    Ty::fun(Ty::Var(c.clone()), Ty::Var(d.clone())),
                                ),
                            );
                            (
                                vec![a.clone(), b.clone(), c.clone(), d.clone()],
                                Ty::fun(f, lists(list(&d))),
                            )
                        }
                        _ => (
                            vec![a.clone(), b.clone(), c.clone()],
                            Ty::fun(
                                Ty::List(Box::new(triple)),
                                Ty::Tuple(vec![list(&a), list(&b), list(&c)]),
                            ),
                        ),
                    };
                    Scheme::poly(vars, ty)
                }
                // maximum, minimum :: (Foldable t, Ord a) => t a -> a
                "maximum" | "minimum" => {
                    let t = TyVar::new(0xFFFD_0002, Kind::star_to_star());
                    let ta = Ty::App(Box::new(Ty::Var(t.clone())), Box::new(Ty::Var(a.clone())));
                    Scheme::poly(vec![a.clone(), t], Ty::fun(ta, Ty::Var(a.clone())))
                }
                // last :: [a] -> a
                "last" => {
                    let list_a = Ty::List(Box::new(Ty::Var(a.clone())));
                    Scheme::poly(vec![a.clone()], Ty::fun(list_a, Ty::Var(a.clone())))
                }
                // init :: [a] -> [a]
                "init" => {
                    let list_a = Ty::List(Box::new(Ty::Var(a.clone())));
                    Scheme::poly(vec![a.clone()], Ty::fun(list_a.clone(), list_a))
                }
                // concat :: Foldable t => t [a] -> [a]. Any container, like
                // `length` (#63): hir-to-core hands the builtin the
                // container's list (`lower_foldable_consumer`).
                "concat" => {
                    let t = TyVar::new(0xFFFD_0002, Kind::star_to_star());
                    let list_a = Ty::List(Box::new(Ty::Var(a.clone())));
                    let t_list_a = Ty::App(Box::new(Ty::Var(t.clone())), Box::new(list_a.clone()));
                    Scheme::poly(vec![a.clone(), t], Ty::fun(t_list_a, list_a))
                }
                // concatMap :: Foldable t => (a -> [b]) -> t a -> [b]. A list
                // comprehension's generator desugars to `GHC.List`'s, over
                // lists only: the list type is what fixes `x <- "pq"`
                // (OverloadedStrings) as a String.
                "concatMap" | "GHC.List.concatMap" => {
                    let t = TyVar::new(0xFFFD_0002, Kind::star_to_star());
                    let list_b = Ty::List(Box::new(Ty::Var(b.clone())));
                    let f = Ty::fun(Ty::Var(a.clone()), list_b.clone());
                    let (vars, xs) = if name == "concatMap" {
                        let t_a =
                            Ty::App(Box::new(Ty::Var(t.clone())), Box::new(Ty::Var(a.clone())));
                        (vec![a.clone(), b.clone(), t], t_a)
                    } else {
                        (
                            vec![a.clone(), b.clone()],
                            Ty::List(Box::new(Ty::Var(a.clone()))),
                        )
                    };
                    Scheme::poly(vars, Ty::fun(f, Ty::fun(xs, list_b)))
                }
                // id :: a -> a
                "id" => Scheme::poly(
                    vec![a.clone()],
                    Ty::fun(Ty::Var(a.clone()), Ty::Var(a.clone())),
                ),
                // const :: a -> b -> a
                "const" => Scheme::poly(
                    vec![a.clone(), b.clone()],
                    Ty::fun(
                        Ty::Var(a.clone()),
                        Ty::fun(Ty::Var(b.clone()), Ty::Var(a.clone())),
                    ),
                ),
                // error :: String -> a
                "error" => Scheme::poly(
                    vec![a.clone()],
                    Ty::fun(self.builtins.string_ty.clone(), Ty::Var(a.clone())),
                ),
                // undefined :: a
                "undefined" => Scheme::poly(vec![a.clone()], Ty::Var(a.clone())),
                // seq :: a -> b -> b
                "seq" => Scheme::poly(
                    vec![a.clone(), b.clone()],
                    Ty::fun(
                        Ty::Var(a.clone()),
                        Ty::fun(Ty::Var(b.clone()), Ty::Var(b.clone())),
                    ),
                ),
                // negate, abs, signum :: a -> a (polymorphic)
                "negate" | "abs" | "signum" => Scheme::poly(
                    vec![a.clone()],
                    Ty::fun(Ty::Var(a.clone()), Ty::Var(a.clone())),
                ),
                // not :: Bool -> Bool
                "not" => Scheme::mono(Ty::fun(
                    self.builtins.bool_ty.clone(),
                    self.builtins.bool_ty.clone(),
                )),
                // otherwise :: Bool
                "otherwise" => Scheme::mono(self.builtins.bool_ty.clone()),
                // The `Floating`/`RealFloat` functions, at any type: their
                // class is checked after solving (`class_op_defs`), and an
                // operand nothing fixes defaults to `Double`. At `Double`
                // only, `sqrt (2 :: Float)` was a type error.
                "sqrt" | "exp" | "log" | "sin" | "cos" | "tan" | "asin" | "acos" | "atan"
                | "sinh" | "cosh" | "tanh" | "asinh" | "acosh" | "atanh" => Scheme::poly(
                    vec![a.clone()],
                    Ty::fun(Ty::Var(a.clone()), Ty::Var(a.clone())),
                ),
                "atan2" | "logBase" => Scheme::poly(
                    vec![a.clone()],
                    Ty::fun(
                        Ty::Var(a.clone()),
                        Ty::fun(Ty::Var(a.clone()), Ty::Var(a.clone())),
                    ),
                ),
                "isNaN" | "isInfinite" | "isIEEE" | "isDenormalized" | "isNegativeZero" => {
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(Ty::Var(a.clone()), self.builtins.bool_ty.clone()),
                    )
                }
                // The rest of `RealFloat`: `floatRadix :: a -> Integer`,
                // `floatDigits`/`exponent :: a -> Int`, `floatRange :: a ->
                // (Int, Int)`, `significand :: a -> a`, `scaleFloat :: Int ->
                // a -> a`.
                "floatRadix" => Scheme::poly(
                    vec![a.clone()],
                    Ty::fun(Ty::Var(a.clone()), self.builtins.integer_ty.clone()),
                ),
                "floatDigits" | "exponent" => Scheme::poly(
                    vec![a.clone()],
                    Ty::fun(Ty::Var(a.clone()), self.builtins.int_ty.clone()),
                ),
                "floatRange" => Scheme::poly(
                    vec![a.clone()],
                    Ty::fun(
                        Ty::Var(a.clone()),
                        Ty::Tuple(vec![
                            self.builtins.int_ty.clone(),
                            self.builtins.int_ty.clone(),
                        ]),
                    ),
                ),
                // `stimes :: b -> a -> a` (`Integral b`, `Semigroup a`);
                // `sconcat :: f a -> a`: a `NonEmpty`, or the list bhc's
                // builtin `sconcat` also takes.
                "stimes" => Scheme::poly(
                    vec![a.clone(), b.clone()],
                    Ty::fun(
                        Ty::Var(b.clone()),
                        Ty::fun(Ty::Var(a.clone()), Ty::Var(a.clone())),
                    ),
                ),
                "sconcat" => {
                    let f = TyVar::new(0xFFFF_00F4, Kind::star_to_star());
                    Scheme::poly(
                        vec![f.clone(), a.clone()],
                        Ty::fun(
                            Ty::App(Box::new(Ty::Var(f)), Box::new(Ty::Var(a.clone()))),
                            Ty::Var(a.clone()),
                        ),
                    )
                }
                // `Data.Typeable`: `gcast :: c a -> Maybe (c b)`, `gcast1 :: c
                // (t a) -> Maybe (c (t' a))`, `gcast2 :: c (t a b) -> Maybe (c
                // (t' a b))`. Their `Typeable` constraints are met in
                // hir-to-core, from the types at the occurrence.
                // `Data.List`'s `generic*`: `Integral i`, which bhc's scheme
                // leaves off as `fromIntegral`'s does.
                "genericLength" | "genericTake" | "genericDrop" | "genericSplitAt"
                | "genericIndex" | "genericReplicate" => {
                    let elem = Ty::Var(a.clone());
                    let i = Ty::Var(b.clone());
                    let list = Ty::List(Box::new(elem.clone()));
                    let ty = match name {
                        "genericLength" => Ty::fun(list, i),
                        "genericSplitAt" => Ty::fun(
                            i,
                            Ty::fun(list.clone(), Ty::Tuple(vec![list.clone(), list])),
                        ),
                        "genericIndex" => Ty::fun(list, Ty::fun(i, elem)),
                        "genericReplicate" => Ty::fun(i, Ty::fun(elem, list)),
                        _ => Ty::fun(i, Ty::fun(list.clone(), list)),
                    };
                    Scheme::poly(vec![a.clone(), b.clone()], ty)
                }
                "gcast" | "gcast1" | "gcast2" => {
                    let k1 = Kind::star_to_star();
                    let c = TyVar::new(0xFFFF_00F5, k1.clone());
                    let t1 = TyVar::new(0xFFFF_00F6, Kind::Star);
                    let t2 = TyVar::new(0xFFFF_00F7, Kind::Star);
                    let x = TyVar::new(0xFFFF_00F8, Kind::Star);
                    let y = TyVar::new(0xFFFF_00F9, Kind::Star);
                    let applied = |head: &TyVar| {
                        let mut t = Ty::Var(head.clone());
                        let extra: &[&TyVar] = match name {
                            "gcast" => &[],
                            "gcast1" => &[&x],
                            _ => &[&x, &y],
                        };
                        for v in extra {
                            t = Ty::App(Box::new(t), Box::new(Ty::Var((*v).clone())));
                        }
                        Ty::App(Box::new(Ty::Var(c.clone())), Box::new(t))
                    };
                    let maybe = |t: Ty| {
                        Ty::App(
                            Box::new(Ty::Con(self.builtins.maybe_con.clone())),
                            Box::new(t),
                        )
                    };
                    Scheme::poly(
                        vec![c.clone(), t1.clone(), t2.clone(), x.clone(), y.clone()],
                        Ty::fun(applied(&t1), maybe(applied(&t2))),
                    )
                }
                // `Data.Bits`: `isSigned :: a -> Bool`, `bitSizeMaybe :: a ->
                // Maybe Int`.
                "isSigned" => Scheme::poly(
                    vec![a.clone()],
                    Ty::fun(Ty::Var(a.clone()), self.builtins.bool_ty.clone()),
                ),
                "bitSizeMaybe" => Scheme::poly(
                    vec![a.clone()],
                    Ty::fun(
                        Ty::Var(a.clone()),
                        Ty::App(
                            Box::new(Ty::Con(self.builtins.maybe_con.clone())),
                            Box::new(self.builtins.int_ty.clone()),
                        ),
                    ),
                ),
                "significand" => Scheme::poly(
                    vec![a.clone()],
                    Ty::fun(Ty::Var(a.clone()), Ty::Var(a.clone())),
                ),
                "scaleFloat" => Scheme::poly(
                    vec![a.clone()],
                    Ty::fun(
                        self.builtins.int_ty.clone(),
                        Ty::fun(Ty::Var(a.clone()), Ty::Var(a.clone())),
                    ),
                ),
                // show :: a -> String
                "show" => Scheme::poly(
                    vec![a.clone()],
                    Ty::fun(Ty::Var(a.clone()), self.builtins.string_ty.clone()),
                ),
                // print :: a -> IO ()
                "print" => Scheme::poly(
                    vec![a.clone()],
                    Ty::fun(
                        Ty::Var(a.clone()),
                        Ty::App(
                            Box::new(Ty::Con(self.builtins.io_con.clone())),
                            Box::new(Ty::unit()),
                        ),
                    ),
                ),
                // putStrLn, putStr :: String -> IO ()
                "putStrLn" | "putStr" => Scheme::mono(Ty::fun(
                    self.builtins.string_ty.clone(),
                    Ty::App(
                        Box::new(Ty::Con(self.builtins.io_con.clone())),
                        Box::new(Ty::unit()),
                    ),
                )),
                // getLine :: IO String
                "getLine" => Scheme::mono(Ty::App(
                    Box::new(Ty::Con(self.builtins.io_con.clone())),
                    Box::new(self.builtins.string_ty.clone()),
                )),
                // fst :: (a, b) -> a
                "fst" => Scheme::poly(
                    vec![a.clone(), b.clone()],
                    Ty::fun(
                        Ty::Tuple(vec![Ty::Var(a.clone()), Ty::Var(b.clone())]),
                        Ty::Var(a.clone()),
                    ),
                ),
                // snd :: (a, b) -> b
                "snd" => Scheme::poly(
                    vec![a.clone(), b.clone()],
                    Ty::fun(
                        Ty::Tuple(vec![Ty::Var(a.clone()), Ty::Var(b.clone())]),
                        Ty::Var(b.clone()),
                    ),
                ),
                // replicate :: Int -> a -> [a]
                "replicate" => {
                    let list_a = Ty::List(Box::new(Ty::Var(a.clone())));
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(
                            self.builtins.int_ty.clone(),
                            Ty::fun(Ty::Var(a.clone()), list_a),
                        ),
                    )
                }
                // enumFromTo :: a -> a -> [a] (Enum a =>)
                "enumFromTo" => {
                    let list_a = Ty::List(Box::new(Ty::Var(a.clone())));
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(Ty::Var(a.clone()), Ty::fun(Ty::Var(a.clone()), list_a)),
                    )
                }
                // ord :: Char -> Int
                "ord" => Scheme::mono(Ty::fun(
                    self.builtins.char_ty.clone(),
                    self.builtins.int_ty.clone(),
                )),
                // chr :: Int -> Char
                "chr" => Scheme::mono(Ty::fun(
                    self.builtins.int_ty.clone(),
                    self.builtins.char_ty.clone(),
                )),
                // Data.Char predicates :: Char -> Bool
                "isSpace"
                | "isAlpha"
                | "isAlphaNum"
                | "isAscii"
                | "isControl"
                | "isDigit"
                | "isHexDigit"
                | "isLetter"
                | "isLower"
                | "isNumber"
                | "isPrint"
                | "isPunctuation"
                | "isSymbol"
                | "isUpper"
                | "isLatin1"
                | "isAsciiLower"
                | "isAsciiUpper"
                | "isOctDigit"
                | "isMark"
                | "isSeparator"
                | "isOtherLetter"
                | "isTitleCase"
                | "isModifierLetter"
                | "isNonSpacingMark"
                | "isSpacingCombiningMark"
                | "isEnclosingMark"
                | "isDecimalNumber"
                | "isLetterNumber"
                | "isOtherNumber"
                | "isConnectorPunctuation"
                | "isDashPunctuation"
                | "isOpenPunctuation"
                | "isClosePunctuation"
                | "isInitialQuote"
                | "isFinalQuote"
                | "isOtherPunctuation"
                | "isMathSymbol"
                | "isCurrencySymbol"
                | "isModifierSymbol"
                | "isOtherSymbol" => Scheme::mono(Ty::fun(
                    self.builtins.char_ty.clone(),
                    self.builtins.bool_ty.clone(),
                )),
                // Data.Char case conversion :: Char -> Char
                "toLower" | "toUpper" | "toTitle" => Scheme::mono(Ty::fun(
                    self.builtins.char_ty.clone(),
                    self.builtins.char_ty.clone(),
                )),
                // digitToInt :: Char -> Int
                "digitToInt" => Scheme::mono(Ty::fun(
                    self.builtins.char_ty.clone(),
                    self.builtins.int_ty.clone(),
                )),
                // intToDigit :: Int -> Char
                "intToDigit" => Scheme::mono(Ty::fun(
                    self.builtins.int_ty.clone(),
                    self.builtins.char_ty.clone(),
                )),
                // flip :: (a -> b -> c) -> b -> a -> c
                "flip" => Scheme::poly(
                    vec![a.clone(), b.clone(), c.clone()],
                    Ty::fun(
                        Ty::fun(
                            Ty::Var(a.clone()),
                            Ty::fun(Ty::Var(b.clone()), Ty::Var(c.clone())),
                        ),
                        Ty::fun(
                            Ty::Var(b.clone()),
                            Ty::fun(Ty::Var(a.clone()), Ty::Var(c.clone())),
                        ),
                    ),
                ),
                // even, odd :: Integral a => a -> Bool (at `Int` or `Integer`)
                "even" | "odd" => Scheme::poly(
                    vec![a.clone()],
                    Ty::fun(Ty::Var(a.clone()), self.builtins.bool_ty.clone()),
                ),
                // succ, pred :: a -> a (Enum a =>)
                "succ" | "pred" => Scheme::poly(
                    vec![a.clone()],
                    Ty::fun(Ty::Var(a.clone()), Ty::Var(a.clone())),
                ),
                // `fromEnum :: a -> Int`: without it `fromEnum` took a bare
                // fresh variable, so as a value it had no argument type and
                // `map fromEnum [LT, GT]` returned the constructors' addresses.
                "fromEnum" => Scheme::poly(
                    vec![a.clone()],
                    Ty::fun(Ty::Var(a.clone()), self.builtins.int_ty.clone()),
                ),
                "toEnum" => Scheme::poly(
                    vec![a.clone()],
                    Ty::fun(self.builtins.int_ty.clone(), Ty::Var(a.clone())),
                ),
                // (&) :: a -> (a -> b) -> b
                "&" => Scheme::poly(
                    vec![a.clone(), b.clone()],
                    Ty::fun(
                        Ty::Var(a.clone()),
                        Ty::fun(
                            Ty::fun(Ty::Var(a.clone()), Ty::Var(b.clone())),
                            Ty::Var(b.clone()),
                        ),
                    ),
                ),
                // elem, notElem :: a -> [a] -> Bool
                "elem" | "notElem" => {
                    // Foldable t => a -> t a -> Bool. The container is a
                    // higher-kinded var, not [a]: Readers.HTML applies `elem`
                    // to a Set ("expected [], found Set.Set"). The unifier
                    // decomposes List as App([], elem), so plain list uses
                    // still unify.
                    let f = TyVar::new(
                        0xFFFD_0001,
                        Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star)),
                    );
                    let fa = Ty::App(Box::new(Ty::Var(f.clone())), Box::new(Ty::Var(a.clone())));
                    Scheme::poly(
                        vec![f, a.clone()],
                        Ty::fun(
                            Ty::Var(a.clone()),
                            Ty::fun(fa, self.builtins.bool_ty.clone()),
                        ),
                    )
                }
                // takeWhile, dropWhile :: (a -> Bool) -> [a] -> [a]
                "takeWhile" | "dropWhile" => {
                    let list_a = Ty::List(Box::new(Ty::Var(a.clone())));
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(
                            Ty::fun(Ty::Var(a.clone()), self.builtins.bool_ty.clone()),
                            Ty::fun(list_a.clone(), list_a),
                        ),
                    )
                }
                // span :: (a -> Bool) -> [a] -> ([a], [a])
                "span" | "break" => {
                    let list_a = Ty::List(Box::new(Ty::Var(a.clone())));
                    let pair = Ty::Tuple(vec![list_a.clone(), list_a.clone()]);
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(
                            Ty::fun(Ty::Var(a.clone()), self.builtins.bool_ty.clone()),
                            Ty::fun(list_a, pair),
                        ),
                    )
                }
                // splitAt :: Int -> [a] -> ([a], [a])
                "splitAt" => {
                    let list_a = Ty::List(Box::new(Ty::Var(a.clone())));
                    let pair = Ty::Tuple(vec![list_a.clone(), list_a.clone()]);
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(self.builtins.int_ty.clone(), Ty::fun(list_a, pair)),
                    )
                }
                // iterate :: (a -> a) -> a -> [a]
                "iterate" => {
                    let list_a = Ty::List(Box::new(Ty::Var(a.clone())));
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(
                            Ty::fun(Ty::Var(a.clone()), Ty::Var(a.clone())),
                            Ty::fun(Ty::Var(a.clone()), list_a),
                        ),
                    )
                }
                // scanl :: (b -> a -> b) -> b -> [a] -> [b]
                "scanl" => Scheme::poly(
                    vec![a.clone(), b.clone()],
                    Ty::fun(
                        Ty::fun(
                            Ty::Var(b.clone()),
                            Ty::fun(Ty::Var(a.clone()), Ty::Var(b.clone())),
                        ),
                        Ty::fun(
                            Ty::Var(b.clone()),
                            Ty::fun(
                                Ty::List(Box::new(Ty::Var(a.clone()))),
                                Ty::List(Box::new(Ty::Var(b.clone()))),
                            ),
                        ),
                    ),
                ),
                // scanr :: (a -> b -> b) -> b -> [a] -> [b]
                "scanr" => Scheme::poly(
                    vec![a.clone(), b.clone()],
                    Ty::fun(
                        Ty::fun(
                            Ty::Var(a.clone()),
                            Ty::fun(Ty::Var(b.clone()), Ty::Var(b.clone())),
                        ),
                        Ty::fun(
                            Ty::Var(b.clone()),
                            Ty::fun(
                                Ty::List(Box::new(Ty::Var(a.clone()))),
                                Ty::List(Box::new(Ty::Var(b.clone()))),
                            ),
                        ),
                    ),
                ),
                // scanl1, scanr1 :: (a -> a -> a) -> [a] -> [a]
                "scanl1" | "scanr1" => {
                    let list_a = Ty::List(Box::new(Ty::Var(a.clone())));
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(
                            Ty::fun(
                                Ty::Var(a.clone()),
                                Ty::fun(Ty::Var(a.clone()), Ty::Var(a.clone())),
                            ),
                            Ty::fun(list_a.clone(), list_a),
                        ),
                    )
                }
                // unfoldr :: (b -> Maybe (a, b)) -> b -> [a]
                "unfoldr" => Scheme::poly(
                    vec![a.clone(), b.clone()],
                    Ty::fun(
                        Ty::fun(
                            Ty::Var(b.clone()),
                            self.builtins
                                .maybe_of(Ty::Tuple(vec![Ty::Var(a.clone()), Ty::Var(b.clone())])),
                        ),
                        Ty::fun(Ty::Var(b.clone()), Ty::List(Box::new(Ty::Var(a.clone())))),
                    ),
                ),
                // void :: Functor f => f a -> f (). Without it the application
                // had no type, and the rewrite to `>>=`/`pure` took the
                // enclosing binding's monad: `void (Just 3)` in `main` was
                // built at IO and printed an address.
                "void" => {
                    let f = TyVar::new(0xFFFD_0003, Kind::star_to_star());
                    let f_of = |t: Ty| Ty::App(Box::new(Ty::Var(f.clone())), Box::new(t));
                    Scheme::poly(
                        vec![f.clone(), a.clone()],
                        Ty::fun(f_of(Ty::Var(a.clone())), f_of(Ty::unit())),
                    )
                }
                // repeat :: a -> [a]
                "repeat" => {
                    let list_a = Ty::List(Box::new(Ty::Var(a.clone())));
                    Scheme::poly(vec![a.clone()], Ty::fun(Ty::Var(a.clone()), list_a))
                }
                // cycle :: [a] -> [a]
                "cycle" => {
                    let list_a = Ty::List(Box::new(Ty::Var(a.clone())));
                    Scheme::poly(vec![a.clone()], Ty::fun(list_a.clone(), list_a))
                }
                // lookup :: a -> [(a, b)] -> Maybe b
                "lookup" => {
                    let pair_ab = Ty::Tuple(vec![Ty::Var(a.clone()), Ty::Var(b.clone())]);
                    let list_pairs = Ty::List(Box::new(pair_ab));
                    let maybe_b = Ty::App(
                        Box::new(Ty::Con(self.builtins.maybe_con.clone())),
                        Box::new(Ty::Var(b.clone())),
                    );
                    Scheme::poly(
                        vec![a.clone(), b.clone()],
                        Ty::fun(Ty::Var(a.clone()), Ty::fun(list_pairs, maybe_b)),
                    )
                }
                // unzip :: [(a, b)] -> ([a], [b])
                "unzip" => {
                    let pair_ab = Ty::Tuple(vec![Ty::Var(a.clone()), Ty::Var(b.clone())]);
                    let list_pairs = Ty::List(Box::new(pair_ab));
                    let list_a = Ty::List(Box::new(Ty::Var(a.clone())));
                    let list_b = Ty::List(Box::new(Ty::Var(b.clone())));
                    let result = Ty::Tuple(vec![list_a, list_b]);
                    Scheme::poly(vec![a.clone(), b.clone()], Ty::fun(list_pairs, result))
                }
                // maybe :: b -> (a -> b) -> Maybe a -> b
                "maybe" => {
                    let maybe_a = Ty::App(
                        Box::new(Ty::Con(self.builtins.maybe_con.clone())),
                        Box::new(Ty::Var(a.clone())),
                    );
                    Scheme::poly(
                        vec![a.clone(), b.clone()],
                        Ty::fun(
                            Ty::Var(b.clone()),
                            Ty::fun(
                                Ty::fun(Ty::Var(a.clone()), Ty::Var(b.clone())),
                                Ty::fun(maybe_a, Ty::Var(b.clone())),
                            ),
                        ),
                    )
                }
                // fromMaybe :: a -> Maybe a -> a
                "fromMaybe" => {
                    let maybe_a = Ty::App(
                        Box::new(Ty::Con(self.builtins.maybe_con.clone())),
                        Box::new(Ty::Var(a.clone())),
                    );
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(Ty::Var(a.clone()), Ty::fun(maybe_a, Ty::Var(a.clone()))),
                    )
                }
                // fromJust :: Maybe a -> a. Without a scheme its result had
                // no type: `print (fromJust (Just 'x'))` printed 120.
                "fromJust" => {
                    let maybe_a = Ty::App(
                        Box::new(Ty::Con(self.builtins.maybe_con.clone())),
                        Box::new(Ty::Var(a.clone())),
                    );
                    Scheme::poly(vec![a.clone()], Ty::fun(maybe_a, Ty::Var(a.clone())))
                }
                // either :: (a -> c) -> (b -> c) -> Either a b -> c
                "either" => {
                    let either_ab = Ty::App(
                        Box::new(Ty::App(
                            Box::new(Ty::Con(self.builtins.either_con.clone())),
                            Box::new(Ty::Var(a.clone())),
                        )),
                        Box::new(Ty::Var(b.clone())),
                    );
                    Scheme::poly(
                        vec![a.clone(), b.clone(), c.clone()],
                        Ty::fun(
                            Ty::fun(Ty::Var(a.clone()), Ty::Var(c.clone())),
                            Ty::fun(
                                Ty::fun(Ty::Var(b.clone()), Ty::Var(c.clone())),
                                Ty::fun(either_ab, Ty::Var(c.clone())),
                            ),
                        ),
                    )
                }
                // isLeft, isRight :: Either a b -> Bool
                "isLeft" | "isRight" => {
                    let either_ab = Ty::App(
                        Box::new(Ty::App(
                            Box::new(Ty::Con(self.builtins.either_con.clone())),
                            Box::new(Ty::Var(a.clone())),
                        )),
                        Box::new(Ty::Var(b.clone())),
                    );
                    Scheme::poly(
                        vec![a.clone(), b.clone()],
                        Ty::fun(either_ab, self.builtins.bool_ty.clone()),
                    )
                }
                // min, max :: a -> a -> a (polymorphic)
                "min" | "max" => Scheme::poly(
                    vec![a.clone()],
                    Ty::fun(
                        Ty::Var(a.clone()),
                        Ty::fun(Ty::Var(a.clone()), Ty::Var(a.clone())),
                    ),
                ),
                // E.28: Arithmetic, enum, folds, higher-order, IO input
                "subtract" => Scheme::mono(Ty::fun(
                    self.builtins.int_ty.clone(),
                    Ty::fun(self.builtins.int_ty.clone(), self.builtins.int_ty.clone()),
                )),
                "enumFrom" => {
                    let list_a = Ty::List(Box::new(Ty::Var(a.clone())));
                    Scheme::poly(vec![a.clone()], Ty::fun(Ty::Var(a.clone()), list_a))
                }
                "enumFromThen" => {
                    let list_a = Ty::List(Box::new(Ty::Var(a.clone())));
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(Ty::Var(a.clone()), Ty::fun(Ty::Var(a.clone()), list_a)),
                    )
                }
                "enumFromThenTo" => {
                    let list_a = Ty::List(Box::new(Ty::Var(a.clone())));
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(
                            Ty::Var(a.clone()),
                            Ty::fun(Ty::Var(a.clone()), Ty::fun(Ty::Var(a.clone()), list_a)),
                        ),
                    )
                }
                // foldl1, foldr1 :: Foldable t => (a -> a -> a) -> t a -> a
                "foldl1" | "foldr1" => {
                    let t = TyVar::new(0xFFFD_0002, Kind::star_to_star());
                    let ta = Ty::App(Box::new(Ty::Var(t.clone())), Box::new(Ty::Var(a.clone())));
                    Scheme::poly(
                        vec![a.clone(), t],
                        Ty::fun(
                            Ty::fun(
                                Ty::Var(a.clone()),
                                Ty::fun(Ty::Var(a.clone()), Ty::Var(a.clone())),
                            ),
                            Ty::fun(ta, Ty::Var(a.clone())),
                        ),
                    )
                }
                // Numeric.showFFloat :: RealFloat a => Maybe Int -> a -> ShowS
                // (the class is not tracked here, so it is left off).
                "showFFloat" | "Numeric.showFFloat" | "showEFloat" | "Numeric.showEFloat"
                | "showGFloat" | "Numeric.showGFloat" => {
                    let string = self.builtins.string_ty.clone();
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(
                            self.builtins.maybe_of(self.builtins.int_ty.clone()),
                            Ty::fun(Ty::Var(a.clone()), Ty::fun(string.clone(), string)),
                        ),
                    )
                }
                // showHex, showOct :: Integral a => a -> ShowS, at the
                // fixed-width types (codegen reads a machine word, and rejects
                // an `Integer`). Typed `Int -> ShowS`, colour's `showHex` of a
                // `Word8` channel was rejected.
                "showHex" | "Numeric.showHex" | "showOct" | "Numeric.showOct" => {
                    let string = self.builtins.string_ty.clone();
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(Ty::Var(a.clone()), Ty::fun(string.clone(), string)),
                    )
                }
                "comparing" => {
                    let ordering_ty = Ty::Con(self.builtins.ordering_con.clone());
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(
                            Ty::fun(Ty::Var(a.clone()), self.builtins.int_ty.clone()),
                            Ty::fun(Ty::Var(a.clone()), Ty::fun(Ty::Var(a.clone()), ordering_ty)),
                        ),
                    )
                }
                "until" => Scheme::poly(
                    vec![a.clone()],
                    Ty::fun(
                        Ty::fun(Ty::Var(a.clone()), self.builtins.bool_ty.clone()),
                        Ty::fun(
                            Ty::fun(Ty::Var(a.clone()), Ty::Var(a.clone())),
                            Ty::fun(Ty::Var(a.clone()), Ty::Var(a.clone())),
                        ),
                    ),
                ),
                "getChar" => Scheme::mono(Ty::App(
                    Box::new(Ty::Con(self.builtins.io_con.clone())),
                    Box::new(self.builtins.char_ty.clone()),
                )),
                "isEOF" => Scheme::mono(Ty::App(
                    Box::new(Ty::Con(self.builtins.io_con.clone())),
                    Box::new(self.builtins.bool_ty.clone()),
                )),
                "getContents" => {
                    let string_ty = Ty::List(Box::new(self.builtins.char_ty.clone()));
                    let io_string = Ty::App(
                        Box::new(Ty::Con(self.builtins.io_con.clone())),
                        Box::new(string_ty),
                    );
                    Scheme::mono(io_string)
                }
                "interact" => {
                    let string_ty = Ty::List(Box::new(self.builtins.char_ty.clone()));
                    let io_unit = Ty::App(
                        Box::new(Ty::Con(self.builtins.io_con.clone())),
                        Box::new(Ty::unit()),
                    );
                    Scheme::mono(Ty::fun(Ty::fun(string_ty.clone(), string_ty), io_unit))
                }
                // fromIntegral :: (Integral a, Num b) => a -> b (polymorphic)
                "fromIntegral" => Scheme::poly(
                    vec![a.clone(), b.clone()],
                    Ty::fun(Ty::Var(a.clone()), Ty::Var(b.clone())),
                ),
                // fromInteger :: Num a => Integer -> a. Without an entry it
                // took no argument type at all: `fromInteger True` was
                // accepted, and the literal of `fromInteger 7 :: Double`
                // defaulted to a machine `Int` whose bits were read as the
                // double.
                "fromInteger" => Scheme::poly(
                    vec![a.clone()],
                    Ty::fun(self.builtins.integer_ty.clone(), Ty::Var(a.clone())),
                ),
                // toInteger :: Integral a => a -> Integer
                "toInteger" => Scheme::poly(
                    vec![a.clone()],
                    Ty::fun(Ty::Var(a.clone()), self.builtins.integer_ty.clone()),
                ),
                // any :: Foldable t => (a -> Bool) -> t a -> Bool
                "any" => {
                    let t = TyVar::new(0xFFFD_0002, Kind::star_to_star());
                    let ta = Ty::App(Box::new(Ty::Var(t.clone())), Box::new(Ty::Var(a.clone())));
                    Scheme::poly(
                        vec![a.clone(), t],
                        Ty::fun(
                            Ty::fun(Ty::Var(a.clone()), self.builtins.bool_ty.clone()),
                            Ty::fun(ta, self.builtins.bool_ty.clone()),
                        ),
                    )
                }
                // all :: Foldable t => (a -> Bool) -> t a -> Bool
                "all" => {
                    let t = TyVar::new(0xFFFD_0002, Kind::star_to_star());
                    let ta = Ty::App(Box::new(Ty::Var(t.clone())), Box::new(Ty::Var(a.clone())));
                    Scheme::poly(
                        vec![a.clone(), t],
                        Ty::fun(
                            Ty::fun(Ty::Var(a.clone()), self.builtins.bool_ty.clone()),
                            Ty::fun(ta, self.builtins.bool_ty.clone()),
                        ),
                    )
                }
                // and, or :: Foldable t => t Bool -> Bool
                "and" | "or" => {
                    let t = TyVar::new(0xFFFD_0002, Kind::star_to_star());
                    let t_bool = Ty::App(
                        Box::new(Ty::Var(t.clone())),
                        Box::new(self.builtins.bool_ty.clone()),
                    );
                    Scheme::poly(vec![t], Ty::fun(t_bool, self.builtins.bool_ty.clone()))
                }
                // lines :: String -> [String]
                "lines" => {
                    let list_string = Ty::List(Box::new(self.builtins.string_ty.clone()));
                    Scheme::mono(Ty::fun(self.builtins.string_ty.clone(), list_string))
                }
                // unlines :: [String] -> String
                "unlines" => {
                    let list_string = Ty::List(Box::new(self.builtins.string_ty.clone()));
                    Scheme::mono(Ty::fun(list_string, self.builtins.string_ty.clone()))
                }
                // words :: String -> [String]
                "words" => {
                    let list_string = Ty::List(Box::new(self.builtins.string_ty.clone()));
                    Scheme::mono(Ty::fun(self.builtins.string_ty.clone(), list_string))
                }
                // unwords :: [String] -> String
                "unwords" => {
                    let list_string = Ty::List(Box::new(self.builtins.string_ty.clone()));
                    Scheme::mono(Ty::fun(list_string, self.builtins.string_ty.clone()))
                }
                // isJust :: Maybe a -> Bool
                "isJust" | "isNothing" => {
                    let maybe_a = Ty::App(
                        Box::new(Ty::Con(self.builtins.maybe_con.clone())),
                        Box::new(Ty::Var(a.clone())),
                    );
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(maybe_a, self.builtins.bool_ty.clone()),
                    )
                }
                // curry :: ((a, b) -> c) -> a -> b -> c
                "curry" => {
                    let pair = Ty::Tuple(vec![Ty::Var(a.clone()), Ty::Var(b.clone())]);
                    Scheme::poly(
                        vec![a.clone(), b.clone(), c.clone()],
                        Ty::fun(
                            Ty::fun(pair, Ty::Var(c.clone())),
                            Ty::fun(
                                Ty::Var(a.clone()),
                                Ty::fun(Ty::Var(b.clone()), Ty::Var(c.clone())),
                            ),
                        ),
                    )
                }
                // uncurry :: (a -> b -> c) -> (a, b) -> c
                "uncurry" => {
                    let pair = Ty::Tuple(vec![Ty::Var(a.clone()), Ty::Var(b.clone())]);
                    Scheme::poly(
                        vec![a.clone(), b.clone(), c.clone()],
                        Ty::fun(
                            Ty::fun(
                                Ty::Var(a.clone()),
                                Ty::fun(Ty::Var(b.clone()), Ty::Var(c.clone())),
                            ),
                            Ty::fun(pair, Ty::Var(c.clone())),
                        ),
                    )
                }
                // swap :: (a, b) -> (b, a)
                "swap" => {
                    let pair_ab = Ty::Tuple(vec![Ty::Var(a.clone()), Ty::Var(b.clone())]);
                    let pair_ba = Ty::Tuple(vec![Ty::Var(b.clone()), Ty::Var(a.clone())]);
                    Scheme::poly(vec![a.clone(), b.clone()], Ty::fun(pair_ab, pair_ba))
                }
                // readFile :: String -> IO String
                "readFile" => Scheme::mono(Ty::fun(
                    self.builtins.string_ty.clone(),
                    Ty::App(
                        Box::new(Ty::Con(self.builtins.io_con.clone())),
                        Box::new(self.builtins.string_ty.clone()),
                    ),
                )),
                // writeFile :: String -> String -> IO ()
                "writeFile" => Scheme::mono(Ty::fun(
                    self.builtins.string_ty.clone(),
                    Ty::fun(
                        self.builtins.string_ty.clone(),
                        Ty::App(
                            Box::new(Ty::Con(self.builtins.io_con.clone())),
                            Box::new(Ty::unit()),
                        ),
                    ),
                )),
                // appendFile :: String -> String -> IO ()
                "appendFile" => Scheme::mono(Ty::fun(
                    self.builtins.string_ty.clone(),
                    Ty::fun(
                        self.builtins.string_ty.clone(),
                        Ty::App(
                            Box::new(Ty::Con(self.builtins.io_con.clone())),
                            Box::new(Ty::unit()),
                        ),
                    ),
                )),
                // catch :: IO a -> (e -> IO a) -> IO a
                "catch" => {
                    let e = TyVar::new_star(998);
                    let io_a = Ty::App(
                        Box::new(Ty::Con(self.builtins.io_con.clone())),
                        Box::new(Ty::Var(a.clone())),
                    );
                    let handler = Ty::fun(Ty::Var(e.clone()), io_a.clone());
                    Scheme::poly(
                        vec![a.clone(), e],
                        Ty::fun(io_a.clone(), Ty::fun(handler, io_a)),
                    )
                }
                // bracket :: IO a -> (a -> IO b) -> (a -> IO c) -> IO c
                "bracket" => {
                    let io_a = Ty::App(
                        Box::new(Ty::Con(self.builtins.io_con.clone())),
                        Box::new(Ty::Var(a.clone())),
                    );
                    let io_b = Ty::App(
                        Box::new(Ty::Con(self.builtins.io_con.clone())),
                        Box::new(Ty::Var(b.clone())),
                    );
                    let io_c = Ty::App(
                        Box::new(Ty::Con(self.builtins.io_con.clone())),
                        Box::new(Ty::Var(c.clone())),
                    );
                    let cleanup = Ty::fun(Ty::Var(a.clone()), io_b);
                    let body = Ty::fun(Ty::Var(a.clone()), io_c.clone());
                    Scheme::poly(
                        vec![a.clone(), b.clone(), c.clone()],
                        Ty::fun(io_a, Ty::fun(cleanup, Ty::fun(body, io_c))),
                    )
                }
                // bracket_ :: IO a -> IO b -> IO c -> IO c
                "bracket_" => {
                    let io_a = Ty::App(
                        Box::new(Ty::Con(self.builtins.io_con.clone())),
                        Box::new(Ty::Var(a.clone())),
                    );
                    let io_b = Ty::App(
                        Box::new(Ty::Con(self.builtins.io_con.clone())),
                        Box::new(Ty::Var(b.clone())),
                    );
                    let io_c = Ty::App(
                        Box::new(Ty::Con(self.builtins.io_con.clone())),
                        Box::new(Ty::Var(c.clone())),
                    );
                    Scheme::poly(
                        vec![a.clone(), b.clone(), c.clone()],
                        Ty::fun(io_a, Ty::fun(io_b, Ty::fun(io_c.clone(), io_c))),
                    )
                }
                // finally :: IO a -> IO b -> IO a
                "finally" => {
                    let io_a = Ty::App(
                        Box::new(Ty::Con(self.builtins.io_con.clone())),
                        Box::new(Ty::Var(a.clone())),
                    );
                    let io_b = Ty::App(
                        Box::new(Ty::Con(self.builtins.io_con.clone())),
                        Box::new(Ty::Var(b.clone())),
                    );
                    Scheme::poly(
                        vec![a.clone(), b.clone()],
                        Ty::fun(io_a.clone(), Ty::fun(io_b, io_a)),
                    )
                }
                // handle :: (SomeException -> IO a) -> IO a -> IO a
                // handle :: Exception e => (e -> IO a) -> IO a -> IO a. Like
                // `catch` (above), the handler's exception is ANY type — a fresh
                // var `b`, not `String`.
                "handle" => {
                    let io_a = Ty::App(
                        Box::new(Ty::Con(self.builtins.io_con.clone())),
                        Box::new(Ty::Var(a.clone())),
                    );
                    let handler = Ty::fun(Ty::Var(b.clone()), io_a.clone());
                    Scheme::poly(
                        vec![a.clone(), b.clone()],
                        Ty::fun(handler, Ty::fun(io_a.clone(), io_a)),
                    )
                }
                // onException :: IO a -> IO b -> IO a
                "onException" => {
                    let io_a = Ty::App(
                        Box::new(Ty::Con(self.builtins.io_con.clone())),
                        Box::new(Ty::Var(a.clone())),
                    );
                    let io_b = Ty::App(
                        Box::new(Ty::Con(self.builtins.io_con.clone())),
                        Box::new(Ty::Var(b.clone())),
                    );
                    Scheme::poly(
                        vec![a.clone(), b.clone()],
                        Ty::fun(io_a.clone(), Ty::fun(io_b, io_a)),
                    )
                }
                // throwIO :: Exception e => e -> IO a. The exception is ANY type
                // (a user `PandocError`, an `IOException`, …), so the argument
                // must be a fresh var, not `String` — otherwise `throwIO
                // (PandocFilterError …)` fails with `expected [Char], found
                // PandocError`.
                // throw :: Exception e => e -> a — any type, not only an IO
                // action: `impureThrow = E.throw . toSyncException` is pure,
                // and `throw` inside an STM transaction is an `STM a` (#177).
                "throw" => Scheme::poly(
                    vec![a.clone(), b.clone()],
                    Ty::fun(Ty::Var(b.clone()), Ty::Var(a.clone())),
                ),
                "throwIO" => {
                    let io_a = Ty::App(
                        Box::new(Ty::Con(self.builtins.io_con.clone())),
                        Box::new(Ty::Var(a.clone())),
                    );
                    Scheme::poly(
                        vec![a.clone(), b.clone()],
                        Ty::fun(Ty::Var(b.clone()), io_a),
                    )
                }
                // ioError :: IOError -> IO a  (polymorphic first arg since no real IOError type)
                "ioError" => {
                    let io_b = Ty::App(
                        Box::new(Ty::Con(self.builtins.io_con.clone())),
                        Box::new(Ty::Var(b.clone())),
                    );
                    Scheme::poly(
                        vec![a.clone(), b.clone()],
                        Ty::fun(Ty::Var(a.clone()), io_b),
                    )
                }
                // userError :: String -> IOError
                "userError" => Scheme::mono(Ty::fun(
                    self.builtins.string_ty.clone(),
                    Ty::Con(TyCon::new(Symbol::intern("IOException"), Kind::Star)),
                )),
                // fail :: String -> m a  (stub: String -> IO a)
                "fail" => {
                    // fail :: MonadFail m => String -> m a. Pinning it to `IO a`
                    // (as before) forces any do-block using `fail`/`Prelude.fail`
                    // into IO — e.g. a Parsec `romanNumeral` ending in
                    // `Prelude.fail "…"` mis-inferred as IO, not ParsecT. Keep the
                    // monad polymorphic (matches the ops-table `fail`).
                    let m = TyVar::new(
                        BUILTIN_TYVAR_M,
                        Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star)),
                    );
                    let ma = Ty::App(Box::new(Ty::Var(m.clone())), Box::new(Ty::Var(a.clone())));
                    Scheme::poly(
                        vec![m, a.clone()],
                        Ty::fun(self.builtins.string_ty.clone(), ma),
                    )
                }
                // try :: IO a -> IO (Either SomeException a)
                "try" => {
                    // `try` is overloaded: Control.Exception.try
                    // (`IO a -> IO (Either e a)`) vs Text.Parsec.try
                    // (`ParsecT s u m a -> ParsecT s u m a`). A fixed IO scheme
                    // poisons every Parsec module that uses `try` (forcing the
                    // parser monad to `IO` and injecting `Either`). Give it a
                    // permissive `a -> b` so it unifies to whichever context uses
                    // it — the Parsec use preserves the parser type via the
                    // argument, and Control.Exception uses still recover the
                    // `IO (Either …)` shape from the surrounding `case`/bind.
                    let b = TyVar::new_star(997);
                    Scheme::poly(
                        vec![a.clone(), b.clone()],
                        Ty::fun(Ty::Var(a.clone()), Ty::Var(b)),
                    )
                }
                // unsafePerformIO :: IO a -> a
                "unsafePerformIO" | "unsafeDupablePerformIO" => {
                    let io_a = Ty::App(
                        Box::new(Ty::Con(self.builtins.io_con.clone())),
                        Box::new(Ty::Var(a.clone())),
                    );
                    Scheme::poly(vec![a.clone()], Ty::fun(io_a, Ty::Var(a.clone())))
                }
                // trace :: String -> a -> a
                "trace" => Scheme::poly(
                    vec![a.clone()],
                    Ty::fun(
                        self.builtins.string_ty.clone(),
                        Ty::fun(Ty::Var(a.clone()), Ty::Var(a.clone())),
                    ),
                ),
                // traceIO :: String -> IO ()
                "traceIO" => Scheme::mono(Ty::fun(
                    self.builtins.string_ty.clone(),
                    Ty::App(
                        Box::new(Ty::Con(self.builtins.io_con.clone())),
                        Box::new(Ty::unit()),
                    ),
                )),
                // evaluate :: a -> IO a
                "evaluate" => {
                    let io_a = Ty::App(
                        Box::new(Ty::Con(self.builtins.io_con.clone())),
                        Box::new(Ty::Var(a.clone())),
                    );
                    Scheme::poly(vec![a.clone()], Ty::fun(Ty::Var(a.clone()), io_a))
                }
                // mask :: ((forall a. IO a -> IO a) -> IO b) -> IO b
                "mask" => {
                    let io_b = Ty::App(
                        Box::new(Ty::Con(self.builtins.io_con.clone())),
                        Box::new(Ty::Var(b.clone())),
                    );
                    // `restore` is rank-2 (`forall a. IO a -> IO a`): it is
                    // used at more than one type in one body.
                    let restore = rank2_restore(self.builtins.io_con.clone());
                    Scheme::poly(
                        vec![b.clone()],
                        Ty::fun(Ty::fun(restore, io_b.clone()), io_b),
                    )
                }
                // mask_ :: IO a -> IO a
                "mask_" | "uninterruptibleMask_" => {
                    let io_a = Ty::App(
                        Box::new(Ty::Con(self.builtins.io_con.clone())),
                        Box::new(Ty::Var(a.clone())),
                    );
                    Scheme::poly(vec![a.clone()], Ty::fun(io_a.clone(), io_a))
                }
                // uninterruptibleMask :: ((forall a. IO a -> IO a) -> IO b) -> IO b
                "uninterruptibleMask" => {
                    let io_b = Ty::App(
                        Box::new(Ty::Con(self.builtins.io_con.clone())),
                        Box::new(Ty::Var(b.clone())),
                    );
                    // `restore` is rank-2 (`forall a. IO a -> IO a`): it is
                    // used at more than one type in one body.
                    let restore = rank2_restore(self.builtins.io_con.clone());
                    Scheme::poly(
                        vec![b.clone()],
                        Ty::fun(Ty::fun(restore, io_b.clone()), io_b),
                    )
                }
                // getMaskingState :: IO a (polymorphic, returns MaskingState at runtime)
                "getMaskingState" => {
                    let io_a = Ty::App(
                        Box::new(Ty::Con(self.builtins.io_con.clone())),
                        Box::new(Ty::Var(a.clone())),
                    );
                    Scheme::poly(vec![a.clone()], io_a)
                }
                // forkIO :: IO () -> IO ThreadId
                // Simplified: IO a -> IO b (ThreadId is opaque)
                "forkIO" => {
                    let io_a = Ty::App(
                        Box::new(Ty::Con(self.builtins.io_con.clone())),
                        Box::new(Ty::Var(a.clone())),
                    );
                    let io_b = Ty::App(
                        Box::new(Ty::Con(self.builtins.io_con.clone())),
                        Box::new(Ty::Var(b.clone())),
                    );
                    Scheme::poly(vec![a.clone(), b.clone()], Ty::fun(io_a, io_b))
                }
                // forkOS :: IO () -> IO ThreadId, like `forkIO`
                "forkOS" => {
                    let io_a = io_of(self, Ty::Var(a.clone()));
                    let thread = Ty::Con(TyCon::new(Symbol::intern("ThreadId"), Kind::Star));
                    let io_thread = io_of(self, thread);
                    Scheme::poly(vec![a.clone()], Ty::fun(io_a, io_thread))
                }
                // myThreadId :: IO ThreadId
                "myThreadId" => {
                    let thread = Ty::Con(TyCon::new(Symbol::intern("ThreadId"), Kind::Star));
                    Scheme::mono(io_of(self, thread))
                }
                // killThread :: ThreadId -> IO ()
                "killThread" => {
                    let thread = Ty::Con(TyCon::new(Symbol::intern("ThreadId"), Kind::Star));
                    Scheme::mono(Ty::fun(thread, io_of(self, Ty::unit())))
                }
                // throwTo :: Exception e => ThreadId -> e -> IO ()
                "throwTo" => {
                    let thread = Ty::Con(TyCon::new(Symbol::intern("ThreadId"), Kind::Star));
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(thread, Ty::fun(Ty::Var(a.clone()), io_of(self, Ty::unit()))),
                    )
                }
                // newEmptyMVar :: IO (MVar a)
                "newEmptyMVar" => Scheme::poly(vec![a.clone()], io_of(self, unary_con("MVar", &a))),
                // newMVar :: a -> IO (MVar a)
                "newMVar" => Scheme::poly(
                    vec![a.clone()],
                    Ty::fun(Ty::Var(a.clone()), io_of(self, unary_con("MVar", &a))),
                ),
                // takeMVar, readMVar :: MVar a -> IO a
                "takeMVar" | "readMVar" => Scheme::poly(
                    vec![a.clone()],
                    Ty::fun(unary_con("MVar", &a), io_of(self, Ty::Var(a.clone()))),
                ),
                // putMVar :: MVar a -> a -> IO ()
                "putMVar" => Scheme::poly(
                    vec![a.clone()],
                    Ty::fun(
                        unary_con("MVar", &a),
                        Ty::fun(Ty::Var(a.clone()), io_of(self, Ty::unit())),
                    ),
                ),
                // swapMVar :: MVar a -> a -> IO a
                "swapMVar" => Scheme::poly(
                    vec![a.clone()],
                    Ty::fun(
                        unary_con("MVar", &a),
                        Ty::fun(Ty::Var(a.clone()), io_of(self, Ty::Var(a.clone()))),
                    ),
                ),
                // tryPutMVar :: MVar a -> a -> IO Bool
                "tryPutMVar" => Scheme::poly(
                    vec![a.clone()],
                    Ty::fun(
                        unary_con("MVar", &a),
                        Ty::fun(
                            Ty::Var(a.clone()),
                            io_of(self, self.builtins.bool_ty.clone()),
                        ),
                    ),
                ),
                // tryTakeMVar :: MVar a -> IO (Maybe a)
                "tryTakeMVar" => {
                    let maybe_a = Ty::App(
                        Box::new(Ty::Con(self.builtins.maybe_con.clone())),
                        Box::new(Ty::Var(a.clone())),
                    );
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(unary_con("MVar", &a), io_of(self, maybe_a)),
                    )
                }
                // modifyMVar_ :: MVar a -> (a -> IO a) -> IO ()
                "modifyMVar_" => Scheme::poly(
                    vec![a.clone()],
                    Ty::fun(
                        unary_con("MVar", &a),
                        Ty::fun(
                            Ty::fun(Ty::Var(a.clone()), io_of(self, Ty::Var(a.clone()))),
                            io_of(self, Ty::unit()),
                        ),
                    ),
                ),
                // modifyMVar :: MVar a -> (a -> IO (a, b)) -> IO b
                "modifyMVar" => {
                    let pair = Ty::Tuple(vec![Ty::Var(a.clone()), Ty::Var(b.clone())]);
                    Scheme::poly(
                        vec![a.clone(), b.clone()],
                        Ty::fun(
                            unary_con("MVar", &a),
                            Ty::fun(
                                Ty::fun(Ty::Var(a.clone()), io_of(self, pair)),
                                io_of(self, Ty::Var(b.clone())),
                            ),
                        ),
                    )
                }
                // withMVar :: MVar a -> (a -> IO b) -> IO b
                "withMVar" => Scheme::poly(
                    vec![a.clone(), b.clone()],
                    Ty::fun(
                        unary_con("MVar", &a),
                        Ty::fun(
                            Ty::fun(Ty::Var(a.clone()), io_of(self, Ty::Var(b.clone()))),
                            io_of(self, Ty::Var(b.clone())),
                        ),
                    ),
                ),
                // newChan :: IO (Chan a)
                "newChan" => Scheme::poly(vec![a.clone()], io_of(self, unary_con("Chan", &a))),
                // readChan :: Chan a -> IO a
                "readChan" => Scheme::poly(
                    vec![a.clone()],
                    Ty::fun(unary_con("Chan", &a), io_of(self, Ty::Var(a.clone()))),
                ),
                // writeChan :: Chan a -> a -> IO ()
                "writeChan" => Scheme::poly(
                    vec![a.clone()],
                    Ty::fun(
                        unary_con("Chan", &a),
                        Ty::fun(Ty::Var(a.clone()), io_of(self, Ty::unit())),
                    ),
                ),
                // threadDelay :: Int -> IO ()
                "threadDelay" => {
                    let io_unit = Ty::App(
                        Box::new(Ty::Con(self.builtins.io_con.clone())),
                        Box::new(Ty::unit()),
                    );
                    Scheme::mono(Ty::fun(self.builtins.int_ty.clone(), io_unit))
                }
                // openFile :: FilePath -> IOMode -> IO Handle
                // Simplified: String -> a -> IO b (IOMode and Handle are opaque)
                "openFile" => {
                    let io_b = Ty::App(
                        Box::new(Ty::Con(self.builtins.io_con.clone())),
                        Box::new(Ty::Var(b.clone())),
                    );
                    Scheme::poly(
                        vec![a.clone(), b.clone()],
                        Ty::fun(
                            self.builtins.string_ty.clone(),
                            Ty::fun(Ty::Var(a.clone()), io_b),
                        ),
                    )
                }
                // hGetLine :: Handle -> IO String
                // Simplified: a -> IO String (Handle is opaque)
                "hGetLine" | "hGetContents" => {
                    let io_string = Ty::App(
                        Box::new(Ty::Con(self.builtins.io_con.clone())),
                        Box::new(self.builtins.string_ty.clone()),
                    );
                    Scheme::poly(vec![a.clone()], Ty::fun(Ty::Var(a.clone()), io_string))
                }
                // getArgs :: IO [String]. Untyped, it was missing from the
                // IO-primitive set, and the closure IO model ran its eager
                // result as an action (a bus error at startup).
                "getArgs" => Scheme::mono(Ty::App(
                    Box::new(Ty::Con(self.builtins.io_con.clone())),
                    Box::new(Ty::List(Box::new(self.builtins.string_ty.clone()))),
                )),
                // getPOSIXTime :: IO POSIXTime, a `Double` here (seconds).
                "getPOSIXTime" => Scheme::mono(Ty::App(
                    Box::new(Ty::Con(self.builtins.io_con.clone())),
                    Box::new(self.builtins.double_ty.clone()),
                )),
                // getCPUTime :: IO Integer (picoseconds).
                "getCPUTime" => Scheme::mono(Ty::App(
                    Box::new(Ty::Con(self.builtins.io_con.clone())),
                    Box::new(self.builtins.integer_ty.clone()),
                )),
                "cpuTimePrecision" => Scheme::mono(self.builtins.integer_ty.clone()),
                // getProgName, getCurrentDirectory :: IO String
                "getProgName" | "getCurrentDirectory" => Scheme::mono(Ty::App(
                    Box::new(Ty::Con(self.builtins.io_con.clone())),
                    Box::new(self.builtins.string_ty.clone()),
                )),
                // hGetChar :: Handle -> IO Char
                "hGetChar" => {
                    let io_char = Ty::App(
                        Box::new(Ty::Con(self.builtins.io_con.clone())),
                        Box::new(self.builtins.char_ty.clone()),
                    );
                    Scheme::poly(vec![a.clone()], Ty::fun(Ty::Var(a.clone()), io_char))
                }
                // Handle configuration: Handle -> setting -> IO (). Codegen
                // runs them as no-ops; the IO result type is what puts them
                // in the IO-primitive set, so the closure IO model defers
                // them instead of running their eager result as an action.
                "hSetBuffering" | "hSetNewlineMode" | "hSetEncoding" | "hSetBinaryMode" => {
                    let io_unit = Ty::App(
                        Box::new(Ty::Con(self.builtins.io_con.clone())),
                        Box::new(Ty::unit()),
                    );
                    Scheme::poly(
                        vec![a.clone(), b.clone()],
                        Ty::fun(Ty::Var(a.clone()), Ty::fun(Ty::Var(b.clone()), io_unit)),
                    )
                }
                // hClose :: Handle -> IO ()
                // Simplified: a -> IO ()
                "hClose" => {
                    let io_unit = Ty::App(
                        Box::new(Ty::Con(self.builtins.io_con.clone())),
                        Box::new(Ty::unit()),
                    );
                    Scheme::poly(vec![a.clone()], Ty::fun(Ty::Var(a.clone()), io_unit))
                }
                // hPutStr :: Handle -> String -> IO ()
                "hPutStr" | "hPutStrLn" => {
                    let io_unit = Ty::App(
                        Box::new(Ty::Con(self.builtins.io_con.clone())),
                        Box::new(Ty::unit()),
                    );
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(
                            Ty::Var(a.clone()),
                            Ty::fun(self.builtins.string_ty.clone(), io_unit),
                        ),
                    )
                }
                // withFile :: FilePath -> IOMode -> (Handle -> IO a) -> IO a
                "withFile" => {
                    let io_a = Ty::App(
                        Box::new(Ty::Con(self.builtins.io_con.clone())),
                        Box::new(Ty::Var(a.clone())),
                    );
                    let callback = Ty::fun(Ty::Var(b.clone()), io_a.clone());
                    Scheme::poly(
                        vec![a.clone(), b.clone(), c.clone()],
                        Ty::fun(
                            self.builtins.string_ty.clone(),
                            Ty::fun(Ty::Var(c.clone()), Ty::fun(callback, io_a)),
                        ),
                    )
                }
                // doesFileExist :: FilePath -> IO Bool
                "doesFileExist" | "doesDirectoryExist" => {
                    let io_bool = Ty::App(
                        Box::new(Ty::Con(self.builtins.io_con.clone())),
                        Box::new(self.builtins.bool_ty.clone()),
                    );
                    Scheme::mono(Ty::fun(self.builtins.string_ty.clone(), io_bool))
                }
                // E.19: System.Directory — String -> IO ()
                "createDirectory" | "removeFile" | "removeDirectory" | "setCurrentDirectory" => {
                    let io_unit = Ty::App(
                        Box::new(Ty::Con(self.builtins.io_con.clone())),
                        Box::new(Ty::unit()),
                    );
                    Scheme::mono(Ty::fun(self.builtins.string_ty.clone(), io_unit))
                }
                // E.19: System.Directory — String -> String -> IO ()
                "renameFile" | "copyFile" => {
                    let io_unit = Ty::App(
                        Box::new(Ty::Con(self.builtins.io_con.clone())),
                        Box::new(Ty::unit()),
                    );
                    Scheme::mono(Ty::fun(
                        self.builtins.string_ty.clone(),
                        Ty::fun(self.builtins.string_ty.clone(), io_unit),
                    ))
                }
                // E.19: System.Directory — listDirectory :: String -> IO [String]
                "listDirectory" => {
                    let io_list_string = Ty::App(
                        Box::new(Ty::Con(self.builtins.io_con.clone())),
                        Box::new(Ty::List(Box::new(self.builtins.string_ty.clone()))),
                    );
                    Scheme::mono(Ty::fun(self.builtins.string_ty.clone(), io_list_string))
                }
                // System.Directory.getModificationTime :: FilePath -> IO UTCTime.
                // Pinned by name because the lowering/typeck builtin-list drift
                // otherwise mis-assigns its DefId an unrelated
                // `Map String a -> Maybe a` scheme (cf. the `optional` fix).
                // `UTCTime` is an imported type con (not a bhc builtin); referring
                // to it by name unifies with the `FileInfo` field that consumes it.
                "getModificationTime" => {
                    let utc_time = Ty::Con(TyCon::new(Symbol::intern("UTCTime"), Kind::Star));
                    let io_utc = Ty::App(
                        Box::new(Ty::Con(self.builtins.io_con.clone())),
                        Box::new(utc_time),
                    );
                    Scheme::mono(Ty::fun(self.builtins.string_ty.clone(), io_utc))
                }
                // System.Directory.getPermissions :: FilePath -> IO Permissions.
                // Same drift issue; permissive enough as String -> IO String here.
                "getPermissions" => {
                    let io_string = Ty::App(
                        Box::new(Ty::Con(self.builtins.io_con.clone())),
                        Box::new(self.builtins.string_ty.clone()),
                    );
                    Scheme::mono(Ty::fun(self.builtins.string_ty.clone(), io_string))
                }
                // E.19: System.FilePath — String -> String
                "takeFileName" | "takeDirectory" | "takeExtension" | "dropExtension"
                | "takeBaseName" => Scheme::mono(Ty::fun(
                    self.builtins.string_ty.clone(),
                    self.builtins.string_ty.clone(),
                )),
                // E.19: System.FilePath — String -> String -> String
                "replaceExtension" | "</>" => Scheme::mono(Ty::fun(
                    self.builtins.string_ty.clone(),
                    Ty::fun(
                        self.builtins.string_ty.clone(),
                        self.builtins.string_ty.clone(),
                    ),
                )),
                // E.19: System.FilePath — String -> Bool
                "isAbsolute" | "isRelative" | "hasExtension" => Scheme::mono(Ty::fun(
                    self.builtins.string_ty.clone(),
                    self.builtins.bool_ty.clone(),
                )),
                // System.FilePath — Char -> Bool predicates
                "isPathSeparator" | "isExtSeparator" => Scheme::mono(Ty::fun(
                    self.builtins.char_ty.clone(),
                    self.builtins.bool_ty.clone(),
                )),
                // System.FilePath — pathSeparator :: Char
                "pathSeparator" | "extSeparator" | "searchPathSeparator" => {
                    Scheme::mono(self.builtins.char_ty.clone())
                }
                // System.FilePath — String -> [String]
                "splitDirectories" | "splitPath" => {
                    let list_string = Ty::List(Box::new(self.builtins.string_ty.clone()));
                    Scheme::mono(Ty::fun(self.builtins.string_ty.clone(), list_string))
                }
                // System.FilePath — [String] -> String
                "joinPath" => {
                    let list_string = Ty::List(Box::new(self.builtins.string_ty.clone()));
                    Scheme::mono(Ty::fun(list_string, self.builtins.string_ty.clone()))
                }
                // System.FilePath — normalise, makeRelative, combine, etc.
                "normalise" | "dropTrailingPathSeparator" => Scheme::mono(Ty::fun(
                    self.builtins.string_ty.clone(),
                    self.builtins.string_ty.clone(),
                )),
                "makeRelative" | "combine" => Scheme::mono(Ty::fun(
                    self.builtins.string_ty.clone(),
                    Ty::fun(
                        self.builtins.string_ty.clone(),
                        self.builtins.string_ty.clone(),
                    ),
                )),
                // System.FilePath — isValid :: String -> Bool
                "isValid" => Scheme::mono(Ty::fun(
                    self.builtins.string_ty.clone(),
                    self.builtins.bool_ty.clone(),
                )),
                // System.FilePath — splitFileName :: String -> (String, String)
                "splitFileName" => {
                    let tuple_ss = Ty::Tuple(vec![
                        self.builtins.string_ty.clone(),
                        self.builtins.string_ty.clone(),
                    ]);
                    Scheme::mono(Ty::fun(self.builtins.string_ty.clone(), tuple_ss))
                }
                // E.19: System.FilePath — splitExtension :: String -> (String, String)
                "splitExtension" => {
                    let tuple_ss = Ty::Tuple(vec![
                        self.builtins.string_ty.clone(),
                        self.builtins.string_ty.clone(),
                    ]);
                    Scheme::mono(Ty::fun(self.builtins.string_ty.clone(), tuple_ss))
                }
                // E.20: Data.Text — Text (constant)
                "Data.Text.empty" => Scheme::mono(self.builtins.text_ty.clone()),
                // Data.Text: Char -> Text
                "Data.Text.singleton" => Scheme::mono(Ty::fun(
                    self.builtins.char_ty.clone(),
                    self.builtins.text_ty.clone(),
                )),
                // Data.Text: String -> Text
                "Data.Text.pack" => Scheme::mono(Ty::fun(
                    self.builtins.string_ty.clone(),
                    self.builtins.text_ty.clone(),
                )),
                // Data.Text: Text -> String
                "Data.Text.unpack" => Scheme::mono(Ty::fun(
                    self.builtins.text_ty.clone(),
                    self.builtins.string_ty.clone(),
                )),
                // Data.Text: Text -> Bool
                "Data.Text.null" => Scheme::mono(Ty::fun(
                    self.builtins.text_ty.clone(),
                    self.builtins.bool_ty.clone(),
                )),
                // Data.Text: Text -> Int
                "Data.Text.length" => Scheme::mono(Ty::fun(
                    self.builtins.text_ty.clone(),
                    self.builtins.int_ty.clone(),
                )),
                // Data.Text: Text -> Int -> Ordering — compareLength (it was
                // typed as `length`, so every use was a type error)
                "Data.Text.compareLength" => Scheme::mono(Ty::fun(
                    self.builtins.text_ty.clone(),
                    Ty::fun(
                        self.builtins.int_ty.clone(),
                        self.builtins.ordering_ty.clone(),
                    ),
                )),
                // Data.Text: Text -> Char
                "Data.Text.head" | "Data.Text.last" => Scheme::mono(Ty::fun(
                    self.builtins.text_ty.clone(),
                    self.builtins.char_ty.clone(),
                )),
                // Data.Text: Text -> Text
                "Data.Text.tail"
                | "Data.Text.init"
                | "Data.Text.reverse"
                | "Data.Text.toLower"
                | "Data.Text.toUpper"
                | "Data.Text.toCaseFold"
                | "Data.Text.toTitle"
                | "Data.Text.strip" => Scheme::mono(Ty::fun(
                    self.builtins.text_ty.clone(),
                    self.builtins.text_ty.clone(),
                )),
                // Data.Text: Text -> Text -> Text
                "Data.Text.append" | "Data.Text.<>" => Scheme::mono(Ty::fun(
                    self.builtins.text_ty.clone(),
                    Ty::fun(self.builtins.text_ty.clone(), self.builtins.text_ty.clone()),
                )),
                // Data.Text: Int -> Text -> Text
                "Data.Text.take" | "Data.Text.takeEnd" | "Data.Text.drop" | "Data.Text.dropEnd" => {
                    Scheme::mono(Ty::fun(
                        self.builtins.int_ty.clone(),
                        Ty::fun(self.builtins.text_ty.clone(), self.builtins.text_ty.clone()),
                    ))
                }
                // Data.Text: Text -> Text -> Bool
                "Data.Text.isPrefixOf"
                | "Data.Text.isSuffixOf"
                | "Data.Text.isInfixOf"
                | "Data.Text.eq"
                | "Data.Text.==" => Scheme::mono(Ty::fun(
                    self.builtins.text_ty.clone(),
                    Ty::fun(self.builtins.text_ty.clone(), self.builtins.bool_ty.clone()),
                )),
                // Data.Text: (Char -> Char) -> Text -> Text
                "Data.Text.map" => Scheme::mono(Ty::fun(
                    Ty::fun(self.builtins.char_ty.clone(), self.builtins.char_ty.clone()),
                    Ty::fun(self.builtins.text_ty.clone(), self.builtins.text_ty.clone()),
                )),
                // Data.Text: Text -> Text -> Int
                "Data.Text.compare" => Scheme::mono(Ty::fun(
                    self.builtins.text_ty.clone(),
                    Ty::fun(self.builtins.text_ty.clone(), self.builtins.int_ty.clone()),
                )),
                // Data.Text: (Char -> Bool) -> Text -> Text. `dropWhileEnd`,
                // `takeWhileEnd` and `dropAround` have no builtin DefId (codegen
                // and hir-to-core implement them by name); typed fresh, their
                // `OverloadedStrings` argument stayed a `String` and
                // `T.dropWhileEnd (== '!') "hi!!"` printed an address.
                "Data.Text.filter"
                | "Data.Text.takeWhile"
                | "Data.Text.dropWhile"
                | "Data.Text.dropWhileEnd"
                | "Data.Text.takeWhileEnd"
                | "Data.Text.dropAround" => Scheme::mono(Ty::fun(
                    Ty::fun(self.builtins.char_ty.clone(), self.builtins.bool_ty.clone()),
                    Ty::fun(self.builtins.text_ty.clone(), self.builtins.text_ty.clone()),
                )),
                // Data.Text: foldl' :: (a -> Char -> a) -> a -> Text -> a
                "Data.Text.foldl'" => Scheme::poly(
                    vec![a.clone()],
                    Ty::fun(
                        Ty::fun(
                            Ty::Var(a.clone()),
                            Ty::fun(self.builtins.char_ty.clone(), Ty::Var(a.clone())),
                        ),
                        Ty::fun(
                            Ty::Var(a.clone()),
                            Ty::fun(self.builtins.text_ty.clone(), Ty::Var(a.clone())),
                        ),
                    ),
                ),
                // Data.Text: [Text] -> Text
                "Data.Text.concat" => Scheme::mono(Ty::fun(
                    Ty::List(Box::new(self.builtins.text_ty.clone())),
                    self.builtins.text_ty.clone(),
                )),
                // Data.Text: Text -> [Text] -> Text
                "Data.Text.intercalate" => Scheme::mono(Ty::fun(
                    self.builtins.text_ty.clone(),
                    Ty::fun(
                        Ty::List(Box::new(self.builtins.text_ty.clone())),
                        self.builtins.text_ty.clone(),
                    ),
                )),
                // Data.Text: Text -> [Text]
                "Data.Text.words" | "Data.Text.lines" => Scheme::mono(Ty::fun(
                    self.builtins.text_ty.clone(),
                    Ty::List(Box::new(self.builtins.text_ty.clone())),
                )),
                // Data.Text: Text -> Text -> [Text]
                "Data.Text.splitOn" => Scheme::mono(Ty::fun(
                    self.builtins.text_ty.clone(),
                    Ty::fun(
                        self.builtins.text_ty.clone(),
                        Ty::List(Box::new(self.builtins.text_ty.clone())),
                    ),
                )),
                // Data.Text: Text -> Text -> Text -> Text
                "Data.Text.replace" => Scheme::mono(Ty::fun(
                    self.builtins.text_ty.clone(),
                    Ty::fun(
                        self.builtins.text_ty.clone(),
                        Ty::fun(self.builtins.text_ty.clone(), self.builtins.text_ty.clone()),
                    ),
                )),
                // Data.Text: Char -> Text -> Text (cons), Text -> Char -> Text (snoc)
                "Data.Text.cons" => Scheme::mono(Ty::fun(
                    self.builtins.char_ty.clone(),
                    Ty::fun(self.builtins.text_ty.clone(), self.builtins.text_ty.clone()),
                )),
                "Data.Text.snoc" => Scheme::mono(Ty::fun(
                    self.builtins.text_ty.clone(),
                    Ty::fun(self.builtins.char_ty.clone(), self.builtins.text_ty.clone()),
                )),
                // Data.Text: Int -> Text -> Text (replicate)
                "Data.Text.replicate" => Scheme::mono(Ty::fun(
                    self.builtins.int_ty.clone(),
                    Ty::fun(self.builtins.text_ty.clone(), self.builtins.text_ty.clone()),
                )),
                // Data.Text: Int -> Char -> Text -> Text (justifyLeft, justifyRight)
                "Data.Text.justifyLeft" | "Data.Text.justifyRight" => Scheme::mono(Ty::fun(
                    self.builtins.int_ty.clone(),
                    Ty::fun(
                        self.builtins.char_ty.clone(),
                        Ty::fun(self.builtins.text_ty.clone(), self.builtins.text_ty.clone()),
                    ),
                )),
                // Data.Text: Text -> Text -> (Text, Text) — breakOn, breakOnEnd
                "Data.Text.breakOn" | "Data.Text.breakOnEnd" => Scheme::mono(Ty::fun(
                    self.builtins.text_ty.clone(),
                    Ty::fun(
                        self.builtins.text_ty.clone(),
                        Ty::Tuple(vec![
                            self.builtins.text_ty.clone(),
                            self.builtins.text_ty.clone(),
                        ]),
                    ),
                )),
                // Data.Text: (Char -> Bool) -> Text -> (Text, Text) — span, break
                "Data.Text.span" | "Data.Text.break" => Scheme::mono(Ty::fun(
                    Ty::fun(self.builtins.char_ty.clone(), self.builtins.bool_ty.clone()),
                    Ty::fun(
                        self.builtins.text_ty.clone(),
                        Ty::Tuple(vec![
                            self.builtins.text_ty.clone(),
                            self.builtins.text_ty.clone(),
                        ]),
                    ),
                )),
                // Data.Text: (Char -> a) -> Text -> [a] — concatMap returns Text
                "Data.Text.concatMap" => Scheme::mono(Ty::fun(
                    Ty::fun(self.builtins.char_ty.clone(), self.builtins.text_ty.clone()),
                    Ty::fun(self.builtins.text_ty.clone(), self.builtins.text_ty.clone()),
                )),
                // Data.Text: Text -> Text -> [Text] — breakOnAll
                "Data.Text.breakOnAll" => Scheme::mono(Ty::fun(
                    self.builtins.text_ty.clone(),
                    Ty::fun(
                        self.builtins.text_ty.clone(),
                        Ty::List(Box::new(Ty::Tuple(vec![
                            self.builtins.text_ty.clone(),
                            self.builtins.text_ty.clone(),
                        ]))),
                    ),
                )),
                // Data.Text: Text -> Bool — any/all
                "Data.Text.any" | "Data.Text.all" => Scheme::mono(Ty::fun(
                    Ty::fun(self.builtins.char_ty.clone(), self.builtins.bool_ty.clone()),
                    Ty::fun(self.builtins.text_ty.clone(), self.builtins.bool_ty.clone()),
                )),
                // Data.Text: Char -> Text -> [Text] — splitOn with Char version
                "Data.Text.unfoldr" => Scheme::poly(
                    vec![a.clone()],
                    Ty::fun(
                        Ty::fun(
                            Ty::Var(a.clone()),
                            self.builtins.maybe_of(Ty::Tuple(vec![
                                self.builtins.char_ty.clone(),
                                Ty::Var(a.clone()),
                            ])),
                        ),
                        Ty::fun(Ty::Var(a.clone()), self.builtins.text_ty.clone()),
                    ),
                ),
                // Data.Text: (a -> Char -> a) -> a -> Text -> a — foldl
                "Data.Text.foldl" => Scheme::poly(
                    vec![a.clone()],
                    Ty::fun(
                        Ty::fun(
                            Ty::Var(a.clone()),
                            Ty::fun(self.builtins.char_ty.clone(), Ty::Var(a.clone())),
                        ),
                        Ty::fun(
                            Ty::Var(a.clone()),
                            Ty::fun(self.builtins.text_ty.clone(), Ty::Var(a.clone())),
                        ),
                    ),
                ),
                // Data.Text: (Char -> a -> a) -> a -> Text -> a — foldr takes the
                // element FIRST (unlike foldl); sharing foldl's shape matched the
                // Char pattern against the accumulator.
                "Data.Text.foldr" => Scheme::poly(
                    vec![a.clone()],
                    Ty::fun(
                        Ty::fun(
                            self.builtins.char_ty.clone(),
                            Ty::fun(Ty::Var(a.clone()), Ty::Var(a.clone())),
                        ),
                        Ty::fun(
                            Ty::Var(a.clone()),
                            Ty::fun(self.builtins.text_ty.clone(), Ty::Var(a.clone())),
                        ),
                    ),
                ),
                // Data.Text: Int -> Char -> Text -> Text — justify*, center
                "Data.Text.center" => Scheme::mono(Ty::fun(
                    self.builtins.int_ty.clone(),
                    Ty::fun(
                        self.builtins.char_ty.clone(),
                        Ty::fun(self.builtins.text_ty.clone(), self.builtins.text_ty.clone()),
                    ),
                )),
                // Data.Text: Int -> Text -> [Text] — chunksOf
                "Data.Text.chunksOf" => Scheme::mono(Ty::fun(
                    self.builtins.int_ty.clone(),
                    Ty::fun(
                        self.builtins.text_ty.clone(),
                        Ty::List(Box::new(self.builtins.text_ty.clone())),
                    ),
                )),
                // Data.Text: Text -> [Text] — inits, tails
                "Data.Text.inits" | "Data.Text.tails" => Scheme::mono(Ty::fun(
                    self.builtins.text_ty.clone(),
                    Ty::List(Box::new(self.builtins.text_ty.clone())),
                )),
                // Data.Text: [Text] -> [Text] — transpose
                "Data.Text.transpose" => Scheme::mono(Ty::fun(
                    Ty::List(Box::new(self.builtins.text_ty.clone())),
                    Ty::List(Box::new(self.builtins.text_ty.clone())),
                )),
                // Data.Text: Text -> Text -> [(Char, Char)] — zip
                "Data.Text.zip" => Scheme::mono(Ty::fun(
                    self.builtins.text_ty.clone(),
                    Ty::fun(
                        self.builtins.text_ty.clone(),
                        Ty::List(Box::new(Ty::Tuple(vec![
                            self.builtins.char_ty.clone(),
                            self.builtins.char_ty.clone(),
                        ]))),
                    ),
                )),
                // Data.Text: (Char -> Char -> Char) -> Text -> Text -> Text — zipWith
                "Data.Text.zipWith" => Scheme::mono(Ty::fun(
                    Ty::fun(
                        self.builtins.char_ty.clone(),
                        Ty::fun(self.builtins.char_ty.clone(), self.builtins.char_ty.clone()),
                    ),
                    Ty::fun(
                        self.builtins.text_ty.clone(),
                        Ty::fun(self.builtins.text_ty.clone(), self.builtins.text_ty.clone()),
                    ),
                )),
                // Data.Text: (Char -> Char -> Char) -> Char -> Text -> Text — scanl
                "Data.Text.scanl" => Scheme::mono(Ty::fun(
                    Ty::fun(
                        self.builtins.char_ty.clone(),
                        Ty::fun(self.builtins.char_ty.clone(), self.builtins.char_ty.clone()),
                    ),
                    Ty::fun(
                        self.builtins.char_ty.clone(),
                        Ty::fun(self.builtins.text_ty.clone(), self.builtins.text_ty.clone()),
                    ),
                )),
                // Data.Text: Text -> Char — maximum, minimum
                "Data.Text.maximum" | "Data.Text.minimum" => Scheme::mono(Ty::fun(
                    self.builtins.text_ty.clone(),
                    self.builtins.char_ty.clone(),
                )),
                // Data.Text: Char -> Text -> Bool — elem
                "Data.Text.elem" => Scheme::mono(Ty::fun(
                    self.builtins.char_ty.clone(),
                    Ty::fun(self.builtins.text_ty.clone(), self.builtins.bool_ty.clone()),
                )),
                // Data.Text: (Char -> Bool) -> Text -> (Text, Text) — partition
                "Data.Text.partition" => Scheme::mono(Ty::fun(
                    Ty::fun(self.builtins.char_ty.clone(), self.builtins.bool_ty.clone()),
                    Ty::fun(
                        self.builtins.text_ty.clone(),
                        Ty::Tuple(vec![
                            self.builtins.text_ty.clone(),
                            self.builtins.text_ty.clone(),
                        ]),
                    ),
                )),
                // Data.Text: Text -> Text -> Maybe (Text, Text, Text) — commonPrefixes
                "Data.Text.commonPrefixes" => Scheme::mono(Ty::fun(
                    self.builtins.text_ty.clone(),
                    Ty::fun(
                        self.builtins.text_ty.clone(),
                        self.builtins.maybe_of(Ty::Tuple(vec![
                            self.builtins.text_ty.clone(),
                            self.builtins.text_ty.clone(),
                            self.builtins.text_ty.clone(),
                        ])),
                    ),
                )),
                // Data.Text: (a -> Char -> (a, Char)) -> a -> Text -> (a, Text) — mapAccumL
                "Data.Text.mapAccumL" => Scheme::poly(
                    vec![a.clone()],
                    Ty::fun(
                        Ty::fun(
                            Ty::Var(a.clone()),
                            Ty::fun(
                                self.builtins.char_ty.clone(),
                                Ty::Tuple(vec![Ty::Var(a.clone()), self.builtins.char_ty.clone()]),
                            ),
                        ),
                        Ty::fun(
                            Ty::Var(a.clone()),
                            Ty::fun(
                                self.builtins.text_ty.clone(),
                                Ty::Tuple(vec![Ty::Var(a.clone()), self.builtins.text_ty.clone()]),
                            ),
                        ),
                    ),
                ),
                // Data.Text: Text -> Int -> Char — index
                "Data.Text.index" => Scheme::mono(Ty::fun(
                    self.builtins.text_ty.clone(),
                    Ty::fun(self.builtins.int_ty.clone(), self.builtins.char_ty.clone()),
                )),
                // Data.Text: Text -> Maybe (Char, Text) — uncons
                "Data.Text.uncons" => Scheme::mono(Ty::fun(
                    self.builtins.text_ty.clone(),
                    self.builtins.maybe_of(Ty::Tuple(vec![
                        self.builtins.char_ty.clone(),
                        self.builtins.text_ty.clone(),
                    ])),
                )),
                // Data.Text: Text -> Maybe (Text, Char) — unsnoc
                "Data.Text.unsnoc" => Scheme::mono(Ty::fun(
                    self.builtins.text_ty.clone(),
                    self.builtins.maybe_of(Ty::Tuple(vec![
                        self.builtins.text_ty.clone(),
                        self.builtins.char_ty.clone(),
                    ])),
                )),
                // Data.Text: [Text] -> Text — unlines, unwords
                "Data.Text.unlines" | "Data.Text.unwords" => Scheme::mono(Ty::fun(
                    Ty::List(Box::new(self.builtins.text_ty.clone())),
                    self.builtins.text_ty.clone(),
                )),
                // Data.Text: Text -> Text -> Maybe Text — stripPrefix, stripSuffix
                "Data.Text.stripPrefix" | "Data.Text.stripSuffix" => Scheme::mono(Ty::fun(
                    self.builtins.text_ty.clone(),
                    Ty::fun(
                        self.builtins.text_ty.clone(),
                        self.builtins.maybe_of(self.builtins.text_ty.clone()),
                    ),
                )),
                // Data.Text: Text -> Text -> Int — count
                "Data.Text.count" => Scheme::mono(Ty::fun(
                    self.builtins.text_ty.clone(),
                    Ty::fun(self.builtins.text_ty.clone(), self.builtins.int_ty.clone()),
                )),
                // Data.Text: (Char -> Bool) -> Text -> Maybe Char — find
                "Data.Text.find" => Scheme::mono(Ty::fun(
                    Ty::fun(self.builtins.char_ty.clone(), self.builtins.bool_ty.clone()),
                    Ty::fun(
                        self.builtins.text_ty.clone(),
                        self.builtins.maybe_of(self.builtins.char_ty.clone()),
                    ),
                )),
                // Data.Text: (Char -> Bool) -> Text -> Maybe Int — findIndex
                "Data.Text.findIndex" => Scheme::mono(Ty::fun(
                    Ty::fun(self.builtins.char_ty.clone(), self.builtins.bool_ty.clone()),
                    Ty::fun(
                        self.builtins.text_ty.clone(),
                        self.builtins.maybe_of(self.builtins.int_ty.clone()),
                    ),
                )),
                // Data.Text: (Char -> Char -> Bool) -> Text -> [Text] — groupBy
                "Data.Text.groupBy" => Scheme::mono(Ty::fun(
                    Ty::fun(
                        self.builtins.char_ty.clone(),
                        Ty::fun(self.builtins.char_ty.clone(), self.builtins.bool_ty.clone()),
                    ),
                    Ty::fun(
                        self.builtins.text_ty.clone(),
                        Ty::List(Box::new(self.builtins.text_ty.clone())),
                    ),
                )),
                // Data.Text: Char -> Text -> [Text] — splitAt returning (Text, Text)
                "Data.Text.splitAt" => Scheme::mono(Ty::fun(
                    self.builtins.int_ty.clone(),
                    Ty::fun(
                        self.builtins.text_ty.clone(),
                        Ty::Tuple(vec![
                            self.builtins.text_ty.clone(),
                            self.builtins.text_ty.clone(),
                        ]),
                    ),
                )),
                // Data.Text.Encoding: Text -> ByteString
                "Data.Text.Encoding.encodeUtf8" | "Data.Text.Encoding.encodeUtf16LE" => {
                    Scheme::mono(Ty::fun(
                        self.builtins.text_ty.clone(),
                        self.builtins.bytestring_ty.clone(),
                    ))
                }
                // Data.Text.Encoding: ByteString -> Text
                "Data.Text.Encoding.decodeUtf8"
                | "Data.Text.Encoding.decodeLatin1"
                | "Data.Text.Encoding.decodeUtf16LE" => Scheme::mono(Ty::fun(
                    self.builtins.bytestring_ty.clone(),
                    self.builtins.text_ty.clone(),
                )),
                // decodeUtf8With takes the error handler FIRST:
                // OnDecodeError -> ByteString -> Text (handler left permissive;
                // Text.Pandoc.App's `TE.decodeUtf8With TE.lenientDecode err`).
                "Data.Text.Encoding.decodeUtf8With" => Scheme::poly(
                    vec![a.clone()],
                    Ty::fun(
                        Ty::Var(a.clone()),
                        Ty::fun(
                            self.builtins.bytestring_ty.clone(),
                            self.builtins.text_ty.clone(),
                        ),
                    ),
                ),
                // The lazy modules return and take LAZY Text: a signature
                // written `TL.Text` is lowered as `LazyText`, so typing these
                // with strict Text rejected `TL.pack s :: TL.Text`.
                "Data.Text.Lazy.Encoding.decodeUtf8With" => Scheme::poly(
                    vec![a.clone()],
                    Ty::fun(
                        Ty::Var(a.clone()),
                        Ty::fun(
                            self.builtins.bytestring_ty.clone(),
                            self.builtins.lazy_text_ty.clone(),
                        ),
                    ),
                ),
                // Data.Text.Lazy: pack/unpack
                "Data.Text.Lazy.pack" => Scheme::mono(Ty::fun(
                    self.builtins.string_ty.clone(),
                    self.builtins.lazy_text_ty.clone(),
                )),
                "Data.Text.Lazy.unpack" => Scheme::mono(Ty::fun(
                    self.builtins.lazy_text_ty.clone(),
                    self.builtins.string_ty.clone(),
                )),
                // Data.Text.Lazy.Encoding: TL.Text -> BL.ByteString (the
                // runtime's lazy chunks; typed strict, a `BL.ByteString`
                // signature could not hold the result)
                "Data.Text.Lazy.Encoding.encodeUtf8" => Scheme::mono(Ty::fun(
                    self.builtins.lazy_text_ty.clone(),
                    self.builtins.lazy_bs_ty.clone(),
                )),
                // Data.Text.Lazy.Encoding: BL.ByteString -> TL.Text
                "Data.Text.Lazy.Encoding.decodeUtf8" => Scheme::mono(Ty::fun(
                    self.builtins.lazy_bs_ty.clone(),
                    self.builtins.lazy_text_ty.clone(),
                )),
                // The `'` (prime) decoders are total: they return
                // `Either UnicodeException Text` rather than throwing. bhc does
                // not model `UnicodeException`, so the error side is left
                // polymorphic (a wildcard `Left _` binds it to anything).
                "Data.Text.Encoding.decodeUtf8'" | "Data.Text.Lazy.Encoding.decodeUtf8'" => {
                    // ByteString -> Either e Text, or the lazy types for the
                    // lazy module (pandoc's `utf8ToText` decodes a lazy one)
                    let lazy = raw_name.starts_with("Data.Text.Lazy.");
                    let (bytes, text) = if lazy {
                        (
                            self.builtins.lazy_bs_ty.clone(),
                            self.builtins.lazy_text_ty.clone(),
                        )
                    } else {
                        (
                            self.builtins.bytestring_ty.clone(),
                            self.builtins.text_ty.clone(),
                        )
                    };
                    let either_ty = Ty::App(
                        Box::new(Ty::App(
                            Box::new(Ty::Con(self.builtins.either_con.clone())),
                            Box::new(Ty::Var(a.clone())),
                        )),
                        Box::new(text),
                    );
                    Scheme::poly(vec![a.clone()], Ty::fun(bytes, either_ty))
                }
                // E.20: Data.ByteString — ByteString (constant)
                "Data.ByteString.empty" => Scheme::mono(self.builtins.bytestring_ty.clone()),
                // Data.ByteString: Int -> ByteString
                "Data.ByteString.singleton" => Scheme::mono(Ty::fun(
                    self.builtins.word8_ty.clone(),
                    self.builtins.bytestring_ty.clone(),
                )),
                // Data.ByteString.Char8: Char-oriented interfaces
                "Data.ByteString.Char8.pack" | "Data.ByteString.Lazy.Char8.pack" => {
                    // pack :: String -> ByteString (Char8 uses [Char] not [Word8])
                    Scheme::mono(Ty::fun(self.builtins.string_ty.clone(), bytes_ty()))
                }
                "Data.ByteString.Char8.unpack" | "Data.ByteString.Lazy.Char8.unpack" => {
                    // unpack :: ByteString -> String
                    Scheme::mono(Ty::fun(bytes_ty(), self.builtins.string_ty.clone()))
                }
                "Data.ByteString.Char8.head"
                | "Data.ByteString.Char8.last"
                | "Data.ByteString.Lazy.Char8.head"
                | "Data.ByteString.Lazy.Char8.last" => {
                    // head/last :: ByteString -> Char
                    Scheme::mono(Ty::fun(bytes_ty(), self.builtins.char_ty.clone()))
                }
                "Data.ByteString.Char8.index" => {
                    // index :: ByteString -> Int -> Char
                    Scheme::mono(Ty::fun(
                        bytes_ty(),
                        Ty::fun(self.builtins.int_ty.clone(), self.builtins.char_ty.clone()),
                    ))
                }
                "Data.ByteString.Char8.singleton" | "Data.ByteString.Lazy.Char8.singleton" => {
                    // singleton :: Char -> ByteString
                    Scheme::mono(Ty::fun(self.builtins.char_ty.clone(), bytes_ty()))
                }
                "Data.ByteString.Char8.cons" | "Data.ByteString.Lazy.Char8.cons" => {
                    // cons :: Char -> ByteString -> ByteString
                    Scheme::mono(Ty::fun(
                        self.builtins.char_ty.clone(),
                        Ty::fun(bytes_ty(), bytes_ty()),
                    ))
                }
                "Data.ByteString.Char8.snoc" | "Data.ByteString.Lazy.Char8.snoc" => {
                    // snoc :: ByteString -> Char -> ByteString. It shared
                    // `cons`'s scheme, which rejected every correct use.
                    Scheme::mono(Ty::fun(
                        bytes_ty(),
                        Ty::fun(self.builtins.char_ty.clone(), bytes_ty()),
                    ))
                }
                "Data.ByteString.Char8.map" | "Data.ByteString.Lazy.Char8.map" => {
                    // map :: (Char -> Char) -> ByteString -> ByteString
                    Scheme::mono(Ty::fun(
                        Ty::fun(self.builtins.char_ty.clone(), self.builtins.char_ty.clone()),
                        Ty::fun(bytes_ty(), bytes_ty()),
                    ))
                }
                "Data.ByteString.Char8.filter" | "Data.ByteString.Lazy.Char8.filter" => {
                    // filter :: (Char -> Bool) -> ByteString -> ByteString
                    Scheme::mono(Ty::fun(
                        Ty::fun(self.builtins.char_ty.clone(), self.builtins.bool_ty.clone()),
                        Ty::fun(bytes_ty(), bytes_ty()),
                    ))
                }
                "Data.ByteString.Char8.elem"
                | "Data.ByteString.Char8.notElem"
                | "Data.ByteString.Lazy.Char8.elem"
                | "Data.ByteString.Lazy.Char8.notElem" => {
                    // elem :: Char -> ByteString -> Bool
                    Scheme::mono(Ty::fun(
                        self.builtins.char_ty.clone(),
                        Ty::fun(bytes_ty(), self.builtins.bool_ty.clone()),
                    ))
                }
                "Data.ByteString.Char8.find" | "Data.ByteString.Lazy.Char8.find" => {
                    // find :: (Char -> Bool) -> ByteString -> Maybe Char
                    let maybe_char = Ty::App(
                        Box::new(Ty::Con(self.builtins.maybe_con.clone())),
                        Box::new(self.builtins.char_ty.clone()),
                    );
                    Scheme::mono(Ty::fun(
                        Ty::fun(self.builtins.char_ty.clone(), self.builtins.bool_ty.clone()),
                        Ty::fun(bytes_ty(), maybe_char),
                    ))
                }
                "Data.ByteString.Char8.foldr"
                | "Data.ByteString.Char8.foldr'"
                | "Data.ByteString.Lazy.Char8.foldr"
                | "Data.ByteString.Lazy.Char8.foldr'" => {
                    // foldr :: (Char -> a -> a) -> a -> ByteString -> a
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(
                            Ty::fun(
                                self.builtins.char_ty.clone(),
                                Ty::fun(Ty::Var(a.clone()), Ty::Var(a.clone())),
                            ),
                            Ty::fun(Ty::Var(a.clone()), Ty::fun(bytes_ty(), Ty::Var(a.clone()))),
                        ),
                    )
                }
                "Data.ByteString.Char8.foldl"
                | "Data.ByteString.Char8.foldl'"
                | "Data.ByteString.Lazy.Char8.foldl"
                | "Data.ByteString.Lazy.Char8.foldl'" => {
                    // foldl :: (a -> Char -> a) -> a -> ByteString -> a
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(
                            Ty::fun(
                                Ty::Var(a.clone()),
                                Ty::fun(self.builtins.char_ty.clone(), Ty::Var(a.clone())),
                            ),
                            Ty::fun(Ty::Var(a.clone()), Ty::fun(bytes_ty(), Ty::Var(a.clone()))),
                        ),
                    )
                }
                "Data.ByteString.Char8.any"
                | "Data.ByteString.Char8.all"
                | "Data.ByteString.Lazy.Char8.any"
                | "Data.ByteString.Lazy.Char8.all" => {
                    // any/all :: (Char -> Bool) -> ByteString -> Bool
                    Scheme::mono(Ty::fun(
                        Ty::fun(self.builtins.char_ty.clone(), self.builtins.bool_ty.clone()),
                        Ty::fun(bytes_ty(), self.builtins.bool_ty.clone()),
                    ))
                }
                "Data.ByteString.Char8.concatMap" | "Data.ByteString.Lazy.Char8.concatMap" => {
                    // concatMap :: (Char -> ByteString) -> ByteString -> ByteString
                    Scheme::mono(Ty::fun(
                        Ty::fun(self.builtins.char_ty.clone(), bytes_ty()),
                        Ty::fun(bytes_ty(), bytes_ty()),
                    ))
                }
                "Data.ByteString.Char8.intercalate" | "Data.ByteString.Lazy.Char8.intercalate" => {
                    // intercalate :: ByteString -> [ByteString] -> ByteString
                    Scheme::mono(Ty::fun(
                        bytes_ty(),
                        Ty::fun(Ty::List(Box::new(bytes_ty())), bytes_ty()),
                    ))
                }
                "Data.ByteString.Char8.uncons" | "Data.ByteString.Lazy.Char8.uncons" => {
                    // uncons :: ByteString -> Maybe (Char, ByteString)
                    let pair = Ty::Tuple(vec![self.builtins.char_ty.clone(), bytes_ty()]);
                    let maybe_pair = Ty::App(
                        Box::new(Ty::Con(self.builtins.maybe_con.clone())),
                        Box::new(pair),
                    );
                    Scheme::mono(Ty::fun(bytes_ty(), maybe_pair))
                }
                // uncons :: ByteString -> Maybe (Word8, ByteString), unsnoc
                // :: ByteString -> Maybe (ByteString, Word8) (and at `Char`
                // for `Data.ByteString.Char8.unsnoc`).
                "Data.ByteString.uncons"
                | "Data.ByteString.unsnoc"
                | "Data.ByteString.Char8.unsnoc" => {
                    let elem = if name == "Data.ByteString.Char8.unsnoc" {
                        self.builtins.char_ty.clone()
                    } else {
                        self.builtins.word8_ty.clone()
                    };
                    let bytes = self.builtins.bytestring_ty.clone();
                    let pair = if name.ends_with("unsnoc") {
                        Ty::Tuple(vec![bytes.clone(), elem])
                    } else {
                        Ty::Tuple(vec![elem, bytes.clone()])
                    };
                    Scheme::mono(Ty::fun(bytes, self.builtins.maybe_of(pair)))
                }
                // Data.ByteString: [Int] -> ByteString
                "Data.ByteString.pack" => Scheme::mono(Ty::fun(
                    Ty::List(Box::new(self.builtins.word8_ty.clone())),
                    self.builtins.bytestring_ty.clone(),
                )),
                // Data.ByteString: ByteString -> [Int]
                "Data.ByteString.unpack" => Scheme::mono(Ty::fun(
                    self.builtins.bytestring_ty.clone(),
                    Ty::List(Box::new(self.builtins.word8_ty.clone())),
                )),
                // Data.ByteString: ByteString -> Bool
                "Data.ByteString.null" => Scheme::mono(Ty::fun(
                    self.builtins.bytestring_ty.clone(),
                    self.builtins.bool_ty.clone(),
                )),
                // Data.ByteString: ByteString -> Int
                "Data.ByteString.length" => Scheme::mono(Ty::fun(
                    self.builtins.bytestring_ty.clone(),
                    self.builtins.int_ty.clone(),
                )),
                // Data.ByteString: ByteString -> Word8
                "Data.ByteString.head" | "Data.ByteString.last" => Scheme::mono(Ty::fun(
                    self.builtins.bytestring_ty.clone(),
                    self.builtins.word8_ty.clone(),
                )),
                // Data.ByteString: ByteString -> ByteString
                "Data.ByteString.tail" | "Data.ByteString.init" | "Data.ByteString.reverse" => {
                    Scheme::mono(Ty::fun(
                        self.builtins.bytestring_ty.clone(),
                        self.builtins.bytestring_ty.clone(),
                    ))
                }
                // Data.ByteString: ByteString -> ByteString -> ByteString
                "Data.ByteString.append" => Scheme::mono(Ty::fun(
                    self.builtins.bytestring_ty.clone(),
                    Ty::fun(
                        self.builtins.bytestring_ty.clone(),
                        self.builtins.bytestring_ty.clone(),
                    ),
                )),
                // Data.ByteString: Int -> ByteString -> ByteString
                "Data.ByteString.cons" | "Data.ByteString.take" | "Data.ByteString.drop" => {
                    Scheme::mono(Ty::fun(
                        if name == "Data.ByteString.cons" {
                            self.builtins.word8_ty.clone()
                        } else {
                            self.builtins.int_ty.clone()
                        },
                        Ty::fun(
                            self.builtins.bytestring_ty.clone(),
                            self.builtins.bytestring_ty.clone(),
                        ),
                    ))
                }
                // Data.ByteString: ByteString -> Int -> ByteString
                "Data.ByteString.snoc" => Scheme::mono(Ty::fun(
                    self.builtins.bytestring_ty.clone(),
                    Ty::fun(
                        self.builtins.word8_ty.clone(),
                        self.builtins.bytestring_ty.clone(),
                    ),
                )),
                // Data.ByteString: Int -> ByteString -> Bool
                "Data.ByteString.elem" => Scheme::mono(Ty::fun(
                    self.builtins.word8_ty.clone(),
                    Ty::fun(
                        self.builtins.bytestring_ty.clone(),
                        self.builtins.bool_ty.clone(),
                    ),
                )),
                // Data.ByteString: ByteString -> Int -> Int
                "Data.ByteString.index" => Scheme::mono(Ty::fun(
                    self.builtins.bytestring_ty.clone(),
                    Ty::fun(self.builtins.int_ty.clone(), self.builtins.word8_ty.clone()),
                )),
                // Data.ByteString: ByteString -> ByteString -> Bool
                "Data.ByteString.eq"
                | "Data.ByteString.isPrefixOf"
                | "Data.ByteString.isSuffixOf" => Scheme::mono(Ty::fun(
                    self.builtins.bytestring_ty.clone(),
                    Ty::fun(
                        self.builtins.bytestring_ty.clone(),
                        self.builtins.bool_ty.clone(),
                    ),
                )),
                // Data.ByteString: ByteString -> ByteString -> Int
                "Data.ByteString.compare" => Scheme::mono(Ty::fun(
                    self.builtins.bytestring_ty.clone(),
                    Ty::fun(
                        self.builtins.bytestring_ty.clone(),
                        self.builtins.int_ty.clone(),
                    ),
                )),
                // Data.ByteString: String -> IO ByteString
                "Data.ByteString.readFile" => {
                    let io_bs = Ty::App(
                        Box::new(Ty::Con(self.builtins.io_con.clone())),
                        Box::new(self.builtins.bytestring_ty.clone()),
                    );
                    Scheme::mono(Ty::fun(self.builtins.string_ty.clone(), io_bs))
                }
                // Data.ByteString: String -> ByteString -> IO ()
                "Data.ByteString.writeFile" => {
                    let io_unit = Ty::App(
                        Box::new(Ty::Con(self.builtins.io_con.clone())),
                        Box::new(Ty::unit()),
                    );
                    Scheme::mono(Ty::fun(
                        self.builtins.string_ty.clone(),
                        Ty::fun(self.builtins.bytestring_ty.clone(), io_unit),
                    ))
                }
                // Data.ByteString: (Int -> Bool) -> ByteString -> ByteString
                "Data.ByteString.filter" => {
                    // Polymorphic element for Char8 compat: (a -> Bool) -> ByteString -> ByteString
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(
                            Ty::fun(Ty::Var(a.clone()), self.builtins.bool_ty.clone()),
                            Ty::fun(
                                self.builtins.bytestring_ty.clone(),
                                self.builtins.bytestring_ty.clone(),
                            ),
                        ),
                    )
                }
                "Data.ByteString.hGetContents" => {
                    // hGetContents :: Handle -> IO ByteString (Handle polymorphic)
                    let io_bs = Ty::App(
                        Box::new(Ty::Con(self.builtins.io_con.clone())),
                        Box::new(self.builtins.bytestring_ty.clone()),
                    );
                    Scheme::poly(vec![a.clone()], Ty::fun(Ty::Var(a.clone()), io_bs))
                }
                "Data.ByteString.hGet" => {
                    // hGet :: Handle -> Int -> IO ByteString (Handle polymorphic)
                    let io_bs = Ty::App(
                        Box::new(Ty::Con(self.builtins.io_con.clone())),
                        Box::new(self.builtins.bytestring_ty.clone()),
                    );
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(
                            Ty::Var(a.clone()),
                            Ty::fun(self.builtins.int_ty.clone(), io_bs),
                        ),
                    )
                }
                // Data.ByteString: (a -> b -> a) -> a -> ByteString -> a (b polymorphic for Char8)
                "Data.ByteString.foldl'" | "Data.ByteString.foldl" => Scheme::poly(
                    vec![a.clone(), b.clone()],
                    Ty::fun(
                        Ty::fun(
                            Ty::Var(a.clone()),
                            Ty::fun(Ty::Var(b.clone()), Ty::Var(a.clone())),
                        ),
                        Ty::fun(
                            Ty::Var(a.clone()),
                            Ty::fun(self.builtins.bytestring_ty.clone(), Ty::Var(a.clone())),
                        ),
                    ),
                ),
                // Data.ByteString: [ByteString] -> ByteString
                "Data.ByteString.concat" => Scheme::mono(Ty::fun(
                    Ty::List(Box::new(self.builtins.bytestring_ty.clone())),
                    self.builtins.bytestring_ty.clone(),
                )),
                // Data.ByteString: ByteString -> [ByteString] -> ByteString
                "Data.ByteString.intercalate" => Scheme::mono(Ty::fun(
                    self.builtins.bytestring_ty.clone(),
                    Ty::fun(
                        Ty::List(Box::new(self.builtins.bytestring_ty.clone())),
                        self.builtins.bytestring_ty.clone(),
                    ),
                )),
                // Data.ByteString: Int -> ByteString
                "Data.ByteString.replicate" => Scheme::mono(Ty::fun(
                    self.builtins.int_ty.clone(),
                    Ty::fun(
                        self.builtins.word8_ty.clone(),
                        self.builtins.bytestring_ty.clone(),
                    ),
                )),
                // Data.ByteString: (Int -> Int) -> ByteString -> ByteString
                "Data.ByteString.map" => {
                    // Polymorphic for Char8 compat: (a -> a) -> ByteString -> ByteString
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(
                            Ty::fun(Ty::Var(a.clone()), Ty::Var(a.clone())),
                            Ty::fun(
                                self.builtins.bytestring_ty.clone(),
                                self.builtins.bytestring_ty.clone(),
                            ),
                        ),
                    )
                }
                // Data.ByteString: ByteString -> IO ()
                "Data.ByteString.putStr" | "Data.ByteString.putStrLn" => {
                    let io_unit = Ty::App(
                        Box::new(Ty::Con(self.builtins.io_con.clone())),
                        Box::new(Ty::unit()),
                    );
                    Scheme::mono(Ty::fun(self.builtins.bytestring_ty.clone(), io_unit))
                }
                // Data.ByteString: Handle -> ByteString -> IO ()
                "Data.ByteString.hPutStr" | "Data.ByteString.hPut" => {
                    let io_unit = Ty::App(
                        Box::new(Ty::Con(self.builtins.io_con.clone())),
                        Box::new(Ty::unit()),
                    );
                    Scheme::mono(Ty::fun(
                        self.builtins.int_ty.clone(),
                        Ty::fun(self.builtins.bytestring_ty.clone(), io_unit),
                    ))
                }
                // E.20: Data.Map — opaque polymorphic types
                // Map is treated as opaque (Ty::Var) — all ops use poly(a, b)
                "Data.Map.empty" => {
                    let map_con = TyCon::new(
                        Symbol::intern("Map"),
                        Kind::Arrow(
                            Box::new(Kind::Star),
                            Box::new(Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star))),
                        ),
                    );
                    let map_kv = Ty::App(
                        Box::new(Ty::App(
                            Box::new(Ty::Con(map_con)),
                            Box::new(Ty::Var(a.clone())),
                        )),
                        Box::new(Ty::Var(b.clone())),
                    );
                    Scheme::poly(vec![a.clone(), b.clone()], map_kv)
                }
                "Data.Map.singleton" => {
                    let map_con = TyCon::new(
                        Symbol::intern("Map"),
                        Kind::Arrow(
                            Box::new(Kind::Star),
                            Box::new(Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star))),
                        ),
                    );
                    let map_kv = Ty::App(
                        Box::new(Ty::App(
                            Box::new(Ty::Con(map_con)),
                            Box::new(Ty::Var(a.clone())),
                        )),
                        Box::new(Ty::Var(b.clone())),
                    );
                    Scheme::poly(
                        vec![a.clone(), b.clone()],
                        Ty::fun(Ty::Var(a.clone()), Ty::fun(Ty::Var(b.clone()), map_kv)),
                    )
                }
                "Data.Map.null" => {
                    let map_con = TyCon::new(
                        Symbol::intern("Map"),
                        Kind::Arrow(
                            Box::new(Kind::Star),
                            Box::new(Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star))),
                        ),
                    );
                    let map_kv = Ty::App(
                        Box::new(Ty::App(
                            Box::new(Ty::Con(map_con)),
                            Box::new(Ty::Var(a.clone())),
                        )),
                        Box::new(Ty::Var(b.clone())),
                    );
                    Scheme::poly(
                        vec![a.clone(), b.clone()],
                        Ty::fun(map_kv, self.builtins.bool_ty.clone()),
                    )
                }
                "Data.Map.isSubmapOf" => {
                    let map_con = TyCon::new(
                        Symbol::intern("Map"),
                        Kind::Arrow(
                            Box::new(Kind::Star),
                            Box::new(Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star))),
                        ),
                    );
                    let map_kv = Ty::App(
                        Box::new(Ty::App(
                            Box::new(Ty::Con(map_con)),
                            Box::new(Ty::Var(a.clone())),
                        )),
                        Box::new(Ty::Var(b.clone())),
                    );
                    Scheme::poly(
                        vec![a.clone(), b.clone()],
                        Ty::fun(
                            map_kv.clone(),
                            Ty::fun(map_kv, self.builtins.bool_ty.clone()),
                        ),
                    )
                }
                "Data.Map.size" => {
                    let map_con = TyCon::new(
                        Symbol::intern("Map"),
                        Kind::Arrow(
                            Box::new(Kind::Star),
                            Box::new(Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star))),
                        ),
                    );
                    let map_kv = Ty::App(
                        Box::new(Ty::App(
                            Box::new(Ty::Con(map_con)),
                            Box::new(Ty::Var(a.clone())),
                        )),
                        Box::new(Ty::Var(b.clone())),
                    );
                    Scheme::poly(
                        vec![a.clone(), b.clone()],
                        Ty::fun(map_kv, self.builtins.int_ty.clone()),
                    )
                }
                "Data.Map.member" | "Data.Map.notMember" => {
                    let map_con = TyCon::new(
                        Symbol::intern("Map"),
                        Kind::Arrow(
                            Box::new(Kind::Star),
                            Box::new(Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star))),
                        ),
                    );
                    let map_kv = Ty::App(
                        Box::new(Ty::App(
                            Box::new(Ty::Con(map_con)),
                            Box::new(Ty::Var(a.clone())),
                        )),
                        Box::new(Ty::Var(b.clone())),
                    );
                    Scheme::poly(
                        vec![a.clone(), b.clone()],
                        Ty::fun(
                            Ty::Var(a.clone()),
                            Ty::fun(map_kv, self.builtins.bool_ty.clone()),
                        ),
                    )
                }
                "Data.Map.lookup" => {
                    // lookup :: Ord k => k -> Map k v -> Maybe v
                    let map_con = TyCon::new(
                        Symbol::intern("Map"),
                        Kind::Arrow(
                            Box::new(Kind::Star),
                            Box::new(Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star))),
                        ),
                    );
                    let map_kv = Ty::App(
                        Box::new(Ty::App(
                            Box::new(Ty::Con(map_con)),
                            Box::new(Ty::Var(a.clone())),
                        )),
                        Box::new(Ty::Var(b.clone())),
                    );
                    Scheme::poly(
                        vec![a.clone(), b.clone()],
                        Ty::fun(
                            Ty::Var(a.clone()),
                            Ty::fun(map_kv, self.builtins.maybe_of(Ty::Var(b.clone()))),
                        ),
                    )
                }
                "Data.Map.!" => {
                    // (!) :: Ord k => Map k v -> k -> v
                    let map_con = TyCon::new(
                        Symbol::intern("Map"),
                        Kind::Arrow(
                            Box::new(Kind::Star),
                            Box::new(Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star))),
                        ),
                    );
                    let map_kv = Ty::App(
                        Box::new(Ty::App(
                            Box::new(Ty::Con(map_con)),
                            Box::new(Ty::Var(a.clone())),
                        )),
                        Box::new(Ty::Var(b.clone())),
                    );
                    Scheme::poly(
                        vec![a.clone(), b.clone()],
                        Ty::fun(map_kv, Ty::fun(Ty::Var(a.clone()), Ty::Var(b.clone()))),
                    )
                }
                "Data.Map.delete" => {
                    // delete :: Ord k => k -> Map k v -> Map k v
                    let map_con = TyCon::new(
                        Symbol::intern("Map"),
                        Kind::Arrow(
                            Box::new(Kind::Star),
                            Box::new(Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star))),
                        ),
                    );
                    let map_kv = Ty::App(
                        Box::new(Ty::App(
                            Box::new(Ty::Con(map_con)),
                            Box::new(Ty::Var(a.clone())),
                        )),
                        Box::new(Ty::Var(b.clone())),
                    );
                    Scheme::poly(
                        vec![a.clone(), b.clone()],
                        Ty::fun(Ty::Var(a.clone()), Ty::fun(map_kv.clone(), map_kv)),
                    )
                }
                "Data.Map.findWithDefault" => {
                    // findWithDefault :: Ord k => v -> k -> Map k v -> v
                    let map_con = TyCon::new(
                        Symbol::intern("Map"),
                        Kind::Arrow(
                            Box::new(Kind::Star),
                            Box::new(Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star))),
                        ),
                    );
                    let map_kv = Ty::App(
                        Box::new(Ty::App(
                            Box::new(Ty::Con(map_con)),
                            Box::new(Ty::Var(a.clone())),
                        )),
                        Box::new(Ty::Var(b.clone())),
                    );
                    Scheme::poly(
                        vec![a.clone(), b.clone()],
                        Ty::fun(
                            Ty::Var(b.clone()),
                            Ty::fun(Ty::Var(a.clone()), Ty::fun(map_kv, Ty::Var(b.clone()))),
                        ),
                    )
                }
                "Data.Map.insert" => {
                    // insert :: Ord k => k -> v -> Map k v -> Map k v
                    let map_con = TyCon::new(
                        Symbol::intern("Map"),
                        Kind::Arrow(
                            Box::new(Kind::Star),
                            Box::new(Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star))),
                        ),
                    );
                    let map_kv = Ty::App(
                        Box::new(Ty::App(
                            Box::new(Ty::Con(map_con)),
                            Box::new(Ty::Var(a.clone())),
                        )),
                        Box::new(Ty::Var(b.clone())),
                    );
                    Scheme::poly(
                        vec![a.clone(), b.clone()],
                        Ty::fun(
                            Ty::Var(a.clone()),
                            Ty::fun(Ty::Var(b.clone()), Ty::fun(map_kv.clone(), map_kv)),
                        ),
                    )
                }
                "Data.Map.insertWith" => {
                    // insertWith :: Ord k => (v -> v -> v) -> k -> v -> Map k v -> Map k v
                    let map_con = TyCon::new(
                        Symbol::intern("Map"),
                        Kind::Arrow(
                            Box::new(Kind::Star),
                            Box::new(Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star))),
                        ),
                    );
                    let map_kv = Ty::App(
                        Box::new(Ty::App(
                            Box::new(Ty::Con(map_con)),
                            Box::new(Ty::Var(a.clone())),
                        )),
                        Box::new(Ty::Var(b.clone())),
                    );
                    let merge_fn = Ty::fun(
                        Ty::Var(b.clone()),
                        Ty::fun(Ty::Var(b.clone()), Ty::Var(b.clone())),
                    );
                    Scheme::poly(
                        vec![a.clone(), b.clone()],
                        Ty::fun(
                            merge_fn,
                            Ty::fun(
                                Ty::Var(a.clone()),
                                Ty::fun(Ty::Var(b.clone()), Ty::fun(map_kv.clone(), map_kv)),
                            ),
                        ),
                    )
                }
                "Data.Map.adjust" => {
                    // adjust :: Ord k => (v -> v) -> k -> Map k v -> Map k v
                    let map_con = TyCon::new(
                        Symbol::intern("Map"),
                        Kind::Arrow(
                            Box::new(Kind::Star),
                            Box::new(Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star))),
                        ),
                    );
                    let map_kv = Ty::App(
                        Box::new(Ty::App(
                            Box::new(Ty::Con(map_con)),
                            Box::new(Ty::Var(a.clone())),
                        )),
                        Box::new(Ty::Var(b.clone())),
                    );
                    Scheme::poly(
                        vec![a.clone(), b.clone()],
                        Ty::fun(
                            Ty::fun(Ty::Var(b.clone()), Ty::Var(b.clone())),
                            Ty::fun(Ty::Var(a.clone()), Ty::fun(map_kv.clone(), map_kv)),
                        ),
                    )
                }
                "Data.Map.update" => {
                    // update :: Ord k => (v -> Maybe v) -> k -> Map k v -> Map k v
                    let map_con = TyCon::new(
                        Symbol::intern("Map"),
                        Kind::Arrow(
                            Box::new(Kind::Star),
                            Box::new(Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star))),
                        ),
                    );
                    let map_kv = Ty::App(
                        Box::new(Ty::App(
                            Box::new(Ty::Con(map_con)),
                            Box::new(Ty::Var(a.clone())),
                        )),
                        Box::new(Ty::Var(b.clone())),
                    );
                    Scheme::poly(
                        vec![a.clone(), b.clone()],
                        Ty::fun(
                            Ty::fun(
                                Ty::Var(b.clone()),
                                self.builtins.maybe_of(Ty::Var(b.clone())),
                            ),
                            Ty::fun(Ty::Var(a.clone()), Ty::fun(map_kv.clone(), map_kv)),
                        ),
                    )
                }
                // The second map's values are of any type:
                // difference, intersection :: Ord k => Map k a -> Map k b -> Map k a
                // intersectionWith :: Ord k => (a -> b -> c) -> Map k a -> Map k b -> Map k c
                "Data.Map.intersection" | "Data.Map.difference" | "Data.Map.intersectionWith" => {
                    let k = TyVar::new_star(0xFFFF_0003);
                    let c = TyVar::new_star(0xFFFF_0002);
                    let map_con = TyCon::new(
                        Symbol::intern("Map"),
                        Kind::Arrow(
                            Box::new(Kind::Star),
                            Box::new(Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star))),
                        ),
                    );
                    let map_of = |v: &TyVar| {
                        Ty::App(
                            Box::new(Ty::App(
                                Box::new(Ty::Con(map_con.clone())),
                                Box::new(Ty::Var(k.clone())),
                            )),
                            Box::new(Ty::Var(v.clone())),
                        )
                    };
                    let maps =
                        |result: &TyVar| Ty::fun(map_of(&a), Ty::fun(map_of(&b), map_of(result)));
                    if name == "Data.Map.intersectionWith" {
                        let merge = Ty::fun(
                            Ty::Var(a.clone()),
                            Ty::fun(Ty::Var(b.clone()), Ty::Var(c.clone())),
                        );
                        let ty = Ty::fun(merge, maps(&c));
                        Scheme::poly(vec![a.clone(), b.clone(), c, k], ty)
                    } else {
                        let ty = maps(&a);
                        Scheme::poly(vec![a.clone(), b.clone(), k], ty)
                    }
                }
                "Data.Map.union" => {
                    // union :: Ord k => Map k v -> Map k v -> Map k v
                    let map_con = TyCon::new(
                        Symbol::intern("Map"),
                        Kind::Arrow(
                            Box::new(Kind::Star),
                            Box::new(Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star))),
                        ),
                    );
                    let map_kv = Ty::App(
                        Box::new(Ty::App(
                            Box::new(Ty::Con(map_con)),
                            Box::new(Ty::Var(a.clone())),
                        )),
                        Box::new(Ty::Var(b.clone())),
                    );
                    Scheme::poly(
                        vec![a.clone(), b.clone()],
                        Ty::fun(map_kv.clone(), Ty::fun(map_kv.clone(), map_kv)),
                    )
                }
                "Data.Map.map" => {
                    // map :: (v -> w) -> Map k v -> Map k w
                    let k = a.clone();
                    let v = b.clone();
                    let w = TyVar::new_star(0xFFFF_0002);
                    let map_con = TyCon::new(
                        Symbol::intern("Map"),
                        Kind::Arrow(
                            Box::new(Kind::Star),
                            Box::new(Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star))),
                        ),
                    );
                    let map_kv = Ty::App(
                        Box::new(Ty::App(
                            Box::new(Ty::Con(map_con.clone())),
                            Box::new(Ty::Var(k.clone())),
                        )),
                        Box::new(Ty::Var(v.clone())),
                    );
                    let map_kw = Ty::App(
                        Box::new(Ty::App(
                            Box::new(Ty::Con(map_con)),
                            Box::new(Ty::Var(k.clone())),
                        )),
                        Box::new(Ty::Var(w.clone())),
                    );
                    let fun_vw = Ty::fun(Ty::Var(v.clone()), Ty::Var(w.clone()));
                    Scheme::poly(vec![k, v, w], Ty::fun(fun_vw, Ty::fun(map_kv, map_kw)))
                }
                "Data.Map.filter" => {
                    // filter :: (v -> Bool) -> Map k v -> Map k v
                    let k = a.clone();
                    let v = b.clone();
                    let map_con = TyCon::new(
                        Symbol::intern("Map"),
                        Kind::Arrow(
                            Box::new(Kind::Star),
                            Box::new(Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star))),
                        ),
                    );
                    let map_kv = Ty::App(
                        Box::new(Ty::App(
                            Box::new(Ty::Con(map_con)),
                            Box::new(Ty::Var(k.clone())),
                        )),
                        Box::new(Ty::Var(v.clone())),
                    );
                    Scheme::poly(
                        vec![k, v],
                        Ty::fun(
                            Ty::fun(Ty::Var(b.clone()), self.builtins.bool_ty.clone()),
                            Ty::fun(map_kv.clone(), map_kv),
                        ),
                    )
                }
                "Data.Map.toList"
                | "Data.Map.toAscList"
                | "Data.Map.toDescList"
                | "Data.Map.assocs" => {
                    // toList :: Map k v -> [(k, v)]
                    let k = a.clone();
                    let v = b.clone();
                    let map_con = TyCon::new(
                        Symbol::intern("Map"),
                        Kind::Arrow(
                            Box::new(Kind::Star),
                            Box::new(Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star))),
                        ),
                    );
                    let map_kv = Ty::App(
                        Box::new(Ty::App(
                            Box::new(Ty::Con(map_con)),
                            Box::new(Ty::Var(k.clone())),
                        )),
                        Box::new(Ty::Var(v.clone())),
                    );
                    let pair = Ty::Tuple(vec![Ty::Var(k.clone()), Ty::Var(v.clone())]);
                    Scheme::poly(vec![k, v], Ty::fun(map_kv, Ty::List(Box::new(pair))))
                }
                "Data.Map.keys" => {
                    // keys :: Map k v -> [k]
                    let k = a.clone();
                    let v = b.clone();
                    let map_con = TyCon::new(
                        Symbol::intern("Map"),
                        Kind::Arrow(
                            Box::new(Kind::Star),
                            Box::new(Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star))),
                        ),
                    );
                    let map_kv = Ty::App(
                        Box::new(Ty::App(
                            Box::new(Ty::Con(map_con)),
                            Box::new(Ty::Var(k.clone())),
                        )),
                        Box::new(Ty::Var(v.clone())),
                    );
                    Scheme::poly(
                        vec![k, v],
                        Ty::fun(map_kv, Ty::List(Box::new(Ty::Var(a.clone())))),
                    )
                }
                "Data.Map.elems" => {
                    // elems :: Map k v -> [v]
                    let k = a.clone();
                    let v = b.clone();
                    let map_con = TyCon::new(
                        Symbol::intern("Map"),
                        Kind::Arrow(
                            Box::new(Kind::Star),
                            Box::new(Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star))),
                        ),
                    );
                    let map_kv = Ty::App(
                        Box::new(Ty::App(
                            Box::new(Ty::Con(map_con)),
                            Box::new(Ty::Var(k.clone())),
                        )),
                        Box::new(Ty::Var(v.clone())),
                    );
                    Scheme::poly(
                        vec![k, v],
                        Ty::fun(map_kv, Ty::List(Box::new(Ty::Var(b.clone())))),
                    )
                }
                "Data.Map.fromList" | "Data.Map.fromAscList" | "Data.Map.fromDistinctAscList" => {
                    // fromList :: Ord k => [(k, v)] -> Map k v
                    let k = a.clone();
                    let v = b.clone();
                    let map_con = TyCon::new(
                        Symbol::intern("Map"),
                        Kind::Arrow(
                            Box::new(Kind::Star),
                            Box::new(Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star))),
                        ),
                    );
                    let map_kv = Ty::App(
                        Box::new(Ty::App(
                            Box::new(Ty::Con(map_con)),
                            Box::new(Ty::Var(k.clone())),
                        )),
                        Box::new(Ty::Var(v.clone())),
                    );
                    let pair = Ty::Tuple(vec![Ty::Var(k.clone()), Ty::Var(v.clone())]);
                    Scheme::poly(vec![k, v], Ty::fun(Ty::List(Box::new(pair)), map_kv))
                }
                "Data.Map.foldMapWithKey" => {
                    // foldMapWithKey :: Monoid m => (k -> v -> m) -> Map k v -> m
                    let k = a.clone();
                    let v = b.clone();
                    let m = TyVar::new_star(0xFFFF_0003);
                    let map_con = TyCon::new(
                        Symbol::intern("Map"),
                        Kind::Arrow(
                            Box::new(Kind::Star),
                            Box::new(Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star))),
                        ),
                    );
                    let map_kv = Ty::App(
                        Box::new(Ty::App(
                            Box::new(Ty::Con(map_con)),
                            Box::new(Ty::Var(k.clone())),
                        )),
                        Box::new(Ty::Var(v.clone())),
                    );
                    // (k -> v -> m) -> Map k v -> m
                    let f = Ty::fun(
                        Ty::Var(k.clone()),
                        Ty::fun(Ty::Var(v.clone()), Ty::Var(m.clone())),
                    );
                    Scheme::poly(
                        vec![k, v, m.clone()],
                        Ty::fun(f, Ty::fun(map_kv, Ty::Var(m))),
                    )
                }
                "Data.Map.fromListWith" => {
                    // fromListWith :: Ord k => (v -> v -> v) -> [(k, v)] -> Map k v
                    let k = a.clone();
                    let v = b.clone();
                    let map_con = TyCon::new(
                        Symbol::intern("Map"),
                        Kind::Arrow(
                            Box::new(Kind::Star),
                            Box::new(Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star))),
                        ),
                    );
                    let map_kv = Ty::App(
                        Box::new(Ty::App(
                            Box::new(Ty::Con(map_con)),
                            Box::new(Ty::Var(k.clone())),
                        )),
                        Box::new(Ty::Var(v.clone())),
                    );
                    let pair = Ty::Tuple(vec![Ty::Var(k.clone()), Ty::Var(v.clone())]);
                    let merge_fn = Ty::fun(
                        Ty::Var(v.clone()),
                        Ty::fun(Ty::Var(v.clone()), Ty::Var(v.clone())),
                    );
                    Scheme::poly(
                        vec![k, v],
                        Ty::fun(merge_fn, Ty::fun(Ty::List(Box::new(pair)), map_kv)),
                    )
                }
                "Data.Map.foldr" | "Data.Map.foldr'" => {
                    // foldr :: (v -> b -> b) -> b -> Map k v -> b
                    let map_con = TyCon::new(
                        Symbol::intern("Map"),
                        Kind::Arrow(
                            Box::new(Kind::Star),
                            Box::new(Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star))),
                        ),
                    );
                    let c = TyVar::new_star(0xFFFF_0003);
                    let map_kv = Ty::App(
                        Box::new(Ty::App(
                            Box::new(Ty::Con(map_con)),
                            Box::new(Ty::Var(c.clone())),
                        )),
                        Box::new(Ty::Var(a.clone())),
                    );
                    Scheme::poly(
                        vec![a.clone(), b.clone(), c],
                        Ty::fun(
                            Ty::fun(
                                Ty::Var(a.clone()),
                                Ty::fun(Ty::Var(b.clone()), Ty::Var(b.clone())),
                            ),
                            Ty::fun(Ty::Var(b.clone()), Ty::fun(map_kv, Ty::Var(b.clone()))),
                        ),
                    )
                }
                "Data.Map.foldl" | "Data.Map.foldl'" => {
                    // foldl :: (b -> v -> b) -> b -> Map k v -> b
                    let map_con = TyCon::new(
                        Symbol::intern("Map"),
                        Kind::Arrow(
                            Box::new(Kind::Star),
                            Box::new(Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star))),
                        ),
                    );
                    let c = TyVar::new_star(0xFFFF_0003);
                    let map_kv = Ty::App(
                        Box::new(Ty::App(
                            Box::new(Ty::Con(map_con)),
                            Box::new(Ty::Var(c.clone())),
                        )),
                        Box::new(Ty::Var(a.clone())),
                    );
                    Scheme::poly(
                        vec![a.clone(), b.clone(), c],
                        Ty::fun(
                            Ty::fun(
                                Ty::Var(b.clone()),
                                Ty::fun(Ty::Var(a.clone()), Ty::Var(b.clone())),
                            ),
                            Ty::fun(Ty::Var(b.clone()), Ty::fun(map_kv, Ty::Var(b.clone()))),
                        ),
                    )
                }
                // The `Data.Map` functions hir-to-core writes over the
                // map builtins (`list_library::lower_map_library_fn`); `a` is the
                // key, `b` the value.
                "Data.Map.lookupMin"
                | "Data.Map.lookupMax"
                | "Data.Map.findMin"
                | "Data.Map.findMax"
                | "Data.Map.deleteMin"
                | "Data.Map.deleteMax"
                | "Data.Map.minViewWithKey"
                | "Data.Map.maxViewWithKey"
                | "Data.Map.minView"
                | "Data.Map.maxView"
                | "Data.Map.partition"
                | "Data.Map.elemAt"
                | "Data.Map.restrictKeys"
                | "Data.Map.withoutKeys"
                | "Data.Map.unionsWith"
                | "Data.Map.lookupLT"
                | "Data.Map.lookupGT"
                | "Data.Map.lookupLE"
                | "Data.Map.lookupGE" => {
                    let star_to = |n: usize| {
                        (0..n).fold(Kind::Star, |k, _| {
                            Kind::Arrow(Box::new(Kind::Star), Box::new(k))
                        })
                    };
                    let map_kv = Ty::App(
                        Box::new(Ty::App(
                            Box::new(Ty::Con(TyCon::new(Symbol::intern("Map"), star_to(2)))),
                            Box::new(Ty::Var(a.clone())),
                        )),
                        Box::new(Ty::Var(b.clone())),
                    );
                    let key = Ty::Var(a.clone());
                    let val = Ty::Var(b.clone());
                    let pair = Ty::Tuple(vec![key.clone(), val.clone()]);
                    let bool_ty = self.builtins.bool_ty.clone();
                    let base = name.strip_prefix("Data.Map.").unwrap_or(name);
                    let ty = match base {
                        "lookupMin" | "lookupMax" => {
                            Ty::fun(map_kv.clone(), self.builtins.maybe_of(pair))
                        }
                        "findMin" | "findMax" => Ty::fun(map_kv.clone(), pair),
                        "deleteMin" | "deleteMax" => Ty::fun(map_kv.clone(), map_kv.clone()),
                        "minViewWithKey" | "maxViewWithKey" => Ty::fun(
                            map_kv.clone(),
                            self.builtins
                                .maybe_of(Ty::Tuple(vec![pair, map_kv.clone()])),
                        ),
                        "minView" | "maxView" => Ty::fun(
                            map_kv.clone(),
                            self.builtins
                                .maybe_of(Ty::Tuple(vec![val.clone(), map_kv.clone()])),
                        ),
                        "partition" => Ty::fun(
                            Ty::fun(val.clone(), bool_ty),
                            Ty::fun(
                                map_kv.clone(),
                                Ty::Tuple(vec![map_kv.clone(), map_kv.clone()]),
                            ),
                        ),
                        "elemAt" => {
                            Ty::fun(self.builtins.int_ty.clone(), Ty::fun(map_kv.clone(), pair))
                        }
                        "restrictKeys" | "withoutKeys" => {
                            let set_k = Ty::App(
                                Box::new(Ty::Con(TyCon::new(Symbol::intern("Set"), star_to(1)))),
                                Box::new(key.clone()),
                            );
                            Ty::fun(map_kv.clone(), Ty::fun(set_k, map_kv.clone()))
                        }
                        "unionsWith" => Ty::fun(
                            Ty::fun(val.clone(), Ty::fun(val.clone(), val.clone())),
                            Ty::fun(Ty::List(Box::new(map_kv.clone())), map_kv.clone()),
                        ),
                        // lookupLT and friends :: k -> Map k v -> Maybe (k, v)
                        _ => Ty::fun(
                            key.clone(),
                            Ty::fun(map_kv.clone(), self.builtins.maybe_of(pair)),
                        ),
                    };
                    Scheme::poly(vec![a.clone(), b.clone()], ty)
                }
                // The rest of the `Data.Map` API hir-to-core writes over the
                // entry list (`list_library::more_map_fns`), and three the
                // backend has whose scheme was a permissive `a -> b` (their
                // results printed as addresses). `a` is the key, `b` the value.
                "Data.Map.split"
                | "Data.Map.splitLookup"
                | "Data.Map.insertWithKey"
                | "Data.Map.insertLookupWithKey"
                | "Data.Map.adjustWithKey"
                | "Data.Map.updateLookupWithKey"
                | "Data.Map.mapKeysWith"
                | "Data.Map.mapKeys"
                | "Data.Map.unionWithKey"
                | "Data.Map.mapAccum"
                | "Data.Map.mapAccumWithKey"
                | "Data.Map.lookupIndex"
                | "Data.Map.findIndex"
                | "Data.Map.take"
                | "Data.Map.drop"
                | "Data.Map.splitAt"
                | "Data.Map.deleteAt"
                | "Data.Map.fromSet"
                | "Data.Map.fromListWithKey"
                | "Data.Map.partitionWithKey"
                | "Data.Map.mapEither"
                | "Data.Map.spanAntitone"
                | "Data.Map.takeWhileAntitone"
                | "Data.Map.dropWhileAntitone"
                | "Data.Map.differenceWith"
                | "Data.Map.keysSet"
                | "Data.Map.mapMaybeWithKey" => {
                    let star2 = Kind::Arrow(
                        Box::new(Kind::Star),
                        Box::new(Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star))),
                    );
                    let map_of = |k: Ty, v: Ty| {
                        Ty::App(
                            Box::new(Ty::App(
                                Box::new(Ty::Con(TyCon::new(Symbol::intern("Map"), star2.clone()))),
                                Box::new(k),
                            )),
                            Box::new(v),
                        )
                    };
                    let c = TyVar::new_star(0xFFFF_0A01);
                    let d = TyVar::new_star(0xFFFF_0A02);
                    let (k, v, w, x) = (
                        Ty::Var(a.clone()),
                        Ty::Var(b.clone()),
                        Ty::Var(c.clone()),
                        Ty::Var(d.clone()),
                    );
                    let m = map_of(k.clone(), v.clone());
                    let int = self.builtins.int_ty.clone();
                    let bool_ty = self.builtins.bool_ty.clone();
                    let maybe = |t: Ty| self.builtins.maybe_of(t);
                    let pair = |l: Ty, r: Ty| Ty::Tuple(vec![l, r]);
                    let f = Ty::fun;
                    let set_k = Ty::App(
                        Box::new(Ty::Con(TyCon::new(
                            Symbol::intern("Set"),
                            Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star)),
                        ))),
                        Box::new(k.clone()),
                    );
                    let either = |l: Ty, r: Ty| {
                        Ty::App(
                            Box::new(Ty::App(
                                Box::new(Ty::Con(TyCon::new(
                                    Symbol::intern("Either"),
                                    star2.clone(),
                                ))),
                                Box::new(l),
                            )),
                            Box::new(r),
                        )
                    };
                    let combine = f(k.clone(), f(v.clone(), f(v.clone(), v.clone())));
                    let ty = match &name["Data.Map.".len()..] {
                        "split" => f(k.clone(), f(m.clone(), pair(m.clone(), m.clone()))),
                        "splitLookup" => f(
                            k.clone(),
                            f(
                                m.clone(),
                                Ty::Tuple(vec![m.clone(), maybe(v.clone()), m.clone()]),
                            ),
                        ),
                        "insertWithKey" => {
                            f(combine, f(k.clone(), f(v.clone(), f(m.clone(), m.clone()))))
                        }
                        "insertLookupWithKey" => f(
                            combine,
                            f(
                                k.clone(),
                                f(v.clone(), f(m.clone(), pair(maybe(v.clone()), m.clone()))),
                            ),
                        ),
                        "adjustWithKey" => f(
                            f(k.clone(), f(v.clone(), v.clone())),
                            f(k.clone(), f(m.clone(), m.clone())),
                        ),
                        "updateLookupWithKey" => f(
                            f(k.clone(), f(v.clone(), maybe(v.clone()))),
                            f(k.clone(), f(m.clone(), pair(maybe(v.clone()), m.clone()))),
                        ),
                        "mapKeys" => f(
                            f(k.clone(), w.clone()),
                            f(m.clone(), map_of(w.clone(), v.clone())),
                        ),
                        "unionWithKey" => f(
                            f(k.clone(), f(v.clone(), f(v.clone(), v.clone()))),
                            f(m.clone(), f(m.clone(), m.clone())),
                        ),
                        "mapKeysWith" => f(
                            f(v.clone(), f(v.clone(), v.clone())),
                            f(
                                f(k.clone(), w.clone()),
                                f(m.clone(), map_of(w.clone(), v.clone())),
                            ),
                        ),
                        "mapAccum" => f(
                            f(w.clone(), f(v.clone(), pair(w.clone(), x.clone()))),
                            f(
                                w.clone(),
                                f(m.clone(), pair(w.clone(), map_of(k.clone(), x.clone()))),
                            ),
                        ),
                        "mapAccumWithKey" => f(
                            f(
                                w.clone(),
                                f(k.clone(), f(v.clone(), pair(w.clone(), x.clone()))),
                            ),
                            f(
                                w.clone(),
                                f(m.clone(), pair(w.clone(), map_of(k.clone(), x.clone()))),
                            ),
                        ),
                        "lookupIndex" => f(k.clone(), f(m.clone(), maybe(int.clone()))),
                        "findIndex" => f(k.clone(), f(m.clone(), int.clone())),
                        "take" | "drop" | "deleteAt" => f(int.clone(), f(m.clone(), m.clone())),
                        "splitAt" => f(int.clone(), f(m.clone(), pair(m.clone(), m.clone()))),
                        "fromSet" => f(f(k.clone(), v.clone()), f(set_k.clone(), m.clone())),
                        "fromListWithKey" => f(
                            combine,
                            f(Ty::List(Box::new(pair(k.clone(), v.clone()))), m.clone()),
                        ),
                        "partitionWithKey" => f(
                            f(k.clone(), f(v.clone(), bool_ty.clone())),
                            f(m.clone(), pair(m.clone(), m.clone())),
                        ),
                        "mapEither" => f(
                            f(v.clone(), either(w.clone(), x.clone())),
                            f(
                                m.clone(),
                                pair(map_of(k.clone(), w.clone()), map_of(k.clone(), x.clone())),
                            ),
                        ),
                        "spanAntitone" => f(
                            f(k.clone(), bool_ty.clone()),
                            f(m.clone(), pair(m.clone(), m.clone())),
                        ),
                        "takeWhileAntitone" | "dropWhileAntitone" => {
                            f(f(k.clone(), bool_ty.clone()), f(m.clone(), m.clone()))
                        }
                        "differenceWith" => f(
                            f(v.clone(), f(w.clone(), maybe(v.clone()))),
                            f(m.clone(), f(map_of(k.clone(), w.clone()), m.clone())),
                        ),
                        "keysSet" => f(m.clone(), set_k),
                        // mapMaybeWithKey
                        _ => f(
                            f(k.clone(), f(v.clone(), maybe(w.clone()))),
                            f(m.clone(), map_of(k.clone(), w.clone())),
                        ),
                    };
                    Scheme::poly(vec![a.clone(), b.clone(), c, d], ty)
                }
                "Data.Map.alter" => {
                    // alter :: Ord k => (Maybe v -> Maybe v) -> k -> Map k v -> Map k v
                    let map_con = TyCon::new(
                        Symbol::intern("Map"),
                        Kind::Arrow(
                            Box::new(Kind::Star),
                            Box::new(Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star))),
                        ),
                    );
                    let map_kv = Ty::App(
                        Box::new(Ty::App(
                            Box::new(Ty::Con(map_con)),
                            Box::new(Ty::Var(a.clone())),
                        )),
                        Box::new(Ty::Var(b.clone())),
                    );
                    let maybe_b = self.builtins.maybe_of(Ty::Var(b.clone()));
                    Scheme::poly(
                        vec![a.clone(), b.clone()],
                        Ty::fun(
                            Ty::fun(maybe_b.clone(), maybe_b),
                            Ty::fun(Ty::Var(a.clone()), Ty::fun(map_kv.clone(), map_kv)),
                        ),
                    )
                }
                "Data.Map.unionWith" => {
                    // unionWith :: Ord k => (v -> v -> v) -> Map k v -> Map k v -> Map k v
                    let map_con = TyCon::new(
                        Symbol::intern("Map"),
                        Kind::Arrow(
                            Box::new(Kind::Star),
                            Box::new(Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star))),
                        ),
                    );
                    let map_kv = Ty::App(
                        Box::new(Ty::App(
                            Box::new(Ty::Con(map_con)),
                            Box::new(Ty::Var(a.clone())),
                        )),
                        Box::new(Ty::Var(b.clone())),
                    );
                    let merge_fn = Ty::fun(
                        Ty::Var(b.clone()),
                        Ty::fun(Ty::Var(b.clone()), Ty::Var(b.clone())),
                    );
                    Scheme::poly(
                        vec![a.clone(), b.clone()],
                        Ty::fun(
                            merge_fn,
                            Ty::fun(map_kv.clone(), Ty::fun(map_kv.clone(), map_kv)),
                        ),
                    )
                }
                "Data.Map.unions" => {
                    // unions :: Ord k => [Map k v] -> Map k v
                    let map_con = TyCon::new(
                        Symbol::intern("Map"),
                        Kind::Arrow(
                            Box::new(Kind::Star),
                            Box::new(Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star))),
                        ),
                    );
                    let map_kv = Ty::App(
                        Box::new(Ty::App(
                            Box::new(Ty::Con(map_con)),
                            Box::new(Ty::Var(a.clone())),
                        )),
                        Box::new(Ty::Var(b.clone())),
                    );
                    Scheme::poly(
                        vec![a.clone(), b.clone()],
                        Ty::fun(Ty::List(Box::new(map_kv.clone())), map_kv),
                    )
                }
                "Data.Map.mapMaybe" => {
                    // mapMaybe :: (v -> Maybe w) -> Map k v -> Map k w
                    let map_con = TyCon::new(
                        Symbol::intern("Map"),
                        Kind::Arrow(
                            Box::new(Kind::Star),
                            Box::new(Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star))),
                        ),
                    );
                    let c = TyVar::new_star(0xFFFF_0003);
                    let map_ka = Ty::App(
                        Box::new(Ty::App(
                            Box::new(Ty::Con(map_con.clone())),
                            Box::new(Ty::Var(c.clone())),
                        )),
                        Box::new(Ty::Var(a.clone())),
                    );
                    let map_kb = Ty::App(
                        Box::new(Ty::App(
                            Box::new(Ty::Con(map_con)),
                            Box::new(Ty::Var(c.clone())),
                        )),
                        Box::new(Ty::Var(b.clone())),
                    );
                    Scheme::poly(
                        vec![a.clone(), b.clone(), c],
                        Ty::fun(
                            Ty::fun(
                                Ty::Var(a.clone()),
                                self.builtins.maybe_of(Ty::Var(b.clone())),
                            ),
                            Ty::fun(map_ka, map_kb),
                        ),
                    )
                }
                // The key-aware traversals, at their real types. Permissive
                // (`a -> b`), `M.foldrWithKey (\k v acc -> k ++ show v ++
                // acc) "" m` had no result type and printed an address.
                "Data.Map.foldrWithKey"
                | "Data.Map.foldlWithKey"
                | "Data.Map.mapWithKey"
                | "Data.Map.filterWithKey" => {
                    let map_con = TyCon::new(
                        Symbol::intern("Map"),
                        Kind::Arrow(
                            Box::new(Kind::Star),
                            Box::new(Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star))),
                        ),
                    );
                    let k = TyVar::new_star(0xFFFF_0003);
                    let v = a.clone();
                    let r = b.clone();
                    let map_of = |key: &TyVar, val: Ty| {
                        Ty::App(
                            Box::new(Ty::App(
                                Box::new(Ty::Con(map_con.clone())),
                                Box::new(Ty::Var(key.clone())),
                            )),
                            Box::new(val),
                        )
                    };
                    let (kt, vt, rt) = (Ty::Var(k.clone()), Ty::Var(v.clone()), Ty::Var(r.clone()));
                    let body = match name {
                        // (k -> v -> b -> b) -> b -> Map k v -> b
                        "Data.Map.foldrWithKey" => Ty::fun(
                            Ty::fun(
                                kt.clone(),
                                Ty::fun(vt.clone(), Ty::fun(rt.clone(), rt.clone())),
                            ),
                            Ty::fun(rt.clone(), Ty::fun(map_of(&k, vt), rt)),
                        ),
                        // (b -> k -> v -> b) -> b -> Map k v -> b
                        "Data.Map.foldlWithKey" => Ty::fun(
                            Ty::fun(
                                rt.clone(),
                                Ty::fun(kt.clone(), Ty::fun(vt.clone(), rt.clone())),
                            ),
                            Ty::fun(rt.clone(), Ty::fun(map_of(&k, vt), rt)),
                        ),
                        // (k -> v -> w) -> Map k v -> Map k w
                        "Data.Map.mapWithKey" => Ty::fun(
                            Ty::fun(kt.clone(), Ty::fun(vt.clone(), rt.clone())),
                            Ty::fun(map_of(&k, vt), map_of(&k, rt)),
                        ),
                        // (k -> v -> Bool) -> Map k v -> Map k v
                        _ => Ty::fun(
                            Ty::fun(kt, Ty::fun(vt.clone(), self.builtins.bool_ty.clone())),
                            Ty::fun(map_of(&k, vt.clone()), map_of(&k, vt)),
                        ),
                    };
                    Scheme::poly(vec![v, r, k], body)
                }
                // The `Data.Set` functions hir-to-core writes over the element
                // list (`list_library::lower_set_library_fn`).
                "Data.Set.split"
                | "Data.Set.splitMember"
                | "Data.Set.minView"
                | "Data.Set.maxView"
                | "Data.Set.elemAt"
                | "Data.Set.findIndex"
                | "Data.Set.lookupIndex"
                | "Data.Set.take"
                | "Data.Set.drop"
                | "Data.Set.splitAt"
                | "Data.Set.deleteAt"
                | "Data.Set.lookupLT"
                | "Data.Set.lookupGT"
                | "Data.Set.lookupLE"
                | "Data.Set.lookupGE"
                | "Data.Set.disjoint"
                | "Data.Set.cartesianProduct"
                | "Data.Set.mapMonotonic"
                | "Data.Set.takeWhileAntitone"
                | "Data.Set.dropWhileAntitone"
                | "Data.Set.spanAntitone" => {
                    let e = Ty::Var(a.clone());
                    let e2 = Ty::Var(b.clone());
                    let st = set_of(e.clone());
                    let int = self.builtins.int_ty.clone();
                    let bool_ty = self.builtins.bool_ty.clone();
                    let f = Ty::fun;
                    let pair = |l: Ty, r: Ty| Ty::Tuple(vec![l, r]);
                    let ty = match &name["Data.Set.".len()..] {
                        "split" => f(e.clone(), f(st.clone(), pair(st.clone(), st.clone()))),
                        "splitMember" => f(
                            e.clone(),
                            f(
                                st.clone(),
                                Ty::Tuple(vec![st.clone(), bool_ty.clone(), st.clone()]),
                            ),
                        ),
                        "minView" | "maxView" => f(
                            st.clone(),
                            self.builtins.maybe_of(pair(e.clone(), st.clone())),
                        ),
                        "elemAt" => f(int.clone(), f(st.clone(), e.clone())),
                        "findIndex" => f(e.clone(), f(st.clone(), int.clone())),
                        "lookupIndex" => f(
                            e.clone(),
                            f(st.clone(), self.builtins.maybe_of(int.clone())),
                        ),
                        "take" | "drop" | "deleteAt" => f(int.clone(), f(st.clone(), st.clone())),
                        "splitAt" => f(int.clone(), f(st.clone(), pair(st.clone(), st.clone()))),
                        "lookupLT" | "lookupGT" | "lookupLE" | "lookupGE" => {
                            f(e.clone(), f(st.clone(), self.builtins.maybe_of(e.clone())))
                        }
                        "disjoint" => f(st.clone(), f(st.clone(), bool_ty.clone())),
                        "cartesianProduct" => f(
                            st.clone(),
                            f(set_of(e2.clone()), set_of(pair(e.clone(), e2.clone()))),
                        ),
                        "mapMonotonic" => {
                            f(f(e.clone(), e2.clone()), f(st.clone(), set_of(e2.clone())))
                        }
                        "spanAntitone" => f(
                            f(e.clone(), bool_ty.clone()),
                            f(st.clone(), pair(st.clone(), st.clone())),
                        ),
                        // takeWhileAntitone, dropWhileAntitone
                        _ => f(f(e.clone(), bool_ty.clone()), f(st.clone(), st.clone())),
                    };
                    Scheme::poly(vec![a.clone(), b.clone()], ty)
                }
                // Data.Set operations
                "Data.Set.empty" => Scheme::poly(vec![a.clone()], set_of(Ty::Var(a.clone()))),
                "Data.Set.fromList" => {
                    // fromList :: Ord a => [a] -> Set a
                    let set_con = TyCon::new(
                        Symbol::intern("Set"),
                        Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star)),
                    );
                    let set_a = Ty::App(Box::new(Ty::Con(set_con)), Box::new(Ty::Var(a.clone())));
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(Ty::List(Box::new(Ty::Var(a.clone()))), set_a),
                    )
                }
                "Data.Set.toList"
                | "Data.Set.toAscList"
                | "Data.Set.toDescList"
                | "Data.Set.elems" => {
                    // toList :: Set a -> [a]
                    let set_con = TyCon::new(
                        Symbol::intern("Set"),
                        Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star)),
                    );
                    let set_a = Ty::App(Box::new(Ty::Con(set_con)), Box::new(Ty::Var(a.clone())));
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(set_a, Ty::List(Box::new(Ty::Var(a.clone())))),
                    )
                }
                "Data.Set.singleton" => {
                    // singleton :: a -> Set a
                    let set_con = TyCon::new(
                        Symbol::intern("Set"),
                        Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star)),
                    );
                    let set_a = Ty::App(Box::new(Ty::Con(set_con)), Box::new(Ty::Var(a.clone())));
                    Scheme::poly(vec![a.clone()], Ty::fun(Ty::Var(a.clone()), set_a))
                }
                "Data.Set.findMin" | "Data.Set.findMax" => {
                    // findMin/findMax :: Set a -> a
                    let set_con = TyCon::new(
                        Symbol::intern("Set"),
                        Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star)),
                    );
                    let set_a = Ty::App(Box::new(Ty::Con(set_con)), Box::new(Ty::Var(a.clone())));
                    Scheme::poly(vec![a.clone()], Ty::fun(set_a, Ty::Var(a.clone())))
                }
                "Data.Set.lookupMin" | "Data.Set.lookupMax" => {
                    // lookupMin/lookupMax :: Set a -> Maybe a
                    let set_con = TyCon::new(
                        Symbol::intern("Set"),
                        Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star)),
                    );
                    let set_a = Ty::App(Box::new(Ty::Con(set_con)), Box::new(Ty::Var(a.clone())));
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(set_a, self.builtins.maybe_of(Ty::Var(a.clone()))),
                    )
                }
                "Data.Set.unions" => {
                    // unions :: Ord a => [Set a] -> Set a
                    let set_con = TyCon::new(
                        Symbol::intern("Set"),
                        Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star)),
                    );
                    let set_a = Ty::App(Box::new(Ty::Con(set_con)), Box::new(Ty::Var(a.clone())));
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(Ty::List(Box::new(set_a.clone())), set_a),
                    )
                }
                "Data.Set.null" => {
                    let set_a = Ty::App(
                        Box::new(Ty::Con(TyCon::new(
                            Symbol::intern("Set"),
                            Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star)),
                        ))),
                        Box::new(Ty::Var(a.clone())),
                    );
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(set_a, self.builtins.bool_ty.clone()),
                    )
                }
                "Data.Set.size" | "Data.Set.length" => {
                    let set_a = Ty::App(
                        Box::new(Ty::Con(TyCon::new(
                            Symbol::intern("Set"),
                            Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star)),
                        ))),
                        Box::new(Ty::Var(a.clone())),
                    );
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(set_a, self.builtins.int_ty.clone()),
                    )
                }
                "Data.Set.member" | "Data.Set.notMember" => {
                    let set_a = Ty::App(
                        Box::new(Ty::Con(TyCon::new(
                            Symbol::intern("Set"),
                            Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star)),
                        ))),
                        Box::new(Ty::Var(a.clone())),
                    );
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(
                            Ty::Var(a.clone()),
                            Ty::fun(set_a, self.builtins.bool_ty.clone()),
                        ),
                    )
                }
                // These were permissive (`insert :: a -> b -> b`, `map ::
                // (a -> b) -> a -> b`): with the set standing where the
                // element should, `S.map (+ 1) s` asked for `Num (Set Int)`.
                "Data.Set.insert" | "Data.Set.delete" => {
                    let set_a = set_of(Ty::Var(a.clone()));
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(Ty::Var(a.clone()), Ty::fun(set_a.clone(), set_a)),
                    )
                }
                "Data.Set.union" | "Data.Set.intersection" | "Data.Set.difference" => {
                    let set_a = set_of(Ty::Var(a.clone()));
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(set_a.clone(), Ty::fun(set_a.clone(), set_a)),
                    )
                }
                "Data.Set.isSubsetOf" | "Data.Set.isProperSubsetOf" => {
                    let set_a = set_of(Ty::Var(a.clone()));
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(set_a.clone(), Ty::fun(set_a, self.builtins.bool_ty.clone())),
                    )
                }
                "Data.Set.deleteMin" | "Data.Set.deleteMax" => {
                    let set_a = set_of(Ty::Var(a.clone()));
                    Scheme::poly(vec![a.clone()], Ty::fun(set_a.clone(), set_a))
                }
                "Data.Set.map" => Scheme::poly(
                    vec![a.clone(), b.clone()],
                    Ty::fun(
                        Ty::fun(Ty::Var(a.clone()), Ty::Var(b.clone())),
                        Ty::fun(set_of(Ty::Var(a.clone())), set_of(Ty::Var(b.clone()))),
                    ),
                ),
                "Data.Set.filter" => {
                    let set_a = Ty::App(
                        Box::new(Ty::Con(TyCon::new(
                            Symbol::intern("Set"),
                            Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star)),
                        ))),
                        Box::new(Ty::Var(a.clone())),
                    );
                    // filter :: (a -> Bool) -> Set a -> Set a
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(
                            Ty::fun(Ty::Var(a.clone()), self.builtins.bool_ty.clone()),
                            Ty::fun(set_a.clone(), set_a),
                        ),
                    )
                }
                "Data.Set.partition" => {
                    let set_a = Ty::App(
                        Box::new(Ty::Con(TyCon::new(
                            Symbol::intern("Set"),
                            Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star)),
                        ))),
                        Box::new(Ty::Var(a.clone())),
                    );
                    // partition :: (a -> Bool) -> Set a -> (Set a, Set a)
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(
                            Ty::fun(Ty::Var(a.clone()), self.builtins.bool_ty.clone()),
                            Ty::fun(set_a.clone(), Ty::Tuple(vec![set_a.clone(), set_a])),
                        ),
                    )
                }
                // foldl :: (b -> a -> b) -> b -> Set a -> b (it was given
                // foldr's type, and `Set.foldl' (flip (:)) []` failed to check).
                "Data.Set.foldl" | "Data.Set.foldl'" => {
                    let set_a = Ty::App(
                        Box::new(Ty::Con(TyCon::new(
                            Symbol::intern("Set"),
                            Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star)),
                        ))),
                        Box::new(Ty::Var(a.clone())),
                    );
                    Scheme::poly(
                        vec![a.clone(), b.clone()],
                        Ty::fun(
                            Ty::fun(
                                Ty::Var(b.clone()),
                                Ty::fun(Ty::Var(a.clone()), Ty::Var(b.clone())),
                            ),
                            Ty::fun(Ty::Var(b.clone()), Ty::fun(set_a, Ty::Var(b.clone()))),
                        ),
                    )
                }
                "Data.Set.foldr" | "Data.Set.foldr'" => {
                    let set_a = Ty::App(
                        Box::new(Ty::Con(TyCon::new(
                            Symbol::intern("Set"),
                            Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star)),
                        ))),
                        Box::new(Ty::Var(a.clone())),
                    );
                    // foldr :: (a -> b -> b) -> b -> Set a -> b
                    Scheme::poly(
                        vec![a.clone(), b.clone()],
                        Ty::fun(
                            Ty::fun(
                                Ty::Var(a.clone()),
                                Ty::fun(Ty::Var(b.clone()), Ty::Var(b.clone())),
                            ),
                            Ty::fun(Ty::Var(b.clone()), Ty::fun(set_a, Ty::Var(b.clone()))),
                        ),
                    )
                }

                // Data.IntMap operations, over a real `IntMap` constructor so
                // results such as `lookup`'s `Maybe a` reach codegen (#56).
                name if name.starts_with("Data.IntMap.") => {
                    let int = || self.builtins.int_ty.clone();
                    let im = |t: Ty| {
                        let con = TyCon::new(Symbol::intern("IntMap"), Kind::star_to_star());
                        Ty::App(Box::new(Ty::Con(con)), Box::new(t))
                    };
                    let va = || Ty::Var(a.clone());
                    let vb = || Ty::Var(b.clone());
                    let ab = vec![a.clone(), b.clone()];
                    let only_a = vec![a.clone()];
                    match &name["Data.IntMap.".len()..] {
                        "empty" => Scheme::poly(only_a, im(va())),
                        "singleton" => {
                            Scheme::poly(only_a, Ty::fun(int(), Ty::fun(va(), im(va()))))
                        }
                        "null" => {
                            Scheme::poly(only_a, Ty::fun(im(va()), self.builtins.bool_ty.clone()))
                        }
                        "size" => Scheme::poly(only_a, Ty::fun(im(va()), int())),
                        "member" => Scheme::poly(
                            only_a,
                            Ty::fun(int(), Ty::fun(im(va()), self.builtins.bool_ty.clone())),
                        ),
                        "lookup" => Scheme::poly(
                            only_a,
                            Ty::fun(int(), Ty::fun(im(va()), self.builtins.maybe_of(va()))),
                        ),
                        "!" => Scheme::poly(only_a, Ty::fun(im(va()), Ty::fun(int(), va()))),
                        "findWithDefault" => Scheme::poly(
                            only_a,
                            Ty::fun(va(), Ty::fun(int(), Ty::fun(im(va()), va()))),
                        ),
                        "insert" => Scheme::poly(
                            only_a,
                            Ty::fun(int(), Ty::fun(va(), Ty::fun(im(va()), im(va())))),
                        ),
                        "insertWith" => Scheme::poly(
                            only_a,
                            Ty::fun(
                                Ty::fun(va(), Ty::fun(va(), va())),
                                Ty::fun(int(), Ty::fun(va(), Ty::fun(im(va()), im(va())))),
                            ),
                        ),
                        "delete" => {
                            Scheme::poly(only_a, Ty::fun(int(), Ty::fun(im(va()), im(va()))))
                        }
                        "adjust" => Scheme::poly(
                            only_a,
                            Ty::fun(
                                Ty::fun(va(), va()),
                                Ty::fun(int(), Ty::fun(im(va()), im(va()))),
                            ),
                        ),
                        "union" => {
                            Scheme::poly(only_a, Ty::fun(im(va()), Ty::fun(im(va()), im(va()))))
                        }
                        "intersection" | "difference" => {
                            Scheme::poly(ab, Ty::fun(im(va()), Ty::fun(im(vb()), im(va()))))
                        }
                        "unionWith" => Scheme::poly(
                            only_a,
                            Ty::fun(
                                Ty::fun(va(), Ty::fun(va(), va())),
                                Ty::fun(im(va()), Ty::fun(im(va()), im(va()))),
                            ),
                        ),
                        "map" => Scheme::poly(
                            ab,
                            Ty::fun(Ty::fun(va(), vb()), Ty::fun(im(va()), im(vb()))),
                        ),
                        "mapWithKey" => Scheme::poly(
                            ab,
                            Ty::fun(
                                Ty::fun(int(), Ty::fun(va(), vb())),
                                Ty::fun(im(va()), im(vb())),
                            ),
                        ),
                        "filter" => Scheme::poly(
                            only_a,
                            Ty::fun(
                                Ty::fun(va(), self.builtins.bool_ty.clone()),
                                Ty::fun(im(va()), im(va())),
                            ),
                        ),
                        "foldr" => Scheme::poly(
                            ab,
                            Ty::fun(
                                Ty::fun(va(), Ty::fun(vb(), vb())),
                                Ty::fun(vb(), Ty::fun(im(va()), vb())),
                            ),
                        ),
                        "foldlWithKey" => Scheme::poly(
                            ab,
                            Ty::fun(
                                Ty::fun(va(), Ty::fun(int(), Ty::fun(vb(), va()))),
                                Ty::fun(va(), Ty::fun(im(vb()), va())),
                            ),
                        ),
                        "keys" => {
                            Scheme::poly(only_a, Ty::fun(im(va()), Ty::List(Box::new(int()))))
                        }
                        "elems" => {
                            Scheme::poly(only_a, Ty::fun(im(va()), Ty::List(Box::new(va()))))
                        }
                        "toList" | "toAscList" => Scheme::poly(
                            only_a,
                            Ty::fun(im(va()), Ty::List(Box::new(Ty::Tuple(vec![int(), va()])))),
                        ),
                        "fromList" => Scheme::poly(
                            only_a,
                            Ty::fun(Ty::List(Box::new(Ty::Tuple(vec![int(), va()]))), im(va())),
                        ),
                        _ => continue,
                    }
                }

                // Data.IntSet operations, over a real `IntSet` constructor.
                name if name.starts_with("Data.IntSet.") => {
                    let int = || self.builtins.int_ty.clone();
                    let is = || Ty::Con(TyCon::new(Symbol::intern("IntSet"), Kind::Star));
                    let bool_ty = || self.builtins.bool_ty.clone();
                    match &name["Data.IntSet.".len()..] {
                        "empty" => Scheme::mono(is()),
                        "singleton" => Scheme::mono(Ty::fun(int(), is())),
                        "null" => Scheme::mono(Ty::fun(is(), bool_ty())),
                        "size" => Scheme::mono(Ty::fun(is(), int())),
                        "member" => Scheme::mono(Ty::fun(int(), Ty::fun(is(), bool_ty()))),
                        "insert" | "delete" => Scheme::mono(Ty::fun(int(), Ty::fun(is(), is()))),
                        "union" | "intersection" | "difference" => {
                            Scheme::mono(Ty::fun(is(), Ty::fun(is(), is())))
                        }
                        "isSubsetOf" => Scheme::mono(Ty::fun(is(), Ty::fun(is(), bool_ty()))),
                        "filter" => {
                            Scheme::mono(Ty::fun(Ty::fun(int(), bool_ty()), Ty::fun(is(), is())))
                        }
                        "foldr" => Scheme::poly(
                            vec![b.clone()],
                            Ty::fun(
                                Ty::fun(int(), Ty::fun(Ty::Var(b.clone()), Ty::Var(b.clone()))),
                                Ty::fun(Ty::Var(b.clone()), Ty::fun(is(), Ty::Var(b.clone()))),
                            ),
                        ),
                        "toList" => Scheme::mono(Ty::fun(is(), Ty::List(Box::new(int())))),
                        "fromList" => Scheme::mono(Ty::fun(Ty::List(Box::new(int())), is())),
                        _ => continue,
                    }
                }

                // E.25: String type class methods
                // fromString :: IsString a => String -> a
                "fromString" => {
                    let a = TyVar::new_star(0xFFFF_0100);
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(self.builtins.string_ty.clone(), Ty::Var(a)),
                    )
                }
                // E.64: OverloadedLists — fromList :: [a] -> [a] (identity for lists)
                // Also serves as Text.Pandoc.Builder.fromList :: [a] -> Many a (≈ [a])
                "fromList" => {
                    let list_a = Ty::List(Box::new(Ty::Var(a.clone())));
                    Scheme::poly(vec![a.clone()], Ty::fun(list_a.clone(), list_a))
                }
                // Data.Foldable.toList :: Foldable t => t a -> [a]. With no
                // scheme the occurrence took a fresh type, so the elements of
                // `map toList xss` had no type and `print` showed addresses.
                "Data.Foldable.toList" => {
                    let star_to_star = Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star));
                    let t = TyVar::new(crate::builtins::BUILTIN_TYVAR_TRAV, star_to_star);
                    let t_a = Ty::App(Box::new(Ty::Var(t.clone())), Box::new(Ty::Var(a.clone())));
                    Scheme::poly(
                        vec![t, a.clone()],
                        Ty::fun(t_a, Ty::List(Box::new(Ty::Var(a.clone())))),
                    )
                }
                // toList :: c -> [a] (generic: works for Many, HashMap, Map, Set, etc.)
                // Using a -> [b] to allow HashMap k v -> [(k, v)] as well as [a] -> [a]
                "toList" => {
                    let list_b = Ty::List(Box::new(Ty::Var(b.clone())));
                    Scheme::poly(
                        vec![a.clone(), b.clone()],
                        Ty::fun(Ty::Var(a.clone()), list_b),
                    )
                }
                // unMany :: Many a -> Seq a (≈ [a] -> [a])
                "unMany" => {
                    let list_a = Ty::List(Box::new(Ty::Var(a.clone())));
                    Scheme::poly(vec![a.clone()], Ty::fun(list_a.clone(), list_a))
                }
                // singleton :: a -> [a] (works for lists, Many, etc.)
                "singleton" => Scheme::poly(
                    vec![a.clone()],
                    Ty::fun(Ty::Var(a.clone()), Ty::List(Box::new(Ty::Var(a.clone())))),
                ),
                // isNull :: [a] -> Bool (for Many/Foldable)
                "isNull" => {
                    let list_a = Ty::List(Box::new(Ty::Var(a.clone())));
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(list_a, self.builtins.bool_ty.clone()),
                    )
                }
                // trimInlines :: [Inline] -> [Inline]
                "trimInlines" => {
                    let inline_con = TyCon::new(Symbol::intern("Inline"), Kind::Star);
                    let list_inline = Ty::List(Box::new(Ty::Con(inline_con)));
                    Scheme::mono(Ty::fun(list_inline.clone(), list_inline))
                }
                // nullAttr :: (Text, [Text], [(Text, Text)])
                "nullAttr" => Scheme::mono(self.pandoc_attr_ty()),
                // nullMeta :: Meta
                "nullMeta" => Scheme::mono(Ty::Con(TyCon::new(Symbol::intern("Meta"), Kind::Star))),
                // walk :: Walkable a b => (a -> a) -> b -> b
                "walk" => Scheme::poly(
                    vec![a.clone(), b.clone()],
                    Ty::fun(
                        Ty::fun(Ty::Var(a.clone()), Ty::Var(a.clone())),
                        Ty::fun(Ty::Var(b.clone()), Ty::Var(b.clone())),
                    ),
                ),
                // walkM :: (Walkable a b, Monad m) => (a -> m a) -> b -> m b
                "walkM" => {
                    let m = TyVar::new(
                        0xFFFF_0003,
                        Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star)),
                    );
                    Scheme::poly(
                        vec![a.clone(), b.clone(), m.clone()],
                        Ty::fun(
                            Ty::fun(
                                Ty::Var(a.clone()),
                                Ty::App(Box::new(Ty::Var(m.clone())), Box::new(Ty::Var(a.clone()))),
                            ),
                            Ty::fun(
                                Ty::Var(b.clone()),
                                Ty::App(Box::new(Ty::Var(m.clone())), Box::new(Ty::Var(b.clone()))),
                            ),
                        ),
                    )
                }
                // query :: (Walkable a b, Monoid c) => (a -> c) -> b -> c
                "query" => Scheme::poly(
                    vec![a.clone(), b.clone(), c.clone()],
                    Ty::fun(
                        Ty::fun(Ty::Var(a.clone()), Ty::Var(c.clone())),
                        Ty::fun(Ty::Var(b.clone()), Ty::Var(c.clone())),
                    ),
                ),
                // doc :: [Block] -> Pandoc
                "doc" => {
                    let block_con = TyCon::new(Symbol::intern("Block"), Kind::Star);
                    let pandoc_con = TyCon::new(Symbol::intern("Pandoc"), Kind::Star);
                    Scheme::mono(Ty::fun(
                        Ty::List(Box::new(Ty::Con(block_con))),
                        Ty::Con(pandoc_con),
                    ))
                }
                // docTitle, docAuthors, docDate :: Pandoc -> [Inline]
                // pandoc-types: these take META, not Pandoc — the old
                // `Pandoc -> ..` schemes shadowed the interface-imported
                // accessors (always-in-scope builtins win over imports) and
                // broke Text.Pandoc.Chunks in --package-db mode with
                // `expected Meta, found Pandoc` at `docTitle meta`.
                "docTitle" | "docDate" => {
                    let meta_con = TyCon::new(Symbol::intern("Meta"), Kind::Star);
                    let inline_con = TyCon::new(Symbol::intern("Inline"), Kind::Star);
                    Scheme::mono(Ty::fun(
                        Ty::Con(meta_con),
                        Ty::List(Box::new(Ty::Con(inline_con))),
                    ))
                }
                "docAuthors" => {
                    let meta_con = TyCon::new(Symbol::intern("Meta"), Kind::Star);
                    let inline_con = TyCon::new(Symbol::intern("Inline"), Kind::Star);
                    Scheme::mono(Ty::fun(
                        Ty::Con(meta_con),
                        Ty::List(Box::new(Ty::List(Box::new(Ty::Con(inline_con))))),
                    ))
                }
                // lookupMeta :: Text -> Meta -> Maybe MetaValue
                "lookupMeta" => {
                    let meta_con = TyCon::new(Symbol::intern("Meta"), Kind::Star);
                    let mv_con = TyCon::new(Symbol::intern("MetaValue"), Kind::Star);
                    let maybe_mv = Ty::App(
                        Box::new(Ty::Con(self.builtins.maybe_con.clone())),
                        Box::new(Ty::Con(mv_con)),
                    );
                    Scheme::mono(Ty::fun(
                        self.builtins.text_ty.clone(),
                        Ty::fun(Ty::Con(meta_con), maybe_mv),
                    ))
                }
                // emptyCell :: Cell
                "emptyCell" => {
                    Scheme::mono(Ty::Con(TyCon::new(Symbol::intern("Cell"), Kind::Star)))
                }
                // emptyCaption :: Caption
                "emptyCaption" => {
                    Scheme::mono(Ty::Con(TyCon::new(Symbol::intern("Caption"), Kind::Star)))
                }
                // simpleCell :: [Block] -> Cell
                "simpleCell" => {
                    let cell_con = TyCon::new(Symbol::intern("Cell"), Kind::Star);
                    let block_con = TyCon::new(Symbol::intern("Block"), Kind::Star);
                    Scheme::mono(Ty::fun(
                        Ty::List(Box::new(Ty::Con(block_con))),
                        Ty::Con(cell_con),
                    ))
                }
                // setMeta :: (HasMeta b, ToMetaValue a) => Text -> a -> b -> b
                // A HasMeta class method with instances for BOTH Meta and
                // Pandoc — readers apply it to `B.doc mempty :: Pandoc`.
                // Pinning b to Meta broke BibTeX/CslJson/EndNote/RIS/RTF
                // ("expected Meta, found Pandoc").
                "setMeta" => {
                    let b = TyVar::new_star(0xFFFF_0101);
                    Scheme::poly(
                        vec![a.clone(), b.clone()],
                        Ty::fun(
                            self.builtins.text_ty.clone(),
                            Ty::fun(Ty::Var(a.clone()), Ty::fun(Ty::Var(b.clone()), Ty::Var(b))),
                        ),
                    )
                }
                // toMetaValue :: ToMetaValue a => a -> MetaValue
                "toMetaValue" => {
                    let mv_con = TyCon::new(Symbol::intern("MetaValue"), Kind::Star);
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(Ty::Var(a.clone()), Ty::Con(mv_con)),
                    )
                }
                // Data.Monoid: getAny :: Any -> Bool, getAll :: All -> Bool
                "getAny" => {
                    let any_con = TyCon::new(Symbol::intern("Any"), Kind::Star);
                    Scheme::mono(Ty::fun(Ty::Con(any_con), self.builtins.bool_ty.clone()))
                }
                "getAll" => {
                    let all_con = TyCon::new(Symbol::intern("All"), Kind::Star);
                    Scheme::mono(Ty::fun(Ty::Con(all_con), self.builtins.bool_ty.clone()))
                }
                // unTableBodies :: [TableBody] -> [Row]
                "unTableBodies" => {
                    let tablebody_con = TyCon::new(Symbol::intern("TableBody"), Kind::Star);
                    let row_con = TyCon::new(Symbol::intern("Row"), Kind::Star);
                    Scheme::mono(Ty::fun(
                        Ty::List(Box::new(Ty::Con(tablebody_con))),
                        Ty::List(Box::new(Ty::Con(row_con))),
                    ))
                }
                // cellBody :: Cell -> [Block]
                "cellBody" => {
                    let cell_con = TyCon::new(Symbol::intern("Cell"), Kind::Star);
                    let block_con = TyCon::new(Symbol::intern("Block"), Kind::Star);
                    Scheme::mono(Ty::fun(
                        Ty::Con(cell_con),
                        Ty::List(Box::new(Ty::Con(block_con))),
                    ))
                }
                // State monad operations
                // evalState :: State s a -> s -> a
                "evalState" => {
                    let s = TyVar::new_star(0xFFFF_0001);
                    let state_con = TyCon::new(
                        Symbol::intern("State"),
                        Kind::Arrow(
                            Box::new(Kind::Star),
                            Box::new(Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star))),
                        ),
                    );
                    let state_sa = Ty::App(
                        Box::new(Ty::App(
                            Box::new(Ty::Con(state_con)),
                            Box::new(Ty::Var(s.clone())),
                        )),
                        Box::new(Ty::Var(a.clone())),
                    );
                    let result = Ty::fun(state_sa, Ty::fun(Ty::Var(s.clone()), Ty::Var(a.clone())));
                    Scheme::poly(vec![s, a.clone()], result)
                }
                // runState :: State s a -> s -> (a, s)
                "runState" => {
                    let s = TyVar::new_star(0xFFFF_0001);
                    let state_con = TyCon::new(
                        Symbol::intern("State"),
                        Kind::Arrow(
                            Box::new(Kind::Star),
                            Box::new(Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star))),
                        ),
                    );
                    let state_sa = Ty::App(
                        Box::new(Ty::App(
                            Box::new(Ty::Con(state_con)),
                            Box::new(Ty::Var(s.clone())),
                        )),
                        Box::new(Ty::Var(a.clone())),
                    );
                    let result = Ty::fun(
                        state_sa,
                        Ty::fun(
                            Ty::Var(s.clone()),
                            Ty::Tuple(vec![Ty::Var(a.clone()), Ty::Var(s.clone())]),
                        ),
                    );
                    Scheme::poly(vec![s, a.clone()], result)
                }
                // execState :: State s a -> s -> s
                "execState" => {
                    let s = TyVar::new_star(0xFFFF_0001);
                    let state_con = TyCon::new(
                        Symbol::intern("State"),
                        Kind::Arrow(
                            Box::new(Kind::Star),
                            Box::new(Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star))),
                        ),
                    );
                    let state_sa = Ty::App(
                        Box::new(Ty::App(
                            Box::new(Ty::Con(state_con)),
                            Box::new(Ty::Var(s.clone())),
                        )),
                        Box::new(Ty::Var(a.clone())),
                    );
                    let result = Ty::fun(state_sa, Ty::fun(Ty::Var(s.clone()), Ty::Var(s.clone())));
                    Scheme::poly(vec![s, a.clone()], result)
                }
                // get :: MonadState s m => m s
                "get" => {
                    let s = TyVar::new_star(0xFFFF_0001);
                    let m = TyVar::new(
                        0xFFFF_0003,
                        Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star)),
                    );
                    Scheme::poly(
                        vec![s.clone(), m.clone()],
                        Ty::App(Box::new(Ty::Var(m)), Box::new(Ty::Var(s))),
                    )
                }
                // put :: MonadState s m => s -> m ()
                "put" => {
                    let s = TyVar::new_star(0xFFFF_0001);
                    let m = TyVar::new(
                        0xFFFF_0003,
                        Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star)),
                    );
                    let unit_ty = Ty::Tuple(vec![]);
                    Scheme::poly(
                        vec![s.clone(), m.clone()],
                        Ty::fun(Ty::Var(s), Ty::App(Box::new(Ty::Var(m)), Box::new(unit_ty))),
                    )
                }
                // modify :: MonadState s m => (s -> s) -> m ()
                "modify" | "modify'" => {
                    let s = TyVar::new_star(0xFFFF_0001);
                    let m = TyVar::new(
                        0xFFFF_0003,
                        Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star)),
                    );
                    let unit_ty = Ty::Tuple(vec![]);
                    Scheme::poly(
                        vec![s.clone(), m.clone()],
                        Ty::fun(
                            Ty::fun(Ty::Var(s.clone()), Ty::Var(s)),
                            Ty::App(Box::new(Ty::Var(m)), Box::new(unit_ty)),
                        ),
                    )
                }
                // gets :: MonadState s m => (s -> a) -> m a
                "gets" => {
                    let s = TyVar::new_star(0xFFFF_0001);
                    let m = TyVar::new(
                        0xFFFF_0003,
                        Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star)),
                    );
                    Scheme::poly(
                        vec![a.clone(), s.clone(), m.clone()],
                        Ty::fun(
                            Ty::fun(Ty::Var(s), Ty::Var(a.clone())),
                            Ty::App(Box::new(Ty::Var(m)), Box::new(Ty::Var(a.clone()))),
                        ),
                    )
                }
                "read" => Scheme::poly(
                    vec![a.clone()],
                    Ty::fun(self.builtins.string_ty.clone(), Ty::Var(a.clone())),
                ),
                // reads :: Read a => String -> [(a, String)]
                "reads" => {
                    let pair = Ty::Tuple(vec![Ty::Var(a.clone()), self.builtins.string_ty.clone()]);
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(self.builtins.string_ty.clone(), Ty::List(Box::new(pair))),
                    )
                }
                // The precedence functions of `Show` and `Read`
                // (BHC-BRIEF-0006); a Prelude import gives them fresh DefIds,
                // so they are typed here by name as well as at their fixed
                // ones (builtins.rs).
                // readsPrec :: Read a => Int -> ReadS a
                "readsPrec" => {
                    let pair = Ty::Tuple(vec![Ty::Var(a.clone()), self.builtins.string_ty.clone()]);
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(
                            self.builtins.int_ty.clone(),
                            Ty::fun(self.builtins.string_ty.clone(), Ty::List(Box::new(pair))),
                        ),
                    )
                }
                // readParen :: Bool -> ReadS a -> ReadS a
                "readParen" => {
                    let pair = Ty::Tuple(vec![Ty::Var(a.clone()), self.builtins.string_ty.clone()]);
                    let reads = Ty::fun(self.builtins.string_ty.clone(), Ty::List(Box::new(pair)));
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(self.builtins.bool_ty.clone(), Ty::fun(reads.clone(), reads)),
                    )
                }
                // Foreign.Ptr / Foreign.Storable / Foreign.Marshal.Alloc
                // (spec/BHC-BRIEF-0007): `Ptr a` is an address word.
                "nullPtr" => Scheme::poly(vec![a.clone()], self.ptr_of(Ty::Var(a.clone()))),
                // A function pointer is its own type (data-default's
                // `instance Default (FunPtr a) where def = nullFunPtr`).
                "nullFunPtr" => Scheme::poly(
                    vec![a.clone()],
                    Ty::App(
                        Box::new(Ty::Con(TyCon::new(
                            Symbol::intern("FunPtr"),
                            Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star)),
                        ))),
                        Box::new(Ty::Var(a.clone())),
                    ),
                ),
                "castPtr" | "castFunPtr" | "castPtrToFunPtr" | "castFunPtrToPtr" => Scheme::poly(
                    vec![a.clone(), b.clone()],
                    Ty::fun(
                        self.ptr_of(Ty::Var(a.clone())),
                        self.ptr_of(Ty::Var(b.clone())),
                    ),
                ),
                "plusPtr" => Scheme::poly(
                    vec![a.clone(), b.clone()],
                    Ty::fun(
                        self.ptr_of(Ty::Var(a.clone())),
                        Ty::fun(
                            self.builtins.int_ty.clone(),
                            self.ptr_of(Ty::Var(b.clone())),
                        ),
                    ),
                ),
                "alignPtr" => Scheme::poly(
                    vec![a.clone()],
                    Ty::fun(
                        self.ptr_of(Ty::Var(a.clone())),
                        Ty::fun(
                            self.builtins.int_ty.clone(),
                            self.ptr_of(Ty::Var(a.clone())),
                        ),
                    ),
                ),
                "minusPtr" => Scheme::poly(
                    vec![a.clone(), b.clone()],
                    Ty::fun(
                        self.ptr_of(Ty::Var(a.clone())),
                        Ty::fun(
                            self.ptr_of(Ty::Var(b.clone())),
                            self.builtins.int_ty.clone(),
                        ),
                    ),
                ),
                "ptrToIntPtr" | "ptrToWordPtr" => {
                    let target = if def_info.name.as_str() == "ptrToIntPtr" {
                        "IntPtr"
                    } else {
                        "WordPtr"
                    };
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(
                            self.ptr_of(Ty::Var(a.clone())),
                            Ty::Con(TyCon::new(Symbol::intern(target), Kind::Star)),
                        ),
                    )
                }
                "intPtrToPtr" | "wordPtrToPtr" => {
                    let source = if def_info.name.as_str() == "intPtrToPtr" {
                        "IntPtr"
                    } else {
                        "WordPtr"
                    };
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(
                            Ty::Con(TyCon::new(Symbol::intern(source), Kind::Star)),
                            self.ptr_of(Ty::Var(a.clone())),
                        ),
                    )
                }
                // Data.ByteString.Short
                n if n.starts_with("Data.ByteString.Short.") => {
                    let sbs = Ty::Con(TyCon::new(Symbol::intern("ShortByteString"), Kind::Star));
                    let bs = self.builtins.bytestring_ty.clone();
                    let int = self.builtins.int_ty.clone();
                    let word8 = self.builtins.word8_ty.clone();
                    match &n["Data.ByteString.Short.".len()..] {
                        "toShort" => Scheme::mono(Ty::fun(bs, sbs)),
                        "fromShort" => Scheme::mono(Ty::fun(sbs, bs)),
                        "length" => Scheme::mono(Ty::fun(sbs, int)),
                        "null" => Scheme::mono(Ty::fun(sbs, self.builtins.bool_ty.clone())),
                        "empty" => Scheme::mono(sbs),
                        "pack" => Scheme::mono(Ty::fun(Ty::List(Box::new(word8)), sbs)),
                        "unpack" => Scheme::mono(Ty::fun(sbs, Ty::List(Box::new(word8)))),
                        "index" => Scheme::mono(Ty::fun(sbs, Ty::fun(int, word8))),
                        _ => continue,
                    }
                }
                // Data.ByteString.Lazy.Internal
                "Data.ByteString.Lazy.Internal.chunk" => Scheme::mono(Ty::fun(
                    self.builtins.bytestring_ty.clone(),
                    Ty::fun(
                        self.builtins.lazy_bs_ty.clone(),
                        self.builtins.lazy_bs_ty.clone(),
                    ),
                )),
                "Data.ByteString.Lazy.Internal.foldrChunks"
                | "Data.ByteString.Lazy.foldrChunks" => Scheme::poly(
                    vec![a.clone()],
                    Ty::fun(
                        Ty::fun(
                            self.builtins.bytestring_ty.clone(),
                            Ty::fun(Ty::Var(a.clone()), Ty::Var(a.clone())),
                        ),
                        Ty::fun(
                            Ty::Var(a.clone()),
                            Ty::fun(self.builtins.lazy_bs_ty.clone(), Ty::Var(a.clone())),
                        ),
                    ),
                ),
                "Data.ByteString.Lazy.Internal.foldlChunks"
                | "Data.ByteString.Lazy.foldlChunks" => Scheme::poly(
                    vec![a.clone()],
                    Ty::fun(
                        Ty::fun(
                            Ty::Var(a.clone()),
                            Ty::fun(self.builtins.bytestring_ty.clone(), Ty::Var(a.clone())),
                        ),
                        Ty::fun(
                            Ty::Var(a.clone()),
                            Ty::fun(self.builtins.lazy_bs_ty.clone(), Ty::Var(a.clone())),
                        ),
                    ),
                ),
                "Data.ByteString.Lazy.Internal.defaultChunkSize"
                | "Data.ByteString.Lazy.Internal.smallChunkSize" => {
                    Scheme::mono(self.builtins.int_ty.clone())
                }
                // unsafeUseAsCString :: ByteString -> (CString -> IO a) -> IO a
                "unsafeUseAsCString" | "unsafeUseAsCStringLen" => {
                    let cchar = Ty::Con(TyCon::new(Symbol::intern("CChar"), Kind::Star));
                    let cstring = self.ptr_of(cchar);
                    let arg = if def_info.name.as_str() == "unsafeUseAsCStringLen" {
                        Ty::Tuple(vec![cstring, self.builtins.int_ty.clone()])
                    } else {
                        cstring
                    };
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(
                            self.builtins.bytestring_ty.clone(),
                            Ty::fun(
                                Ty::fun(arg, self.io_of(Ty::Var(a.clone()))),
                                self.io_of(Ty::Var(a.clone())),
                            ),
                        ),
                    )
                }
                "sizeOf" | "alignment" => Scheme::poly(
                    vec![a.clone()],
                    Ty::fun(Ty::Var(a.clone()), self.builtins.int_ty.clone()),
                ),
                "peek" => Scheme::poly(
                    vec![a.clone()],
                    Ty::fun(
                        self.ptr_of(Ty::Var(a.clone())),
                        self.io_of(Ty::Var(a.clone())),
                    ),
                ),
                "poke" => Scheme::poly(
                    vec![a.clone()],
                    Ty::fun(
                        self.ptr_of(Ty::Var(a.clone())),
                        Ty::fun(Ty::Var(a.clone()), self.io_of(Ty::unit())),
                    ),
                ),
                "peekElemOff" => Scheme::poly(
                    vec![a.clone()],
                    Ty::fun(
                        self.ptr_of(Ty::Var(a.clone())),
                        Ty::fun(self.builtins.int_ty.clone(), self.io_of(Ty::Var(a.clone()))),
                    ),
                ),
                "pokeElemOff" => Scheme::poly(
                    vec![a.clone()],
                    Ty::fun(
                        self.ptr_of(Ty::Var(a.clone())),
                        Ty::fun(
                            self.builtins.int_ty.clone(),
                            Ty::fun(Ty::Var(a.clone()), self.io_of(Ty::unit())),
                        ),
                    ),
                ),
                "peekByteOff" => Scheme::poly(
                    vec![a.clone(), b.clone()],
                    Ty::fun(
                        self.ptr_of(Ty::Var(b.clone())),
                        Ty::fun(self.builtins.int_ty.clone(), self.io_of(Ty::Var(a.clone()))),
                    ),
                ),
                "pokeByteOff" => Scheme::poly(
                    vec![a.clone(), b.clone()],
                    Ty::fun(
                        self.ptr_of(Ty::Var(b.clone())),
                        Ty::fun(
                            self.builtins.int_ty.clone(),
                            Ty::fun(Ty::Var(a.clone()), self.io_of(Ty::unit())),
                        ),
                    ),
                ),
                "malloc" | "calloc" => {
                    Scheme::poly(vec![a.clone()], self.io_of(self.ptr_of(Ty::Var(a.clone()))))
                }
                "mallocBytes" | "callocBytes" => Scheme::poly(
                    vec![a.clone()],
                    Ty::fun(
                        self.builtins.int_ty.clone(),
                        self.io_of(self.ptr_of(Ty::Var(a.clone()))),
                    ),
                ),
                "free" => Scheme::poly(
                    vec![a.clone()],
                    Ty::fun(self.ptr_of(Ty::Var(a.clone())), self.io_of(Ty::unit())),
                ),
                "alloca" => Scheme::poly(
                    vec![a.clone(), b.clone()],
                    Ty::fun(
                        Ty::fun(
                            self.ptr_of(Ty::Var(a.clone())),
                            self.io_of(Ty::Var(b.clone())),
                        ),
                        self.io_of(Ty::Var(b.clone())),
                    ),
                ),
                "allocaBytes" => Scheme::poly(
                    vec![a.clone(), b.clone()],
                    Ty::fun(
                        self.builtins.int_ty.clone(),
                        Ty::fun(
                            Ty::fun(
                                self.ptr_of(Ty::Var(a.clone())),
                                self.io_of(Ty::Var(b.clone())),
                            ),
                            self.io_of(Ty::Var(b.clone())),
                        ),
                    ),
                ),
                // readHex, readOct, readDec :: (Eq a, Num a) => ReadS a
                "readHex" | "Numeric.readHex" | "readOct" | "Numeric.readOct" | "readDec"
                | "Numeric.readDec" => {
                    let pair = Ty::Tuple(vec![Ty::Var(a.clone()), self.builtins.string_ty.clone()]);
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(self.builtins.string_ty.clone(), Ty::List(Box::new(pair))),
                    )
                }
                // foldl1' :: (a -> a -> a) -> [a] -> a (Data.List)
                "foldl1'" => Scheme::poly(
                    vec![a.clone()],
                    Ty::fun(
                        Ty::fun(
                            Ty::Var(a.clone()),
                            Ty::fun(Ty::Var(a.clone()), Ty::Var(a.clone())),
                        ),
                        Ty::fun(Ty::List(Box::new(Ty::Var(a.clone()))), Ty::Var(a.clone())),
                    ),
                ),
                // properFraction :: a -> (Int, a) (see builtins.rs)
                "properFraction" => Scheme::poly(
                    vec![a.clone()],
                    Ty::fun(
                        Ty::Var(a.clone()),
                        Ty::Tuple(vec![self.builtins.int_ty.clone(), Ty::Var(a.clone())]),
                    ),
                ),
                // showsPrec :: Show a => Int -> a -> ShowS
                "showsPrec" => {
                    let shows = Ty::fun(
                        self.builtins.string_ty.clone(),
                        self.builtins.string_ty.clone(),
                    );
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(
                            self.builtins.int_ty.clone(),
                            Ty::fun(Ty::Var(a.clone()), shows),
                        ),
                    )
                }
                // shows :: Show a => a -> ShowS
                "shows" => {
                    let shows = Ty::fun(
                        self.builtins.string_ty.clone(),
                        self.builtins.string_ty.clone(),
                    );
                    Scheme::poly(vec![a.clone()], Ty::fun(Ty::Var(a.clone()), shows))
                }
                // lex :: String -> [(String, String)]
                "lex" => {
                    let pair = Ty::Tuple(vec![
                        self.builtins.string_ty.clone(),
                        self.builtins.string_ty.clone(),
                    ]);
                    Scheme::mono(Ty::fun(
                        self.builtins.string_ty.clone(),
                        Ty::List(Box::new(pair)),
                    ))
                }
                "readMaybe" => {
                    let maybe_a = Ty::App(
                        Box::new(Ty::Con(self.builtins.maybe_con.clone())),
                        Box::new(Ty::Var(a.clone())),
                    );
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(self.builtins.string_ty.clone(), maybe_a),
                    )
                }

                // E.26: List *By variants, sortOn, stripPrefix, insert, mapAccumL/R
                "sortOn" => {
                    let list_a = Ty::List(Box::new(Ty::Var(a.clone())));
                    Scheme::poly(
                        vec![a.clone(), b.clone()],
                        Ty::fun(
                            Ty::fun(Ty::Var(a.clone()), Ty::Var(b.clone())),
                            Ty::fun(list_a.clone(), list_a),
                        ),
                    )
                }
                // The `Data.List` functions hir-to-core defines over the list
                // builtins (`list_library.rs`); their results must be typed
                // for `show` and the list builtins.
                "insertBy" => {
                    let list_a = Ty::List(Box::new(Ty::Var(a.clone())));
                    let ordering_ty = Ty::Con(self.builtins.ordering_con.clone());
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(
                            Ty::fun(Ty::Var(a.clone()), Ty::fun(Ty::Var(a.clone()), ordering_ty)),
                            Ty::fun(Ty::Var(a.clone()), Ty::fun(list_a.clone(), list_a)),
                        ),
                    )
                }
                "deleteFirstsBy" => {
                    let list_a = Ty::List(Box::new(Ty::Var(a.clone())));
                    let eq_closure = Ty::fun(
                        Ty::Var(a.clone()),
                        Ty::fun(Ty::Var(a.clone()), self.builtins.bool_ty.clone()),
                    );
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(
                            eq_closure,
                            Ty::fun(list_a.clone(), Ty::fun(list_a.clone(), list_a)),
                        ),
                    )
                }
                "dropWhileEnd" => {
                    let list_a = Ty::List(Box::new(Ty::Var(a.clone())));
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(
                            Ty::fun(Ty::Var(a.clone()), self.builtins.bool_ty.clone()),
                            Ty::fun(list_a.clone(), list_a),
                        ),
                    )
                }
                "findIndices" => {
                    let list_a = Ty::List(Box::new(Ty::Var(a.clone())));
                    let ints = Ty::List(Box::new(self.builtins.int_ty.clone()));
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(
                            Ty::fun(Ty::Var(a.clone()), self.builtins.bool_ty.clone()),
                            Ty::fun(list_a, ints),
                        ),
                    )
                }
                "elemIndices" => {
                    let list_a = Ty::List(Box::new(Ty::Var(a.clone())));
                    let ints = Ty::List(Box::new(self.builtins.int_ty.clone()));
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(Ty::Var(a.clone()), Ty::fun(list_a, ints)),
                    )
                }
                "isSubsequenceOf" => {
                    let list_a = Ty::List(Box::new(Ty::Var(a.clone())));
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(
                            list_a.clone(),
                            Ty::fun(list_a, self.builtins.bool_ty.clone()),
                        ),
                    )
                }
                "uncons" => {
                    let list_a = Ty::List(Box::new(Ty::Var(a.clone())));
                    let pair = Ty::Tuple(vec![Ty::Var(a.clone()), list_a.clone()]);
                    let maybe_pair = Ty::App(
                        Box::new(Ty::Con(self.builtins.maybe_con.clone())),
                        Box::new(pair),
                    );
                    Scheme::poly(vec![a.clone()], Ty::fun(list_a, maybe_pair))
                }
                "subsequences" | "permutations" => {
                    let list_a = Ty::List(Box::new(Ty::Var(a.clone())));
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(list_a.clone(), Ty::List(Box::new(list_a))),
                    )
                }
                "zip4" => {
                    let c = TyVar::new_star(0xFFFF_0003);
                    let d = TyVar::new_star(0xFFFF_0004);
                    let list = |v: &TyVar| Ty::List(Box::new(Ty::Var(v.clone())));
                    let quad = Ty::Tuple(vec![
                        Ty::Var(a.clone()),
                        Ty::Var(b.clone()),
                        Ty::Var(c.clone()),
                        Ty::Var(d.clone()),
                    ]);
                    Scheme::poly(
                        vec![a.clone(), b.clone(), c.clone(), d.clone()],
                        Ty::fun(
                            list(&a),
                            Ty::fun(
                                list(&b),
                                Ty::fun(list(&c), Ty::fun(list(&d), Ty::List(Box::new(quad)))),
                            ),
                        ),
                    )
                }
                "zipWith4" => {
                    let c = TyVar::new_star(0xFFFF_0003);
                    let d = TyVar::new_star(0xFFFF_0004);
                    let e = TyVar::new_star(0xFFFF_0005);
                    let var = |v: &TyVar| Ty::Var(v.clone());
                    let list = |v: &TyVar| Ty::List(Box::new(Ty::Var(v.clone())));
                    let f = Ty::fun(
                        var(&a),
                        Ty::fun(var(&b), Ty::fun(var(&c), Ty::fun(var(&d), var(&e)))),
                    );
                    Scheme::poly(
                        vec![a.clone(), b.clone(), c.clone(), d.clone(), e.clone()],
                        Ty::fun(
                            f,
                            Ty::fun(
                                list(&a),
                                Ty::fun(list(&b), Ty::fun(list(&c), Ty::fun(list(&d), list(&e)))),
                            ),
                        ),
                    )
                }
                "unsnoc" => {
                    let list_a = Ty::List(Box::new(Ty::Var(a.clone())));
                    let pair = Ty::Tuple(vec![list_a.clone(), Ty::Var(a.clone())]);
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(list_a, self.builtins.maybe_of(pair)),
                    )
                }
                "iterate'" => {
                    let list_a = Ty::List(Box::new(Ty::Var(a.clone())));
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(
                            Ty::fun(Ty::Var(a.clone()), Ty::Var(a.clone())),
                            Ty::fun(Ty::Var(a.clone()), list_a),
                        ),
                    )
                }
                "nubBy" | "groupBy" | "deleteBy" | "unionBy" | "intersectBy" => {
                    // These all take (a -> a -> Bool) as first arg
                    // Individual return types differ but the polymorphic scheme a -> a works
                    let list_a = Ty::List(Box::new(Ty::Var(a.clone())));
                    let eq_closure = Ty::fun(
                        Ty::Var(a.clone()),
                        Ty::fun(Ty::Var(a.clone()), self.builtins.bool_ty.clone()),
                    );
                    match name {
                        "nubBy" => Scheme::poly(
                            vec![a.clone()],
                            Ty::fun(eq_closure, Ty::fun(list_a.clone(), list_a)),
                        ),
                        "groupBy" => Scheme::poly(
                            vec![a.clone()],
                            Ty::fun(
                                eq_closure,
                                Ty::fun(list_a.clone(), Ty::List(Box::new(list_a))),
                            ),
                        ),
                        "deleteBy" => Scheme::poly(
                            vec![a.clone()],
                            Ty::fun(
                                eq_closure,
                                Ty::fun(Ty::Var(a.clone()), Ty::fun(list_a.clone(), list_a)),
                            ),
                        ),
                        "unionBy" | "intersectBy" => Scheme::poly(
                            vec![a.clone()],
                            Ty::fun(
                                eq_closure,
                                Ty::fun(list_a.clone(), Ty::fun(list_a.clone(), list_a)),
                            ),
                        ),
                        _ => unreachable!(),
                    }
                }
                "stripPrefix" => {
                    let list_a = Ty::List(Box::new(Ty::Var(a.clone())));
                    let maybe_list_a = Ty::App(
                        Box::new(Ty::Con(self.builtins.maybe_con.clone())),
                        Box::new(list_a.clone()),
                    );
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(list_a.clone(), Ty::fun(list_a, maybe_list_a)),
                    )
                }
                "insert" => {
                    let list_a = Ty::List(Box::new(Ty::Var(a.clone())));
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(Ty::Var(a.clone()), Ty::fun(list_a.clone(), list_a)),
                    )
                }
                "mapAccumL" | "mapAccumR" => crate::builtins::map_accum_scheme(&a, &b),

                // Data.Text.IO operations
                "Data.Text.IO.hPutStr" | "Data.Text.IO.hPutStrLn" => {
                    // Handle -> Text -> IO ()
                    let handle_ty = Ty::Con(TyCon::new(Symbol::intern("Handle"), Kind::Star));
                    let io_unit = Ty::App(
                        Box::new(Ty::Con(self.builtins.io_con.clone())),
                        Box::new(Ty::Tuple(vec![])),
                    );
                    Scheme::mono(Ty::fun(
                        handle_ty,
                        Ty::fun(self.builtins.text_ty.clone(), io_unit),
                    ))
                }
                "Data.Text.IO.hGetContents" | "Data.Text.IO.hGetLine" => {
                    // Handle -> IO Text
                    let handle_ty = Ty::Con(TyCon::new(Symbol::intern("Handle"), Kind::Star));
                    let io_text = Ty::App(
                        Box::new(Ty::Con(self.builtins.io_con.clone())),
                        Box::new(self.builtins.text_ty.clone()),
                    );
                    Scheme::mono(Ty::fun(handle_ty, io_text))
                }
                "Data.Text.IO.putStr" | "Data.Text.IO.putStrLn" => {
                    // Text -> IO ()
                    let io_unit = Ty::App(
                        Box::new(Ty::Con(self.builtins.io_con.clone())),
                        Box::new(Ty::Tuple(vec![])),
                    );
                    Scheme::mono(Ty::fun(self.builtins.text_ty.clone(), io_unit))
                }
                "Data.Text.IO.getContents" | "Data.Text.IO.getLine" => {
                    // IO Text
                    let io_text = Ty::App(
                        Box::new(Ty::Con(self.builtins.io_con.clone())),
                        Box::new(self.builtins.text_ty.clone()),
                    );
                    Scheme::mono(io_text)
                }
                "Data.Text.IO.readFile" => {
                    // FilePath -> IO Text
                    let io_text = Ty::App(
                        Box::new(Ty::Con(self.builtins.io_con.clone())),
                        Box::new(self.builtins.text_ty.clone()),
                    );
                    Scheme::mono(Ty::fun(self.builtins.string_ty.clone(), io_text))
                }
                "Data.Text.IO.writeFile" | "Data.Text.IO.appendFile" => {
                    // FilePath -> Text -> IO ()
                    let io_unit = Ty::App(
                        Box::new(Ty::Con(self.builtins.io_con.clone())),
                        Box::new(Ty::Tuple(vec![])),
                    );
                    Scheme::mono(Ty::fun(
                        self.builtins.string_ty.clone(),
                        Ty::fun(self.builtins.text_ty.clone(), io_unit),
                    ))
                }

                // System.Environment: without a curated scheme these fall to the
                // `_ => continue` arm, leaving whatever scheme drifted onto their
                // DefId from the index-based pass — measured as a garbage
                // `(a -> b) -> a -> a -> c`, which made `lookupEnv "TEXINPUTS"`
                // type as a function and broke `readFileFromTexinputs` in
                // Text.Pandoc.Readers.LaTeX (`<$>` expected `f (Maybe _)`).
                "lookupEnv" | "System.Environment.lookupEnv" => {
                    // String -> IO (Maybe String)
                    let maybe_string = Ty::App(
                        Box::new(Ty::Con(self.builtins.maybe_con.clone())),
                        Box::new(self.builtins.string_ty.clone()),
                    );
                    let io_maybe_string = Ty::App(
                        Box::new(Ty::Con(self.builtins.io_con.clone())),
                        Box::new(maybe_string),
                    );
                    Scheme::mono(Ty::fun(self.builtins.string_ty.clone(), io_maybe_string))
                }
                "getEnv" | "System.Environment.getEnv" => {
                    // String -> IO String
                    let io_string = Ty::App(
                        Box::new(Ty::Con(self.builtins.io_con.clone())),
                        Box::new(self.builtins.string_ty.clone()),
                    );
                    Scheme::mono(Ty::fun(self.builtins.string_ty.clone(), io_string))
                }

                // Text.DocLayout operations — permissive stubs (Doc a ≈ a)
                // Using permissive types because Doc has IsString/Semigroup/Monoid
                // instances, and BHC doesn't yet fully integrate these with
                // OverloadedStrings to produce Doc values from string literals.
                "Text.DocLayout.empty"
                | "Text.DocLayout.cr"
                | "Text.DocLayout.blankline"
                | "Text.DocLayout.space"
                | "Text.DocLayout.blanklines" => Scheme::poly(vec![a.clone()], Ty::Var(a.clone())),
                "Text.DocLayout.text" | "Text.DocLayout.literal" | "Text.DocLayout.char" => {
                    // a -> b (permissive)
                    Scheme::poly(
                        vec![a.clone(), b.clone()],
                        Ty::fun(Ty::Var(a.clone()), Ty::Var(b.clone())),
                    )
                }
                "Text.DocLayout.braces"
                | "Text.DocLayout.brackets"
                | "Text.DocLayout.parens"
                | "Text.DocLayout.quotes"
                | "Text.DocLayout.doubleQuotes"
                | "Text.DocLayout.chomp"
                | "Text.DocLayout.nowrap"
                | "Text.DocLayout.nestle"
                | "Text.DocLayout.afterBreak"
                | "Text.DocLayout.inside"
                | "Text.DocLayout.flush" => Scheme::poly(
                    vec![a.clone()],
                    Ty::fun(Ty::Var(a.clone()), Ty::Var(a.clone())),
                ),
                "Text.DocLayout.nest"
                | "Text.DocLayout.cblock"
                | "Text.DocLayout.lblock"
                | "Text.DocLayout.rblock" => {
                    // Int -> a -> a
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(
                            self.builtins.int_ty.clone(),
                            Ty::fun(Ty::Var(a.clone()), Ty::Var(a.clone())),
                        ),
                    )
                }
                "Text.DocLayout.hang" => {
                    // hang :: Int -> Doc a -> Doc a -> Doc a  (a prefix AND a body,
                    // NOT the 2-arg shape of nest/cblock). Bundling it with those
                    // dropped its third argument, so `hang n prefix` typed as a
                    // finished Doc instead of `Doc -> Doc`.
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(
                            self.builtins.int_ty.clone(),
                            Ty::fun(
                                Ty::Var(a.clone()),
                                Ty::fun(Ty::Var(a.clone()), Ty::Var(a.clone())),
                            ),
                        ),
                    )
                }
                "Text.DocLayout.$$" | "Text.DocLayout.<>" | "Text.DocLayout.<+>"
                | "Text.DocLayout.</>" | "Text.DocLayout.$+$" => Scheme::poly(
                    vec![a.clone()],
                    Ty::fun(
                        Ty::Var(a.clone()),
                        Ty::fun(Ty::Var(a.clone()), Ty::Var(a.clone())),
                    ),
                ),
                "Text.DocLayout.vcat"
                | "Text.DocLayout.hcat"
                | "Text.DocLayout.hsep"
                | "Text.DocLayout.vsep" => {
                    let list_a = Ty::List(Box::new(Ty::Var(a.clone())));
                    Scheme::poly(vec![a.clone()], Ty::fun(list_a, Ty::Var(a.clone())))
                }
                "Text.DocLayout.render" => {
                    // Maybe Int -> a -> Text
                    let maybe_int = Ty::App(
                        Box::new(Ty::Con(self.builtins.maybe_con.clone())),
                        Box::new(self.builtins.int_ty.clone()),
                    );
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(
                            maybe_int,
                            Ty::fun(Ty::Var(a.clone()), self.builtins.text_ty.clone()),
                        ),
                    )
                }
                "Text.DocLayout.isEmpty" => Scheme::poly(
                    vec![a.clone()],
                    Ty::fun(Ty::Var(a.clone()), self.builtins.bool_ty.clone()),
                ),
                "Text.DocLayout.offset"
                | "Text.DocLayout.minOffset"
                | "Text.DocLayout.updateColumn"
                | "Text.DocLayout.height"
                | "Text.DocLayout.realLength"
                | "Text.DocLayout.charWidth" => Scheme::poly(
                    vec![a.clone()],
                    Ty::fun(Ty::Var(a.clone()), self.builtins.int_ty.clone()),
                ),
                "Text.DocLayout.prefixed" => Scheme::poly(
                    vec![a.clone()],
                    Ty::fun(
                        Ty::Var(a.clone()),
                        Ty::fun(Ty::Var(a.clone()), Ty::Var(a.clone())),
                    ),
                ),
                // beforeNonBlank :: Doc a -> Doc a — UNARY, unlike prefixed;
                // sharing the 2-arg scheme made `beforeNonBlank ";"` a partial
                // application (Writers.Typst's `endCode :: Doc Text`).
                "Text.DocLayout.beforeNonBlank" => Scheme::poly(
                    vec![a.clone()],
                    Ty::fun(Ty::Var(a.clone()), Ty::Var(a.clone())),
                ),

                // Text.Emoji operations
                "Text.Emoji.emojis" => {
                    // [(Text, Text)]
                    let pair_text = Ty::Tuple(vec![
                        self.builtins.text_ty.clone(),
                        self.builtins.text_ty.clone(),
                    ]);
                    Scheme::mono(Ty::List(Box::new(pair_text)))
                }
                "Text.Emoji.emojiFromAlias" => {
                    // Text -> Maybe Text
                    let maybe_text = Ty::App(
                        Box::new(Ty::Con(self.builtins.maybe_con.clone())),
                        Box::new(self.builtins.text_ty.clone()),
                    );
                    Scheme::mono(Ty::fun(self.builtins.text_ty.clone(), maybe_text))
                }
                "Text.Emoji.aliasesFromEmoji" => {
                    // Text -> [Text]
                    let list_text = Ty::List(Box::new(self.builtins.text_ty.clone()));
                    Scheme::mono(Ty::fun(self.builtins.text_ty.clone(), list_text))
                }

                // Network.Mime operations
                "Network.Mime.defaultMimeMap" => {
                    // Map Extension MimeType  (Map Text ByteString)
                    let map_con = TyCon::new(
                        Symbol::intern("Map"),
                        Kind::Arrow(
                            Box::new(Kind::Star),
                            Box::new(Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star))),
                        ),
                    );
                    let map_ty = Ty::App(
                        Box::new(Ty::App(
                            Box::new(Ty::Con(map_con)),
                            Box::new(self.builtins.text_ty.clone()),
                        )),
                        Box::new(self.builtins.bytestring_ty.clone()),
                    );
                    Scheme::mono(map_ty)
                }
                "Network.Mime.defaultMimeType" => {
                    // MimeType (ByteString)
                    Scheme::mono(self.builtins.bytestring_ty.clone())
                }
                "Network.Mime.mimeByExt" => {
                    // Map Extension MimeType -> MimeType -> Text -> MimeType
                    let map_con = TyCon::new(
                        Symbol::intern("Map"),
                        Kind::Arrow(
                            Box::new(Kind::Star),
                            Box::new(Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star))),
                        ),
                    );
                    let map_ty = Ty::App(
                        Box::new(Ty::App(
                            Box::new(Ty::Con(map_con)),
                            Box::new(self.builtins.text_ty.clone()),
                        )),
                        Box::new(self.builtins.bytestring_ty.clone()),
                    );
                    Scheme::mono(Ty::fun(
                        map_ty,
                        Ty::fun(
                            self.builtins.bytestring_ty.clone(),
                            Ty::fun(
                                self.builtins.text_ty.clone(),
                                self.builtins.bytestring_ty.clone(),
                            ),
                        ),
                    ))
                }
                "Network.Mime.fileNameExtensions" => {
                    // a -> a -> a (permissive)
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(Ty::Var(a.clone()), Ty::Var(a.clone())),
                    )
                }

                // Control.Category operations
                // At any category, not only functions (pandoc's ODT reader:
                // `F.foldr (>>>) Cat.id` over `cat a a`s).
                "Control.Category.id"
                | "Control.Category.<<<"
                | "Control.Category.."
                | "Control.Category.>>>" => {
                    let cat = TyVar::new(
                        BUILTIN_TYVAR_M,
                        Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::star_to_star())),
                    );
                    let arrow = |x: &TyVar, y: &TyVar| {
                        Ty::App(
                            Box::new(Ty::App(
                                Box::new(Ty::Var(cat.clone())),
                                Box::new(Ty::Var(x.clone())),
                            )),
                            Box::new(Ty::Var(y.clone())),
                        )
                    };
                    let ty = match name {
                        "Control.Category.id" => arrow(&a, &a),
                        "Control.Category.>>>" => {
                            Ty::fun(arrow(&a, &b), Ty::fun(arrow(&b, &c), arrow(&a, &c)))
                        }
                        _ => Ty::fun(arrow(&b, &c), Ty::fun(arrow(&a, &b), arrow(&a, &c))),
                    };
                    Scheme::poly(vec![a.clone(), b.clone(), c.clone(), cat.clone()], ty)
                }

                // Text.HTML.TagSoup.Entity operations
                "Text.HTML.TagSoup.Entity.htmlEntities"
                | "Text.HTML.TagSoup.Entity.xmlEntities" => {
                    // [(String, String)]
                    let pair = Ty::Tuple(vec![
                        self.builtins.string_ty.clone(),
                        self.builtins.string_ty.clone(),
                    ]);
                    Scheme::mono(Ty::List(Box::new(pair)))
                }
                "Text.HTML.TagSoup.Entity.lookupEntity"
                | "Text.HTML.TagSoup.Entity.lookupNamedEntity" => {
                    // String -> [Tag String]  (permissive: String -> [a])
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(
                            self.builtins.string_ty.clone(),
                            Ty::List(Box::new(Ty::Var(a.clone()))),
                        ),
                    )
                }
                "Text.HTML.TagSoup.Entity.lookupNumericEntity" => {
                    // String -> Maybe Char (permissive)
                    let maybe_char = Ty::App(
                        Box::new(Ty::Con(self.builtins.maybe_con.clone())),
                        Box::new(Ty::Con(TyCon::new(Symbol::intern("Char"), Kind::Star))),
                    );
                    Scheme::mono(Ty::fun(self.builtins.string_ty.clone(), maybe_char))
                }
                "Text.HTML.TagSoup.Entity.escapeXML" => {
                    // String -> String
                    Scheme::mono(Ty::fun(
                        self.builtins.string_ty.clone(),
                        self.builtins.string_ty.clone(),
                    ))
                }

                // Commonmark.Entity operations
                "Commonmark.Entity.lookupEntity" | "Commonmark.lookupEntity" => {
                    // Text -> Maybe Text
                    let maybe_text = Ty::App(
                        Box::new(Ty::Con(self.builtins.maybe_con.clone())),
                        Box::new(self.builtins.text_ty.clone()),
                    );
                    Scheme::mono(Ty::fun(self.builtins.text_ty.clone(), maybe_text))
                }

                // Text.Pandoc.XML.Light types — constructors
                // Attr :: QName -> Text -> Attr
                "Attr" | "Text.Pandoc.XML.Light.Attr" | "Text.Pandoc.XML.Light.Types.Attr" => {
                    let qname_con = TyCon::new(Symbol::intern("QName"), Kind::Star);
                    let attr_con = TyCon::new(Symbol::intern("Attr"), Kind::Star);
                    Scheme::mono(Ty::fun(
                        Ty::Con(qname_con),
                        Ty::fun(self.builtins.text_ty.clone(), Ty::Con(attr_con)),
                    ))
                }
                // QName :: Text -> Maybe Text -> Maybe Text -> QName
                "QName" | "Text.Pandoc.XML.Light.QName" | "Text.Pandoc.XML.Light.Types.QName" => {
                    let qname_con = TyCon::new(Symbol::intern("QName"), Kind::Star);
                    let maybe_text = Ty::App(
                        Box::new(Ty::Con(self.builtins.maybe_con.clone())),
                        Box::new(self.builtins.text_ty.clone()),
                    );
                    Scheme::mono(Ty::fun(
                        self.builtins.text_ty.clone(),
                        Ty::fun(maybe_text.clone(), Ty::fun(maybe_text, Ty::Con(qname_con))),
                    ))
                }
                // Element :: QName -> [Attr] -> [Content] -> Maybe Integer -> Element
                "Element"
                | "Text.Pandoc.XML.Light.Element"
                | "Text.Pandoc.XML.Light.Types.Element" => {
                    let qname_con = TyCon::new(Symbol::intern("QName"), Kind::Star);
                    let attr_con = TyCon::new(Symbol::intern("Attr"), Kind::Star);
                    let content_con = TyCon::new(Symbol::intern("Content"), Kind::Star);
                    let element_con = TyCon::new(Symbol::intern("Element"), Kind::Star);
                    let maybe_int = Ty::App(
                        Box::new(Ty::Con(self.builtins.maybe_con.clone())),
                        Box::new(self.builtins.int_ty.clone()),
                    );
                    Scheme::mono(Ty::fun(
                        Ty::Con(qname_con),
                        Ty::fun(
                            Ty::List(Box::new(Ty::Con(attr_con))),
                            Ty::fun(
                                Ty::List(Box::new(Ty::Con(content_con))),
                                Ty::fun(maybe_int, Ty::Con(element_con)),
                            ),
                        ),
                    ))
                }
                // Elem :: Element -> Content
                "Elem" | "Text.Pandoc.XML.Light.Elem" | "Text.Pandoc.XML.Light.Types.Elem" => {
                    let element_con = TyCon::new(Symbol::intern("Element"), Kind::Star);
                    let content_con = TyCon::new(Symbol::intern("Content"), Kind::Star);
                    Scheme::mono(Ty::fun(Ty::Con(element_con), Ty::Con(content_con)))
                }
                // CRef :: Text -> Content
                "CRef" | "Text.Pandoc.XML.Light.CRef" | "Text.Pandoc.XML.Light.Types.CRef" => {
                    let content_con = TyCon::new(Symbol::intern("Content"), Kind::Star);
                    Scheme::mono(Ty::fun(self.builtins.text_ty.clone(), Ty::Con(content_con)))
                }
                // Text.Pandoc.XML.Light types and accessors
                "Text.Pandoc.XML.Light.elName"
                | "Text.Pandoc.XML.Light.Types.elName"
                | "Text.XML.Light.elName"
                | "elName" => {
                    // Element -> QName
                    let element_con = TyCon::new(Symbol::intern("Element"), Kind::Star);
                    let qname_con = TyCon::new(Symbol::intern("QName"), Kind::Star);
                    Scheme::mono(Ty::fun(Ty::Con(element_con), Ty::Con(qname_con)))
                }
                "Text.Pandoc.XML.Light.elAttribs"
                | "Text.Pandoc.XML.Light.Types.elAttribs"
                | "Text.XML.Light.elAttribs"
                | "elAttribs" => {
                    // Element -> [Attr]
                    let element_con = TyCon::new(Symbol::intern("Element"), Kind::Star);
                    let attr_con = TyCon::new(Symbol::intern("Attr"), Kind::Star);
                    Scheme::mono(Ty::fun(
                        Ty::Con(element_con),
                        Ty::List(Box::new(Ty::Con(attr_con))),
                    ))
                }
                "Text.Pandoc.XML.Light.elContent"
                | "Text.Pandoc.XML.Light.Types.elContent"
                | "Text.XML.Light.elContent"
                | "elContent" => {
                    // Element -> [Content]
                    let element_con = TyCon::new(Symbol::intern("Element"), Kind::Star);
                    let content_con = TyCon::new(Symbol::intern("Content"), Kind::Star);
                    Scheme::mono(Ty::fun(
                        Ty::Con(element_con),
                        Ty::List(Box::new(Ty::Con(content_con))),
                    ))
                }
                "Text.Pandoc.XML.Light.elChildren"
                | "Text.Pandoc.XML.Light.Types.elChildren"
                | "Text.XML.Light.elChildren"
                | "Text.XML.Light.Proc.elChildren"
                | "elChildren" => {
                    // Element -> [Element]  (elChildren = onlyElems . elContent, so it
                    // yields only the child *Elements*, not raw [Content]).
                    let element_con = TyCon::new(Symbol::intern("Element"), Kind::Star);
                    Scheme::mono(Ty::fun(
                        Ty::Con(element_con.clone()),
                        Ty::List(Box::new(Ty::Con(element_con))),
                    ))
                }
                "Text.Pandoc.XML.Light.qName"
                | "Text.Pandoc.XML.Light.Types.qName"
                | "Text.XML.Light.qName"
                | "qName" => {
                    // QName -> Text
                    let qname_con = TyCon::new(Symbol::intern("QName"), Kind::Star);
                    Scheme::mono(Ty::fun(Ty::Con(qname_con), self.builtins.text_ty.clone()))
                }
                "Text.Pandoc.XML.Light.qURI"
                | "Text.Pandoc.XML.Light.Types.qURI"
                | "Text.XML.Light.qURI"
                | "Text.Pandoc.XML.Light.qPrefix"
                | "Text.Pandoc.XML.Light.Types.qPrefix"
                | "qURI"
                | "qPrefix" => {
                    // QName -> Maybe Text
                    let qname_con = TyCon::new(Symbol::intern("QName"), Kind::Star);
                    let maybe_text = Ty::App(
                        Box::new(Ty::Con(self.builtins.maybe_con.clone())),
                        Box::new(self.builtins.text_ty.clone()),
                    );
                    Scheme::mono(Ty::fun(Ty::Con(qname_con), maybe_text))
                }
                "Text.Pandoc.XML.Light.attrKey"
                | "Text.Pandoc.XML.Light.Types.attrKey"
                | "attrKey" => {
                    // Attr -> QName
                    let attr_con = TyCon::new(Symbol::intern("Attr"), Kind::Star);
                    let qname_con = TyCon::new(Symbol::intern("QName"), Kind::Star);
                    Scheme::mono(Ty::fun(Ty::Con(attr_con), Ty::Con(qname_con)))
                }
                "Text.Pandoc.XML.Light.attrVal"
                | "Text.Pandoc.XML.Light.Types.attrVal"
                | "attrVal" => {
                    // Attr -> Text
                    let attr_con = TyCon::new(Symbol::intern("Attr"), Kind::Star);
                    Scheme::mono(Ty::fun(Ty::Con(attr_con), self.builtins.text_ty.clone()))
                }
                "Text.Pandoc.XML.Light.Proc.findAttr"
                | "Text.Pandoc.XML.Light.findAttr"
                | "Text.XML.Light.findAttr" => {
                    // QName -> Element -> Maybe Text (permissive: a -> b -> Maybe Text)
                    let maybe_text = Ty::App(
                        Box::new(Ty::Con(self.builtins.maybe_con.clone())),
                        Box::new(self.builtins.text_ty.clone()),
                    );
                    Scheme::poly(
                        vec![a.clone(), b.clone()],
                        Ty::fun(Ty::Var(a.clone()), Ty::fun(Ty::Var(b.clone()), maybe_text)),
                    )
                }
                "Text.Pandoc.XML.Light.Proc.findChild"
                | "Text.Pandoc.XML.Light.findChild"
                | "Text.Pandoc.XML.Light.Proc.findElement"
                | "Text.Pandoc.XML.Light.findElement"
                | "Text.XML.Light.findChild"
                | "Text.XML.Light.findElement" => {
                    // QName -> Element -> Maybe Element (permissive: a -> b -> Maybe b)
                    let maybe_b = Ty::App(
                        Box::new(Ty::Con(self.builtins.maybe_con.clone())),
                        Box::new(Ty::Var(b.clone())),
                    );
                    Scheme::poly(
                        vec![a.clone(), b.clone()],
                        Ty::fun(Ty::Var(a.clone()), Ty::fun(Ty::Var(b.clone()), maybe_b)),
                    )
                }
                "Text.Pandoc.XML.Light.Proc.findChildren"
                | "Text.Pandoc.XML.Light.findChildren"
                | "Text.Pandoc.XML.Light.Proc.filterChildren"
                | "Text.Pandoc.XML.Light.filterChildren"
                | "Text.XML.Light.findChildren" => {
                    // QName -> Element -> [Element] (permissive: a -> b -> [b])
                    Scheme::poly(
                        vec![a.clone(), b.clone()],
                        Ty::fun(
                            Ty::Var(a.clone()),
                            Ty::fun(Ty::Var(b.clone()), Ty::List(Box::new(Ty::Var(b.clone())))),
                        ),
                    )
                }
                "Text.Pandoc.XML.Light.Proc.strContent"
                | "Text.Pandoc.XML.Light.strContent"
                | "Text.XML.Light.strContent" => {
                    // Element -> Text (permissive: a -> Text)
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(Ty::Var(a.clone()), self.builtins.text_ty.clone()),
                    )
                }
                "Text.Pandoc.XML.Light.unqual"
                | "Text.Pandoc.XML.Light.Types.unqual"
                | "Text.XML.Light.unqual" => {
                    // Text -> QName (permissive: Text -> a)
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(self.builtins.text_ty.clone(), Ty::Var(a.clone())),
                    )
                }
                "Text.Pandoc.XML.Light.Output.showElement"
                | "Text.Pandoc.XML.Light.Output.ppElement"
                | "Text.Pandoc.XML.Light.Output.ppTopElement"
                | "Text.Pandoc.XML.Light.Output.showTopElement"
                | "Text.Pandoc.XML.Light.showElement"
                | "Text.Pandoc.XML.Light.ppElement"
                | "Text.Pandoc.XML.Light.ppTopElement"
                | "Text.XML.Light.showElement"
                | "Text.XML.Light.ppElement"
                | "Text.XML.Light.ppTopElement"
                | "Text.XML.Light.Output.ppElement"
                | "Text.XML.Light.Output.ppTopElement"
                | "Text.XML.Light.Output.showElement" => {
                    // Element -> Text (permissive: a -> Text)
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(Ty::Var(a.clone()), self.builtins.text_ty.clone()),
                    )
                }
                "Text.Pandoc.XML.Light.parseXML" | "Text.XML.Light.parseXML" => {
                    // Text -> [Content] (permissive: Text -> [a])
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(
                            self.builtins.text_ty.clone(),
                            Ty::List(Box::new(Ty::Var(a.clone()))),
                        ),
                    )
                }
                "Text.Pandoc.XML.Light.onlyElems" | "Text.XML.Light.onlyElems" => {
                    // [Content] -> [Element] (permissive: [a] -> [b])
                    Scheme::poly(
                        vec![a.clone(), b.clone()],
                        Ty::fun(
                            Ty::List(Box::new(Ty::Var(a.clone()))),
                            Ty::List(Box::new(Ty::Var(b.clone()))),
                        ),
                    )
                }
                "Text.Pandoc.XML.Light.add_attr" | "Text.XML.Light.add_attr" => {
                    // Attr -> Element -> Element (permissive: a -> b -> b)
                    Scheme::poly(
                        vec![a.clone(), b.clone()],
                        Ty::fun(
                            Ty::Var(a.clone()),
                            Ty::fun(Ty::Var(b.clone()), Ty::Var(b.clone())),
                        ),
                    )
                }
                "Text.Pandoc.XML.Light.add_attrs" | "Text.XML.Light.add_attrs" => {
                    // [Attr] -> Element -> Element (permissive: [a] -> b -> b)
                    Scheme::poly(
                        vec![a.clone(), b.clone()],
                        Ty::fun(
                            Ty::List(Box::new(Ty::Var(a.clone()))),
                            Ty::fun(Ty::Var(b.clone()), Ty::Var(b.clone())),
                        ),
                    )
                }
                "Text.Pandoc.XML.Light.Proc.filterChildrenName"
                | "Text.Pandoc.XML.Light.filterChildrenName" => {
                    // (QName -> Bool) -> Element -> [Element] (permissive: (a -> Bool) -> b -> [b])
                    Scheme::poly(
                        vec![a.clone(), b.clone()],
                        Ty::fun(
                            Ty::fun(Ty::Var(a.clone()), self.builtins.bool_ty.clone()),
                            Ty::fun(Ty::Var(b.clone()), Ty::List(Box::new(Ty::Var(b.clone())))),
                        ),
                    )
                }

                // Data.List operations (with typed stubs)
                "Data.List.isPrefixOf" | "Data.List.isSuffixOf" | "Data.List.isInfixOf" => {
                    // Eq a => [a] -> [a] -> Bool
                    let list_a = Ty::List(Box::new(Ty::Var(a.clone())));
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(
                            list_a.clone(),
                            Ty::fun(list_a, self.builtins.bool_ty.clone()),
                        ),
                    )
                }
                "Data.List.stripPrefix" => {
                    // Eq a => [a] -> [a] -> Maybe [a]
                    let list_a = Ty::List(Box::new(Ty::Var(a.clone())));
                    let maybe_list = Ty::App(
                        Box::new(Ty::Con(self.builtins.maybe_con.clone())),
                        Box::new(list_a.clone()),
                    );
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(list_a.clone(), Ty::fun(list_a, maybe_list)),
                    )
                }
                "Data.List.find" => {
                    // (a -> Bool) -> [a] -> Maybe a
                    let list_a = Ty::List(Box::new(Ty::Var(a.clone())));
                    let maybe_a = Ty::App(
                        Box::new(Ty::Con(self.builtins.maybe_con.clone())),
                        Box::new(Ty::Var(a.clone())),
                    );
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(
                            Ty::fun(Ty::Var(a.clone()), self.builtins.bool_ty.clone()),
                            Ty::fun(list_a, maybe_a),
                        ),
                    )
                }
                "Data.List.nub" | "Data.List.sort" | "Data.List.reverse" | "Data.List.tails"
                | "Data.List.inits" => {
                    // [a] -> [a] (nub, sort) or [a] -> [[a]] (tails, inits)
                    let list_a = Ty::List(Box::new(Ty::Var(a.clone())));
                    Scheme::poly(vec![a.clone()], Ty::fun(list_a.clone(), list_a))
                }
                "Data.List.intercalate" => {
                    // [a] -> [[a]] -> [a]
                    let list_a = Ty::List(Box::new(Ty::Var(a.clone())));
                    let list_list_a = Ty::List(Box::new(list_a.clone()));
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(list_a.clone(), Ty::fun(list_list_a, list_a)),
                    )
                }
                "Data.List.intersperse" => {
                    // a -> [a] -> [a]
                    let list_a = Ty::List(Box::new(Ty::Var(a.clone())));
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(Ty::Var(a.clone()), Ty::fun(list_a.clone(), list_a)),
                    )
                }
                "Data.List.partition" | "Data.List.span" | "Data.List.break" => {
                    // (a -> Bool) -> [a] -> ([a], [a])
                    let list_a = Ty::List(Box::new(Ty::Var(a.clone())));
                    let pair = Ty::Tuple(vec![list_a.clone(), list_a.clone()]);
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(
                            Ty::fun(Ty::Var(a.clone()), self.builtins.bool_ty.clone()),
                            Ty::fun(list_a, pair),
                        ),
                    )
                }
                "Data.List.sortBy" | "Data.List.nubBy" => {
                    // (a -> a -> Ordering) -> [a] -> [a]  /  (a -> a -> Bool) -> [a] -> [a]
                    let list_a = Ty::List(Box::new(Ty::Var(a.clone())));
                    Scheme::poly(
                        vec![a.clone(), b.clone()],
                        Ty::fun(
                            Ty::fun(
                                Ty::Var(a.clone()),
                                Ty::fun(Ty::Var(a.clone()), Ty::Var(b.clone())),
                            ),
                            Ty::fun(list_a.clone(), list_a),
                        ),
                    )
                }
                "Data.List.sortOn" => {
                    // Ord b => (a -> b) -> [a] -> [a]
                    let list_a = Ty::List(Box::new(Ty::Var(a.clone())));
                    Scheme::poly(
                        vec![a.clone(), b.clone()],
                        Ty::fun(
                            Ty::fun(Ty::Var(a.clone()), Ty::Var(b.clone())),
                            Ty::fun(list_a.clone(), list_a),
                        ),
                    )
                }
                "Data.List.group" => {
                    // Eq a => [a] -> [[a]]
                    let list_a = Ty::List(Box::new(Ty::Var(a.clone())));
                    let list_list_a = Ty::List(Box::new(list_a.clone()));
                    Scheme::poly(vec![a.clone()], Ty::fun(list_a, list_list_a))
                }
                "Data.List.groupBy" => {
                    // (a -> a -> Bool) -> [a] -> [[a]]
                    let list_a = Ty::List(Box::new(Ty::Var(a.clone())));
                    let list_list_a = Ty::List(Box::new(list_a.clone()));
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(
                            Ty::fun(
                                Ty::Var(a.clone()),
                                Ty::fun(Ty::Var(a.clone()), self.builtins.bool_ty.clone()),
                            ),
                            Ty::fun(list_a, list_list_a),
                        ),
                    )
                }
                "Data.List.delete" => {
                    // Eq a => a -> [a] -> [a]
                    let list_a = Ty::List(Box::new(Ty::Var(a.clone())));
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(Ty::Var(a.clone()), Ty::fun(list_a.clone(), list_a)),
                    )
                }
                "Data.List.union" | "Data.List.intersect" => {
                    // Eq a => [a] -> [a] -> [a]
                    let list_a = Ty::List(Box::new(Ty::Var(a.clone())));
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(list_a.clone(), Ty::fun(list_a.clone(), list_a)),
                    )
                }
                "Data.List.transpose" | "Data.List.subsequences" | "Data.List.permutations" => {
                    // [[a]] -> [[a]] or [a] -> [[a]]
                    let list_a = Ty::List(Box::new(Ty::Var(a.clone())));
                    let list_list_a = Ty::List(Box::new(list_a.clone()));
                    Scheme::poly(vec![a.clone()], Ty::fun(list_a, list_list_a))
                }
                "Data.List.foldl'" => {
                    // (b -> a -> b) -> b -> [a] -> b
                    let list_a = Ty::List(Box::new(Ty::Var(a.clone())));
                    Scheme::poly(
                        vec![a.clone(), b.clone()],
                        Ty::fun(
                            Ty::fun(
                                Ty::Var(b.clone()),
                                Ty::fun(Ty::Var(a.clone()), Ty::Var(b.clone())),
                            ),
                            Ty::fun(Ty::Var(b.clone()), Ty::fun(list_a, Ty::Var(b.clone()))),
                        ),
                    )
                }
                "Data.List.unfoldr" => {
                    // (b -> Maybe (a, b)) -> b -> [a]
                    let pair = Ty::Tuple(vec![Ty::Var(a.clone()), Ty::Var(b.clone())]);
                    let maybe_pair = Ty::App(
                        Box::new(Ty::Con(self.builtins.maybe_con.clone())),
                        Box::new(pair),
                    );
                    let list_a = Ty::List(Box::new(Ty::Var(a.clone())));
                    Scheme::poly(
                        vec![a.clone(), b.clone()],
                        Ty::fun(
                            Ty::fun(Ty::Var(b.clone()), maybe_pair),
                            Ty::fun(Ty::Var(b.clone()), list_a),
                        ),
                    )
                }
                "Data.List.genericLength" => {
                    // [a] -> b  (Num b)
                    let list_a = Ty::List(Box::new(Ty::Var(a.clone())));
                    Scheme::poly(
                        vec![a.clone(), b.clone()],
                        Ty::fun(list_a, Ty::Var(b.clone())),
                    )
                }

                // System.FilePath operations
                "System.FilePath.takeExtension"
                | "System.FilePath.dropExtension"
                | "System.FilePath.takeFileName"
                | "System.FilePath.takeDirectory"
                | "System.FilePath.takeBaseName"
                | "System.FilePath.dropTrailingPathSeparator" => {
                    // FilePath -> FilePath (String -> String)
                    Scheme::mono(Ty::fun(
                        self.builtins.string_ty.clone(),
                        self.builtins.string_ty.clone(),
                    ))
                }
                "System.FilePath.Posix.isAbsolute"
                | "System.FilePath.Windows.isAbsolute"
                | "System.FilePath.isAbsolute"
                | "System.FilePath.isValid"
                | "System.FilePath.isRelative"
                | "System.FilePath.hasExtension" => {
                    // FilePath -> Bool
                    Scheme::mono(Ty::fun(
                        self.builtins.string_ty.clone(),
                        self.builtins.bool_ty.clone(),
                    ))
                }
                "System.FilePath.Posix.combine"
                | "System.FilePath.Windows.combine"
                | "System.FilePath.combine"
                | "System.FilePath.</>"
                | "System.FilePath.addExtension"
                | "System.FilePath.replaceExtension"
                | "System.FilePath.replaceFileName"
                | "System.FilePath.replaceDirectory" => {
                    // FilePath -> FilePath -> FilePath
                    Scheme::mono(Ty::fun(
                        self.builtins.string_ty.clone(),
                        Ty::fun(
                            self.builtins.string_ty.clone(),
                            self.builtins.string_ty.clone(),
                        ),
                    ))
                }
                "System.FilePath.Posix.splitPath"
                | "System.FilePath.Windows.splitPath"
                | "System.FilePath.splitPath"
                | "System.FilePath.splitDirectories" => {
                    // FilePath -> [FilePath]
                    let list_str = Ty::List(Box::new(self.builtins.string_ty.clone()));
                    Scheme::mono(Ty::fun(self.builtins.string_ty.clone(), list_str))
                }

                // Text.Printf (permissive)
                "Text.Printf.printf" | "Text.Printf.hPrintf" | "Text.Printf.sprintf" => {
                    // a -> b (very permissive — printf is polyvariadic)
                    Scheme::poly(
                        vec![a.clone(), b.clone()],
                        Ty::fun(Ty::Var(a.clone()), Ty::Var(b.clone())),
                    )
                }

                // Network.URI operations
                "Network.URI.escapeURIString" => {
                    // (Char -> Bool) -> String -> String
                    Scheme::mono(Ty::fun(
                        Ty::fun(self.builtins.char_ty.clone(), self.builtins.bool_ty.clone()),
                        Ty::fun(
                            self.builtins.string_ty.clone(),
                            self.builtins.string_ty.clone(),
                        ),
                    ))
                }
                "Network.URI.unEscapeString" => {
                    // String -> String
                    Scheme::mono(Ty::fun(
                        self.builtins.string_ty.clone(),
                        self.builtins.string_ty.clone(),
                    ))
                }
                "Network.URI.parseURI"
                | "Network.URI.parseURIReference"
                | "Network.URI.parseRelativeReference"
                | "Network.URI.parseAbsoluteURI" => {
                    // String -> Maybe URI  (use a -> Maybe a as stub)
                    let maybe_a = Ty::App(
                        Box::new(Ty::Con(self.builtins.maybe_con.clone())),
                        Box::new(Ty::Var(a.clone())),
                    );
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(self.builtins.string_ty.clone(), maybe_a),
                    )
                }
                "Network.URI.isURI"
                | "Network.URI.isAbsoluteURI"
                | "Network.URI.isRelativeReference"
                | "Network.URI.isURIReference" => {
                    // String -> Bool
                    Scheme::mono(Ty::fun(
                        self.builtins.string_ty.clone(),
                        self.builtins.bool_ty.clone(),
                    ))
                }
                "Network.URI.uriScheme"
                | "Network.URI.uriPath"
                | "Network.URI.uriQuery"
                | "Network.URI.uriFragment"
                | "Network.URI.uriRegName"
                | "Network.URI.uriUserInfo"
                | "Network.URI.uriPort" => {
                    // a -> String (record selector, permissive)
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(Ty::Var(a.clone()), self.builtins.string_ty.clone()),
                    )
                }
                "Network.URI.uriAuthority" => {
                    // a -> Maybe b (permissive)
                    let maybe_b = Ty::App(
                        Box::new(Ty::Con(self.builtins.maybe_con.clone())),
                        Box::new(Ty::Var(b.clone())),
                    );
                    Scheme::poly(
                        vec![a.clone(), b.clone()],
                        Ty::fun(Ty::Var(a.clone()), maybe_b),
                    )
                }

                // Network.HTTP.Types operations
                "Network.HTTP.Types.urlEncode" | "Network.HTTP.Types.urlDecode" => {
                    // Bool -> ByteString -> ByteString
                    Scheme::mono(Ty::fun(
                        self.builtins.bool_ty.clone(),
                        Ty::fun(
                            self.builtins.bytestring_ty.clone(),
                            self.builtins.bytestring_ty.clone(),
                        ),
                    ))
                }

                // Data.ByteString.Base64 operations
                "Data.ByteString.Base64.encode" | "Data.ByteString.Base64.decodeLenient" => {
                    // ByteString -> ByteString
                    Scheme::mono(Ty::fun(
                        self.builtins.bytestring_ty.clone(),
                        self.builtins.bytestring_ty.clone(),
                    ))
                }
                "Data.ByteString.Base64.decode" => {
                    // ByteString -> Either String ByteString
                    let either_ty = Ty::App(
                        Box::new(Ty::App(
                            Box::new(Ty::Con(self.builtins.either_con.clone())),
                            Box::new(self.builtins.string_ty.clone()),
                        )),
                        Box::new(self.builtins.bytestring_ty.clone()),
                    );
                    Scheme::mono(Ty::fun(self.builtins.bytestring_ty.clone(), either_ty))
                }

                // Data.Attoparsec.Text operations (use permissive a -> b for most)
                "Data.Attoparsec.Text.string" => {
                    // Text -> Parser Text (use Text -> a as stub)
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(self.builtins.text_ty.clone(), Ty::Var(a.clone())),
                    )
                }
                "Data.Attoparsec.Text.char" => {
                    // Char -> Parser Char (use Char -> a as stub)
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(self.builtins.char_ty.clone(), Ty::Var(a.clone())),
                    )
                }
                "Data.Attoparsec.Text.satisfy" | "Data.Attoparsec.Text.satisfyWith" => {
                    // (Char -> Bool) -> Parser Char (use (Char -> Bool) -> a)
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(
                            Ty::fun(self.builtins.char_ty.clone(), self.builtins.bool_ty.clone()),
                            Ty::Var(a.clone()),
                        ),
                    )
                }
                "Data.Attoparsec.Text.takeWhile"
                | "Data.Attoparsec.Text.takeWhile1"
                | "Data.Attoparsec.Text.skipWhile"
                | "Data.Attoparsec.Text.takeTill" => {
                    // (Char -> Bool) -> Parser Text (use (Char -> Bool) -> a)
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(
                            Ty::fun(self.builtins.char_ty.clone(), self.builtins.bool_ty.clone()),
                            Ty::Var(a.clone()),
                        ),
                    )
                }
                "Data.Attoparsec.Text.parseOnly" => {
                    // Parser a -> Text -> Either String a
                    let either_ty = Ty::App(
                        Box::new(Ty::App(
                            Box::new(Ty::Con(self.builtins.either_con.clone())),
                            Box::new(self.builtins.string_ty.clone()),
                        )),
                        Box::new(Ty::Var(a.clone())),
                    );
                    Scheme::poly(
                        vec![a.clone(), b.clone()],
                        Ty::fun(
                            Ty::Var(b.clone()),
                            Ty::fun(self.builtins.text_ty.clone(), either_ty),
                        ),
                    )
                }
                "Data.Attoparsec.Text.endOfInput" | "Data.Attoparsec.Text.endOfLine" => {
                    // Parser () — use a as stub
                    Scheme::poly(vec![a.clone()], Ty::Var(a.clone()))
                }
                "Data.Attoparsec.Text.inClass" | "Data.Attoparsec.Text.notInClass" => {
                    // String -> Char -> Bool
                    Scheme::mono(Ty::fun(
                        self.builtins.string_ty.clone(),
                        Ty::fun(self.builtins.char_ty.clone(), self.builtins.bool_ty.clone()),
                    ))
                }
                "Data.Attoparsec.Text.option" => {
                    // a -> Parser a -> Parser a (use a -> a -> a as permissive stub)
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(
                            Ty::Var(a.clone()),
                            Ty::fun(Ty::Var(a.clone()), Ty::Var(a.clone())),
                        ),
                    )
                }

                // Text.Parsec operations
                "Text.Parsec.Prim.getPosition"
                | "Text.Parsec.getPosition"
                | "Text.Parsec.Pos.getPosition" => {
                    // m SourcePos (use a as stub)
                    Scheme::poly(vec![a.clone()], Ty::Var(a.clone()))
                }
                "Text.Parsec.Prim.getInput" | "Text.Parsec.getInput" => {
                    // m s (use a as stub)
                    Scheme::poly(vec![a.clone()], Ty::Var(a.clone()))
                }
                "Text.Parsec.Prim.setInput" | "Text.Parsec.setInput" => {
                    // s -> m () (use a -> b as stub)
                    Scheme::poly(
                        vec![a.clone(), b.clone()],
                        Ty::fun(Ty::Var(a.clone()), Ty::Var(b.clone())),
                    )
                }
                "Text.Parsec.Prim.setPosition"
                | "Text.Parsec.setPosition"
                | "Text.Parsec.Pos.setPosition" => {
                    // SourcePos -> m () (use a -> b as stub)
                    Scheme::poly(
                        vec![a.clone(), b.clone()],
                        Ty::fun(Ty::Var(a.clone()), Ty::Var(b.clone())),
                    )
                }
                "Text.Parsec.Pos.newPos" => {
                    // String -> Int -> Int -> SourcePos (use String -> Int -> Int -> a)
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(
                            self.builtins.string_ty.clone(),
                            Ty::fun(
                                self.builtins.int_ty.clone(),
                                Ty::fun(self.builtins.int_ty.clone(), Ty::Var(a.clone())),
                            ),
                        ),
                    )
                }
                "Text.Parsec.Pos.sourceLine" | "Text.Parsec.Pos.sourceColumn" => {
                    // SourcePos -> Int (use a -> Int)
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(Ty::Var(a.clone()), self.builtins.int_ty.clone()),
                    )
                }
                "Text.Parsec.Pos.sourceName" => {
                    // SourcePos -> String (use a -> String)
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(Ty::Var(a.clone()), self.builtins.string_ty.clone()),
                    )
                }
                "Text.Parsec.Pos.incSourceLine" | "Text.Parsec.Pos.incSourceColumn" => {
                    // SourcePos -> Int -> SourcePos (use a -> Int -> a)
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(
                            Ty::Var(a.clone()),
                            Ty::fun(self.builtins.int_ty.clone(), Ty::Var(a.clone())),
                        ),
                    )
                }
                "Text.Parsec.Pos.setSourceLine" | "Text.Parsec.Pos.setSourceColumn" => {
                    // SourcePos -> Int -> SourcePos (use a -> Int -> a)
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(
                            Ty::Var(a.clone()),
                            Ty::fun(self.builtins.int_ty.clone(), Ty::Var(a.clone())),
                        ),
                    )
                }
                "Text.Parsec.Pos.setSourceName" => {
                    // SourcePos -> String -> SourcePos (use a -> String -> a)
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(
                            Ty::Var(a.clone()),
                            Ty::fun(self.builtins.string_ty.clone(), Ty::Var(a.clone())),
                        ),
                    )
                }
                "Text.Parsec.Char.letter"
                | "Text.Parsec.Char.digit"
                | "Text.Parsec.Char.anyChar"
                | "Text.Parsec.Char.space"
                | "Text.Parsec.Char.upper"
                | "Text.Parsec.Char.lower"
                | "Text.Parsec.Char.alphaNum"
                | "Text.Parsec.Char.newline" => {
                    // Parser Char (use a as stub)
                    Scheme::poly(vec![a.clone()], Ty::Var(a.clone()))
                }
                "Text.Parsec.Char.char" => {
                    // Char -> Parser Char (use Char -> a)
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(self.builtins.char_ty.clone(), Ty::Var(a.clone())),
                    )
                }
                "Text.Parsec.Char.string" => {
                    // String -> Parser String (use String -> a)
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(self.builtins.string_ty.clone(), Ty::Var(a.clone())),
                    )
                }
                "Text.Parsec.Char.satisfy"
                | "Text.Parsec.Char.noneOf"
                | "Text.Parsec.Char.oneOf" => {
                    // (Char -> Bool) -> Parser Char or String -> Parser Char (use a -> b)
                    Scheme::poly(
                        vec![a.clone(), b.clone()],
                        Ty::fun(Ty::Var(a.clone()), Ty::Var(b.clone())),
                    )
                }
                "Text.Parsec.Combinator.many1"
                | "Text.Parsec.Combinator.skipMany"
                | "Text.Parsec.Combinator.skipMany1"
                | "Text.Parsec.Combinator.optional"
                | "optionMaybe" => {
                    // Parser a -> Parser [a] (use a -> b as permissive)
                    Scheme::poly(
                        vec![a.clone(), b.clone()],
                        Ty::fun(Ty::Var(a.clone()), Ty::Var(b.clone())),
                    )
                }
                // Unqualified `optional`: the builtin (DefKind::Value)
                // otherwise keeps whatever scheme `register_primitive_ops`
                // assigns its DefId (builtin-list drift once made it `[Char]
                // -> Bool`). This is Control.Applicative's;
                // parsec's `f a -> f ()` is compiled from its own source.
                "optional" => {
                    let f = TyVar::new(
                        0xFFFF_0A10,
                        Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star)),
                    );
                    let f_of = |t: Ty| Ty::App(Box::new(Ty::Var(f.clone())), Box::new(t));
                    Scheme::poly(
                        vec![f.clone(), a.clone()],
                        Ty::fun(
                            f_of(Ty::Var(a.clone())),
                            f_of(Ty::App(
                                Box::new(Ty::Con(self.builtins.maybe_con.clone())),
                                Box::new(Ty::Var(a.clone())),
                            )),
                        ),
                    )
                }
                "Text.Parsec.Combinator.choice" => {
                    // [Parser a] -> Parser a (use [a] -> a as permissive)
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(Ty::List(Box::new(Ty::Var(a.clone()))), Ty::Var(a.clone())),
                    )
                }
                "Text.Parsec.Combinator.try"
                | "Text.Parsec.try"
                | "Text.Parsec.Prim.try"
                | "Text.Parsec.Combinator.lookAhead" => {
                    // Parser a -> Parser a (use a -> a)
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(Ty::Var(a.clone()), Ty::Var(a.clone())),
                    )
                }
                "Text.Parsec.Combinator.between" => {
                    // Parser open -> Parser close -> Parser a -> Parser a (use a -> a -> b -> b)
                    Scheme::poly(
                        vec![a.clone(), b.clone()],
                        Ty::fun(
                            Ty::Var(a.clone()),
                            Ty::fun(
                                Ty::Var(a.clone()),
                                Ty::fun(Ty::Var(b.clone()), Ty::Var(b.clone())),
                            ),
                        ),
                    )
                }
                "Text.Parsec.Combinator.sepBy"
                | "Text.Parsec.Combinator.sepBy1"
                | "Text.Parsec.Combinator.endBy"
                | "Text.Parsec.Combinator.endBy1"
                | "Text.Parsec.Combinator.sepEndBy"
                | "Text.Parsec.Combinator.sepEndBy1" => {
                    // Parser a -> Parser sep -> Parser [a] (use a -> b -> c as permissive)
                    Scheme::poly(
                        vec![a.clone(), b.clone(), c.clone()],
                        Ty::fun(
                            Ty::Var(a.clone()),
                            Ty::fun(Ty::Var(b.clone()), Ty::Var(c.clone())),
                        ),
                    )
                }
                "Text.Parsec.Combinator.count" => {
                    // Int -> Parser a -> Parser [a] (use Int -> a -> b)
                    Scheme::poly(
                        vec![a.clone(), b.clone()],
                        Ty::fun(
                            self.builtins.int_ty.clone(),
                            Ty::fun(Ty::Var(a.clone()), Ty::Var(b.clone())),
                        ),
                    )
                }
                "Text.Parsec.Combinator.option" | "Text.Parsec.Combinator.optionMaybe" => {
                    // a -> Parser a -> Parser a (use a -> a -> a)
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(
                            Ty::Var(a.clone()),
                            Ty::fun(Ty::Var(a.clone()), Ty::Var(a.clone())),
                        ),
                    )
                }
                "Text.Parsec.Combinator.notFollowedBy" | "Text.Parsec.Combinator.eof" => {
                    // Parser a -> Parser () or Parser () (use a -> b or a)
                    Scheme::poly(
                        vec![a.clone(), b.clone()],
                        Ty::fun(Ty::Var(a.clone()), Ty::Var(b.clone())),
                    )
                }
                "Text.Parsec.Combinator.manyTill"
                | "Text.Parsec.Combinator.chainl1"
                | "Text.Parsec.Combinator.chainr1" => {
                    // a -> b -> c (permissive)
                    Scheme::poly(
                        vec![a.clone(), b.clone(), c.clone()],
                        Ty::fun(
                            Ty::Var(a.clone()),
                            Ty::fun(Ty::Var(b.clone()), Ty::Var(c.clone())),
                        ),
                    )
                }
                "Text.Parsec.Prim.runParser"
                | "Text.Parsec.Prim.runParserT"
                | "Text.Parsec.runParser"
                | "Text.Parsec.runParserT"
                | "Text.Parsec.Prim.parse"
                | "Text.Parsec.parse" => {
                    // a -> b -> c -> d (permissive)
                    Scheme::poly(
                        vec![a.clone(), b.clone(), c.clone()],
                        Ty::fun(
                            Ty::Var(a.clone()),
                            Ty::fun(Ty::Var(b.clone()), Ty::Var(c.clone())),
                        ),
                    )
                }
                "Text.Parsec.Prim.tokenPrim" | "Text.Parsec.tokenPrim" => {
                    // a -> b -> c -> d (permissive)
                    Scheme::poly(
                        vec![a.clone(), b.clone(), c.clone()],
                        Ty::fun(
                            Ty::Var(a.clone()),
                            Ty::fun(Ty::Var(b.clone()), Ty::Var(c.clone())),
                        ),
                    )
                }
                "Text.Parsec.Prim.updateParserState" | "Text.Parsec.updateParserState" => {
                    // (State -> State) -> m () (use (a -> a) -> b as stub)
                    Scheme::poly(
                        vec![a.clone(), b.clone()],
                        Ty::fun(
                            Ty::fun(Ty::Var(a.clone()), Ty::Var(a.clone())),
                            Ty::Var(b.clone()),
                        ),
                    )
                }
                "Text.Parsec.Prim.getState" | "Text.Parsec.getState" => {
                    // m s (use a as stub)
                    Scheme::poly(vec![a.clone()], Ty::Var(a.clone()))
                }
                "Text.Parsec.Prim.putState"
                | "Text.Parsec.putState"
                | "Text.Parsec.Prim.modifyState"
                | "Text.Parsec.modifyState" => {
                    // s -> m () or (s -> s) -> m () (use a -> b)
                    Scheme::poly(
                        vec![a.clone(), b.clone()],
                        Ty::fun(Ty::Var(a.clone()), Ty::Var(b.clone())),
                    )
                }

                // STM functions — need proper polymorphic types for
                // applicative chains like `E <$> newTVarIO 0 <*> newTVarIO True`
                "newTVarIO" => {
                    // newTVarIO :: a -> IO (TVar a)
                    let tvar_con = TyCon::new(
                        Symbol::intern("TVar"),
                        Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star)),
                    );
                    let tvar_a = Ty::App(Box::new(Ty::Con(tvar_con)), Box::new(Ty::Var(a.clone())));
                    let io_tvar_a = Ty::App(
                        Box::new(Ty::Con(self.builtins.io_con.clone())),
                        Box::new(tvar_a),
                    );
                    Scheme::poly(vec![a.clone()], Ty::fun(Ty::Var(a.clone()), io_tvar_a))
                }
                "newTVar" => {
                    // newTVar :: a -> STM (TVar a)
                    let tvar_con = TyCon::new(
                        Symbol::intern("TVar"),
                        Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star)),
                    );
                    let stm_con = TyCon::new(
                        Symbol::intern("STM"),
                        Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star)),
                    );
                    let tvar_a = Ty::App(Box::new(Ty::Con(tvar_con)), Box::new(Ty::Var(a.clone())));
                    let stm_tvar_a = Ty::App(Box::new(Ty::Con(stm_con)), Box::new(tvar_a));
                    Scheme::poly(vec![a.clone()], Ty::fun(Ty::Var(a.clone()), stm_tvar_a))
                }
                "readTVar" => {
                    // readTVar :: TVar a -> STM a
                    let tvar_con = TyCon::new(
                        Symbol::intern("TVar"),
                        Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star)),
                    );
                    let stm_con = TyCon::new(
                        Symbol::intern("STM"),
                        Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star)),
                    );
                    let tvar_a = Ty::App(Box::new(Ty::Con(tvar_con)), Box::new(Ty::Var(a.clone())));
                    let stm_a = Ty::App(Box::new(Ty::Con(stm_con)), Box::new(Ty::Var(a.clone())));
                    Scheme::poly(vec![a.clone()], Ty::fun(tvar_a, stm_a))
                }
                "readTVarIO" => {
                    // readTVarIO :: TVar a -> IO a
                    let tvar_con = TyCon::new(
                        Symbol::intern("TVar"),
                        Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star)),
                    );
                    let tvar_a = Ty::App(Box::new(Ty::Con(tvar_con)), Box::new(Ty::Var(a.clone())));
                    let io_a = Ty::App(
                        Box::new(Ty::Con(self.builtins.io_con.clone())),
                        Box::new(Ty::Var(a.clone())),
                    );
                    Scheme::poly(vec![a.clone()], Ty::fun(tvar_a, io_a))
                }
                "writeTVar" => {
                    // writeTVar :: TVar a -> a -> STM ()
                    let tvar_con = TyCon::new(
                        Symbol::intern("TVar"),
                        Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star)),
                    );
                    let stm_con = TyCon::new(
                        Symbol::intern("STM"),
                        Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star)),
                    );
                    let tvar_a = Ty::App(Box::new(Ty::Con(tvar_con)), Box::new(Ty::Var(a.clone())));
                    let stm_unit = Ty::App(Box::new(Ty::Con(stm_con)), Box::new(Ty::Tuple(vec![])));
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(tvar_a, Ty::fun(Ty::Var(a.clone()), stm_unit)),
                    )
                }
                "modifyTVar" | "modifyTVar'" => {
                    // modifyTVar :: TVar a -> (a -> a) -> STM ()
                    let tvar_con = TyCon::new(
                        Symbol::intern("TVar"),
                        Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star)),
                    );
                    let stm_con = TyCon::new(
                        Symbol::intern("STM"),
                        Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star)),
                    );
                    let tvar_a = Ty::App(Box::new(Ty::Con(tvar_con)), Box::new(Ty::Var(a.clone())));
                    let stm_unit = Ty::App(Box::new(Ty::Con(stm_con)), Box::new(Ty::Tuple(vec![])));
                    let a_to_a = Ty::fun(Ty::Var(a.clone()), Ty::Var(a.clone()));
                    Scheme::poly(vec![a.clone()], Ty::fun(tvar_a, Ty::fun(a_to_a, stm_unit)))
                }
                "atomically" => {
                    // atomically :: STM a -> IO a
                    let stm_con = TyCon::new(
                        Symbol::intern("STM"),
                        Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star)),
                    );
                    let stm_a = Ty::App(Box::new(Ty::Con(stm_con)), Box::new(Ty::Var(a.clone())));
                    let io_a = Ty::App(
                        Box::new(Ty::Con(self.builtins.io_con.clone())),
                        Box::new(Ty::Var(a.clone())),
                    );
                    Scheme::poly(vec![a.clone()], Ty::fun(stm_a, io_a))
                }

                // Numeric conversion functions: (RealFrac a, Integral b) => a -> b
                "round" | "truncate" | "ceiling" | "floor" => Scheme::poly(
                    vec![a.clone(), b.clone()],
                    Ty::fun(Ty::Var(a.clone()), Ty::Var(b.clone())),
                ),
                // fromIntegral :: (Integral a, Num b) => a -> b
                // realToFrac :: (Real a, Fractional b) => a -> b
                "realToFrac" => Scheme::poly(
                    vec![a.clone(), b.clone()],
                    Ty::fun(Ty::Var(a.clone()), Ty::Var(b.clone())),
                ),
                // toRational :: Real a => a -> Rational. Typed `a -> b`, the
                // result had no type, and a tuple holding it showed its other
                // components as raw words (`(toRational x, d)` printed the
                // Double's bits).
                "toRational" => Scheme::poly(
                    vec![a.clone()],
                    Ty::fun(Ty::Var(a.clone()), self.builtins.rational_ty.clone()),
                ),

                // Aeson operators — need polymorphic types for applicative parsing
                ".:?" | ".:" => {
                    // (.:?) :: FromJSON a => Object -> Key -> Parser (Maybe a)
                    // (.:)  :: FromJSON a => Object -> Key -> Parser a
                    // Simplified: a -> b -> c (polymorphic in all three)
                    Scheme::poly(
                        vec![a.clone(), b.clone(), c.clone()],
                        Ty::fun(
                            Ty::Var(a.clone()),
                            Ty::fun(Ty::Var(b.clone()), Ty::Var(c.clone())),
                        ),
                    )
                }
                ".!=" => {
                    // (.!=) :: Parser (Maybe a) -> a -> Parser a
                    // Simplified: a -> b -> c (polymorphic)
                    Scheme::poly(
                        vec![a.clone(), b.clone(), c.clone()],
                        Ty::fun(
                            Ty::Var(a.clone()),
                            Ty::fun(Ty::Var(b.clone()), Ty::Var(c.clone())),
                        ),
                    )
                }
                ".=" => {
                    // (.=) :: ToJSON v => Key -> v -> Pair
                    Scheme::poly(
                        vec![a.clone(), b.clone(), c.clone()],
                        Ty::fun(
                            Ty::Var(a.clone()),
                            Ty::fun(Ty::Var(b.clone()), Ty::Var(c.clone())),
                        ),
                    )
                }
                "withObject" => {
                    // withObject :: String -> (Object -> Parser a) -> Value -> Parser a
                    Scheme::poly(
                        vec![a.clone(), b.clone()],
                        Ty::fun(
                            Ty::Var(a.clone()),
                            Ty::fun(Ty::Var(b.clone()), Ty::Var(b.clone())),
                        ),
                    )
                }

                // Options.Applicative functions — need polymorphic types
                // Guard with StubValue to avoid matching user-defined functions with common names
                // NOTE: `optional` is handled unconditionally by the parser-combinator
                // arm above (it must fire for the builtin `DefKind::Value` too), so it
                // is intentionally not repeated here.
                "strOption" | "strArgument" | "switch" | "flag" | "flag'" | "argument" | "many"
                | "some" | "execParser" | "info" | "infoOption" | "helper" | "fullDesc"
                | "progDesc" | "header" | "footer" | "long" | "short" | "metavar" | "value"
                | "showDefault" | "help" | "command" | "subparser" | "hsubparser" | "str"
                | "auto" | "customExecParser" | "<**>"
                    if def_info.kind == DefKind::StubValue =>
                {
                    // Permissive: a -> b
                    Scheme::poly(
                        vec![a.clone(), b.clone()],
                        Ty::fun(Ty::Var(a.clone()), Ty::Var(b.clone())),
                    )
                }
                // The `System.IO.Error` predicates: IOError -> Bool. Their
                // result type is what lets `show` and `&&` treat it as a Bool.
                "isDoesNotExistError"
                | "isAlreadyExistsError"
                | "isPermissionError"
                | "isUserError"
                | "isEOFError"
                | "isFullError"
                | "isAlreadyInUseError"
                | "isIllegalOperation"
                    if def_info.kind == DefKind::StubValue =>
                {
                    Scheme::poly(
                        vec![a.clone()],
                        Ty::fun(Ty::Var(a.clone()), self.builtins.bool_ty.clone()),
                    )
                }
                "option" | "maybeReader" if def_info.kind == DefKind::StubValue => {
                    // option :: ReadM a -> Mod OptionFields a -> Parser a
                    // Needs at least a -> b -> c to avoid sharing
                    Scheme::poly(
                        vec![a.clone(), b.clone(), c.clone()],
                        Ty::fun(
                            Ty::Var(a.clone()),
                            Ty::fun(Ty::Var(b.clone()), Ty::Var(c.clone())),
                        ),
                    )
                }

                // Options.Applicative: eitherReader :: (String -> Either String a) -> ReadM a
                "eitherReader" if def_info.kind == DefKind::StubValue => {
                    let readm_con = TyCon::new(
                        Symbol::intern("ReadM"),
                        Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star)),
                    );
                    let either_con = TyCon::new(
                        Symbol::intern("Either"),
                        Kind::Arrow(
                            Box::new(Kind::Star),
                            Box::new(Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star))),
                        ),
                    );
                    let string_ty = Ty::List(Box::new(Ty::Con(self.builtins.char_con.clone())));
                    let either_string_a = Ty::App(
                        Box::new(Ty::App(
                            Box::new(Ty::Con(either_con)),
                            Box::new(string_ty.clone()),
                        )),
                        Box::new(Ty::Var(a.clone())),
                    );
                    let func_ty = Ty::fun(string_ty, either_string_a);
                    let readm_a =
                        Ty::App(Box::new(Ty::Con(readm_con)), Box::new(Ty::Var(a.clone())));
                    Scheme::poly(vec![a.clone()], Ty::fun(func_ty, readm_a))
                }

                // State-monad runners. An explicit `import Control.Monad.State
                // (evalStateT)` gives the name a FRESH import DefId (the lowerer
                // rebinds to dodge cross-function DefId sharing), which the
                // DefId-keyed transformer schemes in register_transformer_ops
                // never reach — so without these arms the runner got a
                // permissive `forall t. t`, and the state type never linked to
                // the `StateT s m a` argument (`flip evalStateT def` left
                // `def :: Default s => s` unresolved → `stub: def`).
                "evalStateT" | "execStateT" | "runStateT" => {
                    let m_kind = Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star));
                    let s = TyVar::new_star(0xFFF0_0001);
                    let a = TyVar::new_star(0xFFF0_0002);
                    let m = TyVar::new(0xFFF0_0003, m_kind.clone());
                    let state_t_con = TyCon::new(
                        Symbol::intern("StateT"),
                        Kind::Arrow(
                            Box::new(Kind::Star),
                            Box::new(Kind::Arrow(Box::new(m_kind.clone()), Box::new(m_kind))),
                        ),
                    );
                    // StateT s m a
                    let state_t = Ty::App(
                        Box::new(Ty::App(
                            Box::new(Ty::App(
                                Box::new(Ty::Con(state_t_con)),
                                Box::new(Ty::Var(s.clone())),
                            )),
                            Box::new(Ty::Var(m.clone())),
                        )),
                        Box::new(Ty::Var(a.clone())),
                    );
                    // result inside m: evalStateT -> a, execStateT -> s, runStateT -> (a,s)
                    let inner = match name {
                        "execStateT" => Ty::Var(s.clone()),
                        "runStateT" => Ty::Tuple(vec![Ty::Var(a.clone()), Ty::Var(s.clone())]),
                        _ => Ty::Var(a.clone()),
                    };
                    let m_inner = Ty::App(Box::new(Ty::Var(m.clone())), Box::new(inner));
                    Scheme::poly(
                        vec![s.clone(), a.clone(), m.clone()],
                        Ty::fun(state_t, Ty::fun(Ty::Var(s.clone()), m_inner)),
                    )
                }

                // runExceptT :: ExceptT e m a -> m (Either e a). Same
                // import-rebind permissive-scheme trap as the State runners —
                // and pandoc's `flip evalStateT def $ runExceptT $ unPandocIO
                // ma` needs runExceptT's result to be a concrete
                // `StateT CommonState IO …` so `def`'s state type resolves.
                "runExceptT" => {
                    let m_kind = Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star));
                    let e = TyVar::new_star(0xFFF0_0011);
                    let a = TyVar::new_star(0xFFF0_0012);
                    let m = TyVar::new(0xFFF0_0013, m_kind.clone());
                    let except_t_con = TyCon::new(
                        Symbol::intern("ExceptT"),
                        Kind::Arrow(
                            Box::new(Kind::Star),
                            Box::new(Kind::Arrow(Box::new(m_kind.clone()), Box::new(m_kind))),
                        ),
                    );
                    let except_t = Ty::App(
                        Box::new(Ty::App(
                            Box::new(Ty::App(
                                Box::new(Ty::Con(except_t_con)),
                                Box::new(Ty::Var(e.clone())),
                            )),
                            Box::new(Ty::Var(m.clone())),
                        )),
                        Box::new(Ty::Var(a.clone())),
                    );
                    let either_con = TyCon::new(
                        Symbol::intern("Either"),
                        Kind::Arrow(
                            Box::new(Kind::Star),
                            Box::new(Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star))),
                        ),
                    );
                    let either_ea = Ty::App(
                        Box::new(Ty::App(
                            Box::new(Ty::Con(either_con)),
                            Box::new(Ty::Var(e.clone())),
                        )),
                        Box::new(Ty::Var(a.clone())),
                    );
                    let m_either = Ty::App(Box::new(Ty::Var(m.clone())), Box::new(either_ea));
                    Scheme::poly(
                        vec![e.clone(), a.clone(), m.clone()],
                        Ty::fun(except_t, m_either),
                    )
                }

                // runReaderT :: ReaderT r m a -> r -> m a. Same import-rebind
                // permissive-scheme trap as the State runners and runExceptT:
                // without an arm here `runReaderT (f ()) 0` typed its argument
                // as a bare variable, so a constrained `f :: Monad m => …`
                // never learned its monad was `ReaderT r IO` and no dictionary
                // could be resolved for it.
                "runReaderT" => {
                    let m_kind = Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star));
                    let r = TyVar::new_star(0xFFF0_0021);
                    let a = TyVar::new_star(0xFFF0_0022);
                    let m = TyVar::new(0xFFF0_0023, m_kind.clone());
                    let reader_t_con = TyCon::new(
                        Symbol::intern("ReaderT"),
                        Kind::Arrow(
                            Box::new(Kind::Star),
                            Box::new(Kind::Arrow(Box::new(m_kind.clone()), Box::new(m_kind))),
                        ),
                    );
                    // ReaderT r m a
                    let reader_t = Ty::App(
                        Box::new(Ty::App(
                            Box::new(Ty::App(
                                Box::new(Ty::Con(reader_t_con)),
                                Box::new(Ty::Var(r.clone())),
                            )),
                            Box::new(Ty::Var(m.clone())),
                        )),
                        Box::new(Ty::Var(a.clone())),
                    );
                    let m_a = Ty::App(Box::new(Ty::Var(m.clone())), Box::new(Ty::Var(a.clone())));
                    Scheme::poly(
                        vec![r.clone(), a.clone(), m.clone()],
                        Ty::fun(reader_t, Ty::fun(Ty::Var(r.clone()), m_a)),
                    )
                }

                // Unknown builtins - skip here, will be handled in second pass
                _ => continue,
            };

            // The lazy Char8 functions share the strict ones' schemes above,
            // but take and give lazy ByteStrings (the runtime's
            // `Data.ByteString.Lazy.Char8.unpack` walks lazy chunks). Typed
            // strict, `LC.unpack` of an `L.ByteString` could not check. The
            // lazy Text encodings likewise (pandoc's App decodes a PDF
            // program's lazy output with `TE.decodeUtf8With`).
            let scheme = if via_map.is_some() {
                Scheme {
                    vars: scheme.vars.clone(),
                    constraints: scheme.constraints.clone(),
                    ty: intmap_of_map(&scheme.ty),
                }
            } else {
                scheme
            };
            let scheme = if raw_name.starts_with("Data.ByteString.Lazy.Char8.")
                || raw_name.starts_with("Data.Text.Lazy.Encoding.")
            {
                let strict = &self.builtins.bytestring_ty;
                let lazy = &self.builtins.lazy_bs_ty;
                Scheme {
                    vars: scheme.vars.clone(),
                    constraints: scheme.constraints.clone(),
                    ty: replace_ty(&scheme.ty, strict, lazy),
                }
            } else {
                scheme
            };

            let scheme = crate::env::strict_bytestring_word8(raw_name, scheme);

            // Register the builtin with its DefId from the lowering pass
            self.env.insert_global(def_info.id, scheme);
        }

        // Builtin values already given a scheme, by name. An unqualified import
        // of a builtin (`import Control.Monad (unless)`) gets a FRESH DefId of
        // the same name and kind (codegen recognizes builtins by name), which
        // no table here knows; given a fresh-variable scheme, `unless c (put
        // xs)` never tied `put`'s monad to the result and its MonadState
        // dictionary was left unresolved.
        //
        // Only for names whose builtin scheme IS the real type: many builtin
        // schemes are narrower than the real functions (`sortBy`, `mplus`, …),
        // and taking them for every re-imported name rejected or
        // mis-dispatched programs that the permissive placeholder let through.
        // `intersperse`/`intercalate` (Data.List) are exact; typed fresh,
        // pandoc's `intersperse nl <$> mapM …` lost its element type and the
        // `mconcat` of the result found no Monoid instance. `mapM`/`forM`
        // (re-exported by `import Control.Monad`) carry the Traversable-general
        // scheme; typed fresh, a point-free `fmap sequence . mapM f` had no
        // monad to expand at and ran the list builtin on parsers.
        let builtin_by_name: rustc_hash::FxHashMap<Symbol, Scheme> = defs
            .values()
            .filter(|d| matches!(d.kind, DefKind::Value))
            .filter(|d| {
                matches!(
                    d.name.as_str(),
                    // `sequence`/`sequence_`/`mapM_`/`forM_` re-exported by
                    // `import Control.Monad` take exactly the scheme their
                    // Prelude spelling gets; typed fresh, the `sequence` in
                    // `fmap sequence` was expanded at the enclosing monad.
                    "when"
                        | "unless"
                        // `join`: typed fresh, `print (join [[1],[2,3]])`
                        // printed an address, the list's type unknown.
                        | "join"
                        // `import Data.Ratio`: typed fresh, `numerator r`
                        // left a tuple it sat in half-typed, and the
                        // `fromRational r :: Double` beside it showed its bits.
                        | "numerator"
                        | "denominator"
                        // `Data.Bits`, whose builtin schemes are the class
                        // methods' types: typed fresh, `complement zeroBits
                        // \`shiftR\` n :: Word64` lost the `Word64` that
                        // makes the shift logical (splitmix).
                        | "complement"
                        | "xor"
                        | ".&."
                        | ".|."
                        | "zeroBits"
                        | "shiftL"
                        | "shiftR"
                        | "unsafeShiftL"
                        | "unsafeShiftR"
                        | "shift"
                        | "rotate"
                        | "rotateL"
                        | "rotateR"
                        | "bit"
                        | "setBit"
                        | "clearBit"
                        | "complementBit"
                        | "testBit"
                        | "popCount"
                        | "countLeadingZeros"
                        | "countTrailingZeros"
                        | "finiteBitSize"
                        | "bitSize"
                        | "isSigned"
                        | "bitSizeMaybe"
                        // `import Control.Exception`: typed fresh, the type a
                        // `fromException` is asked at never reached codegen,
                        // which then answered `Just` for every type.
                        | "fromException"
                        // `import Data.Foldable (asum)`, `import Control.Monad`.
                        | "asum"
                        | "msum"
                        // `ap`, at any monad (dlist's `(<*>) = Monad.ap`).
                        | "ap"
                        // `import Control.Applicative`: typed fresh, `p <|> q`
                        // at a hand-written parser had no result type, and
                        // `many`/`some`/`optional` none for their elements.
                        | "<|>"
                        | "many"
                        | "some"
                        | "optional"
                        // Likewise `print (runP (item *> item) s)`.
                        | "*>"
                        | "<*"
                        // `import Data.IORef`: typed fresh, `writeIORef r "x"`
                        // on an `IORef Int` compiled (#97).
                        | "newIORef"
                        | "readIORef"
                        | "writeIORef"
                        | "modifyIORef"
                        | "modifyIORef'"
                        | "atomicModifyIORef"
                        | "atomicModifyIORef'"
                        | "intersperse"
                        | "intercalate"
                        | "mapM"
                        | "forM"
                        | "sequence"
                        | "sequence_"
                        | "mapM_"
                        | "forM_"
                        // `import Data.Traversable (for)`: typed fresh, `for`
                        // at IO had no element type and printed an address
                        // (#63).
                        | "traverse"
                        | "for"
                        | "sequenceA"
                        // `import Control.Monad (foldM)`: its scheme is the
                        // real one (any monad). Typed fresh, the fold's monad
                        // was unknown and `print (foldM f z xs)` at `Maybe`
                        // printed an address.
                        | "foldM"
                        | "foldM_"
                        | "sequenceA_"
                        // `import Control.Monad`'s re-exports, any monad:
                        // typed fresh, `print (replicateM_ 2 [1, 2])` ran as
                        // IO and printed nothing.
                        | "replicateM_"
                        | "zipWithM_"
                        // `compare :: a -> a -> Ordering` is exact. Typed
                        // fresh, its two arguments did not have to agree:
                        // `compare (3 :: Int) "x"` compiled, and under
                        // OverloadedStrings `compare t "b"` at `Text` left
                        // the literal a `[Char]` (#97).
                        | "compare"
                        // `a -> a -> a`, `t a -> a`, `[a] -> a` and the pair
                        // projections are exact too. Typed fresh, the result
                        // had no type: `print (max LT EQ)`, `print (head
                        // [GT, LT])` and `print (fst (EQ, 1))` printed an
                        // address, and `max 'a' True` compiled.
                        | "max"
                        | "min"
                        | "maximum"
                        | "minimum"
                        | "head"
                        | "last"
                        | "fst"
                        | "snd"
                        // `import Data.Function (on)`, exact. (A saturated or
                        // partial use is desugared before this; the scheme
                        // types `on` passed as a value.)
                        | "on"
                        // `import Data.List` re-exports these with their exact
                        // builtin schemes. Typed fresh, `print (sort xs)` at a
                        // user type could not see the element type and
                        // printed addresses.
                        | "sort"
                        | "sortBy"
                        | "sortOn"
                        | "nub"
                        | "nubBy"
                        | "group"
                        | "groupBy"
                        | "partition"
                        | "isPrefixOf"
                        | "isSuffixOf"
                        | "isInfixOf"
                        | "tails"
                        | "inits"
                        // `import Data.List (maximumBy)` rebinds it to a fresh
                        // DefId; typed fresh, `print (maximumBy cmp xs)` had
                        // no element type and printed an address.
                        | "maximumBy"
                        | "minimumBy"
                        | "transpose"
                        | "foldl'"
                        | "insert"
                        | "delete"
                        | "union"
                        | "intersect"
                        | "find"
                        | "zip3"
                        | "unzip3"
                        // `a -> a -> a` (shared with Data.Set), which keeps
                        // the operands' type on the result.
                        | "\\\\"
                        // Data.Maybe / Data.Either re-exports, exact schemes.
                        // Typed fresh, `print (lefts es)` printed addresses.
                        | "lefts"
                        | "rights"
                        | "partitionEithers"
                        | "either"
                        // `fromRight 'z' e` printed the Char as a number.
                        | "fromLeft"
                        | "fromRight"
                        | "catMaybes"
                        | "mapMaybe"
                        | "fromMaybe"
                        | "fromJust"
                        | "listToMaybe"
                        | "maybeToList"
                        | "isJust"
                        | "isNothing"
                        | "maybe"
                        // `import Control.Monad (replicateM)`, in any monad.
                        | "replicateM"
                )
            })
            .filter_map(|d| Some((d.name, self.env.lookup_global(d.id)?.clone())))
            .collect();

        // `filterM` and `zipWithM` return a list in any monad. Typed fresh when
        // imported, `print` could not see the list and printed an address (#73).
        let monad = TyVar::new(994, Kind::star_to_star());
        let elem_a = TyVar::new_star(993);
        let elem_b = TyVar::new_star(992);
        let elem_c = TyVar::new_star(991);
        let in_monad = |ty: Ty| Ty::App(Box::new(Ty::Var(monad.clone())), Box::new(ty));
        let list_of = |v: &TyVar| Ty::List(Box::new(Ty::Var(v.clone())));
        let filter_m = Scheme::poly(
            vec![monad.clone(), elem_a.clone()],
            Ty::fun(
                Ty::fun(
                    Ty::Var(elem_a.clone()),
                    in_monad(self.builtins.bool_ty.clone()),
                ),
                Ty::fun(list_of(&elem_a), in_monad(list_of(&elem_a))),
            ),
        );
        let zip_with_m = Scheme::poly(
            vec![
                monad.clone(),
                elem_a.clone(),
                elem_b.clone(),
                elem_c.clone(),
            ],
            Ty::fun(
                Ty::fun(
                    Ty::Var(elem_a.clone()),
                    Ty::fun(Ty::Var(elem_b.clone()), in_monad(Ty::Var(elem_c.clone()))),
                ),
                Ty::fun(
                    list_of(&elem_a),
                    Ty::fun(list_of(&elem_b), in_monad(list_of(&elem_c))),
                ),
            ),
        );
        // `import Data.Ratio`: typed fresh, the result of `(1 % 2) / (1 % 3)`
        // was an unknown type, which defaulted to `Double`.
        let ratio = Scheme::poly(
            vec![elem_a.clone()],
            Ty::fun(
                Ty::Var(elem_a.clone()),
                Ty::fun(
                    Ty::Var(elem_a.clone()),
                    Ty::App(
                        Box::new(Ty::Con(TyCon::new(
                            Symbol::intern("Ratio"),
                            Kind::star_to_star(),
                        ))),
                        Box::new(Ty::Var(elem_a.clone())),
                    ),
                ),
            ),
        );
        for def_info in defs.values() {
            if !matches!(def_info.kind, DefKind::Value)
                || def_info.type_scheme.is_some()
                || local_value_ids.contains(&def_info.id)
            {
                continue;
            }
            match def_info.name.as_str() {
                "%" => self.env.insert_global(def_info.id, ratio.clone()),
                "filterM" => self.env.insert_global(def_info.id, filter_m.clone()),
                "zipWithM" => self.env.insert_global(def_info.id, zip_with_m.clone()),
                _ => {}
            }
        }

        // Builtin values whose by-NAME scheme is exact but whose DefId does not
        // carry it. The lowering pass and `register_primitive_ops` number
        // their builtin lists independently and the lists have drifted apart,
        // so a builtin with no case above holds whatever scheme the typeck
        // list put at that number: `liftA2` got an unrelated stub's
        // `forall a. a`, its result never unified with `f c`, and
        // `print (liftA2 (+) (Just 1) (Just 2))` printed an address (#63).
        // `quot` and `rem` held `Int -> Int -> Int`, so at `Integer` a negated
        // literal operand was built as a machine integer (#78).
        // Only these names: elsewhere the permissive scheme at the DefId is
        // what lets programs through (see `builtin_by_name` above).
        for def_info in defs.values() {
            if !matches!(def_info.kind, DefKind::Value)
                || def_info.type_scheme.is_some()
                || local_value_ids.contains(&def_info.id)
                || !matches!(
                    def_info.name.as_str(),
                    "liftA"
                        | "liftA2"
                        | "liftA3"
                        | "liftM"
                        | "liftM2"
                        | "quot"
                        | "rem"
                        | "gcd"
                        | "lcm"
                        | "quotRem"
                        | "divMod"
                        // Typed fresh, `print (showParen True (shows 4) "")`
                        // and `print (showString "x" (shows 4 ""))` printed
                        // an address and a list of numbers: the result was
                        // never a `String`.
                        | "showParen"
                        // `import Control.Monad`: typed fresh, `return mzero` at
                        // `m (f a)` did not say the `mzero` is `f`'s.
                        | "mzero"
                        | "mplus"
                        | ">=>"
                        | "<=<"
                )
            {
                continue;
            }
            if let Some(scheme) = self.env.lookup_local(def_info.name).cloned() {
                self.env.insert_global(def_info.id, scheme);
            }
        }
        // `showString :: String -> ShowS` and `showChar :: Char -> ShowS`
        // directly: their names also carry the one-argument `show`
        // specialisations (`showChar :: Char -> String`).
        for def_info in defs.values() {
            if !matches!(def_info.kind, DefKind::Value)
                || def_info.type_scheme.is_some()
                || local_value_ids.contains(&def_info.id)
            {
                continue;
            }
            let string = self.builtins.string_ty.clone();
            let shows = Ty::fun(string.clone(), string.clone());
            let scheme = match def_info.name.as_str() {
                "showString" => Scheme::mono(Ty::fun(string, shows)),
                "showChar" => Scheme::mono(Ty::fun(self.builtins.char_ty.clone(), shows)),
                _ => continue,
            };
            self.env.insert_global(def_info.id, scheme);
        }

        // Second pass: register any remaining definitions (imported items not in builtins)
        // with their interface type schemes (if available) or fresh type variables.
        // We do this in a separate pass to avoid borrow conflicts with the closures above.
        for (_def_id, def_info) in defs.iter() {
            // Skip constructors (handled in first pass) and pattern variables (local bindings)
            if matches!(
                def_info.kind,
                DefKind::Constructor | DefKind::StubConstructor | DefKind::PatVar
            ) {
                continue;
            }
            // Skip if already registered
            if self.env.lookup_global(def_info.id).is_some() {
                continue;
            }
            // Use the type scheme from the interface file if available,
            // otherwise fall back to a fresh type variable
            // An untyped import of a MonadError method (`import
            // Control.Monad.Except (catchError)` bound to a stub or a
            // scheme-less imported value), or of `liftIO`,
            // takes the class method's scheme. With a fresh variable instead,
            // `runIO (catchError act h)` never tied `act`'s monad to PandocIO,
            // so `act`'s binds and `return`s compiled for no monad at all.
            let monad_error_method = (matches!(def_info.kind, DefKind::StubValue)
                || (matches!(def_info.kind, DefKind::Value)
                    && def_info.type_scheme.is_none()
                    && !local_value_ids.contains(&def_info.id)))
            .then(|| def_info.name.as_str().rsplit('.').next().unwrap_or(""))
            .and_then(|base| match base {
                "throwError" => Some(<DefId as bhc_index::Idx>::new(10071)),
                "catchError" => Some(<DefId as bhc_index::Idx>::new(10072)),
                // `import Control.Monad.IO.Class (liftIO)` binds a scheme-less
                // value; typed fresh, its argument unified with the RESULT
                // monad, so the IO action inside (`liftIO (return x)`) was
                // compiled at the caller's transformer stack.
                "liftIO" => Some(<DefId as bhc_index::Idx>::new(10011)),
                _ => None,
            })
            .and_then(|id| self.env.lookup_global(id).cloned());
            if let Some(scheme) = monad_error_method {
                self.env.insert_global(def_info.id, scheme);
                continue;
            }
            let builtin_same_name = (matches!(def_info.kind, DefKind::Value)
                && def_info.type_scheme.is_none()
                && !local_value_ids.contains(&def_info.id))
            .then(|| builtin_by_name.get(&def_info.name).cloned())
            .flatten();
            if let Some(scheme) = builtin_same_name {
                self.env.insert_global(def_info.id, scheme);
                continue;
            }
            let scheme = if let Some(ref iface_scheme) = def_info.type_scheme {
                if !iface_scheme.constraints.is_empty() {
                    // A name a builtin shares is module-qualified here
                    // (`Control.Arrow.first`); an instance defines the bare
                    // one. Not found, its body was left without types, and a
                    // recursive `first f'` inside got no dictionary.
                    self.imported_constrained_schemes
                        .entry(without_module(def_info.name))
                        .or_default()
                        .push(iface_scheme.clone());
                }
                iface_scheme.clone()
            } else {
                let fresh_var = self.fresh_ty_var();
                Scheme::poly(vec![fresh_var.clone()], Ty::Var(fresh_var))
            };
            self.env.insert_global(def_info.id, scheme);
        }
        self.register_short_bytestring_ops(defs);
        self.register_foldable_stub_schemes(defs);
    }

    /// The `Data.ByteString.Short` operations bhc implements as the strict
    /// ones (a `ShortByteString` is a strict `ByteString` at run time; see
    /// hir-to-core): each gets the strict operation's scheme with
    /// `ByteString` read as `ShortByteString`. The conversions and the
    /// operations typed above keep their own schemes.
    fn register_short_bytestring_ops(&mut self, defs: &crate::DefMap) {
        let strict_ids: FxHashMap<&str, DefId> = defs
            .values()
            .filter_map(|d| {
                d.name
                    .as_str()
                    .strip_prefix("Data.ByteString.")
                    .map(|op| (op, d.id))
            })
            .collect();
        let sbs = Ty::Con(TyCon::new(Symbol::intern("ShortByteString"), Kind::Star));
        for def_info in defs.values() {
            let Some(op) = def_info
                .name
                .as_str()
                .strip_prefix("Data.ByteString.Short.")
            else {
                continue;
            };
            if !bhc_types::SHORT_BYTESTRING_STRICT_OPS.contains(&op)
                || self.env.lookup_global(def_info.id).is_some()
            {
                continue;
            }
            let Some(strict) = strict_ids
                .get(op)
                .and_then(|id| self.env.lookup_global(*id))
            else {
                continue;
            };
            let bs = self.builtins.bytestring_ty.clone();
            let scheme = Scheme {
                ty: replace_ty(&strict.ty, &bs, &sbs),
                ..strict.clone()
            };
            self.env.insert_global(def_info.id, scheme);
        }
    }

    /// A qualified `Data.Foldable` name with no definition of its own (the
    /// builtin table's stub, `F.fold`) takes the builtin's scheme, so its
    /// result has a type: untyped, `print (F.fold [Acc …])` showed an
    /// address. hir-to-core implements the stub (`lower_fold_via_monoid`).
    fn register_foldable_stub_schemes(&mut self, defs: &crate::DefMap) {
        // The first definition of each name: builtins come first, before a
        // program's own `fold`.
        let mut by_name: FxHashMap<&str, DefId> = FxHashMap::default();
        for d in defs.values() {
            by_name.entry(d.name.as_str()).or_insert(d.id);
        }
        for (stub, builtin) in [
            ("Data.Foldable.fold", "fold"),
            ("Data.Foldable.asum", "asum"),
            ("Data.Foldable.msum", "msum"),
        ] {
            let Some(scheme) = by_name
                .get(builtin)
                .and_then(|id| self.env.lookup_global(*id))
                .cloned()
            else {
                continue;
            };
            // Every stub of that name: a qualified and an unqualified import
            // each make their own.
            for d in defs.values().filter(|d| d.name.as_str() == stub) {
                // Only the stub's placeholder `forall a. a`.
                if self
                    .env
                    .lookup_global(d.id)
                    .is_some_and(|existing| !matches!(existing.ty, Ty::Var(_)))
                {
                    continue;
                }
                self.env.insert_global(d.id, scheme.clone());
            }
        }
    }

    /// Register a data type definition.
    pub fn register_data_type(&mut self, data: &DataDef) {
        // Register the type constructor
        let kind = Self::compute_type_con_kind(data.params.len());
        let tycon = TyCon::new(data.name, kind);
        self.env.register_type_con(tycon);

        // Track GADT types for case expression refinement
        if data.is_gadt {
            self.gadt_types.insert(data.name);
        }

        // Register data constructors and field accessors
        for con in &data.cons {
            let scheme = self.compute_data_con_scheme(data, con);
            self.env.register_data_con(con.id, con.name, scheme);

            // Track constructor → type mapping for RecordUpdate
            self.type_to_data_cons
                .entry(data.name)
                .or_default()
                .push(con.id);

            // Register field accessor functions for record constructors
            if let ConFields::Named(fields) = &con.fields {
                // Build the data type: T a1 a2 ... an
                let data_ty = Self::build_applied_type(data.name, &data.params);

                // Store field definitions for record type checking
                let field_defs: Vec<(Symbol, Ty)> =
                    fields.iter().map(|f| (f.name, f.ty.clone())).collect();
                self.con_field_defs.insert(con.id, field_defs);

                for field in fields {
                    // Field accessor type: T a1 ... an -> FieldType
                    let accessor_ty = Ty::fun(data_ty.clone(), field.ty.clone());
                    let accessor_scheme = Scheme::poly(data.params.clone(), accessor_ty);
                    // Register the field accessor as a global value
                    self.env.insert_global(field.id, accessor_scheme);

                    // Track field name → (constructor, accessor) for FieldAccess
                    self.field_name_to_con
                        .entry(field.name)
                        .or_default()
                        .push((con.id, field.id));
                }
            }
        }
    }

    /// Register a newtype definition.
    pub fn register_newtype(&mut self, newtype: &NewtypeDef) {
        // Register the type constructor
        let kind = Self::compute_type_con_kind(newtype.params.len());
        let tycon = TyCon::new(newtype.name, kind);
        self.env.register_type_con(tycon);

        // Register the single constructor
        let scheme = self.compute_newtype_con_scheme(newtype);
        self.env
            .register_data_con(newtype.con.id, newtype.con.name, scheme);

        // Track constructor → type mapping for RecordUpdate
        self.type_to_data_cons
            .entry(newtype.name)
            .or_default()
            .push(newtype.con.id);

        // Register field accessor if this is a record-style newtype
        if let ConFields::Named(fields) = &newtype.con.fields {
            // Store field definitions for record construction type checking
            let field_defs: Vec<(Symbol, Ty)> =
                fields.iter().map(|f| (f.name, f.ty.clone())).collect();
            self.con_field_defs.insert(newtype.con.id, field_defs);

            // Build the newtype: T a1 a2 ... an
            let newtype_ty = Self::build_applied_type(newtype.name, &newtype.params);

            for field in fields {
                // Field accessor type: T a1 ... an -> FieldType
                let accessor_ty = Ty::fun(newtype_ty.clone(), field.ty.clone());
                let accessor_scheme = Scheme::poly(newtype.params.clone(), accessor_ty);
                // Register the field accessor as a global value
                self.env.insert_global(field.id, accessor_scheme);

                // Track field name → (constructor, accessor) for FieldAccess
                self.field_name_to_con
                    .entry(field.name)
                    .or_default()
                    .push((newtype.con.id, field.id));
            }
        }
    }

    /// Look up the named fields for a record constructor.
    ///
    /// Returns the fields as (name, type) pairs if the constructor is a record type,
    /// or None if it's a positional constructor.
    #[must_use]
    pub fn get_con_fields(&self, def_id: DefId) -> Option<&[(Symbol, Ty)]> {
        self.con_field_defs
            .get(&def_id)
            .map(|v: &Vec<(Symbol, Ty)>| v.as_slice())
    }

    /// The type whose record constructors carry every one of `fields`.
    ///
    /// A record update names its fields but need not say what it is updating:
    /// `def{ stateOptions = opts }` leaves the base's type to inference, and
    /// with nothing else to go on it stays a variable — so the nullary `def`
    /// had no instance to resolve to and pandoc's `readMarkdown` handed the
    /// parser a state that was not one. The fields identify the type, as long
    /// as exactly one type has all of them.
    #[must_use]
    pub fn type_owning_fields(&self, fields: &[Symbol]) -> Option<Symbol> {
        if fields.is_empty() {
            return None;
        }
        let mut found: Option<Symbol> = None;
        for (type_name, con_ids) in &self.type_to_data_cons {
            let has_all = fields.iter().all(|f| {
                con_ids.iter().any(|c| {
                    self.get_con_fields(*c)
                        .is_some_and(|defs| defs.iter().any(|(n, _)| n == f))
                })
            });
            if has_all {
                if found.is_some() {
                    return None; // ambiguous
                }
                found = Some(*type_name);
            }
        }
        found
    }

    /// Register a type class definition.
    pub fn register_class(&mut self, class: &ClassDef) {
        // Build method signatures map
        let methods: FxHashMap<Symbol, Scheme> = class
            .methods
            .iter()
            .map(|m| (m.name, m.ty.clone()))
            .collect();

        // Convert HIR fundeps to typechecker fundeps
        let fundeps: Vec<crate::env::FunDep> = class
            .fundeps
            .iter()
            .map(|fd| crate::env::FunDep {
                from: fd.from.clone(),
                to: fd.to.clone(),
            })
            .collect();

        // Convert associated type declarations
        let assoc_types = class
            .assoc_types
            .iter()
            .map(|at| crate::env::AssocTypeInfo {
                name: at.name,
                params: at.params.clone(),
                kind: at.kind.clone(),
                default: at.default.clone(),
            })
            .collect();

        let info = ClassInfo {
            name: class.name,
            params: class.params.clone(),
            fundeps,
            supers: class.supers.clone(),
            methods: methods.clone(),
            assoc_types,
        };

        self.env.register_class(info);

        // Track this as a user-defined class for dict-passing
        self.user_defined_classes.insert(class.name);

        // Register class methods as globally available functions.
        // Each method gets its declared type scheme with the class constraint
        // added (it's implicit from the class declaration).
        for method in &class.methods {
            let mut method_scheme = method.ty.clone();

            // Add the class constraint to the method's scheme if not already present.
            // For example, `describe :: a -> String` in `class Describable a` becomes
            // `describe :: Describable a => a -> String`.
            if !class.params.is_empty() {
                let class_constraint = Constraint::new_multi(
                    class.name,
                    class.params.iter().map(|p| Ty::Var(p.clone())).collect(),
                    method.span,
                );
                if !method_scheme
                    .constraints
                    .iter()
                    .any(|c| c.class == class.name)
                {
                    method_scheme.constraints.push(class_constraint);
                }
                // Ensure type variables from the class are in the scheme's vars
                for param in &class.params {
                    if !method_scheme.vars.iter().any(|v| v.id == param.id) {
                        method_scheme.vars.push(param.clone());
                    }
                }
            }

            self.env
                .insert_global_by_name(method.name, method_scheme.clone());

            // Bind the method's own DefId in globals to its declared type SHAPE.
            // Uses of a class method resolve to this DefId, and
            // `register_lowered_builtins` (run before classes are registered)
            // seeded it with a `forall v. v` placeholder. Left that way, a use
            // is typed purely by unification with its arguments, which drops the
            // method's declared shape — in particular that `(!) :: h -> Attribute
            // -> h` returns the same `h` it takes. A single application is still
            // pinned by context, but a nested one (`x ! a ! b`) leaves the
            // intermediate type unsolved, so Core lowering can't recover the
            // instance for the outer call. Instantiating the real shape per use
            // keeps the shared type variable, so the intermediate solves.
            //
            // The class CONSTRAINT is cleared from this copy: instance selection
            // happens in Core lowering by type, and emitting the `C h` constraint
            // here would route it through the constraint solver (whose handling of
            // these placeholder-seeded method uses is incomplete) and reject
            // programs that otherwise check.
            //
            // Except, in the closure IO model, for a class with functional
            // dependencies: without the constraint nothing reaches fundep
            // improvement, and `getx >>= \_ -> …` at `RdT Int (StT Int IO)`
            // left `getx`'s state type unsolved, so the lifted instance's
            // context dictionary could not be built.
            let keep_for_fundeps = crate::io_closure_mode() && !class.fundeps.is_empty();
            let mut shape_scheme = method_scheme.clone();
            if !keep_for_fundeps {
                shape_scheme.constraints.clear();
            }
            self.env.insert_global(method.id, shape_scheme);

            // Also store by DefId so hir-to-core can look it up
            if class.params.len() == 1 {
                self.local_class_methods.insert(method.id, class.name);
            }
            self.def_schemes.insert(method.id, method_scheme);
        }

        // Type-check default method implementations.
        // Default methods must conform to their declared signatures.
        for default in &class.defaults {
            // A default body shares its method's definition, and checking it
            // records the body's own scheme there: the method's shape without
            // its class. An importer then took the method for a plain
            // function of the same name and called it with no dictionary.
            // The method's scheme is the one that stands.
            // So is the environment's entry for it: checking a default at its
            // `default` signature (DefaultSignatures) left that signature's
            // constraints there, and every use of the method then demanded
            // them (`describe (3 :: Int)` asked for `GDescribe (Rep Int)`).
            let method_scheme = self.def_schemes.get(&default.id).cloned();
            let global_scheme = self.env.lookup_global(default.id).cloned();
            // Checked at the method's declared type, as GHC does. Without it
            // the body was inferred freely: `fill _ b x = put1 b x` under
            // `fill :: h a -> Box a -> a -> [a]` left `b` a variable, so
            // `put1` found no instance and was compiled as a bare name
            // (vector's `basicUnsafeCopy`, #189). The class constraint is
            // left off: the types are what lowering reads.
            let typed_default;
            let default = match (&default.sig, &method_scheme) {
                (None, Some(scheme)) => {
                    let mut sig = scheme.clone();
                    sig.constraints.clear();
                    typed_default = ValueDef {
                        sig: Some(sig),
                        ..default.clone()
                    };
                    &typed_default
                }
                _ => default,
            };
            self.check_value_def(default);
            if let Some(scheme) = method_scheme {
                self.def_schemes.insert(default.id, scheme);
            }
            if let Some(scheme) = global_scheme {
                self.env.insert_global(default.id, scheme);
            }
        }
    }

    /// Register a type class instance.
    pub fn register_instance(&mut self, instance: &InstanceDef) {
        // Build method implementations map
        let methods = instance.methods.iter().map(|m| (m.name, m.id)).collect();

        // Convert associated type implementations
        let assoc_type_impls = instance
            .assoc_type_impls
            .iter()
            .map(|impl_| crate::env::AssocTypeImpl {
                name: impl_.name,
                args: impl_.args.clone(),
                rhs: impl_.rhs.clone(),
            })
            .collect();

        let info = InstanceInfo {
            class: instance.class,
            types: instance.types.clone(),
            context: instance.constraints.clone(),
            methods,
            assoc_type_impls,
        };

        self.env.register_instance(info);

        // Type check the instance method implementations.
        // If the class is unknown (e.g., Stream from an external package),
        // skip body type-checking to avoid spurious errors.
        let class_known = self.env.lookup_class(instance.class).is_some();
        // This instance's own copies of its head's type variables: the HIR
        // variables are shared by every instance that writes `a`, so a
        // builtin method shape built on them tied instances together —
        // `mempty = S 0` defaulted `a` to `Int` in an unrelated `instance
        // Semigroup a => Semigroup (Dual a)` too, whose inner `<>` then
        // resolved to Dual's own and looped (#60).
        let mut own = Subst::new();
        for t in &instance.types {
            for v in t.free_vars() {
                if own.get(&v).is_none() {
                    let fresh = self.fresh_ty();
                    // The copy, back to the head's variable: lowering marks
                    // a Show/Eq/Ord instance's parameters in the body's
                    // types (BHC-BRIEF-0008, -0009), and tells apart two
                    // context dictionaries of one class (`instance (G f, G
                    // h) => G (f :*: h)`: `g a` took `G h`'s and crashed).
                    if let Ty::Var(w) = &fresh {
                        self.sig_var_origins.insert(w.id, v.id);
                    }
                    own.insert(&v, fresh);
                }
            }
        }
        let local_class = self
            .local_classes
            .contains(&instance.class)
            .then(|| self.env.lookup_class(instance.class).cloned())
            .flatten();
        if let Some(class_info) = local_class {
            for method in &instance.methods {
                if !class_info.methods.contains_key(&method.name)
                    && self.reported_instance_methods.insert(method.span)
                {
                    let diag = Diagnostic::error(format!(
                        "`{}` is not a method of class `{}`",
                        method.name.as_str(),
                        instance.class.as_str()
                    ))
                    .with_code("E0045")
                    .with_label(self.full_span(method.span), "defined in this instance")
                    .with_note("an instance can only define the methods its class declares");
                    self.emit_error(diag);
                }
            }
        }
        // With ScopedTypeVariables the head's variables are in scope in the
        // methods, as this instance's copies: `sumSize :: Tagged a` in
        // hashable's `instance (GSum arity a, GSum arity b) => GSum arity (a
        // :+: b)` is the head's `a`, not the method signature's `a` of the
        // same name.
        let head_scoped: FxHashMap<u32, Ty> = if self.scoped_type_variables {
            instance
                .types
                .iter()
                .flat_map(|t| t.free_vars())
                .filter_map(|v| own.get(&v).map(|copy| (v.id, copy.clone())))
                .collect()
        } else {
            FxHashMap::default()
        };
        let head_scoped_ids: Vec<u32> = head_scoped.keys().copied().collect();
        self.push_scoped_type_vars(&head_scoped);
        let outer = std::mem::replace(&mut self.checking_instance_methods, true);
        let num_context: Vec<Ty> = if bhc_types::num_dicts_enabled() {
            instance
                .constraints
                .iter()
                .filter(|c| bhc_types::numeric_class_dict_passed(c.class.as_str()))
                .flat_map(|c| c.args.iter())
                .filter_map(|t| match t {
                    Ty::Var(v) => own.get(v).cloned(),
                    _ => None,
                })
                .collect()
        } else {
            Vec::new()
        };
        let outer_num_context = std::mem::replace(&mut self.instance_num_context, num_context);
        for method in &instance.methods {
            if class_known {
                // At a ground instance (`instance Default Int8`) a method with
                // no variables of its own has a fully known type: checked
                // against it, so `def = 0` is an `Int8`. Checked bare and
                // unified afterwards, the literal had already defaulted to
                // `Int` (data-default).
                // A body that does not have that type is checked bare after
                // all, so the mismatch is reported as the instance's (E0045,
                // `guide_instance_method_type`) rather than as a plain one.
                match self
                    .ground_instance_method_type(instance, method)
                    .map(|sc| Scheme {
                        ty: own.apply(&sc.ty),
                        ..sc
                    }) {
                    Some(expected) => {
                        let earlier = self.diag.take_diagnostics();
                        let mut typed = method.clone();
                        typed.sig = Some(expected);
                        self.check_value_def(&typed);
                        let here = self.diag.take_diagnostics();
                        let failed = here
                            .iter()
                            .any(|d| matches!(d.severity, bhc_diagnostics::Severity::Error));
                        for d in earlier {
                            self.diag.emit(d);
                        }
                        if failed {
                            self.check_value_def(method);
                        } else {
                            for d in here {
                                self.diag.emit(d);
                            }
                        }
                    }
                    None => {
                        self.instance_method_hint = self
                            .instance_method_expected_type(instance, method)
                            .map(|(ty, _)| ty);
                        self.check_value_def(method);
                        self.instance_method_hint = None;
                    }
                }
                self.guide_instance_method_type(instance, method);
            } else if let Some(scheme) =
                self.traversable_method_scheme(instance, method.name)
                    .map(|sc| Scheme {
                        ty: own.apply(&sc.ty),
                        ..sc
                    })
            {
                // A hand-written `Traversable` instance's `traverse`: checked
                // with its own `Applicative f` given, so `pure`/`<*>` inside
                // resolve at that applicative, not at the container (#66).
                let mut typed = method.clone();
                typed.sig = Some(scheme);
                self.check_value_def(&typed);
            } else if let Some(shape) =
                show_method_shape(instance, method.name).map(|shape| own.apply(&shape))
            {
                // `showsPrec`/`showList` of a hand-written `Show` instance
                // (BHC-BRIEF-0006): checked so the `showsPrec 11 x` calls
                // inside have types to dispatch on. These bodies were never
                // checked before, so only the recorded types are wanted and
                // their errors are dropped, as for imported classes below.
                let mut typed = method.clone();
                typed.sig = Some(Scheme::mono(shape));
                let earlier = self.diag.take_diagnostics();
                self.check_value_def(&typed);
                let body_diags = self.diag.take_diagnostics();
                for d in earlier.into_iter().chain(
                    body_diags
                        .into_iter()
                        .filter(|d| !matches!(d.severity, bhc_diagnostics::Severity::Error)),
                ) {
                    self.diag.emit(d);
                }
            } else if let Some(shape) =
                numeric_method_shape(instance, method.name).map(|shape| own.apply(&shape))
            {
                // A hand-written `Num`/`Fractional` instance (those classes are
                // builtin): checked so the operations inside have types.
                // Unchecked, `negate a` of a `Double` field negated its bits
                // as an integer and `fromInteger n` built a machine int. As for
                // `Show`, only the recorded types are wanted: these bodies
                // were never checked, so their errors are dropped.
                let mut typed = method.clone();
                typed.sig = Some(Scheme::mono(shape));
                let earlier = self.diag.take_diagnostics();
                self.check_value_def(&typed);
                let body_diags = self.diag.take_diagnostics();
                for d in earlier.into_iter().chain(
                    body_diags
                        .into_iter()
                        .filter(|d| !matches!(d.severity, bhc_diagnostics::Severity::Error)),
                ) {
                    self.diag.emit(d);
                }
            } else if let Some(shape) = builtin_value_method_shape(instance, method.name)
                .or_else(|| self.monad_family_method_shape(instance, method.name))
                .map(|shape| own.apply(&shape))
            {
                // Semigroup/Monoid are builtin (no ClassDef), but every method
                // shape is fixed by the instance type, so the body CAN be
                // checked. Skipping it left nothing inside with a recorded
                // type: the inner `mempty` of `mempty = Many mempty` (at
                // `[a]`) had no type to dispatch on and stayed a bare builtin.
                let mut typed = method.clone();
                typed.sig = Some(Scheme::mono(shape));
                self.check_value_def(&typed);
            } else if let Some(scheme) = self.imported_class_method_scheme(instance, method) {
                // The class is imported (not a known `ClassInfo`), but its
                // method's interface scheme is. Record the method's type at
                // the instance head; the body stays unchecked as below.
                // A bare fresh variable here left `getCommonState` in
                // `instance PandocMonad PandocIO` typed `forall v. v`, so its
                // compiled original could not see the PandocIO stack.
                self.def_schemes.insert(method.id, scheme.clone());
                self.env.insert_global(method.id, scheme.clone());
                // Under the closure IO model the body is checked against that
                // scheme (spec/BHC-BRIEF-0005): hir-to-core dispatches every
                // monadic operation inside by its recorded type, and the
                // transformers library's `lift m = ExceptT (m >>= \a ->
                // return (Right a))` must `return` in the inner monad.
                if crate::io_closure_mode() {
                    let mut typed = method.clone();
                    typed.sig = Some(scheme);
                    // Only the recorded types are wanted: a body the checker
                    // cannot follow (pandoc's roff lexers return through an
                    // injective associated family) must not fail a module it
                    // used to leave unchecked. Its errors are dropped.
                    let earlier = self.diag.take_diagnostics();
                    self.check_value_def(&typed);
                    let body_diags = self.diag.take_diagnostics();
                    for d in earlier.into_iter().chain(
                        body_diags
                            .into_iter()
                            .filter(|d| !matches!(d.severity, bhc_diagnostics::Severity::Error)),
                    ) {
                        self.diag.emit(d);
                    }
                }
            } else {
                // Still register the method's scheme so it can be looked up,
                // but use a fresh type variable to avoid constraining other code.
                let fresh = self.fresh_ty();
                let scheme = self.generalize(&fresh);
                self.def_schemes.insert(method.id, scheme.clone());
                self.env.insert_global(method.id, scheme);
            }
        }
        // What the copies became in the bodies stands for the head's variables
        // too: `foldr f z (W x) = foldr f z x` folds `x :: f a` with the
        // dictionary of `instance Foldable f => Foldable (W f)`.
        for v in instance.types.iter().flat_map(Ty::free_vars) {
            let image = own.get(&v).map(|copy| self.subst.apply_resolved(copy));
            if let Some(Ty::Var(w)) = image {
                if w.id != v.id {
                    self.sig_var_origins.entry(w.id).or_insert(v.id);
                }
            }
        }
        self.checking_instance_methods = outer;
        self.instance_num_context = outer_num_context;
        self.pop_scoped_type_vars(&head_scoped_ids);
    }

    /// The type of a `Functor`/`Applicative`/`Monad` method at the instance
    /// head, with fresh variables for the method's own type parameters, so
    /// the method body is checked and its expressions get recorded types.
    ///
    /// These classes are builtin (no `ClassInfo`), so their instance bodies
    /// were never checked: nothing inside `instance Monad m => Applicative
    /// (StT s m)` had a type, and Core lowering resolved the inner `return`
    /// to the instance being defined. Only in the closure IO model
    /// (`BHC_IO_MODEL=closure`, spec/BHC-BRIEF-0005), until checking these
    /// bodies is proven on the e2e suite and pandoc.
    /// The scheme of a hand-written builtin-class method that needs one to be
    /// checked: `Foldable`'s `foldr` (below), or `traverse` in an `instance
    /// Traversable T`:
    /// `forall f a b. Applicative f => (a -> f b) -> T a -> f (T b)`. Under
    /// the closure IO model only, where `Applicative` is dictionary-passed
    /// (hir-to-core gives the method that dictionary; #66).
    fn traversable_method_scheme(
        &mut self,
        instance: &InstanceDef,
        method: Symbol,
    ) -> Option<Scheme> {
        if instance.types.len() != 1 {
            return None;
        }
        let t = instance.types[0].clone();
        // `foldr :: (a -> b -> b) -> b -> T a -> b` of a hand-written
        // `Foldable` instance: checked, so its recursive `foldr` has a
        // container type to dispatch on (#66). No constraint, any IO model.
        if instance.class.as_str() == "Foldable" && method.as_str() == "foldr" {
            let a = self.fresh_ty_var_with_kind(Kind::Star);
            let b = self.fresh_ty_var_with_kind(Kind::Star);
            let fun = |x: Ty, y: Ty| Ty::Fun(Box::new(x), Box::new(y));
            let (av, bv) = (Ty::Var(a.clone()), Ty::Var(b.clone()));
            let ty = fun(
                fun(av.clone(), fun(bv.clone(), bv.clone())),
                fun(bv.clone(), fun(Ty::App(Box::new(t), Box::new(av)), bv)),
            );
            return Some(Scheme::poly(vec![a, b], ty));
        }
        // `foldMap :: Monoid m => (a -> m) -> T a -> m`: checked with its own
        // `Monoid m`, so `mempty`/`<>` in the body (and in its local helpers)
        // get the dictionary the caller passes (#183). Any IO model: `Monoid`
        // is always dictionary-passed.
        if instance.class.as_str() == "Foldable" && method.as_str() == "foldMap" {
            let m = self.fresh_ty_var_with_kind(Kind::Star);
            let a = self.fresh_ty_var_with_kind(Kind::Star);
            let fun = |x: Ty, y: Ty| Ty::Fun(Box::new(x), Box::new(y));
            let (mv, av) = (Ty::Var(m.clone()), Ty::Var(a.clone()));
            let ty = fun(
                fun(av.clone(), mv.clone()),
                fun(Ty::App(Box::new(t), Box::new(av)), mv.clone()),
            );
            let monoid = Constraint::new(Symbol::intern("Monoid"), mv, instance.span);
            return Some(Scheme::qualified(vec![m, a], vec![monoid], ty));
        }
        // `fold :: Monoid m => T m -> m` (dlist's `fold = mconcat . toList`).
        if instance.class.as_str() == "Foldable" && method.as_str() == "fold" {
            let m = self.fresh_ty_var_with_kind(Kind::Star);
            let mv = Ty::Var(m.clone());
            let container = Ty::App(Box::new(t), Box::new(mv.clone()));
            let ty = Ty::Fun(Box::new(container), Box::new(mv.clone()));
            let monoid = Constraint::new(Symbol::intern("Monoid"), mv, instance.span);
            return Some(Scheme::qualified(vec![m], vec![monoid], ty));
        }
        if !crate::io_closure_mode()
            || instance.class.as_str() != "Traversable"
            || method.as_str() != "traverse"
        {
            return None;
        }
        let f = self.fresh_ty_var_with_kind(Kind::star_to_star());
        let a = self.fresh_ty_var_with_kind(Kind::Star);
        let b = self.fresh_ty_var_with_kind(Kind::Star);
        let at = |c: &Ty, x: &TyVar| Ty::App(Box::new(c.clone()), Box::new(Ty::Var(x.clone())));
        let fun = |x: Ty, y: Ty| Ty::Fun(Box::new(x), Box::new(y));
        let f_ty = Ty::Var(f.clone());
        let ty = fun(
            fun(Ty::Var(a.clone()), at(&f_ty, &b)),
            fun(
                at(&t, &a),
                Ty::App(Box::new(f_ty.clone()), Box::new(at(&t, &b))),
            ),
        );
        let applicative = Constraint::new(Symbol::intern("Applicative"), f_ty, instance.span);
        Some(Scheme::qualified(vec![f, a, b], vec![applicative], ty))
    }

    fn monad_family_method_shape(&mut self, instance: &InstanceDef, method: Symbol) -> Option<Ty> {
        if !crate::io_closure_mode()
            || !matches!(instance.class.as_str(), "Functor" | "Applicative" | "Monad")
            || instance.types.len() != 1
        {
            return None;
        }
        let f = instance.types[0].clone();
        let at = |x: &Ty| Ty::App(Box::new(f.clone()), Box::new(x.clone()));
        let fun = |a: Ty, b: Ty| Ty::Fun(Box::new(a), Box::new(b));
        let (a, b, c) = (self.fresh_ty(), self.fresh_ty(), self.fresh_ty());
        let shape = match method.as_str() {
            "fmap" => fun(fun(a.clone(), b.clone()), fun(at(&a), at(&b))),
            "<$" => fun(a.clone(), fun(at(&b), at(&a))),
            "pure" | "return" => fun(a.clone(), at(&a)),
            "<*>" => fun(at(&fun(a.clone(), b.clone())), fun(at(&a), at(&b))),
            "*>" | ">>" => fun(at(&a), fun(at(&b), at(&b))),
            "<*" => fun(at(&a), fun(at(&b), at(&a))),
            "liftA2" => fun(
                fun(a.clone(), fun(b.clone(), c.clone())),
                fun(at(&a), fun(at(&b), at(&c))),
            ),
            ">>=" => fun(at(&a), fun(fun(a.clone(), at(&b)), at(&b))),
            _ => return None,
        };
        Some(shape)
    }

    /// The type of an instance method of an IMPORTED class, at the instance
    /// head: the method's interface scheme with the class constraint's
    /// parameters replaced by the instance types and the class constraint
    /// dropped. `None` unless exactly one imported scheme of that name
    /// carries the class constraint with variable arguments.
    fn imported_class_method_scheme(
        &mut self,
        instance: &InstanceDef,
        method: &ValueDef,
    ) -> Option<Scheme> {
        let candidates = self.imported_constrained_schemes.get(&method.name)?;
        let mut found = candidates.iter().filter(|s| {
            s.constraints.iter().any(|c| {
                c.class == instance.class
                    && c.args.len() == instance.types.len()
                    && c.args.iter().all(|a| matches!(a, Ty::Var(_)))
            })
        });
        let scheme = found.next()?.clone();
        // The same method can arrive more than once — from its class's module
        // and from each module re-exporting it (`lift` via
        // `Control.Monad.Trans`). Only genuinely different schemes are
        // ambiguous.
        let key = alpha_key(&scheme);
        if found.any(|other| alpha_key(other) != key) {
            return None;
        }
        let class_c = scheme
            .constraints
            .iter()
            .find(|c| c.class == instance.class)?
            .clone();
        let mut subst = Subst::new();
        for (arg, t) in class_c.args.iter().zip(&instance.types) {
            if let Ty::Var(v) = arg {
                subst.insert(v, t.clone());
            }
        }
        let mut vars: Vec<TyVar> = Vec::new();
        for v in &scheme.vars {
            let of_class = class_c
                .args
                .iter()
                .any(|a| matches!(a, Ty::Var(p) if p.id == v.id));
            if !of_class {
                let named = bhc_types::method_var_in_instance(v, &instance.types);
                subst.insert(v, Ty::Var(named.clone()));
                vars.push(named);
            }
        }
        let constraints = scheme
            .constraints
            .iter()
            .filter(|c| c.class != instance.class)
            .map(|c| Constraint {
                class: c.class,
                args: c.args.iter().map(|a| subst.apply(a)).collect(),
                span: c.span,
            })
            .collect();
        Some(Scheme {
            vars,
            constraints,
            ty: subst.apply(&scheme.ty),
        })
    }

    /// Unify an instance method's inferred type with the class method's type
    /// at the instance head, and report a method whose body does not have it.
    ///
    /// Instance method bodies are inferred without an expected type, so
    /// inside `instance PandocMonad m => PandocMonad (ParsecT s st m)` the
    /// `do` block of `trace` had a fresh monad variable. Core lowering then
    /// matched that variable against the constraint dictionary for `m`,
    /// selected `getsCommonState` and `>>=` from it, and ran a ParsecT action
    /// through ExceptT-over-StateT's bind. Pinning the type here makes the
    /// recorded occurrence types say `ParsecT s st m`. A mismatch was
    /// dropped at first; on the e2e corpus and all of pandoc none occurs in
    /// a correct program, so it is reported (#97).
    /// The type a method of `instance` must have, when the instance head is
    /// ground and the class method has no variables beyond the class's: the
    /// class's method type at the instance. `None` otherwise (and when
    /// either is unknown or the method has its own signature).
    fn ground_instance_method_type(
        &self,
        instance: &InstanceDef,
        method: &ValueDef,
    ) -> Option<Scheme> {
        if method.sig.is_some() {
            return None;
        }
        let class = self.env.lookup_class(instance.class)?;
        let scheme = class.methods.get(&method.name)?;
        if class.params.len() != instance.types.len() {
            return None;
        }
        // The method's own variables (`a` in GFinite's `fromGFinite :: f a ->
        // Integer`, random) stay quantified, with the method's constraints on
        // them: checked against that, `fromGFinite = const 0` has its `0` at
        // `Integer`, where checked bare the literal had defaulted to `Int`.
        let own_vars: Vec<TyVar> = scheme
            .vars
            .iter()
            .filter(|v| !class.params.iter().any(|p| p.id == v.id))
            .cloned()
            .collect();
        // Only for an instance without a context: with one, the method body's
        // scoped head variables must keep tracing to the context's
        // dictionaries (`sumSize :: Tagged a` under `(GSum arity a, …) =>`),
        // which checking against a quantified signature loses.
        if !own_vars.is_empty() && !instance.constraints.is_empty() {
            return None;
        }
        let own_constraints: Vec<Constraint> = scheme
            .constraints
            .iter()
            .filter(|c| {
                !c.args.is_empty()
                    && c.args.iter().all(|a| {
                        a.free_vars()
                            .iter()
                            .all(|v| own_vars.iter().any(|o| o.id == v.id))
                    })
            })
            .cloned()
            .collect();
        // Constraints mentioning the class's own variables are the class's.
        let mut subst = Subst::new();
        for (p, t) in class.params.iter().zip(&instance.types) {
            subst.insert(p, t.clone());
        }
        // Only the head's own variables may remain (`instance SumSize (C1 c
        // a)` gives `Tagged (C1 c a) Word64`, binary): the caller renames
        // them to this instance's copies.
        let ty = subst.apply(&scheme.ty);
        let head_vars: Vec<TyVar> = instance.types.iter().flat_map(|t| t.free_vars()).collect();
        let only_known = ty.free_vars().iter().all(|v| {
            head_vars.iter().any(|h| h.id == v.id) || own_vars.iter().any(|o| o.id == v.id)
        });
        // A constraint on a method variable that also involves other ones is
        // not modelled here: leave the method to be checked bare.
        let constraints_whole = scheme.constraints.iter().all(|c| {
            own_constraints.contains(c)
                || c.args.iter().all(|a| {
                    a.free_vars()
                        .iter()
                        .all(|v| !own_vars.iter().any(|o| o.id == v.id))
                })
        });
        // Constrained method variables (`walkM :: Monad m => …`) are left
        // to the bare check too: a quantified signature with a constraint
        // changes how the method takes its dictionary (eager IO model).
        // A dictionary-passed `Num` is the exception (BHC-BRIEF-0011): the
        // lowering gives the method the dictionary parameter, and checked
        // bare, `csum (Box xs) = foldr (+) 0 xs` for `csum :: Num a => f a
        // -> a` had its `+` defaulted to `Int`.
        let num_only = bhc_types::num_dicts_enabled()
            && own_constraints
                .iter()
                .all(|c| bhc_types::numeric_class_dict_passed(c.class.as_str()));
        if !own_constraints.is_empty() && !num_only {
            return None;
        }
        (only_known && constraints_whole).then_some(Scheme {
            vars: own_vars,
            constraints: own_constraints,
            ty,
        })
    }

    /// The class's type for `method` at `instance`, with fresh copies of the
    /// head's variables and of the method's own (returned too, by the
    /// variable they copy; the method's as `method_var_in_instance` names
    /// them). `None` when the class or method is unknown.
    fn instance_method_expected_type(
        &mut self,
        instance: &InstanceDef,
        method: &ValueDef,
    ) -> Option<(Ty, Subst)> {
        let class = self.env.lookup_class(instance.class).cloned()?;
        let method_scheme = class.methods.get(&method.name).cloned()?;
        if class.params.len() != instance.types.len() {
            return None;
        }
        // The instance head's type variables are this instance's own: fresh
        // copies, not the HIR variables themselves. Every instance that
        // writes `a` shares one such variable, so `mempty = S 0` in `instance
        // Num a => Monoid (S a)` defaulted `a` to `Int` in `instance
        // Semigroup a => Semigroup (Dual a)` too, and its inner `b <> a`
        // resolved to Dual's own `<>` and looped (#60).
        let mut own = Subst::new();
        for t in &instance.types {
            for v in t.free_vars() {
                if own.get(&v).is_none() {
                    let fresh = self.fresh_ty();
                    own.insert(&v, fresh);
                }
            }
        }
        let mut subst = Subst::new();
        for (p, t) in class.params.iter().zip(&instance.types) {
            subst.insert(p, own.apply(t));
        }
        for v in &method_scheme.vars {
            if !class.params.iter().any(|p| p.id == v.id) {
                let fresh = self.fresh_ty();
                let named = bhc_types::method_var_in_instance(v, &instance.types);
                own.insert(&named, fresh.clone());
                subst.insert(v, fresh);
            }
        }
        Some((subst.apply(&method_scheme.ty), own))
    }

    fn guide_instance_method_type(&mut self, instance: &InstanceDef, method: &ValueDef) {
        let Some(inferred) = self.def_schemes.get(&method.id).map(|s| s.ty.clone()) else {
            return;
        };
        let Some((expected, own)) = self.instance_method_expected_type(instance, method) else {
            return;
        };
        let saved = self.diag.take_diagnostics();
        self.unify(&expected, &inferred, method.span);
        // The body was inferred with its own variables, now unified with
        // this instance's copies of the head's: each copy's image stands for
        // the head variable, so lowering can tell two context dictionaries
        // of one class apart (`instance (G f, G h) => G (f :*: h)`).
        // The method's own variables likewise (`two :: (Show a, Show b) =>
        // f a -> b -> String`).
        let method_vars = self
            .env
            .lookup_class(instance.class)
            .and_then(|class| class.methods.get(&method.name))
            .map(|scheme| scheme.vars.clone())
            .unwrap_or_default()
            .into_iter()
            .map(|v| bhc_types::method_var_in_instance(&v, &instance.types));
        let head_vars = instance.types.iter().flat_map(Ty::free_vars);
        for v in head_vars.chain(method_vars).collect::<Vec<_>>() {
            let Some(copy) = own.get(&v) else { continue };
            for image in [copy.clone(), self.subst.apply_resolved(copy)] {
                if let Ty::Var(w) = image {
                    if w.id != v.id {
                        self.sig_var_origins.insert(w.id, v.id);
                    }
                }
            }
        }
        let mismatches = self.diag.take_diagnostics();
        for d in saved {
            self.diag.emit(d);
        }
        // The method's body must have the type the class gives it at this
        // instance: `instance C Int where m x = True` for `m :: a -> Int`
        // compiled (#97).
        let first = mismatches.into_iter().next();
        if let Some(first) = first.filter(|_| self.reported_instance_methods.insert(method.span)) {
            let head = instance
                .types
                .iter()
                .map(|t| {
                    let shown = crate::diagnostics::pretty_ty(t);
                    if shown.contains(' ') && !shown.starts_with(['(', '[']) {
                        format!("({shown})")
                    } else {
                        shown
                    }
                })
                .collect::<Vec<_>>()
                .join(" ");
            let diag = Diagnostic::error(format!(
                "`{}` in `instance {} {head}` does not have the type the class gives it: {}",
                method.name.as_str(),
                instance.class.as_str(),
                first.message
            ))
            .with_code("E0045")
            .with_label(self.full_span(method.span), "in this method")
            .with_note(format!(
                "the class declares `{}`; at this instance its class variable is `{head}`",
                method.name.as_str()
            ));
            self.emit_error(diag);
        }
    }

    /// Register a standalone type family in the type environment.
    pub fn register_type_family(&mut self, tf: &bhc_hir::TypeFamilyDef) {
        // Register as a type constructor so it can appear in type expressions.
        // Build a kind from arity: e.g., 2 params -> * -> * -> *
        let kind = if tf.params.is_empty() {
            tf.kind.clone()
        } else {
            Self::compute_type_con_kind(tf.params.len())
        };
        let tycon = TyCon {
            name: tf.name,
            kind,
        };
        self.env.register_type_con(tycon);

        // Register the family info for reduction
        let equations = tf
            .equations
            .iter()
            .map(|eq| crate::env::TypeFamilyEquation {
                args: eq.args.clone(),
                rhs: eq.rhs.clone(),
            })
            .collect();

        let info = crate::env::TypeFamilyInfo {
            name: tf.name,
            params: tf.params.clone(),
            kind: tf.kind.clone(),
            is_closed: tf.family_kind == bhc_hir::TypeFamilyKind::Closed,
            equations,
        };
        self.env.register_type_family(info);
    }

    /// Register a standalone type family instance (for open families).
    pub fn register_type_family_instance(&mut self, inst: &bhc_hir::TypeFamilyInstance) {
        let eqn = crate::env::TypeFamilyEquation {
            args: inst.args.clone(),
            rhs: inst.rhs.clone(),
        };
        self.env.register_type_family_instance(inst.name, eqn);
    }

    /// Register a standalone data family in the type environment.
    pub fn register_data_family(&mut self, df: &bhc_hir::DataFamilyDef) {
        // Register as a type constructor so it can appear in type expressions
        let kind = if df.params.is_empty() {
            df.kind.clone()
        } else {
            Self::compute_type_con_kind(df.params.len())
        };
        let tycon = TyCon {
            name: df.name,
            kind,
        };
        self.env.register_type_con(tycon);
    }

    /// Register a data family instance.
    pub fn register_data_family_instance(&mut self, inst: &bhc_hir::DataFamilyInstance) {
        use bhc_hir::ConFields;

        // Register each constructor as a data constructor
        for con in &inst.cons {
            // Build the constructor type scheme
            // Return type is FamilyName arg1 arg2 ...
            let result_ty = {
                let base_kind = Self::compute_type_con_kind(inst.args.len());
                let base = Ty::Con(TyCon::new(inst.family_name, base_kind));
                inst.args.iter().fold(base, |acc, arg| {
                    Ty::App(Box::new(acc), Box::new(arg.clone()))
                })
            };

            let field_types = match &con.fields {
                ConFields::Positional(tys) => tys.clone(),
                ConFields::Named(fields) => fields.iter().map(|f| f.ty.clone()).collect(),
            };

            // Build: field1 -> field2 -> ... -> FamilyName args
            let con_ty = field_types
                .into_iter()
                .rev()
                .fold(result_ty, |acc, field_ty| Ty::fun(field_ty, acc));

            // Quantify over free type variables
            let free = con_ty.free_vars();
            let scheme = if free.is_empty() {
                Scheme::mono(con_ty)
            } else {
                Scheme::poly(free, con_ty)
            };

            self.env.register_data_con(con.id, con.name, scheme);
        }

        // Track instance for resolution
        let info = crate::env::DataFamilyInstanceInfo {
            args: inst.args.clone(),
            con_ids: inst.cons.iter().map(|c| c.id).collect(),
        };
        self.env
            .register_data_family_instance(inst.family_name, info);
    }

    /// Compute the kind of a type constructor given its arity.
    fn compute_type_con_kind(arity: usize) -> Kind {
        let mut kind = Kind::Star;
        for _ in 0..arity {
            kind = Kind::Arrow(Box::new(Kind::Star), Box::new(kind));
        }
        kind
    }

    /// Compute the type scheme for a data constructor.
    fn compute_data_con_scheme(&self, data: &DataDef, con: &bhc_hir::ConDef) -> Scheme {
        use bhc_hir::ConFields;

        // For GADT constructors, use the explicit return type
        if let Some(ref gadt_ret_ty) = con.gadt_return_ty {
            let field_types = match &con.fields {
                ConFields::Positional(tys) => tys.clone(),
                ConFields::Named(fields) => fields.iter().map(|f| f.ty.clone()).collect(),
            };

            // Build: field1 -> field2 -> ... -> ReturnType
            let con_ty = field_types
                .into_iter()
                .rev()
                .fold(gadt_ret_ty.clone(), |acc, field_ty| Ty::fun(field_ty, acc));

            // Quantify over all free type variables in the constructor type
            let free = con_ty.free_vars();
            if free.is_empty() {
                Scheme::mono(con_ty)
            } else {
                Scheme {
                    vars: free,
                    constraints: con.existential_context.clone(),
                    ty: con_ty,
                }
            }
        } else {
            // H98 constructor: standard scheme
            // Build the result type: T a1 a2 ... an
            let result_ty = Self::build_applied_type(data.name, &data.params);

            // Build the function type from field types to result type
            let field_types = match &con.fields {
                ConFields::Positional(tys) => tys.clone(),
                ConFields::Named(fields) => fields.iter().map(|f| f.ty.clone()).collect(),
            };

            // Combine data params with existential vars for kind-fixing
            let all_params: Vec<TyVar> = data
                .params
                .iter()
                .chain(con.existential_vars.iter())
                .cloned()
                .collect();

            // Fix the kinds of type variables in field types to match params.
            let fixed_field_types: Vec<Ty> = field_types
                .into_iter()
                .map(|ty| Self::fix_type_var_kinds(&ty, &all_params))
                .collect();

            let con_ty = fixed_field_types
                .into_iter()
                .rev()
                .fold(result_ty, |acc, field_ty| Ty::fun(field_ty, acc));

            // For existential constructors, the scheme includes both data params
            // and existential vars, plus existential constraints.
            // E.g., `data T = forall a. C a => MkT a` gets scheme:
            //   forall a. C a => a -> T
            if con.existential_vars.is_empty() {
                Scheme::poly(data.params.clone(), con_ty)
            } else {
                let mut vars = data.params.clone();
                vars.extend(con.existential_vars.iter().cloned());
                Scheme {
                    vars,
                    constraints: con.existential_context.clone(),
                    ty: con_ty,
                }
            }
        }
    }

    /// Fix the kinds of type variables in a type to match the given params.
    fn fix_type_var_kinds(ty: &Ty, params: &[TyVar]) -> Ty {
        match ty {
            Ty::Var(v) => {
                // Look for a param with the same ID and use its kind
                if let Some(param) = params.iter().find(|p| p.id == v.id) {
                    Ty::Var(param.clone())
                } else {
                    ty.clone()
                }
            }
            Ty::Con(_) | Ty::Prim(_) | Ty::Error => ty.clone(),
            Ty::App(f, a) => Ty::App(
                Box::new(Self::fix_type_var_kinds(f, params)),
                Box::new(Self::fix_type_var_kinds(a, params)),
            ),
            Ty::Fun(from, to) => Ty::Fun(
                Box::new(Self::fix_type_var_kinds(from, params)),
                Box::new(Self::fix_type_var_kinds(to, params)),
            ),
            Ty::Tuple(tys) => Ty::Tuple(
                tys.iter()
                    .map(|t| Self::fix_type_var_kinds(t, params))
                    .collect(),
            ),
            Ty::List(elem) => Ty::List(Box::new(Self::fix_type_var_kinds(elem, params))),
            Ty::Forall(vars, body) => Ty::Forall(
                vars.clone(),
                Box::new(Self::fix_type_var_kinds(body, params)),
            ),
            Ty::Nat(_) | Ty::TyList(_) => ty.clone(),
        }
    }

    /// Compute the type scheme for a newtype constructor.
    fn compute_newtype_con_scheme(&self, newtype: &NewtypeDef) -> Scheme {
        use bhc_hir::ConFields;

        // Build the result type: T a1 a2 ... an
        let result_ty = Self::build_applied_type(newtype.name, &newtype.params);

        // Newtype has exactly one field
        let field_ty = match &newtype.con.fields {
            ConFields::Positional(tys) => tys.first().cloned().unwrap_or_else(Ty::unit),
            ConFields::Named(fields) => fields.first().map_or_else(Ty::unit, |f| f.ty.clone()),
        };

        // Fix the kinds of type variables in field type to match params
        let fixed_field_ty = Self::fix_type_var_kinds(&field_ty, &newtype.params);

        let con_ty = Ty::fun(fixed_field_ty, result_ty);
        Scheme::poly(newtype.params.clone(), con_ty)
    }

    /// Build an applied type: T a1 a2 ... an
    pub fn build_applied_type(name: bhc_intern::Symbol, params: &[TyVar]) -> Ty {
        let base = Ty::Con(TyCon::new(name, Self::compute_type_con_kind(params.len())));
        params.iter().fold(base, |acc, param| {
            Ty::App(Box::new(acc), Box::new(Ty::Var(param.clone())))
        })
    }

    /// Check a binding group (potentially mutually recursive bindings).
    pub fn check_binding_group(&mut self, group: &BindingGroup) {
        match group {
            BindingGroup::NonRecursive(item) => {
                self.check_item(item);
            }
            BindingGroup::Recursive(items) => {
                // Save constraint count for the whole recursive group
                let constraint_start = self.constraints.len();

                // For recursive groups, first add all bindings with fresh type variables
                let mut temp_schemes: Vec<(DefId, Scheme)> = Vec::new();

                for item in items {
                    if let Item::Value(value_def) = item {
                        // A def WITH an explicit signature is registered with its
                        // full POLYMORPHIC scheme, so recursive calls instantiate
                        // fresh type variables (an explicit signature licenses
                        // polymorphic recursion). Registering only `mono(sig.ty)`
                        // shared the signature's variables across the body and every
                        // recursive call, which for a self-referential result type
                        // produces a spurious `infinite type` (occurs check) — e.g.
                        // `bulletListItemsUntil` feeding its own result back through
                        // `listItemContentsUntil` in the Muse reader. Signature-less
                        // defs stay monomorphic (Haskell forbids their polymorphic
                        // recursion) and get generalized after the group.
                        let scheme = match &value_def.sig {
                            Some(sig) => sig.clone(),
                            None => Scheme::mono(self.fresh_ty()),
                        };
                        temp_schemes.push((value_def.id, scheme.clone()));
                        self.env.insert_global(value_def.id, scheme);
                    }
                }

                // Now type check each item
                for item in items {
                    self.check_item(item);
                }

                // Solve constraints accumulated during this group's inference
                let unsolved = self.solve_constraints_partition(constraint_start);

                // Generalize the types with any unsolved constraints.
                // Definitions with an explicit type signature already had their
                // declared scheme (including its class constraints) stored by
                // `check_value_def`; re-generalizing from the inferred type would
                // drop those constraints (the body discharges them locally), so
                // leave signatured defs untouched. Only signature-less defs are
                // generalized here.
                for (def_id, _) in temp_schemes {
                    if self.explicit_sig_defs.contains(&def_id) {
                        continue;
                    }
                    if let Some(scheme) = self.def_schemes.get(&def_id) {
                        let generalized = if unsolved.is_empty() {
                            self.generalize(&scheme.ty)
                        } else {
                            self.generalize_with_constraints(&scheme.ty, unsolved.clone())
                        };
                        self.def_schemes.insert(def_id, generalized.clone());
                        self.env.insert_global(def_id, generalized);
                    }
                }
            }
        }
    }

    /// Type an application of the builtin `try` (scheme `a -> b`, see
    /// `exception_try_defs`) as Control.Exception's, `IO x -> IO (Either e
    /// x)`, once its argument or its result is known to be an IO action.
    /// Returns whether it was.
    pub(crate) fn refine_exception_try(&mut self, arg: &Ty, result: &Ty, span: Span) -> bool {
        let is_io = |t: &Ty| {
            matches!(t, Ty::App(io, _)
                if matches!(io.as_ref(), Ty::Con(c) if c.name.as_str() == "IO"))
        };
        if !is_io(&self.subst.apply_resolved(arg)) && !is_io(&self.subst.apply_resolved(result)) {
            return false;
        }
        let io = Ty::Con(self.builtins.io_con.clone());
        let x = self.fresh_ty();
        let e = self.fresh_ty();
        let either = Ty::App(
            Box::new(Ty::App(
                Box::new(Ty::Con(self.builtins.either_con.clone())),
                Box::new(e),
            )),
            Box::new(x.clone()),
        );
        let io_x = Ty::App(Box::new(io.clone()), Box::new(x));
        let io_either = Ty::App(Box::new(io), Box::new(either));
        self.unify(arg, &io_x, span);
        self.unify(result, &io_either, span);
        true
    }

    /// Check a single item.
    fn check_item(&mut self, item: &Item) {
        match item {
            Item::Value(value_def) => self.check_value_def(value_def),
            Item::Class(class_def) => self.register_class(class_def),
            Item::Instance(instance_def) => self.register_instance(instance_def),
            // These are handled separately:
            // - Data/Newtype: registered in register_data_type/register_newtype
            // - TypeAlias: handled during type resolution
            // - Fixity: no type checking needed
            // - Foreign: register declared type in the environment
            Item::Foreign(fd) => {
                // Foreign imports carry their type scheme from the stub.
                // Register it so type checking sees the proper polymorphic type.
                self.env.insert_global(fd.id, fd.ty.clone());
            }
            Item::Data(_)
            | Item::Newtype(_)
            | Item::TypeAlias(_)
            | Item::Fixity(_)
            | Item::StandaloneDeriving(_)
            | Item::PatternSynonym(_)
            | Item::TypeFamily(_)
            | Item::TypeFamilyInst(_)
            | Item::DataFamily(_)
            | Item::DataFamilyInst(_) => {}
        }
    }

    /// Check a value definition.
    /// Extract parameter types from a function type.
    /// `a -> b -> c` → `[a, b]` (not including the final result type).
    fn extract_param_types_inner(ty: &Ty) -> Vec<Ty> {
        let mut params = Vec::new();
        let mut current = ty;
        while let Ty::Fun(arg, ret) = current {
            params.push(arg.as_ref().clone());
            current = ret.as_ref();
        }
        params
    }

    fn check_value_def(&mut self, value_def: &ValueDef) {
        // Taken first: a definition checked inside this one is not the method.
        let method_hint = self.instance_method_hint.take();
        // Save constraint count for per-binding scoping
        let constraint_start = self.constraints.len();
        let errors_at_start = self.diag.error_count();

        // If ScopedTypeVariables is enabled and the sig has forall-bound vars,
        // instantiate the scheme and register scoped type variables so that
        // body annotations can reference the same type variables.
        let scoped_var_ids: Vec<u32>;
        // The signature's variables, by id, as the copy checked here has them.
        let mut sig_instance: FxHashMap<u32, Ty> = FxHashMap::default();
        let declared_ty = if self.scoped_type_variables {
            if let Some(sig) = &value_def.sig {
                if !sig.vars.is_empty() {
                    let (instantiated, subst) = crate::instantiate::instantiate_scoped(self, sig);
                    scoped_var_ids = sig.vars.iter().map(|v| v.id).collect();
                    self.push_scoped_type_vars(&subst);
                    sig_instance = subst;
                    Some(instantiated)
                } else {
                    scoped_var_ids = Vec::new();
                    Some(sig.ty.clone())
                }
            } else {
                scoped_var_ids = Vec::new();
                None
            }
        } else {
            scoped_var_ids = Vec::new();
            // Check against a fresh copy of the signature. A source type
            // variable's id is its name's symbol, so the `a` of every
            // signature is one variable: checking one definition solved the
            // others' `a` (#97).
            value_def.sig.as_ref().map(|sig| {
                let vars = if sig.vars.is_empty() {
                    sig.ty.free_vars()
                } else {
                    sig.vars.clone()
                };
                let scheme = Scheme::poly(vars, sig.ty.clone());
                let (instantiated, subst) = crate::instantiate::instantiate_scoped(self, &scheme);
                sig_instance = subst;
                instantiated
            })
        };

        // For rank-2 types: if the declared type has Forall in parameter positions,
        // pre-bind the equation parameters with those Forall types so that each use
        // in the body gets fresh instantiation.
        if let Some(declared) = &declared_ty {
            let param_types = Self::extract_param_types_inner(declared);
            let has_rank2_params = param_types.iter().any(|t| matches!(t, Ty::Forall(..)));
            if has_rank2_params {
                // Pre-register parameter types as schemes for each equation
                for eq in &value_def.equations {
                    for (pat, param_ty) in eq.pats.iter().zip(param_types.iter()) {
                        if let Ty::Forall(vars, body) = param_ty {
                            // Bind pattern variables with the Forall as a scheme
                            // so each use in the body instantiates freshly
                            if let bhc_hir::Pat::Var(_name, def_id, _) = pat {
                                let scheme = Scheme::poly(vars.clone(), body.as_ref().clone());
                                self.env.insert_global(*def_id, scheme);
                            }
                        }
                    }
                }
            }
        }

        // Infer the type from equations. An argument a type family needs can
        // be known only from the signature (`unsafeInlineIO m = case internal
        // m realWorld# …` learns `m :: IO a` from `IO a -> a`), so equalities
        // that wait on one are retried after the signature is unified.
        let outer_deferred = self.deferred_family_eqs.replace(Vec::new());
        let inferred_ty = self.infer_equations(&value_def.equations, value_def.span);

        // Pop scoped type variables after inference
        if !scoped_var_ids.is_empty() {
            self.pop_scoped_type_vars(&scoped_var_ids);
        }

        // If there's a declared type, unify with inferred type. Still within
        // the binding: a family equality the signature does not settle yet
        // waits until it has been unified whole.
        let errors_before = self.diag.error_count();
        if let Some(declared) = &declared_ty {
            self.unify(declared, &inferred_ty, value_def.span);
        }
        // An instance method checked bare has the class's type at the
        // instance: unified before its constraints are solved, so a `Num`
        // variable of a function it uses is the instance's type, not
        // defaulted. `uniformRM = unsignedBitmaskWithRejectionRM` at
        // `Word64` (random) had it defaulted to `Int`. A mismatch is not
        // reported here: `guide_instance_method_type` reports it (E0045).
        if let Some(hint) = &method_hint {
            let earlier = self.diag.take_diagnostics();
            self.unify(hint, &inferred_ty, value_def.span);
            let _ = self.diag.take_diagnostics();
            for d in earlier {
                self.diag.emit(d);
            }
        }
        let deferred = std::mem::replace(&mut self.deferred_family_eqs, outer_deferred);
        for (t1, t2, span) in deferred.into_iter().flatten() {
            self.unify(&t1, &t2, span);
        }
        for (arg, result, span) in std::mem::take(&mut self.pending_try_apps) {
            self.refine_exception_try(&arg, &result, span);
        }
        if let Some(declared) = &declared_ty {
            if self.diag.error_count() == errors_before && !self.checking_instance_methods {
                self.check_signature_variables_rigid(value_def, declared);
            }
        }

        // Solve constraints accumulated during this binding's inference.
        // Unsolved constraints (involving type variables) become part of the scheme.
        // A signature's own variables are not defaulted: their constraints
        // must come from the signature (#97).
        let check_context = value_def.sig.is_some()
            && !self.checking_instance_methods
            && self.diag.error_count() == errors_at_start;
        // An instance method checked against its class signature with a
        // dictionary-passed `Num` of its own (`csum :: Num a => f a -> a`,
        // BHC-BRIEF-0011) keeps that variable too: defaulted, the body's
        // `+` was `Int`'s whatever the dictionary passed.
        let num_method = self.checking_instance_methods
            && bhc_types::num_dicts_enabled()
            && value_def.sig.as_ref().is_some_and(|sig| {
                !sig.constraints.is_empty()
                    && sig
                        .constraints
                        .iter()
                        .all(|c| bhc_types::numeric_class_dict_passed(c.class.as_str()))
            });
        let outer_rigid = std::mem::take(&mut self.rigid_vars);
        if check_context || num_method {
            for ty in sig_instance.values() {
                if let Ty::Var(v) = self.subst.apply_resolved(ty) {
                    self.rigid_vars.insert(v.id);
                }
            }
        }
        // The signature checked here may itself be over those copies, and
        // instantiated afresh (`sig_instance`): its copy of one is rigid too.
        for ty in &self.instance_num_context {
            let Ty::Var(copy) = ty else { continue };
            let images = [Some(ty.clone()), sig_instance.get(&copy.id).cloned()];
            for image in images.into_iter().flatten() {
                if let Ty::Var(v) = self.subst.apply_resolved(&image) {
                    self.rigid_vars.insert(v.id);
                }
            }
        }
        // A FUNCTION binding without a signature is generalized over its
        // class-constrained variables, as in Haskell: `f a = 1 - a` is
        // `Num a => a -> a`. Defaulting them here fixed such a function at
        // `Int` (`f 0.25` was rejected), and defaulting the body's recorded
        // types later left `Int` literals in its `Double` copy, which then
        // computed garbage (#187). A pattern binding (`x = 1 + 2`, or a
        // point-free `f = \x -> …`) keeps the monomorphism restriction.
        let unsigned_function = value_def.sig.is_none()
            && !self.checking_instance_methods
            && value_def
                .equations
                .first()
                .is_some_and(|eq| !eq.pats.is_empty());
        if unsigned_function {
            // Fully resolved: the substitution is triangular, and one step of
            // it can leave the argument at a variable the result is bound
            // through (`g a = a + 1` read `v1 -> v2` with `v1 := v2`), which
            // then is not quantified and is defaulted.
            let resolved = self.subst.apply_resolved(&inferred_ty);
            let candidates = self.generalize(&resolved).vars;
            self.local_generalized_vars
                .extend(candidates.iter().cloned());
            self.function_generalized_vars = candidates.into_iter().collect();
        }
        let unsolved = self.solve_constraints_partition(constraint_start);
        self.function_generalized_vars.clear();
        self.rigid_vars = outer_rigid;
        for (sig_id, copy) in &sig_instance {
            for ty in [copy.clone(), self.subst.apply_resolved(copy)] {
                if let Ty::Var(w) = ty {
                    if w.id != *sig_id {
                        self.sig_var_origins.insert(w.id, *sig_id);
                    }
                }
            }
        }
        // With ScopedTypeVariables a signature with no quantified variables
        // is checked as written, not through a copy: an instance method's
        // shape over the head's copies (`showsPrec :: Int -> Wrap a -> ShowS`)
        // has nothing in `sig_instance`. The body's variables, unified with
        // those copies, were then not traced to the head's, and lowering
        // showed `showsPrec 11 x` at the instance's `a` as a machine int:
        // `print (Wrap (Just 1))` printed an address.
        if self.scoped_type_variables {
            if let Some(sig) = value_def.sig.as_ref().filter(|sig| sig.vars.is_empty()) {
                for v in sig.ty.free_vars() {
                    if let Ty::Var(w) = self.subst.apply_resolved(&Ty::Var(v.clone())) {
                        if w.id != v.id {
                            self.sig_var_origins.entry(w.id).or_insert(v.id);
                        }
                    }
                }
            }
        }
        if check_context {
            if let Some(sig) = &value_def.sig {
                self.check_signature_context(value_def, sig, &sig_instance, &unsolved);
            }
        }

        // Generalize and store the scheme
        let final_ty = if unsigned_function {
            self.subst.apply_resolved(&inferred_ty)
        } else {
            self.apply_subst(&inferred_ty)
        };
        if !self.checking_instance_methods && self.diag.error_count() == errors_at_start {
            self.check_ambiguous_container_number(value_def, &final_ty, &unsolved);
        }
        // A record field accessor generated by lowering has no signature, but
        // its scheme (`T a -> FieldType`) was registered with the data type.
        // Re-inference can lose the field type (`rd :: R -> Integer` came out
        // as `R -> t`), so the registered scheme stands.
        let accessor_scheme = if value_def.sig.is_none()
            && self
                .field_name_to_con
                .get(&value_def.name)
                .is_some_and(|fields| fields.iter().any(|(_, acc)| *acc == value_def.id))
        {
            self.env.lookup_global(value_def.id).cloned()
        } else {
            None
        };
        let scheme = if let Some(registered) = accessor_scheme {
            registered
        } else if let Some(sig) = &value_def.sig {
            // Has explicit type signature — use it (it already has constraints).
            // Mark as explicit so finalization doesn't substitute away the
            // universally quantified type variables.
            self.explicit_sig_defs.insert(value_def.id);
            sig.clone()
        } else if unsolved.is_empty() {
            // No unsolved constraints — simple generalization
            self.generalize(&final_ty)
        } else {
            // Unsolved constraints — generalize with them
            self.generalize_with_constraints(&final_ty, unsolved)
        };

        self.def_schemes.insert(value_def.id, scheme.clone());
        self.env.insert_global(value_def.id, scheme);
    }

    /// Report a numeric constraint on a container whose type nothing
    /// determines: `length 1` asks for `Num (t a)`, with `t` in neither the
    /// definition's type nor anything else, so no instance can ever be
    /// chosen. GHC rejects it as ambiguous; bhc made it part of the scheme
    /// and failed later in code generation (#97).
    fn check_ambiguous_container_number(
        &mut self,
        value_def: &ValueDef,
        final_ty: &Ty,
        unsolved: &[Constraint],
    ) {
        let in_type: rustc_hash::FxHashSet<u32> =
            final_ty.free_vars().iter().map(|v| v.id).collect();
        for constraint in unsolved {
            if !matches!(
                constraint.class.as_str(),
                "Num" | "Fractional" | "Integral" | "Floating" | "RealFrac" | "RealFloat"
            ) {
                continue;
            }
            let [arg] = constraint.args.as_slice() else {
                continue;
            };
            let arg = self.subst.apply_resolved(arg);
            let Ty::App(head, _) = &arg else {
                continue;
            };
            let Ty::Var(head) = self.subst.apply_resolved(head) else {
                continue;
            };
            if in_type.contains(&head.id) {
                continue;
            }
            // The container is `t`, its other variables `a`, `b`, ...
            let others: Vec<TyVar> = arg
                .free_vars()
                .into_iter()
                .filter(|v| v.id != head.id)
                .collect();
            let mut names = signature_variable_names(&others);
            names.insert(head.id, "t".to_string());
            let shown = crate::diagnostics::pretty_ty(&rename_vars(&arg, &names));
            let class = constraint.class.as_str();
            let diag = Diagnostic::error(format!(
                "No instance for `{class} {shown}` in `{}`",
                value_def.name.as_str()
            ))
            .with_code("E0006")
            .with_label(
                self.full_span(constraint.span),
                "a number is used here where a container is expected",
            )
            .with_note(
                "nothing determines the container type `t`, and no container is a number"
                    .to_string(),
            );
            self.emit_error(diag);
            return;
        }
    }

    /// Report a constraint the definition needs on one of its signature's
    /// type variables that the signature's context does not provide:
    /// `g :: a -> a; g x = x + 1` compiled, and its `Num a` was defaulted to
    /// `Int` (#97).
    ///
    /// Only the standard classes, whose superclasses are known here, are
    /// checked; a variable the context gives any other class is skipped,
    /// since that class may have the needed one as a superclass.
    fn check_signature_context(
        &mut self,
        value_def: &ValueDef,
        sig: &Scheme,
        sig_instance: &FxHashMap<u32, Ty>,
        needed: &[Constraint],
    ) {
        // What the context gives each signature variable.
        let mut given: FxHashMap<u32, Vec<&'static str>> = FxHashMap::default();
        let mut opaque: rustc_hash::FxHashSet<u32> = rustc_hash::FxHashSet::default();
        for constraint in &sig.constraints {
            let [Ty::Var(v)] = constraint.args.as_slice() else {
                // A context on a compound type (`Show (f a)`) may provide
                // anything for its variables.
                for arg in &constraint.args {
                    for v in arg.free_vars() {
                        if let Some(Ty::Var(w)) = sig_instance
                            .get(&v.id)
                            .map(|t| self.subst.apply_resolved(t))
                        {
                            opaque.insert(w.id);
                        }
                    }
                }
                continue;
            };
            let Some(Ty::Var(w)) = sig_instance
                .get(&v.id)
                .map(|t| self.subst.apply_resolved(t))
            else {
                continue;
            };
            match standard_class_closure(constraint.class.as_str()) {
                Some(classes) => given.entry(w.id).or_default().extend(classes),
                None => {
                    opaque.insert(w.id);
                }
            }
        }
        let names: FxHashMap<u32, String> = {
            let declared: Vec<TyVar> = sig_instance
                .values()
                .filter_map(|t| match self.subst.apply_resolved(t) {
                    Ty::Var(v) => Some(v),
                    _ => None,
                })
                .collect();
            signature_variable_names(&declared)
        };
        for constraint in needed {
            let class = constraint.class.as_str();
            if standard_class_closure(class).is_none() {
                continue;
            }
            let [arg] = constraint.args.as_slice() else {
                continue;
            };
            let Ty::Var(v) = self.subst.apply_resolved(arg) else {
                continue;
            };
            if !self.rigid_vars_of(sig_instance).contains(&v.id) || opaque.contains(&v.id) {
                continue;
            }
            if given.get(&v.id).is_some_and(|g| g.contains(&class)) {
                continue;
            }
            let var = names.get(&v.id).map_or("a", String::as_str);
            let diag = Diagnostic::error(format!(
                "No instance for `{class} {var}` in `{}`",
                value_def.name.as_str()
            ))
            .with_code("E0040")
            .with_label(
                self.full_span(value_def.span),
                format!("the definition needs `{class} {var}`"),
            )
            .with_note(format!(
                "add `{class} {var}` to the context of `{}`'s signature",
                value_def.name.as_str()
            ));
            self.emit_error(diag);
            return;
        }
    }

    /// The ids the signature's variables have under the current
    /// substitution.
    fn rigid_vars_of(&self, sig_instance: &FxHashMap<u32, Ty>) -> rustc_hash::FxHashSet<u32> {
        sig_instance
            .values()
            .filter_map(|t| match self.subst.apply_resolved(t) {
                Ty::Var(v) => Some(v.id),
                _ => None,
            })
            .collect()
    }

    /// A signature's type variables are rigid: the definition must work for
    /// every type, so after unifying the signature with the definition each
    /// of them must still be a distinct, unsolved variable (#97).
    ///
    /// `g :: a -> a; g x = True` compiled: the signature's `a` was an
    /// ordinary unification variable, and the definition solved it to
    /// `Bool`.
    fn check_signature_variables_rigid(&mut self, value_def: &ValueDef, declared: &Ty) {
        let rigid = declared.free_vars();
        let mut images: Vec<(u32, Ty)> = Vec::new();
        for var in &rigid {
            let image = self.subst.apply_resolved(&Ty::Var(var.clone()));
            let clash = match &image {
                Ty::Var(v) => images.iter().any(|(other, img)| {
                    *other != var.id && matches!(img, Ty::Var(w) if w.id == v.id)
                }),
                _ => true,
            };
            if clash {
                let names = signature_variable_names(&rigid);
                let shown_sig = crate::diagnostics::pretty_ty(&rename_vars(declared, &names));
                let shown_sig = match declared {
                    Ty::Fun(..) => shown_sig
                        .strip_prefix('(')
                        .and_then(|s| s.strip_suffix(')'))
                        .map_or(shown_sig.clone(), str::to_string),
                    _ => shown_sig,
                };
                let var_name = names.get(&var.id).map_or("a", String::as_str);
                let (message, label) = match &image {
                    Ty::Var(_) => (
                        format!(
                            "`{}` is less polymorphic than its signature `{shown_sig}`",
                            value_def.name.as_str()
                        ),
                        format!(
                            "the definition makes the signature's `{var_name}` the same type \
                             as another of its type variables"
                        ),
                    ),
                    concrete => (
                        format!(
                            "`{}` is less polymorphic than its signature `{shown_sig}`",
                            value_def.name.as_str()
                        ),
                        format!(
                            "the definition only works when `{var_name}` is `{}`",
                            crate::diagnostics::pretty_ty(&rename_vars(concrete, &names))
                        ),
                    ),
                };
                let diag = Diagnostic::error(message)
                    .with_code("E0010")
                    .with_label(self.full_span(value_def.span), label)
                    .with_note(format!(
                        "a type variable in a signature stands for every type: \
                         the definition must not choose `{var_name}`"
                    ));
                self.emit_error(diag);
                return;
            }
            images.push((var.id, image));
        }
    }

    /// Infer the type of a list of equations (function clauses).
    fn infer_equations(&mut self, equations: &[Equation], span: Span) -> Ty {
        if equations.is_empty() {
            return self.fresh_ty();
        }

        // Equations that match a GADT constructor refine its indices
        // differently (`eval (I n) = n` at `E Int`, `eval (B b) = b` at
        // `E Bool`), so each is checked against a shared outer type and its
        // refinements are dropped afterwards, as for GADT case alternatives
        // (#33). The outer type takes each such argument's general GADT type.
        let n_args = equations[0].pats.len();
        let gadt_args: Vec<Option<Ty>> = (0..n_args)
            .map(|i| {
                equations.iter().find_map(|eq| {
                    eq.pats
                        .get(i)
                        .and_then(|p| crate::infer::gadt_general_type(self, p))
                })
            })
            .collect();
        if equations.len() > 1 && gadt_args.iter().any(Option::is_some) {
            let result = self.fresh_ty();
            let outer = gadt_args.into_iter().rev().fold(result, |acc, arg| {
                let arg = arg.unwrap_or_else(|| self.fresh_ty());
                Ty::fun(arg, acc)
            });
            for eq in equations {
                self.in_gadt_branch(|ctx| {
                    let eq_ty = ctx.infer_equation(eq);
                    ctx.unify(&outer, &eq_ty, span);
                });
            }
            return outer;
        }

        // All equations must have the same type
        let first_ty = self.infer_equation(&equations[0]);

        for eq in equations.iter().skip(1) {
            let eq_ty = self.infer_equation(eq);
            self.unify(&first_ty, &eq_ty, span);
        }

        first_ty
    }

    /// Check one branch of a match on a GADT, whose refinements of the type's
    /// indices hold only there.
    ///
    /// The types its refinements settle are kept for lowering: in `sh (Eql a
    /// b) = show (ev a == ev b)`, `show` is at `Bool`, which the substitution
    /// dropped here alone says.
    pub(crate) fn in_gadt_branch<R>(&mut self, check: impl FnOnce(&mut Self) -> R) -> R {
        let saved_subst = self.subst.clone();
        let outside = std::mem::take(&mut self.expr_types);
        let result = check(self);
        let inside = std::mem::replace(&mut self.expr_types, outside);
        for (span, ty) in inside {
            if !ty.free_vars().is_empty() {
                let settled = self.subst.apply_resolved(&ty);
                if settled.free_vars().is_empty() {
                    self.branch_expr_types.entry(span).or_insert(settled);
                }
            }
            self.expr_types.insert(span, ty);
        }
        self.subst = saved_subst;
        result
    }

    /// Infer the type of a single equation.
    fn infer_equation(&mut self, equation: &Equation) -> Ty {
        // Enter a new scope for pattern bindings
        self.env.push_scope();

        // Build function type from patterns
        let mut arg_types = Vec::new();
        for pat in &equation.pats {
            let pat_ty = self.infer_pattern(pat);
            arg_types.push(pat_ty);
        }

        // Infer RHS type
        let rhs_ty = self.infer_expr(&equation.rhs);

        // Exit scope
        self.env.pop_scope();

        // Build function type: arg1 -> arg2 -> ... -> result
        arg_types
            .into_iter()
            .rev()
            .fold(rhs_ty, |acc, arg_ty| Ty::fun(arg_ty, acc))
    }

    /// Emit a diagnostic error.
    pub fn emit_error(&mut self, diagnostic: Diagnostic) {
        self.diag.emit(diagnostic);
    }

    /// Check if any errors have been emitted.
    #[must_use]
    pub fn has_errors(&self) -> bool {
        self.diag.has_errors()
    }

    /// Take all diagnostics.
    pub fn take_diagnostics(&mut self) -> Vec<Diagnostic> {
        self.diag.take_diagnostics()
    }

    /// Put back diagnostics taken with [`Self::take_diagnostics`].
    pub(crate) fn restore_diagnostics(&mut self, diagnostics: Vec<Diagnostic>) {
        for d in diagnostics {
            self.diag.emit(d);
        }
    }

    /// Create a `FullSpan` from a Span.
    #[must_use]
    pub const fn full_span(&self, span: Span) -> FullSpan {
        FullSpan::new(self.file_id, span)
    }

    /// Convert the context into a `TypedModule`.
    #[must_use]
    /// `ty` with every reducible type family application inside it reduced.
    /// `families` names the families worth trying (see
    /// [`TypeEnv::reducible_family_names`]), so a type that mentions none
    /// costs one walk.
    fn reduce_families_deep(&self, ty: &Ty, families: &rustc_hash::FxHashSet<Symbol>) -> Ty {
        match ty {
            Ty::App(f, a) => {
                let applied = Ty::App(
                    Box::new(self.reduce_families_deep(f, families)),
                    Box::new(self.reduce_families_deep(a, families)),
                );
                let mut head = &applied;
                while let Ty::App(inner, _) = head {
                    head = inner;
                }
                if !matches!(head, Ty::Con(c) if families.contains(&c.name)) {
                    return applied;
                }
                let reduced = crate::unify::try_reduce_type_family(self, &applied);
                if reduced == applied {
                    applied
                } else {
                    self.reduce_families_deep(&reduced, families)
                }
            }
            Ty::Fun(a, r) => Ty::Fun(
                Box::new(self.reduce_families_deep(a, families)),
                Box::new(self.reduce_families_deep(r, families)),
            ),
            Ty::List(e) => Ty::List(Box::new(self.reduce_families_deep(e, families))),
            Ty::Tuple(es) => Ty::Tuple(
                es.iter()
                    .map(|e| self.reduce_families_deep(e, families))
                    .collect(),
            ),
            other => other.clone(),
        }
    }

    /// Finish type checking `hir`: the types of its expressions, binders and
    /// definitions under the final substitution.
    pub fn into_typed_module(self, hir: Module) -> TypedModule {
        // Apply final substitution to all expression types. Single-pass apply:
        // these values are baked into Core by lowering, and codegen's width
        // inference relies on many leaves staying unresolved.
        let expr_types: rustc_hash::FxHashMap<Span, Ty> = self
            .expr_types
            .iter()
            .map(|(id, ty)| (*id, self.subst.apply(ty)))
            .collect();

        // A fixpoint-resolved copy for lowering's dispatch decisions only (never
        // baked into Core). Resolves triangular chains that a single apply leaves
        // partial, e.g. `return 42 :: M a` recorded as `App(Var m, Int)`.
        // Type family applications are reduced in this copy too: lowering
        // and codegen dispatch on the type (`print` at `[Elem String]` has to
        // know it is showing a `String`), and neither can reduce a family.
        let families = self.env.reducible_family_names();
        let resolved_expr_types: rustc_hash::FxHashMap<Span, Ty> = self
            .expr_types
            .iter()
            .map(|(id, ty)| {
                let ty = self.branch_expr_types.get(id).unwrap_or(ty);
                let resolved = self.subst.apply_resolved(ty);
                if families.is_empty() {
                    (*id, resolved)
                } else {
                    (*id, self.reduce_families_deep(&resolved, &families))
                }
            })
            .collect();

        let binder_types: FxHashMap<DefId, Ty> = self
            .env
            .pattern_var_types()
            .map(|(id, ty)| {
                let resolved = self.subst.apply_resolved(ty);
                if families.is_empty() {
                    (id, resolved)
                } else {
                    (id, self.reduce_families_deep(&resolved, &families))
                }
            })
            .collect();

        // Apply final substitution to all definition schemes
        // Also clean up quantified variables that have been resolved
        let explicit_sig_defs = &self.explicit_sig_defs;
        let def_schemes = self
            .def_schemes
            .into_iter()
            .map(|(id, scheme)| {
                // For functions with explicit type signatures, preserve the original
                // scheme as-is. The type variables are universally quantified and
                // should not be resolved by unification with call-site types.
                if explicit_sig_defs.contains(&id) {
                    return (id, scheme);
                }

                let applied_ty = self.subst.apply(&scheme.ty);

                // Apply substitution to constraint args too, so type variable IDs
                // stay consistent between the type and constraints
                let applied_constraints: Vec<_> = scheme
                    .constraints
                    .into_iter()
                    .map(|c| {
                        let applied_args: Vec<Ty> =
                            c.args.iter().map(|arg| self.subst.apply(arg)).collect();
                        Constraint::new_multi(c.class, applied_args, c.span)
                    })
                    .collect();

                // Collect all free vars from both the type and constraints
                let mut all_free_vars = applied_ty.free_vars();
                for c in &applied_constraints {
                    for arg in &c.args {
                        for v in arg.free_vars() {
                            if !all_free_vars.iter().any(|fv| fv.id == v.id) {
                                all_free_vars.push(v);
                            }
                        }
                    }
                }
                let all_free_var_ids: std::collections::HashSet<u32> =
                    all_free_vars.iter().map(|v| v.id).collect();

                // Rebuild vars from free vars in the applied type and constraints.
                // First try to keep original vars that are still free,
                // then add any new free vars from substitution.
                let mut remaining_vars: Vec<_> = scheme
                    .vars
                    .into_iter()
                    .filter(|v| all_free_var_ids.contains(&v.id))
                    .collect();
                let remaining_var_ids: std::collections::HashSet<u32> =
                    remaining_vars.iter().map(|v| v.id).collect();
                for fv in &all_free_vars {
                    if !remaining_var_ids.contains(&fv.id) {
                        remaining_vars.push(fv.clone());
                    }
                }

                // Filter constraints to only those relevant to remaining variables
                let remaining_constraints: Vec<_> = applied_constraints
                    .into_iter()
                    .filter(|c| {
                        c.args.iter().any(|arg| {
                            arg.free_vars()
                                .iter()
                                .any(|v| all_free_var_ids.contains(&v.id))
                        })
                    })
                    .collect();

                (
                    id,
                    Scheme {
                        vars: remaining_vars,
                        constraints: remaining_constraints,
                        ty: applied_ty,
                    },
                )
            })
            .collect();

        TypedModule {
            hir,
            expr_types,
            resolved_expr_types,
            sig_var_origins: self.sig_var_origins.clone(),
            def_schemes,
            binder_types,
            type_family_equations: self.env.type_family_equations(),
            type_aliases: self.type_aliases.clone(),
            warnings: Vec::new(),
        }
    }

    /// Whether `def` is a record field selector lowering generated.
    pub(crate) fn is_field_selector(&self, def: &bhc_hir::ValueDef) -> bool {
        self.field_name_to_con
            .get(&def.name)
            .is_some_and(|fields| fields.iter().any(|(_, acc)| *acc == def.id))
    }

    /// `-Wmissing-signatures` (in `-Wall`): a top-level binding written
    /// without a type signature, with the type inferred for it. Record field
    /// selectors and bindings lowering generates (`$...`) are not written,
    /// so they are skipped. The driver shows these only when the flag is on.
    #[must_use]
    pub fn missing_signature_warnings(&self, hir: &Module) -> Vec<Diagnostic> {
        let mut warnings = Vec::new();
        for item in &hir.items {
            let bhc_hir::Item::Value(def) = item else {
                continue;
            };
            let name = def.name.as_str();
            if def.sig.is_some() || name.starts_with('$') {
                continue;
            }
            if self.is_field_selector(def) {
                continue;
            }
            let Some(scheme) = self.def_schemes.get(&def.id) else {
                continue;
            };
            // Through the substitution's chains, as the binding was
            // compiled: printed as stored, `double x = x * 2` read
            // `a -> Int`.
            let resolved = Scheme {
                vars: scheme.vars.clone(),
                constraints: scheme
                    .constraints
                    .iter()
                    .map(|c| {
                        Constraint::new_multi(
                            c.class,
                            c.args
                                .iter()
                                .map(|a| self.subst.apply_resolved(a))
                                .collect(),
                            c.span,
                        )
                    })
                    .collect(),
                ty: self.subst.apply_resolved(&scheme.ty),
            };
            let signature = crate::diagnostics::pretty_signature(&resolved);
            // The name at the start of the definition, not every equation.
            let lo = def.span.lo.0;
            let len = u32::try_from(name.len()).unwrap_or(0);
            let at_name = if def.span.is_dummy() || def.span.len() < len {
                def.span
            } else {
                Span::from_raw(lo, lo + len)
            };
            warnings.push(
                Diagnostic::warning(format!(
                    "top-level binding with no type signature: `{name} :: {signature}`"
                ))
                .with_code("W0002")
                .with_label(self.full_span(at_name), "add a type signature")
                .with_note(format!("inferred: {name} :: {signature}")),
            );
        }
        warnings
    }
}

// Forward declarations for methods implemented in other modules
impl TyCtxt {
    /// Unify two types (implemented in unify.rs).
    pub fn unify(&mut self, t1: &Ty, t2: &Ty, span: Span) {
        crate::unify::unify(self, t1, t2, span);
    }

    /// Subsumption check for higher-rank types.
    ///
    /// Checks that `actual` is at least as polymorphic as `expected`.
    /// - If `actual` has Forall: instantiate it with fresh vars, then recurse
    /// - If `expected` has Forall: skolemize it (treat bound vars as rigid), then recurse
    /// - Otherwise: unify normally
    pub fn subsume(&mut self, actual: &Ty, expected: &Ty, span: Span) {
        let actual_resolved = self.subst.apply(actual);
        let expected_resolved = self.subst.apply(expected);

        match (&actual_resolved, &expected_resolved) {
            // Actual has extra forall: instantiate it (it's more polymorphic than needed)
            (Ty::Forall(vars, body), _) => {
                let scheme = Scheme::poly(vars.clone(), body.as_ref().clone());
                let instantiated = self.instantiate(&scheme);
                self.subsume(&instantiated, &expected_resolved, span);
            }
            // Expected has forall: the actual must work for all instantiations
            // For a simple rank-2 check, instantiate with fresh vars and unify
            (_, Ty::Forall(vars, body)) => {
                let scheme = Scheme::poly(vars.clone(), body.as_ref().clone());
                let instantiated = self.instantiate(&scheme);
                self.subsume(&actual_resolved, &instantiated, span);
            }
            // Both monomorphic: plain unification
            _ => {
                self.unify(&actual_resolved, &expected_resolved, span);
            }
        }
    }

    /// Instantiate a type scheme (implemented in instantiate.rs).
    pub fn instantiate(&mut self, scheme: &Scheme) -> Ty {
        crate::instantiate::instantiate(self, scheme)
    }

    /// Instantiate a type scheme for an existential pattern match.
    /// Treats constraints as "given" evidence rather than "wanted".
    pub fn instantiate_as_given(&mut self, scheme: &Scheme) -> Ty {
        crate::instantiate::instantiate_as_given(self, scheme)
    }

    /// Generalize a type (implemented in generalize.rs).
    #[must_use]
    pub fn generalize(&self, ty: &Ty) -> Scheme {
        crate::generalize::generalize(self, ty)
    }

    /// Generalize a type with constraints (implemented in generalize.rs).
    #[must_use]
    pub fn generalize_with_constraints(&self, ty: &Ty, constraints: Vec<Constraint>) -> Scheme {
        crate::generalize::generalize_with_constraints(self, ty, constraints)
    }

    /// Infer the type of an expression (implemented in infer.rs).
    pub fn infer_expr(&mut self, expr: &bhc_hir::Expr) -> Ty {
        crate::infer::infer_expr(self, expr)
    }

    /// Infer the type of a pattern (implemented in pattern.rs).
    pub fn infer_pattern(&mut self, pat: &Pat) -> Ty {
        crate::pattern::infer_pattern(self, pat)
    }

    /// Check a pattern against an expected type (implemented in pattern.rs).
    pub fn check_pattern(&mut self, pat: &Pat, expected: &Ty) {
        crate::pattern::check_pattern(self, pat, expected);
    }

    /// Check a binding (implemented in infer.rs).
    pub fn check_binding(&mut self, binding: &Binding) {
        crate::infer::check_binding(self, binding);
    }
}

/// Class names for which typeck is the authority on instance resolution,
/// i.e. the classes handled by [`TyCtxt::is_builtin_instance`] and
/// [`TyCtxt::is_builtin_instance_multi`]. A concrete, unsolvable constraint for
/// one of these is a genuine type error (`Num Bool`). Any OTHER class is either
/// a user class typeck tracks via a registered `ClassInfo`/instances, or an
/// imported class typeck knows nothing about (whose dictionaries hir-to-core
/// resolves) — the caller decides which by consulting the env before erroring.
fn is_typeck_builtin_class(name: &str) -> bool {
    matches!(
        name,
        // Numeric / comparison / show hierarchy (see is_builtin_instance)
        "Num" | "Eq"
            | "Ord"
            | "Show"
            | "Read"
            | "Fractional"
            | "Enum"
            | "Bounded"
            | "Integral"
            | "IsList"
            // Structural / literal classes
            | "IsString"
            | "Semigroup"
            | "Monoid"
            | "Hashable"
            | "Generic"
            | "NFData"
            // Functor / monad family (is_builtin_instance + _multi)
            | "Functor"
            | "Foldable"
            | "Traversable"
            | "Applicative"
            | "Monad"
            | "Alternative"
            | "MonadPlus"
            | "MonadFail"
    )
}

impl TyCtxt {
    /// `Ptr t`.
    fn ptr_of(&self, t: Ty) -> Ty {
        let ptr = TyCon::new(
            Symbol::intern("Ptr"),
            Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star)),
        );
        Ty::App(Box::new(Ty::Con(ptr)), Box::new(t))
    }

    /// `IO t`.
    fn io_of(&self, t: Ty) -> Ty {
        Ty::App(Box::new(Ty::Con(self.builtins.io_con.clone())), Box::new(t))
    }
}

/// `first` for `Control.Arrow.first`, `.` for `Control.Category..`: a name
/// without its module qualifier.
fn without_module(name: Symbol) -> Symbol {
    let mut rest = name.as_str();
    while let Some((module, tail)) = rest.split_once('.') {
        if tail.is_empty() || !module.starts_with(|c: char| c.is_uppercase()) {
            break;
        }
        rest = tail;
    }
    Symbol::intern(rest)
}

/// `showsPrec :: Int -> T -> ShowS` or `showList :: [T] -> ShowS` of a
/// single-parameter `Show` instance at `T`, or `readsPrec :: Int -> ReadS T`
/// / `readList :: ReadS [T]` of a `Read` instance; `None` for anything else.
fn show_method_shape(instance: &InstanceDef, method: Symbol) -> Option<Ty> {
    if !matches!(
        instance.class.as_str(),
        "Show" | "Read" | "Storable" | "Eq" | "Ord"
    ) || instance.types.len() != 1
    {
        return None;
    }
    let t = instance.types[0].clone();
    let fun = |a: Ty, b: Ty| Ty::Fun(Box::new(a), Box::new(b));
    // Eq and Ord (BHC-BRIEF-0009): checked so `x == y` / `compare x y` at
    // the head's variables have types to compare them through `targs`.
    if matches!(instance.class.as_str(), "Eq" | "Ord") {
        let con = |n: &str| Ty::Con(TyCon::new(Symbol::intern(n), Kind::Star));
        let binary = |r: Ty| fun(t.clone(), fun(t.clone(), r));
        return match method.as_str() {
            "==" | "/=" | "<" | "<=" | ">" | ">=" => Some(binary(con("Bool"))),
            "compare" => Some(binary(con("Ordering"))),
            "max" | "min" => Some(binary(t.clone())),
            _ => None,
        };
    }
    if instance.class.as_str() == "Storable" {
        // sizeOf/alignment :: T -> Int; peek :: Ptr T -> IO T; poke :: Ptr T
        // -> T -> IO (); the ElemOff/ByteOff forms with an Int offset (the
        // ByteOff pointer is to bytes, written `Ptr b`, here `Ptr T`).
        let int = Ty::Con(TyCon::new(Symbol::intern("Int"), Kind::Star));
        let ptr = Ty::App(
            Box::new(Ty::Con(TyCon::new(
                Symbol::intern("Ptr"),
                Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star)),
            ))),
            Box::new(t.clone()),
        );
        let io = |x: Ty| {
            Ty::App(
                Box::new(Ty::Con(TyCon::new(
                    Symbol::intern("IO"),
                    Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star)),
                ))),
                Box::new(x),
            )
        };
        return match method.as_str() {
            "sizeOf" | "alignment" => Some(fun(t, int)),
            "peek" => Some(fun(ptr, io(t))),
            "poke" => Some(fun(ptr, fun(t, io(Ty::unit())))),
            "peekElemOff" | "peekByteOff" => Some(fun(ptr, fun(int, io(t)))),
            "pokeElemOff" | "pokeByteOff" => Some(fun(ptr, fun(int, fun(t, io(Ty::unit()))))),
            _ => None,
        };
    }
    let string = Ty::List(Box::new(Ty::Con(TyCon::new(
        Symbol::intern("Char"),
        Kind::Star,
    ))));
    let int = Ty::Con(TyCon::new(Symbol::intern("Int"), Kind::Star));
    if instance.class.as_str() == "Read" {
        let reads_of = |x: Ty| {
            fun(
                string.clone(),
                Ty::List(Box::new(Ty::Tuple(vec![x, string.clone()]))),
            )
        };
        return match method.as_str() {
            "readsPrec" => Some(fun(int, reads_of(t))),
            "readList" => Some(reads_of(Ty::List(Box::new(t)))),
            _ => None,
        };
    }
    let shows = fun(string.clone(), string.clone());
    match method.as_str() {
        // `show` too (BHC-BRIEF-0008): its body's `show x` needs `x`'s type.
        "show" => Some(fun(t, string)),
        "showsPrec" => Some(fun(int, fun(t, shows))),
        "showList" => Some(fun(Ty::List(Box::new(t)), shows)),
        _ => None,
    }
}

/// The declared type of a builtin `Semigroup`/`Monoid` method at a
/// single-parameter instance's type, or `None` for any other method or class.
/// The type of a `Num`, `Fractional`, `Real`, `Integral` or `Enum` method in
/// a hand-written instance at a single type `t`: every one is fixed by `t`.
fn numeric_method_shape(instance: &InstanceDef, method: Symbol) -> Option<Ty> {
    if instance.types.len() != 1 {
        return None;
    }
    let t = instance.types[0].clone();
    let fun = |a: Ty, b: Ty| Ty::Fun(Box::new(a), Box::new(b));
    let con = |name: &str| Ty::Con(TyCon::new(Symbol::intern(name), Kind::Star));
    match (instance.class.as_str(), method.as_str()) {
        ("Num", "+" | "-" | "*") | ("Fractional", "/") => Some(fun(t.clone(), fun(t.clone(), t))),
        ("Num", "negate" | "abs" | "signum") | ("Fractional", "recip") => Some(fun(t.clone(), t)),
        ("Num", "fromInteger") => Some(fun(con("Integer"), t)),
        ("Fractional", "fromRational") => Some(fun(con("Rational"), t)),
        // `Real` and `Integral` too: unchecked, `toInteger (M a) = toInteger
        // a` had no type on its `toInteger` and returned the machine `Int`
        // as the `Integer`.
        ("Real", "toRational") => Some(fun(t, con("Rational"))),
        ("Integral", "quot" | "rem" | "div" | "mod") => Some(fun(t.clone(), fun(t.clone(), t))),
        ("Integral", "quotRem" | "divMod") => Some(fun(
            t.clone(),
            fun(t.clone(), Ty::Tuple(vec![t.clone(), t])),
        )),
        ("Integral", "toInteger") => Some(fun(t, con("Integer"))),
        // `Enum` as well: unchecked, `fromEnum (N n) = fromInteger n` had no
        // type on its `fromInteger` and returned the `Integer`'s pointer as
        // the `Int`.
        ("Enum", "succ" | "pred") => Some(fun(t.clone(), t)),
        ("Enum", "toEnum") => Some(fun(con("Int"), t)),
        ("Enum", "fromEnum") => Some(fun(t, con("Int"))),
        ("Enum", "enumFrom") => Some(fun(t.clone(), Ty::List(Box::new(t)))),
        ("Enum", "enumFromThen" | "enumFromTo") => {
            Some(fun(t.clone(), fun(t.clone(), Ty::List(Box::new(t)))))
        }
        ("Enum", "enumFromThenTo") => Some(fun(
            t.clone(),
            fun(t.clone(), fun(t.clone(), Ty::List(Box::new(t)))),
        )),
        _ => None,
    }
}

fn builtin_value_method_shape(instance: &InstanceDef, method: Symbol) -> Option<Ty> {
    if instance.types.len() != 1 {
        return None;
    }
    let t = instance.types[0].clone();
    let fun = |a: Ty, b: Ty| Ty::Fun(Box::new(a), Box::new(b));
    // `IsString` is builtin too, and its one method is fixed by the instance
    // type. Unchecked, the `fromString` inside `fromString = Value .
    // fromString` had no recorded type and stayed the identity.
    if instance.class.as_str() == "IsString" {
        let string = Ty::List(Box::new(Ty::Con(TyCon::new(
            Symbol::intern("Char"),
            Kind::Star,
        ))));
        return (method.as_str() == "fromString").then(|| fun(string, t));
    }
    if !matches!(instance.class.as_str(), "Semigroup" | "Monoid") {
        return None;
    }
    match method.as_str() {
        "mempty" => Some(t),
        "<>" | "mappend" => Some(fun(t.clone(), fun(t.clone(), t))),
        "mconcat" => Some(fun(Ty::List(Box::new(t.clone())), t)),
        "sconcat" => Some(fun(
            Ty::App(
                Box::new(Ty::Con(TyCon::new(Symbol::intern("NonEmpty"), Kind::Star))),
                Box::new(t.clone()),
            ),
            t,
        )),
        // `stimes :: Integral b => b -> a -> a`: the count's type is the
        // method's own variable. Checked, the `empty` of primitive's `EQ ->
        // empty` has the instance's type to dispatch on.
        "stimes" => Some(fun(
            Ty::Var(TyVar::new_star(STIMES_COUNT_TYVAR)),
            fun(t.clone(), t),
        )),
        _ => None,
    }
}

/// The variable of `stimes`'s count in `builtin_value_method_shape`.
const STIMES_COUNT_TYVAR: u32 = 0x7fff_5317;
/// `ty` with every occurrence of `from` replaced by `to`.
fn replace_ty(ty: &Ty, from: &Ty, to: &Ty) -> Ty {
    if ty == from {
        return to.clone();
    }
    match ty {
        Ty::Fun(a, b) => Ty::Fun(
            Box::new(replace_ty(a, from, to)),
            Box::new(replace_ty(b, from, to)),
        ),
        Ty::App(f, x) => Ty::App(
            Box::new(replace_ty(f, from, to)),
            Box::new(replace_ty(x, from, to)),
        ),
        Ty::List(e) => Ty::List(Box::new(replace_ty(e, from, to))),
        Ty::Tuple(ts) => Ty::Tuple(ts.iter().map(|t| replace_ty(t, from, to)).collect()),
        Ty::Forall(vs, b) => Ty::Forall(vs.clone(), Box::new(replace_ty(b, from, to))),
        other => other.clone(),
    }
}

/// `ty` with every `Map k v` an `IntMap v` and the keys `Int`.
fn intmap_of_map(ty: &Ty) -> Ty {
    fn keys(ty: &Ty, out: &mut Vec<Ty>) {
        match ty {
            Ty::App(f, v) => {
                if let Ty::App(c, k) = f.as_ref() {
                    if matches!(c.as_ref(), Ty::Con(tc) if tc.name.as_str() == "Map") {
                        out.push(k.as_ref().clone());
                    }
                }
                keys(f, out);
                keys(v, out);
            }
            Ty::Fun(a, b) => {
                keys(a, out);
                keys(b, out);
            }
            Ty::List(e) => keys(e, out),
            Ty::Tuple(ts) => ts.iter().for_each(|t| keys(t, out)),
            _ => {}
        }
    }
    fn rewrite(ty: &Ty, key_vars: &[TyVar]) -> Ty {
        match ty {
            Ty::Var(v) if key_vars.contains(v) => {
                Ty::Con(TyCon::new(Symbol::intern("Int"), Kind::Star))
            }
            Ty::App(f, v) => {
                if let Ty::App(c, _) = f.as_ref() {
                    if matches!(c.as_ref(), Ty::Con(tc) if tc.name.as_str() == "Map") {
                        return Ty::App(
                            Box::new(Ty::Con(TyCon::new(
                                Symbol::intern("IntMap"),
                                Kind::star_to_star(),
                            ))),
                            Box::new(rewrite(v, key_vars)),
                        );
                    }
                }
                Ty::App(
                    Box::new(rewrite(f, key_vars)),
                    Box::new(rewrite(v, key_vars)),
                )
            }
            Ty::Fun(a, b) => Ty::fun(rewrite(a, key_vars), rewrite(b, key_vars)),
            Ty::List(e) => Ty::List(Box::new(rewrite(e, key_vars))),
            Ty::Tuple(ts) => Ty::Tuple(ts.iter().map(|t| rewrite(t, key_vars)).collect()),
            other => other.clone(),
        }
    }
    let mut found = Vec::new();
    keys(ty, &mut found);
    let key_vars: Vec<TyVar> = found
        .into_iter()
        .filter_map(|k| match k {
            Ty::Var(v) => Some(v),
            _ => None,
        })
        .collect();
    rewrite(ty, &key_vars)
}

/// One-way match of an instance head type `pat` against `target`, binding
/// the head's variables in `theta` (fundep improvement).
fn fundep_match_one_way(pat: &Ty, target: &Ty, theta: &mut FxHashMap<u32, Ty>) -> bool {
    match (pat, target) {
        (Ty::Var(v), _) => match theta.get(&v.id) {
            Some(bound) => bound == target,
            None => {
                theta.insert(v.id, target.clone());
                true
            }
        },
        (Ty::Con(a), Ty::Con(b)) => a.name == b.name,
        (Ty::App(f1, a1), Ty::App(f2, a2)) | (Ty::Fun(f1, a1), Ty::Fun(f2, a2)) => {
            fundep_match_one_way(f1, f2, theta) && fundep_match_one_way(a1, a2, theta)
        }
        (Ty::List(a), Ty::List(b)) => fundep_match_one_way(a, b, theta),
        (Ty::Tuple(xs), Ty::Tuple(ys)) => {
            xs.len() == ys.len()
                && xs
                    .iter()
                    .zip(ys)
                    .all(|(x, y)| fundep_match_one_way(x, y, theta))
        }
        (Ty::Prim(a), Ty::Prim(b)) => a == b,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ty_var_gen() {
        let mut gen = TyVarGen::new();

        let v1 = gen.fresh();
        let v2 = gen.fresh();
        let v3 = gen.fresh();

        assert_eq!(v1.id, FIRST_FRESH_TYVAR);
        assert_eq!(v2.id, FIRST_FRESH_TYVAR + 1);
        assert_eq!(v3.id, FIRST_FRESH_TYVAR + 2);
    }

    #[test]
    fn test_fresh_ty() {
        let mut ctx = TyCtxt::new(FileId::new(0));

        let ty1 = ctx.fresh_ty();
        let ty2 = ctx.fresh_ty();

        match (&ty1, &ty2) {
            (Ty::Var(v1), Ty::Var(v2)) => {
                assert_ne!(v1.id, v2.id);
            }
            _ => panic!("expected type variables"),
        }
    }

    fn con(name: &str, kind: Kind) -> Ty {
        Ty::Con(TyCon::new(Symbol::intern(name), kind))
    }

    /// An instance of an IMPORTED class (no `ClassInfo`) takes its method's
    /// type from the method's interface scheme at the instance head — the
    /// class constraint discharged, other constraints and variables kept.
    #[test]
    fn test_imported_class_method_scheme_at_instance_head() {
        let mut ctx = TyCtxt::new(FileId::new(0));
        let class = Symbol::intern("PandocMonadT");
        let m = TyVar::new(9001, Kind::star_to_star());
        let a = TyVar::new_star(9002);
        let state = con("CommonStateT", Kind::Star);
        // getCommonStateT :: forall m. PandocMonadT m => m CommonStateT
        let get_scheme = Scheme {
            vars: vec![m.clone()],
            constraints: vec![Constraint::new(class, Ty::Var(m.clone()), Span::default())],
            ty: Ty::App(Box::new(Ty::Var(m.clone())), Box::new(state.clone())),
        };
        // pokeT :: forall m a. (PandocMonadT m, Show a) => a -> m ()
        let poke_scheme = Scheme {
            vars: vec![m.clone(), a.clone()],
            constraints: vec![
                Constraint::new(class, Ty::Var(m.clone()), Span::default()),
                Constraint::new(Symbol::intern("Show"), Ty::Var(a.clone()), Span::default()),
            ],
            ty: Ty::fun(
                Ty::Var(a.clone()),
                Ty::App(Box::new(Ty::Var(m.clone())), Box::new(Ty::Tuple(vec![]))),
            ),
        };
        ctx.imported_constrained_schemes
            .insert(Symbol::intern("getCommonStateT"), vec![get_scheme]);
        ctx.imported_constrained_schemes
            .insert(Symbol::intern("pokeT"), vec![poke_scheme]);

        let pio = con("PandocIOT", Kind::star_to_star());
        let method = |name: &str| ValueDef {
            id: <DefId as bhc_index::Idx>::new(1),
            name: Symbol::intern(name),
            sig: None,
            equations: vec![],
            span: Span::default(),
        };
        let instance = InstanceDef {
            class,
            types: vec![pio.clone()],
            constraints: vec![],
            assoc_type_impls: vec![],
            methods: vec![],
            span: Span::default(),
        };

        let get = ctx
            .imported_class_method_scheme(&instance, &method("getCommonStateT"))
            .expect("scheme for getCommonStateT");
        assert!(get.vars.is_empty());
        assert!(get.constraints.is_empty());
        assert_eq!(get.ty, Ty::App(Box::new(pio.clone()), Box::new(state)));

        let poke = ctx
            .imported_class_method_scheme(&instance, &method("pokeT"))
            .expect("scheme for pokeT");
        assert_eq!(poke.vars, vec![a.clone()]);
        assert_eq!(poke.constraints.len(), 1);
        assert_eq!(poke.constraints[0].class, Symbol::intern("Show"));
        assert_eq!(
            poke.ty,
            Ty::fun(
                Ty::Var(a),
                Ty::App(Box::new(pio), Box::new(Ty::Tuple(vec![])))
            )
        );

        // A method no imported scheme constrains by this class: no guess.
        assert!(ctx
            .imported_class_method_scheme(&instance, &method("unrelatedT"))
            .is_none());
    }

    #[test]
    fn test_container_head_name() {
        // Bare constructor, list sugar, tuple, and applied constructors all
        // reduce to their head.
        assert_eq!(
            container_head_name(&con("Maybe", Kind::star_to_star())),
            Some("Maybe")
        );
        assert_eq!(
            container_head_name(&Ty::List(Box::new(con("Int", Kind::Star)))),
            Some("[]")
        );
        assert_eq!(
            container_head_name(&Ty::Tuple(vec![
                con("Int", Kind::Star),
                con("Int", Kind::Star)
            ])),
            Some("(,)")
        );
        // `Either e` (partially applied) -> "Either"
        let either_e = Ty::App(
            Box::new(con("Either", Kind::star_to_star())),
            Box::new(con("Int", Kind::Star)),
        );
        assert_eq!(container_head_name(&either_e), Some("Either"));
        // Type variables have no head constructor.
        assert_eq!(container_head_name(&Ty::Var(TyVar::new_star(1))), None);
    }

    #[test]
    fn test_higher_kinded_container_instances() {
        // Regression: the standard higher-kinded classes must be satisfiable for
        // the ubiquitous container constructors, otherwise a generic instance
        // like `Walkable a (t b)` (pandoc-types) can never resolve when `t ~ []`
        // because its `Foldable t`/`Traversable t` context fails. See the
        // `is_builtin_instance` note.
        let ctx = TyCtxt::new(FileId::new(0));
        let list_con = con("[]", Kind::star_to_star());
        let maybe_con = con("Maybe", Kind::star_to_star());
        let map_text = Ty::App(
            Box::new(con("Map", Kind::star_to_star())),
            Box::new(con("Text", Kind::Star)),
        );

        for class in ["Functor", "Foldable", "Traversable", "Applicative", "Monad"] {
            let c = Symbol::intern(class);
            assert!(
                ctx.is_builtin_instance(c, &list_con),
                "expected {class} [] to be a builtin instance"
            );
            assert!(
                ctx.is_builtin_instance(c, &maybe_con),
                "expected {class} Maybe to be a builtin instance"
            );
        }
        // `Foldable`/`Traversable (Map k)` are needed for `Walkable a (Map k v)`.
        assert!(ctx.is_builtin_instance(Symbol::intern("Foldable"), &map_text));
        assert!(ctx.is_builtin_instance(Symbol::intern("Traversable"), &map_text));

        // A non-container constructor is NOT a Functor/Foldable/etc.
        let user_ty = con("MyRecord", Kind::Star);
        assert!(!ctx.is_builtin_instance(Symbol::intern("Functor"), &user_ty));
        assert!(!ctx.is_builtin_instance(Symbol::intern("Foldable"), &user_ty));
    }
}
