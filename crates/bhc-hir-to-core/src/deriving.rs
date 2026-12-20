//! Automatic instance derivation for standard type classes.
//!
//! This module implements automatic derivation of type class instances
//! for data types. When a data type declaration includes a `deriving` clause,
//! we generate the appropriate instance implementations.
//!
//! ## Supported Classes
//!
//! - `Eq`: Structural equality comparison
//! - `Ord`: Structural ordering comparison
//! - `Show`: String representation
//!
//! ## How Derivation Works
//!
//! For a data type like:
//! ```text
//! data Color = Red | Green | Blue deriving (Eq, Ord)
//! ```
//!
//! We generate instance methods that compare constructors by their tags
//! and recursively compare fields.

use bhc_core::{self as core, Alt, AltCon, Bind, DataCon, Var, VarId};
use bhc_hir::{ConFields, DataDef, NewtypeDef};
use bhc_index::Idx;
use bhc_intern::Symbol;
use bhc_span::Span;
use bhc_types::{Kind, Ty, TyCon, TyVar};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::dictionary::InstanceInfo;

/// Result of deriving an instance.
pub struct DerivedInstance {
    /// The instance info to register.
    pub instance: InstanceInfo,
    /// The generated method bindings.
    pub bindings: Vec<Bind>,
}

/// A constructor's name as it is written before its arguments, or a field's
/// before its `=`: an operator in parentheses, `(:+:)`.
fn prefix_name(name: Symbol) -> String {
    let operator = |c: char| !c.is_alphanumeric() && !matches!(c, '_' | '(' | '[');
    if name.as_str().starts_with(operator) {
        format!("({})", name.as_str())
    } else {
        name.as_str().to_string()
    }
}

/// A constructor's name as it is written between its arguments: `` `C` ``.
fn infix_name(name: Symbol) -> String {
    if name.as_str().starts_with(':') {
        name.as_str().to_string()
    } else {
        format!("`{}`", name.as_str())
    }
}

/// The constructors among `fixities` as the text table the runtime's
/// `bhc_show_infix_operand` reads: `op prec` per line, sorted.
pub(crate) fn constructor_fixity_table(fixities: &FxHashMap<Symbol, u8>) -> String {
    let mut lines: Vec<String> = fixities
        .iter()
        .filter(|(op, _)| {
            let first = op.as_str().chars().next();
            first.is_some_and(|c| c == ':' || c.is_uppercase())
        })
        .map(|(op, prec)| format!("{} {prec}\n", infix_name(*op)))
        .collect();
    lines.sort();
    lines.concat()
}

/// Context for generating derived instances.
pub struct DerivingContext {
    /// Fresh variable counter.
    fresh_counter: u32,
    /// Type names that derive `Eq` in the current module (stock/default).
    /// Used to decide when a derived comparison can recurse into a field of a
    /// user ADT via that field type's own `$derived_eq_<T>` — only safe for
    /// types whose binding is generated in this module.
    local_eq: FxHashSet<Symbol>,
    /// Type names that derive `Ord` in the current module (stock/default).
    local_ord: FxHashSet<Symbol>,
    /// Type name -> its `$derived_eq_<T>` binding variable. Cached so a field
    /// reference and the field type's own binding share one `Var` (matching
    /// VarId for the native backend, name for WASM).
    eq_vars: FxHashMap<Symbol, Var>,
    /// Type name -> its `$derived_compare_<T>` binding variable.
    compare_vars: FxHashMap<Symbol, Var>,
    /// While generating a parameterized type's `$derived_showt_<T>` body: its
    /// `targs` parameter. A field whose type mentions a type parameter is
    /// shown through it (#59).
    show_targs: Option<Var>,
    /// While generating a parameterized type's `$derived_eqt_<T>` or
    /// `$derived_comparet_<T>` (BHC-BRIEF-0009): its `targs` parameter and
    /// the type's parameters. A field whose type mentions them is compared
    /// through `$eq_field` / `$compare_field`.
    cmp_targs: Option<(Var, Vec<TyVar>)>,
    /// The module's fixity declarations, by operator: an infix constructor's
    /// derived `show` parenthesizes its operands by them.
    fixities: FxHashMap<Symbol, u8>,
}

impl DerivingContext {
    /// Create a new deriving context.
    #[must_use]
    pub fn new() -> Self {
        Self {
            fresh_counter: 50000, // Start above all fixed DefId ranges (highest is ~11273)
            local_eq: FxHashSet::default(),
            local_ord: FxHashSet::default(),
            eq_vars: FxHashMap::default(),
            compare_vars: FxHashMap::default(),
            show_targs: None,
            cmp_targs: None,
            fixities: FxHashMap::default(),
        }
    }

    /// Record the module's operator fixities (`infixr 5 :+:`).
    pub fn set_fixities(&mut self, fixities: FxHashMap<Symbol, u8>) {
        self.fixities = fixities;
    }

    /// Record which types derive `Eq`/`Ord` in this module. Must be called
    /// before deriving any instance so field comparisons can resolve sibling
    /// types regardless of derivation order.
    pub fn set_local_derives(&mut self, eq: FxHashSet<Symbol>, ord: FxHashSet<Symbol>) {
        self.local_eq = eq;
        self.local_ord = ord;
    }

    /// The (cached) `$derived_eq_<T>` binding variable for a type.
    fn eq_var_for(&mut self, ty_name: Symbol) -> Var {
        if let Some(v) = self.eq_vars.get(&ty_name) {
            return v.clone();
        }
        let v = self.fresh_var(&format!("$derived_eq_{}", ty_name.as_str()), Ty::Error);
        self.eq_vars.insert(ty_name, v.clone());
        v
    }

    /// The (cached) `$derived_compare_<T>` binding variable for a type.
    fn compare_var_for(&mut self, ty_name: Symbol) -> Var {
        if let Some(v) = self.compare_vars.get(&ty_name) {
            return v.clone();
        }
        let v = self.fresh_var(&format!("$derived_compare_{}", ty_name.as_str()), Ty::Error);
        self.compare_vars.insert(ty_name, v.clone());
        v
    }

    /// If `ty`'s head is a user ADT that derives `Eq` in this module, its name.
    fn local_eq_field_type(&self, ty: &Ty) -> Option<Symbol> {
        Self::head_type_con(ty).filter(|n| self.local_eq.contains(n))
    }

    /// If `ty`'s head is a user ADT that derives `Ord` in this module, its name.
    fn local_ord_field_type(&self, ty: &Ty) -> Option<Symbol> {
        Self::head_type_con(ty).filter(|n| self.local_ord.contains(n))
    }

    /// The head type-constructor name of a field type: a user ADT named
    /// directly (`Color`) or applied to arguments (`Tree a`, the recursive
    /// field of a parameterized type). Callers keep only names that derive
    /// the class in this module, so `Maybe a`, `[a]`, tuples and type
    /// variables still get the generic `==`/`compare`.
    fn head_type_con(ty: &Ty) -> Option<Symbol> {
        let mut t = ty;
        while let Ty::Forall(_, inner) = t {
            t = inner;
        }
        // Without this, `Node l x r == Node l' x' r'` compared the subtrees
        // `l` and `l'` with the generic `==`, by address.
        while let Ty::App(f, _) = t {
            t = f;
        }
        match t {
            Ty::Con(c) => Some(c.name),
            _ => None,
        }
    }

    /// The field types of a constructor, in positional order.
    fn con_field_types(fields: &ConFields) -> Vec<Ty> {
        match fields {
            ConFields::Positional(tys) => tys.clone(),
            ConFields::Named(fs) => fs.iter().map(|f| f.ty.clone()).collect(),
        }
    }

    /// Generate a fresh variable.
    fn fresh_var(&mut self, prefix: &str, ty: Ty) -> Var {
        let n = self.fresh_counter;
        self.fresh_counter += 1;
        let name = Symbol::intern(&format!("{prefix}_{n}"));
        // A type given here is the variable's type.
        let checked_ty = bhc_core::fresh_checked_ty(prefix, &ty);
        Var {
            name,
            id: VarId::new(n as usize),
            ty,
            checked_ty,
        }
    }

    /// A fresh variable for a value of the type being derived for: the
    /// argument of a derived `show`, `==`, `compare`, … Its `ty` stays
    /// empty, as codegen expects; the checked type says what it holds.
    fn fresh_value_var(&mut self, prefix: &str, type_name: Symbol, params: &[TyVar]) -> Var {
        let instance_ty = self.build_instance_type(type_name, params);
        self.fresh_var(prefix, Ty::Error)
            .with_checked_ty(instance_ty)
    }

    /// Fresh variables for a constructor's fields, `{prefix}0`, `{prefix}1`,
    /// …, each with its field's declared type as the checked type. A field
    /// at one of the data type's parameters is a type variable.
    fn fresh_field_vars(&mut self, prefix: &str, fields: &ConFields) -> Vec<Var> {
        Self::con_field_types(fields)
            .into_iter()
            .enumerate()
            .map(|(i, field_ty)| {
                self.fresh_var(&format!("{prefix}{i}"), Ty::Error)
                    .with_checked_ty(field_ty)
            })
            .collect()
    }

    /// Like [`fresh_var`](Self::fresh_var) but keeps `name` verbatim (no
    /// `_{id}` suffix) while still allocating a unique id. Used for derived
    /// instance-method bindings whose emitted symbol must be a STABLE
    /// `$instance_{method}_{Type}` — the cross-module consumer reconstructs
    /// that exact name (context.rs `register_imported_instances`) and the
    /// interface harvest externs it (driver `instance_methods`). A suffixed
    /// name breaks both. The `{method}_{Type}` portion is unique per instance,
    /// so no collision results from dropping the id.
    pub(crate) fn named_instance_var(&mut self, name: &str, ty: Ty) -> Var {
        let n = self.fresh_counter;
        self.fresh_counter += 1;
        Var {
            name: Symbol::intern(name),
            id: VarId::new(n as usize),
            ty,
            checked_ty: Ty::Error,
        }
    }

    /// Derive an instance for a data type.
    pub fn derive_for_data(
        &mut self,
        data_def: &DataDef,
        class_name: Symbol,
    ) -> Option<DerivedInstance> {
        let class_str = class_name.as_str();
        match class_str {
            "Eq" => self.derive_eq_data(data_def),
            "Ord" => self.derive_ord_data(data_def),
            "Show" => self.derive_show_data(data_def),
            "Enum" => self.derive_enum_data(data_def),
            "Bounded" => self.derive_bounded_data(data_def),
            "Functor" => self.derive_functor_data(data_def),
            "Foldable" => self.derive_foldable_data(data_def),
            "Traversable" => self.derive_traversable_data(data_def),
            "Read" => self.derive_read_data(data_def),
            "Generic" => self.derive_generic_data(data_def),
            "NFData" => self.derive_empty_instance(data_def.name, &data_def.params, class_name),
            _ => {
                // Unsupported class for derivation
                None
            }
        }
    }

    /// Derive an instance for a newtype.
    pub fn derive_for_newtype(
        &mut self,
        newtype_def: &NewtypeDef,
        class_name: Symbol,
    ) -> Option<DerivedInstance> {
        let class_str = class_name.as_str();
        // A parameterized newtype compares as the one-constructor data type it
        // is laid out as, whose derived `==`/`compare` take the type
        // arguments' descriptors: its field (`(a, Int)`) has no type of its
        // own, and `WP ('a', 1) == WP ('a', 1)` compared two tuples' addresses.
        if matches!(class_str, "Eq" | "Ord") && !newtype_def.params.is_empty() {
            let as_data = DataDef {
                id: newtype_def.id,
                name: newtype_def.name,
                params: newtype_def.params.clone(),
                cons: vec![newtype_def.con.clone()],
                is_gadt: false,
                deriving: newtype_def.deriving.clone(),
                span: newtype_def.span,
            };
            return self.derive_for_data(&as_data, class_name);
        }
        match class_str {
            "Eq" => self.derive_eq_newtype(newtype_def),
            "Ord" => self.derive_ord_newtype(newtype_def),
            "Show" => self.derive_show_newtype(newtype_def),
            "Functor" => self.derive_functor_newtype(newtype_def),
            "Applicative" => self.derive_applicative_newtype(newtype_def),
            "Monad" => self.derive_monad_newtype(newtype_def),
            "Foldable" => self.derive_foldable_newtype(newtype_def),
            "Traversable" => self.derive_traversable_newtype(newtype_def),
            "Read" => self.derive_read_newtype(newtype_def),
            "Generic" => self.derive_generic_newtype(newtype_def),
            "NFData" => {
                self.derive_empty_instance(newtype_def.name, &newtype_def.params, class_name)
            }
            _ => None,
        }
    }

    // =========================================================================
    // GHC.Generics derivation
    // =========================================================================

    /// Derive a Generic instance for a data type.
    ///
    /// Generates `from` and `to` functions that convert between the data type
    /// and its generic representation using V1, U1, K1, M1, :+:, :*:.
    fn derive_generic_data(&mut self, data_def: &DataDef) -> Option<DerivedInstance> {
        let span = data_def.span;
        let instance_type = self.build_instance_type(data_def.name, &data_def.params);

        // Generate the `from` function: original type -> generic rep
        let from_method_var = self.fresh_var(
            &format!("$derived_from_{}", data_def.name.as_str()),
            Ty::Error,
        );
        let from_body = self.generate_generic_from(data_def, span);

        // Generate the `to` function: generic rep -> original type
        let to_method_var = self.fresh_var(
            &format!("$derived_to_{}", data_def.name.as_str()),
            Ty::Error,
        );
        let to_body = self.generate_generic_to(data_def, span);

        let mut methods = FxHashMap::default();
        methods.insert(
            Symbol::intern("from"),
            bhc_hir::DefId::new(from_method_var.id.index()),
        );
        methods.insert(
            Symbol::intern("to"),
            bhc_hir::DefId::new(to_method_var.id.index()),
        );

        let instance = InstanceInfo {
            class: Symbol::intern("Generic"),
            instance_types: vec![instance_type],
            methods,
            superclass_instances: vec![],
            assoc_type_impls: FxHashMap::default(),
            instance_constraints: vec![],
        };

        let bindings = vec![
            Bind::NonRec(from_method_var, Box::new(from_body)),
            Bind::NonRec(to_method_var, Box::new(to_body)),
        ];

        Some(DerivedInstance { instance, bindings })
    }

    /// Derive a Generic instance for a newtype.
    fn derive_generic_newtype(&mut self, newtype_def: &NewtypeDef) -> Option<DerivedInstance> {
        let span = newtype_def.span;
        let instance_type = self.build_instance_type(newtype_def.name, &newtype_def.params);

        let from_method_var = self.fresh_var(
            &format!("$derived_from_{}", newtype_def.name.as_str()),
            Ty::Error,
        );
        let to_method_var = self.fresh_var(
            &format!("$derived_to_{}", newtype_def.name.as_str()),
            Ty::Error,
        );

        // Newtype: single constructor, single field
        // from (NT x) = M1 (M1 (M1 (K1 x)))
        let from_body = {
            let x_var = self.fresh_value_var("x", newtype_def.name, &newtype_def.params);
            let type_con = TyCon::new(newtype_def.name, Kind::Star);
            let data_con = DataCon {
                name: newtype_def.con.name,
                ty_con: type_con,
                tag: 0,
                arity: 1,
            };
            let field_var = self.fresh_var("f", Ty::Error);
            let inner = self.wrap_m1(
                self.wrap_m1(
                    self.wrap_m1(
                        self.wrap_k1(core::Expr::Var(field_var.clone(), span), span),
                        span,
                    ),
                    span,
                ),
                span,
            );
            let alt = Alt {
                con: AltCon::DataCon(data_con),
                binders: vec![field_var],
                rhs: inner,
            };
            let case_expr = self.make_case(core::Expr::Var(x_var.clone(), span), vec![alt], span);
            core::Expr::Lam(x_var, Box::new(case_expr), span)
        };

        // to (M1 x0) = case x0 of { M1 x1 -> case x1 of { M1 x2 -> case x2 of { K1 x3 -> NT x3 } } }
        let to_body = {
            let rep_var = self.fresh_var("rep", Ty::Error);
            let type_con = TyCon::new(newtype_def.name, Kind::Star);
            let data_con = DataCon {
                name: newtype_def.con.name,
                ty_con: type_con,
                tag: 0,
                arity: 1,
            };

            // Innermost: case x2 of { K1 x3 -> NT x3 }
            let x3 = self.fresh_var("x3", Ty::Error);
            let nt_expr =
                self.apply_constructor(data_con, vec![core::Expr::Var(x3.clone(), span)], span);
            let k1_con = self.make_generics_data_con("K1", 0, 1);
            let x2 = self.fresh_var("x2", Ty::Error);
            let k1_case = self.make_case(
                core::Expr::Var(x2.clone(), span),
                vec![Alt {
                    con: AltCon::DataCon(k1_con),
                    binders: vec![x3],
                    rhs: nt_expr,
                }],
                span,
            );

            // case x1 of { M1 x2 -> ... }
            let m1_con_s = self.make_generics_data_con("M1", 0, 1);
            let x1 = self.fresh_var("x1", Ty::Error);
            let m1_case_2 = self.make_case(
                core::Expr::Var(x1.clone(), span),
                vec![Alt {
                    con: AltCon::DataCon(m1_con_s),
                    binders: vec![x2],
                    rhs: k1_case,
                }],
                span,
            );

            // case x0 of { M1 x1 -> ... }
            let m1_con_c = self.make_generics_data_con("M1", 0, 1);
            let x0 = self.fresh_var("x0", Ty::Error);
            let m1_case_1 = self.make_case(
                core::Expr::Var(x0.clone(), span),
                vec![Alt {
                    con: AltCon::DataCon(m1_con_c),
                    binders: vec![x1],
                    rhs: m1_case_2,
                }],
                span,
            );

            // Outer: case rep of { M1 x0 -> ... }
            let m1_con_d = self.make_generics_data_con("M1", 0, 1);
            let body = self.make_case(
                core::Expr::Var(rep_var.clone(), span),
                vec![Alt {
                    con: AltCon::DataCon(m1_con_d),
                    binders: vec![x0],
                    rhs: m1_case_1,
                }],
                span,
            );

            core::Expr::Lam(rep_var, Box::new(body), span)
        };

        let mut methods = FxHashMap::default();
        methods.insert(
            Symbol::intern("from"),
            bhc_hir::DefId::new(from_method_var.id.index()),
        );
        methods.insert(
            Symbol::intern("to"),
            bhc_hir::DefId::new(to_method_var.id.index()),
        );

        let instance = InstanceInfo {
            class: Symbol::intern("Generic"),
            instance_types: vec![instance_type],
            methods,
            superclass_instances: vec![],
            assoc_type_impls: FxHashMap::default(),
            instance_constraints: vec![],
        };

        let bindings = vec![
            Bind::NonRec(from_method_var, Box::new(from_body)),
            Bind::NonRec(to_method_var, Box::new(to_body)),
        ];

        Some(DerivedInstance { instance, bindings })
    }

    /// Generate the `from` function body for a data type.
    ///
    /// `from x = M1 (case x of { Con1 f1..fn -> <sum_path>(M1(<product>)); ... })`
    fn generate_generic_from(&mut self, data_def: &DataDef, span: Span) -> core::Expr {
        let x_var = self.fresh_value_var("x", data_def.name, &data_def.params);
        let type_con = TyCon::new(data_def.name, Kind::Star);
        let num_cons = data_def.cons.len();

        let mut alts = Vec::new();

        for (tag, con) in data_def.cons.iter().enumerate() {
            let field_count = match &con.fields {
                ConFields::Positional(fields) => fields.len(),
                ConFields::Named(fields) => fields.len(),
            };

            let data_con = DataCon {
                name: con.name,
                ty_con: type_con.clone(),
                tag: tag as u32,
                arity: field_count as u32,
            };

            // Bind field variables
            let fields: Vec<Var> = self.fresh_field_vars("f", &con.fields);

            // Build the product representation for this constructor's fields
            let product_rep = self.build_from_product(&fields, span);

            // Wrap in M1 (constructor metadata)
            let con_rep = self.wrap_m1(product_rep, span);

            // Wrap in sum path (L1/R1 encoding)
            let sum_rep = self.wrap_in_sum_path(con_rep, tag, num_cons, span);

            alts.push(Alt {
                con: AltCon::DataCon(data_con),
                binders: fields,
                rhs: sum_rep,
            });
        }

        let case_expr = self.make_case(core::Expr::Var(x_var.clone(), span), alts, span);

        // Wrap the entire case in M1 (datatype metadata)
        let body = self.wrap_m1(case_expr, span);

        core::Expr::Lam(x_var, Box::new(body), span)
    }

    /// Generate the `to` function body for a data type.
    ///
    /// `to (M1 inner) = <sum_match on inner to reconstruct constructors>`
    fn generate_generic_to(&mut self, data_def: &DataDef, span: Span) -> core::Expr {
        let rep_var = self.fresh_var("rep", Ty::Error);

        let num_cons = data_def.cons.len();

        // Build the body that matches on the sum structure
        let inner_var = self.fresh_var("inner", Ty::Error);
        let sum_body = self.build_to_sum_match(data_def, &inner_var, 0, num_cons, span);

        // Unwrap the outer M1 (datatype metadata)
        let m1_con = self.make_generics_data_con("M1", 0, 1);
        let outer_alt = Alt {
            con: AltCon::DataCon(m1_con),
            binders: vec![inner_var],
            rhs: sum_body,
        };
        let body = self.make_case(
            core::Expr::Var(rep_var.clone(), span),
            vec![outer_alt],
            span,
        );

        core::Expr::Lam(rep_var, Box::new(body), span)
    }

    /// Build the product representation for a constructor's fields.
    ///
    /// 0 fields: U1
    /// 1 field:  M1(K1(field))
    /// N fields: balanced :*: tree of `M1(K1(field_i))`
    fn build_from_product(&self, fields: &[Var], span: Span) -> core::Expr {
        if fields.is_empty() {
            // U1 (no fields)
            let u1_con = self.make_generics_data_con("U1", 0, 0);
            return self.make_constructor(u1_con, span);
        }

        // Build leaf nodes: M1(K1(field_i)) for each field
        let leaves: Vec<core::Expr> = fields
            .iter()
            .map(|f| {
                let k1 = self.wrap_k1(core::Expr::Var(f.clone(), span), span);
                self.wrap_m1(k1, span)
            })
            .collect();

        self.build_product_tree(&leaves, span)
    }

    /// Build a balanced binary tree of :*: from a list of leaf expressions.
    fn build_product_tree(&self, leaves: &[core::Expr], span: Span) -> core::Expr {
        assert!(!leaves.is_empty());
        if leaves.len() == 1 {
            return leaves[0].clone();
        }
        // Split as GHC does: the left half has n / 2 (BHC-BRIEF-0010)
        let mid = leaves.len() / 2;
        let left = self.build_product_tree(&leaves[..mid], span);
        let right = self.build_product_tree(&leaves[mid..], span);
        self.wrap_product(left, right, span)
    }

    /// Wrap two expressions in a :*: product constructor.
    fn wrap_product(&self, left: core::Expr, right: core::Expr, span: Span) -> core::Expr {
        let prod_con = self.make_generics_data_con(":*:", 0, 2);
        self.apply_constructor(prod_con, vec![left, right], span)
    }

    /// Wrap an expression in the M1 constructor.
    fn wrap_m1(&self, inner: core::Expr, span: Span) -> core::Expr {
        let m1_con = self.make_generics_data_con("M1", 0, 1);
        self.apply_constructor(m1_con, vec![inner], span)
    }

    /// Wrap an expression in the K1 constructor.
    fn wrap_k1(&self, inner: core::Expr, span: Span) -> core::Expr {
        let k1_con = self.make_generics_data_con("K1", 0, 1);
        self.apply_constructor(k1_con, vec![inner], span)
    }

    /// Wrap an expression in the L1 constructor.
    fn wrap_l1(&self, inner: core::Expr, span: Span) -> core::Expr {
        let l1_con = self.make_generics_data_con("L1", 0, 1);
        self.apply_constructor(l1_con, vec![inner], span)
    }

    /// Wrap an expression in the R1 constructor.
    fn wrap_r1(&self, inner: core::Expr, span: Span) -> core::Expr {
        let r1_con = self.make_generics_data_con("R1", 1, 1);
        self.apply_constructor(r1_con, vec![inner], span)
    }

    /// Wrap an expression in L1/R1 constructors based on its position in the sum.
    ///
    /// Uses balanced binary tree encoding:
    /// 1 constructor:  no wrapping
    /// 2 constructors: L1 / R1
    /// 3 constructors: L1 / R1(L1) / R1(R1) — the left half has n / 2, as in GHC
    /// N constructors: recursive balanced tree
    fn wrap_in_sum_path(
        &self,
        inner: core::Expr,
        index: usize,
        total: usize,
        span: Span,
    ) -> core::Expr {
        if total <= 1 {
            return inner;
        }
        let mid = total / 2;
        if index < mid {
            // Left branch
            let wrapped = self.wrap_in_sum_path(inner, index, mid, span);
            self.wrap_l1(wrapped, span)
        } else {
            // Right branch
            let wrapped = self.wrap_in_sum_path(inner, index - mid, total - mid, span);
            self.wrap_r1(wrapped, span)
        }
    }

    /// Build the sum matching for `to`: recursively match L1/R1 to find the constructor.
    ///
    /// For a range of constructors [start, start+count), generate case expressions
    /// that pattern-match L1/R1 to decode the balanced sum tree.
    fn build_to_sum_match(
        &mut self,
        data_def: &DataDef,
        scrutinee: &Var,
        start: usize,
        count: usize,
        span: Span,
    ) -> core::Expr {
        if count == 1 {
            // Base case: unwrap M1 (constructor metadata), decode product
            return self.build_to_constructor(data_def, start, scrutinee, span);
        }

        let mid = count / 2;

        // Left branch: L1 contains constructors [start, start+mid)
        let left_var = self.fresh_var("left", Ty::Error);
        let left_body = self.build_to_sum_match(data_def, &left_var, start, mid, span);
        let l1_con = self.make_generics_data_con("L1", 0, 1);
        let left_alt = Alt {
            con: AltCon::DataCon(l1_con),
            binders: vec![left_var],
            rhs: left_body,
        };

        // Right branch: R1 contains constructors [start+mid, start+count)
        let right_var = self.fresh_var("right", Ty::Error);
        let right_body =
            self.build_to_sum_match(data_def, &right_var, start + mid, count - mid, span);
        let r1_con = self.make_generics_data_con("R1", 1, 1);
        let right_alt = Alt {
            con: AltCon::DataCon(r1_con),
            binders: vec![right_var],
            rhs: right_body,
        };

        self.make_case(
            core::Expr::Var(scrutinee.clone(), span),
            vec![left_alt, right_alt],
            span,
        )
    }

    /// Build code to reconstruct a single constructor from its generic product representation.
    ///
    /// Unwraps M1 (constructor metadata), then decodes the product tree.
    fn build_to_constructor(
        &mut self,
        data_def: &DataDef,
        con_index: usize,
        scrutinee: &Var,
        span: Span,
    ) -> core::Expr {
        let con = &data_def.cons[con_index];
        let type_con = TyCon::new(data_def.name, Kind::Star);
        let field_count = match &con.fields {
            ConFields::Positional(fields) => fields.len(),
            ConFields::Named(fields) => fields.len(),
        };

        let data_con = DataCon {
            name: con.name,
            ty_con: type_con,
            tag: con_index as u32,
            arity: field_count as u32,
        };

        // Unwrap M1 (constructor metadata layer)
        let inner_var = self.fresh_var("con_inner", Ty::Error);
        let product_decode = self.build_to_product(data_con, field_count, &inner_var, span);

        let m1_con = self.make_generics_data_con("M1", 0, 1);
        let m1_alt = Alt {
            con: AltCon::DataCon(m1_con),
            binders: vec![inner_var],
            rhs: product_decode,
        };

        self.make_case(core::Expr::Var(scrutinee.clone(), span), vec![m1_alt], span)
    }

    /// Decode a product representation and apply the original constructor.
    ///
    /// 0 fields: match U1 -> Con
    /// 1 field:  case scrutinee of { M1 k -> case k of { K1 x -> Con x } }
    /// N fields: decode balanced :*: tree, unwrap each M1(K1(xi)) -> Con x0 x1 ... xn
    fn build_to_product(
        &mut self,
        data_con: DataCon,
        field_count: usize,
        scrutinee: &Var,
        span: Span,
    ) -> core::Expr {
        if field_count == 0 {
            // Match U1 -> constructor with no args
            let u1_con = self.make_generics_data_con("U1", 0, 0);
            let con_expr = self.make_constructor(data_con, span);
            let u1_alt = Alt {
                con: AltCon::DataCon(u1_con),
                binders: vec![],
                rhs: con_expr,
            };
            return self.make_case(core::Expr::Var(scrutinee.clone(), span), vec![u1_alt], span);
        }

        // Build field variable list and nested case expressions
        let mut field_vars = Vec::new();
        for _ in 0..field_count {
            field_vars.push(self.fresh_var("fld", Ty::Error));
        }

        // The innermost expression: apply the constructor with all fields
        let field_exprs: Vec<core::Expr> = field_vars
            .iter()
            .map(|v| core::Expr::Var(v.clone(), span))
            .collect();
        let con_expr = self.apply_constructor(data_con, field_exprs, span);

        // Build the product decode tree from the inside out
        self.build_to_product_tree(
            &core::Expr::Var(scrutinee.clone(), span),
            &field_vars,
            con_expr,
            span,
        )
    }

    /// Build nested case expressions to decode a balanced :*: product tree.
    ///
    /// `scrutinee_expr` is the current expression to pattern match.
    /// `fields` are the field variables to bind.
    /// `body` is the expression to evaluate once all fields are bound.
    fn build_to_product_tree(
        &mut self,
        scrutinee_expr: &core::Expr,
        fields: &[Var],
        body: core::Expr,
        span: Span,
    ) -> core::Expr {
        assert!(!fields.is_empty());

        if fields.len() == 1 {
            // Single field: case scrutinee of { M1 k -> case k of { K1 x -> body } }
            let k_var = self.fresh_var("k", Ty::Error);
            let k1_con = self.make_generics_data_con("K1", 0, 1);
            let k1_case = self.make_case(
                core::Expr::Var(k_var.clone(), span),
                vec![Alt {
                    con: AltCon::DataCon(k1_con),
                    binders: vec![fields[0].clone()],
                    rhs: body,
                }],
                span,
            );
            let m1_con = self.make_generics_data_con("M1", 0, 1);
            return self.make_case(
                scrutinee_expr.clone(),
                vec![Alt {
                    con: AltCon::DataCon(m1_con),
                    binders: vec![k_var],
                    rhs: k1_case,
                }],
                span,
            );
        }

        // Multiple fields: case scrutinee of { :*: left right -> ... }
        let mid = fields.len() / 2;
        let left_var = self.fresh_var("pl", Ty::Error);
        let right_var = self.fresh_var("pr", Ty::Error);

        // Recursively decode right half first (produces inner body)
        let right_decoded = self.build_to_product_tree(
            &core::Expr::Var(right_var.clone(), span),
            &fields[mid..],
            body,
            span,
        );

        // Then decode left half (wraps around right)
        let left_decoded = self.build_to_product_tree(
            &core::Expr::Var(left_var.clone(), span),
            &fields[..mid],
            right_decoded,
            span,
        );

        let prod_con = self.make_generics_data_con(":*:", 0, 2);
        self.make_case(
            scrutinee_expr.clone(),
            vec![Alt {
                con: AltCon::DataCon(prod_con),
                binders: vec![left_var, right_var],
                rhs: left_decoded,
            }],
            span,
        )
    }

    /// Make a `DataCon` for a GHC.Generics representation type.
    fn make_generics_data_con(&self, name: &str, tag: u32, arity: u32) -> DataCon {
        let type_name = match name {
            "L1" | "R1" => ":+:",
            ":*:" => ":*:",
            _ => name,
        };
        DataCon {
            name: Symbol::intern(name),
            ty_con: TyCon::new(Symbol::intern(type_name), Kind::Star),
            tag,
            arity,
        }
    }

    // =========================================================================
    // Empty instance derivation (NFData)
    // =========================================================================

    /// Derive an empty instance (no bindings) for classes like `NFData`.
    ///
    /// `NFData` is a no-op since BHC evaluates strictly by default.
    pub fn derive_empty_instance(
        &mut self,
        type_name: Symbol,
        params: &[TyVar],
        class_name: Symbol,
    ) -> Option<DerivedInstance> {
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

    // =========================================================================
    // Eq derivation
    // =========================================================================

    /// Derive Eq for a data type.
    fn derive_eq_data(&mut self, data_def: &DataDef) -> Option<DerivedInstance> {
        let span = data_def.span;

        // Build the instance type: the data type applied to its parameters
        let instance_type = self.build_instance_type(data_def.name, &data_def.params);

        // Generate the (==) method. Use the cached var so a sibling type that
        // has a field of this type references the same binding.
        let eq_method_var = self.eq_var_for(data_def.name);
        let eq_body = self.generate_eq_body(data_def, span);

        let mut methods = FxHashMap::default();
        methods.insert(
            Symbol::intern("=="),
            bhc_hir::DefId::new(eq_method_var.id.index()),
        );

        let instance = InstanceInfo {
            class: Symbol::intern("Eq"),
            instance_types: vec![instance_type],
            methods,
            superclass_instances: vec![],
            assoc_type_impls: FxHashMap::default(),
            instance_constraints: vec![],
        };

        let mut bindings = vec![Bind::NonRec(eq_method_var, Box::new(eq_body))];
        bindings.extend(self.targs_form(data_def, "eq", Self::generate_eq_body));

        Some(DerivedInstance { instance, bindings })
    }

    /// Generate the body of the (==) method for a data type.
    fn generate_eq_body(&mut self, data_def: &DataDef, span: Span) -> core::Expr {
        let x_var = self.fresh_value_var("x", data_def.name, &data_def.params);
        let y_var = self.fresh_value_var("y", data_def.name, &data_def.params);

        // Check if all constructors have no fields (simple enum)
        let is_simple_enum = data_def.cons.iter().all(|con| match &con.fields {
            ConFields::Positional(fields) => fields.is_empty(),
            ConFields::Named(fields) => fields.is_empty(),
        });

        let body = if is_simple_enum {
            self.generate_enum_eq(data_def, &x_var, &y_var, span)
        } else {
            self.generate_complex_eq(data_def, &x_var, &y_var, span)
        };

        // Wrap in lambdas: \x -> \y -> body
        let inner = core::Expr::Lam(y_var, Box::new(body), span);
        core::Expr::Lam(x_var, Box::new(inner), span)
    }

    /// Generate equality check for simple enums (no fields).
    fn generate_enum_eq(
        &mut self,
        data_def: &DataDef,
        x_var: &Var,
        y_var: &Var,
        span: Span,
    ) -> core::Expr {
        let true_expr = self.make_bool(true, span);
        let false_expr = self.make_bool(false, span);
        let type_con = TyCon::new(data_def.name, Kind::Star);

        let mut outer_alts = Vec::new();

        for (tag, con) in data_def.cons.iter().enumerate() {
            // Inner case for y: match same constructor -> True, default -> False
            let data_con = DataCon {
                name: con.name,
                ty_con: type_con.clone(),
                tag: tag as u32,
                arity: 0,
            };

            let inner_match = Alt {
                con: AltCon::DataCon(data_con.clone()),
                binders: vec![],
                rhs: true_expr.clone(),
            };
            let inner_default = Alt {
                con: AltCon::Default,
                binders: vec![],
                rhs: false_expr.clone(),
            };

            let inner_case = self.make_case(
                core::Expr::Var(y_var.clone(), span),
                vec![inner_match, inner_default],
                span,
            );

            outer_alts.push(Alt {
                con: AltCon::DataCon(data_con),
                binders: vec![],
                rhs: inner_case,
            });
        }

        self.make_case(core::Expr::Var(x_var.clone(), span), outer_alts, span)
    }

    /// Generate equality check for data types with fields.
    fn generate_complex_eq(
        &mut self,
        data_def: &DataDef,
        x_var: &Var,
        y_var: &Var,
        span: Span,
    ) -> core::Expr {
        let true_expr = self.make_bool(true, span);
        let false_expr = self.make_bool(false, span);
        let type_con = TyCon::new(data_def.name, Kind::Star);

        let mut outer_alts = Vec::new();

        for (tag, con) in data_def.cons.iter().enumerate() {
            let field_count = match &con.fields {
                ConFields::Positional(fields) => fields.len(),
                ConFields::Named(fields) => fields.len(),
            };

            let data_con = DataCon {
                name: con.name,
                ty_con: type_con.clone(),
                tag: tag as u32,
                arity: field_count as u32,
            };

            // Generate fresh variables for x's fields
            let x_fields: Vec<Var> = self.fresh_field_vars("x", &con.fields);

            // Generate fresh variables for y's fields
            let y_fields: Vec<Var> = self.fresh_field_vars("y", &con.fields);

            // Generate the comparison: x0 == y0 && x1 == y1 && ...
            let field_tys = Self::con_field_types(&con.fields);
            let comparison = if field_count == 0 {
                true_expr.clone()
            } else {
                self.generate_field_comparisons(&x_fields, &y_fields, &field_tys, span)
            };

            // Inner case: match y with the same constructor
            let inner_match = Alt {
                con: AltCon::DataCon(data_con.clone()),
                binders: y_fields,
                rhs: comparison,
            };
            let inner_default = Alt {
                con: AltCon::Default,
                binders: vec![],
                rhs: false_expr.clone(),
            };

            let inner_case = self.make_case(
                core::Expr::Var(y_var.clone(), span),
                vec![inner_match, inner_default],
                span,
            );

            outer_alts.push(Alt {
                con: AltCon::DataCon(data_con),
                binders: x_fields,
                rhs: inner_case,
            });
        }

        self.make_case(core::Expr::Var(x_var.clone(), span), outer_alts, span)
    }

    /// Generate field-by-field comparisons: x0 == y0 && x1 == y1 && ...
    fn generate_field_comparisons(
        &mut self,
        x_fields: &[Var],
        y_fields: &[Var],
        field_tys: &[Ty],
        span: Span,
    ) -> core::Expr {
        assert_eq!(x_fields.len(), y_fields.len());

        if x_fields.is_empty() {
            return self.make_bool(true, span);
        }

        // Start with the last comparison and work backwards with &&
        let last = x_fields.len() - 1;
        let mut result =
            self.make_eq_call(&x_fields[last], &y_fields[last], field_tys.get(last), span);

        for i in (0..x_fields.len() - 1).rev() {
            let eq_call = self.make_eq_call(&x_fields[i], &y_fields[i], field_tys.get(i), span);
            result = self.make_and(eq_call, result, span);
        }

        result
    }

    /// Make a call to (==) for two variables. When `field_ty` is a user ADT that
    /// derives `Eq` in this module, dispatch to that type's `$derived_eq_<T>`
    /// directly — a generic `==` can't recurse into a nested ADT field, because
    /// the field type is erased and (on native) nullary constructors are heap
    /// values that a bare comparison would treat as pointers.
    fn make_eq_call(&mut self, x: &Var, y: &Var, field_ty: Option<&Ty>, span: Span) -> core::Expr {
        if let Some(e) = self.targs_field_call("$eq_field", x, y, field_ty, span) {
            return e;
        }
        let eq_var = match field_ty.and_then(|t| self.local_eq_field_type(t)) {
            Some(ty_name) => self.eq_var_for(ty_name),
            None => Var {
                name: Symbol::intern("=="),
                id: VarId::new(0),
                ty: Ty::Error,
                checked_ty: Ty::Error,
            },
        };
        let eq_expr = core::Expr::Var(eq_var, span);
        let (x, y) = (
            Self::typed_operand(x, field_ty),
            Self::typed_operand(y, field_ty),
        );
        let app1 = core::Expr::App(Box::new(eq_expr), Box::new(core::Expr::Var(x, span)), span);
        core::Expr::App(Box::new(app1), Box::new(core::Expr::Var(y, span)), span)
    }

    /// Make a call to (&&) for two boolean expressions.
    fn make_and(&self, left: core::Expr, right: core::Expr, span: Span) -> core::Expr {
        let and_var = Var {
            name: Symbol::intern("&&"),
            id: VarId::new(0),
            ty: Ty::Error,
            checked_ty: Ty::Error,
        };
        let and_expr = core::Expr::Var(and_var, span);
        let app1 = core::Expr::App(Box::new(and_expr), Box::new(left), span);
        core::Expr::App(Box::new(app1), Box::new(right), span)
    }

    /// Helper to create a Case expression with Error type.
    fn make_case(&self, scrutinee: core::Expr, alts: Vec<Alt>, span: Span) -> core::Expr {
        core::Expr::Case(Box::new(scrutinee), alts, Ty::Error, span)
    }

    /// Derive Eq for a newtype.
    fn derive_eq_newtype(&mut self, newtype_def: &NewtypeDef) -> Option<DerivedInstance> {
        let span = newtype_def.span;
        let instance_type = self.build_instance_type(newtype_def.name, &newtype_def.params);
        let type_con = TyCon::new(newtype_def.name, Kind::Star);

        let eq_method_var = self.fresh_var(
            &format!("$derived_eq_{}", newtype_def.name.as_str()),
            Ty::Error,
        );

        let x_var = self.fresh_value_var("x", newtype_def.name, &newtype_def.params);
        let y_var = self.fresh_value_var("y", newtype_def.name, &newtype_def.params);
        let inner_x = self.fresh_var("inner_x", Ty::Error);
        let inner_y = self.fresh_var("inner_y", Ty::Error);

        let data_con = DataCon {
            name: newtype_def.con.name,
            ty_con: type_con,
            tag: 0,
            arity: 1,
        };

        // case x of { Con inner_x -> case y of { Con inner_y -> inner_x == inner_y } }
        let field_tys = Self::con_field_types(&newtype_def.con.fields);
        let eq_call = self.make_eq_call(&inner_x, &inner_y, field_tys.first(), span);

        let inner_case = self.make_case(
            core::Expr::Var(y_var.clone(), span),
            vec![Alt {
                con: AltCon::DataCon(data_con.clone()),
                binders: vec![inner_y],
                rhs: eq_call,
            }],
            span,
        );

        let outer_case = self.make_case(
            core::Expr::Var(x_var.clone(), span),
            vec![Alt {
                con: AltCon::DataCon(data_con),
                binders: vec![inner_x],
                rhs: inner_case,
            }],
            span,
        );

        let body = core::Expr::Lam(
            x_var,
            Box::new(core::Expr::Lam(y_var, Box::new(outer_case), span)),
            span,
        );

        let mut methods = FxHashMap::default();
        methods.insert(
            Symbol::intern("=="),
            bhc_hir::DefId::new(eq_method_var.id.index()),
        );

        let instance = InstanceInfo {
            class: Symbol::intern("Eq"),
            instance_types: vec![instance_type],
            methods,
            superclass_instances: vec![],
            assoc_type_impls: FxHashMap::default(),
            instance_constraints: vec![],
        };

        Some(DerivedInstance {
            instance,
            bindings: vec![Bind::NonRec(eq_method_var, Box::new(body))],
        })
    }

    // =========================================================================
    // Ord derivation
    // =========================================================================

    /// Derive Ord for a data type.
    fn derive_ord_data(&mut self, data_def: &DataDef) -> Option<DerivedInstance> {
        let span = data_def.span;
        let instance_type = self.build_instance_type(data_def.name, &data_def.params);

        let compare_method_var = self.compare_var_for(data_def.name);

        let compare_body = self.generate_compare_body(data_def, span);

        let mut methods = FxHashMap::default();
        methods.insert(
            Symbol::intern("compare"),
            bhc_hir::DefId::new(compare_method_var.id.index()),
        );

        // Ord requires Eq as superclass
        let instance = InstanceInfo {
            class: Symbol::intern("Ord"),
            instance_types: vec![instance_type.clone()],
            methods,
            superclass_instances: vec![instance_type],
            assoc_type_impls: FxHashMap::default(),
            instance_constraints: vec![],
        };

        let mut bindings = vec![Bind::NonRec(compare_method_var, Box::new(compare_body))];
        bindings.extend(self.targs_form(data_def, "compare", Self::generate_compare_body));
        Some(DerivedInstance { instance, bindings })
    }

    /// Generate the body of the compare method.
    fn generate_compare_body(&mut self, data_def: &DataDef, span: Span) -> core::Expr {
        let x_var = self.fresh_value_var("x", data_def.name, &data_def.params);
        let y_var = self.fresh_value_var("y", data_def.name, &data_def.params);

        let is_simple_enum = data_def.cons.iter().all(|con| match &con.fields {
            ConFields::Positional(fields) => fields.is_empty(),
            ConFields::Named(fields) => fields.is_empty(),
        });

        let body = if is_simple_enum {
            self.generate_enum_compare(data_def, &x_var, &y_var, span)
        } else {
            self.generate_complex_compare(data_def, &x_var, &y_var, span)
        };

        let inner = core::Expr::Lam(y_var, Box::new(body), span);
        core::Expr::Lam(x_var, Box::new(inner), span)
    }

    /// Generate compare for simple enums.
    fn generate_enum_compare(
        &mut self,
        data_def: &DataDef,
        x_var: &Var,
        y_var: &Var,
        span: Span,
    ) -> core::Expr {
        let eq_ordering = self.make_ordering("EQ", span);
        let lt_ordering = self.make_ordering("LT", span);
        let gt_ordering = self.make_ordering("GT", span);
        let type_con = TyCon::new(data_def.name, Kind::Star);

        let mut outer_alts = Vec::new();

        for (x_idx, x_con) in data_def.cons.iter().enumerate() {
            let x_data_con = DataCon {
                name: x_con.name,
                ty_con: type_con.clone(),
                tag: x_idx as u32,
                arity: 0,
            };

            let mut inner_alts = Vec::new();

            for (y_idx, y_con) in data_def.cons.iter().enumerate() {
                let y_data_con = DataCon {
                    name: y_con.name,
                    ty_con: type_con.clone(),
                    tag: y_idx as u32,
                    arity: 0,
                };

                let result = if x_idx < y_idx {
                    lt_ordering.clone()
                } else if x_idx > y_idx {
                    gt_ordering.clone()
                } else {
                    eq_ordering.clone()
                };

                inner_alts.push(Alt {
                    con: AltCon::DataCon(y_data_con),
                    binders: vec![],
                    rhs: result,
                });
            }

            let inner_case = self.make_case(core::Expr::Var(y_var.clone(), span), inner_alts, span);

            outer_alts.push(Alt {
                con: AltCon::DataCon(x_data_con),
                binders: vec![],
                rhs: inner_case,
            });
        }

        self.make_case(core::Expr::Var(x_var.clone(), span), outer_alts, span)
    }

    /// Generate compare for data types with fields.
    fn generate_complex_compare(
        &mut self,
        data_def: &DataDef,
        x_var: &Var,
        y_var: &Var,
        span: Span,
    ) -> core::Expr {
        let lt_ordering = self.make_ordering("LT", span);
        let gt_ordering = self.make_ordering("GT", span);
        let type_con = TyCon::new(data_def.name, Kind::Star);

        let mut outer_alts = Vec::new();

        for (x_idx, x_con) in data_def.cons.iter().enumerate() {
            let x_field_count = match &x_con.fields {
                ConFields::Positional(fields) => fields.len(),
                ConFields::Named(fields) => fields.len(),
            };

            let x_data_con = DataCon {
                name: x_con.name,
                ty_con: type_con.clone(),
                tag: x_idx as u32,
                arity: x_field_count as u32,
            };

            let x_fields: Vec<Var> = self.fresh_field_vars("x", &x_con.fields);

            let mut inner_alts = Vec::new();

            for (y_idx, y_con) in data_def.cons.iter().enumerate() {
                let y_field_count = match &y_con.fields {
                    ConFields::Positional(fields) => fields.len(),
                    ConFields::Named(fields) => fields.len(),
                };

                let y_data_con = DataCon {
                    name: y_con.name,
                    ty_con: type_con.clone(),
                    tag: y_idx as u32,
                    arity: y_field_count as u32,
                };

                let y_fields: Vec<Var> = self.fresh_field_vars("y", &y_con.fields);

                let result = if x_idx < y_idx {
                    lt_ordering.clone()
                } else if x_idx > y_idx {
                    gt_ordering.clone()
                } else {
                    // Same constructor, compare fields lexicographically
                    let field_tys = Self::con_field_types(&x_con.fields);
                    self.generate_field_comparisons_ord(&x_fields, &y_fields, &field_tys, span)
                };

                inner_alts.push(Alt {
                    con: AltCon::DataCon(y_data_con),
                    binders: y_fields,
                    rhs: result,
                });
            }

            let inner_case = self.make_case(core::Expr::Var(y_var.clone(), span), inner_alts, span);

            outer_alts.push(Alt {
                con: AltCon::DataCon(x_data_con),
                binders: x_fields,
                rhs: inner_case,
            });
        }

        self.make_case(core::Expr::Var(x_var.clone(), span), outer_alts, span)
    }

    /// Generate lexicographic field comparison for Ord.
    fn generate_field_comparisons_ord(
        &mut self,
        x_fields: &[Var],
        y_fields: &[Var],
        field_tys: &[Ty],
        span: Span,
    ) -> core::Expr {
        if x_fields.is_empty() {
            return self.make_ordering("EQ", span);
        }

        let ordering_con = TyCon::new(Symbol::intern("Ordering"), Kind::Star);
        let lt_con = DataCon {
            name: Symbol::intern("LT"),
            ty_con: ordering_con.clone(),
            tag: 0,
            arity: 0,
        };
        let eq_con = DataCon {
            name: Symbol::intern("EQ"),
            ty_con: ordering_con.clone(),
            tag: 1,
            arity: 0,
        };
        let gt_con = DataCon {
            name: Symbol::intern("GT"),
            ty_con: ordering_con,
            tag: 2,
            arity: 0,
        };

        let mut result = self.make_ordering("EQ", span);

        for i in (0..x_fields.len()).rev() {
            let cmp_call =
                self.make_compare_call(&x_fields[i], &y_fields[i], field_tys.get(i), span);

            result = self.make_case(
                cmp_call,
                vec![
                    Alt {
                        con: AltCon::DataCon(lt_con.clone()),
                        binders: vec![],
                        rhs: self.make_ordering("LT", span),
                    },
                    Alt {
                        con: AltCon::DataCon(gt_con.clone()),
                        binders: vec![],
                        rhs: self.make_ordering("GT", span),
                    },
                    Alt {
                        con: AltCon::DataCon(eq_con.clone()),
                        binders: vec![],
                        rhs: result,
                    },
                ],
                span,
            );
        }

        result
    }

    /// Make a call to compare for two variables. When `field_ty` is a user ADT
    /// that derives `Ord` in this module, dispatch to that type's structural
    /// `$derived_compare_<T>` directly rather than a generic `compare`, so a
    /// nested ADT field is ordered by value, not by its (erased) pointer.
    fn make_compare_call(
        &mut self,
        x: &Var,
        y: &Var,
        field_ty: Option<&Ty>,
        span: Span,
    ) -> core::Expr {
        if let Some(e) = self.targs_field_call("$compare_field", x, y, field_ty, span) {
            return e;
        }
        let compare_var = match field_ty.and_then(|t| self.local_ord_field_type(t)) {
            Some(ty_name) => self.compare_var_for(ty_name),
            None => Var {
                name: Symbol::intern("compare"),
                id: VarId::new(0),
                ty: Ty::Error,
                checked_ty: Ty::Error,
            },
        };
        let compare_expr = core::Expr::Var(compare_var, span);
        let (x, y) = (
            Self::typed_operand(x, field_ty),
            Self::typed_operand(y, field_ty),
        );
        let app1 = core::Expr::App(
            Box::new(compare_expr),
            Box::new(core::Expr::Var(x, span)),
            span,
        );
        core::Expr::App(Box::new(app1), Box::new(core::Expr::Var(y, span)), span)
    }

    /// In an `eqt`/`comparet` body (`cmp_targs`): `prim targs x y` for a field
    /// whose type mentions the data type's parameters, the operands typed
    /// with them marked `$targ<i>`, so codegen's descriptor template has the
    /// placeholders the RTS fills from `targs` (BHC-BRIEF-0009).
    fn targs_field_call(
        &self,
        prim: &str,
        x: &Var,
        y: &Var,
        field_ty: Option<&Ty>,
        span: Span,
    ) -> Option<core::Expr> {
        let (targs, params) = self.cmp_targs.as_ref()?;
        let marked = mark_type_params(field_ty?, params);
        if !mentions_type_param_marker(&marked) {
            return None;
        }
        let var = |v: &Var| {
            core::Expr::Var(
                Var {
                    ty: marked.clone(),
                    ..v.clone()
                },
                span,
            )
        };
        let prim = core::Expr::Var(
            Var {
                name: Symbol::intern(prim),
                id: VarId::new(0),
                ty: Ty::Error,
                checked_ty: Ty::Error,
            },
            span,
        );
        let app = |f: core::Expr, a: core::Expr| core::Expr::App(Box::new(f), Box::new(a), span);
        Some(app(
            app(app(prim, core::Expr::Var(targs.clone(), span)), var(x)),
            var(y),
        ))
    }

    /// `\targs -> body` named `$derived_<kind>t_<T>`, `body` generated with
    /// `cmp_targs` set: the targs form of a parameterized type's derived
    /// `==` or `compare` (BHC-BRIEF-0009). `None` for a type without
    /// parameters.
    fn targs_form(
        &mut self,
        data_def: &DataDef,
        kind: &str,
        generate: fn(&mut Self, &DataDef, Span) -> core::Expr,
    ) -> Option<Bind> {
        if data_def.params.is_empty() {
            return None;
        }
        let span = data_def.span;
        let targs = self.fresh_var("targs", Ty::Error);
        let outer = self
            .cmp_targs
            .replace((targs.clone(), data_def.params.clone()));
        let body = generate(self, data_def, span);
        self.cmp_targs = outer;
        let var = self.fresh_var(
            &format!("$derived_{kind}t_{}", data_def.name.as_str()),
            Ty::Error,
        );
        Some(Bind::NonRec(
            var,
            Box::new(core::Expr::Lam(targs, Box::new(body), span)),
        ))
    }

    /// A compared field variable carries its field type when that is
    /// `Integer`: codegen picks the bignum comparison from the operand types,
    /// and the binders of a derived instance are otherwise untyped (a
    /// `newtype Day = Day Integer` compared its fields as pointers).
    fn typed_operand(v: &Var, field_ty: Option<&Ty>) -> Var {
        match field_ty {
            // A field of a ground type carries it, so the comparison is chosen
            // by type: a `String`/list field by content, `Integer` as a bignum,
            // `Text` through the RTS. Untyped, `P 1 "a" == P 1 "a"` compared
            // the two strings' addresses and was False. A field whose type
            // mentions the data type's parameters stays untyped.
            Some(t) if !crate::context::has_type_variables(t) => Var {
                ty: t.clone(),
                ..v.clone()
            },
            _ => v.clone(),
        }
    }

    /// Derive Ord for a newtype.
    fn derive_ord_newtype(&mut self, newtype_def: &NewtypeDef) -> Option<DerivedInstance> {
        let span = newtype_def.span;
        let instance_type = self.build_instance_type(newtype_def.name, &newtype_def.params);
        let type_con = TyCon::new(newtype_def.name, Kind::Star);

        let compare_method_var = self.fresh_var(
            &format!("$derived_compare_{}", newtype_def.name.as_str()),
            Ty::Error,
        );

        let x_var = self.fresh_value_var("x", newtype_def.name, &newtype_def.params);
        let y_var = self.fresh_value_var("y", newtype_def.name, &newtype_def.params);
        let inner_x = self.fresh_var("inner_x", Ty::Error);
        let inner_y = self.fresh_var("inner_y", Ty::Error);

        let data_con = DataCon {
            name: newtype_def.con.name,
            ty_con: type_con,
            tag: 0,
            arity: 1,
        };

        let field_tys = Self::con_field_types(&newtype_def.con.fields);
        let compare_call = self.make_compare_call(&inner_x, &inner_y, field_tys.first(), span);

        let inner_case = self.make_case(
            core::Expr::Var(y_var.clone(), span),
            vec![Alt {
                con: AltCon::DataCon(data_con.clone()),
                binders: vec![inner_y],
                rhs: compare_call,
            }],
            span,
        );

        let outer_case = self.make_case(
            core::Expr::Var(x_var.clone(), span),
            vec![Alt {
                con: AltCon::DataCon(data_con),
                binders: vec![inner_x],
                rhs: inner_case,
            }],
            span,
        );

        let body = core::Expr::Lam(
            x_var,
            Box::new(core::Expr::Lam(y_var, Box::new(outer_case), span)),
            span,
        );

        let mut methods = FxHashMap::default();
        methods.insert(
            Symbol::intern("compare"),
            bhc_hir::DefId::new(compare_method_var.id.index()),
        );

        let instance = InstanceInfo {
            class: Symbol::intern("Ord"),
            instance_types: vec![instance_type.clone()],
            methods,
            superclass_instances: vec![instance_type],
            assoc_type_impls: FxHashMap::default(),
            instance_constraints: vec![],
        };

        Some(DerivedInstance {
            instance,
            bindings: vec![Bind::NonRec(compare_method_var, Box::new(body))],
        })
    }

    // =========================================================================
    // Show derivation
    // =========================================================================

    /// Derive Show for a data type.
    fn derive_show_data(&mut self, data_def: &DataDef) -> Option<DerivedInstance> {
        let span = data_def.span;
        let instance_type = self.build_instance_type(data_def.name, &data_def.params);

        let show_method_var = self.fresh_var(
            &format!("$derived_show_{}", data_def.name.as_str()),
            Ty::Error,
        );

        // A parameterized type shows its parameter-typed fields through the
        // descriptors of its type arguments, which a caller that knows them
        // passes to `$derived_showt_<T>` (#59). `$derived_show_<T>` — the
        // instance method, and what every caller without them uses — passes
        // none, and such fields fall back to the old behaviour.
        let bindings = if data_def.params.is_empty() {
            vec![Bind::NonRec(
                show_method_var.clone(),
                Box::new(self.generate_show_body(data_def, span)),
            )]
        } else {
            let showt_var = self.fresh_var(
                &format!("$derived_showt_{}", data_def.name.as_str()),
                Ty::Error,
            );
            let targs = self.fresh_var("targs", Ty::Error);
            self.show_targs = Some(targs.clone());
            let body = self.generate_show_body(data_def, span);
            self.show_targs = None;
            let showt_body = core::Expr::Lam(targs, Box::new(body), span);
            let x = self.fresh_value_var("x", data_def.name, &data_def.params);
            let null_targs = core::Expr::Var(
                Var {
                    name: Symbol::intern("$null_targs"),
                    id: VarId::new(0),
                    ty: Ty::Error,
                    checked_ty: Ty::Error,
                },
                span,
            );
            let call = core::Expr::App(
                Box::new(core::Expr::App(
                    Box::new(core::Expr::Var(showt_var.clone(), span)),
                    Box::new(null_targs),
                    span,
                )),
                Box::new(core::Expr::Var(x.clone(), span)),
                span,
            );
            let wrapper = core::Expr::Lam(x, Box::new(call), span);
            vec![
                Bind::NonRec(showt_var, Box::new(showt_body)),
                Bind::NonRec(show_method_var.clone(), Box::new(wrapper)),
            ]
        };

        let mut methods = FxHashMap::default();
        methods.insert(
            Symbol::intern("show"),
            bhc_hir::DefId::new(show_method_var.id.index()),
        );

        let instance = InstanceInfo {
            class: Symbol::intern("Show"),
            instance_types: vec![instance_type],
            methods,
            superclass_instances: vec![],
            assoc_type_impls: FxHashMap::default(),
            instance_constraints: vec![],
        };

        Some(DerivedInstance { instance, bindings })
    }

    /// Generate the body of the show method.
    fn generate_show_body(&mut self, data_def: &DataDef, span: Span) -> core::Expr {
        let x_var = self.fresh_value_var("x", data_def.name, &data_def.params);
        let type_con = TyCon::new(data_def.name, Kind::Star);

        let mut alts = Vec::new();

        for (tag, con) in data_def.cons.iter().enumerate() {
            let field_count = match &con.fields {
                ConFields::Positional(fields) => fields.len(),
                ConFields::Named(fields) => fields.len(),
            };

            let data_con = DataCon {
                name: con.name,
                ty_con: type_con.clone(),
                tag: tag as u32,
                arity: field_count as u32,
            };

            // Give each field binder its DECLARED type. `show` dispatches on
            // the type of its argument, and a binder typed `Ty::Error` falls
            // through to the Int default — which is why `show (L "p")` printed
            // the string's POINTER (`L 4356276064`) while `show (R 97)` was
            // fine.
            let field_tys: Vec<Ty> = match &con.fields {
                ConFields::Positional(tys) => tys.clone(),
                ConFields::Named(fs) => fs.iter().map(|f| f.ty.clone()).collect(),
            };
            // In a `$derived_showt_<T>` body, parameter `i` of the type is
            // spelled `$targ<i>`: codegen shows such a field through the
            // matching entry of `targs`.
            let field_tys: Vec<Ty> = if self.show_targs.is_some() {
                field_tys
                    .iter()
                    .map(|t| mark_type_params(t, &data_def.params))
                    .collect()
            } else {
                field_tys
            };
            let fields: Vec<Var> = (0..field_count)
                .map(|i| {
                    let ty = field_tys.get(i).cloned().unwrap_or(Ty::Error);
                    self.fresh_var(&format!("f{i}"), ty)
                })
                .collect();

            let show_expr = if field_count == 0 {
                // Just the constructor name
                self.make_string(&prefix_name(con.name), span)
            } else if con.infix && field_count == 2 {
                // An infix constructor, as base derives it: `l :+: r`, each
                // operand at the constructor's precedence plus one.
                let fixities = constructor_fixity_table(&self.fixities);
                self.generate_show_infix(con.name, &fields, &fixities, span)
            } else if let ConFields::Named(named) = &con.fields {
                // Record syntax, as GHC derives it (#49)
                let names: Vec<Symbol> = named.iter().map(|f| f.name).collect();
                self.generate_show_record(con.name, &names, &fields, span)
            } else {
                // Constructor name followed by shown fields
                self.generate_show_with_fields(con.name, &fields, span)
            };

            alts.push(Alt {
                con: AltCon::DataCon(data_con),
                binders: fields,
                rhs: show_expr,
            });
        }

        let case_expr = self.make_case(core::Expr::Var(x_var.clone(), span), alts, span);

        core::Expr::Lam(x_var, Box::new(case_expr), span)
    }

    /// Generate show expression for constructor with fields.
    fn generate_show_with_fields(
        &mut self,
        con_name: Symbol,
        fields: &[Var],
        span: Span,
    ) -> core::Expr {
        // Generate: con_name ++ " " ++ show f0 ++ " " ++ show f1 ++ ...
        let mut result = self.make_string(&prefix_name(con_name), span);

        for field in fields {
            // Append " "
            result = self.make_append(result, self.make_string(" ", span), span);
            // Append the field shown at precedence 11
            let show_call = self.make_show_call(field, span);
            let shown = self.paren_if_compound(show_call, span);
            result = self.make_append(result, shown, span);
        }

        result
    }

    /// The precedence of an infix constructor: its fixity declaration's, or 9.
    fn fixity_of(&self, op: Symbol) -> u8 {
        self.fixities.get(&op).copied().unwrap_or(9)
    }

    /// `l :+: r` for an infix constructor of two fields.
    fn generate_show_infix(
        &mut self,
        con_name: Symbol,
        fields: &[Var],
        fixities: &str,
        span: Span,
    ) -> core::Expr {
        let prec = i64::from(self.fixity_of(con_name)) + 1;
        let operand = |this: &mut Self, field: &Var| {
            let shown = this.make_show_call(field, span);
            let helper = core::Expr::Var(
                Var {
                    name: Symbol::intern("$show_infix_operand"),
                    id: VarId::new(0),
                    ty: Ty::Error,
                    checked_ty: Ty::Error,
                },
                span,
            );
            let app =
                |f: core::Expr, a: core::Expr| core::Expr::App(Box::new(f), Box::new(a), span);
            app(
                app(
                    app(
                        helper,
                        core::Expr::Lit(core::Literal::Int(prec), Ty::Error, span),
                    ),
                    this.make_string(fixities, span),
                ),
                shown,
            )
        };
        let left = operand(self, &fields[0]);
        let right = operand(self, &fields[1]);
        let middle = self.make_string(&format!(" {} ", infix_name(con_name)), span);
        self.make_append(left, self.make_append(middle, right, span), span)
    }

    /// `Con {f0 = <show a0>, f1 = <show a1>}`: a record shows its fields at
    /// precedence 0 (`P {x = -1}`), so they are never parenthesized.
    fn generate_show_record(
        &mut self,
        con_name: Symbol,
        field_names: &[Symbol],
        fields: &[Var],
        span: Span,
    ) -> core::Expr {
        let mut result = self.make_string(&format!("{} {{", prefix_name(con_name)), span);
        for (i, (name, field)) in field_names.iter().zip(fields).enumerate() {
            let sep = if i == 0 { "" } else { ", " };
            let label = self.make_string(&format!("{sep}{} = ", prefix_name(*name)), span);
            result = self.make_append(result, label, span);
            let shown = self.make_show_call(field, span);
            result = self.make_append(result, shown, span);
        }
        self.make_append(result, self.make_string("}", span), span)
    }

    /// `showsPrec 11` for a constructor field, from its plain `show`: wrap it
    /// in parentheses when it is a constructor application or a negative
    /// number (`Node Leaf 3 (Node Leaf 4 Leaf)`, `P (-1)`), i.e. when it has
    /// a space or starts with `-`, unless it is already bracketed or quoted
    /// (a tuple, list, string or char).
    ///
    /// `let s = shown in if (elem ' ' s || head s == '-') && not (elem (head s)
    /// "([\"'") then "(" ++ s ++ ")" else s`
    fn paren_if_compound(&mut self, shown: core::Expr, span: Span) -> core::Expr {
        let s = self.fresh_var("shown", Ty::Error);
        let builtin = |name: &str| {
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
        let app2 = |f: core::Expr, a: core::Expr, b: core::Expr| {
            core::Expr::App(
                Box::new(core::Expr::App(Box::new(f), Box::new(a), span)),
                Box::new(b),
                span,
            )
        };
        let app1 = |f: core::Expr, a: core::Expr| core::Expr::App(Box::new(f), Box::new(a), span);
        let s_ref = || core::Expr::Var(s.clone(), span);
        let chr = |c: char| core::Expr::Lit(core::Literal::Char(c), Ty::Error, span);
        let head_s = || app1(builtin("head"), s_ref());
        let has_space = app2(builtin("elem"), chr(' '), s_ref());
        let negative = app2(builtin("=="), head_s(), chr('-'));
        let bracketed = app2(builtin("elem"), head_s(), self.make_string("([\"'", span));
        let needs = app2(
            builtin("&&"),
            app2(builtin("||"), has_space, negative),
            app1(builtin("not"), bracketed),
        );
        let parened = self.make_append(
            self.make_string("(", span),
            self.make_append(s_ref(), self.make_string(")", span), span),
            span,
        );
        let cond = self.make_if(needs, parened, s_ref(), span);
        let fallback = core::Expr::Let(
            Box::new(Bind::NonRec(s, Box::new(shown.clone()))),
            Box::new(cond),
            span,
        );
        // Native code decides as base's `showsPrec 11` does
        // (`bhc_show_infix_operand`): by the text's top-level spaces and
        // operators, so `(-1) :+: Z` is parenthesized though it starts with
        // a bracket. The heuristic above is for the WASM backend.
        let arg = core::Expr::Var(
            Var {
                name: Symbol::intern("$show_arg"),
                id: VarId::new(0),
                ty: Ty::Error,
                checked_ty: Ty::Error,
            },
            span,
        );
        core::Expr::App(
            Box::new(core::Expr::App(Box::new(arg), Box::new(fallback), span)),
            Box::new(shown),
            span,
        )
    }

    /// Make a call to show for a variable.
    fn make_show_call(&self, x: &Var, span: Span) -> core::Expr {
        if let Some(targs) = &self.show_targs {
            if mentions_type_param_marker(&x.ty) {
                let show_field = Var {
                    name: Symbol::intern("$show_field"),
                    id: VarId::new(0),
                    ty: Ty::Error,
                    checked_ty: Ty::Error,
                };
                return core::Expr::App(
                    Box::new(core::Expr::App(
                        Box::new(core::Expr::Var(show_field, span)),
                        Box::new(core::Expr::Var(targs.clone(), span)),
                        span,
                    )),
                    Box::new(core::Expr::Var(x.clone(), span)),
                    span,
                );
            }
        }
        let show_var = Var {
            name: Symbol::intern("show"),
            id: VarId::new(0),
            ty: Ty::Error,
            checked_ty: Ty::Error,
        };
        core::Expr::App(
            Box::new(core::Expr::Var(show_var, span)),
            Box::new(core::Expr::Var(x.clone(), span)),
            span,
        )
    }

    /// Make a string append operation (++).
    fn make_append(&self, left: core::Expr, right: core::Expr, span: Span) -> core::Expr {
        let append_var = Var {
            name: Symbol::intern("++"),
            id: VarId::new(0),
            ty: Ty::Error,
            checked_ty: Ty::Error,
        };
        let append_expr = core::Expr::Var(append_var, span);
        let app1 = core::Expr::App(Box::new(append_expr), Box::new(left), span);
        core::Expr::App(Box::new(app1), Box::new(right), span)
    }

    /// Derive Show for a newtype.
    /// `deriving Show via T` on a newtype: show the value as a `T`.
    ///
    /// `Show` is a builtin class with no dictionary to select from, so the
    /// generic via path produced an empty instance and printing crashed. A
    /// newtype keeps its box (tag 0, one field), the same layout as the via
    /// newtype's, so the value can be handed to `T`'s `show` as it is:
    /// `show` dispatches on the binder's type, which is `T`.
    pub fn derive_show_via(
        &mut self,
        newtype_def: &NewtypeDef,
        via: &Ty,
    ) -> Option<DerivedInstance> {
        let span = newtype_def.span;
        let instance_type = self.build_instance_type(newtype_def.name, &newtype_def.params);
        let show_method_var = self.fresh_var(
            &format!("$derived_show_{}", newtype_def.name.as_str()),
            Ty::Error,
        );
        let x_var = self.fresh_var("x", via.clone());
        let body = core::Expr::Lam(
            x_var.clone(),
            Box::new(self.make_show_call(&x_var, span)),
            span,
        );

        let mut methods = FxHashMap::default();
        methods.insert(
            Symbol::intern("show"),
            bhc_hir::DefId::new(show_method_var.id.index()),
        );
        let instance = InstanceInfo {
            class: Symbol::intern("Show"),
            instance_types: vec![instance_type],
            methods,
            superclass_instances: vec![],
            assoc_type_impls: FxHashMap::default(),
            instance_constraints: vec![],
        };
        Some(DerivedInstance {
            instance,
            bindings: vec![Bind::NonRec(show_method_var, Box::new(body))],
        })
    }

    /// Derive Show for a newtype exactly as for the one-constructor `data`
    /// type it is shaped like, so it gets record syntax (`Sum {getSum = 3}`),
    /// field types for `show` dispatch, and precedence parentheses.
    fn derive_show_newtype(&mut self, newtype_def: &NewtypeDef) -> Option<DerivedInstance> {
        let as_data = DataDef {
            id: newtype_def.id,
            name: newtype_def.name,
            params: newtype_def.params.clone(),
            cons: vec![newtype_def.con.clone()],
            is_gadt: false,
            deriving: newtype_def.deriving.clone(),
            span: newtype_def.span,
        };
        self.derive_show_data(&as_data)
    }

    // =========================================================================
    // Read derivation
    // =========================================================================

    /// Derive Read for a data type.
    ///
    /// Generates a `$derived_read_TypeName` function of type `String -> TypeName`
    /// that parses the string representation produced by the derived Show instance.
    /// For constructors without fields, this is a simple string equality check.
    /// For constructors with fields, it strips the constructor name prefix and
    /// recursively calls `read` on each field.
    fn derive_read_data(&mut self, data_def: &DataDef) -> Option<DerivedInstance> {
        let span = data_def.span;
        let instance_type = self.build_instance_type(data_def.name, &data_def.params);

        let read_method_var = self.fresh_var(
            &format!("$derived_read_{}", data_def.name.as_str()),
            Ty::Error,
        );

        let read_body = self.generate_read_body(data_def, span);

        let mut methods = FxHashMap::default();
        methods.insert(
            Symbol::intern("readsPrec"),
            bhc_hir::DefId::new(read_method_var.id.index()),
        );

        let instance = InstanceInfo {
            class: Symbol::intern("Read"),
            instance_types: vec![instance_type],
            methods,
            superclass_instances: vec![],
            assoc_type_impls: FxHashMap::default(),
            instance_constraints: vec![],
        };

        Some(DerivedInstance {
            instance,
            bindings: vec![Bind::NonRec(read_method_var, Box::new(read_body))],
        })
    }

    /// Generate the body of the derived read function: `\s -> ...`
    ///
    /// For each constructor, generates an equality check against the constructor
    /// name (for nullary constructors) or a prefix-strip-and-parse chain (for
    /// constructors with fields).
    fn generate_read_body(&mut self, data_def: &DataDef, span: Span) -> core::Expr {
        let s_var = self.fresh_var("s", Ty::Error);
        let type_con = TyCon::new(data_def.name, Kind::Star);

        // Build nested if-then-else, processing constructors in reverse
        // so the first constructor ends up as the outermost check
        let mut else_branch = self.make_error(
            &format!("Prelude.read: no parse ({})", data_def.name.as_str()),
            span,
        );

        for (tag, con) in data_def.cons.iter().enumerate().rev() {
            let field_count = match &con.fields {
                ConFields::Positional(fields) => fields.len(),
                ConFields::Named(fields) => fields.len(),
            };

            let data_con = DataCon {
                name: con.name,
                ty_con: type_con.clone(),
                tag: tag as u32,
                arity: field_count as u32,
            };

            if field_count == 0 {
                // Nullary constructor: if s == "ConName" then ConName else ...
                let cond = self.make_str_eq_expr(&s_var, con.name.as_str(), span);
                let then_branch = self.make_constructor(data_con, span);
                else_branch = self.make_if(cond, then_branch, else_branch, span);
            } else {
                // Constructor with fields: compare show-format prefix,
                // then read each field. For now, just check the full
                // "ConName val1 val2 ..." string via show/read roundtrip.
                // This matches the show output format: "Con " ++ show f0 ++ " " ++ show f1 ...
                // We skip these for now — only nullary constructors are supported.
                // Future: strip prefix and parse fields.
            }
        }

        core::Expr::Lam(s_var, Box::new(else_branch), span)
    }

    /// Derive Read for a newtype.
    fn derive_read_newtype(&mut self, newtype_def: &NewtypeDef) -> Option<DerivedInstance> {
        let span = newtype_def.span;
        let instance_type = self.build_instance_type(newtype_def.name, &newtype_def.params);
        let type_con = TyCon::new(newtype_def.name, Kind::Star);

        let read_method_var = self.fresh_var(
            &format!("$derived_read_{}", newtype_def.name.as_str()),
            Ty::Error,
        );

        let s_var = self.fresh_var("s", Ty::Error);

        // For newtype Con, show produces "Con " ++ show inner
        // Read strips "Con " prefix and reads inner value
        // Simplified: use read on the whole string and wrap in constructor
        // This handles the case where the newtype wraps a readable type
        let data_con = DataCon {
            name: newtype_def.con.name,
            ty_con: type_con,
            tag: 0,
            arity: 1,
        };

        // read_inner = read s (delegates to inner type's read)
        let read_call = self.make_read_call(&s_var, span);
        let body_expr = self.apply_constructor(data_con, vec![read_call], span);

        let body = core::Expr::Lam(s_var, Box::new(body_expr), span);

        let mut methods = FxHashMap::default();
        methods.insert(
            Symbol::intern("readsPrec"),
            bhc_hir::DefId::new(read_method_var.id.index()),
        );

        let instance = InstanceInfo {
            class: Symbol::intern("Read"),
            instance_types: vec![instance_type],
            methods,
            superclass_instances: vec![],
            assoc_type_impls: FxHashMap::default(),
            instance_constraints: vec![],
        };

        Some(DerivedInstance {
            instance,
            bindings: vec![Bind::NonRec(read_method_var, Box::new(body))],
        })
    }

    /// Make a string equality check: `s == "literal"`
    fn make_str_eq_expr(&self, var: &Var, s: &str, span: Span) -> core::Expr {
        let eq_var = Var {
            name: Symbol::intern("=="),
            id: VarId::new(0),
            ty: Ty::Error,
            checked_ty: Ty::Error,
        };
        let eq_expr = core::Expr::Var(eq_var, span);
        let app1 = core::Expr::App(
            Box::new(eq_expr),
            Box::new(core::Expr::Var(var.clone(), span)),
            span,
        );
        core::Expr::App(Box::new(app1), Box::new(self.make_string(s, span)), span)
    }

    /// Make an if-then-else expression (case on Bool).
    fn make_if(
        &self,
        cond: core::Expr,
        then_expr: core::Expr,
        else_expr: core::Expr,
        span: Span,
    ) -> core::Expr {
        let bool_con = TyCon::new(Symbol::intern("Bool"), Kind::Star);
        let true_con = DataCon {
            name: Symbol::intern("True"),
            ty_con: bool_con.clone(),
            tag: 1,
            arity: 0,
        };
        let false_con = DataCon {
            name: Symbol::intern("False"),
            ty_con: bool_con,
            tag: 0,
            arity: 0,
        };
        core::Expr::Case(
            Box::new(cond),
            vec![
                Alt {
                    con: AltCon::DataCon(true_con),
                    binders: vec![],
                    rhs: then_expr,
                },
                Alt {
                    con: AltCon::DataCon(false_con),
                    binders: vec![],
                    rhs: else_expr,
                },
            ],
            Ty::Error,
            span,
        )
    }

    /// Make a call to `read` for a variable.
    fn make_read_call(&self, x: &Var, span: Span) -> core::Expr {
        let read_var = Var {
            name: Symbol::intern("read"),
            id: VarId::new(0),
            ty: Ty::Error,
            checked_ty: Ty::Error,
        };
        core::Expr::App(
            Box::new(core::Expr::Var(read_var, span)),
            Box::new(core::Expr::Var(x.clone(), span)),
            span,
        )
    }

    // =========================================================================
    // Enum derivation
    // =========================================================================

    /// Derive Enum for a data type.
    ///
    /// Enum can only be derived for enumeration types (all constructors have no fields).
    fn derive_enum_data(&mut self, data_def: &DataDef) -> Option<DerivedInstance> {
        let span = data_def.span;

        // Check all constructors have no fields
        let is_enum = data_def.cons.iter().all(|con| match &con.fields {
            ConFields::Positional(fields) => fields.is_empty(),
            ConFields::Named(fields) => fields.is_empty(),
        });

        if !is_enum {
            return None;
        }

        let instance_type = self.build_instance_type(data_def.name, &data_def.params);

        // Generate fromEnum method: fromEnum Con_i = i
        let from_enum_var = self.fresh_var(
            &format!("$derived_fromEnum_{}", data_def.name.as_str()),
            Ty::Error,
        );
        let from_enum_body = self.generate_from_enum_body(data_def, span);

        // Generate toEnum method: toEnum i = case i of { 0 -> Con_0; 1 -> Con_1; ... }
        let to_enum_var = self.fresh_var(
            &format!("$derived_toEnum_{}", data_def.name.as_str()),
            Ty::Error,
        );
        let to_enum_body = self.generate_to_enum_body(data_def, span);

        let mut methods = FxHashMap::default();
        methods.insert(
            Symbol::intern("fromEnum"),
            bhc_hir::DefId::new(from_enum_var.id.index()),
        );
        methods.insert(
            Symbol::intern("toEnum"),
            bhc_hir::DefId::new(to_enum_var.id.index()),
        );

        let instance = InstanceInfo {
            class: Symbol::intern("Enum"),
            instance_types: vec![instance_type],
            methods,
            superclass_instances: vec![],
            assoc_type_impls: FxHashMap::default(),
            instance_constraints: vec![],
        };

        let bindings = vec![
            Bind::NonRec(from_enum_var, Box::new(from_enum_body)),
            Bind::NonRec(to_enum_var, Box::new(to_enum_body)),
        ];

        Some(DerivedInstance { instance, bindings })
    }

    /// Generate the body of fromEnum: converts constructor to its tag.
    fn generate_from_enum_body(&mut self, data_def: &DataDef, span: Span) -> core::Expr {
        let x_var = self.fresh_value_var("x", data_def.name, &data_def.params);
        let ty_con = TyCon::new(data_def.name, Kind::Star);

        let alts: Vec<Alt> = data_def
            .cons
            .iter()
            .enumerate()
            .map(|(tag, con)| {
                let data_con = DataCon {
                    name: con.name,
                    ty_con: ty_con.clone(),
                    tag: tag as u32,
                    arity: 0,
                };
                Alt {
                    con: AltCon::DataCon(data_con),
                    binders: vec![],
                    rhs: self.make_int(tag as i64, span),
                }
            })
            .collect();

        let case_expr = self.make_case(core::Expr::Var(x_var.clone(), span), alts, span);
        core::Expr::Lam(x_var, Box::new(case_expr), span)
    }

    /// Generate the body of toEnum: converts Int to constructor.
    fn generate_to_enum_body(&mut self, data_def: &DataDef, span: Span) -> core::Expr {
        let n_var = self.fresh_var("n", Ty::Error);
        let ty_con = TyCon::new(data_def.name, Kind::Star);

        let alts: Vec<Alt> = data_def
            .cons
            .iter()
            .enumerate()
            .map(|(tag, con)| {
                let data_con = DataCon {
                    name: con.name,
                    ty_con: ty_con.clone(),
                    tag: tag as u32,
                    arity: 0,
                };
                // Pattern match on the Int literal
                Alt {
                    con: AltCon::Lit(core::Literal::Int(tag as i64)),
                    binders: vec![],
                    rhs: self.make_constructor(data_con, span),
                }
            })
            .collect();

        // Add a default case that calls error
        let mut all_alts = alts;
        all_alts.push(Alt {
            con: AltCon::Default,
            binders: vec![],
            rhs: self.make_error("toEnum: bad argument", span),
        });

        let case_expr = self.make_case(core::Expr::Var(n_var.clone(), span), all_alts, span);
        core::Expr::Lam(n_var, Box::new(case_expr), span)
    }

    // =========================================================================
    // Bounded derivation
    // =========================================================================

    /// Derive Bounded for a data type.
    ///
    /// Bounded can only be derived for enumeration types (all constructors have no fields).
    fn derive_bounded_data(&mut self, data_def: &DataDef) -> Option<DerivedInstance> {
        let span = data_def.span;

        // Check all constructors have no fields
        let is_enum = data_def.cons.iter().all(|con| match &con.fields {
            ConFields::Positional(fields) => fields.is_empty(),
            ConFields::Named(fields) => fields.is_empty(),
        });

        if !is_enum || data_def.cons.is_empty() {
            return None;
        }

        let instance_type = self.build_instance_type(data_def.name, &data_def.params);
        let ty_con = TyCon::new(data_def.name, Kind::Star);

        // minBound = first constructor
        let min_bound_var = self.fresh_var(
            &format!("$derived_minBound_{}", data_def.name.as_str()),
            Ty::Error,
        );
        let first_con = &data_def.cons[0];
        let min_data_con = DataCon {
            name: first_con.name,
            ty_con: ty_con.clone(),
            tag: 0,
            arity: 0,
        };
        let min_bound_body = self.make_constructor(min_data_con, span);

        // maxBound = last constructor
        let max_bound_var = self.fresh_var(
            &format!("$derived_maxBound_{}", data_def.name.as_str()),
            Ty::Error,
        );
        let last_con = &data_def.cons[data_def.cons.len() - 1];
        let max_data_con = DataCon {
            name: last_con.name,
            ty_con: ty_con.clone(),
            tag: (data_def.cons.len() - 1) as u32,
            arity: 0,
        };
        let max_bound_body = self.make_constructor(max_data_con, span);

        let mut methods = FxHashMap::default();
        methods.insert(
            Symbol::intern("minBound"),
            bhc_hir::DefId::new(min_bound_var.id.index()),
        );
        methods.insert(
            Symbol::intern("maxBound"),
            bhc_hir::DefId::new(max_bound_var.id.index()),
        );

        let instance = InstanceInfo {
            class: Symbol::intern("Bounded"),
            instance_types: vec![instance_type],
            methods,
            superclass_instances: vec![],
            assoc_type_impls: FxHashMap::default(),
            instance_constraints: vec![],
        };

        let bindings = vec![
            Bind::NonRec(min_bound_var, Box::new(min_bound_body)),
            Bind::NonRec(max_bound_var, Box::new(max_bound_body)),
        ];

        Some(DerivedInstance { instance, bindings })
    }

    // =========================================================================
    // Functor derivation
    // =========================================================================

    /// Derive Functor for a data type.
    ///
    /// Functor can only be derived for types with exactly one type parameter
    /// that appears in covariant position.
    fn derive_functor_data(&mut self, data_def: &DataDef) -> Option<DerivedInstance> {
        // Functor requires exactly one type parameter
        if data_def.params.len() != 1 {
            return None;
        }

        let span = data_def.span;
        let type_param = &data_def.params[0];

        // Build instance type for Functor (just the type constructor, no params)
        let instance_type = Ty::Con(TyCon::new(data_def.name, Kind::star_to_star()));

        // Generate fmap method
        let fmap_var = self.fresh_var(
            &format!("$derived_fmap_{}", data_def.name.as_str()),
            Ty::Error,
        );
        let fmap_body = self.generate_fmap_body(data_def, type_param, &fmap_var, span);

        let mut methods = FxHashMap::default();
        methods.insert(
            Symbol::intern("fmap"),
            bhc_hir::DefId::new(fmap_var.id.index()),
        );

        let instance = InstanceInfo {
            class: Symbol::intern("Functor"),
            instance_types: vec![instance_type],
            methods,
            superclass_instances: vec![],
            assoc_type_impls: FxHashMap::default(),
            instance_constraints: vec![],
        };

        Some(DerivedInstance {
            instance,
            // Recursive: a field of the type itself maps through `fmap_var`.
            bindings: vec![Bind::Rec(vec![(fmap_var, Box::new(fmap_body))])],
        })
    }

    /// Generate the body of fmap for a data type.
    ///
    /// fmap f x = case x of
    ///   Con1 a1 a2 ... -> Con1 (f a1) a2 ...  -- apply f where type param appears
    ///   Con2 b1 b2 ... -> Con2 b1 (f b2) ...
    fn generate_fmap_body(
        &mut self,
        data_def: &DataDef,
        type_param: &TyVar,
        self_fmap: &Var,
        span: Span,
    ) -> core::Expr {
        let f_var = self.fresh_var("f", Ty::Error);
        let x_var = self.fresh_value_var("x", data_def.name, &data_def.params);
        let ty_con = TyCon::new(data_def.name, Kind::Star);

        let alts: Vec<Alt> = data_def
            .cons
            .iter()
            .enumerate()
            .map(|(tag, con)| {
                let field_types = match &con.fields {
                    ConFields::Positional(fields) => fields.clone(),
                    ConFields::Named(fields) => fields.iter().map(|f| f.ty.clone()).collect(),
                };

                // Create binders for each field. A field that holds the
                // parameter inside another functor (`[a]`, `Maybe a`) is
                // typed, so the `fmap` over it dispatches on that container.
                let binders: Vec<Var> = field_types
                    .iter()
                    .enumerate()
                    .map(|(i, ty)| {
                        let typed = !matches!(ty, Ty::Var(v) if v == type_param)
                            && self.type_contains_param(ty, type_param);
                        let ty = if typed { ty.clone() } else { Ty::Error };
                        self.fresh_var(&format!("a{i}"), ty)
                    })
                    .collect();

                // Build the result: `f` on a field of the parameter type, the
                // derived `fmap` itself on a field of this type (`Tree a` in
                // `Node (Tree a) a (Tree a)`), `fmap f` on any other field that
                // contains the parameter. Applying `f` to the recursive fields
                // handed it whole subtrees.
                let mut result_args: Vec<core::Expr> = vec![];
                for (i, field_ty) in field_types.iter().enumerate() {
                    let field_var = &binders[i];
                    let field_ref = core::Expr::Var(field_var.clone(), span);
                    if self.type_contains_param(field_ty, type_param) {
                        let mapped = self.map_functor_field(
                            field_ty,
                            field_ref,
                            type_param,
                            data_def.name,
                            &f_var,
                            self_fmap,
                            span,
                        );
                        result_args.push(mapped);
                    } else {
                        // Keep field unchanged
                        result_args.push(core::Expr::Var(field_var.clone(), span));
                    }
                }

                let data_con = DataCon {
                    name: con.name,
                    ty_con: ty_con.clone(),
                    tag: tag as u32,
                    arity: field_types.len() as u32,
                };

                // Build constructor application
                let rhs = self.apply_constructor(data_con.clone(), result_args, span);

                Alt {
                    con: AltCon::DataCon(data_con),
                    binders,
                    rhs,
                }
            })
            .collect();

        let case_expr = self.make_case(core::Expr::Var(x_var.clone(), span), alts, span);
        let inner = core::Expr::Lam(x_var, Box::new(case_expr), span);
        core::Expr::Lam(f_var, Box::new(inner), span)
    }

    /// Map `f` over one field of a derived `fmap`, by the field's type:
    /// the parameter itself is `f x`, this type (`Tree a`) is the derived
    /// `fmap` applied recursively, and a functor around either (`[Rose a]`,
    /// `Maybe a`) is `fmap (\\y -> <map y>) x` with `y` typed at the element.
    #[allow(clippy::too_many_arguments)]
    fn map_functor_field(
        &mut self,
        field_ty: &Ty,
        x: core::Expr,
        type_param: &TyVar,
        self_name: Symbol,
        f_var: &Var,
        self_fmap: &Var,
        span: Span,
    ) -> core::Expr {
        let f_ref = core::Expr::Var(f_var.clone(), span);
        if matches!(field_ty, Ty::Var(v) if v == type_param) {
            return core::Expr::App(Box::new(f_ref), Box::new(x), span);
        }
        let mut head = field_ty;
        while let Ty::App(h, _) = head {
            head = h;
        }
        if matches!(head, Ty::Con(c) if c.name == self_name) {
            return core::Expr::App(
                Box::new(core::Expr::App(
                    Box::new(core::Expr::Var(self_fmap.clone(), span)),
                    Box::new(f_ref),
                    span,
                )),
                Box::new(x),
                span,
            );
        }
        let inner = match field_ty {
            Ty::List(elem) => Some(elem.as_ref().clone()),
            Ty::App(_, last) => Some(last.as_ref().clone()),
            _ => None,
        };
        match inner {
            Some(inner) if self.type_contains_param(&inner, type_param) => {
                let y = self.fresh_var("y", inner.clone());
                let body = self.map_functor_field(
                    &inner,
                    core::Expr::Var(y.clone(), span),
                    type_param,
                    self_name,
                    f_var,
                    self_fmap,
                    span,
                );
                let mapper = core::Expr::Lam(y, Box::new(body), span);
                self.make_fmap(mapper, x, span)
            }
            // A shape this does not know (a function, a tuple): `fmap f`,
            // as before.
            _ => self.make_fmap(f_ref, x, span),
        }
    }

    /// Derive Functor for a newtype.
    fn derive_functor_newtype(&mut self, newtype_def: &NewtypeDef) -> Option<DerivedInstance> {
        // A newtype may carry parameters BEFORE the one the class abstracts
        // over: pandoc's `Future s a` wraps `Reader s a`, and `deriving
        // (Functor, Applicative, Monad)` on it means `Future s`. Declining
        // those left the derived instance EMPTY — no `>>=`, no `pure` — so
        // `liftA2 (<>)` in its `Semigroup` instance found no monad to build
        // from and `inlines1` aborted on the `liftA2` runtime stub. The class
        // parameter is the LAST one; only a nullary newtype has nothing.
        let type_param = newtype_def.params.last().cloned()?;

        let span = newtype_def.span;

        // Check if the wrapped type contains the type parameter
        let field_ty = self.get_newtype_field_ty(newtype_def)?;
        if !self.type_contains_param(&field_ty, &type_param) {
            return None;
        }

        // `Monad (Future s)`: the head is the newtype applied to every
        // parameter but the class's own, so the registry keys the instance at
        // the arity the use site resolves at (`Future_v`, not `Future` — which
        // is why the derived methods were invisible to `resolve_method_at_
        // concrete_type` and `liftA2` stayed a stub).
        let instance_type = newtype_def.params[..newtype_def.params.len() - 1]
            .iter()
            .fold(
                Ty::Con(TyCon::new(newtype_def.name, Kind::star_to_star())),
                |acc, p| Ty::App(Box::new(acc), Box::new(Ty::Var(p.clone()))),
            );
        // …and the method symbols carry that head's encoding, because an
        // importing module reconstructs the name from the instance TYPE
        // (`$instance_>>=_Future_v`). Naming them after the bare type left the
        // consumer calling a symbol the producer never defined.
        let inst_enc = crate::context::type_name_for_instance(&instance_type);

        // When the field is itself a functor IN the parameter — `F s a`
        // wrapping `Reader s a`, pandoc's `Future` — `fmap` delegates to the
        // inner one, exactly as the Applicative and Monad derivers do. A
        // newtype is representationally identity, so the body needs no
        // wrap/unwrap and the method var's field type is what makes codegen
        // choose the inner implementation. Applying `f` to the field instead
        // (the body below, right for `newtype Id a = Id a`) handed the
        // function the whole Reader action: `fmap (* 2) prog` segfaulted.
        let field_is_functor = match &field_ty {
            Ty::App(_, last) => matches!(last.as_ref(), Ty::Var(v) if *v == type_param),
            Ty::List(elem) => matches!(elem.as_ref(), Ty::Var(v) if *v == type_param),
            _ => false,
        };
        if field_is_functor {
            let fmap_var = self.named_instance_var(
                &format!("$instance_fmap_{inst_enc}"),
                Ty::Fun(
                    Box::new(Ty::Fun(
                        Box::new(Ty::Var(type_param.clone())),
                        Box::new(Ty::Var(type_param.clone())),
                    )),
                    Box::new(Ty::Fun(
                        Box::new(field_ty.clone()),
                        Box::new(field_ty.clone()),
                    )),
                ),
            );
            let f = self.fresh_var("f", Ty::Error);
            let m = self.fresh_var("m", Ty::Error);
            // A `Seq` is a cons list at runtime and has no `fmap` of its own
            // for codegen to choose: the generic `<$>` over one was compiled
            // as an action in the ambient monad, so `fmap f` on pandoc's
            // `Many a` (a newtype over `Seq a`) returned a closure where a
            // list of blocks was expected. Map it as the list it is.
            let field_is_seq = matches!(
                &field_ty,
                Ty::App(head, _) if matches!(
                    head.as_ref(),
                    Ty::Con(c) if matches!(c.name.as_str(), "Seq" | "Data.Sequence.Seq")
                )
            );
            let mapped = if field_is_seq {
                let map_var = Var {
                    name: Symbol::intern("map"),
                    id: VarId::new(0),
                    ty: Ty::Error,
                    checked_ty: Ty::Error,
                };
                core::Expr::App(
                    Box::new(core::Expr::App(
                        Box::new(core::Expr::Var(map_var, span)),
                        Box::new(core::Expr::Var(f.clone(), span)),
                        span,
                    )),
                    Box::new(core::Expr::Var(m.clone(), span)),
                    span,
                )
            } else {
                self.make_fmap(
                    core::Expr::Var(f.clone(), span),
                    core::Expr::Var(m.clone(), span),
                    span,
                )
            };
            let body = core::Expr::Lam(
                f,
                Box::new(core::Expr::Lam(m, Box::new(mapped), span)),
                span,
            );
            let mut methods = FxHashMap::default();
            methods.insert(
                Symbol::intern("fmap"),
                bhc_hir::DefId::new(fmap_var.id.index()),
            );
            let instance = InstanceInfo {
                class: Symbol::intern("Functor"),
                instance_types: vec![instance_type],
                methods,
                superclass_instances: Vec::new(),
                assoc_type_impls: FxHashMap::default(),
                instance_constraints: Vec::new(),
            };
            return Some(DerivedInstance {
                instance,
                bindings: vec![Bind::NonRec(fmap_var, Box::new(body))],
            });
        }

        // fmap f (Con x) = Con (f x)
        let fmap_var = self.named_instance_var(&format!("$instance_fmap_{inst_enc}"), Ty::Error);

        let f_var = self.fresh_var("f", Ty::Error);
        let x_var = self.fresh_value_var("x", newtype_def.name, &newtype_def.params);
        let inner_var = self.fresh_var("inner", Ty::Error);

        let ty_con = TyCon::new(newtype_def.name, Kind::Star);
        let data_con = DataCon {
            name: newtype_def.con.name,
            ty_con: ty_con.clone(),
            tag: 0,
            arity: 1,
        };

        // f inner
        let mapped = core::Expr::App(
            Box::new(core::Expr::Var(f_var.clone(), span)),
            Box::new(core::Expr::Var(inner_var.clone(), span)),
            span,
        );

        // Con (f inner)
        let result = self.apply_constructor(data_con.clone(), vec![mapped], span);

        let alt = Alt {
            con: AltCon::DataCon(data_con),
            binders: vec![inner_var],
            rhs: result,
        };

        let case_expr = self.make_case(core::Expr::Var(x_var.clone(), span), vec![alt], span);
        let inner_lam = core::Expr::Lam(x_var, Box::new(case_expr), span);
        let fmap_body = core::Expr::Lam(f_var, Box::new(inner_lam), span);

        let mut methods = FxHashMap::default();
        methods.insert(
            Symbol::intern("fmap"),
            bhc_hir::DefId::new(fmap_var.id.index()),
        );

        let instance = InstanceInfo {
            class: Symbol::intern("Functor"),
            instance_types: vec![instance_type],
            methods,
            superclass_instances: vec![],
            assoc_type_impls: FxHashMap::default(),
            instance_constraints: vec![],
        };

        Some(DerivedInstance {
            instance,
            bindings: vec![Bind::NonRec(fmap_var, Box::new(fmap_body))],
        })
    }

    /// Derive `Applicative` for a newtype that wraps an Applicative (typically a
    /// monad-transformer stack), à la GeneralizedNewtypeDeriving.
    ///
    /// `pure` and `<*>` delegate to the wrapped type's own instances. Because a
    /// newtype is representationally identity, the underlying `f a` value *is*
    /// the `N a` value, so the bodies need no wrap/unwrap. The method vars are
    /// typed with the underlying field type as their result so codegen's
    /// transformer-stack detection lowers the inner `pure`/`<*>` via the
    /// transformer builtins instead of re-dispatching to this same instance
    /// (which would loop).
    fn derive_applicative_newtype(&mut self, newtype_def: &NewtypeDef) -> Option<DerivedInstance> {
        // A newtype may carry parameters BEFORE the one the class abstracts
        // over: pandoc's `Future s a` wraps `Reader s a`, and `deriving
        // (Functor, Applicative, Monad)` on it means `Future s`. Declining
        // those left the derived instance EMPTY — no `>>=`, no `pure` — so
        // `liftA2 (<>)` in its `Semigroup` instance found no monad to build
        // from and `inlines1` aborted on the `liftA2` runtime stub. The class
        // parameter is the LAST one; only a nullary newtype has nothing.
        let type_param = newtype_def.params.last().cloned()?;
        let span = newtype_def.span;
        let field_ty = self.get_newtype_field_ty(newtype_def)?;
        // Only derive when the field actually wraps the type parameter (`T .. a`);
        // otherwise the field isn't an applicative in `a`.
        if !self.type_contains_param(&field_ty, &type_param) {
            return None;
        }

        // `Monad (Future s)`: the head is the newtype applied to every
        // parameter but the class's own, so the registry keys the instance at
        // the arity the use site resolves at (`Future_v`, not `Future` — which
        // is why the derived methods were invisible to `resolve_method_at_
        // concrete_type` and `liftA2` stayed a stub).
        let instance_type = newtype_def.params[..newtype_def.params.len() - 1]
            .iter()
            .fold(
                Ty::Con(TyCon::new(newtype_def.name, Kind::star_to_star())),
                |acc, p| Ty::App(Box::new(acc), Box::new(Ty::Var(p.clone()))),
            );
        // …and the method symbols carry that head's encoding, because an
        // importing module reconstructs the name from the instance TYPE
        // (`$instance_>>=_Future_v`). Naming them after the bare type left the
        // consumer calling a symbol the producer never defined.
        let inst_enc = crate::context::type_name_for_instance(&instance_type);

        // pure x = pure x  (inner `pure` resolved at the underlying field type)
        let pure_var = self.named_instance_var(
            &format!("$instance_pure_{inst_enc}"),
            Ty::Fun(
                Box::new(Ty::Var(type_param.clone())),
                Box::new(field_ty.clone()),
            ),
        );
        let x_var = self.fresh_value_var("x", newtype_def.name, &newtype_def.params);
        let pure_body = core::Expr::Lam(
            x_var.clone(),
            Box::new(self.make_pure(core::Expr::Var(x_var, span), span)),
            span,
        );

        // f <*> x = f <*> x  (inner `<*>` at the underlying field type)
        let ap_var = self.named_instance_var(
            &format!("$instance_<*>_{inst_enc}"),
            Ty::Fun(
                Box::new(field_ty.clone()),
                Box::new(Ty::Fun(
                    Box::new(field_ty.clone()),
                    Box::new(field_ty.clone()),
                )),
            ),
        );
        let ap_f = self.fresh_var("f", Ty::Error);
        let ap_x = self.fresh_value_var("x", newtype_def.name, &newtype_def.params);
        let ap_apply = self.make_ap(
            core::Expr::Var(ap_f.clone(), span),
            core::Expr::Var(ap_x.clone(), span),
            span,
        );
        let ap_body = core::Expr::Lam(
            ap_f,
            Box::new(core::Expr::Lam(ap_x, Box::new(ap_apply), span)),
            span,
        );

        let mut methods = FxHashMap::default();
        methods.insert(
            Symbol::intern("pure"),
            bhc_hir::DefId::new(pure_var.id.index()),
        );
        methods.insert(
            Symbol::intern("<*>"),
            bhc_hir::DefId::new(ap_var.id.index()),
        );

        let instance = InstanceInfo {
            class: Symbol::intern("Applicative"),
            instance_types: vec![instance_type.clone()],
            methods,
            // Applicative's superclass is Functor, at the same type. Dictionary
            // construction resolves `Functor N` (the newtype's derived Functor
            // instance) for the superclass slot; without this the dict can't be
            // built and `pure`/`<*>` fail to dispatch.
            superclass_instances: vec![instance_type],
            assoc_type_impls: FxHashMap::default(),
            instance_constraints: vec![],
        };

        Some(DerivedInstance {
            instance,
            bindings: vec![
                Bind::NonRec(pure_var, Box::new(pure_body)),
                Bind::NonRec(ap_var, Box::new(ap_body)),
            ],
        })
    }

    /// Derive `Monad` for a newtype that wraps a monad (typically a
    /// monad-transformer stack), à la GeneralizedNewtypeDeriving.
    ///
    /// `return` and `>>=` delegate to the wrapped type's instances. As with
    /// [`derive_applicative_newtype`](Self::derive_applicative_newtype) the
    /// newtype is representationally identity, so `m >>= f` is the underlying
    /// `m >>= f` (the continuation's `N b` result *is* a `T b`). The method
    /// vars carry the underlying field type so codegen lowers the inner
    /// `return`/`>>=` via the transformer builtins.
    fn derive_monad_newtype(&mut self, newtype_def: &NewtypeDef) -> Option<DerivedInstance> {
        // A newtype may carry parameters BEFORE the one the class abstracts
        // over: pandoc's `Future s a` wraps `Reader s a`, and `deriving
        // (Functor, Applicative, Monad)` on it means `Future s`. Declining
        // those left the derived instance EMPTY — no `>>=`, no `pure` — so
        // `liftA2 (<>)` in its `Semigroup` instance found no monad to build
        // from and `inlines1` aborted on the `liftA2` runtime stub. The class
        // parameter is the LAST one; only a nullary newtype has nothing.
        let type_param = newtype_def.params.last().cloned()?;
        let span = newtype_def.span;
        let field_ty = self.get_newtype_field_ty(newtype_def)?;
        if !self.type_contains_param(&field_ty, &type_param) {
            return None;
        }

        // `Monad (Future s)`: the head is the newtype applied to every
        // parameter but the class's own, so the registry keys the instance at
        // the arity the use site resolves at (`Future_v`, not `Future` — which
        // is why the derived methods were invisible to `resolve_method_at_
        // concrete_type` and `liftA2` stayed a stub).
        let instance_type = newtype_def.params[..newtype_def.params.len() - 1]
            .iter()
            .fold(
                Ty::Con(TyCon::new(newtype_def.name, Kind::star_to_star())),
                |acc, p| Ty::App(Box::new(acc), Box::new(Ty::Var(p.clone()))),
            );
        // …and the method symbols carry that head's encoding, because an
        // importing module reconstructs the name from the instance TYPE
        // (`$instance_>>=_Future_v`). Naming them after the bare type left the
        // consumer calling a symbol the producer never defined.
        let inst_enc = crate::context::type_name_for_instance(&instance_type);

        // return x = return x  (inner `return` at the underlying field type)
        let return_var = self.named_instance_var(
            &format!("$instance_return_{inst_enc}"),
            Ty::Fun(
                Box::new(Ty::Var(type_param.clone())),
                Box::new(field_ty.clone()),
            ),
        );
        let rx = self.fresh_value_var("x", newtype_def.name, &newtype_def.params);
        let return_body = core::Expr::Lam(
            rx.clone(),
            Box::new(self.make_pure(core::Expr::Var(rx, span), span)),
            span,
        );

        // m >>= f = m >>= f  (inner `>>=` at the underlying field type; the
        // continuation's `N b` is representationally the field's `T b`).
        let bind_var = self.named_instance_var(
            &format!("$instance_>>=_{inst_enc}"),
            Ty::Fun(
                Box::new(field_ty.clone()),
                Box::new(Ty::Fun(
                    Box::new(Ty::Fun(
                        Box::new(Ty::Var(type_param.clone())),
                        Box::new(field_ty.clone()),
                    )),
                    Box::new(field_ty.clone()),
                )),
            ),
        );
        let bm = self.fresh_var("m", Ty::Error);
        let bf = self.fresh_var("f", Ty::Error);
        let bind_apply = self.make_bind(
            core::Expr::Var(bm.clone(), span),
            core::Expr::Var(bf.clone(), span),
            span,
        );
        let bind_body = core::Expr::Lam(
            bm,
            Box::new(core::Expr::Lam(bf, Box::new(bind_apply), span)),
            span,
        );

        // (>>) :: N a -> N b -> N b  =  \m k -> m >>= \_ -> k
        // The class default for `>>` isn't emitted for a derived instance, so
        // real code using `>>` (statement without binding) otherwise fails to
        // dispatch. Delegate through the same `>>=` the derived `>>=` uses.
        let seq_var = self.named_instance_var(
            &format!("$instance_>>_{inst_enc}"),
            Ty::Fun(
                Box::new(field_ty.clone()),
                Box::new(Ty::Fun(
                    Box::new(field_ty.clone()),
                    Box::new(field_ty.clone()),
                )),
            ),
        );
        let sm = self.fresh_var("m", Ty::Error);
        let sk = self.fresh_var("k", Ty::Error);
        let signore = self.fresh_var("_", Ty::Error);
        let seq_cont = core::Expr::Lam(signore, Box::new(core::Expr::Var(sk.clone(), span)), span);
        let seq_apply = self.make_bind(core::Expr::Var(sm.clone(), span), seq_cont, span);
        let seq_body = core::Expr::Lam(
            sm,
            Box::new(core::Expr::Lam(sk, Box::new(seq_apply), span)),
            span,
        );

        let mut methods = FxHashMap::default();
        methods.insert(
            Symbol::intern("return"),
            bhc_hir::DefId::new(return_var.id.index()),
        );
        methods.insert(
            Symbol::intern(">>="),
            bhc_hir::DefId::new(bind_var.id.index()),
        );
        methods.insert(
            Symbol::intern(">>"),
            bhc_hir::DefId::new(seq_var.id.index()),
        );

        let instance = InstanceInfo {
            class: Symbol::intern("Monad"),
            instance_types: vec![instance_type.clone()],
            methods,
            // Monad's superclass is Applicative, at the same type.
            superclass_instances: vec![instance_type],
            assoc_type_impls: FxHashMap::default(),
            instance_constraints: vec![],
        };

        Some(DerivedInstance {
            instance,
            bindings: vec![
                Bind::NonRec(return_var, Box::new(return_body)),
                Bind::NonRec(bind_var, Box::new(bind_body)),
                Bind::NonRec(seq_var, Box::new(seq_body)),
            ],
        })
    }

    // =========================================================================
    // Foldable derivation
    // =========================================================================

    /// Derive Foldable for a data type.
    fn derive_foldable_data(&mut self, data_def: &DataDef) -> Option<DerivedInstance> {
        if data_def.params.len() != 1 {
            return None;
        }

        let span = data_def.span;
        let type_param = &data_def.params[0];

        let instance_type = Ty::Con(TyCon::new(data_def.name, Kind::star_to_star()));

        // Generate foldr method
        let foldr_var = self.fresh_var(
            &format!("$derived_foldr_{}", data_def.name.as_str()),
            Ty::Error,
        );
        let foldr_body = self.generate_foldr_body(data_def, type_param, &foldr_var, span);

        let mut methods = FxHashMap::default();
        methods.insert(
            Symbol::intern("foldr"),
            bhc_hir::DefId::new(foldr_var.id.index()),
        );

        let instance = InstanceInfo {
            class: Symbol::intern("Foldable"),
            instance_types: vec![instance_type],
            methods,
            superclass_instances: vec![],
            assoc_type_impls: FxHashMap::default(),
            instance_constraints: vec![],
        };

        Some(DerivedInstance {
            instance,
            // Recursive: a field of the type itself folds through `foldr_var`.
            bindings: vec![Bind::Rec(vec![(foldr_var, Box::new(foldr_body))])],
        })
    }

    /// Generate the body of foldr for a data type.
    ///
    /// foldr f z x = case x of
    ///   Con1 a1 a2 ... -> fold a1 (fold a2 (... z))  -- fields holding the parameter
    ///   Con2 -> z  -- no type param fields
    ///
    /// See [`Self::fold_foldable_field`] for how one field is folded.
    fn generate_foldr_body(
        &mut self,
        data_def: &DataDef,
        type_param: &TyVar,
        self_foldr: &Var,
        span: Span,
    ) -> core::Expr {
        let f_var = self.fresh_var("f", Ty::Error);
        let z_var = self.fresh_var("z", Ty::Error);
        let x_var = self.fresh_value_var("x", data_def.name, &data_def.params);
        let ty_con = TyCon::new(data_def.name, Kind::Star);

        let alts: Vec<Alt> = data_def
            .cons
            .iter()
            .enumerate()
            .map(|(tag, con)| {
                let field_types = match &con.fields {
                    ConFields::Positional(fields) => fields.clone(),
                    ConFields::Named(fields) => fields.iter().map(|f| f.ty.clone()).collect(),
                };

                let binders: Vec<Var> = field_types
                    .iter()
                    .enumerate()
                    .map(|(i, _)| self.fresh_var(&format!("a{i}"), Ty::Error))
                    .collect();

                // Fold the fields that hold the parameter, right to left.
                let mut result = core::Expr::Var(z_var.clone(), span);
                for (i, field_ty) in field_types.iter().enumerate().rev() {
                    if !self.type_contains_param(field_ty, type_param) {
                        continue;
                    }
                    result = self.fold_foldable_field(
                        field_ty,
                        core::Expr::Var(binders[i].clone(), span),
                        result,
                        type_param,
                        data_def.name,
                        &f_var,
                        self_foldr,
                        span,
                    );
                }

                let data_con = DataCon {
                    name: con.name,
                    ty_con: ty_con.clone(),
                    tag: tag as u32,
                    arity: field_types.len() as u32,
                };

                Alt {
                    con: AltCon::DataCon(data_con),
                    binders,
                    rhs: result,
                }
            })
            .collect();

        let case_expr = self.make_case(core::Expr::Var(x_var.clone(), span), alts, span);
        let lam1 = core::Expr::Lam(x_var, Box::new(case_expr), span);
        let lam2 = core::Expr::Lam(z_var, Box::new(lam1), span);
        core::Expr::Lam(f_var, Box::new(lam2), span)
    }

    /// Fold one field of a derived `foldr` into `acc`, by the field's type:
    /// the parameter itself is `f x acc`, this type (`Tree a`) is the
    /// derived `foldr` applied recursively, and a container around either
    /// (`[Rose a]`) is `foldr (\\y acc' -> <fold y into acc'>) acc x`.
    /// Applying `f` to every field handed it whole subtrees (#63).
    #[allow(clippy::too_many_arguments)]
    fn fold_foldable_field(
        &mut self,
        field_ty: &Ty,
        x: core::Expr,
        acc: core::Expr,
        type_param: &TyVar,
        self_name: Symbol,
        f_var: &Var,
        self_foldr: &Var,
        span: Span,
    ) -> core::Expr {
        let app2 = |g: core::Expr, a: core::Expr, b: core::Expr| {
            core::Expr::App(
                Box::new(core::Expr::App(Box::new(g), Box::new(a), span)),
                Box::new(b),
                span,
            )
        };
        let f_ref = core::Expr::Var(f_var.clone(), span);
        if matches!(field_ty, Ty::Var(v) if v == type_param) {
            return app2(f_ref, x, acc);
        }
        let mut head = field_ty;
        while let Ty::App(h, _) = head {
            head = h;
        }
        if matches!(head, Ty::Con(c) if c.name == self_name) {
            let call = app2(core::Expr::Var(self_foldr.clone(), span), f_ref, acc);
            return core::Expr::App(Box::new(call), Box::new(x), span);
        }
        let inner = match field_ty {
            Ty::List(elem) => Some(elem.as_ref().clone()),
            Ty::App(_, last) => Some(last.as_ref().clone()),
            _ => None,
        };
        let step = match inner {
            Some(inner) if self.type_contains_param(&inner, type_param) => {
                let y = self.fresh_var("y", inner.clone());
                let acc_var = self.fresh_var("acc", Ty::Error);
                let body = self.fold_foldable_field(
                    &inner,
                    core::Expr::Var(y.clone(), span),
                    core::Expr::Var(acc_var.clone(), span),
                    type_param,
                    self_name,
                    f_var,
                    self_foldr,
                    span,
                );
                core::Expr::Lam(
                    y,
                    Box::new(core::Expr::Lam(acc_var, Box::new(body), span)),
                    span,
                )
            }
            // A shape this does not know: `foldr f`, as before.
            _ => f_ref,
        };
        let foldr_var = Var {
            name: Symbol::intern("foldr"),
            id: VarId::new(0),
            ty: Ty::Error,
            checked_ty: Ty::Error,
        };
        let call = app2(core::Expr::Var(foldr_var, span), step, acc);
        core::Expr::App(Box::new(call), Box::new(x), span)
    }

    /// Derive Foldable for a newtype.
    fn derive_foldable_newtype(&mut self, newtype_def: &NewtypeDef) -> Option<DerivedInstance> {
        if newtype_def.params.len() != 1 {
            return None;
        }

        let span = newtype_def.span;
        let type_param = &newtype_def.params[0];

        let field_ty = self.get_newtype_field_ty(newtype_def)?;
        if !self.type_contains_param(&field_ty, type_param) {
            return None;
        }

        // `Monad (Future s)`: the head is the newtype applied to every
        // parameter but the class's own, so the registry keys the instance at
        // the arity the use site resolves at (`Future_v`, not `Future` — which
        // is why the derived methods were invisible to `resolve_method_at_
        // concrete_type` and `liftA2` stayed a stub).
        let instance_type = newtype_def.params[..newtype_def.params.len() - 1]
            .iter()
            .fold(
                Ty::Con(TyCon::new(newtype_def.name, Kind::star_to_star())),
                |acc, p| Ty::App(Box::new(acc), Box::new(Ty::Var(p.clone()))),
            );

        // foldr f z (Con x) = f x z
        let foldr_var = self.fresh_var(
            &format!("$derived_foldr_{}", newtype_def.name.as_str()),
            Ty::Error,
        );

        let f_var = self.fresh_var("f", Ty::Error);
        let z_var = self.fresh_var("z", Ty::Error);
        let x_var = self.fresh_value_var("x", newtype_def.name, &newtype_def.params);
        let inner_var = self.fresh_var("inner", Ty::Error);

        let ty_con = TyCon::new(newtype_def.name, Kind::Star);
        let data_con = DataCon {
            name: newtype_def.con.name,
            ty_con,
            tag: 0,
            arity: 1,
        };

        // The field folded into `z` by its type: `f inner z` when it is the
        // parameter, `foldr f z inner` through a container of it
        // (`newtype Many a = Many (Seq a)`), which applying `f` to the whole
        // field got wrong (#66).
        let result = self.fold_foldable_field(
            &field_ty,
            core::Expr::Var(inner_var.clone(), span),
            core::Expr::Var(z_var.clone(), span),
            type_param,
            newtype_def.name,
            &f_var,
            &foldr_var,
            span,
        );

        let alt = Alt {
            con: AltCon::DataCon(data_con),
            binders: vec![inner_var],
            rhs: result,
        };

        let case_expr = self.make_case(core::Expr::Var(x_var.clone(), span), vec![alt], span);
        let lam1 = core::Expr::Lam(x_var, Box::new(case_expr), span);
        let lam2 = core::Expr::Lam(z_var, Box::new(lam1), span);
        let foldr_body = core::Expr::Lam(f_var, Box::new(lam2), span);

        let mut methods = FxHashMap::default();
        methods.insert(
            Symbol::intern("foldr"),
            bhc_hir::DefId::new(foldr_var.id.index()),
        );

        let instance = InstanceInfo {
            class: Symbol::intern("Foldable"),
            instance_types: vec![instance_type],
            methods,
            superclass_instances: vec![],
            assoc_type_impls: FxHashMap::default(),
            instance_constraints: vec![],
        };

        Some(DerivedInstance {
            instance,
            // Recursive when the field mentions the newtype itself.
            bindings: vec![Bind::Rec(vec![(foldr_var, Box::new(foldr_body))])],
        })
    }

    // =========================================================================
    // Traversable derivation
    // =========================================================================

    /// Derive Traversable for a data type.
    fn derive_traversable_data(&mut self, data_def: &DataDef) -> Option<DerivedInstance> {
        if data_def.params.len() != 1 {
            return None;
        }

        let span = data_def.span;
        let type_param = &data_def.params[0];

        let instance_type = Ty::Con(TyCon::new(data_def.name, Kind::star_to_star()));

        // Generate traverse method
        let traverse_var = self.fresh_var(
            &format!("$derived_traverse_{}", data_def.name.as_str()),
            Ty::Error,
        );
        let traverse_body = self.generate_traverse_body(data_def, type_param, span);

        let mut methods = FxHashMap::default();
        methods.insert(
            Symbol::intern("traverse"),
            bhc_hir::DefId::new(traverse_var.id.index()),
        );

        let instance = InstanceInfo {
            class: Symbol::intern("Traversable"),
            instance_types: vec![instance_type],
            methods,
            superclass_instances: vec![],
            assoc_type_impls: FxHashMap::default(),
            instance_constraints: vec![],
        };

        Some(DerivedInstance {
            instance,
            bindings: vec![Bind::NonRec(traverse_var, Box::new(traverse_body))],
        })
    }

    /// Generate the body of traverse for a data type.
    ///
    /// traverse f x = case x of
    ///   Con1 a1 a2 ... -> Con1 <$> f a1 <*> f a2 <*> ...
    ///   Con2 b1 -> pure (Con2 b1)  -- no type param fields
    fn generate_traverse_body(
        &mut self,
        data_def: &DataDef,
        type_param: &TyVar,
        span: Span,
    ) -> core::Expr {
        let f_var = self.fresh_var("f", Ty::Error);
        let x_var = self.fresh_value_var("x", data_def.name, &data_def.params);
        let ty_con = TyCon::new(data_def.name, Kind::Star);

        let alts: Vec<Alt> = data_def
            .cons
            .iter()
            .enumerate()
            .map(|(tag, con)| {
                let field_types = match &con.fields {
                    ConFields::Positional(fields) => fields.clone(),
                    ConFields::Named(fields) => fields.iter().map(|f| f.ty.clone()).collect(),
                };

                let binders: Vec<Var> = field_types
                    .iter()
                    .enumerate()
                    .map(|(i, _)| self.fresh_var(&format!("a{i}"), Ty::Error))
                    .collect();

                let data_con = DataCon {
                    name: con.name,
                    ty_con: ty_con.clone(),
                    tag: tag as u32,
                    arity: field_types.len() as u32,
                };

                // Check if any field contains the type parameter
                let has_param_fields = field_types
                    .iter()
                    .any(|ty| self.type_contains_param(ty, type_param));

                let rhs = if has_param_fields {
                    // Build: Con <$> f a1 <*> f a2 <*> pure a3 ...
                    self.build_traversal(
                        data_con.clone(),
                        &binders,
                        &field_types,
                        type_param,
                        &f_var,
                        span,
                    )
                } else {
                    // pure (Con a1 a2 ...)
                    let con_app = self.apply_constructor(
                        data_con.clone(),
                        binders
                            .iter()
                            .map(|v| core::Expr::Var(v.clone(), span))
                            .collect(),
                        span,
                    );
                    self.make_pure(con_app, span)
                };

                Alt {
                    con: AltCon::DataCon(data_con),
                    binders,
                    rhs,
                }
            })
            .collect();

        let case_expr = self.make_case(core::Expr::Var(x_var.clone(), span), alts, span);
        let inner = core::Expr::Lam(x_var, Box::new(case_expr), span);
        core::Expr::Lam(f_var, Box::new(inner), span)
    }

    /// Build the traversal expression for a constructor.
    ///
    /// Instead of `pure Con <*> f a0 <*> f a1` (which requires partial application
    /// of multi-field constructors — incompatible with BHC's flat calling convention),
    /// we generate: `let r0 = f a0 in let r1 = f a1 in pure (Con r0 r1 a2)`
    /// where `r_i` are fresh vars for param fields and `a_i` are originals for non-param fields.
    fn build_traversal(
        &mut self,
        data_con: DataCon,
        binders: &[Var],
        field_types: &[Ty],
        type_param: &TyVar,
        f_var: &Var,
        span: Span,
    ) -> core::Expr {
        if binders.is_empty() {
            return self.make_pure(self.make_constructor(data_con, span), span);
        }

        // For each param field, create a fresh result variable bound to `f(a_i)`.
        // Non-param fields use the original binder directly.
        let mut result_vars: Vec<(Option<Var>, &Var)> = Vec::new();
        for (i, (field_var, field_ty)) in binders.iter().zip(field_types.iter()).enumerate() {
            if self.type_contains_param(field_ty, type_param) {
                let r_var = self.fresh_var(&format!("r{i}"), Ty::Error);
                result_vars.push((Some(r_var), field_var));
            } else {
                result_vars.push((None, field_var));
            }
        }

        // Build fully-saturated constructor application:
        // Con r0 r1 a2  (r_i for param fields, a_i for non-param fields)
        let con_args: Vec<core::Expr> = result_vars
            .iter()
            .map(|(opt_r, fv)| {
                let var = opt_r.as_ref().unwrap_or(fv);
                core::Expr::Var((*var).clone(), span)
            })
            .collect();
        let fully_applied = self.apply_constructor(data_con, con_args, span);
        let mut body = self.make_pure(fully_applied, span);

        // Wrap with let-bindings in reverse order: let r_i = f a_i in ...
        // Under the closure IO model (spec/BHC-BRIEF-0005) `f a_i` is an
        // action, not its result, so sequence instead: `f a_i >>= \r_i -> …`.
        let sequence = crate::expr::io_closure_mode();
        for (opt_r, field_var) in result_vars.iter().rev() {
            if let Some(r) = opt_r {
                let f_applied = core::Expr::App(
                    Box::new(core::Expr::Var(f_var.clone(), span)),
                    Box::new(core::Expr::Var((*field_var).clone(), span)),
                    span,
                );
                if sequence {
                    let bind = core::Expr::Var(
                        Var::new(Symbol::intern(">>="), VarId::new(0), Ty::Error),
                        span,
                    );
                    body = core::Expr::App(
                        Box::new(core::Expr::App(Box::new(bind), Box::new(f_applied), span)),
                        Box::new(core::Expr::Lam(r.clone(), Box::new(body), span)),
                        span,
                    );
                    continue;
                }
                body = core::Expr::Let(
                    Box::new(Bind::NonRec(r.clone(), Box::new(f_applied))),
                    Box::new(body),
                    span,
                );
            }
        }
        body
    }

    /// Derive Traversable for a newtype.
    fn derive_traversable_newtype(&mut self, newtype_def: &NewtypeDef) -> Option<DerivedInstance> {
        if newtype_def.params.len() != 1 {
            return None;
        }

        let span = newtype_def.span;
        let type_param = &newtype_def.params[0];

        let field_ty = self.get_newtype_field_ty(newtype_def)?;
        if !self.type_contains_param(&field_ty, type_param) {
            return None;
        }

        // `Monad (Future s)`: the head is the newtype applied to every
        // parameter but the class's own, so the registry keys the instance at
        // the arity the use site resolves at (`Future_v`, not `Future` — which
        // is why the derived methods were invisible to `resolve_method_at_
        // concrete_type` and `liftA2` stayed a stub).
        let instance_type = newtype_def.params[..newtype_def.params.len() - 1]
            .iter()
            .fold(
                Ty::Con(TyCon::new(newtype_def.name, Kind::star_to_star())),
                |acc, p| Ty::App(Box::new(acc), Box::new(Ty::Var(p.clone()))),
            );

        // traverse f (Con x) = Con <$> f x
        let traverse_var = self.fresh_var(
            &format!("$derived_traverse_{}", newtype_def.name.as_str()),
            Ty::Error,
        );

        let f_var = self.fresh_var("f", Ty::Error);
        let x_var = self.fresh_value_var("x", newtype_def.name, &newtype_def.params);
        let inner_var = self.fresh_var("inner", Ty::Error);

        let ty_con = TyCon::new(newtype_def.name, Kind::Star);
        let data_con = DataCon {
            name: newtype_def.con.name,
            ty_con,
            tag: 0,
            arity: 1,
        };

        // f inner
        let f_applied = core::Expr::App(
            Box::new(core::Expr::Var(f_var.clone(), span)),
            Box::new(core::Expr::Var(inner_var.clone(), span)),
            span,
        );

        // Con <$> f inner
        let con_expr = self.make_constructor(data_con.clone(), span);
        let result = self.make_fmap(con_expr, f_applied, span);

        let alt = Alt {
            con: AltCon::DataCon(data_con),
            binders: vec![inner_var],
            rhs: result,
        };

        let case_expr = self.make_case(core::Expr::Var(x_var.clone(), span), vec![alt], span);
        let inner_lam = core::Expr::Lam(x_var, Box::new(case_expr), span);
        let traverse_body = core::Expr::Lam(f_var, Box::new(inner_lam), span);

        let mut methods = FxHashMap::default();
        methods.insert(
            Symbol::intern("traverse"),
            bhc_hir::DefId::new(traverse_var.id.index()),
        );

        let instance = InstanceInfo {
            class: Symbol::intern("Traversable"),
            instance_types: vec![instance_type],
            methods,
            superclass_instances: vec![],
            assoc_type_impls: FxHashMap::default(),
            instance_constraints: vec![],
        };

        Some(DerivedInstance {
            instance,
            bindings: vec![Bind::NonRec(traverse_var, Box::new(traverse_body))],
        })
    }

    // =========================================================================
    // Helpers
    // =========================================================================

    /// Build the instance type from a type name and parameters.
    fn build_instance_type(&self, name: Symbol, params: &[TyVar]) -> Ty {
        let base = Ty::Con(TyCon::new(name, Kind::Star));
        if params.is_empty() {
            base
        } else {
            params.iter().fold(base, |acc, param| {
                Ty::App(Box::new(acc), Box::new(Ty::Var(param.clone())))
            })
        }
    }

    /// Make a Bool literal.
    fn make_bool(&self, value: bool, span: Span) -> core::Expr {
        let bool_con = TyCon::new(Symbol::intern("Bool"), Kind::Star);
        let data_con = DataCon {
            name: Symbol::intern(if value { "True" } else { "False" }),
            ty_con: bool_con.clone(),
            tag: u32::from(value),
            arity: 0,
        };
        let var = Var {
            name: data_con.name,
            id: VarId::new(0),
            ty: Ty::Con(bool_con),
            checked_ty: Ty::Error,
        };
        core::Expr::Var(var, span)
    }

    /// Make an Ordering value.
    fn make_ordering(&self, ordering: &str, span: Span) -> core::Expr {
        let ordering_con = TyCon::new(Symbol::intern("Ordering"), Kind::Star);
        let (tag, name) = match ordering {
            "LT" => (0, "LT"),
            "EQ" => (1, "EQ"),
            "GT" => (2, "GT"),
            _ => (1, "EQ"),
        };
        let data_con = DataCon {
            name: Symbol::intern(name),
            ty_con: ordering_con.clone(),
            tag,
            arity: 0,
        };
        let var = Var {
            name: data_con.name,
            id: VarId::new(0),
            ty: Ty::Con(ordering_con),
            checked_ty: Ty::Error,
        };
        core::Expr::Var(var, span)
    }

    /// Make a String literal.
    fn make_string(&self, s: &str, span: Span) -> core::Expr {
        let string_ty = Ty::Con(TyCon::new(Symbol::intern("String"), Kind::Star));
        core::Expr::Lit(core::Literal::String(Symbol::intern(s)), string_ty, span)
    }

    /// Make an Int literal.
    fn make_int(&self, n: i64, span: Span) -> core::Expr {
        let int_ty = Ty::Con(TyCon::new(Symbol::intern("Int"), Kind::Star));
        core::Expr::Lit(core::Literal::Int(n), int_ty, span)
    }

    /// Make a constructor expression (no arguments).
    fn make_constructor(&self, data_con: DataCon, span: Span) -> core::Expr {
        let var = Var {
            name: data_con.name,
            id: VarId::new(data_con.tag as usize),
            ty: Ty::Con(data_con.ty_con.clone()),
            checked_ty: Ty::Error,
        };
        core::Expr::Var(var, span)
    }

    /// Apply a constructor to arguments.
    fn apply_constructor(
        &self,
        data_con: DataCon,
        args: Vec<core::Expr>,
        span: Span,
    ) -> core::Expr {
        let mut result = self.make_constructor(data_con, span);
        for arg in args {
            result = core::Expr::App(Box::new(result), Box::new(arg), span);
        }
        result
    }

    /// Make an error call.
    fn make_error(&self, msg: &str, span: Span) -> core::Expr {
        let error_var = Var {
            name: Symbol::intern("error"),
            id: VarId::new(0),
            ty: Ty::Error,
            checked_ty: Ty::Error,
        };
        let msg_expr = self.make_string(msg, span);
        core::Expr::App(
            Box::new(core::Expr::Var(error_var, span)),
            Box::new(msg_expr),
            span,
        )
    }

    /// Check if a type contains a type variable.
    fn type_contains_param(&self, ty: &Ty, param: &TyVar) -> bool {
        match ty {
            Ty::Var(v) => v.id == param.id,
            Ty::Con(_) => false,
            Ty::App(f, a) => {
                self.type_contains_param(f, param) || self.type_contains_param(a, param)
            }
            Ty::Fun(a, r) => {
                self.type_contains_param(a, param) || self.type_contains_param(r, param)
            }
            Ty::Tuple(ts) => ts.iter().any(|t| self.type_contains_param(t, param)),
            Ty::List(e) => self.type_contains_param(e, param),
            Ty::Forall(_, inner) => self.type_contains_param(inner, param),
            Ty::Prim(_) => false,
            Ty::Nat(_) => false,
            Ty::TyList(list) => self.tylist_contains_param(list, param),
            Ty::Error => false,
        }
    }

    /// Check if a `TyList` contains a type variable.
    fn tylist_contains_param(&self, list: &bhc_types::TyList, param: &TyVar) -> bool {
        use bhc_types::TyList;
        match list {
            TyList::Nil => false,
            TyList::Cons(head, tail) => {
                self.type_contains_param(head, param) || self.tylist_contains_param(tail, param)
            }
            TyList::Var(v) => v.id == param.id,
            TyList::Append(xs, ys) => {
                self.tylist_contains_param(xs, param) || self.tylist_contains_param(ys, param)
            }
        }
    }

    /// Get the wrapped type from a newtype's constructor.
    fn get_newtype_field_ty(&self, newtype_def: &NewtypeDef) -> Option<Ty> {
        match &newtype_def.con.fields {
            ConFields::Positional(fields) if fields.len() == 1 => Some(fields[0].clone()),
            ConFields::Named(fields) if fields.len() == 1 => Some(fields[0].ty.clone()),
            _ => None,
        }
    }

    /// Make a `pure x` expression.
    fn make_pure(&self, x: core::Expr, span: Span) -> core::Expr {
        let pure_var = Var {
            name: Symbol::intern("pure"),
            id: VarId::new(0),
            ty: Ty::Error,
            checked_ty: Ty::Error,
        };
        core::Expr::App(Box::new(core::Expr::Var(pure_var, span)), Box::new(x), span)
    }

    /// Make a `f <*> x` expression.
    // WIP lowering: applicative-style deriving helper not yet used.
    #[allow(dead_code)]
    fn make_ap(&self, f: core::Expr, x: core::Expr, span: Span) -> core::Expr {
        let ap_var = Var {
            name: Symbol::intern("<*>"),
            id: VarId::new(0),
            ty: Ty::Error,
            checked_ty: Ty::Error,
        };
        core::Expr::App(
            Box::new(core::Expr::App(
                Box::new(core::Expr::Var(ap_var, span)),
                Box::new(f),
                span,
            )),
            Box::new(x),
            span,
        )
    }

    /// Make a `m >>= f` expression.
    fn make_bind(&self, m: core::Expr, f: core::Expr, span: Span) -> core::Expr {
        let bind_var = Var {
            name: Symbol::intern(">>="),
            id: VarId::new(0),
            ty: Ty::Error,
            checked_ty: Ty::Error,
        };
        core::Expr::App(
            Box::new(core::Expr::App(
                Box::new(core::Expr::Var(bind_var, span)),
                Box::new(m),
                span,
            )),
            Box::new(f),
            span,
        )
    }

    /// Make a `f <$> x` expression (fmap f x).
    fn make_fmap(&self, f: core::Expr, x: core::Expr, span: Span) -> core::Expr {
        let fmap_var = Var {
            name: Symbol::intern("<$>"),
            id: VarId::new(0),
            ty: Ty::Error,
            checked_ty: Ty::Error,
        };
        core::Expr::App(
            Box::new(core::Expr::App(
                Box::new(core::Expr::Var(fmap_var, span)),
                Box::new(f),
                span,
            )),
            Box::new(x),
            span,
        )
    }
}

impl Default for DerivingContext {
    fn default() -> Self {
        Self::new()
    }
}

/// `ty` with each occurrence of the `i`-th of `params` replaced by the marker
/// constructor `$targ<i>` (see `DerivingContext::show_targs`).
fn mark_type_params(ty: &Ty, params: &[TyVar]) -> Ty {
    match ty {
        Ty::Var(v) => match params.iter().position(|p| p.id == v.id) {
            Some(i) => Ty::Con(TyCon::new(Symbol::intern(&format!("$targ{i}")), Kind::Star)),
            None => ty.clone(),
        },
        Ty::App(f, a) => Ty::App(
            Box::new(mark_type_params(f, params)),
            Box::new(mark_type_params(a, params)),
        ),
        Ty::Fun(a, b) => Ty::Fun(
            Box::new(mark_type_params(a, params)),
            Box::new(mark_type_params(b, params)),
        ),
        Ty::List(a) => Ty::List(Box::new(mark_type_params(a, params))),
        Ty::Tuple(ts) => Ty::Tuple(ts.iter().map(|t| mark_type_params(t, params)).collect()),
        _ => ty.clone(),
    }
}

/// Whether `ty` mentions a `$targ<i>` marker.
fn mentions_type_param_marker(ty: &Ty) -> bool {
    match ty {
        Ty::Con(c) => c.name.as_str().starts_with("$targ"),
        Ty::App(f, a) | Ty::Fun(f, a) => {
            mentions_type_param_marker(f) || mentions_type_param_marker(a)
        }
        Ty::List(a) => mentions_type_param_marker(a),
        Ty::Tuple(ts) => ts.iter().any(mentions_type_param_marker),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_derive_eq_simple_enum() {
        let mut ctx = DerivingContext::new();

        // data Color = Red | Green | Blue deriving Eq
        let data_def = DataDef {
            id: bhc_hir::DefId::new(1),
            name: Symbol::intern("Color"),
            params: vec![],
            cons: vec![
                bhc_hir::ConDef {
                    id: bhc_hir::DefId::new(2),
                    name: Symbol::intern("Red"),
                    fields: ConFields::Positional(vec![]),
                    infix: false,
                    gadt_return_ty: None,
                    existential_vars: vec![],
                    existential_context: vec![],
                    span: Span::default(),
                },
                bhc_hir::ConDef {
                    id: bhc_hir::DefId::new(3),
                    name: Symbol::intern("Green"),
                    fields: ConFields::Positional(vec![]),
                    infix: false,
                    gadt_return_ty: None,
                    existential_vars: vec![],
                    existential_context: vec![],
                    span: Span::default(),
                },
                bhc_hir::ConDef {
                    id: bhc_hir::DefId::new(4),
                    name: Symbol::intern("Blue"),
                    fields: ConFields::Positional(vec![]),
                    infix: false,
                    gadt_return_ty: None,
                    existential_vars: vec![],
                    existential_context: vec![],
                    span: Span::default(),
                },
            ],
            is_gadt: false,
            deriving: vec![bhc_hir::DerivingClause {
                strategy: bhc_hir::DerivingStrategy::Default,
                class: Symbol::intern("Eq"),
                args: vec![],
            }],
            span: Span::default(),
        };

        let result = ctx.derive_eq_data(&data_def);
        assert!(result.is_some());

        let derived = result.unwrap();
        assert_eq!(derived.instance.class.as_str(), "Eq");
        assert!(!derived.bindings.is_empty());
    }

    #[test]
    fn test_derive_eq_with_fields() {
        let mut ctx = DerivingContext::new();

        // data Point = Point Int Int deriving Eq
        let data_def = DataDef {
            id: bhc_hir::DefId::new(1),
            name: Symbol::intern("Point"),
            params: vec![],
            cons: vec![bhc_hir::ConDef {
                id: bhc_hir::DefId::new(2),
                name: Symbol::intern("Point"),
                fields: ConFields::Positional(vec![
                    Ty::Con(TyCon::new(Symbol::intern("Int"), Kind::Star)),
                    Ty::Con(TyCon::new(Symbol::intern("Int"), Kind::Star)),
                ]),
                infix: false,
                gadt_return_ty: None,
                existential_vars: vec![],
                existential_context: vec![],
                span: Span::default(),
            }],
            is_gadt: false,
            deriving: vec![bhc_hir::DerivingClause {
                strategy: bhc_hir::DerivingStrategy::Default,
                class: Symbol::intern("Eq"),
                args: vec![],
            }],
            span: Span::default(),
        };

        let result = ctx.derive_eq_data(&data_def);
        assert!(result.is_some());

        let derived = result.unwrap();
        assert_eq!(derived.instance.class.as_str(), "Eq");
        assert!(!derived.bindings.is_empty());
    }

    #[test]
    fn test_derive_ord_enum() {
        let mut ctx = DerivingContext::new();

        // data Order = First | Second | Third deriving Ord
        let data_def = DataDef {
            id: bhc_hir::DefId::new(1),
            name: Symbol::intern("Order"),
            params: vec![],
            cons: vec![
                bhc_hir::ConDef {
                    id: bhc_hir::DefId::new(2),
                    name: Symbol::intern("First"),
                    fields: ConFields::Positional(vec![]),
                    infix: false,
                    gadt_return_ty: None,
                    existential_vars: vec![],
                    existential_context: vec![],
                    span: Span::default(),
                },
                bhc_hir::ConDef {
                    id: bhc_hir::DefId::new(3),
                    name: Symbol::intern("Second"),
                    fields: ConFields::Positional(vec![]),
                    infix: false,
                    gadt_return_ty: None,
                    existential_vars: vec![],
                    existential_context: vec![],
                    span: Span::default(),
                },
                bhc_hir::ConDef {
                    id: bhc_hir::DefId::new(4),
                    name: Symbol::intern("Third"),
                    fields: ConFields::Positional(vec![]),
                    infix: false,
                    gadt_return_ty: None,
                    existential_vars: vec![],
                    existential_context: vec![],
                    span: Span::default(),
                },
            ],
            is_gadt: false,
            deriving: vec![bhc_hir::DerivingClause {
                strategy: bhc_hir::DerivingStrategy::Default,
                class: Symbol::intern("Ord"),
                args: vec![],
            }],
            span: Span::default(),
        };

        let result = ctx.derive_ord_data(&data_def);
        assert!(result.is_some());

        let derived = result.unwrap();
        assert_eq!(derived.instance.class.as_str(), "Ord");
        assert!(!derived.bindings.is_empty());
    }

    #[test]
    fn test_derive_show_enum() {
        let mut ctx = DerivingContext::new();

        // data Color = Red | Green deriving Show
        let data_def = DataDef {
            id: bhc_hir::DefId::new(1),
            name: Symbol::intern("Color"),
            params: vec![],
            cons: vec![
                bhc_hir::ConDef {
                    id: bhc_hir::DefId::new(2),
                    name: Symbol::intern("Red"),
                    fields: ConFields::Positional(vec![]),
                    infix: false,
                    gadt_return_ty: None,
                    existential_vars: vec![],
                    existential_context: vec![],
                    span: Span::default(),
                },
                bhc_hir::ConDef {
                    id: bhc_hir::DefId::new(3),
                    name: Symbol::intern("Green"),
                    fields: ConFields::Positional(vec![]),
                    infix: false,
                    gadt_return_ty: None,
                    existential_vars: vec![],
                    existential_context: vec![],
                    span: Span::default(),
                },
            ],
            is_gadt: false,
            deriving: vec![bhc_hir::DerivingClause {
                strategy: bhc_hir::DerivingStrategy::Default,
                class: Symbol::intern("Show"),
                args: vec![],
            }],
            span: Span::default(),
        };

        let result = ctx.derive_show_data(&data_def);
        assert!(result.is_some());

        let derived = result.unwrap();
        assert_eq!(derived.instance.class.as_str(), "Show");
        assert!(!derived.bindings.is_empty());
    }

    #[test]
    fn test_derive_enum_simple() {
        let mut ctx = DerivingContext::new();

        // data Color = Red | Green | Blue deriving Enum
        let data_def = DataDef {
            id: bhc_hir::DefId::new(1),
            name: Symbol::intern("Color"),
            params: vec![],
            cons: vec![
                bhc_hir::ConDef {
                    id: bhc_hir::DefId::new(2),
                    name: Symbol::intern("Red"),
                    fields: ConFields::Positional(vec![]),
                    infix: false,
                    gadt_return_ty: None,
                    existential_vars: vec![],
                    existential_context: vec![],
                    span: Span::default(),
                },
                bhc_hir::ConDef {
                    id: bhc_hir::DefId::new(3),
                    name: Symbol::intern("Green"),
                    fields: ConFields::Positional(vec![]),
                    infix: false,
                    gadt_return_ty: None,
                    existential_vars: vec![],
                    existential_context: vec![],
                    span: Span::default(),
                },
                bhc_hir::ConDef {
                    id: bhc_hir::DefId::new(4),
                    name: Symbol::intern("Blue"),
                    fields: ConFields::Positional(vec![]),
                    infix: false,
                    gadt_return_ty: None,
                    existential_vars: vec![],
                    existential_context: vec![],
                    span: Span::default(),
                },
            ],
            is_gadt: false,
            deriving: vec![bhc_hir::DerivingClause {
                strategy: bhc_hir::DerivingStrategy::Default,
                class: Symbol::intern("Enum"),
                args: vec![],
            }],
            span: Span::default(),
        };

        let result = ctx.derive_enum_data(&data_def);
        assert!(result.is_some());

        let derived = result.unwrap();
        assert_eq!(derived.instance.class.as_str(), "Enum");
        // Should have fromEnum and toEnum
        assert!(derived
            .instance
            .methods
            .contains_key(&Symbol::intern("fromEnum")));
        assert!(derived
            .instance
            .methods
            .contains_key(&Symbol::intern("toEnum")));
        assert_eq!(derived.bindings.len(), 2);
    }

    #[test]
    fn test_derive_enum_fails_with_fields() {
        let mut ctx = DerivingContext::new();

        // data Maybe a = Nothing | Just a  -- should NOT derive Enum
        let data_def = DataDef {
            id: bhc_hir::DefId::new(1),
            name: Symbol::intern("Maybe"),
            params: vec![TyVar::new(0, Kind::Star)],
            cons: vec![
                bhc_hir::ConDef {
                    id: bhc_hir::DefId::new(2),
                    name: Symbol::intern("Nothing"),
                    fields: ConFields::Positional(vec![]),
                    infix: false,
                    gadt_return_ty: None,
                    existential_vars: vec![],
                    existential_context: vec![],
                    span: Span::default(),
                },
                bhc_hir::ConDef {
                    id: bhc_hir::DefId::new(3),
                    name: Symbol::intern("Just"),
                    fields: ConFields::Positional(vec![Ty::Var(TyVar::new(0, Kind::Star))]),
                    infix: false,
                    gadt_return_ty: None,
                    existential_vars: vec![],
                    existential_context: vec![],
                    span: Span::default(),
                },
            ],
            is_gadt: false,
            deriving: vec![bhc_hir::DerivingClause {
                strategy: bhc_hir::DerivingStrategy::Default,
                class: Symbol::intern("Enum"),
                args: vec![],
            }],
            span: Span::default(),
        };

        let result = ctx.derive_enum_data(&data_def);
        assert!(result.is_none()); // Should fail - not a simple enum
    }

    #[test]
    fn test_derive_bounded_simple() {
        let mut ctx = DerivingContext::new();

        // data Color = Red | Green | Blue deriving Bounded
        let data_def = DataDef {
            id: bhc_hir::DefId::new(1),
            name: Symbol::intern("Color"),
            params: vec![],
            cons: vec![
                bhc_hir::ConDef {
                    id: bhc_hir::DefId::new(2),
                    name: Symbol::intern("Red"),
                    fields: ConFields::Positional(vec![]),
                    infix: false,
                    gadt_return_ty: None,
                    existential_vars: vec![],
                    existential_context: vec![],
                    span: Span::default(),
                },
                bhc_hir::ConDef {
                    id: bhc_hir::DefId::new(3),
                    name: Symbol::intern("Green"),
                    fields: ConFields::Positional(vec![]),
                    infix: false,
                    gadt_return_ty: None,
                    existential_vars: vec![],
                    existential_context: vec![],
                    span: Span::default(),
                },
                bhc_hir::ConDef {
                    id: bhc_hir::DefId::new(4),
                    name: Symbol::intern("Blue"),
                    fields: ConFields::Positional(vec![]),
                    infix: false,
                    gadt_return_ty: None,
                    existential_vars: vec![],
                    existential_context: vec![],
                    span: Span::default(),
                },
            ],
            is_gadt: false,
            deriving: vec![bhc_hir::DerivingClause {
                strategy: bhc_hir::DerivingStrategy::Default,
                class: Symbol::intern("Bounded"),
                args: vec![],
            }],
            span: Span::default(),
        };

        let result = ctx.derive_bounded_data(&data_def);
        assert!(result.is_some());

        let derived = result.unwrap();
        assert_eq!(derived.instance.class.as_str(), "Bounded");
        assert!(derived
            .instance
            .methods
            .contains_key(&Symbol::intern("minBound")));
        assert!(derived
            .instance
            .methods
            .contains_key(&Symbol::intern("maxBound")));
        assert_eq!(derived.bindings.len(), 2);
    }

    #[test]
    fn test_derive_functor_simple() {
        let mut ctx = DerivingContext::new();

        // data Box a = Box a deriving Functor
        let data_def = DataDef {
            id: bhc_hir::DefId::new(1),
            name: Symbol::intern("Box"),
            params: vec![TyVar::new(0, Kind::Star)],
            cons: vec![bhc_hir::ConDef {
                id: bhc_hir::DefId::new(2),
                name: Symbol::intern("Box"),
                fields: ConFields::Positional(vec![Ty::Var(TyVar::new(0, Kind::Star))]),
                infix: false,
                gadt_return_ty: None,
                existential_vars: vec![],
                existential_context: vec![],
                span: Span::default(),
            }],
            is_gadt: false,
            deriving: vec![bhc_hir::DerivingClause {
                strategy: bhc_hir::DerivingStrategy::Default,
                class: Symbol::intern("Functor"),
                args: vec![],
            }],
            span: Span::default(),
        };

        let result = ctx.derive_functor_data(&data_def);
        assert!(result.is_some());

        let derived = result.unwrap();
        assert_eq!(derived.instance.class.as_str(), "Functor");
        assert!(derived
            .instance
            .methods
            .contains_key(&Symbol::intern("fmap")));
    }

    #[test]
    fn test_derive_functor_fails_no_param() {
        let mut ctx = DerivingContext::new();

        // data Unit = Unit  -- should NOT derive Functor (no type param)
        let data_def = DataDef {
            id: bhc_hir::DefId::new(1),
            name: Symbol::intern("Unit"),
            params: vec![],
            cons: vec![bhc_hir::ConDef {
                id: bhc_hir::DefId::new(2),
                name: Symbol::intern("Unit"),
                fields: ConFields::Positional(vec![]),
                infix: false,
                gadt_return_ty: None,
                existential_vars: vec![],
                existential_context: vec![],
                span: Span::default(),
            }],
            is_gadt: false,
            deriving: vec![bhc_hir::DerivingClause {
                strategy: bhc_hir::DerivingStrategy::Default,
                class: Symbol::intern("Functor"),
                args: vec![],
            }],
            span: Span::default(),
        };

        let result = ctx.derive_functor_data(&data_def);
        assert!(result.is_none()); // Should fail - no type parameter
    }

    #[test]
    fn test_derive_foldable_simple() {
        let mut ctx = DerivingContext::new();

        // data Box a = Box a deriving Foldable
        let data_def = DataDef {
            id: bhc_hir::DefId::new(1),
            name: Symbol::intern("Box"),
            params: vec![TyVar::new(0, Kind::Star)],
            cons: vec![bhc_hir::ConDef {
                id: bhc_hir::DefId::new(2),
                name: Symbol::intern("Box"),
                fields: ConFields::Positional(vec![Ty::Var(TyVar::new(0, Kind::Star))]),
                infix: false,
                gadt_return_ty: None,
                existential_vars: vec![],
                existential_context: vec![],
                span: Span::default(),
            }],
            is_gadt: false,
            deriving: vec![bhc_hir::DerivingClause {
                strategy: bhc_hir::DerivingStrategy::Default,
                class: Symbol::intern("Foldable"),
                args: vec![],
            }],
            span: Span::default(),
        };

        let result = ctx.derive_foldable_data(&data_def);
        assert!(result.is_some());

        let derived = result.unwrap();
        assert_eq!(derived.instance.class.as_str(), "Foldable");
        assert!(derived
            .instance
            .methods
            .contains_key(&Symbol::intern("foldr")));
    }

    #[test]
    fn test_derive_traversable_simple() {
        let mut ctx = DerivingContext::new();

        // data Box a = Box a deriving Traversable
        let data_def = DataDef {
            id: bhc_hir::DefId::new(1),
            name: Symbol::intern("Box"),
            params: vec![TyVar::new(0, Kind::Star)],
            cons: vec![bhc_hir::ConDef {
                id: bhc_hir::DefId::new(2),
                name: Symbol::intern("Box"),
                fields: ConFields::Positional(vec![Ty::Var(TyVar::new(0, Kind::Star))]),
                infix: false,
                gadt_return_ty: None,
                existential_vars: vec![],
                existential_context: vec![],
                span: Span::default(),
            }],
            is_gadt: false,
            deriving: vec![bhc_hir::DerivingClause {
                strategy: bhc_hir::DerivingStrategy::Default,
                class: Symbol::intern("Traversable"),
                args: vec![],
            }],
            span: Span::default(),
        };

        let result = ctx.derive_traversable_data(&data_def);
        assert!(result.is_some());

        let derived = result.unwrap();
        assert_eq!(derived.instance.class.as_str(), "Traversable");
        assert!(derived
            .instance
            .methods
            .contains_key(&Symbol::intern("traverse")));
    }
}
