//! Specialize class-polymorphic functions at representation-sensitive types.
//!
//! BHC passes no dictionaries for the builtin classes (`Num`, `Eq`, `Ord`, …):
//! codegen picks an operation's implementation from its operands' TYPE. A
//! polymorphic body is lowered once, at its type variables, so
//!
//! ```haskell
//! sq :: Num a => a -> a
//! sq x = x * x
//! ```
//!
//! multiplies machine ints whatever `a` is — right at `Int` (the default
//! representation), wrong at `Integer` (a boxed bignum), `Double`, or a list
//! compared with `==` (#57).
//!
//! This pass gives such a binding a specialized copy for each concrete type it
//! is used at, with the type variable substituted throughout the copy (binder,
//! occurrence and literal types). Codegen's type-directed dispatch then picks
//! the right operations in the copy. Occurrences are redirected by typeck's
//! span-keyed `resolved_expr_types`, as in `monomorphize`.
//!
//! Scope: top-level bindings quantified over ONE type variable (so every type
//! variable in the body denotes it), whose bodies use a class-sensitive
//! builtin, used at `Integer`, `Double`, `Float`, `Rational`, `Text` or a
//! list type. `Int` and the other machine-int types need no copy. No arity
//! changes: the original binding stays as it is.
//!
//! A binding imported from another module (its body transported in a `.bhc`
//! sidecar, as for `monomorphize`) is copied into this module at the numeric
//! types (`Integer`, `Double`, `Float`, `Rational`): `sq` from a library used
//! at `Integer` multiplied machine ints. A body that shows a value is copied
//! at any concrete type, since `show` has no other way to learn it. Other
//! Text and list uses of library code are left to the library's own body.

use crate::monomorphize::{collect_tyvars, has_free_tyvar, match_ty, ultimate_result};
use crate::simplify::expr_util::fresh_var_id;
use crate::{Alt, Bind, CoreModule, Expr, Literal, Var, VarId};
use bhc_index::Idx;
use bhc_intern::Symbol;
use bhc_span::Span;
use bhc_types::{Kind, Subst, Ty, TyCon, TyVar};
use rustc_hash::{FxHashMap, FxHashSet};

/// Most copies made of any one binding (bounds polymorphic recursion).
const MAX_SPECS_PER_BINDING: usize = 16;

/// Specialize class-polymorphic bindings at representation-sensitive types.
/// Returns the number of copies created. `BHC_NO_NUMSPEC=1` disables it.
pub fn specialize_numeric(
    module: &mut CoreModule,
    resolved: &FxHashMap<Span, Ty>,
    sig_var_origins: &FxHashMap<u32, u32>,
    imported: &FxHashMap<String, (Var, Expr)>,
    imported_types: &FxHashMap<String, std::sync::Arc<ModuleTypes>>,
) -> usize {
    if std::env::var_os("BHC_NO_NUMSPEC").is_some() {
        return 0;
    }
    let mut top: FxHashMap<VarId, (Var, Expr)> = FxHashMap::default();
    for bind in &module.bindings {
        match bind {
            Bind::NonRec(v, e) => {
                top.insert(v.id, (v.clone(), (**e).clone()));
            }
            Bind::Rec(bs) => {
                for (v, e) in bs {
                    top.insert(v.id, (v.clone(), (**e).clone()));
                }
            }
        }
    }
    let no_types = ModuleTypes::default();
    let mut ctx = Ctx {
        top,
        imported,
        imported_types,
        no_types: &no_types,
        own: (resolved, sig_var_origins),
        resolved,
        sig_var_origins,
        memo: FxHashMap::default(),
        counts: FxHashMap::default(),
        new_bindings: Vec::new(),
        sensitive_ids: FxHashSet::default(),
        sensitive_names: FxHashSet::default(),
        converting_ids: FxHashSet::default(),
    };
    compute_sensitive(&mut ctx);
    let mut bindings = std::mem::take(&mut module.bindings);
    for bind in &mut bindings {
        match bind {
            Bind::NonRec(_, e) => redirect(e, None, &mut ctx),
            Bind::Rec(bs) => {
                for (_, e) in bs {
                    redirect(e, None, &mut ctx);
                }
            }
        }
    }
    let created = ctx.new_bindings.len();
    bindings.append(&mut ctx.new_bindings);
    module.bindings = bindings;
    created
}

/// What a module's checker recorded about its class-polymorphic bindings,
/// saved with their bodies so that a copy made in another module has it
/// ([`numeric_types`]).
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct ModuleTypes {
    /// The checker's type of each occurrence in those bindings, by span.
    pub resolved: FxHashMap<Span, Ty>,
    /// `TypedModule::sig_var_origins`, for the variables in `resolved`.
    pub sig_var_origins: FxHashMap<u32, u32>,
}

/// The [`ModuleTypes`] of `bindings`: only the bindings that are quantified
/// and use a class-sensitive builtin, which are the ones copied.
#[must_use]
pub fn numeric_types(
    bindings: &[Bind],
    resolved: &FxHashMap<Span, Ty>,
    sig_var_origins: &FxHashMap<u32, u32>,
) -> ModuleTypes {
    let mut out = ModuleTypes::default();
    let mut add = |v: &Var, body: &Expr| {
        let mut vars = Vec::new();
        collect_tyvars(&v.ty, &mut vars);
        if vars.is_empty() || !uses_class_builtin(body) {
            return;
        }
        visit_occurrences(body, &mut |_, span| {
            let Some(t) = resolved.get(&span) else { return };
            let mut named = Vec::new();
            collect_tyvars(t, &mut named);
            for tv in named {
                let mut id = tv.id;
                while let Some(&next) = sig_var_origins.get(&id) {
                    if next == id || out.sig_var_origins.insert(id, next).is_some() {
                        break;
                    }
                    id = next;
                }
            }
            out.resolved.insert(span, t.clone());
        });
    };
    for bind in bindings {
        match bind {
            Bind::NonRec(v, e) => add(v, e),
            Bind::Rec(bs) => bs.iter().for_each(|(v, e)| add(v, e)),
        }
    }
    out
}

struct Ctx<'a> {
    top: FxHashMap<VarId, (Var, Expr)>,
    /// Imported bindings by name (`.bhc` sidecars); see the module docs.
    imported: &'a FxHashMap<String, (Var, Expr)>,
    /// The checker's types for the imported bindings, by name.
    imported_types: &'a FxHashMap<String, std::sync::Arc<ModuleTypes>>,
    no_types: &'a ModuleTypes,
    /// This module's own `resolved` and `sig_var_origins`. The fields of
    /// those names are the ones of the module whose body is being copied.
    own: (&'a FxHashMap<Span, Ty>, &'a FxHashMap<u32, u32>),
    resolved: &'a FxHashMap<Span, Ty>,
    /// The type checker's map from a signature's checking copy's variables
    /// to the signature's own (`TypedModule::sig_var_origins`).
    sig_var_origins: &'a FxHashMap<u32, u32>,
    /// (binder id, concrete type) -> specialized binder.
    memo: FxHashMap<(VarId, String), Var>,
    counts: FxHashMap<VarId, usize>,
    new_bindings: Vec<Bind>,
    /// Top-level and imported bindings whose bodies use a class-sensitive
    /// builtin, or call one that does (transitively). A copy of `hue h =
    /// md h 360` is needed when `md` does arithmetic: otherwise `hue` was
    /// compiled once at its type variable, and called `md`'s generic body.
    sensitive_ids: FxHashSet<VarId>,
    sensitive_names: FxHashSet<String>,
    /// Top-level bindings that convert from a type variable, or call one that
    /// does (see [`needs_conversion_copy`]).
    converting_ids: FxHashSet<VarId>,
}

/// Redirect occurrences in `e`. `subst` is `Some` inside a copy being built:
/// occurrence types there are the substituted `Var.ty`s, since the span-keyed
/// map holds the generic body's types.
fn redirect(e: &mut Expr, subst: Option<&Subst>, ctx: &mut Ctx) {
    match e {
        Expr::Var(v, span) => {
            let occ = match subst {
                Some(s) => Some(s.apply(&v.ty)),
                None => ctx.resolved.get(span).cloned(),
            };
            if let Some(occ) = occ.filter(|t| !has_free_tyvar(t)) {
                if let Some(spec) = specialize_at(v, &occ, ctx) {
                    *e = Expr::Var(spec, *span);
                }
            }
        }
        Expr::App(f, x, _) => {
            redirect(f, subst, ctx);
            redirect(x, subst, ctx);
        }
        Expr::TyApp(f, _, _)
        | Expr::Lam(_, f, _)
        | Expr::TyLam(_, f, _)
        | Expr::Lazy(f, _)
        | Expr::Cast(f, _, _)
        | Expr::Tick(_, f, _) => redirect(f, subst, ctx),
        Expr::Let(bind, body, _) => {
            match bind.as_mut() {
                Bind::NonRec(_, r) => redirect(r, subst, ctx),
                Bind::Rec(bs) => {
                    for (_, r) in bs {
                        redirect(r, subst, ctx);
                    }
                }
            }
            redirect(body, subst, ctx);
            specialize_local_let(e, subst, ctx);
        }
        Expr::Case(s, alts, _, _) => {
            redirect(s, subst, ctx);
            for a in alts {
                redirect(&mut a.rhs, subst, ctx);
            }
        }
        Expr::Lit(..) | Expr::Type(..) | Expr::Coercion(..) => {}
    }
}

/// The specialized copy of `v`'s binding for the concrete occurrence type
/// `occ`, when it needs one.
fn specialize_at(v: &Var, occ: &Ty, ctx: &mut Ctx) -> Option<Var> {
    let caller = (ctx.resolved, ctx.sig_var_origins);
    let is_own = ctx.top.get(&v.id).is_some_and(|(o, _)| o.name == v.name);
    (ctx.resolved, ctx.sig_var_origins) = if is_own {
        ctx.own
    } else {
        let types = ctx.imported_types.get(v.name.as_str());
        let types = types.map_or(ctx.no_types, |t| t.as_ref());
        (&types.resolved, &types.sig_var_origins)
    };
    let spec = specialize_from_home(v, occ, ctx);
    (ctx.resolved, ctx.sig_var_origins) = caller;
    spec
}

/// [`specialize_at`], with the checker's types of the binding's own module.
fn specialize_from_home(v: &Var, occ: &Ty, ctx: &mut Ctx) -> Option<Var> {
    // By id, validated by name (inside a copy of an imported body the ids
    // are the source module's); else an imported binding by name.
    let local = ctx
        .top
        .get(&v.id)
        .filter(|(o, _)| o.name == v.name)
        .cloned();
    let is_imported = local.is_none();
    let (orig, body) = match local {
        Some(b) => b,
        None => ctx.imported.get(v.name.as_str())?.clone(),
    };
    let mut vars: Vec<TyVar> = Vec::new();
    collect_tyvars(&orig.ty, &mut vars);
    if vars.len() > 1 {
        // Several quantified variables: only with the checker's types of the
        // body's occurrences to copy from. An imported body must use a
        // class-sensitive builtin itself (see below).
        if is_imported && (ctx.resolved.is_empty() || !uses_class_builtin(&body)) {
            return None;
        }
        return specialize_multi(&orig, &body, &vars, occ, is_imported, ctx);
    }
    let [tv] = vars.as_slice() else { return None };
    let mut m = Subst::new();
    let (orig_ty, occ) = (expand_string(&orig.ty), expand_string(occ));
    if !(match_ty(&orig_ty, &occ, &mut m) || {
        m = Subst::new();
        match_ty(ultimate_result(&orig_ty), ultimate_result(&occ), &mut m)
    }) {
        return None;
    }
    let image = m.get(tv)?.clone();
    // An imported body is copied at a numeric type, or at any type when it
    // shows a value: codegen picks `show`'s implementation from the operand's
    // type, which the library's generic body does not have, so `strPoly
    // Nothing True` from another module printed the Bool's machine word.
    // An imported body is copied only when it uses a class-sensitive builtin
    // itself: copied because it merely CALLS one, stm's `newTVar` (whose
    // `newTVarWith` counts ids) was copied at `Integer` and the copy broke.
    let imported_worth_copying = uses_class_builtin(&body)
        && (is_numeric(&image)
            || uses_show(&body)
            || (is_machine_int(&image) && converts_from_variable(&body)));
    if !copy_needed(&image, &body, ctx) || (is_imported && !imported_worth_copying) {
        return None;
    }
    let key = (orig.id, format!("{image:?}"));
    if let Some(spec) = ctx.memo.get(&key) {
        return Some(spec.clone());
    }
    let count = ctx.counts.entry(orig.id).or_insert(0);
    if *count >= MAX_SPECS_PER_BINDING {
        return None;
    }
    *count += 1;

    // Every type variable of the body denotes `tv` (one quantified variable;
    // Core occurrences carry their own fresh copies of it).
    let mut body_vars = Vec::new();
    collect_body_tyvars(&body, &mut body_vars);
    let mut own = Subst::new();
    own.insert(tv, image.clone());
    // And the checker's copies of it, which `checked_ty`s are written in.
    for (copy_id, sig_id) in ctx.sig_var_origins {
        if *sig_id == tv.id {
            own.insert(&TyVar::new(*copy_id, tv.kind.clone()), image.clone());
        }
    }
    // A local helper of several variables gets copies of its own
    // (`retarget_multi_local`): its variables do not denote the image.
    let mut kept: FxHashSet<u32> = FxHashSet::default();
    several_types_vars(
        &body,
        &own,
        ctx.resolved,
        ctx.sig_var_origins,
        &image,
        &mut kept,
    );
    kept.remove(&tv.id);
    let is_kept = |v: &TyVar| kept.contains(&signature_var(v.id, ctx.sig_var_origins));
    let mut subst = Subst::new();
    for bv in body_vars {
        if !is_kept(&bv) {
            subst.insert(&bv, image.clone());
        }
    }
    keep_checked_types(&body, &mut subst, ctx.resolved, &kept, ctx.sig_var_origins);
    subst.insert(tv, image.clone());
    for (copy_id, sig_id) in ctx.sig_var_origins {
        if *sig_id == tv.id {
            subst.insert(&TyVar::new(*copy_id, tv.kind.clone()), image.clone());
        }
    }

    let id = fresh_var_id();
    let name = Symbol::intern(&format!("{}$$num{}", orig.name.as_str(), id.index()));
    let spec = Var::new(name, id, with_dict_params(subst.apply(&orig.ty), &body));
    // Memoize before recursing, so a recursive body calls this same copy.
    ctx.memo.insert(key, spec.clone());
    let mut copy = substitute(&body, &subst);
    freshen_binders(&mut copy, &mut FxHashMap::default());
    propagate(&mut copy, &mut FxHashMap::default());
    type_literal_cases(
        &mut copy,
        &mut FxHashMap::default(),
        &mut FxHashMap::default(),
    );
    redirect(&mut copy, Some(&subst), ctx);
    // `BHC_DUMP_NUMSPEC=<substring>` dumps matching copies with their types.
    if let Ok(filter) = std::env::var("BHC_DUMP_NUMSPEC") {
        if orig.name.as_str().contains(filter.as_str()) {
            eprintln!(
                "=== NUMSPEC {} :: {:?} ===\n{:#?}",
                name.as_str(),
                spec.ty,
                copy
            );
        }
    }
    ctx.new_bindings
        .push(Bind::NonRec(spec.clone(), Box::new(copy)));
    Some(spec)
}

/// A variable's type in the copy. Every body type variable denotes the
/// image, except the exponent of `^`/`^^`, which is its own integral type:
/// left a variable, it is `Int`, the default. Mapped to the image, `x ^ 3`
/// at `Double` was lowered with a `Double` exponent, and codegen failed to
/// coerce it (colour's `Data.Colour.CIE`).
fn substitute_var_ty(v: &Var, subst: &Subst) -> Ty {
    let power = matches!(v.name.as_str().rsplit('.').next(), Some("^" | "^^"));
    if power {
        if let Ty::Fun(base, rest) = &v.ty {
            if let Ty::Fun(exponent, result) = rest.as_ref() {
                let exponent = match exponent.as_ref() {
                    Ty::Var(_) => Ty::Con(bhc_types::TyCon::new(
                        Symbol::intern("Int"),
                        bhc_types::Kind::Star,
                    )),
                    other => subst.apply(other),
                };
                return Ty::Fun(
                    Box::new(subst.apply(base)),
                    Box::new(Ty::Fun(Box::new(exponent), Box::new(subst.apply(result)))),
                );
            }
        }
    }
    subst.apply(&v.ty)
}

/// Map a body type variable to the concrete type the checker solved it to at
/// its occurrence, where there is one: it does not denote the quantified
/// variable. In `f :: Integral i => i -> Int; f n = fromIntegral n + 1` the
/// `+` is at `Int`; mapped to the image like the rest, a copy at `Integer`
/// added machine integers as bignums.
fn keep_checked_types(
    body: &Expr,
    subst: &mut Subst,
    resolved: &FxHashMap<Span, Ty>,
    kept: &FxHashSet<u32>,
    origins: &FxHashMap<u32, u32>,
) {
    // A local binding's own variables, from its occurrences: `go`, generalized
    // to `b -> o`, is used at `i -> Int`, so `o` is `Int`. One variable solved
    // to different types (a local used at two) is left as it was.
    let mut locals: FxHashMap<VarId, Ty> = FxHashMap::default();
    let_binder_types(body, &mut locals);
    let mut solved_to: FxHashMap<u32, (TyVar, Option<Ty>)> = FxHashMap::default();
    let mut links: Vec<(TyVar, TyVar)> = Vec::new();
    visit_occurrences(body, &mut |v, span| {
        let checked = std::iter::once(&v.checked_ty).chain(resolved.get(&span));
        let pats = std::iter::once(&v.ty).chain(locals.get(&v.id));
        for (pat, checked) in pats.flat_map(|p| checked.clone().map(move |c| (p, c))) {
            let mut vars = Vec::new();
            collect_tyvars(pat, &mut vars);
            let mut solved = Subst::new();
            if vars.is_empty() || !match_ty(pat, checked, &mut solved) {
                continue;
            }
            for tv in vars {
                // A concrete type, a variable of a local that is kept, or a
                // variable with a type of its own (`links`).
                let t = match solved.get(&tv) {
                    Some(t @ Ty::Con(_)) => t.clone(),
                    Some(Ty::Var(w)) if kept.contains(&signature_var(w.id, origins)) => {
                        Ty::Var(TyVar::new(signature_var(w.id, origins), w.kind.clone()))
                    }
                    Some(Ty::Var(w)) if w.id != tv.id => {
                        links.push((tv.clone(), w.clone()));
                        continue;
                    }
                    _ => continue,
                };
                solved_to
                    .entry(tv.id)
                    .and_modify(|(_, known)| {
                        if known.as_ref() != Some(&t) {
                            *known = None;
                        }
                    })
                    .or_insert_with(|| (tv.clone(), Some(t.clone())));
            }
        }
    });
    // `x / 4`'s own variable is solved to the local's, which is `Double`.
    for (tv, to) in links {
        let known = solved_to.get(&to.id).and_then(|(_, t)| t.clone());
        if let (Some(t), false) = (known, solved_to.contains_key(&tv.id)) {
            solved_to.insert(tv.id, (tv, Some(t)));
        }
    }
    for (tv, t) in solved_to.into_values() {
        if let Some(t) = t.filter(|_| !kept.contains(&tv.id)) {
            subst.insert(&tv, t);
        }
    }
}

/// The signature's variable `id` is a copy of, through copies of copies
/// (itself when it is none).
fn signature_var(mut id: u32, origins: &FxHashMap<u32, u32>) -> u32 {
    for _ in 0..16 {
        match origins.get(&id) {
            Some(&next) if next != id => id = next,
            _ => break,
        }
    }
    id
}

/// The variables of each local of `body` quantified over
/// several, all of whose occurrences have a concrete type under `own`.
fn several_types_vars(
    body: &Expr,
    own: &Subst,
    resolved: &FxHashMap<Span, Ty>,
    origins: &FxHashMap<u32, u32>,
    image: &Ty,
    out: &mut FxHashSet<u32>,
) {
    let mut locals: FxHashMap<VarId, Ty> = FxHashMap::default();
    let_binder_types(body, &mut locals);
    locals.retain(|_, t| {
        let mut vars = Vec::new();
        collect_tyvars(t, &mut vars);
        !vars.is_empty()
    });
    // A one-variable local is kept when a use is at another type than the
    // enclosing function's image: mapped to the image like the rest, it
    // otherwise already has the right types.
    let mut differs: FxHashSet<VarId> = FxHashSet::default();
    visit_occurrences(body, &mut |v, span| {
        let Some(local_ty) = locals.get(&v.id) else {
            return;
        };
        let mut quantified = Vec::new();
        collect_tyvars(local_ty, &mut quantified);
        let fits = resolved.get(&span).is_some_and(|t| {
            // Concrete, or a recursive use at the local's own variables.
            let mut free = Vec::new();
            collect_tyvars(&own.apply(t), &mut free);
            free.iter().all(|f| {
                let sig = signature_var(f.id, origins);
                quantified.iter().any(|q| q.id == sig)
            })
        });
        if !fits {
            locals.remove(&v.id);
            return;
        }
        let mut m = Subst::new();
        let used_at = resolved.get(&span).map(|t| expand_string(&own.apply(t)));
        if let Some(used_at) = used_at.filter(|t| !has_free_tyvar(t)) {
            if match_ty(&expand_string(local_ty), &used_at, &mut m)
                && quantified.iter().any(|q| m.get(q) != Some(image))
            {
                differs.insert(v.id);
            }
        }
    });
    for (id, t) in &locals {
        let mut vars = Vec::new();
        collect_tyvars(t, &mut vars);
        if vars.len() == 1 && !differs.contains(id) {
            continue;
        }
        out.extend(vars.iter().map(|v| v.id));
    }
}

/// The types of `e`'s `let` binders, by id.
fn let_binder_types(e: &Expr, out: &mut FxHashMap<VarId, Ty>) {
    match e {
        Expr::App(f, x, _) => {
            let_binder_types(f, out);
            let_binder_types(x, out);
        }
        Expr::TyApp(f, _, _)
        | Expr::Lam(_, f, _)
        | Expr::TyLam(_, f, _)
        | Expr::Lazy(f, _)
        | Expr::Cast(f, _, _)
        | Expr::Tick(_, f, _) => let_binder_types(f, out),
        Expr::Let(bind, body, _) => {
            match bind.as_ref() {
                Bind::NonRec(v, r) => {
                    out.insert(v.id, v.ty.clone());
                    let_binder_types(r, out);
                }
                Bind::Rec(bs) => {
                    for (v, r) in bs {
                        out.insert(v.id, v.ty.clone());
                        let_binder_types(r, out);
                    }
                }
            }
            let_binder_types(body, out);
        }
        Expr::Case(s, alts, _, _) => {
            let_binder_types(s, out);
            for a in alts {
                let_binder_types(&a.rhs, out);
            }
        }
        Expr::Var(..) | Expr::Lit(..) | Expr::Type(..) | Expr::Coercion(..) => {}
    }
}

/// Whether `e` converts from a type variable to a type that is not a machine
/// integer (`toInteger n`, `fromIntegral n :: Double`): the conversion does
/// something at a machine integer too, so a copy is needed even there.
fn converts_from_variable(e: &Expr) -> bool {
    let mut found = false;
    visit_vars(e, &mut |v| {
        let bare = v.name.as_str().rsplit('.').next().unwrap_or("");
        if matches!(bare, "fromIntegral" | "toInteger" | "realToFrac") {
            if let Ty::Fun(a, r) = &v.ty {
                found |= matches!(a.as_ref(), Ty::Var(_))
                    && (is_numeric(r) || matches!(r.as_ref(), Ty::Var(_)));
            }
        }
    });
    found
}

/// The machine integers: types a copy is made at only for a conversion
/// ([`converts_from_variable`]).
fn is_machine_int(ty: &Ty) -> bool {
    matches!(ty, Ty::Con(c) if matches!(c.name.as_str(),
        "Int" | "Int8" | "Int16" | "Int32" | "Int64"
            | "Word" | "Word8" | "Word16" | "Word32" | "Word64"))
}

/// [`specialize_at`] for a binding of this module quantified over several
/// type variables (`dm :: (RealFrac a, Integral b) => a -> a -> (b, a)`).
///
/// Every body type variable cannot simply denote one image here, so each
/// occurrence takes the type the checker resolved for it, with the
/// signature's variables (and the variables of the copy of the signature the
/// body was checked against, `sig_var_origins`) replaced by their images:
/// `fromIntegral f` in `dm` at `(Double, Int)` is `Int -> Double`. Literals
/// stamped with such a variable follow through `substitute`.
fn specialize_multi(
    orig: &Var,
    body: &Expr,
    vars: &[TyVar],
    occ: &Ty,
    is_imported: bool,
    ctx: &mut Ctx,
) -> Option<Var> {
    let mut m = Subst::new();
    if !match_ty(&expand_string(&orig.ty), &expand_string(occ), &mut m) {
        return None;
    }
    let images: Vec<Ty> = vars
        .iter()
        .map(|v| m.get(v).cloned())
        .collect::<Option<_>>()?;
    if images.iter().any(has_free_tyvar)
        || !images.iter().any(|image| copy_needed(image, body, ctx))
    {
        return None;
    }
    if is_imported
        && !images.iter().any(is_numeric)
        && !(images.iter().any(is_machine_int) && converts_from_variable(body))
    {
        return None;
    }
    let key = (orig.id, format!("{images:?}"));
    if let Some(spec) = ctx.memo.get(&key) {
        return Some(spec.clone());
    }
    let count = ctx.counts.entry(orig.id).or_insert(0);
    if *count >= MAX_SPECS_PER_BINDING {
        return None;
    }
    *count += 1;

    let mut subst = Subst::new();
    for (v, image) in vars.iter().zip(&images) {
        subst.insert(v, image.clone());
    }
    for (copy_id, sig_id) in ctx.sig_var_origins {
        if let Some((v, image)) = vars.iter().zip(&images).find(|(v, _)| v.id == *sig_id) {
            subst.insert(&TyVar::new(*copy_id, v.kind.clone()), image.clone());
        }
    }
    let mut retyped = body.clone();
    retype_occurrences(&mut retyped, &subst, ctx.resolved);

    let id = fresh_var_id();
    let name = Symbol::intern(&format!("{}$$num{}", orig.name.as_str(), id.index()));
    let spec = Var::new(name, id, with_dict_params(subst.apply(&orig.ty), body));
    ctx.memo.insert(key, spec.clone());
    let mut copy = substitute(&retyped, &subst);
    freshen_binders(&mut copy, &mut FxHashMap::default());
    propagate(&mut copy, &mut FxHashMap::default());
    type_literal_cases(
        &mut copy,
        &mut FxHashMap::default(),
        &mut FxHashMap::default(),
    );
    redirect(&mut copy, Some(&subst), ctx);
    if let Ok(filter) = std::env::var("BHC_DUMP_NUMSPEC") {
        if orig.name.as_str().contains(filter.as_str()) {
            eprintln!(
                "=== NUMSPEC {} :: {:?} ===\n{:#?}",
                name.as_str(),
                spec.ty,
                copy
            );
        }
    }
    ctx.new_bindings
        .push(Bind::NonRec(spec.clone(), Box::new(copy)));
    Some(spec)
}

/// Give each variable occurrence in `e` its resolved type with `subst`
/// applied, where that leaves no type variable.
fn retype_occurrences(e: &mut Expr, subst: &Subst, resolved: &FxHashMap<Span, Ty>) {
    match e {
        Expr::Var(v, span) => {
            if let Some(t) = resolved.get(span) {
                let t = subst.apply(t);
                if !has_free_tyvar(&t) {
                    v.ty = t;
                }
            }
        }
        Expr::App(f, x, _) => {
            retype_occurrences(f, subst, resolved);
            retype_occurrences(x, subst, resolved);
        }
        Expr::TyApp(f, _, _)
        | Expr::Lam(_, f, _)
        | Expr::TyLam(_, f, _)
        | Expr::Lazy(f, _)
        | Expr::Cast(f, _, _)
        | Expr::Tick(_, f, _) => retype_occurrences(f, subst, resolved),
        Expr::Let(bind, body, _) => {
            match bind.as_mut() {
                Bind::NonRec(_, r) => retype_occurrences(r, subst, resolved),
                Bind::Rec(bs) => {
                    for (_, r) in bs {
                        retype_occurrences(r, subst, resolved);
                    }
                }
            }
            retype_occurrences(body, subst, resolved);
        }
        Expr::Case(scrut, alts, _, _) => {
            retype_occurrences(scrut, subst, resolved);
            for a in alts {
                retype_occurrences(&mut a.rhs, subst, resolved);
            }
        }
        Expr::Lit(..) | Expr::Type(..) | Expr::Coercion(..) => {}
    }
}

/// Give every binder of a copy a fresh id. Codegen keys facts about a local
/// by its id (an `Integer`-typed binder takes the BigInt paths), so two
/// copies of one body at different types must not share binders: the
/// `Maybe Bool` copy of `s a = show a ++ "!"` showed its argument as the
/// `Integer` copy's.
fn freshen_binders(e: &mut Expr, map: &mut FxHashMap<VarId, VarId>) {
    fn bind(v: &mut Var, map: &mut FxHashMap<VarId, VarId>) {
        let id = fresh_var_id();
        map.insert(v.id, id);
        v.id = id;
    }
    match e {
        Expr::Var(v, _) => {
            if let Some(id) = map.get(&v.id) {
                v.id = *id;
            }
        }
        Expr::App(f, x, _) => {
            freshen_binders(f, map);
            freshen_binders(x, map);
        }
        Expr::Lam(v, body, _) => {
            bind(v, map);
            freshen_binders(body, map);
        }
        Expr::TyApp(f, _, _)
        | Expr::TyLam(_, f, _)
        | Expr::Lazy(f, _)
        | Expr::Cast(f, _, _)
        | Expr::Tick(_, f, _) => freshen_binders(f, map),
        Expr::Let(b, body, _) => {
            match b.as_mut() {
                Bind::NonRec(v, r) => {
                    freshen_binders(r, map);
                    bind(v, map);
                }
                Bind::Rec(bs) => {
                    for (v, _) in bs.iter_mut() {
                        bind(v, map);
                    }
                    for (_, r) in bs.iter_mut() {
                        freshen_binders(r, map);
                    }
                }
            }
            freshen_binders(body, map);
        }
        Expr::Case(sc, alts, _, _) => {
            freshen_binders(sc, map);
            for a in alts {
                for v in &mut a.binders {
                    bind(v, map);
                }
                freshen_binders(&mut a.rhs, map);
            }
        }
        Expr::Lit(..) | Expr::Type(..) | Expr::Coercion(..) => {}
    }
}

/// `ty` with the `String` synonym spelled `[Char]`, so a binder type and an
/// occurrence type that spell it differently still match.
fn expand_string(ty: &Ty) -> Ty {
    match ty {
        Ty::Con(c) if c.name.as_str() == "String" => Ty::List(Box::new(Ty::Con(TyCon::new(
            Symbol::intern("Char"),
            Kind::Star,
        )))),
        Ty::App(f, a) => Ty::App(Box::new(expand_string(f)), Box::new(expand_string(a))),
        Ty::Fun(a, b) => Ty::Fun(Box::new(expand_string(a)), Box::new(expand_string(b))),
        Ty::List(a) => Ty::List(Box::new(expand_string(a))),
        Ty::Tuple(ts) => Ty::Tuple(ts.iter().map(expand_string).collect()),
        Ty::Forall(vs, b) => Ty::Forall(vs.clone(), Box::new(expand_string(b))),
        _ => ty.clone(),
    }
}

/// The numeric types whose operations differ from the signed machine-int
/// default: the ones an imported binding is copied at. `Word`/`Word64` share
/// `Int`'s representation but order, divide and show unsigned.
fn is_numeric(ty: &Ty) -> bool {
    matches!(ty, Ty::Con(c) if matches!(c.name.as_str(),
        "Integer" | "Double" | "Float" | "Rational" | "Word" | "Word64"))
}

/// Types whose representation differs from the machine-int default, where a
/// class method's implementation depends on the type (`Word`/`Word64`: the
/// unsigned operations).
fn needs_copy(ty: &Ty) -> bool {
    match ty {
        Ty::Con(c) => matches!(
            c.name.as_str(),
            "Integer" | "Double" | "Float" | "Rational" | "Text" | "String" | "Word" | "Word64"
        ),
        Ty::List(_) => true,
        Ty::App(f, _) => matches!(f.as_ref(), Ty::Con(c) if c.name.as_str() == "Ratio"),
        Ty::Tuple(ts) => ts.iter().any(needs_copy),
        _ => false,
    }
}

/// `ty` with a leading parameter for each dictionary the binding's value
/// takes first (`power :: Num a => a -> Int -> a` is `\$dNum -> \x -> \n
/// -> …`): the scheme's type has none, and a call's arguments are typed by
/// position from the copy's type, so its dictionary took the `Integer`
/// slot and the `Int` argument became a bignum. The dictionary's parameter
/// is untyped.
fn with_dict_params(ty: Ty, value: &Expr) -> Ty {
    let mut n = 0;
    let mut e = value;
    while let Expr::Lam(v, body, _) = e {
        if !matches!(&v.checked_ty, Ty::Con(c) if c.name.as_str() == "$Dictionary") {
            break;
        }
        n += 1;
        e = body;
    }
    (0..n).fold(ty, |t, _| Ty::fun(Ty::Error, t))
}

/// Whether `e` uses a builtin whose implementation depends on its operands'
/// type (arithmetic, comparison, numeric conversion, `show`, …), or matches
/// a numeric literal pattern (an `==` against the literal).
fn uses_class_builtin(e: &Expr) -> bool {
    matches_numeric_literal(e) || mentions_class_builtin(e)
}

/// Whether a case in `e` has an integer literal alternative.
fn matches_numeric_literal(e: &Expr) -> bool {
    match e {
        Expr::App(f, x, _) => matches_numeric_literal(f) || matches_numeric_literal(x),
        Expr::TyApp(f, _, _)
        | Expr::Lam(_, f, _)
        | Expr::TyLam(_, f, _)
        | Expr::Lazy(f, _)
        | Expr::Cast(f, _, _)
        | Expr::Tick(_, f, _) => matches_numeric_literal(f),
        Expr::Let(bind, body, _) => {
            let in_bind = match bind.as_ref() {
                Bind::NonRec(_, r) => matches_numeric_literal(r),
                Bind::Rec(bs) => bs.iter().any(|(_, r)| matches_numeric_literal(r)),
            };
            in_bind || matches_numeric_literal(body)
        }
        Expr::Case(scrut, alts, _, _) => {
            matches_numeric_literal(scrut)
                || alts.iter().any(|a| {
                    matches!(a.con, crate::AltCon::Lit(Literal::Int(_)))
                        || matches_numeric_literal(&a.rhs)
                })
        }
        Expr::Var(..) | Expr::Lit(..) | Expr::Type(..) | Expr::Coercion(..) => false,
    }
}

/// [`uses_class_builtin`]'s builtins.
fn mentions_class_builtin(e: &Expr) -> bool {
    mentions(e, &|bare| {
        matches!(
            bare,
            "+" | "-"
                | "*"
                | "/"
                | "recip"
                | "properFraction"
                | "truncate"
                | "round"
                | "floor"
                | "ceiling"
                | "^"
                | "negate"
                | "abs"
                | "signum"
                | "fromInteger"
                | "fromIntegral"
                | "toInteger"
                | "realToFrac"
                | "div"
                | "mod"
                | "quot"
                | "rem"
                | "divMod"
                | "quotRem"
                | "gcd"
                | "lcm"
                | "=="
                | "/="
                | "<"
                | "<="
                | ">"
                | ">="
                | "compare"
                | "max"
                | "min"
                | "maximum"
                | "minimum"
                | "sum"
                | "product"
                | "elem"
                | "notElem"
                | "lookup"
                | "nub"
                | "sort"
                | "show"
                | "even"
                | "odd"
                | "minBound"
                | "maxBound"
                | "toEnum"
                | "fromEnum"
                | "succ"
                | "pred"
                | "enumFrom"
                | "enumFromTo"
                | "enumFromThen"
                | "enumFromThenTo"
        )
    })
}

/// Whether `e` shows a value. `show` needs the exact type for every
/// representation, not just the non-machine-int ones `needs_copy` lists
/// (`show` of a `Bool` at a type variable prints its raw bits).
fn uses_show(e: &Expr) -> bool {
    mentions(e, &|bare| {
        matches!(bare, "show" | "shows" | "showsPrec" | "print")
            // The `Enum` and `Bounded` methods likewise learn the type only
            // from their stamped type: `enumAll = [minBound .. maxBound]`
            // from a library, at an enumeration, ran its generic body and
            // never ended.
            || matches!(
                bare,
                "minBound"
                    | "maxBound"
                    | "toEnum"
                    | "fromEnum"
                    | "succ"
                    | "pred"
                    | "enumFrom"
                    | "enumFromTo"
                    | "enumFromThen"
                    | "enumFromThenTo"
            )
    })
}

/// Whether a specialized copy at `image` is needed for a body.
fn copy_needed(image: &Ty, body: &Expr, ctx: &Ctx) -> bool {
    !has_free_tyvar(image)
        && (uses_class_builtin(body) || calls_sensitive(body, ctx))
        && (needs_copy(image)
            || uses_show(body)
            || (is_machine_int(image) && needs_conversion_copy(body, ctx)))
}

/// Whether `body` converts from its type variable, or calls a binding of this
/// module that does.
fn needs_conversion_copy(body: &Expr, ctx: &Ctx) -> bool {
    let mut found = converts_from_variable(body);
    visit_vars(body, &mut |v| found |= ctx.converting_ids.contains(&v.id));
    found
}

/// Whether `e` calls a binding in [`Ctx::sensitive_ids`]/`sensitive_names`.
fn calls_sensitive(e: &Expr, ctx: &Ctx) -> bool {
    let mut found = false;
    visit_vars(e, &mut |v| {
        if ctx.sensitive_ids.contains(&v.id) || ctx.sensitive_names.contains(v.name.as_str()) {
            found = true;
        }
    });
    found
}

/// Call `f` on every variable occurrence in `e`.
fn visit_vars(e: &Expr, f: &mut dyn FnMut(&Var)) {
    visit_occurrences(e, &mut |v, _| f(v));
}

/// Call `f` on every variable occurrence in `e`, with its span.
fn visit_occurrences(e: &Expr, f: &mut dyn FnMut(&Var, Span)) {
    match e {
        Expr::Var(v, span) => f(v, *span),
        Expr::App(a, b, _) => {
            visit_occurrences(a, f);
            visit_occurrences(b, f);
        }
        Expr::TyApp(a, _, _)
        | Expr::Lam(_, a, _)
        | Expr::TyLam(_, a, _)
        | Expr::Lazy(a, _)
        | Expr::Cast(a, _, _)
        | Expr::Tick(_, a, _) => visit_occurrences(a, f),
        Expr::Let(bind, body, _) => {
            match bind.as_ref() {
                Bind::NonRec(_, r) => visit_occurrences(r, f),
                Bind::Rec(bs) => {
                    for (_, r) in bs {
                        visit_occurrences(r, f);
                    }
                }
            }
            visit_occurrences(body, f);
        }
        Expr::Case(scrut, alts, _, _) => {
            visit_occurrences(scrut, f);
            for a in alts {
                visit_occurrences(&a.rhs, f);
            }
        }
        Expr::Lit(..) | Expr::Type(..) | Expr::Coercion(..) => {}
    }
}

/// Fill [`Ctx::sensitive_ids`] and `sensitive_names` to a fixpoint. An
/// imported binding counts only by its own body (see `specialize_at`).
fn compute_sensitive(ctx: &mut Ctx) {
    for (name, (_, body)) in ctx.imported.iter() {
        if uses_class_builtin(body) {
            ctx.sensitive_names.insert(name.clone());
        }
    }
    let bodies: Vec<(VarId, Expr)> = ctx
        .top
        .iter()
        .map(|(id, (_, body))| (*id, body.clone()))
        .collect();
    loop {
        let mut changed = false;
        for (id, body) in &bodies {
            if ctx.sensitive_ids.contains(id) {
                continue;
            }
            if uses_class_builtin(body) || calls_sensitive(body, ctx) {
                ctx.sensitive_ids.insert(*id);
                changed = true;
            }
        }
        for (id, body) in &bodies {
            if !ctx.converting_ids.contains(id) && needs_conversion_copy(body, ctx) {
                ctx.converting_ids.insert(*id);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
}

/// Whether `e` mentions a variable whose unqualified name satisfies `pred`.
fn mentions(e: &Expr, pred: &dyn Fn(&str) -> bool) -> bool {
    match e {
        Expr::Var(v, _) => {
            let name = v.name.as_str();
            pred(name.rsplit('.').next().unwrap_or(name))
        }
        Expr::App(f, x, _) => mentions(f, pred) || mentions(x, pred),
        Expr::TyApp(f, _, _)
        | Expr::Lam(_, f, _)
        | Expr::TyLam(_, f, _)
        | Expr::Lazy(f, _)
        | Expr::Cast(f, _, _)
        | Expr::Tick(_, f, _) => mentions(f, pred),
        Expr::Let(bind, body, _) => {
            let in_bind = match bind.as_ref() {
                Bind::NonRec(_, r) => mentions(r, pred),
                Bind::Rec(bs) => bs.iter().any(|(_, r)| mentions(r, pred)),
            };
            in_bind || mentions(body, pred)
        }
        Expr::Case(s, alts, _, _) => {
            mentions(s, pred) || alts.iter().any(|a| mentions(&a.rhs, pred))
        }
        Expr::Lit(..) | Expr::Type(..) | Expr::Coercion(..) => false,
    }
}

/// Every type variable mentioned in the body's binder, occurrence and
/// literal types.
fn collect_body_tyvars(e: &Expr, out: &mut Vec<TyVar>) {
    let var = |v: &Var, out: &mut Vec<TyVar>| collect_tyvars(&v.ty, out);
    match e {
        Expr::Var(v, _) => var(v, out),
        Expr::Lit(_, t, _) => collect_tyvars(t, out),
        Expr::App(f, x, _) => {
            collect_body_tyvars(f, out);
            collect_body_tyvars(x, out);
        }
        Expr::Lam(v, b, _) => {
            var(v, out);
            collect_body_tyvars(b, out);
        }
        Expr::TyApp(f, _, _)
        | Expr::TyLam(_, f, _)
        | Expr::Lazy(f, _)
        | Expr::Cast(f, _, _)
        | Expr::Tick(_, f, _) => collect_body_tyvars(f, out),
        Expr::Let(bind, body, _) => {
            match bind.as_ref() {
                Bind::NonRec(v, r) => {
                    var(v, out);
                    collect_body_tyvars(r, out);
                }
                Bind::Rec(bs) => {
                    for (v, r) in bs {
                        var(v, out);
                        collect_body_tyvars(r, out);
                    }
                }
            }
            collect_body_tyvars(body, out);
        }
        Expr::Case(s, alts, t, _) => {
            collect_tyvars(t, out);
            collect_body_tyvars(s, out);
            for a in alts {
                for b in &a.binders {
                    var(b, out);
                }
                collect_body_tyvars(&a.rhs, out);
            }
        }
        Expr::Type(..) | Expr::Coercion(..) => {}
    }
}

/// `e` with `subst` applied to every binder, occurrence and literal type. An
/// integer literal whose type becomes `Integer` or a floating type becomes a
/// literal of that type (the generic body built a machine-int literal).
fn substitute(e: &Expr, subst: &Subst) -> Expr {
    // The checker's type too, substituted: codegen reads it where the Core
    // type is missing (`minBound` in `enumAll = [minBound .. maxBound]`), and
    // dropping it left the copy at `Bool` enumerating from a raw address.
    let var = |v: &Var| {
        Var::new(v.name, v.id, substitute_var_ty(v, subst))
            .with_checked_ty(subst.apply(&v.checked_ty))
    };
    match e {
        Expr::Var(v, s) => Expr::Var(var(v), *s),
        Expr::Lit(lit, t, s) => {
            let t2 = subst.apply(t);
            let lit2 = match (lit, &t2) {
                (Literal::Int(n), Ty::Con(c)) if c.name.as_str() == "Integer" => {
                    Literal::Integer(i128::from(*n))
                }
                (Literal::Int(n), Ty::Con(c)) if matches!(c.name.as_str(), "Double" | "Float") =>
                {
                    #[allow(clippy::cast_precision_loss)]
                    Literal::Double(*n as f64)
                }
                _ => lit.clone(),
            };
            Expr::Lit(lit2, t2, *s)
        }
        Expr::App(f, x, s) => {
            // `fromInteger 3` in the copy: when the conversion now targets
            // `Integer` or a floating type and its argument is a machine
            // literal (the generic body's), emit the literal at that type;
            // `fromInteger` is the identity, so a machine `3` reached BigInt
            // arithmetic as a raw word.
            if let (Expr::Var(fv, _), Expr::Lit(Literal::Int(n), _, ls)) = (f.as_ref(), x.as_ref())
            {
                let bare = fv.name.as_str().rsplit('.').next().unwrap_or("");
                if matches!(bare, "fromInteger" | "fromIntegral") {
                    if let Ty::Fun(_, r) = subst.apply(&fv.ty) {
                        if let Ty::Con(c) = r.as_ref() {
                            match c.name.as_str() {
                                "Integer" => {
                                    return Expr::Lit(Literal::Integer(i128::from(*n)), *r, *ls)
                                }
                                "Double" | "Float" => {
                                    #[allow(clippy::cast_precision_loss)]
                                    return Expr::Lit(Literal::Double(*n as f64), *r, *ls);
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
            Expr::App(
                Box::new(substitute(f, subst)),
                Box::new(substitute(x, subst)),
                *s,
            )
        }
        Expr::TyApp(f, t, s) => Expr::TyApp(Box::new(substitute(f, subst)), subst.apply(t), *s),
        Expr::Lam(v, b, s) => Expr::Lam(var(v), Box::new(substitute(b, subst)), *s),
        Expr::TyLam(v, b, s) => Expr::TyLam(v.clone(), Box::new(substitute(b, subst)), *s),
        Expr::Lazy(b, s) => Expr::Lazy(Box::new(substitute(b, subst)), *s),
        Expr::Cast(b, c, s) => Expr::Cast(Box::new(substitute(b, subst)), c.clone(), *s),
        Expr::Tick(t, b, s) => Expr::Tick(t.clone(), Box::new(substitute(b, subst)), *s),
        Expr::Let(bind, body, s) => {
            let bind2 = match bind.as_ref() {
                Bind::NonRec(v, r) => Bind::NonRec(var(v), Box::new(substitute(r, subst))),
                Bind::Rec(bs) => Bind::Rec(
                    bs.iter()
                        .map(|(v, r)| (var(v), Box::new(substitute(r, subst))))
                        .collect(),
                ),
            };
            Expr::Let(Box::new(bind2), Box::new(substitute(body, subst)), *s)
        }
        Expr::Case(scrut, alts, t, s) => {
            // A default alternative's binder is the scrutinee itself (the
            // worker/wrapper unboxing `case x of { _ x$ww -> … }`); when it was
            // left untyped it takes the scrutinee's type, or `x$ww + x$ww` in
            // the copy has nothing to dispatch on.
            let scrut_ty = match scrut.as_ref() {
                Expr::Var(v, _) => Some(subst.apply(&v.ty)),
                _ => None,
            };
            let alt_binder = |a: &Alt, b: &Var| {
                let typed = var(b);
                match (&a.con, &typed.ty, &scrut_ty) {
                    (crate::AltCon::Default, Ty::Error, Some(st)) if !matches!(st, Ty::Error) => {
                        Var::new(typed.name, typed.id, st.clone())
                    }
                    _ => typed,
                }
            };
            Expr::Case(
                Box::new(substitute(scrut, subst)),
                alts.iter()
                    .map(|a| Alt {
                        con: a.con.clone(),
                        binders: a.binders.iter().map(|b| alt_binder(a, b)).collect(),
                        rhs: substitute(&a.rhs, subst),
                    })
                    .collect(),
                subst.apply(t),
                *s,
            )
        }
        Expr::Type(t, s) => Expr::Type(subst.apply(t), *s),
        Expr::Coercion(c, s) => Expr::Coercion(c.clone(), *s),
    }
}

/// Spread the copy's now-concrete types to what the generic body left
/// untyped: an argument lambda's binders take the parameter types of the
/// function it is passed to (`foldr (\\x acc -> …) 0 xs` at `Integer`), a
/// machine literal in an `Integer`/`Double` parameter position becomes a
/// literal of that type, and an untyped occurrence of a typed binder takes
/// the binder's type. Codegen dispatches arithmetic on these types.
fn propagate(e: &mut Expr, env: &mut FxHashMap<VarId, Ty>) {
    match e {
        Expr::Var(v, _) => {
            if matches!(v.ty, Ty::Error) {
                if let Some(t) = env.get(&v.id) {
                    v.ty = t.clone();
                }
            }
        }
        Expr::App(..) => {
            // The spine: head and arguments, outermost application first.
            let mut params: Vec<Ty> = Vec::new();
            {
                let mut spine: Vec<&Expr> = Vec::new();
                let mut cur: &Expr = e;
                while let Expr::App(f, x, _) = cur {
                    spine.push(x);
                    cur = f;
                }
                if let Expr::Var(h, _) = cur {
                    let mut t = env.get(&h.id).cloned().unwrap_or_else(|| h.ty.clone());
                    // `^`/`^^`'s exponent is its own (integral) type, but the
                    // copy maps every body type variable to the image, so the
                    // head reads `Double -> Double -> Double`: typing the
                    // exponent from it made `x ^ 3` count down from 3.0 and
                    // never stop. Only the base is typed.
                    let power = matches!(h.name.as_str().rsplit('.').next(), Some("^" | "^^"));
                    let wanted = if power {
                        spine.len().min(1)
                    } else {
                        spine.len()
                    };
                    for _ in 0..wanted {
                        match t {
                            Ty::Fun(a, r) => {
                                params.push(*a);
                                t = *r;
                            }
                            _ => break,
                        }
                    }
                }
            }
            // Walk the spine again, mutably, pairing args with `params`.
            fn walk_args(e: &mut Expr, params: &[Ty], env: &mut FxHashMap<VarId, Ty>) {
                if let Expr::App(f, x, _) = e {
                    walk_args(f, params, env);
                    // This argument's position is the number of
                    // applications beneath it.
                    let n_args = depth_of(f) + 1;
                    let pos = n_args - 1;
                    if let Some(p) = params.get(pos) {
                        type_arg(x, p, env);
                    }
                    propagate(x, env);
                } else {
                    propagate(e, env);
                }
            }
            fn depth_of(e: &Expr) -> usize {
                match e {
                    Expr::App(f, _, _) => depth_of(f) + 1,
                    _ => 0,
                }
            }
            walk_args(e, &params, env);
        }
        Expr::Lam(v, b, _) => {
            if !matches!(v.ty, Ty::Error) {
                env.insert(v.id, v.ty.clone());
            }
            propagate(b, env);
        }
        Expr::TyApp(f, _, _)
        | Expr::TyLam(_, f, _)
        | Expr::Lazy(f, _)
        | Expr::Cast(f, _, _)
        | Expr::Tick(_, f, _) => propagate(f, env),
        Expr::Let(bind, body, _) => {
            match bind.as_mut() {
                Bind::NonRec(v, r) => {
                    propagate(r, env);
                    if !matches!(v.ty, Ty::Error) {
                        env.insert(v.id, v.ty.clone());
                    }
                }
                Bind::Rec(bs) => {
                    for (v, _) in bs.iter() {
                        if !matches!(v.ty, Ty::Error) {
                            env.insert(v.id, v.ty.clone());
                        }
                    }
                    for (_, r) in bs.iter_mut() {
                        propagate(r, env);
                    }
                }
            }
            propagate(body, env);
        }
        Expr::Case(scrut, alts, _, _) => {
            propagate(scrut, env);
            for a in alts {
                for b in &a.binders {
                    if !matches!(b.ty, Ty::Error) {
                        env.insert(b.id, b.ty.clone());
                    }
                }
                propagate(&mut a.rhs, env);
            }
        }
        Expr::Lit(..) | Expr::Type(..) | Expr::Coercion(..) => {}
    }
}

/// In a copy, a `case` on a variable whose type is now concrete: an integer
/// literal alternative takes that type (`isZ 0 = …` at `Integer` compares a
/// boxed integer, not a machine word), and a default alternative's binder,
/// which is the scrutinee, takes it too, with its uses. A local's clause
/// binder could carry the whole function's type, and `n - 1` in an `Integer`
/// copy then did `Int` arithmetic on the boxed integer and never reached 0.
fn type_literal_cases(
    e: &mut Expr,
    env: &mut FxHashMap<VarId, Ty>,
    retyped: &mut FxHashMap<VarId, Ty>,
) {
    let concrete = |t: &Ty| !has_free_tyvar(t) && !matches!(t, Ty::Error);
    match e {
        Expr::Var(v, _) => {
            if let Some(t) = retyped.get(&v.id) {
                v.ty = t.clone();
            }
        }
        Expr::Lit(..) | Expr::Type(..) | Expr::Coercion(..) => {}
        Expr::App(f, x, _) => {
            type_literal_cases(f, env, retyped);
            type_literal_cases(x, env, retyped);
        }
        Expr::Lam(v, b, _) => {
            if concrete(&v.ty) {
                env.insert(v.id, v.ty.clone());
            }
            type_literal_cases(b, env, retyped);
        }
        Expr::TyApp(f, _, _)
        | Expr::TyLam(_, f, _)
        | Expr::Lazy(f, _)
        | Expr::Cast(f, _, _)
        | Expr::Tick(_, f, _) => type_literal_cases(f, env, retyped),
        Expr::Let(bind, body, _) => {
            match bind.as_mut() {
                Bind::NonRec(v, r) => {
                    type_literal_cases(r, env, retyped);
                    if concrete(&v.ty) {
                        env.insert(v.id, v.ty.clone());
                    } else if let Some(t) = built_tuple_ty(r, env) {
                        // A multi-argument clause matches the tuple of its
                        // arguments (`let scrut = (,) _arg0 _arg1`).
                        env.insert(v.id, t);
                    }
                }
                Bind::Rec(bs) => {
                    for (v, _) in bs.iter() {
                        if concrete(&v.ty) {
                            env.insert(v.id, v.ty.clone());
                        }
                    }
                    for (_, r) in bs.iter_mut() {
                        type_literal_cases(r, env, retyped);
                    }
                }
            }
            type_literal_cases(body, env, retyped);
        }
        Expr::Case(scrut, alts, _, _) => {
            type_literal_cases(scrut, env, retyped);
            let scrut_ty = match scrut.as_ref() {
                Expr::Var(v, _) => env
                    .get(&v.id)
                    .cloned()
                    .or_else(|| concrete(&v.ty).then(|| v.ty.clone())),
                _ => None,
            };
            let numeric = match &scrut_ty {
                Some(Ty::Con(tc)) => match tc.name.as_str() {
                    "Integer" => Some(true),
                    "Double" | "Float" => Some(false),
                    _ => None,
                },
                _ => None,
            };
            for a in alts.iter_mut() {
                if let (crate::AltCon::Lit(Literal::Int(n)), Some(integer)) = (&a.con, numeric) {
                    a.con = if integer {
                        crate::AltCon::Lit(Literal::Integer(i128::from(*n)))
                    } else {
                        #[allow(clippy::cast_precision_loss)]
                        crate::AltCon::Lit(Literal::Double(*n as f64))
                    };
                }
                if let (crate::AltCon::DataCon(_), Some(Ty::Tuple(parts))) = (&a.con, &scrut_ty) {
                    if parts.len() == a.binders.len() {
                        for (b, part) in a.binders.iter_mut().zip(parts) {
                            if concrete(part) && b.ty != *part {
                                b.ty = part.clone();
                                retyped.insert(b.id, part.clone());
                            }
                        }
                    }
                }
                if let (crate::AltCon::Default, Some(st), Some(_)) = (&a.con, &scrut_ty, numeric) {
                    for b in &mut a.binders {
                        if b.ty != *st {
                            b.ty = st.clone();
                            retyped.insert(b.id, st.clone());
                        }
                    }
                }
                for b in &a.binders {
                    if concrete(&b.ty) {
                        env.insert(b.id, b.ty.clone());
                    }
                }
                type_literal_cases(&mut a.rhs, env, retyped);
            }
        }
    }
}

/// The type of a saturated tuple construction `(,) x y` whose components
/// are all variables of known concrete type.
fn built_tuple_ty(e: &Expr, env: &FxHashMap<VarId, Ty>) -> Option<Ty> {
    let mut parts = Vec::new();
    let mut head = e;
    while let Expr::App(f, x, _) = head {
        let Expr::Var(v, _) = x.as_ref() else {
            return None;
        };
        parts.push(env.get(&v.id)?.clone());
        head = f;
    }
    let Expr::Var(con, _) = head else {
        return None;
    };
    let name = con.name.as_str();
    let arity = name.strip_prefix('(')?.strip_suffix(')')?;
    if parts.len() < 2 || !arity.chars().all(|c| c == ',') || arity.len() + 1 != parts.len() {
        return None;
    }
    parts.reverse();
    Some(Ty::Tuple(parts))
}

/// Give argument `x` the parameter type `p`: an untyped lambda's binders
/// (through nested lambdas), or a machine literal at `Integer`/`Double`.
fn type_arg(x: &mut Expr, p: &Ty, env: &mut FxHashMap<VarId, Ty>) {
    match x {
        Expr::Lam(v, body, _) => {
            if let Ty::Fun(a, r) = p {
                if matches!(v.ty, Ty::Error) && !has_free_tyvar(a) {
                    v.ty = (**a).clone();
                }
                env.insert(v.id, v.ty.clone());
                type_arg(body, r, env);
            }
        }
        Expr::Lit(Literal::Int(n), t, s) => {
            if let Ty::Con(c) = p {
                match c.name.as_str() {
                    "Integer" => {
                        *x = Expr::Lit(Literal::Integer(i128::from(*n)), p.clone(), *s);
                    }
                    "Double" | "Float" => {
                        #[allow(clippy::cast_precision_loss)]
                        let d = *n as f64;
                        *x = Expr::Lit(Literal::Double(d), p.clone(), *s);
                    }
                    _ => {
                        let _ = t;
                    }
                }
            }
        }
        _ => {}
    }
}

/// A let-bound class-polymorphic function (`let f x = x * x in map f xs` at
/// `Integer`): give it a specialized copy, bound right after it, for each
/// concrete type its uses in the body need, and point those uses at the copy.
/// A self-recursive one calls its own copy; mutually recursive ones are left.
fn specialize_local_let(e: &mut Expr, subst: Option<&Subst>, ctx: &mut Ctx) {
    let Expr::Let(bind, body, span) = e else {
        return;
    };
    let (v, rhs, is_rec): (&Var, &Expr, bool) = match bind.as_ref() {
        Bind::NonRec(v, rhs) => (v, rhs, false),
        // A self-recursive helper; a mutually recursive group is left alone.
        Bind::Rec(bs) => match bs.as_slice() {
            [(v, rhs)] => (v, rhs, true),
            _ => return,
        },
    };
    let mut vars: Vec<TyVar> = Vec::new();
    collect_tyvars(&v.ty, &mut vars);
    if vars.is_empty() || !uses_class_builtin(rhs) {
        return;
    }
    let (v, rhs) = (v.clone(), rhs.clone());
    // image (as a string key) -> copy binder; new lets to add.
    let mut copies: FxHashMap<String, Var> = FxHashMap::default();
    let mut new_binds: Vec<(Var, Expr)> = Vec::new();
    // Inside a copy, a one-variable local still has its variable only when its
    // uses differ (`several_types_vars` kept it).
    if let ([tv], None) = (vars.as_slice(), subst) {
        retarget_local(body, &v, tv, &rhs, subst, ctx, &mut copies, &mut new_binds);
    } else {
        let local = MultiLocal {
            v: &v,
            vars: &vars,
            rhs: &rhs,
            subst,
        };
        retarget_multi_local(body, &local, ctx, &mut copies, &mut new_binds);
    }
    if new_binds.is_empty() {
        return;
    }
    let mut inner = std::mem::replace(body.as_mut(), Expr::Type(Ty::Error, *span));
    for (cv, cr) in new_binds.into_iter().rev() {
        let copy = if is_rec {
            Bind::Rec(vec![(cv, Box::new(cr))])
        } else {
            Bind::NonRec(cv, Box::new(cr))
        };
        inner = Expr::Let(Box::new(copy), Box::new(inner), *span);
    }
    **body = inner;
}

/// In the body of a self-recursive local's copy `cv`, the local `v` is the
/// copy. (Recursion at another type, which takes a signature, would be
/// miscalled; it keeps the generic binding when its type says so.)
fn call_the_copy(e: &mut Expr, v: &Var, cv: &Var) {
    match e {
        Expr::Var(occ, _) if occ.id == v.id => {
            // The copy's type leads with its dictionary parameters (see
            // `with_dict_params`); an occurrence's recorded type has none, so
            // a recursive call inside a dictionary-taking local copy kept
            // calling the generic one.
            let mut undicted = &cv.ty;
            while let Ty::Fun(p, r) = undicted {
                if !matches!(p.as_ref(), Ty::Error) {
                    break;
                }
                undicted = r.as_ref();
            }
            if has_free_tyvar(&occ.ty)
                || matches!(occ.ty, Ty::Error)
                || expand_string(&occ.ty) == expand_string(&cv.ty)
                || expand_string(&occ.ty) == expand_string(undicted)
            {
                *occ = cv.clone();
            }
        }
        Expr::Var(..) | Expr::Lit(..) | Expr::Type(..) | Expr::Coercion(..) => {}
        Expr::App(f, x, _) => {
            call_the_copy(f, v, cv);
            call_the_copy(x, v, cv);
        }
        Expr::TyApp(f, _, _)
        | Expr::Lam(_, f, _)
        | Expr::TyLam(_, f, _)
        | Expr::Lazy(f, _)
        | Expr::Cast(f, _, _)
        | Expr::Tick(_, f, _) => call_the_copy(f, v, cv),
        Expr::Let(bind, body, _) => {
            match bind.as_mut() {
                Bind::NonRec(_, r) => call_the_copy(r, v, cv),
                Bind::Rec(bs) => {
                    for (_, r) in bs {
                        call_the_copy(r, v, cv);
                    }
                }
            }
            call_the_copy(body, v, cv);
        }
        Expr::Case(sc, alts, _, _) => {
            call_the_copy(sc, v, cv);
            for a in alts {
                call_the_copy(&mut a.rhs, v, cv);
            }
        }
    }
}

/// A local binding quantified over several type variables, as
/// [`retarget_multi_local`] copies it.
struct MultiLocal<'a> {
    v: &'a Var,
    vars: &'a [TyVar],
    rhs: &'a Expr,
    /// The enclosing copy's substitution, when inside one.
    subst: Option<&'a Subst>,
}

/// [`retarget_local`] for several type variables (`go :: (Integral a, Num b)
/// => a -> b`, used at two types), each occurrence of the copy's body typed
/// as in [`specialize_multi`].
fn retarget_multi_local(
    e: &mut Expr,
    local: &MultiLocal<'_>,
    ctx: &mut Ctx,
    copies: &mut FxHashMap<String, Var>,
    new_binds: &mut Vec<(Var, Expr)>,
) {
    match e {
        Expr::Var(occ, span) if occ.id == local.v.id => {
            let Some(occ_ty) = ctx.resolved.get(span) else {
                return;
            };
            let occ_ty = match local.subst {
                Some(s) => s.apply(occ_ty),
                None => occ_ty.clone(),
            };
            let mut m = Subst::new();
            if !match_ty(&expand_string(&local.v.ty), &expand_string(&occ_ty), &mut m) {
                return;
            }
            let Some(images) = local
                .vars
                .iter()
                .map(|v| m.get(v).cloned())
                .collect::<Option<Vec<Ty>>>()
            else {
                return;
            };
            // A variable still open here (a result type left to defaulting)
            // stays polymorphic in the copy; the concrete ones are fixed.
            if !images
                .iter()
                .any(|i| !has_free_tyvar(i) && copy_needed(i, local.rhs, ctx))
            {
                return;
            }
            let key = format!("{images:?}");
            let copy_var = if let Some(c) = copies.get(&key) {
                c.clone()
            } else {
                let mut s2 = local.subst.cloned().unwrap_or_else(Subst::new);
                for (v, image) in local.vars.iter().zip(&images) {
                    if !has_free_tyvar(image) {
                        s2.insert(v, image.clone());
                    }
                }
                for copy_id in ctx.sig_var_origins.keys() {
                    let sig_id = signature_var(*copy_id, ctx.sig_var_origins);
                    let found = local
                        .vars
                        .iter()
                        .zip(&images)
                        .find(|(v, i)| v.id == sig_id && !has_free_tyvar(i));
                    if let Some((v, image)) = found {
                        s2.insert(&TyVar::new(*copy_id, v.kind.clone()), image.clone());
                    }
                }
                let mut retyped = local.rhs.clone();
                retype_occurrences(&mut retyped, &s2, ctx.resolved);
                let id = fresh_var_id();
                let name = Symbol::intern(&format!("{}$$num{}", local.v.name.as_str(), id.index()));
                let cv = Var::new(name, id, with_dict_params(s2.apply(&local.v.ty), local.rhs));
                let mut copy = substitute(&retyped, &s2);
                call_the_copy(&mut copy, local.v, &cv);
                freshen_binders(&mut copy, &mut FxHashMap::default());
                propagate(&mut copy, &mut FxHashMap::default());
                type_literal_cases(
                    &mut copy,
                    &mut FxHashMap::default(),
                    &mut FxHashMap::default(),
                );
                redirect(&mut copy, Some(&s2), ctx);
                copies.insert(key, cv.clone());
                new_binds.push((cv.clone(), copy));
                cv
            };
            *e = Expr::Var(copy_var, *span);
        }
        Expr::Var(..) | Expr::Lit(..) | Expr::Type(..) | Expr::Coercion(..) => {}
        Expr::App(f, x, _) => {
            retarget_multi_local(f, local, ctx, copies, new_binds);
            retarget_multi_local(x, local, ctx, copies, new_binds);
        }
        Expr::TyApp(f, _, _)
        | Expr::Lam(_, f, _)
        | Expr::TyLam(_, f, _)
        | Expr::Lazy(f, _)
        | Expr::Cast(f, _, _)
        | Expr::Tick(_, f, _) => retarget_multi_local(f, local, ctx, copies, new_binds),
        Expr::Let(bind, body, _) => {
            match bind.as_mut() {
                Bind::NonRec(_, r) => retarget_multi_local(r, local, ctx, copies, new_binds),
                Bind::Rec(bs) => {
                    for (_, r) in bs {
                        retarget_multi_local(r, local, ctx, copies, new_binds);
                    }
                }
            }
            retarget_multi_local(body, local, ctx, copies, new_binds);
        }
        Expr::Case(sc, alts, _, _) => {
            retarget_multi_local(sc, local, ctx, copies, new_binds);
            for a in alts {
                retarget_multi_local(&mut a.rhs, local, ctx, copies, new_binds);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn retarget_local(
    e: &mut Expr,
    v: &Var,
    tv: &TyVar,
    rhs: &Expr,
    subst: Option<&Subst>,
    ctx: &mut Ctx,
    copies: &mut FxHashMap<String, Var>,
    new_binds: &mut Vec<(Var, Expr)>,
) {
    let go = |x: &mut Expr,
              ctx: &mut Ctx,
              copies: &mut FxHashMap<String, Var>,
              nb: &mut Vec<(Var, Expr)>| {
        retarget_local(x, v, tv, rhs, subst, ctx, copies, nb);
    };
    match e {
        Expr::Var(occ, span) if occ.id == v.id => {
            let occ_ty = match subst {
                Some(s) => Some(s.apply(&occ.ty)),
                None => ctx.resolved.get(span).cloned(),
            };
            let Some(occ_ty) = occ_ty.filter(|t| !has_free_tyvar(t)) else {
                return;
            };
            let mut m = Subst::new();
            let (v_ty, occ_ty) = (expand_string(&v.ty), expand_string(&occ_ty));
            if !(match_ty(&v_ty, &occ_ty, &mut m) || {
                m = Subst::new();
                match_ty(ultimate_result(&v_ty), ultimate_result(&occ_ty), &mut m)
            }) {
                return;
            }
            let Some(image) = m.get(tv).cloned() else {
                return;
            };
            if !copy_needed(&image, rhs, ctx) {
                return;
            }
            let key = format!("{image:?}");
            let copy_var = if let Some(c) = copies.get(&key) {
                c.clone()
            } else {
                let mut body_vars = Vec::new();
                collect_body_tyvars(rhs, &mut body_vars);
                let mut s2 = Subst::new();
                for bv in body_vars {
                    s2.insert(&bv, image.clone());
                }
                keep_checked_types(
                    rhs,
                    &mut s2,
                    ctx.resolved,
                    &FxHashSet::default(),
                    ctx.sig_var_origins,
                );
                s2.insert(tv, image.clone());
                let id = fresh_var_id();
                let name = Symbol::intern(&format!("{}$$num{}", v.name.as_str(), id.index()));
                let cv = Var::new(name, id, with_dict_params(s2.apply(&v.ty), rhs));
                let mut copy = substitute(rhs, &s2);
                call_the_copy(&mut copy, v, &cv);
                freshen_binders(&mut copy, &mut FxHashMap::default());
                propagate(&mut copy, &mut FxHashMap::default());
                type_literal_cases(
                    &mut copy,
                    &mut FxHashMap::default(),
                    &mut FxHashMap::default(),
                );
                redirect(&mut copy, Some(&s2), ctx);
                copies.insert(key, cv.clone());
                new_binds.push((cv.clone(), copy));
                cv
            };
            *e = Expr::Var(copy_var, *span);
        }
        Expr::Var(..) | Expr::Lit(..) | Expr::Type(..) | Expr::Coercion(..) => {}
        Expr::App(f, x, _) => {
            go(f, ctx, copies, new_binds);
            go(x, ctx, copies, new_binds);
        }
        Expr::TyApp(f, _, _)
        | Expr::Lam(_, f, _)
        | Expr::TyLam(_, f, _)
        | Expr::Lazy(f, _)
        | Expr::Cast(f, _, _)
        | Expr::Tick(_, f, _) => go(f, ctx, copies, new_binds),
        Expr::Let(bind, body, _) => {
            match bind.as_mut() {
                Bind::NonRec(_, r) => go(r, ctx, copies, new_binds),
                Bind::Rec(bs) => {
                    for (_, r) in bs {
                        go(r, ctx, copies, new_binds);
                    }
                }
            }
            go(body, ctx, copies, new_binds);
        }
        Expr::Case(sc, alts, _, _) => {
            go(sc, ctx, copies, new_binds);
            for a in alts {
                go(&mut a.rhs, ctx, copies, new_binds);
            }
        }
    }
}
