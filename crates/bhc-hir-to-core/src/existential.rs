//! The dictionaries a pattern on an existential constructor brings into scope.
//!
//! `data T = forall a b. (Show a, Show b) => T a b` stores a dictionary for
//! each constraint before the fields. Every occurrence of such a constructor
//! in a pattern binds its own: in `f (T x y) (U z)` there are three `Show`
//! dictionaries, each for one variable's type, and `show y` must use the
//! second. So the variables are kept by pattern occurrence, and registered
//! with the type they are for, which the checker records at the constructor
//! of the pattern.

use bhc_core::Var;
use bhc_hir::{DefRef, Pat};
use bhc_span::Span;
use bhc_types::Ty;
use rustc_hash::FxHashMap;

use crate::context::LowerContext;

/// The occurrences of existential constructors in `pat`, outermost first.
fn occurrences(ctx: &LowerContext, pat: &Pat, out: &mut Vec<DefRef>) {
    let mut constructor = |def_ref: &DefRef| {
        let has_dicts = ctx
            .lookup_constructor_or_by_name(def_ref.def_id)
            .is_some_and(|info| info.existential_dict_count > 0);
        if has_dicts {
            out.push(def_ref.clone());
        }
    };
    match pat {
        Pat::Con(def_ref, subs, _) => {
            constructor(def_ref);
            subs.iter().for_each(|p| occurrences(ctx, p, out));
        }
        Pat::RecordCon(def_ref, fields, _) => {
            constructor(def_ref);
            fields.iter().for_each(|f| occurrences(ctx, &f.pat, out));
        }
        Pat::As(_, _, inner, _) | Pat::Ann(inner, _, _) | Pat::View(_, inner, _) => {
            occurrences(ctx, inner, out);
        }
        Pat::Or(left, right, _) => {
            occurrences(ctx, left, out);
            occurrences(ctx, right, out);
        }
        Pat::Wild(_) | Pat::Var(..) | Pat::Lit(..) | Pat::Error(_) => {}
    }
}

/// Open a dictionary scope with the dictionaries `pats` bring, for whatever
/// the patterns scope over, and say whether one was opened: the caller closes
/// it with [`LowerContext::pop_dict_scope`]. The pattern's alternative binds
/// the same variables ([`dict_binders`]).
pub(crate) fn open_scope<'a>(
    ctx: &mut LowerContext,
    pats: impl IntoIterator<Item = &'a Pat>,
    span: Span,
) -> bool {
    let mut found = Vec::new();
    for pat in pats {
        occurrences(ctx, pat, &mut found);
    }
    if found.is_empty() {
        return false;
    }
    ctx.push_dict_scope();
    for def_ref in found {
        let vars = fresh_binders(ctx, &def_ref, span);
        ctx.existential_dict_vars.insert(def_ref.span, vars.clone());
        register(ctx, &def_ref, &vars);
    }
    true
}

/// The variables an alternative for this occurrence binds its constructor's
/// dictionary fields to: those in scope for the right-hand side, if
/// [`open_scope`] made them.
pub(crate) fn dict_binders(ctx: &mut LowerContext, def_ref: &DefRef, span: Span) -> Vec<Var> {
    match ctx.existential_dict_vars.get(&def_ref.span) {
        Some(vars) => vars.clone(),
        None => fresh_binders(ctx, def_ref, span),
    }
}

/// The occurrence of an existential constructor at the head of `pat`.
pub(crate) fn head_occurrence<'a>(ctx: &LowerContext, pat: &'a Pat) -> Option<&'a DefRef> {
    match pat {
        Pat::Con(def_ref, _, _) | Pat::RecordCon(def_ref, _, _) => ctx
            .lookup_constructor_or_by_name(def_ref.def_id)
            .is_some_and(|info| info.existential_dict_count > 0)
            .then_some(def_ref),
        Pat::As(_, _, inner, _) | Pat::Ann(inner, _, _) => head_occurrence(ctx, inner),
        _ => None,
    }
}

fn fresh_binders(ctx: &mut LowerContext, def_ref: &DefRef, span: Span) -> Vec<Var> {
    let Some(info) = ctx.lookup_constructor_or_by_name(def_ref.def_id) else {
        return Vec::new();
    };
    let classes = info.existential_classes.clone();
    (0..info.existential_dict_count as usize)
        .map(|i| {
            let class = classes.get(i).map_or("", |c| c.as_str());
            ctx.fresh_var(&format!("$dict_{class}"), Ty::Error, span)
        })
        .collect()
}

/// Register `vars`, the dictionaries of the constructor at `def_ref`, in the
/// current scope: each at the type its constraint has in this pattern, when
/// the checker recorded it.
pub(crate) fn register(ctx: &mut LowerContext, def_ref: &DefRef, vars: &[Var]) {
    let Some(info) = ctx.lookup_constructor_or_by_name(def_ref.def_id).cloned() else {
        return;
    };
    let binds = field_bindings(ctx, def_ref, &info);
    let typed = info.existential_context.len() == vars.len();
    for (i, (class, var)) in info.existential_classes.iter().zip(vars).enumerate() {
        let args = binds
            .as_ref()
            .filter(|_| typed)
            .map(|binds| (&info.existential_context[i], binds))
            .filter(|(c, binds)| {
                c.class == *class
                    && c.args
                        .iter()
                        .all(|a| a.free_vars().iter().all(|v| binds.contains_key(&v.id)))
            })
            .map(|(c, binds)| -> Vec<Ty> {
                c.args.iter().map(|a| crate::substitute(a, binds)).collect()
            });
        match args {
            Some(args) if !args.is_empty() => ctx.register_dict_at(*class, args, var.clone()),
            _ => ctx.register_dict(*class, var.clone()),
        }
    }
}

/// What the constructor's type variables are at this occurrence, in a pattern
/// or an expression: its declared field types matched against the type the
/// checker recorded there.
pub(crate) fn field_bindings(
    ctx: &LowerContext,
    def_ref: &DefRef,
    info: &crate::context::ConstructorInfo,
) -> Option<FxHashMap<u32, Ty>> {
    let declared = if info.field_types.is_empty() {
        ctx.constructor_field_types(info.name)?.clone()
    } else {
        info.field_types.clone()
    };
    let mut occ = ctx.resolved_expr_ty_opt(def_ref.span)?;
    let mut binds = FxHashMap::default();
    for field in &declared {
        let Ty::Fun(arg, rest) = occ else {
            return None;
        };
        crate::expr::bind_type_vars(field, &arg, &mut binds);
        occ = *rest;
    }
    Some(binds)
}

/// Patterns' dictionaries collected on a path through a decision tree:
/// each occurrence met, with the variables its constructor's alternative
/// binds there.
pub(crate) type PathDicts = Vec<(DefRef, Vec<Var>)>;
