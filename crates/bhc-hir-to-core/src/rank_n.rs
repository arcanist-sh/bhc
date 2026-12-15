//! Higher-rank constrained arguments: a constructor field or function
//! parameter of type `forall vs. C => t` (vector's `Chunk Int (forall m.
//! (PrimMonad m, Vector v a) => Mutable v (PrimState m) a -> m ())`).
//!
//! The type checker's types have no place for a constraint under a
//! `forall`, so bhc-lower records these arguments in
//! `hir::Module::rank_n_contexts` and they are handled here, by dictionary
//! passing as for any constrained value:
//!
//! - where such an argument is given (`Chunk n (\v -> …)`), the value is
//!   wrapped in one lambda per constraint, and its body sees those
//!   dictionaries in scope;
//! - where a variable bound from such an argument is used (`Chunk _ f` …
//!   `f mv`), it is applied to the dictionaries for the types it is used
//!   at, read off the occurrence's type.
//!
//! Without this a class method in the value's body had no dictionary to
//! come from and reached code generation as a stub.

use bhc_core::{self as core, Var};
use bhc_hir::{self as hir, DefId, Expr, Item, Pat, RankNContext};
use bhc_span::Span;
use bhc_types::{Constraint, Ty};
use rustc_hash::FxHashMap;

use crate::context::LowerContext;

/// The variables bound directly by argument patterns at recorded positions:
/// `f` in `run (Chunk _ f) = …` and in `apply g = …` for a recorded
/// parameter, keyed by the variable's `DefId`.
pub(crate) fn collect_binders(
    module: &hir::Module,
    contexts: &FxHashMap<(DefId, usize), RankNContext>,
) -> FxHashMap<DefId, RankNContext> {
    let mut out = FxHashMap::default();
    if contexts.is_empty() {
        return out;
    }
    // Record fields by name, for record patterns.
    let mut field_index: FxHashMap<(DefId, bhc_intern::Symbol), usize> = FxHashMap::default();
    let mut add_con = |con: &hir::ConDef| {
        if let hir::ConFields::Named(fields) = &con.fields {
            for (i, f) in fields.iter().enumerate() {
                field_index.insert((con.id, f.name), i);
            }
        }
    };
    for item in &module.items {
        match item {
            Item::Data(d) => d.cons.iter().for_each(&mut add_con),
            Item::Newtype(n) => add_con(&n.con),
            _ => {}
        }
    }
    let mut walker = Walker {
        contexts,
        field_index: &field_index,
        out: &mut out,
    };
    for item in &module.items {
        match item {
            Item::Value(v) => walker.value_def(v),
            Item::Instance(i) => i.methods.iter().for_each(|m| walker.value_def(m)),
            Item::Class(c) => c.defaults.iter().for_each(|m| walker.value_def(m)),
            _ => {}
        }
    }
    out
}

struct Walker<'a> {
    contexts: &'a FxHashMap<(DefId, usize), RankNContext>,
    field_index: &'a FxHashMap<(DefId, bhc_intern::Symbol), usize>,
    out: &'a mut FxHashMap<DefId, RankNContext>,
}

impl Walker<'_> {
    fn bind(&mut self, owner: DefId, arg: usize, pat: &Pat) {
        let Some(rc) = self.contexts.get(&(owner, arg)) else {
            return;
        };
        let mut pat = pat;
        loop {
            match pat {
                Pat::Ann(inner, _, _) => pat = inner,
                Pat::As(_, id, _, _) | Pat::Var(_, id, _) => {
                    self.out.insert(*id, rc.clone());
                    return;
                }
                _ => return,
            }
        }
    }

    fn value_def(&mut self, v: &hir::ValueDef) {
        for eq in &v.equations {
            for (i, p) in eq.pats.iter().enumerate() {
                self.bind(v.id, i, p);
                self.pat(p);
            }
            for g in &eq.guards {
                self.expr(&g.cond);
            }
            self.expr(&eq.rhs);
        }
    }

    fn pat(&mut self, p: &Pat) {
        match p {
            Pat::Con(r, subs, _) => {
                for (i, s) in subs.iter().enumerate() {
                    self.bind(r.def_id, i, s);
                    self.pat(s);
                }
            }
            Pat::RecordCon(r, fields, _) => {
                for f in fields {
                    if let Some(&i) = self.field_index.get(&(r.def_id, f.name)) {
                        self.bind(r.def_id, i, &f.pat);
                    }
                    self.pat(&f.pat);
                }
            }
            Pat::As(_, _, inner, _) | Pat::Ann(inner, _, _) => self.pat(inner),
            Pat::Or(a, b, _) => {
                self.pat(a);
                self.pat(b);
            }
            Pat::View(e, inner, _) => {
                self.expr(e);
                self.pat(inner);
            }
            _ => {}
        }
    }

    fn binding(&mut self, b: &hir::Binding) {
        self.pat(&b.pat);
        self.expr(&b.rhs);
    }

    fn expr(&mut self, e: &Expr) {
        match e {
            Expr::App(f, x, _) => {
                self.expr(f);
                self.expr(x);
            }
            Expr::Lam(pats, body, _) => {
                pats.iter().for_each(|p| self.pat(p));
                self.expr(body);
            }
            Expr::Let(bs, body, _) => {
                bs.iter().for_each(|b| self.binding(b));
                self.expr(body);
            }
            Expr::Case(s, alts, _) => {
                self.expr(s);
                for a in alts {
                    self.pat(&a.pat);
                    a.guards.iter().for_each(|g| self.expr(&g.cond));
                    self.expr(&a.rhs);
                }
            }
            Expr::If(c, t, f, _) => {
                self.expr(c);
                self.expr(t);
                self.expr(f);
            }
            Expr::Tuple(es, _) | Expr::List(es, _) => es.iter().for_each(|e| self.expr(e)),
            Expr::Record(_, fs, _) => fs.iter().for_each(|f| self.expr(&f.value)),
            Expr::RecordUpdate(e, fs, _) => {
                self.expr(e);
                fs.iter().for_each(|f| self.expr(&f.value));
            }
            Expr::FieldAccess(e, _, _) | Expr::Ann(e, _, _) | Expr::TypeApp(e, _, _) => {
                self.expr(e);
            }
            _ => {}
        }
    }
}

/// The head of an application spine and the number of arguments applied
/// to it before the last: `Chunk n` is `(Chunk, 1)`, so the argument being
/// applied to it is at position 1.
fn spine_head(f: &Expr) -> Option<(DefId, usize)> {
    let mut head = f;
    let mut count = 0;
    loop {
        match head {
            Expr::App(g, _, _) => {
                head = g;
                count += 1;
            }
            Expr::Ann(inner, _, _) | Expr::TypeApp(inner, _, _) => head = inner,
            Expr::Con(r) | Expr::Var(r) => return Some((r.def_id, count)),
            _ => return None,
        }
    }
}

/// The record for the argument `x` given to `f` in `f x`, when `f` is an
/// application of a recorded constructor or function at that position.
pub(crate) fn context_for_arg(ctx: &LowerContext, f: &Expr) -> Option<RankNContext> {
    let (owner, arg) = spine_head(f)?;
    ctx.rank_n_context(owner, arg).cloned()
}

/// Lower `x`, given for a recorded argument, as `\$d1 … $dn -> x` with the
/// dictionaries in scope while `x` is lowered.
pub(crate) fn lower_abstracted(
    ctx: &mut LowerContext,
    rc: &RankNContext,
    x: &Expr,
) -> crate::LowerResult<core::Expr> {
    let span = x.span();
    let dicts: Vec<Var> = rc
        .constraints
        .iter()
        .map(|c| ctx.fresh_var(&format!("$drank{}", c.class.as_str()), Ty::Error, span))
        .collect();
    ctx.push_dict_scope();
    for (c, d) in rc.constraints.iter().zip(&dicts) {
        ctx.register_dict(c.class, d.clone());
    }
    let body = crate::expr::lower_expr(ctx, x);
    ctx.pop_dict_scope();
    let mut body = body?;
    for d in dicts.into_iter().rev() {
        body = core::Expr::Lam(d, Box::new(body), span);
    }
    Ok(body)
}

/// A use of a variable bound from a recorded argument, applied to the
/// dictionaries of its constraints at the types the occurrence instantiates
/// the `forall` at. A dictionary that cannot be built there comes from the
/// scope, as for any constrained value, or is the null placeholder.
pub(crate) fn apply_dictionaries(
    ctx: &mut LowerContext,
    rc: &RankNContext,
    var_expr: core::Expr,
    span: Span,
) -> core::Expr {
    let mut binds = FxHashMap::default();
    if let Some(occ) = ctx.resolved_expr_ty_opt(span) {
        if !crate::match_pattern(&rc.ty, &occ, &mut binds) {
            binds.clear();
        }
    }
    let mut result = var_expr;
    for c in &rc.constraints {
        let args: Vec<Ty> = c
            .args
            .iter()
            .map(|a| crate::substitute(a, &binds))
            .collect();
        let concrete = Constraint::new_multi(c.class, args.clone(), span);
        let dict = ctx
            .build_dictionary(&concrete, span)
            .or_else(|| {
                ctx.lookup_dict(c.class)
                    .map(|v| core::Expr::Var(v.clone(), span))
            })
            .unwrap_or_else(|| crate::context::null_dict_placeholder(c.class, &args, span));
        result = core::Expr::App(Box::new(result), Box::new(dict), span);
    }
    result
}
