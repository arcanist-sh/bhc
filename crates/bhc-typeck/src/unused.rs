//! Unused bindings: GHC's `-Wunused-matches`, `-Wunused-local-binds` and
//! `-Wunused-top-binds` (all in `-Wall`, #146).
//!
//! The analysis walks the module's HIR once, recording every variable a
//! pattern binds and every definition an expression refers to. A binding is
//! unused when nothing refers to it. Lowering can copy one source binding
//! into several places (a `where` binding into each clause of a function),
//! so bindings are grouped by name and source span: a group is unused only
//! when none of its copies is used.
//!
//! Not reported, as in GHC: names starting with `_`; record fields bound by
//! a pun or a `{..}` wildcard; bindings lowering generates (a `$` in the
//! name, or no source span); record field selectors, whose uses through
//! `{..}` and constructors this analysis does not see; and top-level
//! bindings of a module without an export list, which exports them all.

use bhc_diagnostics::Diagnostic;
use bhc_hir::{CaseAlt, DefId, Equation, Expr, Item, Module, Pat, ValueDef};
use bhc_intern::Symbol;
use bhc_span::Span;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::context::TyCtxt;

/// The kind of a binding, which decides its warning.
#[derive(Clone, Copy, PartialEq, Eq)]
enum BinderKind {
    /// A pattern variable of an equation, lambda or case alternative.
    Match,
    /// A `let` or `where` binding.
    Local,
}

/// Bindings and references collected from the module.
#[derive(Default)]
struct Usage {
    binders: Vec<(BinderKind, Symbol, DefId, Span)>,
    used: FxHashSet<DefId>,
}

impl Usage {
    fn bind(&mut self, kind: BinderKind, name: Symbol, id: DefId, span: Span) {
        self.binders.push((kind, name, id, span));
    }

    fn pat(&mut self, pat: &Pat, kind: BinderKind) {
        match pat {
            Pat::Var(name, id, span) => self.bind(kind, *name, *id, *span),
            Pat::As(name, id, inner, span) => {
                self.bind(kind, *name, *id, *span);
                self.pat(inner, kind);
            }
            Pat::Con(_, args, _) => args.iter().for_each(|p| self.pat(p, kind)),
            Pat::RecordCon(_, fields, _) => {
                for field in fields {
                    // `C { x }` and `C { .. }` bind the field's own name;
                    // GHC does not report those.
                    if !matches!(&field.pat, Pat::Var(name, _, _) if *name == field.name) {
                        self.pat(&field.pat, kind);
                    }
                }
            }
            Pat::Or(left, right, _) => {
                self.pat(left, kind);
                self.pat(right, kind);
            }
            Pat::Ann(inner, _, _) => self.pat(inner, kind),
            Pat::View(expr, inner, _) => {
                self.expr(expr);
                self.pat(inner, kind);
            }
            Pat::Wild(_) | Pat::Lit(..) | Pat::Error(_) => {}
        }
    }

    fn equation(&mut self, equation: &Equation) {
        for pat in &equation.pats {
            self.pat(pat, BinderKind::Match);
        }
        for guard in &equation.guards {
            self.expr(&guard.cond);
        }
        self.expr(&equation.rhs);
    }

    fn value_def(&mut self, def: &ValueDef) {
        for equation in &def.equations {
            self.equation(equation);
        }
    }

    fn alt(&mut self, alt: &CaseAlt) {
        self.pat(&alt.pat, BinderKind::Match);
        for guard in &alt.guards {
            self.expr(&guard.cond);
        }
        self.expr(&alt.rhs);
    }

    fn expr(&mut self, expr: &Expr) {
        match expr {
            Expr::Var(def_ref) => {
                self.used.insert(def_ref.def_id);
            }
            Expr::Lit(..) | Expr::Con(_) | Expr::Error(_) => {}
            Expr::App(f, a, _) => {
                self.expr(f);
                self.expr(a);
            }
            Expr::Lam(pats, body, _) => {
                for pat in pats {
                    self.pat(pat, BinderKind::Match);
                }
                self.expr(body);
            }
            Expr::Let(bindings, body, _) => {
                for binding in bindings {
                    self.pat(&binding.pat, BinderKind::Local);
                    self.expr(&binding.rhs);
                }
                self.expr(body);
            }
            Expr::Case(scrutinee, alts, _) => {
                self.expr(scrutinee);
                alts.iter().for_each(|alt| self.alt(alt));
            }
            Expr::If(c, t, e, _) => {
                self.expr(c);
                self.expr(t);
                self.expr(e);
            }
            Expr::Tuple(items, _) | Expr::List(items, _) => {
                items.iter().for_each(|e| self.expr(e));
            }
            Expr::Record(_, fields, _) => fields.iter().for_each(|f| self.expr(&f.value)),
            Expr::RecordUpdate(record, fields, _) => {
                self.expr(record);
                fields.iter().for_each(|f| self.expr(&f.value));
            }
            Expr::FieldAccess(record, _, _)
            | Expr::Ann(record, _, _)
            | Expr::TypeApp(record, _, _) => self.expr(record),
        }
    }
}

/// Whether a binding's name is one GHC would report: written by the
/// programmer, and not marked unused with a leading `_`.
fn reportable(name: Symbol, span: Span) -> bool {
    let name = name.as_str();
    !span.is_dummy() && !name.starts_with('_') && !name.contains('$')
}

impl TyCtxt {
    /// Warnings for the module's unused bindings, with codes `W0010`
    /// (`-Wunused-top-binds`), `W0011` (`-Wunused-local-binds`) and `W0012`
    /// (`-Wunused-matches`). The driver shows them only when those flags
    /// (or `-Wall`) are on.
    #[must_use]
    pub fn unused_binding_warnings(&self, hir: &Module) -> Vec<Diagnostic> {
        let mut usage = Usage::default();
        let mut top_level: Vec<&ValueDef> = Vec::new();
        // Names a foreign declaration mentions: a `foreign export` makes
        // its binding used from outside.
        let mut foreign: FxHashSet<Symbol> = FxHashSet::default();
        for item in &hir.items {
            match item {
                Item::Value(def) => {
                    top_level.push(def);
                    usage.value_def(def);
                }
                Item::Instance(instance) => {
                    instance.methods.iter().for_each(|m| usage.value_def(m));
                }
                Item::Class(class) => class.defaults.iter().for_each(|d| usage.value_def(d)),
                Item::PatternSynonym(synonym) => {
                    // Only its references: its variables are its arguments.
                    let binders = usage.binders.len();
                    usage.pat(&synonym.pattern, BinderKind::Match);
                    usage.binders.truncate(binders);
                }
                Item::Foreign(decl) => {
                    foreign.insert(decl.name);
                }
                _ => {}
            }
        }

        let mut warnings = Vec::new();

        // Matches and local bindings, grouped by name and source span.
        let mut groups: FxHashMap<(Symbol, Span), (BinderKind, bool)> = FxHashMap::default();
        let mut order: Vec<(Symbol, Span)> = Vec::new();
        for (kind, name, id, span) in &usage.binders {
            if !reportable(*name, *span) {
                continue;
            }
            let used = usage.used.contains(id);
            groups
                .entry((*name, *span))
                .and_modify(|(_, any_used)| *any_used |= used)
                .or_insert_with(|| {
                    order.push((*name, *span));
                    (*kind, used)
                });
        }
        for key in order {
            let (kind, used) = groups[&key];
            if used {
                continue;
            }
            let (name, span) = key;
            let (code, what) = match kind {
                BinderKind::Match => ("W0012", "pattern variable"),
                BinderKind::Local => ("W0011", "local binding"),
            };
            warnings.push(
                Diagnostic::warning(format!("unused {what} `{}`", name.as_str()))
                    .with_code(code)
                    .with_label(self.full_span(span), "defined here but never used")
                    .with_note(format!(
                        "if it is meant to be unused, name it `_{}` or `_`",
                        name.as_str()
                    )),
            );
        }

        // Top-level bindings: only a module with an export list hides any.
        if let Some(exports) = &hir.exports {
            let exported: FxHashSet<&str> = exports
                .iter()
                .map(|e| e.name.as_str().rsplit('.').next().unwrap_or(""))
                .collect();
            for def in top_level {
                let name = def.name.as_str();
                if !reportable(def.name, def.span)
                    || exported.contains(name)
                    || name == "main"
                    || foreign.contains(&def.name)
                    || usage.used.contains(&def.id)
                    || self.is_field_selector(def)
                {
                    continue;
                }
                let lo = def.span.lo.0;
                let len = u32::try_from(name.len()).unwrap_or(0);
                let at_name = if def.span.len() < len {
                    def.span
                } else {
                    Span::from_raw(lo, lo + len)
                };
                warnings.push(
                    Diagnostic::warning(format!("unused top-level binding `{name}`"))
                        .with_code("W0010")
                        .with_label(self.full_span(at_name), "defined here but never used")
                        .with_note(
                            "it is not exported and nothing in the module uses it".to_string(),
                        ),
                );
            }
        }
        warnings
    }
}
