//! Bang patterns and lazy patterns, rewritten on the syntax tree.
//!
//! `!p` evaluates its argument before the right-hand side is chosen, `~p`
//! matches only when one of its variables is used. Neither has a form in the
//! HIR; both are written out here in terms of `seq` and of lazy pattern
//! bindings, as the Haskell report defines them:
//!
//! ```text
//! f !x = e                  f x = seq x e
//! f !x | g = e              f x | seq x True, g = e
//! f ~(a, b) = e             f v = e where (a, b) = v
//! \ ~(a, b) -> e            \v -> let (a, b) = v in e
//! do { !x <- m; s }         do { x <- m; seq x (do { s }) }
//! let !x = e in b           let x = e in seq x b
//! let !(a, b) = e in b      case e of (a, b) -> b
//! ```
//!
//! A bang on a constructor or literal pattern adds nothing to the match, and
//! is dropped.

use bhc_ast::{
    Alt, ArithSeq, Clause, Decl, Expr, FieldBind, FieldPat, FunBind, Guard, GuardedRhs, Module,
    Pat, Rhs, Stmt,
};
use bhc_intern::Ident;
use bhc_span::Span;

/// The name `seq` is written with here: always the Prelude's, whatever the
/// module defines or hides. Bound by the lowering context
/// (see its `builtin_ref`).
pub(crate) const SEQ_NAME: &str = "builtin$seq";

/// Rewrite every bang and lazy pattern of the module.
pub(crate) fn expand_strictness_patterns(module: &mut Module) {
    let mut pass = Expander { next: 0 };
    pass.decls(&mut module.decls);
}

/// What the patterns of one match ask of its right-hand side.
#[derive(Default)]
struct Demands {
    /// Variables to evaluate first, each with its bang pattern's span.
    forced: Vec<(Ident, Span, Span)>,
    /// The lazy patterns' bindings, `p = v`.
    lazy: Vec<Decl>,
}

struct Expander {
    /// Number of variables made so far.
    next: usize,
}

impl Expander {
    fn fresh(&mut self, what: &str) -> Ident {
        self.next += 1;
        Ident::from_str(&format!("${what}_{}", self.next))
    }

    fn decls(&mut self, decls: &mut [Decl]) {
        for decl in decls {
            match decl {
                Decl::FunBind(bind) => self.fun_bind(bind),
                Decl::ClassDecl(class) => self.decls(&mut class.methods),
                Decl::InstanceDecl(instance) => self.decls(&mut instance.methods),
                _ => {}
            }
        }
    }

    fn fun_bind(&mut self, bind: &mut FunBind) {
        let is_pattern_binding = bind.name.name.as_str() == "$patbind";
        for clause in &mut bind.clauses {
            let mut demands = Demands::default();
            if is_pattern_binding {
                // Already lazy; a bang on the whole was taken off by
                // `local_decls`. One inside (`(a, !b) = e`) would run with
                // the match, whenever that happens; it is dropped, which
                // only makes the binding lazier.
                let mut inner = Demands::default();
                for pat in &mut clause.pats {
                    strip_lazy(pat);
                    self.pat(pat, &mut inner);
                }
            } else {
                for pat in &mut clause.pats {
                    self.pat(pat, &mut demands);
                }
            }
            self.match_rhs(&mut clause.rhs, &mut clause.wheres, demands);
        }
    }

    /// A match's right-hand side and `where`, under its patterns' demands.
    fn match_rhs(&mut self, rhs: &mut Rhs, wheres: &mut Vec<Decl>, demands: Demands) {
        let mut forced = demands.forced;
        forced.extend(self.local_decls(wheres));
        wheres.extend(demands.lazy);
        match rhs {
            Rhs::Simple(body, _) => {
                self.expr(body);
                force_before(body, &forced);
            }
            Rhs::Guarded(alternatives, _) => {
                for GuardedRhs { guards, body, .. } in alternatives.iter_mut() {
                    self.guards(guards);
                    self.expr(body);
                }
                if let Some(first) = alternatives.first_mut() {
                    let forcing = forced.iter().map(force_guard);
                    first.guards.splice(0..0, forcing);
                }
            }
        }
    }

    fn guards(&mut self, guards: &mut Vec<Guard>) {
        let mut out = Vec::with_capacity(guards.len());
        for mut guard in std::mem::take(guards) {
            let mut demands = Demands::default();
            match &mut guard {
                Guard::Pattern(pat, e, _) => {
                    self.expr(e);
                    strip_lazy(pat);
                    self.pat(pat, &mut demands);
                }
                Guard::Expr(e, _) => self.expr(e),
            }
            out.push(guard);
            out.extend(demands.forced.iter().map(force_guard));
        }
        *guards = out;
    }

    /// The bindings of a `let` or `where`; the variables its bangs force.
    fn local_decls(&mut self, decls: &mut [Decl]) -> Vec<(Ident, Span, Span)> {
        let mut forced = Vec::new();
        for decl in decls.iter_mut() {
            let Decl::FunBind(bind) = decl else { continue };
            let Some(Pat::Bang(inner, bang)) = whole_pattern(bind) else {
                continue;
            };
            let bang = *bang;
            let inner = unparen(inner).clone();
            let span = inner.span();
            match inner {
                Pat::Var(name, _) => {
                    // `!x = e` is the variable's binding.
                    bind.name = name;
                    bind.clauses[0].pats.clear();
                    forced.push((name, span, bang));
                }
                Pat::As(name, _, _) => {
                    forced.push((name, span, bang));
                    bind.clauses[0].pats = vec![inner];
                }
                other => {
                    let name = self.fresh("bang");
                    forced.push((name, span, bang));
                    bind.clauses[0].pats = vec![Pat::As(name, Box::new(other), span)];
                }
            }
        }
        self.decls(decls);
        forced
    }

    fn exprs(&mut self, es: &mut [Expr]) {
        for e in es {
            self.expr(e);
        }
    }

    fn fields(&mut self, fields: &mut [FieldBind]) {
        for e in fields.iter_mut().filter_map(|f| f.value.as_mut()) {
            self.expr(e);
        }
    }

    fn expr(&mut self, e: &mut Expr) {
        match e {
            Expr::Var(..)
            | Expr::QualVar(..)
            | Expr::Con(..)
            | Expr::QualCon(..)
            | Expr::Lit(..)
            | Expr::Wildcard(_) => {}
            Expr::App(f, x, _) | Expr::Infix(f, _, x, _) => {
                self.expr(f);
                self.expr(x);
            }
            Expr::Lam(pats, body, _) => {
                let mut demands = Demands::default();
                for pat in pats {
                    self.pat(pat, &mut demands);
                }
                self.expr(body);
                force_before(body, &demands.forced);
                let_before(body, demands.lazy);
            }
            Expr::Let(decls, body, span) => {
                self.expr(body);
                if let Some((pat, scrutinee)) = strict_match(decls) {
                    *e = self.case_of(pat, scrutinee, (**body).clone(), *span);
                    return;
                }
                let forced = self.local_decls(decls);
                force_before(body, &forced);
            }
            Expr::If(c, t, f, _) => {
                self.expr(c);
                self.expr(t);
                self.expr(f);
            }
            Expr::Case(scrutinee, alts, _) => {
                self.expr(scrutinee);
                for alt in alts {
                    self.alt(alt);
                }
            }
            Expr::Do(stmts, _) => self.do_stmts(stmts),
            Expr::Tuple(es, _) | Expr::List(es, _) => self.exprs(es),
            Expr::ArithSeq(seq, _) => match seq {
                ArithSeq::From(a) => self.expr(a),
                ArithSeq::FromThen(a, b) | ArithSeq::FromTo(a, b) => {
                    self.expr(a);
                    self.expr(b);
                }
                ArithSeq::FromThenTo(a, b, c) => {
                    self.expr(a);
                    self.expr(b);
                    self.expr(c);
                }
            },
            Expr::ListComp(body, stmts, _) => {
                self.comprehension_stmts(stmts);
                self.expr(body);
            }
            Expr::RecordCon(_, fields, _, _) | Expr::QualRecordCon(_, _, fields, _, _) => {
                self.fields(fields);
            }
            Expr::RecordUpd(record, fields, _) => {
                self.expr(record);
                self.fields(fields);
            }
            Expr::Neg(a, _)
            | Expr::Paren(a, _)
            | Expr::Ann(a, _, _)
            | Expr::TypeApp(a, _, _)
            | Expr::Lazy(a, _) => self.expr(a),
        }
    }

    fn alt(&mut self, alt: &mut Alt) {
        let mut demands = Demands::default();
        self.pat(&mut alt.pat, &mut demands);
        self.match_rhs(&mut alt.rhs, &mut alt.wheres, demands);
    }

    /// `case scrutinee of pat -> body`, with `body` already rewritten.
    fn case_of(&mut self, mut pat: Pat, mut scrutinee: Expr, mut body: Expr, span: Span) -> Expr {
        self.expr(&mut scrutinee);
        let mut demands = Demands::default();
        self.pat(&mut pat, &mut demands);
        force_before(&mut body, &demands.forced);
        let_before(&mut body, demands.lazy);
        let body_span = body.span();
        let alt = Alt {
            pat,
            rhs: Rhs::Simple(body, body_span),
            wheres: Vec::new(),
            span,
        };
        Expr::Case(Box::new(scrutinee), vec![alt], span)
    }

    fn do_stmts(&mut self, stmts: &mut Vec<Stmt>) {
        let mut i = 0;
        while i < stmts.len() {
            match &mut stmts[i] {
                Stmt::Qualifier(e, _) => self.expr(e),
                Stmt::Generator(pat, e, span) => {
                    self.expr(e);
                    let span = *span;
                    let mut demands = Demands::default();
                    self.pat(pat, &mut demands);
                    if !demands.lazy.is_empty() {
                        i += 1;
                        stmts.insert(i, Stmt::LetStmt(demands.lazy, span));
                    }
                    if !demands.forced.is_empty() {
                        self.rest_of_do(stmts, i + 1, &demands.forced);
                        return;
                    }
                }
                Stmt::LetStmt(decls, span) => {
                    let span = *span;
                    if let Some((pat, scrutinee)) = strict_match(decls) {
                        // With nothing after it, the `let` is an error that
                        // lowering reports.
                        if let Some(rest) = self.take_rest(stmts, i + 1) {
                            stmts.truncate(i);
                            let e = self.case_of(pat, scrutinee, rest, span);
                            stmts.push(Stmt::Qualifier(e, span));
                        }
                        return;
                    }
                    let forced = self.local_decls(decls);
                    if !forced.is_empty() {
                        self.rest_of_do(stmts, i + 1, &forced);
                        return;
                    }
                }
            }
            i += 1;
        }
    }

    /// Take the statements from `at` on as one rewritten `do` expression.
    fn take_rest(&mut self, stmts: &mut Vec<Stmt>, at: usize) -> Option<Expr> {
        if at >= stmts.len() {
            return None;
        }
        let mut rest = stmts.split_off(at);
        self.do_stmts(&mut rest);
        if let [Stmt::Qualifier(only, _)] = rest.as_slice() {
            return Some(only.clone());
        }
        let span = stmt_span(rest.first()?).to(stmt_span(rest.last()?));
        Some(Expr::Do(rest, span))
    }

    /// Make the statements from `at` on one `do` expression that evaluates
    /// `forced` first.
    fn rest_of_do(&mut self, stmts: &mut Vec<Stmt>, at: usize, forced: &[(Ident, Span, Span)]) {
        if let Some(mut rest) = self.take_rest(stmts, at) {
            let span = rest.span();
            force_before(&mut rest, forced);
            stmts.push(Stmt::Qualifier(rest, span));
        }
    }

    fn comprehension_stmts(&mut self, stmts: &mut Vec<Stmt>) {
        let mut out = Vec::with_capacity(stmts.len());
        for mut stmt in std::mem::take(stmts) {
            let mut demands = Demands::default();
            let span = stmt_span(&stmt);
            match &mut stmt {
                Stmt::Qualifier(e, _) => self.expr(e),
                Stmt::Generator(pat, e, _) => {
                    self.expr(e);
                    self.pat(pat, &mut demands);
                }
                Stmt::LetStmt(decls, _) => demands.forced = self.local_decls(decls),
            }
            out.push(stmt);
            if !demands.lazy.is_empty() {
                out.push(Stmt::LetStmt(demands.lazy, span));
            }
            out.extend(demands.forced.iter().map(|f| {
                let (e, at) = force_test(f);
                Stmt::Qualifier(e, at)
            }));
        }
        *stmts = out;
    }

    fn pats(&mut self, pats: &mut [Pat], demands: &mut Demands) {
        for pat in pats {
            self.pat(pat, demands);
        }
    }

    fn field_pats(&mut self, fields: &mut [FieldPat], demands: &mut Demands) {
        for pat in fields.iter_mut().filter_map(|f| f.pat.as_mut()) {
            self.pat(pat, demands);
        }
    }

    fn pat(&mut self, pat: &mut Pat, demands: &mut Demands) {
        match pat {
            Pat::Wildcard(_) | Pat::Var(..) | Pat::Lit(..) => {}
            Pat::Con(_, pats, _)
            | Pat::QualCon(_, _, pats, _)
            | Pat::Tuple(pats, _)
            | Pat::List(pats, _) => self.pats(pats, demands),
            Pat::Infix(l, _, r, _) => {
                self.pat(l, demands);
                self.pat(r, demands);
            }
            Pat::Record(_, fields, _, _) | Pat::QualRecord(_, _, fields, _, _) => {
                self.field_pats(fields, demands);
            }
            Pat::As(_, inner, _) | Pat::Paren(inner, _) | Pat::Ann(inner, _, _) => {
                self.pat(inner, demands);
            }
            Pat::View(e, inner, _) => {
                self.expr(e);
                self.pat(inner, demands);
            }
            Pat::Lazy(inner, span) => {
                let span = *span;
                let mut inner = std::mem::replace(inner.as_mut(), Pat::Wildcard(span));
                strip_lazy(&mut inner);
                if matches!(unparen(&inner), Pat::Var(..) | Pat::Wildcard(_)) {
                    *pat = inner;
                    return;
                }
                // Bangs inside wait until the pattern is matched at all.
                self.pat(&mut inner, &mut Demands::default());
                let name = self.fresh("lazy");
                demands.lazy.push(Decl::FunBind(FunBind {
                    doc: None,
                    name: Ident::from_str("$patbind"),
                    clauses: vec![Clause {
                        pats: vec![inner],
                        rhs: Rhs::Simple(Expr::Var(name, span), span),
                        wheres: Vec::new(),
                        span,
                    }],
                    span,
                }));
                *pat = Pat::Var(name, span);
            }
            Pat::Bang(inner, span) => {
                let bang = *span;
                let mut inner = std::mem::replace(inner.as_mut(), Pat::Wildcard(bang));
                self.pat(&mut inner, demands);
                if matches!(unparen(&inner), Pat::Wildcard(_)) {
                    let at = inner.span();
                    inner = Pat::Var(self.fresh("bang"), at);
                }
                if let Some((name, at)) = pattern_variable(&inner) {
                    demands.forced.push((name, at, bang));
                }
                *pat = inner;
            }
        }
    }
}

/// The variable a pattern is, under parentheses and annotations.
fn pattern_variable(pat: &Pat) -> Option<(Ident, Span)> {
    match pat {
        Pat::Var(name, span) => Some((*name, *span)),
        Pat::Paren(inner, _) | Pat::Ann(inner, _, _) => pattern_variable(inner),
        _ => None,
    }
}

fn unparen(pat: &Pat) -> &Pat {
    match pat {
        Pat::Paren(inner, _) => unparen(inner),
        _ => pat,
    }
}

/// Take `~` off a pattern whose match is lazy already.
fn strip_lazy(pat: &mut Pat) {
    while let Pat::Lazy(inner, _) = unparen(pat) {
        *pat = (**inner).clone();
    }
}

/// The pattern of a pattern binding.
fn whole_pattern(bind: &FunBind) -> Option<&Pat> {
    match bind.clauses.as_slice() {
        [clause] if bind.name.name.as_str() == "$patbind" => clause.pats.first().map(unparen),
        _ => None,
    }
}

/// `!p = e` alone in its group, `p` not a variable: the pattern and `e`.
/// The match happens before the body, so it is a `case`.
fn strict_match(decls: &[Decl]) -> Option<(Pat, Expr)> {
    let [Decl::FunBind(bind)] = decls else {
        return None;
    };
    let Pat::Bang(inner, _) = whole_pattern(bind)? else {
        return None;
    };
    let clause = &bind.clauses[0];
    let Rhs::Simple(e, _) = &clause.rhs else {
        return None;
    };
    if !clause.wheres.is_empty()
        || matches!(
            unparen(inner),
            Pat::Var(..) | Pat::Wildcard(_) | Pat::As(..) | Pat::Lazy(..) | Pat::Ann(..)
        )
    {
        return None;
    }
    Some((unparen(inner).clone(), e.clone()))
}

fn stmt_span(stmt: &Stmt) -> Span {
    match stmt {
        Stmt::Generator(_, _, s) | Stmt::Qualifier(_, s) | Stmt::LetStmt(_, s) => *s,
    }
}

/// `seq x`, with a span of its own for each part: types are recorded by span.
fn seq_of(&(name, at, bang): &(Ident, Span, Span)) -> Expr {
    let seq_at = Span::from_raw(bang.lo.0, bang.lo.0 + 1);
    Expr::App(
        Box::new(Expr::Var(Ident::from_str(SEQ_NAME), seq_at)),
        Box::new(Expr::Var(name, at)),
        bang,
    )
}

/// `seq x True`, and its span.
fn force_test(forced: &(Ident, Span, Span)) -> (Expr, Span) {
    let bang = forced.2;
    let whole = Span::from_raw(bang.lo.0, bang.lo.0);
    let yes = Expr::Con(
        Ident::from_str("True"),
        Span::from_raw(bang.hi.0, bang.hi.0),
    );
    let test = Expr::App(Box::new(seq_of(forced)), Box::new(yes), whole);
    (test, whole)
}

fn force_guard(forced: &(Ident, Span, Span)) -> Guard {
    let (e, span) = force_test(forced);
    Guard::Expr(e, span)
}

/// `body` becomes `seq x1 (seq x2 body)`.
fn force_before(body: &mut Expr, forced: &[(Ident, Span, Span)]) {
    for f in forced.iter().rev() {
        let span = body.span();
        let inner = std::mem::replace(body, Expr::Wildcard(span));
        *body = Expr::App(Box::new(seq_of(f)), Box::new(inner), span);
    }
}

/// `body` becomes `let decls in body`.
fn let_before(body: &mut Expr, decls: Vec<Decl>) {
    if decls.is_empty() {
        return;
    }
    let span = body.span();
    let inner = std::mem::replace(body, Expr::Wildcard(span));
    *body = Expr::Let(decls, Box::new(inner), span);
}
