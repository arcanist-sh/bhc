//! Arrow notation: `proc pat -> cmd` as ordinary arrow combinators.
//!
//! A command is translated under the list of the variables bound so far (its
//! *environment*) into an arrow whose input is the tuple of their values, as
//! Paterson's translation does:
//!
//! ```text
//! proc p -> c          arr (\p -> env) >>> ⟦c⟧
//! ⟦f -< e⟧             arr (\env -> e) >>> f
//! ⟦f -<< e⟧            arr (\env -> (f, e)) >>> app
//! ⟦do { p <- c; ss }⟧  arr (\env -> (env1, env2)) >>> first ⟦c⟧
//!                        >>> arr (\(p, env2) -> env') >>> ⟦do { ss }⟧
//! ⟦do { let ds; ss }⟧  arr (\env -> let ds in env') >>> ⟦do { ss }⟧
//! ⟦if e then a else b⟧ arr (\env -> if e then Left env1 else Right env2)
//!                        >>> (⟦a⟧ ||| ⟦b⟧)
//! ⟦case e of alts⟧     the same, with one injection for each alternative
//! ⟦c1 `op` c2⟧         ⟦c1⟧ `op` ⟦c2⟧
//! ```
//!
//! An environment holds only the variables that the rest of the command
//! mentions: an unused one could have an ambiguous type.
//!
//! The combinators are named through [`ALIAS`], a qualified import that the
//! module gets with its first `proc`, so they don't depend on what the module
//! itself imports.
//!
//! Not supported: `rec`, control operators in banana brackets, and commands
//! applied to arguments. Each is reported as a parse error.

use std::collections::HashSet;

use bhc_ast::{Alt, Decl, Expr, GuardedRhs, ImportDecl, ModuleName, Pat, Rhs, Stmt};
use bhc_intern::{Ident, Symbol};
use bhc_lexer::TokenKind;
use bhc_span::Span;

use crate::{ParseError, ParseResult, Parser};

/// The alias under which a module with arrow notation imports the names of
/// the translation. A program can't write it.
const ALIAS: &str = "Arrow$";

/// The variables a command can use, in the order of their tuple.
type Env = Vec<Symbol>;

/// The imports the translation's names need.
pub(crate) fn imports(span: Span) -> Vec<ImportDecl> {
    [["Control", "Arrow"], ["Data", "Either"]]
        .into_iter()
        .map(|parts| ImportDecl {
            module: ModuleName {
                parts: parts.into_iter().map(Symbol::intern).collect(),
                span,
            },
            qualified: true,
            alias: Some(alias(span)),
            spec: None,
            span,
        })
        .collect()
}

fn alias(span: Span) -> ModuleName {
    ModuleName {
        parts: vec![Symbol::intern(ALIAS)],
        span,
    }
}

fn unsupported(found: &str, span: Span) -> ParseError {
    ParseError::Unexpected {
        found: found.to_string(),
        expected: "an arrow command that bhc supports (`f -< e`, `f -<< e`, `do`, `let`, `if`, \
                   `case`, or an operator between commands)"
            .to_string(),
        span,
    }
}

/// Whether `op` is one of the two arrow tails.
fn is_tail(op: Ident) -> bool {
    matches!(op.as_str(), "-<" | "-<<")
}

/// `f -< e` with everything left of the tail as the arrow and everything
/// right of it as the argument. A tail binds weaker than every operator, but
/// the expression parser gives it a fixity: `a >>> b -< x` comes as
/// `a >>> (b -< x)` and `a -< b $ c` as `(a -< b) $ c`.
fn regroup(cmd: Expr) -> Expr {
    let Expr::Infix(lhs, op, rhs, span) = cmd else {
        return cmd;
    };
    if is_tail(op) {
        return Expr::Infix(lhs, op, rhs, span);
    }
    let lhs = match regroup(*lhs) {
        Expr::Infix(f, tail, e, _) if is_tail(tail) => {
            let arg = Expr::Infix(e.clone(), op, rhs.clone(), e.span().merge(rhs.span()));
            return Expr::Infix(f, tail, Box::new(arg), span);
        }
        lhs => lhs,
    };
    match regroup(*rhs) {
        Expr::Infix(f, tail, e, _) if is_tail(tail) => {
            let within = lhs.span().merge(f.span());
            let arrow = Expr::Infix(Box::new(lhs), op, f, within);
            Expr::Infix(Box::new(arrow), tail, e, span)
        }
        rhs => Expr::Infix(Box::new(lhs), op, Box::new(rhs), span),
    }
}

impl Parser<'_> {
    /// Translate `proc pat -> body`, which spans `within`.
    pub(crate) fn desugar_proc(&mut self, pat: Pat, body: Expr, within: Span) -> ParseResult<Expr> {
        self.uses_arrow_notation = true;
        // Types are recorded by span, so a generated node must not share one
        // with a node of the program, whose spans all start at a token.
        let starts = self
            .tokens
            .iter()
            .filter(|t| t.span.lo.0 >= within.lo.0 && t.span.lo.0 < within.hi.0)
            .map(|t| t.span.lo.0)
            .collect();
        let mut writer = Writer {
            parser: self,
            starts,
            within,
            next: (0, 0),
        };
        let bound = writer.bound_by(&pat)?;
        let env = writer.mentioned(&bound, body.span());
        let enter = writer.tuple(&env);
        let enter = writer.pure(pat, enter);
        let body = writer.command(&env, body)?;
        Ok(writer.then(enter, body))
    }
}

struct Writer<'p, 'src> {
    parser: &'p mut Parser<'src>,
    /// Where the program's own nodes can start.
    starts: HashSet<u32>,
    /// The `proc` expression.
    within: Span,
    /// The next span to try: its offset and its length.
    next: (u32, u32),
}

impl Writer<'_, '_> {
    /// A span that no other node has.
    fn span(&mut self) -> Span {
        let length = self.within.len();
        loop {
            let (offset, width) = self.next;
            if width > length {
                // More nodes than spans: can't happen with real programs.
                return self.within;
            }
            self.next = if offset + width < length {
                (offset + 1, width)
            } else {
                (0, width + 1)
            };
            let lo = self.within.lo.0 + offset;
            let hi = lo + width;
            let on_boundary = |at: u32| self.parser.src.is_char_boundary(at as usize);
            if self.starts.contains(&lo) || !on_boundary(lo) || !on_boundary(hi) {
                continue;
            }
            // A `proc` inside this one has taken some already.
            if self.parser.arrow_spans.insert((lo, hi)) {
                return Span::from_raw(lo, hi);
            }
        }
    }

    // --- Expressions ---

    fn combinator(&mut self, name: &str) -> Expr {
        let span = self.span();
        Expr::QualVar(alias(span), Ident::from_str(name), span)
    }

    fn app(&mut self, f: Expr, x: Expr) -> Expr {
        let span = self.span();
        Expr::App(Box::new(f), Box::new(x), span)
    }

    /// `a >>> b`
    fn then(&mut self, a: Expr, b: Expr) -> Expr {
        let compose = self.combinator(">>>");
        let first = self.app(compose, a);
        self.app(first, b)
    }

    /// `arr (\pat -> body)`
    fn pure(&mut self, pat: Pat, body: Expr) -> Expr {
        let span = self.span();
        let function = Expr::Lam(vec![pat], Box::new(body), span);
        let arr = self.combinator("arr");
        self.app(arr, function)
    }

    fn pair(&mut self, a: Expr, b: Expr) -> Expr {
        let span = self.span();
        Expr::Tuple(vec![a, b], span)
    }

    /// The values of `env`, as nested pairs.
    fn tuple(&mut self, env: &[Symbol]) -> Expr {
        let span = self.span();
        match env {
            [] => Expr::Tuple(Vec::new(), span),
            [only] => Expr::Var(Ident::new(*only), span),
            [first, rest @ ..] => {
                let first = Expr::Var(Ident::new(*first), span);
                let rest = self.tuple(rest);
                self.pair(first, rest)
            }
        }
    }

    /// The pattern that binds `env` again.
    fn tuple_pat(&mut self, env: &[Symbol]) -> Pat {
        let span = self.span();
        match env {
            [] => Pat::Wildcard(span),
            [only] => Pat::Var(Ident::new(*only), span),
            [first, rest @ ..] => {
                let first = Pat::Var(Ident::new(*first), span);
                let rest = self.tuple_pat(rest);
                Pat::Tuple(vec![first, rest], self.span())
            }
        }
    }

    /// `body` as a function of the environment.
    fn pure_in(&mut self, env: &[Symbol], body: Expr) -> Expr {
        let pat = self.tuple_pat(env);
        self.pure(pat, body)
    }

    // --- Commands ---

    fn command(&mut self, env: &Env, cmd: Expr) -> ParseResult<Expr> {
        match regroup(cmd) {
            Expr::Paren(inner, _) => self.command(env, *inner),
            Expr::Infix(arrow, op, arg, _) if op.as_str() == "-<" => {
                let input = self.pure_in(env, *arg);
                Ok(self.then(input, *arrow))
            }
            Expr::Infix(arrow, op, arg, _) if op.as_str() == "-<<" => {
                let input = self.pair(*arrow, *arg);
                let input = self.pure_in(env, input);
                let app = self.combinator("app");
                Ok(self.then(input, app))
            }
            Expr::Infix(a, op, b, span) => {
                let a = self.command(env, *a)?;
                let b = self.command(env, *b)?;
                Ok(Expr::Infix(Box::new(a), op, Box::new(b), span))
            }
            Expr::Do(stmts, span) => self.statements(env, stmts, span),
            Expr::Let(decls, body, _) => self.local(env, decls, *body),
            Expr::If(cond, yes, no, span) => {
                let (yes_env, no_env) = (
                    self.mentioned(env, yes.span()),
                    self.mentioned(env, no.span()),
                );
                let left = self.inject(0, 2, &yes_env);
                let right = self.inject(1, 2, &no_env);
                let choice = Expr::If(cond, Box::new(left), Box::new(right), span);
                let choose = self.pure_in(env, choice);
                let yes = self.command(&yes_env, *yes)?;
                let no = self.command(&no_env, *no)?;
                let branches = self.branches(vec![yes, no]);
                Ok(self.then(choose, branches))
            }
            Expr::Case(scrutinee, alts, span) => self.alternatives(env, *scrutinee, alts, span),
            other => Err(unsupported("expression", other.span())),
        }
    }

    /// `do { stmts }`, the block ending at `block`'s end.
    fn statements(&mut self, env: &Env, stmts: Vec<Stmt>, block: Span) -> ParseResult<Expr> {
        let mut stmts = stmts.into_iter();
        let Some(stmt) = stmts.next() else {
            return Err(unsupported("empty `do` block", block));
        };
        let rest: Vec<Stmt> = stmts.collect();
        let Some(next) = rest.first() else {
            return match stmt {
                Stmt::Qualifier(cmd, _) => self.command(env, cmd),
                Stmt::Generator(_, _, span) | Stmt::LetStmt(_, span) => Err(unsupported(
                    "statement that isn't a command at the end of a `do` block",
                    span,
                )),
            };
        };
        let next = match next {
            Stmt::Generator(_, _, span) | Stmt::Qualifier(_, span) | Stmt::LetStmt(_, span) => {
                span.to(block)
            }
        };
        let (pat, cmd) = match stmt {
            Stmt::LetStmt(decls, _) => {
                let mut after = env.clone();
                extend(&mut after, self.bound_by_decls(&decls)?);
                let after = self.mentioned(&after, next);
                let body = self.tuple(&after);
                let span = self.span();
                let bind = Expr::Let(decls, Box::new(body), span);
                let bind = self.pure_in(env, bind);
                let rest = self.statements(&after, rest, block)?;
                return Ok(self.then(bind, rest));
            }
            Stmt::Generator(pat, cmd, _) => (pat, cmd),
            Stmt::Qualifier(cmd, _) => (Pat::Wildcard(self.span()), cmd),
        };
        let bound = self.bound_by(&pat)?;
        let used = self.mentioned(env, cmd.span());
        let mut kept = self.mentioned(env, next);
        kept.retain(|name| !bound.contains(name));
        let mut after = kept.clone();
        extend(&mut after, bound);
        let after = self.mentioned(&after, next);

        // arr (\env -> (used, kept)) >>> first cmd
        //   >>> arr (\(pat, kept) -> after) >>> rest
        let (for_cmd, for_rest) = (self.tuple(&used), self.tuple(&kept));
        let split = self.pair(for_cmd, for_rest);
        let split = self.pure_in(env, split);
        let cmd = self.command(&used, cmd)?;
        let first = self.combinator("first");
        let cmd = self.app(first, cmd);
        let kept = self.tuple_pat(&kept);
        let result = Pat::Tuple(vec![pat, kept], self.span());
        let merged = self.tuple(&after);
        let merge = self.pure(result, merged);
        let rest = self.statements(&after, rest, block)?;
        let rest = self.then(merge, rest);
        let rest = self.then(cmd, rest);
        Ok(self.then(split, rest))
    }

    /// `let decls in body`
    fn local(&mut self, env: &Env, decls: Vec<Decl>, body: Expr) -> ParseResult<Expr> {
        let mut after = env.clone();
        extend(&mut after, self.bound_by_decls(&decls)?);
        let after = self.mentioned(&after, body.span());
        let values = self.tuple(&after);
        let span = self.span();
        let bind = Expr::Let(decls, Box::new(values), span);
        let bind = self.pure_in(env, bind);
        let body = self.command(&after, body)?;
        Ok(self.then(bind, body))
    }

    /// `case scrutinee of alts`: each right-hand side becomes the injection
    /// of its environment, and the branches run the commands.
    fn alternatives(
        &mut self,
        env: &Env,
        scrutinee: Expr,
        alts: Vec<Alt>,
        span: Span,
    ) -> ParseResult<Expr> {
        let count = alts
            .iter()
            .map(|alt| match &alt.rhs {
                Rhs::Simple(..) => 1,
                Rhs::Guarded(guarded, _) => guarded.len(),
            })
            .sum();
        if count == 0 {
            return Err(unsupported("`case` without alternatives", span));
        }
        let mut commands = Vec::with_capacity(count);
        let mut chosen = Vec::with_capacity(alts.len());
        for alt in alts {
            let mut scope = env.clone();
            extend(&mut scope, self.bound_by(&alt.pat)?);
            extend(&mut scope, self.bound_by_decls(&alt.wheres)?);
            let rhs = match alt.rhs {
                Rhs::Simple(cmd, rhs_span) => {
                    let choice = self.alternative(&scope, cmd, count, &mut commands)?;
                    Rhs::Simple(choice, rhs_span)
                }
                Rhs::Guarded(guarded, rhs_span) => {
                    let mut rhss = Vec::with_capacity(guarded.len());
                    for GuardedRhs { guards, body, span } in guarded {
                        let mut scope = scope.clone();
                        for guard in &guards {
                            if let bhc_ast::Guard::Pattern(pat, _, _) = guard {
                                extend(&mut scope, self.bound_by(pat)?);
                            }
                        }
                        let body = self.alternative(&scope, body, count, &mut commands)?;
                        rhss.push(GuardedRhs { guards, body, span });
                    }
                    Rhs::Guarded(rhss, rhs_span)
                }
            };
            chosen.push(Alt { rhs, ..alt });
        }
        let choice = Expr::Case(Box::new(scrutinee), chosen, span);
        let choose = self.pure_in(env, choice);
        let branches = self.branches(commands);
        Ok(self.then(choose, branches))
    }

    /// Translate one alternative's command into `commands`, and give the
    /// expression that chooses it.
    fn alternative(
        &mut self,
        scope: &Env,
        cmd: Expr,
        count: usize,
        commands: &mut Vec<Expr>,
    ) -> ParseResult<Expr> {
        let env = self.mentioned(scope, cmd.span());
        let choice = self.inject(commands.len(), count, &env);
        let cmd = self.command(&env, cmd)?;
        commands.push(cmd);
        Ok(choice)
    }

    /// The environment `env` as the input of branch `index` of `count`.
    fn inject(&mut self, index: usize, count: usize, env: &[Symbol]) -> Expr {
        let mut value = self.tuple(env);
        if index + 1 < count {
            value = self.injection("Left", value);
        }
        for _ in 0..index {
            value = self.injection("Right", value);
        }
        value
    }

    fn injection(&mut self, constructor: &str, value: Expr) -> Expr {
        let span = self.span();
        let constructor = Expr::QualCon(alias(span), Ident::from_str(constructor), span);
        self.app(constructor, value)
    }

    /// `c1 ||| (c2 ||| …)`, matching [`Self::inject`].
    fn branches(&mut self, commands: Vec<Expr>) -> Expr {
        let mut commands = commands.into_iter().rev();
        let last = commands.next().expect("a choice has a branch");
        commands.fold(last, |rest, cmd| {
            let either = self.combinator("|||");
            let either = self.app(either, cmd);
            self.app(either, rest)
        })
    }

    // --- Variables ---

    /// Those of `names` that the program text in `region` mentions. Names
    /// that are bound again there count too, which only makes a tuple longer.
    fn mentioned(&self, names: &[Symbol], region: Span) -> Env {
        let tokens = || {
            self.parser
                .tokens
                .iter()
                .filter(move |t| t.span.lo.0 >= region.lo.0 && t.span.hi.0 <= region.hi.0)
        };
        // `C {..}` as an expression mentions variables by its field names.
        let wildcard = tokens().any(|t| t.node.kind == TokenKind::DotDot);
        names
            .iter()
            .copied()
            .filter(|name| {
                wildcard
                    || tokens().any(|t| {
                        matches!(&t.node.kind,
                            TokenKind::Ident(s) | TokenKind::Operator(s) if s == name)
                    })
            })
            .collect()
    }

    fn bound_by(&self, pat: &Pat) -> ParseResult<Env> {
        let mut names = Vec::new();
        collect_pat(pat, &mut names)?;
        Ok(names)
    }

    fn bound_by_decls(&self, decls: &[Decl]) -> ParseResult<Env> {
        let mut names = Vec::new();
        for decl in decls {
            let Decl::FunBind(bind) = decl else {
                continue;
            };
            if bind.name.as_str() == "$patbind" {
                for pat in bind.clauses.iter().flat_map(|clause| &clause.pats) {
                    collect_pat(pat, &mut names)?;
                }
            } else {
                extend(&mut names, vec![bind.name.name]);
            }
        }
        Ok(names)
    }
}

fn extend(env: &mut Env, names: Env) {
    for name in names {
        if !env.contains(&name) {
            env.push(name);
        }
    }
}

fn collect_pat(pat: &Pat, names: &mut Env) -> ParseResult<()> {
    match pat {
        Pat::Wildcard(_) | Pat::Lit(..) => {}
        Pat::Var(name, _) => extend(names, vec![name.name]),
        Pat::Con(_, pats, _)
        | Pat::QualCon(_, _, pats, _)
        | Pat::Tuple(pats, _)
        | Pat::List(pats, _) => {
            for pat in pats {
                collect_pat(pat, names)?;
            }
        }
        Pat::Infix(a, _, b, _) => {
            collect_pat(a, names)?;
            collect_pat(b, names)?;
        }
        Pat::Record(_, fields, wildcard, span) | Pat::QualRecord(_, _, fields, wildcard, span) => {
            if *wildcard {
                // The parser doesn't know the fields it binds.
                return Err(unsupported(
                    "record wildcard pattern in arrow notation",
                    *span,
                ));
            }
            for field in fields {
                match &field.pat {
                    Some(pat) => collect_pat(pat, names)?,
                    None => extend(names, vec![field.name.name]),
                }
            }
        }
        Pat::As(name, pat, _) => {
            extend(names, vec![name.name]);
            collect_pat(pat, names)?;
        }
        Pat::Lazy(pat, _)
        | Pat::Bang(pat, _)
        | Pat::Paren(pat, _)
        | Pat::Ann(pat, _, _)
        | Pat::View(_, pat, _) => collect_pat(pat, names)?,
    }
    Ok(())
}
