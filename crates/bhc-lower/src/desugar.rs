//! Desugaring pass for syntactic sugar.
//!
//! This module handles the expansion of surface syntax constructs into
//! simpler HIR forms:
//!
//! - **Do-notation**: `do { x <- e1; e2 }` -> `e1 >>= \x -> e2`
//! - **List comprehensions**: `[e | x <- xs, p]` -> `concatMap (\x -> if p then [e] else []) xs`
//! - **If expressions**: Already have HIR representation
//! - **Guards**: Converted to case expressions with boolean matching

use bhc_ast as ast;
use bhc_hir as hir;
use bhc_intern::Symbol;
use bhc_span::Span;

use crate::context::{DefKind, LowerContext};
use crate::resolve::bind_pattern;

/// Desugar do-notation into monadic bind and sequence operations.
///
/// ```haskell
/// do { x <- e1; e2 }
/// -- becomes --
/// e1 >>= \x -> e2
///
/// do { e1; e2 }
/// -- becomes --
/// e1 >> e2
///
/// do { let x = e1; e2 }
/// -- becomes --
/// let x = e1 in e2
/// ```
pub fn desugar_do(
    ctx: &mut LowerContext,
    stmts: &[ast::Stmt],
    span: Span,
    lower_expr: impl Fn(&mut LowerContext, &ast::Expr) -> hir::Expr,
    lower_pat: impl Fn(&mut LowerContext, &ast::Pat) -> hir::Pat,
) -> hir::Expr {
    if stmts.is_empty() {
        // Empty do block - this is an error, but we handle it gracefully
        return hir::Expr::Error(span);
    }

    desugar_do_stmts(ctx, stmts, span, &lower_expr, &lower_pat)
}

fn desugar_do_stmts(
    ctx: &mut LowerContext,
    stmts: &[ast::Stmt],
    span: Span,
    lower_expr: &impl Fn(&mut LowerContext, &ast::Expr) -> hir::Expr,
    lower_pat: &impl Fn(&mut LowerContext, &ast::Pat) -> hir::Pat,
) -> hir::Expr {
    match stmts {
        // The statements ran out after a `x <- e` or a `let`: the block has
        // no result. It used to compile, and the program stopped with a
        // pattern match failure where the block ended.
        [] => {
            ctx.error(crate::LowerError::DoWithoutResult { span });
            hir::Expr::Error(span)
        }

        // Final statement must be an expression (Qualifier)
        [ast::Stmt::Qualifier(e, _)] => lower_expr(ctx, e),

        // Generator: x <- e
        [ast::Stmt::Generator(pat, expr, stmt_span), rest @ ..] => {
            let e = lower_expr(ctx, expr);
            // Enter a new scope for the pattern variable
            ctx.enter_scope();
            // Bind pattern variables before lowering
            bind_pattern(ctx, pat);
            let p = lower_pat(ctx, pat);
            let body = desugar_do_stmts(ctx, rest, span, lower_expr, lower_pat);
            ctx.exit_scope();

            // e >>= \p -> body
            let bind_sym = Symbol::intern(">>=");
            let bind_ref = make_var_ref(ctx, bind_sym, *stmt_span);

            let lambda = hir::Expr::Lam(vec![p], Box::new(body), span);
            let bind_app = hir::Expr::App(Box::new(bind_ref), Box::new(e), *stmt_span);
            hir::Expr::App(Box::new(bind_app), Box::new(lambda), span)
        }

        // Qualifier (not the last one): e; ...
        [ast::Stmt::Qualifier(expr, stmt_span), rest @ ..] => {
            let e = lower_expr(ctx, expr);
            let body = desugar_do_stmts(ctx, rest, span, lower_expr, lower_pat);

            // e >> body
            let seq_sym = Symbol::intern(">>");
            let seq_ref = make_var_ref(ctx, seq_sym, *stmt_span);

            let seq_app = hir::Expr::App(Box::new(seq_ref), Box::new(e), *stmt_span);
            hir::Expr::App(Box::new(seq_app), Box::new(body), span)
        }

        // Let statement: let x = e
        [ast::Stmt::LetStmt(decls, stmt_span), rest @ ..] => {
            // Enter scope and bind let variables BEFORE processing the rest
            ctx.enter_scope();
            pre_bind_let_decls(ctx, decls);
            let body = desugar_do_stmts(ctx, rest, span, lower_expr, lower_pat);
            let result = desugar_let_decls(ctx, decls, body, *stmt_span);
            ctx.exit_scope();
            result
        }
    }
}

/// Pre-bind let declaration names into the current scope.
/// This must be called before desugaring the body that uses these bindings.
fn pre_bind_let_decls(ctx: &mut LowerContext, decls: &[ast::Decl]) {
    for decl in decls {
        if let ast::Decl::FunBind(fun_bind) = decl {
            // Handle pattern bindings: let (x, y) = expr
            if fun_bind.name.name.as_str() == "$patbind"
                && fun_bind.clauses.len() == 1
                && fun_bind.clauses[0].pats.len() == 1
            {
                bind_pattern(ctx, &fun_bind.clauses[0].pats[0]);
            } else {
                // Simple and function bindings: bind the function name
                let def_id = ctx.fresh_def_id();
                ctx.define(def_id, fun_bind.name.name, DefKind::PatVar, fun_bind.span);
                ctx.bind_value(fun_bind.name.name, def_id);
            }
        }
    }
}

/// Desugar let declarations into HIR let bindings.
fn desugar_let_decls(
    ctx: &mut LowerContext,
    decls: &[ast::Decl],
    body: hir::Expr,
    span: Span,
) -> hir::Expr {
    // First pass: bind all names (if not already bound by pre_bind_let_decls)
    for decl in decls {
        if let ast::Decl::FunBind(fun_bind) = decl {
            // Handle pattern bindings: let (x, y) = expr
            if fun_bind.name.name.as_str() == "$patbind"
                && fun_bind.clauses.len() == 1
                && fun_bind.clauses[0].pats.len() == 1
            {
                // Pattern binding variables are already bound by pre_bind_let_decls
            } else if ctx.lookup_value(fun_bind.name.name).is_none() {
                let def_id = ctx.fresh_def_id();
                ctx.define(def_id, fun_bind.name.name, DefKind::PatVar, fun_bind.span);
                ctx.bind_value(fun_bind.name.name, def_id);
            }
        }
    }

    // Second pass: create bindings, as for `let … in` and `where`
    let mut bindings: Vec<hir::Binding> = decls
        .iter()
        .filter_map(|decl| match decl {
            ast::Decl::FunBind(fb) => crate::lower::lower_local_fun_bind(ctx, fb),
            _ => None,
        })
        .collect();

    // A do-block `let`'s signatures, as for `let … in` and `where`: without
    // them `let l :: Int -> Double -> String; l n v = show v` typed `v` from
    // its uses alone and showed the Double's bits as an Int.
    crate::lower::attach_local_sigs(ctx, decls, &mut bindings);
    if bindings.is_empty() {
        body
    } else {
        hir::Expr::Let(bindings, Box::new(body), span)
    }
}

/// Desugar list comprehensions.
///
/// ```haskell
/// [e | x <- xs, p, y <- ys]
/// -- becomes --
/// concatMap (\x -> if p then concatMap (\y -> [e]) ys else []) xs
/// ```
pub fn desugar_list_comp(
    ctx: &mut LowerContext,
    expr: &ast::Expr,
    stmts: &[ast::Stmt],
    span: Span,
    lower_expr: impl Fn(&mut LowerContext, &ast::Expr) -> hir::Expr,
    lower_pat: impl Fn(&mut LowerContext, &ast::Pat) -> hir::Pat,
) -> hir::Expr {
    desugar_stmts_for_comp(ctx, expr, stmts, span, &lower_expr, &lower_pat)
}

fn desugar_stmts_for_comp(
    ctx: &mut LowerContext,
    expr: &ast::Expr,
    stmts: &[ast::Stmt],
    span: Span,
    lower_expr: &impl Fn(&mut LowerContext, &ast::Expr) -> hir::Expr,
    lower_pat: &impl Fn(&mut LowerContext, &ast::Pat) -> hir::Pat,
) -> hir::Expr {
    match stmts {
        [] => {
            // [e] - singleton list
            let e = lower_expr(ctx, expr);
            hir::Expr::List(vec![e], span)
        }

        [ast::Stmt::Generator(pat, gen_expr, qual_span), rest @ ..] => {
            // x <- xs becomes concatMap (\x -> ...) xs
            let xs = lower_expr(ctx, gen_expr);
            // Enter a new scope for the pattern variable
            ctx.enter_scope();
            // Bind pattern variables before lowering
            bind_pattern(ctx, pat);
            let p = lower_pat(ctx, pat);
            let body = desugar_stmts_for_comp(ctx, expr, rest, span, lower_expr, lower_pat);
            ctx.exit_scope();

            // A REFUTABLE generator pattern FILTERS: `[x | Just x <- xs]`
            // keeps the Justs and skips everything else. Binding it straight
            // as the lambda's parameter left no fallback, and the first
            // element that did not match crashed — `[c | Option [c] _ (OptArg
            // _ "true|false") _ <- options]` is how pandoc's option
            // preprocessor asks which flags are boolean.
            // The lambda takes its pattern's span: the comprehension's own is
            // the outer `concatMap` application's, so the lambda's type,
            // looked up by span, was the result list's and its parameter went
            // untyped (`[x | x <- ws, x > 10]` over `[Word64]` compared signed).
            let lambda_span = p.span();
            let lambda = if pat_is_irrefutable(pat) {
                hir::Expr::Lam(vec![p], Box::new(body), lambda_span)
            } else {
                let scrut_name = Symbol::intern("$lcgen");
                let scrut_id = ctx.fresh_def_id();
                ctx.define(scrut_id, scrut_name, crate::context::DefKind::PatVar, span);
                let scrut_ref = hir::Expr::Var(ctx.def_ref(scrut_id, span));
                let case = hir::Expr::Case(
                    Box::new(scrut_ref),
                    vec![
                        hir::CaseAlt {
                            pat: p,
                            guards: vec![],
                            rhs: body,
                            span,
                        },
                        hir::CaseAlt {
                            pat: hir::Pat::Wild(span),
                            guards: vec![],
                            rhs: hir::Expr::List(vec![], span),
                            span,
                        },
                    ],
                    span,
                );
                hir::Expr::Lam(
                    vec![hir::Pat::Var(scrut_name, scrut_id, span)],
                    Box::new(case),
                    span,
                )
            };

            let concat_map = list_concat_map_ref(ctx, *qual_span);

            let app1 = hir::Expr::App(Box::new(concat_map), Box::new(lambda), *qual_span);
            hir::Expr::App(Box::new(app1), Box::new(xs), span)
        }

        [ast::Stmt::Qualifier(guard_expr, _), rest @ ..] => {
            // p becomes if p then ... else []
            let cond = lower_expr(ctx, guard_expr);
            let then_branch = desugar_stmts_for_comp(ctx, expr, rest, span, lower_expr, lower_pat);
            // The `[]` takes the comprehension's span (it has the
            // comprehension's type): the qualifier's is the guard
            // expression's own, whose recorded type then became the list's.
            let else_branch = hir::Expr::List(vec![], span);

            hir::Expr::If(
                Box::new(cond),
                Box::new(then_branch),
                Box::new(else_branch),
                span,
            )
        }

        [ast::Stmt::LetStmt(decls, qual_span), rest @ ..] => {
            // let x = e becomes let x = e in ...
            // Bind the let names BEFORE lowering the rest — the comprehension
            // body and head expression can reference them (mirrors how the
            // do-notation `let` statement scopes its bindings).
            ctx.enter_scope();
            pre_bind_let_decls(ctx, decls);
            let body = desugar_stmts_for_comp(ctx, expr, rest, span, lower_expr, lower_pat);
            let result = desugar_let_decls(ctx, decls, body, *qual_span);
            ctx.exit_scope();
            result
        }
    }
}

/// Desugar guarded right-hand sides to nested if/case expressions.
///
/// For boolean guards:
/// ```haskell
/// | g1 = e1
/// | g2 = e2
/// | otherwise = e3
/// -- becomes --
/// if g1 then e1 else if g2 then e2 else e3
/// ```
///
/// For pattern guards:
/// ```haskell
/// | Just x <- mx = e
/// -- becomes --
/// case mx of { Just x -> e; _ -> error "..." }
/// ```
pub fn desugar_guarded_rhs(
    ctx: &mut LowerContext,
    guarded_rhss: &[ast::GuardedRhs],
    span: Span,
    lower_expr: &impl Fn(&mut LowerContext, &ast::Expr) -> hir::Expr,
    lower_pat: &impl Fn(&mut LowerContext, &ast::Pat) -> hir::Pat,
) -> hir::Expr {
    let fallback = make_pattern_match_error(ctx, span);
    desugar_guarded_rhs_or(ctx, guarded_rhss, fallback, span, lower_expr, lower_pat)
}

/// [`desugar_guarded_rhs`] with an explicit result for when every guard
/// fails — the next `case` alternative, rather than a pattern-match error.
pub fn desugar_guarded_rhs_or(
    ctx: &mut LowerContext,
    guarded_rhss: &[ast::GuardedRhs],
    fallback: hir::Expr,
    span: Span,
    lower_expr: &impl Fn(&mut LowerContext, &ast::Expr) -> hir::Expr,
    lower_pat: &impl Fn(&mut LowerContext, &ast::Pat) -> hir::Pat,
) -> hir::Expr {
    guarded_rhss
        .iter()
        .rev()
        .fold(fallback, |else_branch, grhs| {
            // Pass the AST body to desugar_guards - it will be lowered inside
            // the pattern guard scopes so that pattern variables are visible.
            desugar_guards_with_body(
                ctx,
                &grhs.guards,
                &grhs.body,
                else_branch,
                span,
                lower_expr,
                lower_pat,
            )
        })
}

/// Desugar a sequence of guards with an AST body, properly scoping pattern variables.
///
/// This function defers lowering of the body until all pattern guard scopes have been
/// entered, ensuring that pattern-bound variables are visible in the body expression.
fn desugar_guards_with_body(
    ctx: &mut LowerContext,
    guards: &[ast::Guard],
    body: &ast::Expr,
    else_branch: hir::Expr,
    span: Span,
    lower_expr: &impl Fn(&mut LowerContext, &ast::Expr) -> hir::Expr,
    lower_pat: &impl Fn(&mut LowerContext, &ast::Pat) -> hir::Pat,
) -> hir::Expr {
    match guards {
        [] => {
            // No more guards - now lower the body with all pattern variables in scope
            lower_expr(ctx, body)
        }
        [guard, rest @ ..] => {
            match guard {
                ast::Guard::Expr(cond_expr, _guard_span) => {
                    // Boolean guard: if cond then <recurse> else else_branch
                    let cond = lower_expr(ctx, cond_expr);
                    let then_branch = desugar_guards_with_body(
                        ctx,
                        rest,
                        body,
                        else_branch.clone(),
                        span,
                        lower_expr,
                        lower_pat,
                    );
                    hir::Expr::If(
                        Box::new(cond),
                        Box::new(then_branch),
                        Box::new(else_branch),
                        span,
                    )
                }
                ast::Guard::Pattern(pat, scrut_expr, guard_span) => {
                    // Pattern guard: case scrut of { pat -> <recurse>; _ -> else_branch }
                    // Lower the scrutinee before entering the scope (it shouldn't see pattern vars)
                    let scrut = lower_expr(ctx, scrut_expr);

                    // Enter a new scope for the pattern variables
                    ctx.enter_scope();
                    // Bind pattern variables BEFORE recursing
                    bind_pattern(ctx, pat);
                    let pat_hir = lower_pat(ctx, pat);

                    // Now recurse - the body will be lowered with pattern variables in scope
                    let inner = desugar_guards_with_body(
                        ctx,
                        rest,
                        body,
                        else_branch.clone(),
                        span,
                        lower_expr,
                        lower_pat,
                    );

                    let match_alt = hir::CaseAlt {
                        pat: pat_hir,
                        guards: vec![],
                        rhs: inner,
                        span: *guard_span,
                    };
                    ctx.exit_scope();

                    let default_alt = hir::CaseAlt {
                        pat: hir::Pat::Wild(*guard_span),
                        guards: vec![],
                        rhs: else_branch,
                        span: *guard_span,
                    };

                    hir::Expr::Case(Box::new(scrut), vec![match_alt, default_alt], span)
                }
            }
        }
    }
}

/// Desugar a sequence of guards into nested if/case expressions.
/// (Legacy version - kept for compatibility, use `desugar_guards_with_body` for new code)
#[allow(dead_code)]
fn desugar_guards(
    ctx: &mut LowerContext,
    guards: &[ast::Guard],
    then_branch: hir::Expr,
    else_branch: hir::Expr,
    span: Span,
    lower_expr: &impl Fn(&mut LowerContext, &ast::Expr) -> hir::Expr,
    lower_pat: &impl Fn(&mut LowerContext, &ast::Pat) -> hir::Pat,
) -> hir::Expr {
    match guards {
        [] => then_branch,
        [guard, rest @ ..] => {
            // First, desugar the rest of the guards with the then_branch
            let inner = if rest.is_empty() {
                then_branch
            } else {
                desugar_guards(
                    ctx,
                    rest,
                    then_branch,
                    else_branch.clone(),
                    span,
                    lower_expr,
                    lower_pat,
                )
            };

            match guard {
                ast::Guard::Expr(cond_expr, _guard_span) => {
                    // Boolean guard: if cond then inner else else_branch
                    let cond = lower_expr(ctx, cond_expr);
                    hir::Expr::If(Box::new(cond), Box::new(inner), Box::new(else_branch), span)
                }
                ast::Guard::Pattern(pat, scrut_expr, guard_span) => {
                    // Pattern guard: case scrut of { pat -> inner; _ -> else_branch }
                    let scrut = lower_expr(ctx, scrut_expr);
                    // Enter a new scope for the pattern variables
                    ctx.enter_scope();
                    // Bind pattern variables before lowering
                    bind_pattern(ctx, pat);
                    let pat_hir = lower_pat(ctx, pat);

                    // Note: inner is already computed, so pattern variables are in scope for the RHS
                    let match_alt = hir::CaseAlt {
                        pat: pat_hir,
                        guards: vec![],
                        rhs: inner,
                        span: *guard_span,
                    };
                    ctx.exit_scope();

                    let default_alt = hir::CaseAlt {
                        pat: hir::Pat::Wild(*guard_span),
                        guards: vec![],
                        rhs: else_branch,
                        span: *guard_span,
                    };

                    hir::Expr::Case(Box::new(scrut), vec![match_alt, default_alt], span)
                }
            }
        }
    }
}

/// Whether a pattern always matches. Only these can be a lambda parameter
/// without a fallback; everything else FILTERS when it appears as a list
/// comprehension's generator. See `desugar_stmts_for_comp`.
fn pat_is_irrefutable(pat: &ast::Pat) -> bool {
    match pat {
        ast::Pat::Var(..) | ast::Pat::Wildcard(..) | ast::Pat::Lazy(..) => true,
        ast::Pat::Tuple(ps, _) => ps.iter().all(pat_is_irrefutable),
        ast::Pat::Bang(inner, _) | ast::Pat::Paren(inner, _) => pat_is_irrefutable(inner),
        ast::Pat::Ann(inner, _, _) => pat_is_irrefutable(inner),
        ast::Pat::As(_, inner, _) => pat_is_irrefutable(inner),
        _ => false,
    }
}

/// Create a reference to a variable (looking it up in scope).
fn make_var_ref(ctx: &mut LowerContext, name: Symbol, span: Span) -> hir::Expr {
    if let Some(def_id) = ctx.lookup_value(name) {
        hir::Expr::Var(ctx.def_ref(def_id, span))
    } else {
        // If not found, create a placeholder (will be caught during type checking)
        let def_id = ctx.fresh_def_id();
        ctx.define(def_id, name, crate::context::DefKind::Value, span);
        hir::Expr::Var(ctx.def_ref(def_id, span))
    }
}

/// The `concatMap` of a list comprehension: `GHC.List`'s, over lists only.
///
/// The Prelude's takes any `Foldable`, which would leave the type of the
/// generator in `[c | c <- "pq"]` open under `OverloadedStrings`; and a
/// `concatMap` of the program must not be captured.
fn list_concat_map_ref(ctx: &mut LowerContext, span: Span) -> hir::Expr {
    let name = Symbol::intern("GHC.List.concatMap");
    if ctx.lookup_value(name).is_none() {
        let builtin = ctx.lookup_value(Symbol::intern("builtin$concatMap"));
        let kind = builtin
            .and_then(|id| ctx.defs.get(&id))
            .map_or(crate::context::DefKind::Value, |d| d.kind);
        let def_id = ctx.fresh_def_id();
        ctx.define(def_id, name, kind, Span::default());
        ctx.bind_value(name, def_id);
    }
    make_var_ref(ctx, name, span)
}

/// Create a pattern match failure error expression.
fn make_pattern_match_error(ctx: &mut LowerContext, span: Span) -> hir::Expr {
    let error_sym = Symbol::intern("error");
    let error_ref = make_var_ref(ctx, error_sym, span);
    let msg = hir::Expr::Lit(
        hir::Lit::String(Symbol::intern("Non-exhaustive patterns")),
        span,
    );
    hir::Expr::App(Box::new(error_ref), Box::new(msg), span)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_desugar_simple_do() {
        let mut ctx = LowerContext::with_builtins();

        // do { map } -- using a builtin that's bound
        let ident = bhc_intern::Ident::from_str("map");
        let stmts = vec![ast::Stmt::Qualifier(
            ast::Expr::Var(ident, Span::default()),
            Span::default(),
        )];

        let result = desugar_do(
            &mut ctx,
            &stmts,
            Span::default(),
            |ctx, e| {
                if let ast::Expr::Var(ident, span) = e {
                    let name = ident.name;
                    if let Some(def_id) = ctx.lookup_value(name) {
                        return hir::Expr::Var(ctx.def_ref(def_id, *span));
                    }
                }
                hir::Expr::Error(Span::default())
            },
            |_ctx, _p| hir::Pat::Wild(Span::default()),
        );

        // Result should be a Var (since `map` is a builtin)
        assert!(matches!(result, hir::Expr::Var(_)));
    }

    #[test]
    fn test_desugar_do_with_let() {
        let mut ctx = LowerContext::with_builtins();

        // do { let x = 5; return x }
        // The variable `x` bound in the let should be visible in the subsequent statement
        let x_ident = bhc_intern::Ident::from_str("x");
        let return_ident = bhc_intern::Ident::from_str("return");

        // Build: let x = 5
        let lit_5 = ast::Expr::Lit(ast::Lit::Int(5), Span::default());
        let let_decl = ast::Decl::FunBind(ast::FunBind {
            doc: None,
            name: x_ident,
            clauses: vec![ast::Clause {
                pats: vec![],
                rhs: ast::Rhs::Simple(lit_5, Span::default()),
                wheres: vec![],
                span: Span::default(),
            }],
            span: Span::default(),
        });

        // Build: return x
        let return_expr = ast::Expr::Var(return_ident, Span::default());
        let x_expr = ast::Expr::Var(x_ident, Span::default());
        let return_x = ast::Expr::App(Box::new(return_expr), Box::new(x_expr), Span::default());

        let stmts = vec![
            ast::Stmt::LetStmt(vec![let_decl], Span::default()),
            ast::Stmt::Qualifier(return_x, Span::default()),
        ];

        let result = desugar_do(
            &mut ctx,
            &stmts,
            Span::default(),
            |ctx, e| {
                match e {
                    ast::Expr::Var(ident, span) => {
                        let name = ident.name;
                        if let Some(def_id) = ctx.lookup_value(name) {
                            hir::Expr::Var(ctx.def_ref(def_id, *span))
                        } else {
                            panic!("unbound variable: {}", name.as_str())
                        }
                    }
                    ast::Expr::Lit(ast::Lit::Int(n), span) => {
                        hir::Expr::Lit(hir::Lit::Int(*n), *span)
                    }
                    ast::Expr::App(f, arg, span) => {
                        // Simplified: just lower f and arg directly
                        let f_expr = match f.as_ref() {
                            ast::Expr::Var(ident, span) => {
                                let name = ident.name;
                                if let Some(def_id) = ctx.lookup_value(name) {
                                    hir::Expr::Var(ctx.def_ref(def_id, *span))
                                } else {
                                    panic!("unbound variable in app: {}", name.as_str())
                                }
                            }
                            _ => hir::Expr::Error(Span::default()),
                        };
                        let arg_expr = match arg.as_ref() {
                            ast::Expr::Var(ident, span) => {
                                let name = ident.name;
                                if let Some(def_id) = ctx.lookup_value(name) {
                                    hir::Expr::Var(ctx.def_ref(def_id, *span))
                                } else {
                                    panic!("unbound variable in arg: {}", name.as_str())
                                }
                            }
                            _ => hir::Expr::Error(Span::default()),
                        };
                        hir::Expr::App(Box::new(f_expr), Box::new(arg_expr), *span)
                    }
                    _ => hir::Expr::Error(Span::default()),
                }
            },
            |_ctx, _p| hir::Pat::Wild(Span::default()),
        );

        // Result should be a Let expression wrapping the body
        assert!(
            matches!(result, hir::Expr::Let(_, _, _)),
            "expected Let expression, got {result:?}"
        );
    }
}
