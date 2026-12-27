//! Arithmetic at `Rational`, written out where it is used.
//!
//! Code generation answers `x + y` at `Rational` when it sees the whole
//! application. An operation passed as a function (`zipWith (*)`, `foldr (+)
//! 0`), a fold (`sum`) or a `fromIntegral` had no such application to
//! show and computed with the addresses of its operands. Here each becomes a
//! lambda over typed arguments with the application inside, which the
//! simplifier reduces again where the arguments are known.

use crate::context::LowerContext;
use crate::expr::{is_list_ty, is_ratio_type, make_if_expr, rational_literal};
use bhc_core::{self as core, Var, VarId};
use bhc_hir::DefRef;
use bhc_index::Idx;
use bhc_intern::Symbol;
use bhc_span::Span;
use bhc_types::{Kind, Ty, TyCon};

fn con(name: &str) -> Ty {
    Ty::Con(TyCon::new(Symbol::intern(name), Kind::Star))
}

fn app(f: core::Expr, x: core::Expr, span: Span) -> core::Expr {
    core::Expr::App(Box::new(f), Box::new(x), span)
}

/// The builtin `name` at type `ty`. It has no source span: the type recorded
/// there is the program's, not this one.
fn builtin(name: &str, ty: Ty) -> core::Expr {
    core::Expr::Var(
        Var {
            name: Symbol::intern(name),
            id: VarId::new(0),
            ty: ty.clone(),
            checked_ty: ty,
        },
        Span::default(),
    )
}

/// The occurrence `def_ref` of a numeric function at `Rational`, or `None`
/// for any other function or type.
pub(crate) fn lower_rational_operation(
    ctx: &mut LowerContext,
    def_ref: &DefRef,
    occurrence: &Ty,
) -> Option<core::Expr> {
    if ctx.is_local_value_def(def_ref.def_id) {
        return None;
    }
    let name = ctx.lookup_var(def_ref.def_id)?.name;
    let bare = name
        .as_str()
        .strip_prefix("Prelude.")
        .unwrap_or(name.as_str());
    let span = def_ref.span;
    if bare.starts_with("enumFrom") {
        // An arithmetic sequence's function carries the whole `[x .. y]`'s
        // span, and so its type.
        let at_ratio = match occurrence {
            Ty::List(element) => is_ratio_type(element),
            Ty::Fun(first, _) => is_ratio_type(first),
            _ => false,
        };
        return at_ratio.then(|| enumeration(ctx, bare, span)).flatten();
    }
    let Ty::Fun(first, rest) = occurrence else {
        return None;
    };
    let rational = || con("Rational");
    let binary = |result: Ty| Ty::fun(con("Rational"), Ty::fun(con("Rational"), result));
    let takes_two = |result: &Ty| matches!(result, Ty::Fun(second, _) if is_ratio_type(second));
    match bare {
        "+" | "-" | "*" | "/" | "subtract" if is_ratio_type(first) && takes_two(rest) => {
            let x = ctx.fresh_var("$ratio_x", rational(), span);
            let y = ctx.fresh_var("$ratio_y", rational(), span);
            let (op, left, right) = if bare == "subtract" {
                ("-", &y, &x)
            } else {
                (bare, &x, &y)
            };
            let body = app(
                app(
                    builtin(op, binary(rational())),
                    core::Expr::Var(left.clone(), span),
                    span,
                ),
                core::Expr::Var(right.clone(), span),
                span,
            );
            Some(lambda(&[x, y], body, span))
        }
        "negate" | "abs" | "signum" | "recip" | "toRational" | "fromRational"
            if is_ratio_type(first) && is_ratio_type(rest) =>
        {
            let x = ctx.fresh_var("$ratio_x", rational(), span);
            let argument = core::Expr::Var(x.clone(), span);
            let body = if matches!(bare, "toRational" | "fromRational") {
                argument
            } else {
                app(
                    builtin(bare, Ty::fun(rational(), rational())),
                    argument,
                    span,
                )
            };
            Some(lambda(&[x], body, span))
        }
        // Functions of a `Rational` whose builtin looks at its argument: the
        // argument is a variable of that type, whatever was written.
        "show" | "print" | "numerator" | "denominator" | "truncate" | "round" | "floor"
        | "ceiling" | "properFraction"
            if is_ratio_type(first) =>
        {
            let x = ctx.fresh_var("$ratio_x", rational(), span);
            let body = app(
                builtin(bare, Ty::fun(rational(), rest.as_ref().clone())),
                core::Expr::Var(x.clone(), span),
                span,
            );
            Some(lambda(&[x], body, span))
        }
        "==" | "/=" | "<" | "<=" | ">" | ">=" | "compare" | "max" | "min"
            if is_ratio_type(first) && takes_two(rest) =>
        {
            let Ty::Fun(_, result) = rest.as_ref() else {
                return None;
            };
            let x = ctx.fresh_var("$ratio_x", rational(), span);
            let y = ctx.fresh_var("$ratio_y", rational(), span);
            let body = binary_call(bare, &x, &y, result.as_ref().clone(), span);
            Some(lambda(&[x, y], body, span))
        }
        // `toRational` of an integer is it over 1.
        "fromIntegral" | "fromInteger" | "realToFrac" | "toRational"
            if is_ratio_type(rest) && is_machine_number(first) =>
        {
            let x = ctx.fresh_var("$ratio_x", first.as_ref().clone(), span);
            let body = app(
                builtin("toRational", Ty::fun(first.as_ref().clone(), rational())),
                core::Expr::Var(x.clone(), span),
                span,
            );
            Some(lambda(&[x], body, span))
        }
        "sum" | "product" if is_ratio_type(rest) && is_list_ty(first) => {
            let (op, unit) = if bare == "sum" { ("+", 0) } else { ("*", 1) };
            let a = ctx.fresh_var("$ratio_acc", rational(), span);
            let x = ctx.fresh_var("$ratio_x", rational(), span);
            let step = app(
                app(
                    builtin(op, binary(rational())),
                    core::Expr::Var(a.clone(), span),
                    span,
                ),
                core::Expr::Var(x.clone(), span),
                span,
            );
            let list = Ty::List(Box::new(rational()));
            let foldl = builtin(
                "foldl",
                Ty::fun(
                    binary(rational()),
                    Ty::fun(rational(), Ty::fun(list, rational())),
                ),
            );
            let step = lambda(&[a, x], step, span);
            Some(app(
                app(foldl, step, span),
                rational_literal(unit, 1, span),
                span,
            ))
        }
        "^" | "^^" if is_ratio_type(first) => {
            let Ty::Fun(exponent, _) = rest.as_ref() else {
                return None;
            };
            if !is_machine_number(exponent) {
                return None;
            }
            let x = ctx.fresh_var("$ratio_x", rational(), span);
            let n = ctx.fresh_var("$ratio_n", exponent.as_ref().clone(), span);
            let body = app(
                app(
                    builtin(bare, occurrence.clone()),
                    core::Expr::Var(x.clone(), span),
                    span,
                ),
                core::Expr::Var(n.clone(), span),
                span,
            );
            Some(lambda(&[x, n], body, span))
        }
        _ => None,
    }
}

/// `op x y` with both at `Rational`.
fn binary_call(op: &str, x: &Var, y: &Var, result: Ty, span: Span) -> core::Expr {
    let ty = Ty::fun(con("Rational"), Ty::fun(con("Rational"), result));
    app(
        app(builtin(op, ty), core::Expr::Var(x.clone(), span), span),
        core::Expr::Var(y.clone(), span),
        span,
    )
}

/// `enumFrom` and its variants at `Rational`, as the Report defines them for
/// fractional numbers: steps of 1 or `then - from`, up to half a step past
/// the limit.
fn enumeration(ctx: &mut LowerContext, name: &str, span: Span) -> Option<core::Expr> {
    let rational = con("Rational");
    let list = Ty::List(Box::new(rational.clone()));
    let mut fresh = |name: &str| ctx.fresh_var(name, rational.clone(), span);
    let (from, then, limit) = (
        fresh("$ratio_from"),
        fresh("$ratio_then"),
        fresh("$ratio_to"),
    );
    let (step, last, x, y) = (
        fresh("$ratio_step"),
        fresh("$ratio_last"),
        fresh("$ratio_x"),
        fresh("$ratio_y"),
    );
    let (has_then, has_limit) = match name {
        "enumFrom" => (false, false),
        "enumFromTo" => (false, true),
        "enumFromThen" => (true, false),
        "enumFromThenTo" => (true, true),
        _ => return None,
    };
    let var = |v: &Var| core::Expr::Var(v.clone(), span);
    let bind = |v: &Var, value: core::Expr, body: core::Expr| {
        core::Expr::Let(
            Box::new(core::Bind::NonRec(v.clone(), Box::new(value))),
            Box::new(body),
            span,
        )
    };
    let binary = |result: Ty| Ty::fun(rational.clone(), Ty::fun(rational.clone(), result));
    let next = lambda(
        std::slice::from_ref(&x),
        binary_call("+", &x, &step, rational.clone(), span),
        span,
    );
    let iterate = Ty::fun(
        Ty::fun(rational.clone(), rational.clone()),
        Ty::fun(rational.clone(), list.clone()),
    );
    let mut body = app(
        app(builtin("iterate", iterate), next, span),
        var(&from),
        span,
    );
    if has_limit {
        let while_at = |op: &str| {
            lambda(
                std::slice::from_ref(&y),
                binary_call(op, &y, &last, con("Bool"), span),
                span,
            )
        };
        let test = if has_then {
            let zero = rational_literal(0, 1, span);
            let descending = app(
                app(builtin("<", binary(con("Bool"))), var(&step), span),
                zero,
                span,
            );
            make_if_expr(descending, while_at(">="), while_at("<="), span)
        } else {
            while_at("<=")
        };
        let take_while = Ty::fun(
            Ty::fun(rational.clone(), con("Bool")),
            Ty::fun(list.clone(), list.clone()),
        );
        let half = app(
            app(builtin("/", binary(rational.clone())), var(&step), span),
            rational_literal(2, 1, span),
            span,
        );
        let past = app(
            app(builtin("+", binary(rational.clone())), var(&limit), span),
            half,
            span,
        );
        body = app(
            app(builtin("takeWhile", take_while), test, span),
            body,
            span,
        );
        body = bind(&last, past, body);
    }
    let distance = if has_then {
        binary_call("-", &then, &from, rational.clone(), span)
    } else {
        rational_literal(1, 1, span)
    };
    body = bind(&step, distance, body);
    let mut params = vec![from];
    if has_then {
        params.push(then);
    }
    if has_limit {
        params.push(limit);
    }
    Some(lambda(&params, body, span))
}

/// Whether the operations at `ty` are code generation's own.
fn is_machine_number(ty: &Ty) -> bool {
    matches!(ty, Ty::Con(c) if matches!(
        c.name.as_str(),
        "Int" | "Integer" | "Double" | "Float" | "Word" | "Word8" | "Word16" | "Word32"
            | "Word64" | "Int8" | "Int16" | "Int32" | "Int64"
    ))
}

fn lambda(params: &[Var], body: core::Expr, span: Span) -> core::Expr {
    params.iter().rev().fold(body, |body, param| {
        core::Expr::Lam(param.clone(), Box::new(body), span)
    })
}
