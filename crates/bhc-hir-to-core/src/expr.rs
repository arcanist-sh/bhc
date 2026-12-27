//! Expression lowering from HIR to Core.
//!
//! This module handles the transformation of HIR expressions to Core
//! expressions. Key transformations include:
//!
//! - `If` expressions become `Case` on booleans
//! - `Lam` with multiple patterns becomes nested lambdas with case
//! - `Tuple` and `List` become constructor applications

use bhc_core::{self as core, Alt, AltCon, Bind, DataCon, Literal, Var, VarId};
use bhc_hir::{self as hir, DefId, DefRef, Expr, Lit};
use bhc_index::Idx;
use bhc_intern::Symbol;
use bhc_span::Span;
use bhc_types::{Constraint, Kind, Ty, TyCon};
use rustc_hash::FxHashSet;

use crate::context::{has_type_variables, LowerContext};
use crate::pattern::lower_pat_to_alt;
use crate::LowerResult;

/// Format a constraint for error messages.
fn format_constraint(constraint: &Constraint) -> String {
    if constraint.args.is_empty() {
        constraint.class.as_str().to_string()
    } else {
        format!(
            "{} {}",
            constraint.class.as_str(),
            constraint
                .args
                .iter()
                .map(format_type)
                .collect::<Vec<_>>()
                .join(" ")
        )
    }
}

/// Format a type for error messages.
fn format_type(ty: &Ty) -> String {
    match ty {
        Ty::Con(c) => c.name.as_str().to_string(),
        Ty::Var(v) => format!("t{}", v.id),
        Ty::App(f, a) => format!("({} {})", format_type(f), format_type(a)),
        Ty::Fun(a, r) => format!("({} -> {})", format_type(a), format_type(r)),
        Ty::Tuple(ts) => format!(
            "({})",
            ts.iter().map(format_type).collect::<Vec<_>>().join(", ")
        ),
        Ty::List(e) => format!("[{}]", format_type(e)),
        _ => "?".to_string(),
    }
}

/// Create an error expression that will fail at runtime with a message.
fn make_error_expr(msg: &str, span: Span) -> core::Expr {
    let error_var = Var {
        name: Symbol::intern("error"),
        id: VarId::new(0),
        ty: Ty::Error,
        checked_ty: Ty::Error,
    };
    let msg_lit = core::Expr::Lit(Literal::String(Symbol::intern(msg)), Ty::Error, span);
    core::Expr::App(
        Box::new(core::Expr::Var(error_var, span)),
        Box::new(msg_lit),
        span,
    )
}

/// Lower a HIR expression to Core.
pub fn lower_expr(ctx: &mut LowerContext, expr: &hir::Expr) -> LowerResult<core::Expr> {
    let span = expr.span();
    let core = lower_expr_inner(ctx, expr)?;
    Ok(annotate_ty(ctx, span, core))
}

/// Populate a lowered Core `Var`'s type slot from the type checker's per-node
/// types (spec/BHC-BRIEF-0002, Task 2), keyed by source span. `Expr::ty()` is
/// already compositional, so filling a function-typed `Var` (e.g. the `f` in
/// `map f xs`) makes `f.ty()` return a real `Fun(elem, acc)` instead of
/// `Fun(Error, Error)` — which is exactly what the numeric fusion rewrites gate
/// on (`fuse::try_fuse_sum_map` reads the mapped function's codomain).
///
/// Scope is deliberately narrow. We annotate **only `Var` nodes whose recorded
/// type is a function type**, for two reasons:
///
///   1. That is the only shape the simplifier's fusion gate inspects.
///   2. Codegen was written assuming Core carries `Ty::Error` and reads leaf
///      *scalar* types to pick integer widths. Populating scalar `Lit`/`Var`
///      types feeds it data it never consumed, and mismatched widths surface as
///      LLVM `icmp` type errors (e.g. `icmp eq i32 %c, i64 58` for a char-code
///      compare). Function types carry no width, so annotating them is inert for
///      codegen. Full leaf population is future work gated on codegen learning
///      to consume these types.
///
/// Conservative: only fills a slot that is currently `Ty::Error`, so anything
/// lowering already typed correctly (e.g. constructor schemes) is preserved.
/// Whether a variable of this type may carry it into Core.
///
/// Function types have always been annotated. ADTs are added because `show` on
/// a variable had no way to find its type at all: `build_show_descriptor` falls
/// back to `expr.ty()`, a Core variable carries `Ty::Error`, and the default
/// coercion is Int — so `let n = R 97 in show n` printed the POINTER as a
/// number while `show (R 97)` printed `R 97`. Any variable was affected, not
/// just a monadically bound one.
///
/// Scalars stay out. Codegen infers value widths assuming `Ty::Error`, and
/// handing it a `Char` makes it emit `icmp eq i32 %c, i64 32`, which fails LLVM
/// verification — the `milestone_e_json` fixture catches exactly that. An ADT
/// is a pointer either way, so it carries no width to disagree about.
fn ty_is_annotatable(ty: &Ty) -> bool {
    fn head(t: &Ty) -> &Ty {
        match t {
            Ty::App(f, _) => head(f),
            other => other,
        }
    }
    if matches!(ty, Ty::Fun(_, _)) {
        return true;
    }
    // Lists and tuples are pointers too, and a bound list had the same problem
    // an ADT did: `let xs = ["ab"] in print xs` printed the LIST's address.
    //
    // Only when the ELEMENT type is known, though. A `String` is `[Char]`, and
    // annotating one puts a Char back in front of codegen's width inference —
    // `icmp eq i32 %to_char, i64 44`, which fails LLVM verification; the
    // `milestone_e_json` fixture catches that. Worse, typeck records the
    // element of a String it has not resolved as a plain type VARIABLE, and
    // `[a]` names nothing codegen can act on: the WASM backend read the C
    // string behind `getLine` as a cons list, so
    // `putStrLn ("Sum for " ++ label ++ ":")` printed `Sum for p` and a NUL
    // byte. A list OF strings is still fine — only the outer type is
    // annotated, and its elements are described by the show descriptor.
    if let Some(elem) = list_element(ty) {
        return match elem {
            Ty::Con(tc) => tc.name.as_str() != "Char",
            Ty::List(_) | Ty::Tuple(_) | Ty::App(_, _) => true,
            _ => false,
        };
    }
    if matches!(ty, Ty::Tuple(_)) {
        return true;
    }
    match head(ty) {
        Ty::Con(tc) => !matches!(
            tc.name.as_str(),
            "Int"
                | "Integer"
                | "Char"
                | "Double"
                | "Float"
                | "Word"
                | "Bool"
                | "String"
                | "Ordering"
                | "IO"
        ),
        _ => false,
    }
}

/// The element of a list type, whichever way it is spelled: `Ty::List` is sugar
/// for `App(Con "[]", elem)` and both reach here.
fn list_element(ty: &Ty) -> Option<&Ty> {
    match ty {
        Ty::List(elem) => Some(elem.as_ref()),
        Ty::App(f, elem) => match f.as_ref() {
            Ty::Con(tc) if tc.name.as_str() == "[]" => Some(elem.as_ref()),
            _ => None,
        },
        _ => None,
    }
}

/// The monad-family methods whose Core type is read ONLY to choose a
/// transformer implementation, never to size a value.
fn is_monad_method_name(name: &str) -> bool {
    matches!(
        name,
        ">>=" | ">>" | "=<<" | "return" | "pure" | "fmap" | "<*>" | "<$>"
    )
}

fn annotate_ty(ctx: &LowerContext, span: bhc_span::Span, core: core::Expr) -> core::Expr {
    // Every variable occurrence records the type the checker resolved it at.
    // Unlike `ty` below, nothing infers a width from `checked_ty`, so it can
    // be filled without the restrictions that follow. One caveat for readers:
    // a desugared operator (`-x` as `negate x`) shares its span with the
    // whole expression, and the type recorded there is the result's.
    let core = match core {
        core::Expr::Var(mut v, s) => {
            if matches!(v.checked_ty, Ty::Error) {
                if let Some(resolved) = ctx.resolved_expr_ty_opt(span) {
                    v.checked_ty = resolved;
                }
            }
            core::Expr::Var(v, s)
        }
        other => other,
    };
    // A monad method takes the RESOLVED occurrence type. Its raw one is
    // whatever a single pass left behind — `foldl' (>>=) …` records
    // `(t606 t604) -> ((t604 -> t606 t608) -> t606 t608)`, a bare type
    // VARIABLE for the monad — while the resolved map has
    // `ExceptT e IO Int -> …`. Codegen reads exactly this to pick the
    // transformer implementation, and with a variable it falls back to IO:
    // `foldl' (>>=) (return 0) [step]` at ExceptT ran the action, got an
    // `Either`, and passed THAT to the continuation as if it were the value.
    //
    // Deliberately confined to these names. The resolved map is documented as
    // dispatch-only — typing every Core node from it regresses codegen widths —
    // and a monad method's type is never used for a width.
    if let core::Expr::Var(ref v, _) = core {
        if matches!(v.ty, Ty::Error) && is_monad_method_name(v.name.as_str()) {
            if let Some(resolved) = ctx.resolved_expr_ty_opt(span) {
                if ty_is_annotatable(&resolved) {
                    if let core::Expr::Var(mut v, s) = core {
                        v.ty = resolved;
                        return core::Expr::Var(v, s);
                    }
                    unreachable!("matched Var above")
                }
            }
        }
    }
    let Some(ty) = ctx.expr_ty_opt(span) else {
        return core;
    };
    if !ty_is_annotatable(&ty) {
        return core;
    }
    match core {
        core::Expr::Var(mut v, s) => {
            if matches!(v.ty, Ty::Error) {
                v.ty = ty;
            }
            core::Expr::Var(v, s)
        }
        other => other,
    }
}

/// A saturated `a == b` / `a /= b` on `Text` whose operator type is unknown
/// or still has type variables: type it `Text -> Text -> Bool`. An infix operator's span is
/// the whole expression's, so the type recorded there is the result `Bool`,
/// and codegen, which picks the comparison from the operator's type,
/// compared two `Text` fields of a parametric constructor (`TagOpen n _` at
/// `Tag Text`) by address — tagsoup's `~==` never matched.
fn type_equality_operator(
    ctx: &LowerContext,
    f: &hir::Expr,
    x: &hir::Expr,
    e: core::Expr,
) -> core::Expr {
    let Expr::App(op, a, _) = f else {
        return e;
    };
    let Expr::Var(dr) = op.as_ref() else {
        return e;
    };
    // `compare` likewise: over a comprehension's values it was LT whatever
    // they were.
    let Some(op_name) = ctx.lookup_var(dr.def_id).map(|v| v.name).filter(|n| {
        matches!(
            n.as_str(),
            "==" | "/=" | "compare" | "<" | "<=" | ">" | ">="
        )
    }) else {
        return e;
    };
    let is_compare = op_name.as_str() == "compare";
    // Only `Text`, and only when BOTH operands say so: a scalar operand typed
    // `Char` made codegen force a raw character as a boxed object, and a
    // desugared section's operand carries a synthetic span whose recorded
    // type is some other expression's — `(== '\n')` came out `Text -> Text ->
    // Bool` and crashed every markdown read in `anyLine`.
    let is_text = |o: &hir::Expr| matches!(ctx.resolved_expr_ty_opt(o.span()), Some(Ty::Con(c)) if c.name.as_str() == "Text");
    let t = if is_text(a) && is_text(x) {
        Ty::Con(TyCon::new(Symbol::intern("Text"), Kind::Star))
    } else if let Some(list) = ground_list_operands(ctx, a, x) {
        // Likewise a list (`String` included) that both operands are
        // resolved at. The operator's span is the whole expression's, so
        // where the type recorded there is the result `Bool`, the operator
        // kept `t -> t -> Bool` and codegen compared two pattern-bound
        // strings by address (`TagOpen n ~== TagOpen p` in a function with a
        // guarded clause, under the eager IO model).
        list
    } else if let Some(t) = ground_structured_operands(ctx, a, x) {
        // `Just m1 == Just m2`, `x == y` over a comprehension's `Ordering`s:
        // codegen compares these by their contents only when it knows the type.
        t
    } else {
        return e;
    };
    let result = if is_compare { "Ordering" } else { "Bool" };
    let result = Ty::Con(TyCon::new(Symbol::intern(result), Kind::Star));
    match e {
        core::Expr::App(g, rhs, sp) => match *g {
            core::Expr::App(head, lhs, sp2) => match *head {
                core::Expr::Var(mut v, vs) if !is_fully_concrete_ty(&v.ty) && v.name == op_name => {
                    v.ty = Ty::fun(t.clone(), Ty::fun(t, result));
                    core::Expr::App(
                        Box::new(core::Expr::App(Box::new(core::Expr::Var(v, vs)), lhs, sp2)),
                        rhs,
                        sp,
                    )
                }
                other => core::Expr::App(
                    Box::new(core::Expr::App(Box::new(other), lhs, sp2)),
                    rhs,
                    sp,
                ),
            },
            other => core::Expr::App(Box::new(other), rhs, sp),
        },
        other => other,
    }
}

/// The type both operands of an (in)equality are resolved at, when it is the
/// same ground type on each side and one codegen compares by more than its
/// machine word: a tuple, an applied type (`Maybe Color`, `Map Int [Int]`),
/// `Ordering`, `Bool`, `Integer`, a floating type or `Text`.
fn ground_structured_operands(ctx: &LowerContext, a: &hir::Expr, x: &hir::Expr) -> Option<Ty> {
    let structured = |o: &hir::Expr| -> Option<Ty> {
        let t = ctx.resolved_expr_ty_opt(o.span())?;
        if has_type_variables(&t) {
            return None;
        }
        match &t {
            Ty::Tuple(_) | Ty::App(..) => Some(t),
            // Values compared by more than their machine word.
            Ty::Con(c)
                if matches!(
                    c.name.as_str(),
                    "Ordering"
                        | "Bool"
                        | "Integer"
                        | "Double"
                        | "Float"
                        | "Text"
                        | "LazyText"
                        | "ByteString"
                        | "ShortByteString"
                        | "LazyByteString"
                ) =>
            {
                Some(t)
            }
            _ => None,
        }
    };
    let lhs = structured(a)?;
    // Not `==`: the checker's `Either` and an annotation's differ in kind.
    bhc_types::types_equal(&structured(x)?, &lhs).then_some(lhs)
}

/// The list type both operands of an (in)equality are resolved at, when it
/// is the same ground type on each side (`String` spelled as `[Char]`).
fn ground_list_operands(ctx: &LowerContext, a: &hir::Expr, x: &hir::Expr) -> Option<Ty> {
    let list_of = |o: &hir::Expr| -> Option<Ty> {
        match ctx.resolved_expr_ty_opt(o.span())? {
            Ty::Con(c) if c.name.as_str() == "String" => Some(Ty::List(Box::new(Ty::Con(
                TyCon::new(Symbol::intern("Char"), Kind::Star),
            )))),
            t @ Ty::List(_) if !has_type_variables(&t) => Some(t),
            _ => None,
        }
    };
    let lhs = list_of(a)?;
    bhc_types::types_equal(&list_of(x)?, &lhs).then_some(lhs)
}

fn lower_expr_inner(ctx: &mut LowerContext, expr: &hir::Expr) -> LowerResult<core::Expr> {
    match expr {
        Expr::Lit(lit, span) => lower_lit_at(ctx, lit, *span),

        Expr::Var(def_ref) => {
            let mut e = lower_var(ctx, def_ref)?;
            stamp_integer_conversion_ty(ctx, def_ref.span, &mut e);
            Ok(apply_method_level_dicts_to_value(ctx, def_ref, e))
        }

        Expr::Con(def_ref) => lower_con_with_dicts(ctx, def_ref, None),

        Expr::App(f, x, span) => {
            if ctx.show_targs.is_some() {
                if let Some(e) = lower_show_with_targs(ctx, expr, *span)? {
                    return Ok(e);
                }
            }
            let mut head = f.as_ref();
            while let Expr::App(g, _, _) = head {
                head = g.as_ref();
            }
            let head_span = match head {
                Expr::Var(dr) => ctx.app_head_spans.insert(dr.span).then_some(dr.span),
                _ => None,
            };
            let e = lower_app_with_method_level(ctx, f, x, *span);
            if let Some(hs) = head_span {
                ctx.app_head_spans.remove(&hs);
            }
            let e = bind_via_scope_monad(ctx, head, e?);
            let e = type_equality_operator(ctx, f, x, e);
            Ok(type_state_runner(ctx, type_shown_variable(ctx, x, e)))
        }

        Expr::Lam(pats, body, span) => lower_lambda(ctx, pats, body, *span),

        Expr::Let(bindings, body, span) => lower_let(ctx, bindings, body, *span),

        Expr::Case(scrutinee, alts, span) => lower_case(ctx, scrutinee, alts, *span),

        Expr::If(cond, then_br, else_br, span) => lower_if(ctx, cond, then_br, else_br, *span),

        Expr::Tuple(elems, span) => lower_tuple(ctx, elems, *span),

        Expr::List(elems, span) => lower_list(ctx, elems, *span),

        Expr::Record(con_ref, fields, span) => lower_record(ctx, con_ref, fields, *span),

        Expr::FieldAccess(expr, field, span) => lower_field_access(ctx, expr, *field, *span),

        Expr::RecordUpdate(expr, fields, span) => lower_record_update(ctx, expr, fields, *span),

        Expr::Ann(expr, ty, span) => {
            // Check if this is an Integer-annotated literal — if so, create Literal::Integer
            if let Expr::Lit(Lit::Int(n), _) = expr.as_ref() {
                if matches!(ty, Ty::Con(tc) if tc.name.as_str() == "Integer") {
                    return Ok(core::Expr::Lit(
                        Literal::Integer(*n),
                        Ty::Con(TyCon::new(Symbol::intern("Integer"), Kind::Star)),
                        *span,
                    ));
                }
            }
            // Check for negated Integer literal: negate (Int n) :: Integer
            if let Expr::App(f, arg, _) = expr.as_ref() {
                if let Expr::Var(def_ref) = f.as_ref() {
                    let is_negate = ctx
                        .lookup_var(def_ref.def_id)
                        .is_some_and(|v| v.name.as_str() == "negate");
                    if is_negate {
                        if let Expr::Lit(Lit::Int(n), _) = arg.as_ref() {
                            if matches!(ty, Ty::Con(tc) if tc.name.as_str() == "Integer") {
                                return Ok(core::Expr::Lit(
                                    Literal::Integer(-*n),
                                    Ty::Con(TyCon::new(Symbol::intern("Integer"), Kind::Star)),
                                    *span,
                                ));
                            }
                        }
                    }
                }
            }
            // Type annotations are erased in Core (types are tracked separately)
            let lowered = lower_expr(ctx, expr)?;
            // A list literal's cons cells carry no type, so `([Just 1,
            // Nothing] :: [Maybe Int])` reached `sortOn`/`isPrefixOf` with
            // none and its elements compared as words. Stamp the annotation's
            // ground element type on the spine.
            if matches!(expr.as_ref(), Expr::List(..)) {
                if let Ty::List(elem) = ctx.expand_type_aliases(ty) {
                    if elem.free_vars().is_empty() {
                        return Ok(stamp_list_spine(lowered, &elem));
                    }
                }
            }
            // An integer literal annotated at a sized type (`250 :: Word8`)
            // keeps the type: arithmetic on it wraps at that width, and a
            // polymorphic callee's result type is read off it.
            let expanded = ctx.expand_type_aliases(ty);
            if is_sized_int_ty(&expanded) {
                return Ok(stamp_int_literal(lowered, &expanded));
            }
            Ok(lowered)
        }

        Expr::TypeApp(expr, ty, span) => lower_type_app(ctx, expr, ty, *span),

        Expr::Error(span) => {
            // Generate a runtime error expression
            let error_name = Symbol::intern("error");
            let error_var = Var {
                name: error_name,
                id: VarId::new(0),
                ty: Ty::Error,
                checked_ty: Ty::Error,
            };
            let msg = core::Expr::Lit(
                Literal::String(Symbol::intern("pattern match error")),
                Ty::Error,
                *span,
            );
            Ok(core::Expr::App(
                Box::new(core::Expr::Var(error_var, *span)),
                Box::new(msg),
                *span,
            ))
        }
    }
}

/// The Rational `n % d`.
pub(crate) fn rational_literal(n: i64, d: i64, span: Span) -> core::Expr {
    let ratio = Var {
        name: Symbol::intern("%"),
        id: VarId::new(0),
        ty: Ty::Error,
        checked_ty: Ty::Error,
    };
    let int = |v: i64| core::Expr::Lit(Literal::Int(v), Ty::Error, span);
    core::Expr::App(
        Box::new(core::Expr::App(
            Box::new(core::Expr::Var(ratio, span)),
            Box::new(int(n)),
            span,
        )),
        Box::new(int(d)),
        span,
    )
}

/// The fraction a decimal literal denotes (`0.1` is `1/10`, not the double
/// nearest to it), when both parts fit a machine word.
fn decimal_fraction(f: f64) -> Option<(i64, i64)> {
    // The shortest decimal that reads back as `f`: the literal as written,
    // for any of up to 15 digits. `Display` writes no exponent.
    let written = format!("{f}");
    let (whole, fraction) = written.split_once('.').unwrap_or((&written, ""));
    let numerator: i64 = format!("{whole}{fraction}").parse().ok()?;
    let denominator = 10i64.checked_pow(u32::try_from(fraction.len()).ok()?)?;
    Some((numerator, denominator))
}

/// Whether `ty` is `Rational` or a `Ratio a`.
pub(crate) fn is_ratio_type(ty: &Ty) -> bool {
    match ty {
        Ty::Con(c) => c.name.as_str() == "Rational",
        Ty::App(f, _) => matches!(f.as_ref(), Ty::Con(c) if c.name.as_str() == "Ratio"),
        _ => false,
    }
}

/// Lower a literal, packing a STRING literal that is used at type `Text`.
///
/// bhc's `Text` is a real struct — `bhc_text_pack` walks a char list and
/// allocates a `{data ptr, offset, byte_len}` header, and every `Data.Text.*`
/// RTS entry point reads that header. A string literal is a char list, so an
/// OverloadedStrings literal at type `Text` was handed to those functions
/// unconverted: `TIO.putStrLn ("hello" :: Text)` printed an empty line and
/// `T.length` on it segfaulted. `fromString` is gone by Core (it lowers to
/// identity, which is right for `String`), so the conversion has to key off the
/// literal's own occurrence type.
fn lower_lit_at(ctx: &mut LowerContext, lit: &Lit, span: Span) -> LowerResult<core::Expr> {
    let core_lit = lower_lit(lit, span)?;
    // At `Rational`, the fraction: `1.5 :: Rational` stayed a `Double`, whose
    // bits were then read as a pointer to one.
    if let Lit::Float(f) = lit {
        if ctx
            .resolved_expr_ty_opt(span)
            .is_some_and(|t| is_ratio_type(&t))
        {
            if let Some((n, d)) = decimal_fraction(*f) {
                return Ok(rational_literal(n, d, span));
            }
        }
    }
    // A fractional literal at a type the program gives its own `Fractional`
    // instance: `fromRational (toRational d)` through that instance (`V 1 1 *
    // 0.5` multiplied by a machine double's bits).
    if let Lit::Float(f) = lit {
        // At a type variable with a `Fractional` dictionary (BHC-BRIEF-0011):
        // its `fromRational`, as GHC desugars the literal.
        if let Some(dict) = ctx
            .resolved_expr_ty_opt(span)
            .and_then(|t| fractional_dict_at_var(ctx, &t))
        {
            let from_rational = ctx
                .select_method_from_dict(
                    &dict,
                    Symbol::intern("Fractional"),
                    Symbol::intern("fromRational"),
                    span,
                )
                .ok_or_else(|| {
                    crate::LowerError::Internal("Fractional dictionary without fromRational".into())
                })?;
            let double = Ty::Con(TyCon::new(Symbol::intern("Double"), Kind::Star));
            let rational = Ty::Con(TyCon::new(Symbol::intern("Rational"), Kind::Star));
            let to_rational = Var {
                name: Symbol::intern("toRational"),
                id: VarId::new(0),
                ty: Ty::fun(double.clone(), rational),
                checked_ty: Ty::Error,
            };
            let exact = core::Expr::App(
                Box::new(core::Expr::Var(to_rational, span)),
                Box::new(core::Expr::Lit(Literal::Double(*f), double, span)),
                span,
            );
            return Ok(core::Expr::App(
                Box::new(from_rational),
                Box::new(exact),
                span,
            ));
        }
        let resolved = ctx
            .resolved_expr_ty_opt(span)
            .map(|t| ctx.expand_type_aliases(&t))
            .filter(|t| has_concrete_head(t) && !is_builtin_numeric_type(t));
        if let Some(from_rational) = resolved
            .as_ref()
            .and_then(|t| {
                ctx.class_registry()
                    .resolve_instance(Symbol::intern("Fractional"), t)
                    .filter(|(inst, _)| numeric_instance_callable(ctx, "Fractional", inst))
                    .and_then(|(inst, _)| {
                        inst.methods.get(&Symbol::intern("fromRational")).copied()
                    })
            })
            .and_then(|id| ctx.lookup_var(id).cloned())
        {
            let double = Ty::Con(TyCon::new(Symbol::intern("Double"), Kind::Star));
            let rational = Ty::Con(TyCon::new(Symbol::intern("Rational"), Kind::Star));
            let to_rational = Var {
                name: Symbol::intern("toRational"),
                id: VarId::new(0),
                ty: Ty::fun(double.clone(), rational),
                checked_ty: Ty::Error,
            };
            let exact = core::Expr::App(
                Box::new(core::Expr::Var(to_rational, span)),
                Box::new(core::Expr::Lit(Literal::Double(*f), double, span)),
                span,
            );
            return Ok(core::Expr::App(
                Box::new(core::Expr::Var(from_rational, span)),
                Box::new(exact),
                span,
            ));
        }
        // A `Fractional` instance whose context takes a dictionary
        // (`instance Fractional a => Fractional (V a)`, BHC-BRIEF-0011):
        // `fromRational` of its dictionary.
        if bhc_types::fractional_dicts_enabled() {
            if let Some(from_rational) = resolved.as_ref().and_then(|t| {
                ctx.resolve_method_at_concrete_type(
                    Symbol::intern("fromRational"),
                    Symbol::intern("Fractional"),
                    t,
                    span,
                )
            }) {
                let double = Ty::Con(TyCon::new(Symbol::intern("Double"), Kind::Star));
                let rational = Ty::Con(TyCon::new(Symbol::intern("Rational"), Kind::Star));
                let to_rational = Var {
                    name: Symbol::intern("toRational"),
                    id: VarId::new(0),
                    ty: Ty::fun(double.clone(), rational),
                    checked_ty: Ty::Error,
                };
                let exact = core::Expr::App(
                    Box::new(core::Expr::Var(to_rational, span)),
                    Box::new(core::Expr::Lit(Literal::Double(*f), double, span)),
                    span,
                );
                return Ok(core::Expr::App(
                    Box::new(from_rational),
                    Box::new(exact),
                    span,
                ));
            }
        }
    }
    if let Lit::Int(n) = lit {
        // At a type variable with a `Num` dictionary in scope (BHC-BRIEF-0011):
        // that dictionary's `fromInteger`, as GHC desugars every literal.
        if let Some(dict) = ctx
            .resolved_expr_ty_opt(span)
            .and_then(|t| num_dict_at_var(ctx, &t, span))
        {
            let integer = Ty::Con(TyCon::new(Symbol::intern("Integer"), Kind::Star));
            let from_integer =
                select_num_method(ctx, dict, "fromInteger", span).ok_or_else(|| {
                    crate::LowerError::Internal("Num dictionary without fromInteger".into())
                })?;
            return Ok(core::Expr::App(
                Box::new(from_integer),
                Box::new(core::Expr::Lit(Literal::Integer(*n), integer, span)),
                span,
            ));
        }
        // An integer literal typeck resolved at `Integer` is a bignum: as a
        // machine int it reached an `Integer` constructor field or argument
        // unboxed (`ModifiedJulianDay 0` stored a raw 0 the field's readers
        // dereferenced).
        let resolved = ctx
            .resolved_expr_ty_opt(span)
            .map(|t| ctx.expand_type_aliases(&t));
        let con_name = |t: &Ty| match t {
            Ty::Con(c) => Some(c.name.as_str().to_string()),
            _ => None,
        };
        // At a type the program gives its own `Num` instance: that instance's
        // `fromInteger` (`V 1 2 * 2` multiplied by a machine `2`).
        if let Some(from_integer) = resolved
            .as_ref()
            .filter(|t| has_concrete_head(t) && !is_builtin_numeric_type(t))
            .and_then(|t| {
                ctx.class_registry()
                    .resolve_instance(Symbol::intern("Num"), t)
                    .filter(|(inst, _)| numeric_instance_callable(ctx, "Num", inst))
                    .and_then(|(inst, _)| inst.methods.get(&Symbol::intern("fromInteger")).copied())
            })
            .and_then(|id| ctx.lookup_var(id).cloned())
        {
            let integer = Ty::Con(TyCon::new(Symbol::intern("Integer"), Kind::Star));
            return Ok(core::Expr::App(
                Box::new(core::Expr::Var(from_integer, span)),
                Box::new(core::Expr::Lit(Literal::Integer(*n), integer, span)),
                span,
            ));
        }
        // A `Num` instance whose context takes a dictionary (`instance Num a
        // => Num (Poly a)`, BHC-BRIEF-0011): `fromInteger` of its dictionary.
        if crate::dictionary::num_dicts_enabled() {
            if let Some(from_integer) = resolved
                .clone()
                .filter(|t| has_concrete_head(t) && !is_builtin_numeric_type(t))
                .filter(|t| {
                    ctx.class_registry()
                        .resolve_instance(Symbol::intern("Num"), t)
                        .is_some()
                })
                .and_then(|t| {
                    ctx.resolve_method_at_concrete_type(
                        Symbol::intern("fromInteger"),
                        Symbol::intern("Num"),
                        &t,
                        span,
                    )
                })
            {
                let integer = Ty::Con(TyCon::new(Symbol::intern("Integer"), Kind::Star));
                return Ok(core::Expr::App(
                    Box::new(from_integer),
                    Box::new(core::Expr::Lit(Literal::Integer(*n), integer, span)),
                    span,
                ));
            }
        }
        match resolved.as_ref().and_then(con_name).as_deref() {
            Some("Integer") => {
                let ty = Ty::Con(TyCon::new(Symbol::intern("Integer"), Kind::Star));
                return Ok(core::Expr::Lit(Literal::Integer(*n), ty, span));
            }
            // An integer literal at a floating type (`posixSecondsToUTCTime
            // 1700000000`, `POSIXTime` = `Double`) passed as a machine int
            // was read as the double with those bits — a denormal ≈ 0.
            Some("Double") => {
                let ty = Ty::Con(TyCon::new(Symbol::intern("Double"), Kind::Star));
                return Ok(core::Expr::Lit(Literal::Double(*n as f64), ty, span));
            }
            // Likewise at `Float`: `(16777216 :: Float)` in a tuple was shown
            // as the float with the integer's bits.
            Some("Float") => {
                let ty = Ty::Con(TyCon::new(Symbol::intern("Float"), Kind::Star));
                return Ok(core::Expr::Lit(Literal::Float(*n as f64), ty, span));
            }
            // At a narrow fixed-width type the value wraps to its width, as
            // GHC's `fromInteger` does: `300 :: Word8` printed `300`, not
            // `44`, and `200 :: Int8` printed `200`, not `-56`.
            Some(narrow) if narrow_literal_value(narrow, *n).is_some() => {
                let wrapped = narrow_literal_value(narrow, *n).unwrap_or_default();
                return Ok(core::Expr::Lit(Literal::Int(wrapped), Ty::Error, span));
            }
            // At `Rational`: `n % 1`. A bare machine int in a `[Rational]`
            // reached `bhc_rational_compare` as a null pointer (#163).
            Some("Rational") => return Ok(rational_literal(*n as i64, 1, span)),
            _ if resolved.as_ref().is_some_and(|t| {
                matches!(t, Ty::App(f, _)
                if matches!(f.as_ref(), Ty::Con(c) if c.name.as_str() == "Ratio"))
            }) =>
            {
                return Ok(rational_literal(*n as i64, 1, span));
            }
            _ => {}
        }
        // At a type variable (a literal in a class-polymorphic body), keep the
        // variable: a specialized copy (`numeric_specialize`) substitutes it
        // and turns the literal into an `Integer`/`Double` one. The machine
        // literal itself is unchanged.
        if let (Some(tv @ Ty::Var(_)), core::Expr::Lit(l, _, s)) = (resolved, &core_lit) {
            return Ok(core::Expr::Lit(l.clone(), tv, *s));
        }
    }
    if !matches!(lit, Lit::String(_)) {
        return Ok(core_lit);
    }
    // The literal's type at this occurrence: what typeck recorded, else the
    // caller's expected type. An OverloadedStrings literal in an imported
    // constructor's `Text` field is recorded by typeck as its default `[Char]`,
    // so the expected type (the field type, pushed in by
    // `propagate_constructor_field_tys`) is the authority there and must win.
    // `refined_occurrence_ty` keeps a CONCRETE recorded type over the hint,
    // and the recorded `[Char]` is concrete — so an expected `Text` is checked
    // first, explicitly (`Str "hi"` with pandoc-types' imported `Str`).
    let occ = ctx
        .expected_ty_opt(span)
        .filter(ty_head_is_text)
        .or_else(|| refined_occurrence_ty(ctx, span))
        .or_else(|| ctx.expected_ty_opt(span));

    // `Text` is packed directly (its RTS entry points read a `{len, bytes}`
    // header, not a char list).
    if occ.as_ref().is_some_and(ty_head_is_text) {
        let pack = Var {
            name: Symbol::intern("Data.Text.pack"),
            id: VarId::new(0),
            ty: Ty::Error,
            checked_ty: Ty::Error,
        };
        return Ok(core::Expr::App(
            Box::new(core::Expr::Var(pack, span)),
            Box::new(core_lit),
            span,
        ));
    }

    // `ByteString`, strict or lazy, is packed the same way: its RTS entry
    // points read a header too. A literal at `ByteString` stayed a char list
    // and was read as one: `BS.length ("four" :: ByteString)` was 0 and
    // `BC.putStrLn "lit"` printed an empty line.
    if let Some(pack) = occ.as_ref().and_then(bytestring_pack_for) {
        let pack = Var {
            name: Symbol::intern(pack),
            id: VarId::new(0),
            ty: Ty::Error,
            checked_ty: Ty::Error,
        };
        return Ok(core::Expr::App(
            Box::new(core::Expr::Var(pack, span)),
            Box::new(core_lit),
            span,
        ));
    }

    // OverloadedStrings at a user type: dispatch its `IsString` instance's
    // `fromString`. BHC otherwise lowers every string literal to a `[Char]`
    // (identity `fromString`, right only for `String` itself), so a literal at
    // a user newtype like blaze's `AttributeValue`/`StaticString` kept the raw
    // char list and the type's accessor read it as the wrapped value — garbage.
    // Only concrete user types are dispatched; the string-shaped builtins keep
    // their existing lowering.
    if let Some(ty) = occ {
        if dispatchable_isstring_ty(&ty) {
            if let Some(from_string) = ctx.resolve_method_at_concrete_type(
                Symbol::intern("fromString"),
                Symbol::intern("IsString"),
                &ty,
                span,
            ) {
                return Ok(core::Expr::App(
                    Box::new(from_string),
                    Box::new(core_lit),
                    span,
                ));
            }
        }
    }

    Ok(core_lit)
}

/// Whether an OverloadedStrings literal at this type should dispatch a user
/// `IsString` instance's `fromString` (rather than stay a `[Char]`).
///
/// The string-shaped builtins are excluded: `String`/`[Char]` IS the literal's
/// native form, and `Text`/`ByteString` have dedicated lowering. Everything
/// else with a concrete head constructor is a candidate — if no instance is in
/// scope, `resolve_method_at_concrete_type` returns `None` and the caller falls
/// back to the char list unchanged.
fn dispatchable_isstring_ty(ty: &Ty) -> bool {
    match ty {
        Ty::Con(c) => {
            !matches!(
                c.name.as_str(),
                "String" | "Char" | "Text" | "LazyText" | "ByteString"
            ) && !c.name.as_str().ends_with(".Text")
                && !c.name.as_str().ends_with(".ByteString")
        }
        // A saturated head like `Doc Text` — dispatch on the head constructor.
        Ty::App(f, _) => dispatchable_isstring_ty(f),
        // `[Char]` and bare lists are the native string form.
        _ => false,
    }
}

/// The builtin that packs a string literal into this type, when its head is
/// a `ByteString`: strict (`ByteString`, `Data.ByteString.ByteString`) or
/// lazy (`LazyByteString`, as the type checker names `Data.ByteString.Lazy`'s,
/// or that module's name spelled out).
fn bytestring_pack_for(ty: &Ty) -> Option<&'static str> {
    match ty {
        Ty::Con(c) => {
            let n = c.name.as_str();
            if n == "LazyByteString"
                || n.ends_with(".LazyByteString")
                || n.ends_with(".Lazy.ByteString")
            {
                Some("Data.ByteString.Lazy.pack")
            } else if n == "ByteString" || n.ends_with(".ByteString") {
                Some("Data.ByteString.pack")
            } else {
                None
            }
        }
        Ty::App(f, _) => bytestring_pack_for(f),
        _ => None,
    }
}

/// Whether a type's head is the strict `Data.Text.Text`, spelled bare or
/// qualified. A field type recovered from an imported constructor's signature
/// (e.g. `ChoiceString`'s `Text :: Data.Text.Text -> ChoiceString`) keeps its
/// qualifier, so the exact-name check would miss it and leave an
/// OverloadedStrings literal in that field an unpacked char list — read later
/// as a `{len, bytes}` Text header, it segfaults. Mirrors codegen's
/// `is_text_type`, minus the lazy variant (packing targets strict Text).
fn ty_head_is_text(ty: &Ty) -> bool {
    match ty {
        Ty::Con(c) => {
            let n = c.name.as_str();
            n == "Text" || n.ends_with(".Text")
        }
        Ty::App(f, _) => ty_head_is_text(f),
        _ => false,
    }
}

/// Lower a literal to Core.
/// An integer literal's value at a narrow fixed-width type, wrapped to the
/// type's width as GHC's `fromInteger` does (`300 :: Word8` is `44`, `200 ::
/// Int8` is `-56`). `None` for any other type.
pub(crate) fn narrow_literal_value(type_name: &str, n: i128) -> Option<i64> {
    Some(match type_name {
        "Word8" => i64::from(n as u8),
        "Word16" => i64::from(n as u16),
        "Word32" => i64::from(n as u32),
        "Int8" => i64::from(n as i8),
        "Int16" => i64::from(n as i16),
        "Int32" => i64::from(n as i32),
        _ => return None,
    })
}

fn lower_lit(lit: &Lit, span: Span) -> LowerResult<core::Expr> {
    let core_lit = match lit {
        Lit::Int(n) => Literal::Int(*n as i64),
        Lit::Float(f) => Literal::Float(*f),
        Lit::Char(c) => Literal::Char(*c),
        Lit::String(s) => Literal::String(*s),
    };
    Ok(core::Expr::Lit(core_lit, Ty::Error, span))
}

/// From a monad-family method occurrence's instantiated type, recover the
/// monad/functor constructor `m` it is used at. For `<|> :: P a -> P a -> P a`
/// the first parameter is `P a` — strip one `App` to get `P`'s head
/// application; for a nullary/result-only method (`mzero :: P a`) use the
/// result type itself. Returns None when the shape doesn't match (e.g. the
/// occurrence type is still a bare variable), letting the caller fall through.
/// Whether a type's head is a concrete constructor — dispatching an instance
/// at a bare type VARIABLE would unify with any instance (the first match),
/// turning a constraint-dict method like `Future`'s `mempty = return mempty`
/// into a self-referential loop.
pub(crate) fn has_concrete_head(ty: &Ty) -> bool {
    match ty {
        Ty::Con(_) | Ty::List(_) | Ty::Tuple(_) | Ty::Prim(_) => true,
        Ty::App(f, _) => has_concrete_head(f),
        _ => false,
    }
}

/// Whether the binding being lowered RETURNS in the monad an in-scope
/// dictionary for `class_name` is for.
///
/// This is the discriminator for a value-position monad method, where the
/// occurrence itself carries no usable type. `runParsecT :: Monad m => … -> m
/// (Consumed …)` returns in `m`, the dictionary's own monad, so a bare
/// `return` there means that monad's `pure`. `poly :: Monad m => ParsecT
/// String () m SourcePos` returns in ParsecT, so its `return` is ParsecT's —
/// routing that one to the INNER monad's dictionary is the same wrong-monad
/// selection `in_scope_dict_matches` exists to prevent, and it segfaults the
/// parser probes.
fn binding_returns_in_dict_monad(ctx: &LowerContext, class_name: Symbol) -> bool {
    fn result_of(t: &Ty) -> &Ty {
        match t {
            Ty::Fun(_, r) => result_of(r),
            other => other,
        }
    }
    let Some(dict_ty) = ctx.lookup_dict_ty(class_name).cloned() else {
        return false;
    };
    ctx.current_binding_sig()
        .is_some_and(|sig| same_type_head(&dict_ty, result_of(sig)))
}

/// Whether this occurrence's recorded monad is a type VARIABLE and the
/// in-scope `Monad` dictionary is for a variable too. `askx = RdT return`
/// under `Monad m =>` passes the inner monad's `return` as a value; the
/// binding returns in `RdT`, so `binding_returns_in_dict_monad` says no and
/// the bare builtin `return` was left in a dictionary-passed position.
fn occurrence_in_dict_monad_var(ctx: &LowerContext, span: Span) -> bool {
    fn head(ty: &Ty) -> &Ty {
        match ty {
            Ty::App(f, _) => head(f),
            other => other,
        }
    }
    let monad = Symbol::intern("Monad");
    // An UNTYPED `Monad` dictionary (an instance context's, or a method-level
    // one like `lift`'s) is for the instance's inner monad variable — under
    // the closure IO model, what `lift m = ExceptT (m >>= \a -> return (Right
    // a))` must `return` in.
    let dict_is_var = match ctx.lookup_dict_ty(monad) {
        Some(t) => matches!(head(t), Ty::Var(_)),
        None => io_closure_mode() && ctx.lookup_dict(monad).is_some(),
    };
    let occ_is_var = refined_occurrence_ty(ctx, span)
        .as_ref()
        .and_then(monad_head_of_method_occurrence)
        .is_some_and(|h| matches!(h, Ty::Var(_)));
    dict_is_var && occ_is_var
}

/// Whether an in-scope dictionary for `class_name` is one this occurrence
/// should actually be selecting a method from.
///
/// `lookup_dict` matches by CLASS ALONE, so it returns a dictionary for any
/// type. That is fine for a user class, where at most one is in scope. It is
/// wrong for the monad family once a binding constrained over its OWN monad
/// puts a `Monad m` dictionary in scope: parsec's `getPosition :: Monad m =>
/// ParsecT s u m SourcePos` selected its do-block's `>>=` out of the dictionary
/// for ParsecT's INNER monad, so every parser ran from a garbage state and
/// `getPosition` reported column 0.
///
/// The default when the occurrence's monad cannot be determined is to REFUSE.
/// Before monad-family constraints became dictionary-passed, no such dictionary
/// was ever in scope and these methods went to the concrete-instance dispatch
/// below; refusing restores exactly that behaviour instead of guessing.
fn in_scope_dict_matches(ctx: &LowerContext, class_name: Symbol, span: Span) -> bool {
    // A `Show`/`Eq`/`Ord`/`Read` dictionary in scope is for a type variable.
    // An occurrence whose type has none is the concrete type's own method:
    // `show (n :: Int) ++ show b` under `Show b` showed `n` through `b`'s
    // dictionary, reading the number as an address.
    if (crate::dictionary::is_desc_dict_class(class_name.as_str()) || class_name.as_str() == "Read")
        && ctx
            .resolved_expr_ty_opt(span)
            .is_some_and(|occ| matches!(occ, Ty::Fun(..)) && occ.free_vars().is_empty())
    {
        return false;
    }
    let Some(dict_ty) = ctx.lookup_dict_ty(class_name).cloned() else {
        // An instance context's monad dictionary is registered untyped, but
        // the context says it is for a type variable: an occurrence at a
        // CONCRETE monad is not its. pandoc's `withQuoteContext` (in `instance
        // Monad m => HasQuoteContext ParserState m`) ran its ParsecT do-block
        // with `m`'s `>>=`. An unrecorded occurrence keeps the old answer.
        if ctx.instance_context_var_arg(class_name).is_some() {
            fn result_head(t: &Ty) -> &Ty {
                match t {
                    Ty::Fun(_, r) => result_head(r),
                    Ty::App(f, _) => result_head(f),
                    other => other,
                }
            }
            // A do-block bind's recorded type can lack its first argument
            // (`(a -> ParsecT …) -> ParsecT …`); its RESULT still names the
            // monad.
            let occ = refined_occurrence_ty(ctx, span);
            let occ_head = occ
                .as_ref()
                .and_then(monad_head_of_method_occurrence)
                .or_else(|| occ.as_ref().map(|t| result_head(t).clone()));
            // The monad itself is usually applied (`ParsecT s u m`): look
            // at its head constructor.
            if matches!(occ_head.as_ref().map(result_head), Some(Ty::Con(_))) {
                return false;
            }
        }
        // No recorded type: this dictionary predates the witness (an
        // existential pattern match, say), so keep the old behaviour.
        return true;
    };
    // A VALUE class is parameterized by the value type itself, which every
    // method returns (`mempty :: c`, `(<>) :: c -> c -> c`, `mconcat :: [c]
    // -> c`, `def :: a`). Reading a monad head off `c` found nothing, so a bare
    // `mempty` inside `Monoid c =>` ignored the dictionary in scope and fell to
    // the list builtin. Compare the result type's head instead; an unrecorded
    // occurrence takes the dictionary in scope.
    if matches!(class_name.as_str(), "Semigroup" | "Monoid" | "Default") {
        fn result_of(ty: &Ty) -> &Ty {
            match ty {
                Ty::Fun(_, r) => result_of(r),
                t => t,
            }
        }
        return match refined_occurrence_ty(ctx, span) {
            Some(occ) => same_type_head(&dict_ty, result_of(&occ)),
            None => true,
        };
    }
    let occ_head = refined_occurrence_ty(ctx, span)
        .as_ref()
        .and_then(monad_head_of_method_occurrence);
    if dispatch_dbg() {
        eprintln!(
            "[dict-match] {class_name}: dict_ty={dict_ty:?} occ={:?} head={occ_head:?}",
            refined_occurrence_ty(ctx, span)
        );
    }
    match occ_head {
        // A dictionary for one monad must not answer for another, whatever
        // the class. `readWithM p` runs `p` at `ParsecT Sources st m` inside a
        // `PandocMonad m =>` binding, so pandoc's `getCommonState` — a
        // PandocMonad method the ParsecT instance defines as `lift
        // getCommonState` — was selected from the dictionary for `m` and the
        // parser was handed an ExceptT-over-StateT action to run.
        // A multi-parameter class's dictionary is for ALL its arguments, and
        // the monad is not necessarily the first: `MonadSt s m` records
        // `s := Int` first, which never matched `getx`'s monad `m`.
        // Nor need the class's monad be the occurrence's head: pandoc's
        // `HasQuoteContext st m` has `getQuoteContext :: ParsecT s st m
        // QuoteContext`, whose head is ParsecT while the dictionary is for `st`
        // and the INNER `m`. A dictionary argument that is a type variable the
        // occurrence type mentions is that dictionary's; otherwise the method
        // fell to a stub inside `failIfInQuoteContext`, and every markdown read
        // with `smart` on aborted.
        Some(occ_head) if ctx.class_param_count(class_name) > 1 => {
            let occ = refined_occurrence_ty(ctx, span);
            ctx.lookup_dict_args(class_name).is_some_and(|args| {
                args.iter().any(|a| {
                    same_type_head(a, &occ_head)
                        || matches!(a, Ty::Var(v) if occ.as_ref().is_some_and(|o| {
                            o.free_vars().iter().any(|fv| fv.id == v.id)
                        }))
                })
            })
        }
        Some(occ_head) => same_type_head(&dict_ty, &occ_head),
        // Nothing recorded: keep what each class kind did before.
        None => !ctx.is_monad_family_class(class_name),
    }
}

/// Whether two types name the same monad, comparing only head constructors —
/// `ParsecT s u m` and `ParsecT [Char] () IO` are the same monad, and a type
/// variable matches only another variable.
pub(crate) fn same_type_head(a: &Ty, b: &Ty) -> bool {
    fn head(ty: &Ty) -> &Ty {
        match ty {
            Ty::App(f, _) => head(f),
            other => other,
        }
    }
    match (head(a), head(b)) {
        (Ty::Con(x), Ty::Con(y)) => x.name == y.name,
        (Ty::Var(_), Ty::Var(_)) => true,
        _ => false,
    }
}

pub(crate) fn monad_head_of_method_occurrence(ty: &Ty) -> Option<Ty> {
    fn applied_to(ty: &Ty) -> Option<Ty> {
        match ty {
            Ty::App(m, _) => Some(m.as_ref().clone()),
            _ => None,
        }
    }
    fn result_of(ty: &Ty) -> &Ty {
        match ty {
            Ty::Fun(_, r) => result_of(r),
            t => t,
        }
    }
    let from_first_arg = match ty {
        // `x -> m x` is `pure` or `return`, whose argument is a plain value:
        // in `pure = MaybeT . return . Just` it is a `Maybe a`, and the monad
        // is the result's `m`, not `Maybe`.
        Ty::Fun(a, r) if matches!(r.as_ref(), Ty::App(_, x) if x == a) => None,
        Ty::Fun(a, _) => applied_to(a),
        t => applied_to(t),
    };
    // `>>=` and friends carry the monad in their first argument; a method
    // like `getsCommonState :: (CommonState -> a) -> m a` carries it only in
    // the RESULT, and without that the occurrence said nothing and the
    // dictionary in scope answered for a monad that was not the use site's.
    from_first_arg.or_else(|| applied_to(result_of(ty)))
}

/// The class and method of a use of a class method whose own constraints are
/// dictionary-passed (`query :: Monoid c => …`), if `def_ref` is one.
fn method_level_target(ctx: &LowerContext, def_ref: &DefRef) -> Option<(Symbol, Symbol)> {
    let name = ctx.lookup_var(def_ref.def_id)?.name;
    // An imported method may carry its module qualifier (`Text.Pandoc.Walk.
    // query`); class method tables are keyed by the bare name.
    let bare = match name.as_str().rsplit_once('.') {
        Some((module, bare))
            if !bare.is_empty()
                && module.chars().next().is_some_and(char::is_uppercase)
                && bare
                    .chars()
                    .next()
                    .is_some_and(|c| c.is_lowercase() || c == '_') =>
        {
            Symbol::intern(bare)
        }
        _ => name,
    };
    // By reference, not by name: the pattern-bound `query` of `let (query,
    // fragment) = break …` is no `Walkable` method, and was lowered as
    // `query 0`.
    let class = ctx.class_method_of_def(def_ref.def_id, bare)?;
    ctx.method_level_dict_constraints(class, bare)?;
    Some((class, bare))
}

/// A class method with method-level dictionaries used as a VALUE (not the
/// head of an application): apply them to the selected method.
fn apply_method_level_dicts_to_value(
    ctx: &mut LowerContext,
    def_ref: &DefRef,
    e: core::Expr,
) -> core::Expr {
    if ctx.method_level_active.contains(&def_ref.span) {
        return e;
    }
    let Some((class, method)) = method_level_target(ctx, def_ref) else {
        return e;
    };
    let Some(dicts) = ctx.method_level_dicts_at(class, method, def_ref.span) else {
        return e;
    };
    dicts.into_iter().fold(e, |acc, d| {
        core::Expr::App(Box::new(acc), Box::new(d), def_ref.span)
    })
}

/// `lower_app`, supplying the method-level dictionaries of a class method at
/// the head of the spine. Every instance's implementation of such a method
/// takes them right after its instance dictionaries, so they go immediately
/// before the spine's value arguments, whichever path resolved the method.
fn lower_app_with_method_level(
    ctx: &mut LowerContext,
    f: &hir::Expr,
    x: &hir::Expr,
    span: Span,
) -> LowerResult<core::Expr> {
    let mut head = f;
    let mut n_args = 1usize;
    while let Expr::App(g, _, _) = head {
        head = g.as_ref();
        n_args += 1;
    }
    let target = match head {
        Expr::Var(dr) if !ctx.method_level_active.contains(&dr.span) => {
            method_level_target(ctx, dr).map(|t| (t, dr.span))
        }
        _ => None,
    };
    let Some(((class, method), head_span)) = target else {
        return lower_app(ctx, f, x, span);
    };
    ctx.method_level_active.insert(head_span);
    let lowered = lower_app(ctx, f, x, span);
    ctx.method_level_active.remove(&head_span);
    let e = lowered?;
    let Some(dicts) = ctx.method_level_dicts_at(class, method, head_span) else {
        return Ok(e);
    };
    #[allow(clippy::result_large_err)]
    fn insert(
        e: core::Expr,
        n: usize,
        dicts: &[core::Expr],
        span: Span,
    ) -> Result<core::Expr, core::Expr> {
        if n == 0 {
            return Ok(dicts.iter().fold(e, |acc, d| {
                core::Expr::App(Box::new(acc), Box::new(d.clone()), span)
            }));
        }
        match e {
            core::Expr::App(g, a, sp) => match insert(*g, n - 1, dicts, span) {
                Ok(g) => Ok(core::Expr::App(Box::new(g), a, sp)),
                Err(g) => Err(core::Expr::App(Box::new(g), a, sp)),
            },
            core::Expr::Let(b, body, sp) => match insert(*body, n, dicts, span) {
                Ok(body) => Ok(core::Expr::Let(b, Box::new(body), sp)),
                Err(body) => Err(core::Expr::Let(b, Box::new(body), sp)),
            },
            other => Err(other),
        }
    }
    match insert(e, n_args, &dicts, span) {
        Ok(e) => Ok(e),
        Err(e) => {
            if crate::context::ml_dbg() {
                eprintln!("[ml] {class}.{method}: could not place method-level dicts at {span:?}");
            }
            Ok(e)
        }
    }
}

/// `foldMap f xs` whose Monoid is NOT a list, as
/// `foldr (\x acc -> mappend (f x) acc) mempty xs` over that Monoid's
/// dictionary.
///
/// codegen implements the `foldMap` builtin as `concatMap`, i.e. at the list
/// Monoid only. pandoc's `Walkable` reaches every `query` through
/// `F.foldMap (query f)` — at `Min Int` for section levels, at `Text` for
/// `stringify` — and those results were walked as cons cells. The Monoid comes
/// from the occurrence type `(a -> m) -> t a -> m`: a concrete `m` builds its
/// instance dictionary, a variable `m` takes the Monoid dictionary in scope
/// (the enclosing binding's own `Monoid m =>`). A list `m`, or an `m` that
/// neither resolves, keeps the builtin.
fn lower_fold_map_via_monoid(ctx: &mut LowerContext, span: Span) -> Option<core::Expr> {
    let occ = ctx.resolved_expr_ty_opt(span)?;
    let Ty::Fun(f_ty, _) = &occ else {
        return None;
    };
    let Ty::Fun(_, m_ty) = f_ty.as_ref() else {
        return None;
    };
    let m_ty = ctx.expand_type_aliases(m_ty);
    let monoid = Symbol::intern("Monoid");
    let dict_expr = match &m_ty {
        Ty::List(_) => return None,
        Ty::Var(_) => core::Expr::Var(ctx.lookup_dict(monoid)?.clone(), span),
        t if has_concrete_head(t) => {
            ctx.resolve_dictionary(&Constraint::new(monoid, t.clone(), span), span)?
        }
        _ => return None,
    };
    let dict_var = ctx.fresh_var("$dFoldMap", Ty::Error, span);
    let mappend =
        ctx.select_method_from_dict(&dict_var, monoid, Symbol::intern("mappend"), span)?;
    let mempty = ctx.select_method_from_dict(&dict_var, monoid, Symbol::intern("mempty"), span)?;
    let f = ctx.fresh_var("$fm_f", Ty::Error, span);
    let xs = ctx.fresh_var("$fm_xs", Ty::Error, span);
    let x = ctx.fresh_var("$fm_x", Ty::Error, span);
    let acc = ctx.fresh_var("$fm_acc", Ty::Error, span);
    let app = |a: core::Expr, b: core::Expr| core::Expr::App(Box::new(a), Box::new(b), span);
    let var = |v: &Var| core::Expr::Var(v.clone(), span);
    // \x acc -> mappend (f x) acc
    let step = core::Expr::Lam(
        x.clone(),
        Box::new(core::Expr::Lam(
            acc.clone(),
            Box::new(app(app(mappend, app(var(&f), var(&x))), var(&acc))),
            span,
        )),
        span,
    );
    let foldr_var = Var {
        name: Symbol::intern("foldr"),
        id: VarId::new(0),
        ty: Ty::Error,
        checked_ty: Ty::Error,
    };
    let body = app(
        app(app(core::Expr::Var(foldr_var, span), step), mempty),
        var(&xs),
    );
    let lam = core::Expr::Lam(f, Box::new(core::Expr::Lam(xs, Box::new(body), span)), span);
    Some(core::Expr::Let(
        Box::new(Bind::NonRec(dict_var, Box::new(dict_expr))),
        Box::new(lam),
        span,
    ))
}

/// `maximum`/`minimum`/`sort` over a list whose element type is a type
/// variable, through the `Ord` dictionary in scope (the binding's own
/// `Ord a =>`, or a class's `Ord` superclass in its default method):
/// `foldl1 max`, `foldl1 min`, `sortBy compare`.
///
/// The builtins compare raw words, so at a boxed element they compared
/// addresses (`big :: Ord a => [a] -> a; big = maximum` returned the first
/// constructor of a derived-`Ord` enumeration, not the largest).
fn lower_ord_list_via_dict(ctx: &mut LowerContext, name: &str, span: Span) -> Option<core::Expr> {
    let occ = ctx.resolved_expr_ty_opt(span)?;
    let occ = crate::context::canonical_list_spelling(&occ);
    let Ty::Fun(arg, _) = &occ else {
        return None;
    };
    let Ty::List(elem) = arg.as_ref() else {
        return None;
    };
    if !matches!(elem.as_ref(), Ty::Var(_)) {
        return None;
    }
    let ord = Symbol::intern("Ord");
    let method = match name {
        "maximum" => "max",
        "minimum" => "min",
        _ => "compare",
    };
    let method_expr = class_method_in_scope(ctx, ord, method, span)?;
    let builtin = if name == "sort" { "sortBy" } else { "foldl1" };
    let f = Var {
        name: Symbol::intern(builtin),
        id: VarId::new(0),
        ty: Ty::Error,
        checked_ty: Ty::Error,
    };
    Some(core::Expr::App(
        Box::new(core::Expr::Var(f, span)),
        Box::new(method_expr),
        span,
    ))
}

/// `class.method` from a dictionary known to be for the type variable `ty`.
fn method_at_signature_var(
    ctx: &mut LowerContext,
    class: Symbol,
    method: &str,
    ty: &Ty,
    span: Span,
) -> Option<core::Expr> {
    let dict = ctx.dict_known_for_var(class, &ctx.to_signature_vars_pub(ty), span)?;
    select_from_dict_expr(ctx, dict, class.as_str(), method, span)
}

/// `case found of { Nothing -> Nothing; Just p -> Just (snd p) }`.
fn value_of_found_pair(
    ctx: &mut LowerContext,
    found: core::Expr,
    result_ty: Ty,
    span: Span,
) -> core::Expr {
    let app = |f: core::Expr, a: core::Expr| core::Expr::App(Box::new(f), Box::new(a), span);
    let pair = ctx.fresh_var("lookup_f", Ty::Error, span);
    let maybe = TyCon::new(Symbol::intern("Maybe"), Kind::Star);
    let alts = vec![
        Alt {
            con: AltCon::DataCon(DataCon {
                name: Symbol::intern("Nothing"),
                ty_con: maybe.clone(),
                tag: 0,
                arity: 0,
            }),
            binders: vec![],
            rhs: nullary_var("Nothing", span),
        },
        Alt {
            con: AltCon::DataCon(DataCon {
                name: Symbol::intern("Just"),
                ty_con: maybe,
                tag: 1,
                arity: 1,
            }),
            binders: vec![pair.clone()],
            rhs: app(
                nullary_var("Just", span),
                app(nullary_var("snd", span), core::Expr::Var(pair, span)),
            ),
        },
    ];
    core::Expr::Case(Box::new(found), alts, result_ty, span)
}

/// `class.method` from the dictionary in scope: the class's own, or one
/// whose class reaches it through superclasses (`Ord a =>` gives `Eq`'s
/// `==`; a class default gets its class's superclasses).
fn class_method_in_scope(
    ctx: &mut LowerContext,
    class: Symbol,
    method: &str,
    span: Span,
) -> Option<core::Expr> {
    if let Some(dict) = ctx.lookup_dict(class).cloned() {
        return ctx.select_method_from_dict(&dict, class, Symbol::intern(method), span);
    }
    ctx.select_method_via_superclass(class, Symbol::intern(method), span)
}

/// The key (element) type of the container a `Data.Map` or `Data.Set`
/// operation of type `occ` compares keys of, for the operations that do.
fn compared_key_of_op(ctx: &LowerContext, name: &str, occ: &Ty) -> Option<Ty> {
    let mut params = Vec::new();
    let mut result = occ;
    while let Ty::Fun(p, r) = result {
        params.push(p.as_ref());
        result = r.as_ref();
    }
    match name {
        "Data.Map.lookup" | "Data.Map.member" | "Data.Map.notMember" | "Data.Set.member"
        | "Data.Set.notMember" => params.first().map(|k| (*k).clone()),
        "Data.Map.findWithDefault" | "Data.Map.!" => params.get(1).map(|k| (*k).clone()),
        "Data.Map.insert"
        | "Data.Map.insertWith"
        | "Data.Map.delete"
        | "Data.Map.adjust"
        | "Data.Map.alter"
        | "Data.Map.update"
        | "Data.Map.fromList"
        | "Data.Map.fromListWith"
        | "Data.Map.mapKeys" => match ctx.expand_type_aliases(result) {
            Ty::App(f, _) => match *f {
                Ty::App(_, k) => Some(*k),
                _ => None,
            },
            _ => None,
        },
        "Data.Set.insert" | "Data.Set.delete" | "Data.Set.fromList" | "Data.Set.map" => {
            match ctx.expand_type_aliases(result) {
                Ty::App(_, k) => Some(*k),
                _ => None,
            }
        }
        _ => None,
    }
}

/// `$keyed desc op`: a `Map` or `Set` operation whose key type has type
/// variables an `Ord` dictionary in scope describes. Codegen compares the
/// keys by that descriptor. With the operation's type alone it knew nothing
/// of the keys and compared them as words, so under `Ord k =>` two equal
/// strings were two keys.
fn keyed_container_op(ctx: &mut LowerContext, name: Symbol, span: Span) -> Option<core::Expr> {
    if !(name.as_str().starts_with("Data.Map.") || name.as_str().starts_with("Data.Set.")) {
        return None;
    }
    let occ = ctx.resolved_expr_ty_opt(span)?;
    let key = compared_key_of_op(ctx, name.as_str(), &occ)?;
    if !has_type_variables(&key) || !ctx.described_in_scope(&key, span) {
        return None;
    }
    let desc = ctx.type_desc_expr(&key, span)?;
    let var = |name: Symbol, ty: Ty| {
        core::Expr::Var(
            Var {
                name,
                id: VarId::new(0),
                ty,
                checked_ty: Ty::Error,
            },
            span,
        )
    };
    let keyed_ty = Ty::fun(Ty::Error, Ty::fun(occ.clone(), occ.clone()));
    let head = var(Symbol::intern(core::KEYED_CONTAINER_OP), keyed_ty);
    let app = |f: core::Expr, a: core::Expr| core::Expr::App(Box::new(f), Box::new(a), span);
    Some(app(app(head, desc), var(name, occ)))
}

/// The unqualified name of a `Prelude`, `Data.List` or `Data.Foldable`
/// function. `None` for the same name in another module: `Data.Map.delete`
/// under `Ord k =>` was compiled as the list `delete`, and crashed.
fn list_function_name(name: &str) -> Option<&str> {
    match name.rsplit_once('.') {
        None => Some(name),
        Some((
            "Prelude" | "Data.List" | "Data.OldList" | "Data.Foldable" | "GHC.List" | "GHC.OldList",
            bare,
        )) => Some(bare),
        Some(_) => None,
    }
}

/// The list functions that compare elements for equality, at a type-variable
/// element, through the `Eq` dictionary in scope: `nub` is `nubBy (==)`,
/// `elem x` is `any (x ==)`, `elemIndex x` is `findIndex (x ==)`, ...;
/// `elemIndex` also at a concrete element (its builtin compared words).
///
/// The builtins compared raw words, i.e. addresses at a boxed element:
/// `uniq :: Eq a => [a] -> [a]; uniq = nub` kept every duplicate, and
/// `elem` under `Eq a =>` was always `False` for a constructor.
fn lower_eq_list_via_dict(ctx: &mut LowerContext, name: &str, span: Span) -> Option<core::Expr> {
    let occ = ctx.resolved_expr_ty_opt(span)?;
    let occ = crate::context::canonical_list_spelling(&occ);
    let Ty::Fun(arg, _) = &occ else {
        return None;
    };
    let elem_ty = match arg.as_ref() {
        Ty::List(e) => e.as_ref().clone(),
        t => t.clone(),
    };
    let eq = Symbol::intern("Eq");
    let eq_expr = match &elem_ty {
        Ty::Var(_) => method_at_signature_var(ctx, eq, "==", &elem_ty, span)
            .or_else(|| class_method_in_scope(ctx, eq, "==", span))?,
        // `nub (xs :: [(a, b)])`: through the variables' descriptors.
        t if has_type_variables(t) && has_concrete_head(t) => {
            if !ctx.described_in_scope(t, span) {
                return None;
            }
            let desc = ctx.type_desc_expr(t, span)?;
            let mut fresh = |n: &str| ctx.fresh_var(n, Ty::Error, span);
            let dict = crate::dictionary::desc_dict_expr("Eq", desc, &mut fresh, span)?;
            select_from_dict_expr(ctx, dict, "Eq", "==", span)?
        }
        t if name == "elemIndex" && has_concrete_head(t) && !has_type_variables(t) => {
            let dict = ctx.resolve_dictionary(&Constraint::new(eq, t.clone(), span), span)?;
            let dict_var = ctx.fresh_var("$dEqIdx", Ty::Error, span);
            let sel = ctx.select_method_from_dict(&dict_var, eq, Symbol::intern("=="), span)?;
            core::Expr::Let(
                Box::new(Bind::NonRec(dict_var, Box::new(dict))),
                Box::new(sel),
                span,
            )
        }
        _ => return None,
    };
    let builtin = |n: &str| {
        core::Expr::Var(
            Var {
                name: Symbol::intern(n),
                id: VarId::new(0),
                ty: Ty::Error,
                checked_ty: Ty::Error,
            },
            span,
        )
    };
    let app = |a: core::Expr, b: core::Expr| core::Expr::App(Box::new(a), Box::new(b), span);
    let by = match name {
        "nub" => Some("nubBy"),
        "group" => Some("groupBy"),
        "delete" => Some("deleteBy"),
        "union" => Some("unionBy"),
        "intersect" => Some("intersectBy"),
        _ => None,
    };
    if let Some(by) = by {
        return Some(app(builtin(by), eq_expr));
    }
    // \x -> any (eq x)   /   \x xs -> not (any (eq x) xs)   /   findIndex
    let x = ctx.fresh_var("$el_x", Ty::Error, span);
    let xs = ctx.fresh_var("$el_xs", Ty::Error, span);
    let test = app(eq_expr, core::Expr::Var(x.clone(), span));
    let body = match name {
        "elem" => app(app(builtin("any"), test), core::Expr::Var(xs.clone(), span)),
        "notElem" => app(
            builtin("not"),
            app(app(builtin("any"), test), core::Expr::Var(xs.clone(), span)),
        ),
        "elemIndex" => app(
            app(builtin("findIndex"), test),
            core::Expr::Var(xs.clone(), span),
        ),
        "lookup" => {
            let pair = ctx.fresh_var("$el_p", Ty::Error, span);
            let key = app(builtin("fst"), core::Expr::Var(pair.clone(), span));
            let same = core::Expr::Lam(pair, Box::new(app(test, key)), span);
            let found = app(
                app(builtin("find"), same),
                core::Expr::Var(xs.clone(), span),
            );
            value_of_found_pair(ctx, found, Ty::Error, span)
        }
        _ => return None,
    };
    Some(core::Expr::Lam(
        x,
        Box::new(core::Expr::Lam(xs, Box::new(body), span)),
        span,
    ))
}

/// `Data.Foldable.fold xs`, which has a type but no builtin implementation:
/// `foldr mappend mempty xs` over the Monoid of the occurrence type `t m ->
/// m` (`concat` at a list Monoid). async's `replicateConcurrently_` folds a
/// list of `Concurrently ()`.
fn lower_fold_via_monoid(ctx: &mut LowerContext, span: Span) -> Option<core::Expr> {
    let occ = ctx.resolved_expr_ty_opt(span)?;
    let Ty::Fun(container, result) = &occ else {
        return None;
    };
    // The Monoid is the container's element type, which the argument fixes
    // when the stub's loose result type does not (`[Acc] -> ?r`).
    let container = ctx.expand_type_aliases(container);
    let element = match &container {
        Ty::List(m) => Some(m.as_ref().clone()),
        t if pair_second(t).is_some() => pair_second(t).cloned(),
        Ty::App(_, m) => Some(m.as_ref().clone()),
        _ => None,
    };
    // Another `Foldable` (`fold (Just "abc")`, a Map, Set, pair or user
    // instance) is folded through its element list ([`foldable_list`]).
    if is_foldable_non_list(&container) {
        let c = ctx.fresh_var("$fold_c", container.clone(), span);
        let list = foldable_list(ctx, &container, core::Expr::Var(c.clone(), span), span)?;
        let list_ty = Ty::List(Box::new(element.clone()?));
        let fold_list = Ty::fun(list_ty, result.as_ref().clone());
        let inner = lower_fold_via_monoid_at(ctx, &fold_list, span)?;
        let body = core::Expr::App(Box::new(inner), Box::new(list), span);
        return Some(core::Expr::Lam(c, Box::new(body), span));
    }
    lower_fold_via_monoid_at(ctx, &occ, span)
}

/// [`lower_fold_via_monoid`] at a list container, the occurrence type given.
fn lower_fold_via_monoid_at(ctx: &mut LowerContext, occ: &Ty, span: Span) -> Option<core::Expr> {
    let Ty::Fun(container, result) = occ else {
        return None;
    };
    let element = match ctx.expand_type_aliases(container) {
        Ty::List(m) => Some(m.as_ref().clone()),
        Ty::App(_, m) => Some(m.as_ref().clone()),
        _ => None,
    };
    let m_ty = match (ctx.expand_type_aliases(result), element) {
        (Ty::Var(_), Some(m)) => ctx.expand_type_aliases(&m),
        (r, _) => r,
    };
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
    if matches!(m_ty, Ty::List(_)) {
        return Some(builtin("concat"));
    }
    let monoid = Symbol::intern("Monoid");
    let dict_expr = match &m_ty {
        Ty::Var(_) => core::Expr::Var(ctx.lookup_dict(monoid)?.clone(), span),
        t if has_concrete_head(t) => {
            ctx.resolve_dictionary(&Constraint::new(monoid, t.clone(), span), span)?
        }
        _ => return None,
    };
    let dict_var = ctx.fresh_var("$dFold", Ty::Error, span);
    let mappend =
        ctx.select_method_from_dict(&dict_var, monoid, Symbol::intern("mappend"), span)?;
    let mempty = ctx.select_method_from_dict(&dict_var, monoid, Symbol::intern("mempty"), span)?;
    let xs = ctx.fresh_var("$fold_xs", Ty::Error, span);
    let app = |a: core::Expr, b: core::Expr| core::Expr::App(Box::new(a), Box::new(b), span);
    let body = app(
        app(app(builtin("foldr"), mappend), mempty),
        core::Expr::Var(xs.clone(), span),
    );
    Some(core::Expr::Let(
        Box::new(Bind::NonRec(dict_var, Box::new(dict_expr))),
        Box::new(core::Expr::Lam(xs, Box::new(body), span)),
        span,
    ))
}

/// The builtin number a newtype `ty` holds, when its numeric instances are
/// all derived; otherwise `ty` itself.
fn numeric_rep(ctx: &LowerContext, ty: &Ty) -> Ty {
    let own_integral = ctx
        .class_registry()
        .resolve_instance(Symbol::intern("Integral"), ty)
        .is_some_and(|(inst, _)| !inst.methods.is_empty());
    if own_integral {
        return ty.clone();
    }
    ctx.class_registry()
        .num_newtype_rep(ty)
        .unwrap_or_else(|| ty.clone())
}

/// Lower a variable reference to Core.
///
/// This handles several cases:
///
/// 1. **Class methods**: If the variable is a class method (like `==` from `Eq`),
///    and we're inside a constrained function, select the method from the
///    appropriate dictionary.
///
/// 2. **Constrained functions**: If the referenced function has type class
///    constraints, apply dictionary arguments from the current scope or
///    resolve instances for concrete types.
///
/// 3. **Regular variables**: Just return a variable reference.
///
/// `fromIntegral`/`fromInteger`/`toInteger` between `Integer` and a machine
/// integer are real conversions (the bignum is boxed), but the builtin's own
/// type is a loose scheme (`a -> b`, or `Int -> Int`). Record the resolved
/// type on the variable so codegen can tell them from the identity cases.
fn stamp_integer_conversion_ty(ctx: &LowerContext, span: Span, e: &mut core::Expr) {
    let core::Expr::Var(v, _) = e else {
        return;
    };
    if matches!(
        v.name.as_str(),
        "+" | "-"
            | "*"
            | "/"
            | "=="
            | "/="
            | "<"
            | "<="
            | ">"
            | ">="
            | "div"
            | "mod"
            | "quot"
            | "rem"
            | "negate"
            | "abs"
            | "signum"
    ) {
        // Core bakes the single-pass type (`t -> t -> Bool`); the resolved
        // one tells codegen the operands are bignums when they are — and, for
        // (in)equality, the element type of compared lists: pandoc's HTML
        // writer compares attribute lists bound by tuple patterns, which carry
        // no type of their own (`hclasses /= dclasses` compared pointers).
        if let Some(resolved) = ctx.resolved_expr_ty_opt(span) {
            let integer = matches!(&resolved, Ty::Fun(a, _)
                if matches!(a.as_ref(), Ty::Con(c) if c.name.as_str() == "Integer"));
            let ground_list_eq = matches!(v.name.as_str(), "==" | "/=")
                && matches!(&resolved, Ty::Fun(a, _)
                    if matches!(a.as_ref(), Ty::List(_)) && !has_type_variables(a));
            // Arithmetic on Double/Float: passed as a function value
            // (`foldr (+) 0 xs`) the operator has no operands to read it from.
            let floating = matches!(
                v.name.as_str(),
                "+" | "-" | "*" | "/" | "negate" | "abs" | "signum"
            ) && matches!(&resolved, Ty::Fun(a, _)
                    if matches!(a.as_ref(), Ty::Con(c) if matches!(c.name.as_str(), "Double" | "Float")));
            // Ordering and division at `Word`/`Word64` are unsigned; a
            // comprehension's binder (`[x | x <- ws, x > 10]`) carries no type.
            let word = matches!(
                v.name.as_str(),
                "<" | "<=" | ">" | ">=" | "div" | "mod" | "quot" | "rem"
            ) && matches!(&resolved, Ty::Fun(a, _)
                    if matches!(a.as_ref(), Ty::Con(c) if matches!(c.name.as_str(), "Word" | "Word64")));
            if integer || ground_list_eq || floating || word {
                v.ty = resolved;
            } else if (matches!(
                v.name.as_str(),
                "+" | "-" | "*" | "div" | "mod" | "quot" | "rem"
            ) && matches!(&resolved, Ty::Con(c) if c.name.as_str() == "Integer"))
                || (matches!(v.name.as_str(), "div" | "mod" | "quot" | "rem")
                    && matches!(&resolved, Ty::Con(c)
                        if matches!(c.name.as_str(), "Word" | "Word64")))
            {
                // An infix application can record its span for the operator,
                // so the type found there is the RESULT (`[x * x | x <- xs]`,
                // #51). These operators' operands share the result's type.
                // A `Word`/`Word64` division likewise, to divide unsigned.
                v.ty = Ty::fun(resolved.clone(), Ty::fun(resolved.clone(), resolved));
            } else if matches!(v.name.as_str(), "negate" | "abs" | "signum")
                && matches!(&resolved, Ty::Con(c)
                    if matches!(c.name.as_str(), "Integer" | "Double" | "Float"))
            {
                // Unary minus desugars to `negate e` with the whole
                // expression's span on `negate`, so the type found there is
                // again the result, which is also the operand's.
                v.ty = Ty::fun(resolved.clone(), resolved);
            }
        }
        return;
    }
    // A Map/Set built from a list orders its keys as machine words unless
    // codegen knows they are strings, Text or an enumeration; a list
    // comprehension's own type does not survive to codegen, so the occurrence
    // carries it (`M.fromListWith (+) [(w, 1) | w <- words s]` kept every
    // duplicate).
    //
    // The functions that take a key likewise: in `\m w -> M.insertWith (+) w
    // 1 m` neither the key nor the map has a type of its own.
    if matches!(
        v.name.as_str(),
        "Data.Map.fromList"
            | "Data.Map.fromListWith"
            | "Data.Set.fromList"
            | "Data.Map.insert"
            | "Data.Map.insertWith"
            | "Data.Map.member"
            | "Data.Map.notMember"
            | "Data.Map.lookup"
            | "Data.Map.findWithDefault"
            | "Data.Map.delete"
            | "Data.Map.adjust"
            | "Data.Map.alter"
            | "Data.Map.update"
            | "Data.Map.singleton"
            | "Data.Set.insert"
            | "Data.Set.member"
            | "Data.Set.notMember"
            | "Data.Set.delete"
            | "Data.Set.singleton"
    ) && matches!(v.ty, Ty::Error | Ty::Var(_) | Ty::Forall(..))
    {
        if let Some(resolved @ Ty::Fun(..)) = ctx.resolved_expr_ty_opt(span) {
            if !has_type_variables(&resolved) {
                v.ty = resolved;
            }
        }
        return;
    }
    // List functions that compare elements for equality: codegen reads the
    // element type off the occurrence and, for strings or a user type with a
    // derived Eq, compares through an equality closure instead of by address
    // (`nub ["a", "b", "a"]` kept both "a"s).
    if matches!(
        v.name.as_str(),
        "nub" | "group" | "delete" | "union" | "intersect" | "elem" | "notElem" | "\\\\"
    ) && matches!(v.ty, Ty::Error | Ty::Var(_) | Ty::Forall(..))
    {
        let resolved = ctx
            .resolved_expr_ty_opt(span)
            .map(|t| crate::context::canonical_list_spelling(&t));
        if let Some(resolved @ Ty::Fun(..)) = resolved {
            if !has_type_variables(&resolved) {
                v.ty = resolved;
            }
        }
        return;
    }
    // `sort`/`maximum`/`minimum` over a user type: codegen calls its derived
    // `compare` instead of comparing raw words (addresses, for a boxed value).
    // A `Word`/`Word64` element likewise, to be ordered unsigned.
    if matches!(v.name.as_str(), "sort" | "maximum" | "minimum") {
        let resolved = ctx
            .resolved_expr_ty_opt(span)
            .map(|t| crate::context::canonical_list_spelling(&t));
        if let Some(resolved @ Ty::Fun(..)) = resolved {
            let user_elem = matches!(&resolved, Ty::Fun(a, _) if matches!(a.as_ref(),
                Ty::List(e) if matches!(e.as_ref(), Ty::Con(c) if !matches!(c.name.as_str(),
                    "Int" | "Integer" | "Double" | "Float" | "Char" | "Bool"
                        | "Text" | "String" | "Ordering"))));
            if user_elem {
                v.ty = resolved;
                return;
            }
        }
    }
    if matches!(v.name.as_str(), "sum" | "product" | "maximum" | "minimum") {
        // The element type of a `sum`/`product` over `Integer` (boxed
        // bignums) or `Double`/`Float`; codegen's loop adds machine ints.
        // `maximum`/`minimum` likewise compare machine ints (#51).
        let wanted = if matches!(v.name.as_str(), "sum" | "product") {
            &["Integer", "Double", "Float"][..]
        } else {
            &["Integer"][..]
        };
        // These are typed at any `t a` (#63): a list arrives spelled `[] a`.
        let resolved = ctx
            .resolved_expr_ty_opt(span)
            .map(|t| crate::context::canonical_list_spelling(&t));
        if let Some(resolved) = resolved {
            if matches!(&resolved, Ty::Fun(a, _) if matches!(a.as_ref(), Ty::List(e)
                if matches!(e.as_ref(), Ty::Con(c) if wanted.contains(&c.name.as_str()))))
            {
                v.ty = resolved;
            }
        }
        return;
    }
    if matches!(
        v.name.as_str(),
        "maximumBy" | "minimumBy" | "Data.List.maximumBy" | "Data.List.minimumBy"
    ) {
        // Their result is an element of the list: `show` of it reads the type
        // from here, and printed an address for one it did not know.
        if let Some(resolved) = ctx.resolved_expr_ty_opt(span) {
            if !has_type_variables(&resolved) {
                v.ty = resolved;
            }
        }
        return;
    }
    if matches!(v.name.as_str(), "show" | "print") {
        // Codegen otherwise picks a Show instance from the argument's shape,
        // which an `if` whose branches mix a literal and a variable defeats
        // (`show (if w == 0 then 7 else w)` went to an unrelated user type's
        // derived Show).
        if let Some(resolved) = ctx.resolved_expr_ty_opt(span) {
            if matches!(&resolved, Ty::Fun(a, _) if !has_type_variables(a)) {
                v.ty = resolved;
            }
        }
        return;
    }
    if matches!(
        v.name.as_str(),
        "try" | "throw" | "throwIO" | "ioError" | "throwTo"
    ) {
        // Codegen picks the exception type these act on from their own type.
        if let Some(resolved) = ctx.resolved_expr_ty_opt(span) {
            if matches!(&resolved, Ty::Fun(..)) {
                v.ty = resolved;
            }
        }
        return;
    }
    if matches!(v.name.as_str(), "forever" | "Control.Monad.forever") {
        // Codegen loops an IO action, but at `Maybe`, `Either` or a list
        // `forever m` is `m` when it short-circuits; it tells the two apart
        // by the monad in this type.
        if let Some(resolved) = ctx.resolved_expr_ty_opt(span) {
            let resolved = crate::context::canonical_list_spelling(&resolved);
            if matches!(&resolved, Ty::Fun(a, _) if matches!(a.as_ref(), Ty::List(_))
                || matches!(a.as_ref(), Ty::App(f, _) if matches!(f.as_ref(),
                    Ty::Con(c) if c.name.as_str() == "Maybe")
                    || matches!(f.as_ref(), Ty::App(g, _) if matches!(g.as_ref(),
                        Ty::Con(c) if c.name.as_str() == "Either"))))
            {
                v.ty = resolved;
            }
        }
        return;
    }
    if v.name.as_str() == "^" {
        // `(^)`'s base and exponent types differ (`Integer ^ Int`); codegen
        // picks the multiplication from the resolved base type.
        if let Some(resolved) = ctx.resolved_expr_ty_opt(span) {
            if matches!(&resolved, Ty::Fun(a, _) if matches!(a.as_ref(), Ty::Con(_))) {
                v.ty = resolved;
            }
        }
        return;
    }
    if matches!(v.name.as_str(), "floor" | "ceiling" | "round" | "truncate") {
        // At `Integer` the result is a bignum; codegen's rounding answers a
        // machine word unless the occurrence says so.
        // At a `Rational` argument codegen rounds the ratio, not a Double.
        if let Some(resolved) = ctx.resolved_expr_ty_opt(span) {
            let is_ratio = |t: &Ty| match t {
                Ty::Con(c) => c.name.as_str() == "Rational",
                Ty::App(f, _) => matches!(f.as_ref(), Ty::Con(c) if c.name.as_str() == "Ratio"),
                _ => false,
            };
            if matches!(&resolved, Ty::Fun(a, r)
                if is_ratio(a)
                    || matches!(r.as_ref(), Ty::Con(c) if c.name.as_str() == "Integer"))
            {
                v.ty = resolved;
            }
        }
        return;
    }
    if !matches!(
        v.name.as_str(),
        "fromIntegral" | "fromInteger" | "toInteger" | "realToFrac"
    ) {
        return;
    }
    let Some(resolved) = ctx.resolved_expr_ty_opt(span) else {
        return;
    };
    // Named by the signature's own type variables, so a copy specialized at
    // `i := Integer` finds them: the checker's `t1 -> t2` named nothing the
    // specializer substitutes, and `toI :: Integral i => i -> Int; toI n =
    // fromIntegral n` returned the bignum's address. Codegen acts only where
    // both sides are concrete, so an unspecialized body is unchanged.
    let resolved = match ctx.to_signature_vars_pub(&resolved) {
        // A newtype deriving its numeric classes is converted as the number
        // it holds: `toInteger (CInt 5)` read the word as an `Integer`.
        Ty::Fun(a, r) => Ty::fun(numeric_rep(ctx, &a), numeric_rep(ctx, &r)),
        other => other,
    };
    if let Ty::Fun(a, r) = &resolved {
        let simple = |t: &Ty| matches!(t, Ty::Con(_) | Ty::Var(_));
        let has_var = [a, r].iter().any(|t| matches!(t.as_ref(), Ty::Var(_)));
        if has_var && simple(a) && simple(r) {
            v.ty = resolved.clone();
            return;
        }
        let is_con = |t: &Ty, name: Option<&str>| matches!(t, Ty::Con(c) if name.is_none_or(|n| c.name.as_str() == n));
        let floating = |t: &Ty| is_con(t, Some("Double")) || is_con(t, Some("Float"));
        if (is_con(a, Some("Integer")) && is_con(r, None))
            || (is_con(a, None) && is_con(r, Some("Integer")))
            || (is_con(a, None) && floating(r))
        {
            v.ty = resolved.clone();
        }
    }
}

/// `Control.Arrow`'s `(***)` and `(&&&)` at the function arrow, as Core:
///
/// ```text
/// (***) = \f g p -> case p of (a, b) -> (f a, g b)
/// (&&&) = \f g x -> (f x, g x)
/// ```
///
/// Neither had an implementation, so they ran as stubs (pandoc-types'
/// `definitionList = … map (toList *** map toList)`). Only when the
/// occurrence's first argument is a function: another `Arrow` instance
/// (pandoc's ODT readers) keeps its own methods.
fn lower_function_arrow_combinator(
    ctx: &mut LowerContext,
    name: Symbol,
    span: Span,
) -> Option<core::Expr> {
    let base = name.as_str().rsplit('.').next().unwrap_or(name.as_str());
    if !matches!(base, "***" | "&&&") {
        return None;
    }
    let occ = refined_occurrence_ty(ctx, span)?;
    let Ty::Fun(first_param, _) = &occ else {
        return None;
    };
    if !matches!(first_param.as_ref(), Ty::Fun(..)) {
        return None;
    }
    let var = |v: &Var| core::Expr::Var(v.clone(), span);
    let app = |f: core::Expr, x: core::Expr| core::Expr::App(Box::new(f), Box::new(x), span);
    let pair_con = Var {
        name: Symbol::intern("(,)"),
        id: VarId::new(0),
        ty: Ty::Error,
        checked_ty: Ty::Error,
    };
    let pair = |a: core::Expr, b: core::Expr| app(app(var(&pair_con), a), b);
    let f = ctx.fresh_var("$arr_f", Ty::Error, span);
    let g = ctx.fresh_var("$arr_g", Ty::Error, span);
    let x = ctx.fresh_var("$arr_x", Ty::Error, span);
    let body = if base == "&&&" {
        pair(app(var(&f), var(&x)), app(var(&g), var(&x)))
    } else {
        let a = ctx.fresh_var("$arr_a", Ty::Error, span);
        let b = ctx.fresh_var("$arr_b", Ty::Error, span);
        let con = core::DataCon {
            name: Symbol::intern("(,)"),
            ty_con: bhc_types::TyCon::new(Symbol::intern("(,)"), bhc_types::Kind::Star),
            tag: 0,
            arity: 2,
        };
        core::Expr::Case(
            Box::new(var(&x)),
            vec![core::Alt {
                con: core::AltCon::DataCon(con),
                binders: vec![a.clone(), b.clone()],
                rhs: pair(app(var(&f), var(&a)), app(var(&g), var(&b))),
            }],
            Ty::Error,
            span,
        )
    };
    Some(core::Expr::Lam(
        f,
        Box::new(core::Expr::Lam(
            g,
            Box::new(core::Expr::Lam(x, Box::new(body), span)),
            span,
        )),
        span,
    ))
}

/// Whether `ty` is `(->) r a`: a value of the function functor.
fn is_function_functor_app(ty: &Ty) -> bool {
    matches!(ty, Ty::App(f, _) if matches!(f.as_ref(), Ty::App(arrow, _)
        if matches!(arrow.as_ref(), Ty::Con(c) if c.name.as_str() == "->")))
}

/// A builtin Applicative/Monad method used at the function instance
/// (`(->) r`), as base defines it:
///
/// - `pure a`/`return a` is `\_ -> a`
/// - `fmap f g`/`f <$> g` is `\x -> f (g x)`
/// - `f <*> g` is `\x -> f x (g x)`
/// - `m >>= k` is `\x -> k (m x) x`
/// - `f *> g`/`f >> g` is `g`, and `f <* g` is `f`
///
/// The builtins had no such instance: `zip <*> tail` printed nothing,
/// `(+) <$> (*2) <*> (+10)` added the wrong things (a function `fmap`
/// given more arguments than its two), and a `do` block over
/// functions crashed. `None` at any other type.
fn lower_function_monad_method(
    ctx: &mut LowerContext,
    method: &str,
    span: Span,
) -> Option<core::Expr> {
    let occ = ctx.resolved_expr_ty_opt(span)?;
    // Under the eager IO model an infix operator carries its whole
    // application's span, so the type there is the result: a function-functor
    // value for every method but `pure`/`return`, which are never infix.
    let eager_infix_result = !matches!(method, "pure" | "return") && is_function_functor_app(&occ);
    let Ty::Fun(first, rest) = occ else {
        return eager_infix_result.then(|| function_monad_lambda(ctx, method, span))?;
    };
    let at_function = if matches!(method, "pure" | "return") {
        is_function_functor_app(&rest)
    } else if matches!(method, "fmap" | "<$>") {
        matches!(rest.as_ref(), Ty::Fun(g, _) if is_function_functor_app(g))
    } else {
        // A do block's `>>=` carries the span of `m >>=`, typed
        // `(a -> m b) -> m b`: the monad shows in the result.
        is_function_functor_app(&first) || is_function_functor_app(&rest)
    };
    if !at_function {
        return None;
    }
    function_monad_lambda(ctx, method, span)
}

/// The function-instance definition of `method` (see
/// [`lower_function_monad_method`]).
fn function_monad_lambda(ctx: &mut LowerContext, method: &str, span: Span) -> Option<core::Expr> {
    let var = |v: &Var| core::Expr::Var(v.clone(), span);
    let app = |f: core::Expr, a: core::Expr| core::Expr::App(Box::new(f), Box::new(a), span);
    let lam = |v: Var, body: core::Expr| core::Expr::Lam(v, Box::new(body), span);
    let a = ctx.fresh_var("$fm_a", Ty::Error, span);
    let b = ctx.fresh_var("$fm_b", Ty::Error, span);
    let x = ctx.fresh_var("$fm_x", Ty::Error, span);
    Some(match method {
        "pure" | "return" => lam(a.clone(), lam(x, var(&a))),
        "<*>" => {
            let body = app(app(var(&a), var(&x)), app(var(&b), var(&x)));
            lam(a, lam(b, lam(x, body)))
        }
        ">>=" => {
            let body = app(app(var(&b), app(var(&a), var(&x))), var(&x));
            lam(a, lam(b, lam(x, body)))
        }
        "fmap" | "<$>" => {
            let body = app(var(&a), app(var(&b), var(&x)));
            lam(a, lam(b, lam(x, body)))
        }
        "*>" | ">>" => lam(a, lam(b.clone(), lam(x.clone(), app(var(&b), var(&x))))),
        "<*" => lam(a.clone(), lam(b, lam(x.clone(), app(var(&a), var(&x))))),
        _ => return None,
    })
}

/// `minBound`/`maxBound` resolved at a builtin bounded type, as the literal.
/// Codegen answers a bare `maxBound` with the program's only user `Bounded`
/// type when there is one, so `maxBound :: Int` printed that type's last
/// constructor.
fn builtin_bound_literal(ctx: &LowerContext, def_ref: &DefRef) -> Option<core::Expr> {
    let name = ctx.lookup_var(def_ref.def_id)?.name;
    let is_max = match name.as_str() {
        "maxBound" => true,
        "minBound" => false,
        _ => return None,
    };
    let ty = ctx.resolved_expr_ty_opt(def_ref.span)?;
    bound_at_type(&ty, is_max, def_ref.span)
}

/// `minBound`/`maxBound` at `ty`: the literal at a builtin bounded type, and
/// at a (ground) tuple the tuple of its components' bounds, as base's
/// `Bounded (a, b)` instance builds it. A component that is no literal is a
/// bare `minBound`/`maxBound` typed at it, which code generation answers for
/// `Bool`, `Ordering`, `()` and a derived `Bounded`. A bare bound at a tuple
/// reached code generation untyped and crashed.
fn bound_at_type(ty: &Ty, is_max: bool, span: Span) -> Option<core::Expr> {
    if let Ty::Tuple(elems) = ty {
        if elems.len() < 2 || !ty.is_ground() {
            return None;
        }
        let name = if is_max { "maxBound" } else { "minBound" };
        let tuple = Var {
            name: Symbol::intern(&format!("({})", ",".repeat(elems.len() - 1))),
            id: VarId::new(0),
            ty: Ty::Error,
            checked_ty: Ty::Error,
        };
        return Some(
            elems
                .iter()
                .fold(core::Expr::Var(tuple, span), |acc, elem| {
                    let field = bound_at_type(elem, is_max, span).unwrap_or_else(|| {
                        core::Expr::Var(
                            Var {
                                name: Symbol::intern(name),
                                id: VarId::new(0),
                                ty: elem.clone(),
                                checked_ty: elem.clone(),
                            },
                            span,
                        )
                    });
                    core::Expr::App(Box::new(acc), Box::new(field), span)
                }),
        );
    }
    // A type variable (`maxBound :: w` under `Bounded w`): the bound stays,
    // typed by its occurrence, so that a copy of the binding at a concrete
    // type (`numeric_specialize`) can make it the literal. Untyped, every
    // copy answered `Int`'s bound.
    if let Ty::Var(_) = ty {
        let name = if is_max { "maxBound" } else { "minBound" };
        return Some(core::Expr::Var(
            Var {
                name: Symbol::intern(name),
                id: VarId::new(0),
                ty: ty.clone(),
                checked_ty: Ty::Error,
            },
            span,
        ));
    }
    let Ty::Con(c) = ty else {
        return None;
    };
    let lit = bhc_core::numeric_specialize::builtin_bound(c.name.as_str(), is_max)?;
    Some(core::Expr::Lit(lit, ty.clone(), span))
}

/// Whether `ty` is one of the numeric types code generation implements
/// itself (the class registry lists their instances too, but their arithmetic
/// is the builtins'), so a literal or `+` there is left to the backend.
/// `Natural` is not one: base defines it as data (`NS`/`NB`) with a `Num`
/// instance, and a literal left to the backend was a bare machine word
/// (`print (5 :: Natural)` crashed).
fn is_builtin_numeric_type(ty: &Ty) -> bool {
    let head = match ty {
        Ty::App(f, _) => f.as_ref(),
        other => other,
    };
    match head {
        Ty::Prim(_) => true,
        Ty::Con(c) => matches!(
            c.name.as_str(),
            "Int"
                | "Integer"
                | "Double"
                | "Float"
                | "Word"
                | "Word8"
                | "Word16"
                | "Word32"
                | "Word64"
                | "Int8"
                | "Int16"
                | "Int32"
                | "Int64"
                | "Rational"
                | "Ratio"
                | "CInt"
                | "CDouble"
                | "CSize"
                | "CChar"
                | "CLong"
                | "CUInt"
                | "CFloat"
        ),
        _ => false,
    }
}

/// Whether a user instance of a numeric class (`Num`, `Fractional`) can be
/// called directly, with no dictionary arguments. An unconstrained one can.
/// A constrained one needs its context's dictionaries, which a direct call
/// does not pass. But the numeric classes are not dictionary-passed, so an
/// instance constrained only by them (`Num a => Num (V a)`, `RealFloat a =>
/// Num (Complex a)`) has methods that take none: `V 1 2 + V 3 4` reached the
/// builtin `+` and crashed. That holds only under the closure IO model,
/// whose numeric specialization clones such a method at the element type;
/// the eager model left its `a + c` at a type variable as machine-int
/// addition, and `V 1.5 2 * V 3 4 :: V Double` printed zeros.
fn numeric_instance_callable(
    ctx: &LowerContext,
    class: &str,
    inst: &crate::dictionary::InstanceInfo,
) -> bool {
    if inst.instance_constraints.is_empty() {
        return true;
    }
    let registry = ctx.class_registry();
    io_closure_mode()
        && !inst
            .instance_constraints
            .iter()
            .any(|c| registry.instance_context_needs_dict_param(Symbol::intern(class), c.class))
}

/// `foldl op (fromInteger unit)`: `sum`/`product` of a user `Num` type.
fn foldl_from(op: core::Expr, from_integer: core::Expr, unit: i128, span: Span) -> core::Expr {
    let integer = Ty::Con(TyCon::new(Symbol::intern("Integer"), Kind::Star));
    let app = |f: core::Expr, a: core::Expr| core::Expr::App(Box::new(f), Box::new(a), span);
    let start = app(
        from_integer,
        core::Expr::Lit(core::Literal::Integer(unit), integer, span),
    );
    let foldl = core::Expr::Var(
        Var {
            name: Symbol::intern("foldl"),
            id: VarId::new(0),
            ty: Ty::Error,
            checked_ty: Ty::Error,
        },
        span,
    );
    app(app(foldl, op), start)
}

/// A `Num`/`Fractional` method used at a type the program gives its own
/// instance: that instance's method. Those classes are not dictionary-passed,
/// so `V 1 2 + V 3 4` (`data V = V Int Int; instance Num V`) reached the
/// builtin `+`, which added the two constructors' pointers and crashed. A
/// newtype only worked because it is erased to its field.
///
/// `x - y` with no `-` in the instance is `x + negate y`, and `negate x` with
/// no `negate` is `fromInteger 0 - x`, the class defaults.
///
/// `Enum` likewise: a hand-written instance's methods were never called, so
/// `succ (N 9)` and `[N 3 .. N 5]` for `data N = N Integer` (and base's
/// `Natural`) ran the builtins on the constructor and crashed. `succ`/`pred`
/// an instance leaves out are `toEnum (fromEnum x ± 1)`.
fn lower_user_numeric_method(ctx: &mut LowerContext, def_ref: &DefRef) -> Option<core::Expr> {
    if ctx.is_local_value_def(def_ref.def_id) {
        return None;
    }
    let name = ctx.lookup_var(def_ref.def_id)?.name;
    let bare = name
        .as_str()
        .strip_prefix("Prelude.")
        .unwrap_or(name.as_str());
    let class = match bare {
        "+" | "-" | "*" | "negate" | "abs" | "signum" | "fromInteger" | "sum" | "product" => "Num",
        "/" | "recip" | "fromRational" => "Fractional",
        "quot" | "rem" | "div" | "mod" | "quotRem" | "divMod" | "toInteger" => "Integral",
        "toRational" => "Real",
        "succ" | "pred" | "toEnum" | "fromEnum" | "enumFrom" | "enumFromThen" | "enumFromTo"
        | "enumFromThenTo" => "Enum",
        "fromIntegral" | "realToFrac" => {
            return lower_conversion_from_user_type(ctx, bare, def_ref.span)
        }
        "even" | "odd" | "gcd" | "lcm" => {
            return lower_integral_function_at_user_type(ctx, bare, def_ref.span)
        }
        _ => return None,
    };
    let span = def_ref.span;
    let occurrence = refined_occurrence_ty(ctx, span)?;
    // The class's type: the parameter's, or for the conversions and the
    // list folds the result's. An operator's occurrence may carry the whole
    // application's span, and so its result's type: the class's type too.
    let (param, class_ty) = match &occurrence {
        Ty::Fun(param, result) => {
            let class_ty = if (bare.starts_with("from") && bare != "fromEnum")
                || matches!(bare, "sum" | "product" | "toEnum")
            {
                result.as_ref().clone()
            } else {
                param.as_ref().clone()
            };
            (param.as_ref().clone(), class_ty)
        }
        // `quotRem`/`divMod`'s result is a pair of the class's type.
        Ty::Tuple(halves) if matches!(bare, "quotRem" | "divMod") => match halves.as_slice() {
            [t, _] => (t.clone(), t.clone()),
            _ => return None,
        },
        // An arithmetic sequence's `enumFrom*` carries the whole `[x .. y]`'s
        // span, and so its result's type: a list of the class's type.
        Ty::List(elem) if bare.starts_with("enumFrom") => {
            (elem.as_ref().clone(), elem.as_ref().clone())
        }
        result
            if !matches!(
                bare,
                "sum" | "product" | "fromInteger" | "fromRational" | "toInteger" | "toRational"
            ) =>
        {
            (result.clone(), result.clone())
        }
        _ => return None,
    };
    let class_ty = ctx.expand_type_aliases(&class_ty);
    if !has_concrete_head(&class_ty) || is_builtin_numeric_type(&class_ty) {
        return None;
    }
    let methods = {
        let (inst, _) = ctx
            .class_registry()
            .resolve_instance(Symbol::intern(class), &class_ty)?;
        if !numeric_instance_callable(ctx, class, inst) {
            // A context that takes a dictionary (`instance Num a => Num
            // (Poly a)` with dictionary-passed `Num`, BHC-BRIEF-0011): the
            // method of the instance's dictionary, built with the context's.
            if bhc_types::numeric_class_dict_passed(class) {
                let num = Symbol::intern(class);
                if !matches!(bare, "sum" | "product") {
                    return ctx.resolve_method_at_concrete_type(
                        Symbol::intern(bare),
                        num,
                        &class_ty,
                        span,
                    );
                }
                // `sum`/`product` over a list: a left fold of the
                // dictionary's `+`/`*` from its `fromInteger 0`/`1`.
                if !is_list_ty(&param) {
                    return None;
                }
                let (op, unit) = if bare == "sum" { ("+", 0) } else { ("*", 1) };
                let op =
                    ctx.resolve_method_at_concrete_type(Symbol::intern(op), num, &class_ty, span)?;
                let from_integer = ctx.resolve_method_at_concrete_type(
                    Symbol::intern("fromInteger"),
                    num,
                    &class_ty,
                    span,
                )?;
                return Some(foldl_from(op, from_integer, unit, span));
            }
            return None;
        }
        // A derived `Enum` (only `$derived_fromEnum_<T>`/`$derived_toEnum_<T>`)
        // keeps the builtins, which handle constructor tags on every backend:
        // through the `succ` default, WASM showed `succ Red` as `1`.
        if class == "Enum"
            && inst.methods.values().any(|id| {
                ctx.lookup_var(*id)
                    .is_some_and(|v| v.name.as_str().starts_with("$derived_"))
            })
        {
            return None;
        }
        inst.methods.clone()
    };
    let method = |ctx: &LowerContext, m: &str| {
        methods
            .get(&Symbol::intern(m))
            .and_then(|id| ctx.lookup_var(*id).cloned())
    };
    if matches!(bare, "sum" | "product") {
        // Only over a list: `sum` of another `Foldable` keeps its own path.
        if !is_list_ty(&param) {
            return None;
        }
        let (op, unit) = if bare == "sum" { ("+", 0) } else { ("*", 1) };
        let (op, from_integer) = (method(ctx, op)?, method(ctx, "fromInteger")?);
        return Some(foldl_from(
            core::Expr::Var(op, span),
            core::Expr::Var(from_integer, span),
            unit,
            span,
        ));
    }
    if let Some(v) = method(ctx, bare) {
        return Some(core::Expr::Var(v, span));
    }
    let app = |f: core::Expr, a: core::Expr| core::Expr::App(Box::new(f), Box::new(a), span);
    match bare {
        "-" => {
            let (plus, negate) = (method(ctx, "+")?, method(ctx, "negate")?);
            let x = ctx.fresh_var("$num_x", class_ty.clone(), span);
            let y = ctx.fresh_var("$num_y", class_ty.clone(), span);
            let body = app(
                app(
                    core::Expr::Var(plus, span),
                    core::Expr::Var(x.clone(), span),
                ),
                app(
                    core::Expr::Var(negate, span),
                    core::Expr::Var(y.clone(), span),
                ),
            );
            Some(core::Expr::Lam(
                x,
                Box::new(core::Expr::Lam(y, Box::new(body), span)),
                span,
            ))
        }
        // recip x = fromInteger 1 / x, with `Num`'s `fromInteger`.
        "recip" => {
            let divide = method(ctx, "/")?;
            let from_integer = ctx
                .class_registry()
                .resolve_instance(Symbol::intern("Num"), &class_ty)
                .and_then(|(inst, _)| inst.methods.get(&Symbol::intern("fromInteger")).copied())
                .and_then(|id| ctx.lookup_var(id).cloned())?;
            let x = ctx.fresh_var("$num_x", class_ty.clone(), span);
            let integer = Ty::Con(TyCon::new(Symbol::intern("Integer"), Kind::Star));
            let one = app(
                core::Expr::Var(from_integer, span),
                core::Expr::Lit(core::Literal::Integer(1), integer, span),
            );
            let body = app(
                app(core::Expr::Var(divide, span), one),
                core::Expr::Var(x.clone(), span),
            );
            Some(core::Expr::Lam(x, Box::new(body), span))
        }
        "negate" => {
            let (minus, from_integer) = (method(ctx, "-")?, method(ctx, "fromInteger")?);
            let x = ctx.fresh_var("$num_x", class_ty.clone(), span);
            let integer = Ty::Con(TyCon::new(Symbol::intern("Integer"), Kind::Star));
            let zero = app(
                core::Expr::Var(from_integer, span),
                core::Expr::Lit(core::Literal::Integer(0), integer, span),
            );
            let body = app(
                app(core::Expr::Var(minus, span), zero),
                core::Expr::Var(x.clone(), span),
            );
            Some(core::Expr::Lam(x, Box::new(body), span))
        }
        "quot" | "rem" | "div" | "mod" | "quotRem" | "divMod" => {
            integral_default(ctx, &class_ty, bare, &method, span)
        }
        "succ" | "pred" => {
            let (to_enum, from_enum) = (method(ctx, "toEnum")?, method(ctx, "fromEnum")?);
            let int = Ty::Con(TyCon::new(Symbol::intern("Int"), Kind::Star));
            let op = core::Expr::Var(
                Var {
                    name: Symbol::intern(if bare == "succ" { "+" } else { "-" }),
                    id: VarId::new(0),
                    ty: Ty::fun(int.clone(), Ty::fun(int.clone(), int.clone())),
                    checked_ty: Ty::Error,
                },
                span,
            );
            let x = ctx.fresh_var("$enum_x", class_ty.clone(), span);
            let index = app(
                core::Expr::Var(from_enum, span),
                core::Expr::Var(x.clone(), span),
            );
            let one = core::Expr::Lit(core::Literal::Int(1), int, span);
            let body = app(core::Expr::Var(to_enum, span), app(app(op, index), one));
            Some(core::Expr::Lam(x, Box::new(body), span))
        }
        _ => None,
    }
}

/// `even`/`odd`/`gcd`/`lcm` at a type the program gives its own `Integral`
/// instance: the builtin on the values' `toInteger`s (and `gcd`/`lcm`'s
/// result back with the type's `fromInteger`), which for a lawful instance is
/// GHC's definition through `rem`. The builtins took the constructor for a
/// machine number (`even (M 4)` crashed).
fn lower_integral_function_at_user_type(
    ctx: &mut LowerContext,
    bare: &str,
    span: Span,
) -> Option<core::Expr> {
    let occurrence = refined_occurrence_ty(ctx, span)?;
    let Ty::Fun(t, _) = &occurrence else {
        return None;
    };
    let t = ctx.expand_type_aliases(t);
    if !has_concrete_head(&t) || is_builtin_numeric_type(&t) {
        return None;
    }
    let method_of = |ctx: &LowerContext, class: &str, m: &str| {
        let (inst, _) = ctx
            .class_registry()
            .resolve_instance(Symbol::intern(class), &t)?;
        if !numeric_instance_callable(ctx, class, inst) {
            return None;
        }
        inst.methods
            .get(&Symbol::intern(m))
            .copied()
            .and_then(|id| ctx.lookup_var(id).cloned())
    };
    let to_integer = method_of(ctx, "Integral", "toInteger")?;
    let integer = Ty::Con(TyCon::new(Symbol::intern("Integer"), Kind::Star));
    let bool_ty = Ty::Con(TyCon::new(Symbol::intern("Bool"), Kind::Star));
    let app = |f: core::Expr, a: core::Expr| core::Expr::App(Box::new(f), Box::new(a), span);
    let builtin = |ty: Ty| {
        core::Expr::Var(
            Var {
                name: Symbol::intern(bare),
                id: VarId::new(0),
                ty: ty.clone(),
                checked_ty: ty,
            },
            Span::default(),
        )
    };
    let x = ctx.fresh_var("$int_x", t.clone(), span);
    let on = |v: &Var| {
        app(
            core::Expr::Var(to_integer.clone(), span),
            core::Expr::Var(v.clone(), span),
        )
    };
    if matches!(bare, "even" | "odd") {
        let body = app(builtin(Ty::fun(integer, bool_ty)), on(&x));
        return Some(core::Expr::Lam(x, Box::new(body), span));
    }
    let from_integer = method_of(ctx, "Num", "fromInteger")?;
    let y = ctx.fresh_var("$int_y", t, span);
    let op = builtin(Ty::fun(integer.clone(), Ty::fun(integer.clone(), integer)));
    let body = app(
        core::Expr::Var(from_integer, span),
        app(app(op, on(&x)), on(&y)),
    );
    Some(core::Expr::Lam(
        x,
        Box::new(core::Expr::Lam(y, Box::new(body), span)),
        span,
    ))
}

/// The `fromInteger` (`fromRational`, for `realToFrac`) of `target`'s own
/// `Num` (`Fractional`) instance, when `target` is a type with one.
fn user_target_conversion(ctx: &mut LowerContext, bare: &str, target: &Ty) -> Option<Var> {
    if !has_concrete_head(target) || is_builtin_numeric_type(target) {
        return None;
    }
    let (class, from) = if bare == "fromIntegral" {
        ("Num", "fromInteger")
    } else {
        ("Fractional", "fromRational")
    };
    let (inst, _) = ctx
        .class_registry()
        .resolve_instance(Symbol::intern(class), target)?;
    if !numeric_instance_callable(ctx, class, inst) {
        return None;
    }
    inst.methods
        .get(&Symbol::intern(from))
        .copied()
        .and_then(|id| ctx.lookup_var(id).cloned())
}

/// `fromIntegral`/`realToFrac` from a builtin number to a type with its own
/// `Num` (`Fractional`) instance: that instance's `fromInteger`
/// (`fromRational`) of the builtin `toInteger` (`toRational`).
fn lower_conversion_to_user_type(
    ctx: &mut LowerContext,
    bare: &str,
    source: &Ty,
    target: &Ty,
    span: Span,
) -> Option<core::Expr> {
    if !is_builtin_numeric_type(source) {
        return None;
    }
    let method = user_target_conversion(ctx, bare, target)?;
    let (to, via) = if bare == "fromIntegral" {
        ("toInteger", "Integer")
    } else {
        ("toRational", "Rational")
    };
    let via_ty = Ty::Con(TyCon::new(Symbol::intern(via), Kind::Star));
    let to_builtin = core::Expr::Var(
        Var {
            name: Symbol::intern(to),
            id: VarId::new(0),
            ty: Ty::fun(source.clone(), via_ty.clone()),
            checked_ty: Ty::fun(source.clone(), via_ty),
        },
        Span::default(),
    );
    let x = ctx.fresh_var("$conv_x", source.clone(), span);
    let app = |f: core::Expr, a: core::Expr| core::Expr::App(Box::new(f), Box::new(a), span);
    let body = app(
        core::Expr::Var(method, span),
        app(to_builtin, core::Expr::Var(x.clone(), span)),
    );
    Some(core::Expr::Lam(x, Box::new(body), span))
}

/// `fromIntegral`/`realToFrac` from a type the program gives its own
/// `Integral`/`Real` instance: `fromInteger . toInteger` (`fromRational .
/// toRational`) with that instance's method. The builtins convert a machine
/// number, and `fromIntegral (M 42) :: Double` read the constructor's
/// address. The target's conversion is the builtin typed at it, or a
/// dictionary's at a type variable.
///
/// From a builtin number to a type with its own `Num` (`Fractional`)
/// instance, the conversion is that instance's `fromInteger`
/// (`fromRational`) of the builtin `toInteger` (`toRational`):
/// `fromIntegral (5 :: Int) :: Natural` returned the machine word as is.
fn lower_conversion_from_user_type(
    ctx: &mut LowerContext,
    bare: &str,
    span: Span,
) -> Option<core::Expr> {
    let occurrence = refined_occurrence_ty(ctx, span)?;
    let Ty::Fun(source, target) = &occurrence else {
        return None;
    };
    let source = ctx.expand_type_aliases(source);
    let (class, to, from, via) = if bare == "fromIntegral" {
        ("Integral", "toInteger", "fromInteger", "Integer")
    } else {
        ("Real", "toRational", "fromRational", "Rational")
    };
    let via_ty = Ty::Con(TyCon::new(Symbol::intern(via), Kind::Star));
    let target = ctx.expand_type_aliases(target);
    if !has_concrete_head(&source) || is_builtin_numeric_type(&source) {
        return lower_conversion_to_user_type(ctx, bare, &source, &target, span);
    }
    let (inst, _) = ctx
        .class_registry()
        .resolve_instance(Symbol::intern(class), &source)?;
    if !numeric_instance_callable(ctx, class, inst) {
        return None;
    }
    let to_method = inst
        .methods
        .get(&Symbol::intern(to))
        .copied()
        .and_then(|id| ctx.lookup_var(id).cloned())?;
    let convert = if let Some(dict) = if bare == "fromIntegral" {
        num_dict_at_var(ctx, &target, span)
    } else {
        None
    } {
        select_num_method(ctx, dict, from, span)?
    } else if let Some(dict) = (bare == "realToFrac")
        .then(|| fractional_dict_at_var(ctx, &target))
        .flatten()
    {
        ctx.select_method_from_dict(
            &dict,
            Symbol::intern("Fractional"),
            Symbol::intern(from),
            span,
        )?
    } else if is_builtin_numeric_type(&target) {
        core::Expr::Var(
            Var {
                name: Symbol::intern(from),
                id: VarId::new(0),
                ty: Ty::fun(via_ty.clone(), target.clone()),
                checked_ty: Ty::fun(via_ty.clone(), target.clone()),
            },
            Span::default(),
        )
    } else {
        core::Expr::Var(user_target_conversion(ctx, bare, &target)?, span)
    };
    let x = ctx.fresh_var("$conv_x", source, span);
    let app = |f: core::Expr, a: core::Expr| core::Expr::App(Box::new(f), Box::new(a), span);
    let body = app(
        convert,
        app(
            core::Expr::Var(to_method, span),
            core::Expr::Var(x.clone(), span),
        ),
    );
    Some(core::Expr::Lam(x, Box::new(body), span))
}

/// `Integral`'s class defaults at a user instance's type `class_ty`, for a
/// method the instance does not define: `quot`/`rem` are `quotRem`'s halves
/// and `div`/`mod` `divMod`'s; with neither, the operation on the values'
/// `toInteger`s, converted back with the type's `fromInteger` (the same
/// result for a lawful instance). `quotRem`/`divMod` pair their halves.
fn integral_default(
    ctx: &mut LowerContext,
    class_ty: &Ty,
    bare: &str,
    method: &dyn Fn(&LowerContext, &str) -> Option<Var>,
    span: Span,
) -> Option<core::Expr> {
    let app = |f: core::Expr, x: core::Expr| core::Expr::App(Box::new(f), Box::new(x), span);
    let named = |name: &str, ty: Ty| {
        core::Expr::Var(
            Var {
                name: Symbol::intern(name),
                id: VarId::new(0),
                ty,
                checked_ty: Ty::Error,
            },
            span,
        )
    };
    let integer = Ty::Con(TyCon::new(Symbol::intern("Integer"), Kind::Star));
    let x = ctx.fresh_var("$int_x", class_ty.clone(), span);
    let y = ctx.fresh_var("$int_y", class_ty.clone(), span);
    let (xe, ye) = (
        core::Expr::Var(x.clone(), span),
        core::Expr::Var(y.clone(), span),
    );
    let lam2 = |body: core::Expr| {
        core::Expr::Lam(
            x.clone(),
            Box::new(core::Expr::Lam(y.clone(), Box::new(body), span)),
            span,
        )
    };
    // One half of a pair method the instance defines.
    let half = |pair: &str, first: bool| -> Option<core::Expr> {
        let pair = method(ctx, pair)?;
        let sel = if first { "fst" } else { "snd" };
        Some(app(
            named(sel, Ty::Error),
            app(app(core::Expr::Var(pair, span), xe.clone()), ye.clone()),
        ))
    };
    // The operation through `Integer`.
    let via_integer = |ctx: &LowerContext, op: &str| -> Option<core::Expr> {
        let to_integer = method(ctx, "toInteger")?;
        let from_integer = ctx
            .class_registry()
            .resolve_instance(Symbol::intern("Num"), class_ty)
            .and_then(|(inst, _)| inst.methods.get(&Symbol::intern("fromInteger")).copied())
            .and_then(|id| ctx.lookup_var(id).cloned())?;
        let int_op = named(
            op,
            Ty::fun(integer.clone(), Ty::fun(integer.clone(), integer.clone())),
        );
        let on = |v: &core::Expr| app(core::Expr::Var(to_integer.clone(), span), v.clone());
        Some(app(
            core::Expr::Var(from_integer, span),
            app(app(int_op, on(&xe)), on(&ye)),
        ))
    };
    let one = |ctx: &LowerContext, op: &str| -> Option<core::Expr> {
        match op {
            "quot" => half("quotRem", true).or_else(|| via_integer(ctx, "quot")),
            "rem" => half("quotRem", false).or_else(|| via_integer(ctx, "rem")),
            "div" => half("divMod", true).or_else(|| via_integer(ctx, "div")),
            "mod" => half("divMod", false).or_else(|| via_integer(ctx, "mod")),
            _ => None,
        }
    };
    let body = match bare {
        "quotRem" | "divMod" => {
            let (a, b) = if bare == "quotRem" {
                ("quot", "rem")
            } else {
                ("div", "mod")
            };
            let (first, second) = (one(ctx, a)?, one(ctx, b)?);
            // Typed: the eager model's codegen builds an untyped pair's
            // first field wrong (`(,M (-7))`).
            let pair = Ty::Tuple(vec![class_ty.clone(), class_ty.clone()]);
            let con = named(
                "(,)",
                Ty::fun(class_ty.clone(), Ty::fun(class_ty.clone(), pair)),
            );
            app(app(con, first), second)
        }
        op => one(ctx, op)?,
    };
    Some(lam2(body))
}

/// `>>`/`*>` at the list monad, as `\m k -> m >>= \_ -> k` with `>>=` typed
/// at lists. The builtin `>>` took any `[a] >> [b]` for an IO sequence: a
/// `guard` statement in a list `do` block crashed under the closure IO model
/// ("not a closure") and was ignored under the eager one.
fn lower_list_then(ctx: &mut LowerContext, def_ref: &DefRef) -> Option<core::Expr> {
    if ctx.is_local_value_def(def_ref.def_id) {
        return None;
    }
    let name = ctx.lookup_var(def_ref.def_id)?.name;
    let bare = name
        .as_str()
        .rsplit_once('.')
        .map_or(name.as_str(), |(_, b)| b);
    if !matches!(bare, ">>" | "*>") {
        return None;
    }
    let span = def_ref.span;
    let list_elem = |ty: &Ty| match ty {
        Ty::List(e) => Some(e.as_ref().clone()),
        Ty::App(f, e) if matches!(f.as_ref(), Ty::Con(c) if matches!(c.name.as_str(), "[]" | "List")) => {
            Some(e.as_ref().clone())
        }
        _ => None,
    };
    // A `do` statement's `>>` carries the span of `>> e`, so the type
    // recorded there is that section's, `[b] -> [b]`; an operator's carries
    // the whole application's, so it is the result, `[b]`. The first
    // operand's element type is then not known (nor needed).
    let (a, b) = match refined_occurrence_ty(ctx, span)? {
        Ty::Fun(first, rest) => match rest.as_ref() {
            Ty::Fun(second, _) => (list_elem(&first)?, list_elem(second)?),
            result => {
                let b = list_elem(&first)?;
                list_elem(result)?;
                (Ty::Error, b)
            }
        },
        result => (Ty::Error, list_elem(&result)?),
    };
    let list = |t: &Ty| Ty::List(Box::new(t.clone()));
    let m = ctx.fresh_var("$then_m", list(&a), span);
    let k = ctx.fresh_var("$then_k", list(&b), span);
    let ignored = ctx.fresh_var("$then_ignored", a.clone(), span);
    let bind_ty = Ty::fun(list(&a), Ty::fun(Ty::fun(a, list(&b)), list(&b)));
    let bind = core::Expr::Var(
        Var {
            name: Symbol::intern(">>="),
            id: VarId::new(0),
            ty: bind_ty,
            checked_ty: Ty::Error,
        },
        span,
    );
    let app = |f: core::Expr, x: core::Expr| core::Expr::App(Box::new(f), Box::new(x), span);
    let cont = core::Expr::Lam(ignored, Box::new(core::Expr::Var(k.clone(), span)), span);
    let body = app(app(bind, core::Expr::Var(m.clone(), span)), cont);
    Some(core::Expr::Lam(
        m,
        Box::new(core::Expr::Lam(k, Box::new(body), span)),
        span,
    ))
}

/// A monad-family method used at one of several functor type variables in
/// scope: `return` at `n` in `two :: (Monad m, Monad n) => m a -> n b -> m (n
/// (a, b))`, taken from the dictionary for exactly that variable. The other
/// paths take the innermost dictionary of the class, so `two` ran `n`'s block
/// with `m`'s methods. `span` is the application's, where an infix use may be
/// recorded (with the result's type).
fn method_at_own_functor_var(
    ctx: &mut LowerContext,
    def_ref: &DefRef,
    span: Span,
) -> Option<core::Expr> {
    fn result_head(ty: &Ty) -> Option<&Ty> {
        match ty {
            Ty::Fun(_, r) => result_head(r),
            Ty::App(head, _) if matches!(head.as_ref(), Ty::Var(_)) => Some(head),
            _ => None,
        }
    }
    let name = ctx.lookup_var(def_ref.def_id)?.name;
    let (class, method) = match unqualified_name(name.as_str()) {
        "fmap" | "<$>" | "liftM" | "liftA" => ("Functor", "fmap"),
        "pure" | "return" => ("Applicative", "pure"),
        "<*>" => ("Applicative", "<*>"),
        "*>" => ("Applicative", "*>"),
        "<*" => ("Applicative", "<*"),
        ">>=" => ("Monad", ">>="),
        ">>" => ("Monad", ">>"),
        "empty" | "mzero" => ("Alternative", "empty"),
        "<|>" | "mplus" => ("Alternative", "<|>"),
        _ => return None,
    };
    if ctx.is_local_value_def(def_ref.def_id)
        || ctx.is_local_binder(def_ref.def_id)
        || ctx.lookup_scheme(def_ref.def_id).is_some()
        || !(ctx.several_functor_vars_in_scope() || ctx.functor_var_of_subclass_in_scope())
    {
        return None;
    }
    let occ = ctx
        .resolved_expr_ty_opt(def_ref.span)
        .or_else(|| ctx.resolved_expr_ty_opt(span))?;
    let head = result_head(&occ)?.clone();
    method_at_head(ctx, method, class, &head, def_ref.span)
}

/// The name without its module qualifier: `M.>>=` is `>>=`, `Control.Monad.ap`
/// is `ap`, and an operator containing a dot (`.&.`) is itself.
fn unqualified_name(name: &str) -> &str {
    let mut rest = name;
    while let Some((module, tail)) = rest.split_once('.') {
        if tail.is_empty() || !module.starts_with(|c: char| c.is_ascii_uppercase()) {
            break;
        }
        rest = tail;
    }
    rest
}

fn lower_var(ctx: &mut LowerContext, def_ref: &DefRef) -> LowerResult<core::Expr> {
    if let Some(method) = method_at_own_functor_var(ctx, def_ref, def_ref.span) {
        return Ok(method);
    }
    if let Some(bound) = builtin_bound_literal(ctx, def_ref) {
        return Ok(bound);
    }
    if let Some(library_fn) = crate::list_library::lower_list_library_fn(ctx, def_ref) {
        return Ok(library_fn);
    }
    if let Some(library_fn) = crate::list_library::lower_map_library_fn(ctx, def_ref) {
        return Ok(library_fn);
    }
    if let Some(library_fn) = crate::text_library::lower_text_library_fn(ctx, def_ref) {
        return Ok(library_fn);
    }
    if let Some(library_fn) = crate::list_library::lower_set_library_fn(ctx, def_ref) {
        return Ok(library_fn);
    }
    if let Some(method) = lower_user_numeric_method(ctx, def_ref) {
        return Ok(method);
    }
    if let Some(occurrence) = refined_occurrence_ty(ctx, def_ref.span) {
        let at_rational = crate::rational::lower_rational_operation(ctx, def_ref, &occurrence);
        if let Some(operation) = at_rational {
            return Ok(operation);
        }
    }
    if let Some(then) = lower_list_then(ctx, def_ref) {
        return Ok(then);
    }
    // A variable bound from a higher-rank constrained argument takes the
    // constraints' dictionaries where it is used (`crate::rank_n`).
    if let Some(rc) = ctx.rank_n_binder(def_ref.def_id) {
        let var = lower_var_inner(ctx, def_ref)?;
        return Ok(crate::rank_n::apply_dictionaries(
            ctx,
            &rc,
            var,
            def_ref.span,
        ));
    }
    if let Some(rc) = ctx.rank_n_selector(def_ref.def_id) {
        let selector = lower_var_inner(ctx, def_ref)?;
        return Ok(crate::rank_n::apply_selected(
            ctx,
            &rc,
            selector,
            def_ref.span,
        ));
    }
    let mut expr = lower_var_inner(ctx, def_ref)?;
    // The builtin `read` is dispatched on its result type in codegen
    // (`read "3.25" :: Double`). Its own type is `String -> a`, so give the
    // occurrence the type it was resolved at. (Builtins reach here untyped.)
    if let core::Expr::Var(v, _) = &mut expr {
        let generic = match &v.ty {
            Ty::Error => true,
            Ty::Fun(_, r) => matches!(**r, Ty::Var(_)),
            _ => false,
        };
        if generic {
            let name = v.name;
            if let Some(reader) = generic_read(ctx, name.as_str(), def_ref.span) {
                return Ok(reader);
            }
        }
        let name = v.name;
        if let Some(op) = bytestring_class_op(ctx, name.as_str(), def_ref.span) {
            return Ok(op);
        }
        if matches!(v.name.as_str(), "withFile" | "System.IO.withFile") {
            return Ok(with_file(ctx, def_ref.span));
        }
        // `Data.ByteString.Char8` is the strict ByteString at `Char`: a
        // character and a byte are both the machine word, so the function is
        // the strict primitive of the same name. The type checker has given
        // the occurrence its `Char` type by now.
        if let Some(op) = v.name.as_str().strip_prefix("Data.ByteString.Char8.") {
            if char8_is_strict_primitive(op) {
                v.name = Symbol::intern(&format!("Data.ByteString.{op}"));
            }
        }
        // The `IntMap` functions that are their `Data.Map` namesakes at `Int`
        // keys (one runtime representation; typeck's `INTMAP_VIA_MAP`).
        if let Some(op) = v.name.as_str().strip_prefix("Data.IntMap.") {
            if matches!(
                op,
                "fromListWith"
                    | "alter"
                    | "foldrWithKey"
                    | "unions"
                    | "notMember"
                    | "filterWithKey"
                    | "mapMaybe"
                    | "mapMaybeWithKey"
                    | "toDescList"
                    | "intersectionWith"
                    | "unionWithKey"
                    | "differenceWith"
            ) {
                v.name = Symbol::intern(&format!("Data.Map.{op}"));
            }
        }
        if v.name.as_str() == "Data.ByteString.map" {
            return Ok(bytestring_map(ctx, def_ref.span));
        }
        if matches!(
            v.name.as_str(),
            "Data.ByteString.uncons" | "Data.ByteString.unsnoc"
        ) {
            let unsnoc = v.name.as_str().ends_with("unsnoc");
            return Ok(crate::list_library::lower_bytestring_uncons(
                ctx,
                def_ref.span,
                unsnoc,
            ));
        }
        // As a value (`mapM_ BC.putStrLn xs`, `BC.putStrLn . f`) the action
        // builtin has no wrapper; under a lambda the call is saturated.
        if matches!(
            v.name.as_str(),
            "Data.ByteString.putStr" | "Data.ByteString.putStrLn"
        ) {
            let name = v.name;
            let span = def_ref.span;
            let bytes = ctx.fresh_var("$bs_put", Ty::Error, span);
            let call = core::Expr::App(
                Box::new(nullary_var(name.as_str(), span)),
                Box::new(core::Expr::Var(bytes.clone(), span)),
                span,
            );
            return Ok(core::Expr::Lam(bytes, Box::new(call), span));
        }
        if matches!(v.name.as_str(), "read" | "reads") && generic {
            if let Some(resolved @ Ty::Fun(..)) = ctx.resolved_expr_ty_opt(def_ref.span) {
                v.ty = resolved;
            }
        }
        // A range `[a .. b]` desugars to `enumFromTo a b` with the range's own
        // span, so its recorded type is the result: at `[Double]`/`[Float]`
        // the bounds count in floating point even when written as integer
        // literals (`[1 .. 3] :: [Double]`), and at `[Integer]` in BigInts
        // (#51). The other range forms likewise.
        let range_arity = match v.name.as_str() {
            "enumFrom" => 1,
            "enumFromTo" | "enumFromThen" => 2,
            "enumFromThenTo" => 3,
            _ => 0,
        };
        if range_arity > 0 && matches!(v.ty, Ty::Error) {
            if let Some(Ty::List(elem)) = ctx.resolved_expr_ty_opt(def_ref.span) {
                let wanted = ["Double", "Float", "Integer"];
                // At a type variable the copy made for a concrete type
                // (`numeric_specialize`) reads it from here.
                if matches!(elem.as_ref(), Ty::Var(_))
                    || matches!(elem.as_ref(), Ty::Con(c) if wanted.contains(&c.name.as_str()))
                {
                    let e = elem.as_ref().clone();
                    v.ty = (0..range_arity)
                        .fold(Ty::List(Box::new(e.clone())), |r, _| Ty::fun(e.clone(), r));
                }
            }
        }
        // `succ`, `pred` and the range functions written by name, at a floating
        // type or at a type variable that a copy replaces by one.
        if (range_arity > 0 || matches!(v.name.as_str(), "succ" | "pred"))
            && matches!(v.ty, Ty::Error | Ty::Var(_) | Ty::Forall(..))
        {
            if let Some(resolved @ Ty::Fun(..)) = ctx.resolved_expr_ty_opt(def_ref.span) {
                if matches!(&resolved, Ty::Fun(a, _) if matches!(a.as_ref(), Ty::Var(_))
                    || matches!(a.as_ref(), Ty::Con(c)
                        if matches!(c.name.as_str(), "Double" | "Float")))
                {
                    v.ty = resolved;
                }
            }
        }
        // `even`/`odd` at `Integer` test the BigInt, not its address (#51).
        if matches!(v.name.as_str(), "even" | "odd") && matches!(v.ty, Ty::Error) {
            if let Some(resolved @ Ty::Fun(..)) = ctx.resolved_expr_ty_opt(def_ref.span) {
                if matches!(&resolved, Ty::Fun(a, _)
                    if matches!(a.as_ref(), Ty::Con(c) if c.name.as_str() == "Integer"))
                {
                    v.ty = resolved;
                }
            }
        }
        // `traverse` at `Maybe`/`Either`: codegen specializes a derived
        // Traversable's traversal to that applicative (#32), which the
        // generic derived body cannot choose by itself.
        // `fmap`/`<$>` at `Maybe`/`Either` likewise, so that `fmap f` passed
        // as a function value (`Map.alter (fmap (+ 1))`) still maps the
        // payload; the functor is otherwise unknown where the closure runs.
        if matches!(v.name.as_str(), "traverse" | "fmap" | "<$>") && matches!(v.ty, Ty::Error) {
            if let Some(resolved) = ctx.resolved_expr_ty_opt(def_ref.span) {
                let mut result = &resolved;
                while let Ty::Fun(_, r) = result {
                    result = r;
                }
                let mut head = result;
                while let Ty::App(f, _) = head {
                    head = f;
                }
                if matches!(head, Ty::Con(c) if matches!(c.name.as_str(), "Maybe" | "Either")) {
                    v.ty = resolved;
                }
            }
        }
        // `readLn :: IO a` likewise parses at the type it is used at.
        if v.name.as_str() == "readLn" && matches!(v.ty, Ty::Error) {
            if let Some(resolved @ Ty::App(..)) = ctx.resolved_expr_ty_opt(def_ref.span) {
                v.ty = resolved;
            }
        }
    }
    Ok(expr)
}

/// `show`, `print`, `==` and `/=` at the strict `ByteString`.
///
/// A ByteString is an opaque runtime handle, and codegen picks these
/// operations from the shape of their operands, which says nothing here:
/// `==` compared two handles by address (always `False`) and `show` printed
/// whatever the handle's words held. The resolved type does say, so:
/// equality is the runtime's `Data.ByteString.eq`, and showing goes through
/// the bytes as a `String`, which is how `bytestring` shows one.
fn bytestring_class_op(ctx: &mut LowerContext, name: &str, span: Span) -> Option<core::Expr> {
    if !matches!(name, "show" | "print" | "==" | "/=") {
        return None;
    }
    let resolved = ctx.resolved_expr_ty_opt(span)?;
    let Ty::Fun(operand, result) = &resolved else {
        return None;
    };
    // A ShortByteString is a strict ByteString at run time, and shows the same.
    if !matches!(operand.as_ref(), Ty::Con(c) if matches!(c.name.as_str(), "ByteString" | "ShortByteString"))
    {
        return None;
    }
    let app = |g: core::Expr, a: core::Expr| core::Expr::App(Box::new(g), Box::new(a), span);
    let string_ty = Ty::List(Box::new(Ty::Con(TyCon::new(
        Symbol::intern("Char"),
        Kind::Star,
    ))));
    if matches!(name, "show" | "print") {
        let bytes = ctx.fresh_var("$bs_shown", operand.as_ref().clone(), span);
        let unpacked = app(
            nullary_var("Data.ByteString.unpack", span),
            core::Expr::Var(bytes.clone(), span),
        );
        // The same operation, at the string of the bytes.
        let at_string = core::Expr::Var(
            Var {
                name: Symbol::intern(name),
                id: VarId::new(0),
                ty: Ty::Fun(Box::new(string_ty), result.clone()),
                checked_ty: Ty::Error,
            },
            span,
        );
        return Some(core::Expr::Lam(
            bytes,
            Box::new(app(at_string, unpacked)),
            span,
        ));
    }
    let lhs = ctx.fresh_var("$bs_lhs", operand.as_ref().clone(), span);
    let rhs = ctx.fresh_var("$bs_rhs", operand.as_ref().clone(), span);
    let mut equal = app(
        app(
            nullary_var("Data.ByteString.eq", span),
            core::Expr::Var(lhs.clone(), span),
        ),
        core::Expr::Var(rhs.clone(), span),
    );
    if name == "/=" {
        equal = app(nullary_var("not", span), equal);
    }
    Some(core::Expr::Lam(
        lhs,
        Box::new(core::Expr::Lam(rhs, Box::new(equal), span)),
        span,
    ))
}

/// The `Data.ByteString.Char8` functions that are a strict-ByteString
/// primitive (or, for `map`, the rewrite below) at `Char`.
fn char8_is_strict_primitive(op: &str) -> bool {
    matches!(
        op,
        "empty"
            | "singleton"
            | "pack"
            | "unpack"
            | "null"
            | "length"
            | "head"
            | "last"
            | "tail"
            | "init"
            | "append"
            | "cons"
            | "snoc"
            | "take"
            | "drop"
            | "reverse"
            | "elem"
            | "index"
            | "isPrefixOf"
            | "isSuffixOf"
            | "readFile"
            | "writeFile"
            | "putStr"
            | "putStrLn"
            | "map"
            | "uncons"
            | "unsnoc"
    )
}

/// `Data.ByteString.map` as `\\f bs -> pack (map f (unpack bs))`: the
/// backend has no primitive for it.
fn bytestring_map(ctx: &mut LowerContext, span: Span) -> core::Expr {
    let f = ctx.fresh_var("$bs_map_f", Ty::Error, span);
    let bytes = ctx.fresh_var("$bs_map_bs", Ty::Error, span);
    let app = |g: core::Expr, a: core::Expr| core::Expr::App(Box::new(g), Box::new(a), span);
    let unpacked = app(
        nullary_var("Data.ByteString.unpack", span),
        core::Expr::Var(bytes.clone(), span),
    );
    let mapped = app(
        app(nullary_var("map", span), core::Expr::Var(f.clone(), span)),
        unpacked,
    );
    let packed = app(nullary_var("Data.ByteString.pack", span), mapped);
    core::Expr::Lam(
        f,
        Box::new(core::Expr::Lam(bytes, Box::new(packed), span)),
        span,
    )
}

/// Whether a class method's occurrence is known to be at a type other than
/// the instance being defined: its class parameter, read off the type the
/// checker recorded for the occurrence, has a concrete head that is not the
/// instance type's.
fn occurrence_is_at_another_type(
    ctx: &LowerContext,
    class_name: Symbol,
    method_def_id: DefId,
    span: Span,
    inst_ty: &Ty,
) -> bool {
    let Some(inst_head) = applied_head_name(inst_ty) else {
        return false;
    };
    let differs = |ty: &Ty| has_concrete_head(ty) && applied_head_name(ty) != Some(inst_head);
    if let Some(params) = ctx.class_params_from_occurrence_any(class_name, method_def_id, span) {
        return params.first().is_some_and(differs);
    }
    // A builtin class's method has no scheme to match against. For the
    // constructor classes the container is where the result is built.
    if !matches!(
        class_name.as_str(),
        "Functor" | "Applicative" | "Monad" | "Foldable" | "Traversable"
    ) {
        return false;
    }
    let Some(mut ty) = ctx.resolved_expr_ty_opt(span) else {
        return false;
    };
    while let Ty::Fun(_, result) = ty {
        ty = *result;
    }
    match crate::context::canonical_list_spelling(&ty) {
        Ty::App(container, _) => differs(&container),
        Ty::List(_) => true,
        _ => false,
    }
}

/// `read`, `readMaybe` or `reads` at a type the runtime's generic reader
/// handles and codegen's own `read` does not (a data type deriving `Read`, a
/// tuple, a nested list, `Maybe`, …): the reader applied to the type's
/// description ([`crate::read_desc`]), as a function of the string.
///
/// `Int`, `Double` and `Float`, and `read` at a list of them, keep the
/// builtin, which codegen lowers directly.
fn generic_read(ctx: &mut LowerContext, name: &str, span: Span) -> Option<core::Expr> {
    let bare = match name.rsplit_once('.') {
        None => name,
        Some(("Prelude" | "Text.Read" | "GHC.Read", op)) => op,
        Some(_) => return None,
    };
    if !matches!(bare, "read" | "readMaybe" | "reads") {
        return None;
    }
    let Ty::Fun(_, result) = ctx.resolved_expr_ty_opt(span)? else {
        return None;
    };
    let result = crate::context::canonical_list_spelling(&result);
    let target = match (bare, result) {
        ("read", target) => target,
        ("readMaybe", Ty::App(f, target)) if matches!(f.as_ref(), Ty::Con(c) if c.name.as_str() == "Maybe") => {
            *target
        }
        ("reads", Ty::List(pair)) => match *pair {
            Ty::Tuple(mut parts) if parts.len() == 2 => parts.swap_remove(0),
            _ => return None,
        },
        _ => return None,
    };
    if let Some(e) = read_via_hand_written(ctx, bare, &target, span) {
        return Some(e);
    }
    generic_read_at(ctx, bare, &target, span, false).or_else(|| {
        let reads_prec = reads_prec_with_holes(ctx, &target, span)?;
        Some(read_via_reads_prec(ctx, bare, reads_prec, span))
    })
}

/// Whether `readsPrec` at `target` is a function of the program's own: a
/// hand-written instance's.
fn has_hand_written_read(ctx: &LowerContext, target: &Ty) -> bool {
    !matches!(target, Ty::Var(_) | Ty::Error)
        && ctx
            .class_registry()
            .resolve_instance(Symbol::intern("Read"), target)
            .and_then(|(inst, _)| inst.methods.get(&Symbol::intern("readsPrec")).copied())
            .and_then(|id| ctx.lookup_var(id))
            .is_some_and(|v| !v.name.as_str().starts_with("$derived_read_"))
}

/// `readsPrec` at a type with parts only the program can read, such as
/// `[a]` under `Read a` or a list of a type with a hand-written instance:
/// the runtime's generic reader, given those parts' own `readsPrec`. `None`
/// when a part has none, or the type has no description.
fn reads_prec_with_holes(ctx: &mut LowerContext, target: &Ty, span: Span) -> Option<core::Expr> {
    if !crate::dictionary::builtin_show_dicts_enabled() {
        return None;
    }
    let (description, holes) =
        crate::read_desc::read_description_with_holes(&ctx.read_shapes, target, &|t| {
            matches!(t, Ty::Var(_)) || (t != target && has_hand_written_read(ctx, t))
        })?;
    let app = |f: core::Expr, x: core::Expr| core::Expr::App(Box::new(f), Box::new(x), span);
    let mut readers = Vec::new();
    for hole in &holes {
        readers.push(match hole {
            Ty::Var(_) => reads_prec_from_scope(ctx, hole, span)?,
            _ => reads_prec_at(ctx, hole.clone(), span)?,
        });
    }
    if matches!(target, Ty::Var(_)) {
        return readers.pop();
    }
    let readers = readers
        .into_iter()
        .rev()
        .fold(nullary_var("[]", span), |rest, reader| {
            app(app(nullary_var(":", span), reader), rest)
        });
    let description = core::Expr::Lit(
        Literal::String(Symbol::intern(&description)),
        Ty::Error,
        span,
    );
    let prec = ctx.fresh_var("$read_prec", Ty::Error, span);
    let text = ctx.fresh_var("$read_text", Ty::Error, span);
    let call = app(
        app(
            app(
                app(nullary_var("$reads_prec_generic", span), description),
                readers,
            ),
            core::Expr::Var(prec.clone(), span),
        ),
        core::Expr::Var(text.clone(), span),
    );
    Some(core::Expr::Lam(
        prec,
        Box::new(core::Expr::Lam(text, Box::new(call), span)),
        span,
    ))
}

/// `readsPrec` of the `Read` dictionary in scope for the variable `ty`.
fn reads_prec_from_scope(ctx: &mut LowerContext, ty: &Ty, span: Span) -> Option<core::Expr> {
    let read = Symbol::intern("Read");
    let want = [ctx.to_signature_vars_pub(ty)];
    let dict = match ctx.lookup_dict_for(read, &want) {
        Ok(Some(d)) => d,
        _ => ctx.lookup_dict(read)?.clone(),
    };
    ctx.select_method_from_dict(&dict, read, Symbol::intern("readsPrec"), span)
}

/// `read`, `readMaybe` or `reads` at a type whose `Read` instance is written
/// by hand, through its `readsPrec` as in base: `reads = readsPrec 0`, and
/// `read`/`readMaybe` take the first parse whose remainder is only white
/// space (`lex` of it gives `""`). `None` for any other type.
fn read_via_hand_written(
    ctx: &mut LowerContext,
    bare: &str,
    target: &Ty,
    span: Span,
) -> Option<core::Expr> {
    if !has_hand_written_read(ctx, target) {
        return None;
    }
    let method = ctx.resolve_method_at_concrete_type(
        Symbol::intern("readsPrec"),
        Symbol::intern("Read"),
        target,
        span,
    )?;
    Some(read_via_reads_prec(ctx, bare, method, span))
}

/// `read`, `readMaybe` or `reads` (`bare`) by the `readsPrec` function
/// `method`.
fn read_via_reads_prec(
    ctx: &mut LowerContext,
    bare: &str,
    method: core::Expr,
    span: Span,
) -> core::Expr {
    let app = |f: core::Expr, x: core::Expr| core::Expr::App(Box::new(f), Box::new(x), span);
    let var = |v: &Var| core::Expr::Var(v.clone(), span);
    let b = |n: &str| nullary_var(n, span);
    let reads = app(method, core::Expr::Lit(Literal::Int(0), Ty::Error, span));
    if bare == "reads" {
        return reads;
    }
    let s = ctx.fresh_var("$read_s", Ty::Error, span);
    let q = ctx.fresh_var("$read_q", Ty::Error, span);
    let x = ctx.fresh_var("$read_x", Ty::Error, span);
    let t = ctx.fresh_var("$read_t", Ty::Error, span);
    let ignored = ctx.fresh_var("$read_end", Ty::Error, span);
    let results = ctx.fresh_var("$read_results", Ty::Error, span);
    let pair_con = core::DataCon {
        name: Symbol::intern("(,)"),
        ty_con: TyCon::new(Symbol::intern("(,)"), Kind::Star),
        tag: 0,
        arity: 2,
    };
    let empty = core::Expr::Lit(Literal::String(Symbol::intern("")), Ty::Error, span);
    // concatMap (\q -> case q of (x, t) -> map (\_ -> x) (lexExpect "" t))
    let complete = core::Expr::Lam(
        q.clone(),
        Box::new(core::Expr::Case(
            Box::new(var(&q)),
            vec![core::Alt {
                con: core::AltCon::DataCon(pair_con),
                binders: vec![x.clone(), t.clone()],
                rhs: app(
                    app(b("map"), core::Expr::Lam(ignored, Box::new(var(&x)), span)),
                    app(app(b("$lex_expect"), empty), var(&t)),
                ),
            }],
            Ty::Error,
            span,
        )),
        span,
    );
    let found = app(app(b("concatMap"), complete), app(reads, var(&s)));
    let first = app(b("head"), var(&results));
    let body = match bare {
        "readMaybe" => make_if_expr(
            app(b("null"), var(&results)),
            b("Nothing"),
            app(b("Just"), first),
            span,
        ),
        _ => make_if_expr(
            app(b("null"), var(&results)),
            make_error_expr("Prelude.read: no parse", span),
            first,
            span,
        ),
    };
    core::Expr::Lam(
        s,
        Box::new(core::Expr::Let(
            Box::new(Bind::NonRec(results, Box::new(found))),
            Box::new(body),
            span,
        )),
        span,
    )
}

/// [`generic_read`] at a given `target` type: `bare` is `read`, `readMaybe`
/// or `reads`. With `scalars`, `Int`/`Double`/`Float` use the generic reader
/// too (it accepts `(-4)`, which the builtin `reads` does not).
fn generic_read_at(
    ctx: &mut LowerContext,
    bare: &str,
    target: &Ty,
    span: Span,
    scalars: bool,
) -> Option<core::Expr> {
    let reader = match bare {
        "read" => "$read_generic",
        "readMaybe" => "$readMaybe_generic",
        "reads" => "$reads_generic",
        _ => return None,
    };
    let target = target.clone();
    if has_type_variables(&target) {
        return None;
    }
    let scalar =
        |t: &Ty| matches!(t, Ty::Con(c) if matches!(c.name.as_str(), "Int" | "Double" | "Float"));
    // What codegen's builtins read themselves: `read` at the scalars and
    // lists of them, `readMaybe`/`reads` only at `Int` (they parsed every
    // target as an `Int`: `readMaybe "3.5" :: Maybe Double` was `Nothing`).
    let builtin_reads = match bare {
        "read" => scalar(&target) || matches!(&target, Ty::List(e) if scalar(e)),
        _ => matches!(&target, Ty::Con(c) if c.name.as_str() == "Int"),
    };
    if !scalars && builtin_reads {
        return None;
    }
    let description = crate::read_desc::read_description(&ctx.read_shapes, &target)?;
    let literal = core::Expr::Lit(
        Literal::String(Symbol::intern(&description)),
        Ty::List(Box::new(Ty::Con(TyCon::new(
            Symbol::intern("Char"),
            Kind::Star,
        )))),
        span,
    );
    // Always a saturated call: `map read xs` passes the reader as a value,
    // and codegen needs the description as the literal it is.
    let text = ctx.fresh_var(
        "$read_text",
        Ty::List(Box::new(Ty::Con(TyCon::new(
            Symbol::intern("Char"),
            Kind::Star,
        )))),
        span,
    );
    let described = core::Expr::App(Box::new(nullary_var(reader, span)), Box::new(literal), span);
    let call = core::Expr::App(
        Box::new(described),
        Box::new(core::Expr::Var(text.clone(), span)),
        span,
    );
    Some(core::Expr::Lam(text, Box::new(call), span))
}

fn lower_var_inner(ctx: &mut LowerContext, def_ref: &DefRef) -> LowerResult<core::Expr> {
    // First, check if this is a class method reference
    let var_name = ctx.lookup_var(def_ref.def_id).map(|v| v.name);
    if let (Some(want), Some(n)) = (occ_dbg_name(), var_name) {
        if n.as_str() == want {
            eprintln!(
                "[occ] {n} def={:?} span={:?} resolved={:?} raw={:?} scheme={:?}",
                def_ref.def_id,
                def_ref.span,
                ctx.resolved_expr_ty_opt(def_ref.span).map(|t| dbg_ty(&t)),
                ctx.expr_ty_opt(def_ref.span).map(|t| dbg_ty(&t)),
                ctx.lookup_scheme(def_ref.def_id).map(|s| dbg_ty(&s.ty)),
            );
        }
    }

    // `<>` at `Maybe t`, before class-method dispatch picks the builtin
    // instance, which has no element instance to call.
    if matches!(var_name.map(|n| n.as_str()), Some("<>" | "mappend")) {
        if let Some(e) = lower_maybe_semigroup(ctx, def_ref.span) {
            return Ok(e);
        }
    }
    // `mempty` at `Maybe t` is `Nothing`.
    if var_name.is_some_and(|n| n.as_str().rsplit('.').next() == Some("mempty")) {
        if let Some(Ty::App(head, _)) = ctx.resolved_expr_ty_opt(def_ref.span) {
            if matches!(head.as_ref(), Ty::Con(c) if c.name.as_str() == "Maybe") {
                return Ok(nullary_var("Nothing", def_ref.span));
            }
        }
    }
    if var_name.is_some_and(|n| n.as_str().rsplit('.').next() == Some("mconcat")) {
        if let Some(e) = lower_maybe_mconcat(ctx, def_ref.span) {
            return Ok(e);
        }
    }

    // The function instances of Applicative/Monad (`(->) r`).
    if let Some(bare) = var_name.map(|n| n.as_str().rsplit('.').next().unwrap_or("")) {
        if matches!(
            bare,
            "pure" | "return" | "fmap" | "<$>" | "<*>" | ">>=" | "*>" | "<*" | ">>"
        ) && !ctx.is_local_value_def(def_ref.def_id)
            && !ctx.is_local_binder(def_ref.def_id)
            && ctx.lookup_scheme(def_ref.def_id).is_none()
        {
            let bare = bare.to_string();
            if let Some(e) = lower_function_monad_method(ctx, &bare, def_ref.span) {
                return Ok(e);
            }
        }
    }

    if let Some(e) = try_lower_bare_sequence(ctx, def_ref)? {
        return Ok(e);
    }

    if std::env::var_os("BHC_DBG_MONOP").is_some() {
        if let Some(n) = var_name {
            if matches!(n.as_str(), ">>=" | ">>" | "=<<" | "return" | "pure") {
                eprintln!(
                    "MONOP {} raw={:?} resolved={:?} refined={:?}",
                    n.as_str(),
                    ctx.expr_ty_opt(def_ref.span).map(|t| dbg_ty(&t)),
                    ctx.resolved_expr_ty_opt(def_ref.span).map(|t| dbg_ty(&t)),
                    refined_occurrence_ty(ctx, def_ref.span).map(|t| dbg_ty(&t)),
                );
            }
        }
    }

    // `pi` (builtin at fixed DefId 10351, see bhc-lower) is a `Double`
    // constant.
    if def_ref.def_id.index() == 10351 {
        return Ok(core::Expr::Lit(
            core::Literal::Double(std::f64::consts::PI),
            Ty::Con(bhc_types::TyCon::new(
                Symbol::intern("Double"),
                bhc_types::Kind::Star,
            )),
            def_ref.span,
        ));
    }

    if let Some(name) = var_name {
        if let Some(e) = lower_function_arrow_combinator(ctx, name, def_ref.span) {
            return Ok(e);
        }
        if let Some(e) = lower_monad_plus_builtin(ctx, name, def_ref.span) {
            return Ok(e);
        }
        // The builtins and their `Data.Foldable` stubs, not a program's own.
        if !ctx.is_local_value_def(def_ref.def_id) && !ctx.is_local_binder(def_ref.def_id) {
            if let Some(e) = lower_choice_over_container(ctx, name, def_ref.span) {
                return Ok(e);
            }
        }
        // A builtin only: neither a top-level definition of this module nor a
        // local binder (`where shift c = …` in a Caesar cipher was lowered
        // as Data.Bits' `shift`).
        if let Some(e) = lower_typerep_primitive(ctx, name, def_ref.span) {
            return Ok(e);
        }
        if !ctx.is_local_value_def(def_ref.def_id) && !ctx.is_local_binder(def_ref.def_id) {
            if let Some(e) = lower_call_stack_builtin(name, def_ref.span) {
                return Ok(e);
            }
            if ctx.show_targs.is_some() {
                if let Some(e) = lower_show_value_with_targs(ctx, name, def_ref.span) {
                    return Ok(e);
                }
            }
            if let Some(e) = lower_show_at_type_var(ctx, name, def_ref.span) {
                return Ok(e);
            }
            if let Some(e) = lower_num_at_type_var(ctx, name, def_ref.span) {
                return Ok(e);
            }
            if let Some(e) = lower_fractional_at_type_var(ctx, name, def_ref.span) {
                return Ok(e);
            }
            if let Some(e) = lower_integral_at_type_var(ctx, name, def_ref.span) {
                return Ok(e);
            }
            if let Some(e) = lower_power_at_user_num(ctx, def_ref) {
                return Ok(e);
            }
            if let Some(e) = lower_eq_ord_at_type_var(ctx, name, def_ref.span) {
                return Ok(e);
            }
            if let Some(e) = lower_show_combinator(ctx, name, def_ref.span) {
                return Ok(e);
            }
            // Only the builtins: a library's own `lex` (Text.Read.Lex's,
            // a `ReadP Lexeme`) is an ordinary definition.
            if let Some(e) = lower_read_at_type_var(ctx, name, def_ref.span) {
                return Ok(e);
            }
            if let Some(e) = lower_read_builtin(ctx, name, def_ref.span) {
                return Ok(e);
            }
            if let Some(e) = lower_generic_list_fn(ctx, name, def_ref.span) {
                return Ok(e);
            }
            if let Some(e) = lower_typeable_cast(ctx, name, def_ref.span) {
                return Ok(e);
            }
            if let Some(e) = lower_known_nat_val(ctx, name, def_ref.span) {
                return Ok(e);
            }
            if let Some(e) = lower_exception_conversion(ctx, name, def_ref.span) {
                return Ok(e);
            }
            if let Some(e) = lower_bits_user_instance(ctx, name, def_ref.span) {
                return Ok(e);
            }
            if let Some(e) = lower_bits_builtin(ctx, name, def_ref.span) {
                return Ok(e);
            }
            if let Some(e) = lower_sconcat_stimes(ctx, name, def_ref.span) {
                return Ok(e);
            }
            if let Some(e) = lower_mappend_default(ctx, name, def_ref.span) {
                return Ok(e);
            }
            if let Some(e) = lower_mconcat_via_dict(ctx, name, def_ref.span) {
                return Ok(e);
            }
            if let Some(e) = lower_ordering_monoid(ctx, name, def_ref.span) {
                return Ok(e);
            }
            if let Some(e) = lower_instance_some_many(ctx, name, def_ref.span) {
                return Ok(e);
            }
            if let Some(e) = lower_functor_method_value(ctx, name, def_ref.span) {
                return Ok(e);
            }
            if let Some(e) = lower_foreign_builtin(ctx, name, def_ref.span) {
                return Ok(e);
            }
        }
        // `guard :: Alternative f => Bool -> f ()` — an external constrained
        // FUNCTION (not a class method), unimplemented as a builtin, so it
        // stubs at runtime (pandoc's `guardEnabled` = `getOption
        // readerExtensions >>= guard . extensionEnabled ext`). When the
        // occurrence type pins `f` to a user monad, synthesize its body
        // `\b -> if b then pure () else empty` with both methods resolved at
        // that instance.
        // `ap :: Monad m => m (a -> b) -> m a -> m b` in VALUE position —
        // parsec writes `instance Applicative (ParsecT s u m) where (<*>) = ap`.
        // codegen has no implementation and emits `stub: ap not implemented`,
        // which is where `readMarkdown` stopped once its parsers ran at all.
        // `ap` at the list monad.
        if is_control_monad_ap(name)
            && matches!(ctx.resolved_expr_ty_opt(def_ref.span), Some(Ty::Fun(a, _)) if is_list_ty(&a))
        {
            return Ok(list_ap_lambda(ctx, def_ref.span));
        }
        if is_control_monad_ap(name) {
            // The occurrence type when typeck recorded one, else the instance
            // being defined — `(<*>) = ap` is a bare Var with no type of its
            // own, and it is exactly the case that matters.
            let m_ty = match ctx.resolved_expr_ty_opt(def_ref.span) {
                Some(Ty::Fun(_, r1)) => match r1.as_ref() {
                    Ty::Fun(_, r2) => match r2.as_ref() {
                        Ty::App(m, _) => Some(m.as_ref().clone()),
                        _ => None,
                    },
                    _ => None,
                },
                _ => None,
            }
            .or_else(|| ctx.current_instance_type().cloned());
            if let Some(m_ty) = m_ty {
                if !monad_runs_eagerly(&m_ty) && applied_head_name(&m_ty).is_some() {
                    if let Some(lam) = lower_ap_lambda(ctx, &m_ty, def_ref.span) {
                        return Ok(lam);
                    }
                }
            }
        }
        if let Some(lam) = lower_lift_in_functor_instance(ctx, def_ref) {
            return Ok(lam);
        }
        // `liftA2`/`liftM2` in VALUE position. Its monad comes from the
        // occurrence type (three arguments, then `m c`), else from the instance
        // being defined — `(<>) = liftA2 (<>)` is a bare partial application
        // with no type of its own, and it is exactly the case that matters.
        if matches!(name.as_str(), "liftA2" | "liftM2") {
            let mut cands: Vec<Ty> = Vec::new();
            cands.extend(ctx.resolved_expr_ty_opt(def_ref.span).and_then(|t| {
                let mut cur = t;
                for _ in 0..3 {
                    let Ty::Fun(_, r) = cur else { return None };
                    cur = *r;
                }
                match cur {
                    Ty::App(m, _) => Some(*m),
                    _ => None,
                }
            }));
            if let Some(inst) = ctx.current_instance_type().cloned() {
                // The class parameter of `Semigroup (Future s a)` is FULLY
                // applied, while `liftA2` works one layer up, at `Future s`.
                if let Ty::App(ref head, _) = inst {
                    cands.push(head.as_ref().clone());
                }
                cands.push(inst);
            }
            for m_ty in cands {
                // An eager monad is NOT skipped: `ma >>= \a -> mb >>= \b ->
                // pure (f a b)` is what a do-block at IO compiles to, and the
                // alternative is the `liftA2` runtime stub.
                if applied_head_name(&m_ty).is_none() {
                    continue;
                }
                if let Some(lam) = lower_lift_a2_lambda(ctx, &m_ty, def_ref.span) {
                    return Ok(lam);
                }
            }
        }
        // The builtin (no scheme of its own), not a program's `maximum`.
        // Eager mode's derived `Ord` dictionaries have no `max`/`min` slot.
        if io_closure_mode()
            && !ctx.is_local_value_def(def_ref.def_id)
            && !ctx.is_local_binder(def_ref.def_id)
            && ctx.lookup_scheme(def_ref.def_id).is_none()
        {
            if let Some(e) = keyed_container_op(ctx, name, def_ref.span) {
                return Ok(e);
            }
            let bare = list_function_name(name.as_str()).unwrap_or("");
            if matches!(bare, "maximum" | "minimum" | "sort") {
                if let Some(e) = lower_ord_list_via_dict(ctx, bare, def_ref.span) {
                    return Ok(e);
                }
            }
            if matches!(
                bare,
                "nub"
                    | "group"
                    | "delete"
                    | "union"
                    | "intersect"
                    | "elem"
                    | "notElem"
                    | "elemIndex"
                    | "lookup"
            ) {
                if let Some(e) = lower_eq_list_via_dict(ctx, bare, def_ref.span) {
                    return Ok(e);
                }
            }
        }
        if matches!(
            name.as_str(),
            "foldMap" | "F.foldMap" | "Data.Foldable.foldMap"
        ) {
            if let Some(lam) = lower_fold_map_via_monoid(ctx, def_ref.span) {
                return Ok(lam);
            }
        }
        // The builtin `fold`, or the builtin table's stub of it (named by its
        // module), not a program's own function of that name.
        if name.as_str() == "Data.Foldable.fold"
            || (name.as_str() == "fold"
                && bhc_index::Idx::index(def_ref.def_id) < crate::BUILTIN_DEF_LIMIT)
        {
            if let Some(lam) = lower_fold_via_monoid(ctx, def_ref.span) {
                return Ok(lam);
            }
        }
        if name.as_str() == "guard" {
            if let Some(Ty::Fun(_, r)) = ctx.resolved_expr_ty_opt(def_ref.span) {
                if let Ty::App(f_ty, _) = r.as_ref() {
                    if has_concrete_head(f_ty) && !LowerContext::is_builtin_monad_type(f_ty) {
                        let pure_e = ctx.resolve_method_at_concrete_type(
                            Symbol::intern("pure"),
                            Symbol::intern("Applicative"),
                            f_ty,
                            def_ref.span,
                        );
                        let empty_e = ctx.resolve_method_at_concrete_type(
                            Symbol::intern("empty"),
                            Symbol::intern("Alternative"),
                            f_ty,
                            def_ref.span,
                        );
                        if let (Some(pure_e), Some(empty_e)) = (pure_e, empty_e) {
                            let b = ctx.fresh_var("$guard_b", Ty::Error, def_ref.span);
                            let unit = core::Expr::Var(
                                Var {
                                    name: Symbol::intern("()"),
                                    id: VarId::new(0),
                                    ty: Ty::Error,
                                    checked_ty: Ty::Error,
                                },
                                def_ref.span,
                            );
                            let body = make_if_expr(
                                core::Expr::Var(b.clone(), def_ref.span),
                                core::Expr::App(Box::new(pure_e), Box::new(unit), def_ref.span),
                                empty_e,
                                def_ref.span,
                            );
                            return Ok(core::Expr::Lam(b, Box::new(body), def_ref.span));
                        }
                    }
                }
            }
        }
        if let Some(e) = lower_foldable_consumer_value(ctx, name, def_ref)? {
            return Ok(e);
        }
        // `<>` at `Ordering` or at a function into it.
        if matches!(name.as_str(), "mappend" | "<>") {
            if let Some(e) = lower_ordering_semigroup(ctx, def_ref.span) {
                return Ok(e);
            }
        }
        // A QUALIFIED reference to a monad-family operator inside an instance
        // body means the ENCLOSING instance's method. parsec writes `(>>) =
        // (Applicative.*>)` in `instance Monad (ParsecT s u m)`, and
        // `Control.Applicative` is an unimplemented external, so `>>` at every
        // parser called a stub — pandoc's `readMarkdown` aborted in the first
        // `do` block it reached. Drop the qualifier and let the dispatch below
        // find the instance's own `*>`.
        let name = instance_local_qualified_method(ctx, name)
            .or_else(|| imported_method_name(ctx, def_ref.def_id, name))
            .unwrap_or(name);
        if let Some(e) = lower_value_pure_at_builtin(ctx, name, def_ref.span) {
            return Ok(e);
        }
        if let Some(e) = lower_from_string_at_type(ctx, def_ref.def_id, name, def_ref.span) {
            return Ok(e);
        }
        // Check if this is a class method
        let is_method = ctx.class_method_of_def(def_ref.def_id, name).or_else(|| {
            // `<$>` is `fmap` under its operator name, which no class lists.
            (name.as_str() == "<$>")
                .then(|| ctx.class_method_of_def(def_ref.def_id, canonical_functor_method(name)))
                .flatten()
        });
        // `return` is in NO class's method list: the builtin Monad layout is
        // [`>>=`, `>>`] and `return` is Applicative's `pure` under another
        // name, so `is_class_method` does not recognise it and the whole
        // dictionary-selection path below is skipped. An APPLIED `return` is
        // fine — `lower_app` dispatches it — but a VALUE occurrence fell
        // through to a builtin and codegen guessed an ambient transformer
        // layer for it. parsec's `runParsecT` writes `return . Consumed .
        // return`, so its `return`s went bare and StateT's bind was handed a
        // non-closure to call.
        //
        // Route a value-position `return` through the superclass hop, which
        // already remaps it to Applicative's `pure`. Adding `return` to
        // Monad's method list instead would shift every Monad dictionary's
        // field indices, since methods are laid out after the superclass
        // slots.
        if is_method.is_none()
            && name.as_str() == "return"
            && crate::dictionary::monad_witness_enabled()
            && (binding_returns_in_dict_monad(ctx, Symbol::intern("Monad"))
                || (io_closure_mode() && occurrence_in_dict_monad_var(ctx, def_ref.span)))
        {
            if let Some(method_expr) =
                ctx.select_method_via_superclass(Symbol::intern("Monad"), name, def_ref.span)
            {
                return Ok(method_expr);
            }
        }
        // Likewise a `pure` at the constraint's monad when the evidence is a
        // `Monad` dictionary: `instance Monad m => Applicative (MaybeT m)
        // where pure = MaybeT . pure . Just`. Taken for the instance's own
        // `pure`, it called itself.
        if is_method.is_some()
            && name.as_str() == "pure"
            && io_closure_mode()
            && ctx.lookup_dict(Symbol::intern("Applicative")).is_none()
            && occurrence_in_dict_monad_var(ctx, def_ref.span)
        {
            if let Some(method_expr) =
                ctx.select_method_via_superclass(Symbol::intern("Monad"), name, def_ref.span)
            {
                return Ok(method_expr);
            }
        }
        // A value-position `return` whose occurrence type names a concrete,
        // non-builtin monad (closure IO model): that monad's `pure`.
        // pandoc-types' default `walk f = runIdentity . walkM (return . f)`
        // has no dictionary in scope to hop from, and the bare builtin was
        // IO's `return`, which `runIdentity` then unwrapped.
        if is_method.is_none() && name.as_str() == "return" && io_closure_mode() {
            let monad = refined_occurrence_ty(ctx, def_ref.span)
                .as_ref()
                .and_then(monad_head_of_method_occurrence);
            if let Some(m) =
                monad.filter(|m| has_concrete_head(m) && !LowerContext::is_builtin_monad_type(m))
            {
                if let Some(method_expr) = ctx.resolve_method_at_concrete_type(
                    Symbol::intern("pure"),
                    Symbol::intern("Applicative"),
                    &m,
                    def_ref.span,
                ) {
                    return Ok(method_expr);
                }
            }
        }
        if let Some(class_name) = is_method {
            // `mappend = (<>)` inside `instance (Semigroup a, Monoid a) =>
            // Monoid (Future s a)`: the alias is `<>` at `Future s a`. The
            // in-scope `Semigroup` dictionary is the ELEMENT's, and taking it
            // ran Inlines' `<>` on two Futures.
            // Not when the aliased method is at the instance CONTEXT's type
            // variable: `pretty = prettyList` in `instance Pretty a => Pretty
            // [a]` is the element's `prettyList` (from the `Pretty a`
            // dictionary), at `a`, not at `[a]`; taken at the instance it
            // called itself on the wrong type.
            let at_context_var = ctx.current_instance_type().is_some_and(has_concrete_head)
                && ctx
                    .class_params_from_occurrence_any(class_name, def_ref.def_id, def_ref.span)
                    .is_some_and(|params| {
                        params
                            .first()
                            .is_some_and(|p| matches!(ctx.to_signature_vars_pub(p), Ty::Var(_)))
                    });
            if ctx.is_instance_alias(def_ref.span) && !at_context_var {
                // Only through an instance the program declares: `sh = show`
                // in `instance Sh Bool` has no `Show Bool` instance to
                // resolve, and constructing one built a bogus dictionary
                // whose `show` was `++` (#30). The bare builtin below is the
                // instance-typed `show` once the method is eta-expanded.
                if let Some(inst_ty) = ctx
                    .current_instance_type()
                    .cloned()
                    .filter(|t| ctx.has_registered_instance(class_name, t))
                {
                    if let Some(method_expr) = ctx.resolve_method_at_concrete_type(
                        name,
                        class_name,
                        &inst_ty,
                        def_ref.span,
                    ) {
                        return Ok(method_expr);
                    }
                }
            }
            // This is a class method - we need to select it from a dictionary
            // Look for an in-scope dictionary for this class
            // A dictionary registered for exactly the occurrence's type
            // variables is its, whatever the most recent dictionary is:
            // `in_scope_dict_matches` looks only at that one, so in
            // `instance (SumSize a, SumSize b) => SumSize (a :+: b)` (binary)
            // `sumSize :: Tagged a Word64` took `b`'s.
            let exact =
                ctx.lookup_dict_exact_at_occurrence(class_name, def_ref.def_id, def_ref.span);
            let dict_matches =
                exact.is_some() || in_scope_dict_matches(ctx, class_name, def_ref.span);
            // `Num` methods at a type variable were selected already
            // (`lower_num_at_type_var`, by the occurrence's exact variable);
            // one that was not is at a machine number, not the dictionary
            // in scope (`n - 1` at `Int` inside `power :: Num a => …`).
            let num_method = bhc_types::numeric_class_dict_passed(class_name.as_str());
            let occurrence_dict = exact
                .or_else(|| ctx.lookup_dict_at_occurrence(class_name, def_ref.def_id, def_ref.span))
                .filter(|_| dict_matches && !num_method);
            if let Some(dict_var) = occurrence_dict.as_ref() {
                // Select the method from the dictionary. `<$>` is `fmap`: the
                // Functor dictionary has no slot under the operator's name, so
                // `Con <$> action` in an instance method with its own
                // `Functor m` stayed the builtin, which walked the action as
                // a list.
                let slot = if class_name.as_str() == "Functor" && name.as_str() == "<$>" {
                    canonical_functor_method(name)
                } else {
                    name
                };
                if let Some(method_expr) =
                    ctx.select_method_from_dict(dict_var, class_name, slot, def_ref.span)
                {
                    return Ok(method_expr);
                }
            } else if !ctx.is_user_class(class_name)
                // `Eq`/`Ord` only where their dictionaries are evidence
                // (closure IO model); the eager model's builtin `Eq`
                // dictionary held an untyped `==` that answered False.
                && (class_name.as_str() == "Show"
                    || (io_closure_mode() && matches!(class_name.as_str(), "Eq" | "Ord")))
                && ctx.current_default_class().is_some()
                && ctx.lookup_dict(class_name).is_none()
                && matches!(
                    ctx.resolved_expr_ty_opt(def_ref.span),
                    Some(Ty::Fun(ref a, _)) if matches!(a.as_ref(), Ty::Var(_))
                )
            {
                // A class's default method using a builtin superclass at the
                // class's own type (`class Show a => C a where r = show`):
                // the method comes out of the class dictionary's superclass
                // slot. The bare builtin had no type to show at and printed
                // an address.
                if let Some(method_expr) =
                    ctx.select_method_via_superclass(class_name, name, def_ref.span)
                {
                    return Ok(method_expr);
                }
            } else if !ctx.is_user_class(class_name)
                && matches!(class_name.as_str(), "Semigroup" | "Monoid" | "Default")
            {
                // The builtin VALUE classes. `mempty` has no argument to
                // dispatch on and no dictionary in scope at a top-level use,
                // and this arm previously required a USER class — so
                // `mempty :: [Int]` never reached instance resolution at all
                // and stayed a bare `mempty` Var in Core, which `length` then
                // walked as garbage. Only the result-type channel is opened
                // here, plus the one superclass edge between these classes: a
                // VALUE `(<>)` under only `Monoid m =>` (`foldr (<>) mempty`)
                // must come out of the Monoid dictionary's Semigroup slot.
                // Applied `a <> b` already took that hop in `lower_app`; the
                // bare operator stayed the builtin and hit its stub.
                //
                // The exact dictionary first: with `class Monoid v => Measured
                // v a`, `Node (measure a <> measure b)` reaches `Monoid v`
                // only through a class of two parameters, which the untyped
                // hop does not take.
                if let Some(sel) = method_from_dict_for_type_var(ctx, class_name, name, def_ref) {
                    return Ok(sel);
                }
                if ctx.lookup_dict(class_name).is_none() {
                    if let Some(method_expr) =
                        ctx.select_method_via_superclass(class_name, name, def_ref.span)
                    {
                        return Ok(method_expr);
                    }
                }
                if let Some(method_expr) =
                    ctx.select_method_by_result_type(class_name, name, def_ref.def_id, def_ref.span)
                {
                    return Ok(method_expr);
                }
                if let Some(method_expr) =
                    ctx.value_method_at_newtype_rep(class_name, name, def_ref.span)
                {
                    return Ok(method_expr);
                }
            } else if class_name.as_str() == "MonadTrans" {
                // `lift` into a USER transformer. Without this it falls through
                // to the ambient-layer builtin, which for anything that is not
                // a known layer means `TransformerLayer::IO` — where lift is
                // identity, so the lifted action is handed on unwrapped and
                // parsec's bind then runs it as a parser.
                if let Some(method_expr) = ctx.select_monad_trans_method(name, def_ref.span) {
                    return Ok(method_expr);
                }
            } else if ctx.is_user_class(class_name) {
                // When the occurrence's own monad is KNOWN to differ from the
                // dictionary in scope, the instance is the answer and a
                // superclass hop is not — every hop reaches that same wrong
                // dictionary. `readWithM p` runs `p` at `ParsecT Sources st m`
                // inside a `PandocMonad m =>` binding, so pandoc's
                // `getCommonState` was selected from the dictionary for `m`
                // and the parser was handed an ExceptT-over-StateT action.
                if !dict_matches && ctx.lookup_dict(class_name).is_some() {
                    if let Some(method_expr) = ctx.select_method_by_result_type(
                        class_name,
                        name,
                        def_ref.def_id,
                        def_ref.span,
                    ) {
                        return Ok(method_expr);
                    }
                }
                // The dictionary for the occurrence's own type first: with
                // `(GSum a, GSum b)` in scope, `sumSize :: Tagged a` is `a`'s
                // superclass, which the untyped hop below cannot tell from
                // `b`'s.
                if let Some(sel) = method_from_dict_for_type_var(ctx, class_name, name, def_ref) {
                    return Ok(sel);
                }
                // No direct dict in scope — try superclass extraction.
                // If we have MyOrd in scope and need MyEq, extract MyEq from MyOrd.
                if let Some(method_expr) =
                    ctx.select_method_via_superclass(class_name, name, def_ref.span)
                {
                    return Ok(method_expr);
                }
                // Result-position method (`def :: Default a => a`): no
                // argument will ever drive resolution, but typeck recorded
                // this use's resolved type by span — dispatch directly.
                if let Some(method_expr) =
                    ctx.select_method_by_result_type(class_name, name, def_ref.def_id, def_ref.span)
                {
                    return Ok(method_expr);
                }
                // Inside an instance-method body, a method of the SAME class
                // refers to the enclosing instance (`getB f = Box mkSt (f 1)`
                // within `instance Mk S`: `mkSt` is `mkSt @S`). The recorded
                // occurrence type may keep the class param generic there, so
                // resolve at the enclosing instance type directly.
                if let Some(inst_ty) = ctx.current_instance_type().cloned() {
                    // But not when this use is at ANOTHER type: `fmap g (p s)`
                    // inside `instance Functor Parser`, where `p s` is a
                    // `Maybe`, is Maybe's `fmap`. Taken for the enclosing
                    // instance's, it ran the parser's `fmap` on a `Maybe`.
                    if ctx.current_instance_class() == Some(class_name)
                        && !occurrence_is_at_another_type(
                            ctx,
                            class_name,
                            def_ref.def_id,
                            def_ref.span,
                            &inst_ty,
                        )
                    {
                        if let Some(method_expr) = ctx.resolve_method_at_concrete_type(
                            name,
                            class_name,
                            &inst_ty,
                            def_ref.span,
                        ) {
                            return Ok(method_expr);
                        }
                    }
                }
                // A multi-parameter class method used as a VALUE (a parser
                // action, `context <- getQuoteContext`): no argument will drive
                // resolution later, so build its dictionary from the instance
                // the occurrence's class parameters pick.
                if ctx.is_user_class(class_name) && ctx.class_param_count(class_name) > 1 {
                    if let Some(want) = ctx.class_params_from_occurrence_any(
                        class_name,
                        def_ref.def_id,
                        def_ref.span,
                    ) {
                        // A dictionary in scope at those parameters first: the
                        // `tst` of `instance RL a b => RC a b Bool where match
                        // = tst` is the instance context's.
                        if let Ok(Some(dict)) = ctx.lookup_dict_for(class_name, &want) {
                            if let Some(method_expr) =
                                ctx.select_method_from_dict(&dict, class_name, name, def_ref.span)
                            {
                                return Ok(method_expr);
                            }
                        }
                        if let Some(method_expr) =
                            method_from_instance_dict(ctx, class_name, name, &want, def_ref.span)
                        {
                            return Ok(method_expr);
                        }
                    }
                }
                // Still no dict — don't try to resolve here.
                // The App case in lower_app will handle resolution
                // when the argument type is known.
                let var = ctx.lookup_var(def_ref.def_id).cloned().unwrap();
                return Ok(core::Expr::Var(var, def_ref.span));
            }

            // A bare monad-family method used as a *value* inside a point-free
            // instance method body — parsec's `instance Alternative (ParsecT …)
            // where (<|>) = mplus`, where `mplus` has no argument to drive
            // resolution. Resolve it to the enclosing instance's type's method
            // (`$instance_mplus_ParsecT`), instead of leaving it as a builtin
            // that stubs for a user type. The instance type may carry abstract
            // parameters (`ParsecT s u m`) — its head constructor is enough.
            // A monad-family dictionary that is not for THIS monad must not
            // suppress the concrete-instance dispatch; see `in_scope_dict_matches`.
            if ctx.is_monad_family_class(class_name)
                && (ctx.lookup_dict(class_name).is_none()
                    || !in_scope_dict_matches(ctx, class_name, def_ref.span))
            {
                if let Some(inst_ty) = ctx.current_instance_type().cloned() {
                    // Not when this occurrence is at another type: the
                    // `fmap` of `fmap g (p s)` inside `instance Functor
                    // Parser`, with `p s :: Maybe …`, is Maybe's (#110).
                    if !LowerContext::is_builtin_monad_type(&inst_ty)
                        && !occurrence_is_at_another_type(
                            ctx,
                            class_name,
                            def_ref.def_id,
                            def_ref.span,
                            &inst_ty,
                        )
                    {
                        if let Some(method_expr) = ctx.resolve_method_at_concrete_type(
                            name,
                            class_name,
                            &inst_ty,
                            def_ref.span,
                        ) {
                            return Ok(method_expr);
                        }
                    }
                }

                // Outside an instance body: a bare monad-family method used as
                // a VALUE — `foldr (<|>) mzero ps` (parsec's `choice`). Recover
                // the monad constructor from this occurrence's typeck-recorded
                // type: the method type's first parameter (or its result, for a
                // nullary method like `mzero`) is `m a`, and `m`'s head
                // constructor is concrete for transformer types (`ParsecT s u
                // m`) even when its arguments are still variables. Dispatch to
                // the named instance method at that head; builtin monads and
                // unresolved heads fall through to the codegen fast path as
                // before.
                // The REFINED type, so an expected type pushed in from the call
                // site counts: `liftA2 (<>) one two` leaves nothing on the `<>`
                // itself, and `hint_lift_a2_function_ty` supplies the element
                // types that pin the class parameter.
                if let Some(occ_ty) = refined_occurrence_ty(ctx, def_ref.span) {
                    // Semigroup/Monoid parameterize over the VALUE type itself:
                    // take the first parameter (or result) directly, unwrapping
                    // one list for `mconcat :: [a] -> a`.
                    let is_value_class =
                        matches!(class_name.as_str(), "Semigroup" | "Monoid" | "Default");
                    let m_head = if is_value_class {
                        let target = match &occ_ty {
                            Ty::Fun(a, _) => a.as_ref(),
                            t => t,
                        };
                        Some(match target {
                            // Only `mconcat :: [a] -> a` takes a LIST of the
                            // class parameter. For `<>`/`mappend`/`mempty` the
                            // value type IS the class parameter, and unwrapping
                            // it resolved `"a" <> "b"` at `Semigroup Char` —
                            // which does not exist, so the dictionary came back
                            // with an `error "No implementation"` in its slot.
                            Ty::List(t) if name.as_str() == "mconcat" => t.as_ref().clone(),
                            // Alias-qualified container cons (`Set.Set
                            // Extension` under `import qualified Data.Set as
                            // Set`) must match the builtin instance heads,
                            // which are registered under the bare names.
                            t => strip_container_qualifier(t),
                        })
                    } else {
                        monad_head_of_method_occurrence(&occ_ty)
                    };
                    if let Some(m_head) = m_head {
                        if has_concrete_head(&m_head)
                            && !LowerContext::is_builtin_monad_type(&m_head)
                        {
                            // `return` is not a slot of the Monad layout; it IS
                            // Applicative's `pure`. `walk f = runIdentity .
                            // walkM (return . f)` (pandoc-types' default walk)
                            // left a bare `return`, IO's under closure IO.
                            let (method_name, method_class) = if name.as_str() == "return" {
                                (Symbol::intern("pure"), Symbol::intern("Applicative"))
                            } else {
                                (name, class_name)
                            };
                            if let Some(method_expr) = ctx.resolve_method_at_concrete_type(
                                method_name,
                                method_class,
                                &m_head,
                                def_ref.span,
                            ) {
                                return Ok(method_expr);
                            }
                            // `mconcat` used as a VALUE with no dedicated
                            // instance method (`mconcat <$> manyTill block eof`
                            // in pandoc's parseBlocks): its class default is
                            // `foldr mappend mempty`.
                            if name.as_str() == "mconcat" {
                                let mappend_e = ctx.resolve_method_at_concrete_type(
                                    Symbol::intern("mappend"),
                                    class_name,
                                    &m_head,
                                    def_ref.span,
                                );
                                let mempty_e = ctx.resolve_method_at_concrete_type(
                                    Symbol::intern("mempty"),
                                    class_name,
                                    &m_head,
                                    def_ref.span,
                                );
                                if let (Some(mappend_e), Some(mempty_e)) = (mappend_e, mempty_e) {
                                    let foldr_var = Var {
                                        name: Symbol::intern("foldr"),
                                        id: VarId::new(0),
                                        ty: Ty::Error,
                                        checked_ty: Ty::Error,
                                    };
                                    return Ok(core::Expr::App(
                                        Box::new(core::Expr::App(
                                            Box::new(core::Expr::Var(foldr_var, def_ref.span)),
                                            Box::new(mappend_e),
                                            def_ref.span,
                                        )),
                                        Box::new(mempty_e),
                                        def_ref.span,
                                    ));
                                }
                            }
                        }
                    }
                }
            }
            // Builtin class method with no dict — fall through to regular handling
        }
    }

    // Regular variable handling
    let base_expr = if let Some(var) = ctx.lookup_var(def_ref.def_id) {
        // The MonadError builtins compile by the monad they run in. Inside a
        // function codegen reads that from the ambient stack, but at a use
        // site with no such stack (`runIO (throwError e)` in `main`) only the
        // occurrence type says it is PandocIO's ExceptT-over-StateT; carry it.
        let mut var = var.clone();
        if matches!(var.ty, Ty::Error) && matches!(var.name.as_str(), "throwError" | "catchError") {
            if let Some(occ) = refined_occurrence_ty(ctx, def_ref.span) {
                var.ty = occ;
            }
        }
        // A whole-body instance alias (`label = Impl.label`) is the method
        // at the instance; typeck records no type at its span, and without
        // one the monomorphizer never specializes the implementation there
        // (its `liftIO` then compiled as the identity of an unknown monad).
        if let Some(alias_ty) = ctx.instance_alias_ty(def_ref.span) {
            if !has_type_variables(alias_ty) {
                var.ty = alias_ty.clone();
            }
        }
        core::Expr::Var(var, def_ref.span)
    } else {
        // Variable not found - this could be a builtin or external reference
        // Create a placeholder variable
        let placeholder = Var {
            name: Symbol::intern("unknown"),
            id: VarId::new(def_ref.def_id.index()),
            ty: Ty::Error,
            checked_ty: Ty::Error,
        };
        core::Expr::Var(placeholder, def_ref.span)
    };

    // Check if the referenced function has user-defined class constraints
    // that need dictionary arguments.
    // IMPORTANT: Only apply dictionary-passing for USER-DEFINED classes.
    // Builtin classes (Eq, Ord, Num, Show, etc.) are handled by codegen's
    // hardcoded dispatch and must NOT go through dictionary construction,
    // because the builtin class registry uses DefIds that don't match the
    // lowering context's actual DefId assignments.
    if let Some(scheme) = ctx.lookup_scheme(def_ref.def_id) {
        let scheme_ty = scheme.ty.clone();
        // Filter to only user-defined class constraints
        let user_constraints: Vec<_> = scheme
            .constraints
            .iter()
            .filter(|c| ctx.constraint_is_dict_passed(c))
            .cloned()
            .collect();

        if !user_constraints.is_empty() {
            // Check if ALL user-class constraints have type variables
            // (meaning they can't be resolved yet — defer to App-level)
            // EXCEPTION: if a dictionary is in scope (from existential pattern match),
            // we can resolve even with type variables.
            let all_deferred = user_constraints
                .iter()
                .all(|c| c.args.iter().any(has_type_variables));
            let any_in_scope = user_constraints.iter().any(|c| {
                ctx.dict_in_scope_or_via_superclass(c.class, def_ref.span)
                    .is_some()
            });
            // One in-scope dictionary used to divert this reference into the
            // per-constraint loop below, which SKIPS any constraint it cannot
            // place — so `anyChar :: (Monad m, Stream s m Char,
            // UpdateSourcePos s Char) => …` got its `Monad` from the enclosing
            // `PandocMonad` superclass and neither of the other two, and the
            // parser was applied to its arguments one slot over. Resolving the
            // whole set at the occurrence is all-or-nothing by construction, so
            // try it first whichever dictionaries happen to be in scope.
            if let Some(dicted) =
                lower_constrained_value_all_dicts(ctx, def_ref, &scheme_ty, &user_constraints)
            {
                return Ok(dicted);
            }
            if all_deferred && !any_in_scope {
                if let Some(dicted) =
                    instance_alias_dicts(ctx, def_ref, base_expr.clone(), &user_constraints)
                {
                    return Ok(dicted);
                }
                // "Defer to App-level" assumes this reference is the head of an
                // application, so an argument type will pin the constraint. A
                // constrained *value* has no arguments and is never that head:
                // `f2 :: Mk a => a` in `print (f2 :: Int)` is an argument to
                // `print`, so nothing downstream ever resolves it and the bare
                // `\$dMk -> …` closure travels on AS the value — printing a
                // pointer, silently, with no warning.
                //
                // Typeck did record this occurrence's instantiated type. Match
                // the scheme against it to pin the constraint. Restricted to
                // non-function instantiations so genuine constrained functions
                // still defer: `lower_app` builds its own head var precisely to
                // avoid resolving a dictionary twice, and applying one here as
                // well would shift every later argument.
                // For a constrained VALUE the argument can only
                // be supplied here, and leaving it off does not leave the
                // function unsaturated — it shifts every later argument into
                // the dictionary's place. parsec's `getState :: Monad m =>
                // ParsecT s u m u` inside a class method whose OWN constraint
                // is where GHC finds the `Monad m` (`getOption :: Stream s m t
                // => …` in pandoc's `HasReaderOptions`) has no dictionary in
                // scope at all, and it was the continuation that landed in the
                // slot. A null placeholder keeps the arity honest: these
                // dictionaries are threaded to a callee that never selects
                // through them, and a crash reading one is a better outcome
                // than a parser jumping through its own continuation.
                if !matches!(
                    occurrence_or_scheme_ty(ctx, def_ref, &scheme_ty),
                    Ty::Fun(..)
                ) {
                    let mut result = base_expr;
                    for _ in &user_constraints {
                        result = core::Expr::App(
                            Box::new(result),
                            Box::new(core::Expr::Lit(
                                core::Literal::Int(0),
                                Ty::Error,
                                def_ref.span,
                            )),
                            def_ref.span,
                        );
                    }
                    return Ok(result);
                }
                return Ok(base_expr);
            }

            // The occurrence's instantiation, used to pin constraints the
            // declared scheme leaves open: `char :: (Monad m, Stream s m Char,
            // UpdateSourcePos s Char) => Char -> ParsecT s u m Char` used at
            // `Sources` pins `s` even where `m` stays a variable.
            let occ_subst = refined_occurrence_ty(ctx, def_ref.span).map(|occ| {
                let mut subst = bhc_types::Subst::new();
                match_ty(&scheme_ty, &occ, &mut subst);
                subst
            });

            // Apply dictionaries for each user-defined class constraint, to
            // the function at its occurrence's type: with its declared type,
            // whose variables can be the enclosing signature's as well, a
            // copy of the enclosing function at `Integer` called this one at
            // `Integer` too (random's `uniformIntegralM`, which generates a
            // `Word64`).
            let mut result = match base_expr {
                core::Expr::Var(v, span) => {
                    core::Expr::Var(at_occurrence_ty(ctx, &v, def_ref.span), span)
                }
                other => other,
            };
            for constraint in &user_constraints {
                // Skip constraints with type variables UNLESS a dict is in
                // scope — directly, or as a superclass of one that is.
                let instantiated = occ_subst.as_ref().map(|subst| {
                    Constraint::new_multi(
                        constraint.class,
                        constraint.args.iter().map(|a| subst.apply(a)).collect(),
                        constraint.span,
                    )
                });
                let exact = instantiated.as_ref().and_then(|c| match c.args.as_slice() {
                    [ty] => ctx.dict_for_exact_var(c.class, ty, def_ref.span),
                    _ => None,
                });
                if let Some(dict) = exact {
                    result = core::Expr::App(Box::new(result), Box::new(dict), def_ref.span);
                    continue;
                }
                let from_scope =
                    ctx.dict_in_scope_or_via_superclass(constraint.class, def_ref.span);
                // Resolvable as soon as the occurrence pins ONE argument:
                // `instance Monad m => Stream Sources m Char` is selected by
                // `Sources` alone, and requiring every argument to be concrete
                // rejected it for the `m` a constrained binding still holds
                // open.
                let from_occurrence = instantiated
                    .as_ref()
                    .filter(|c| c.args.iter().any(|a| !has_type_variables(a)))
                    .and_then(|c| ctx.resolve_dictionary(c, def_ref.span));
                if constraint.args.iter().any(has_type_variables)
                    && from_scope.is_none()
                    && from_occurrence.is_none()
                {
                    // Nothing can fill this one. Skipping it does not leave the
                    // reference unsaturated — it moves every later dictionary,
                    // and then every value argument, one slot up. `anyChar`'s
                    // `Stream`/`UpdateSourcePos` were skipped this way while its
                    // `Monad` came from the enclosing superclass, and pandoc's
                    // `string = mapM char` applied a parser to its continuation.
                    result = core::Expr::App(
                        Box::new(result),
                        Box::new(core::Expr::Lit(
                            core::Literal::Int(0),
                            Ty::Error,
                            def_ref.span,
                        )),
                        def_ref.span,
                    );
                    continue;
                }

                // Try to resolve the dictionary
                if let Some(dict_expr) = from_occurrence
                    .or_else(|| ctx.resolve_dictionary(constraint, def_ref.span))
                    .or(from_scope)
                {
                    result = core::Expr::App(Box::new(result), Box::new(dict_expr), def_ref.span);
                } else {
                    // Dictionary not available - generate an error expression
                    let error_msg = format!(
                        "No {} dictionary available for constraint {}",
                        constraint.class.as_str(),
                        format_constraint(constraint)
                    );
                    let error_expr = make_error_expr(&error_msg, def_ref.span);
                    result = core::Expr::App(Box::new(result), Box::new(error_expr), def_ref.span);
                }
            }
            return Ok(result);
        }
    }

    Ok(base_expr)
}

/// `print v` / `show v` where `v` is a local the Core carries untyped — a
/// case-alternative or do-bound binder (`Right ns -> print ns`). Codegen picks
/// the show from the argument's TYPE and, finding `Error`, printed a list's
/// address as an Int. Give that one occurrence the type typeck recorded for
/// it, when the type is fully concrete. Only the occurrence is typed, never
/// the binder, so nothing else's representation changes.
fn type_shown_variable(ctx: &LowerContext, x: &hir::Expr, e: core::Expr) -> core::Expr {
    let core::Expr::App(func, arg, app_span) = e else {
        return e;
    };
    let is_show = matches!(
        func.as_ref(),
        core::Expr::Var(v, _) if matches!(v.name.as_str(), "print" | "show")
    );
    let arg = match *arg {
        core::Expr::Var(mut v, vspan) if is_show && matches!(v.ty, Ty::Error) => {
            // The single-pass type first; the fixpoint one when that left a
            // variable (a binder typed only by the scrutinee's later solve).
            if let Some(ty) = ctx
                .expr_ty_opt(x.span())
                .filter(is_fully_concrete_ty)
                .or_else(|| {
                    ctx.resolved_expr_ty_opt(x.span())
                        .filter(is_fully_concrete_ty)
                })
            {
                v.ty = ty;
            }
            core::Expr::Var(v, vspan)
        }
        other => other,
    };
    core::Expr::App(func, Box::new(arg), app_span)
}

/// `runStateT m s` / `evalStateT` / `execStateT` whose occurrence type left
/// the StateT's inner monad a type variable. Codegen picks the run's
/// representation from that inner monad, and an operand of a dictionary-passed
/// `>>=` (`runStateT (gets f) s0 >>= k` at a newtype over ExceptT-over-StateT)
/// keeps its instantiation variable in Core, so the run took the StateT-over-IO
/// path and handed the bind an executed pair instead of an action. Give the
/// runner occurrence typeck's resolved type when that names the inner monad.
/// Only this occurrence is retyped.
fn type_state_runner(ctx: &LowerContext, e: core::Expr) -> core::Expr {
    fn inner_monad(ty: &Ty) -> Option<&Ty> {
        let mut t = ty;
        while let Ty::Forall(_, b) = t {
            t = b;
        }
        // `StateT s m a -> …`: the runner's first parameter.
        let Ty::Fun(param, _) = t else { return None };
        let Ty::App(sm, _) = param.as_ref() else {
            return None;
        };
        let Ty::App(st_s, m) = sm.as_ref() else {
            return None;
        };
        let Ty::App(st, _) = st_s.as_ref() else {
            return None;
        };
        matches!(st.as_ref(), Ty::Con(c) if c.name.as_str() == "StateT").then_some(m.as_ref())
    }
    fn monad_is_known(m: &Ty) -> bool {
        match m {
            Ty::Con(_) => true,
            Ty::App(f, a) => monad_is_known(f) && !matches!(a.as_ref(), Ty::Error),
            _ => false,
        }
    }
    fn retype(e: &mut core::Expr, ctx: &LowerContext) {
        match e {
            core::Expr::App(f, _, _) | core::Expr::TyApp(f, _, _) => retype(f, ctx),
            core::Expr::Var(v, span)
                if !io_closure_mode()
                    && matches!(v.name.as_str(), "runStateT" | "evalStateT" | "execStateT")
                    && !inner_monad(&v.ty).is_some_and(monad_is_known) =>
            {
                if let Some(ty) = ctx
                    .resolved_expr_ty_opt(*span)
                    .filter(|t| inner_monad(t).is_some_and(monad_is_known))
                {
                    v.ty = ty;
                }
            }
            _ => {}
        }
    }
    let mut e = e;
    retype(&mut e, ctx);
    e
}

/// Every leaf of the type is a concrete constructor/primitive — no type
/// variables, no `Ty::Error`. Downstream dictionary resolution can act on
/// such a type without guessing.
pub(crate) fn is_fully_concrete_ty(ty: &Ty) -> bool {
    match ty {
        Ty::Con(_) | Ty::Prim(_) => true,
        Ty::App(f, a) => is_fully_concrete_ty(f) && is_fully_concrete_ty(a),
        Ty::Fun(a, b) => is_fully_concrete_ty(a) && is_fully_concrete_ty(b),
        Ty::List(t) => is_fully_concrete_ty(t),
        Ty::Tuple(ts) => ts.iter().all(is_fully_concrete_ty),
        _ => false,
    }
}

/// Try to infer the concrete type of an HIR expression.
///
/// Returns `Some(Ty)` for expressions with obvious types:
/// - Constructors: look up the constructor's type name
/// - Int/Float/Char/String literals: return the corresponding type
/// - Other expressions: return None (type not inferrable without type checker)
fn try_infer_arg_type(ctx: &LowerContext, expr: &hir::Expr) -> Option<Ty> {
    match expr {
        Expr::Con(def_ref) => {
            // Look up the constructor's data type
            ctx.lookup_constructor(def_ref.def_id)
                .map(|con_info| Ty::Con(TyCon::new(con_info.type_name, Kind::Star)))
        }
        Expr::Var(def_ref) => {
            // Look up the type of this variable from the type checker.
            // Only return concrete (non-polymorphic) types. FULLY-concrete
            // applied types count (`p :: ParsecT [Char] () Identity Char`
            // from an enclosing signature) — they carry everything downstream
            // dictionary resolution needs; bare heads or var-carrying types
            // do not and must stay None.
            //
            // Expand type synonyms on the way out. The type recorded for a
            // parameter is whatever its signature said, so a parameter
            // written `String` stays `Con "String"` and cannot match the
            // instance head `Stream [tok] m tok`. A constrained value in that
            // scope — parsec's `anyChar`, nullary and needing only a `Stream`
            // dictionary — then resolves to no instance and is emitted with
            // its dictionary MISSING, silently and with no unresolved-dictionary
            // warning; consumers read that undicted closure's header as the
            // parser's own. Spelling the same signature `[Char]` was the
            // difference between a working parser and a crash.
            //
            // The expansion happens HERE, on the type handed to instance
            // resolution, rather than on the parameter's recorded type: giving
            // codegen the expanded form makes it infer a different width for
            // Char and emit `icmp eq i32 %to_char, i64 32`.
            let ty = ctx.expand_type_aliases(&ctx.lookup_type(def_ref.def_id));
            let allow_concrete = std::env::var("BHC_NO_CONCVAR").is_err();
            match &ty {
                Ty::Con(_) => Some(ty),
                t if allow_concrete && is_fully_concrete_ty(t) => Some(ty),
                Ty::Error => {
                    // Core IR params often have ty: Error in type_schemes.
                    // Check the Core Var's type as a fallback (populated from
                    // the function's type signature in compile_equations).
                    let from_var = if let Some(var) = ctx.lookup_var(def_ref.def_id) {
                        let vty = ctx.expand_type_aliases(&var.ty);
                        match &vty {
                            Ty::Con(_) => Some(vty),
                            t if allow_concrete && is_fully_concrete_ty(t) => Some(vty),
                            _ => None,
                        }
                    } else {
                        None
                    };
                    from_var.or_else(|| {
                        ctx.pattern_binder_ty(def_ref.def_id)
                            .map(|t| ctx.expand_type_aliases(t))
                    })
                }
                _ => None,
            }
        }
        Expr::Lit(lit, lit_span) => match lit {
            Lit::Int(_) => Some(Ty::Con(TyCon::new(Symbol::intern("Int"), Kind::Star))),
            Lit::Float(_) => Some(Ty::Con(TyCon::new(Symbol::intern("Double"), Kind::Star))),
            Lit::Char(_) => Some(Ty::Con(TyCon::new(Symbol::intern("Char"), Kind::Star))),
            // An OverloadedStrings literal used where `Text` is expected IS a
            // `Text` — `lower_lit_at` packs it on the same hint. Answering
            // `[Char]` here picked `HasChars [Char]` for `literal "hello" ::
            // Doc Text`, and the String instance walked a Text header.
            Lit::String(_) => Some(
                ctx.expected_ty_opt(*lit_span)
                    .filter(ty_head_is_text)
                    .or_else(|| refined_occurrence_ty(ctx, *lit_span).filter(ty_head_is_text))
                    .unwrap_or_else(|| {
                        Ty::List(Box::new(Ty::Con(TyCon::new(
                            Symbol::intern("Char"),
                            Kind::Star,
                        ))))
                    }),
            ),
        },
        // List literal `[a, b, ...]`: infer the element type from the first
        // element, yielding `[elem]`. Enables resolving dictionaries for
        // functions like `f :: C a => [a] -> r` applied to a list literal.
        Expr::List(elems, _) => {
            let elem_ty = try_infer_arg_type(ctx, elems.first()?)?;
            Some(Ty::List(Box::new(elem_ty)))
        }
        Expr::App(f, x, app_span) => {
            // Peel off App layers to find head constructor and collect args:
            // App(App(Con(Pair), x), y) → (Con(Pair), [x, y])
            let mut head = f.as_ref();
            let mut con_args = vec![x.as_ref()];
            while let Expr::App(inner_f, inner_x, _) = head {
                con_args.push(inner_x.as_ref());
                head = inner_f.as_ref();
            }
            con_args.reverse();
            if let Expr::Con(def_ref) = head {
                if let Some(con_info) = ctx.lookup_constructor(def_ref.def_id) {
                    let base = Ty::Con(TyCon::new(con_info.type_name, Kind::Star));
                    // Try to determine the result type using the constructor's type
                    // signature. If the type checker has the constructor's type, use it.
                    let con_ty = ctx.lookup_type(def_ref.def_id);
                    // Typeck's recorded type for this application, when it
                    // is fully concrete.
                    let resolved = ctx
                        .resolved_expr_ty_opt(*app_span)
                        .filter(|ty| !has_type_variables(ty) && !matches!(ty, Ty::Error));
                    if let Some(result_ty) =
                        extract_constructor_result_type(&con_ty, &con_args, ctx)
                    {
                        // The constructor's result with its variables still
                        // open (`Box t` for an imported `Box True`) loses to
                        // the application's resolved type: a dictionary built
                        // at `Box t` had no `Show t` (BHC-BRIEF-0011).
                        if has_type_variables(&result_ty) {
                            if let Some(ty) = resolved {
                                return Some(ty);
                            }
                        }
                        return Some(result_ty);
                    }
                    if let Some(ty) = resolved {
                        return Some(ty);
                    }
                    // A bare head is only the type of a constructor whose type
                    // takes no arguments. For `Many [1] :: Many Int` it bound
                    // `Monoid m` to a kind-mismatched `Many`, which outranked
                    // the occurrence type and dropped the dictionary.
                    let mut res = &con_ty;
                    while let Ty::Fun(_, r) = res {
                        res = r.as_ref();
                    }
                    if matches!(res, Ty::App(..)) {
                        return None;
                    }
                    // Return bare type name. The caller (lower_app) will try
                    // applied-type resolution as a second attempt if this fails.
                    return Some(base);
                }
            }
            None
        }
        _ => None,
    }
}

/// Extract the result type from a constructor's type signature, substituting
/// type variables based on inferred argument types.
///
/// For example, given `MkPair :: a -> a -> Pair a` and args `[Red, Blue]`:
/// 1. Peel Fun layers: `a -> a -> Pair a` → params `[a, a]`, result `Pair a`
/// 2. Infer arg types: `Red :: Color`, `Blue :: Color`
/// 3. Build substitution: `{a -> Color}`
/// 4. Apply to result: `Pair Color` = `App(Con("Pair"), Con("Color"))`
fn extract_constructor_result_type(
    con_ty: &Ty,
    con_args: &[&hir::Expr],
    ctx: &LowerContext,
) -> Option<Ty> {
    // Peel off Fun layers to get parameter types and result type
    let mut param_tys = Vec::new();
    let mut current = con_ty;
    while let Ty::Fun(arg, ret) = current {
        param_tys.push(arg.as_ref().clone());
        current = ret;
    }

    // If the constructor type is Error or we have no params, fall back
    if matches!(current, Ty::Error) || param_tys.is_empty() {
        return None;
    }

    let result_ty = current;

    // Build a substitution by matching param types against inferred arg types
    let mut subst = bhc_types::Subst::new();
    for (param_ty, arg_expr) in param_tys.iter().zip(con_args.iter()) {
        if let Ty::Var(tv) = param_ty {
            if subst.get(tv).is_none() {
                if let Some(arg_ty) = try_infer_arg_type(ctx, arg_expr) {
                    subst.insert(tv, arg_ty);
                }
            }
        }
    }

    // Apply substitution to the result type
    let concrete_result = subst.apply(result_ty);
    // WIP lowering: the branch condition is retained intentionally as a marker
    // for where the "more specific than the original" check will diverge once
    // the fallback path is implemented; both arms currently agree.
    #[allow(clippy::if_same_then_else)]
    if concrete_result != *result_ty || !matches!(result_ty, Ty::App(_, _)) {
        Some(concrete_result)
    } else {
        Some(concrete_result)
    }
}

/// Try to infer an applied type from a constructor application expression.
///
/// For bare constructors like `Red`, returns None (use `try_infer_arg_type`).
/// For applied constructors like `Wrap Green`:
/// - Head: Wrap → type name "Wrapper"
/// - Arg: Green → type Color
/// - Returns: `App(Con("Wrapper"), Con("Color"))`
///
/// This enables resolution of parameterized instance types like
/// `instance Describable a => Describable (Wrapper a)`.
fn try_infer_applied_type(ctx: &LowerContext, expr: &hir::Expr) -> Option<Ty> {
    let Expr::App(_, _, _) = expr else {
        return None;
    };

    let mut head = expr;
    let mut con_args = Vec::new();
    while let Expr::App(f, x, _) = head {
        con_args.push(x.as_ref());
        head = f.as_ref();
    }
    con_args.reverse();

    let def_ref = match head {
        Expr::Con(dr) => dr,
        _ => return None,
    };

    let con_info = ctx.lookup_constructor(def_ref.def_id)?;
    let base = Ty::Con(TyCon::new(con_info.type_name, Kind::Star));

    let mut arg_types = Vec::new();
    for arg in &con_args {
        if let Some(ty) = try_infer_arg_type(ctx, arg) {
            arg_types.push(ty);
        }
    }

    if arg_types.is_empty() {
        return None;
    }

    // Deduplicate: for `Pair a a`, both value args map to the same type param
    let mut unique_types = Vec::new();
    for ty in &arg_types {
        if !unique_types.contains(ty) {
            unique_types.push(ty.clone());
        }
    }

    // Build applied type: App(App(base, ty1), ty2)
    let mut result = base;
    for ty in unique_types {
        result = Ty::App(Box::new(result), Box::new(ty));
    }

    Some(result)
}

/// Peel an application chain to find the head variable and collected arguments.
///
/// Given `App(App(Var(f), a1), a2)`, returns `Some((f_def_ref, [a1, a2]))`.
/// Arguments are returned in application order (inside-out).
fn peel_app_chain(expr: &hir::Expr) -> Option<(&DefRef, Vec<&hir::Expr>)> {
    let mut args = Vec::new();
    let mut current = expr;

    // Walk the App chain collecting arguments
    while let Expr::App(f, x, _) = current {
        args.push(x.as_ref());
        current = f.as_ref();
    }

    // The head must be a Var
    if let Expr::Var(def_ref) = current {
        // Reverse so args are in application order (innermost first)
        args.reverse();
        Some((def_ref, args))
    } else {
        None
    }
}

/// Structurally match a (possibly polymorphic) parameter type against an
/// inferred concrete type, recording type-variable bindings in `subst`.
/// Only the first binding for each variable is kept.
pub(crate) fn match_ty(param: &Ty, concrete: &Ty, subst: &mut bhc_types::Subst) {
    // A type family application (`Rep a x` in `to :: Rep a x -> a`) matches
    // nothing structurally: the occurrence has it reduced to the
    // representation, and descending bound `a` to the inner sum
    // (BHC-BRIEF-0010). The family's argument is read off elsewhere.
    if is_generic_family_app(param) {
        return;
    }
    match (param, concrete) {
        (Ty::Var(tv), c) => {
            // Concrete wins over an earlier var-to-var binding: typeck can
            // record an occurrence whose PARAMETER portion keeps signature
            // variables while its RESULT portion is substituted
            // (`optional`'s occ = `ParsecT s u m Char -> ParsecT [Char] ()
            // m' a'`); first-wins bound `s := s-var` from the parameter side
            // and the concrete `[Char]` from the result side was discarded —
            // the Stream dictionary then failed to resolve. No cloning in the
            // check: this is a hot path (a stray `prev.clone()` here made
            // citeproc-heavy modules ~50x slower to compile).
            let upgrade = match subst.get(tv) {
                None => true,
                Some(prev) => has_type_variables(prev) && !has_type_variables(c),
            };
            if upgrade {
                subst.insert(tv, c.clone());
            }
        }
        (Ty::List(p), Ty::List(c)) => match_ty(p, c, subst),
        (Ty::App(p1, p2), Ty::App(c1, c2)) => {
            match_ty(p1, c1, subst);
            match_ty(p2, c2, subst);
        }
        (Ty::Fun(p1, p2), Ty::Fun(c1, c2)) => {
            match_ty(p1, c1, subst);
            match_ty(p2, c2, subst);
        }
        (Ty::Tuple(ps), Ty::Tuple(cs)) if ps.len() == cs.len() => {
            for (p, c) in ps.iter().zip(cs) {
                match_ty(p, c, subst);
            }
        }
        _ => {}
    }
}

/// For a constrained user *function* (not a class method) applied to `args`,
/// resolve the dictionary argument(s) it expects. The constrained type
/// variables are instantiated by matching the function's declared parameter
/// types against the inferred argument types, then a dictionary is resolved
/// per constraint at those types (concrete instance, or an in-scope dictionary
/// for the deferred/recursive case). Returns the dictionaries in constraint
/// order, or `None` if the head is not user-constrained or any dictionary
/// cannot be resolved (the caller then falls back to plain lowering).
/// A constrained callee's declared parameter types and a substitution that
/// instantiates its type variables from the inferable argument types. Shared by
/// dictionary resolution and by argument lowering, so a constrained *value*
/// argument can have its OWN dictionary applied at the resulting concrete type.
/// The FULLY-CONCRETE result type of an applied expression, computed from
/// the head's scheme with its parameters pinned by the (inferable) argument
/// types. `manyTill p $eta` inside a signed binding pins `s`, `u`, `m` from
/// the params' types and yields `ParsecT [Char] () Identity [Char]` — enough
/// for method dispatch AND operand dictionary resolution. A bare `digit`
/// operand pins nothing (its scheme keeps variables) and stays None, so the
/// validated codegen fast paths keep those cases.
fn concrete_applied_result_ty(ctx: &LowerContext, e: &hir::Expr) -> Option<Ty> {
    let mut head = e;
    let mut args: Vec<&hir::Expr> = Vec::new();
    while let hir::Expr::App(f, a, _) = head {
        args.push(a.as_ref());
        head = f.as_ref();
    }
    if args.is_empty() {
        return None;
    }
    args.reverse();
    let hir::Expr::Var(head_ref) = head else {
        return None;
    };
    let dbg = std::env::var("BHC_DBG_CART").is_ok();
    let Some(sch) = ctx.lookup_scheme(head_ref.def_id) else {
        if dbg {
            eprintln!(
                "[cart] head {:?} ({:?}): NO scheme",
                ctx.lookup_var(head_ref.def_id).map(|v| v.name),
                head_ref.def_id
            );
        }
        return None;
    };
    let scheme_ty = sch.ty.clone();
    if dbg {
        eprintln!(
            "[cart] head {:?}: scheme {:?}",
            ctx.lookup_var(head_ref.def_id).map(|v| v.name),
            scheme_ty
        );
    }
    let mut param_tys = Vec::new();
    let mut cur = &scheme_ty;
    while let Ty::Fun(a, r) = cur {
        param_tys.push(a.as_ref().clone());
        cur = r.as_ref();
    }
    if args.len() > param_tys.len() {
        return None;
    }
    let mut subst = bhc_types::Subst::new();
    for (p, a) in param_tys.iter().zip(args.iter()) {
        if let Some(at) = try_infer_arg_type(ctx, a) {
            match_ty(p, &at, &mut subst);
        }
    }
    let mut result = scheme_ty.clone();
    for _ in 0..args.len() {
        let Ty::Fun(_, r) = result else { return None };
        result = *r;
    }
    let result = subst.apply(&result);
    // The MONAD portion must be concrete — the head constructor and every
    // applied argument except the LAST (the value type: `ParsecT [Char] ()
    // Identity [a]`'s `a` is irrelevant to instance resolution and operand
    // dictionaries).
    fn monad_applied_concrete(t: &Ty) -> bool {
        let Ty::App(f, _last) = t else { return false };
        let mut cur = f.as_ref();
        loop {
            match cur {
                Ty::App(g, a) => {
                    if !is_fully_concrete_ty(a) {
                        return false;
                    }
                    cur = g.as_ref();
                }
                Ty::Con(_) => return true,
                _ => return false,
            }
        }
    }
    let ok = monad_applied_concrete(&result);
    if dbg {
        eprintln!("[cart] result {:?} monad_concrete={}", result, ok);
    }
    ok.then_some(result)
}

/// Apply dictionaries to a reference to a constrained *value* — a binding whose
/// scheme carries constraints but whose instantiated type is not a function, so
/// it is never the head of an application and no argument will ever drive
/// resolution (`f2 :: Mk a => a`, `mkVal :: Tagged m => m Int`).
///
/// Returns `None` — leaving the caller to emit the bare variable, as before —
/// unless the occurrence's recorded type pins every constraint to a fully
/// concrete one *and* every dictionary resolves. Half-applying dictionaries
/// would shift argument slots, which is worse than not applying them.
/// The type this occurrence was inferred at, or the declared one when typeck
/// recorded nothing for the span. Used only to tell a constrained VALUE from a
/// constrained FUNCTION.
fn occurrence_or_scheme_ty(ctx: &LowerContext, def_ref: &DefRef, scheme_ty: &Ty) -> Ty {
    ctx.resolved_expr_ty_opt(def_ref.span)
        .unwrap_or_else(|| scheme_ty.clone())
}

/// `var` (a reference to a constrained binding) carrying the type it is USED
/// at here, not its binder's scheme type.
///
/// `fooM :: Monad n => n Int` used inside `evalStateT` at `StateT WriterState
/// m` kept `n Int`. A clone of the enclosing writer at `m = PandocIO` then
/// substituted `n` with PandocIO's own monad and specialized `fooM` there, so
/// it returned an action of the wrong layer and the writer's state was read
/// out of it.
fn at_occurrence_ty(ctx: &LowerContext, var: &Var, span: Span) -> Var {
    let mut var = var.clone();
    if let Some(occ) = refined_occurrence_ty(ctx, span).filter(|t| !matches!(t, Ty::Error)) {
        var.ty = occ;
    }
    var
}

/// Every dictionary a constrained VALUE needs, from whichever source has it.
///
/// Resolving the whole set at once, and only when the occurrence pins EVERY
/// constraint to a concrete type, was not enough. `anyChar :: (Monad m, Stream s m Char,
/// UpdateSourcePos s Char) => ParsecT s u m Char` used inside a
/// `PandocMonad m =>` binding pins `s` and `u` but leaves `m` a variable, so it
/// gave up — and the per-constraint loop then applied only the `Monad` it could
/// reach through the enclosing superclass and SKIPPED the other two, so the
/// parser was applied to its arguments two slots over.
///
/// Each constraint is resolved at the occurrence-instantiated type, else from a
/// dictionary in scope (directly or as a superclass), else filled with a null
/// placeholder. One argument per constraint, always: a missing slot does not
/// leave the value unsaturated, it shifts everything after it.
fn lower_constrained_value_all_dicts(
    ctx: &mut LowerContext,
    def_ref: &DefRef,
    scheme_ty: &Ty,
    constraints: &[Constraint],
) -> Option<core::Expr> {
    let occ_ty = refined_occurrence_ty(ctx, def_ref.span)?;
    let mut subst = bhc_types::Subst::new();
    match_ty(scheme_ty, &occ_ty, &mut subst);
    // A function instantiation means this is a constrained *function*; those
    // resolve at the application site, which builds its own head var — when
    // there is one. Under the closure IO model a function passed as an
    // argument (`flip evalStateT def`, with the transformers library's
    // `evalStateT :: Monad m => …`) is a value and is resolved here.
    // So, in either model, is one whose every constraint is a monad witness
    // (`task :: MonadPlus m => …` in `mapM task xs` at `Maybe`): nothing at
    // the use site supplies it later.
    let only_monad_witnesses = constraints.iter().all(|c| {
        matches!(
            c.class.as_str(),
            "Functor" | "Monad" | "Applicative" | "MonadPlus" | "Alternative"
        )
    });
    if matches!(subst.apply(scheme_ty), Ty::Fun(..))
        && (!(io_closure_mode() || only_monad_witnesses)
            || ctx.app_head_spans.contains(&def_ref.span))
    {
        return None;
    }
    let var = ctx.lookup_var(def_ref.def_id).cloned()?;
    let var = at_occurrence_ty(ctx, &var, def_ref.span);
    // First with functional-dependency completion: a constraint argument
    // that appears only in the constraint (`t` in notFollowedBy's
    // `Stream s m t`) is not fixed by the occurrence type, and without it
    // `notFollowedBy . char` passed notFollowedBy with no dictionary.
    if let Some(dicts) = resolve_user_dicts(ctx, constraints, &subst, def_ref.span) {
        return Some(apply_value_dicts(ctx, def_ref, var, constraints, dicts));
    }
    let mut dicts = Vec::with_capacity(constraints.len());
    let mut any_real = false;
    for c in constraints {
        let instantiated = Constraint::new_multi(
            c.class,
            c.args.iter().map(|a| subst.apply(a)).collect(),
            c.span,
        );
        let dict = ctx
            .resolve_dictionary(&instantiated, def_ref.span)
            .or_else(|| ctx.dict_in_scope_or_via_superclass(c.class, def_ref.span));
        if dict.is_some() {
            any_real = true;
        }
        dicts.push(dict.unwrap_or(core::Expr::Lit(
            core::Literal::Int(0),
            Ty::Error,
            def_ref.span,
        )));
    }
    // Nothing was found at all — leave the reference alone rather than burying
    // it under placeholders; the caller's own paths may still do better.
    if !any_real {
        return None;
    }
    let result = apply_value_dicts(ctx, def_ref, var, constraints, dicts);
    Some(result)
}

fn callee_param_tys_and_subst(
    ctx: &mut LowerContext,
    head_ref: &DefRef,
    args: &[&hir::Expr],
) -> Option<(Vec<Ty>, bhc_types::Subst)> {
    let scheme_ty = ctx.lookup_scheme(head_ref.def_id)?.ty.clone();
    let mut param_tys = Vec::new();
    let mut cur = &scheme_ty;
    while let Ty::Fun(a, r) = cur {
        param_tys.push(a.as_ref().clone());
        cur = r.as_ref();
    }
    let mut subst = bhc_types::Subst::new();
    // The occurrence's FIXPOINT-resolved type goes first: it is this
    // instantiation of the scheme with everything typeck learned, while an
    // argument's single-pass type can still hold variables that only look
    // open. `asks fst` with `fst : (t1, t2) -> t1` bound `r := (t1, t2)`,
    // and since `match_ty` never overrides, the occurrence's `r := ([Int],
    // Int)` was lost — `MonadReader r (RWST r …)` then matched no instance
    // and `asks` ran with no dictionary (pandoc's AnnotatedTable crashed).
    let resolved_occ = ctx
        .resolved_expr_ty_opt(head_ref.span)
        .map(|t| crate::context::canonical_list_spelling(&t));
    if let Some(occ_ty) = &resolved_occ {
        match_ty(&scheme_ty, occ_ty, &mut subst);
    }
    for (p, arg) in param_tys.iter().zip(args.iter()) {
        if let Some(at) = try_infer_arg_type(ctx, arg) {
            match_ty(p, &at, &mut subst);
        }
    }
    // Arguments alone may not pin every scheme variable — inside a top-level
    // CAF (`p1 = choice [char 'y', char 'x'] :: Parser Char`) no sibling
    // argument carries the stream type `s`. Typeck recorded this occurrence's
    // instantiated type (concrete via the binding's annotation); match the
    // scheme against it to fill the remaining variables (argument-driven
    // bindings win — `match_ty` never overrides).
    if resolved_occ.is_none() {
        if let Some(occ_ty) = ctx.expr_ty_opt(head_ref.span) {
            match_ty(&scheme_ty, &occ_ty, &mut subst);
        }
    }
    Some((param_tys, subst))
}

/// Whether the type contains an error hole. A hint built from one would bind a
/// constrained variable to nothing and make a leaf *look* resolved.
fn ty_has_error(ty: &Ty) -> bool {
    match ty {
        Ty::Error => true,
        Ty::Var(_) | Ty::Con(_) | Ty::Prim(_) | Ty::Nat(_) | Ty::TyList(_) => false,
        Ty::App(f, a) | Ty::Fun(f, a) => ty_has_error(f) || ty_has_error(a),
        Ty::Tuple(tys) => tys.iter().any(ty_has_error),
        Ty::List(elem) => ty_has_error(elem),
        Ty::Forall(_, body) => ty_has_error(body),
    }
}

/// A compact one-line rendering of a type, for the propagation trace.
pub(crate) fn dbg_ty(ty: &Ty) -> String {
    match ty {
        Ty::Var(v) => format!("t{}", v.id),
        Ty::Con(c) => c.name.as_str().to_string(),
        Ty::Prim(_) => "#".into(),
        Ty::App(f, a) => format!("({} {})", dbg_ty(f), dbg_ty(a)),
        Ty::Fun(a, r) => format!("({} -> {})", dbg_ty(a), dbg_ty(r)),
        Ty::Tuple(ts) => format!("({})", ts.iter().map(dbg_ty).collect::<Vec<_>>().join(",")),
        Ty::List(e) => format!("[{}]", dbg_ty(e)),
        Ty::Forall(_, b) => dbg_ty(b),
        Ty::Error => "ERR".into(),
        Ty::Nat(_) | Ty::TyList(_) => "?".into(),
    }
}

/// How many arrows a type has at its top level: `a -> b -> c` has two.
fn arrow_count(ty: &Ty) -> usize {
    let mut n = 0;
    let mut cur = ty;
    while let Ty::Fun(_, r) = cur {
        n += 1;
        cur = r.as_ref();
    }
    n
}

/// Push a caller's expected type inward, recording it for every sub-expression
/// that shares it, so a constrained value buried under an unconstrained head
/// can still resolve its own dictionary.
///
/// `readWithM (try (id pB)) …` is the shape that needs this: `readWithM`'s
/// parameter names the stream type `Sources`, `try` and `id` pass it straight
/// through, and `pB :: Stream s m Char => …` is the leaf whose dictionary
/// depends on it. Typeck recorded `pB`'s occurrence as a row of bare variables,
/// so without the hint the constraint resolves to nothing and the slot becomes
/// a null placeholder — which is a parser run through its own continuation.
/// The head's type comes from typeck rather than from a scheme, so a BUILTIN
/// head (`maybe`, `id`, `either`) carries the type inward just as a declared
/// one does; this is why pandoc's `orderedListStart` (`try (maybe
/// anyOrderedListMarker … mbstydelim)`) is reached at all.
/// The variable name `BHC_DBG_OCC` asks to trace, read once.
fn occ_dbg_name() -> Option<&'static str> {
    static F: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    F.get_or_init(|| std::env::var("BHC_DBG_OCC").ok())
        .as_deref()
}

/// For a saturated `liftA2 f ma mb` (or `liftM2`), record `f`'s type from the
/// element types of the two actions and of the result.
///
/// `liftA2 :: (a -> b -> c) -> m a -> m b -> m c`, so `a`, `b` and `c` are
/// exactly what the operands and this application carry. Without the hint a
/// class method passed as `f` has only a type variable and is emitted as the
/// builtin — `stub: <> not implemented` the moment the element type is a user
/// type.
fn hint_lift_a2_function_ty(ctx: &mut LowerContext, f: &hir::Expr, x: &hir::Expr, span: Span) {
    // Spine: `((liftA2 fn) ma) x`.
    let hir::Expr::App(inner, mb, _) = f else {
        return;
    };
    let hir::Expr::App(head, fn_arg, _) = inner.as_ref() else {
        return;
    };
    let hir::Expr::Var(dr) = head.as_ref() else {
        return;
    };
    let Some(name) = ctx.lookup_var(dr.def_id).map(|v| v.name) else {
        return;
    };
    if !matches!(name.as_str(), "liftA2" | "liftM2") {
        return;
    }
    // Expanded: the element type reaches instance lookup as whatever synonym
    // the source wrote, and `String` matches no instance — the dictionary came
    // back with an `error "No implementation for method"` in its `<>` slot,
    // while `[Char]` resolves to the list instance.
    let elem = |ctx: &LowerContext, t: Option<Ty>| match t {
        Some(Ty::App(_, e)) => Some(ctx.expand_type_aliases(e.as_ref())),
        _ => None,
    };
    let a = elem(ctx, ctx.resolved_expr_ty_opt(mb.span()));
    let b = elem(ctx, ctx.resolved_expr_ty_opt(x.span()));
    let c = elem(ctx, ctx.resolved_expr_ty_opt(span));
    let (Some(a), Some(b), Some(c)) = (a, b, c) else {
        return;
    };
    if has_type_variables(&a) || has_type_variables(&b) || has_type_variables(&c) {
        return;
    }
    let want = Ty::Fun(Box::new(a), Box::new(Ty::Fun(Box::new(b), Box::new(c))));
    propagate_expected_ty(ctx, fn_arg, &want, 0);
}

/// Under the closure IO model, the monad a monad-family method application
/// runs in as typeck recorded it on the application itself, when that names a
/// concrete constructor: `runF (do { Pandoc _ bs <- B.doc <$> blocks; … })`
/// inside a parser's do-block binds in `Future ParserState`, while the monad
/// context stack still holds the enclosing `ParsecT`.
fn own_concrete_monad(ctx: &LowerContext, span: Span) -> Option<Ty> {
    if !io_closure_mode() {
        return None;
    }
    let Some(Ty::App(monad, _)) = ctx.resolved_expr_ty_opt(span) else {
        return None;
    };
    has_concrete_head(&monad).then_some(*monad)
}

/// Under the closure IO model (spec/BHC-BRIEF-0005), a `>>=`/`>>` that every
/// dispatch path left as the builtin, at a monad typeck did not pin to a
/// constructor, binds in the `Monad` dictionary in scope (directly or through a
/// superclass). The builtin is IO's bind there, which is wrong for any other
/// monad: parsec's `tokenPrimEx` binds `uncons input` inside the rank-N
/// `ParsecT` field, where nothing recorded its monad, and with only the
/// `Stream s m t` dictionary in scope the builtin ran an `Identity` action as
/// IO and every token parser failed.
fn bind_via_scope_monad(ctx: &mut LowerContext, head: &hir::Expr, e: core::Expr) -> core::Expr {
    if !io_closure_mode() {
        return e;
    }
    let Expr::Var(dr) = head else {
        return e;
    };
    // Peel the (two) applications down to the head Core variable.
    let core::Expr::App(f1, b, sp1) = e else {
        return e;
    };
    let core::Expr::App(f0, a, sp0) = *f1 else {
        return core::Expr::App(f1, b, sp1);
    };
    let is_builtin_bind = matches!(f0.as_ref(), core::Expr::Var(v, _)
        if matches!(v.name.as_str(), ">>=" | ">>"));
    let pinned = refined_occurrence_ty(ctx, dr.span)
        .as_ref()
        .and_then(monad_head_of_method_occurrence)
        .is_some_and(|h| !matches!(h, Ty::Var(_)));
    let method = match f0.as_ref() {
        core::Expr::Var(v, _) if is_builtin_bind && !pinned => Some(v.name),
        _ => None,
    };
    let selected = method.and_then(|m| {
        ctx.allow_multi_param_hop = true;
        let sel = ctx.select_method_via_superclass(Symbol::intern("Monad"), m, dr.span);
        ctx.allow_multi_param_hop = false;
        sel
    });
    let head_expr = selected.unwrap_or(*f0);
    core::Expr::App(
        Box::new(core::Expr::App(Box::new(head_expr), a, sp0)),
        b,
        sp1,
    )
}

/// Whether `BHC_DBG_DISPATCH` tracing is on, read once.
/// Dictionaries for a constrained function used as a whole instance-method
/// body — `fileExists = IO.fileExists` in pandoc's `instance PandocMonad
/// PandocIO`, where `IO.fileExists :: (PandocMonad m, MonadIO m) => …`.
///
/// Such a body is eta-expanded only after it is lowered, so it never becomes
/// the head of an application and the usual "defer to the application"
/// path left it with no dictionaries: the instance method called its
/// implementation one argument short. The instance fixes the class
/// variable, so every constraint can be resolved here. `None` unless the
/// reference is an instance alias and all its dictionaries resolve.
fn instance_alias_dicts(
    ctx: &mut LowerContext,
    def_ref: &DefRef,
    base_expr: core::Expr,
    constraints: &[Constraint],
) -> Option<core::Expr> {
    if !ctx.is_instance_alias(def_ref.span) {
        return None;
    }
    let inst_class = ctx.current_instance_class()?;
    let inst_ty = ctx.current_instance_type().cloned()?;
    let mut subst = bhc_types::Subst::new();
    for c in constraints.iter().filter(|c| c.class == inst_class) {
        for a in &c.args {
            if let Ty::Var(v) = a {
                subst.insert(v, inst_ty.clone());
            }
        }
    }
    // An implementation constrained only by OTHER classes (`label ::
    // MonadIO m => String -> m String` for `instance Store App`) is pinned by
    // the method's own type at the instance (`String -> App String`).
    if let Some(alias_ty) = ctx.instance_alias_ty(def_ref.span).cloned() {
        if let Some(scheme) = ctx.lookup_scheme(def_ref.def_id) {
            let scheme_ty = ctx.expand_type_aliases(&scheme.ty);
            match_ty(&scheme_ty, &ctx.expand_type_aliases(&alias_ty), &mut subst);
        }
    }
    if subst.is_empty() {
        return None;
    }
    // When `lower_var` found no ground instance-level type for the alias,
    // carry the scheme instantiated at the instance instead: the
    // monomorphizer specializes the implementation from it.
    let mut base_expr = base_expr;
    if let core::Expr::Var(v, _) = &mut base_expr {
        if matches!(v.ty, Ty::Error) || has_type_variables(&v.ty) {
            if let Some(scheme) = ctx.lookup_scheme(def_ref.def_id) {
                v.ty = subst.apply(&scheme.ty);
            }
        }
    }
    let mut result = base_expr;
    for c in constraints {
        let at_inst = Constraint::new_multi(
            c.class,
            c.args.iter().map(|a| subst.apply(a)).collect(),
            c.span,
        );
        let dict = ctx.resolve_dictionary(&at_inst, def_ref.span)?;
        result = core::Expr::App(Box::new(result), Box::new(dict), def_ref.span);
    }
    Some(result)
}

/// The `IO` head of a monad-family occurrence's own recorded type (`IO b` for
/// `a >> b`, after stripping the arrows of a partial application), or `None`
/// when typeck recorded anything else.
fn io_occurrence_head(ctx: &LowerContext, span: Span) -> Option<Ty> {
    let ty = ctx.resolved_expr_ty_opt(span)?;
    let mut cur = &ty;
    while let Ty::Fun(_, r) = cur {
        cur = r.as_ref();
    }
    match cur {
        Ty::App(head, _) if matches!(head.as_ref(), Ty::Con(c) if c.name.as_str() == "IO") => {
            Some(head.as_ref().clone())
        }
        _ => None,
    }
}

pub(crate) fn dispatch_dbg() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| std::env::var_os("BHC_DBG_DISPATCH").is_some())
}

fn prop_dbg() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| std::env::var_os("BHC_DBG_PROP").is_some())
}

pub(crate) fn propagate_expected_ty(
    ctx: &mut LowerContext,
    expr: &hir::Expr,
    expected: &Ty,
    depth: u32,
) {
    if prop_dbg() {
        let kind = match expr {
            Expr::Var(dr) => format!(
                "Var {:?}",
                ctx.lookup_var(dr.def_id)
                    .map(|v| v.name.as_str().to_string())
            ),
            Expr::App(..) => "App".into(),
            Expr::Lam(..) => "Lam".into(),
            Expr::Let(..) => "Let".into(),
            Expr::Case(..) => "Case".into(),
            other => format!("{:?}", std::mem::discriminant(other)),
        };
        eprintln!(
            "{}PROP {} <- {}",
            "  ".repeat(depth as usize),
            kind,
            crate::expr::dbg_ty(expected)
        );
    }
    // The walk is bounded: a deeply nested spine gains nothing from more
    // levels, and the hint only ever refines what typeck already recorded.
    if depth > 6 || matches!(expected, Ty::Error) {
        return;
    }
    // An error inside the type (`STM ERR`, an argument position typeck left
    // unsolved) says nothing about that part, but the rest still holds: the
    // monad of `atomically`'s argument is STM whatever it carries. Refusing
    // the whole type left `return` deep in a `do` block at IO (#175).
    let erased;
    let expected = if ty_has_error(expected) {
        erased = erase_error_parts(expected);
        &erased
    } else {
        expected
    };
    match expr {
        Expr::Var(def_ref) => {
            ctx.record_expected_ty(def_ref.span, expected.clone());
        }
        // A literal's own type is erased by Core (`lower_lit` records
        // `Ty::Error`), so an OverloadedStrings string literal used where a
        // `Text` is expected — a constructor field, a function argument —
        // needs the caller's expected type to know it must pack. Only
        // `lower_lit_at` reads this back (via `refined_occurrence_ty`), and it
        // acts on string literals alone, so recording it for every literal is
        // inert everywhere else.
        Expr::Lit(_, span) => {
            ctx.record_expected_ty(*span, expected.clone());
        }
        Expr::Ann(inner, _, _) | Expr::TypeApp(inner, _, _) => {
            propagate_expected_ty(ctx, inner, expected, depth + 1);
        }
        // `["a", "b"]` where `[Text]` is expected: each element is a `Text`.
        Expr::List(elems, _) => {
            if let Ty::List(elem_ty) = expected {
                for e in elems {
                    propagate_expected_ty(ctx, e, elem_ty, depth + 1);
                }
            }
        }
        Expr::Tuple(elems, _) => {
            if let Ty::Tuple(elem_tys) = expected {
                if elem_tys.len() == elems.len() {
                    for (e, t) in elems.iter().zip(elem_tys) {
                        propagate_expected_ty(ctx, e, t, depth + 1);
                    }
                }
            }
        }
        Expr::If(_, then_e, else_e, _) => {
            propagate_expected_ty(ctx, then_e, expected, depth + 1);
            propagate_expected_ty(ctx, else_e, expected, depth + 1);
        }
        Expr::Let(_, body, _) => {
            propagate_expected_ty(ctx, body, expected, depth + 1);
        }
        Expr::Case(_, alts, _) => {
            for alt in alts {
                propagate_expected_ty(ctx, &alt.rhs, expected, depth + 1);
            }
        }
        Expr::Lam(pats, body, _) => {
            let mut result = expected;
            for _ in 0..pats.len() {
                let Ty::Fun(_, ret) = result else { return };
                result = ret.as_ref();
            }
            let result = result.clone();
            propagate_expected_ty(ctx, body, &result, depth + 1);
        }
        Expr::App(..) => {
            let mut head: &hir::Expr = expr;
            let mut args: Vec<&hir::Expr> = Vec::new();
            while let Expr::App(f, a, _) = head {
                args.push(a.as_ref());
                head = f.as_ref();
            }
            args.reverse();
            while let Expr::TypeApp(inner, _, _) | Expr::Ann(inner, _, _) = head {
                head = inner.as_ref();
            }
            // A monadic operator's own type does not carry the hint: typeck
            // records `>>=` at its occurrence as `(a -> m b) -> m b` — one
            // arrow for two arguments — so the spine walk below bails and the
            // whole right-hand side of every `do` block loses the stream type.
            // The shape is known instead: both operands live in the SAME
            // monad as the result, differing only in the value they carry.
            if let Expr::Var(dr) = head {
                let name = ctx.lookup_var(dr.def_id).map(|v| v.name);
                if let Some(operand_tys) =
                    name.and_then(|n| monadic_operand_tys(n.as_str(), expected, args.len()))
                {
                    for (want, a) in operand_tys.iter().zip(args.iter()) {
                        if let Some(want) = want {
                            propagate_expected_ty(ctx, a, want, depth + 1);
                        }
                    }
                    return;
                }
            }
            // `f $ x` IS `f x` for this purpose. Peeling `$`'s own scheme
            // stops at its result variable and carries nothing inward, and
            // pandoc writes every one of these parsers as `try $ do …`.
            if let Expr::Var(dr) = head {
                if ctx
                    .lookup_var(dr.def_id)
                    .is_some_and(|v| v.name.as_str() == "$")
                    && args.len() >= 2
                {
                    let rebuilt_head = args[0];
                    let rest: Vec<&hir::Expr> = args[1..].to_vec();
                    propagate_spine(ctx, rebuilt_head, &rest, expected, depth);
                    return;
                }
            }
            propagate_spine(ctx, head, &args, expected, depth);
        }
        _ => {}
    }
}

/// `ty` with each error part replaced by an unknown type variable, from the
/// range `monadic_operand_tys` uses for "some type" (never one typeck or
/// lowering allocates).
fn erase_error_parts(ty: &Ty) -> Ty {
    match ty {
        Ty::Error => Ty::Var(bhc_types::TyVar::new_star(0xFFE0_0010)),
        Ty::App(f, a) => Ty::App(
            Box::new(erase_error_parts(f)),
            Box::new(erase_error_parts(a)),
        ),
        Ty::Fun(a, r) => Ty::Fun(
            Box::new(erase_error_parts(a)),
            Box::new(erase_error_parts(r)),
        ),
        Ty::List(e) => Ty::List(Box::new(erase_error_parts(e))),
        Ty::Tuple(ts) => Ty::Tuple(ts.iter().map(erase_error_parts).collect()),
        Ty::Forall(vs, body) => Ty::Forall(vs.clone(), Box::new(erase_error_parts(body))),
        other => other.clone(),
    }
}

/// The expected type of each operand of a monadic/applicative operator, given
/// the expected type of the whole application. `None` for an operand whose type
/// this says nothing about.
///
/// The monad is whatever `expected` is applied to — `ParsecT Sources ParserState
/// m` for `ParsecT Sources ParserState m Int` — and the carried value is left
/// unknown, which is all a nested parser needs to resolve its `Stream`
/// dictionary.
fn monadic_operand_tys(name: &str, expected: &Ty, nargs: usize) -> Option<Vec<Option<Ty>>> {
    if nargs != 2 {
        return None;
    }
    let Ty::App(monad, _) = expected else {
        return None;
    };
    // A stand-in for "some value type" — deliberately outside the ranges
    // typeck and lowering allocate from, so it can never capture a real one.
    let unknown = Ty::Var(bhc_types::TyVar::new_star(0xFFE0_0000));
    let in_monad = Ty::App(monad.clone(), Box::new(unknown));
    let whole = Some(expected.clone());
    let operand = Some(in_monad);
    let continuation = Some(Ty::Fun(
        Box::new(Ty::Var(bhc_types::TyVar::new_star(0xFFE0_0001))),
        Box::new(expected.clone()),
    ));
    match name {
        // Both operands are actions; the result is the second one's.
        ">>" | "*>" => Some(vec![operand, whole]),
        // The first operand's action IS the result; the second is discarded.
        "<*" => Some(vec![whole, operand]),
        // `p >>= k`: `p` is an action, `k` returns the result. Without a type
        // for `k`, the rest of every `do` block after its first bind — a
        // lambda — lost the stream type, and a parser there (`many anyChar`
        // after `_ <- lift …`) ran with null `Stream` dictionaries.
        ">>=" => Some(vec![operand, continuation]),
        "=<<" => Some(vec![continuation, operand]),
        // Both branches have the whole type.
        "<|>" | "mplus" => Some(vec![whole.clone(), whole]),
        // `f <$> p` / `mf <*> p`: only the right operand is an action here.
        "<$>" | "fmap" | "<*>" => Some(vec![None, operand]),
        _ => None,
    }
}

/// The application-spine half of [`propagate_expected_ty`]: solve the head's
/// type variables from the expected result type (and from whatever the sibling
/// arguments already pin), then push each instantiated parameter type into the
/// matching argument.
fn propagate_spine(
    ctx: &mut LowerContext,
    head: &hir::Expr,
    args: &[&hir::Expr],
    expected: &Ty,
    depth: u32,
) {
    let mut head = head;
    while let Expr::TypeApp(inner, _, _) | Expr::Ann(inner, _, _) = head {
        head = inner.as_ref();
    }
    // The head's DECLARED type, else its instantiated one. The
    // declared type is preferred because typeck can record an
    // occurrence whose result is still an unsolved variable — `try`
    // arrives as `ParsecT ?s ?u ?m Int -> ?r`, and matching `?r`
    // against the expected type binds nothing the parameter shares.
    // The occurrence is the fallback that carries the hint through a
    // BUILTIN head (`id`, `maybe`, `either`), which has no scheme.
    let declared = match head {
        Expr::Var(dr) => ctx.lookup_scheme(dr.def_id).map(|sc| sc.ty.clone()),
        // A constructor's declared type is polymorphic where its occurrence
        // may not be: typeck records `Just "US"`'s `Just` at the literal's
        // default, `[Char] -> Maybe [Char]`, which would push `[Char]` into
        // a field that wants `Maybe Text`.
        Expr::Con(_) => ctx
            .resolved_expr_ty_opt(head.span())
            .filter(|t| arrow_count(t) >= args.len())
            .map(|t| generalize_constructor_ty(&t)),
        _ => None,
    };
    let head_ty = declared
        .filter(|t| arrow_count(t) >= args.len())
        .or_else(|| ctx.resolved_expr_ty_opt(head.span()));
    if prop_dbg() {
        let hn = match head {
            Expr::Var(dr) | Expr::Con(dr) => format!(
                "{:?}",
                ctx.lookup_var(dr.def_id)
                    .map(|v| v.name.as_str().to_string())
            ),
            o => format!("{:?}", std::mem::discriminant(o)),
        };
        eprintln!(
            "{}SPINE head={} nargs={} ty={}",
            "  ".repeat(depth as usize),
            hn,
            args.len(),
            head_ty.as_ref().map_or("NONE".to_string(), dbg_ty)
        );
    }
    let Some(head_ty) = head_ty else {
        return;
    };
    let mut param_tys: Vec<Ty> = Vec::new();
    let mut cur = &head_ty;
    for _ in 0..args.len() {
        let Ty::Fun(a, r) = cur else { return };
        param_tys.push(a.as_ref().clone());
        cur = r.as_ref();
    }
    let mut subst = bhc_types::Subst::new();
    match_ty(cur, expected, &mut subst);
    // Sibling arguments pin what the result type leaves open.
    for (pty, a) in param_tys.iter().zip(args.iter()) {
        if let Some(at) = try_infer_arg_type(ctx, a) {
            match_ty(pty, &at, &mut subst);
        }
    }
    for (pty, a) in param_tys.iter().zip(args.iter()) {
        let inner = subst.apply(pty);
        propagate_expected_ty(ctx, a, &inner, depth + 1);
    }
    // The head's own instantiated type, so a CLASS METHOD at this position
    // knows which monad it is being used at even where typeck recorded only a
    // variable — the whole body of an instance method is such a place.
    if let Expr::Var(dr) = head {
        let instantiated = subst.apply(&head_ty);
        if !ty_has_error(&instantiated) {
            ctx.record_expected_ty(dr.span, instantiated);
        }
    }
}

/// A constructor occurrence's type with each argument of its RESULT type
/// abstracted to a variable everywhere it appears: `[Char] -> Maybe [Char]`
/// becomes `v0 -> Maybe v0`. A data constructor's parameters are exactly its
/// result's arguments, so this recovers the declared polymorphic type from
/// an instantiation — which typeck may have defaulted (an OverloadedStrings
/// literal's `[Char]`) where the caller expects something else.
fn generalize_constructor_ty(ty: &Ty) -> Ty {
    let mut result = ty;
    while let Ty::Fun(_, r) = result {
        result = r.as_ref();
    }
    let mut params: Vec<Ty> = Vec::new();
    match result {
        Ty::List(e) => params.push(e.as_ref().clone()),
        Ty::App(..) => {
            let mut cur = result;
            while let Ty::App(f, a) = cur {
                params.push(a.as_ref().clone());
                cur = f.as_ref();
            }
        }
        _ => return ty.clone(),
    }
    fn replace(t: &Ty, params: &[Ty]) -> Ty {
        if let Some(i) = params.iter().position(|p| p == t) {
            // Outside the ranges typeck and lowering allocate from.
            return Ty::Var(bhc_types::TyVar::new_star(0xFFE1_0000 + i as u32));
        }
        match t {
            Ty::Fun(a, b) => Ty::Fun(Box::new(replace(a, params)), Box::new(replace(b, params))),
            Ty::App(f, a) => Ty::App(Box::new(replace(f, params)), Box::new(replace(a, params))),
            Ty::List(e) => Ty::List(Box::new(replace(e, params))),
            Ty::Tuple(es) => Ty::Tuple(es.iter().map(|e| replace(e, params)).collect()),
            other => other.clone(),
        }
    }
    replace(ty, &params)
}

/// The type of the occurrence at `span`, refined by any expected type a caller
/// pushed inward. The recorded type keeps its structure — the hint only
/// substitutes its variables — so a hint that is *less* informative than what
/// typeck inferred cannot lose anything.
fn refined_occurrence_ty(ctx: &LowerContext, span: Span) -> Option<Ty> {
    let recorded = ctx.resolved_expr_ty_opt(span);
    let Some(hint) = ctx.expected_ty_opt(span) else {
        return recorded;
    };
    let Some(recorded) = recorded else {
        return Some(hint);
    };
    let mut subst = bhc_types::Subst::new();
    match_ty(&recorded, &hint, &mut subst);
    Some(subst.apply(&recorded))
}

/// The positions of a multi-parameter constraint that select an instance for
/// functional-dependency completion: the ground ones, and — when another
/// position is a bare variable waiting to be determined — those with a
/// concrete head, their inner variables treated as rigid. Inside a function
/// generic in its state `u`, `MonadState ?s (StateT u Identity)` matches
/// `instance MonadState s (StateT s m)` through its `StateT` position and
/// fixes `?s = u`; with ground positions only, `modify` there was left with no
/// dictionary.
fn fundep_match_positions(inst_types: &[Ty], args: &[Ty]) -> (Vec<Ty>, Vec<Ty>) {
    let has_bare_var = args.iter().any(|a| matches!(a, Ty::Var(_)));
    let mut pat = Vec::new();
    let mut tgt = Vec::new();
    for (it, a) in inst_types.iter().zip(args) {
        let headed = has_bare_var && !matches!(a, Ty::Var(_)) && has_concrete_head(a);
        if !has_type_variables(a) || headed {
            pat.push(it.clone());
            tgt.push(a.clone());
        }
    }
    (pat, tgt)
}

/// Whether completion determined a bare-variable position: the instance's own
/// type there (`inst_ty`) was bound by the match to something else (`filled`).
fn determined_by_match(ours: &Ty, filled: &Ty, inst_ty: &Ty) -> bool {
    matches!(ours, Ty::Var(_)) && filled != inst_ty && filled != ours
}

/// Lower a value argument, applying its dictionaries when it is a constrained
/// function/value used at a known concrete type — e.g. a parser
/// `digit :: Stream s Identity t => Parsec s u Char` passed to `parse`, whose
/// `Stream` dictionary must be supplied so it is a usable ParsecT rather than a
/// `\$d -> ParsecT …` function (whose newtype field, read as a function
/// pointer, would be garbage). Falls back to plain lowering otherwise.
fn lower_value_arg(
    ctx: &mut LowerContext,
    arg: &hir::Expr,
    expected_ty: Option<&Ty>,
) -> LowerResult<core::Expr> {
    if let Some(exp) = expected_ty {
        // Record what this position expects for every sub-expression that
        // shares the type, so a constrained value under an unconstrained head
        // can resolve its own dictionary. See `propagate_expected_ty`.
        propagate_expected_ty(ctx, arg, exp, 0);
        // Even if the expected type still has variables (e.g. a parser's result
        // type `a`, fixed by context rather than by arguments), attempt dict
        // application: `lower_constrained_fn_value` only requires the
        // *constraint's* own type arguments to be concrete, and returns None
        // otherwise so we fall back to plain lowering.
        if is_constrained_fn_value(ctx, arg) {
            if let Some(e) = lower_constrained_fn_value(ctx, arg, exp) {
                return Ok(e);
            }
        }
        // Application-form constrained value: a parser combinator with its own
        // constraint, partially applied — `char 'a'`, `many1 digit`. The
        // dictionaries must precede the value arguments, so this cannot be left
        // to plain lowering (which would shift every argument by one).
        if let Some(e) = lower_constrained_fn_app(ctx, arg, exp)? {
            return Ok(e);
        }
        // A LIST literal of parsers — `choice [char 'a', digit]` expects
        // `[ParsecT s u m a]`. Each element is itself a value at the list's
        // element type and may be a constrained parser needing its dictionary;
        // plain `lower_list` would leave every element an undicted arity-0
        // value. Rebuild the cons spine with elements lowered as value args.
        if let (hir::Expr::List(elems, list_span), Ty::List(elem_ty)) = (arg, exp) {
            let nil_var = Var {
                name: Symbol::intern("[]"),
                id: VarId::new(0),
                ty: Ty::Error,
                checked_ty: Ty::Error,
            };
            let cons_var = Var {
                name: Symbol::intern(":"),
                id: VarId::new(0),
                ty: Ty::Error,
                checked_ty: Ty::Error,
            };
            let mut result = core::Expr::Var(nil_var, *list_span);
            for elem in elems.iter().rev() {
                let elem_core = lower_value_arg(ctx, elem, Some(elem_ty.as_ref()))?;
                let cons_app = core::Expr::App(
                    Box::new(core::Expr::Var(cons_var.clone(), *list_span)),
                    Box::new(elem_core),
                    *list_span,
                );
                result = core::Expr::App(Box::new(cons_app), Box::new(result), *list_span);
            }
            return Ok(result);
        }
    }
    lower_expr(ctx, arg)
}

/// `liftM`/`liftA` are the `Monad`/`Applicative`-constrained spellings of
/// `fmap` (`liftM f m = fmap f m` for any lawful monad; likewise `liftA`). bhc
/// has no per-instance `liftM`/`liftA` method, so route them through the
/// `Functor` `fmap` instance for dispatch. This lets `liftM Just p` on a user
/// monad like `ParsecT` resolve to `$instance_fmap_ParsecT` (`parsecMap`)
/// instead of falling through to the `stub: liftM` codegen path. Returns the
/// unchanged name for everything else.
/// Strip a module-alias qualifier from a builtin container's head
/// constructor: `Set.Set Extension` (under `import qualified Data.Set as
/// Set`) becomes `Set Extension`, matching the builtin Semigroup/Monoid
/// instance heads registered under the bare names. Only the head con of a
/// `Set`/`Map` spelling is rewritten; every other type is returned as-is.
fn strip_container_qualifier(ty: &Ty) -> Ty {
    fn canon_con(tc: &bhc_types::TyCon) -> Option<bhc_types::TyCon> {
        let name = tc.name.as_str();
        let last = name.rsplit('.').next()?;
        if last != name && matches!(last, "Set" | "Map") {
            Some(bhc_types::TyCon::new(Symbol::intern(last), tc.kind.clone()))
        } else {
            None
        }
    }
    match ty {
        Ty::Con(tc) => canon_con(tc).map_or_else(|| ty.clone(), Ty::Con),
        Ty::App(f, a) => match strip_container_qualifier(f) {
            new_f if &new_f != f.as_ref() => Ty::App(Box::new(new_f), a.clone()),
            _ => ty.clone(),
        },
        _ => ty.clone(),
    }
}

fn canonical_functor_method(name: Symbol) -> Symbol {
    match name.as_str() {
        // `<$>` IS `fmap` — without this it is not recognized as a class
        // method here, and `g <$> getState` in a class-default body compiled
        // to DIRECT application of `g` to the parser value (pandoc's
        // `getOption` crash).
        "liftM" | "liftA" | "<$>" => Symbol::intern("fmap"),
        _ => name,
    }
}

/// The name under which a class's tables list the imported method `name`,
/// whose Core name carries its module (`Cl.maximum`, where the class shares
/// the name with a builtin). `None` when the reference is no method of a
/// class the program declares: its own scheme must carry that class.
fn imported_method_name(ctx: &LowerContext, def_id: DefId, name: Symbol) -> Option<Symbol> {
    if ctx.class_method_of_def(def_id, name).is_some() {
        return None;
    }
    let (_, bare) = name.as_str().rsplit_once('.')?;
    if bare.is_empty() {
        return None;
    }
    let bare = Symbol::intern(bare);
    let class = ctx.class_method_of_def(def_id, bare)?;
    let constrained = ctx
        .lookup_scheme(def_id)
        .is_some_and(|s| s.constraints.iter().any(|c| c.class == class));
    (constrained && ctx.is_user_class(class)).then_some(bare)
}

/// Monads codegen implements itself: the IO and transformer fast paths, plus
/// the value monads whose `pure` is a constructor (`Just`, `Right`, `[x]`).
/// No instance is registered for these, so dispatch must not look for one —
/// and must not fall through to some other monad either.
fn monad_handled_by_codegen(ty: &Ty) -> bool {
    if LowerContext::is_builtin_monad_type(ty) || matches!(ty, Ty::List(_)) {
        return true;
    }
    let head = match ty {
        Ty::App(f, _) => f.as_ref(),
        other => other,
    };
    matches!(head, Ty::Con(c) if matches!(c.name.as_str(), "Maybe" | "Either" | "[]" | "List"))
}

/// `<$>`/`fmap` and their monad/applicative spellings (`liftM`/`liftA`, already
/// canonicalized to `fmap`) take a plain function as the first operand and a
/// monadic value as the *last* operand. Only the last operand needs its
/// dictionary forced — see `lower_monad_operand`.
fn is_fmap_like_method(name: Symbol) -> bool {
    matches!(name.as_str(), "<$>" | "fmap" | "<$")
}

/// Class methods whose FIRST operand is a plain function or value, with the
/// class parameter carried by every operand after it.
///
/// Dispatch infers the instance type from the operands, first one that answers
/// wins — which is right for `runEval e s` and wrong for exactly this family:
/// `two <$> letter` would resolve `Functor` at `Char -> Char -> String`.
/// Names here are the canonical spellings (`<$>`/`liftM`/`liftA` arrive as
/// `fmap`; see [`canonical_functor_method`]).
fn method_first_operand_is_plain(name: Symbol) -> bool {
    if std::env::var("BHC_NO_PLAINFIRST").is_ok() {
        return false;
    }
    is_fmap_like_method(name)
        || matches!(
            name.as_str(),
            "return"
                | "pure"
                | "=<<"
                | "liftA2"
                | "liftM2"
                | "traverse"
                | "traverse_"
                | "mapM"
                | "mapM_"
                | "foldMap"
        )
}

/// Lower an operand of a monadic bind (`>>=`/`>>`) whose monad `m` is the
/// concrete type `monad_ty` (kind `* -> *`). A constrained parser used as such
/// an operand — the `digit` in `digit >>= f` — needs its own dictionary applied
/// at the concrete stream type, exactly as an ordinary value argument does; the
/// monad-method dispatch otherwise lowers it bare, so the parser reaches
/// `parserBind` as a `\$d -> ParsecT` function and is mis-run (the `runP` crash
/// again). The operand's expected type is `monad_ty` applied to an unknown
/// result — enough to pin the stream type in the operand's own constraint
/// without needing its context-determined result type. A continuation lambda or
/// an already-concrete operand ignores the expected type and lowers normally.
fn lower_monad_operand(
    ctx: &mut LowerContext,
    arg: &hir::Expr,
    monad_ty: &Ty,
    _span: Span,
) -> LowerResult<core::Expr> {
    // The dispatched monad type can still carry variables — inside a local
    // (`let`/`where`) binding the operands are bare (`anyChar`) and pin
    // nothing, so it arrives as `ParsecT ?s ?u ?m`. Typing the operand against
    // that pins none of `s`/`u`/`m`, leaving the operand's own constraint
    // (`Stream ?s ?m Char`) unresolvable and the value emitted still awaiting
    // its dictionary. The enclosing binding's signature does determine them:
    // match against its result monad and substitute. Dispatch itself is left
    // alone — only the operand's expected type improves.
    let mut monad = monad_ty.clone();
    if has_type_variables(&monad) {
        if let Some(sig) = ctx.current_binding_sig().cloned() {
            let mut result = &sig;
            while let Ty::Fun(_, ret) = result {
                result = ret.as_ref();
            }
            if let Ty::App(sig_monad, _) = result {
                let mut subst = bhc_types::Subst::new();
                match_ty(&monad, sig_monad, &mut subst);
                monad = subst.apply(&monad);
            }
        }
    }
    let expected = Ty::App(Box::new(monad), Box::new(Ty::Error));
    lower_value_arg(ctx, arg, Some(&expected))
}

fn resolve_constrained_fn_dicts(
    ctx: &mut LowerContext,
    head_ref: &DefRef,
    args: &[&hir::Expr],
    span: Span,
) -> Option<Vec<core::Expr>> {
    let (user_constraints, scheme_ty) = {
        let scheme = ctx.lookup_scheme(head_ref.def_id)?;
        let uc: Vec<Constraint> = scheme
            .constraints
            .iter()
            .filter(|c| ctx.constraint_is_dict_passed(c))
            .cloned()
            .collect();
        if uc.is_empty() {
            return None;
        }
        // Synonym-expanded, like the argument types it is matched against:
        // `parse :: Stream s Identity t => Parsec s () a -> …` keeps the
        // 3-argument `Parsec` synonym, and matching that spine against an
        // argument's expanded 4-argument `ParsecT [Char] () Identity [Char]`
        // misaligned it (`s := ()`), so the Stream dictionary went missing
        // and every argument shifted.
        (uc, ctx.expand_type_aliases(&scheme.ty))
    };

    // Declared parameter types (the scheme type carries no dictionaries).
    let mut param_tys = Vec::new();
    let mut cur = &scheme_ty;
    while let Ty::Fun(a, r) = cur {
        param_tys.push(a.as_ref().clone());
        cur = r.as_ref();
    }

    // Instantiate the constrained type variables from the argument types —
    // after the occurrence's fixpoint-resolved type, which knows more than a
    // single-pass argument type (see `callee_param_tys_and_subst`: `asks fst`
    // bound `r` to `fst`'s open `(t1, t2)` and resolved no dictionary).
    let mut subst = bhc_types::Subst::new();
    if let Some(occ_ty) = ctx.resolved_expr_ty_opt(head_ref.span) {
        let occ_ty = crate::context::canonical_list_spelling(&ctx.expand_type_aliases(&occ_ty));
        match_ty(&scheme_ty, &occ_ty, &mut subst);
    }
    // A `Num`-constrained variable the occurrence binds to the enclosing
    // signature's own (rigid) variable stays there: an argument's type does
    // not override it. `sumP :: Num a => [a] -> a; sumP = go 0` with a
    // generalized local `go` had `go`'s variable bound to `a`, then to the
    // literal `0`'s `Int`, and `go` was handed `Int`'s dictionary.
    let pinned: Vec<(bhc_types::TyVar, Ty)> = if crate::dictionary::num_dicts_enabled() {
        user_constraints
            .iter()
            .filter(|c| bhc_types::numeric_class_dict_passed(c.class.as_str()))
            .filter_map(|c| match c.args.first() {
                Some(Ty::Var(x)) => match subst.get(x) {
                    Some(Ty::Var(w))
                        if matches!(
                            ctx.to_signature_vars_pub(&Ty::Var(w.clone())),
                            Ty::Var(s) if s.id != w.id
                        ) =>
                    {
                        Some((x.clone(), Ty::Var(w.clone())))
                    }
                    _ => None,
                },
                _ => None,
            })
            .collect()
    } else {
        Vec::new()
    };
    for (p, arg) in param_tys.iter().zip(args.iter()) {
        if let Some(at) = try_infer_arg_type(ctx, arg) {
            match_ty(p, &at, &mut subst);
        }
    }
    for (x, w) in pinned {
        subst.insert(&x, w);
    }
    // Arguments alone may not pin the constrained variables — inside a
    // top-level CAF (`p1 = choice [char 'y', char 'x'] :: Parser Char`) no
    // sibling argument carries the stream type `s`, so the `Stream s m t`
    // dictionary silently failed to resolve and every argument shifted by
    // one at saturation. Typeck recorded this occurrence's instantiated
    // type; match the scheme against it to fill the remaining variables
    // (argument-driven bindings win — `match_ty` never overrides).
    if let Some(occ_ty) = ctx
        .resolved_expr_ty_opt(head_ref.span)
        .or_else(|| ctx.expr_ty_opt(head_ref.span))
    {
        if std::env::var("BHC_DBG_DICT4").is_ok() {
            eprintln!("DICT4: occ_ty at head span = {occ_ty:?}");
        }
        let occ_ty = ctx.expand_type_aliases(&occ_ty);
        match_ty(&scheme_ty, &occ_ty, &mut subst);

        // The occurrence's recorded type can keep the ENCLOSING SIGNATURE'S
        // instantiation variables unresolved (`optional (char 'z')` inside
        // `poly :: Monad m => ParsecT String () m SourcePos` records
        // `ParsecT s u m (Maybe Char)` — s/u never substituted). Those same
        // variables appear in the signature's result position with their
        // concrete instantiations, so matching the occurrence's RESULT
        // against the signature's RESULT pins them (`s := [Char]`,
        // `u := ()`); `match_ty` binds pattern variables and tolerates the
        // differing final type argument. Without this the Stream dictionary
        // silently failed to resolve and every argument shifted at runtime.
        // Only when the enclosing signature is POLYMORPHIC. This fallback
        // exists to recover the SIGNATURE'S OWN instantiation variables, so a
        // monomorphic signature has nothing for it to recover — the only
        // variables it can bind are call-site-fresh ones, and it binds them to
        // whatever the enclosing binding happens to return. `runReaderT (f ())
        // 0` inside `main :: IO ()` records `f`'s occurrence as `() -> ?573
        // Int`, and matching that result against `IO ()` pinned `?573 := IO`,
        // resolving `Monad m` to the IO dictionary for a ReaderT computation.
        // `return` then compiled to IO's identity and `runReaderT` was handed a
        // bare value to call.
        fn result_of(t: &Ty) -> &Ty {
            match t {
                Ty::Fun(_, r) => result_of(r),
                other => other,
            }
        }
        fn con_head(t: &Ty) -> Option<Symbol> {
            match t {
                Ty::App(f, _) => con_head(f),
                Ty::Con(tc) => Some(tc.name),
                _ => None,
            }
        }
        // A MONOMORPHIC signature is also safe when the occurrence's result
        // already has the signature result's concrete head: `char ']'`
        // inside `where go :: Int -> Parsec String () String` records
        // `ParsecT ?s ?u ?m Char`, and only the signature pins `?s`. The
        // hazard above needs a VARIABLE head (`?573 Int` against `IO ()`).
        let same_concrete_head = |sig: &Ty| {
            let occ_head = con_head(result_of(&occ_ty));
            occ_head.is_some() && occ_head == con_head(&ctx.expand_type_aliases(result_of(sig)))
        };
        if std::env::var("BHC_DBG_DICT4").is_ok() {
            eprintln!("DICT4: binding sig = {:?}", ctx.current_binding_sig());
        }
        if let Some(sig_ty) = ctx
            .current_binding_sig()
            .cloned()
            .filter(|sig| has_type_variables(sig) || same_concrete_head(sig))
        {
            // The stored signature is already synonym-expanded (pandoc's
            // `MarkdownParser m a` = `ParsecT Sources ParserState m a`) —
            // see `lower_value_def`, which expands once per binding.
            // A LOCAL signature (`where go :: Int -> Parsec String () String`)
            // is not expanded on the way in; expand here, or the 3-argument
            // `Parsec` spine misaligns against the 4-argument `ParsecT` one.
            let occ_result = result_of(&occ_ty).clone();
            let sig_result = ctx.expand_type_aliases(result_of(&sig_ty));
            // An expected type pushed onto this application wins over the
            // enclosing signature: under `lift` the call runs in the INNER
            // monad (`lift $ setupTranslations meta` inside `StateT
            // WriterState m`), and the signature would bind its monad to the
            // whole stack — pandoc's `setupTranslations` then got the StateT
            // `PandocMonad` dictionary. `match_ty` never overrides, so
            // matching the hint first keeps the signature from rebinding it.
            // (Propagation records the head's instantiated type on the head.)
            // Often the recorded hint is just the occurrence's own unsolved
            // type (`?m ()` under `when`): matching it binds `?m := ?m`,
            // which would then block the signature. Keep only bindings
            // that say something.
            if let Some(expected) = ctx.expected_ty_opt(head_ref.span) {
                let expected = ctx.expand_type_aliases(&expected);
                let mut hint = bhc_types::Subst::new();
                match_ty(&occ_result, result_of(&expected), &mut hint);
                for v in occ_result.free_vars() {
                    // With dictionary-passed `Num` (BHC-BRIEF-0011), the
                    // enclosing signature's own (rigid) variable under a
                    // `Num` constraint is not instantiated by a hint: `sq x`
                    // in `sumSq :: Num a => [a] -> a` recorded a defaulted
                    // `Int -> Int`, and its `Num a` dictionary was then `Num
                    // Int`'s. Only there: for every class, the hint is what
                    // picks a monad's dictionary under `lift`, and pandoc's
                    // writers got the wrong `StateT` one.
                    let rigid = crate::dictionary::num_dicts_enabled()
                        && user_constraints.iter().any(|c| {
                            // The constraint names the scheme's variable;
                            // the occurrence's own is its image in `subst`.
                            bhc_types::numeric_class_dict_passed(c.class.as_str())
                                && c.args.iter().any(|a| match a {
                                    Ty::Var(x) => {
                                        x.id == v.id
                                            || matches!(
                                                subst.get(x),
                                                Some(Ty::Var(w)) if w.id == v.id
                                            )
                                    }
                                    _ => false,
                                })
                        })
                        && matches!(
                            ctx.to_signature_vars_pub(&Ty::Var(v.clone())),
                            Ty::Var(w) if w.id != v.id
                        );
                    match hint.get(&v) {
                        Some(Ty::Var(w)) if w.id == v.id => {}
                        Some(_) if rigid => {}
                        Some(t) if !subst.contains(&v) => subst.insert(&v, t.clone()),
                        _ => {}
                    }
                }
            }
            // A variable known to be a copy of one of the signature's is that
            // one, wherever it stands: in `pairUp :: (Functor f, Monad m) =>
            // f a -> m b -> m (f (a, b))` an inner `fmap … fa` returns `f
            // (a, b)`, and matched against the signature's `m (…)` it bound
            // `f` to `m`.
            for v in occ_result.free_vars() {
                if let copy @ Ty::Var(_) = ctx.to_signature_vars_pub(&Ty::Var(v.clone())) {
                    if copy != Ty::Var(v.clone()) && !subst.contains(&v) {
                        subst.insert(&v, copy);
                    }
                }
            }
            match_ty(&occ_result, &sig_result, &mut subst);
        }
    } else if std::env::var("BHC_DBG_DICT4").is_ok() {
        eprintln!("DICT4: NO occ ty at head span {:?}", head_ref.span);
    }

    // Resolve one dictionary per constraint at the instantiated types.
    // Fixpoint apply: the signature-result fallback above binds the
    // occurrence's variables (scheme var -> occ var -> concrete is a
    // two-step chain a single-pass apply would leave at the occ var).
    let mut dicts = Vec::with_capacity(user_constraints.len());
    for c in &user_constraints {
        // `String` from a declared signature stays an unexpanded synonym and
        // never matches an instance head shaped `[tok]`; expand it.
        fn expand_string(t: &Ty) -> Ty {
            match t {
                Ty::Con(tc) if tc.name.as_str() == "String" => Ty::List(Box::new(Ty::Con(
                    bhc_types::TyCon::new(Symbol::intern("Char"), bhc_types::Kind::Star),
                ))),
                Ty::App(f, a) => Ty::App(Box::new(expand_string(f)), Box::new(expand_string(a))),
                Ty::List(inner) => Ty::List(Box::new(expand_string(inner))),
                Ty::Fun(a, b) => Ty::Fun(Box::new(expand_string(a)), Box::new(expand_string(b))),
                other => other.clone(),
            }
        }
        // Exactly two applies, not the fixpoint: the chain here is
        // structurally scheme-var -> occurrence-var -> concrete (the
        // signature fallback binds the second hop). `apply_resolved`'s
        // fixpoint re-walked the (sometimes enormous — citeproc) substituted
        // types until stable and made those modules ~50x slower to compile.
        let mut concrete_args: Vec<Ty> = c
            .args
            .iter()
            .map(|t| {
                let once = subst.apply(t);
                expand_string(&subst.apply(&once))
            })
            .collect();
        // Complete functional-dependency-determined arguments. For a
        // multi-parameter class like `Stream s t | s -> t`, matching the
        // function's parameter types only fixes `s` (the argument-carried
        // param); `t` stays a variable. Find the instance whose concrete
        // positions match and read the remaining types from it, so a
        // `Stream S t` constraint becomes the resolvable `Stream S Int`.
        if concrete_args.iter().any(has_type_variables) {
            // Compute the completed argument list as an owned value so the
            // immutable borrow of the class registry is released before the
            // mutable `resolve_dictionary` call below. Match the CONCRETE
            // positions of the constraint against the instance head to bind the
            // instance's own type variables, then apply that substitution to the
            // whole head to fill our undetermined positions. This handles both
            // concrete instances (`Stream S Int`) and parametric ones
            // (`Stream [tok] m tok`, where matching `s = [Char]` yields
            // `tok = Char`, hence the dependent `t = Char`).
            let completed: Option<Vec<Ty>> =
                ctx.class_registry()
                    .instances
                    .get(&c.class)
                    .and_then(|instances| {
                        // Complete only when the matching instances AGREE.
                        // parsec's polymorphic `Stream s Identity t` matches
                        // EVERY Stream instance through its non-discriminating
                        // `m = Identity` position, each proposing a different
                        // `s`/`t` (TokStream / Sources / …); taking the first
                        // (the old `find_map`) baked LaTeX's `Stream TokStream`
                        // `uncons` into runP's dict. Requiring agreement leaves
                        // such an ambiguous constraint polymorphic so its
                        // in-scope dict parameter is threaded, while a uniquely
                        // determined fundep (a `[Char]` stream pins the list
                        // instance, hence `t = Char`) still completes.
                        let proposals: Vec<Vec<Ty>> = instances
                            .iter()
                            .filter_map(|inst| {
                                if inst.instance_types.len() != concrete_args.len() {
                                    return None;
                                }
                                let (pat, tgt) =
                                    fundep_match_positions(&inst.instance_types, &concrete_args);
                                if pat.is_empty() {
                                    return None;
                                }
                                let subst = bhc_types::types_match_multi(&pat, &tgt)?;
                                let filled: Vec<Ty> =
                                    inst.instance_types.iter().map(|t| subst.apply(t)).collect();
                                // Merge per position: take the instance's type where it
                                // became concrete, keep ours where the instance stays
                                // parametric. `Monad m => Stream Sources m Char` fills
                                // the dependent `t = Char` while `m` — parametric in
                                // BOTH the call site and the instance — stays our
                                // variable (readWithM is polymorphic in it). The old
                                // all-or-nothing check rejected exactly that shape and
                                // the Stream dictionary was silently omitted.
                                let merged: Vec<Ty> = filled
                                    .iter()
                                    .zip(&concrete_args)
                                    .zip(&inst.instance_types)
                                    .map(|((f, ours), it)| {
                                        if has_type_variables(ours) && !has_type_variables(f)
                                            || determined_by_match(ours, f, it)
                                        {
                                            f.clone()
                                        } else {
                                            ours.clone()
                                        }
                                    })
                                    .collect();
                                if merged.iter().zip(&concrete_args).all(|(m, ours)| m == ours) {
                                    None
                                } else {
                                    Some(merged)
                                }
                            })
                            .collect();
                        match proposals.first() {
                            Some(first) if proposals.iter().all(|p| p == first) => {
                                Some(first.clone())
                            }
                            _ => None,
                        }
                    });
            if let Some(completed_args) = completed {
                concrete_args = completed_args;
            }
        }
        if std::env::var("BHC_DBG_DICT4").is_ok() {
            eprintln!("DICT4: class={} args={concrete_args:?}", c.class.as_str());
        }
        let concrete = Constraint::new_multi(c.class, concrete_args, span);
        let dict = ctx.resolve_dictionary(&concrete, span);
        if std::env::var("BHC_DBG_DICT4").is_ok() {
            eprintln!("DICT4: resolved={}", dict.is_some());
            if dict.is_none() {
                if let Some(insts) = ctx.class_registry().instances.get(&c.class) {
                    for inst in insts {
                        eprintln!("DICT4:   candidate head={:?}", inst.instance_types);
                    }
                }
            }
        }
        dicts.push(dict?);
    }
    Some(dicts)
}

/// If `arg` references a constrained user *function* used as a value (passed,
/// not applied) at the known concrete type `expected_ty`, return it with its
/// dictionaries applied (a partial application, e.g. `sz $dSized_Box`). The
/// constrained type variables are recovered by matching the function's declared
/// type against `expected_ty` — the instantiation isn't visible at the bare
/// reference, only in the callee's parameter type. Returns `None` if `arg` is
/// not such a reference, is a class method, or any dictionary can't be resolved
/// at a concrete type.
fn lower_constrained_fn_value(
    ctx: &mut LowerContext,
    arg: &hir::Expr,
    expected_ty: &Ty,
) -> Option<core::Expr> {
    // Peel type applications / annotations to find the function reference.
    let mut head = arg;
    while let Expr::TypeApp(inner, _, _) | Expr::Ann(inner, _, _) = head {
        head = inner.as_ref();
    }
    let Expr::Var(def_ref) = head else {
        return None;
    };
    let name = ctx.lookup_var(def_ref.def_id)?.name;
    if ctx.is_class_method(name).is_some() {
        return None;
    }
    let (user_constraints, scheme_ty) = {
        let scheme = ctx.lookup_scheme(def_ref.def_id)?;
        let uc: Vec<Constraint> = scheme
            .constraints
            .iter()
            .filter(|c| ctx.constraint_is_dict_passed(c))
            .cloned()
            .collect();
        if uc.is_empty() {
            return None;
        }
        (uc, scheme.ty.clone())
    };
    // A scheme keeps whatever the signature was written with. A parser
    // declared `ParsecT String () m Char` never structurally matches the
    // occurrence type `ParsecT [Char] () IO Char`, and its `Stream String m
    // Char` constraint never matches the `Stream [tok] m tok` instance head —
    // so every constraint fails to resolve and the value is passed with NO
    // dictionaries at all. `runParserT` then runs the undicted lambda as a
    // parser and reads its closure header as a tag. Expand on both the type
    // and the constraint arguments.
    let scheme_ty = ctx.expand_type_aliases(&scheme_ty);
    let user_constraints: Vec<Constraint> = user_constraints
        .into_iter()
        .map(|c| {
            let args = c.args.iter().map(|a| ctx.expand_type_aliases(a)).collect();
            Constraint::new_multi(c.class, args, c.span)
        })
        .collect();

    // Recover the constrained type variables from the expected type, then
    // resolve one dictionary per user constraint at those types. Normalize the
    // `Parsec` synonym on both sides so a `ParsecT` scheme aligns with a
    // `Parsec` expected type (see `normalize_parsec`).
    let mut subst = bhc_types::Subst::new();
    // The occurrence's own resolved type first: the expected type can leave
    // the constrained variable open (a monadic operand is expected at
    // `m Error`), and `lexP >> (readPrec :: ReadPrec Bool)` then built its
    // `Read` dictionary at no type.
    if let Some(occ_ty) = ctx.resolved_expr_ty_opt(def_ref.span) {
        let occ_ty = crate::context::canonical_list_spelling(&ctx.expand_type_aliases(&occ_ty));
        match_ty(
            &normalize_parsec(&scheme_ty),
            &normalize_parsec(&occ_ty),
            &mut subst,
        );
    }
    match_ty(
        &normalize_parsec(&scheme_ty),
        &normalize_parsec(expected_ty),
        &mut subst,
    );

    let dicts = resolve_user_dicts(ctx, &user_constraints, &subst, def_ref.span)?;
    let var = ctx.lookup_var(def_ref.def_id).cloned()?;
    let mut result = core::Expr::Var(var, def_ref.span);
    for dict in dicts {
        result = core::Expr::App(Box::new(result), Box::new(dict), def_ref.span);
    }
    Some(result)
}

/// Resolve one dictionary per user constraint, given a `subst` that binds the
/// constrained type variables. Any functional-dependency-determined argument
/// left as a variable after substitution (e.g. `t` in `Stream s m t | s -> t`,
/// where matching only pins `s`/`m`) is completed from a matching instance
/// head: the constraint's concrete positions are matched against each instance
/// head to bind that instance's variables, and the binding is applied to the
/// whole head to fill the undetermined positions. Returns the dictionaries in
/// constraint order, or `None` if any cannot be resolved at a concrete type.
fn resolve_user_dicts(
    ctx: &mut LowerContext,
    user_constraints: &[Constraint],
    subst: &bhc_types::Subst,
    span: Span,
) -> Option<Vec<core::Expr>> {
    let mut dicts = Vec::with_capacity(user_constraints.len());
    // What completing one constraint learns (`Stream s m t` fixes `t` by its
    // functional dependency) applies to the later ones: `Show t` in parsec's
    // `eof :: (Stream s m t, Show t) => …` is then `Show Char`.
    let mut subst = subst.clone();
    for c in user_constraints {
        let mut concrete_args: Vec<Ty> = c.args.iter().map(|t| subst.apply(t)).collect();
        let before = concrete_args.clone();
        // A constraint with NOTHING pinned can still be satisfied by a
        // dictionary in scope for that very variable. pandoc's `anyChar ::
        // (Monad m, Stream s m Char, UpdateSourcePos s Char) => …` used inside
        // a `Monad m =>` binding has `Monad m` FIRST, wholly a variable;
        // instance completion below cannot help, because nothing is pinned to
        // select an instance with. Bailing there abandoned all THREE of
        // `anyChar`'s dictionaries, and the fallback then applied a PREFIX of
        // them, so every later argument landed one slot off.
        if concrete_args.iter().all(has_type_variables) {
            if let Some(dict) = ctx.dict_expr_for_class(c.class, &concrete_args, span) {
                dicts.push(dict);
                continue;
            }
        }
        if concrete_args.iter().any(has_type_variables) {
            let completed: Option<Vec<Ty>> =
                ctx.class_registry()
                    .instances
                    .get(&c.class)
                    .and_then(|instances| {
                        // Complete only when the matching instances AGREE.
                        // parsec's polymorphic `Stream s Identity t` matches
                        // EVERY Stream instance through its non-discriminating
                        // `m = Identity` position, each proposing a different
                        // `s`/`t` (TokStream / Sources / …); taking the first
                        // (the old `find_map`) baked LaTeX's `Stream TokStream`
                        // `uncons` into runP's dict. Requiring agreement leaves
                        // such an ambiguous constraint polymorphic so its
                        // in-scope dict parameter is threaded, while a uniquely
                        // determined fundep (a `[Char]` stream pins the list
                        // instance, hence `t = Char`) still completes.
                        let proposals: Vec<Vec<Ty>> = instances
                            .iter()
                            .filter_map(|inst| {
                                if inst.instance_types.len() != concrete_args.len() {
                                    return None;
                                }
                                let (pat, tgt) =
                                    fundep_match_positions(&inst.instance_types, &concrete_args);
                                if pat.is_empty() {
                                    return None;
                                }
                                let sub = bhc_types::types_match_multi(&pat, &tgt)?;
                                let filled: Vec<Ty> =
                                    inst.instance_types.iter().map(|t| sub.apply(t)).collect();
                                if !filled.iter().any(has_type_variables) {
                                    return Some(filled);
                                }
                                // The instance matched every pinned argument but
                                // left one of its OWN variables standing: `instance
                                // Monad m => Stream Sources m Char` matched against
                                // `Stream Sources ? Char` still has `m`. Keep OUR
                                // argument in the open positions so the constraint
                                // names the caller's `m`, and let construction fill
                                // the instance's context from the dictionaries in
                                // scope — the same route the enclosing call already
                                // takes for `runParserT`'s own `Stream` dictionary.
                                let kept: Vec<Ty> = inst
                                    .instance_types
                                    .iter()
                                    .zip(&concrete_args)
                                    .map(|(it, ours)| {
                                        let f = sub.apply(it);
                                        if !has_type_variables(&f)
                                            || determined_by_match(ours, &f, it)
                                        {
                                            f
                                        } else {
                                            ours.clone()
                                        }
                                    })
                                    .collect();
                                Some(kept)
                            })
                            .collect();
                        match proposals.first() {
                            Some(first) if proposals.iter().all(|p| p == first) => {
                                Some(first.clone())
                            }
                            _ => None,
                        }
                    });
            // Leave it to other paths (bare lowering) if still not concrete;
            // a Show dictionary resolves at an open type too (its fallback,
            // BHC-BRIEF-0011), so it never blocks the others.
            match completed {
                Some(args) => concrete_args = args,
                None if crate::dictionary::is_desc_dict_class(c.class.as_str()) => {}
                None => return None,
            }
            for (b, a) in before.iter().zip(&concrete_args) {
                match_ty(b, a, &mut subst);
            }
        }
        let concrete = Constraint::new_multi(c.class, concrete_args, span);
        let dict = ctx.resolve_dictionary(&concrete, span)?;
        dicts.push(dict);
    }
    Some(dicts)
}

/// If `arg` is a constrained user *function* applied to value arguments — e.g.
/// `char 'a'` or `many1 digit`, a parser combinator with its own `Stream`
/// constraint partially applied — return it with its dictionaries inserted
/// *before* the value arguments (`char $dStream 'a'`). Without this the first
/// value argument lands in the dictionary parameter's slot and every argument
/// is shifted by one, so the saturated parser reads a value where it expects a
/// dictionary (the `runP+…` crash). The constrained type variables are
/// recovered from the known result type `expected_ty` — authoritative under
/// `match_ty`'s first-binding-wins rule — and, for anything it leaves open,
/// from the value arguments' inferred types. Returns `None` when `arg` is not
/// such an application, its head is a class method, or any dictionary cannot be
/// resolved at a concrete type; the caller then falls back to plain lowering.
/// Normalize the `Parsec s u a` builtin type synonym to its expansion
/// `ParsecT s u Identity a`, so it aligns with the `ParsecT` form used by parser
/// combinators when a dictionary's type variables are recovered by matching. The
/// `parse`/`runParser` family is declared over `Parsec` (a denylisted builtin
/// synonym that is not expanded in interfaces), while the combinators use
/// `ParsecT`; without this, matching a `ParsecT s u m a` result against a
/// `Parsec s u a` expected type aligns the four-argument spine against a
/// three-argument one, so the monad `m` binds to the user state and `s`/`t` stay
/// unpinned (the `Stream` fundep then picks an arbitrary — wrong — instance).
fn normalize_parsec(ty: &Ty) -> Ty {
    let mut head = ty;
    let mut args: Vec<&Ty> = Vec::new();
    while let Ty::App(f, x) = head {
        args.push(x.as_ref());
        head = f.as_ref();
    }
    args.reverse();
    if let Ty::Con(tc) = head {
        if tc.name.as_str() == "Parsec" && args.len() == 3 {
            let star_to_star = Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star));
            let identity = Ty::Con(TyCon::new(Symbol::intern("Identity"), star_to_star));
            let parsect_kind = Kind::Arrow(
                Box::new(Kind::Star),
                Box::new(Kind::Arrow(
                    Box::new(Kind::Star),
                    Box::new(Kind::Arrow(
                        Box::new(Kind::Star),
                        Box::new(Kind::Arrow(Box::new(Kind::Star), Box::new(Kind::Star))),
                    )),
                )),
            );
            let parsect = Ty::Con(TyCon::new(Symbol::intern("ParsecT"), parsect_kind));
            // ParsecT s u Identity a
            let app = |f: Ty, x: Ty| Ty::App(Box::new(f), Box::new(x));
            return app(
                app(
                    app(app(parsect, args[0].clone()), args[1].clone()),
                    identity,
                ),
                args[2].clone(),
            );
        }
    }
    ty.clone()
}

fn lower_constrained_fn_app(
    ctx: &mut LowerContext,
    arg: &hir::Expr,
    expected_ty: &Ty,
) -> LowerResult<Option<core::Expr>> {
    // Peel the application spine: head + value arguments in source order.
    let mut head = arg;
    let mut value_args: Vec<&hir::Expr> = Vec::new();
    while let Expr::App(f, a, _) = head {
        value_args.push(a.as_ref());
        head = f.as_ref();
    }
    if value_args.is_empty() {
        // A bare reference — handled by `lower_constrained_fn_value`.
        return Ok(None);
    }
    value_args.reverse();
    // Peel type applications / annotations to reach the function reference.
    while let Expr::TypeApp(inner, _, _) | Expr::Ann(inner, _, _) = head {
        head = inner.as_ref();
    }
    let Expr::Var(def_ref) = head else {
        return Ok(None);
    };
    let Some(name) = ctx.lookup_var(def_ref.def_id).map(|v| v.name) else {
        return Ok(None);
    };
    if ctx.is_class_method(name).is_some() {
        return Ok(None);
    }
    let (user_constraints, scheme_ty) = {
        let Some(scheme) = ctx.lookup_scheme(def_ref.def_id) else {
            return Ok(None);
        };
        let uc: Vec<Constraint> = scheme
            .constraints
            .iter()
            .filter(|c| ctx.constraint_is_dict_passed(c))
            .cloned()
            .collect();
        if uc.is_empty() {
            // An unconstrained head (`manyAccum`, `option`, `count`) still needs
            // this treatment when it carries a constrained parser VALUE argument:
            // the parser must get its OWN dictionary at the concrete stream type
            // recovered from `expected_ty`, otherwise it reaches the combinator
            // as an unforced, dictionary-less value (a `\$d -> ParsecT` / arity-0
            // CAF) and is mis-run. Proceed only in that case; otherwise leave it
            // to plain lowering so ordinary applications are unaffected.
            let has_constrained_arg = value_args.iter().any(|a| references_constrained_fn(ctx, a));
            if !has_constrained_arg {
                return Ok(None);
            }
        }
        (uc, scheme.ty.clone())
    };

    // Declared parameter types (the scheme carries no dictionaries).
    let mut param_tys: Vec<Ty> = Vec::new();
    let mut cur = &scheme_ty;
    while let Ty::Fun(a, r) = cur {
        param_tys.push(a.as_ref().clone());
        cur = r.as_ref();
    }
    // Recover the constrained type variables. Match the result type after the
    // supplied value arguments against `expected_ty` first (the concrete use
    // site wins under first-binding-wins), then let the value arguments fill
    // anything the result type leaves open.
    let mut subst = bhc_types::Subst::new();
    let mut result_ty = &scheme_ty;
    for _ in 0..value_args.len() {
        if let Ty::Fun(_, r) = result_ty {
            result_ty = r.as_ref();
        }
    }
    let normalized_expected = normalize_parsec(expected_ty);
    let normalized_result = normalize_parsec(result_ty);
    match_ty(&normalized_result, &normalized_expected, &mut subst);
    for (p, a) in param_tys.iter().zip(value_args.iter()) {
        if let Some(at) = try_infer_arg_type(ctx, a) {
            match_ty(p, &at, &mut subst);
        }
    }
    // Then the head occurrence's recorded type, as `resolve_constrained_fn_dicts`
    // does: `modifyx (+ 1)` at `RdT Int (StT Int IO)` pins `m` from the
    // expected type, but only typeck (through `m`'s functional dependency)
    // knows `s := Int`; left open, the lifted instance's context dictionary
    // was built at `s` and came out null.
    if let Some(occ_ty) = ctx.resolved_expr_ty_opt(def_ref.span) {
        let occ_ty = ctx.expand_type_aliases(&occ_ty);
        match_ty(&scheme_ty, &occ_ty, &mut subst);
    }

    let Some(dicts) = resolve_user_dicts(ctx, &user_constraints, &subst, def_ref.span) else {
        return Ok(None);
    };

    let Some(var) = ctx.lookup_var(def_ref.def_id).cloned() else {
        return Ok(None);
    };
    let mut result = core::Expr::Var(var, def_ref.span);
    for dict in dicts {
        result = core::Expr::App(Box::new(result), Box::new(dict), def_ref.span);
    }
    // Value arguments follow the dictionaries. Lower each as a value argument in
    // turn, so a nested constrained parser (the `digit` in `many1 digit`) gets
    // its own dictionary at the instantiated parameter type.
    for (i, a) in value_args.iter().enumerate() {
        let expected = param_tys.get(i).map(|p| subst.apply(p));
        let arg_core = lower_value_arg(ctx, a, expected.as_ref())?;
        result = core::Expr::App(Box::new(result), Box::new(arg_core), def_ref.span);
    }
    Ok(Some(result))
}

/// The unqualified name of a QUALIFIED monad-family operator referenced inside
/// an instance body for a non-builtin monad — `Applicative.*>` written in
/// parsec's `instance Monad (ParsecT s u m)`. `None` for everything else, so an
/// ordinary qualified name (`T.length`) is untouched.
fn instance_local_qualified_method(ctx: &LowerContext, name: Symbol) -> Option<Symbol> {
    let s = name.as_str();
    let bare = s
        .rsplit_once('.')
        .map(|(_, b)| b)
        .filter(|b| !b.is_empty())?;
    if !matches!(
        bare,
        "*>" | "<*" | "<*>" | ">>=" | ">>" | "<|>" | "<$>" | "pure" | "return" | "fmap" | "mplus"
    ) {
        return None;
    }
    let inst_ty = ctx.current_instance_type()?;
    if LowerContext::is_builtin_monad_type(inst_ty) {
        return None;
    }
    let bare = Symbol::intern(bare);
    ctx.is_class_method(bare).map(|_| bare)
}

/// Whether `expr` references a constrained user *function* used as a value
/// (a bare reference to a function with a user-class constraint, not a class
/// method and not applied here).
fn is_constrained_fn_value(ctx: &LowerContext, expr: &hir::Expr) -> bool {
    let mut h = expr;
    while let Expr::TypeApp(i, _, _) | Expr::Ann(i, _, _) = h {
        h = i.as_ref();
    }
    let Expr::Var(dr) = h else {
        return false;
    };
    if let Some(name) = ctx.lookup_var(dr.def_id).map(|v| v.name) {
        if ctx.is_class_method(name).is_some() {
            return false;
        }
    }
    // Whatever the CALLEE takes as a dictionary parameter must be supplied
    // here, so this asks the shared predicate rather than "is it a user
    // class": a continuation constrained only by `Monad m` (dictionary-passed
    // under the monad witness) was handed over BARE, and the callee's
    // `cok c st` then put `c` in the dictionary slot. That is what made
    // parsec's `tokenPrim` call the wrong continuation, so every `many`
    // reported "a parser that accepts an empty string".
    ctx.lookup_scheme(dr.def_id).is_some_and(|s| {
        s.constraints
            .iter()
            .any(|c| ctx.constraint_is_dict_passed(c))
    })
}

/// Whether `expr` is a bare constrained function value OR an *application* of one
/// whose dictionary is not yet applied — `digit`, `char '4'`, `many1 digit`.
/// Peels the whole application spine (and any type applications / annotations) to
/// the head reference. Used to decide whether an unconstrained combinator head
/// (`manyAccum`, `count`) carries a constrained parser argument that still needs
/// its own dictionary: `is_constrained_fn_value` only matches a *bare* reference,
/// so an App-form argument like `char '4'` would otherwise be lowered plainly and
/// reach the combinator as an unforced, dictionary-less arity-0 value.
fn references_constrained_fn(ctx: &LowerContext, expr: &hir::Expr) -> bool {
    let mut h = expr;
    loop {
        match h {
            Expr::App(f, _, _) => h = f.as_ref(),
            Expr::TypeApp(i, _, _) | Expr::Ann(i, _, _) => h = i.as_ref(),
            _ => break,
        }
    }
    let Expr::Var(dr) = h else {
        return false;
    };
    if let Some(name) = ctx.lookup_var(dr.def_id).map(|v| v.name) {
        if ctx.is_class_method(name).is_some() {
            return false;
        }
    }
    ctx.lookup_scheme(dr.def_id).is_some_and(|s| {
        s.constraints
            .iter()
            .any(|c| ctx.constraint_is_dict_passed(c))
    })
}

/// Handle a call that passes a constrained function as a *value* argument, when
/// the type at which it is used is determined by the call's other arguments
/// (e.g. `twice sz (Box 3) (Box 4)` where `twice :: (a -> Int) -> a -> a -> Int`
/// — `a` is pinned by the second/third arguments, not by `twice`'s own
/// parameter for `sz`). The whole spine is needed because those sibling
/// arguments are not visible at the point the value argument alone is lowered.
///
/// Solves the callee's type variables from all inferable argument types, then
/// resolves each constrained-function-value argument's dictionaries at the
/// resulting concrete parameter type. Returns the fully lowered application, or
/// `None` (leaving the normal cases to run) when there is no such argument, the
/// callee is itself user-constrained, or any dictionary cannot be resolved.
fn try_lower_spine_with_dicts(
    ctx: &mut LowerContext,
    f: &hir::Expr,
    x: &hir::Expr,
    span: Span,
) -> LowerResult<Option<core::Expr>> {
    // Peel the full spine: callee head + arguments in source order.
    let mut head: &hir::Expr = f;
    let mut args: Vec<&hir::Expr> = vec![x];
    loop {
        match head {
            Expr::App(g, a, _) => {
                args.push(a.as_ref());
                head = g.as_ref();
            }
            Expr::TypeApp(inner, _, _) | Expr::Ann(inner, _, _) => head = inner.as_ref(),
            _ => break,
        }
    }
    args.reverse();
    let Expr::Var(callee_ref) = head else {
        return Ok(None);
    };
    // A class-method callee (`a <> b` chains) is handled by method dispatch,
    // never by this spine path. Without this, registering Semigroup/Monoid as
    // builtin classes let every `<>` application through the gate below, and
    // speculative arg lowering at each level of a long chain re-lowers the
    // nested spine combinatorially (Muse's block chains hung the compiler).
    if let Some(name) = ctx.lookup_var(callee_ref.def_id).map(|v| v.name) {
        if ctx.is_class_method(name).is_some() {
            return Ok(None);
        }
    }

    // Only act when some argument is a constrained-function value; otherwise
    // leave the existing cases untouched.
    if !args.iter().any(|a| is_constrained_fn_value(ctx, a)) {
        return Ok(None);
    }

    // Callee parameter types. A callee that takes dictionaries of its OWN is
    // left to the constrained-function call paths (Case 2/3), which apply them
    // — this path only supplies the ARGUMENTS' dictionaries.
    let Some(scheme) = ctx.lookup_scheme(callee_ref.def_id) else {
        return Ok(None);
    };
    if scheme
        .constraints
        .iter()
        .any(|c| ctx.constraint_is_dict_passed(c))
    {
        return Ok(None);
    }
    let mut callee_param_tys = Vec::new();
    let mut cur = &scheme.ty;
    while let Ty::Fun(p, r) = cur {
        callee_param_tys.push(p.as_ref().clone());
        cur = r.as_ref();
    }

    // Solve the callee's type variables from the inferable argument types.
    let mut subst = bhc_types::Subst::new();
    for (pty, a) in callee_param_tys.iter().zip(args.iter()) {
        if let Some(at) = try_infer_arg_type(ctx, a) {
            match_ty(pty, &at, &mut subst);
        }
    }
    // The callee's own occurrence type is often already instantiated where the
    // arguments pin nothing: `unP item s cok eerr` records `unP` at `P IO ->
    // St -> (Char -> St -> IO String) -> …`, while `item :: Monad m => P m`
    // infers to nothing. Without it the continuation's expected type keeps a
    // variable monad, its `Monad` dictionary cannot resolve, and the whole
    // path gives up — handing the callee a dictionary-less continuation.
    let occ_param_tys: Vec<Ty> = ctx
        .resolved_expr_ty_opt(callee_ref.span)
        .map(|t| ctx.expand_type_aliases(&t))
        .map(|t| {
            let mut v = Vec::new();
            let mut cur = &t;
            while let Ty::Fun(p, r) = cur {
                v.push(p.as_ref().clone());
                cur = r.as_ref();
            }
            v
        })
        .unwrap_or_default();

    let Some(callee_var) = ctx.lookup_var(callee_ref.def_id).cloned() else {
        return Ok(None);
    };
    let mut result = core::Expr::Var(callee_var, callee_ref.span);
    for (i, a) in args.iter().enumerate() {
        if is_constrained_fn_value(ctx, a) {
            let from_scheme = callee_param_tys.get(i).map(|p| subst.apply(p));
            let expected = occ_param_tys
                .get(i)
                .filter(|t| !has_type_variables(t))
                .cloned()
                .or(from_scheme);
            let Some(expected) = expected else {
                return Ok(None);
            };
            let Some(arg_core) = lower_constrained_fn_value(ctx, a, &expected) else {
                return Ok(None);
            };
            result = core::Expr::App(Box::new(result), Box::new(arg_core), span);
        } else {
            let arg_core = lower_expr(ctx, a)?;
            result = core::Expr::App(Box::new(result), Box::new(arg_core), span);
        }
    }
    Ok(Some(result))
}

/// The type constructor at the head of an applied type: `ParsecT s u m a` has
/// head `ParsecT`.
fn applied_head_name(ty: &Ty) -> Option<Symbol> {
    match ty {
        Ty::Con(tc) => Some(tc.name),
        Ty::App(f, _) => applied_head_name(f),
        _ => None,
    }
}

/// The monad a traversal runs in, from the type typeck recorded for the whole
/// application (`m ()` for `mapM_`), else the enclosing binding's result type.
fn traversal_monad_ty(
    ctx: &LowerContext,
    span: Span,
    head_span: Span,
    n_args: usize,
) -> Option<Ty> {
    // Every source is tried in turn and the first with a CONCRETE head wins:
    // an eta-expanded point-free binding (`string = mapM char`) records an
    // application type whose head is still a variable, and stopping at it
    // declined the rewrite even though the signature named `ParsecT`.
    let mut candidates: Vec<Ty> = Vec::new();
    let from_occurrence = ctx.resolved_expr_ty_opt(span).and_then(|t| match t {
        Ty::App(m, _) => Some(*m),
        _ => None,
    });
    candidates.extend(from_occurrence.clone());
    let rest = None
        .or_else(|| {
            // Nothing recorded for the application itself — a non-final `do`
            // statement often has none. The HEAD's instantiated type carries
            // the same answer behind its arrows.
            let mut t = ctx.resolved_expr_ty_opt(head_span)?;
            for _ in 0..n_args {
                match t {
                    Ty::Fun(_, ret) => t = *ret,
                    _ => return None,
                }
            }
            match t {
                Ty::App(m, _) => Some(*m),
                _ => None,
            }
        })
        .or_else(|| {
            let mut result = ctx.current_binding_sig()?;
            while let Ty::Fun(_, ret) = result {
                result = ret.as_ref();
            }
            match result {
                Ty::App(m, _) => Some(m.as_ref().clone()),
                _ => None,
            }
        })
        // An instance method's body has neither: parsec's
        // `p1 <* p2 = do { x1 <- p1; void p2; return x1 }` is the `<*` of
        // `instance Applicative (ParsecT s u m)`, and the instance names the
        // monad. Wrong for a traversal at some OTHER monad inside an instance
        // — but then no `Monad` instance resolves at this type and the rewrite
        // declines anyway.
        .or_else(|| ctx.current_instance_type().cloned());
    candidates.extend(rest);
    candidates
        .iter()
        .find(|t| applied_head_name(t).is_some())
        .or_else(|| candidates.first())
        .cloned()
}

/// A monad whose actions codegen runs as it builds them. For those, and only
/// those, `mapM_ f xs` really is `map f xs` with the result dropped.
fn monad_runs_eagerly(ty: &Ty) -> bool {
    let head = applied_head_name(ty).map(|n| n.as_str().to_string());
    // Under the closure IO model (BHC_IO_MODEL=closure, BRIEF-0005) an IO
    // action is a value that runs only when run, so `mapM_ f xs` at IO must be
    // the fold through IO's `>>=`, like any other monad's.
    if head.as_deref() == Some("IO") && io_closure_mode() {
        return false;
    }
    matches!(
        head.as_deref(),
        // Not the transformers: codegen's builtin `mapM` is a plain `map`
        // (it never sequences), so `mapM step xs` at `StateT s IO` built a
        // list of unrun actions and the caller ran a list as a state
        // function. Their `>>=`/`pure` resolve like any instance's.
        Some("IO" | "Identity" | "Maybe" | "Either")
    )
}

pub(crate) use bhc_types::io_closure_mode;

/// `>>=` and `pure` for `Maybe` and `Either e`, written out as `case`.
///
/// Codegen's builtin `mapM` at these monads is a plain `map`: it never stops
/// at a `Nothing`, so pandoc's `isJust (mapM toTaskListItem items)` was always
/// true and every bullet list rendered as a task list. Traversals at them are
/// folded through these instead.
fn short_circuit_monad_ops(
    ctx: &mut LowerContext,
    monad_ty: &Ty,
    span: Span,
) -> Option<(core::Expr, core::Expr)> {
    let (type_name, fail_name, fail_tag, ok_name) = match applied_head_name(monad_ty)?.as_str() {
        "Maybe" => ("Maybe", "Nothing", 0, "Just"),
        "Either" => ("Either", "Left", 0, "Right"),
        _ => return None,
    };
    let tycon = TyCon::new(Symbol::intern(type_name), Kind::Star);
    let con = |name: &str, tag: u32| DataCon {
        name: Symbol::intern(name),
        ty_con: tycon.clone(),
        tag,
        arity: 1,
    };
    let m = ctx.fresh_var("$sc_m", Ty::Error, span);
    let k = ctx.fresh_var("$sc_k", Ty::Error, span);
    let v = ctx.fresh_var("$sc_v", Ty::Error, span);
    let var = |x: &Var| core::Expr::Var(x.clone(), span);
    let mut fail_con = con(fail_name, fail_tag);
    let (fail_binders, fail_rhs) = if fail_name == "Nothing" {
        fail_con.arity = 0;
        (vec![], nullary_var("Nothing", span))
    } else {
        // `Left e` is rebuilt at the result's own type.
        let e = ctx.fresh_var("$sc_e", Ty::Error, span);
        let rhs = core::Expr::App(Box::new(nullary_var("Left", span)), Box::new(var(&e)), span);
        (vec![e], rhs)
    };
    let alts = vec![
        Alt {
            con: AltCon::DataCon(fail_con),
            binders: fail_binders,
            rhs: fail_rhs,
        },
        Alt {
            con: AltCon::DataCon(con(ok_name, 1)),
            binders: vec![v.clone()],
            rhs: core::Expr::App(Box::new(var(&k)), Box::new(var(&v)), span),
        },
    ];
    let bind = core::Expr::Lam(
        m.clone(),
        Box::new(core::Expr::Lam(
            k,
            Box::new(core::Expr::Case(Box::new(var(&m)), alts, Ty::Error, span)),
            span,
        )),
        span,
    );
    Some((bind, nullary_var(ok_name, span)))
}

/// `>>=` and `pure` at `monad_ty` for a generated traversal
/// ([`derived_traversal_fn`]): `Maybe`/`Either` as `case`, the list monad
/// through `concatMap`, IO's builtins, else the monad's instance methods.
fn traversal_ops(
    ctx: &mut LowerContext,
    monad_ty: &Ty,
    span: Span,
) -> Option<(core::Expr, core::Expr)> {
    if let Some(ops) = short_circuit_monad_ops(ctx, monad_ty, span) {
        return Some(ops);
    }
    // A monad that is a variable: the in-scope dictionary's (#63).
    if matches!(monad_ty, Ty::Var(_)) {
        let bind =
            ctx.select_method_via_superclass(Symbol::intern("Monad"), Symbol::intern(">>="), span)?;
        let pure = ctx.select_method_via_superclass(
            Symbol::intern("Monad"),
            Symbol::intern("pure"),
            span,
        )?;
        return Some((bind, pure));
    }
    let head = applied_head_name(monad_ty)?;
    match head.as_str() {
        "[]" | "List" => {
            // m >>= k = concatMap k m; pure x = [x]
            let m = ctx.fresh_var("$tl_m", Ty::Error, span);
            let k = ctx.fresh_var("$tl_k", Ty::Error, span);
            let x = ctx.fresh_var("$tl_x", Ty::Error, span);
            let var = |v: &Var| core::Expr::Var(v.clone(), span);
            let app =
                |g: core::Expr, a: core::Expr| core::Expr::App(Box::new(g), Box::new(a), span);
            let bind = core::Expr::Lam(
                m.clone(),
                Box::new(core::Expr::Lam(
                    k.clone(),
                    Box::new(app(app(nullary_var("concatMap", span), var(&k)), var(&m))),
                    span,
                )),
                span,
            );
            let pure = core::Expr::Lam(
                x.clone(),
                Box::new(app(
                    app(nullary_var(":", span), var(&x)),
                    nullary_var("[]", span),
                )),
                span,
            );
            Some((bind, pure))
        }
        "IO" => {
            // The builtins, typed at IO as user code's are (under the closure
            // IO model too: there the resolved instance methods crashed in a
            // recursive traversal).
            let io = |t: Ty| Ty::App(Box::new(monad_ty.clone()), Box::new(t));
            let fun = |a: Ty, b: Ty| Ty::Fun(Box::new(a), Box::new(b));
            let typed = |name: &str, ty: Ty| {
                core::Expr::Var(
                    Var {
                        name: Symbol::intern(name),
                        id: VarId::new(0),
                        ty,
                        checked_ty: Ty::Error,
                    },
                    span,
                )
            };
            let bind_ty = fun(
                io(Ty::Error),
                fun(fun(Ty::Error, io(Ty::Error)), io(Ty::Error)),
            );
            Some((
                typed(">>=", bind_ty),
                typed("pure", fun(Ty::Error, io(Ty::Error))),
            ))
        }
        _ => {
            let bind = ctx.resolve_method_at_concrete_type(
                Symbol::intern(">>="),
                Symbol::intern("Monad"),
                monad_ty,
                span,
            )?;
            let pure = ctx.resolve_method_at_concrete_type(
                Symbol::intern("pure"),
                Symbol::intern("Applicative"),
                monad_ty,
                span,
            )?;
            Some((bind, pure))
        }
    }
}

/// `>>=` and `pure` for writing out a monadic combinator (`liftM2`, `ap`,
/// `foldM`) at `monad_ty`. `Maybe`, `Either e` and lists have them written out
/// as for a generated traversal: the code generator's loops never stopped at a
/// `Nothing` or branched over a list's choices (#63). A monad that is a
/// variable takes its dictionary's, the loops being `IO`'s: a `Monad m =>`
/// function's `foldM` crashed at any other. `None` keeps the builtin.
fn combinator_monad_ops(
    ctx: &mut LowerContext,
    monad_ty: &Ty,
    span: Span,
) -> Option<(core::Expr, core::Expr)> {
    let head = applied_head_name(monad_ty);
    let written_out = matches!(
        head.as_ref().map(|n| n.as_str()),
        Some("Maybe" | "Either" | "[]" | "List")
    );
    if written_out || (io_closure_mode() && matches!(monad_ty, Ty::Var(_))) {
        return traversal_ops(ctx, monad_ty, span);
    }
    if monad_runs_eagerly(monad_ty) || head.is_none() {
        return None;
    }
    let bind = ctx.resolve_method_at_concrete_type(
        Symbol::intern(">>="),
        Symbol::intern("Monad"),
        monad_ty,
        span,
    )?;
    let pure = ctx.resolve_method_at_concrete_type(
        Symbol::intern("pure"),
        Symbol::intern("Applicative"),
        monad_ty,
        span,
    )?;
    Some((bind, pure))
}

/// The traversable a field type is built from: `[x]` and `G … x` as `G`
/// (lists as `List`) with its arguments.
fn traversable_head(ty: &Ty) -> Option<(Symbol, Vec<&Ty>)> {
    match ty {
        Ty::List(elem) => Some((Symbol::intern("List"), vec![elem.as_ref()])),
        Ty::App(..) => {
            let mut args = Vec::new();
            let mut head = ty;
            while let Ty::App(f, a) = head {
                args.push(a.as_ref());
                head = f.as_ref();
            }
            args.reverse();
            match head {
                Ty::Con(tc) if tc.name.as_str() == "[]" => Some((Symbol::intern("List"), args)),
                Ty::Con(tc) => Some((tc.name, args)),
                _ => None,
            }
        }
        _ => None,
    }
}

fn mentions_tyvar(ty: &Ty, param: &bhc_types::TyVar) -> bool {
    ty.free_vars().iter().any(|v| v.id == param.id)
}

/// The mapped-over type variable and, per constructor, (constructor
/// expression, data constructor, field types).
type TraversalShape = (bhc_types::TyVar, Vec<(core::Expr, DataCon, Vec<Ty>)>);

/// The constructors a generated traversal of `type_name` rebuilds: the
/// derived type's own, or those of `[]`/`Maybe`. Each is (constructor
/// variable, data constructor, field types), with `param` the mapped-over
/// variable.
fn traversal_shape(ctx: &LowerContext, type_name: Symbol, span: Span) -> Option<TraversalShape> {
    let builtin = |name: &str, ty_con: &str, tag: u32, fields: Vec<Ty>| {
        (
            nullary_var(name, span),
            DataCon {
                name: Symbol::intern(name),
                ty_con: TyCon::new(Symbol::intern(ty_con), Kind::Star),
                tag,
                arity: fields.len() as u32,
            },
            fields,
        )
    };
    match type_name.as_str() {
        "List" | "Maybe" => {
            let p = bhc_types::TyVar::new_star(u32::MAX - 53);
            let pv = Ty::Var(p.clone());
            let cons = if type_name.as_str() == "List" {
                vec![
                    builtin("[]", "List", 0, vec![]),
                    builtin(":", "List", 1, vec![pv.clone(), Ty::List(Box::new(pv))]),
                ]
            } else {
                vec![
                    builtin("Nothing", "Maybe", 0, vec![]),
                    builtin("Just", "Maybe", 1, vec![pv]),
                ]
            };
            Some((p, cons))
        }
        _ => {
            let info = ctx.derived_traversables.get(&type_name)?;
            let mut cons = Vec::new();
            for (def_id, name, tag, fields) in &info.cons {
                let con_var = ctx.lookup_var(*def_id)?.clone();
                cons.push((
                    core::Expr::Var(con_var, span),
                    DataCon {
                        name: *name,
                        ty_con: TyCon::new(type_name, Kind::Star),
                        tag: *tag,
                        arity: fields.len() as u32,
                    },
                    fields.clone(),
                ));
            }
            Some((info.param.clone(), cons))
        }
    }
}

/// Whether every field of `type_name` is one a generated traversal can walk:
/// free of the parameter, the parameter itself, or a traversable of such
/// (`[a]`, `Maybe a`, `Tree a`, `[Tree a]`) whose other arguments are free
/// of it.
fn traversal_supported(
    ctx: &LowerContext,
    type_name: Symbol,
    visiting: &mut FxHashSet<Symbol>,
) -> bool {
    if !visiting.insert(type_name) {
        return true;
    }
    let Some((param, cons)) = traversal_shape(ctx, type_name, Span::default()) else {
        return false;
    };
    fn field_ok(
        ctx: &LowerContext,
        ty: &Ty,
        param: &bhc_types::TyVar,
        visiting: &mut FxHashSet<Symbol>,
    ) -> bool {
        if !mentions_tyvar(ty, param) || matches!(ty, Ty::Var(v) if v.id == param.id) {
            return true;
        }
        let Some((head, args)) = traversable_head(ty) else {
            return false;
        };
        let Some((last, init)) = args.split_last() else {
            return false;
        };
        init.iter().all(|a| !mentions_tyvar(a, param))
            && field_ok(ctx, last, param, visiting)
            && traversal_supported(ctx, head, visiting)
    }
    cons.iter()
        .all(|(_, _, fields)| fields.iter().all(|t| field_ok(ctx, t, &param, visiting)))
}

/// How a generated traversal reaches its monad's `>>=` and `pure`.
#[derive(Clone)]
enum TraversalMonad {
    /// IO, `Maybe`, `Either e` or a list: operations that mention nothing
    /// local ([`traversal_ops`]), applied in place in the generated body. IO's
    /// builtins must be applied directly: passed as values, their actions ran
    /// out of order (and crashed under the closure IO model).
    Closed(Ty),
    /// A monad whose operations are resolved through instances: they can
    /// mention the calling function's own dictionary parameters, which a
    /// top-level binding cannot (LLVM rejected pandoc's `App.Opt`, "Referring
    /// to an argument in another function"), so the generated function takes
    /// them as its first two parameters.
    Passed,
}

impl TraversalMonad {
    fn of(monad_ty: &Ty) -> Self {
        let head = applied_head_name(monad_ty).map(|n| n.as_str().to_string());
        match head.as_deref() {
            Some("IO" | "Maybe" | "Either" | "[]" | "List") => Self::Closed(monad_ty.clone()),
            _ => Self::Passed,
        }
    }

    /// Distinguishes the generated functions of one type.
    fn key(&self) -> String {
        match self {
            Self::Closed(t) => applied_head_name(t).map_or_else(String::new, |n| n.to_string()),
            Self::Passed => "$passed".to_string(),
        }
    }
}

/// The parameters of a generated traversal in its body: `>>=` and `pure`
/// when they are passed, and the function applied to each element.
struct TraversalParams {
    monad: TraversalMonad,
    passed: Option<(Var, Var)>,
    f: Var,
}

impl TraversalParams {
    /// `>>=` and `pure` at one use in the body.
    fn ops(&self, ctx: &mut LowerContext, span: Span) -> Option<(core::Expr, core::Expr)> {
        match (&self.monad, &self.passed) {
            (_, Some((b, p))) => Some((
                core::Expr::Var(b.clone(), span),
                core::Expr::Var(p.clone(), span),
            )),
            (TraversalMonad::Closed(t), None) => traversal_ops(ctx, t, span),
            (TraversalMonad::Passed, None) => None,
        }
    }

    /// The leading arguments of a call to another generated traversal.
    fn leading_args(&self, span: Span) -> Vec<core::Expr> {
        self.passed
            .iter()
            .flat_map(|(b, p)| {
                [
                    core::Expr::Var(b.clone(), span),
                    core::Expr::Var(p.clone(), span),
                ]
            })
            .collect()
    }
}

/// A function `\f x -> …` (`\bind pure f x -> …` for a
/// [`TraversalMonad::Passed`] monad) traversing `type_name`: each
/// constructor's fields that hold the parameter are traversed in order
/// through the monad's `>>=`, then `pure` rebuilds the constructor. A field
/// of type `a` is `f a_i`; a nested or recursive one (`Tree a`, `[a]`,
/// `Maybe a`) goes through that type's own generated traversal.
///
/// The stock-derived `traverse` is one generic body with no `Applicative`
/// to dispatch on: it applied `f` to a recursive field and could not
/// short-circuit at `Maybe` or branch at lists (#53). `None` when a field
/// is of a shape this does not walk, or the monad's operations are unknown.
fn derived_traversal_fn(
    ctx: &mut LowerContext,
    type_name: Symbol,
    monad: &TraversalMonad,
    span: Span,
) -> Option<core::Expr> {
    let key = (type_name, monad.key());
    if let Some(v) = ctx.traversal_specs.get(&key) {
        return Some(core::Expr::Var(v.clone(), span));
    }
    if !traversal_supported(ctx, type_name, &mut FxHashSet::default()) {
        return None;
    }
    if let TraversalMonad::Closed(t) = monad {
        traversal_ops(ctx, t, span)?;
    }
    let (param, cons) = traversal_shape(ctx, type_name, span)?;
    let spec = ctx.fresh_var(&format!("$trav_{type_name}"), Ty::Error, span);
    ctx.traversal_specs.insert(key, spec.clone());
    let passed = match monad {
        TraversalMonad::Passed => Some((
            ctx.fresh_var("$trav_bind", Ty::Error, span),
            ctx.fresh_var("$trav_pure", Ty::Error, span),
        )),
        TraversalMonad::Closed(_) => None,
    };
    let params = TraversalParams {
        monad: monad.clone(),
        passed,
        f: ctx.fresh_var("$trav_f", Ty::Error, span),
    };
    let x = ctx.fresh_var("$trav_c", Ty::Error, span);
    let mut alts = Vec::new();
    for (con_expr, data_con, fields) in cons {
        let binders: Vec<Var> = fields
            .iter()
            .map(|_| ctx.fresh_var("$trav_a", Ty::Error, span))
            .collect();
        let mut steps: Vec<(Var, core::Expr)> = Vec::new();
        let mut con_args = Vec::new();
        for (b, ty) in binders.iter().zip(&fields) {
            let field = core::Expr::Var(b.clone(), span);
            let f_expr = core::Expr::Var(params.f.clone(), span);
            match field_traversal(ctx, ty, &param, &f_expr, &params, span)? {
                Some(g) => {
                    let r = ctx.fresh_var("$trav_r", Ty::Error, span);
                    con_args.push(core::Expr::Var(r.clone(), span));
                    steps.push((r, core::Expr::App(Box::new(g), Box::new(field), span)));
                }
                None => con_args.push(field),
            }
        }
        let built = con_args.into_iter().fold(con_expr, |acc, a| {
            core::Expr::App(Box::new(acc), Box::new(a), span)
        });
        let (_, pure_e) = params.ops(ctx, span)?;
        let mut body = core::Expr::App(Box::new(pure_e), Box::new(built), span);
        for (r, action) in steps.into_iter().rev() {
            let (bind_e, _) = params.ops(ctx, span)?;
            body = core::Expr::App(
                Box::new(core::Expr::App(Box::new(bind_e), Box::new(action), span)),
                Box::new(core::Expr::Lam(r, Box::new(body), span)),
                span,
            );
        }
        alts.push(Alt {
            con: AltCon::DataCon(data_con),
            binders,
            rhs: body,
        });
    }
    let case = core::Expr::Case(
        Box::new(core::Expr::Var(x.clone(), span)),
        alts,
        Ty::Error,
        span,
    );
    let mut lambda_params: Vec<Var> = params
        .passed
        .iter()
        .flat_map(|(b, p)| [b.clone(), p.clone()])
        .collect();
    lambda_params.push(params.f);
    lambda_params.push(x);
    let lam = lambda_params
        .into_iter()
        .rev()
        .fold(case, |body, v| core::Expr::Lam(v, Box::new(body), span));
    ctx.traversal_spec_binds
        .push(Bind::NonRec(spec.clone(), Box::new(lam)));
    Some(core::Expr::Var(spec, span))
}

/// How a generated traversal walks a field of type `ty`: `Some(None)` when
/// the field does not hold the parameter (it is kept as is), `Some(Some(g))`
/// with `g` the function to traverse it with.
fn field_traversal(
    ctx: &mut LowerContext,
    ty: &Ty,
    param: &bhc_types::TyVar,
    f: &core::Expr,
    params: &TraversalParams,
    span: Span,
) -> Option<Option<core::Expr>> {
    if !mentions_tyvar(ty, param) {
        return Some(None);
    }
    if matches!(ty, Ty::Var(v) if v.id == param.id) {
        return Some(Some(f.clone()));
    }
    let (head, args) = traversable_head(ty)?;
    let inner = (*args.last()?).clone();
    let g = field_traversal(ctx, &inner, param, f, params, span)??;
    let spec = derived_traversal_fn(ctx, head, &params.monad, span)?;
    // `\y -> spec [bind pure] g y`
    let y = ctx.fresh_var("$trav_y", Ty::Error, span);
    let mut args = params.leading_args(span);
    args.push(g);
    args.push(core::Expr::Var(y.clone(), span));
    let call = args.into_iter().fold(spec, |acc, a| {
        core::Expr::App(Box::new(acc), Box::new(a), span)
    });
    Some(Some(core::Expr::Lam(y, Box::new(call), span)))
}

/// `traverse f c` (and `mapM`, `for`, `forM`, `sequenceA`, `sequence`) over a
/// type with a hand-written `Traversable` instance: that instance's
/// `traverse`, given the `Applicative` dictionary of the call's applicative
/// (its first parameter; see the instance lowering). Closure IO model only,
/// where the monad family is dictionary-passed (#66). `None` for lists,
/// `Maybe`/`Either`, derived instances and types with no instance.
fn lower_user_traversal(
    ctx: &mut LowerContext,
    name: Symbol,
    args: &[&hir::Expr],
    head_ref: &DefRef,
    monad_ty: &Ty,
    span: Span,
) -> LowerResult<Option<core::Expr>> {
    if !io_closure_mode() {
        return Ok(None);
    }
    // A point-free `label = traverse f` arrives without its container (it
    // is eta-expanded only after lowering); the container becomes a lambda
    // parameter. Left to the builtin, the `Tree` was walked as a list.
    let (fn_pos, cont_pos) = match (name.as_str(), args.len()) {
        ("traverse" | "mapM", 1 | 2) => (Some(0), 1),
        ("for" | "forM", 2) => (Some(1), 0),
        ("sequenceA" | "sequence", 0 | 1) => (None, 0),
        _ => return Ok(None),
    };
    let missing_container = args.len() == cont_pos;
    let container_ty = call_arg_ty(ctx, head_ref, args, cont_pos);
    let Some(Ty::App(con_ty, _)) = container_ty else {
        return Ok(None);
    };
    let method = if matches!(con_ty.as_ref(), Ty::Var(_)) {
        traversable_var_method(ctx, &con_ty, span)
    } else {
        let Some(con) = applied_head_name(&con_ty) else {
            return Ok(None);
        };
        if matches!(con.as_str(), "[]" | "List" | "Maybe" | "Either")
            || ctx.derived_traversables.contains_key(&con)
        {
            return Ok(None);
        }
        ctx.instance_own_method(
            Symbol::intern("Traversable"),
            Symbol::intern("traverse"),
            &con_ty,
            span,
        )
    };
    let Some(method) = method else {
        return Ok(None);
    };
    let applicative = Symbol::intern("Applicative");
    let dict = match monad_ty {
        // A variable applicative: the dictionary in scope, or one reached
        // through a superclass (`Monad m =>`). Inside the instance itself the
        // method's own dictionary is registered at a placeholder variable,
        // not the occurrence's, so match by class.
        Ty::Var(_) => ctx
            .dict_known_for_var(applicative, monad_ty, head_ref.span)
            .or_else(|| ctx.dict_in_scope_or_via_superclass(applicative, head_ref.span)),
        _ => ctx.resolve_dictionary(
            &bhc_types::Constraint::new(applicative, monad_ty.clone(), span),
            span,
        ),
    };
    let Some(dict) = dict else {
        if std::env::var("BHC_DBG_TRAV").is_ok() {
            eprintln!(
                "trav {}: no Applicative dictionary at {monad_ty:?}",
                name.as_str()
            );
        }
        return Ok(None);
    };
    let func = match fn_pos {
        Some(pos) => lower_expr(ctx, args[pos])?,
        None => {
            let v = ctx.fresh_var("$trav_id", Ty::Error, span);
            core::Expr::Lam(v.clone(), Box::new(core::Expr::Var(v, span)), span)
        }
    };
    let app = |g: core::Expr, a: core::Expr| core::Expr::App(Box::new(g), Box::new(a), span);
    if missing_container {
        let c = ctx.fresh_var("$trav_c", Ty::App(con_ty, Box::new(Ty::Error)), span);
        let call = app(
            app(app(method, dict), func),
            core::Expr::Var(c.clone(), span),
        );
        return Ok(Some(core::Expr::Lam(c, Box::new(call), span)));
    }
    let cont = lower_expr(ctx, args[cont_pos])?;
    Ok(Some(app(app(app(method, dict), func), cont)))
}

/// `traverse` at the container variable `t`, from the `Traversable t`
/// dictionary in scope: a function of the `Applicative` dictionary.
fn traversable_var_method(ctx: &LowerContext, t: &Ty, span: Span) -> Option<core::Expr> {
    if !crate::dictionary::foldable_dicts_enabled() {
        return None;
    }
    let traversable = Symbol::intern("Traversable");
    let dict = ctx.dict_for_exact_var(traversable, t, span).or_else(|| {
        ctx.lookup_untyped_dict(traversable)
            .map(|v| core::Expr::Var(v, span))
    })?;
    let slot = nullary_var("$sel_2", span);
    Some(core::Expr::App(Box::new(slot), Box::new(dict), span))
}

/// The `Monoid` dictionary of a list, which is a builtin instance with no
/// dictionary in the registry: `(semigroup, mempty, mappend, mconcat)` with
/// the semigroup `((<>), sconcat)`, as a derived dictionary is laid out,
/// built from `(++)`, `[]` and `concat`. `None` for any other type.
pub(crate) fn list_monoid_dict(ty: &Ty, span: Span) -> Option<core::Expr> {
    let is_list = match ty {
        Ty::List(_) => true,
        Ty::App(f, _) => matches!(f.as_ref(), Ty::Con(c) if c.name.as_str() == "[]"),
        _ => false,
    };
    if !is_list {
        return None;
    }
    let app = |a: core::Expr, b: core::Expr| core::Expr::App(Box::new(a), Box::new(b), span);
    let semigroup = app(
        app(nullary_var("(,)", span), nullary_var("++", span)),
        nullary_var("concat", span),
    );
    Some(app(
        app(
            app(
                app(nullary_var("(,,,)", span), semigroup),
                nullary_var("[]", span),
            ),
            nullary_var("++", span),
        ),
        nullary_var("concat", span),
    ))
}

/// The `foldMap` of the `Foldable` instance at `con_ty`, if it has one.
fn user_fold_map_method(ctx: &mut LowerContext, con_ty: &Ty, span: Span) -> Option<core::Expr> {
    // A container variable is no instance's: it matched whichever came first.
    if matches!(con_ty, Ty::Var(_)) {
        return None;
    }
    ctx.instance_own_method(
        Symbol::intern("Foldable"),
        Symbol::intern("foldMap"),
        con_ty,
        span,
    )
}

/// The `Monoid` dictionary a user `foldMap` is called with, at `monoid_ty`.
fn fold_map_monoid_dict(
    ctx: &mut LowerContext,
    monoid_ty: &Ty,
    head_span: Span,
    span: Span,
) -> Option<core::Expr> {
    let monoid = Symbol::intern("Monoid");
    let dict = match monoid_ty {
        Ty::Var(_) => ctx
            .dict_known_for_var(monoid, monoid_ty, head_span)
            .or_else(|| ctx.dict_in_scope_or_via_superclass(monoid, head_span)),
        _ => ctx.resolve_dictionary(
            &bhc_types::Constraint::new(monoid, monoid_ty.clone(), span),
            span,
        ),
    };
    dict.or_else(|| list_monoid_dict(monoid_ty, span))
}

/// `foldMap g` without its container, at a type whose hand-written instance
/// defines `foldMap`: `\c -> foldMap@T dict g c`. Rose trees write
/// `foldMap f (Rose a rs) = f a <> foldMap (foldMap f) rs`; the inner
/// `foldMap f` went to the list builtin, which walked each `Rose` as a cons
/// cell and kept only the root. Under either IO model.
fn try_lower_user_fold_map_partial(
    ctx: &mut LowerContext,
    f: &hir::Expr,
    g: &hir::Expr,
    span: Span,
) -> LowerResult<Option<core::Expr>> {
    let Expr::Var(head_ref) = f else {
        return Ok(None);
    };
    if ctx.is_local_value_def(head_ref.def_id) {
        return Ok(None);
    }
    let Some(name) = ctx.lookup_var(head_ref.def_id).map(|v| v.name) else {
        return Ok(None);
    };
    if !matches!(
        name.as_str(),
        "foldMap" | "Data.Foldable.foldMap" | "Prelude.foldMap"
    ) {
        return Ok(None);
    }
    let Some(Ty::Fun(container_ty, monoid_ty)) = ctx.resolved_expr_ty_opt(span) else {
        return Ok(None);
    };
    let con_ty = match container_ty.as_ref() {
        Ty::App(con_ty, _) if applied_head_name(con_ty).is_some() => con_ty.as_ref().clone(),
        _ => return Ok(None),
    };
    if matches!(
        applied_head_name(&con_ty)
            .map(|n| n.as_str().to_string())
            .as_deref(),
        Some("[]" | "List" | "Maybe")
    ) || !defines_fold_map(ctx, &con_ty)
    {
        return Ok(None);
    }
    let Some(method) = user_fold_map_method(ctx, &con_ty, span) else {
        return Ok(None);
    };
    let Some(dict) = fold_map_monoid_dict(ctx, &monoid_ty, head_ref.span, span) else {
        return Ok(None);
    };
    let g = lower_expr(ctx, g)?;
    let c = ctx.fresh_var("$fold_map_c", container_ty.as_ref().clone(), span);
    let app = |a: core::Expr, b: core::Expr| core::Expr::App(Box::new(a), Box::new(b), span);
    let call = app(app(app(method, dict), g), core::Expr::Var(c.clone(), span));
    Ok(Some(core::Expr::Lam(c, Box::new(call), span)))
}

/// `foldMap g c` where `c`'s type has a hand-written `Foldable` instance
/// that defines `foldMap`: a call of that method with the `Monoid`
/// dictionary of the result type first, as the instance method expects
/// (#183). `None` for any other call, and when no dictionary resolves.
/// Under either IO model: the method takes that dictionary in both.
fn try_lower_user_fold_map(
    ctx: &mut LowerContext,
    f: &hir::Expr,
    x: &hir::Expr,
    span: Span,
) -> LowerResult<Option<core::Expr>> {
    let Expr::App(head, g, _) = f else {
        return Ok(None);
    };
    let Expr::Var(head_ref) = head.as_ref() else {
        return Ok(None);
    };
    let Some(name) = ctx.lookup_var(head_ref.def_id).map(|v| v.name) else {
        return Ok(None);
    };
    if name.as_str().rsplit('.').next() != Some("foldMap") {
        return Ok(None);
    }
    // The container's type constructor; a variable head would match
    // whichever instance comes first.
    let con_ty = match ctx
        .resolved_expr_ty_opt(x.span())
        .or_else(|| try_infer_arg_type(ctx, x))
    {
        Some(Ty::App(con_ty, _)) if applied_head_name(&con_ty).is_some() => *con_ty,
        _ => return Ok(None),
    };
    if matches!(
        applied_head_name(&con_ty)
            .map(|n| n.as_str().to_string())
            .as_deref(),
        Some("[]" | "List" | "Maybe")
    ) {
        return Ok(None);
    }
    let Some(method) = user_fold_map_method(ctx, &con_ty, span) else {
        return Ok(None);
    };
    // The monoid: the call's result type, else `g`'s result type.
    let result_ty = ctx.resolved_expr_ty_opt(span).or_else(|| {
        match ctx
            .resolved_expr_ty_opt(g.span())
            .or_else(|| try_infer_arg_type(ctx, g))?
        {
            Ty::Fun(_, r) => Some(*r),
            _ => None,
        }
    });
    let Some(monoid_ty) = result_ty else {
        return Ok(None);
    };
    let Some(dict) = fold_map_monoid_dict(ctx, &monoid_ty, head_ref.span, span) else {
        return Ok(None);
    };
    let g = lower_expr(ctx, g)?;
    let c = lower_expr(ctx, x)?;
    let app = |a: core::Expr, b: core::Expr| core::Expr::App(Box::new(a), Box::new(b), span);
    Ok(Some(app(app(app(method, dict), g), c)))
}

/// `traverse`/`mapM`/`for`/`forM`/`sequenceA`/`sequence` (and their `_`
/// forms) over a container with a generated traversal
/// ([`derived_traversal_fn`]): a stock-derived `Traversable` of this module
/// or a `Maybe` at any monad, a list at the list monad (other list
/// traversals keep the fold in [`lower_monadic_traversal_spine`]).
fn lower_generated_traversal(
    ctx: &mut LowerContext,
    name: Symbol,
    args: &[&hir::Expr],
    head_ref: &DefRef,
    monad_ty: &Ty,
    span: Span,
) -> LowerResult<Option<core::Expr>> {
    let (collect, fn_pos, cont_pos, n_args) = match name.as_str() {
        "traverse" | "mapM" => (true, Some(0), 1, 2),
        "traverse_" | "mapM_" => (false, Some(0), 1, 2),
        "for" | "forM" => (true, Some(1), 0, 2),
        "for_" | "forM_" => (false, Some(1), 0, 2),
        "sequenceA" | "sequence" => (true, None, 0, 1),
        "sequenceA_" | "sequence_" => (false, None, 0, 1),
        _ => return Ok(None),
    };
    // A `Map`, under the closure IO model: its elements are traversed as a
    // list and the result takes their place. Left to the list loop, the tree
    // was read as cons cells.
    if collect && io_closure_mode() && (args.len() == n_args || args.len() == cont_pos) {
        if let Some(container_ty) = call_arg_ty(ctx, head_ref, args, cont_pos) {
            let is_map = traversable_head(&container_ty).is_some_and(|(head, _)| {
                matches!(
                    runtime_container_elems(head.as_str()),
                    Some("Data.Map.elems" | "Data.IntMap.elems")
                )
            });
            if is_map {
                let positions = (fn_pos, cont_pos);
                return lower_map_traversal(ctx, args, positions, &container_ty, monad_ty, span);
            }
        }
    }
    if args.len() != n_args {
        return Ok(None);
    }
    let container_ty = ctx.resolved_expr_ty_opt(args[cont_pos].span()).or_else(|| {
        let mut t = ctx.resolved_expr_ty_opt(head_ref.span)?;
        for _ in 0..cont_pos {
            match t {
                Ty::Fun(_, r) => t = *r,
                _ => return None,
            }
        }
        match t {
            Ty::Fun(p, _) => Some(*p),
            _ => None,
        }
    });
    let Some((container, _)) = container_ty.as_ref().and_then(traversable_head) else {
        return Ok(None);
    };
    let list_monad = matches!(
        applied_head_name(monad_ty)
            .map(|n| n.as_str().to_string())
            .as_deref(),
        Some("[]" | "List")
    );
    let handled = match container.as_str() {
        "List" => list_monad,
        "Maybe" => true,
        _ => ctx.derived_traversables.contains_key(&container),
    };
    if !handled {
        return Ok(None);
    }
    let monad = TraversalMonad::of(monad_ty);
    let Some((bind_e, pure_e)) = traversal_ops(ctx, monad_ty, span) else {
        return Ok(None);
    };
    let Some(mut spec) = derived_traversal_fn(ctx, container, &monad, span) else {
        return Ok(None);
    };
    let passed = matches!(monad, TraversalMonad::Passed);
    // The call's type, from the traversal's own instantiated type: a result
    // with an untyped element printed `[P Int]` as addresses.
    if let (core::Expr::Var(v, _), Some(head_ty)) =
        (&mut spec, ctx.resolved_expr_ty_opt(head_ref.span))
    {
        let traversal_ty = match (fn_pos, head_ty) {
            (Some(0), t) => t,
            (Some(_), Ty::Fun(cont_ty, rest)) => match *rest {
                Ty::Fun(fn_ty, res) => Ty::Fun(fn_ty, Box::new(Ty::Fun(cont_ty, res))),
                _ => Ty::Error,
            },
            (None, t) => Ty::Fun(Box::new(Ty::Error), Box::new(t)),
            _ => Ty::Error,
        };
        // after the `bind` and `pure` parameters, when passed
        let untyped = |t: Ty| Ty::Fun(Box::new(Ty::Error), Box::new(t));
        v.ty = if passed {
            untyped(untyped(traversal_ty))
        } else {
            traversal_ty
        };
        // `show` reads a list result as `Ty::List`, not `[] a`.
        v.ty = crate::context::canonical_list_spelling(&v.ty);
        if std::env::var("BHC_DBG_TRAV").is_ok() {
            eprintln!(
                "trav {}: generated {} :: {:?}",
                name.as_str(),
                v.name.as_str(),
                v.ty
            );
        }
    }
    let func = match fn_pos {
        Some(pos) => lower_expr(ctx, args[pos])?,
        None => {
            let v = ctx.fresh_var("$trav_id", Ty::Error, span);
            core::Expr::Lam(v.clone(), Box::new(core::Expr::Var(v, span)), span)
        }
    };
    let cont = lower_expr(ctx, args[cont_pos])?;
    let mut call_args = if passed {
        vec![bind_e, pure_e]
    } else {
        Vec::new()
    };
    call_args.push(func);
    call_args.push(cont);
    let call = call_args.into_iter().fold(spec, |acc, a| {
        core::Expr::App(Box::new(acc), Box::new(a), span)
    });
    if collect {
        return Ok(Some(call));
    }
    let Some((bind_e, pure_e)) = traversal_ops(ctx, monad_ty, span) else {
        return Ok(None);
    };
    let ignored = ctx.fresh_var("$trav_ignored", Ty::Error, span);
    let unit = core::Expr::App(Box::new(pure_e), Box::new(nullary_var("()", span)), span);
    Ok(Some(core::Expr::App(
        Box::new(core::Expr::App(Box::new(bind_e), Box::new(call), span)),
        Box::new(core::Expr::Lam(ignored, Box::new(unit), span)),
        span,
    )))
}

/// `traverse f m` at a `Map` or `IntMap` `m`, whose argument positions are
/// `fn_pos` (absent for `sequence`) and `cont_pos`:
///
/// ```text
/// traverse f (elems m) >>= \ys -> pure (m with the elements ys)
/// ```
///
/// Without its container (`relabel = traverse f`), a function of it.
fn lower_map_traversal(
    ctx: &mut LowerContext,
    args: &[&hir::Expr],
    (fn_pos, cont_pos): (Option<usize>, usize),
    container_ty: &Ty,
    monad_ty: &Ty,
    span: Span,
) -> LowerResult<Option<core::Expr>> {
    let app = |f: core::Expr, x: core::Expr| core::Expr::App(Box::new(f), Box::new(x), span);
    let monad = TraversalMonad::of(monad_ty);
    let Some((bind, pure)) = traversal_ops(ctx, monad_ty, span) else {
        return Ok(None);
    };
    let Some(list_traversal) = derived_traversal_fn(ctx, Symbol::intern("List"), &monad, span)
    else {
        return Ok(None);
    };
    let map = ctx.fresh_var("$trav_map", container_ty.clone(), span);
    let map_ref = core::Expr::Var(map.clone(), span);
    let Some(elems) = foldable_list(ctx, container_ty, map_ref.clone(), span) else {
        return Ok(None);
    };
    let ys = ctx.fresh_var("$trav_ys", Ty::Error, span);
    let ys_ref = core::Expr::Var(ys.clone(), span);
    let Some(filled) = refill_container(ctx, container_ty, map_ref, ys_ref, span) else {
        return Ok(None);
    };
    let func = match fn_pos {
        Some(pos) => lower_expr(ctx, args[pos])?,
        None => {
            let v = ctx.fresh_var("$trav_id", Ty::Error, span);
            core::Expr::Lam(v.clone(), Box::new(core::Expr::Var(v, span)), span)
        }
    };
    let mut traversal = list_traversal;
    if matches!(monad, TraversalMonad::Passed) {
        traversal = app(app(traversal, bind.clone()), pure.clone());
    }
    let traversed = app(app(traversal, func), elems);
    let rebuild = core::Expr::Lam(ys, Box::new(app(pure, filled)), span);
    let body = app(app(bind, traversed), rebuild);
    let Some(container) = args.get(cont_pos) else {
        return Ok(Some(core::Expr::Lam(map, Box::new(body), span)));
    };
    let container = lower_expr(ctx, container)?;
    Ok(Some(core::Expr::Let(
        Box::new(Bind::NonRec(map, Box::new(container))),
        Box::new(body),
        span,
    )))
}

/// `System.IO.withFile`, as Core:
///
/// ```text
/// withFile = \path mode action -> bracket (openFile path mode) hClose action
/// ```
///
/// It had a type and no implementation, so a program that used it stopped
/// at the call. `bracket` closes the handle whether the action returns or
/// throws.
fn with_file(ctx: &mut LowerContext, span: Span) -> core::Expr {
    let var = |v: &Var| core::Expr::Var(v.clone(), span);
    let app = |f: core::Expr, x: core::Expr| core::Expr::App(Box::new(f), Box::new(x), span);
    let path = ctx.fresh_var("$wf_path", Ty::Error, span);
    let mode = ctx.fresh_var("$wf_mode", Ty::Error, span);
    let action = ctx.fresh_var("$wf_action", Ty::Error, span);
    let open = app(app(nullary_var("openFile", span), var(&path)), var(&mode));
    let body = app(
        app(
            app(nullary_var("bracket", span), open),
            nullary_var("hClose", span),
        ),
        var(&action),
    );
    [action, mode, path].into_iter().fold(body, |inner, param| {
        core::Expr::Lam(param, Box::new(inner), span)
    })
}

fn nullary_var(name: &str, span: Span) -> core::Expr {
    core::Expr::Var(
        Var {
            name: Symbol::intern(name),
            id: VarId::new(0),
            ty: Ty::Error,
            checked_ty: Ty::Error,
        },
        span,
    )
}

/// `mapM_`, `forM_`, `mapM`, `forM`, `traverse`, `traverse_`, `sequence` and
/// `sequence_` at a monad that is NOT run eagerly.
///
/// codegen lowers `mapM_ f xs` to `map f xs` and returns null. That is right
/// for bhc's IO, where building an action IS running it — and wrong everywhere
/// else: at `ParsecT` each `f x` is a parser VALUE, so mapping builds a list of
/// parsers that nobody runs, and the null travels on as the action. pandoc's
/// `checkNotes` and `reportLogMessages` end in `mapM_`, so `readMarkdown`
/// segfaulted on an EMPTY document.
///
/// Rewritten to a fold through the monad's own `>>=` and `pure`. `foldr` is
/// fine to build the chain in any order: constructing an action of a
/// non-eager monad has no effect.
/// What `lower_monadic_lift` does with the bound results.
#[derive(Clone, Copy)]
enum MonadicShape {
    /// `pure ()` — `void`.
    Unit,
    /// `pure (f v1 .. vn)` — `liftM`, `liftM2`.
    ApplyFn,
}

/// `void a`, `liftM f a`, `liftM2 f a b` at a monad codegen does not run
/// eagerly: bind each action in order, then `pure` the result.
fn lower_monadic_lift(
    ctx: &mut LowerContext,
    args: &[&hir::Expr],
    n_actions: usize,
    shape: MonadicShape,
    head_span: Span,
    span: Span,
) -> LowerResult<Option<core::Expr>> {
    let m_dbg = dispatch_dbg();
    let Some(monad_ty) = traversal_monad_ty(ctx, span, head_span, args.len()) else {
        if m_dbg {
            eprintln!("[lift] no monad type for {} args", args.len());
        }
        return Ok(None);
    };
    // `void` needs a functor only: `Functor f =>` has no `>>=`.
    if let (MonadicShape::Unit, Ty::Var(_), true) = (&shape, &monad_ty, io_closure_mode()) {
        let Some(fmap_e) = ctx.select_method_via_superclass(
            Symbol::intern("Functor"),
            Symbol::intern("fmap"),
            span,
        ) else {
            return Ok(None);
        };
        let ignored = ctx.fresh_var("$lift_ignored", Ty::Error, span);
        let unit = core::Expr::Lam(ignored, Box::new(nullary_var("()", span)), span);
        let action = lower_expr(ctx, args[0])?;
        let mapped = core::Expr::App(Box::new(fmap_e), Box::new(unit), span);
        return Ok(Some(core::Expr::App(
            Box::new(mapped),
            Box::new(action),
            span,
        )));
    }
    let Some((bind_e, pure_e)) = combinator_monad_ops(ctx, &monad_ty, span) else {
        if m_dbg {
            eprintln!("[lift] declined at {}", dbg_ty(&monad_ty));
        }
        return Ok(None);
    };
    // The actions are the LAST `n_actions` arguments; anything before them is
    // the function `liftM`/`liftM2` applies.
    let split = args.len() - n_actions;
    let fn_core = match shape {
        MonadicShape::ApplyFn => Some(lower_expr(ctx, args[0])?),
        MonadicShape::Unit => None,
    };
    let mut action_cores = Vec::with_capacity(n_actions);
    for a in &args[split..] {
        action_cores.push(lower_expr(ctx, a)?);
    }
    let binders: Vec<Var> = (0..n_actions)
        .map(|i| ctx.fresh_var(&format!("$lift_v{i}"), Ty::Error, span))
        .collect();
    let result = match shape {
        MonadicShape::Unit => nullary_var("()", span),
        MonadicShape::ApplyFn => {
            let mut e = fn_core.expect("ApplyFn always lowers its function");
            for b in &binders {
                e = core::Expr::App(
                    Box::new(e),
                    Box::new(core::Expr::Var(b.clone(), span)),
                    span,
                );
            }
            e
        }
    };
    let mut body = core::Expr::App(Box::new(pure_e), Box::new(result), span);
    for (action, binder) in action_cores.into_iter().zip(binders).rev() {
        body = core::Expr::App(
            Box::new(core::Expr::App(
                Box::new(bind_e.clone()),
                Box::new(action),
                span,
            )),
            Box::new(core::Expr::Lam(binder, Box::new(body), span)),
            span,
        );
    }
    // The chain of lambdas carries no type, and `print` chooses how to show a
    // value from its type: name the result at the type the checker gave the
    // application, or `print (liftA2 (+) (Just 1) (Just 2))` showed an
    // address.
    let result_ty = ctx.resolved_expr_ty_opt(head_span).and_then(|mut t| {
        for _ in 0..args.len() {
            match t {
                Ty::Fun(_, r) => t = *r,
                _ => return None,
            }
        }
        Some(t)
    });
    if let Some(ty) = result_ty.filter(Ty::is_ground) {
        let r = ctx.fresh_var(
            "$lift_r",
            crate::context::canonical_list_spelling(&ty),
            span,
        );
        body = core::Expr::Let(
            Box::new(Bind::NonRec(r.clone(), Box::new(body))),
            Box::new(core::Expr::Var(r, span)),
            span,
        );
    }
    Ok(Some(body))
}

/// A list traversal at an Applicative with no `>>=` of its own, through its
/// `pure`, `fmap` and `<*>`:
///
/// ```text
/// traverse f xs  = foldr (\x acc -> (:) <$> f x <*> acc) (pure []) xs
/// traverse_ f xs = foldr (\x acc -> (\_ r -> r) <$> f x <*> acc) (pure ()) xs
/// ```
///
/// (`sequenceA`/`sequenceA_` with `f` the identity). `None` unless the
/// container is a list and the instance has all three methods.
#[allow(clippy::too_many_arguments)]
fn lower_applicative_list_traversal(
    ctx: &mut LowerContext,
    args: &[&hir::Expr],
    applicative_ty: &Ty,
    collect: bool,
    elems: bool,
    flipped: bool,
    missing_list: bool,
    head_span: Span,
    span: Span,
) -> LowerResult<Option<core::Expr>> {
    // Closure IO model only: the eager model runs an IO action as it is
    // built, so composing them through `<*>` loses their order and output.
    // An applicative that is still a variable takes its methods from the
    // in-scope dictionary (a hand-written `traverse`'s `Applicative f`).
    let at_var = matches!(applicative_ty, Ty::Var(_));
    if !io_closure_mode() || (applied_head_name(applicative_ty).is_none() && !at_var) {
        return Ok(None);
    }
    // The container: an argument, or (`traverse g` point-free, as async's
    // `mapConcurrently f = runConcurrently . traverse (Concurrently . f)`)
    // a lambda parameter.
    let (f_h, list_h) = match (elems, flipped, missing_list, args) {
        (true, _, false, [list]) => (None, Some(*list)),
        (true, _, true, []) => (None, None),
        (false, false, false, [f, list]) => (Some(*f), Some(*list)),
        (false, false, true, [f]) => (Some(*f), None),
        (false, true, false, [list, f]) => (Some(*f), Some(*list)),
        _ => return Ok(None),
    };
    // A list, or a container type bhc cannot tell (a `Traversable t =>`
    // variable, which is not dictionary-passed and is a list in practice,
    // as for the builtin `traverse`).
    let list_like = |t: &Ty| match t {
        Ty::List(_) | Ty::Var(_) => true,
        Ty::App(f, _) => matches!(
            applied_head_name(f)
                .map(|n| n.as_str().to_string())
                .as_deref(),
            None | Some("[]" | "List")
        ),
        _ => false,
    };
    let container_ty = list_h
        .and_then(|list| ctx.resolved_expr_ty_opt(list.span()))
        .or_else(|| {
            // Read off the traversal's own type: after the function, if it
            // takes one first.
            let Ty::Fun(first, rest) = ctx.resolved_expr_ty_opt(head_span)? else {
                return None;
            };
            if elems || flipped {
                return Some(*first);
            }
            match *rest {
                Ty::Fun(container, _) => Some(*container),
                _ => None,
            }
        });
    let other_container = container_ty.clone().filter(|t| !list_like(t));
    let resolve = |ctx: &mut LowerContext, name: &str, class: &str| {
        if at_var {
            // By the applicative's own variable first: in an instance with
            // `Traversable f` in its context, the nearest `Functor` in scope
            // is the container's.
            select_method_at_var(ctx, class, name, applicative_ty, head_span).or_else(|| {
                ctx.select_method_via_superclass(
                    Symbol::intern(class),
                    Symbol::intern(name),
                    head_span,
                )
            })
        } else {
            ctx.resolve_method_at_concrete_type(
                Symbol::intern(name),
                Symbol::intern(class),
                applicative_ty,
                span,
            )
        }
    };
    let (Some(pure_e), Some(ap_e), Some(fmap_e)) = (
        resolve(ctx, "pure", "Applicative"),
        resolve(ctx, "<*>", "Applicative"),
        resolve(ctx, "fmap", "Functor"),
    ) else {
        return Ok(None);
    };
    let f_core = match f_h {
        Some(f) => Some(lower_expr(ctx, f)?),
        None => None,
    };
    let missing = list_h
        .is_none()
        .then(|| ctx.fresh_var("$atrav_xs", Ty::Error, span));
    // Over `Maybe`, `Either e`, a pair or a `Map`: the container itself is a
    // parameter, so that its shape is kept beside its elements. These went
    // on to the list fold, which read a `Just` as a cons cell.
    if let Some(container_ty) = other_container {
        let c = ctx.fresh_var("$atrav_c", container_ty.clone(), span);
        let container = core::Expr::Var(c.clone(), span);
        let ops = ApplicativeOps {
            pure_e,
            ap_e,
            fmap_e,
        };
        let Some(body) = applicative_container_traversal(
            ctx,
            &ops,
            f_core,
            &container_ty,
            &container,
            collect,
            span,
        ) else {
            return Ok(None);
        };
        return Ok(Some(match list_h {
            Some(list) => {
                let list = lower_expr(ctx, list)?;
                core::Expr::Let(
                    Box::new(Bind::NonRec(c, Box::new(list))),
                    Box::new(body),
                    span,
                )
            }
            None => core::Expr::Lam(c, Box::new(body), span),
        }));
    }
    let list_core = match (list_h, &missing) {
        (Some(list), _) => {
            let container = lower_expr(ctx, list)?;
            let evident = (!collect)
                .then(|| ctx.resolved_expr_ty_opt(list.span()))
                .flatten()
                .filter(|t| is_evident_foldable(ctx, t, span));
            match evident {
                Some(t) => match foldable_list(ctx, &t, container, span) {
                    Some(elements) => elements,
                    None => return Ok(None),
                },
                None => container,
            }
        }
        (None, Some(v)) => core::Expr::Var(v.clone(), span),
        (None, None) => return Ok(None),
    };
    let ops = ApplicativeOps {
        pure_e,
        ap_e,
        fmap_e,
    };
    let traversal = applicative_list_fold(ctx, &ops, f_core, list_core, collect, span);
    Ok(Some(match missing {
        Some(v) => core::Expr::Lam(v, Box::new(traversal), span),
        None => traversal,
    }))
}

/// The method `name` of the `class` dictionary in scope for the type variable
/// `ty` itself, whatever other dictionaries of the class there are.
fn select_method_at_var(
    ctx: &LowerContext,
    class: &str,
    name: &str,
    ty: &Ty,
    span: Span,
) -> Option<core::Expr> {
    let class = Symbol::intern(class);
    let dict = ctx
        .dict_for_exact_var(class, ty, span)
        .or_else(|| ctx.dict_known_for_var(class, ty, span))?;
    let info = ctx.class_registry().lookup_class(class)?;
    let method = info.methods.iter().position(|m| m.as_str() == name)?;
    let selector = nullary_var(&format!("$sel_{}", info.superclasses.len() + method), span);
    Some(core::Expr::App(Box::new(selector), Box::new(dict), span))
}

/// An applicative's methods, as Core.
struct ApplicativeOps {
    pure_e: core::Expr,
    ap_e: core::Expr,
    fmap_e: core::Expr,
}

/// The fold of [`lower_applicative_list_traversal`] over `list`, running `f`
/// at each element (the elements themselves without it), keeping the results
/// if `collect`.
fn applicative_list_fold(
    ctx: &mut LowerContext,
    ops: &ApplicativeOps,
    f: Option<core::Expr>,
    list: core::Expr,
    collect: bool,
    span: Span,
) -> core::Expr {
    let app = |g: core::Expr, a: core::Expr| core::Expr::App(Box::new(g), Box::new(a), span);
    let x = ctx.fresh_var("$atrav_x", Ty::Error, span);
    let acc = ctx.fresh_var("$atrav_acc", Ty::Error, span);
    let action = match f {
        Some(f) => app(f, core::Expr::Var(x.clone(), span)),
        None => core::Expr::Var(x.clone(), span),
    };
    let (combine, empty) = if collect {
        (nullary_var(":", span), nullary_var("[]", span))
    } else {
        let ignored = ctx.fresh_var("$atrav_i", Ty::Error, span);
        let rest = ctx.fresh_var("$atrav_r", Ty::Error, span);
        (
            core::Expr::Lam(
                ignored,
                Box::new(core::Expr::Lam(
                    rest.clone(),
                    Box::new(core::Expr::Var(rest, span)),
                    span,
                )),
                span,
            ),
            nullary_var("()", span),
        )
    };
    let step = core::Expr::Lam(
        x,
        Box::new(core::Expr::Lam(
            acc.clone(),
            Box::new(app(
                app(
                    ops.ap_e.clone(),
                    app(app(ops.fmap_e.clone(), combine), action),
                ),
                core::Expr::Var(acc, span),
            )),
            span,
        )),
        span,
    );
    let foldr = nullary_var("foldr", span);
    app(app(app(foldr, step), app(ops.pure_e.clone(), empty)), list)
}

/// `traverse f c` for a `c` that is no list, through `pure`, `fmap` and
/// `<*>`:
///
/// ```text
/// case c of { Nothing -> pure Nothing; Just x -> fmap Just (f x) }
/// case c of { Left e -> pure (Left e); Right x -> fmap Right (f x) }
/// case c of { (a, x) -> fmap ((,) a) (f x) }
/// fmap (\ys -> c with the elements ys) (traverse f (elems c))
/// ```
///
/// With `collect` unset, the list fold over `c`'s elements. `None` for a type
/// with no elements to list or no way to put them back.
fn applicative_container_traversal(
    ctx: &mut LowerContext,
    ops: &ApplicativeOps,
    f: Option<core::Expr>,
    container_ty: &Ty,
    container: &core::Expr,
    collect: bool,
    span: Span,
) -> Option<core::Expr> {
    let app = |g: core::Expr, a: core::Expr| core::Expr::App(Box::new(g), Box::new(a), span);
    if !collect {
        let list = foldable_list(ctx, container_ty, container.clone(), span)?;
        return Some(applicative_list_fold(ctx, ops, f, list, collect, span));
    }
    let act = |x: &Var| {
        let x = core::Expr::Var(x.clone(), span);
        match &f {
            Some(f) => app(f.clone(), x),
            None => x,
        }
    };
    let mapped = |build: core::Expr, x: &Var| app(app(ops.fmap_e.clone(), build), act(x));
    if pair_second(container_ty).is_some() {
        let first = ctx.fresh_var("$atrav_a", Ty::Error, span);
        let x = ctx.fresh_var("$atrav_x", Ty::Error, span);
        let build = app(
            nullary_var("(,)", span),
            core::Expr::Var(first.clone(), span),
        );
        let rhs = mapped(build, &x);
        return Some(case_of_pair(container.clone(), first, x, rhs, span));
    }
    let head = applied_head_name(container_ty)?;
    if let Some(shape) = SumShape::of(head.as_str()) {
        let (empty_name, empty_arity, full_name) = match shape {
            SumShape::Maybe => ("Nothing", 0, "Just"),
            SumShape::Either => ("Left", 1, "Right"),
        };
        let alt_con = |name: &str, tag, arity| {
            AltCon::DataCon(DataCon {
                name: Symbol::intern(name),
                ty_con: TyCon::new(head, Kind::Star),
                tag,
                arity,
            })
        };
        let kept: Vec<Var> = (0..empty_arity)
            .map(|_| ctx.fresh_var("$atrav_e", Ty::Error, span))
            .collect();
        let empty = kept.iter().fold(nullary_var(empty_name, span), |built, v| {
            app(built, core::Expr::Var(v.clone(), span))
        });
        let x = ctx.fresh_var("$atrav_x", Ty::Error, span);
        let alts = vec![
            Alt {
                con: alt_con(empty_name, 0, empty_arity),
                binders: kept,
                rhs: app(ops.pure_e.clone(), empty),
            },
            Alt {
                con: alt_con(full_name, 1, 1),
                rhs: mapped(nullary_var(full_name, span), &x),
                binders: vec![x],
            },
        ];
        return Some(core::Expr::Case(
            Box::new(container.clone()),
            alts,
            Ty::Error,
            span,
        ));
    }
    let elements = foldable_list(ctx, container_ty, container.clone(), span)?;
    let ys = ctx.fresh_var("$atrav_ys", Ty::Error, span);
    let ys_ref = core::Expr::Var(ys.clone(), span);
    let filled = refill_container(ctx, container_ty, container.clone(), ys_ref, span)?;
    let traversed = applicative_list_fold(ctx, ops, f, elements, collect, span);
    let refill = core::Expr::Lam(ys, Box::new(filled), span);
    Some(app(app(ops.fmap_e.clone(), refill), traversed))
}

/// `\mf mx -> mf >>= \g -> mx >>= \v -> pure (g v)` at `monad_ty`: `ap` used
/// as a value, which is how parsec defines `<*>` for `ParsecT`.
fn lower_ap_lambda(ctx: &mut LowerContext, monad_ty: &Ty, span: Span) -> Option<core::Expr> {
    let bind_e = ctx.resolve_method_at_concrete_type(
        Symbol::intern(">>="),
        Symbol::intern("Monad"),
        monad_ty,
        span,
    )?;
    let pure_e = ctx.resolve_method_at_concrete_type(
        Symbol::intern("pure"),
        Symbol::intern("Applicative"),
        monad_ty,
        span,
    )?;
    let mf = ctx.fresh_var("$ap_mf", Ty::Error, span);
    let mx = ctx.fresh_var("$ap_mx", Ty::Error, span);
    let g = ctx.fresh_var("$ap_g", Ty::Error, span);
    let v = ctx.fresh_var("$ap_v", Ty::Error, span);
    let app2 = |h: core::Expr, a: core::Expr, b: core::Expr| {
        core::Expr::App(
            Box::new(core::Expr::App(Box::new(h), Box::new(a), span)),
            Box::new(b),
            span,
        )
    };
    let applied = core::Expr::App(
        Box::new(core::Expr::Var(g.clone(), span)),
        Box::new(core::Expr::Var(v.clone(), span)),
        span,
    );
    let inner = app2(
        bind_e.clone(),
        core::Expr::Var(mx.clone(), span),
        core::Expr::Lam(
            v,
            Box::new(core::Expr::App(Box::new(pure_e), Box::new(applied), span)),
            span,
        ),
    );
    let body = app2(
        bind_e,
        core::Expr::Var(mf.clone(), span),
        core::Expr::Lam(g, Box::new(inner), span),
    );
    Some(core::Expr::Lam(
        mf,
        Box::new(core::Expr::Lam(mx, Box::new(body), span)),
        span,
    ))
}

/// `liftM` or `liftA` at the type whose `Functor` instance is being defined:
/// `instance Functor P where fmap = liftM`.
///
/// Elsewhere both are `fmap`. Here that is the method being defined, so they
/// take base's definitions from the type's other instances:
///
/// ```text
/// liftM f m = m >>= \x -> pure (f x)
/// liftA f a = pure f <*> a
/// ```
///
/// The builtin `liftM` it fell through to is `IO`'s, which applies the
/// function to the action itself.
fn lower_lift_in_functor_instance(ctx: &mut LowerContext, def_ref: &DefRef) -> Option<core::Expr> {
    let span = def_ref.span;
    let name = ctx.lookup_var(def_ref.def_id)?.name;
    let lift = match unqualified_name(name.as_str()) {
        lift @ ("liftM" | "liftA") => lift,
        _ => return None,
    };
    // A program's own `liftM`.
    if ctx.is_local_value_def(def_ref.def_id)
        || ctx.is_local_binder(def_ref.def_id)
        || ctx.lookup_scheme(def_ref.def_id).is_some()
    {
        return None;
    }
    if ctx.current_instance_class()?.as_str() != "Functor" {
        return None;
    }
    // `(a -> b) -> m a -> m b`
    let Ty::Fun(_, rest) = ctx.resolved_expr_ty_opt(span)? else {
        return None;
    };
    let Ty::App(monad_ty, _) = fun_arg(&rest)? else {
        return None;
    };
    // `fmap f (T m) = T (liftM f m)` is the inner monad's `fmap`.
    let instance_head = applied_head_name(ctx.current_instance_type()?)?;
    if applied_head_name(&monad_ty)? != instance_head {
        return None;
    }
    let pure_e = ctx.resolve_method_at_concrete_type(
        Symbol::intern("pure"),
        Symbol::intern("Applicative"),
        &monad_ty,
        span,
    )?;
    let app = |g: core::Expr, a: core::Expr| core::Expr::App(Box::new(g), Box::new(a), span);
    let f = ctx.fresh_var("$lift_f", Ty::Error, span);
    let m = ctx.fresh_var("$lift_m", Ty::Error, span);
    let (f_e, m_e) = (
        core::Expr::Var(f.clone(), span),
        core::Expr::Var(m.clone(), span),
    );
    let body = if lift == "liftM" {
        let bind_e = ctx.resolve_method_at_concrete_type(
            Symbol::intern(">>="),
            Symbol::intern("Monad"),
            &monad_ty,
            span,
        )?;
        let x = ctx.fresh_var("$lift_x", Ty::Error, span);
        let result = app(pure_e, app(f_e, core::Expr::Var(x.clone(), span)));
        app(app(bind_e, m_e), core::Expr::Lam(x, Box::new(result), span))
    } else {
        let ap_e = ctx.resolve_method_at_concrete_type(
            Symbol::intern("<*>"),
            Symbol::intern("Applicative"),
            &monad_ty,
            span,
        )?;
        app(app(ap_e, app(pure_e, f_e)), m_e)
    };
    Some(core::Expr::Lam(
        f,
        Box::new(core::Expr::Lam(m, Box::new(body), span)),
        span,
    ))
}

/// [`lower_lift_in_functor_instance`] for `fmap f m = liftM f m`, where it is
/// applied. Taken for `fmap` as elsewhere, the method called itself forever.
fn try_lower_lift_app_in_functor_instance(
    ctx: &mut LowerContext,
    f: &hir::Expr,
    x: &hir::Expr,
    span: Span,
) -> LowerResult<Option<core::Expr>> {
    let (head, first) = match f {
        hir::Expr::App(head, first, _) => (head.as_ref(), Some(first.as_ref())),
        head => (head, None),
    };
    let hir::Expr::Var(def_ref) = head else {
        return Ok(None);
    };
    let Some(mut lifted) = lower_lift_in_functor_instance(ctx, def_ref) else {
        return Ok(None);
    };
    for arg in first.into_iter().chain([x]) {
        let arg = lower_expr(ctx, arg)?;
        lifted = core::Expr::App(Box::new(lifted), Box::new(arg), span);
    }
    Ok(Some(lifted))
}

/// `liftA2` = `\f ma mb -> ma >>= \a -> mb >>= \b -> pure (f a b)`, at a monad
/// codegen does not run eagerly.
///
/// Built as a VALUE — a three-parameter lambda — so a PARTIAL application works
/// as well as a saturated call. That is the shape that matters: pandoc writes
/// `instance Semigroup a => Semigroup (Future s a) where (<>) = liftA2 (<>)`,
/// and codegen has no `liftA2`, so the RTS stub aborted ("stub: liftA2 not
/// implemented") the moment `inlines1` — `mconcat <$> many1 inline` — folded
/// two `Future`s together.
fn lower_lift_a2_lambda(ctx: &mut LowerContext, monad_ty: &Ty, span: Span) -> Option<core::Expr> {
    // `m a`, `a -> m b`, … stand-ins: a builtin `>>=`/`pure` is chosen by the
    // TYPE on its Var (`value_monad_of_ty`, the transformer stack), so the
    // fallback has to carry one.
    let unknown = Ty::Var(bhc_types::TyVar::new_star(0xFFE1_0000));
    let in_monad = Ty::App(Box::new(monad_ty.clone()), Box::new(unknown.clone()));
    let builtin = |name: &str, ty: Ty| {
        core::Expr::Var(
            Var {
                name: Symbol::intern(name),
                id: VarId::new(0),
                ty,
                checked_ty: Ty::Error,
            },
            span,
        )
    };
    let bind_e = ctx
        .resolve_method_at_concrete_type(
            Symbol::intern(">>="),
            Symbol::intern("Monad"),
            monad_ty,
            span,
        )
        .unwrap_or_else(|| {
            builtin(
                ">>=",
                Ty::Fun(
                    Box::new(in_monad.clone()),
                    Box::new(Ty::Fun(
                        Box::new(Ty::Fun(
                            Box::new(unknown.clone()),
                            Box::new(in_monad.clone()),
                        )),
                        Box::new(in_monad.clone()),
                    )),
                ),
            )
        });
    let pure_e = ctx
        .resolve_method_at_concrete_type(
            Symbol::intern("pure"),
            Symbol::intern("Applicative"),
            monad_ty,
            span,
        )
        .unwrap_or_else(|| {
            builtin(
                "pure",
                Ty::Fun(Box::new(unknown.clone()), Box::new(in_monad.clone())),
            )
        });
    let f = ctx.fresh_var("$l2_f", Ty::Error, span);
    let ma = ctx.fresh_var("$l2_ma", Ty::Error, span);
    let mb = ctx.fresh_var("$l2_mb", Ty::Error, span);
    let a = ctx.fresh_var("$l2_a", Ty::Error, span);
    let b = ctx.fresh_var("$l2_b", Ty::Error, span);
    let app2 = |h: core::Expr, x: core::Expr, y: core::Expr| {
        core::Expr::App(
            Box::new(core::Expr::App(Box::new(h), Box::new(x), span)),
            Box::new(y),
            span,
        )
    };
    let applied = app2(
        core::Expr::Var(f.clone(), span),
        core::Expr::Var(a.clone(), span),
        core::Expr::Var(b.clone(), span),
    );
    let inner = app2(
        bind_e.clone(),
        core::Expr::Var(mb.clone(), span),
        core::Expr::Lam(
            b,
            Box::new(core::Expr::App(Box::new(pure_e), Box::new(applied), span)),
            span,
        ),
    );
    let body = app2(
        bind_e,
        core::Expr::Var(ma.clone(), span),
        core::Expr::Lam(a, Box::new(inner), span),
    );
    Some(core::Expr::Lam(
        f,
        Box::new(core::Expr::Lam(
            ma,
            Box::new(core::Expr::Lam(mb, Box::new(body), span)),
            span,
        )),
        span,
    ))
}

/// `ap mf mx` = `mf >>= \g -> mx >>= \v -> pure (g v)`, at a monad codegen
/// does not run eagerly.
/// `ap` at the list monad, from list functions alone: `\fs xs -> concatMap
/// (\g -> map g xs) fs`.
fn list_ap_lambda(ctx: &mut LowerContext, span: Span) -> core::Expr {
    let app = |f: core::Expr, a: core::Expr| core::Expr::App(Box::new(f), Box::new(a), span);
    let fs = ctx.fresh_var("$ap_fs", Ty::Error, span);
    let xs = ctx.fresh_var("$ap_xs", Ty::Error, span);
    let g = ctx.fresh_var("$ap_g", Ty::Error, span);
    let each = core::Expr::Lam(
        g.clone(),
        Box::new(app(
            app(nullary_var("map", span), core::Expr::Var(g, span)),
            core::Expr::Var(xs.clone(), span),
        )),
        span,
    );
    let body = app(
        app(nullary_var("concatMap", span), each),
        core::Expr::Var(fs.clone(), span),
    );
    core::Expr::Lam(
        fs,
        Box::new(core::Expr::Lam(xs, Box::new(body), span)),
        span,
    )
}

/// Whether `ty` is a list type, as `[a]` or as `[] a`.
pub(crate) fn is_list_ty(ty: &Ty) -> bool {
    match ty {
        Ty::List(_) => true,
        Ty::App(f, _) => {
            matches!(f.as_ref(), Ty::Con(c) if matches!(c.name.as_str(), "[]" | "List"))
        }
        _ => false,
    }
}

/// `Control.Monad`'s `ap`, bare or qualified (`Monad.ap`, dlist).
fn is_control_monad_ap(name: Symbol) -> bool {
    matches!(name.as_str(), "ap" | "Control.Monad.ap")
}

fn lower_monadic_ap(
    ctx: &mut LowerContext,
    mf: &hir::Expr,
    mx: &hir::Expr,
    head_span: Span,
    span: Span,
) -> LowerResult<Option<core::Expr>> {
    let Some(monad_ty) = traversal_monad_ty(ctx, span, head_span, 2) else {
        return Ok(None);
    };
    let Some((bind_e, pure_e)) = combinator_monad_ops(ctx, &monad_ty, span) else {
        return Ok(None);
    };
    let mf_core = lower_expr(ctx, mf)?;
    let mx_core = lower_expr(ctx, mx)?;
    let g = ctx.fresh_var("$ap_g", Ty::Error, span);
    let v = ctx.fresh_var("$ap_v", Ty::Error, span);
    let app2 = |h: core::Expr, a: core::Expr, b: core::Expr| {
        core::Expr::App(
            Box::new(core::Expr::App(Box::new(h), Box::new(a), span)),
            Box::new(b),
            span,
        )
    };
    let applied = core::Expr::App(
        Box::new(core::Expr::Var(g.clone(), span)),
        Box::new(core::Expr::Var(v.clone(), span)),
        span,
    );
    let inner = app2(
        bind_e.clone(),
        mx_core,
        core::Expr::Lam(
            v,
            Box::new(core::Expr::App(Box::new(pure_e), Box::new(applied), span)),
            span,
        ),
    );
    Ok(Some(app2(
        bind_e,
        mf_core,
        core::Expr::Lam(g, Box::new(inner), span),
    )))
}

/// `foldM`, `foldM_` and `filterM` at a monad whose actions are values (not
/// run as they are built), as folds over that monad's own `>>=`/`pure`:
///
/// ```text
/// foldM f z xs  = foldl (\k x -> k >>= \acc -> f acc x) (pure z) xs
/// foldM_ f z xs = foldM f z xs >>= \_ -> pure ()
/// foldrM f z xs = foldr (\x k -> k >>= \acc -> f x acc) (pure z) xs
/// filterM p xs  = foldr (\x k -> p x >>= \b -> k >>= \ys ->
///                          pure (if b then x : ys else ys)) (pure []) xs
/// ```
///
/// Codegen's loops for these apply the function but never run the actions it
/// returns, which under the closure IO model (spec/BHC-BRIEF-0005) printed
/// nothing and summed pointers.
fn lower_monadic_fold_family(
    ctx: &mut LowerContext,
    name: Symbol,
    args: &[&hir::Expr],
    head_span: Span,
    span: Span,
) -> LowerResult<Option<core::Expr>> {
    let (kind, arity) = match unqualified_name(name.as_str()) {
        // Data.Foldable's `foldlM` is `foldM`.
        "foldM" | "foldlM" => ("foldM", 3),
        "foldM_" => ("foldM_", 3),
        "foldrM" => ("foldrM", 3),
        "filterM" => ("filterM", 2),
        _ => return Ok(None),
    };
    // Without its list, `keep p = filterM p`: a lambda takes it.
    let missing_list = io_closure_mode() && args.len() + 1 == arity;
    if args.len() != arity && !missing_list {
        return Ok(None);
    }
    let Some(monad_ty) = traversal_monad_ty(ctx, span, head_span, arity) else {
        return Ok(None);
    };
    let Some((bind_e, pure_e)) = combinator_monad_ops(ctx, &monad_ty, span) else {
        return Ok(None);
    };
    let app = |f: core::Expr, a: core::Expr| core::Expr::App(Box::new(f), Box::new(a), span);
    let var = |v: &Var| core::Expr::Var(v.clone(), span);
    let lam = |v: Var, body: core::Expr| core::Expr::Lam(v, Box::new(body), span);
    let foldr = nullary_var("foldr", span);
    let mut lowered: Vec<core::Expr> = args
        .iter()
        .map(|a| lower_expr(ctx, a))
        .collect::<LowerResult<_>>()?;
    let missing = missing_list.then(|| ctx.fresh_var("$fm_list", Ty::Error, span));
    let over_ty = match &missing {
        Some(v) => {
            lowered.push(core::Expr::Var(v.clone(), span));
            let mut occ = ctx.resolved_expr_ty_opt(head_span);
            for _ in 0..args.len() {
                occ = occ.and_then(|t| match t {
                    Ty::Fun(_, r) => Some(*r),
                    _ => None,
                });
            }
            occ.and_then(|t| match t {
                Ty::Fun(list, _) => Some(*list),
                _ => None,
            })
        }
        None => args.last().and_then(|a| ctx.resolved_expr_ty_opt(a.span())),
    };
    // A `Map`, a `Set` or a `Maybe` is folded over its list.
    if let Some(ty) = over_ty.filter(is_foldable_non_list) {
        let container = lowered.pop().expect("one for each argument");
        let list = foldable_list(ctx, &ty, container.clone(), span);
        lowered.push(list.unwrap_or(container));
    }
    let x = ctx.fresh_var("$fm_x", Ty::Error, span);
    let k = ctx.fresh_var("$fm_k", Ty::Error, span);
    let expr = if kind == "filterM" {
        let b = ctx.fresh_var("$fm_b", Ty::Error, span);
        let ys = ctx.fresh_var("$fm_ys", Ty::Error, span);
        let kept = app(app(nullary_var(":", span), var(&x)), var(&ys));
        let pick = make_if_expr(var(&b), kept, var(&ys), span);
        let after_rest = app(
            app(bind_e.clone(), var(&k)),
            lam(ys, app(pure_e.clone(), pick)),
        );
        let step_body = app(
            app(bind_e, app(lowered[0].clone(), var(&x))),
            lam(b, after_rest),
        );
        let step = lam(x, lam(k, step_body));
        let seed = app(pure_e, nullary_var("[]", span));
        app(app(app(foldr, step), seed), lowered[1].clone())
    } else if kind == "foldrM" {
        let step_body = app(app(bind_e, var(&k)), app(lowered[0].clone(), var(&x)));
        let step = lam(x, lam(k, step_body));
        let seed = app(pure_e, lowered[1].clone());
        app(app(app(foldr, step), seed), lowered[2].clone())
    } else {
        // `k` is the action so far: `\k x -> k >>= \acc -> f acc x`.
        let acc = ctx.fresh_var("$fm_acc", Ty::Error, span);
        let step_body = app(
            app(bind_e.clone(), var(&k)),
            lam(
                acc.clone(),
                app(app(lowered[0].clone(), var(&acc)), var(&x)),
            ),
        );
        let step = lam(k, lam(x, step_body));
        let seed = app(pure_e.clone(), lowered[1].clone());
        let folded = app(
            app(app(nullary_var("foldl", span), step), seed),
            lowered[2].clone(),
        );
        if kind == "foldM_" {
            let ignored = ctx.fresh_var("$fm_ignored", Ty::Error, span);
            app(
                app(bind_e, folded),
                lam(ignored, app(pure_e, nullary_var("()", span))),
            )
        } else {
            folded
        }
    };
    Ok(Some(match missing {
        Some(v) => lam(v, expr),
        None => expr,
    }))
}

/// Whether `name` is a traversal whose list is built from its arguments
/// (`zipWithM`, `replicateM`, …) rather than passed in.
fn derived_actions_name(name: Symbol) -> bool {
    matches!(
        name.as_str(),
        "zipWithM" | "zipWithM_" | "replicateM" | "replicateM_"
    )
}

fn try_lower_monadic_traversal(
    ctx: &mut LowerContext,
    f: &hir::Expr,
    x: &hir::Expr,
    span: Span,
) -> LowerResult<Option<core::Expr>> {
    // Spine of up to THREE arguments: `liftM2`/`liftA2` take a function and two
    // actions, and stopping at two left their table entries unreachable.
    let (head_ref, args): (&DefRef, Vec<&hir::Expr>) = match f {
        hir::Expr::Var(dr) => (dr, vec![x]),
        hir::Expr::App(inner, a1, _) => match inner.as_ref() {
            hir::Expr::Var(dr) => (dr, vec![a1.as_ref(), x]),
            hir::Expr::App(inner2, a0, _) => match inner2.as_ref() {
                hir::Expr::Var(dr) => (dr, vec![a0.as_ref(), a1.as_ref(), x]),
                _ => return Ok(None),
            },
            _ => return Ok(None),
        },
        _ => return Ok(None),
    };
    // `replicateM n xs` in the list monad is `sequence (replicate n xs)`:
    // every combination. The traversal below runs actions, and at a list it
    // produced nothing (`print (replicateM 2 "ab")` printed no line).
    if args.len() == 2
        && ctx
            .lookup_var(head_ref.def_id)
            .is_some_and(|v| v.name.as_str() == "replicateM")
        && matches!(
            ctx.resolved_expr_ty_opt(args[1].span())
                .map(|t| crate::context::canonical_list_spelling(&t)),
            Some(Ty::List(_))
        )
    {
        let n = lower_expr(ctx, args[0])?;
        let xs = lower_expr(ctx, args[1])?;
        let app =
            |fun: core::Expr, arg: core::Expr| core::Expr::App(Box::new(fun), Box::new(arg), span);
        let replicated = app(app(nullary_var("replicate", span), n), xs);
        // Typed `[[a]] -> [[a]]`, which codegen reads as the list monad's
        // `sequence` (the cartesian product); untyped it is IO's.
        let elem = match ctx
            .resolved_expr_ty_opt(args[1].span())
            .map(|t| crate::context::canonical_list_spelling(&t))
        {
            Some(Ty::List(e)) => *e,
            _ => Ty::Error,
        };
        let lists = Ty::List(Box::new(Ty::List(Box::new(elem))));
        let sequence = core::Expr::Var(
            Var {
                name: Symbol::intern("sequence"),
                id: VarId::new(0),
                ty: Ty::fun(lists.clone(), lists),
                checked_ty: Ty::Error,
            },
            span,
        );
        return Ok(Some(app(sequence, replicated)));
    }
    lower_monadic_traversal_spine(ctx, head_ref, args, span)
}

/// A bare `sequence`/`sequence_` used as a VALUE (`fmap sequence $ many1
/// item` in pandoc's `bulletList`), lowered as `\xs -> sequence xs` at the
/// monad its type names. Left as the builtin, it ran as the list version and
/// returned a list where pandoc's `Future` reader belonged.
fn try_lower_bare_sequence(
    ctx: &mut LowerContext,
    def_ref: &DefRef,
) -> LowerResult<Option<core::Expr>> {
    let is_sequence = ctx.lookup_var(def_ref.def_id).is_some_and(|v| {
        matches!(
            v.name.as_str(),
            "sequence" | "sequenceA" | "sequence_" | "sequenceA_"
        )
    });
    if !is_sequence {
        return Ok(None);
    }
    lower_monadic_traversal_spine(ctx, def_ref, Vec::new(), def_ref.span)
}

/// The list of a container that is not a list but is `Foldable`
/// (`container_ty` is `T a`): `foldr (:) [] c` through `T`'s instance, or
/// `case c of { Nothing -> []; Just x -> [x] }` at `Maybe`, which has no
/// instance to resolve. The list is let-bound at `[a]`: codegen's list
/// builtins read the element type off their argument, and an untyped
/// application made `sum` add boxed elements as raw words. `None` for a list
/// and for a container with no instance.
/// Whether the `Foldable` instance of `foldable_ty` is hand-written with a
/// `foldr`: a derived instance's is named for what derived it.
fn defines_foldr(ctx: &LowerContext, foldable_ty: &Ty) -> bool {
    if matches!(foldable_ty, Ty::Var(_)) {
        return false;
    }
    ctx.class_registry()
        .resolve_instance(Symbol::intern("Foldable"), foldable_ty)
        .and_then(|(inst, _)| inst.methods.get(&Symbol::intern("foldr")).copied())
        .and_then(|id| ctx.lookup_var(id))
        .is_some_and(|v| !v.name.as_str().contains("$derived_"))
}

/// Whether the `Foldable` instance of `foldable_ty` is hand-written with a
/// `foldMap` (a derived instance has only `foldr`).
fn defines_fold_map(ctx: &LowerContext, foldable_ty: &Ty) -> bool {
    if matches!(foldable_ty, Ty::Var(_)) {
        return false;
    }
    ctx.class_registry()
        .resolve_instance(Symbol::intern("Foldable"), foldable_ty)
        .is_some_and(|(inst, _)| inst.methods.contains_key(&Symbol::intern("foldMap")))
}

/// `Read`'s precedence functions (BHC-BRIEF-0006):
///
/// - `lex` is the runtime lexer (`bhc_lex`).
/// - `readParen b g` is base's: `optional r = g r ++ mandatory r`,
///   `mandatory r = [(x, u) | ("(", s) <- lex r, (x, t) <- optional s,
///   (")", u) <- lex t]`, then `mandatory` if `b` else `optional`. The
///   parentheses are matched in the runtime (`bhc_lex_expect`).
/// - `readsPrec` at the type its occurrence is used at: that type's
///   hand-written `readsPrec`, or else `reads` at the type (builtin and
///   derived instances), ignoring the precedence, as `reads` accepts a value
///   in parentheses or not.
fn lower_read_builtin(ctx: &mut LowerContext, name: Symbol, span: Span) -> Option<core::Expr> {
    let bare = name.as_str().rsplit('.').next().unwrap_or("");
    if !matches!(bare, "lex" | "readParen" | "readsPrec") {
        return None;
    }
    // Prelude's `lex` is a `ReadS String`; a library's own `lex` of
    // another type (Text.Read.Lex's `ReadP Lexeme`) is an ordinary
    // definition.
    if bare == "lex"
        && ctx.expr_ty_opt(span).is_some_and(|t| match t {
            Ty::Fun(_, result) => !matches!(*result, Ty::List(_) | Ty::Var(_) | Ty::Error),
            Ty::Var(_) | Ty::Error => false,
            _ => true,
        })
    {
        return None;
    }
    let app = |f: core::Expr, x: core::Expr| core::Expr::App(Box::new(f), Box::new(x), span);
    let var = |v: &Var| core::Expr::Var(v.clone(), span);
    let lam = |v: Var, body: core::Expr| core::Expr::Lam(v, Box::new(body), span);
    let b = |n: &str| nullary_var(n, span);
    let string_lit = |t: &str| core::Expr::Lit(Literal::String(Symbol::intern(t)), Ty::Error, span);
    match bare {
        "lex" => {
            let s = ctx.fresh_var("$lex_s", Ty::Error, span);
            Some(lam(s.clone(), app(b("$lex"), var(&s))))
        }
        "readParen" => {
            // Typed from the occurrence (`Bool -> ReadS T -> ReadS T`), so the
            // result's type is known where it is shown.
            let occ = ctx
                .resolved_expr_ty_opt(span)
                .map(|t| crate::context::canonical_list_spelling(&t))
                .unwrap_or(Ty::Error);
            let reads_ty = fun_result(&occ)
                .and_then(|t| fun_arg(&t))
                .unwrap_or(Ty::Error);
            let string_ty = fun_arg(&reads_ty).unwrap_or(Ty::Error);
            let bool_ty = fun_arg(&occ).unwrap_or(Ty::Error);
            let flag = ctx.fresh_var("$rp_b", bool_ty, span);
            let g = ctx.fresh_var("$rp_g", reads_ty.clone(), span);
            let r0 = ctx.fresh_var("$rp_r0", string_ty, span);
            let optional = ctx.fresh_var("$rp_optional", reads_ty.clone(), span);
            let mandatory = ctx.fresh_var("$rp_mandatory", reads_ty.clone(), span);
            // optional = \r -> g r ++ mandatory r
            let r = ctx.fresh_var("$rp_r", Ty::Error, span);
            let optional_body = lam(
                r.clone(),
                app(
                    app(b("++"), app(var(&g), var(&r))),
                    app(var(&mandatory), var(&r)),
                ),
            );
            // mandatory = \r -> concatMap (\s -> concatMap (\q -> case q of
            //   (x, t) -> map (\u -> (x, u)) (lexExpect ")" t)) (optional s))
            //   (lexExpect "(" r)
            let r2 = ctx.fresh_var("$rp_r", Ty::Error, span);
            let s_v = ctx.fresh_var("$rp_s", Ty::Error, span);
            let q = ctx.fresh_var("$rp_q", Ty::Error, span);
            let x = ctx.fresh_var("$rp_x", Ty::Error, span);
            let t = ctx.fresh_var("$rp_t", Ty::Error, span);
            let u = ctx.fresh_var("$rp_u", Ty::Error, span);
            let pair = app(app(b("(,)"), var(&x)), var(&u));
            let close = app(app(b("$lex_expect"), string_lit(")")), var(&t));
            let pair_con = core::DataCon {
                name: Symbol::intern("(,)"),
                ty_con: TyCon::new(Symbol::intern("(,)"), Kind::Star),
                tag: 0,
                arity: 2,
            };
            let per_result = lam(
                q.clone(),
                core::Expr::Case(
                    Box::new(var(&q)),
                    vec![core::Alt {
                        con: core::AltCon::DataCon(pair_con),
                        binders: vec![x.clone(), t.clone()],
                        rhs: app(app(b("map"), lam(u, pair)), close),
                    }],
                    Ty::Error,
                    span,
                ),
            );
            let per_open = lam(
                s_v.clone(),
                app(
                    app(b("concatMap"), per_result),
                    app(var(&optional), var(&s_v)),
                ),
            );
            let open = app(app(b("$lex_expect"), string_lit("(")), var(&r2));
            let mandatory_body = lam(r2, app(app(b("concatMap"), per_open), open));
            let mut chosen = make_if_expr(var(&flag), var(&mandatory), var(&optional), span);
            if let core::Expr::Case(_, _, ty, _) = &mut chosen {
                *ty = reads_ty;
            }
            let body = core::Expr::Let(
                Box::new(Bind::Rec(vec![
                    (optional, Box::new(optional_body)),
                    (mandatory, Box::new(mandatory_body)),
                ])),
                Box::new(app(chosen, var(&r0))),
                span,
            );
            Some(lam(flag, lam(g, lam(r0, body))))
        }
        _ => {
            // readsPrec :: Int -> String -> [(T, String)] at this occurrence.
            let occ = ctx.resolved_expr_ty_opt(span)?;
            let target = match fun_result(&occ).and_then(|t| fun_result(&t)) {
                Some(Ty::List(pair)) => match *pair {
                    Ty::Tuple(parts) if parts.len() == 2 => parts[0].clone(),
                    _ => return None,
                },
                _ => return None,
            };
            reads_prec_at(ctx, target, span)
        }
    }
}

/// `readsPrec` at the type `target`: that type's hand-written `readsPrec`,
/// or else the generic reader at the type (builtin and derived instances).
/// Where that cannot be had, `reads` at the type, ignoring the precedence.
pub(crate) fn reads_prec_at(ctx: &mut LowerContext, target: Ty, span: Span) -> Option<core::Expr> {
    let lam = |v: Var, body: core::Expr| core::Expr::Lam(v, Box::new(body), span);
    if has_hand_written_read(ctx, &target) {
        return ctx.resolve_method_at_concrete_type(
            Symbol::intern("readsPrec"),
            Symbol::intern("Read"),
            &target,
            span,
        );
    }
    if !matches!(target, Ty::Var(_) | Ty::Error) {
        if let Some(e) = reads_prec_with_holes(ctx, &target, span) {
            return Some(e);
        }
    }
    let d = ctx.fresh_var("$rp_d", Ty::Error, span);
    let reads = match generic_read_at(ctx, "reads", &target, span, true) {
        Some(e) => e,
        None => {
            // `Int`/`Double`/`Float` (and an unknown type): the builtin
            // `reads`, typed so codegen reads that type.
            let string = Ty::List(Box::new(Ty::Con(TyCon::new(
                Symbol::intern("Char"),
                Kind::Star,
            ))));
            let ty = Ty::Fun(
                Box::new(string.clone()),
                Box::new(Ty::List(Box::new(Ty::Tuple(vec![target, string])))),
            );
            core::Expr::Var(
                Var {
                    name: Symbol::intern("reads"),
                    id: VarId::new(0),
                    ty: ty.clone(),
                    checked_ty: ty,
                },
                span,
            )
        }
    };
    Some(lam(d, reads))
}

/// The width in bits of a fixed-size integral type, for `Data.Bits`.
fn fixed_int_width(ty: &Ty) -> Option<i64> {
    let Ty::Con(c) = ty else {
        return None;
    };
    match c.name.as_str() {
        "Int" | "Word" | "Int64" | "Word64" => Some(64),
        "Int32" | "Word32" => Some(32),
        "Int16" | "Word16" => Some(16),
        "Int8" | "Word8" => Some(8),
        _ => None,
    }
}

/// `method` of the dictionary of the numeric `class` in scope for the type
/// variable `ty`: one registered for it, a subclass's (`Num` out of
/// `Integral`), or the one a method of the instance being lowered takes for
/// its own constraint (`stimes :: Integral b => …`), which is registered
/// without its type.
fn numeric_method_at_var(
    ctx: &mut LowerContext,
    class: &str,
    method: &str,
    ty: &Ty,
    span: Span,
) -> Option<core::Expr> {
    let (class, method) = (Symbol::intern(class), Symbol::intern(method));
    let dict = match ctx.lookup_dict_for_var_exact(class, ty) {
        Some(d) => core::Expr::Var(d, span),
        None => ctx
            .lookup_superclass_dict_for_var_exact(class, ty, span)
            .or_else(|| {
                ctx.lookup_untyped_dict(class)
                    .map(|d| core::Expr::Var(d, span))
            })?,
    };
    let dv = ctx.fresh_var("$num_dict", Ty::Error, span);
    let select = ctx.select_method_from_dict(&dv, class, method, span)?;
    Some(core::Expr::Let(
        Box::new(Bind::NonRec(dv, Box::new(dict))),
        Box::new(select),
        span,
    ))
}

/// The builtin function `n` at type `from -> to`, without a source span:
/// numeric specialization would give a builtin at an occurrence's span the
/// occurrence's type (`min` at `[a]`).
fn builtin_fn_at(n: &str, from: &Ty, to: &Ty) -> core::Expr {
    let ty = Ty::fun(from.clone(), to.clone());
    core::Expr::Var(
        Var {
            name: Symbol::intern(n),
            id: VarId::new(0),
            ty: ty.clone(),
            checked_ty: ty,
        },
        Span::default(),
    )
}

/// An `Integer` count clamped into `Int` (no list is longer), not wrapped:
/// `genericTake (2 ^ 64)` took nothing. Any negative count is as good as -1.
fn integer_count_to_int(integer: core::Expr, span: Span) -> core::Expr {
    let con = |n: &str| Ty::Con(TyCon::new(Symbol::intern(n), Kind::Star));
    let (int_ty, integer_ty) = (con("Int"), con("Integer"));
    let app = |f: core::Expr, a: core::Expr| core::Expr::App(Box::new(f), Box::new(a), span);
    let clamp = |f: &str, bound: i64, e: core::Expr| {
        let lit = core::Expr::Lit(
            Literal::Integer(i128::from(bound)),
            integer_ty.clone(),
            span,
        );
        let binary = Ty::fun(integer_ty.clone(), integer_ty.clone());
        app(app(builtin_fn_at(f, &integer_ty, &binary), lit), e)
    };
    let clamped = clamp("min", i64::MAX, clamp("max", -1, integer));
    app(builtin_fn_at("fromIntegral", &integer_ty, &int_ty), clamped)
}

/// `Data.List`'s `generic*` functions over the `Int` ones, the count (or the
/// length) converted from or to the integral type the occurrence is at.
/// They were bound and typed but had no implementation (split's
/// `genericSplitAt`).
fn lower_generic_list_fn(ctx: &mut LowerContext, name: Symbol, span: Span) -> Option<core::Expr> {
    let (module, bare) = match name.as_str().rsplit_once('.') {
        Some((m, b)) => (Some(m), b),
        None => (None, name.as_str()),
    };
    if !module.is_none_or(|m| matches!(m, "Data.List" | "Data.OldList"))
        || !matches!(
            bare,
            "genericLength"
                | "genericTake"
                | "genericDrop"
                | "genericSplitAt"
                | "genericIndex"
                | "genericReplicate"
        )
    {
        return None;
    }
    let occ = ctx.resolved_expr_ty_opt(span);
    // The integral type: the count's, or `genericLength`'s result.
    let count_ty = occ.as_ref().and_then(|t| match bare {
        "genericLength" => fun_result(t),
        "genericIndex" => fun_result(t).and_then(|r| fun_arg(&r)),
        _ => fun_arg(t),
    });
    let is_con =
        |names: &[&str]| matches!(&count_ty, Some(Ty::Con(c)) if names.contains(&c.name.as_str()));
    // At a type variable (`Integral i =>`, split's `chunksOf`), through the
    // `toInteger` (`genericLength`: `fromInteger`) of its dictionary. With
    // none, leave the stub, whose use is a compile error, not a wrong answer.
    let conversion = match &count_ty {
        Some(t @ Ty::Var(_)) => {
            let (class, method) = if bare == "genericLength" {
                ("Num", "fromInteger")
            } else {
                ("Integral", "toInteger")
            };
            Some(numeric_method_at_var(ctx, class, method, t, span)?)
        }
        _ => None,
    };
    let fixed = [
        "Int", "Int8", "Int16", "Int32", "Int64", "Word", "Word8", "Word16", "Word32", "Word64",
        "Integer",
    ];
    let floating_length = bare == "genericLength" && is_con(&["Double", "Float"]);
    if !(is_con(&fixed) || floating_length || conversion.is_some()) {
        return None;
    }
    let (int_ty, integer_ty) = (
        Ty::Con(TyCon::new(Symbol::intern("Int"), Kind::Star)),
        Ty::Con(TyCon::new(Symbol::intern("Integer"), Kind::Star)),
    );
    let app = |f: core::Expr, a: core::Expr| core::Expr::App(Box::new(f), Box::new(a), span);
    let typed = builtin_fn_at;
    let to_int = |e: core::Expr| match &conversion {
        Some(to_integer) => integer_count_to_int(app(to_integer.clone(), e), span),
        None if is_con(&["Integer"]) => integer_count_to_int(e, span),
        None => e,
    };
    // The function underneath carries the occurrence's type with the count at
    // `Int`, and the binders theirs: `show` and friends read them, and an
    // untyped `take 2 "abc"` printed a list of numbers or an address.
    let arg = |t: &Option<Ty>| t.as_ref().and_then(fun_arg).unwrap_or(Ty::Error);
    let res = |t: &Option<Ty>| t.as_ref().and_then(fun_result);
    let arg1 = arg(&occ);
    let rest = res(&occ);
    if bare == "genericLength" {
        let xs = ctx.fresh_var("$gen_xs", arg1.clone(), span);
        let len = app(
            typed("length", &arg1, &int_ty),
            core::Expr::Var(xs.clone(), span),
        );
        let body = match &count_ty {
            _ if conversion.is_some() => {
                let len = app(typed("fromIntegral", &int_ty, &integer_ty), len);
                app(conversion?, len)
            }
            Some(t) if !is_con(&["Int"]) => app(typed("fromIntegral", &int_ty, t), len),
            _ => len,
        };
        return Some(core::Expr::Lam(xs, Box::new(body), span));
    }
    let arg2 = arg(&rest);
    let result = res(&rest).unwrap_or(Ty::Error);
    let (count_first, under) = match bare {
        "genericTake" => (true, "take"),
        "genericDrop" => (true, "drop"),
        "genericSplitAt" => (true, "splitAt"),
        "genericReplicate" => (true, "replicate"),
        _ => (false, "!!"),
    };
    let x = ctx.fresh_var("$gen_x", arg1.clone(), span);
    let y = ctx.fresh_var("$gen_y", arg2.clone(), span);
    let (xe, ye) = (
        core::Expr::Var(x.clone(), span),
        core::Expr::Var(y.clone(), span),
    );
    let (f, a1, a2) = if count_first {
        let f = typed(under, &int_ty, &Ty::fun(arg2, result));
        (f, to_int(xe), ye)
    } else {
        let f = typed(under, &arg1, &Ty::fun(int_ty.clone(), result));
        (f, xe, to_int(ye))
    };
    let body = app(app(f, a1), a2);
    Some(core::Expr::Lam(
        x,
        Box::new(core::Expr::Lam(y, Box::new(body), span)),
        span,
    ))
}

/// The bundled `Data.Typeable.Rep`'s primitives: `typeRepOf# x` is the
/// representation of `x`'s type and `typeRepProxy# p` that of the type the
/// proxy is for ([`crate::dictionary::typeable_rep`]), each with the
/// `Typeable` dictionaries in scope for its variables. `None`, leaving the
/// definition (an error), when a variable has none.
fn lower_typerep_primitive(ctx: &mut LowerContext, name: Symbol, span: Span) -> Option<core::Expr> {
    let bare = name
        .as_str()
        .rsplit_once('.')
        .map_or(name.as_str(), |(_, b)| b);
    let proxy = match bare {
        "typeRepOf#" => false,
        "typeRepProxy#" => true,
        _ => return None,
    };
    let occ = ctx.resolved_expr_ty_opt(span)?;
    let Ty::Fun(arg, _) = &occ else {
        return None;
    };
    let ty = if proxy {
        let Ty::App(_, inner) = arg.as_ref() else {
            return None;
        };
        inner.as_ref().clone()
    } else {
        arg.as_ref().clone()
    };
    let ty = ctx.to_signature_vars_pub(&ctx.expand_type_aliases(&ty));
    let scope = ctx.typeable_scope(span);
    let rep = crate::dictionary::typeable_rep(&ty, &scope, span)?;
    let x = ctx.fresh_var("$typerep_arg", Ty::Error, span);
    Some(core::Expr::Lam(x, Box::new(rep.into_expr(span)), span))
}

/// `GHC.TypeLits`' `natVal` and `natVal'`: the type-level number of the
/// proxy's type, as an `Integer`. A literal (after reducing type families,
/// `natVal (Proxy @(Size A))`) is the number itself; any other type takes
/// its `KnownNat` dictionary in scope, which is that number
/// ([`LowerContext::known_nat_dict`]). `None`, leaving the stub, when
/// neither is known.
fn lower_known_nat_val(ctx: &mut LowerContext, name: Symbol, span: Span) -> Option<core::Expr> {
    let (module, bare) = match name.as_str().rsplit_once('.') {
        Some((m, b)) => (Some(m), b),
        None => (None, name.as_str()),
    };
    if !matches!(bare, "natVal" | "natVal'")
        || !module.is_none_or(|m| matches!(m, "GHC.TypeLits" | "GHC.TypeNats"))
    {
        return None;
    }
    let occ = ctx.resolved_expr_ty_opt(span)?;
    let Ty::Fun(proxy, _) = &occ else {
        return None;
    };
    let Ty::App(_, n) = proxy.as_ref() else {
        return None;
    };
    let n = ctx.to_signature_vars_pub(&ctx.expand_type_aliases(n));
    let value = ctx.known_nat_dict(&n, span)?;
    let p = ctx.fresh_var("$natval_proxy", Ty::Error, span);
    Some(core::Expr::Lam(p, Box::new(value), span))
}

/// `Data.Typeable`'s `cast`, `gcast`, `gcast1` and `gcast2` (#185): the
/// value itself, in `Just`, when the two types the occurrence relates have
/// the same representation (`Typeable` dictionaries,
/// [`crate::dictionary::typeable_rep`]), else `Nothing`; decided here when
/// both types are known. `None`, leaving the stub, when a type variable has
/// no dictionary: answering `Nothing` would change what the program does.
fn lower_typeable_cast(ctx: &mut LowerContext, name: Symbol, span: Span) -> Option<core::Expr> {
    let (module, bare) = match name.as_str().rsplit_once('.') {
        Some((m, b)) => (Some(m), b),
        None => (None, name.as_str()),
    };
    if !matches!(bare, "cast" | "gcast" | "gcast1" | "gcast2")
        || !module.is_none_or(|m| matches!(m, "Data.Typeable" | "Data.Data" | "Data.Dynamic"))
    {
        return None;
    }
    let occ = ctx.resolved_expr_ty_opt(span)?;
    let Ty::Fun(from, to) = &occ else {
        return None;
    };
    let Ty::App(_, to) = to.as_ref() else {
        return None;
    };
    // The two types compared: the value's and the result's, or, for the
    // `gcast`s, the parts of them under `c` (and, for `gcast1`/`gcast2`, the
    // type constructor applied to the trailing arguments).
    fn under(ty: &Ty, drop: usize) -> Option<Ty> {
        let Ty::App(_, inner) = ty else {
            return None;
        };
        let mut t = inner.as_ref().clone();
        for _ in 0..drop {
            let Ty::App(f, _) = t else {
                return None;
            };
            t = *f;
        }
        Some(t)
    }
    let (a, b) = match bare {
        "cast" => (from.as_ref().clone(), to.as_ref().clone()),
        "gcast" => (under(from, 0)?, under(to, 0)?),
        "gcast1" => (under(from, 1)?, under(to, 1)?),
        _ => (under(from, 2)?, under(to, 2)?),
    };
    let scope = ctx.typeable_scope(span);
    // In the signature's own variables, which its `Typeable` dictionaries
    // are registered at.
    let rep = |t: &Ty| {
        let t = ctx.to_signature_vars_pub(&ctx.expand_type_aliases(t));
        crate::dictionary::typeable_rep(&t, &scope, span)
    };
    let ra = rep(&a)?;
    let rb = rep(&b)?;
    let x = ctx.fresh_var("$cast_x", Ty::Error, span);
    let just = core::Expr::App(
        Box::new(nullary_var("Just", span)),
        Box::new(core::Expr::Var(x.clone(), span)),
        span,
    );
    let body = match (ra, rb) {
        (crate::dictionary::TypeRep::Static(p), crate::dictionary::TypeRep::Static(q)) => {
            if p == q {
                just
            } else {
                nullary_var("Nothing", span)
            }
        }
        (ra, rb) => {
            let eq = core::Expr::App(
                Box::new(core::Expr::App(
                    Box::new(nullary_var("$typerep_eq", span)),
                    Box::new(ra.into_expr(span)),
                    span,
                )),
                Box::new(rb.into_expr(span)),
                span,
            );
            make_if_expr(eq, just, nullary_var("Nothing", span), span)
        }
    };
    Some(core::Expr::Lam(x, Box::new(body), span))
}

/// `fromException`, `toException`, `throw` and `throwIO` at a type variable
/// with an `Exception` dictionary in scope (an existential `Handler`'s, in
/// HUnit's `catches`), with the type's handler tag and show descriptor the
/// dictionary carries ([`crate::dictionary::exception_dict`]).
///
/// `fromException` at a known type is compared with that type's tag:
/// codegen reads the type off the occurrence, which a `case` scrutinee's
/// does not keep (`case fromException e of Just (Async _) -> …` answered
/// `Just` for every exception). The rest codegen does from the type.
fn lower_exception_conversion(
    ctx: &mut LowerContext,
    name: Symbol,
    span: Span,
) -> Option<core::Expr> {
    let bare = name.as_str().rsplit('.').next()?;
    if !matches!(bare, "fromException" | "toException" | "throw" | "throwIO") {
        return None;
    }
    let occ = ctx.resolved_expr_ty_opt(span)?;
    let app = |f: core::Expr, x: core::Expr| core::Expr::App(Box::new(f), Box::new(x), span);
    let slot = crate::dictionary::make_field_selector;
    if bare == "fromException" {
        let Ty::App(_, target) = fun_result(&occ)? else {
            return None;
        };
        let target = ctx.expand_type_aliases(&target);
        let tag = if matches!(target, Ty::Var(_)) {
            slot(&ctx.exception_dict_for_var(&target)?, 0, span)
        } else {
            if !io_closure_mode() {
                return None;
            }
            #[allow(clippy::cast_possible_wrap)]
            let tag = match bhc_types::exception_type_tag(&target) {
                0 => return None,
                tag => tag as i64,
            };
            let int_ty = Ty::Con(TyCon::new(Symbol::intern("Int"), Kind::Star));
            core::Expr::Lit(Literal::Int(tag), int_ty, span)
        };
        return Some(app(nullary_var("$from_exception_dyn", span), tag));
    }
    if !io_closure_mode() {
        return None;
    }
    let thrown = fun_arg(&occ)?;
    if !matches!(thrown, Ty::Var(_)) {
        return None;
    }
    let dict = ctx.exception_dict_for_var(&thrown)?;
    let show = ctx.fresh_var("$exc_show", Ty::Error, span);
    let convert = app(
        app(nullary_var("$to_exception_dyn", span), slot(&dict, 0, span)),
        slot(&show, crate::dictionary::SHOW_DICT_DESC, span),
    );
    let body = if bare == "toException" {
        convert
    } else {
        let x = ctx.fresh_var("$exc_x", Ty::Error, span);
        let exc = app(convert, core::Expr::Var(x.clone(), span));
        core::Expr::Lam(x, Box::new(app(nullary_var(bare, span), exc)), span)
    };
    let show_dict = slot(&dict, crate::dictionary::EXCEPTION_DICT_SHOW, span);
    Some(core::Expr::Let(
        Box::new(Bind::NonRec(show, Box::new(show_dict))),
        Box::new(body),
        span,
    ))
}

/// `e`, a `case` on a `Bool` (`make_if_expr`'s, built untyped), typed as
/// `ty`, so that what it is compared or shown with knows its type.
fn with_case_ty(e: core::Expr, ty: Ty) -> core::Expr {
    match e {
        core::Expr::Case(scrut, alts, _, span) => core::Expr::Case(scrut, alts, ty, span),
        other => other,
    }
}

/// A `Bits`/`FiniteBits` method at a type with its own instance (tagged's
/// `Bits (Tagged s a)`): that instance's definition, given its context's
/// dictionaries. bhc lowers these methods by the operand's machine type
/// (below), which for a user type either ran the word operation on its
/// representation or reached the stub. By the first argument's type, for
/// the methods that take the bits value first.
fn lower_bits_user_instance(
    ctx: &mut LowerContext,
    name: Symbol,
    span: Span,
) -> Option<core::Expr> {
    let bare = name.as_str().rsplit('.').next()?;
    let class = match bare {
        ".&." | ".|." | "xor" | "complement" | "shift" | "rotate" | "setBit" | "clearBit"
        | "complementBit" | "testBit" | "bitSizeMaybe" | "bitSize" | "isSigned" | "shiftL"
        | "unsafeShiftL" | "shiftR" | "unsafeShiftR" | "rotateL" | "rotateR" | "popCount" => "Bits",
        "finiteBitSize" | "countLeadingZeros" | "countTrailingZeros" => "FiniteBits",
        _ => return None,
    };
    let operand = ctx
        .resolved_expr_ty_opt(span)
        .and_then(|occ| fun_arg(&occ))?;
    let Ty::Con(head) = applied_head_ty(&operand) else {
        return None;
    };
    if fixed_int_width(&Ty::Con(head.clone())).is_some()
        || matches!(head.name.as_str(), "Integer" | "Natural" | "Bool")
    {
        return None;
    }
    ctx.instance_own_method(Symbol::intern(class), Symbol::intern(bare), &operand, span)
}

/// `Data.Bits`' size and counting functions at the argument's type, whose
/// width they depend on, and the Prelude's `asTypeOf`:
///
/// - `finiteBitSize`/`bitSize` are the width, a constant.
/// - `countLeadingZeros`, `countTrailingZeros` and `popCount` count on the
///   64-bit word the value is stored in, masked to the width (`$clz`,
///   `$ctz`, `$popcnt`); a narrower type's leading zeros above its width
///   are subtracted, and a zero counts as many trailing zeros as the width.
/// - `shiftR` at an unsigned type is a logical shift of the masked value.
/// - `zeroBits` is `0` (no bit set) at every type, and `bit i` is `1` shifted
///   left by `i`; `testBit`, `setBit`, `clearBit` and `complementBit` are
///   built from it.
/// - `asTypeOf x _ = x`, `unzip3` as three `map`s, and `foldl1'` as the
///   builtin `foldl1` (the same result).
/// - `readHex`/`readOct`/`readDec` at a machine-word type, read by the
///   runtime (`bhc_read_radix`).
/// - `shift` by the sign of its count, and `rotate`/`rotateL`/`rotateR` over
///   the width; `isSigned` and `bitSizeMaybe` by the type.
///
/// `readHex`/`readOct`/`readDec` at `Integer`, through the generic reader
/// (which reads bignums and GHC's `0x`/`0o` literals):
///
/// ```text
/// \s -> case span isHexDigit s of
///          (ds, rest) -> if null ds then [] else [(read ("0x" ++ ds), rest)]
/// ```
fn read_radix_integer(
    ctx: &mut LowerContext,
    radix: i64,
    integer: &Ty,
    span: Span,
) -> Option<core::Expr> {
    let read = generic_read_at(ctx, "read", integer, span, true)?;
    let app = |f: core::Expr, x: core::Expr| core::Expr::App(Box::new(f), Box::new(x), span);
    let b = |n: &str| nullary_var(n, span);
    let (is_digit, prefix) = match radix {
        16 => ("isHexDigit", "0x"),
        8 => ("isOctDigit", "0o"),
        _ => ("isDigit", ""),
    };
    let string_ty = Ty::List(Box::new(Ty::Con(TyCon::new(
        Symbol::intern("Char"),
        Kind::Star,
    ))));
    let s = ctx.fresh_var("$read_radix_s", Ty::Error, span);
    let ds = ctx.fresh_var("$read_radix_ds", Ty::Error, span);
    let rest = ctx.fresh_var("$read_radix_rest", Ty::Error, span);
    let var = |v: &Var| core::Expr::Var(v.clone(), span);
    let text = app(
        app(
            b("++"),
            core::Expr::Lit(Literal::String(Symbol::intern(prefix)), string_ty, span),
        ),
        var(&ds),
    );
    let pair = app(app(b("(,)"), app(read, text)), var(&rest));
    let singleton = app(app(b(":"), pair), b("[]"));
    // No digits: no reading, and `read` (which fails on "0x") not reached.
    let body = make_if_expr(app(b("null"), var(&ds)), b("[]"), singleton, span);
    let split = app(app(b("span"), b(is_digit)), var(&s));
    let tuple = core::DataCon {
        name: Symbol::intern("(,)"),
        ty_con: TyCon::new(Symbol::intern("(,)"), Kind::Star),
        tag: 0,
        arity: 2,
    };
    let case = core::Expr::Case(
        Box::new(split),
        vec![core::Alt {
            con: core::AltCon::DataCon(tuple),
            binders: vec![ds, rest],
            rhs: body,
        }],
        Ty::Error,
        span,
    );
    Some(core::Expr::Lam(s, Box::new(case), span))
}

fn lower_bits_builtin(ctx: &mut LowerContext, name: Symbol, span: Span) -> Option<core::Expr> {
    let bare = name.as_str().rsplit('.').next().unwrap_or("");
    let app = |f: core::Expr, x: core::Expr| core::Expr::App(Box::new(f), Box::new(x), span);
    let b = |n: &str| nullary_var(n, span);
    let int = |n: i64| core::Expr::Lit(Literal::Int(n), Ty::Error, span);
    if let Some(radix) = match bare {
        "readHex" => Some(16),
        "readOct" => Some(8),
        "readDec" => Some(10),
        _ => None,
    } {
        let occ = ctx.resolved_expr_ty_opt(span);
        let target = occ.as_ref().and_then(fun_result).and_then(|t| match t {
            Ty::List(pair) => match *pair {
                Ty::Tuple(parts) if parts.len() == 2 => Some(parts[0].clone()),
                _ => None,
            },
            _ => None,
        });
        if let Some(integer @ Ty::Con(c)) = &target {
            if c.name.as_str() == "Integer" {
                return read_radix_integer(ctx, radix, integer, span);
            }
        }
        let s = ctx.fresh_var("$read_radix_s", Ty::Error, span);
        let call = app(
            app(b("$read_radix"), int(radix)),
            core::Expr::Var(s.clone(), span),
        );
        return Some(core::Expr::Lam(s, Box::new(call), span));
    }
    if bare == "foldl1'" {
        // The same result as the builtin `foldl1`.
        return Some(b("foldl1"));
    }
    if bare == "unzip3" {
        // unzip3 xs = (map sel0 xs, map sel1 xs, map sel2 xs), each `selN`
        // a case on the triple.
        let xs = ctx.fresh_var("$unzip3_xs", Ty::Error, span);
        let triple = core::DataCon {
            name: Symbol::intern("(,,)"),
            ty_con: TyCon::new(Symbol::intern("(,,)"), Kind::Star),
            tag: 0,
            arity: 3,
        };
        let mut parts = Vec::new();
        for index in 0..3 {
            let t = ctx.fresh_var("$unzip3_t", Ty::Error, span);
            let fields: Vec<Var> = (0..3)
                .map(|_| ctx.fresh_var("$unzip3_f", Ty::Error, span))
                .collect();
            let select = core::Expr::Lam(
                t.clone(),
                Box::new(core::Expr::Case(
                    Box::new(core::Expr::Var(t, span)),
                    vec![core::Alt {
                        con: core::AltCon::DataCon(triple.clone()),
                        binders: fields.clone(),
                        rhs: core::Expr::Var(fields[index].clone(), span),
                    }],
                    Ty::Error,
                    span,
                )),
                span,
            );
            parts.push(app(
                app(b("map"), select),
                core::Expr::Var(xs.clone(), span),
            ));
        }
        let mut tuple = b("(,,)");
        for part in parts {
            tuple = app(tuple, part);
        }
        return Some(core::Expr::Lam(xs, Box::new(tuple), span));
    }
    if bare == "zeroBits" {
        return Some(int(0));
    }
    // `shift x i`: left for a non-negative `i`, else right by `-i` (the
    // right shift chosen by the operand's type, as `shiftR` is). The
    // rotations, over the operand's width: `rotate x i` is `rotateL x (i
    // `mod` w)`, `rotateR x i` is `rotateL x (w - i `mod` w)`, and `rotateL x
    // k` is `x `shiftL` k .|. x `lshr` (w - k)` masked to the width, `x`
    // itself for `k == 0`. A signed type narrower than the word (its value
    // kept sign-extended) is left to the stub.
    if bare == "shift" {
        // A signed operand's right shift is the builtin's (arithmetic).
        let right =
            lower_bits_builtin(ctx, Symbol::intern("shiftR"), span).unwrap_or_else(|| b("shiftR"));
        let x = ctx.fresh_var("$shift_x", Ty::Error, span);
        let i = ctx.fresh_var("$shift_i", Ty::Error, span);
        let xe = || core::Expr::Var(x.clone(), span);
        let ie = || core::Expr::Var(i.clone(), span);
        // Typed as the operand, so a comparison with it (`shift x 63 ==
        // minBound`) knows the type of the other side.
        let result_ty = ctx
            .resolved_expr_ty_opt(span)
            .and_then(|occ| fun_arg(&occ))
            .unwrap_or(Ty::Error);
        let body = with_case_ty(
            make_if_expr(
                app(app(b(">="), ie()), int(0)),
                app(app(b("shiftL"), xe()), ie()),
                app(app(right, xe()), app(b("negate"), ie())),
                span,
            ),
            result_ty,
        );
        return Some(core::Expr::Lam(
            x,
            Box::new(core::Expr::Lam(i, Box::new(body), span)),
            span,
        ));
    }
    if matches!(bare, "rotate" | "rotateL" | "rotateR") {
        let arg_ty = ctx.resolved_expr_ty_opt(span).and_then(|occ| fun_arg(&occ));
        let width = match &arg_ty {
            None | Some(Ty::Var(_) | Ty::Error) => 64,
            Some(t) => fixed_int_width(t)?,
        };
        let unsigned = matches!(&arg_ty, Some(Ty::Con(c)) if c.name.as_str().starts_with("Word"));
        if width < 64 && !unsigned {
            return None;
        }
        let x = ctx.fresh_var("$rot_x", Ty::Error, span);
        let i = ctx.fresh_var("$rot_i", Ty::Error, span);
        let xe = || core::Expr::Var(x.clone(), span);
        let i_mod = app(app(b("mod"), core::Expr::Var(i.clone(), span)), int(width));
        let k_expr = if bare == "rotateR" {
            app(app(b("-"), int(width)), i_mod)
        } else {
            i_mod
        };
        let k = ctx.fresh_var("$rot_k", Ty::Error, span);
        let ke = || core::Expr::Var(k.clone(), span);
        let mask = |e: core::Expr| {
            if width == 64 {
                e
            } else {
                app(app(b(".&."), e), int((1i64 << width) - 1))
            }
        };
        let rotated = mask(app(
            app(b(".|."), app(app(b("shiftL"), xe()), ke())),
            app(
                app(b("$lshr"), mask(xe())),
                app(app(b("-"), int(width)), ke()),
            ),
        ));
        let body = core::Expr::Let(
            Box::new(Bind::NonRec(
                k.clone(),
                Box::new(app(app(b("mod"), k_expr), int(width))),
            )),
            Box::new(with_case_ty(
                make_if_expr(app(app(b("=="), ke()), int(0)), xe(), rotated, span),
                arg_ty.clone().unwrap_or(Ty::Error),
            )),
            span,
        );
        return Some(core::Expr::Lam(
            x,
            Box::new(core::Expr::Lam(i, Box::new(body), span)),
            span,
        ));
    }
    // The unchecked shifts are the shifts (bhc's shift amounts are not
    // checked either); `unsafeShiftR` at an unsigned type is the logical
    // shift below.
    if bare == "unsafeShiftL" {
        return Some(b("shiftL"));
    }
    if matches!(bare, "testBit" | "setBit" | "clearBit" | "complementBit") {
        // testBit x i = x .&. bit i /= 0; setBit x i = x .|. bit i;
        // clearBit x i = x .&. complement (bit i); complementBit x i =
        // x `xor` bit i.
        let x = ctx.fresh_var("$bit_x", Ty::Error, span);
        let i = ctx.fresh_var("$bit_i", Ty::Error, span);
        let xe = core::Expr::Var(x.clone(), span);
        let the_bit = app(app(b("shiftL"), int(1)), core::Expr::Var(i.clone(), span));
        let body = match bare {
            "testBit" => app(app(b("/="), app(app(b(".&."), xe), the_bit)), int(0)),
            "setBit" => app(app(b(".|."), xe), the_bit),
            "clearBit" => app(app(b(".&."), xe), app(b("complement"), the_bit)),
            _ => app(app(b("xor"), xe), the_bit),
        };
        return Some(core::Expr::Lam(
            x,
            Box::new(core::Expr::Lam(i, Box::new(body), span)),
            span,
        ));
    }
    if bare == "bit" {
        let i = ctx.fresh_var("$bit_i", Ty::Error, span);
        let shifted = app(app(b("shiftL"), int(1)), core::Expr::Var(i.clone(), span));
        return Some(core::Expr::Lam(i, Box::new(shifted), span));
    }
    if bare == "asTypeOf" {
        let x = ctx.fresh_var("$astype_x", Ty::Error, span);
        let ignored = ctx.fresh_var("$astype_y", Ty::Error, span);
        return Some(core::Expr::Lam(
            x.clone(),
            Box::new(core::Expr::Lam(
                ignored,
                Box::new(core::Expr::Var(x, span)),
                span,
            )),
            span,
        ));
    }
    if !matches!(
        bare,
        "finiteBitSize"
            | "bitSize"
            | "countLeadingZeros"
            | "countTrailingZeros"
            | "popCount"
            | "shiftR"
            | "unsafeShiftR"
            | "isSigned"
            | "bitSizeMaybe"
    ) {
        return None;
    }
    // The operand's type. An infix occurrence can be recorded with the whole
    // application's type instead (the eager IO model's operator sections):
    // for a shift, whose result type is its operand's, that is the same.
    let shift = matches!(bare, "shiftR" | "unsafeShiftR");
    let arg_ty = ctx.resolved_expr_ty_opt(span).and_then(|occ| match occ {
        Ty::Fun(..) | Ty::Forall(..) => fun_arg(&occ),
        Ty::Con(_) | Ty::Var(_) if shift => Some(occ),
        _ => None,
    });
    // A size query or right shift at a type variable (`finiteBitSize (0 ::
    // a)` under `FiniteBits a`) stays a call, typed by its occurrence: a copy
    // of the binding at a concrete type then knows the width (a `Word`'s
    // shift is the logical one), and `numeric_specialize::
    // resolve_width_queries` settles what is left.
    if matches!(
        bare,
        "finiteBitSize"
            | "bitSize"
            | "isSigned"
            | "shiftR"
            | "unsafeShiftR"
            | "countLeadingZeros"
            | "countTrailingZeros"
            | "popCount"
    ) && matches!(&arg_ty, Some(Ty::Var(_)))
    {
        if let Some(occ) = ctx.resolved_expr_ty_opt(span) {
            return Some(core::Expr::Var(
                Var {
                    name: Symbol::intern(bare),
                    id: VarId::new(0),
                    ty: occ,
                    checked_ty: Ty::Error,
                },
                span,
            ));
        }
    }
    let unsigned = matches!(&arg_ty, Some(Ty::Con(c)) if c.name.as_str().starts_with("Word"));
    // `isSigned` by the type (a `Word` is unsigned; `Int`, its sized
    // variants and `Integer` are signed); `bitSizeMaybe` is the width of a
    // fixed-width type and `Nothing` for `Integer`.
    if matches!(bare, "isSigned" | "bitSizeMaybe") {
        let x = ctx.fresh_var("$bits_x", Ty::Error, span);
        let body = if bare == "isSigned" {
            b(if unsigned { "False" } else { "True" })
        } else {
            match &arg_ty {
                None | Some(Ty::Var(_) | Ty::Error) => app(b("Just"), int(64)),
                Some(t) => match fixed_int_width(t) {
                    Some(width) => app(b("Just"), int(width)),
                    None => b("Nothing"),
                },
            }
        };
        return Some(core::Expr::Lam(x, Box::new(body), span));
    }
    if matches!(bare, "shiftR" | "unsafeShiftR") && !unsigned {
        return (bare == "unsafeShiftR").then(|| b("shiftR"));
    }
    // An argument of unknown type is taken as the 64-bit word (`Int`); a
    // known type that is not fixed-width (`Integer`) is left to the stub.
    let width = match &arg_ty {
        None | Some(Ty::Var(_) | Ty::Error) => 64,
        Some(t) => fixed_int_width(t)?,
    };
    let x = ctx.fresh_var("$bits_x", Ty::Error, span);
    let xe = core::Expr::Var(x.clone(), span);
    let masked = || {
        if width == 64 {
            xe.clone()
        } else {
            app(app(b(".&."), xe.clone()), int((1i64 << width) - 1))
        }
    };
    let body = match bare {
        "finiteBitSize" | "bitSize" => int(width),
        "countLeadingZeros" => {
            let clz = app(b("$clz"), masked());
            if width == 64 {
                clz
            } else {
                app(app(b("-"), clz), int(64 - width))
            }
        }
        "shiftR" | "unsafeShiftR" => {
            let n = ctx.fresh_var("$bits_n", Ty::Error, span);
            let shifted = app(app(b("$lshr"), masked()), core::Expr::Var(n.clone(), span));
            core::Expr::Lam(n, Box::new(shifted), span)
        }
        "countTrailingZeros" => {
            let arg = if width == 64 {
                xe.clone()
            } else {
                app(app(b(".|."), xe.clone()), int(1i64 << width))
            };
            app(b("$ctz"), arg)
        }
        _ => app(b("$popcnt"), masked()),
    };
    Some(core::Expr::Lam(x, Box::new(body), span))
}

/// `some`/`many` at a type whose `Alternative` instance defines them (and
/// has no context): that instance's method. They are not methods of bhc's
/// builtin `Alternative` class, so binary's `instance Alternative Get`,
/// whose `many p` recurses through `many`, reached the unimplemented
/// builtin.
fn lower_instance_some_many(
    ctx: &mut LowerContext,
    name: Symbol,
    span: Span,
) -> Option<core::Expr> {
    let bare = name.as_str().rsplit('.').next()?;
    if !matches!(bare, "some" | "many" | "optional") {
        return None;
    }
    // The type it is used at; inside the instance's own methods (which the
    // type checker does not check for a builtin class), the instance's.
    let ty = match ctx.resolved_expr_ty_opt(span).and_then(|t| fun_arg(&t)) {
        Some(ty) => ty,
        None if ctx.current_instance_class().map(|c| c.as_str()) == Some("Alternative") => {
            ctx.current_instance_type()?.clone()
        }
        None => return None,
    };
    let head = {
        let mut t = &ty;
        while let Ty::App(f, _) = t {
            t = f;
        }
        t.clone()
    };
    // At a constraint's type variable (parser-combinators' `sepBy1 ::
    // Alternative m => …`): base's definitions, from the dictionary.
    // At `Maybe` or a list, the same, from bhc's dictionaries for them.
    if matches!(head, Ty::Var(_)) || plus_monad_of(&ty).is_some() {
        return if bare == "optional" {
            default_optional(ctx, &ty, &head, span)
        } else {
            default_some_many(ctx, bare == "some", &ty, &head, span)
        };
    }
    if !matches!(head, Ty::Con(_)) {
        return None;
    }
    let (inst, _) = ctx
        .class_registry()
        .resolve_instance(Symbol::intern("Alternative"), &head)
        .or_else(|| {
            ctx.class_registry()
                .resolve_instance(Symbol::intern("Alternative"), &ty)
        })?;
    if !inst.instance_constraints.is_empty() {
        return None;
    }
    if bare == "optional" {
        return default_optional(ctx, &ty, &head, span);
    }
    match inst.methods.get(&Symbol::intern(bare)) {
        Some(&id) => {
            let method = ctx.lookup_var(id)?.clone();
            Some(core::Expr::Var(method, span))
        }
        None => default_some_many(ctx, bare == "some", &ty, &head, span),
    }
}

/// A `Functor`, `Applicative` or `Monad` operation used as a VALUE at `Maybe`,
/// a list, `Either` or a pair: `zipWith (<*>) fs xs`, `map void ms`, `(<*>) <$>
/// f <*> a` in a hand-written `MaybeT`.
///
/// Applied, the code generator picks the operation by the types of its
/// arguments. Passed as a value it has none to go by, and its one wrapper for
/// them is `IO`'s: `zipWith (<*) [Just 'x'] [Nothing]` answered garbage. These
/// take the method from the type's dictionary instead, as a constrained
/// function at that type does.
fn lower_functor_method_value(
    ctx: &mut LowerContext,
    name: Symbol,
    span: Span,
) -> Option<core::Expr> {
    if !io_closure_mode() {
        return None;
    }
    let bare = unqualified_name(name.as_str());
    // The class method it is made of, and the operand whose type is the
    // functor's (`None`: the result).
    let (class, method, operand) = match bare {
        "fmap" | "<$>" | "liftM" | "liftA" => ("Functor", "fmap", Some(1)),
        "<$" => ("Functor", "<$", Some(1)),
        "<&>" | "void" | "$>" => ("Functor", "fmap", Some(0)),
        "pure" | "return" => ("Applicative", "pure", None),
        "<*>" | "ap" => ("Applicative", "<*>", Some(0)),
        "*>" => ("Applicative", "*>", Some(0)),
        "<*" => ("Applicative", "<*", Some(0)),
        ">>=" | "join" => ("Monad", ">>=", Some(0)),
        "=<<" => ("Monad", ">>=", Some(1)),
        ">>" => ("Monad", ">>", Some(0)),
        _ => return None,
    };
    let occ = refined_occurrence_ty(ctx, span)?;
    let functor = match (operand, &occ) {
        (Some(0), Ty::Fun(a, _)) => ctx.expand_type_aliases(a),
        (Some(_), Ty::Fun(_, rest)) => ctx.expand_type_aliases(&fun_arg(rest)?),
        (None, Ty::Fun(_, r)) => ctx.expand_type_aliases(r),
        _ => return None,
    };
    // At a functor that is a variable, the functions that are not themselves
    // class methods (`discard = void` under `Functor f =>`).
    let in_scope = matches!(&functor, Ty::App(head, _) if matches!(head.as_ref(), Ty::Var(_)));
    if in_scope && !matches!(bare, "void" | "join" | "=<<" | "liftM" | "liftA" | "ap") {
        return None;
    }
    let head = match &functor {
        Ty::List(_) => functor.clone(),
        Ty::App(head, _) => head.as_ref().clone(),
        Ty::Tuple(parts) if parts.len() == 2 => Ty::App(
            Box::new(Ty::Con(TyCon::new(Symbol::intern("(,)"), Kind::Star))),
            Box::new(parts[0].clone()),
        ),
        _ => return None,
    };
    // The code generator does not know the pair functor, applied or not
    // (`map (fmap f) pairs`).
    let pair = applied_head_name(&head).is_some_and(|h| h.as_str() == "(,)");
    if ctx.app_head_spans.contains(&span) && !pair {
        return None;
    }
    if !in_scope
        && plus_monad_of(&functor).is_none()
        && !pair
        && applied_head_name(&head).is_none_or(|h| h.as_str() != "Either")
    {
        return None;
    }
    let method_e = if in_scope {
        ctx.select_method_via_superclass(Symbol::intern(class), Symbol::intern(method), span)?
    } else {
        method_at_head(ctx, method, class, &head, span)?
    };
    let app = |g: core::Expr, a: core::Expr| core::Expr::App(Box::new(g), Box::new(a), span);
    let var = |v: &Var| core::Expr::Var(v.clone(), span);
    let x = ctx.fresh_var("$value_x", Ty::Error, span);
    let y = ctx.fresh_var("$value_y", Ty::Error, span);
    let lam = |v: Var, body: core::Expr| core::Expr::Lam(v, Box::new(body), span);
    Some(match bare {
        "join" => lam(
            x.clone(),
            app(app(method_e, var(&x)), lam(y.clone(), var(&y))),
        ),
        "void" => lam(
            x.clone(),
            app(app(method_e, lam(y, nullary_var("()", span))), var(&x)),
        ),
        "=<<" | "<&>" => lam(
            x.clone(),
            lam(y.clone(), app(app(method_e, var(&y)), var(&x))),
        ),
        "$>" => {
            let ignored = ctx.fresh_var("$value_i", Ty::Error, span);
            lam(
                x.clone(),
                lam(
                    y.clone(),
                    app(app(method_e, lam(ignored, var(&y))), var(&x)),
                ),
            )
        }
        _ => method_e,
    })
}

/// The method `name` of the builtin `class` at the constructor `head`: its
/// instance's at a known type, the in-scope dictionary's at a type variable.
fn method_at_head(
    ctx: &mut LowerContext,
    name: &str,
    class: &str,
    head: &Ty,
    span: Span,
) -> Option<core::Expr> {
    let (name, class) = (Symbol::intern(name), Symbol::intern(class));
    let dict = if matches!(head, Ty::Var(_)) {
        match ctx.lookup_dict_for_var_exact(class, head) {
            Some(v) => core::Expr::Var(v, span),
            None => ctx.lookup_superclass_dict_for_var_exact(class, head, span)?,
        }
    } else {
        let constraint = Constraint::new(class, head.clone(), span);
        match crate::builtin_dicts::value_monad_dict(ctx, &constraint, span) {
            Some(dict) => dict,
            None => return ctx.resolve_method_at_concrete_type(name, class, head, span),
        }
    };
    let dict_var = ctx.fresh_var("$alt_dict", Ty::Error, span);
    let select =
        crate::dictionary::select_method(&dict_var, class, name, ctx.class_registry(), span)?;
    Some(core::Expr::Let(
        Box::new(Bind::NonRec(dict_var, Box::new(dict))),
        Box::new(select),
        span,
    ))
}

/// base's `optional v = Just <$> v <|> pure Nothing`, with the instance's
/// methods (it is not a class method, so no instance defines it).
fn default_optional(ctx: &mut LowerContext, ty: &Ty, head: &Ty, span: Span) -> Option<core::Expr> {
    let method = |ctx: &mut LowerContext, name: &str, class: &str| {
        method_at_head(ctx, name, class, head, span)
    };
    let alt = method(ctx, "<|>", "Alternative")?;
    let pure_e = method(ctx, "pure", "Applicative")?;
    let fmap_e = method(ctx, "fmap", "Functor")?;
    let app = |f: core::Expr, a: core::Expr| core::Expr::App(Box::new(f), Box::new(a), span);
    let v = ctx.fresh_var("$alt_v", ty.clone(), span);
    let body = app(
        app(
            alt,
            app(
                app(fmap_e, nullary_var("Just", span)),
                core::Expr::Var(v.clone(), span),
            ),
        ),
        app(pure_e, nullary_var("Nothing", span)),
    );
    Some(core::Expr::Lam(v, Box::new(body), span))
}

/// base's defaults for an `Alternative` instance that defines neither:
///
/// ```text
/// \v -> let many_v = some_v <|> pure []
///           some_v = (:) <$> v <*> many_v
///       in many_v            -- or some_v
/// ```
///
/// with the instance's `<|>` and its `Applicative`/`Functor` methods. A
/// hand-written parser (`instance Alternative Parser` with `empty` and `<|>`
/// only) reached the unimplemented builtin.
fn default_some_many(
    ctx: &mut LowerContext,
    some: bool,
    ty: &Ty,
    head: &Ty,
    span: Span,
) -> Option<core::Expr> {
    // The constructor classes' instances are keyed at the head (`Parser`).
    let method = |ctx: &mut LowerContext, name: &str, class: &str| {
        method_at_head(ctx, name, class, head, span)
    };
    let alt = method(ctx, "<|>", "Alternative")?;
    let pure_e = method(ctx, "pure", "Applicative")?;
    let ap = method(ctx, "<*>", "Applicative")?;
    let fmap_e = method(ctx, "fmap", "Functor")?;
    let app = |f: core::Expr, a: core::Expr| core::Expr::App(Box::new(f), Box::new(a), span);
    let v = ctx.fresh_var("$alt_v", ty.clone(), span);
    let many_v = ctx.fresh_var("$alt_many", Ty::Error, span);
    let some_v = ctx.fresh_var("$alt_some", Ty::Error, span);
    let many_rhs = app(
        app(alt, core::Expr::Var(some_v.clone(), span)),
        app(pure_e, nullary_var("[]", span)),
    );
    let some_rhs = app(
        app(
            ap,
            app(
                app(fmap_e, nullary_var(":", span)),
                core::Expr::Var(v.clone(), span),
            ),
        ),
        core::Expr::Var(many_v.clone(), span),
    );
    let result = if some { some_v.clone() } else { many_v.clone() };
    let body = core::Expr::Let(
        Box::new(core::Bind::Rec(vec![
            (many_v, Box::new(many_rhs)),
            (some_v, Box::new(some_rhs)),
        ])),
        Box::new(core::Expr::Var(result, span)),
        span,
    );
    Some(core::Expr::Lam(v, Box::new(body), span))
}

/// `<>` at `ty`: its instance's, or at a type variable the `Semigroup`
/// dictionary in scope's.
fn semigroup_op(ctx: &mut LowerContext, ty: &Ty, span: Span) -> Option<core::Expr> {
    let semigroup = Symbol::intern("Semigroup");
    ctx.resolve_method_at_concrete_type(Symbol::intern("<>"), semigroup, ty, span)
        .or_else(|| {
            // At a variable the occurrence's type names afresh (an instance
            // method's body, `Semigroup a =>`): the one `Semigroup` dictionary
            // in scope.
            if !matches!(ty, Ty::Var(_)) {
                return None;
            }
            let dict = ctx.lookup_dict(semigroup)?.clone();
            crate::dictionary::select_method(
                &dict,
                semigroup,
                Symbol::intern("<>"),
                ctx.class_registry(),
                span,
            )
        })
}

/// base's default `stimes n x`, as `foldr1 (<>) (replicate n x)` over the
/// `<>` of `ty`'s `Semigroup` instance or of the dictionary in scope for it:
/// the same value, and like base an error for `n <= 0`. The count goes
/// through `toInteger` where it is not an `Int`.
fn default_stimes(ctx: &mut LowerContext, occ: &Ty, ty: &Ty, span: Span) -> Option<core::Expr> {
    let count_ty = fun_arg(occ)?;
    let op = semigroup_op(ctx, ty, span)?;
    let app = |f: core::Expr, a: core::Expr| core::Expr::App(Box::new(f), Box::new(a), span);
    let n = ctx.fresh_var("$stimes_n", count_ty.clone(), span);
    let x = ctx.fresh_var("$stimes_x", ty.clone(), span);
    let count = stimes_int_count(ctx, &count_ty, core::Expr::Var(n.clone(), span), span)?;
    let copies = app(
        app(nullary_var("replicate", span), count),
        core::Expr::Var(x.clone(), span),
    );
    let body = app(app(nullary_var("foldr1", span), op), copies);
    Some(core::Expr::Lam(
        n,
        Box::new(core::Expr::Lam(x, Box::new(body), span)),
        span,
    ))
}

/// The count of a `stimes` as an `Int`. A type left open with no dictionary
/// in scope is a machine word already.
fn stimes_int_count(
    ctx: &mut LowerContext,
    count_ty: &Ty,
    count: core::Expr,
    span: Span,
) -> Option<core::Expr> {
    let integer = match count_ty {
        Ty::Var(_) => match numeric_method_at_var(ctx, "Integral", "toInteger", count_ty, span) {
            Some(to_integer) => core::Expr::App(Box::new(to_integer), Box::new(count), span),
            None => return Some(count),
        },
        Ty::Con(c) if c.name.as_str() == "Integer" => count,
        _ if fixed_int_width(count_ty).is_some() || matches!(count_ty, Ty::Error) => {
            return Some(count)
        }
        _ => return None,
    };
    Some(integer_count_to_int(integer, span))
}

/// The dictionary a `stimes` instance method takes for its count
/// (`Integral b`), at the count type of the use `occ`. A count whose type
/// was left open is an `Int`.
fn stimes_count_dict(ctx: &mut LowerContext, occ: &Ty, span: Span) -> Option<core::Expr> {
    let integral = Symbol::intern("Integral");
    let count_ty = fun_arg(occ)?;
    if matches!(count_ty, Ty::Var(_)) {
        let known = match ctx.lookup_dict_for_var_exact(integral, &count_ty) {
            Some(d) => Some(core::Expr::Var(d, span)),
            None => ctx
                .lookup_superclass_dict_for_var_exact(integral, &count_ty, span)
                .or_else(|| {
                    ctx.lookup_untyped_dict(integral)
                        .map(|d| core::Expr::Var(d, span))
                }),
        };
        if known.is_some() {
            return known;
        }
    }
    let at = if matches!(count_ty, Ty::Var(_) | Ty::Error) {
        Ty::Con(TyCon::new(Symbol::intern("Int"), Kind::Star))
    } else {
        count_ty
    };
    ctx.resolve_dictionary(&bhc_types::Constraint::new(integral, at, span), span)
}

/// `sconcat` or `stimes` at a concrete type: the type's `Semigroup`
/// instance's own definition (bhc's `Semigroup` class has only `<>`, so they
/// are not dispatched as methods), or for `sconcat` base's default, `foldr1
/// (<>)` over the non-empty list. primitive's `PrimArray` uses `sconcat` and
/// `stimes` at `ByteArray`.
fn lower_sconcat_stimes(ctx: &mut LowerContext, name: Symbol, span: Span) -> Option<core::Expr> {
    let bare = name.as_str().rsplit('.').next()?;
    if !matches!(bare, "sconcat" | "stimes") {
        return None;
    }
    let occ = ctx.resolved_expr_ty_opt(span)?;
    // From the arguments: the builtin schemes leave the result open.
    let arg_is_list = matches!(fun_arg(&occ), Some(Ty::List(_)));
    let ty = match bare {
        "sconcat" => match fun_arg(&occ)? {
            Ty::List(e) => *e,
            Ty::App(_, e) => *e,
            _ => return None,
        },
        _ => fun_arg(&fun_result(&occ)?)?,
    };
    let semigroup = Symbol::intern("Semigroup");
    if matches!(applied_head_ty(&ty), Ty::Var(_) | Ty::Error) {
        // At a type variable (tagged's `stimes n (Tagged a) = Tagged (stimes
        // n a)` under `Semigroup a`): base's default over the `<>` of the
        // dictionary in scope.
        if !matches!(ty, Ty::Var(_)) {
            return None;
        }
        if bare == "stimes" {
            return default_stimes(ctx, &occ, &ty, span);
        }
        // `sconcat` there (parsec's `fmap Semigroup.sconcat . sequence`) is
        // the fold below, over the same `<>`.
    } else {
        // The instance's own, given its context's dictionaries (`instance
        // Semigroup a => Semigroup (Tagged s a)`'s method takes `Semigroup a`).
        if let Some(own) = ctx.instance_own_method(semigroup, Symbol::intern(bare), &ty, span) {
            if bare == "stimes" && bhc_types::numeric_class_dict_passed("Integral") {
                let dict = stimes_count_dict(ctx, &occ, span)?;
                return Some(core::Expr::App(Box::new(own), Box::new(dict), span));
            }
            return Some(own);
        }
        if bare != "sconcat" {
            return default_stimes(ctx, &occ, &ty, span);
        }
    }
    let op = semigroup_op(ctx, &ty, span)?;
    let ne = ctx.fresh_var("$sconcat_ne", Ty::Error, span);
    // bhc's builtin `sconcat` takes the elements as a list: fold it.
    if arg_is_list {
        let body = core::Expr::App(
            Box::new(core::Expr::App(
                Box::new(nullary_var("foldr1", span)),
                Box::new(op),
                span,
            )),
            Box::new(core::Expr::Var(ne.clone(), span)),
            span,
        );
        return Some(core::Expr::Lam(ne, Box::new(body), span));
    }
    let x = ctx.fresh_var("$sconcat_x", ty.clone(), span);
    let xs = ctx.fresh_var("$sconcat_xs", Ty::List(Box::new(ty)), span);
    let app = |f: core::Expr, a: core::Expr| core::Expr::App(Box::new(f), Box::new(a), span);
    let list = app(
        app(nullary_var(":", span), core::Expr::Var(x.clone(), span)),
        core::Expr::Var(xs.clone(), span),
    );
    let folded = app(app(nullary_var("foldr1", span), op), list);
    let ne_con = core::DataCon {
        name: Symbol::intern(":|"),
        ty_con: TyCon::new(Symbol::intern("NonEmpty"), Kind::Star),
        tag: 0,
        arity: 2,
    };
    let body = core::Expr::Case(
        Box::new(core::Expr::Var(ne.clone(), span)),
        vec![core::Alt {
            con: core::AltCon::DataCon(ne_con),
            binders: vec![x, xs],
            rhs: folded,
        }],
        Ty::Error,
        span,
    );
    Some(core::Expr::Lam(ne, Box::new(body), span))
}

fn applied_head_ty(t: &Ty) -> &Ty {
    match t {
        Ty::App(f, _) => applied_head_ty(f),
        other => other,
    }
}

/// The method `name` out of the dictionary for the occurrence's own type
/// variable, in scope directly or through a superclass of a dictionary about
/// that variable.
fn method_from_dict_for_type_var(
    ctx: &mut LowerContext,
    class: Symbol,
    name: Symbol,
    def_ref: &DefRef,
) -> Option<core::Expr> {
    let want = if matches!(class.as_str(), "Semigroup" | "Monoid" | "Default") {
        // Every method of these builtin classes returns the class's type.
        let mut ty = ctx.resolved_expr_ty_opt(def_ref.span)?;
        while let Ty::Fun(_, result) = ty {
            ty = *result;
        }
        ty
    } else {
        let mut params =
            ctx.class_params_from_occurrence_any(class, def_ref.def_id, def_ref.span)?;
        if params.len() != 1 {
            return None;
        }
        params.remove(0)
    };
    let want = ctx.to_signature_vars_pub(&want);
    if !matches!(want, Ty::Var(_)) {
        return None;
    }
    let dict = ctx.dict_known_for_var(class, &want, def_ref.span)?;
    let dict_var = ctx.fresh_var("$dict_for", Ty::Error, def_ref.span);
    let method = ctx.select_method_from_dict(&dict_var, class, name, def_ref.span)?;
    Some(core::Expr::Let(
        Box::new(Bind::NonRec(dict_var, Box::new(dict))),
        Box::new(method),
        def_ref.span,
    ))
}

/// `mappend` at a type whose `Monoid` instance does not define it is the
/// type's `Semigroup` `<>`, base's default (`mappend = (<>)`). colour's
/// `instance Monoid (Colour a)` defines only `mempty` and `mconcat`, and
/// uses `mappend` as a value (`foldl1' mappend`).
fn lower_mappend_default(ctx: &mut LowerContext, name: Symbol, span: Span) -> Option<core::Expr> {
    if name.as_str().rsplit('.').next() != Some("mappend") {
        return None;
    }
    let ty = fun_arg(&ctx.resolved_expr_ty_opt(span)?)?;
    if matches!(ty, Ty::Var(_) | Ty::Error) {
        return None;
    }
    let monoid = Symbol::intern("Monoid");
    let defines_mappend = ctx
        .class_registry()
        .resolve_instance(monoid, &ty)
        .map(|(inst, _)| inst.methods.contains_key(&Symbol::intern("mappend")))?;
    if defines_mappend {
        return None;
    }
    ctx.resolve_method_at_concrete_type(
        Symbol::intern("<>"),
        Symbol::intern("Semigroup"),
        &ty,
        span,
    )
}

/// `mconcat` at a type variable with a `Monoid` dictionary in scope (dlist's
/// `fold = Monoid.mconcat . toList`, in a `Foldable` method under `Monoid
/// m`): the dictionary's own `mconcat`. The builtin has no dictionary to
/// use there.
fn lower_mconcat_via_dict(ctx: &mut LowerContext, name: Symbol, span: Span) -> Option<core::Expr> {
    if name.as_str().rsplit('.').next() != Some("mconcat") {
        return None;
    }
    let monoid = Symbol::intern("Monoid");
    let Some(occ) = ctx.resolved_expr_ty_opt(span) else {
        // A builtin class's instance method has no occurrence types (typeck
        // does not check them): `fold = Monoid.mconcat . toList` in a
        // `Foldable` instance, whose `Monoid` dictionary is in scope.
        ctx.current_instance_class()?;
        let dict = ctx.lookup_dict(monoid)?.clone();
        return crate::dictionary::select_method(
            &dict,
            monoid,
            Symbol::intern("mconcat"),
            ctx.class_registry(),
            span,
        );
    };
    let ty = match fun_arg(&occ)? {
        Ty::List(e) => *e,
        Ty::App(f, e) if matches!(f.as_ref(), Ty::Con(c) if c.name.as_str() == "[]") => *e,
        _ => return None,
    };
    if !matches!(ty, Ty::Var(_)) {
        return None;
    }
    let ty = ctx.to_signature_vars_pub(&ty);
    let method = |ctx: &mut LowerContext, m: &str| {
        ctx.resolve_method_at_concrete_type(Symbol::intern(m), monoid, &ty, span)
            .or_else(|| {
                let dict = ctx.lookup_dict(monoid)?.clone();
                crate::dictionary::select_method(
                    &dict,
                    monoid,
                    Symbol::intern(m),
                    ctx.class_registry(),
                    span,
                )
            })
    };
    method(ctx, "mconcat")
}

/// `Ordering`'s `Monoid` (base's): `mempty` is `EQ`, and `a <> b` is `a`
/// unless `a` is `EQ` (data-default's `instance Default Ordering where def =
/// mempty` had no instance to use). Likewise `IntMap`'s, `IntSet`'s and
/// `Proxy`'s. By the occurrence's type.
fn lower_ordering_monoid(ctx: &mut LowerContext, name: Symbol, span: Span) -> Option<core::Expr> {
    let bare = name.as_str().rsplit('.').next()?;
    if !matches!(bare, "mempty" | "<>" | "mappend" | "mconcat") {
        return None;
    }
    let occ = ctx.resolved_expr_ty_opt(span)?;
    let ordering_ty = match bare {
        "mempty" => occ.clone(),
        "mconcat" => match fun_arg(&occ)? {
            Ty::List(e) => *e,
            _ => return None,
        },
        _ => fun_arg(&occ)?,
    };
    // The containers' and Proxy's, which have no instance to resolve:
    // `IntMap`/`IntSet` are a union with `empty`, `Proxy` has one value.
    let head = {
        let mut h = &ordering_ty;
        while let Ty::App(f, _) = h {
            h = f;
        }
        match h {
            Ty::Con(c) => c.name.as_str().to_string(),
            _ => return None,
        }
    };
    if let Some(module) = match head.as_str() {
        "IntMap" => Some("Data.IntMap"),
        "IntSet" => Some("Data.IntSet"),
        _ => None,
    } {
        return match bare {
            "mempty" => Some(nullary_var(&format!("{module}.empty"), span)),
            "<>" | "mappend" => Some(nullary_var(&format!("{module}.union"), span)),
            _ => Some(nullary_var(&format!("{module}.unions"), span)),
        };
    }
    if head == "Seq" {
        return match bare {
            "mempty" => Some(nullary_var("Data.Sequence.empty", span)),
            "<>" | "mappend" => Some(nullary_var("Data.Sequence.><", span)),
            _ => None,
        };
    }
    // `Proxy` is a name without a constructor in bhc; its one value is
    // never inspected, so the unit value stands for it.
    if head == "Proxy" && bare == "mempty" {
        return Some(nullary_var("()", span));
    }
    if head != "Ordering" {
        return None;
    }
    let ty_con = TyCon::new(Symbol::intern("Ordering"), Kind::Star);
    let con = |n: &str| {
        core::Expr::Var(
            Var {
                name: Symbol::intern(n),
                id: VarId::new(0),
                ty: ordering_ty.clone(),
                checked_ty: Ty::Error,
            },
            span,
        )
    };
    if bare == "mempty" {
        return Some(con("EQ"));
    }
    let a = ctx.fresh_var("$ord_a", ordering_ty.clone(), span);
    let b = ctx.fresh_var("$ord_b", ordering_ty.clone(), span);
    let eq = DataCon {
        name: Symbol::intern("EQ"),
        ty_con,
        tag: 1,
        arity: 0,
    };
    let case = core::Expr::Case(
        Box::new(core::Expr::Var(a.clone(), span)),
        vec![
            Alt {
                con: AltCon::DataCon(eq),
                binders: vec![],
                rhs: core::Expr::Var(b.clone(), span),
            },
            Alt {
                con: AltCon::Default,
                binders: vec![],
                rhs: core::Expr::Var(a.clone(), span),
            },
        ],
        ordering_ty.clone(),
        span,
    );
    let append = core::Expr::Lam(a, Box::new(core::Expr::Lam(b, Box::new(case), span)), span);
    if bare == "mconcat" {
        // mconcat = foldr (<>) EQ
        let app = |f: core::Expr, x: core::Expr| core::Expr::App(Box::new(f), Box::new(x), span);
        return Some(app(app(nullary_var("foldr", span), append), con("EQ")));
    }
    Some(append)
}

/// The size in bytes and kind (0 unsigned, 1 signed, 2 floating) of a type
/// `Storable` handles directly (spec/BHC-BRIEF-0007).
fn storable_layout(ty: &Ty) -> Option<(i64, i64)> {
    match ty {
        Ty::Con(c) => Some(match c.name.as_str() {
            "Word8" | "CUChar" | "CBool" => (1, 0),
            "Int8" | "CChar" | "CSChar" => (1, 1),
            "Word16" | "CUShort" => (2, 0),
            "Int16" | "CShort" => (2, 1),
            "Word32" | "CUInt" | "Char" => (4, 0),
            "Int32" | "CInt" | "Bool" => (4, 1),
            "Word" | "Word64" | "CULong" | "CSize" | "CULLong" | "WordPtr" | "CUIntPtr" => (8, 0),
            "Int" | "Int64" | "CLong" | "CLLong" | "IntPtr" | "CIntPtr" | "CPtrdiff" => (8, 1),
            "Double" | "CDouble" => (8, 2),
            "Float" | "CFloat" => (4, 2),
            _ => return None,
        }),
        // Pointers are machine words.
        Ty::App(f, _) => match f.as_ref() {
            Ty::Con(c) if matches!(c.name.as_str(), "Ptr" | "FunPtr" | "StablePtr") => Some((8, 0)),
            _ => None,
        },
        _ => None,
    }
}

/// `Foreign.Ptr`, `Foreign.Storable` and `Foreign.Marshal.Alloc` over the
/// foreign-memory primitives (spec/BHC-BRIEF-0007). A `Ptr` is its address
/// as a word, so its arithmetic is the word's; `peek`/`poke` and friends
/// take the element type from the occurrence, and an element type without a
/// layout here (a user `Storable` instance) is left to class dispatch.
fn lower_foreign_builtin(ctx: &mut LowerContext, name: Symbol, span: Span) -> Option<core::Expr> {
    // `decodeFloat`/`encodeFloat` (binary's Double/Float instances): the
    // runtime decodes the IEEE bits; which width is the occurrence's type
    // (`decodeFloat :: T -> (Integer, Int)`, `encodeFloat :: Integer -> Int
    // -> T`). At an unresolved type, Double.
    if matches!(name.as_str(), "decodeFloat" | "encodeFloat") {
        let occ = ctx.resolved_expr_ty_opt(span);
        let float_ty = occ.as_ref().and_then(|t| {
            if name.as_str() == "decodeFloat" {
                fun_arg(t)
            } else {
                fun_result(&fun_result(t)?)
            }
        });
        let single = matches!(&float_ty, Some(Ty::Con(c)) if c.name.as_str() == "Float");
        let prim = format!(
            "${}{}",
            if name.as_str() == "decodeFloat" {
                "decode_float"
            } else {
                "encode_float"
            },
            if single { "_single" } else { "" }
        );
        return Some(nullary_var(&prim, span));
    }
    // `Data.ByteString.foldl' f z bs` (and `foldl`, `foldr`) folds the
    // bytes: the list fold over `Data.ByteString.unpack bs`
    // (integer-conversion).
    if let Some((fold, unpack)) = match name.as_str() {
        "Data.ByteString.foldl'" => Some(("foldl'", "Data.ByteString.unpack")),
        "Data.ByteString.foldl" => Some(("foldl", "Data.ByteString.unpack")),
        "Data.ByteString.foldr" => Some(("foldr", "Data.ByteString.unpack")),
        _ => None,
    } {
        let app = |f: core::Expr, a: core::Expr| core::Expr::App(Box::new(f), Box::new(a), span);
        let f = ctx.fresh_var("$bsfold_f", Ty::Error, span);
        let z = ctx.fresh_var("$bsfold_z", Ty::Error, span);
        let bs = ctx.fresh_var("$bsfold_bs", Ty::Error, span);
        let body = app(
            app(
                app(nullary_var(fold, span), core::Expr::Var(f.clone(), span)),
                core::Expr::Var(z.clone(), span),
            ),
            app(nullary_var(unpack, span), core::Expr::Var(bs.clone(), span)),
        );
        return Some(core::Expr::Lam(
            f,
            Box::new(core::Expr::Lam(
                z,
                Box::new(core::Expr::Lam(bs, Box::new(body), span)),
                span,
            )),
            span,
        ));
    }
    // `Data.ByteString.splitAt n bs = (take n bs, drop n bs)`, over the
    // builtins (binary's `Get.Internal`). By its full name: bare `splitAt`
    // is the list function.
    if matches!(
        name.as_str(),
        "Data.ByteString.splitAt" | "Data.ByteString.Char8.splitAt"
    ) {
        // Typed, so the pair's type (and so how it is shown) is known.
        let bs_ty = Ty::Con(TyCon::new(Symbol::intern("ByteString"), Kind::Star));
        let int_ty = Ty::Con(TyCon::new(Symbol::intern("Int"), Kind::Star));
        let pair_ty = Ty::Tuple(vec![bs_ty.clone(), bs_ty.clone()]);
        let n = ctx.fresh_var("$bs_n", int_ty.clone(), span);
        let bs = ctx.fresh_var("$bs_s", bs_ty.clone(), span);
        let app = |f: core::Expr, x: core::Expr| core::Expr::App(Box::new(f), Box::new(x), span);
        let var = |v: &Var| core::Expr::Var(v.clone(), span);
        let typed = |name: &str, ty: Ty| {
            core::Expr::Var(
                Var {
                    name: Symbol::intern(name),
                    id: VarId::new(0),
                    ty: ty.clone(),
                    checked_ty: ty,
                },
                span,
            )
        };
        let half_ty = Ty::fun(int_ty.clone(), Ty::fun(bs_ty.clone(), bs_ty.clone()));
        let half = |op: &str| app(app(typed(op, half_ty.clone()), var(&n)), var(&bs));
        let pair_con_ty = Ty::fun(bs_ty.clone(), Ty::fun(bs_ty, pair_ty));
        let pair = app(
            app(typed("(,)", pair_con_ty), half("Data.ByteString.take")),
            half("Data.ByteString.drop"),
        );
        return Some(core::Expr::Lam(
            n,
            Box::new(core::Expr::Lam(bs, Box::new(pair), span)),
            span,
        ));
    }
    // Data.ByteString.Short: a ShortByteString is a strict ByteString at run
    // time, so the conversions are the identity and the rest are the strict
    // builtins.
    if let Some(op) = name.as_str().strip_prefix("Data.ByteString.Short.") {
        let strict = match op {
            "toShort" | "fromShort" => {
                let x = ctx.fresh_var("$sbs_x", Ty::Error, span);
                return Some(core::Expr::Lam(
                    x.clone(),
                    Box::new(core::Expr::Var(x, span)),
                    span,
                ));
            }
            _ if bhc_types::SHORT_BYTESTRING_STRICT_OPS.contains(&op) => op,
            _ => return None,
        };
        return Some(nullary_var(&format!("Data.ByteString.{strict}"), span));
    }
    // Data.ByteString.Lazy.Internal (spec/BHC-BRIEF-0007): `chunk c r` is
    // `r` when `c` is empty, else `Chunk c r`; the folds go over `toChunks`;
    // base's chunk sizes.
    match name.as_str() {
        "Data.ByteString.Lazy.Internal.chunk" => {
            let chunk_con = ctx.lookup_var(DefId::new(12232))?.clone();
            let c = ctx.fresh_var("$lbs_c", Ty::Error, span);
            let r = ctx.fresh_var("$lbs_r", Ty::Error, span);
            let app =
                |f: core::Expr, x: core::Expr| core::Expr::App(Box::new(f), Box::new(x), span);
            let var = |v: &Var| core::Expr::Var(v.clone(), span);
            let built = app(app(core::Expr::Var(chunk_con, span), var(&c)), var(&r));
            let is_empty = app(nullary_var("Data.ByteString.null", span), var(&c));
            let body = make_if_expr(is_empty, var(&r), built, span);
            return Some(core::Expr::Lam(
                c,
                Box::new(core::Expr::Lam(r, Box::new(body), span)),
                span,
            ));
        }
        "Data.ByteString.Lazy.Internal.foldrChunks"
        | "Data.ByteString.Lazy.Internal.foldlChunks"
        | "Data.ByteString.Lazy.foldrChunks"
        | "Data.ByteString.Lazy.foldlChunks" => {
            let fold = if name.as_str().ends_with("foldrChunks") {
                "foldr"
            } else {
                "foldl"
            };
            let f = ctx.fresh_var("$lbs_f", Ty::Error, span);
            let z = ctx.fresh_var("$lbs_z", Ty::Error, span);
            let l = ctx.fresh_var("$lbs_l", Ty::Error, span);
            let app =
                |f: core::Expr, x: core::Expr| core::Expr::App(Box::new(f), Box::new(x), span);
            let var = |v: &Var| core::Expr::Var(v.clone(), span);
            let chunks = app(nullary_var("Data.ByteString.Lazy.toChunks", span), var(&l));
            let body = app(app(app(nullary_var(fold, span), var(&f)), var(&z)), chunks);
            return Some(core::Expr::Lam(
                f,
                Box::new(core::Expr::Lam(
                    z,
                    Box::new(core::Expr::Lam(l, Box::new(body), span)),
                    span,
                )),
                span,
            ));
        }
        "Data.ByteString.Lazy.Internal.defaultChunkSize" => {
            return Some(core::Expr::Lit(Literal::Int(32752), Ty::Error, span));
        }
        "Data.ByteString.Lazy.Internal.smallChunkSize" => {
            return Some(core::Expr::Lit(Literal::Int(4080), Ty::Error, span));
        }
        _ => {}
    }
    // `Data.ByteString.break p bs` splits at the first byte satisfying `p`
    // (`span p` at the first one that does not): `splitAt (go 0) bs` with
    // `go i = if i >= length bs then i else if p (index bs i) then i else go
    // (i + 1)`, over the builtins (binary's `Get`).
    if matches!(
        name.as_str(),
        "Data.ByteString.break" | "Data.ByteString.span"
    ) {
        let is_span = name.as_str().ends_with("span");
        let bs_ty = Ty::Con(TyCon::new(Symbol::intern("ByteString"), Kind::Star));
        let int_ty = Ty::Con(TyCon::new(Symbol::intern("Int"), Kind::Star));
        let app = |f: core::Expr, x: core::Expr| core::Expr::App(Box::new(f), Box::new(x), span);
        let var = |v: &Var| core::Expr::Var(v.clone(), span);
        let b = |n: &str| nullary_var(n, span);
        let p = ctx.fresh_var("$bsb_p", Ty::Error, span);
        let bs = ctx.fresh_var("$bsb_s", bs_ty.clone(), span);
        let go = ctx.fresh_var("$bsb_go", Ty::fun(int_ty.clone(), int_ty.clone()), span);
        let i = ctx.fresh_var("$bsb_i", int_ty.clone(), span);
        let len = app(b("Data.ByteString.length"), var(&bs));
        let byte = app(app(b("Data.ByteString.index"), var(&bs)), var(&i));
        let hit = app(var(&p), byte);
        let hit = if is_span { app(b("not"), hit) } else { hit };
        let next = app(
            var(&go),
            app(
                app(b("+"), var(&i)),
                core::Expr::Lit(Literal::Int(1), Ty::Error, span),
            ),
        );
        let inner = make_if_expr(hit, var(&i), next, span);
        let at_end = app(app(b(">="), var(&i)), len);
        let go_body = core::Expr::Lam(
            i.clone(),
            Box::new(make_if_expr(at_end, var(&i), inner, span)),
            span,
        );
        // let k = go 0 in (take k bs, drop k bs), typed so the pair shows.
        let k = ctx.fresh_var("$bsb_k", int_ty.clone(), span);
        let typed = |name: &str, ty: Ty| {
            core::Expr::Var(
                Var {
                    name: Symbol::intern(name),
                    id: VarId::new(0),
                    ty: ty.clone(),
                    checked_ty: ty,
                },
                span,
            )
        };
        let half_ty = Ty::fun(int_ty.clone(), Ty::fun(bs_ty.clone(), bs_ty.clone()));
        let half = |op: &str| app(app(typed(op, half_ty.clone()), var(&k)), var(&bs));
        let pair_ty = Ty::Tuple(vec![bs_ty.clone(), bs_ty.clone()]);
        let pair_con_ty = Ty::fun(bs_ty.clone(), Ty::fun(bs_ty.clone(), pair_ty));
        let pair = app(
            app(typed("(,)", pair_con_ty), half("Data.ByteString.take")),
            half("Data.ByteString.drop"),
        );
        let start = app(var(&go), core::Expr::Lit(Literal::Int(0), Ty::Error, span));
        let split = core::Expr::Let(
            Box::new(Bind::NonRec(k, Box::new(start))),
            Box::new(pair),
            span,
        );
        let body = core::Expr::Let(
            Box::new(Bind::Rec(vec![(go, Box::new(go_body))])),
            Box::new(split),
            span,
        );
        return Some(core::Expr::Lam(
            p,
            Box::new(core::Expr::Lam(bs, Box::new(body), span)),
            span,
        ));
    }
    // `Data.ByteString.concat = foldr append empty`, over the builtins.
    if matches!(
        name.as_str(),
        "Data.ByteString.concat" | "Data.ByteString.Char8.concat"
    ) {
        let bs_ty = Ty::Con(TyCon::new(Symbol::intern("ByteString"), Kind::Star));
        let typed = |name: &str, ty: Ty| {
            core::Expr::Var(
                Var {
                    name: Symbol::intern(name),
                    id: VarId::new(0),
                    ty: ty.clone(),
                    checked_ty: ty,
                },
                span,
            )
        };
        let app = |f: core::Expr, x: core::Expr| core::Expr::App(Box::new(f), Box::new(x), span);
        let append = typed(
            "Data.ByteString.append",
            Ty::fun(bs_ty.clone(), Ty::fun(bs_ty.clone(), bs_ty.clone())),
        );
        let empty = typed("Data.ByteString.empty", bs_ty.clone());
        let xs = ctx.fresh_var("$bs_xs", Ty::List(Box::new(bs_ty)), span);
        let body = app(
            app(app(nullary_var("foldr", span), append), empty),
            core::Expr::Var(xs.clone(), span),
        );
        return Some(core::Expr::Lam(xs, Box::new(body), span));
    }
    let bare = name.as_str().rsplit('.').next().unwrap_or("");
    let app = |f: core::Expr, x: core::Expr| core::Expr::App(Box::new(f), Box::new(x), span);
    let b = |n: &str| nullary_var(n, span);
    let int = |n: i64| core::Expr::Lit(Literal::Int(n), Ty::Error, span);
    let lam1 = |ctx: &mut LowerContext, body: &dyn Fn(core::Expr) -> core::Expr| {
        let x = ctx.fresh_var("$ffi_x", Ty::Error, span);
        let e = body(core::Expr::Var(x.clone(), span));
        core::Expr::Lam(x, Box::new(e), span)
    };
    let lam2 = |ctx: &mut LowerContext, body: &dyn Fn(core::Expr, core::Expr) -> core::Expr| {
        let x = ctx.fresh_var("$ffi_x", Ty::Error, span);
        let y = ctx.fresh_var("$ffi_y", Ty::Error, span);
        let e = body(
            core::Expr::Var(x.clone(), span),
            core::Expr::Var(y.clone(), span),
        );
        core::Expr::Lam(x, Box::new(core::Expr::Lam(y, Box::new(e), span)), span)
    };
    // Pointer arithmetic and conversions: no type needed.
    match bare {
        "nullPtr" | "nullFunPtr" => return Some(int(0)),
        "castPtr" | "castFunPtr" | "castPtrToFunPtr" | "castFunPtrToPtr" | "ptrToIntPtr"
        | "intPtrToPtr" | "ptrToWordPtr" | "wordPtrToPtr" => return Some(lam1(ctx, &|p| p)),
        "plusPtr" => return Some(lam2(ctx, &|p, n| app(app(b("+"), p), n))),
        "minusPtr" => return Some(lam2(ctx, &|p, q| app(app(b("-"), p), q))),
        "alignPtr" => {
            // ((p + n - 1) `div` n) * n
            return Some(lam2(ctx, &|p, n| {
                let up = app(app(b("-"), app(app(b("+"), p), n.clone())), int(1));
                app(app(b("*"), app(app(b("div"), up), n.clone())), n)
            }));
        }
        "free" => return Some(lam1(ctx, &|p| app(b("$mem_free"), p))),
        // unsafeUseAsCString bs f = f (address of bs's bytes); the bytes
        // never move, and are not NUL-terminated (as in base).
        "unsafeUseAsCString" => {
            return Some(lam2(ctx, &|bs, f| app(f, app(b("$bs_address"), bs))));
        }
        "unsafeUseAsCStringLen" => {
            return Some(lam2(ctx, &|bs, f| {
                let pair = app(
                    app(b("(,)"), app(b("$bs_address"), bs.clone())),
                    app(b("Data.ByteString.length"), bs),
                );
                app(f, pair)
            }));
        }
        "mallocBytes" | "callocBytes" => return Some(lam1(ctx, &|n| app(b("$mem_alloc"), n))),
        "reallocBytes" => {
            return Some(lam2(ctx, &|p, n| app(app(b("$mem_realloc"), p), n)));
        }
        "allocaBytes" => {
            // allocaBytes n f = $mem_alloc n >>= f (never reclaimed, as nothing is)
            return Some(lam2(ctx, &|n, f| {
                app(app(b(">>="), app(b("$mem_alloc"), n)), f)
            }));
        }
        _ => {}
    }
    if !matches!(
        bare,
        "sizeOf"
            | "alignment"
            | "peek"
            | "poke"
            | "peekByteOff"
            | "pokeByteOff"
            | "peekElemOff"
            | "pokeElemOff"
            | "malloc"
            | "calloc"
            | "alloca"
    ) {
        return None;
    }
    let occ = ctx.resolved_expr_ty_opt(span)?;
    let io_arg = |t: &Ty| match t {
        Ty::App(f, x) if matches!(f.as_ref(), Ty::Con(c) if c.name.as_str() == "IO") => {
            Some(x.as_ref().clone())
        }
        _ => None,
    };
    let ptr_arg = |t: &Ty| match t {
        Ty::App(f, x) if matches!(f.as_ref(), Ty::Con(c) if c.name.as_str() == "Ptr") => {
            Some(x.as_ref().clone())
        }
        _ => None,
    };
    // The element type each name is used at.
    let elem = match bare {
        "sizeOf" | "alignment" => fun_arg(&occ)?,
        "peek" | "peekElemOff" | "peekByteOff" => {
            let mut t = occ.clone();
            while let Some(r) = fun_result(&t) {
                t = r;
            }
            io_arg(&t)?
        }
        "poke" | "pokeElemOff" => ptr_arg(&fun_arg(&occ)?)?,
        // Ptr b -> Int -> a -> IO ()
        "pokeByteOff" => fun_arg(&fun_result(&fun_result(&occ)?)?)?,
        "malloc" | "calloc" => ptr_arg(&io_arg(&occ)?)?,
        // (Ptr a -> IO b) -> IO b
        _ => ptr_arg(&fun_arg(&fun_arg(&occ)?)?)?,
    };
    if storable_layout(&elem).is_none() && crate::context::STORABLE_METHODS.contains(&bare) {
        // No builtin layout: the method comes from a `Storable` dictionary,
        // the one in scope at a type variable (`getPtr :: Storable a => …`),
        // or the type's own instance (a user record).
        let class = Symbol::intern("Storable");
        let method = Symbol::intern(bare);
        if let Ty::Var(_) = elem {
            let dict = ctx.dict_in_scope_or_via_superclass(class, span)?;
            let core::Expr::Var(dict_var, _) = dict else {
                return None;
            };
            return ctx.select_method_from_dict(&dict_var, class, method, span);
        }
        return ctx.resolve_method_at_concrete_type(method, class, &elem, span);
    }
    storable_method_at(ctx, bare, &elem, span)
}

/// A `Storable` method (or `malloc`/`calloc`/`alloca`) at element type
/// `elem`, over the foreign-memory primitives; `None` when `elem` has no
/// layout here. Used at a concrete occurrence and to build the `Storable`
/// dictionary of a builtin type (`storable_dict`).
pub(crate) fn storable_method_at(
    ctx: &mut LowerContext,
    bare: &str,
    elem: &Ty,
    span: Span,
) -> Option<core::Expr> {
    let app = |f: core::Expr, x: core::Expr| core::Expr::App(Box::new(f), Box::new(x), span);
    let b = |n: &str| nullary_var(n, span);
    let int = |n: i64| core::Expr::Lit(Literal::Int(n), Ty::Error, span);
    let lam1 = |ctx: &mut LowerContext, body: &dyn Fn(core::Expr) -> core::Expr| {
        let x = ctx.fresh_var("$ffi_x", Ty::Error, span);
        let e = body(core::Expr::Var(x.clone(), span));
        core::Expr::Lam(x, Box::new(e), span)
    };
    let lam2 = |ctx: &mut LowerContext, body: &dyn Fn(core::Expr, core::Expr) -> core::Expr| {
        let x = ctx.fresh_var("$ffi_x", Ty::Error, span);
        let y = ctx.fresh_var("$ffi_y", Ty::Error, span);
        let e = body(
            core::Expr::Var(x.clone(), span),
            core::Expr::Var(y.clone(), span),
        );
        core::Expr::Lam(x, Box::new(core::Expr::Lam(y, Box::new(e), span)), span)
    };
    let (size, kind) = storable_layout(elem)?;
    let code = int(size * 4 + kind);
    Some(match bare {
        "sizeOf" | "alignment" => lam1(ctx, &|_| int(size)),
        "peek" => lam1(ctx, &|p| {
            app(app(app(b("$mem_peek"), code.clone()), p), int(0))
        }),
        "peekByteOff" => lam2(ctx, &|p, off| {
            app(app(app(b("$mem_peek"), code.clone()), p), off)
        }),
        "peekElemOff" => lam2(ctx, &|p, i| {
            let off = app(app(b("*"), i), int(size));
            app(app(app(b("$mem_peek"), code.clone()), p), off)
        }),
        "poke" => lam2(ctx, &|p, v| {
            app(app(app(app(b("$mem_poke"), code.clone()), p), int(0)), v)
        }),
        "pokeByteOff" | "pokeElemOff" => {
            let p = ctx.fresh_var("$ffi_p", Ty::Error, span);
            let i = ctx.fresh_var("$ffi_i", Ty::Error, span);
            let v = ctx.fresh_var("$ffi_v", Ty::Error, span);
            let ie = core::Expr::Var(i.clone(), span);
            let off = if bare == "pokeElemOff" {
                app(app(b("*"), ie), int(size))
            } else {
                ie
            };
            let call = app(
                app(
                    app(app(b("$mem_poke"), code), core::Expr::Var(p.clone(), span)),
                    off,
                ),
                core::Expr::Var(v.clone(), span),
            );
            core::Expr::Lam(
                p,
                Box::new(core::Expr::Lam(
                    i,
                    Box::new(core::Expr::Lam(v, Box::new(call), span)),
                    span,
                )),
                span,
            )
        }
        "malloc" | "calloc" => app(b("$mem_alloc"), int(size)),
        // alloca f = $mem_alloc size >>= f
        _ => lam1(ctx, &|f| {
            app(app(b(">>="), app(b("$mem_alloc"), int(size))), f)
        }),
    })
}

/// The parameter type of a function type, looking through `forall`s.
fn fun_arg(ty: &Ty) -> Option<Ty> {
    match ty {
        Ty::Fun(a, _) => Some(a.as_ref().clone()),
        Ty::Forall(_, t) => fun_arg(t),
        _ => None,
    }
}

/// The result type of a function type, looking through `forall`s.
fn fun_result(ty: &Ty) -> Option<Ty> {
    match ty {
        Ty::Fun(_, r) => Some(r.as_ref().clone()),
        Ty::Forall(_, t) => fun_result(t),
        _ => None,
    }
}

/// `showsPrec d x` and `shows x` (`showsPrec 0`), BHC-BRIEF-0006. Where
/// `x`'s type has a hand-written `Show` instance that defines `showsPrec`,
/// that method. Otherwise `x` is shown at its type and parenthesized as
/// GHC's builtin and derived instances do: a negative number when `d > 6`,
/// an application (text with a space, not already bracketed or quoted) when
/// `d > 10`; then the rest of the output follows. `None` when the head is
/// neither, or `x`'s type is unknown.
fn try_lower_shows_prec(
    ctx: &mut LowerContext,
    f: &hir::Expr,
    x: &hir::Expr,
    span: Span,
) -> LowerResult<Option<core::Expr>> {
    let (head_ref, prec) = match f {
        Expr::App(head, d, _) => match head.as_ref() {
            Expr::Var(r) => (r, Some(d.as_ref())),
            _ => return Ok(None),
        },
        Expr::Var(r) => (r, None),
        _ => return Ok(None),
    };
    if ctx.is_local_value_def(head_ref.def_id) {
        return Ok(None);
    }
    let Some(name) = ctx.lookup_var(head_ref.def_id).map(|v| v.name) else {
        return Ok(None);
    };
    let bare = name.as_str().rsplit('.').next().unwrap_or("");
    match (bare, prec.is_some()) {
        ("showsPrec", true) | ("shows", false) => {}
        _ => return Ok(None),
    }
    // The argument's type, or else the one the occurrence of `showsPrec` /
    // `shows` was instantiated at (`Int -> a -> ShowS`, `a -> ShowS`): a
    // pattern variable in an instance method has no recorded type of its own.
    let from_head = || {
        let head_ty = ctx.resolved_expr_ty_opt(head_ref.span)?;
        let head_ty = if prec.is_some() {
            fun_result(&head_ty)?
        } else {
            head_ty
        };
        fun_arg(&head_ty)
    };
    let x_ty_opt = ctx
        .resolved_expr_ty_opt(x.span())
        .or_else(|| try_infer_arg_type(ctx, x))
        .or_else(from_head);
    let Some(x_ty) = x_ty_opt else {
        return Ok(None);
    };
    if matches!(x_ty, Ty::Error) {
        return Ok(None);
    }
    // At a type variable whose `Show` dictionary is in scope, the method out
    // of it (`lower_show_at_type_var`).
    if matches!(x_ty, Ty::Var(_))
        && ctx
            .dict_known_for_var(
                Symbol::intern("Show"),
                &ctx.to_signature_vars_pub(&x_ty),
                span,
            )
            .is_some()
    {
        return Ok(None);
    }
    let app = |a: core::Expr, b: core::Expr| core::Expr::App(Box::new(a), Box::new(b), span);
    let int = |n: i64| core::Expr::Lit(Literal::Int(n), Ty::Error, span);
    let d = match prec {
        Some(d) => lower_expr(ctx, d)?,
        None => int(0),
    };
    let show_class = Symbol::intern("Show");
    let shows_prec = Symbol::intern("showsPrec");
    // A hand-written `showsPrec` at this type, with the instance's
    // dictionaries applied (`instance Show a => Show (T a)`).
    let has_user_method = !matches!(x_ty, Ty::Var(_))
        && ctx
            .class_registry()
            .resolve_instance(show_class, &x_ty)
            .is_some_and(|(inst, _)| inst.methods.contains_key(&shows_prec));
    // An unconstrained instance's own `showsPrec`, called directly: the
    // dictionary `resolve_method_at_concrete_type` builds for `Show` at a
    // concrete type is the descriptor one, whose `showsPrec` dropped the
    // precedence (`showParen (p > 6)` never parenthesised).
    let direct_method = if has_user_method {
        let registry = ctx.class_registry();
        registry
            .resolve_instance(show_class, &x_ty)
            // No context dictionary to pass: an unconstrained instance, or a
            // context the instance's methods take no parameter for (`Show a
            // =>` of `instance Show (T a)` — its recursive `showsPrec 6 b` at
            // `T a` otherwise had no `Show a` dictionary in scope and fell to
            // the unknown type's descriptor).
            .filter(|(inst, _)| {
                inst.instance_constraints
                    .iter()
                    .all(|c| !registry.instance_context_needs_dict_param(show_class, c.class))
            })
            .and_then(|(inst, _)| inst.methods.get(&shows_prec).copied())
            .and_then(|id| ctx.lookup_var(id).cloned())
            .map(|v| core::Expr::Var(v, span))
    } else {
        None
    };
    let user_method = if direct_method.is_some() {
        direct_method
    } else if has_user_method {
        ctx.resolve_method_at_concrete_type(shows_prec, show_class, &x_ty, span)
    } else {
        None
    };
    let x_core = lower_expr(ctx, x)?;
    if let Some(method) = user_method {
        return Ok(Some(app(app(method, d), x_core)));
    }
    // `let x' = x; s = show x' in \rest -> wrap d s ++ rest`, `x'` at its type
    // so `show` dispatches on it.
    let xv = ctx.fresh_var("$shows_x", x_ty, span);
    let dv = ctx.fresh_var("$shows_d", Ty::Error, span);
    let sv = ctx.fresh_var("$shows_s", Ty::Error, span);
    let rest = ctx.fresh_var("$shows_rest", Ty::Error, span);
    let var = |v: &Var| core::Expr::Var(v.clone(), span);
    let b = |n: &str| nullary_var(n, span);
    let app2 = |f: core::Expr, a: core::Expr, c: core::Expr| app(app(f, a), c);
    let chr = |c: char| core::Expr::Lit(Literal::Char(c), Ty::Error, span);
    let head = app(b("head"), var(&sv));
    let negative = app2(
        b("&&"),
        app2(b(">"), var(&dv), int(6)),
        app2(b("=="), head.clone(), chr('-')),
    );
    let bracketed = app2(
        b("||"),
        app2(b("=="), head.clone(), chr('(')),
        app2(
            b("||"),
            app2(b("=="), head.clone(), chr('[')),
            app2(
                b("||"),
                app2(b("=="), head.clone(), chr('"')),
                app2(b("=="), head, chr('\'')),
            ),
        ),
    );
    let compound = app2(
        b("&&"),
        app2(b(">"), var(&dv), int(10)),
        app2(
            b("&&"),
            app2(b("elem"), chr(' '), var(&sv)),
            app(b("not"), bracketed),
        ),
    );
    let wrapped = app2(
        b(":"),
        chr('('),
        app2(b("++"), var(&sv), app2(b(":"), chr(')'), b("[]"))),
    );
    let heuristic = make_if_expr(app2(b("||"), negative, compound), wrapped, var(&sv), span);
    // Native code parenthesizes as base does (`bhc_show_infix_operand`): by
    // the text's top-level spaces and operators and the module's fixities,
    // so `showsPrec 11 ((-1) :+: Z)` is bracketed though its text starts
    // with a bracket, and `showsPrec 6` of an `infixr 5` constructor is too.
    // The heuristic is the WASM backend's.
    let fixities = core::Expr::Lit(
        Literal::String(Symbol::intern(&ctx.fixity_table)),
        Ty::Error,
        span,
    );
    let text = app(
        app(
            app(app(b("$show_prec_text"), heuristic), var(&dv)),
            fixities,
        ),
        var(&sv),
    );
    let body = app2(b("++"), text, var(&rest));
    let show_x = app(b("show"), var(&xv));
    Ok(Some(core::Expr::Let(
        Box::new(Bind::NonRec(xv, Box::new(x_core))),
        Box::new(core::Expr::Let(
            Box::new(Bind::NonRec(dv, Box::new(d))),
            Box::new(core::Expr::Let(
                Box::new(Bind::NonRec(sv, Box::new(show_x))),
                Box::new(core::Expr::Lam(rest, Box::new(body), span)),
                span,
            )),
            span,
        )),
        span,
    )))
}

/// The list of a container whose hand-written `Foldable` instance defines
/// `foldMap` but no `foldr`: `foldMap (\x -> [x]) container`, with the
/// list's `Monoid` dictionary. `length`, `sum`, `foldr` and the other folds
/// walk this list; without it they did not use the instance at all (#183).
/// `None` when the instance defines `foldr` (the folds use that) or has no
/// `foldMap`.
fn fold_map_list(
    ctx: &mut LowerContext,
    foldable_ty: &Ty,
    container: core::Expr,
    span: Span,
) -> Result<core::Expr, Box<core::Expr>> {
    let (foldable, fold_map) = (Symbol::intern("Foldable"), Symbol::intern("foldMap"));
    let only_fold_map = ctx
        .class_registry()
        .resolve_instance(foldable, foldable_ty)
        .is_some_and(|(inst, _)| !inst.methods.contains_key(&Symbol::intern("foldr")));
    let method = only_fold_map
        .then(|| ctx.instance_own_method(foldable, fold_map, foldable_ty, span))
        .flatten();
    let (Some(method), Some(dict)) = (
        method,
        list_monoid_dict(&Ty::List(Box::new(Ty::Error)), span),
    ) else {
        return Err(Box::new(container));
    };
    let x = Var {
        name: Symbol::intern("$fold_map_x"),
        id: VarId::new(0xFFE0_0110),
        ty: Ty::Error,
        checked_ty: Ty::Error,
    };
    let app = |a: core::Expr, b: core::Expr| core::Expr::App(Box::new(a), Box::new(b), span);
    let singleton = core::Expr::Lam(
        x.clone(),
        Box::new(app(
            app(nullary_var(":", span), core::Expr::Var(x, span)),
            nullary_var("[]", span),
        )),
        span,
    );
    Ok(app(app(app(method, dict), singleton), container))
}

/// The builtin listing a runtime container's values in key order, for a
/// `Map`, `IntMap` or `Set` type constructor name: what their `Foldable`
/// instances fold over.
pub(crate) fn runtime_container_elems(type_name: &str) -> Option<&'static str> {
    match type_name {
        "Map" | "Data.Map.Map" | "Data.Map.Internal.Map" | "Data.Map.Strict.Map" => {
            Some("Data.Map.elems")
        }
        "IntMap" | "Data.IntMap.IntMap" | "Data.IntMap.Internal.IntMap" => {
            Some("Data.IntMap.elems")
        }
        "Set" | "Data.Set.Set" | "Data.Set.Internal.Set" => Some("Data.Set.toList"),
        _ => None,
    }
}

fn foldable_list(
    ctx: &mut LowerContext,
    container_ty: &Ty,
    container: core::Expr,
    span: Span,
) -> Option<core::Expr> {
    // `Foldable ((,) a)`: the pair's second component is its one element.
    // Through the list builtins `elem 2 (1, 2)` was `False` and
    // `maximum (3, 9)` read the pair as a cons cell and crashed.
    if let Some(elem_ty) = pair_second(container_ty) {
        let elem_ty = elem_ty.clone();
        let app = |g: core::Expr, a: core::Expr| core::Expr::App(Box::new(g), Box::new(a), span);
        let second = app(nullary_var("snd", span), container);
        let list_ty = Ty::List(Box::new(elem_ty.clone()));
        let nil = core::Expr::Var(
            Var {
                name: Symbol::intern("[]"),
                id: VarId::new(0),
                ty: crate::context::canonical_list_spelling(&list_ty),
                checked_ty: Ty::Error,
            },
            span,
        );
        let list = app(app(nullary_var(":", span), second), nil);
        return Some(typed_list(ctx, &elem_ty, list, span));
    }
    // The instance is keyed at the constructor (`Foldable Tree`).
    let Ty::App(foldable_ty, elem_ty) = container_ty else {
        return None;
    };
    // A container known only by its `Foldable` evidence, which lists it.
    if matches!(foldable_ty.as_ref(), Ty::Var(_)) {
        let evidence = foldable_var_evidence(ctx, foldable_ty, span)?;
        let list = core::Expr::App(Box::new(evidence), Box::new(container), span);
        return Some(typed_list(ctx, elem_ty, list, span));
    }
    let head = applied_head_name(foldable_ty).map(|n| n.as_str().to_string());
    if matches!(head.as_deref(), None | Some("[]" | "List")) {
        return None;
    }
    // A newtype is its field at runtime, which the builtins already walk
    // (pandoc's `Many a = Many (Seq a)`), so it keeps them. (Its derived
    // `foldr` used to hand `f` the whole field; routing `Many` through it
    // crashed pandoc's HTML writer.)
    // A hand-written instance is not structural (dlist's `foldr f z (DList
    // g) = foldr f z (g [])`), so it is used for a newtype too.
    if head
        .as_deref()
        .is_some_and(|h| ctx.is_newtype_name(Symbol::intern(h)))
        && !defines_fold_map(ctx, foldable_ty)
        && !defines_foldr(ctx, foldable_ty)
    {
        return None;
    }
    let app = |g: core::Expr, a: core::Expr| core::Expr::App(Box::new(g), Box::new(a), span);
    // The runtime containers fold over their values in key order: their own
    // `elems`/`toList`. Through the list builtins a `Map` was walked as a
    // cons cell (`sum m` crashed, `length m` counted tree words).
    if let Some(elems) = head.as_deref().and_then(runtime_container_elems) {
        let list = app(nullary_var(elems, span), container);
        return Some(typed_list(ctx, elem_ty, list, span));
    }
    let container = match fold_map_list(ctx, foldable_ty, container, span) {
        Ok(list) => return Some(typed_list(ctx, elem_ty, list, span)),
        Err(container) => *container,
    };
    // `Maybe` and `Either e` have no instance in the class registry: their
    // one-or-none element is read off the constructor (`Nothing`/`Left _`
    // give `[]`, `Just x`/`Right x` give `[x]`).
    let builtin_shape = match head.as_deref() {
        Some("Maybe") => Some(("Maybe", ("Nothing", 0), ("Just", 1))),
        Some("Either") => Some(("Either", ("Left", 1), ("Right", 1))),
        _ => None,
    };
    let list = if let Some((type_name, (empty_con, empty_arity), (full_con, _))) = builtin_shape {
        let x = ctx.fresh_var("$foldable_x", Ty::Error, span);
        let ty_con = TyCon::new(Symbol::intern(type_name), Kind::Star);
        let con = |name: &str, tag, arity| {
            AltCon::DataCon(DataCon {
                name: Symbol::intern(name),
                ty_con: ty_con.clone(),
                tag,
                arity,
            })
        };
        // `[]` typed `[elem]`: with a known constructor the simplifier keeps
        // only this alternative, and `toList (Left 3 :: Either Int Char)`
        // printed `[]` for `""`.
        let nil = || {
            let list_ty = Ty::List(Box::new(elem_ty.as_ref().clone()));
            core::Expr::Var(
                Var {
                    name: Symbol::intern("[]"),
                    id: VarId::new(0),
                    ty: crate::context::canonical_list_spelling(&list_ty),
                    checked_ty: Ty::Error,
                },
                span,
            )
        };
        let singleton = app(
            app(nullary_var(":", span), core::Expr::Var(x.clone(), span)),
            nil(),
        );
        let ignored: Vec<Var> = (0..empty_arity)
            .map(|_| ctx.fresh_var("$foldable_none", Ty::Error, span))
            .collect();
        let alts = vec![
            Alt {
                con: con(empty_con, 0, empty_arity),
                binders: ignored,
                rhs: nil(),
            },
            Alt {
                con: con(full_con, 1, 1),
                binders: vec![x],
                rhs: singleton,
            },
        ];
        core::Expr::Case(Box::new(container), alts, Ty::Error, span)
    } else {
        // Through the class when the module declares or imports `Foldable`'s
        // methods; with only stock-derived instances the builtin class has no
        // method table, so take the instance's `foldr` directly.
        let foldable = Symbol::intern("Foldable");
        let foldr = Symbol::intern("foldr");
        let direct = ctx
            .class_registry()
            .resolve_instance(foldable, foldable_ty)
            .and_then(|(inst, _)| inst.methods.get(&foldr).copied())
            .and_then(|id| ctx.lookup_var(id).cloned())
            .map(|v| core::Expr::Var(v, span));
        // With the dictionaries of the instance's own context first: `sum`
        // over `Reverse []` (`instance Foldable f => Foldable (Reverse f)`)
        // called its `foldr` without `f`'s evidence.
        let foldr_e = ctx
            .instance_own_method(foldable, foldr, foldable_ty, span)
            .or_else(|| ctx.resolve_method_at_concrete_type(foldr, foldable, foldable_ty, span))
            .or(direct)?;
        app(
            app(
                app(foldr_e, nullary_var(":", span)),
                nullary_var("[]", span),
            ),
            container,
        )
    };
    Some(typed_list(ctx, elem_ty, list, span))
}

/// `list` let-bound at `[elem_ty]`, so codegen's list builtins and `show`
/// see the element type (an untyped list of `Char` printed as numbers).
fn typed_list(ctx: &mut LowerContext, elem_ty: &Ty, list: core::Expr, span: Span) -> core::Expr {
    let list_ty = Ty::App(
        Box::new(Ty::Con(TyCon::new(
            Symbol::intern("[]"),
            Kind::star_to_star(),
        ))),
        Box::new(elem_ty.clone()),
    );
    let v = ctx.fresh_var(
        "$foldable_list",
        crate::context::canonical_list_spelling(&list_ty),
        span,
    );
    core::Expr::Let(
        Box::new(Bind::NonRec(v.clone(), Box::new(list))),
        Box::new(core::Expr::Var(v, span)),
        span,
    )
}

/// The type of argument `pos` of a call: the argument's own recorded type,
/// or the head's instantiated parameter type when the checker recorded none
/// at the argument (`Node Leaf 'a' Leaf`).
fn call_arg_ty(
    ctx: &LowerContext,
    head_ref: &DefRef,
    args: &[&hir::Expr],
    pos: usize,
) -> Option<Ty> {
    args.get(pos)
        .and_then(|a| ctx.resolved_expr_ty_opt(a.span()))
        .or_else(|| {
            let mut t = ctx.resolved_expr_ty_opt(head_ref.span)?;
            for _ in 0..pos {
                match t {
                    Ty::Fun(_, r) => t = *r,
                    _ => return None,
                }
            }
            match t {
                Ty::Fun(p, _) => Some(*p),
                _ => None,
            }
        })
}

/// `sum`, `length`, `elem`, `mapM_`, … over a container that is not a list
/// but is `Foldable`: the builtin, which walks lists, gets the container's
/// list ([`foldable_list`]). typeck types these at any `t a` (#63); without
/// this, codegen walked a `Tree` as if it were a list. A derived instance and
/// a hand-written one resolve alike. `None` (lowered as before) for lists and
/// for containers with no instance.
fn lower_foldable_consumer(
    ctx: &mut LowerContext,
    name: Symbol,
    head_ref: &DefRef,
    args: &[&hir::Expr],
    span: Span,
) -> LowerResult<Option<core::Expr>> {
    // Not the module's own function of the name: a stream library's
    // top-level `toList :: Stream m a -> m [a]` was rewritten into the
    // builtin over a "container", and the program crashed.
    if ctx.is_local_value_def(head_ref.def_id) {
        return Ok(None);
    }
    // Only the Foldable-generic functions: `Data.Map.toList` (pairs, not
    // values), `Set.elem`, `M.null`, … are the container's own and take it
    // as it is. Rewriting those broke pandoc's baked-in data-file lookup.
    let bare = match name.as_str().rsplit_once('.') {
        None => name.as_str(),
        Some((
            "Prelude" | "Data.Foldable" | "Data.List" | "Data.OldList" | "Control.Monad"
            | "Data.Traversable" | "GHC.List" | "Data.Functor",
            op,
        )) => op,
        Some(_) => return Ok(None),
    };
    if matches!(bare, "mapAccumL" | "mapAccumR") {
        return lower_map_accum(ctx, bare, head_ref, args, span);
    }
    if let ("foldr", 3) = (bare, args.len()) {
        return lower_user_foldr(ctx, head_ref, args, span);
    }
    // `foldr f z` with the container to come (`toList = foldr (:) []` at a
    // `Tree`): `\c -> foldr f z (list of c)`. The builtin walked the tree
    // as a list and crashed.
    if let ("foldr", 2) = (bare, args.len()) {
        let Some(occ) = ctx.resolved_expr_ty_opt(head_ref.span) else {
            return Ok(None);
        };
        let third = match &occ {
            Ty::Fun(_, r) => match r.as_ref() {
                Ty::Fun(_, r) => match r.as_ref() {
                    Ty::Fun(c, _) => Some(c.as_ref().clone()),
                    _ => None,
                },
                _ => None,
            },
            _ => None,
        };
        // Under the eager IO model the head shares its application's span,
        // whose type is the `t a -> b` still to be applied.
        let container_ty = third.or_else(|| match &occ {
            Ty::Fun(c, _) if !io_closure_mode() => Some(c.as_ref().clone()),
            _ => None,
        });
        let Some(cty) = container_ty.filter(is_foldable_non_list) else {
            return Ok(None);
        };
        let c = ctx.fresh_var("$foldr_c", cty.clone(), span);
        let Some(list) = foldable_list(ctx, &cty, core::Expr::Var(c.clone(), span), span) else {
            return Ok(None);
        };
        let f = lower_expr(ctx, args[0])?;
        let z = lower_expr(ctx, args[1])?;
        let app = |a: core::Expr, b: core::Expr| core::Expr::App(Box::new(a), Box::new(b), span);
        let body = app(app(app(nullary_var("foldr", span), f), z), list);
        return Ok(Some(core::Expr::Lam(c, Box::new(body), span)));
    }
    // `fmap f m` over a `Map`/`IntMap` maps its values: the generic `fmap`
    // walked the tree as a list and segfaulted.
    // `fmap f (a, b)` is `(a, f b)`: the generic `fmap` walked the pair as a
    // list and crashed.
    if let ("fmap" | "<$>", 2) = (bare, args.len()) {
        if call_arg_ty(ctx, head_ref, args, 1).is_some_and(|t| pair_second(&t).is_some()) {
            let f = lower_expr(ctx, args[0])?;
            let pair = lower_expr(ctx, args[1])?;
            let p = ctx.fresh_var("$fmap_pair", Ty::Error, span);
            let app =
                |a: core::Expr, b: core::Expr| core::Expr::App(Box::new(a), Box::new(b), span);
            let pv = || core::Expr::Var(p.clone(), span);
            let body = app(
                app(
                    nullary_var("(,)", span),
                    app(nullary_var("fst", span), pv()),
                ),
                app(f, app(nullary_var("snd", span), pv())),
            );
            return Ok(Some(app(
                core::Expr::Lam(p.clone(), Box::new(body), span),
                pair,
            )));
        }
    }
    if let ("fmap" | "<$>", 2) = (bare, args.len()) {
        let map_fn = match call_arg_ty(ctx, head_ref, args, 1) {
            Some(Ty::App(f, _)) => match applied_head_name(&f).map(|n| n.as_str()) {
                Some(n) => match runtime_container_elems(n) {
                    Some("Data.Map.elems") => Some("Data.Map.map"),
                    Some("Data.IntMap.elems") => Some("Data.IntMap.map"),
                    _ => None,
                },
                None => None,
            },
            _ => None,
        };
        if let Some(map_fn) = map_fn {
            let f = lower_expr(ctx, args[0])?;
            let m = lower_expr(ctx, args[1])?;
            let app =
                |a: core::Expr, b: core::Expr| core::Expr::App(Box::new(a), Box::new(b), span);
            return Ok(Some(app(app(nullary_var(map_fn, span), f), m)));
        }
    }
    let container_pos = match (bare, args.len()) {
        (
            "sum" | "product" | "length" | "null" | "maximum" | "minimum" | "toList" | "concat"
            | "and" | "or",
            1,
        ) => 0,
        ("elem" | "notElem" | "any" | "all" | "mapM_" | "traverse_", 2) => 1,
        ("maximumBy" | "minimumBy" | "foldr1" | "foldl1" | "concatMap" | "find", 2) => 1,
        ("forM_" | "for_", 2) => 0,
        ("foldl" | "foldl'" | "foldM" | "foldM_", 3) => 2,
        ("foldMap", 2) => 1,
        _ => return Ok(None),
    };
    let Some(container_ty) = call_arg_ty(ctx, head_ref, args, container_pos) else {
        return Ok(None);
    };
    if !is_foldable_non_list(&container_ty) {
        return Ok(None);
    }
    // `foldMap` of a container whose instance defines it calls that method
    // ([`try_lower_user_fold_map`]); through the list it would go via the
    // `foldr` derived from this very `foldMap`, without end.
    if bare == "foldMap" {
        if let Ty::App(foldable_ty, _) = &container_ty {
            if defines_fold_map(ctx, foldable_ty) {
                return Ok(None);
            }
        }
    }
    let container = lower_expr(ctx, args[container_pos])?;
    let Some(list) = foldable_list(ctx, &container_ty, container, span) else {
        // A newtype keeps the builtin, but `toList`'s list still needs its
        // element type (`toList (Bag "xy")` printed `[120,121]`).
        if let ("toList", Ty::App(_, elem_ty)) = (bare, &container_ty) {
            let call = lower_consumer_head(ctx, head_ref)?;
            let arg = lower_expr(ctx, args[0])?;
            let list = core::Expr::App(Box::new(call), Box::new(arg), span);
            return Ok(Some(typed_list(ctx, elem_ty, list, span)));
        }
        return Ok(None);
    };
    // `toList` of the list is the list: through the builtin, the result lost
    // the list's element type and `print` showed `"ab"` as `[97,98]`.
    if bare == "toList" {
        return Ok(Some(list));
    }
    let mut result = lower_consumer_head(ctx, head_ref)?;
    let mut list = Some(list);
    for (i, arg) in args.iter().enumerate() {
        let arg_core = match list.take_if(|_| i == container_pos) {
            Some(l) => l,
            None => lower_expr(ctx, arg)?,
        };
        result = core::Expr::App(Box::new(result), Box::new(arg_core), span);
    }
    Ok(Some(result))
}

/// `mapAccumL f s c`/`mapAccumR f s c` over a container that is no list:
///
/// ```text
/// case mapAccumL f s (toList c) of (s', ys) -> (s', refill c ys)
/// ```
///
/// where `refill` traverses `c`, taking each element's result from `ys`
/// ([`refill_container`]). `None` for a list, which the builtin walks itself.
fn lower_map_accum(
    ctx: &mut LowerContext,
    name: &str,
    head_ref: &DefRef,
    args: &[&hir::Expr],
    span: Span,
) -> LowerResult<Option<core::Expr>> {
    let Some(container_ty) = call_arg_ty(ctx, head_ref, args, 2) else {
        return Ok(None);
    };
    if args.len() > 3 || !is_foldable_non_list(&container_ty) {
        return Ok(None);
    }
    let app = |g: core::Expr, a: core::Expr| core::Expr::App(Box::new(g), Box::new(a), span);
    // The arguments still to come are parameters.
    let params: Vec<Var> = (args.len()..3)
        .map(|_| ctx.fresh_var("$accum_arg", Ty::Error, span))
        .collect();
    let c = ctx.fresh_var("$accum_c", container_ty.clone(), span);
    let c_ref = core::Expr::Var(c.clone(), span);
    let Some(elems) = foldable_list(ctx, &container_ty, c_ref.clone(), span) else {
        return Ok(None);
    };
    let results = ctx.fresh_var("$accum_ys", Ty::Error, span);
    let results_ref = core::Expr::Var(results.clone(), span);
    let Some(refilled) = refill_container(ctx, &container_ty, c_ref, results_ref, span) else {
        return Ok(None);
    };
    let mut values = Vec::with_capacity(3);
    for arg in args {
        values.push(lower_expr(ctx, arg)?);
    }
    values.extend(params.iter().map(|p| core::Expr::Var(p.clone(), span)));
    let container = values
        .pop()
        .unwrap_or(core::Expr::Lit(core::Literal::Int(0), Ty::Error, span));
    let walk = values.into_iter().fold(nullary_var(name, span), app);
    let walk = app(walk, elems);
    let state = ctx.fresh_var("$accum_s", Ty::Error, span);
    let pair = |a: core::Expr, b: core::Expr| app(app(nullary_var("(,)", span), a), b);
    let rhs = pair(core::Expr::Var(state.clone(), span), refilled);
    let body = case_of_pair(walk, state, results, rhs, span);
    let call = core::Expr::Let(
        Box::new(Bind::NonRec(c, Box::new(container))),
        Box::new(body),
        span,
    );
    Ok(Some(params.into_iter().rev().fold(call, |acc, p| {
        core::Expr::Lam(p, Box::new(acc), span)
    })))
}

/// `case e of { (a, b) -> rhs }`.
fn case_of_pair(e: core::Expr, a: Var, b: Var, rhs: core::Expr, span: Span) -> core::Expr {
    let pair = DataCon {
        name: Symbol::intern("(,)"),
        ty_con: TyCon::new(Symbol::intern("(,)"), Kind::Star),
        tag: 0,
        arity: 2,
    };
    let alt = Alt {
        con: AltCon::DataCon(pair),
        binders: vec![a, b],
        rhs,
    };
    core::Expr::Case(Box::new(e), vec![alt], Ty::Error, span)
}

/// The container `c` (of type `container_ty`) with its elements replaced, in
/// order, by those of the list `ys`: `c` traversed in the applicative
/// `ys -> (ys, a)`, each step taking the head. A `Map` is rebuilt from its
/// keys. `None` for a type with no traversal to use.
fn refill_container(
    ctx: &mut LowerContext,
    container_ty: &Ty,
    c: core::Expr,
    ys: core::Expr,
    span: Span,
) -> Option<core::Expr> {
    let app = |g: core::Expr, a: core::Expr| core::Expr::App(Box::new(g), Box::new(a), span);
    let Ty::App(con_ty, _) = container_ty else {
        return None;
    };
    let evident = if matches!(con_ty.as_ref(), Ty::Var(_)) {
        Some(traversable_var_method(ctx, con_ty, span)?)
    } else {
        None
    };
    let con = match evident {
        Some(_) => Symbol::intern(""),
        None => applied_head_name(con_ty)?,
    };
    let map_module = match runtime_container_elems(con.as_str()) {
        Some("Data.Map.elems") => Some("Data.Map"),
        Some("Data.IntMap.elems") => Some("Data.IntMap"),
        Some(_) => return None,
        None => None,
    };
    if let Some(module) = map_module {
        let keys = app(nullary_var(&format!("{module}.keys"), span), c);
        let pairs = app(app(nullary_var("zip", span), keys), ys);
        // Typed at the map's keys, whose order `fromList` takes.
        let key = match con_ty.as_ref() {
            Ty::App(_, k) => k.as_ref().clone(),
            _ => Ty::Con(TyCon::new(Symbol::intern("Int"), Kind::Star)),
        };
        let entries = Ty::List(Box::new(Ty::Tuple(vec![key, Ty::Error])));
        let map_ty = Ty::App(con_ty.clone(), Box::new(Ty::Error));
        let mut from_list = nullary_var("Data.Map.fromList", span);
        if let core::Expr::Var(v, _) = &mut from_list {
            v.ty = Ty::fun(entries, map_ty);
        }
        return Some(app(from_list, pairs));
    }
    // `\_ ys -> (tail ys, head ys)`
    let ignored = ctx.fresh_var("$refill_x", Ty::Error, span);
    let rest = ctx.fresh_var("$refill_ys", Ty::Error, span);
    let of_rest = |f: &str| app(nullary_var(f, span), core::Expr::Var(rest.clone(), span));
    let step = app(
        app(nullary_var("(,)", span), of_rest("tail")),
        of_rest("head"),
    );
    let step = core::Expr::Lam(rest.clone(), Box::new(step), span);
    let step = core::Expr::Lam(ignored, Box::new(step), span);
    let derived = con.as_str() == "Maybe" || ctx.derived_traversables.contains_key(&con);
    let traversal = if let Some(traverse) = evident {
        let dict = crate::builtin_dicts::state_applicative_dict(ctx, span);
        app(traverse, dict)
    } else if derived {
        let (bind, pure) = crate::builtin_dicts::state_monad_ops(ctx, span);
        let spec = derived_traversal_fn(ctx, con, &TraversalMonad::Passed, span)?;
        app(app(spec, bind), pure)
    } else {
        let method = ctx.instance_own_method(
            Symbol::intern("Traversable"),
            Symbol::intern("traverse"),
            con_ty,
            span,
        )?;
        let dict = crate::builtin_dicts::state_applicative_dict(ctx, span);
        app(method, dict)
    };
    let filled = app(app(app(traversal, step), c), ys);
    let left = ctx.fresh_var("$refill_left", Ty::Error, span);
    let out = ctx.fresh_var("$refill_out", Ty::Error, span);
    let out_ref = core::Expr::Var(out.clone(), span);
    Some(case_of_pair(filled, left, out, out_ref, span))
}

thread_local! {
    /// Set while [`lower_foldable_consumer_value`] lowers the head it wraps,
    /// so that occurrence takes the ordinary path.
    static FOLDABLE_VALUE_GUARD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The builtin head of a `Foldable` consumer whose container argument is
/// already its list, lowered without [`lower_foldable_consumer_value`]'s
/// eta-expansion (which would fold the list a second time as the container).
fn lower_consumer_head(ctx: &mut LowerContext, head_ref: &DefRef) -> LowerResult<core::Expr> {
    let prev = FOLDABLE_VALUE_GUARD.with(|g| g.replace(true));
    let head = lower_expr(ctx, &hir::Expr::Var(*head_ref));
    FOLDABLE_VALUE_GUARD.with(|g| g.set(prev));
    head
}

/// A `Foldable` consumer used as a value (`fmap toList m`, `map sum trees`,
/// `any even` passed on) at a non-list container: `\a1..an -> head a1 ..
/// (list an) ..`, the container replaced by its list as
/// [`lower_foldable_consumer`] does for a saturated call. As a bare value the
/// builtin walked a `Tree` as a cons cell: `fmap toList (Just t)` printed an
/// address and `fmap sum (Just t)` crashed.
fn lower_foldable_consumer_value(
    ctx: &mut LowerContext,
    name: Symbol,
    def_ref: &DefRef,
) -> LowerResult<Option<core::Expr>> {
    if FOLDABLE_VALUE_GUARD.with(std::cell::Cell::get) || ctx.is_local_value_def(def_ref.def_id) {
        return Ok(None);
    }
    let bare = match name.as_str().rsplit_once('.') {
        None => name.as_str(),
        Some(("Prelude" | "Data.Foldable" | "Data.List" | "Data.OldList" | "GHC.List", op)) => op,
        Some(_) => return Ok(None),
    };
    if matches!(bare, "mapAccumL" | "mapAccumR") {
        return lower_map_accum(ctx, bare, def_ref, &[], def_ref.span);
    }
    let (arity, container_pos) = match bare {
        "sum" | "product" | "length" | "null" | "maximum" | "minimum" | "toList" | "concat"
        | "and" | "or" => (1, 0),
        "elem" | "notElem" | "any" | "all" | "concatMap" | "find" => (2, 1),
        "maximumBy" | "minimumBy" | "foldr1" | "foldl1" => (2, 1),
        "foldl" | "foldl'" => (3, 2),
        _ => return Ok(None),
    };
    let span = def_ref.span;
    let Some(mut occ) = ctx.resolved_expr_ty_opt(span) else {
        return Ok(None);
    };
    let mut param_tys = Vec::with_capacity(arity);
    for _ in 0..arity {
        let Ty::Fun(p, r) = occ else {
            return Ok(None);
        };
        param_tys.push(*p);
        occ = *r;
    }
    let container_ty = param_tys[container_pos].clone();
    if !is_foldable_non_list(&container_ty) {
        return Ok(None);
    }
    let params: Vec<_> = param_tys
        .into_iter()
        .map(|t| ctx.fresh_var("$fold_arg", t, span))
        .collect();
    let container = core::Expr::Var(params[container_pos].clone(), span);
    let Some(list) = foldable_list(ctx, &container_ty, container, span) else {
        return Ok(None);
    };
    let body = if bare == "toList" {
        match &container_ty {
            Ty::App(_, elem_ty) => typed_list(ctx, &elem_ty.clone(), list, span),
            _ => list,
        }
    } else {
        let mut call = lower_consumer_head(ctx, def_ref)?;
        let mut list = Some(list);
        for (i, p) in params.iter().enumerate() {
            let a = match list.take_if(|_| i == container_pos) {
                Some(l) => l,
                None => core::Expr::Var(p.clone(), span),
            };
            call = core::Expr::App(Box::new(call), Box::new(a), span);
        }
        call
    };
    let lam = params
        .into_iter()
        .rev()
        .fold(body, |acc, p| core::Expr::Lam(p, Box::new(acc), span));
    Ok(Some(lam))
}

/// `foldr f z c` over a type with a hand-written `Foldable` instance: that
/// instance's `foldr`. Codegen's builtin walks lists, and derived instances
/// (`$derived_foldr_*`), which it dispatches itself; anything else it walked
/// as a list, including the recursive `foldr` inside the instance (#66).
/// `None` for lists, newtypes, derived instances and types with none.
fn lower_user_foldr(
    ctx: &mut LowerContext,
    head_ref: &DefRef,
    args: &[&hir::Expr],
    span: Span,
) -> LowerResult<Option<core::Expr>> {
    // A pair, or a container known only by its `Foldable` evidence.
    let pair_ty = call_arg_ty(ctx, head_ref, args, 2)
        .filter(|t| pair_second(t).is_some() || is_evident_foldable(ctx, t, span));
    if let Some(pair_ty) = pair_ty {
        // `foldr f z (a, b)` is `f b z`, through the pair's one-element list.
        let container = lower_expr(ctx, args[2])?;
        let Some(list) = foldable_list(ctx, &pair_ty, container, span) else {
            return Ok(None);
        };
        let f = lower_expr(ctx, args[0])?;
        let z = lower_expr(ctx, args[1])?;
        let app = |a: core::Expr, b: core::Expr| core::Expr::App(Box::new(a), Box::new(b), span);
        return Ok(Some(app(app(app(nullary_var("foldr", span), f), z), list)));
    }
    let Some(Ty::App(con_ty, _)) = call_arg_ty(ctx, head_ref, args, 2) else {
        return Ok(None);
    };
    let Some(con) = applied_head_name(&con_ty) else {
        return Ok(None);
    };
    if matches!(con.as_str(), "[]" | "List")
        || (ctx.is_newtype_name(con) && !defines_fold_map(ctx, &con_ty))
    {
        return Ok(None);
    }
    // `Maybe`/`Either e`: the list's `foldr` over their one-or-none element
    // list. The builtin walked `Just 'a'` as a cons cell and crashed; a
    // `Map`/`Set` likewise folds over its values.
    if matches!(con.as_str(), "Maybe" | "Either") || runtime_container_elems(con.as_str()).is_some()
    {
        let Some(container_ty) = call_arg_ty(ctx, head_ref, args, 2) else {
            return Ok(None);
        };
        let container = lower_expr(ctx, args[2])?;
        let Some(list) = foldable_list(ctx, &container_ty, container, span) else {
            return Ok(None);
        };
        let f = lower_expr(ctx, args[0])?;
        let z = lower_expr(ctx, args[1])?;
        let app = |a: core::Expr, b: core::Expr| core::Expr::App(Box::new(a), Box::new(b), span);
        return Ok(Some(app(app(app(nullary_var("foldr", span), f), z), list)));
    }
    // An instance with `foldMap` but no `foldr`: the list's `foldr` over the
    // list `foldMap` builds.
    let container = lower_expr(ctx, args[2])?;
    let container = match fold_map_list(ctx, &con_ty, container, span) {
        Ok(list) => {
            let f = lower_expr(ctx, args[0])?;
            let z = lower_expr(ctx, args[1])?;
            let app =
                |a: core::Expr, b: core::Expr| core::Expr::App(Box::new(a), Box::new(b), span);
            return Ok(Some(app(app(app(nullary_var("foldr", span), f), z), list)));
        }
        Err(container) => *container,
    };
    let foldr = Symbol::intern("foldr");
    let foldable = Symbol::intern("Foldable");
    let derived = ctx
        .class_registry()
        .resolve_instance(foldable, &con_ty)
        .and_then(|(inst, _)| inst.methods.get(&foldr).copied())
        .and_then(|id| ctx.lookup_var(id))
        .is_some_and(|v| v.name.as_str().starts_with("$derived_foldr_"));
    if derived {
        return Ok(None);
    }
    let Some(mut call) = ctx.instance_own_method(foldable, foldr, &con_ty, span) else {
        return Ok(None);
    };
    for arg in &args[..2] {
        let a = lower_expr(ctx, arg)?;
        call = core::Expr::App(Box::new(call), Box::new(a), span);
    }
    Ok(Some(core::Expr::App(
        Box::new(call),
        Box::new(container),
        span,
    )))
}

/// A pair's second component type, for `Foldable ((,) a)`/`Functor ((,) a)`:
/// the pair is spelled `(a, b)` or, applied, `(,) a b`.
fn pair_second(ty: &Ty) -> Option<&Ty> {
    match ty {
        Ty::Tuple(parts) if parts.len() == 2 => Some(&parts[1]),
        Ty::App(f, b) => match f.as_ref() {
            Ty::App(con, _) if matches!(con.as_ref(), Ty::Con(tc) if tc.name.as_str() == "(,)") => {
                Some(b.as_ref())
            }
            _ => None,
        },
        _ => None,
    }
}

/// The `Foldable` dictionary in scope for the type variable `ty`
/// ([`crate::dictionary::DictContext::foldable_dict`]).
fn foldable_var_evidence(ctx: &LowerContext, ty: &Ty, span: Span) -> Option<core::Expr> {
    if !crate::dictionary::foldable_dicts_enabled() {
        return None;
    }
    let foldable = Symbol::intern("Foldable");
    ctx.dict_for_exact_var(foldable, ty, span).or_else(|| {
        ctx.lookup_untyped_dict(foldable)
            .map(|v| core::Expr::Var(v, span))
    })
}

/// Whether `ty` is `t a` for a type variable `t` whose `Foldable` dictionary
/// is in scope.
fn is_evident_foldable(ctx: &LowerContext, ty: &Ty, span: Span) -> bool {
    matches!(ty, Ty::App(f, _) if matches!(f.as_ref(), Ty::Var(_))
        && foldable_var_evidence(ctx, f, span).is_some())
}

/// Whether `ty` is `T a` for a `T` that is not the list type, so a
/// `Foldable` consumer goes through [`foldable_list`].
fn is_foldable_non_list(ty: &Ty) -> bool {
    // `Foldable ((,) a)`: a pair holds its second component.
    if pair_second(ty).is_some() {
        return true;
    }
    let Ty::App(f, _) = ty else {
        return false;
    };
    if matches!(f.as_ref(), Ty::Var(_)) {
        return crate::dictionary::foldable_dicts_enabled();
    }
    !matches!(
        applied_head_name(f)
            .map(|n| n.as_str().to_string())
            .as_deref(),
        None | Some("[]" | "List")
    )
}

/// [`try_lower_monadic_traversal`] once the head and its arguments are known.
fn lower_monadic_traversal_spine(
    ctx: &mut LowerContext,
    head_ref: &DefRef,
    args: Vec<&hir::Expr>,
    span: Span,
) -> LowerResult<Option<core::Expr>> {
    // A function the module defines itself is called as written, whatever
    // its name (a user `toList`, `mapM_`).
    if ctx.is_local_value_def(head_ref.def_id) {
        return Ok(None);
    }
    let Some(name) = ctx.lookup_var(head_ref.def_id).map(|v| v.name) else {
        return Ok(None);
    };
    // `mapM_`/`forM_` over a non-list `Foldable` take the monadic rewrite
    // below when it applies (the closure IO model runs the actions it
    // builds); otherwise, as the other consumers, the builtin over the list.
    if let Some(e) = lower_monadic_traversal_spine_inner(ctx, name, head_ref, &args, span)? {
        return Ok(Some(e));
    }
    lower_foldable_consumer(ctx, name, head_ref, &args, span)
}

/// The two-constructor containers [`traverse_sum`] handles: the constructor
/// that holds no element (`Nothing`, `Left e`) and the one that holds it.
#[derive(Clone, Copy)]
enum SumShape {
    Maybe,
    Either,
}

impl SumShape {
    fn of(type_name: &str) -> Option<Self> {
        match type_name {
            "Maybe" => Some(Self::Maybe),
            "Either" => Some(Self::Either),
            _ => None,
        }
    }
}

/// `traverse f c` over `Maybe`/`Either e`, through `>>=` and `pure`:
///
/// ```text
/// case c of { Nothing -> pure Nothing; Just x -> f x >>= \y -> pure (Just y) }
/// case c of { Left e -> pure (Left e); Right x -> f x >>= \y -> pure (Right y) }
/// ```
fn traverse_sum(
    ctx: &mut LowerContext,
    shape: SumShape,
    f: core::Expr,
    container: core::Expr,
    bind_e: core::Expr,
    pure_e: core::Expr,
    span: Span,
) -> core::Expr {
    let (type_name, empty_name, empty_arity, full_name) = match shape {
        SumShape::Maybe => ("Maybe", "Nothing", 0, "Just"),
        SumShape::Either => ("Either", "Left", 1, "Right"),
    };
    let app = |g: core::Expr, a: core::Expr| core::Expr::App(Box::new(g), Box::new(a), span);
    let tycon = TyCon::new(Symbol::intern(type_name), Kind::Star);
    let con = |name: &str, tag, arity| {
        AltCon::DataCon(DataCon {
            name: Symbol::intern(name),
            ty_con: tycon.clone(),
            tag,
            arity,
        })
    };
    // The element-free constructor is rebuilt, not reused: its type changes
    // (`Left e :: Either e a` becomes `Either e b`).
    let empty_binders: Vec<Var> = (0..empty_arity)
        .map(|_| ctx.fresh_var("$trav_e", Ty::Error, span))
        .collect();
    let mut empty_val = nullary_var(empty_name, span);
    for b in &empty_binders {
        empty_val = app(empty_val, core::Expr::Var(b.clone(), span));
    }
    let x = ctx.fresh_var("$trav_x", Ty::Error, span);
    let y = ctx.fresh_var("$trav_y", Ty::Error, span);
    let rebuild = core::Expr::Lam(
        y.clone(),
        Box::new(app(
            pure_e.clone(),
            app(nullary_var(full_name, span), core::Expr::Var(y, span)),
        )),
        span,
    );
    let full_rhs = app(
        app(bind_e, app(f, core::Expr::Var(x.clone(), span))),
        rebuild,
    );
    let alts = vec![
        Alt {
            con: con(empty_name, 0, empty_arity),
            binders: empty_binders,
            rhs: app(pure_e, empty_val),
        },
        Alt {
            con: con(full_name, 1, 1),
            binders: vec![x],
            rhs: full_rhs,
        },
    ];
    core::Expr::Case(Box::new(container), alts, Ty::Error, span)
}

/// [`lower_monadic_traversal_spine`] for everything but the plain `Foldable`
/// consumers.
fn lower_monadic_traversal_spine_inner(
    ctx: &mut LowerContext,
    name: Symbol,
    head_ref: &DefRef,
    args: &[&hir::Expr],
    span: Span,
) -> LowerResult<Option<core::Expr>> {
    // `ap mf mx` is `<*>` written through the Monad; codegen has no
    // implementation for it and aborts with `stub: ap not implemented`.
    if is_control_monad_ap(name) && args.len() == 2 {
        // At the list monad, the list's `<*>`.
        let at_list = ctx
            .resolved_expr_ty_opt(span)
            .is_some_and(|t| is_list_ty(&t))
            || matches!(ctx.resolved_expr_ty_opt(head_ref.span), Some(Ty::Fun(a, _)) if is_list_ty(&a));
        if at_list {
            let f = core::Expr::App(
                Box::new(list_ap_lambda(ctx, span)),
                Box::new(lower_expr(ctx, args[0])?),
                span,
            );
            return Ok(Some(core::Expr::App(
                Box::new(f),
                Box::new(lower_expr(ctx, args[1])?),
                span,
            )));
        }
        return lower_monadic_ap(ctx, args[0], args[1], head_ref.span, span);
    }
    // `void`, `liftM` and `liftM2` are the same shape: bind each action, then
    // `pure` of something built from the results. parsec's `<*` is
    // `do { x <- p; void q; return x }`, so `anyChar <* anyChar` crashed.
    // `when c a` / `unless c a` — codegen's versions run the action as they
    // build it, so at `ParsecT` the parser ran during construction and the
    // caller got whatever it returned.
    if let ("when" | "unless", 2) = (name.as_str(), args.len()) {
        let monad_ty = traversal_monad_ty(ctx, span, head_ref.span, 2);
        let pure_e = match &monad_ty {
            Some(m) if !monad_runs_eagerly(m) && applied_head_name(m).is_some() => ctx
                .resolve_method_at_concrete_type(
                    Symbol::intern("pure"),
                    Symbol::intern("Applicative"),
                    m,
                    span,
                ),
            // `when c (Just ())`: the builtin's is `IO`'s.
            Some(m)
                if io_closure_mode()
                    && applied_head_name(m).is_some_and(|h| {
                        matches!(h.as_str(), "Maybe" | "Either" | "[]" | "List")
                    }) =>
            {
                traversal_ops(ctx, m, span).map(|(_, pure_e)| pure_e)
            }
            // Under the closure IO model, a monad that is still a variable
            // (`report :: PandocMonad m => …`) takes `pure` from the in-scope
            // dictionary. The builtin's skip branch is IO's `pure ()`, which
            // pandoc's `report` returned at `PandocIO` and crashed on.
            Some(Ty::Var(_)) | None if io_closure_mode() => ctx.select_method_via_superclass(
                Symbol::intern("Monad"),
                Symbol::intern("pure"),
                head_ref.span,
            ),
            _ => None,
        };
        if let Some(pure_e) = pure_e {
            let cond = lower_expr(ctx, args[0])?;
            // The action is an argument at `m ()`: lowered as one, so a
            // method inside (`unless c (S.put xs)` at `State`) gets the
            // expected type its dictionary is resolved from.
            let action_ty = monad_ty
                .as_ref()
                .filter(|m| !matches!(m, Ty::Var(_)))
                .map(|m| Ty::App(Box::new(m.clone()), Box::new(Ty::unit())));
            let action = lower_value_arg(ctx, args[1], action_ty.as_ref())?;
            let skip = core::Expr::App(Box::new(pure_e), Box::new(nullary_var("()", span)), span);
            let (then_e, else_e) = if name.as_str() == "when" {
                (action, skip)
            } else {
                (skip, action)
            };
            return Ok(Some(make_if_expr(cond, then_e, else_e, span)));
        }
    }
    if let Some((n_actions, build)) = match (name.as_str(), args.len()) {
        ("void", 1) => Some((1usize, MonadicShape::Unit)),
        ("liftM" | "liftA" | "fmapM", 2) => Some((1, MonadicShape::ApplyFn)),
        // `liftA2` is `liftM2` for every monad; its own builtin is an RTS stub,
        // and pandoc reaches it through `instance Semigroup (Future s a)`.
        ("liftM2" | "liftA2", 3) => Some((2, MonadicShape::ApplyFn)),
        _ => None,
    } {
        return lower_monadic_lift(ctx, args, n_actions, build, head_ref.span, span);
    }
    if let Some(e) = lower_monadic_fold_family(ctx, name, args, head_ref.span, span)? {
        return Ok(Some(e));
    }
    // `collect`: the result list is kept. `elems`: the arguments are already
    // actions, there is no function to apply.
    // `missing_list`: the function is there but the container is not, which is
    // how a point-free definition arrives — `string = mapM char` is eta
    // expanded only after lowering, so HIR holds `mapM char` alone. The
    // rewrite supplies the container as a lambda parameter.
    let (collect, elems, flipped, missing_list) = match (name.as_str(), args.len()) {
        ("mapM_" | "traverse_" | "mapA_", 2) => (false, false, false, false),
        ("mapM_" | "traverse_" | "mapA_", 1) => (false, false, false, true),
        ("mapM" | "traverse", 2) => (true, false, false, false),
        ("mapM" | "traverse", 1) => (true, false, false, true),
        ("forM_" | "for_", 2) => (false, false, true, false),
        ("forM" | "for", 2) => (true, false, true, false),
        ("sequence_" | "sequenceA_", 1) => (false, true, false, false),
        ("sequence" | "sequenceA", 1) => (true, true, false, false),
        // Bare, as a value: the list arrives as a lambda parameter.
        ("sequence_" | "sequenceA_", 0) => (false, true, false, true),
        ("sequence" | "sequenceA", 0) => (true, true, false, true),
        // These are `sequence`/`sequence_` of a derived list of actions (see
        // `derived_actions` below): `zipWith f xs ys`, `replicate n act`.
        ("zipWithM", 3) | ("replicateM", 2) => (true, true, false, false),
        ("zipWithM_", 3) | ("replicateM_", 2) => (false, true, false, false),
        _ => return Ok(None),
    };
    let n_arrows = if missing_list {
        args.len() + 1
    } else {
        args.len()
    };
    let monad_ty = match traversal_monad_ty(ctx, span, head_ref.span, n_arrows) {
        Some(t) => t,
        None => {
            if std::env::var("BHC_DBG_TRAV").is_ok() {
                eprintln!("trav {}: no monad type", name.as_str());
            }
            return Ok(None);
        }
    };
    if std::env::var("BHC_DBG_TRAV").is_ok() {
        eprintln!(
            "trav {}: monad {:?}",
            name.as_str(),
            applied_head_name(&monad_ty)
        );
    }
    if let Some(e) = lower_user_traversal(ctx, name, args, head_ref, &monad_ty, span)? {
        return Ok(Some(e));
    }
    if let Some(e) = lower_generated_traversal(ctx, name, args, head_ref, &monad_ty, span)? {
        return Ok(Some(e));
    }
    let mut short_circuit = short_circuit_monad_ops(ctx, &monad_ty, span);
    // The list monad, through `concatMap`: `zipWithM` at a list found no
    // `>>=` instance and crashed in codegen's IO loop.
    if short_circuit.is_none()
        && matches!(
            applied_head_name(&monad_ty).as_ref().map(|n| n.as_str()),
            Some("[]" | "List")
        )
    {
        short_circuit = traversal_ops(ctx, &monad_ty, span);
    }
    // A monad that is still a variable (`traverse g mx` under `Monad m =>`)
    // takes `>>=` and `pure` from the in-scope dictionary; codegen's builtin
    // traversal cannot run actions of an unknown monad and segfaulted (#63).
    if short_circuit.is_none() && matches!(monad_ty, Ty::Var(_)) {
        let bind = ctx.select_method_via_superclass(
            Symbol::intern("Monad"),
            Symbol::intern(">>="),
            head_ref.span,
        );
        let pure = ctx.select_method_via_superclass(
            Symbol::intern("Monad"),
            Symbol::intern("pure"),
            head_ref.span,
        );
        if let (Some(b), Some(p)) = (bind, pure) {
            short_circuit = Some((b, p));
        } else if let Some(e) = lower_applicative_list_traversal(
            ctx,
            args,
            &monad_ty,
            collect,
            elems,
            flipped,
            missing_list,
            head_ref.span,
            span,
        )? {
            // Only an `Applicative` in scope (a hand-written `traverse`'s
            // `Applicative f`): `traverse (traverse g) rs` inside it went to
            // the builtin, which ran at no applicative at all, and
            // `traverse Just (Rose 1 [])` was `Nothing`.
            return Ok(Some(e));
        }
    }
    if short_circuit.is_none()
        && (monad_runs_eagerly(&monad_ty) || applied_head_name(&monad_ty).is_none())
    {
        return Ok(None);
    }
    // A builtin transformer (`StateT s IO`) has no instance a dictionary can be
    // built from, but codegen lowers the builtin `>>=`/`return` at the layer
    // their Var's type names (see `annotate_monad_head_tys`). Codegen's own
    // `mapM` is a plain `map` that never runs the actions.
    let builtin_layer = !io_closure_mode()
        && matches!(
            applied_head_name(&monad_ty)
                .map(|n| n.as_str().to_string())
                .as_deref(),
            Some("StateT" | "ReaderT" | "ExceptT" | "WriterT")
        );
    let typed_builtin = |name: &str| {
        core::Expr::Var(
            Var {
                name: Symbol::intern(name),
                id: VarId::new(0),
                ty: Ty::Fun(Box::new(Ty::Error), Box::new(monad_ty.clone())),
                checked_ty: Ty::Error,
            },
            span,
        )
    };
    let (bind_e, pure_e) = if let Some(ops) = short_circuit {
        ops
    } else {
        let Some(bind_e) = ctx
            .resolve_method_at_concrete_type(
                Symbol::intern(">>="),
                Symbol::intern("Monad"),
                &monad_ty,
                span,
            )
            .or_else(|| builtin_layer.then(|| typed_builtin(">>=")))
        else {
            if std::env::var("BHC_DBG_TRAV").is_ok() {
                eprintln!("trav {}: no >>= at {:?}", name.as_str(), monad_ty);
            }
            // An Applicative that is no Monad (async's `Concurrently`):
            // the list traversal through `pure`/`fmap`/`<*>`.
            return lower_applicative_list_traversal(
                ctx,
                args,
                &monad_ty,
                collect,
                elems,
                flipped,
                missing_list,
                head_ref.span,
                span,
            );
        };
        let Some(pure_e) = ctx
            .resolve_method_at_concrete_type(
                Symbol::intern("pure"),
                Symbol::intern("Applicative"),
                &monad_ty,
                span,
            )
            .or_else(|| builtin_layer.then(|| typed_builtin("return")))
        else {
            if std::env::var("BHC_DBG_TRAV").is_ok() {
                eprintln!("trav {}: no pure at {:?}", name.as_str(), monad_ty);
            }
            return Ok(None);
        };
        (bind_e, pure_e)
    };

    // The rewrite is a LIST fold. A `traverse` over another Traversable
    // (`traverse f (Pair a b)`, a derived instance) must reach its instance;
    // folding it as a list read the pair's fields as cons cells.
    // The container's type: its own recorded type, else the traversal's
    // parameter type at that position (`traverse :: … -> Pair a -> …`).
    // (A point-free `traverse f` is retried without its container: the
    // position is still 1, read off the head's type.)
    let container_pos = if derived_actions_name(name) {
        None
    } else if elems || flipped {
        Some(0)
    } else {
        Some(1)
    };
    let container_ty = container_pos.and_then(|pos| {
        args.get(pos)
            .and_then(|a| ctx.resolved_expr_ty_opt(a.span()))
            .or_else(|| {
                let mut t = ctx.resolved_expr_ty_opt(head_ref.span)?;
                for _ in 0..pos {
                    match t {
                        Ty::Fun(_, r) => t = *r,
                        _ => return None,
                    }
                }
                match t {
                    Ty::Fun(p, _) => Some(*p),
                    _ => None,
                }
            })
    });
    if std::env::var("BHC_DBG_TRAV").is_ok() {
        eprintln!("trav {}: container {:?}", name.as_str(), container_ty);
    }
    // `mapM_`/`forM_` over another `Foldable` fold its list
    // ([`foldable_list`], #63); the collecting forms need the container's
    // own `Traversable` and are left to it.
    let mut foldable_cty = None;
    if let Some(cty) = container_ty {
        // `mapM_ print (k, v)` runs the action on `v` only: through the list
        // builtin the closure model printed nothing.
        if pair_second(&cty).is_some() && !collect {
            foldable_cty = Some(cty.clone());
        }
        // Known only by its `Foldable` evidence.
        if !collect && is_evident_foldable(ctx, &cty, span) {
            foldable_cty = Some(cty.clone());
        }
        let mut head = &cty;
        while let Ty::App(f, _) = head {
            head = f.as_ref();
        }
        if matches!(head, Ty::Con(tc) if tc.name.as_str() != "[]" && tc.name.as_str() != "List") {
            // `traverse g mx` over `Maybe`/`Either e` at a monad that is a
            // variable: one `case`, through the dictionary's `>>=`/`pure`.
            if let (Ty::Con(tc), true, false, false, true) = (
                head,
                collect,
                elems,
                missing_list,
                matches!(monad_ty, Ty::Var(_)),
            ) {
                if let Some(shape) = SumShape::of(tc.name.as_str()) {
                    let (f_h, c_h) = if flipped {
                        (args[1], args[0])
                    } else {
                        (args[0], args[1])
                    };
                    let f_core = lower_expr(ctx, f_h)?;
                    let c_core = lower_expr(ctx, c_h)?;
                    return Ok(Some(traverse_sum(
                        ctx, shape, f_core, c_core, bind_e, pure_e, span,
                    )));
                }
            }
            if collect || !is_foldable_non_list(&cty) {
                return Ok(None);
            }
            foldable_cty = Some(cty);
        }
    }
    let (fn_expr, list_expr) = if missing_list && elems {
        (None, None)
    } else if missing_list {
        (Some(args[0]), None)
    } else if elems {
        (None, Some(args[0]))
    } else if flipped {
        (Some(args[1]), Some(args[0]))
    } else {
        (Some(args[0]), Some(args[1]))
    };
    let list_param = if missing_list {
        Some(ctx.fresh_var("$trav_xs", Ty::Error, span))
    } else {
        None
    };
    // `zipWithM f xs ys` traverses `zipWith f xs ys`, and `replicateM n act`
    // traverses `replicate n act` — codegen's own loops apply `f` but never
    // run the actions it returns.
    let derived_actions = match name.as_str() {
        "zipWithM" | "zipWithM_" => Some(("zipWith", vec![args[0], args[1], args[2]])),
        "replicateM" | "replicateM_" => Some(("replicate", vec![args[0], args[1]])),
        _ => None,
    };
    let list_core = match (list_expr, &list_param) {
        _ if derived_actions.is_some() => {
            let (builder, parts) = derived_actions.unwrap_or_default();
            let mut e = nullary_var(builder, span);
            for part in parts {
                let part = lower_expr(ctx, part)?;
                e = core::Expr::App(Box::new(e), Box::new(part), span);
            }
            e
        }
        (Some(e), _) => {
            let lowered = lower_expr(ctx, e)?;
            match &foldable_cty {
                Some(cty) => match foldable_list(ctx, cty, lowered, span) {
                    Some(list) => list,
                    None => return Ok(None),
                },
                None => lowered,
            }
        }
        (None, Some(v)) => {
            let param = core::Expr::Var(v.clone(), span);
            match &foldable_cty {
                // Point-free over another `Foldable` (`mapM_ print =<< m` at
                // a `Tree`): the parameter is the container, folded through
                // its list. Given up on, the builtin walked it as a list.
                Some(cty) => match foldable_list(ctx, cty, param, span) {
                    Some(list) => list,
                    None => return Ok(None),
                },
                None => param,
            }
        }
        (None, None) => return Ok(None),
    };
    let fn_core = match fn_expr {
        Some(e) => Some(lower_expr(ctx, e)?),
        None => None,
    };

    let app2 = |g: core::Expr, a: core::Expr, b: core::Expr| {
        core::Expr::App(
            Box::new(core::Expr::App(Box::new(g), Box::new(a), span)),
            Box::new(b),
            span,
        )
    };

    // The element typed when its type is known (from `f`'s argument, else
    // the traversed list's element): `traverse_ print "ab"` showed the
    // characters as numbers through the untyped binder.
    let elem_ty = fn_expr
        .and_then(|e| ctx.resolved_expr_ty_opt(e.span()))
        .and_then(|t| match t {
            Ty::Fun(a, _) => Some(*a),
            _ => None,
        })
        .or_else(|| {
            list_expr
                .filter(|_| foldable_cty.is_none())
                .and_then(|e| ctx.resolved_expr_ty_opt(e.span()))
                .and_then(|t| match crate::dictionary::string_as_char_list(&t) {
                    Ty::List(e) => Some(*e),
                    _ => None,
                })
        })
        .map(|t| crate::dictionary::string_as_char_list(&t))
        .filter(|t| t.free_vars().is_empty())
        .unwrap_or(Ty::Error);
    let elem = ctx.fresh_var("$trav_x", elem_ty, span);
    let rest = ctx.fresh_var("$trav_k", Ty::Error, span);
    // `f x`, or the element itself when it already is the action.
    let action = match fn_core {
        Some(g) => core::Expr::App(
            Box::new(g),
            Box::new(core::Expr::Var(elem.clone(), span)),
            span,
        ),
        None => core::Expr::Var(elem.clone(), span),
    };

    let step_body = if collect {
        let v = ctx.fresh_var("$trav_v", Ty::Error, span);
        let vs = ctx.fresh_var("$trav_vs", Ty::Error, span);
        let cons = app2(
            nullary_var(":", span),
            core::Expr::Var(v.clone(), span),
            core::Expr::Var(vs.clone(), span),
        );
        let inner = app2(
            bind_e.clone(),
            core::Expr::Var(rest.clone(), span),
            core::Expr::Lam(
                vs,
                Box::new(core::Expr::App(
                    Box::new(pure_e.clone()),
                    Box::new(cons),
                    span,
                )),
                span,
            ),
        );
        app2(
            bind_e.clone(),
            action,
            core::Expr::Lam(v, Box::new(inner), span),
        )
    } else {
        let ignored = ctx.fresh_var("$trav_ignored", Ty::Error, span);
        app2(
            bind_e.clone(),
            action,
            core::Expr::Lam(ignored, Box::new(core::Expr::Var(rest.clone(), span)), span),
        )
    };

    let step = core::Expr::Lam(
        elem,
        Box::new(core::Expr::Lam(rest, Box::new(step_body), span)),
        span,
    );
    let seed = core::Expr::App(
        Box::new(pure_e),
        Box::new(if collect {
            nullary_var("[]", span)
        } else {
            nullary_var("()", span)
        }),
        span,
    );
    // `foldr` carries the ACTION type `m _` as its result. A consumer that
    // picks its implementation from the action's type — `evalStateT (mapM f
    // xs) s` reads `m`'s inner monad — otherwise found `Error` here and ran a
    // `StateT s (ExceptT e (StateT s' IO))` traversal as `StateT s IO`.
    let action_ty = Ty::App(Box::new(monad_ty.clone()), Box::new(Ty::Error));
    let foldr_ty = Ty::Fun(
        Box::new(Ty::Error),
        Box::new(Ty::Fun(
            Box::new(Ty::Error),
            Box::new(Ty::Fun(Box::new(Ty::Error), Box::new(action_ty))),
        )),
    );
    let foldr_var = core::Expr::Var(
        Var {
            name: Symbol::intern("foldr"),
            id: VarId::new(0),
            ty: foldr_ty,
            checked_ty: Ty::Error,
        },
        span,
    );
    let folded = core::Expr::App(
        Box::new(app2(foldr_var, step, seed)),
        Box::new(list_core),
        span,
    );
    Ok(Some(match list_param {
        Some(v) => core::Expr::Lam(v, Box::new(folded), span),
        None => folded,
    }))
}

/// Record each argument of a data-constructor application against the
/// constructor's declared field type, so a literal argument can consult its
/// expected type when it lowers (see the `Expr::Lit` arm of
/// [`propagate_expected_ty`] and [`lower_lit_at`]).
///
/// typeck already records a locally-defined constructor's argument types on
/// their spans, but an IMPORTED constructor's field types live in its interface;
/// nothing pushes them onto the call site. `Text "hi" :: ChoiceString` (blaze's
/// `ChoiceString` has a `Text Data.Text.Text` field) left `"hi"` an unpacked
/// char list, which segfaulted when a `Data.Text` entry point read it as a Text
/// header. Keying off the constructor's own signature fixes both cases.
fn propagate_constructor_field_tys(ctx: &mut LowerContext, f: &hir::Expr, x: &hir::Expr) {
    // Peel the whole application spine: App(App(Con, a), b) → (Con, [a, b]).
    let mut head: &hir::Expr = f;
    let mut args: Vec<&hir::Expr> = vec![x];
    while let Expr::App(inner_f, inner_x, _) = head {
        args.push(inner_x.as_ref());
        head = inner_f.as_ref();
    }
    args.reverse();
    while let Expr::TypeApp(inner, _, _) | Expr::Ann(inner, _, _) = head {
        head = inner.as_ref();
    }
    let Expr::Con(def_ref) = head else {
        return;
    };
    // Prefer the constructor's recorded field types (populated for imported
    // constructors from their interface, and for local declarations as they
    // lower). Fall back to peeling the constructor's function type, which is
    // `Ty::Error` for an imported constructor whose signature is not in the
    // local type table.
    let con_name = ctx.lookup_constructor(def_ref.def_id).map(|c| c.name);
    let param_tys: Vec<Ty> = con_name
        .and_then(|n| ctx.constructor_field_types(n).cloned())
        .unwrap_or_else(|| {
            let con_ty = ctx.lookup_type(def_ref.def_id);
            let mut tys = Vec::new();
            let mut cur = &con_ty;
            while let Ty::Fun(a, r) = cur {
                tys.push(a.as_ref().clone());
                cur = r.as_ref();
            }
            tys
        });
    // Only `Text` fields are pushed inward. That is the sole case this exists
    // for (packing an OverloadedStrings literal), and restricting it keeps the
    // recorded expected type from reaching a constrained value/method argument,
    // where it would alter dictionary resolution (see `refined_occurrence_ty`'s
    // other callers).
    // A field type that only CONTAINS `Text` (`Maybe Text`, `[Text]`) counts
    // too: `Lang "en" (Just "US") …` with collate's imported `Lang` left the
    // nested literal a char list, and `renderLang` read it as a Text header.
    for (pty, a) in param_tys.iter().zip(args.iter()) {
        if ty_mentions_text(pty) {
            propagate_expected_ty(ctx, a, pty, 0);
        }
    }
}

/// Whether `Text` appears anywhere in a type: its head, or an argument of
/// an application, list, tuple or function.
fn ty_mentions_text(ty: &Ty) -> bool {
    match ty {
        Ty::App(f, a) | Ty::Fun(f, a) => ty_mentions_text(f) || ty_mentions_text(a),
        Ty::List(e) => ty_mentions_text(e),
        Ty::Tuple(es) => es.iter().any(ty_mentions_text),
        _ => ty_head_is_text(ty),
    }
}

/// Whether `class` has an instance whose head constructor is concrete and
/// agrees with `ty`'s (`[a]` for `[Char]`, `Color` for `Color`). A class with
/// no registered instances answers `true`, leaving dispatch as it was.
fn class_has_concrete_instance_at(ctx: &LowerContext, class: Symbol, ty: &Ty) -> bool {
    fn head(t: &Ty) -> Option<String> {
        match t {
            Ty::Con(c) => Some(c.name.as_str().rsplit('.').next().unwrap_or("").to_string()),
            Ty::App(f, _) => head(f),
            Ty::List(_) => Some("[]".to_string()),
            Ty::Tuple(es) => Some(format!("({})", es.len())),
            Ty::Fun(..) => Some("->".to_string()),
            _ => None,
        }
    }
    let Some(instances) = ctx.class_registry().instances.get(&class) else {
        return true;
    };
    if instances.is_empty() {
        return true;
    }
    let Some(want) = head(&crate::dictionary::string_as_char_list(ty)) else {
        return true;
    };
    instances.iter().any(|inst| {
        inst.instance_types
            .first()
            .map(crate::dictionary::string_as_char_list)
            .and_then(|t| head(&t))
            .is_some_and(|h| h == want)
    })
}

/// Whether `class.method`'s declared type takes a first parameter whose head
/// is NOT a type variable — so the argument's type cannot name the instance.
/// `false` when the method's type is not recorded.
/// Whether a class method's declared first parameter is a structure built
/// around the class variable (`uniformRM :: (a, a) -> g -> m a`), so the
/// argument's type is NOT the instance type: `uniformRM (0, 1)` at `Double`
/// dispatched on `(Double, Double)` and ran the pair instance.
fn first_param_wraps_class_var(
    ctx: &LowerContext,
    class: Symbol,
    method: Symbol,
    method_def: DefId,
) -> bool {
    // An imported class carries only an arrow skeleton; the checker's scheme
    // of the method itself has the declared parameter types.
    let first_param = |scheme: &bhc_types::Scheme| {
        let mut ty = &scheme.ty;
        while let Ty::Forall(_, body) = ty {
            ty = body;
        }
        match ty {
            Ty::Fun(first, _) if !matches!(first.as_ref(), Ty::Error) => {
                Some(first.as_ref().clone())
            }
            _ => None,
        }
    };
    let Some(first) = ctx
        .class_registry()
        .lookup_class(class)
        .and_then(|c| c.method_types.get(&method))
        .and_then(first_param)
        .or_else(|| ctx.lookup_scheme(method_def).and_then(first_param))
    else {
        return false;
    };
    matches!(first, Ty::Tuple(_) | Ty::List(_) | Ty::App(..)) && !first.free_vars().is_empty()
}

fn first_param_is_concrete(ctx: &LowerContext, class: Symbol, method: Symbol) -> bool {
    let Some(scheme) = ctx
        .class_registry()
        .lookup_class(class)
        .and_then(|c| c.method_types.get(&method))
    else {
        return false;
    };
    let mut ty = &scheme.ty;
    while let Ty::Forall(_, body) = ty {
        ty = body;
    }
    let Ty::Fun(first, _) = ty else {
        return false;
    };
    let mut head = first.as_ref();
    while let Ty::App(f, _) = head {
        head = f;
    }
    // An imported class's method types are arrow skeletons of `Ty::Error`:
    // unknown, not concrete.
    !matches!(head, Ty::Var(_) | Ty::Error)
}

/// `Data.Text.concatMap` applied to one or two arguments, rewritten through
/// the builtins it is made of: `concat (map f (unpack t))`.
fn try_lower_text_concat_map(
    ctx: &mut LowerContext,
    f: &hir::Expr,
    x: &hir::Expr,
    span: Span,
) -> LowerResult<Option<core::Expr>> {
    let is_concat_map = |ctx: &LowerContext, e: &hir::Expr| match e {
        Expr::Var(dr) => ctx
            .lookup_var(dr.def_id)
            .is_some_and(|v| v.name.as_str() == "Data.Text.concatMap"),
        _ => false,
    };
    let app =
        |fun: core::Expr, arg: core::Expr| core::Expr::App(Box::new(fun), Box::new(arg), span);
    let build = |func: core::Expr, text: core::Expr| {
        app(
            nullary_var("Data.Text.concat", span),
            app(
                app(nullary_var("map", span), func),
                app(nullary_var("Data.Text.unpack", span), text),
            ),
        )
    };
    // Saturated: `concatMap g t`.
    if let Expr::App(head, g, _) = f {
        if is_concat_map(ctx, head) {
            let g = lower_expr(ctx, g)?;
            let t = lower_expr(ctx, x)?;
            return Ok(Some(build(g, t)));
        }
    }
    // Partial: `concatMap g` is `\t -> concat (map g (unpack t))`.
    if is_concat_map(ctx, f) {
        let g = lower_expr(ctx, x)?;
        let t = ctx.fresh_var("t", Ty::Error, span);
        let body = build(g, core::Expr::Var(t.clone(), span));
        return Ok(Some(core::Expr::Lam(t, Box::new(body), span)));
    }
    Ok(None)
}

/// `Data.Text.groupBy p t` (no codegen implementation; it stubbed at
/// runtime in pandoc's HTML writer) as `map pack (groupBy p (unpack t))`,
/// `Data.Text.group t` likewise through the list `group`, and
/// `Data.Text.dropAround` through `dropWhile`/`dropWhileEnd`.
fn try_lower_text_group_by(
    ctx: &mut LowerContext,
    f: &hir::Expr,
    x: &hir::Expr,
    span: Span,
) -> LowerResult<Option<core::Expr>> {
    let named = |ctx: &LowerContext, e: &hir::Expr, want: &str| match e {
        Expr::Var(dr) => ctx
            .lookup_var(dr.def_id)
            .is_some_and(|v| v.name.as_str() == want),
        _ => false,
    };
    let app =
        |fun: core::Expr, arg: core::Expr| core::Expr::App(Box::new(fun), Box::new(arg), span);
    let packed = |groups: core::Expr| {
        app(
            app(
                nullary_var("map", span),
                nullary_var("Data.Text.pack", span),
            ),
            groups,
        )
    };
    let unpack = |t: core::Expr| app(nullary_var("Data.Text.unpack", span), t);
    // `dropAround p t` = `dropWhile p (dropWhileEnd p t)` (no codegen
    // implementation; pandoc's inline-code reader stubbed on it).
    if let Expr::App(head, p, _) = f {
        if named(ctx, head, "Data.Text.dropAround") {
            let p = lower_expr(ctx, p)?;
            let t = lower_expr(ctx, x)?;
            let inner = app(
                app(nullary_var("Data.Text.dropWhileEnd", span), p.clone()),
                t,
            );
            return Ok(Some(app(
                app(nullary_var("Data.Text.dropWhile", span), p),
                inner,
            )));
        }
    }
    if named(ctx, f, "Data.Text.dropAround") {
        let p = lower_expr(ctx, x)?;
        let t = ctx.fresh_var("t", Ty::Error, span);
        let inner = app(
            app(nullary_var("Data.Text.dropWhileEnd", span), p.clone()),
            core::Expr::Var(t.clone(), span),
        );
        let body = app(app(nullary_var("Data.Text.dropWhile", span), p), inner);
        return Ok(Some(core::Expr::Lam(t, Box::new(body), span)));
    }
    // `group t`.
    if named(ctx, f, "Data.Text.group") {
        let t = lower_expr(ctx, x)?;
        return Ok(Some(packed(app(nullary_var("group", span), unpack(t)))));
    }
    // Saturated: `groupBy p t`.
    if let Expr::App(head, p, _) = f {
        if named(ctx, head, "Data.Text.groupBy") {
            let p = lower_expr(ctx, p)?;
            let t = lower_expr(ctx, x)?;
            let groups = app(app(nullary_var("groupBy", span), p), unpack(t));
            return Ok(Some(packed(groups)));
        }
    }
    // Partial: `groupBy p` is `\t -> map pack (groupBy p (unpack t))`.
    if named(ctx, f, "Data.Text.groupBy") {
        let p = lower_expr(ctx, x)?;
        let t = ctx.fresh_var("t", Ty::Error, span);
        let groups = app(
            app(nullary_var("groupBy", span), p),
            unpack(core::Expr::Var(t.clone(), span)),
        );
        return Ok(Some(core::Expr::Lam(t, Box::new(packed(groups)), span)));
    }
    Ok(None)
}

/// One piece of a `printf` format string.
enum PrintfPiece {
    /// Literal text (with `%%` already turned into `%`).
    Text(String),
    /// A conversion: `-` flag, `0` flag, width, precision, conversion char.
    Spec {
        left: bool,
        zero: bool,
        width: Option<usize>,
        precision: Option<usize>,
        conv: char,
    },
}

/// Parse a `printf` format, or `None` for one this lowering does not handle.
fn parse_printf_format(fmt: &str) -> Option<Vec<PrintfPiece>> {
    let mut pieces = Vec::new();
    let mut text = String::new();
    let mut chars = fmt.chars().peekable();
    while let Some(c) = chars.next() {
        if c != '%' {
            text.push(c);
            continue;
        }
        if chars.peek() == Some(&'%') {
            chars.next();
            text.push('%');
            continue;
        }
        let (mut left, mut zero) = (false, false);
        while let Some(&f) = chars.peek() {
            match f {
                '-' => left = true,
                '0' => zero = true,
                _ => break,
            }
            chars.next();
        }
        let mut width = String::new();
        while let Some(&d) = chars.peek().filter(|d| d.is_ascii_digit()) {
            width.push(d);
            chars.next();
        }
        let mut precision = None;
        if chars.peek() == Some(&'.') {
            chars.next();
            let mut p = String::new();
            while let Some(&d) = chars.peek().filter(|d| d.is_ascii_digit()) {
                p.push(d);
                chars.next();
            }
            precision = Some(p.parse().unwrap_or(0));
        }
        let conv = chars.next()?;
        if !matches!(
            conv,
            'd' | 'i' | 's' | 'c' | 'f' | 'e' | 'g' | 'x' | 'X' | 'o' | 'v'
        ) {
            return None;
        }
        if !text.is_empty() {
            pieces.push(PrintfPiece::Text(std::mem::take(&mut text)));
        }
        pieces.push(PrintfPiece::Spec {
            left,
            zero,
            width: width.parse().ok(),
            precision,
            conv,
        });
    }
    if !text.is_empty() {
        pieces.push(PrintfPiece::Text(text));
    }
    Some(pieces)
}

/// `printf "<literal>" a1 … an` (Text.Printf, which bhc only stubbed) as the
/// formatted string, wrapped in `putStr` when the call is resolved at `IO`.
/// The format is parsed here; each argument becomes a `String` by its
/// conversion and type: `%d` a typed `show`, `%s` the string itself, `%c`
/// the character, `%f` fixed-point (`%.2f`), `%x` hexadecimal, with width
/// and the `-`/`0` flags. A format or argument this does not cover leaves the
/// stub in place.
fn try_lower_printf(
    ctx: &mut LowerContext,
    f: &hir::Expr,
    x: &hir::Expr,
    span: Span,
) -> LowerResult<Option<core::Expr>> {
    let mut args: Vec<&hir::Expr> = vec![x];
    let mut head = f;
    while let Expr::App(g, a, _) = head {
        args.push(a.as_ref());
        head = g.as_ref();
    }
    args.reverse();
    let Expr::Var(dr) = head else {
        return Ok(None);
    };
    let Some(name) = ctx.lookup_var(dr.def_id).map(|v| v.name) else {
        return Ok(None);
    };
    if !matches!(name.as_str(), "printf" | "Text.Printf.printf") {
        return Ok(None);
    }
    let Some((fmt_expr, values)) = args.split_first() else {
        return Ok(None);
    };
    let Expr::Lit(hir::Lit::String(fmt), _) = fmt_expr else {
        return Ok(None);
    };
    let Some(pieces) = parse_printf_format(fmt.as_str()) else {
        return Ok(None);
    };
    let specs = pieces
        .iter()
        .filter(|p| matches!(p, PrintfPiece::Spec { .. }))
        .count();
    if specs != values.len() {
        return Ok(None);
    }
    // The call's own span can carry an enclosing statement's type (a `do`
    // statement shares it with its `>>`); `printf`'s type at its head, with
    // one arrow per argument applied, is the result.
    let result_ty = ctx.resolved_expr_ty_opt(dr.span).and_then(|mut t| {
        for _ in 0..args.len() {
            match t {
                Ty::Fun(_, r) => t = *r,
                _ => return None,
            }
        }
        Some(t)
    });
    let to_io = match result_ty.map(|t| crate::context::canonical_list_spelling(&t)) {
        Some(Ty::App(m, _)) if matches!(m.as_ref(), Ty::Con(c) if c.name.as_str() == "IO") => true,
        Some(Ty::List(e)) if matches!(e.as_ref(), Ty::Con(c) if c.name.as_str() == "Char") => false,
        Some(Ty::Con(c)) if c.name.as_str() == "String" => false,
        _ => return Ok(None),
    };
    let char_ty = Ty::Con(TyCon::new(Symbol::intern("Char"), Kind::Star));
    let string_ty = Ty::List(Box::new(char_ty));
    let int_ty = Ty::Con(TyCon::new(Symbol::intern("Int"), Kind::Star));
    let app =
        |fun: core::Expr, arg: core::Expr| core::Expr::App(Box::new(fun), Box::new(arg), span);
    let lit_str = |s: &str| {
        core::Expr::Lit(
            Literal::String(Symbol::intern(s)),
            Ty::List(Box::new(Ty::Con(TyCon::new(
                Symbol::intern("Char"),
                Kind::Star,
            )))),
            span,
        )
    };
    let lit_int = |n: i64| core::Expr::Lit(Literal::Int(n), int_ty.clone(), span);
    let mut parts: Vec<core::Expr> = Vec::new();
    let mut values = values.iter();
    for piece in &pieces {
        match piece {
            PrintfPiece::Text(t) => parts.push(lit_str(t)),
            PrintfPiece::Spec {
                left,
                zero,
                width,
                precision,
                conv,
            } => {
                let Some(value) = values.next() else {
                    return Ok(None);
                };
                let value_ty = ctx
                    .resolved_expr_ty_opt(value.span())
                    .map(|t| crate::context::canonical_list_spelling(&t));
                // `[Char]`, or spelled `String` (`("ok" :: String)` under
                // OverloadedStrings), which was shown with its quotes.
                let is_string = match &value_ty {
                    Some(Ty::List(e)) => {
                        matches!(e.as_ref(), Ty::Con(c) if c.name.as_str() == "Char")
                    }
                    Some(Ty::Con(c)) => c.name.as_str() == "String",
                    _ => false,
                };
                let is_text = matches!(&value_ty, Some(Ty::Con(c))
                    if matches!(c.name.as_str(), "Text" | "Data.Text.Text"));
                let lowered = lower_expr(ctx, value)?;
                let formatted = match conv {
                    's' | 'v' if is_string => lowered,
                    // text's `PrintfArg Text` formats the characters.
                    's' | 'v' if is_text => app(nullary_var("Data.Text.unpack", span), lowered),
                    'c' => app(app(nullary_var("replicate", span), lit_int(1)), lowered),
                    'f' => app(
                        app(
                            nullary_var("$printf_fixed", span),
                            // No precision is the shortest digits, as
                            // GHC's `showFFloat Nothing` (C's default is 6).
                            lit_int(precision.map_or(-1, |p| p as i64)),
                        ),
                        lowered,
                    ),
                    // GHC's `printf` formats `%e`/`%g` as `showEFloat` and
                    // `formatRealFloat FFGeneric` do (`1.2345e3`, not C's).
                    'e' | 'g' => app(
                        app(
                            app(
                                nullary_var("$printf_exp", span),
                                lit_int(precision.map_or(-1, |p| p as i64)),
                            ),
                            lowered,
                        ),
                        lit_int(i64::from(*conv == 'g')),
                    ),
                    'x' => app(app(nullary_var("showHex", span), lowered), lit_str("")),
                    'X' => app(
                        app(nullary_var("map", span), nullary_var("toUpper", span)),
                        app(app(nullary_var("showHex", span), lowered), lit_str("")),
                    ),
                    'o' => app(app(nullary_var("showOct", span), lowered), lit_str("")),
                    _ => {
                        let Some(ty) = value_ty.filter(|t| !has_type_variables(t)) else {
                            return Ok(None);
                        };
                        let show = core::Expr::Var(
                            Var {
                                name: Symbol::intern("show"),
                                id: VarId::new(0),
                                ty: Ty::fun(ty, string_ty.clone()),
                                checked_ty: Ty::Error,
                            },
                            span,
                        );
                        app(show, lowered)
                    }
                };
                let formatted = match width {
                    Some(w) => app(
                        app(
                            app(
                                app(nullary_var("$printf_pad", span), lit_int(*w as i64)),
                                lit_int(i64::from(*left)),
                            ),
                            lit_int(i64::from(*zero)),
                        ),
                        formatted,
                    ),
                    None => formatted,
                };
                parts.push(formatted);
            }
        }
    }
    let mut text = parts.pop().unwrap_or_else(|| lit_str(""));
    while let Some(prev) = parts.pop() {
        text = app(app(nullary_var("++", span), prev), text);
    }
    Ok(Some(if to_io {
        app(nullary_var("putStr", span), text)
    } else {
        text
    }))
}

/// `xs \\ ys` (Data.List; codegen has no implementation and stubbed — pandoc's
/// HTML writer takes header classes out of a section's with it) as
/// `foldl (\acc y -> deleteBy (\a b -> a == b) y acc) xs ys`: each `y` removes
/// the first equal element, as the real `(\\)` does. The `==` carries the
/// element type from the occurrence, so `Text`, strings, tuples and derived-Eq
/// types compare by contents. (A `filter` removed every occurrence.)
fn try_lower_list_difference(
    ctx: &mut LowerContext,
    f: &hir::Expr,
    x: &hir::Expr,
    span: Span,
) -> LowerResult<Option<core::Expr>> {
    let Expr::App(head, xs, _) = f else {
        return Ok(None);
    };
    let Expr::Var(dr) = head.as_ref() else {
        return Ok(None);
    };
    let Some(name) = ctx.lookup_var(dr.def_id).map(|v| v.name) else {
        return Ok(None);
    };
    if !matches!(name.as_str(), "\\\\" | "Data.List.\\\\") {
        return Ok(None);
    }
    let elem_ty = match ctx.resolved_expr_ty_opt(dr.span) {
        Some(Ty::Fun(a, _)) => match *a {
            Ty::List(e) => *e,
            _ => Ty::Error,
        },
        _ => Ty::Error,
    };
    let xs = lower_expr(ctx, xs)?;
    let ys = lower_expr(ctx, x)?;
    let app =
        |fun: core::Expr, arg: core::Expr| core::Expr::App(Box::new(fun), Box::new(arg), span);
    let a = ctx.fresh_var("diff_x", elem_ty.clone(), span);
    let b = ctx.fresh_var("diff_y", elem_ty.clone(), span);
    let acc = ctx.fresh_var("diff_acc", Ty::List(Box::new(elem_ty.clone())), span);
    let y = ctx.fresh_var("diff_del", elem_ty.clone(), span);
    let bool_ty = Ty::Con(TyCon::new(Symbol::intern("Bool"), Kind::Star));
    let eq = core::Expr::Var(
        Var {
            name: Symbol::intern("=="),
            id: VarId::new(0),
            ty: Ty::fun(elem_ty.clone(), Ty::fun(elem_ty, bool_ty)),
            checked_ty: Ty::Error,
        },
        span,
    );
    let same = core::Expr::Lam(
        a.clone(),
        Box::new(core::Expr::Lam(
            b.clone(),
            Box::new(app(
                app(eq, core::Expr::Var(a, span)),
                core::Expr::Var(b, span),
            )),
            span,
        )),
        span,
    );
    let delete_one = app(
        app(
            app(nullary_var("deleteBy", span), same),
            core::Expr::Var(y.clone(), span),
        ),
        core::Expr::Var(acc.clone(), span),
    );
    let step = core::Expr::Lam(
        acc,
        Box::new(core::Expr::Lam(y, Box::new(delete_one), span)),
        span,
    );
    Ok(Some(app(
        app(app(nullary_var("foldl", span), step), xs),
        ys,
    )))
}

/// `elem v xs` / `notElem v xs` as `any (\y -> y == v) xs`, with `==` typed
/// by the element type, when that type is compared by more than its machine
/// word (a constructor, a tuple, `Text`, `Integer`).
///
/// Codegen's builtin `elem` compares addresses unless the value is a list, so
/// `DefaultStyle `elem` [DefaultStyle, Decimal, Example]` was `False` and
/// pandoc's `orderedList` demanded the `fancy_lists` extension for a plain
/// `1.` list, which then read as a paragraph.
fn try_lower_structural_elem(
    ctx: &mut LowerContext,
    f: &hir::Expr,
    x: &hir::Expr,
    span: Span,
) -> LowerResult<Option<core::Expr>> {
    let Expr::App(head, v, _) = f else {
        return Ok(None);
    };
    let Expr::Var(dr) = head.as_ref() else {
        return Ok(None);
    };
    let Some(name) = ctx.lookup_var(dr.def_id).map(|v| v.name) else {
        return Ok(None);
    };
    let negate = match name.as_str() {
        "elem" | "Data.List.elem" | "Data.Foldable.elem" => false,
        "notElem" | "Data.List.notElem" | "Data.Foldable.notElem" => true,
        _ => return Ok(None),
    };
    let elem_ty = match ctx.resolved_expr_ty_opt(dr.span) {
        Some(Ty::Fun(a, rest)) => match (*a, *rest) {
            (a, Ty::Fun(container, _))
                if matches!(container.as_ref(), Ty::List(_))
                    || matches!(container.as_ref(), Ty::App(h, _)
                        if matches!(h.as_ref(), Ty::Con(c) if c.name.as_str() == "[]")) =>
            {
                a
            }
            _ => return Ok(None),
        },
        // An infix use can be recorded at the whole application's span, with
        // the RESULT type; the needle's own type is the element type then.
        Some(t) if !matches!(t, Ty::Fun(..)) => match ctx.resolved_expr_ty_opt(v.span()) {
            Some(t) => t,
            None => return Ok(None),
        },
        _ => return Ok(None),
    };
    let structural = match &elem_ty {
        Ty::Tuple(_) => true,
        Ty::Con(tc) => !matches!(
            tc.name.as_str(),
            "Int" | "Char" | "Bool" | "Word" | "Double" | "Float" | "String"
        ),
        Ty::App(..) => {
            !matches!(&elem_ty, Ty::App(h, _) if matches!(h.as_ref(), Ty::Con(c) if c.name.as_str() == "[]"))
        }
        _ => false,
    };
    if !structural {
        return Ok(None);
    }
    let needle = lower_expr(ctx, v)?;
    let haystack = lower_expr(ctx, x)?;
    let app =
        |fun: core::Expr, arg: core::Expr| core::Expr::App(Box::new(fun), Box::new(arg), span);
    let needle_var = ctx.fresh_var("elem_v", elem_ty.clone(), span);
    let y = ctx.fresh_var("elem_y", elem_ty.clone(), span);
    let bool_ty = Ty::Con(TyCon::new(Symbol::intern("Bool"), Kind::Star));
    let eq = core::Expr::Var(
        Var {
            name: Symbol::intern("=="),
            id: VarId::new(0),
            ty: Ty::fun(elem_ty.clone(), Ty::fun(elem_ty, bool_ty)),
            checked_ty: Ty::Error,
        },
        span,
    );
    let same = core::Expr::Lam(
        y.clone(),
        Box::new(app(
            app(eq, core::Expr::Var(y, span)),
            core::Expr::Var(needle_var.clone(), span),
        )),
        span,
    );
    let found = app(app(nullary_var("any", span), same), haystack);
    let result = if negate {
        app(nullary_var("not", span), found)
    } else {
        found
    };
    Ok(Some(core::Expr::Let(
        Box::new(Bind::NonRec(needle_var, Box::new(needle))),
        Box::new(result),
        span,
    )))
}

/// Saturated `lookup k xs` at a non-scalar key type: `case find (\p -> fst p
/// == k) xs of { Nothing -> Nothing; Just p -> Just (snd p) }`, with `==`
/// typed at the key type.
///
/// The codegen builtin compares keys as machine words, which is only right
/// for scalars: a `String` or `Text` key compared heap addresses, so the
/// vendored `Commonmark.Entity`'s `lookup "amp;" table` was always
/// `Nothing` and pandoc rendered `&amp;` as `&amp;amp;`.
fn try_lower_structural_lookup(
    ctx: &mut LowerContext,
    f: &hir::Expr,
    x: &hir::Expr,
    span: Span,
) -> LowerResult<Option<core::Expr>> {
    let Expr::App(head, k, _) = f else {
        return Ok(None);
    };
    let Expr::Var(dr) = head.as_ref() else {
        return Ok(None);
    };
    let Some(name) = ctx.lookup_var(dr.def_id).map(|v| v.name) else {
        return Ok(None);
    };
    if !matches!(
        name.as_str(),
        "lookup" | "Data.List.lookup" | "Prelude.lookup"
    ) {
        return Ok(None);
    }
    let (key_ty, result_ty) = match ctx.resolved_expr_ty_opt(dr.span) {
        Some(Ty::Fun(a, rest)) => {
            let result = match *rest {
                Ty::Fun(_, r) => *r,
                _ => Ty::Error,
            };
            (*a, result)
        }
        _ => match ctx.resolved_expr_ty_opt(k.span()) {
            Some(t) => (t, ctx.resolved_expr_ty_opt(span).unwrap_or(Ty::Error)),
            None => return Ok(None),
        },
    };
    let structural = match &key_ty {
        // A key with type variables goes through the `Eq` dictionary in scope
        // (`lower_eq_list_via_dict`).
        t if has_type_variables(t) && ctx.described_in_scope(t, span) => false,
        Ty::Tuple(_) | Ty::List(_) | Ty::App(..) => true,
        // Not `Bool` (a boxed constructor) or `Integer` (a bignum): compared
        // as words, `lookup True [(True, 0)]` was Nothing.
        Ty::Con(tc) => !matches!(
            tc.name.as_str(),
            "Int" | "Char" | "Word" | "Double" | "Float"
        ),
        _ => false,
    };
    if !structural {
        return Ok(None);
    }
    let key = lower_expr(ctx, k)?;
    let table = lower_expr(ctx, x)?;
    let app =
        |fun: core::Expr, arg: core::Expr| core::Expr::App(Box::new(fun), Box::new(arg), span);
    let key_var = ctx.fresh_var("lookup_k", key_ty.clone(), span);
    let pair = ctx.fresh_var("lookup_p", Ty::Error, span);
    let bool_ty = Ty::Con(TyCon::new(Symbol::intern("Bool"), Kind::Star));
    let eq = core::Expr::Var(
        Var {
            name: Symbol::intern("=="),
            id: VarId::new(0),
            ty: Ty::fun(key_ty.clone(), Ty::fun(key_ty, bool_ty)),
            checked_ty: Ty::Error,
        },
        span,
    );
    let same = core::Expr::Lam(
        pair.clone(),
        Box::new(app(
            app(
                eq,
                app(nullary_var("fst", span), core::Expr::Var(pair, span)),
            ),
            core::Expr::Var(key_var.clone(), span),
        )),
        span,
    );
    let search = app(app(nullary_var("find", span), same), table);
    let result = value_of_found_pair(ctx, search, result_ty, span);
    Ok(Some(core::Expr::Let(
        Box::new(Bind::NonRec(key_var, Box::new(key))),
        Box::new(result),
        span,
    )))
}

/// A value-position `pure`/`return` at a list or `Maybe` type: `\x -> [x]`
/// or `\x -> Just x`. The bare builtin carries no monad, so `fmap pure p`
/// handed `p`'s `Char` straight through where a one-character `String` was
/// due (pandoc's `uri` parser then `T.pack`ed a `Char` on every `.`).
fn lower_value_pure_at_builtin(
    ctx: &mut LowerContext,
    name: Symbol,
    span: Span,
) -> Option<core::Expr> {
    let bare = name.as_str().rsplit('.').next().unwrap_or("");
    if !matches!(bare, "pure" | "return") {
        return None;
    }
    let Ty::Fun(_, result) = refined_occurrence_ty(ctx, span)? else {
        return None;
    };
    let monad = match result.as_ref() {
        Ty::Con(c) if c.name.as_str() == "String" => PlusMonad::List,
        other => plus_monad_of(other)?,
    };
    let x = ctx.fresh_var("pure_x", Ty::Error, span);
    let app =
        |fun: core::Expr, arg: core::Expr| core::Expr::App(Box::new(fun), Box::new(arg), span);
    let body = match monad {
        PlusMonad::Maybe => app(nullary_var("Just", span), core::Expr::Var(x.clone(), span)),
        PlusMonad::List => app(
            app(nullary_var(":", span), core::Expr::Var(x.clone(), span)),
            nullary_var("[]", span),
        ),
    };
    Some(core::Expr::Lam(x, Box::new(body), span))
}

/// An explicit `fromString` at a type other than `String`: the type's own
/// conversion, as a string literal under OverloadedStrings already gets.
///
/// The bare builtin is the identity, right only at `String`. blaze's `A5.id
/// (fromString idName)` then used a char list as an `AttributeValue`, and the
/// `fromString` inside `instance IsString Value where fromString = Value .
/// fromString` never reached the inner type's instance.
fn lower_from_string_at_type(
    ctx: &mut LowerContext,
    def_id: DefId,
    name: Symbol,
    span: Span,
) -> Option<core::Expr> {
    if name.as_str().rsplit('.').next() != Some("fromString") {
        return None;
    }
    // Only the class method: a program's own `fromString` is left alone.
    ctx.class_method_of_def(def_id, Symbol::intern("fromString"))?;
    let Ty::Fun(_, result) = refined_occurrence_ty(ctx, span)? else {
        return None;
    };
    let named = |fun: &str| {
        core::Expr::Var(
            Var {
                name: Symbol::intern(fun),
                id: VarId::new(0),
                ty: Ty::Error,
                checked_ty: Ty::Error,
            },
            span,
        )
    };
    if ty_head_is_text(&result) {
        return Some(named("Data.Text.pack"));
    }
    if let Some(pack) = bytestring_pack_for(&result) {
        return Some(named(pack));
    }
    if !dispatchable_isstring_ty(&result) {
        return None;
    }
    ctx.resolve_method_at_concrete_type(
        Symbol::intern("fromString"),
        Symbol::intern("IsString"),
        &result,
        span,
    )
}

/// `Data.Set.member k s` (and the other key-first container operations) with
/// a variable key: give the key its typeck type. Codegen compares boxed keys
/// by content only when it can tell their type, and a function parameter
/// reaches it untyped — pandoc's `extensionEnabled x (Extensions exts) = x
/// `Set.member` exts` compared `Extension` values by address and every
/// extension read as disabled.
fn try_lower_typed_container_key(
    ctx: &mut LowerContext,
    f: &hir::Expr,
    x: &hir::Expr,
    span: Span,
) -> LowerResult<Option<core::Expr>> {
    let Expr::Var(head) = f else {
        return Ok(None);
    };
    let Some(name) = ctx.lookup_var(head.def_id).map(|v| v.name) else {
        return Ok(None);
    };
    let n = name.as_str();
    let (module, op) = match n.rsplit_once('.') {
        Some(parts) => parts,
        None => return Ok(None),
    };
    let is_container = matches!(
        module,
        "Data.Set" | "Data.Map" | "Data.Map.Strict" | "Data.Map.Lazy" | "Data.Set.Internal"
    );
    if !is_container
        || !matches!(
            op,
            "member"
                | "notMember"
                | "insert"
                | "delete"
                | "lookup"
                | "findWithDefault"
                | "insertWith"
                | "adjust"
                | "alter"
        )
    {
        return Ok(None);
    }
    if !matches!(x, Expr::Var(_)) {
        return Ok(None);
    }
    let key_ty = match ctx.resolved_expr_ty_opt(head.span) {
        Some(Ty::Fun(a, _)) if is_fully_concrete_ty(&a) => *a,
        _ => match ctx.resolved_expr_ty_opt(x.span()) {
            Some(t) if is_fully_concrete_ty(&t) && !matches!(t, Ty::Fun(..)) => t,
            _ => return Ok(None),
        },
    };
    let head_core = lower_expr(ctx, f)?;
    let mut key_core = lower_expr(ctx, x)?;
    if let core::Expr::Var(v, _) = &mut key_core {
        if matches!(v.ty, Ty::Error) {
            v.ty = key_ty;
        }
    }
    Ok(Some(core::Expr::App(
        Box::new(head_core),
        Box::new(key_core),
        span,
    )))
}

/// A constrained value applied to its dictionaries, one per constraint in
/// order. For a user-class METHOD the dictionary of its own class SELECTS the
/// method and only the rest (its method-level constraints) are applied:
/// passed as an ordinary argument, `getQuoteContext $dHasQuoteContext
/// $dStream` reached codegen as a stub (pandoc's `failIfInQuoteContext` and
/// every smart-quote parser).
fn apply_value_dicts(
    ctx: &mut LowerContext,
    def_ref: &DefRef,
    var: Var,
    constraints: &[Constraint],
    dicts: Vec<core::Expr>,
) -> core::Expr {
    let span = def_ref.span;
    let own = ctx
        .class_method_of_def(
            def_ref.def_id,
            imported_method_name(ctx, def_ref.def_id, var.name).unwrap_or(var.name),
        )
        .filter(|class| ctx.is_user_class(*class))
        .and_then(|class| {
            let i = constraints.iter().position(|c| c.class == class)?;
            Some((class, i))
        });
    let mut dicts = dicts;
    let mut result = core::Expr::Var(var.clone(), span);
    // Only from a real dictionary: an unresolved constraint is filled with a
    // literal placeholder, and selecting from one fails codegen (parsec's
    // Text.Parsec.Prim stopped compiling).
    if let Some((class, i)) = own
        .filter(|(_, i)| *i < dicts.len())
        .filter(|(_, i)| !matches!(dicts[*i], core::Expr::Lit(..)))
    {
        let dict = dicts.remove(i);
        let dict_var = ctx.fresh_var("$dself", Ty::Error, span);
        if let Some(selected) = ctx.select_method_from_dict(&dict_var, class, var.name, span) {
            result = core::Expr::Let(
                Box::new(Bind::NonRec(dict_var, Box::new(dict))),
                Box::new(selected),
                span,
            );
        } else {
            dicts.insert(i, dict);
        }
    }
    for dict in dicts {
        result = core::Expr::App(Box::new(result), Box::new(dict), span);
    }
    result
}

/// A multi-parameter class method selected from a dictionary built for the
/// class parameters `want`, at least one of them concrete. An instance whose
/// head leaves a parameter as a variable (pandoc's `instance Monad m =>
/// HasQuoteContext ParserState m`) is resolved like a constrained function's
/// dictionary, its context from the dictionaries in scope. Without this the
/// method stayed bare: applied, its dictionary was passed as an ordinary
/// argument; as a value, it reached codegen as a stub.
fn method_from_instance_dict(
    ctx: &mut LowerContext,
    class_name: Symbol,
    method_name: Symbol,
    want: &[Ty],
    span: Span,
) -> Option<core::Expr> {
    if !want.iter().any(has_concrete_head) {
        return None;
    }
    method_from_resolved_dict(ctx, class_name, method_name, want, span)
}

/// The method `method_name` selected from whatever dictionary resolves for
/// `class_name` at `want`: an instance's, one in scope, or a superclass field
/// of one in scope.
fn method_from_resolved_dict(
    ctx: &mut LowerContext,
    class_name: Symbol,
    method_name: Symbol,
    want: &[Ty],
    span: Span,
) -> Option<core::Expr> {
    let constraint = Constraint::new_multi(class_name, want.to_vec(), span);
    let dict = ctx.resolve_dictionary(&constraint, span)?;
    let dict_var = ctx.fresh_var("$dmulti", Ty::Error, span);
    let selected = ctx.select_method_from_dict(&dict_var, class_name, method_name, span)?;
    Some(core::Expr::Let(
        Box::new(Bind::NonRec(dict_var, Box::new(dict))),
        Box::new(selected),
        span,
    ))
}

/// The builtin `MonadPlus`/`Alternative` structure of `Maybe` and lists.
#[derive(Clone, Copy, PartialEq, Eq)]
enum PlusMonad {
    Maybe,
    List,
}

/// The `ShowS` combinators, as the functions on strings they are in base
/// (BHC-BRIEF-0006): `showString s = (s ++)`, `showChar c = (c :)`,
/// `showSpace = (' ' :)`, `showParen b p = if b then showChar '(' . p .
/// showChar ')' else p`. `showParen` was a stub and `showChar` the
/// type-specialised `show` for `Char` (`Char -> String`), so a hand-written
/// `showsPrec` built from them did not compile or crashed.
fn lower_show_combinator(ctx: &mut LowerContext, name: Symbol, span: Span) -> Option<core::Expr> {
    let bare = name.as_str().rsplit('.').next().unwrap_or("");
    if !matches!(
        bare,
        "showString" | "showChar" | "showSpace" | "showParen" | "showList"
    ) {
        return None;
    }
    // `showList xs s`: the runtime's list printer (`showList`, one argument,
    // typed at the elements so codegen prints them) followed by `s`.
    if bare == "showList" {
        let list_ty = ctx
            .resolved_expr_ty_opt(span)
            .and_then(|t| fun_arg(&t))
            .filter(|t| matches!(t, Ty::List(_)))?;
        let string = Ty::List(Box::new(Ty::Con(TyCon::new(
            Symbol::intern("Char"),
            Kind::Star,
        ))));
        let printer_ty = Ty::Fun(Box::new(list_ty.clone()), Box::new(string));
        let printer = core::Expr::Var(
            Var {
                name: Symbol::intern("showList"),
                id: VarId::new(0),
                ty: printer_ty.clone(),
                checked_ty: printer_ty,
            },
            span,
        );
        let xs = ctx.fresh_var("$show_list_xs", list_ty, span);
        let rest = ctx.fresh_var("$show_list_rest", Ty::Error, span);
        let app = |f: core::Expr, x: core::Expr| core::Expr::App(Box::new(f), Box::new(x), span);
        let body = app(
            app(
                nullary_var("++", span),
                app(printer, core::Expr::Var(xs.clone(), span)),
            ),
            core::Expr::Var(rest.clone(), span),
        );
        return Some(core::Expr::Lam(
            xs,
            Box::new(core::Expr::Lam(rest, Box::new(body), span)),
            span,
        ));
    }
    let app = |f: core::Expr, x: core::Expr| core::Expr::App(Box::new(f), Box::new(x), span);
    let var = |v: &Var| core::Expr::Var(v.clone(), span);
    let chr = |c: char| core::Expr::Lit(Literal::Char(c), Ty::Error, span);
    let cons = |h: core::Expr, t: core::Expr| app(app(nullary_var(":", span), h), t);
    let rest = ctx.fresh_var("$shows_rest", Ty::Error, span);
    let lam = |v: Var, body: core::Expr| core::Expr::Lam(v, Box::new(body), span);
    Some(match bare {
        "showString" => {
            let s = ctx.fresh_var("$shows_str", Ty::Error, span);
            lam(
                s.clone(),
                lam(
                    rest.clone(),
                    app(app(nullary_var("++", span), var(&s)), var(&rest)),
                ),
            )
        }
        "showChar" => {
            let c = ctx.fresh_var("$shows_char", Ty::Error, span);
            lam(c.clone(), lam(rest.clone(), cons(var(&c), var(&rest))))
        }
        "showSpace" => lam(rest.clone(), cons(chr(' '), var(&rest))),
        _ => {
            let b = ctx.fresh_var("$shows_paren", Ty::Error, span);
            let p = ctx.fresh_var("$shows_inner", Ty::Error, span);
            let wrapped = cons(chr('('), app(var(&p), cons(chr(')'), var(&rest))));
            let plain = app(var(&p), var(&rest));
            lam(
                b.clone(),
                lam(p, lam(rest, make_if_expr(var(&b), wrapped, plain, span))),
            )
        }
    })
}

/// `Control.DeepSeq`'s `$!!` and `rwhnf`, and `GHC.Stack`'s operations,
/// which bhc does not track: a call stack is
/// always empty, so `withFrozenCallStack` is the identity, `getCallStack`
/// gives `[]` and `prettyCallStack` gives `""`. They failed code generation,
/// and `exceptions` uses `withFrozenCallStack` in `throwM`'s callers. A
/// `CallStack` is represented as the empty list.
fn lower_call_stack_builtin(name: Symbol, span: Span) -> Option<core::Expr> {
    let bare = name.as_str().rsplit('.').next().unwrap_or("");
    let lam = |body: core::Expr| {
        let v = Var {
            name: Symbol::intern("$cs"),
            id: VarId::new(0xFFE0_0100),
            ty: Ty::Error,
            checked_ty: Ty::Error,
        };
        core::Expr::Lam(v, Box::new(body), span)
    };
    match bare {
        "withFrozenCallStack" => {
            let v = Var {
                name: Symbol::intern("$frozen"),
                id: VarId::new(0xFFE0_0101),
                ty: Ty::Error,
                checked_ty: Ty::Error,
            };
            Some(core::Expr::Lam(
                v.clone(),
                Box::new(core::Expr::Var(v, span)),
                span,
            ))
        }
        // `f $!! x`: `x` to normal form, then `f x`; bhc's `deepseq`
        // evaluates its first argument and returns its second.
        "$!!" => {
            let f = Var {
                name: Symbol::intern("$dsf"),
                id: VarId::new(0xFFE0_0104),
                ty: Ty::Error,
                checked_ty: Ty::Error,
            };
            let x = Var {
                name: Symbol::intern("$dsx"),
                id: VarId::new(0xFFE0_0105),
                ty: Ty::Error,
                checked_ty: Ty::Error,
            };
            let app =
                |a: core::Expr, b: core::Expr| core::Expr::App(Box::new(a), Box::new(b), span);
            let body = app(
                app(
                    nullary_var("deepseq", span),
                    core::Expr::Var(x.clone(), span),
                ),
                app(
                    core::Expr::Var(f.clone(), span),
                    core::Expr::Var(x.clone(), span),
                ),
            );
            Some(core::Expr::Lam(
                f,
                Box::new(core::Expr::Lam(x, Box::new(body), span)),
                span,
            ))
        }
        "rwhnf" => Some(lam(nullary_var("()", span))),
        "callStack" | "emptyCallStack" => Some(nullary_var("[]", span)),
        "getCallStack" | "prettyCallStack" | "prettySrcLoc" => Some(lam(nullary_var("[]", span))),
        _ => None,
    }
}

/// Whether `ty` is an action in `IO` (or Template Haskell's `Q`, which runs
/// as IO).
fn is_io_like(ty: &Ty) -> bool {
    matches!(ty, Ty::App(f, _) if matches!(f.as_ref(), Ty::Con(c) if matches!(c.name.as_str(), "IO" | "Q")))
}

/// Which of `Maybe`/list a value type `m a` is in.
fn plus_monad_of(ty: &Ty) -> Option<PlusMonad> {
    match ty {
        Ty::List(_) => Some(PlusMonad::List),
        Ty::App(f, _) => match f.as_ref() {
            Ty::Con(c) if c.name.as_str() == "Maybe" => Some(PlusMonad::Maybe),
            Ty::Con(c) if c.name.as_str() == "[]" => Some(PlusMonad::List),
            _ => None,
        },
        _ => None,
    }
}

/// `mplus`/`<|>`, `mzero`/`empty` and `msum`/`asum` at `Maybe` or a list, as
/// Core. bhc has no instances for these builtin types (the methods were
/// runtime stubs), and pandoc's `normalizeDate` takes the first parse with
/// `msum` over `Maybe`. `None` for any other name or monad.
fn lower_monad_plus_builtin(
    ctx: &mut LowerContext,
    name: Symbol,
    span: Span,
) -> Option<core::Expr> {
    let bare = name.as_str().rsplit('.').next().unwrap_or("");
    let bare = if name.as_str().ends_with("<|>") {
        "<|>"
    } else {
        bare
    };
    if !matches!(
        bare,
        "mplus" | "<|>" | "mzero" | "empty" | "msum" | "asum" | "fail"
    ) {
        return None;
    }
    let occ = refined_occurrence_ty(ctx, span)?;
    // An infix use can be recorded at the whole application's span, with the
    // RESULT type (`Maybe Int`) rather than the operator's; the monad is the
    // same, so a non-function type counts as the value type.
    let value_ty = match (bare, &occ) {
        // Both operands and the result share the monad; take whichever
        // typeck resolved (in a chain the first operand can stay a variable).
        ("mplus" | "<|>", Ty::Fun(a, rest)) => {
            let mut cands = vec![a.as_ref().clone()];
            if let Ty::Fun(b, r) = rest.as_ref() {
                cands.push(b.as_ref().clone());
                cands.push(r.as_ref().clone());
            }
            cands.into_iter().find(|t| plus_monad_of(t).is_some())?
        }
        ("msum" | "asum", Ty::Fun(container, r)) if matches!(container.as_ref(), Ty::List(_)) => {
            // `msum :: [m a] -> m a`: the element type names the monad when
            // the (loosely typed) result is still a variable.
            match container.as_ref() {
                Ty::List(elem) if plus_monad_of(r).is_none() => elem.as_ref().clone(),
                _ => r.as_ref().clone(),
            }
        }
        ("msum" | "asum", Ty::Fun(..)) => return None,
        // `fail :: String -> m a`; at Maybe/[] it is `const mzero`.
        ("fail", Ty::Fun(_, r)) => r.as_ref().clone(),
        (_, t) if !matches!(t, Ty::Fun(..)) => t.clone(),
        _ => return None,
    };
    if bare == "fail" && is_io_like(&value_ty) {
        // `fail s` in IO throws `userError s`, as `MonadFail IO` does.
        // Template Haskell's `Q` runs as IO here.
        let msg = ctx.fresh_var("fail_msg", Ty::Error, span);
        let body = core::Expr::App(
            Box::new(nullary_var("ioError", span)),
            Box::new(core::Expr::App(
                Box::new(nullary_var("userError", span)),
                Box::new(core::Expr::Var(msg.clone(), span)),
                span,
            )),
            span,
        );
        return Some(core::Expr::Lam(msg, Box::new(body), span));
    }
    let monad = plus_monad_of(&value_ty)?;
    Some(monad_plus_expr(ctx, bare, monad, span))
}

/// `asum`/`msum` where [`lower_monad_plus_builtin`] does not apply: in a
/// user's `Alternative` (`asum [char 'a', char 'b']`), in one a constraint
/// gives (parser-combinators' `choice = asum`), or over a container other
/// than a list (`asum (Just p)`). As base defines them, `foldr (<|>) empty`
/// over the container's elements.
fn lower_choice_over_container(
    ctx: &mut LowerContext,
    name: Symbol,
    span: Span,
) -> Option<core::Expr> {
    let is_msum = match name.as_str() {
        "asum" | "Data.Foldable.asum" => false,
        "msum" | "Data.Foldable.msum" | "Control.Monad.msum" => true,
        _ => return None,
    };
    let occ = ctx.resolved_expr_ty_opt(span)?;
    let Ty::Fun(container, result) = &occ else {
        return None;
    };
    let container = ctx.expand_type_aliases(container);
    let action = match ctx.expand_type_aliases(result) {
        Ty::Var(_) => match &container {
            Ty::List(elem) | Ty::App(_, elem) => ctx.expand_type_aliases(elem),
            _ => return None,
        },
        t => t,
    };
    let choose = if let Some(monad) = plus_monad_of(&action) {
        monad_plus_expr(ctx, "asum", monad, span)
    } else {
        let Ty::App(head, _) = &action else {
            return None;
        };
        // `msum`'s context is `MonadPlus`, `asum`'s `Alternative`; either
        // evidence chooses the same way, so the other one serves when only
        // it is in scope.
        let alternative = ("Alternative", "<|>", "empty");
        let monad_plus = ("MonadPlus", "mplus", "mzero");
        let classes = if is_msum {
            [monad_plus, alternative]
        } else {
            [alternative, monad_plus]
        };
        let (plus, zero) = classes.into_iter().find_map(|(class, plus, zero)| {
            let class = Symbol::intern(class);
            let dict = match head.as_ref() {
                Ty::Var(_) => ctx
                    .lookup_dict_for(class, &[head.as_ref().clone()])
                    .ok()??,
                _ => {
                    let plus = ctx.resolve_method_at_concrete_type(
                        Symbol::intern(plus),
                        class,
                        head,
                        span,
                    )?;
                    let zero = ctx.resolve_method_at_concrete_type(
                        Symbol::intern(zero),
                        class,
                        head,
                        span,
                    )?;
                    return Some((plus, zero));
                }
            };
            let registry = ctx.class_registry();
            let select = |method: &str| {
                crate::dictionary::select_method(
                    &dict,
                    class,
                    Symbol::intern(method),
                    registry,
                    span,
                )
            };
            Some((select(plus)?, select(zero)?))
        })?;
        let app = |f: core::Expr, x: core::Expr| core::Expr::App(Box::new(f), Box::new(x), span);
        app(app(nullary_var("foldr", span), plus), zero)
    };
    if !is_foldable_non_list(&container) {
        return Some(choose);
    }
    let c = ctx.fresh_var("$asum_c", container.clone(), span);
    let list = foldable_list(ctx, &container, core::Expr::Var(c.clone(), span), span)?;
    let body = core::Expr::App(Box::new(choose), Box::new(list), span);
    Some(core::Expr::Lam(c, Box::new(body), span))
}

/// The Core for `mplus`/`<|>`, `mzero`/`empty`, `msum`/`asum` or `fail`
/// (named by `bare`) at the builtin `monad`.
fn monad_plus_expr(ctx: &mut LowerContext, bare: &str, monad: PlusMonad, span: Span) -> core::Expr {
    let zero = || match monad {
        PlusMonad::Maybe => nullary_var("Nothing", span),
        PlusMonad::List => nullary_var("[]", span),
    };
    let app = |f: core::Expr, x: core::Expr| core::Expr::App(Box::new(f), Box::new(x), span);
    let plus = |ctx: &mut LowerContext| {
        let a = ctx.fresh_var("plus_a", Ty::Error, span);
        let b = ctx.fresh_var("plus_b", Ty::Error, span);
        let body = match monad {
            PlusMonad::Maybe => {
                let nothing = DataCon {
                    name: Symbol::intern("Nothing"),
                    ty_con: TyCon::new(Symbol::intern("Maybe"), Kind::Star),
                    tag: 0,
                    arity: 0,
                };
                core::Expr::Case(
                    Box::new(core::Expr::Var(a.clone(), span)),
                    vec![
                        Alt {
                            con: AltCon::DataCon(nothing),
                            binders: vec![],
                            rhs: core::Expr::Var(b.clone(), span),
                        },
                        Alt {
                            con: AltCon::Default,
                            binders: vec![],
                            rhs: core::Expr::Var(a.clone(), span),
                        },
                    ],
                    Ty::Error,
                    span,
                )
            }
            PlusMonad::List => app(
                app(nullary_var("++", span), core::Expr::Var(a.clone(), span)),
                core::Expr::Var(b.clone(), span),
            ),
        };
        core::Expr::Lam(a, Box::new(core::Expr::Lam(b, Box::new(body), span)), span)
    };
    match bare {
        "mzero" | "empty" => zero(),
        "mplus" | "<|>" => plus(ctx),
        "fail" => {
            let msg = ctx.fresh_var("fail_msg", Ty::Error, span);
            core::Expr::Lam(msg, Box::new(zero()), span)
        }
        _ => {
            let xs = ctx.fresh_var("plus_xs", Ty::Error, span);
            let f = plus(ctx);
            let body = app(
                app(app(nullary_var("foldr", span), f), zero()),
                core::Expr::Var(xs.clone(), span),
            );
            core::Expr::Lam(xs, Box::new(body), span)
        }
    }
}

/// A saturated `mplus`/`<|>` whose occurrence type typeck left unresolved
/// (an inner link of `a <|> b <|> c` in the eager model): its monad from the
/// operands' types.
fn try_lower_monad_plus_app(
    ctx: &mut LowerContext,
    f: &hir::Expr,
    x: &hir::Expr,
    span: Span,
) -> LowerResult<Option<core::Expr>> {
    let Expr::App(head, a, _) = f else {
        return Ok(None);
    };
    let Expr::Var(dr) = head.as_ref() else {
        return Ok(None);
    };
    let Some(name) = ctx.lookup_var(dr.def_id).map(|v| v.name) else {
        return Ok(None);
    };
    if !(name.as_str() == "mplus" || name.as_str().ends_with("<|>")) {
        return Ok(None);
    }
    let Some(monad) = [try_infer_arg_type(ctx, a), try_infer_arg_type(ctx, x)]
        .into_iter()
        .flatten()
        .find_map(|t| plus_monad_of(&t))
    else {
        return Ok(None);
    };
    let op = monad_plus_expr(ctx, "mplus", monad, span);
    let a = lower_expr(ctx, a)?;
    let x = lower_expr(ctx, x)?;
    Ok(Some(core::Expr::App(
        Box::new(core::Expr::App(Box::new(op), Box::new(a), span)),
        Box::new(x),
        span,
    )))
}

/// Lower a function application, handling dictionary-passing for class methods
/// and constrained functions when the argument type is known.
///
/// When `f` is a class method or constrained function and we can infer the
/// argument type, we resolve dictionaries at this concrete type. This handles
/// cases like `describe Red` where `describe` is a class method of `Describable`
/// and `Red` is a `Color` constructor.
fn lower_app(
    ctx: &mut LowerContext,
    f: &hir::Expr,
    x: &hir::Expr,
    span: Span,
) -> LowerResult<core::Expr> {
    // A constructor's declared field types are the expected types of its
    // arguments. Push them inward before anything lowers an argument, so an
    // OverloadedStrings literal in a `Text` field packs (see `lower_lit_at`).
    // This is the one hint typeck does not already leave on the argument's own
    // span for an IMPORTED constructor, whose field types come from its
    // interface rather than local inference.
    propagate_constructor_field_tys(ctx, f, x);

    // An argument of type `forall vs. C => t`: the value takes the
    // constraints' dictionaries (`crate::rank_n`).
    if let Some(rc) = crate::rank_n::context_for_arg(ctx, f) {
        let f_core = lower_expr(ctx, f)?;
        let x_core = crate::rank_n::lower_abstracted(ctx, &rc, x)?;
        return Ok(core::Expr::App(Box::new(f_core), Box::new(x_core), span));
    }

    // A monad-family method at one of several monad variables in scope.
    if let Some((head, args)) = peel_app_chain(f) {
        if let Some(mut result) = method_at_own_functor_var(ctx, head, span) {
            for arg in args.into_iter().chain([x]) {
                let arg_core = lower_expr(ctx, arg)?;
                result = core::Expr::App(Box::new(result), Box::new(arg_core), span);
            }
            return Ok(result);
        }
    }

    // `liftA2 f ma mb`: typeck leaves nothing on `f`, so a CLASS METHOD there
    // (`liftA2 (<>) one two` — pandoc's `Semigroup (Future s a)`) has no type to
    // dispatch on and reaches codegen as the builtin, which for a user type is a
    // stub. `liftA2`'s own type says exactly what `f` is: the element types of
    // the two actions and of the result. Push that in; `refined_occurrence_ty`
    // reads it back when the method is lowered.
    hint_lift_a2_function_ty(ctx, f, x, span);

    // `Data.Text.concatMap f t` = `Data.Text.concat (map f (Data.Text.unpack
    // t))`; bhc has no builtin for it, and pandoc's XML escaping calls it
    // (point-free, `T.concatMap escape`, as well as saturated).
    if let Some(result) = try_lower_maybe_semigroup_app(ctx, f, x, span)? {
        return Ok(result);
    }
    if let Some(result) = try_lower_structural_elem(ctx, f, x, span)? {
        return Ok(result);
    }
    if let Some(result) = try_lower_structural_lookup(ctx, f, x, span)? {
        return Ok(result);
    }
    if let Some(result) = try_lower_typed_container_key(ctx, f, x, span)? {
        return Ok(result);
    }
    if let Some(result) = try_lower_list_difference(ctx, f, x, span)? {
        return Ok(result);
    }
    if let Some(result) = try_lower_printf(ctx, f, x, span)? {
        return Ok(result);
    }
    if let Some(result) = try_lower_text_group_by(ctx, f, x, span)? {
        return Ok(result);
    }
    if let Some(result) = try_lower_text_concat_map(ctx, f, x, span)? {
        return Ok(result);
    }
    if let Some(result) = try_lower_monad_plus_app(ctx, f, x, span)? {
        return Ok(result);
    }

    if let Some(result) = try_lower_user_fold_map(ctx, f, x, span)? {
        return Ok(result);
    }
    if let Some(result) = try_lower_user_fold_map_partial(ctx, f, x, span)? {
        return Ok(result);
    }
    if let Some(result) = try_lower_shows_prec(ctx, f, x, span)? {
        return Ok(result);
    }
    if let Some(result) = try_lower_lift_app_in_functor_instance(ctx, f, x, span)? {
        return Ok(result);
    }

    // `mapM_`/`mapM`/`sequence_`/… at a monad codegen does not run eagerly.
    if let Some(result) = try_lower_monadic_traversal(ctx, f, x, span)? {
        return Ok(result);
    }

    // A constrained function passed as a value argument: resolve its
    // dictionaries from the type at which the call uses it (determined by this
    // call's arguments). Handles both a concrete callee parameter and a
    // polymorphic one pinned by sibling arguments. Only fires when such an
    // argument is present; otherwise the normal cases below run unchanged.
    if let Some(result) = try_lower_spine_with_dicts(ctx, f, x, span)? {
        return Ok(result);
    }

    // Check if f is a Var referencing a class method or constrained function
    if let Expr::Var(def_ref) = f {
        if let Some(var) = ctx.lookup_var(def_ref.def_id).cloned() {
            let mut method_name = canonical_functor_method(var.name);
            // An imported method under its module-qualified Core name
            // (`Control.Monad.State.Class.state`) is the class's method when
            // its own scheme carries that class's constraint. Unrecognised,
            // the name was applied to the dictionary as a plain function —
            // the class DEFAULT, so an instance's own `state` was bypassed
            // and `runState (state f) 5` printed nothing.
            if ctx
                .class_method_of_def(def_ref.def_id, method_name)
                .is_none()
            {
                if let Some((_, bare)) = method_name.as_str().rsplit_once('.') {
                    let bare = Symbol::intern(bare);
                    let constrained_by_class = ctx.is_class_method(bare).is_some_and(|class| {
                        ctx.lookup_scheme(def_ref.def_id)
                            .is_some_and(|s| s.constraints.iter().any(|c| c.class == class))
                    });
                    if constrained_by_class {
                        method_name = bare;
                    }
                }
            }

            // Case 1: Class method resolution
            if let Some(class_name) = ctx.class_method_of_def(def_ref.def_id, method_name) {
                let is_user = ctx.is_user_class(class_name);
                let is_monad_family = ctx.is_monad_family_class(class_name);

                // Case 1a: Dictionary in scope (from existential pattern match).
                // Select the method from the dictionary and apply the argument.
                let dict_matches = in_scope_dict_matches(ctx, class_name, span);
                if is_user && dict_matches {
                    if let Some(dict_var) =
                        ctx.lookup_dict_at_occurrence(class_name, def_ref.def_id, def_ref.span)
                    {
                        if let Some(method_expr) =
                            ctx.select_method_from_dict(&dict_var, class_name, method_name, span)
                        {
                            let x_core = lower_expr(ctx, x)?;
                            return Ok(core::Expr::App(
                                Box::new(method_expr),
                                Box::new(x_core),
                                span,
                            ));
                        }
                    }
                }

                // The occurrence's own monad decides when the dictionary in
                // scope is for a DIFFERENT one. pandoc's `getsCommonState` —
                // a PandocMonad method with a class default — is called
                // inside a parser from a `PandocMonad m =>` binding, and
                // selecting it from the dictionary for `m` handed the parser
                // an action belonging to the base monad.
                if is_user && !dict_matches && ctx.lookup_dict(class_name).is_some() {
                    if let Some(method_expr) = ctx.select_method_by_result_type(
                        class_name,
                        method_name,
                        def_ref.def_id,
                        def_ref.span,
                    ) {
                        let x_core = lower_expr(ctx, x)?;
                        return Ok(core::Expr::App(
                            Box::new(method_expr),
                            Box::new(x_core),
                            span,
                        ));
                    }
                }

                // Case 1a': the monad family supplied as a SUPERCLASS, single
                // argument. `return x` arrives here while `a >>= k` arrives at
                // the multi-argument site below; patching only one leaves the
                // other bare for codegen to guess an ambient layer for.
                if is_monad_family
                    && crate::dictionary::monad_witness_enabled()
                    && ctx.lookup_dict(class_name).is_none()
                {
                    if let Some(method_expr) =
                        ctx.select_method_via_superclass(class_name, method_name, span)
                    {
                        let x_core = lower_expr(ctx, x)?;
                        return Ok(core::Expr::App(
                            Box::new(method_expr),
                            Box::new(x_core),
                            span,
                        ));
                    }
                }

                // Case 1b: No dict in scope — resolve via instance lookup
                if (is_user || is_monad_family)
                    && (ctx.lookup_dict(class_name).is_none() || !dict_matches)
                {
                    let param_count = ctx.class_param_count(class_name);

                    if param_count > 1 && is_user {
                        // Multi-param class with just one argument (user classes only).
                        // Try to infer the arg type and complete remaining
                        // types from matching instances (fundep-style) — only
                        // in the direction the class's dependencies allow.
                        // `throwError :: e -> m a` with `MonadError e m | m ->
                        // e`: the argument fixes `e`, which does not determine
                        // `m`, and completing from it picked `PandocIO`'s
                        // instance inside a function polymorphic in `m`.
                        let arg_ty = try_infer_arg_type(ctx, x);
                        let completes = arg_ty.as_ref().is_none_or(|t| {
                            ctx.completion_allowed(class_name, &[0], std::slice::from_ref(t))
                        });
                        if let Some(arg_ty) = arg_ty.filter(|_| completes) {
                            let mut types_for_resolution = vec![arg_ty];
                            // Search instances to complete the type list
                            if let Some(instances) = ctx.class_registry().instances.get(&class_name)
                            {
                                for inst in instances {
                                    if inst.instance_types.len() >= param_count {
                                        let all_match = types_for_resolution
                                            .iter()
                                            .enumerate()
                                            .all(|(i, ty)| inst.instance_types.get(i) == Some(ty));
                                        if all_match {
                                            types_for_resolution =
                                                inst.instance_types[..param_count].to_vec();
                                            break;
                                        }
                                    }
                                }
                            }
                            if types_for_resolution.len() >= param_count {
                                if let Some(method_expr) = ctx.resolve_method_at_concrete_types(
                                    method_name,
                                    class_name,
                                    &types_for_resolution,
                                    span,
                                ) {
                                    let x_core = lower_expr(ctx, x)?;
                                    return Ok(core::Expr::App(
                                        Box::new(method_expr),
                                        Box::new(x_core),
                                        span,
                                    ));
                                }
                            }
                        }
                        // No instance is pinned (`throwError e` inside
                        // `PandocMonad m =>`, where `m` is the binding's own):
                        // the dictionary comes from one in scope, through its
                        // superclasses (`PandocMonad m` ⊃ `MonadError
                        // PandocError m`). Left to the generic path, the method
                        // was applied to that dictionary as a plain function —
                        // a runtime stub.
                        if !completes {
                            if let Some(method_expr) =
                                ctx.select_method_via_superclass(class_name, method_name, span)
                            {
                                let x_core = lower_expr(ctx, x)?;
                                return Ok(core::Expr::App(
                                    Box::new(method_expr),
                                    Box::new(x_core),
                                    span,
                                ));
                            }
                        }
                        // The argument does not pin the instance (`state f`
                        // of `MonadState s m | m -> s`: `f`'s type names only
                        // `s`): the occurrence's monad does, through the
                        // dependency. Left to Case 3, the method's name was
                        // applied to the dictionary — the class DEFAULT, whose
                        // `return` had no monad: `runState (state f) 5`
                        // printed nothing.
                        if let Some(method_expr) = ctx.select_method_by_result_type(
                            class_name,
                            method_name,
                            def_ref.def_id,
                            def_ref.span,
                        ) {
                            let x_core = lower_expr(ctx, x)?;
                            return Ok(core::Expr::App(
                                Box::new(method_expr),
                                Box::new(x_core),
                                span,
                            ));
                        }
                        // Fall through to Case 3 if we couldn't resolve
                    } else {
                        // Single-param class: resolve at concrete type from argument.
                        //
                        // `pure`/`return` are the exception: their class parameter is
                        // the RESULT constructor (`pure :: a -> f a`), never the
                        // argument `a`. Inferring the instance from the argument type
                        // resolves the wrong instance — and when no instance exists at
                        // the argument type, dictionary construction can still fabricate
                        // a bogus dictionary, yielding an identity-like miscompile (e.g.
                        // `item >>= \a -> pure a` lowering the lambda to `\a -> a` with a
                        // dangling closure capture). Leave `inferred` as `None` for them
                        // so control falls through to the result-type dispatch in Case
                        // 1.5 below, which is where `return` already resolves correctly.
                        // Likewise any method whose declared first parameter is
                        // a concrete type: `getDataFileName :: FilePath -> m
                        // FilePath` was resolved at the argument's `[Char]` —
                        // `PandocMonad []` — and the call jumped through a
                        // dictionary of another monad.
                        let is_result_determined =
                            matches!(method_name.as_str(), "pure" | "return")
                                || first_param_is_concrete(ctx, class_name, method_name)
                                || (method_name.as_str() != "mconcat"
                                    && first_param_wraps_class_var(
                                        ctx,
                                        class_name,
                                        method_name,
                                        def_ref.def_id,
                                    ));
                        let inferred = if is_result_determined {
                            None
                        } else {
                            try_infer_arg_type(ctx, x).or_else(|| {
                                // Fallback: use monad context stack for >>=/>>/return/pure
                                // — after an IO head on the occurrence's own type
                                // (see `io_occurrence_head`).
                                if is_monad_family {
                                    io_occurrence_head(ctx, span)
                                        .or_else(|| own_concrete_monad(ctx, span))
                                        .or_else(|| ctx.current_monad_type().cloned())
                                        .or_else(|| {
                                            // Last resort: recover the monad constructor from
                                            // this method application's own fixpoint-resolved
                                            // type `N b` (strip the value arg). Lets a
                                            // user/derived monad's `>>=` dispatch when the
                                            // operands' types are themselves unresolved — e.g.
                                            // `return 5 >>= \x -> ...` in a top-level do-block
                                            // over a GND newtype, where both operands are
                                            // as-yet-undispatched `return`s.
                                            match ctx.resolved_expr_ty_opt(span) {
                                                Some(Ty::App(head, _)) => Some(*head),
                                                _ => None,
                                            }
                                        })
                                } else {
                                    None
                                }
                            })
                        };
                        // The argument names the instance only if the class HAS
                        // one at that type. `getDataFileName "x"` (an imported
                        // `PandocMonad` method, whose declared type the
                        // interface does not carry) inferred `[Char]`, and a
                        // variable-headed instance `PandocMonad (t m)` matched
                        // it as `t = []`.
                        let inferred = inferred.filter(|t| {
                            is_monad_family
                                || !is_user
                                || class_has_concrete_instance_at(ctx, class_name, t)
                        });
                        if let Some(concrete_ty) = inferred {
                            // `mconcat :: [a] -> a` — the class parameter is the
                            // list's ELEMENT type, and the argument is the list.
                            // Dispatching on the argument itself picked the LIST
                            // Monoid for `mconcat [Wrap 5, Wrap 3]` and ran
                            // `Data.List.concat` over the newtypes.
                            let concrete_ty = match (method_name.as_str(), concrete_ty) {
                                ("mconcat", Ty::List(elem)) => *elem,
                                (_, t) => t,
                            };
                            // For monad-family builtin classes, skip if the concrete type
                            // is a builtin monad — let codegen handle the fast path
                            if is_monad_family
                                && !is_user
                                && LowerContext::is_builtin_monad_type(&concrete_ty)
                            {
                                // Fall through to codegen fast path
                            } else {
                                let resolved = ctx.resolve_method_at_concrete_type(
                                    method_name,
                                    class_name,
                                    &concrete_ty,
                                    span,
                                );
                                if let Some(method_expr) = resolved {
                                    let x_core = lower_expr(ctx, x)?;
                                    return Ok(core::Expr::App(
                                        Box::new(method_expr),
                                        Box::new(x_core),
                                        span,
                                    ));
                                }
                                // Fallback: bare type didn't match instance head.
                                // Try applied type for parameterized instances.
                                if let Some(applied_ty) = try_infer_applied_type(ctx, x) {
                                    if !(is_monad_family
                                        && !is_user
                                        && LowerContext::is_builtin_monad_type(&applied_ty))
                                    {
                                        if let Some(method_expr) = ctx
                                            .resolve_method_at_concrete_type(
                                                method_name,
                                                class_name,
                                                &applied_ty,
                                                span,
                                            )
                                        {
                                            let x_core = lower_expr(ctx, x)?;
                                            return Ok(core::Expr::App(
                                                Box::new(method_expr),
                                                Box::new(x_core),
                                                span,
                                            ));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Case 1.5: return/pure with monad type context
            // `return` is a standalone builtin (not a class method), so it bypasses
            // dictionary dispatch. When inside a do-block for a user-defined monad,
            // resolve it via the Applicative dictionary using the monad context stack.
            {
                let is_return_or_pure =
                    method_name.as_str() == "return" || method_name.as_str() == "pure";
                if is_return_or_pure {
                    // Candidate monad types, in priority order:
                    //  1. the monad constructor read off this `return`/`pure`
                    //     application's OWN resolved type `M a` (strip the value
                    //     arg `a`). This is also what lets a bare `return x :: M
                    //     a` with no surrounding do-block dispatch — the argument
                    //     in `runIOorExplode (return 42)`, whose single-pass expr
                    //     type leaves the monad a variable (`App(Var, Int)`) but
                    //     whose fixpoint-resolved type is `App(PandocIO, Int)`.
                    //  2. the enclosing do-block monad, if `>>=`/`>>` pushed one.
                    //
                    // (1) goes first because `return (return x)` has a DIFFERENT
                    // monad at each level — pandoc's `symbol` ends `return (return
                    // (B.str t))`, a `Future` inside a parser — and the monad the
                    // surrounding `>>=` pushed answered for both, so the parser's
                    // action became the inner value.
                    //
                    // A monad codegen implements itself stops the search rather
                    // than falling through to that ambient monad: no instance is
                    // registered for `Maybe`, so the loop below would skip it and
                    // pick the parser again. Falling out leaves the builtin
                    // `return`, which `annotate_ty` types from this same
                    // occurrence so codegen reads `Just` off it.
                    // Or, when the application has no recorded type (one the
                    // lowering built: a point-free `pure = Conc . return`
                    // eta-expanded to `\x -> Conc (return x)`), the result of
                    // the `return` occurrence's own type, `a -> IO a`; else
                    // the instance being defined (4. below) took it and
                    // `pure` returned a Conc inside a Conc (async's
                    // Concurrently).
                    let own_monad = match ctx.resolved_expr_ty_opt(span) {
                        Some(Ty::App(head, _)) => Some(*head),
                        Some(_) => None,
                        None => match ctx.resolved_expr_ty_opt(def_ref.span) {
                            Some(Ty::Fun(_, result)) => match *result {
                                Ty::App(head, _) => Some(*head),
                                _ => None,
                            },
                            _ => None,
                        },
                    }
                    .filter(has_concrete_head);
                    let own_is_codegen_monad =
                        own_monad.as_ref().is_some_and(monad_handled_by_codegen);
                    let mut candidates: Vec<Ty> = Vec::new();
                    if !own_is_codegen_monad {
                        candidates.extend(own_monad.clone());
                    }
                    if let Some(m) = ctx.current_monad_type().cloned() {
                        candidates.push(m);
                    }
                    candidates.extend(own_monad);
                    let pure_sym = Symbol::intern("pure");
                    let applicative_sym = Symbol::intern("Applicative");
                    //  3. the enclosing binding's signature. Inside a constrained
                    //     binding neither of the above pins the monad — the
                    //     do-block's own type stays a variable and the surrounding
                    //     `>>=` may itself be lowered before its monad context is
                    //     pushed — so `return` stayed a builtin returning its
                    //     argument raw. The result then travelled on as though it
                    //     were a parser. Gated like the bind's own fallback: only a
                    //     CONSUMER of the instance may dispatch, never the module
                    //     implementing it.
                    if let Some(sig) = ctx.current_binding_sig() {
                        let mut result = sig;
                        while let Ty::Fun(_, ret) = result {
                            result = ret.as_ref();
                        }
                        if let Ty::App(monad, _) = result {
                            let mut head = monad.as_ref();
                            while let Ty::App(f2, _) = head {
                                head = f2.as_ref();
                            }
                            if let Ty::Con(con) = head {
                                if ctx.has_imported_instance(applicative_sym, con.name) {
                                    candidates.push(monad.as_ref().clone());
                                }
                            }
                        }
                    }
                    //  4. the instance being defined. parsec's `<*` is
                    //     `do { x1 <- p1; void p2; return x1 }` inside
                    //     `instance Applicative (ParsecT s u m)`; none of the
                    //     above pins the monad there, so `return x1` stayed a
                    //     builtin and handed the Char on raw — a later
                    //     dereference of `0x61`.
                    //     Not when typeck recorded this `return` at a monad
                    //     VARIABLE: `pure a = StT (\s -> return (a, s))` in
                    //     `instance Monad m => Applicative (StT s m)` returns
                    //     in the inner `m`, whose dictionary is in scope;
                    //     taking the instance made `pure` call itself.
                    let at_monad_var = matches!(
                        ctx.resolved_expr_ty_opt(span),
                        Some(Ty::App(head, _)) if matches!(*head, Ty::Var(_))
                    );
                    if !at_monad_var {
                        if let Some(inst_ty) = ctx.current_instance_type().cloned() {
                            candidates.push(inst_ty);
                        }
                    }
                    for monad_ty in candidates {
                        if own_is_codegen_monad {
                            break;
                        }
                        // Builtin monads (IO/StateT/…) take codegen's fast path.
                        if LowerContext::is_builtin_monad_type(&monad_ty) {
                            continue;
                        }
                        if let Some(method_expr) = ctx.resolve_method_at_concrete_type(
                            pure_sym,
                            applicative_sym,
                            &monad_ty,
                            span,
                        ) {
                            let x_core = lower_expr(ctx, x)?;
                            return Ok(core::Expr::App(
                                Box::new(method_expr),
                                Box::new(x_core),
                                span,
                            ));
                        }
                    }

                    //  4. The monad is the enclosing binding's own constrained
                    //     type VARIABLE — `readMarkdown :: PandocMonad m => …
                    //     -> m Pandoc` whose body is `return doc`. Every
                    //     candidate above is concrete, so all of them miss, and
                    //     the builtin fast path has nothing to dispatch ON:
                    //     `return`'s monad appears only in its RESULT, so no
                    //     argument carries it at runtime. The builtin then
                    //     returns its argument raw and the caller unwraps a
                    //     plain value as though it were an action — `evalStateT
                    //     f 0` forces the literal 7 as a pointer.
                    //
                    //     There is a dictionary in scope for exactly this
                    //     variable: the binding's own. Select `pure` out of it,
                    //     hopping superclasses (PandocMonad ⊃ Monad ⊃
                    //     Applicative) to reach it. Last, so a concrete monad is
                    //     always preferred and previously-dispatching call sites
                    //     are untouched.
                    let monad_is_type_var = match ctx.resolved_expr_ty_opt(span) {
                        Some(Ty::App(head, _)) => matches!(head.as_ref(), Ty::Var(_)),
                        _ => false,
                    };
                    if monad_is_type_var {
                        if let Some(method_expr) =
                            ctx.select_method_via_superclass(applicative_sym, pure_sym, span)
                        {
                            let x_core = lower_expr(ctx, x)?;
                            return Ok(core::Expr::App(
                                Box::new(method_expr),
                                Box::new(x_core),
                                span,
                            ));
                        }
                    }
                }
            }

            // Case 2: A constrained user function applied to one argument.
            // Instantiate the constrained type variables by matching the
            // function's parameter types against the inferred argument type,
            // resolve a dictionary per constraint, and pass the dictionaries
            // before the argument (the definition is `\$d -> \x -> ...`).
            // `resolve_constrained_fn_dicts` returns None — falling through to
            // later cases — when the head is not user-constrained or any
            // dictionary cannot be resolved (rather than committing to a bare,
            // dictionary-less application as the old code did).
            //
            // Class methods are excluded: their own class constraint must be
            // turned into a dictionary *selection* (`$sel_N $dict`) by the
            // method-selection path, not passed as an ordinary argument.
            if ctx
                .class_method_of_def(def_ref.def_id, method_name)
                .is_none()
            {
                if let Some(dicts) = resolve_constrained_fn_dicts(ctx, def_ref, &[x], span) {
                    let head = at_occurrence_ty(ctx, &var, def_ref.span);
                    let mut result = core::Expr::Var(head, def_ref.span);
                    for dict in dicts {
                        result = core::Expr::App(Box::new(result), Box::new(dict), span);
                    }
                    let x_core = lower_expr(ctx, x)?;
                    return Ok(core::Expr::App(Box::new(result), Box::new(x_core), span));
                }
            }
        }
    }

    // Case 3: f is an App chain whose head is a class method or constrained function
    // e.g. myMap (+1) (Box 42) → f = App(Var(myMap), (+1)), x = App(Con(Box), Lit(42))
    // We peel the chain to find the head Var, then resolve dictionaries from x's type.
    if let Some((head_def_ref, collected_args)) = peel_app_chain(f) {
        if let Some(var) = ctx.lookup_var(head_def_ref.def_id).cloned() {
            let method_name = imported_method_name(ctx, head_def_ref.def_id, var.name)
                .unwrap_or_else(|| canonical_functor_method(var.name));
            if std::env::var("BHC_DBG_FMAP").is_ok() && is_fmap_like_method(method_name) {
                eprintln!(
                    "[fmap] head={} is_method={:?} args={} occ={:?}",
                    method_name,
                    ctx.class_method_of_def(head_def_ref.def_id, method_name),
                    collected_args.len(),
                    ctx.resolved_expr_ty_opt(x.span())
                        .or_else(|| ctx.expr_ty_opt(x.span()))
                );
            }

            // Case 3a: Head is a class method (user-defined or monad-family)
            if let Some(class_name) = ctx.class_method_of_def(head_def_ref.def_id, method_name) {
                let is_user = ctx.is_user_class(class_name);
                let is_monad_family = ctx.is_monad_family_class(class_name);

                // A MULTI-parameter user class: which dictionary the use needs
                // is decided by ALL its parameters, read off the occurrence.
                // Several dictionaries of the class may be in scope
                // (pandoc's `queryBlock` has nine `Walkable a X`); take the one
                // whose arguments fit, or build it from an instance when none
                // does — never just the last one registered.
                if is_user && ctx.class_param_count(class_name) > 1 {
                    if let Some(want) = ctx.class_params_from_occurrence_any(
                        class_name,
                        head_def_ref.def_id,
                        head_def_ref.span,
                    ) {
                        let method_expr = match ctx.lookup_dict_for(class_name, &want) {
                            Ok(Some(dict_var)) => ctx.select_method_from_dict(
                                &dict_var,
                                class_name,
                                method_name,
                                span,
                            ),
                            Ok(None) | Err(())
                                if want.iter().any(has_concrete_head)
                                    && ctx.params_pinned_by_fundeps(class_name, &want) =>
                            {
                                ctx.resolve_method_at_concrete_types(
                                    method_name,
                                    class_name,
                                    &want,
                                    span,
                                )
                            }
                            _ => None,
                        };
                        // An instance whose head leaves a parameter as a
                        // variable (pandoc's `instance Monad m => HasQuoteContext
                        // ParserState m`) is resolved like a constrained
                        // function's dictionary — its context from the
                        // dictionaries in scope — and the method SELECTED from
                        // it. Left to the later cases, the dictionary was passed
                        // to `withQuoteContext` as an ordinary argument and the
                        // method reached codegen as a stub.
                        let method_expr = method_expr.or_else(|| {
                            method_from_instance_dict(
                                ctx,
                                class_name,
                                method_name,
                                &want,
                                head_def_ref.span,
                            )
                        });
                        if let Some(method_expr) = method_expr {
                            let mut result = method_expr;
                            for arg in &collected_args {
                                let arg_core = lower_expr(ctx, arg)?;
                                result =
                                    core::Expr::App(Box::new(result), Box::new(arg_core), span);
                            }
                            let x_core = lower_expr(ctx, x)?;
                            return Ok(core::Expr::App(Box::new(result), Box::new(x_core), span));
                        }
                    }
                }

                // Dict in scope (from existential pattern): select method from dict,
                // then apply all collected args + final arg
                if is_user {
                    if let Some(dict_var) = ctx.lookup_dict_at_occurrence(
                        class_name,
                        head_def_ref.def_id,
                        head_def_ref.span,
                    ) {
                        if let Some(method_expr) =
                            ctx.select_method_from_dict(&dict_var, class_name, method_name, span)
                        {
                            let mut result = method_expr;
                            for arg in &collected_args {
                                let arg_core = lower_expr(ctx, arg)?;
                                result =
                                    core::Expr::App(Box::new(result), Box::new(arg_core), span);
                            }
                            let x_core = lower_expr(ctx, x)?;
                            return Ok(core::Expr::App(Box::new(result), Box::new(x_core), span));
                        }
                    }
                }

                // The monad family supplied as a SUPERCLASS. parsec's
                // `runPT :: Stream s m t => …` has no `Monad m` constraint of
                // its own — `class Monad m => Stream s m t` supplies it — so
                // `lookup_dict(Monad)` misses and the do-block's `>>=` was
                // emitted bare for codegen to guess an ambient layer for.
                // `select_method_via_superclass` now checks that the hop is
                // about the occurrence's own monad before taking it, so a
                // ParsecT-level binding under the same constraint is left
                // alone. `a >>= k` arrives here, at the MULTI-argument site.
                if is_monad_family
                    && crate::dictionary::monad_witness_enabled()
                    && ctx.lookup_dict(class_name).is_none()
                {
                    if let Some(method_expr) =
                        ctx.select_method_via_superclass(class_name, method_name, span)
                    {
                        let mut result = method_expr;
                        for arg in &collected_args {
                            let arg_core = lower_expr(ctx, arg)?;
                            result = core::Expr::App(Box::new(result), Box::new(arg_core), span);
                        }
                        let x_core = lower_expr(ctx, x)?;
                        return Ok(core::Expr::App(Box::new(result), Box::new(x_core), span));
                    }
                }

                if (is_user || is_monad_family)
                    && (ctx.lookup_dict(class_name).is_none()
                        || !in_scope_dict_matches(ctx, class_name, span))
                {
                    let param_count = ctx.class_param_count(class_name);

                    // A single-parameter USER class: match the method's declared
                    // scheme against the head's recorded occurrence type — that
                    // says which argument carries the class parameter. The
                    // argument guess below assumes it is the FIRST argument, so
                    // `qry :: Monoid c => (Item -> c) -> b -> c` dispatched on
                    // the function `Item -> MinI` instead of `b`, found no
                    // instance, and fell through to calling the bare method.
                    if is_user && param_count == 1 {
                        if let Some(method_expr) = ctx.select_method_by_result_type(
                            class_name,
                            method_name,
                            head_def_ref.def_id,
                            head_def_ref.span,
                        ) {
                            let mut result = method_expr;
                            for arg in &collected_args {
                                let arg_core = lower_expr(ctx, arg)?;
                                result =
                                    core::Expr::App(Box::new(result), Box::new(arg_core), span);
                            }
                            let x_core = lower_expr(ctx, x)?;
                            return Ok(core::Expr::App(Box::new(result), Box::new(x_core), span));
                        }
                    }

                    if param_count > 1 && is_user {
                        if let Some(types) = ctx.class_params_from_occurrence(
                            class_name,
                            head_def_ref.def_id,
                            head_def_ref.span,
                        ) {
                            if let Some(method_expr) = ctx.resolve_method_at_concrete_types(
                                method_name,
                                class_name,
                                &types,
                                span,
                            ) {
                                let mut result = method_expr;
                                for arg in &collected_args {
                                    let arg_core = lower_expr(ctx, arg)?;
                                    result =
                                        core::Expr::App(Box::new(result), Box::new(arg_core), span);
                                }
                                let x_core = lower_expr(ctx, x)?;
                                return Ok(core::Expr::App(
                                    Box::new(result),
                                    Box::new(x_core),
                                    span,
                                ));
                            }
                        }
                        // Multi-param class: collect types from all arguments (user classes only)
                        // For `combine Red Circle`, collected_args=[Red], x=Circle
                        // We need types from each arg: [Color, Shape]
                        let mut all_args: Vec<&hir::Expr> = collected_args.clone();
                        all_args.push(x);

                        let mut concrete_types: Vec<Ty> = Vec::new();
                        for arg in &all_args {
                            if let Some(ty) = try_infer_arg_type(ctx, arg) {
                                concrete_types.push(ty);
                            }
                        }

                        // If we have fewer types than params, try completing
                        // from instance declarations (fundep-style resolution).
                        // E.g., for `class Extract a b | a -> b` with `extract :: a -> b`,
                        // calling `extract w` gives us only type `a` from the value arg.
                        // We search instances to find the matching `b`.
                        let mut types_for_resolution = concrete_types.clone();
                        // Complete only what the class's dependencies
                        // determine from the known leading parameters (see
                        // `LowerContext::params_pinned_by_fundeps`).
                        let known: Vec<usize> = (0..types_for_resolution.len()).collect();
                        let completes =
                            ctx.completion_allowed(class_name, &known, &types_for_resolution);
                        if types_for_resolution.len() < param_count
                            && !types_for_resolution.is_empty()
                            && completes
                        {
                            if let Some(instances) = ctx.class_registry().instances.get(&class_name)
                            {
                                for inst in instances {
                                    if inst.instance_types.len() >= param_count {
                                        let all_match = types_for_resolution
                                            .iter()
                                            .enumerate()
                                            .all(|(i, ty)| inst.instance_types.get(i) == Some(ty));
                                        if all_match {
                                            types_for_resolution =
                                                inst.instance_types[..param_count].to_vec();
                                            break;
                                        }
                                    }
                                }
                            }
                        }

                        if types_for_resolution.len() >= param_count {
                            if let Some(method_expr) = ctx.resolve_method_at_concrete_types(
                                method_name,
                                class_name,
                                &types_for_resolution,
                                span,
                            ) {
                                // Apply all arguments after dictionary resolution
                                let mut result = method_expr;
                                for arg in &collected_args {
                                    let arg_core = lower_expr(ctx, arg)?;
                                    result =
                                        core::Expr::App(Box::new(result), Box::new(arg_core), span);
                                }
                                let x_core = lower_expr(ctx, x)?;
                                return Ok(core::Expr::App(
                                    Box::new(result),
                                    Box::new(x_core),
                                    span,
                                ));
                            }
                        }
                    } else {
                        // Single-param class: resolve at the class parameter type.
                        // For multi-arg methods like `runEval :: e -> String -> String`,
                        // the first collected arg carries the instance type, not the
                        // final argument. Prefer collected args over the final arg.
                        //
                        // `fmap`/`<$>`/`<$` and friends are the exception: their FIRST
                        // operand is a plain function (or, for `<$`, a plain value)
                        // whose type says nothing about the class parameter, which
                        // every later operand carries. Letting it win dispatched `two
                        // <$> letter` at `Functor (Char -> Char -> String)`, which
                        // names no instance, so the method stayed a BUILTIN fmap that
                        // walked the parser closure as a list — `two <$> letter <*>
                        // letter` then handed `<*>` a non-closure and the CPS apply
                        // crashed.
                        let plain_first = method_first_operand_is_plain(method_name);
                        let inferred_args = collected_args
                            .iter()
                            .skip(usize::from(plain_first))
                            .find_map(|arg| try_infer_arg_type(ctx, arg));
                        // An unsaturated `fmap f` has no functor operand at all; its
                        // only argument is the function, so infer nothing from it.
                        let inferred_x = if plain_first && collected_args.is_empty() {
                            None
                        } else {
                            try_infer_arg_type(ctx, x)
                        };
                        // Semigroup/Monoid parameterize over the VALUE type
                        // itself (Inlines), not a type constructor — the
                        // span-recorded result type IS the class parameter.
                        let is_value_class =
                            matches!(class_name.as_str(), "Semigroup" | "Monoid" | "Default");
                        // For a value class (`a <> a -> a`, `mempty :: a`,
                        // `def :: a`) the class parameter IS the result type, and
                        // operand types mislead: an OverloadedStrings string
                        // literal operand infers as `[Char]` via
                        // `try_infer_arg_type` even when its real type is Text, so
                        // `"pfx:" <> t` (both Text) dispatched to the LIST `<>`
                        // (Data.List.append) and walked the BhcText struct as a
                        // cons cell — a crash. Trust the span-recorded result type
                        // first for value classes; fall through to operand types
                        // only when it is not concrete.
                        let value_class_result = if is_value_class {
                            ctx.resolved_expr_ty_opt(span).filter(has_concrete_head)
                        } else {
                            None
                        };
                        // `return`/`pure`/`fmap`/`<$`/`=<<` name their class
                        // parameter only in the RESULT type. The enclosing bind
                        // pushes its own monad on the context stack, which is the
                        // wrong answer for a NESTED return — pandoc's `symbol` ends
                        // `return (return (B.str t))`, the outer at the parser and
                        // the inner at `Future`; taking the parser's for both made
                        // the parser's action the `Text` itself ("not a closure").
                        // Stripping the leading arrows also covers a partially
                        // applied `fmap f` (`fmap B.plain . trimInlinesF`), whose
                        // own type is still `f a -> f b`. An unresolved or variable
                        // head falls through to the operand-driven paths as before.
                        let result_head = matches!(
                            method_name.as_str(),
                            "return" | "pure" | "fmap" | "<$" | "=<<"
                        )
                        .then(|| ctx.resolved_expr_ty_opt(span))
                        .flatten()
                        .and_then(|t| {
                            let t = ctx.expand_type_aliases(&t);
                            let mut cur = &t;
                            while let Ty::Fun(_, r) = cur {
                                cur = r.as_ref();
                            }
                            match cur {
                                Ty::App(head, _) => Some(head.as_ref().clone()),
                                _ => None,
                            }
                        })
                        .filter(has_concrete_head);
                        let inferred = value_class_result
                            .or(result_head)
                            .or(inferred_args)
                            .or(inferred_x)
                            .or_else(|| {
                                // Fallback: use monad context stack for nested >>=/>>/return
                                if is_value_class {
                                    ctx.resolved_expr_ty_opt(span).filter(has_concrete_head)
                                } else if is_monad_family {
                                    // An IO action nested inside a user monad's
                                    // do-block — `n <- liftIO (putStrLn "x" >>
                                    // return 7)` in `App` — has operands that pin
                                    // nothing, and the context stack holds the
                                    // ENCLOSING monad. Typeck recorded this
                                    // occurrence at IO; dispatching it at `App`
                                    // ran the IO action through App's bind and
                                    // returned a bogus value. Trust an IO head on
                                    // the occurrence's own type before the stack.
                                    io_occurrence_head(ctx, span)
                                        .or_else(|| own_concrete_monad(ctx, span))
                                        .or_else(|| ctx.current_monad_type().cloned())
                                        .or_else(|| {
                                            if std::env::var("BHC_NO_CART").is_ok() {
                                                return None;
                                            }
                                            // A FULLY-CONCRETE applied operand type
                                            // (`manyTill p $eta` with sig-typed
                                            // params) carries the complete monad
                                            // instantiation — dispatch AND operand
                                            // dicting both work from it. Bare
                                            // operands (`digit` in `digit <|>
                                            // letter`) pin nothing and stay on the
                                            // codegen fast paths.
                                            collected_args
                                                .iter()
                                                .copied()
                                                .chain(std::iter::once(x))
                                                .find_map(|arg| {
                                                    let full =
                                                        concrete_applied_result_ty(ctx, arg)?;
                                                    (!LowerContext::is_builtin_monad_type(&full))
                                                        .then_some(full)
                                                })
                                        })
                                        .or_else(|| {
                                            if std::env::var("BHC_NO_PRONGB").is_ok() {
                                                return None;
                                            }
                                            // Inside a CONSTRAINED function whose own
                                            // dict params satisfy an operand's
                                            // constraints (`many1TillChar p = fmap
                                            // T.pack . many1Till p` — `many1Till`
                                            // needs the same `Stream` dict the
                                            // enclosing fn received), dispatch by the
                                            // operand's scheme-result HEAD; operand
                                            // dicting then resolves from those
                                            // in-scope dicts. Unconstrained contexts
                                            // (Main-level `digit <|> letter`) have no
                                            // dicts in scope and keep the codegen
                                            // fast paths; a VAR result head (runPT's
                                            // bind at generic m) also skips.
                                            collected_args
                                                .iter()
                                                .copied()
                                                .chain(std::iter::once(x))
                                                .find_map(|arg| {
                                                    let mut head = arg;
                                                    let mut nargs = 0usize;
                                                    while let hir::Expr::App(f2, _, _) = head {
                                                        nargs += 1;
                                                        head = f2.as_ref();
                                                    }
                                                    if nargs == 0 {
                                                        return None;
                                                    }
                                                    let hir::Expr::Var(dr) = head else {
                                                        return None;
                                                    };
                                                    let scheme = ctx.lookup_scheme(dr.def_id)?;
                                                    let dict_scoped =
                                                        scheme.constraints.iter().any(|c| {
                                                            ctx.lookup_dict(c.class).is_some()
                                                        });
                                                    if !dict_scoped {
                                                        return None;
                                                    }
                                                    let mut t = scheme.ty.clone();
                                                    for _ in 0..nargs {
                                                        let Ty::Fun(_, r) = t else {
                                                            return None;
                                                        };
                                                        t = *r;
                                                    }
                                                    let mut h = &t;
                                                    while let Ty::App(f2, _) = h {
                                                        h = f2.as_ref();
                                                    }
                                                    (matches!(h, Ty::Con(_))
                                                        && !LowerContext::is_builtin_monad_type(h))
                                                    .then(|| h.clone())
                                                })
                                        })
                                        .or_else(|| {
                                            // Last resort: recover the monad constructor from
                                            // this method application's own fixpoint-resolved
                                            // type `N b` (strip the value arg). Lets a
                                            // user/derived monad's `>>=` dispatch when the
                                            // operands' types are themselves unresolved — e.g.
                                            // `return 5 >>= \x -> ...` in a top-level do-block
                                            // over a GND newtype, where both operands are
                                            // as-yet-undispatched `return`s.
                                            match ctx.resolved_expr_ty_opt(span) {
                                                Some(Ty::App(head, _)) => Some(*head),
                                                _ => None,
                                            }
                                        })
                                        .or_else(|| {
                                            // Nothing above pinned the monad: inside a
                                            // constrained binding the operands can be bare
                                            // parameters (`manyTill p end = scan where scan
                                            // = do { x <- p; … }`), which carry no
                                            // instantiated type of their own. Left
                                            // undispatched, `>>=` stays a builtin whose
                                            // generic bind ignores parser failure.
                                            //
                                            // The binding's signature names the monad
                                            // applied to its (still variable) arguments,
                                            // which is what the parametric instance
                                            // matches. Only a CONSUMER of the instance may
                                            // use it: inside the module implementing the
                                            // instance, this would rewrite the generic
                                            // implementation — parsec's own `parserBind` —
                                            // into a call to itself, miscompiling the
                                            // library. An imported instance means we are a
                                            // consumer. A variable result head, as in
                                            // `runPT`'s bind at a generic `m`, has no head
                                            // constructor and skips.
                                            let sig = ctx.current_binding_sig()?;
                                            let mut result = sig;
                                            while let Ty::Fun(_, ret) = result {
                                                result = ret.as_ref();
                                            }
                                            let Ty::App(monad, _) = result else {
                                                return None;
                                            };
                                            let mut head = monad.as_ref();
                                            while let Ty::App(f2, _) = head {
                                                head = f2.as_ref();
                                            }
                                            let Ty::Con(con) = head else {
                                                return None;
                                            };
                                            // Not when an operand's own type names a
                                            // different monad: `evalStateT (do { modify
                                            // (+ 1); … }) 7` in `counter :: App Int`
                                            // binds at `StateT Int App`, and taking the
                                            // signature's `App` ran App's `>>` on
                                            // StateT actions.
                                            // (Read past arrows: a partially applied
                                            // `>>` shares its first operand's span.)
                                            let operand_elsewhere = collected_args
                                                .iter()
                                                .map(|e| e.span())
                                                .chain([x.span(), span])
                                                .filter_map(|sp| ctx.resolved_expr_ty_opt(sp))
                                                .any(|t| {
                                                    let mut h = &t;
                                                    while let Ty::Fun(_, r) = h {
                                                        h = r.as_ref();
                                                    }
                                                    while let Ty::App(f2, _) = h {
                                                        h = f2.as_ref();
                                                    }
                                                    matches!(h, Ty::Con(c) if c.name != con.name)
                                                });
                                            (!operand_elsewhere
                                                && !LowerContext::is_builtin_monad_type(head)
                                                && ctx.has_imported_instance(class_name, con.name))
                                            .then(|| monad.as_ref().clone())
                                        })
                                } else {
                                    None
                                }
                            });

                        // A dispatch type recovered from an operand's scheme is the
                        // bare head constructor (`ParsecT`), which names the monad but
                        // leaves it unapplied — and instance resolution matches on the
                        // applied form, so it found nothing and the method stayed an
                        // undispatched builtin `>>=`. At runtime that generic bind ran
                        // its continuation even after the parser had failed, so inside
                        // a constrained binding `char '!'` appeared to succeed on 'a'.
                        // The enclosing signature supplies the applied form —
                        // `ParsecT s u m`, arguments still variables, which is exactly
                        // what the parametric instance matches.
                        let inferred = inferred.map(|ty| {
                            let Ty::Con(ref con) = ty else {
                                return ty;
                            };
                            let Some(sig) = ctx.current_binding_sig() else {
                                return ty;
                            };
                            let mut result = sig;
                            while let Ty::Fun(_, ret) = result {
                                result = ret.as_ref();
                            }
                            let Ty::App(monad, _) = result else {
                                return ty;
                            };
                            let mut head = monad.as_ref();
                            while let Ty::App(f2, _) = head {
                                head = f2.as_ref();
                            }
                            match head {
                                Ty::Con(h) if h.name == con.name => monad.as_ref().clone(),
                                _ => ty,
                            }
                        });
                        // Function-instance-head fallback. When the primary
                        // dispatch type names NO instance of this user class, but
                        // the receiver (first collected arg) has a solved FUNCTION
                        // type that DOES, dispatch on the receiver instead. This is
                        // the chained function-instance case `x ! a ! b`: the outer
                        // `!`'s receiver is `x ! a` (a method application), whose
                        // arguments infer to `Attribute`, which has no `Attributable`
                        // instance — while the receiver's own type `Markup -> Markup`
                        // does. The gate (primary resolves to nothing, receiver
                        // resolves to something) leaves every currently-dispatching
                        // call — `myMap`, whose class parameter is an APPLIED arg —
                        // untouched, since its primary type already resolves.
                        let inferred = if is_user
                            && inferred
                                .as_ref()
                                .is_none_or(|ty| !ctx.has_instance_for(class_name, ty))
                        {
                            let receiver_fn = collected_args.first().and_then(|arg| {
                                let ty =
                                    ctx.expand_type_aliases(&ctx.resolved_expr_ty_opt(arg.span())?);
                                (matches!(ty, Ty::Fun(_, _))
                                    && is_fully_concrete_ty(&ty)
                                    && ctx.has_instance_for(class_name, &ty))
                                .then_some(ty)
                            });
                            receiver_fn.or(inferred)
                        } else {
                            inferred
                        };
                        if dispatch_dbg() {
                            eprintln!(
                                "[dispatch-app] {method_name} ({class_name}): value_class={is_value_class} span_ty={:?} inferred={inferred:?}",
                                ctx.resolved_expr_ty_opt(span)
                            );
                        }
                        if let Some(concrete_ty) = inferred {
                            // `mconcat :: [a] -> a` — the class parameter is the
                            // list's ELEMENT type, but the argument-driven
                            // inference sees the list. Unwrap it.
                            let concrete_ty = if method_name.as_str() == "mconcat" {
                                match &concrete_ty {
                                    Ty::List(t) => t.as_ref().clone(),
                                    t => t.clone(),
                                }
                            } else {
                                concrete_ty
                            };
                            // A monad-family class abstracts over a type
                            // CONSTRUCTOR, and an operand's own type is the
                            // applied `m a`: `a <> b = liftA2 (<>) a b` in
                            // `instance Semigroup (F s a)` infers `F s a` from
                            // its parameter, while the instance to find is at
                            // `F s`. Strip the last argument only when that is
                            // what makes an instance resolve, so nothing that
                            // already dispatched moves.
                            let concrete_ty = match &concrete_ty {
                                Ty::App(head, _)
                                    if is_monad_family
                                        && !ctx.has_instance_for(class_name, &concrete_ty)
                                        && ctx.has_instance_for(class_name, head) =>
                                {
                                    head.as_ref().clone()
                                }
                                _ => concrete_ty,
                            };
                            // For monad-family builtin classes, skip if the concrete type
                            // is a builtin monad — let codegen handle the fast path
                            let is_builtin_m = LowerContext::is_builtin_monad_type(&concrete_ty);
                            if is_monad_family && !is_user && is_builtin_m {
                                // Fall through to codegen fast path
                            } else {
                                let mut resolved = ctx.resolve_method_at_concrete_type(
                                    method_name,
                                    class_name,
                                    &concrete_ty,
                                    span,
                                );
                                // `x <$ p` with no dedicated instance method:
                                // rewrite through the instance's `fmap` as
                                // `fmap (const x) p` (the class default).
                                let mut const_rewrite = false;
                                if resolved.is_none() && method_name.as_str() == "<$" {
                                    resolved = ctx.resolve_method_at_concrete_type(
                                        Symbol::intern("fmap"),
                                        class_name,
                                        &concrete_ty,
                                        span,
                                    );
                                    const_rewrite = resolved.is_some();
                                }
                                // `mconcat xs` with no dedicated instance
                                // method: its class default is
                                // `foldr mappend mempty xs`.
                                if resolved.is_none() && method_name.as_str() == "mconcat" {
                                    let mappend_e = ctx.resolve_method_at_concrete_type(
                                        Symbol::intern("mappend"),
                                        class_name,
                                        &concrete_ty,
                                        span,
                                    );
                                    let mempty_e = ctx.resolve_method_at_concrete_type(
                                        Symbol::intern("mempty"),
                                        class_name,
                                        &concrete_ty,
                                        span,
                                    );
                                    if let (Some(mappend_e), Some(mempty_e)) = (mappend_e, mempty_e)
                                    {
                                        let foldr_var = Var {
                                            name: Symbol::intern("foldr"),
                                            id: VarId::new(0),
                                            ty: Ty::Error,
                                            checked_ty: Ty::Error,
                                        };
                                        resolved = Some(core::Expr::App(
                                            Box::new(core::Expr::App(
                                                Box::new(core::Expr::Var(foldr_var, span)),
                                                Box::new(mappend_e),
                                                span,
                                            )),
                                            Box::new(mempty_e),
                                            span,
                                        ));
                                    }
                                }
                                if let Some(method_expr) = resolved {
                                    // Push monad context for >>=/>>) so return/pure
                                    // inside lambda bodies resolve via dictionary dispatch
                                    let is_bind_op = method_name.as_str() == ">>="
                                        || method_name.as_str() == ">>";
                                    // Operators whose operands are monadic VALUES
                                    // (`m a <|> m a`, `m a *> m b`, `digit >>= f`)
                                    // — a constrained parser operand must get its
                                    // own dictionary applied, else it reaches the
                                    // instance method (parserPlus/parserBind) as an
                                    // unforced `\$d -> ParsecT` / thunk and is
                                    // mis-run.
                                    let operands_are_monadic = is_bind_op
                                        || matches!(
                                            method_name.as_str(),
                                            "<|>" | "mplus" | "*>" | "<*" | "<*>"
                                        );
                                    // `<$>`/`fmap` (and `liftM`/`liftA`, already
                                    // canonicalized to `fmap`) take a plain function
                                    // first and the monadic value LAST. Only the last
                                    // operand needs its dictionary forced — the
                                    // function operand stays plain. Without this,
                                    // `fmap f digit` reaches `parsecMap` with `digit`
                                    // an unforced `\$d -> ParsecT` CAF and segfaults,
                                    // exactly as `<|>` did.
                                    let is_fmap_like = is_fmap_like_method(method_name);
                                    if is_bind_op {
                                        ctx.push_monad_type(concrete_ty.clone());
                                    }
                                    let mut result = method_expr;
                                    for arg in &collected_args {
                                        let arg_core = if operands_are_monadic {
                                            lower_monad_operand(ctx, arg, &concrete_ty, span)?
                                        } else {
                                            lower_expr(ctx, arg)?
                                        };
                                        let arg_core = if const_rewrite {
                                            // `<$`'s value operand becomes fmap's
                                            // function operand: \_ -> x
                                            let ignored = ctx.fresh_var("_const", Ty::Error, span);
                                            core::Expr::Lam(ignored, Box::new(arg_core), span)
                                        } else {
                                            arg_core
                                        };
                                        result = core::Expr::App(
                                            Box::new(result),
                                            Box::new(arg_core),
                                            span,
                                        );
                                    }
                                    let x_core = if operands_are_monadic || is_fmap_like {
                                        lower_monad_operand(ctx, x, &concrete_ty, span)?
                                    } else {
                                        lower_expr(ctx, x)?
                                    };
                                    if is_bind_op {
                                        ctx.pop_monad_type();
                                    }
                                    return Ok(core::Expr::App(
                                        Box::new(result),
                                        Box::new(x_core),
                                        span,
                                    ));
                                }
                                // Fallback: try applied type for parameterized instances
                                let applied = try_infer_applied_type(ctx, x).or_else(|| {
                                    collected_args
                                        .iter()
                                        .find_map(|arg| try_infer_applied_type(ctx, arg))
                                });
                                if let Some(applied_ty) = applied {
                                    if !(is_monad_family
                                        && !is_user
                                        && LowerContext::is_builtin_monad_type(&applied_ty))
                                    {
                                        if let Some(method_expr) = ctx
                                            .resolve_method_at_concrete_type(
                                                method_name,
                                                class_name,
                                                &applied_ty,
                                                span,
                                            )
                                        {
                                            // Push monad context for applied type too
                                            let is_bind_op = method_name.as_str() == ">>="
                                                || method_name.as_str() == ">>";
                                            if is_bind_op {
                                                ctx.push_monad_type(applied_ty.clone());
                                            }
                                            let mut result = method_expr;
                                            for arg in &collected_args {
                                                let arg_core = lower_expr(ctx, arg)?;
                                                result = core::Expr::App(
                                                    Box::new(result),
                                                    Box::new(arg_core),
                                                    span,
                                                );
                                            }
                                            let x_core = lower_expr(ctx, x)?;
                                            if is_bind_op {
                                                ctx.pop_monad_type();
                                            }
                                            return Ok(core::Expr::App(
                                                Box::new(result),
                                                Box::new(x_core),
                                                span,
                                            ));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Case 3a': a monad-family method at a still-POLYMORPHIC monad,
            // with a user-class dictionary IN SCOPE whose class lists the
            // method's class as a SUPERCLASS — pandoc's readMarkdown do-block
            // binds at generic `m` with only `$dPandocMonad` available, and
            // `Monad` is a direct superclass of `PandocMonad`. Select the
            // method from the dictionary's superclass slot; operands lower
            // plainly (no concrete type to dict them at). Without this the
            // bind fails to lower and the enclosing case collapses into an
            // unconditional non-exhaustive throw. Guard on the occurrence
            // type staying unresolved so concrete binds (IO inside the same
            // constrained function) keep their fast paths.
            // Inside the operands of a superclass-dispatched bind (flag set
            // below), `return`/`pure` must come from the SAME dictionary —
            // otherwise they lower as identity and the continuation yields a
            // raw value where an action is expected. Scoped to that dynamic
            // extent only: a global mapping mis-selected from parsec's
            // `Stream` dicts (whose superclasses also carry Monad) and broke
            // every combinator probe.
            if ctx.superclass_bind_depth() > 0 && matches!(method_name.as_str(), "return" | "pure")
            {
                if let Some(method_expr) = ctx.select_method_via_superclass(
                    Symbol::intern("Applicative"),
                    Symbol::intern("pure"),
                    span,
                ) {
                    let mut result = method_expr;
                    for arg in &collected_args {
                        let arg_core = lower_expr(ctx, arg)?;
                        result = core::Expr::App(Box::new(result), Box::new(arg_core), span);
                    }
                    let x_core = lower_expr(ctx, x)?;
                    return Ok(core::Expr::App(Box::new(result), Box::new(x_core), span));
                }
            }
            if let Some(class_name) = ctx.class_method_of_def(head_def_ref.def_id, method_name) {
                if ctx.is_monad_family_class(class_name)
                    && (ctx.lookup_dict(class_name).is_none()
                        || !in_scope_dict_matches(ctx, class_name, span))
                {
                    let occ_unresolved = ctx.resolved_expr_ty_opt(span).is_none_or(|t| {
                        let mut h = &t;
                        while let Ty::App(f, _) = h {
                            h = f;
                        }
                        !matches!(h, Ty::Con(_))
                    });
                    if occ_unresolved {
                        if let Some(method_expr) =
                            ctx.select_method_via_superclass(class_name, method_name, span)
                        {
                            // While lowering this bind's operands, nested
                            // `return`/`pure` at the same generic monad must
                            // select from the same dictionary (see the
                            // return/pure hook above).
                            ctx.enter_superclass_bind();
                            let mut lowered = Vec::with_capacity(collected_args.len() + 1);
                            for arg in &collected_args {
                                lowered.push(lower_expr(ctx, arg));
                            }
                            let x_res = lower_expr(ctx, x);
                            ctx.exit_superclass_bind();
                            let mut result = method_expr;
                            for arg_core in lowered {
                                result =
                                    core::Expr::App(Box::new(result), Box::new(arg_core?), span);
                            }
                            return Ok(core::Expr::App(Box::new(result), Box::new(x_res?), span));
                        }
                    }
                }
            }

            // A user class's method whose dictionary is a superclass field of
            // the one in scope (`adjust p f` under `Poly p`, with `class
            // Commit p => Poly p`): selected from it. Case 3b passed the
            // dictionary to the bare method as an ordinary argument.
            if let Some(class_name) = ctx.class_method_of_def(head_def_ref.def_id, method_name) {
                if ctx.is_user_class(class_name) {
                    let method = ctx
                        .class_params_from_occurrence_any(
                            class_name,
                            head_def_ref.def_id,
                            head_def_ref.span,
                        )
                        .and_then(|want| {
                            method_from_resolved_dict(
                                ctx,
                                class_name,
                                method_name,
                                &want,
                                head_def_ref.span,
                            )
                        });
                    if let Some(mut result) = method {
                        for arg in collected_args.iter().copied().chain([x]) {
                            let arg_core = lower_expr(ctx, arg)?;
                            result = core::Expr::App(Box::new(result), Box::new(arg_core), span);
                        }
                        return Ok(result);
                    }
                }
            }

            // Case 3b: Head is a constrained function with unresolved type-variable constraints
            if let Some(scheme) = ctx.lookup_scheme(head_def_ref.def_id) {
                // Any constraint the callee takes as a dictionary, not just a
                // user class: a `Monad m =>` callee's arguments were otherwise
                // lowered plainly, so a continuation that needs its OWN monad
                // dictionary reached it bare (see `is_constrained_fn_value`).
                let has_unresolved = scheme.constraints.iter().any(|c| {
                    ctx.constraint_is_dict_passed(c) && c.args.iter().any(has_type_variables)
                });
                if has_unresolved {
                    // Clone the constraint list before any mutable ctx call so the
                    // immutable `scheme` borrow is released (its last use is here).
                    let constraints = scheme.constraints.clone();
                    // Preferred path: resolve one dictionary per user constraint
                    // by matching the callee's parameter types against ALL
                    // argument types (and completing functional-dependency
                    // params). This handles multi-parameter classes such as
                    // `Stream s t | s -> t`, which the single-type fallback
                    // below builds as a malformed one-arg constraint that never
                    // resolves — leaving the dictionary silently omitted and
                    // every subsequent argument shifted by one.
                    let mut all_args: Vec<&hir::Expr> = collected_args.clone();
                    all_args.push(x);
                    // Only for constrained *functions*, not class methods. A
                    // method whose instance cannot be resolved at a concrete
                    // type here — e.g. a superclass method applied to polymorphic
                    // arguments inside another constrained function — must fall
                    // through to method dispatch, not have its dictionary passed
                    // as an ordinary argument (`myEqual dict x y`), a form
                    // codegen does not lower and stubs at runtime.
                    if ctx.is_class_method(var.name).is_none() {
                        if let Some(dicts) =
                            resolve_constrained_fn_dicts(ctx, head_def_ref, &all_args, span)
                        {
                            // Instantiated parameter types, so a constrained
                            // *value* argument (a parser with its own `Stream`
                            // constraint, passed to `parse`) gets its dictionary
                            // applied at the concrete type — not just the callee.
                            let param_info =
                                callee_param_tys_and_subst(ctx, head_def_ref, &all_args);
                            let head = at_occurrence_ty(ctx, &var, head_def_ref.span);
                            let mut result = core::Expr::Var(head, head_def_ref.span);
                            for dict in dicts {
                                result = core::Expr::App(Box::new(result), Box::new(dict), span);
                            }
                            for (i, arg) in all_args.iter().enumerate() {
                                let expected = param_info
                                    .as_ref()
                                    .and_then(|(ptys, sub)| ptys.get(i).map(|p| sub.apply(p)));
                                let arg_core = lower_value_arg(ctx, arg, expected.as_ref())?;
                                result =
                                    core::Expr::App(Box::new(result), Box::new(arg_core), span);
                            }
                            return Ok(result);
                        }
                    }

                    // Try to infer concrete type from x or collected args
                    let inferred = try_infer_arg_type(ctx, x).or_else(|| {
                        collected_args
                            .iter()
                            .find_map(|arg| try_infer_arg_type(ctx, arg))
                    });
                    if let Some(concrete_ty) = inferred {
                        // Build from the head var (not lowered f, to avoid double resolution)
                        let head = at_occurrence_ty(ctx, &var, head_def_ref.span);
                        let mut result = core::Expr::Var(head, head_def_ref.span);

                        // Instantiate the callee's DECLARED constraints through its
                        // own parameter types. The guess below — "whichever argument
                        // first yields a type" — is only right when the class
                        // parameter happens to be that argument: `setMeta :: (HasMeta
                        // a, ToMetaValue b) => Text -> b -> a -> a` guessed `[Char]`
                        // from the Text, and `withQuoteContext :: HasQuoteContext st m
                        // => QuoteContext -> …` guessed `QuoteContext`, neither of
                        // which is the class parameter. It also flattened every
                        // multi-parameter class to one argument, which no instance
                        // head can match.
                        let declared_subst =
                            callee_param_tys_and_subst(ctx, head_def_ref, &all_args)
                                .map(|(_, sub)| sub);

                        for constraint in &constraints {
                            if ctx.is_user_class(constraint.class)
                                && constraint.args.iter().any(has_type_variables)
                            {
                                // Try the substituted form first, then the guess. This
                                // is strictly additive: a call site the guess already
                                // resolved keeps resolving, so no argument list that
                                // used to be well-formed can start shifting. (The
                                // guess is still wrong wherever the class parameter is
                                // genuinely polymorphic — `addMeta field val = modify
                                // (setMeta field val)` resolves `ToMetaValue` at the
                                // caller's `Text` — but replacing a wrong dictionary
                                // with a missing one trades a wrong answer for a
                                // crash, which is not an improvement.)
                                let instantiated = declared_subst.as_ref().and_then(|sub| {
                                    let args: Vec<Ty> =
                                        constraint.args.iter().map(|a| sub.apply(a)).collect();
                                    args.iter().any(|a| !has_type_variables(a)).then(|| {
                                        Constraint::new_multi(
                                            constraint.class,
                                            args,
                                            constraint.span,
                                        )
                                    })
                                });
                                let guessed = Constraint::new(
                                    constraint.class,
                                    concrete_ty.clone(),
                                    constraint.span,
                                );
                                let resolved = instantiated
                                    .and_then(|c| ctx.resolve_dictionary(&c, span))
                                    .or_else(|| ctx.resolve_dictionary(&guessed, span));
                                if let Some(dict_expr) = resolved {
                                    result = core::Expr::App(
                                        Box::new(result),
                                        Box::new(dict_expr),
                                        span,
                                    );
                                } else {
                                    // The callee's lambda has a dict parameter for
                                    // this constraint; omitting the argument shifts
                                    // every later argument one slot at runtime.
                                    // Name the callee and its byte range: the
                                    // bare class name gives no way to find which
                                    // of a module's call sites is at fault, and
                                    // these warnings are the main signal for
                                    // argument-shift miscompiles.
                                    eprintln!(
                                        "warning: dictionary for `{}` could not be resolved at call site of `{}` ({}..{}); argument slots may shift",
                                        constraint.class.as_str(),
                                        var.name.as_str(),
                                        span.lo.as_u32(),
                                        span.hi.as_u32()
                                    );
                                }
                            }
                        }

                        // Apply collected args, then x
                        for arg in &collected_args {
                            let arg_core = lower_expr(ctx, arg)?;
                            result = core::Expr::App(Box::new(result), Box::new(arg_core), span);
                        }
                        let x_core = lower_expr(ctx, x)?;
                        return Ok(core::Expr::App(Box::new(result), Box::new(x_core), span));
                    }
                }
            }
        }
    }

    // For existential constructors, insert dictionary arguments.
    // When a constructor like `MkDesc Foo` has existential constraints
    // (e.g., `Describable d`), we need: `MkDesc dict_Describable_Foo Foo`
    if let Expr::Con(def_ref) = f {
        let con = lower_con_with_dicts(ctx, def_ref, Some(x))?;
        let x_core = lower_expr(ctx, x)?;
        return Ok(core::Expr::App(Box::new(con), Box::new(x_core), span));
    }

    // Default: lower f and x normally
    let f_core = lower_expr(ctx, f)?;
    let x_core = lower_expr(ctx, x)?;
    Ok(core::Expr::App(Box::new(f_core), Box::new(x_core), span))
}

/// Bind the type variables of `pat` to the parts of `ty` at the same
/// positions, where the two have the same shape; parts that differ are
/// skipped rather than failing the match (the field's monad still a variable
/// at the construction, `Boom -> m x` against `e -> IO a`, says nothing about
/// `e`). The first binding of a variable wins.
pub(crate) fn bind_type_vars(pat: &Ty, ty: &Ty, binds: &mut rustc_hash::FxHashMap<u32, Ty>) {
    match (pat, ty) {
        (Ty::Var(v), _) => {
            binds.entry(v.id).or_insert_with(|| ty.clone());
        }
        (Ty::App(f1, a1), Ty::App(f2, a2)) | (Ty::Fun(f1, a1), Ty::Fun(f2, a2)) => {
            bind_type_vars(f1, f2, binds);
            bind_type_vars(a1, a2, binds);
        }
        (Ty::List(a), Ty::List(b)) => bind_type_vars(a, b, binds),
        (Ty::Tuple(xs), Ty::Tuple(ys)) if xs.len() == ys.len() => {
            for (x, y) in xs.iter().zip(ys) {
                bind_type_vars(x, y, binds);
            }
        }
        _ => {}
    }
}

/// A constructor with the dictionaries an existential one stores applied to
/// it, whether it is then applied to its fields, partially (`zipWith P xs`)
/// or not at all (`map MkShowable`).
fn lower_con_with_dicts(
    ctx: &mut LowerContext,
    def_ref: &DefRef,
    first_field: Option<&hir::Expr>,
) -> LowerResult<core::Expr> {
    let mut con = lower_con(ctx, def_ref)?;
    let Some(info) = ctx
        .lookup_constructor(def_ref.def_id)
        .filter(|info| info.existential_dict_count > 0)
        .cloned()
    else {
        return Ok(con);
    };
    for dict in existential_dicts_at(ctx, def_ref, &info, first_field) {
        con = core::Expr::App(Box::new(con), Box::new(dict), def_ref.span);
    }
    Ok(con)
}

/// The dictionaries an existential constructor takes at this occurrence, one
/// per constraint of its context that is stored.
///
/// The types come from matching the declared field types against the
/// occurrence's: `Handler (\(Boom s) -> …)` is `Exception Boom`, which the
/// field's own type (`Boom -> IO a`) does not say. A dictionary that cannot be
/// found is a reference code generation reports as unsupported: leaving it out
/// would shift every field by one.
fn existential_dicts_at(
    ctx: &mut LowerContext,
    def_ref: &DefRef,
    info: &crate::context::ConstructorInfo,
    first_field: Option<&hir::Expr>,
) -> Vec<core::Expr> {
    let span = def_ref.span;
    let binds = crate::existential::field_bindings(ctx, def_ref, info).unwrap_or_default();
    let mut dicts = Vec::with_capacity(info.existential_context.len());
    for c in &info.existential_context {
        let args: Vec<Ty> = c
            .args
            .iter()
            .map(|a| ctx.to_signature_vars_pub(&crate::substitute(a, &binds)))
            .collect();
        let at_occurrence = Constraint::new_multi(c.class, args.clone(), span);
        let dict = ctx.resolve_dictionary(&at_occurrence, span).or_else(|| {
            let ty = try_infer_arg_type(ctx, first_field?)?;
            ctx.resolve_dictionary(&Constraint::new(c.class, ty, span), span)
        });
        dicts.push(dict.unwrap_or_else(|| {
            let wanted: Vec<String> = args.iter().map(ToString::to_string).collect();
            let name = format!("{} dictionary for {}", c.class.as_str(), wanted.join(" "));
            core::Expr::Var(
                Var {
                    name: Symbol::intern(&name),
                    id: VarId::new(0),
                    ty: Ty::Error,
                    checked_ty: Ty::Error,
                },
                span,
            )
        }));
    }
    dicts
}

/// `f @T1 @T2 …` where `f`'s constraints mention a type variable its type
/// does not (`seedSize :: forall g. SeedGen g => Int`, AllowAmbiguousTypes):
/// only the type arguments say which dictionaries it takes, so they are
/// resolved here, the scheme's variables bound in order. Without this,
/// `size @A` had no dictionary to pass. `None` for any other application.
fn lower_ambiguous_type_app(
    ctx: &mut LowerContext,
    expr: &hir::Expr,
    ty: &Ty,
    span: Span,
) -> Option<core::Expr> {
    let mut tys = vec![ty.clone()];
    let mut head = expr;
    while let Expr::TypeApp(inner, t, _) = head {
        tys.push(t.clone());
        head = inner.as_ref();
    }
    tys.reverse();
    let Expr::Var(def_ref) = head else {
        return None;
    };
    let name = ctx.lookup_var(def_ref.def_id)?.name;
    if ctx.class_method_of_def(def_ref.def_id, name).is_some()
        || imported_method_name(ctx, def_ref.def_id, name).is_some()
    {
        return None;
    }
    let scheme = ctx.lookup_scheme(def_ref.def_id)?.clone();
    let constraints: Vec<Constraint> = scheme
        .constraints
        .iter()
        .filter(|c| ctx.constraint_is_dict_passed(c))
        .cloned()
        .collect();
    if constraints.is_empty() || tys.len() > scheme.vars.len() {
        return None;
    }
    // Only a variable the type does not mention makes the application
    // decisive; the other call paths read the rest from the occurrence.
    let in_type = scheme.ty.free_vars();
    let ambiguous = constraints.iter().any(|c| {
        c.args
            .iter()
            .any(|a| a.free_vars().iter().any(|v| !in_type.contains(v)))
    });
    if !ambiguous {
        return None;
    }
    let mut subst = bhc_types::Subst::new();
    for (v, t) in scheme.vars.iter().zip(&tys) {
        subst.insert(v, ctx.expand_type_aliases(t));
    }
    let mut dicts = Vec::with_capacity(constraints.len());
    for c in &constraints {
        let args: Vec<Ty> = c.args.iter().map(|a| subst.apply(a)).collect();
        if args
            .iter()
            .any(|a| a.free_vars().iter().any(|v| scheme.vars.contains(v)))
        {
            return None;
        }
        let args: Vec<Ty> = args.iter().map(|a| ctx.to_signature_vars_pub(a)).collect();
        let constraint = Constraint::new_multi(c.class, args, span);
        dicts.push(ctx.resolve_dictionary(&constraint, span)?);
    }
    let var = ctx.lookup_var(def_ref.def_id)?.clone();
    let mut out = core::Expr::Var(var, def_ref.span);
    for d in dicts {
        out = core::Expr::App(Box::new(out), Box::new(d), span);
    }
    Some(out)
}

/// Lower a type application expression.
///
/// Type applications like `f @Int` are used to instantiate polymorphic functions
/// at specific types. For class methods, this is the key mechanism for resolving
/// which instance to use at a monomorphic call site.
///
/// For example, `(+) @Int` should resolve to the `(+)` method from the `Num Int` instance.
fn lower_type_app(
    ctx: &mut LowerContext,
    expr: &hir::Expr,
    ty: &Ty,
    span: Span,
) -> LowerResult<core::Expr> {
    // A wildcard anywhere in `f @_ @Int` leaves that parameter to inference,
    // and the remaining arguments would read as the wrong positions: lower
    // `f` alone and let the inferred types say what it is used at.
    let mut head = expr;
    let mut has_wildcard = matches!(ty, Ty::Error);
    while let Expr::TypeApp(inner, t, _) = head {
        has_wildcard |= matches!(t, Ty::Error);
        head = inner.as_ref();
    }
    if has_wildcard {
        return lower_expr(ctx, head);
    }
    if let Some(e) = lower_ambiguous_type_app(ctx, expr, ty, span) {
        return Ok(e);
    }
    // Check if this is a type application to a class method
    if let Expr::Var(def_ref) = expr {
        if let Some(var) = ctx.lookup_var(def_ref.def_id) {
            let method_name = imported_method_name(ctx, def_ref.def_id, var.name)
                .unwrap_or_else(|| canonical_functor_method(var.name));

            // Check if this is a class method that needs dictionary resolution.
            // Applies to user-defined classes and monad-family classes at non-builtin types.
            if let Some(class_name) = ctx.class_method_of_def(def_ref.def_id, method_name) {
                let is_user = ctx.is_user_class(class_name);
                let is_monad_family = ctx.is_monad_family_class(class_name);
                if is_user || (is_monad_family && !LowerContext::is_builtin_monad_type(ty)) {
                    if let Some(method_expr) =
                        ctx.resolve_method_at_concrete_type(method_name, class_name, ty, span)
                    {
                        return Ok(method_expr);
                    }
                }
                // Fall through to regular handling if resolution fails
            }
        }
    }

    // Regular type application handling
    let expr_core = lower_expr(ctx, expr)?;
    Ok(core::Expr::TyApp(Box::new(expr_core), ty.clone(), span))
}

/// Lower a constructor reference to Core.
fn lower_con(ctx: &mut LowerContext, def_ref: &DefRef) -> LowerResult<core::Expr> {
    // Constructors are represented as variables in Core
    // (they get special treatment during optimization)
    if let Some(var) = ctx.lookup_var(def_ref.def_id) {
        let mut var = var.clone();
        // Codegen finds a constructor by NAME. When two known constructors
        // share this one's name (`Block`'s `Table` and the HTML writer's
        // `Ann.Table`), spell it `Type::Con#arity`, which codegen also
        // registers.
        let found = ctx
            .lookup_constructor_or_by_name(def_ref.def_id)
            .map(|info| (info.name, info.type_name, info.arity));
        if let Some((con_name, type_name, arity)) = found {
            if ctx.constructor_name_is_ambiguous(con_name) {
                let type_name = type_name.as_str();
                let type_name = type_name.rsplit('.').next().unwrap_or(type_name);
                var.name =
                    Symbol::intern(&format!("{}::{}#{}", type_name, con_name.as_str(), arity));
            }
        }
        Ok(core::Expr::Var(var, def_ref.span))
    } else {
        let placeholder = Var {
            name: Symbol::intern("Con"),
            id: VarId::new(def_ref.def_id.index()),
            ty: Ty::Error,
            checked_ty: Ty::Error,
        };
        Ok(core::Expr::Var(placeholder, def_ref.span))
    }
}

/// Lower a lambda expression to Core.
///
/// HIR lambdas can have multiple patterns: `\x y -> body`
/// Core lambdas take a single variable, so we need to:
/// 1. Create nested lambdas for each argument
/// 2. Compile patterns into case expressions
fn lower_lambda(
    ctx: &mut LowerContext,
    pats: &[hir::Pat],
    body: &hir::Expr,
    span: Span,
) -> LowerResult<core::Expr> {
    if pats.is_empty() {
        // No patterns - just lower the body
        return lower_expr(ctx, body);
    }

    // First pass: register all pattern variables so they're available in the body
    // We need to do this before lowering the body because the body may reference them
    let mut pat_vars: Vec<(hir::DefId, Var)> = Vec::new();
    for pat in pats {
        register_pattern_vars(ctx, pat, &mut pat_vars);
    }

    // If a caller said what this lambda's type is — `lower_single_binding`
    // passes the binder's — peel one arrow per parameter and give each binder
    // its type. The registration above happens BEFORE the body is lowered
    // precisely so every occurrence in the body sees the same Var, so retyping
    // here reaches all of them.
    // What is left after these parameters: the expected type of a lambda
    // body that is itself a lambda. `sc d x = …` is `\d -> \x -> …` with one
    // span for both, and the inner lambda, looking its type up by that span,
    // took the whole `Int -> Char -> ShowS` and typed `x` as `Int` (a local
    // `showsPrec d x` then showed a `Char` as its code).
    let mut rest_ty: Option<Ty> = None;
    if let Some(expected) = ctx.expected_ty_opt(span) {
        let mut ty = expected;
        for pat in pats {
            let Ty::Fun(arg_ty, ret_ty) = ty else { break };
            crate::binding::retype_pattern_binders(ctx, pat, arg_ty.as_ref());
            ty = ret_ty.as_ref().clone();
        }
        rest_ty = Some(ty);
    } else if let Some(own) = ctx.resolved_expr_ty_opt(span) {
        // Otherwise the lambda's own inferred type, for the parameters whose
        // type changes their representation: an `Integer` (a boxed bignum) or
        // a `Double`/`Float`. Untyped, `foldl (\a b -> a + b) 0 xs` over
        // `[Integer]` or `[Double]` added them as machine ints (#18, #22).
        // Other parameters stay untyped, as codegen's width inference expects.
        let mut ty = own;
        for pat in pats {
            let Ty::Fun(arg_ty, ret_ty) = ty else { break };
            // A Rational (a boxed pair) too: `filter (> 0)` over
            // `[Rational]` compared addresses (#163).
            let is_ratio = |t: &Ty| match t {
                Ty::Con(c) => c.name.as_str() == "Rational",
                Ty::App(f, _) => matches!(f.as_ref(), Ty::Con(c) if c.name.as_str() == "Ratio"),
                _ => false,
            };
            // A `Word`/`Word64` too: it orders, divides and shows unsigned
            // (`filter (> 10)` over `[Word64]` dropped `maxBound`).
            if matches!(arg_ty.as_ref(), Ty::Con(c)
                if matches!(c.name.as_str(), "Integer" | "Double" | "Float" | "Word" | "Word64"))
                || is_ratio(arg_ty.as_ref())
            {
                crate::binding::retype_pattern_binders(ctx, pat, arg_ty.as_ref());
            }
            ty = ret_ty.as_ref().clone();
        }
    }

    // Now lower the body (pattern vars are registered)
    let inner_lambda_span = match body {
        hir::Expr::Lam(_, _, inner_span) => Some(*inner_span),
        _ => None,
    };
    let saved_inner = match (inner_lambda_span, &rest_ty) {
        (Some(inner_span), Some(rest)) => {
            let saved = ctx.expected_ty_opt(inner_span);
            ctx.record_expected_ty(inner_span, rest.clone());
            Some((inner_span, saved))
        }
        _ => None,
    };
    // A parameter matched against an existential constructor (`\(Handler h)
    // rest -> …`) brings its dictionaries into scope for the body, as a
    // `case` alternative does.
    let pushed = crate::existential::open_scope(ctx, pats, span);
    let body_core = lower_expr(ctx, body);
    if pushed {
        ctx.pop_dict_scope();
    }
    if let Some((inner_span, saved)) = saved_inner {
        match saved {
            Some(t) => ctx.record_expected_ty(inner_span, t),
            None => ctx.forget_expected_ty(inner_span),
        }
    }
    let body_core = body_core?;

    // Every parameter gets its lambda binder first, and the pattern matches
    // go INSIDE all of them: `\(a, b) x -> e` is `\lam x -> case lam of
    // (a, b) -> e`, one two-argument function. Matching between the lambdas
    // (`\lam -> case lam of (a, b) -> \x -> e`) made a one-argument function
    // returning a closure, and a builtin fold that applies its function to
    // both arguments at once (`foldl (\(a, b) x -> …)`) crashed.
    let mut binders: Vec<Var> = Vec::with_capacity(pats.len());
    let mut matches: Vec<(Var, &hir::Pat)> = Vec::new();
    for pat in pats {
        match pat {
            hir::Pat::Var(name, def_id, _) => {
                let var = ctx.lookup_var(*def_id).cloned().unwrap_or_else(|| Var {
                    name: *name,
                    id: ctx.fresh_id(),
                    ty: Ty::Error,
                    checked_ty: Ty::Error,
                });
                binders.push(var);
            }
            hir::Pat::Wild(_) => binders.push(ctx.fresh_var("lam", Ty::Error, span)),
            _ => {
                let arg_var = ctx.fresh_var("lam", Ty::Error, span);
                binders.push(arg_var.clone());
                matches.push((arg_var, pat));
            }
        }
    }

    // Wrap the body in the matches, the first pattern outermost.
    let mut result = body_core;
    for (arg_var, pat) in matches.into_iter().rev() {
        let alt = lower_pat_to_alt(ctx, pat, result, span)?;
        let default_alt = Alt {
            con: AltCon::Default,
            binders: vec![],
            rhs: make_pattern_error(span),
        };
        result = core::Expr::Case(
            Box::new(core::Expr::Var(arg_var, span)),
            vec![alt, default_alt],
            Ty::Error,
            span,
        );
    }
    for var in binders.into_iter().rev() {
        result = core::Expr::Lam(var, Box::new(result), span);
    }

    Ok(result)
}

/// Register all variables bound by a pattern into the context.
fn register_pattern_vars(
    ctx: &mut LowerContext,
    pat: &hir::Pat,
    vars: &mut Vec<(hir::DefId, Var)>,
) {
    match pat {
        hir::Pat::Var(name, def_id, _) => {
            let var = Var {
                name: *name,
                id: VarId::new(def_id.index()),
                ty: Ty::Error,
                checked_ty: Ty::Error,
            };
            ctx.register_var(*def_id, var.clone());
            vars.push((*def_id, var));
        }
        hir::Pat::As(name, def_id, inner, _) => {
            let var = Var {
                name: *name,
                id: VarId::new(def_id.index()),
                ty: Ty::Error,
                checked_ty: Ty::Error,
            };
            ctx.register_var(*def_id, var.clone());
            vars.push((*def_id, var));
            register_pattern_vars(ctx, inner, vars);
        }
        hir::Pat::Con(_, sub_pats, _) => {
            for sub in sub_pats {
                register_pattern_vars(ctx, sub, vars);
            }
        }
        hir::Pat::RecordCon(_, field_pats, _) => {
            for fp in field_pats {
                register_pattern_vars(ctx, &fp.pat, vars);
            }
        }
        hir::Pat::Or(left, right, _) => {
            register_pattern_vars(ctx, left, vars);
            register_pattern_vars(ctx, right, vars);
        }
        hir::Pat::Ann(inner, _, _) | hir::Pat::View(_, inner, _) => {
            register_pattern_vars(ctx, inner, vars);
        }
        hir::Pat::Wild(_) | hir::Pat::Lit(_, _) | hir::Pat::Error(_) => {}
    }
}

/// Lower a let expression to Core.
fn lower_let(
    ctx: &mut LowerContext,
    bindings: &[hir::Binding],
    body: &hir::Expr,
    span: Span,
) -> LowerResult<core::Expr> {
    use crate::binding::preregister_bindings;

    // First, pre-register all binding variables so they're available
    // when lowering the body (and for recursive references in RHSes)
    let vars = preregister_bindings(ctx, bindings)?;

    // A local function with its own constraint (`where sh :: Show b => b ->
    // String`) takes its own dictionaries (see `local_dict_constraints`):
    // its signature is its scheme, so the body's calls (`sh True`) — and its
    // own recursive ones — apply them. Without it every use reached the
    // ENCLOSING function's dictionary, and `sh True` showed a Bool with an
    // Int's `show`.
    for binding in bindings {
        if let (hir::Pat::Var(_, def_id, _), Some(sig)) = (&binding.pat, &binding.sig) {
            if !local_dict_constraints(ctx, binding).is_empty() {
                ctx.insert_local_scheme(*def_id, sig.clone());
            }
        }
    }

    // Hand each binder's type down to its right-hand side, so a `let`-bound
    // FUNCTION can type its parameters from it (see `lower_lambda`). A local
    // binding has no entry in the scheme table — that is filled for top-level
    // definitions only — so without this its parameters stay `Ty::Error`
    // however it is annotated, and `let d x y = sqrt (x*x + y*y) :: Double`
    // multiplies two boxed doubles on the INTEGER path and prints 0.0 where the
    // same definition at top level is correct.
    for (binding, var) in bindings.iter().zip(&vars) {
        if !matches!(var.ty, Ty::Error) {
            ctx.record_expected_ty(binding.rhs.span(), var.ty.clone());
        }
    }

    // Now lower the body - it can reference the bound variables
    let body_core = lower_expr(ctx, body)?;

    // Check if we have pattern bindings that need case expressions
    // For simple `let x = e in body`, we just create a let binding.
    // For pattern bindings like `let (x, y) = e in body`, we generate
    // `case e of (x, y) -> body` instead.
    lower_let_bindings(ctx, bindings, body_core, span)
}

/// Lower let bindings, handling pattern bindings with case expressions.
/// Collect `(name, def_id, span)` for every binder in a pattern.
fn pattern_binders(pat: &hir::Pat, out: &mut Vec<(Symbol, DefId, Span)>) {
    match pat {
        hir::Pat::Wild(_) | hir::Pat::Lit(_, _) | hir::Pat::Error(_) => {}
        hir::Pat::Var(name, def_id, span) => out.push((*name, *def_id, *span)),
        hir::Pat::Con(_, pats, _) => {
            for p in pats {
                pattern_binders(p, out);
            }
        }
        hir::Pat::RecordCon(_, field_pats, _) => {
            for fp in field_pats {
                pattern_binders(&fp.pat, out);
            }
        }
        hir::Pat::As(name, def_id, inner, span) => {
            out.push((*name, *def_id, *span));
            pattern_binders(inner, out);
        }
        hir::Pat::Or(l, r, _) => {
            pattern_binders(l, out);
            pattern_binders(r, out);
        }
        hir::Pat::Ann(inner, _, _) | hir::Pat::View(_, inner, _) => pattern_binders(inner, out),
    }
}

/// Copy `pat` with every binder given a fresh DefId (and Core var), recording
/// old -> new in `renamed`.
fn freshen_pat_binders(
    ctx: &mut LowerContext,
    pat: &hir::Pat,
    renamed: &mut rustc_hash::FxHashMap<DefId, DefId>,
) -> hir::Pat {
    let mut fresh = |ctx: &mut LowerContext, name: Symbol, old: DefId| {
        let v = ctx.named_var(name, Ty::Error);
        let new = DefId::new(1_600_000 + v.id.index());
        ctx.register_var(new, v);
        renamed.insert(old, new);
        new
    };
    match pat {
        hir::Pat::Var(name, def_id, span) => {
            hir::Pat::Var(*name, fresh(ctx, *name, *def_id), *span)
        }
        hir::Pat::As(name, def_id, inner, span) => {
            let new = fresh(ctx, *name, *def_id);
            hir::Pat::As(
                *name,
                new,
                Box::new(freshen_pat_binders(ctx, inner, renamed)),
                *span,
            )
        }
        hir::Pat::Con(r, pats, span) => hir::Pat::Con(
            *r,
            pats.iter()
                .map(|p| freshen_pat_binders(ctx, p, renamed))
                .collect(),
            *span,
        ),
        hir::Pat::RecordCon(r, fps, span) => hir::Pat::RecordCon(
            *r,
            fps.iter()
                .map(|fp| {
                    let mut fp = fp.clone();
                    fp.pat = freshen_pat_binders(ctx, &fp.pat, renamed);
                    fp
                })
                .collect(),
            *span,
        ),
        hir::Pat::Or(l, r, span) => hir::Pat::Or(
            Box::new(freshen_pat_binders(ctx, l, renamed)),
            Box::new(freshen_pat_binders(ctx, r, renamed)),
            *span,
        ),
        hir::Pat::Ann(inner, ty, span) => hir::Pat::Ann(
            Box::new(freshen_pat_binders(ctx, inner, renamed)),
            ty.clone(),
            *span,
        ),
        hir::Pat::View(e, inner, span) => hir::Pat::View(
            e.clone(),
            Box::new(freshen_pat_binders(ctx, inner, renamed)),
            *span,
        ),
        other => other.clone(),
    }
}

/// Desugar a mixed let/where group: every non-Var pattern binding becomes a
/// fresh whole-value Var binding plus one Var binding per pattern binder that
/// cases on the whole value (see `lower_let_bindings`).
fn desugar_pattern_bindings(
    ctx: &mut LowerContext,
    bindings: &[hir::Binding],
) -> Vec<hir::Binding> {
    let mut out = Vec::with_capacity(bindings.len() * 2);
    for b in bindings {
        if matches!(b.pat, hir::Pat::Var(..)) {
            out.push(b.clone());
            continue;
        }
        if b.pat.bound_vars().is_empty() {
            continue;
        }
        let pb = ctx.fresh_var("$pb", Ty::Error, b.span);
        // Synthetic DefId range distinct from HIR ids and the 800k/900k
        // interface-synthesis ranges.
        let pb_def = DefId::new(1_600_000 + pb.id.index());
        ctx.register_var(pb_def, pb.clone());
        out.push(hir::Binding {
            pat: hir::Pat::Var(pb.name, pb_def, b.span),
            sig: b.sig.clone(),
            rhs: b.rhs.clone(),
            span: b.span,
        });
        let mut binders = Vec::new();
        pattern_binders(&b.pat, &mut binders);
        for (name, def_id, bspan) in binders {
            // Each selector's case pattern gets FRESH binder ids. Reusing the
            // pattern as written bound `ident` twice under one VarId (`let
            // ident = case pb of (ident, cls, kvs) -> ident`); the defining
            // module tolerated the shadowing, but the monomorphizer renames
            // binders by id when it clones a body into a caller, the two
            // renames collided, and the outer `ident` came out unbound — a
            // "not implemented" stub in every specialized pandoc HTML writer.
            let mut renamed: rustc_hash::FxHashMap<DefId, DefId> = rustc_hash::FxHashMap::default();
            let sel_pat = freshen_pat_binders(ctx, &b.pat, &mut renamed);
            let sel_def = renamed.get(&def_id).copied().unwrap_or(def_id);
            let selector = hir::Expr::Case(
                Box::new(hir::Expr::Var(hir::DefRef {
                    def_id: pb_def,
                    span: b.span,
                })),
                vec![hir::CaseAlt {
                    pat: sel_pat,
                    guards: Vec::new(),
                    rhs: hir::Expr::Var(hir::DefRef {
                        def_id: sel_def,
                        span: bspan,
                    }),
                    span: b.span,
                }],
                b.span,
            );
            out.push(hir::Binding {
                pat: hir::Pat::Var(name, def_id, bspan),
                sig: None,
                rhs: selector,
                span: b.span,
            });
        }
    }
    out
}

fn lower_let_bindings(
    ctx: &mut LowerContext,
    bindings: &[hir::Binding],
    body: core::Expr,
    span: Span,
) -> LowerResult<core::Expr> {
    use crate::binding::collect_free_vars;

    // Haskell `let`/`where` groups are mutually recursive. When the group is
    // entirely simple variable bindings, a binding may reference a SIBLING
    // defined later in the group — e.g. parsec's `tokens` has
    // `walk [] rs = ok rs` with `ok` bound *after* `walk`. The naive
    // per-binding nesting below binds each on its own, placing an earlier
    // binding OUTSIDE a later one it references, so the forward reference is
    // out of scope and codegen emits `stub: ok not implemented`.
    //
    // The fix is dependency analysis: split the group into strongly-connected
    // components and emit each SCC in topological order, with a component's
    // dependencies bound OUTER (so they are in scope for its RHSes). A
    // singleton SCC with no self-edge is a `NonRec`; a self-recursive singleton
    // or a genuine mutual cycle is a `Bind::Rec`. This keeps mutually-recursive
    // groups to true cycles only (codegen mislowers a multi-binding `Rec` whose
    // members capture outer variables), so a DAG like `walk -> ok` becomes
    // `let ok = .. in letrec walk = .. in body` — exactly the working shape.
    //
    // PATTERN bindings in the group (`(th', tb') = case … of …` alongside
    // recursive local functions — pandoc's `toLegacyTable`) previously forced
    // the whole group onto the naive nesting fallback, where forward
    // references to later siblings stub. Desugar each pattern binding into a
    // fresh whole-value binding (`$pb = rhs`) plus one Var binding per binder
    // (`th' = case $pb of (a, _) -> a`), turning the group all-Var so the
    // same SCC machinery applies.
    let desugared_storage: Vec<hir::Binding>;
    //
    // A pattern binding on its own goes the same way: its match waits until
    // one of its variables is used, and its right-hand side may mention them
    // (`let (c, d) = f (b, d) in c`, the `loop` of functions). One that binds
    // nothing is never matched at all.
    let bindings: &[hir::Binding] = if bindings.iter().any(|b| !matches!(b.pat, hir::Pat::Var(..)))
    {
        desugared_storage = desugar_pattern_bindings(ctx, bindings);
        &desugared_storage
    } else {
        bindings
    };
    if bindings.len() > 1 && bindings.iter().all(|b| matches!(b.pat, hir::Pat::Var(..))) {
        let names: Vec<Symbol> = bindings
            .iter()
            .filter_map(|b| match &b.pat {
                hir::Pat::Var(name, ..) => Some(*name),
                _ => None,
            })
            .collect();

        // Lower each RHS once and record which siblings it references.
        let mut pairs: Vec<(Var, Box<core::Expr>)> = Vec::with_capacity(bindings.len());
        let mut deps: Vec<Vec<usize>> = Vec::with_capacity(bindings.len());
        for b in bindings {
            let (name, def_id) = match &b.pat {
                hir::Pat::Var(name, def_id, _) => (*name, *def_id),
                _ => unreachable!("guarded by all(Pat::Var)"),
            };
            let rhs = lower_local_binding_rhs(ctx, b, def_id)?;
            let fvs = collect_free_vars(&rhs);
            let d: Vec<usize> = (0..names.len())
                .filter(|&j| fvs.contains(&names[j]))
                .collect();
            deps.push(d);
            let mut var = ctx.lookup_var(def_id).cloned().unwrap_or_else(|| Var {
                name,
                id: ctx.fresh_id(),
                ty: Ty::Error,
                checked_ty: Ty::Error,
            });
            if matches!(var.ty, Ty::Error) {
                if let Some(t) = local_binding_ty(ctx, b, def_id) {
                    var.ty = t;
                }
            }
            pairs.push((var, Box::new(rhs)));
        }

        // Tarjan SCCs of the dependency graph (edge i -> j means binding i
        // references binding j). Output order is reverse-topological: a
        // component is emitted after the components it depends on, so we wrap
        // the body in reverse of that order to bind dependencies outermost.
        let sccs = strongly_connected_components(&deps);

        let mut pairs_opt: Vec<Option<(Var, Box<core::Expr>)>> =
            pairs.into_iter().map(Some).collect();
        let mut result = body;
        for scc in sccs.iter().rev() {
            if scc.len() == 1 {
                let i = scc[0];
                let (var, rhs) = pairs_opt[i].take().expect("each binding used once");
                // Self-recursive singleton -> Rec, otherwise NonRec.
                let bind = if deps[i].contains(&i) {
                    Bind::Rec(vec![(var, rhs)])
                } else {
                    Bind::NonRec(var, rhs)
                };
                result = core::Expr::Let(Box::new(bind), Box::new(result), span);
            } else {
                // Genuine mutual cycle: one recursive group.
                let group: Vec<(Var, Box<core::Expr>)> = scc
                    .iter()
                    .map(|&i| pairs_opt[i].take().expect("each binding used once"))
                    .collect();
                result = core::Expr::Let(Box::new(Bind::Rec(group)), Box::new(result), span);
            }
        }
        return Ok(result);
    }

    // Fallback: original per-binding reverse nesting (handles complex patterns).
    let mut result = body;
    for binding in bindings.iter().rev() {
        result = lower_single_let_binding(ctx, binding, result, span)?;
    }

    Ok(result)
}

/// Tarjan's strongly-connected-components on a dependency graph given as
/// adjacency lists (`adj[i]` lists the nodes `i` points to). Returns the SCCs
/// in reverse-topological order: if component A depends on component B, B
/// appears before A. Each returned inner vec lists a component's node indices.
fn strongly_connected_components(adj: &[Vec<usize>]) -> Vec<Vec<usize>> {
    let n = adj.len();
    let mut index_of: Vec<Option<usize>> = vec![None; n];
    let mut lowlink: Vec<usize> = vec![0; n];
    let mut on_stack: Vec<bool> = vec![false; n];
    let mut stack: Vec<usize> = Vec::new();
    let mut next_index: usize = 0;
    let mut sccs: Vec<Vec<usize>> = Vec::new();

    // Iterative DFS to avoid stack overflow on large groups. Each frame tracks
    // the node and how far through its adjacency list we've progressed.
    for start in 0..n {
        if index_of[start].is_some() {
            continue;
        }
        let mut call_stack: Vec<(usize, usize)> = vec![(start, 0)];
        while let Some(&(v, i)) = call_stack.last() {
            if i == 0 {
                index_of[v] = Some(next_index);
                lowlink[v] = next_index;
                next_index += 1;
                stack.push(v);
                on_stack[v] = true;
            }
            if i < adj[v].len() {
                let w = adj[v][i];
                call_stack.last_mut().unwrap().1 += 1;
                match index_of[w] {
                    None => call_stack.push((w, 0)),
                    Some(w_idx) => {
                        if on_stack[w] {
                            lowlink[v] = lowlink[v].min(w_idx);
                        }
                    }
                }
            } else {
                // Done with v's successors; propagate lowlink to parent.
                if lowlink[v] == index_of[v].unwrap() {
                    let mut component = Vec::new();
                    loop {
                        let w = stack.pop().unwrap();
                        on_stack[w] = false;
                        component.push(w);
                        if w == v {
                            break;
                        }
                    }
                    sccs.push(component);
                }
                call_stack.pop();
                if let Some(&(parent, _)) = call_stack.last() {
                    lowlink[parent] = lowlink[parent].min(lowlink[v]);
                }
            }
        }
    }

    sccs
}

/// The type of a local binding's RIGHT-HAND SIDE, for spreading over a pattern
/// binding's components. See `local_binding_ty`.
pub(crate) fn binding_rhs_ty(ctx: &LowerContext, binding: &hir::Binding) -> Option<Ty> {
    binding
        .sig
        .as_ref()
        .map(|s| s.ty.clone())
        .or_else(|| ctx.resolved_expr_ty_opt(binding.rhs.span()))
        .filter(|t| !matches!(t, Ty::Error))
}

/// The declared or inferred type of a LOCAL binding, for the Core `Var` that
/// binds it.
///
/// A `let`-bound variable used to carry `Ty::Error`, and codegen reads that
/// type to decide what a comparison MEANS: `let nm = takeWhile … in any (\l ->
/// l == nm) names` compared two heap ADDRESSES and was always False, while the
/// same code with `nm` a top-level signed binding worked. Both operands being
/// untyped is what sends `==` down the scalar path.
pub(crate) fn local_binding_ty(
    ctx: &LowerContext,
    binding: &hir::Binding,
    def_id: DefId,
) -> Option<Ty> {
    binding
        .sig
        .as_ref()
        .map(|s| s.ty.clone())
        .or_else(|| ctx.lookup_scheme(def_id).map(|s| s.ty.clone()))
        .or_else(|| ctx.resolved_expr_ty_opt(binding.rhs.span()))
        .filter(|t| !matches!(t, Ty::Error))
}

/// Lower a single let binding.
/// For simple variable patterns, creates a let binding.
/// For complex patterns, creates a case expression.
/// Lower a local (`let`/`where`) binding's right-hand side as a VALUE at the
/// binding's own type.
///
/// Plain `lower_expr` skips dictionary application, so a constrained value
/// bound locally — `let s = anyChar in …`, or parsec's
/// `manyTill p end = scan where scan = …` — stays an undicted closure still
/// awaiting its `Stream` dictionary. Consumers then read that closure's header
/// as the value's own, and every later argument shifts by one. Top-level
/// bindings already get this treatment via `lower_value_def`; local ones did
/// not.
///
/// The type comes from the binding's signature when it has one, otherwise from
/// its recorded scheme or the RHS's resolved occurrence type. With no type
/// available `lower_value_arg` falls back to plain lowering, so this is a
/// superset of the previous behaviour.
fn lower_local_binding_rhs(
    ctx: &mut LowerContext,
    binding: &hir::Binding,
    def_id: DefId,
) -> LowerResult<core::Expr> {
    let mut expected: Option<Ty> = binding
        .sig
        .as_ref()
        .map(|s| s.ty.clone())
        .or_else(|| ctx.lookup_scheme(def_id).map(|s| s.ty.clone()))
        .or_else(|| ctx.resolved_expr_ty_opt(binding.rhs.span()));

    // A local binding's recorded occurrence type usually keeps the monad
    // parameters open — `let s = anyChar` records `ParsecT ?s ?u ?m Char`,
    // because nothing in the binding itself pins them. The ENCLOSING
    // binding's signature does, so match the occurrence against that
    // signature's result and parameter types and substitute what they pin.
    // Without this the constraint stays `Stream ?s ?m Char`, resolves to
    // nothing, and the value is emitted still awaiting its dictionary.
    //
    // Not for a local that takes its own dictionaries: its variables are its
    // own (`twice :: forall t. Num t => t -> t` under `g :: Num a => a -> …`
    // is not at `a`).
    let own_dicts = binding.sig.is_none() && !local_dict_constraints(ctx, binding).is_empty();
    if let Some(ty) = expected.as_mut().filter(|_| !own_dicts) {
        if has_type_variables(ty) {
            if let Some(sig) = ctx.current_binding_sig().cloned() {
                let mut candidates = Vec::new();
                let mut cur = &sig;
                while let Ty::Fun(param, ret) = cur {
                    candidates.push(param.as_ref().clone());
                    cur = ret.as_ref();
                }
                candidates.push(cur.clone());
                for cand in candidates {
                    if !has_type_variables(ty) {
                        break;
                    }
                    let mut subst = bhc_types::Subst::new();
                    match_ty(ty, &cand, &mut subst);
                    *ty = subst.apply(ty);
                }
            }
        }
    }

    // Lower the RHS under the binding's own type, the way `lower_value_def`
    // does for a top-level binding. Occurrences *inside* the RHS (the
    // `anyChar` in `scan = do { x <- anyChar; … }`) repair their own
    // unresolved types against this signature; without it only the enclosing
    // definition's signature is visible and the inner constraint stays open.
    let saved_sig = ctx.set_current_binding_sig(expected.clone());
    // Its own constraints' dictionaries are in scope for the RHS and become
    // its leading parameters, as `lower_value_def` does at top level.
    let constraints = local_dict_constraints(ctx, binding);
    let dict_vars: Vec<Var> = constraints.iter().map(|c| ctx.make_dict_var(c)).collect();
    if !dict_vars.is_empty() {
        ctx.push_dict_scope();
        for (c, d) in constraints.iter().zip(&dict_vars) {
            if c.args.is_empty() {
                ctx.register_dict(c.class, d.clone());
            } else {
                ctx.register_dict_at(c.class, c.args.clone(), d.clone());
            }
        }
    }
    let lowered = lower_value_arg(ctx, &binding.rhs, expected.as_ref());
    if !dict_vars.is_empty() {
        ctx.pop_dict_scope();
    }
    ctx.restore_current_binding_sig(saved_sig);
    let span = binding.span;
    Ok(dict_vars
        .into_iter()
        .rev()
        .fold(lowered?, |body, d| core::Expr::Lam(d, Box::new(body), span)))
}

/// The dictionary-passed constraints a local function binding's own
/// signature declares (`where pw :: Num b => b -> Int -> b`), each a
/// leading dictionary parameter of the binding. Only a variable binding
/// with a signature: an unsigned local is not generalized over a class.
fn local_dict_constraints(
    ctx: &LowerContext,
    binding: &hir::Binding,
) -> Vec<bhc_types::Constraint> {
    match (&binding.pat, &binding.sig) {
        (hir::Pat::Var(..), Some(sig)) => sig
            .constraints
            .iter()
            .filter(|c| ctx.constraint_is_dict_passed(c))
            .cloned()
            .collect(),
        // Without a signature, the scheme the checker recorded for a local
        // function it generalized over a numeric variable (`where twice y =
        // y + y`, `forall t. Num t => t -> t`); see the checker's
        // `abstract_local_num_constraints`.
        (hir::Pat::Var(_, def_id, _), None) if crate::dictionary::num_dicts_enabled() => ctx
            .lookup_scheme(*def_id)
            .map(|s| {
                s.constraints
                    .iter()
                    .filter(|c| ctx.constraint_is_dict_passed(c))
                    .cloned()
                    .collect()
            })
            .unwrap_or_default(),
        _ => Vec::new(),
    }
}

fn lower_single_let_binding(
    ctx: &mut LowerContext,
    binding: &hir::Binding,
    body: core::Expr,
    span: Span,
) -> LowerResult<core::Expr> {
    use crate::binding::collect_free_vars;

    match &binding.pat {
        // Simple variable pattern: let x = e in body
        hir::Pat::Var(name, def_id, _) => {
            let rhs = lower_local_binding_rhs(ctx, binding, *def_id)?;
            let mut var = ctx.lookup_var(*def_id).cloned().unwrap_or_else(|| Var {
                name: *name,
                id: ctx.fresh_id(),
                ty: Ty::Error,
                checked_ty: Ty::Error,
            });
            if matches!(var.ty, Ty::Error) {
                if let Some(t) = local_binding_ty(ctx, binding, *def_id) {
                    var.ty = t;
                }
            }

            // Check if the binding is self-recursive
            let free_vars = collect_free_vars(&rhs);
            let is_recursive = free_vars.contains(name);

            let bind = if is_recursive {
                Bind::Rec(vec![(var, Box::new(rhs))])
            } else {
                Bind::NonRec(var, Box::new(rhs))
            };

            Ok(core::Expr::Let(Box::new(bind), Box::new(body), span))
        }

        // Complex pattern: let pat = e in body -> case e of pat -> body
        _ => {
            let scrutinee = lower_expr(ctx, &binding.rhs)?;
            let alt = lower_pat_to_alt(ctx, &binding.pat, body, span)?;
            Ok(core::Expr::Case(
                Box::new(scrutinee),
                vec![alt],
                Ty::Error,
                span,
            ))
        }
    }
}

/// Lower a case expression to Core.
fn lower_case(
    ctx: &mut LowerContext,
    scrutinee: &hir::Expr,
    alts: &[hir::CaseAlt],
    span: Span,
) -> LowerResult<core::Expr> {
    use crate::pattern::{bind_pattern_vars, lower_pat_to_alt_with_fallthrough};

    let scrutinee_core = lower_expr(ctx, scrutinee)?;
    if std::env::var("BHC_DBG_CASE").is_ok() {
        let pats: Vec<String> = alts.iter().map(|a| format!("{:?}", a.pat)).collect();
        let joined = pats.join(" | ");
        eprintln!(
            "[case] span={}..{} alts={} pats={}",
            span.lo.0,
            span.hi.0,
            alts.len(),
            &joined[..joined.len().min(200)]
        );
    }

    // Check if any alternative has a nested/complex sub-pattern that needs
    // fallthrough support (e.g., `Lit 0` where the literal match may fail).
    // So does a guarded alternative: when its guards all fail, the match
    // resumes at the next alternative.
    // So does an as- or view-pattern over a refutable pattern: it lowers to a
    // default alternative that binds, then inspects, and must resume at the
    // next alternative when the inspection fails.
    let needs_fallthrough = alts.iter().any(|alt| {
        has_complex_subpatterns(&alt.pat) || !alt.guards.is_empty() || binds_then_inspects(&alt.pat)
    });

    if !needs_fallthrough {
        // Simple case: no nested patterns, use the fast path
        let mut core_alts = Vec::with_capacity(alts.len());
        for alt in alts {
            bind_pattern_vars(ctx, &alt.pat, None);

            // For existential constructors, push a dict scope and register
            // dictionary variables so method calls in the RHS can resolve them.
            let dict_scope = crate::existential::open_scope(ctx, [&alt.pat], span);

            let rhs = if alt.guards.is_empty() {
                lower_expr(ctx, &alt.rhs)?
            } else {
                lower_guarded_rhs(ctx, &alt.guards, &alt.rhs, span)?
            };

            if dict_scope {
                ctx.pop_dict_scope();
            }

            let core_alt = lower_pat_to_alt(ctx, &alt.pat, rhs, span)?;
            core_alts.push(core_alt);
        }
        // Integer literals at a dictionary-passed type variable
        // (BHC-BRIEF-0011): tested through its `Eq` and `Num` dictionaries.
        // `case n `mod` 3 of 0 -> …` under `Integral a` and a local `cnt 0
        // = 0` compared a user type's value as a machine word.
        if bhc_types::integral_dicts_enabled() {
            let lit_ty = ctx
                .resolved_expr_ty_opt(scrutinee.span())
                .filter(|t| matches!(t, Ty::Var(_)))
                .or_else(|| {
                    alts.iter().find_map(|alt| match &alt.pat {
                        hir::Pat::Lit(hir::Lit::Int(_), lit_span) => ctx
                            .resolved_expr_ty_opt(*lit_span)
                            .filter(|t| matches!(t, Ty::Var(_))),
                        _ => None,
                    })
                });
            if let Some(ty) = lit_ty {
                let sv = ctx.fresh_var("$lit_scrut", ty, span);
                if let Some(chain) = dictionary_literal_chain(ctx, &sv, &core_alts, span) {
                    return Ok(core::Expr::Let(
                        Box::new(Bind::NonRec(sv, Box::new(scrutinee_core))),
                        Box::new(chain),
                        span,
                    ));
                }
            }
        }
        // A value that matches no alternative must fail: `case B of A -> 0`
        // was 0, the only alternative there was.
        if crate::pattern::alts_leave_values_uncovered(ctx, &core_alts) {
            core_alts.push(core::Alt {
                con: core::AltCon::Default,
                binders: vec![],
                rhs: crate::pattern::make_pattern_error(span),
            });
        }
        return Ok(core::Expr::Case(
            Box::new(scrutinee_core),
            core_alts,
            Ty::Error,
            span,
        ));
    }

    // Complex case: some alternatives have nested sub-patterns.
    // Bind the scrutinee to a variable so fallthrough can re-case on it.
    let scrut_var = ctx.fresh_var("scrut", Ty::Error, span).with_checked_ty(
        ctx.resolved_expr_ty_opt(scrutinee.span())
            .unwrap_or(Ty::Error),
    );

    // A local multi-clause function cases on the tuple of its parameters;
    // their types let a nested literal sub-pattern compare as `Text`.
    let scrut_ty = case_scrutinee_ty(ctx, scrutinee);

    // The resume point of each alternative after the first, named up front:
    // a guarded alternative whose guards all fail resumes at the NEXT
    // alternative, so its RHS refers to that variable before it is bound.
    let n = alts.len();
    let resume_vars: Vec<Option<core::Var>> = (0..=n)
        .map(|i| (i > 0 && i < n).then(|| ctx.fresh_var(&format!("$fallthru{i}"), Ty::Error, span)))
        .collect();

    // First, lower all alternatives' RHS and patterns (we need them all
    // to build fallthrough expressions).
    let mut lowered_alts: Vec<(hir::Pat, core::Expr)> = Vec::with_capacity(alts.len());
    for (i, alt) in alts.iter().enumerate() {
        bind_pattern_vars(ctx, &alt.pat, None);

        let dict_scope = crate::existential::open_scope(ctx, [&alt.pat], span);

        let rhs = if alt.guards.is_empty() {
            lower_expr(ctx, &alt.rhs)?
        } else {
            let on_failure = match &resume_vars[i + 1] {
                Some(v) => core::Expr::Var(v.clone(), span),
                None => make_pattern_error(span),
            };
            lower_guarded_rhs_or(ctx, &alt.guards, &alt.rhs, on_failure, span)?
        };
        if dict_scope {
            ctx.pop_dict_scope();
        }

        lowered_alts.push((alt.pat.clone(), rhs));
    }

    // Build the core alternatives with SHARED fallthroughs. Inlining the
    // remaining alternatives into each alternative's fallthrough is
    // EXPONENTIAL: alternative 0's fallthrough contains alternative 1's,
    // which contains alternative 2's, and so on (Text.Pandoc.Builder's
    // compile hung; Readers.Docx.Symbols overflowed the stack). Instead,
    // bind a resume point per alternative —
    //   $fallthru_i = case scrut of { alt_i; _ -> $fallthru_{i+1} }
    // — and reference it by VARIABLE. Each alternative body appears at most
    // twice (outer dispatch + its resume point), keeping the total linear.
    let mut resume_binds: Vec<core::Bind> = Vec::new(); // pushed f_{n-1} first
    let mut outer_alts_rev: Vec<core::Alt> = Vec::with_capacity(n);

    for i in (0..n).rev() {
        let (ref pat, ref rhs) = lowered_alts[i];
        let fallthrough = resume_vars[i + 1]
            .as_ref()
            .map(|v: &core::Var| core::Expr::Var(v.clone(), span));
        let mut core_alt =
            lower_pat_to_alt_with_fallthrough(ctx, pat, rhs.clone(), span, fallthrough)?;
        if let Some(t) = &scrut_ty {
            type_tuple_alt_binders(&mut core_alt, t);
        }

        // Resume point used by alternatives BEFORE i: try alt i, else resume
        // at i+1 (or fail the match).
        if i > 0 {
            let default_rhs = match &resume_vars[i + 1] {
                Some(v) => core::Expr::Var(v.clone(), span),
                None => make_pattern_error(span),
            };
            let resume_case = core::Expr::Case(
                Box::new(core::Expr::Var(scrut_var.clone(), span)),
                vec![
                    core_alt.clone(),
                    core::Alt {
                        con: core::AltCon::Default,
                        binders: vec![],
                        rhs: default_rhs,
                    },
                ],
                Ty::Error,
                span,
            );
            let f = resume_vars[i]
                .clone()
                .expect("resume var for alternative i > 0");
            resume_binds.push(core::Bind::NonRec(f, Box::new(resume_case)));
        }

        outer_alts_rev.push(core_alt);
    }
    outer_alts_rev.reverse();
    // Codegen dispatches on constructors first and takes a default only when
    // none matches, so a default alternative (an as- or view-pattern, which
    // binds and then inspects) must be the last one: a later `x : rest`
    // alternative otherwise beat an earlier `inp@('<' : _)` for every
    // non-empty list. What follows the first default is reachable only
    // through its resume point anyway.
    if let Some(first_default) = outer_alts_rev
        .iter()
        .position(|alt| matches!(alt.con, core::AltCon::Default))
    {
        outer_alts_rev.truncate(first_default + 1);
    }

    let mut case_expr = core::Expr::Case(
        Box::new(core::Expr::Var(scrut_var.clone(), span)),
        outer_alts_rev,
        Ty::Error,
        span,
    );
    // Wrap the resume bindings around the dispatch case: f_1 innermost,
    // f_{n-1} outermost so each f_i sees f_{i+1} in scope.
    for bind in resume_binds.into_iter().rev() {
        case_expr = core::Expr::Let(Box::new(bind), Box::new(case_expr), span);
    }

    let bind = core::Bind::NonRec(scrut_var, Box::new(scrutinee_core));
    Ok(core::Expr::Let(Box::new(bind), Box::new(case_expr), span))
}

/// The type of a `case` scrutinee that is a tuple of variables, field by
/// field; a field whose type is unknown or not concrete is `Ty::Error`.
///
/// A local multi-clause function cases on the tuple of its synthetic
/// parameters, which share the function's span and have no typeck scheme of
/// their own; the type recorded at that span is the whole function's, so its
/// argument types are the fields'.
fn case_scrutinee_ty(ctx: &LowerContext, scrutinee: &hir::Expr) -> Option<Ty> {
    let Expr::Tuple(elems, _) = scrutinee else {
        return None;
    };
    let concrete = |t: Ty| {
        if crate::expr::is_fully_concrete_ty(&t) {
            t
        } else {
            Ty::Error
        }
    };
    let spans: Vec<Span> = elems
        .iter()
        .filter_map(|e| match e {
            Expr::Var(dr) => Some(dr.span),
            _ => None,
        })
        .collect();
    let shared_fn_args = (spans.len() == elems.len() && spans.windows(2).all(|w| w[0] == w[1]))
        .then(|| ctx.resolved_expr_ty_opt(spans[0]))
        .flatten()
        .and_then(|mut t| {
            let mut args = Vec::with_capacity(elems.len());
            while args.len() < elems.len() {
                let Ty::Fun(a, r) = t else {
                    return None;
                };
                args.push(*a);
                t = *r;
            }
            Some(args)
        });
    let tys: Vec<Ty> = match shared_fn_args {
        Some(args) => args.into_iter().map(concrete).collect(),
        None => elems
            .iter()
            .map(|e| match e {
                Expr::Var(dr) => concrete(ctx.lookup_type(dr.def_id)),
                _ => Ty::Error,
            })
            .collect(),
    };
    tys.iter()
        .any(|t| !matches!(t, Ty::Error))
        .then_some(Ty::Tuple(tys))
}

/// Give a tuple alternative's untyped binders their field types from the
/// scrutinee's tuple type, at the binders and at every use in the body. A
/// `"\""` sub-pattern on a `Text` field is matched by codegen only when the
/// cased variable is known to be `Text`; untyped, it was compared as a
/// `[Char]` and never matched (pandoc's `strToHtml` escaped every quote).
fn type_tuple_alt_binders(alt: &mut core::Alt, scrut_ty: &Ty) {
    let AltCon::DataCon(con) = &alt.con else {
        return;
    };
    let Ty::Tuple(tys) = scrut_ty else {
        return;
    };
    if !con.name.as_str().starts_with("(,") || alt.binders.len() != tys.len() {
        return;
    }
    for (binder, ty) in alt.binders.iter_mut().zip(tys) {
        if matches!(binder.ty, Ty::Error) && !matches!(ty, Ty::Error) {
            binder.ty = ty.clone();
            retype_var_uses(&mut alt.rhs, binder.id, ty);
        }
    }
}

/// Set the type of every untyped occurrence (and binder) of variable `id`.
pub(crate) fn retype_var_uses(expr: &mut core::Expr, id: VarId, ty: &Ty) {
    let fix = |v: &mut Var| {
        if v.id == id && matches!(v.ty, Ty::Error) {
            v.ty = ty.clone();
        }
    };
    match expr {
        core::Expr::Var(v, _) => fix(v),
        core::Expr::App(f, a, _) => {
            retype_var_uses(f, id, ty);
            retype_var_uses(a, id, ty);
        }
        core::Expr::TyApp(e, _, _)
        | core::Expr::TyLam(_, e, _)
        | core::Expr::Lazy(e, _)
        | core::Expr::Cast(e, _, _)
        | core::Expr::Tick(_, e, _) => retype_var_uses(e, id, ty),
        core::Expr::Lam(_, body, _) => retype_var_uses(body, id, ty),
        core::Expr::Let(bind, body, _) => {
            match bind.as_mut() {
                Bind::NonRec(_, rhs) => retype_var_uses(rhs, id, ty),
                Bind::Rec(bs) => {
                    for (_, rhs) in bs {
                        retype_var_uses(rhs, id, ty);
                    }
                }
            }
            retype_var_uses(body, id, ty);
        }
        core::Expr::Case(scrut, alts, _, _) => {
            retype_var_uses(scrut, id, ty);
            for alt in alts {
                for b in &mut alt.binders {
                    fix(b);
                }
                retype_var_uses(&mut alt.rhs, id, ty);
            }
        }
        core::Expr::Lit(..) | core::Expr::Type(..) | core::Expr::Coercion(..) => {}
    }
}

/// An as-pattern over a refutable pattern, or a view pattern.
fn binds_then_inspects(pat: &hir::Pat) -> bool {
    match pat {
        hir::Pat::As(_, _, inner, _) => {
            !matches!(inner.as_ref(), hir::Pat::Var(..) | hir::Pat::Wild(_))
        }
        hir::Pat::View(..) => true,
        hir::Pat::Ann(inner, _, _) => binds_then_inspects(inner),
        _ => false,
    }
}

/// Check if a pattern has complex (non-variable, non-wildcard) sub-patterns
/// within a constructor pattern. These require fallthrough support.
fn has_complex_subpatterns(pat: &hir::Pat) -> bool {
    match pat {
        hir::Pat::Con(_, sub_pats, _) => sub_pats
            .iter()
            .any(|p| !matches!(p, hir::Pat::Var(..) | hir::Pat::Wild(_))),
        hir::Pat::RecordCon(_, fields, _) => fields
            .iter()
            .any(|fp| !matches!(&fp.pat, hir::Pat::Var(..) | hir::Pat::Wild(_))),
        _ => false,
    }
}

/// Lower guarded RHS to nested if expressions.
fn lower_guarded_rhs(
    ctx: &mut LowerContext,
    guards: &[hir::Guard],
    rhs: &hir::Expr,
    span: Span,
) -> LowerResult<core::Expr> {
    lower_guarded_rhs_or(ctx, guards, rhs, make_pattern_error(span), span)
}

/// [`lower_guarded_rhs`] resuming at `on_failure` when every guard fails.
fn lower_guarded_rhs_or(
    ctx: &mut LowerContext,
    guards: &[hir::Guard],
    rhs: &hir::Expr,
    on_failure: core::Expr,
    span: Span,
) -> LowerResult<core::Expr> {
    let rhs_core = lower_expr(ctx, rhs)?;

    // Build nested ifs from right to left
    let mut result = on_failure;

    for guard in guards.iter().rev() {
        let cond = lower_expr(ctx, &guard.cond)?;
        result = make_if_expr(cond, rhs_core.clone(), result, span);
    }

    Ok(result)
}

/// Lower an if expression to a case on Bool.
fn lower_if(
    ctx: &mut LowerContext,
    cond: &hir::Expr,
    then_br: &hir::Expr,
    else_br: &hir::Expr,
    span: Span,
) -> LowerResult<core::Expr> {
    let cond_core = lower_expr(ctx, cond)?;
    let then_core = lower_expr(ctx, then_br)?;
    let else_core = lower_expr(ctx, else_br)?;

    Ok(make_if_expr(cond_core, then_core, else_core, span))
}

/// Create a Core if expression (case on Bool).
pub(crate) fn make_if_expr(
    cond: core::Expr,
    then_br: core::Expr,
    else_br: core::Expr,
    span: Span,
) -> core::Expr {
    let bool_tycon = TyCon::new(Symbol::intern("Bool"), Kind::Star);
    let true_con = DataCon {
        name: Symbol::intern("True"),
        ty_con: bool_tycon.clone(),
        tag: 1,
        arity: 0,
    };
    let false_con = DataCon {
        name: Symbol::intern("False"),
        ty_con: bool_tycon,
        tag: 0,
        arity: 0,
    };

    let true_alt = Alt {
        con: AltCon::DataCon(true_con),
        binders: vec![],
        rhs: then_br,
    };

    let false_alt = Alt {
        con: AltCon::DataCon(false_con),
        binders: vec![],
        rhs: else_br,
    };

    core::Expr::Case(Box::new(cond), vec![true_alt, false_alt], Ty::Error, span)
}

/// Lower a tuple expression to Core.
fn lower_tuple(ctx: &mut LowerContext, elems: &[hir::Expr], span: Span) -> LowerResult<core::Expr> {
    if elems.is_empty() {
        // Unit: ()
        let unit_var = Var {
            name: Symbol::intern("()"),
            id: VarId::new(0),
            ty: Ty::Error,
            checked_ty: Ty::Error,
        };
        return Ok(core::Expr::Var(unit_var, span));
    }

    // Build tuple constructor application
    let tuple_name = Symbol::intern(&format!("({})", ",".repeat(elems.len() - 1)));
    let tuple_var = Var {
        name: tuple_name,
        id: VarId::new(0),
        ty: Ty::Error,
        checked_ty: Ty::Error,
    };

    let mut result = core::Expr::Var(tuple_var, span);

    for elem in elems {
        let elem_core = lower_expr(ctx, elem)?;
        result = core::Expr::App(Box::new(result), Box::new(elem_core), span);
    }

    Ok(result)
}

/// Whether `ty` is a sized integer type (`Int8` … `Word32`), whose
/// values the backend keeps in range by the type.
fn is_sized_int_ty(ty: &Ty) -> bool {
    matches!(ty, Ty::Con(c) if matches!(
        c.name.as_str().rsplit('.').next().unwrap_or(""),
        "Int8" | "Int16" | "Int32" | "Word8" | "Word16" | "Word32"
    ))
}

/// Give an untyped integer literal, or one under `negate`, the type `ty`.
fn stamp_int_literal(expr: core::Expr, ty: &Ty) -> core::Expr {
    match expr {
        core::Expr::Lit(lit @ Literal::Int(_), Ty::Error, span) => {
            core::Expr::Lit(lit, ty.clone(), span)
        }
        core::Expr::App(f, arg, span) if matches!(f.as_ref(), core::Expr::Var(v, _) if v.name.as_str() == "negate") => {
            core::Expr::App(f, Box::new(stamp_int_literal(*arg, ty)), span)
        }
        other => other,
    }
}

/// Lower a list expression to Core.
/// Type the `(:)`/`[]` spine of a lowered list literal at `[elem]`, leaving
/// any other expression as it is.
fn stamp_list_spine(expr: core::Expr, elem: &Ty) -> core::Expr {
    let list = Ty::List(Box::new(elem.clone()));
    match expr {
        core::Expr::App(cons_app, rest, span) => match *cons_app {
            core::Expr::App(cons, head, cspan)
                if matches!(cons.as_ref(), core::Expr::Var(v, _) if v.name.as_str() == ":"
                    && matches!(v.ty, Ty::Error)) =>
            {
                let core::Expr::Var(mut v, vspan) = *cons else {
                    unreachable!("matched a Var above")
                };
                v.ty = Ty::fun(elem.clone(), Ty::fun(list.clone(), list.clone()));
                core::Expr::App(
                    Box::new(core::Expr::App(
                        Box::new(core::Expr::Var(v, vspan)),
                        head,
                        cspan,
                    )),
                    Box::new(stamp_list_spine(*rest, elem)),
                    span,
                )
            }
            other => core::Expr::App(Box::new(other), rest, span),
        },
        core::Expr::Var(mut v, span) if v.name.as_str() == "[]" && matches!(v.ty, Ty::Error) => {
            v.ty = list;
            core::Expr::Var(v, span)
        }
        other => other,
    }
}

fn lower_list(ctx: &mut LowerContext, elems: &[hir::Expr], span: Span) -> LowerResult<core::Expr> {
    // Build list from right to left: [a,b,c] = a : (b : (c : []))
    let nil_var = Var {
        name: Symbol::intern("[]"),
        id: VarId::new(0),
        ty: Ty::Error,
        checked_ty: Ty::Error,
    };
    let cons_var = Var {
        name: Symbol::intern(":"),
        id: VarId::new(0),
        ty: Ty::Error,
        checked_ty: Ty::Error,
    };

    let mut result = core::Expr::Var(nil_var, span);
    // An element annotated at a ground type (`[7, 250, 12 :: Word8]`,
    // `[Nothing :: Maybe Int]`) types the whole list.
    let mut annotated: Option<Ty> = None;

    for elem in elems.iter().rev() {
        if let Expr::Ann(_, ty, _) = elem {
            let expanded = ctx.expand_type_aliases(ty);
            if annotated.is_none() && expanded.free_vars().is_empty() {
                annotated = Some(expanded);
            }
        }
        let elem_core = lower_expr(ctx, elem)?;
        // Apply (:) to elem and result
        let cons_app = core::Expr::App(
            Box::new(core::Expr::Var(cons_var.clone(), span)),
            Box::new(elem_core),
            span,
        );
        result = core::Expr::App(Box::new(cons_app), Box::new(result), span);
    }

    Ok(match annotated {
        Some(elem_ty) => stamp_list_spine(result, &elem_ty),
        None => result,
    })
}

/// Lower the value given for field `index` of the constructor `con`. A field
/// with a context of its own (`forall a. Show a => a -> String`) is a
/// function of its dictionaries (`crate::rank_n`).
fn lower_field_value(
    ctx: &mut LowerContext,
    con: DefId,
    index: usize,
    value: &hir::Expr,
) -> LowerResult<core::Expr> {
    match ctx.rank_n_context(con, index).cloned() {
        Some(rc) => crate::rank_n::lower_abstracted(ctx, &rc, value),
        None => lower_expr(ctx, value),
    }
}

/// Lower a record construction to Core.
fn lower_record(
    ctx: &mut LowerContext,
    con_ref: &DefRef,
    fields: &[hir::FieldExpr],
    span: Span,
) -> LowerResult<core::Expr> {
    // Record construction becomes constructor application, with the values in
    // the constructor's declared field order: `Style { lineLength = 100,
    // mode = PageMode }` for `data Style = Style { mode, lineLength }` must
    // apply `PageMode` first. A field left out is a runtime error when forced,
    // as in GHC (`Missing field in record construction`).
    let con_core = lower_con_with_dicts(ctx, con_ref, None)?;

    let canonical: Vec<Symbol> = ctx
        .lookup_constructor(con_ref.def_id)
        .map(|c| c.field_names.clone())
        .unwrap_or_default();
    let ordered: Vec<(Symbol, Option<&hir::FieldExpr>)> = if canonical.is_empty() {
        // No field names known for this constructor: keep the written order.
        fields.iter().map(|f| (f.name, Some(f))).collect()
    } else {
        canonical
            .iter()
            .map(|name| (*name, fields.iter().find(|f| f.name == *name)))
            .collect()
    };

    // A `Text` field's declared type is its value's expected type, exactly as
    // for positional construction (`propagate_constructor_field_tys`), so an
    // OverloadedStrings literal there packs.
    let field_tys = ctx
        .lookup_constructor(con_ref.def_id)
        .map(|c| c.name)
        .and_then(|n| ctx.constructor_field_types(n).cloned())
        .unwrap_or_default();
    for (fty, (_, field)) in field_tys.iter().zip(&ordered) {
        if let Some(field) = field {
            if ty_head_is_text(fty) {
                propagate_expected_ty(ctx, &field.value, fty, 0);
            }
        }
    }

    let mut result = con_core;
    for (index, (name, field)) in ordered.into_iter().enumerate() {
        let value_core = match field {
            Some(field) => lower_field_value(ctx, con_ref.def_id, index, &field.value)?,
            None => make_error_expr(
                &format!("Missing field in record construction {}", name.as_str()),
                span,
            ),
        };
        result = core::Expr::App(Box::new(result), Box::new(value_core), span);
    }

    Ok(result)
}

/// Lower field access to Core.
///
/// Field access `r.field` is compiled to a case expression that extracts
/// the appropriate field from the constructor.
fn lower_field_access(
    ctx: &mut LowerContext,
    expr: &hir::Expr,
    field: Symbol,
    span: Span,
) -> LowerResult<core::Expr> {
    let expr_core = lower_expr(ctx, expr)?;

    // Try to find the field selector information (clone to avoid borrow issues)
    let field_info = ctx.lookup_field_selector(field).cloned();

    if let Some(info) = field_info {
        // Generate a case expression to extract the field
        // case r of Con x0 x1 ... xn -> xi (where xi is the field we want)

        // Create binder variables for all fields, after an existential
        // constructor's dictionaries.
        let dicts = ctx
            .lookup_constructor(info.con_id)
            .map_or(0, |ci| ci.existential_dict_count as usize);
        let total_fields = dicts + info.total_fields;
        let mut binders = Vec::with_capacity(total_fields);
        let mut result_var = None;

        for i in 0..total_fields {
            let var_name = format!("$field_{i}");
            let var = ctx.fresh_var(&var_name, Ty::Error, span);
            if i == dicts + info.field_index {
                result_var = Some(var.clone());
            }
            binders.push(var);
        }

        let result_var = result_var.unwrap_or_else(|| {
            // Shouldn't happen, but handle it gracefully
            binders
                .first()
                .cloned()
                .unwrap_or_else(|| ctx.fresh_var("$error", Ty::Error, span))
        });

        // Look up constructor info for the data constructor
        let con_info = ctx.lookup_constructor(info.con_id).cloned();
        let (con_name, tycon, tag) = if let Some(ci) = con_info {
            (ci.name, TyCon::new(ci.type_name, Kind::Star), ci.tag)
        } else {
            (info.con_name, TyCon::new(info.type_name, Kind::Star), 0)
        };

        let data_con = core::DataCon {
            name: con_name,
            ty_con: tycon,
            tag,
            arity: total_fields as u32,
        };

        // Create the case alternative
        let alt = core::Alt {
            con: core::AltCon::DataCon(data_con),
            binders,
            rhs: core::Expr::Var(result_var, span),
        };

        // Add a default case for safety
        let default_alt = core::Alt {
            con: core::AltCon::Default,
            binders: vec![],
            rhs: make_pattern_error(span),
        };

        Ok(core::Expr::Case(
            Box::new(expr_core),
            vec![alt, default_alt],
            Ty::Error,
            span,
        ))
    } else {
        // Fallback: use selector function (works for imported types where we don't have full info)
        let selector_var = Var {
            name: field,
            id: VarId::new(0),
            ty: Ty::Error,
            checked_ty: Ty::Error,
        };

        Ok(core::Expr::App(
            Box::new(core::Expr::Var(selector_var, span)),
            Box::new(expr_core),
            span,
        ))
    }
}

/// Lower record update to Core.
///
/// Record update `r { field1 = e1, field2 = e2 }` is compiled to a case expression
/// that extracts all fields, applies updates, and reconstructs the record.
fn lower_record_update(
    ctx: &mut LowerContext,
    expr: &hir::Expr,
    fields: &[hir::FieldExpr],
    span: Span,
) -> LowerResult<core::Expr> {
    if fields.is_empty() {
        // No fields to update - just return the original expression
        return lower_expr(ctx, expr);
    }

    let expr_core = lower_expr(ctx, expr)?;

    // Try to find the field selector information for the first field (clone to avoid borrow issues)
    let first_field = &fields[0];
    let field_info = ctx.lookup_field_selector(first_field.name).cloned();
    if std::env::var("BHC_DBG_RECUPD").is_ok() {
        eprintln!(
            "[recupd] span={}..{} field={} info={}",
            span.lo.0,
            span.hi.0,
            first_field.name.as_str(),
            field_info.is_some()
        );
    }

    if let Some(info) = field_info {
        // Build a map of field name -> new value expression
        let mut updates: std::collections::HashMap<Symbol, core::Expr> =
            std::collections::HashMap::new();
        for field in fields {
            let index = ctx
                .lookup_constructor(info.con_id)
                .and_then(|con| con.field_names.iter().position(|n| *n == field.name));
            let value_core = match index {
                Some(index) => lower_field_value(ctx, info.con_id, index, &field.value)?,
                None => lower_expr(ctx, &field.value)?,
            };
            updates.insert(field.name, value_core);
        }

        // Create binder variables for all fields, after an existential
        // constructor's dictionaries, which the new record keeps.
        let dicts = ctx
            .lookup_constructor(info.con_id)
            .map_or(0, |ci| ci.existential_dict_count as usize);
        let total_fields = dicts + info.total_fields;
        let mut binders = Vec::with_capacity(total_fields);
        for i in 0..total_fields {
            let var_name = format!("$old_{i}");
            let var = ctx.fresh_var(&var_name, Ty::Error, span);
            binders.push(var);
        }

        // Look up constructor info (clone to avoid borrow issues)
        let con_info = ctx.lookup_constructor(info.con_id).cloned();
        let field_names: Vec<Symbol> = con_info
            .as_ref()
            .map(|ci| ci.field_names.clone())
            .unwrap_or_default();

        let (con_name, tycon, tag, arity) = if let Some(ref ci) = con_info {
            (
                ci.name,
                TyCon::new(ci.type_name, Kind::Star),
                ci.tag,
                ci.arity,
            )
        } else {
            (
                info.con_name,
                TyCon::new(info.type_name, Kind::Star),
                0,
                info.total_fields as u32,
            )
        };

        // Build the constructor application with updated fields
        let data_con = core::DataCon {
            name: con_name,
            ty_con: tycon.clone(),
            tag,
            arity,
        };

        let con_var = Var {
            name: con_name,
            id: VarId::new(0),
            ty: Ty::Error,
            checked_ty: Ty::Error,
        };
        let mut result = core::Expr::Var(con_var, span);

        // Apply each field (using updated value if present, otherwise old value)
        for (i, binder) in binders.iter().enumerate() {
            let field_name = i
                .checked_sub(dicts)
                .and_then(|i| field_names.get(i))
                .copied();
            let field_value = if let Some(fname) = field_name {
                if let Some(new_val) = updates.get(&fname) {
                    new_val.clone()
                } else {
                    core::Expr::Var(binder.clone(), span)
                }
            } else {
                core::Expr::Var(binder.clone(), span)
            };

            result = core::Expr::App(Box::new(result), Box::new(field_value), span);
        }

        // Create the case alternative
        let alt = core::Alt {
            con: core::AltCon::DataCon(data_con),
            binders,
            rhs: result,
        };

        // Add a default case for safety
        let default_alt = core::Alt {
            con: core::AltCon::Default,
            binders: vec![],
            rhs: make_pattern_error(span),
        };

        Ok(core::Expr::Case(
            Box::new(expr_core),
            vec![alt, default_alt],
            Ty::Error,
            span,
        ))
    } else {
        // No field info available — the record type is an external STUB
        // (e.g. TagSoup's `renderOptions{ optMinimize = .. }` in
        // Text.Pandoc.Shared). Failing the whole module here blocks every
        // dependent; lower to a runtime trap instead. The code path cannot
        // work until the real library is compiled — at which point its
        // interface provides the field layout and this branch is not taken.
        Ok(make_pattern_error(span))
    }
}

/// Create a pattern match error expression.
fn make_pattern_error(span: Span) -> core::Expr {
    let error_var = Var {
        name: Symbol::intern("error"),
        id: VarId::new(0),
        ty: Ty::Error,
        checked_ty: Ty::Error,
    };
    let msg = core::Expr::Lit(
        Literal::String(Symbol::intern(&crate::pattern::pattern_error_message(span))),
        Ty::Error,
        span,
    );
    core::Expr::App(
        Box::new(core::Expr::Var(error_var, span)),
        Box::new(msg),
        span,
    )
}
/// `showsPrec`, `showList`, `shows` or `show` used as a VALUE inside a
/// hand-written Show instance's targs form (`showsPrec p a =
/// arrayLiftShowsPrec showsPrec showList p a`, primitive), at a type that
/// mentions the instance head's variables: eta-expanded over the descriptor
/// show of [`lower_show_with_targs`].
fn lower_show_value_with_targs(
    ctx: &mut LowerContext,
    name: Symbol,
    span: Span,
) -> Option<core::Expr> {
    let bare = name.as_str().rsplit('.').next()?;
    if !matches!(bare, "showsPrec" | "showList" | "shows" | "show") {
        return None;
    }
    let (targs, positions) = ctx.show_targs.clone()?;
    let occ = ctx.resolved_expr_ty_opt(span)?;
    let shown = match bare {
        "showsPrec" => fun_arg(&fun_result(&occ)?)?,
        _ => fun_arg(&occ)?,
    };
    let mut marked = mark_show_head_vars(ctx, &shown, &positions);
    // An element type inference left unlinked to the instance head (the
    // `a` of `liftSP showsPrec showList` is the callee's own): with one head
    // variable to show, it is that one.
    if !mentions_targ(&marked) && positions.len() == 1 && !marked.free_vars().is_empty() {
        let i = *positions.values().next()?;
        let one: rustc_hash::FxHashMap<u32, usize> =
            marked.free_vars().iter().map(|v| (v.id, i)).collect();
        marked = mark_show_head_vars(ctx, &marked, &one);
    }
    if !mentions_targ(&marked) {
        return None;
    }
    let app = |f: core::Expr, a: core::Expr| core::Expr::App(Box::new(f), Box::new(a), span);
    let x = ctx.fresh_var("$sv_x", shown.clone(), span);
    let typed_value = core::Expr::Cast(
        Box::new(core::Expr::Var(x.clone(), span)),
        core::Coercion {
            source_ty: shown,
            result_ty: marked,
            kind: core::CoercionKind::Refl,
        },
        span,
    );
    let targs_e = core::Expr::Var(targs, span);
    let d = ctx.fresh_var("$sv_d", Ty::Error, span);
    let shown_str = if bare == "showsPrec" {
        app(
            app(
                app(nullary_var("$show_field_prec", span), targs_e),
                core::Expr::Var(d.clone(), span),
            ),
            typed_value,
        )
    } else {
        app(app(nullary_var("$show_field", span), targs_e), typed_value)
    };
    let lam = |v: Var, b: core::Expr| core::Expr::Lam(v, Box::new(b), span);
    let body = if bare == "show" {
        shown_str
    } else {
        let s = ctx.fresh_var("$sv_s", Ty::Error, span);
        lam(
            s.clone(),
            app(
                app(nullary_var("++", span), shown_str),
                core::Expr::Var(s, span),
            ),
        )
    };
    let with_x = lam(x, body);
    Some(if bare == "showsPrec" {
        lam(d, with_x)
    } else {
        with_x
    })
}

/// Inside a hand-written Show instance's `$instance_showt_T`
/// (BHC-BRIEF-0008, `ctx.show_targs`): `show e`, `shows e` and
/// `showsPrec d e` where `e`'s type mentions the instance head's variables,
/// shown through the descriptors in `targs` (`$show_field`,
/// `$show_field_prec`), the type's parameters marked `$targ<i>` as a derived
/// show marks them. Further arguments (`showsPrec d e s`) are applied to the
/// result. `None` for any other application.
fn lower_show_with_targs(
    ctx: &mut LowerContext,
    app_expr: &hir::Expr,
    span: Span,
) -> LowerResult<Option<core::Expr>> {
    let mut args = Vec::new();
    let mut head = app_expr;
    while let hir::Expr::App(f, a, _) = head {
        args.push(a.as_ref());
        head = f.as_ref();
    }
    args.reverse();
    let hir::Expr::Var(def_ref) = head else {
        return Ok(None);
    };
    let Some(name) = ctx.lookup_var(def_ref.def_id).map(|v| v.name) else {
        return Ok(None);
    };
    if let ("==" | "/=" | "compare", [a, b, rest @ ..]) = (name.as_str(), args.as_slice()) {
        return lower_compare_with_targs(ctx, name.as_str(), a, b, rest, span);
    }
    let (prec, value, rest) = match (name.as_str(), args.as_slice()) {
        ("show" | "shows", [e, rest @ ..]) => (None, *e, rest),
        ("showsPrec", [d, e, rest @ ..]) => (Some(*d), *e, rest),
        _ => return Ok(None),
    };
    let Some((targs, positions)) = ctx.show_targs.clone() else {
        return Ok(None);
    };
    let Some(value_ty) = ctx.resolved_expr_ty_opt(value.span()) else {
        return Ok(None);
    };
    let marked = mark_show_head_vars(ctx, &value_ty, &positions);
    if !mentions_targ(&marked) {
        return Ok(None);
    }
    // The value at its marked type: a reflexive cast, which the simplifier
    // keeps (a `let` of it was inlined away, losing the type), and codegen
    // lowers as the value while `build_show_descriptor` reads its type.
    let value_core = lower_expr(ctx, value)?;
    let typed_value = core::Expr::Cast(
        Box::new(value_core),
        core::Coercion {
            source_ty: value_ty,
            result_ty: marked,
            kind: core::CoercionKind::Refl,
        },
        span,
    );
    let app = |f: core::Expr, a: core::Expr| core::Expr::App(Box::new(f), Box::new(a), span);
    let targs_e = core::Expr::Var(targs, span);
    let shown = match prec {
        None => app(app(nullary_var("$show_field", span), targs_e), typed_value),
        Some(d) => {
            let d_core = lower_expr(ctx, d)?;
            app(
                app(app(nullary_var("$show_field_prec", span), targs_e), d_core),
                typed_value,
            )
        }
    };
    // `show e` is the string; `shows e` and `showsPrec d e` are `(str ++)`.
    let mut result = if name.as_str() == "show" {
        shown
    } else {
        let s = ctx.fresh_var("$show_s", Ty::Error, span);
        let body = app(
            app(nullary_var("++", span), shown),
            core::Expr::Var(s.clone(), span),
        );
        core::Expr::Lam(s, Box::new(body), span)
    };
    for arg in rest {
        let arg_core = lower_expr(ctx, arg)?;
        result = app(result, arg_core);
    }
    Ok(Some(result))
}

/// `ty` with each type variable that stands for an instance head's variable
/// (through `sig_var_origins`, possibly several copies deep) replaced by
/// `$targ<position>`.
fn mark_show_head_vars(
    ctx: &LowerContext,
    ty: &Ty,
    positions: &rustc_hash::FxHashMap<u32, usize>,
) -> Ty {
    match ty {
        Ty::Var(v) => {
            let mut id = v.id;
            for _ in 0..4 {
                if let Some(&i) = positions.get(&id) {
                    return Ty::Con(TyCon::new(Symbol::intern(&format!("$targ{i}")), Kind::Star));
                }
                match ctx.sig_var_origins.get(&id) {
                    Some(&next) => id = next,
                    None => break,
                }
            }
            ty.clone()
        }
        Ty::App(f, a) => Ty::App(
            Box::new(mark_show_head_vars(ctx, f, positions)),
            Box::new(mark_show_head_vars(ctx, a, positions)),
        ),
        Ty::Fun(a, b) => Ty::Fun(
            Box::new(mark_show_head_vars(ctx, a, positions)),
            Box::new(mark_show_head_vars(ctx, b, positions)),
        ),
        Ty::List(a) => Ty::List(Box::new(mark_show_head_vars(ctx, a, positions))),
        Ty::Tuple(ts) => Ty::Tuple(
            ts.iter()
                .map(|t| mark_show_head_vars(ctx, t, positions))
                .collect(),
        ),
        _ => ty.clone(),
    }
}

/// Whether `ty` mentions a `$targ<i>` marker.
fn mentions_targ(ty: &Ty) -> bool {
    match ty {
        Ty::Con(c) => c.name.as_str().starts_with("$targ"),
        Ty::App(f, a) | Ty::Fun(f, a) => mentions_targ(f) || mentions_targ(a),
        Ty::List(a) => mentions_targ(a),
        Ty::Tuple(ts) => ts.iter().any(mentions_targ),
        _ => false,
    }
}

/// `a == b`, `a /= b` or `compare a b` inside an instance's targs form
/// (BHC-BRIEF-0009) where the operands' type mentions the head's variables:
/// `$eq_field targs a b` (negated for `/=`) or `$compare_field targs a b`,
/// the operands at their marked type.
fn lower_compare_with_targs(
    ctx: &mut LowerContext,
    op: &str,
    a: &hir::Expr,
    b: &hir::Expr,
    rest: &[&hir::Expr],
    span: Span,
) -> LowerResult<Option<core::Expr>> {
    let Some((targs, positions)) = ctx.show_targs.clone() else {
        return Ok(None);
    };
    let Some(operand_ty) = ctx
        .resolved_expr_ty_opt(a.span())
        .or_else(|| ctx.resolved_expr_ty_opt(b.span()))
    else {
        return Ok(None);
    };
    let marked = mark_show_head_vars(ctx, &operand_ty, &positions);
    if !mentions_targ(&marked) {
        return Ok(None);
    }
    let typed = |ctx: &mut LowerContext, e: &hir::Expr| -> LowerResult<core::Expr> {
        let core_e = lower_expr(ctx, e)?;
        Ok(core::Expr::Cast(
            Box::new(core_e),
            core::Coercion {
                source_ty: operand_ty.clone(),
                result_ty: marked.clone(),
                kind: core::CoercionKind::Refl,
            },
            span,
        ))
    };
    let a_core = typed(ctx, a)?;
    let b_core = typed(ctx, b)?;
    let app = |f: core::Expr, x: core::Expr| core::Expr::App(Box::new(f), Box::new(x), span);
    let prim = if op == "compare" {
        "$compare_field"
    } else {
        "$eq_field"
    };
    let mut result = app(
        app(
            app(nullary_var(prim, span), core::Expr::Var(targs, span)),
            a_core,
        ),
        b_core,
    );
    if op == "/=" {
        result = app(nullary_var("not", span), result);
    }
    for arg in rest {
        let arg_core = lower_expr(ctx, arg)?;
        result = app(result, arg_core);
    }
    Ok(Some(result))
}

/// Whether `ty` is an application of GHC.Generics' `Rep` or `Rep1`.
pub(crate) fn is_generic_family_app(ty: &Ty) -> bool {
    let mut head = ty;
    while let Ty::App(f, _) = head {
        head = f;
    }
    matches!(head, Ty::Con(c) if matches!(c.name.as_str(), "Rep" | "Rep1"))
        && !matches!(ty, Ty::Con(_))
}

/// `show`, `showsPrec`, `showList`, `shows` or `print` at a type with type
/// variables, under a `Show` dictionary in scope (BHC-BRIEF-0011): the method
/// selected from it (for a bare variable) or from a dictionary built from
/// the variables' descriptors. Typed lowering could not show a value whose
/// type is a variable. `None` when no dictionary is in scope.
fn lower_show_at_type_var(ctx: &mut LowerContext, name: Symbol, span: Span) -> Option<core::Expr> {
    if !crate::dictionary::builtin_show_dicts_enabled() {
        return None;
    }
    let bare = name.as_str().rsplit('.').next()?;
    if !matches!(bare, "show" | "showsPrec" | "showList" | "shows" | "print") {
        return None;
    }
    let show = Symbol::intern("Show");
    let occ = ctx.resolved_expr_ty_opt(span)?;
    let shown = match bare {
        "showsPrec" => fun_arg(&fun_result(&occ)?)?,
        "showList" => match fun_arg(&occ)? {
            Ty::List(e) => *e,
            _ => return None,
        },
        _ => fun_arg(&occ)?,
    };
    if shown.free_vars().is_empty() {
        return None;
    }
    // `show e` under `Exception e`, whose superclass `Show` is: with no
    // `Show` dictionary for that variable itself.
    let via_superclass =
        if ctx.lookup_dict_for_var_exact(show, &shown).is_none() && matches!(shown, Ty::Var(_)) {
            // Or under a class of the program's own with `Show` above it.
            ctx.exception_dict_for_var(&shown)
                .map(|d| {
                    crate::dictionary::make_field_selector(
                        &d,
                        crate::dictionary::EXCEPTION_DICT_SHOW,
                        span,
                    )
                })
                .or_else(|| ctx.dict_known_for_var(show, &ctx.to_signature_vars_pub(&shown), span))
        } else {
            None
        };
    let dict_in_scope = via_superclass.is_some()
        || ctx.lookup_dict(show).is_some()
        || shown.free_vars().into_iter().any(|v| {
            let v = ctx.to_signature_vars_pub(&Ty::Var(v));
            ctx.dict_known_for_var(show, &v, span).is_some()
        });
    // With no Show dictionary in scope, only a type with a constructor
    // head: its descriptor (variables as the unknown type) shows it.
    // `instance Show1 V where liftShowsPrec _ _ = showsPrec` at `V a`
    // (base-orphans) was otherwise left to an unimplemented stub.
    // `show` and `print` keep their own paths, which see more of the type.
    // A bare variable too when the method is a VALUE (not an application's
    // head): `liftSP showsPrec showList` in a hand-written Show instance's
    // plain form shows through the unknown type's descriptor; it was a stub.
    let value_use =
        !ctx.app_head_spans.contains(&span) && matches!(bare, "showsPrec" | "showList" | "shows");
    if !dict_in_scope
        && ((matches!(shown, Ty::Var(_)) && !value_use) || matches!(bare, "show" | "print"))
    {
        return None;
    }
    let dict = match &shown {
        Ty::Var(_) if via_superclass.is_some() => via_superclass?,
        Ty::Var(_) if !dict_in_scope => {
            // A value use with no dictionary (see above): the unknown type.
            let desc = crate::dictionary::type_desc_of(Ty::Error, span);
            let mut fresh = |n: &str| ctx.fresh_var(n, Ty::Error, span);
            crate::dictionary::show_dict_expr(desc, &mut fresh, span)
        }
        Ty::Var(_) => {
            let want = [ctx.to_signature_vars_pub(&shown)];
            let var = match ctx.lookup_dict_for(show, &want) {
                Ok(Some(d)) => d,
                _ => ctx.lookup_dict(show)?.clone(),
            };
            core::Expr::Var(var, span)
        }
        _ => {
            let desc = ctx.type_desc_expr(&shown, span)?;
            let mut fresh = |n: &str| ctx.fresh_var(n, Ty::Error, span);
            crate::dictionary::show_dict_expr(desc, &mut fresh, span)
        }
    };
    // Bind the dictionary so a method is selected from a variable.
    let dv = ctx.fresh_var("$show_dict", Ty::Error, span);
    let method = |m: &str| Symbol::intern(m);
    let pick = match bare {
        "show" | "print" => method("show"),
        "showList" => method("showList"),
        _ => method("showsPrec"),
    };
    let selected = ctx.select_method_from_dict(&dv, show, pick, span)?;
    let app = |f: core::Expr, a: core::Expr| core::Expr::App(Box::new(f), Box::new(a), span);
    let body = match bare {
        "shows" => app(selected, core::Expr::Lit(Literal::Int(0), Ty::Error, span)),
        "print" => {
            let x = ctx.fresh_var("$print_x", Ty::Error, span);
            core::Expr::Lam(
                x.clone(),
                Box::new(app(
                    nullary_var("putStrLn", span),
                    app(selected, core::Expr::Var(x, span)),
                )),
                span,
            )
        }
        _ => selected,
    };
    Some(core::Expr::Let(
        Box::new(Bind::NonRec(dv, Box::new(dict))),
        Box::new(body),
        span,
    ))
}

/// `readsPrec` or `reads` at a type variable with a `Read` dictionary in
/// scope (BHC-BRIEF-0011): `readsPrec` selected from it. `None` when none
/// is in scope, and the occurrence is lowered as before.
fn lower_read_at_type_var(ctx: &mut LowerContext, name: Symbol, span: Span) -> Option<core::Expr> {
    if !crate::dictionary::builtin_show_dicts_enabled() {
        return None;
    }
    let bare = name.as_str().rsplit('.').next()?;
    if !matches!(bare, "readsPrec" | "reads") {
        return None;
    }
    let read = Symbol::intern("Read");
    ctx.lookup_dict(read)?;
    let occ = ctx.resolved_expr_ty_opt(span)?;
    let results = match bare {
        "readsPrec" => fun_result(&fun_result(&occ)?)?,
        _ => fun_result(&occ)?,
    };
    let target = match results {
        Ty::List(pair) => match *pair {
            Ty::Tuple(parts) if parts.len() == 2 => parts[0].clone(),
            _ => return None,
        },
        _ => return None,
    };
    if !matches!(target, Ty::Var(_)) {
        return None;
    }
    let selected = reads_prec_from_scope(ctx, &target, span)?;
    Some(match bare {
        "reads" => core::Expr::App(
            Box::new(selected),
            Box::new(core::Expr::Lit(Literal::Int(0), Ty::Error, span)),
            span,
        ),
        _ => selected,
    })
}

/// An `Eq` or `Ord` method at a type with type variables, under a dictionary
/// in scope (BHC-BRIEF-0011): selected from it (for a bare variable; an `Eq`
/// method through an `Ord` dictionary's superclass), or from a dictionary
/// built from the variables' descriptors. `None` when none is in scope.
fn lower_eq_ord_at_type_var(
    ctx: &mut LowerContext,
    name: Symbol,
    span: Span,
) -> Option<core::Expr> {
    if !crate::dictionary::builtin_show_dicts_enabled() {
        return None;
    }
    let bare = name.as_str().rsplit('.').next()?;
    let class = match bare {
        "==" | "/=" => Symbol::intern("Eq"),
        "compare" | "<" | "<=" | ">" | ">=" | "min" | "max" => Symbol::intern("Ord"),
        _ => return None,
    };
    let ord = Symbol::intern("Ord");
    if ctx.lookup_dict(class).is_none() && ctx.lookup_dict(ord).is_none() {
        // A subclass's dictionary for the variable holds one: `Integral
        // a`'s, through its `Real` field (BHC-BRIEF-0011). `b == 0` in
        // `myGcd :: Integral a => …` compared a user type's values as
        // machine words.
        let occ = ctx.resolved_expr_ty_opt(span)?;
        let operand = fun_arg(&occ)?;
        let dict = if matches!(operand, Ty::Var(_)) {
            ctx.lookup_superclass_dict_for_var_exact(class, &operand, span)?
        } else {
            // `(a, b) < (b, a)` under `class Ord k => Key k`.
            if !ctx.described_in_scope(&operand, span) {
                return None;
            }
            let desc = ctx.type_desc_expr(&operand, span)?;
            let mut fresh = |n: &str| ctx.fresh_var(n, Ty::Error, span);
            crate::dictionary::desc_dict_expr(class.as_str(), desc, &mut fresh, span)?
        };
        let dv = ctx.fresh_var("$cmp_dict", Ty::Error, span);
        let selected = ctx.select_method_from_dict(&dv, class, Symbol::intern(bare), span)?;
        return Some(core::Expr::Let(
            Box::new(Bind::NonRec(dv, Box::new(dict))),
            Box::new(selected),
            span,
        ));
    }
    let occ = ctx.resolved_expr_ty_opt(span)?;
    let operand = fun_arg(&occ)?;
    if operand.free_vars().is_empty() {
        return None;
    }
    let dict = match &operand {
        Ty::Var(_) => {
            let want = [ctx.to_signature_vars_pub(&operand)];
            match ctx.dict_known_for_var(class, &want[0], span) {
                Some(d) => d,
                None => match ctx.lookup_dict_for(class, &want) {
                    Ok(Some(d)) => core::Expr::Var(d, span),
                    _ => match ctx.lookup_dict(class).cloned() {
                        Some(d) => core::Expr::Var(d, span),
                        None => ctx.dict_in_scope_or_via_superclass(class, span)?,
                    },
                },
            }
        }
        _ => {
            let desc = ctx.type_desc_expr(&operand, span)?;
            let mut fresh = |n: &str| ctx.fresh_var(n, Ty::Error, span);
            crate::dictionary::desc_dict_expr(class.as_str(), desc, &mut fresh, span)?
        }
    };
    let dv = ctx.fresh_var("$cmp_dict", Ty::Error, span);
    let selected = ctx.select_method_from_dict(&dv, class, Symbol::intern(bare), span)?;
    Some(core::Expr::Let(
        Box::new(Bind::NonRec(dv, Box::new(dict))),
        Box::new(selected),
        span,
    ))
}

/// The type `t` a `<>`/`mappend` occurrence combines: from the operator's
/// own `t -> t -> t` type, or, under the eager IO model (where an infix
/// operator shares its application's span), the application's result.
fn semigroup_occurrence_elem_ty(ctx: &LowerContext, span: Span) -> Option<Ty> {
    let occ = ctx.resolved_expr_ty_opt(span)?;
    match &occ {
        Ty::Fun(a, r) => match r.as_ref() {
            Ty::Fun(b, res) if a.as_ref() == b.as_ref() && b.as_ref() == res.as_ref() => {
                Some(a.as_ref().clone())
            }
            _ => None,
        },
        _ => None,
    }
    .or_else(|| (!io_closure_mode()).then(|| occ.clone()))
}

/// `<>`/`mappend` at `Maybe t`: base's instance, `Nothing <> b = b`,
/// `a <> Nothing = a`, `Just x <> Just y = Just (x <> y)` with `t`'s own
/// `<>` (`++` at a list). Codegen's builtin had no element instance to call
/// and aborted on two `Just`s.
fn lower_maybe_semigroup(ctx: &mut LowerContext, span: Span) -> Option<core::Expr> {
    let elem = semigroup_occurrence_elem_ty(ctx, span)?;
    maybe_semigroup_at(ctx, elem, span)
}

/// `mconcat` at `[Maybe t]`: `foldr (<>) Nothing` with
/// [`lower_maybe_semigroup`]'s `<>`. The type is the occurrence's
/// `[Maybe t] -> Maybe t`, or under the eager IO model (where the head shares
/// its application's span) the application's `Maybe t`.
fn lower_maybe_mconcat(ctx: &mut LowerContext, span: Span) -> Option<core::Expr> {
    let occ = ctx.resolved_expr_ty_opt(span)?;
    let elem = match &occ {
        Ty::Fun(a, r) => match a.as_ref() {
            Ty::List(e) if e.as_ref() == r.as_ref() => r.as_ref().clone(),
            _ => return None,
        },
        _ if !io_closure_mode() => occ.clone(),
        _ => return None,
    };
    let op = maybe_semigroup_at(ctx, elem.clone(), span)?;
    let xs = ctx.fresh_var("$maybe_mconcat_xs", Ty::List(Box::new(elem)), span);
    let app = |f: core::Expr, a: core::Expr| core::Expr::App(Box::new(f), Box::new(a), span);
    let body = app(
        app(
            app(nullary_var("foldr", span), op),
            nullary_var("Nothing", span),
        ),
        core::Expr::Var(xs.clone(), span),
    );
    Some(core::Expr::Lam(xs, Box::new(body), span))
}

/// The `<>` of [`lower_maybe_semigroup`] at the given `Maybe t`.
fn maybe_semigroup_at(ctx: &mut LowerContext, elem: Ty, span: Span) -> Option<core::Expr> {
    let Ty::App(head, inner) = &elem else {
        return None;
    };
    if !matches!(head.as_ref(), Ty::Con(c) if c.name.as_str() == "Maybe") {
        return None;
    }
    let inner = inner.as_ref().clone();
    let is_list = match &inner {
        Ty::List(_) => true,
        Ty::Con(c) => c.name.as_str() == "String",
        Ty::App(f, _) => matches!(f.as_ref(), Ty::Con(c) if c.name.as_str() == "[]"),
        _ => false,
    };
    let op = if is_list {
        nullary_var("++", span)
    } else {
        semigroup_op(ctx, &inner, span)?
    };
    let maybe = TyCon::new(Symbol::intern("Maybe"), Kind::star_to_star());
    let nothing = DataCon {
        name: Symbol::intern("Nothing"),
        ty_con: maybe.clone(),
        tag: 0,
        arity: 0,
    };
    let just = DataCon {
        name: Symbol::intern("Just"),
        ty_con: maybe,
        tag: 1,
        arity: 1,
    };
    let app = |f: core::Expr, a: core::Expr| core::Expr::App(Box::new(f), Box::new(a), span);
    let a = ctx.fresh_var("$maybe_sg_a", elem.clone(), span);
    let b = ctx.fresh_var("$maybe_sg_b", elem.clone(), span);
    let x = ctx.fresh_var("$maybe_sg_x", inner.clone(), span);
    let y = ctx.fresh_var("$maybe_sg_y", inner, span);
    let both = app(
        nullary_var("Just", span),
        app(
            app(op, core::Expr::Var(x.clone(), span)),
            core::Expr::Var(y.clone(), span),
        ),
    );
    let on_b = core::Expr::Case(
        Box::new(core::Expr::Var(b.clone(), span)),
        vec![
            Alt {
                con: AltCon::DataCon(nothing.clone()),
                binders: vec![],
                rhs: core::Expr::Var(a.clone(), span),
            },
            Alt {
                con: AltCon::DataCon(just.clone()),
                binders: vec![y],
                rhs: both,
            },
        ],
        elem.clone(),
        span,
    );
    let body = core::Expr::Case(
        Box::new(core::Expr::Var(a.clone(), span)),
        vec![
            Alt {
                con: AltCon::DataCon(nothing),
                binders: vec![],
                rhs: core::Expr::Var(b.clone(), span),
            },
            Alt {
                con: AltCon::DataCon(just),
                binders: vec![x],
                rhs: on_b,
            },
        ],
        elem,
        span,
    );
    let inner_lam = core::Expr::Lam(b, Box::new(body), span);
    Some(core::Expr::Lam(a, Box::new(inner_lam), span))
}

/// `<>`/`mappend` at `Ordering` or at a function returning `Ordering`.
///
/// No `Semigroup Ordering` instance is registered anywhere (parsec's
/// `compareErrorPos x y = mappend (compare …) (compare …)` stubbed), and
/// neither is `Semigroup b => Semigroup (a -> b)`, the instance behind
/// `sortBy (comparing age <> comparing name)`. Synthesizes
/// `\x y -> case x of EQ -> y; _ -> x` at `Ordering`, and
/// `\f g x1..xn -> let o = f x1..xn in case o of EQ -> g x1..xn; _ -> o` at
/// an n-ary function into `Ordering`.
///
/// The element type comes from the operator's own `t -> t -> t` type. Under
/// the eager IO model an infix operator shares its application's span, so
/// the recorded type is the application's result, which for `<>` is `t`
/// itself.
fn lower_ordering_semigroup(ctx: &mut LowerContext, span: Span) -> Option<core::Expr> {
    let is_ordering = |t: &Ty| matches!(t, Ty::Con(tc) if tc.name.as_str() == "Ordering");
    let elem = semigroup_occurrence_elem_ty(ctx, span)?;
    let mut arity = 0usize;
    let mut cur: &Ty = &elem;
    while let Ty::Fun(_, r) = cur {
        arity += 1;
        cur = r.as_ref();
    }
    if !is_ordering(cur) {
        return None;
    }
    let eq_con = DataCon {
        name: Symbol::intern("EQ"),
        ty_con: TyCon::new(Symbol::intern("Ordering"), Kind::Star),
        tag: 1,
        arity: 0,
    };
    let pick = |scrut: core::Var, on_eq: core::Expr| {
        core::Expr::Case(
            Box::new(core::Expr::Var(scrut.clone(), span)),
            vec![
                Alt {
                    con: AltCon::DataCon(eq_con.clone()),
                    binders: vec![],
                    rhs: on_eq,
                },
                Alt {
                    con: AltCon::Default,
                    binders: vec![],
                    rhs: core::Expr::Var(scrut, span),
                },
            ],
            Ty::Error,
            span,
        )
    };
    let f = ctx.fresh_var("$ord_x", Ty::Error, span);
    let g = ctx.fresh_var("$ord_y", Ty::Error, span);
    if arity == 0 {
        let case = pick(f.clone(), core::Expr::Var(g.clone(), span));
        let inner = core::Expr::Lam(g, Box::new(case), span);
        return Some(core::Expr::Lam(f, Box::new(inner), span));
    }
    let xs: Vec<_> = (0..arity)
        .map(|_| ctx.fresh_var("$ordf_x", Ty::Error, span))
        .collect();
    let apply = |h: &core::Var| {
        xs.iter().fold(core::Expr::Var(h.clone(), span), |acc, x| {
            core::Expr::App(
                Box::new(acc),
                Box::new(core::Expr::Var(x.clone(), span)),
                span,
            )
        })
    };
    let o = ctx.fresh_var("$ordf_o", Ty::Error, span);
    let case = pick(o.clone(), apply(&g));
    let mut lam = core::Expr::Let(
        Box::new(Bind::NonRec(o, Box::new(apply(&f)))),
        Box::new(case),
        span,
    );
    for x in xs.iter().rev() {
        lam = core::Expr::Lam(x.clone(), Box::new(lam), span);
    }
    lam = core::Expr::Lam(g, Box::new(lam), span);
    Some(core::Expr::Lam(f, Box::new(lam), span))
}

/// `a <> b` (or `mappend a b`, a section of either, or `mconcat xs`) at
/// `Maybe t`: the
/// applied operator never reaches `lower_var`, because class-method dispatch
/// picks the builtin instance first. See [`lower_maybe_semigroup`].
fn try_lower_maybe_semigroup_app(
    ctx: &mut LowerContext,
    f: &hir::Expr,
    x: &hir::Expr,
    span: Span,
) -> LowerResult<Option<core::Expr>> {
    let mut args = vec![x];
    let mut head = f;
    while let Expr::App(g, a, _) = head {
        args.push(a.as_ref());
        head = g.as_ref();
    }
    let Expr::Var(dr) = head else {
        return Ok(None);
    };
    if args.len() > 2 {
        return Ok(None);
    }
    let name = ctx.lookup_var(dr.def_id).map(|v| v.name);
    let bare = name
        .as_ref()
        .map(|n| n.as_str().rsplit('.').next().unwrap_or(""));
    let op = match bare {
        Some("<>" | "mappend") => lower_maybe_semigroup(ctx, dr.span),
        Some("mconcat") if args.len() == 1 => lower_maybe_mconcat(ctx, dr.span),
        _ => return Ok(None),
    };
    let Some(op) = op else {
        return Ok(None);
    };
    let mut e = op;
    for a in args.into_iter().rev() {
        let a = lower_expr(ctx, a)?;
        e = core::Expr::App(Box::new(e), Box::new(a), span);
    }
    Ok(Some(e))
}

/// The `Num` dictionary in scope for `ty` when `ty` is a type variable
/// (BHC-BRIEF-0011, numeric step): the one registered for that variable.
/// `None` when numeric dictionaries are off, the
/// type is not a variable, or no dictionary is in scope.
fn num_dict_at_var(ctx: &LowerContext, ty: &Ty, span: Span) -> Option<core::Expr> {
    if !crate::dictionary::num_dicts_enabled() || !matches!(ty, Ty::Var(_)) {
        return None;
    }
    let num = Symbol::intern("Num");
    if let Some(d) = ctx.lookup_dict_for_var_exact(num, ty) {
        return Some(core::Expr::Var(d, span));
    }
    // A subclass's dictionary for the variable (`Fractional a`) holds its
    // `Num` dictionary.
    if let Some(d) = ctx.lookup_superclass_dict_for_var_exact(num, ty, span) {
        return Some(d);
    }
    // A variable of the enclosing signature with no dictionary of its own
    // is not another one's: `a`'s `Num` in `(Integral a, Num b) => a -> b`
    // is not `b`'s dictionary.
    let sig_var = ctx.to_signature_vars_pub(ty);
    let other_sig_var = ctx.current_binding_sig().is_some_and(|sig| {
        let in_sig =
            |t: &Ty| matches!(t, Ty::Var(v) if sig.free_vars().iter().any(|w| w.id == v.id));
        in_sig(&sig_var)
            && ctx.lookup_dict_args(num).is_some_and(|args| match args {
                [a] => {
                    let a = ctx.to_signature_vars_pub(a);
                    in_sig(&a) && a != sig_var
                }
                _ => false,
            })
    });
    if other_sig_var {
        return None;
    }
    // An unresolved variable (`acc + x` in an unsigned local `go`) may be
    // the one the dictionary in scope is for.
    match ctx.lookup_dict_for(num, std::slice::from_ref(&sig_var)) {
        Ok(Some(d)) => return Some(core::Expr::Var(d, span)),
        Ok(None) => return None,
        Err(()) => {}
    }
    // No `Num` dictionary in scope at all: a subclass's holds one (a class
    // method's own `Fractional a`, registered without its variable), its
    // first field (`Integral`'s through its `Real` one).
    for (class, depth) in [("Fractional", 1), ("Real", 1), ("Integral", 2)] {
        if !bhc_types::numeric_class_dict_passed(class)
            || dict_is_other_sig_vars(ctx, Symbol::intern(class), &sig_var)
        {
            continue;
        }
        // `Real`/`Integral` only when the dictionary in scope is for this
        // variable (or registered without one): a local's own variable
        // (`scale x = x / 4` in `mixed :: Integral i => i -> Double`) is not
        // `i`, whose `fromInteger` built the `4` as an `Integer`.
        if class != "Fractional"
            && ctx
                .lookup_dict_args(Symbol::intern(class))
                .is_some_and(|args| match args {
                    [a] => ctx.to_signature_vars_pub(a) != sig_var,
                    _ => false,
                })
        {
            continue;
        }
        if let Ok(Some(d)) =
            ctx.lookup_dict_for(Symbol::intern(class), std::slice::from_ref(&sig_var))
        {
            return Some(first_fields(core::Expr::Var(d, span), depth, span));
        }
    }
    None
}

/// A case on integer literals at a type variable whose `Eq` and `Num` are
/// dictionary-passed (BHC-BRIEF-0011), as a chain of tests: `if scrut ==
/// fromInteger n then rhs else …`, ending in the default alternative's
/// right-hand side. `None` when the alternatives are not all integer
/// literals (and an optional default) or a dictionary is missing.
pub(crate) fn dictionary_literal_chain(
    ctx: &mut LowerContext,
    scrutinee: &Var,
    alts: &[core::Alt],
    span: Span,
) -> Option<core::Expr> {
    if !bhc_types::integral_dicts_enabled() || !matches!(scrutinee.ty, Ty::Var(_)) {
        return None;
    }
    let mut tests = Vec::new();
    let mut default = None;
    for alt in alts {
        match &alt.con {
            core::AltCon::Lit(core::Literal::Int(n)) => tests.push((i128::from(*n), &alt.rhs)),
            core::AltCon::Lit(core::Literal::Integer(n)) => tests.push((*n, &alt.rhs)),
            core::AltCon::Default if default.is_none() => default = Some(alt),
            _ => return None,
        }
    }
    if tests.is_empty() {
        return None;
    }
    // The default alternative's binder (`_ k -> …` from `cnt k = …`) is the
    // scrutinee.
    let mut rest = match default {
        Some(alt) => alt.binders.iter().rev().fold(alt.rhs.clone(), |body, b| {
            core::Expr::Let(
                Box::new(Bind::NonRec(
                    b.clone(),
                    Box::new(core::Expr::Var(scrutinee.clone(), span)),
                )),
                Box::new(body),
                span,
            )
        }),
        None => crate::pattern::make_pattern_error(span),
    };
    for (n, rhs) in tests.into_iter().rev() {
        let scrut = core::Expr::Var(scrutinee.clone(), span);
        let test = dictionary_literal_test(ctx, scrut, &scrutinee.ty, n, span)?;
        rest = crate::pattern::make_if(test, rhs.clone(), rest, span);
    }
    Some(rest)
}

/// `scrut == fromInteger n` at the type variable `ty`, with `==` and
/// `fromInteger` from the dictionaries in scope for it (BHC-BRIEF-0011): an
/// integer literal pattern at a dictionary-passed type.
pub(crate) fn dictionary_literal_test(
    ctx: &mut LowerContext,
    scrut: core::Expr,
    ty: &Ty,
    n: i128,
    span: Span,
) -> Option<core::Expr> {
    if !bhc_types::integral_dicts_enabled() || !matches!(ty, Ty::Var(_)) {
        return None;
    }
    let eq_dict = eq_dict_at_var(ctx, ty, span)?;
    let num_dict = num_dict_at_var(ctx, ty, span)?;
    let eq_fn = select_from_dict_expr(ctx, eq_dict, "Eq", "==", span)?;
    let from_integer = select_num_method(ctx, num_dict, "fromInteger", span)?;
    let integer = Ty::Con(TyCon::new(Symbol::intern("Integer"), Kind::Star));
    let app = |f: core::Expr, x: core::Expr| core::Expr::App(Box::new(f), Box::new(x), span);
    let lit = core::Expr::Lit(core::Literal::Integer(n), integer, span);
    Some(app(app(eq_fn, scrut), app(from_integer, lit)))
}

/// The `Eq` dictionary in scope for the type variable `ty`: its own, a
/// registered subclass's, or inside the `Integral`/`Real` dictionary in
/// scope for it (`Real`'s `Ord` field, whose first field is `Eq`'s).
fn eq_dict_at_var(ctx: &LowerContext, ty: &Ty, span: Span) -> Option<core::Expr> {
    let eq = Symbol::intern("Eq");
    if let Some(d) = ctx.lookup_dict_for_var_exact(eq, ty) {
        return Some(core::Expr::Var(d, span));
    }
    if let Some(d) = ctx.lookup_superclass_dict_for_var_exact(eq, ty, span) {
        return Some(d);
    }
    let sel = |i: usize, d: core::Expr| {
        let v = Var {
            name: Symbol::intern(&format!("$sel_{i}")),
            id: VarId::new(0),
            ty: Ty::Error,
            checked_ty: Ty::Error,
        };
        core::Expr::App(Box::new(core::Expr::Var(v, span)), Box::new(d), span)
    };
    if let Some(real) = real_dict_at_var(ctx, ty, span) {
        return Some(sel(0, sel(1, real)));
    }
    let sig_var = ctx.to_signature_vars_pub(ty);
    if dict_is_other_sig_vars(ctx, eq, &sig_var) {
        return None;
    }
    match ctx.lookup_dict_for(eq, &[sig_var]) {
        Ok(Some(d)) => Some(core::Expr::Var(d, span)),
        _ => None,
    }
}

/// Whether `sig_var` is a variable of the enclosing signature and the
/// `class` dictionary in scope is another one's: `b`'s `Integral` in
/// `(Integral b, Fractional a) => b -> a -> a` is not `a`'s.
fn dict_is_other_sig_vars(ctx: &LowerContext, class: Symbol, sig_var: &Ty) -> bool {
    ctx.current_binding_sig().is_some_and(|sig| {
        let in_sig =
            |t: &Ty| matches!(t, Ty::Var(v) if sig.free_vars().iter().any(|w| w.id == v.id));
        in_sig(sig_var)
            && ctx.lookup_dict_args(class).is_some_and(|args| match args {
                [a] => {
                    let a = ctx.to_signature_vars_pub(a);
                    in_sig(&a) && &a != sig_var
                }
                _ => false,
            })
    })
}

/// `$sel_0` applied `depth` times: a dictionary's first superclass field.
fn first_fields(dict: core::Expr, depth: usize, span: Span) -> core::Expr {
    (0..depth).fold(dict, |d, _| {
        let sel = Var {
            name: Symbol::intern("$sel_0"),
            id: VarId::new(0),
            ty: Ty::Error,
            checked_ty: Ty::Error,
        };
        core::Expr::App(Box::new(core::Expr::Var(sel, span)), Box::new(d), span)
    })
}

/// The `Real` dictionary in scope for the type variable `ty`: its own, or
/// the first field of its `Integral` one.
fn real_dict_at_var(ctx: &LowerContext, ty: &Ty, span: Span) -> Option<core::Expr> {
    if let Some(d) = class_dict_at_var(ctx, "Real", ty) {
        return Some(core::Expr::Var(d, span));
    }
    class_dict_at_var(ctx, "Integral", ty).map(|d| first_fields(core::Expr::Var(d, span), 1, span))
}

/// `method` of `class` from the dictionary expression `dict`, bound first so
/// the selection is from a variable.
fn select_from_dict_expr(
    ctx: &mut LowerContext,
    dict: core::Expr,
    class: &str,
    method: &str,
    span: Span,
) -> Option<core::Expr> {
    let class = Symbol::intern(class);
    match dict {
        core::Expr::Var(v, _) => {
            ctx.select_method_from_dict(&v, class, Symbol::intern(method), span)
        }
        other => {
            let dv = ctx.fresh_var("$num_dict", Ty::Error, span);
            let selected = ctx.select_method_from_dict(&dv, class, Symbol::intern(method), span)?;
            Some(core::Expr::Let(
                Box::new(Bind::NonRec(dv, Box::new(other))),
                Box::new(selected),
                span,
            ))
        }
    }
}

/// The builtin `name` typed `ty`, with no span (so no span-keyed retyping
/// replaces its type).
fn typed_builtin(name: &str, ty: Ty) -> core::Expr {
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

/// The conversion `from` (`fromInteger`/`fromRational`, of class `class`)
/// at the target type `target` of `fromIntegral`/`realToFrac`: from its
/// dictionary at a type variable, typed at a builtin number, or the
/// instance's at another concrete type.
fn conversion_at_target(
    ctx: &mut LowerContext,
    class: &str,
    from: &str,
    via: &Ty,
    target: &Ty,
    span: Span,
) -> Option<core::Expr> {
    if matches!(target, Ty::Var(_)) {
        if class == "Num" {
            let dict = num_dict_at_var(ctx, target, span)?;
            return select_num_method(ctx, dict, from, span);
        }
        let dict = class_dict_at_var(ctx, class, target)?;
        return ctx.select_method_from_dict(
            &dict,
            Symbol::intern(class),
            Symbol::intern(from),
            span,
        );
    }
    if !has_concrete_head(target) || !target.free_vars().is_empty() {
        return None;
    }
    if is_builtin_numeric_type(target) {
        return Some(typed_builtin(from, Ty::fun(via.clone(), target.clone())));
    }
    ctx.resolve_method_at_concrete_type(Symbol::intern(from), Symbol::intern(class), target, span)
}

/// An `Integral` or `Real` method, or a Prelude function defined through
/// them (`fromIntegral`, `realToFrac`, `even`, `odd`, `gcd`, `lcm`), at a
/// type variable with an `Integral`/`Real` dictionary in scope
/// (BHC-BRIEF-0011). The builtins compute on machine numbers, and `half ::
/// Integral a => a -> a` at a user type divided a constructor's address.
fn lower_integral_at_type_var(
    ctx: &mut LowerContext,
    name: Symbol,
    span: Span,
) -> Option<core::Expr> {
    if !bhc_types::integral_dicts_enabled() {
        return None;
    }
    let bare = name.as_str().rsplit('.').next()?;
    if !matches!(
        bare,
        "quot"
            | "rem"
            | "div"
            | "mod"
            | "quotRem"
            | "divMod"
            | "toInteger"
            | "toRational"
            | "fromIntegral"
            | "realToFrac"
            | "even"
            | "odd"
            | "gcd"
            | "lcm"
    ) {
        return None;
    }
    let occ = ctx.resolved_expr_ty_opt(span)?;
    let at = fun_arg(&occ)?;
    let integer = Ty::Con(TyCon::new(Symbol::intern("Integer"), Kind::Star));
    let rational = Ty::Con(TyCon::new(Symbol::intern("Rational"), Kind::Star));
    let app = |f: core::Expr, x: core::Expr| core::Expr::App(Box::new(f), Box::new(x), span);
    if matches!(bare, "toRational" | "realToFrac") {
        let real = real_dict_at_var(ctx, &at, span)?;
        let to_rational = select_from_dict_expr(ctx, real, "Real", "toRational", span)?;
        if bare == "toRational" {
            return Some(to_rational);
        }
        let target = fun_result(&occ)?;
        let from =
            conversion_at_target(ctx, "Fractional", "fromRational", &rational, &target, span)?;
        let x = ctx.fresh_var("$int_x", at, span);
        let body = app(from, app(to_rational, core::Expr::Var(x.clone(), span)));
        return Some(core::Expr::Lam(x, Box::new(body), span));
    }
    let dict = class_dict_at_var(ctx, "Integral", &at)?;
    let integral = Symbol::intern("Integral");
    if !matches!(bare, "fromIntegral" | "even" | "odd" | "gcd" | "lcm") {
        return ctx.select_method_from_dict(&dict, integral, Symbol::intern(bare), span);
    }
    let to_integer =
        ctx.select_method_from_dict(&dict, integral, Symbol::intern("toInteger"), span)?;
    let x = ctx.fresh_var("$int_x", at.clone(), span);
    let on = |v: &Var| app(to_integer.clone(), core::Expr::Var(v.clone(), span));
    match bare {
        "fromIntegral" => {
            let target = fun_result(&occ)?;
            let from = conversion_at_target(ctx, "Num", "fromInteger", &integer, &target, span)?;
            let body = app(from, on(&x));
            Some(core::Expr::Lam(x, Box::new(body), span))
        }
        "even" | "odd" => {
            let bool_ty = Ty::Con(TyCon::new(Symbol::intern("Bool"), Kind::Star));
            let body = app(typed_builtin(bare, Ty::fun(integer, bool_ty)), on(&x));
            Some(core::Expr::Lam(x, Box::new(body), span))
        }
        _ => {
            // gcd/lcm through Integer, back with the type's `fromInteger`.
            let num = first_fields(core::Expr::Var(dict.clone(), span), 2, span);
            let from = select_num_method(ctx, num, "fromInteger", span)?;
            let y = ctx.fresh_var("$int_y", at, span);
            let op = typed_builtin(
                bare,
                Ty::fun(integer.clone(), Ty::fun(integer.clone(), integer)),
            );
            let body = app(from, app(app(op, on(&x)), on(&y)));
            Some(core::Expr::Lam(
                x,
                Box::new(core::Expr::Lam(y, Box::new(body), span)),
                span,
            ))
        }
    }
}

/// The `Fractional` dictionary in scope for the type variable `ty`
/// (BHC-BRIEF-0011): the one registered for it, or, for an unresolved
/// variable, the one in scope.
fn fractional_dict_at_var(ctx: &LowerContext, ty: &Ty) -> Option<Var> {
    class_dict_at_var(ctx, "Fractional", ty)
}

/// The dictionary of the dictionary-passed numeric class `class` in scope
/// for the type variable `ty` (BHC-BRIEF-0011): the one registered for it,
/// or, for an unresolved variable, the one in scope.
fn class_dict_at_var(ctx: &LowerContext, class: &str, ty: &Ty) -> Option<Var> {
    if !bhc_types::numeric_class_dict_passed(class) || !matches!(ty, Ty::Var(_)) {
        return None;
    }
    let frac = Symbol::intern(class);
    if let Some(d) = ctx.lookup_dict_for_var_exact(frac, ty) {
        return Some(d);
    }
    let sig_var = ctx.to_signature_vars_pub(ty);
    let other_sig_var = ctx.current_binding_sig().is_some_and(|sig| {
        let in_sig =
            |t: &Ty| matches!(t, Ty::Var(v) if sig.free_vars().iter().any(|w| w.id == v.id));
        in_sig(&sig_var)
            && ctx.lookup_dict_args(frac).is_some_and(|args| match args {
                [a] => {
                    let a = ctx.to_signature_vars_pub(a);
                    in_sig(&a) && a != sig_var
                }
                _ => false,
            })
    });
    if other_sig_var {
        return None;
    }
    match ctx.lookup_dict_for(frac, &[sig_var]) {
        Ok(Some(d)) => Some(d),
        _ => None,
    }
}

/// A `Fractional` method at a type variable with a `Fractional` dictionary
/// in scope (BHC-BRIEF-0011): selected from it. The builtin `/` divides
/// machine doubles, and `avg :: Fractional a => [a] -> a` at a user type
/// divided two constructors' addresses.
fn lower_fractional_at_type_var(
    ctx: &mut LowerContext,
    name: Symbol,
    span: Span,
) -> Option<core::Expr> {
    if !bhc_types::fractional_dicts_enabled() {
        return None;
    }
    let bare = name.as_str().rsplit('.').next()?;
    if !matches!(bare, "/" | "recip" | "fromRational" | "realToFrac") {
        return None;
    }
    let occ = ctx.resolved_expr_ty_opt(span)?;
    let at = match bare {
        "fromRational" => fun_result(&occ)?,
        // From a concrete source only, as `fromIntegral`.
        "realToFrac"
            if fun_arg(&occ).is_some_and(|t| has_concrete_head(&t) && t.free_vars().is_empty()) =>
        {
            fun_result(&occ)?
        }
        "realToFrac" => return None,
        _ => fun_arg(&occ)?,
    };
    let dict = fractional_dict_at_var(ctx, &at)?;
    if bare == "realToFrac" {
        // realToFrac = fromRational . toRational
        let from_rational = ctx.select_method_from_dict(
            &dict,
            Symbol::intern("Fractional"),
            Symbol::intern("fromRational"),
            span,
        )?;
        let rational = Ty::Con(TyCon::new(Symbol::intern("Rational"), Kind::Star));
        let source = fun_arg(&occ).unwrap_or(Ty::Error);
        let x = ctx.fresh_var("$frac_r", source.clone(), span);
        let to_rational = core::Expr::Var(
            Var {
                name: Symbol::intern("toRational"),
                id: VarId::new(0),
                ty: Ty::fun(source.clone(), rational.clone()),
                checked_ty: Ty::fun(source, rational),
            },
            // No span, as `toInteger` under `fromIntegral`.
            Span::default(),
        );
        let app = |f: core::Expr, x: core::Expr| core::Expr::App(Box::new(f), Box::new(x), span);
        let body = app(
            from_rational,
            app(to_rational, core::Expr::Var(x.clone(), span)),
        );
        return Some(core::Expr::Lam(x, Box::new(body), span));
    }
    ctx.select_method_from_dict(
        &dict,
        Symbol::intern("Fractional"),
        Symbol::intern(bare),
        span,
    )
}

/// `method` of the `Num` dictionary `dict`, bound first so the selection is
/// from a variable.
fn select_num_method(
    ctx: &mut LowerContext,
    dict: core::Expr,
    method: &str,
    span: Span,
) -> Option<core::Expr> {
    let num = Symbol::intern("Num");
    let dv = match dict {
        core::Expr::Var(v, _) => v,
        other => {
            let dv = ctx.fresh_var("$num_dict", Ty::Error, span);
            let selected = ctx.select_method_from_dict(&dv, num, Symbol::intern(method), span)?;
            return Some(core::Expr::Let(
                Box::new(Bind::NonRec(dv, Box::new(other))),
                Box::new(selected),
                span,
            ));
        }
    };
    ctx.select_method_from_dict(&dv, num, Symbol::intern(method), span)
}

/// A `Num` method (or `subtract`) at a type variable with a `Num` dictionary
/// in scope (BHC-BRIEF-0011): selected from the dictionary. The type-directed
/// operators assume a machine number, and multiplied a user `Num` type's
/// values as raw words (`sq :: Num a => a -> a` at `V2`).
fn lower_num_at_type_var(ctx: &mut LowerContext, name: Symbol, span: Span) -> Option<core::Expr> {
    if !crate::dictionary::num_dicts_enabled() {
        return None;
    }
    let bare = name.as_str().rsplit('.').next()?;
    if !matches!(
        bare,
        "+" | "-"
            | "*"
            | "negate"
            | "abs"
            | "signum"
            | "fromInteger"
            | "subtract"
            | "sum"
            | "product"
            | "fromIntegral"
    ) {
        return None;
    }
    let occ = ctx.resolved_expr_ty_opt(span)?;
    let at = match bare {
        "fromInteger" => fun_result(&occ)?,
        // From a concrete source only: `toInteger` at a variable (`k :: b`
        // with a non-dictionary `Integral b`) is typed by the per-type
        // copies, which an occurrence built here would not follow.
        "fromIntegral"
            if fun_arg(&occ).is_some_and(|t| has_concrete_head(&t) && t.free_vars().is_empty()) =>
        {
            fun_result(&occ)?
        }
        "fromIntegral" => return None,
        // Over a list only: another `Foldable`'s keeps its own path.
        "sum" | "product" if fun_arg(&occ).is_some_and(|t| is_list_ty(&t)) => fun_result(&occ)?,
        "sum" | "product" => return None,
        _ => fun_arg(&occ)?,
    };
    let dict = num_dict_at_var(ctx, &at, span)?;
    let app = |f: core::Expr, x: core::Expr| core::Expr::App(Box::new(f), Box::new(x), span);
    match bare {
        // A left fold of the dictionary's `+`/`*` from its `fromInteger
        // 0`/`1`: the builtin `sum` adds machine numbers.
        "sum" | "product" => {
            let dv = ctx.fresh_var("$num_dict", Ty::Error, span);
            let (op, unit) = if bare == "sum" { ("+", 0) } else { ("*", 1) };
            let op =
                ctx.select_method_from_dict(&dv, Symbol::intern("Num"), Symbol::intern(op), span)?;
            let from_integer = ctx.select_method_from_dict(
                &dv,
                Symbol::intern("Num"),
                Symbol::intern("fromInteger"),
                span,
            )?;
            return Some(core::Expr::Let(
                Box::new(Bind::NonRec(dv, Box::new(dict))),
                Box::new(foldl_from(op, from_integer, unit, span)),
                span,
            ));
        }
        // fromIntegral = fromInteger . toInteger
        "fromIntegral" => {
            let from_integer = select_num_method(ctx, dict, "fromInteger", span)?;
            let integer = Ty::Con(TyCon::new(Symbol::intern("Integer"), Kind::Star));
            let source = fun_arg(&occ).unwrap_or(Ty::Error);
            // Typed, so a machine integer arrives as one. `toInteger` keeps
            // no span: at `fromIntegral`'s, its type was later replaced by
            // that occurrence's (`Int -> o`), and it passed the raw machine
            // integer on as the `Integer`.
            let x = ctx.fresh_var("$num_i", source.clone(), span);
            let to_integer = core::Expr::Var(
                Var {
                    name: Symbol::intern("toInteger"),
                    id: VarId::new(0),
                    ty: Ty::fun(source.clone(), integer.clone()),
                    checked_ty: Ty::fun(source, integer),
                },
                Span::default(),
            );
            let body = app(
                from_integer,
                app(to_integer, core::Expr::Var(x.clone(), span)),
            );
            return Some(core::Expr::Lam(x, Box::new(body), span));
        }
        _ => {}
    }
    if bare == "subtract" {
        // subtract a b = b - a
        let minus = select_num_method(ctx, dict, "-", span)?;
        let a = ctx.fresh_var("$sub_a", Ty::Error, span);
        let b = ctx.fresh_var("$sub_b", Ty::Error, span);
        let app = |f: core::Expr, x: core::Expr| core::Expr::App(Box::new(f), Box::new(x), span);
        let body = app(
            app(minus, core::Expr::Var(b.clone(), span)),
            core::Expr::Var(a.clone(), span),
        );
        return Some(core::Expr::Lam(
            a,
            Box::new(core::Expr::Lam(b, Box::new(body), span)),
            span,
        ));
    }
    select_num_method(ctx, dict, bare, span)
}

/// `(^)` whose base is a type variable with a `Num` dictionary
/// (BHC-BRIEF-0011) or a type the program gives its own `Num` instance, at a
/// builtin integral exponent: GHC's repeated squaring over that `Num`'s
/// `*`. Codegen's `^` multiplies machine numbers, and `Poly [1, 2] ^ 3`
/// multiplied two constructors' addresses.
fn lower_power_at_user_num(ctx: &mut LowerContext, def_ref: &DefRef) -> Option<core::Expr> {
    if ctx.is_local_value_def(def_ref.def_id) {
        return None;
    }
    let name = ctx.lookup_var(def_ref.def_id)?.name;
    let op = name
        .as_str()
        .strip_prefix("Prelude.")
        .unwrap_or(name.as_str());
    if !matches!(op, "^" | "^^") {
        return None;
    }
    let span = def_ref.span;
    let occ = ctx.resolved_expr_ty_opt(span)?;
    let Ty::Fun(base, rest) = &occ else {
        return None;
    };
    let Ty::Fun(exp, _) = rest.as_ref() else {
        return None;
    };
    let exp = ctx.expand_type_aliases(exp);
    let integral = matches!(&exp, Ty::Con(c) if matches!(c.name.as_str(),
        "Int" | "Integer" | "Word" | "Int8" | "Int16" | "Int32" | "Int64"
            | "Word8" | "Word16" | "Word32" | "Word64"));
    let base = ctx.expand_type_aliases(base);
    if !integral {
        return power_at_user_exponent(ctx, op, &base, &exp, span);
    }
    if op != "^" {
        return None;
    }
    let (mul, from_integer) = if let Some(dict) = num_dict_at_var(ctx, &base, span) {
        (
            select_num_method(ctx, dict.clone(), "*", span)?,
            select_num_method(ctx, dict, "fromInteger", span)?,
        )
    } else if has_concrete_head(&base) && !is_builtin_numeric_type(&base) {
        (
            user_num_method(ctx, &base, "*", span)?,
            user_num_method(ctx, &base, "fromInteger", span)?,
        )
    } else {
        return None;
    };
    Some(ghc_power(ctx, mul, from_integer, &exp, span))
}

/// `x ^ n` whose exponent has the program's own `Integral` instance (`3 ^ D
/// 4` for `data D = D Integer`, base's `Natural`): `x ^ toInteger n`, the
/// exponent converted by that instance. Codegen's `^` took the constructor
/// for a machine word and crashed (a newtype exponent only worked at a
/// builtin base, being its field at runtime).
///
/// `x ^^ n` at a builtin floating base likewise: codegen's `^^` at
/// `fromInteger (toInteger n) :: Int`.
fn power_at_user_exponent(
    ctx: &mut LowerContext,
    op: &str,
    base: &Ty,
    exp: &Ty,
    span: Span,
) -> Option<core::Expr> {
    if !has_concrete_head(exp) || is_builtin_numeric_type(exp) {
        return None;
    }
    if op == "^^" && !is_builtin_numeric_type(base) {
        return None;
    }
    let integral = Symbol::intern("Integral");
    let to_integer = {
        let direct = ctx
            .class_registry()
            .resolve_instance(integral, exp)
            .filter(|(inst, _)| numeric_instance_callable(ctx, "Integral", inst))
            .and_then(|(inst, _)| inst.methods.get(&Symbol::intern("toInteger")).copied())
            .and_then(|id| ctx.lookup_var(id).cloned())
            .map(|v| core::Expr::Var(v, span));
        direct.or_else(|| {
            ctx.resolve_method_at_concrete_type(Symbol::intern("toInteger"), integral, exp, span)
        })?
    };
    let integer = Ty::Con(TyCon::new(Symbol::intern("Integer"), Kind::Star));
    let builtin = |name: &str, ty: Ty| {
        core::Expr::Var(
            Var {
                name: Symbol::intern(name),
                id: VarId::new(0),
                ty,
                checked_ty: Ty::Error,
            },
            span,
        )
    };
    let app = |f: core::Expr, a: core::Expr| core::Expr::App(Box::new(f), Box::new(a), span);
    if op == "^^" {
        let int = Ty::Con(TyCon::new(Symbol::intern("Int"), Kind::Star));
        let x = ctx.fresh_var("$pow_base", base.clone(), span);
        let n = ctx.fresh_var("$pow_exp", exp.clone(), span);
        let as_int = app(
            builtin("fromInteger", Ty::fun(integer.clone(), int.clone())),
            app(to_integer, core::Expr::Var(n.clone(), span)),
        );
        let body = app(
            app(
                builtin("^^", Ty::fun(base.clone(), Ty::fun(int, base.clone()))),
                core::Expr::Var(x.clone(), span),
            ),
            as_int,
        );
        return Some(core::Expr::Lam(
            x,
            Box::new(core::Expr::Lam(n, Box::new(body), span)),
            span,
        ));
    }
    let power = if let Some(dict) = num_dict_at_var(ctx, base, span) {
        let mul = select_num_method(ctx, dict.clone(), "*", span)?;
        let from_integer = select_num_method(ctx, dict, "fromInteger", span)?;
        ghc_power(ctx, mul, from_integer, &integer, span)
    } else if has_concrete_head(base) && !is_builtin_numeric_type(base) {
        let mul = user_num_method(ctx, base, "*", span)?;
        let from_integer = user_num_method(ctx, base, "fromInteger", span)?;
        ghc_power(ctx, mul, from_integer, &integer, span)
    } else if is_builtin_numeric_type(base) {
        // The builtin `^`, typed at the `Integer` exponent codegen reads.
        builtin(
            "^",
            Ty::fun(base.clone(), Ty::fun(integer.clone(), base.clone())),
        )
    } else {
        return None;
    };
    let x = ctx.fresh_var("$pow_base", base.clone(), span);
    let n = ctx.fresh_var("$pow_exp", exp.clone(), span);
    let body = app(
        app(power, core::Expr::Var(x.clone(), span)),
        app(to_integer, core::Expr::Var(n.clone(), span)),
    );
    Some(core::Expr::Lam(
        x,
        Box::new(core::Expr::Lam(n, Box::new(body), span)),
        span,
    ))
}

/// `method` of the program's `Num` instance at the concrete type `t`: the
/// instance's own definition, or, when its context takes a dictionary, the
/// method of the instance's dictionary.
fn user_num_method(ctx: &mut LowerContext, t: &Ty, method: &str, span: Span) -> Option<core::Expr> {
    let num = Symbol::intern("Num");
    let direct = {
        let (inst, _) = ctx.class_registry().resolve_instance(num, t)?;
        numeric_instance_callable(ctx, "Num", inst)
            .then(|| inst.methods.get(&Symbol::intern(method)).copied())
            .flatten()
    };
    if let Some(v) = direct.and_then(|id| ctx.lookup_var(id).cloned()) {
        return Some(core::Expr::Var(v, span));
    }
    ctx.resolve_method_at_concrete_type(Symbol::intern(method), num, t, span)
}

/// GHC's `(^)` (`GHC.Real`) over `mul` and `fromInteger`, at the exponent
/// type `exp`:
///
/// ```text
/// \x0 y0 -> if y0 < 0 then error "Negative exponent"
///           else if y0 == 0 then fromInteger 1 else f x0 y0
///   where f x y | even y = f (x * x) (y `quot` 2)
///               | y == 1 = x
///               | otherwise = g (x * x) (y `quot` 2) x
///         g x y z | even y = g (x * x) (y `quot` 2) z
///                 | y == 1 = x * z
///                 | otherwise = g (x * x) (y `quot` 2) (x * z)
/// ```
///
/// The same multiplications in the same order, so a floating base rounds
/// as GHC's does.
fn ghc_power(
    ctx: &mut LowerContext,
    mul: core::Expr,
    from_integer: core::Expr,
    exp: &Ty,
    span: Span,
) -> core::Expr {
    let boolean = Ty::Con(TyCon::new(Symbol::intern("Bool"), Kind::Star));
    let integer = Ty::Con(TyCon::new(Symbol::intern("Integer"), Kind::Star));
    let builtin = |name: &str, ty: Ty| {
        core::Expr::Var(
            Var {
                name: Symbol::intern(name),
                id: VarId::new(0),
                ty,
                checked_ty: Ty::Error,
            },
            span,
        )
    };
    let app = |f: core::Expr, x: core::Expr| core::Expr::App(Box::new(f), Box::new(x), span);
    let lit = |n: i128| match exp {
        Ty::Con(c) if c.name.as_str() == "Integer" => {
            core::Expr::Lit(Literal::Integer(n), exp.clone(), span)
        }
        _ => core::Expr::Lit(Literal::Int(n as i64), exp.clone(), span),
    };
    let cmp = |op: &str, y: &Var, n: i128| {
        app(
            app(
                builtin(
                    op,
                    Ty::fun(exp.clone(), Ty::fun(exp.clone(), boolean.clone())),
                ),
                core::Expr::Var(y.clone(), span),
            ),
            lit(n),
        )
    };
    let even = |y: &Var| {
        app(
            builtin("even", Ty::fun(exp.clone(), boolean.clone())),
            core::Expr::Var(y.clone(), span),
        )
    };
    let half = |y: &Var| {
        app(
            app(
                builtin(
                    "quot",
                    Ty::fun(exp.clone(), Ty::fun(exp.clone(), exp.clone())),
                ),
                core::Expr::Var(y.clone(), span),
            ),
            lit(2),
        )
    };
    let times = |a: core::Expr, b: core::Expr| app(app(mul.clone(), a), b);
    let v = |x: &Var| core::Expr::Var(x.clone(), span);

    let f = ctx.fresh_var("$pow_f", Ty::Error, span);
    let g = ctx.fresh_var("$pow_g", Ty::Error, span);
    // f x y
    let (fx, fy) = (
        ctx.fresh_var("$pow_x", Ty::Error, span),
        ctx.fresh_var("$pow_y", exp.clone(), span),
    );
    let f_body = make_if_expr(
        even(&fy),
        app(app(v(&f), times(v(&fx), v(&fx))), half(&fy)),
        make_if_expr(
            cmp("==", &fy, 1),
            v(&fx),
            app(app(app(v(&g), times(v(&fx), v(&fx))), half(&fy)), v(&fx)),
            span,
        ),
        span,
    );
    let f_rhs = core::Expr::Lam(
        fx,
        Box::new(core::Expr::Lam(fy, Box::new(f_body), span)),
        span,
    );
    // g x y z
    let (gx, gy, gz) = (
        ctx.fresh_var("$pow_x", Ty::Error, span),
        ctx.fresh_var("$pow_y", exp.clone(), span),
        ctx.fresh_var("$pow_z", Ty::Error, span),
    );
    let g_body = make_if_expr(
        even(&gy),
        app(app(app(v(&g), times(v(&gx), v(&gx))), half(&gy)), v(&gz)),
        make_if_expr(
            cmp("==", &gy, 1),
            times(v(&gx), v(&gz)),
            app(
                app(app(v(&g), times(v(&gx), v(&gx))), half(&gy)),
                times(v(&gx), v(&gz)),
            ),
            span,
        ),
        span,
    );
    let g_rhs = core::Expr::Lam(
        gx,
        Box::new(core::Expr::Lam(
            gy,
            Box::new(core::Expr::Lam(gz, Box::new(g_body), span)),
            span,
        )),
        span,
    );
    // \x0 y0 -> …
    let (x0, y0) = (
        ctx.fresh_var("$pow_x0", Ty::Error, span),
        ctx.fresh_var("$pow_y0", exp.clone(), span),
    );
    let one = app(
        from_integer,
        core::Expr::Lit(Literal::Integer(1), integer, span),
    );
    let negative = app(
        builtin("error", Ty::Error),
        core::Expr::Lit(
            Literal::String(Symbol::intern("Negative exponent")),
            Ty::Error,
            span,
        ),
    );
    let body = make_if_expr(
        cmp("<", &y0, 0),
        negative,
        make_if_expr(
            cmp("==", &y0, 0),
            one,
            app(app(v(&f), v(&x0)), v(&y0)),
            span,
        ),
        span,
    );
    let body = core::Expr::Let(
        Box::new(Bind::Rec(vec![(f, Box::new(f_rhs)), (g, Box::new(g_rhs))])),
        Box::new(body),
        span,
    );
    core::Expr::Lam(
        x0,
        Box::new(core::Expr::Lam(y0, Box::new(body), span)),
        span,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lower_literal() {
        let lit = Lit::Int(42);
        let result = lower_lit(&lit, Span::default());
        assert!(result.is_ok());
    }

    #[test]
    fn test_lower_tuple() {
        let mut ctx = LowerContext::new();
        let elems = vec![
            hir::Expr::Lit(Lit::Int(1), Span::default()),
            hir::Expr::Lit(Lit::Int(2), Span::default()),
        ];
        let result = lower_tuple(&mut ctx, &elems, Span::default());
        assert!(result.is_ok());
    }

    #[test]
    fn test_lower_list() {
        let mut ctx = LowerContext::new();
        let elems = vec![
            hir::Expr::Lit(Lit::Int(1), Span::default()),
            hir::Expr::Lit(Lit::Int(2), Span::default()),
        ];
        let result = lower_list(&mut ctx, &elems, Span::default());
        assert!(result.is_ok());
    }
}
