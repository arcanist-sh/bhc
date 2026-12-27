//! Pattern type checking.
//!
//! This module handles type inference and checking for patterns.
//! Patterns introduce bindings into scope and must be checked against
//! their expected types.
//!
//! ## Pattern Types
//!
//! - `_` (wildcard): Matches any type
//! - `x` (variable): Binds x to the matched type
//! - `42` (literal): Must match the literal's type
//! - `Con p1 p2` (constructor): Deconstructs the type
//! - `x@p` (as-pattern): Binds x and matches p
//! - `p :: T` (annotated): Constrains pattern type

use bhc_hir::{Lit, Pat};
use bhc_types::{Scheme, Ty};

use crate::context::TyCtxt;

/// Record the type a pattern's constructor has there. Lowering reads off it
/// what the dictionaries of an existential constructor are for; an imported
/// one's scheme does not show its context, so any with a type variable is
/// recorded.
fn record_constructor_ty(ctx: &mut TyCtxt, def_ref: &bhc_hir::DefRef, con_ty: &Ty) {
    if matches!(con_ty, Ty::Fun(..)) && !con_ty.free_vars().is_empty() {
        ctx.expr_types.insert(def_ref.span, con_ty.clone());
    }
}

/// Infer the type of a pattern, adding bindings to the environment.
///
/// Returns the type that values matching this pattern must have.
pub fn infer_pattern(ctx: &mut TyCtxt, pat: &Pat) -> Ty {
    match pat {
        Pat::Wild(_) => {
            // Wildcard matches anything
            ctx.fresh_ty()
        }

        Pat::Var(name, def_id, _span) => {
            // Check if there's an existing Forall binding (from rank-2 pre-binding).
            // If so, preserve it and return a fresh type that will be unified later.
            if let Some(existing) = ctx.env.lookup_def_id(*def_id) {
                if !existing.vars.is_empty() {
                    // Rank-2 pre-binding: preserve the polymorphic scheme
                    let ty = ctx.fresh_ty();
                    ctx.env.insert_local(*name, Scheme::mono(ty.clone()));
                    return ty;
                }
            }
            // Variable pattern: create fresh type and bind
            let ty = ctx.fresh_ty();
            let scheme = Scheme::mono(ty.clone());
            // Bind by name (for nested pattern lookups) and by DefId (for
            // expression variable lookups)
            ctx.env.insert_pattern_var(*name, *def_id, scheme);
            ty
        }

        Pat::Lit(lit, span) => {
            // A numeric literal pattern is overloaded exactly like a numeric
            // literal expression: `Num a => a` (resp. `Fractional a => a`), NOT
            // a monomorphic `Int`/`Float`. Otherwise `Just 0` matched against
            // `Maybe Double`, or `case w of (0 :: Double) -> ..`, fails with
            // `expected Double, found Int`.
            match lit {
                Lit::Int(_) => {
                    let ty = ctx.fresh_ty();
                    ctx.emit_constraint(bhc_intern::Symbol::intern("Num"), ty.clone(), *span);
                    // Recorded so lowering can tell an `Integer` literal
                    // pattern (a bignum comparison) from an `Int` one (#57).
                    ctx.expr_types.insert(*span, ty.clone());
                    ctx.literal_pattern_tys.push(ty.clone());
                    ty
                }
                Lit::Float(_) => {
                    let ty = ctx.fresh_ty();
                    ctx.emit_constraint(
                        bhc_intern::Symbol::intern("Fractional"),
                        ty.clone(),
                        *span,
                    );
                    ty
                }
                _ => infer_lit_type(ctx, lit),
            }
        }

        Pat::Con(def_ref, sub_pats, span) => {
            // Constructor pattern: look up constructor type and unify
            let scheme = ctx
                .env
                .lookup_data_con_by_id(def_ref.def_id)
                .map(|i| i.scheme.clone());
            if let Some(s) = scheme {
                // For existential constructors (scheme has constraints),
                // use instantiate_as_given so constraints become available
                // as evidence in the case alternative body, rather than
                // being emitted as wanted constraints.
                let con_ty = if s.constraints.is_empty() {
                    ctx.instantiate(&s)
                } else {
                    ctx.instantiate_as_given(&s)
                };
                record_constructor_ty(ctx, def_ref, &con_ty);

                // The constructor type should be: arg1 -> arg2 -> ... -> result
                // We need to unify sub-pattern types with arguments
                unify_constructor_pattern(ctx, &con_ty, sub_pats, *span)
            } else {
                // Constructor not found, return error type
                crate::diagnostics::emit_unbound_constructor(ctx, def_ref.def_id, *span);
                Ty::Error
            }
        }

        Pat::RecordCon(def_ref, field_pats, span) => {
            // Record constructor pattern: look up constructor type and unify by field name
            let scheme = ctx
                .env
                .lookup_data_con_by_id(def_ref.def_id)
                .map(|i| i.scheme.clone());
            if let Some(s) = scheme {
                // Instantiate: use given-mode for existential constructors
                let con_ty = if s.constraints.is_empty() {
                    ctx.instantiate(&s)
                } else {
                    ctx.instantiate_as_given(&s)
                };
                record_constructor_ty(ctx, def_ref, &con_ty);

                // Extract the result type from the constructor type
                // Con type is: T1 -> T2 -> ... -> Tn -> Result
                let mut result_ty = con_ty.clone();
                while let Ty::Fun(_, ret) = result_ty {
                    result_ty = (*ret).clone();
                }

                // Try to get field definitions for name-based matching
                if let Some(field_defs) = ctx.get_con_fields(def_ref.def_id) {
                    // Extract field types from the instantiated constructor type
                    let mut expected_field_types = Vec::new();
                    let mut current = &con_ty;
                    while let Ty::Fun(arg, ret) = current {
                        expected_field_types.push(arg.as_ref().clone());
                        current = ret.as_ref();
                    }

                    // Build name -> type map
                    let field_type_map: std::collections::HashMap<bhc_intern::Symbol, Ty> =
                        field_defs
                            .iter()
                            .zip(expected_field_types.iter())
                            .map(|((name, _), ty)| (*name, ty.clone()))
                            .collect();

                    // Check each field pattern against its expected type
                    for fp in field_pats {
                        let pat_ty = infer_pattern(ctx, &fp.pat);
                        if let Some(expected) = field_type_map.get(&fp.name) {
                            ctx.unify(&pat_ty, expected, fp.span);
                        }
                        // If field name not found, we silently accept it (could be a record wildcard)
                    }
                } else {
                    // No field definitions available, just infer types for patterns
                    for fp in field_pats {
                        infer_pattern(ctx, &fp.pat);
                    }
                }

                result_ty
            } else {
                // Constructor not found, return error type
                crate::diagnostics::emit_unbound_constructor(ctx, def_ref.def_id, *span);
                Ty::Error
            }
        }

        Pat::As(name, def_id, inner, _span) => {
            // As-pattern: bind name and check inner pattern
            let ty = infer_pattern(ctx, inner);
            let scheme = Scheme::mono(ty.clone());
            // Bind by name (for nested pattern lookups) and by DefId (for
            // expression variable lookups)
            ctx.env.insert_pattern_var(*name, *def_id, scheme);
            ty
        }

        Pat::Or(left, right, span) => {
            // Or-pattern: both branches must have same type
            let left_ty = infer_pattern(ctx, left);
            let right_ty = infer_pattern(ctx, right);
            ctx.unify(&left_ty, &right_ty, *span);
            left_ty
        }

        Pat::Ann(inner, ty, _span) => {
            // Annotated pattern: check inner against annotation.
            // If ScopedTypeVariables is enabled, resolve scoped type variables
            // in the annotation type.
            let resolved_ty = if ctx.scoped_type_variables {
                ctx.resolve_scoped_type_vars(ty)
            } else {
                ty.clone()
            };
            check_pattern(ctx, inner, &resolved_ty);
            resolved_ty
        }

        Pat::View(view_expr, result_pat, _span) => {
            // View pattern: (f -> pat) means f is applied to the scrutinee,
            // and the result is matched against pat.
            // The scrutinee type is the input of f, the result type matches pat.
            let scrutinee_ty = ctx.fresh_ty();
            let result_ty = infer_pattern(ctx, result_pat);
            let view_fn_ty = Ty::Fun(Box::new(scrutinee_ty.clone()), Box::new(result_ty));
            let inferred_view_ty = crate::infer::infer_expr(ctx, view_expr);
            ctx.unify(&inferred_view_ty, &view_fn_ty, view_expr.span());
            scrutinee_ty
        }

        Pat::Error(_) => Ty::Error,
    }
}

/// Check a pattern against an expected type.
///
/// Unifies the pattern's inferred type with the expected type and
/// adds bindings to the environment.
pub fn check_pattern(ctx: &mut TyCtxt, pat: &Pat, expected: &Ty) {
    let span = pat.span();
    let inferred = infer_pattern(ctx, pat);
    ctx.unify(&inferred, expected, span);
}

/// Unify a constructor pattern's arguments with a constructor type.
///
/// Given a constructor type like `a -> b -> T a b` and patterns `[p1, p2]`,
/// unifies `p1`'s type with `a`, `p2`'s type with `b`, and returns `T a b`.
fn unify_constructor_pattern(
    ctx: &mut TyCtxt,
    con_ty: &Ty,
    sub_pats: &[Pat],
    span: bhc_span::Span,
) -> Ty {
    let mut current_ty = con_ty.clone();
    let mut pat_iter = sub_pats.iter();
    let mut matched_any_arrows = false;

    // Peel off function arrows, matching each argument with a pattern
    while let Ty::Fun(arg_ty, result_ty) = current_ty {
        matched_any_arrows = true;
        match pat_iter.next() {
            Some(pat) => {
                check_pattern(ctx, pat, &arg_ty);
                current_ty = *result_ty;
            }
            None => {
                // More arguments in type than patterns (partial application in pattern)
                // This is unusual but we'll return the remaining function type
                return Ty::Fun(arg_ty, result_ty);
            }
        }
    }

    // Check for extra patterns
    if pat_iter.next().is_some() {
        // Only emit error if we actually matched some function arrows.
        // If the constructor had arity 0 (no function arrows), this might be a
        // record pattern where field types aren't known (e.g., external types).
        // In that case, infer fresh types for remaining patterns silently.
        if matched_any_arrows {
            crate::diagnostics::emit_too_many_pattern_args(ctx, span);
        } else {
            // Infer fresh types for all sub-patterns (record-style pattern with unknown fields)
            for pat in sub_pats {
                infer_pattern(ctx, pat);
            }
        }
    }

    current_ty
}

/// Infer the type of a literal.
fn infer_lit_type(ctx: &mut TyCtxt, lit: &Lit) -> Ty {
    match lit {
        Lit::Int(_) => ctx.builtins.int_ty.clone(),
        Lit::Float(_) => ctx.builtins.float_ty.clone(),
        Lit::Char(_) => ctx.builtins.char_ty.clone(),
        Lit::String(_) => {
            if ctx.overloaded_strings {
                // With OverloadedStrings, string patterns have type `IsString a => a`

                ctx.fresh_ty()
            } else {
                ctx.builtins.string_ty.clone()
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bhc_intern::Symbol;
    use bhc_span::{FileId, Span};

    fn test_context() -> TyCtxt {
        let mut ctx = TyCtxt::new(FileId::new(0));
        ctx.register_builtins();
        ctx
    }

    #[test]
    fn test_wildcard_pattern() {
        let mut ctx = test_context();
        let pat = Pat::Wild(Span::DUMMY);

        let ty = infer_pattern(&mut ctx, &pat);

        // Should be a fresh type variable
        assert!(matches!(ty, Ty::Var(_)));
    }

    #[test]
    fn test_var_pattern() {
        use bhc_hir::DefId;
        use bhc_index::Idx;

        let mut ctx = test_context();
        let x = Symbol::intern("x");
        let def_id = DefId::new(1000); // Dummy DefId for test
        let pat = Pat::Var(x, def_id, Span::DUMMY);

        let ty = infer_pattern(&mut ctx, &pat);

        // x should be bound in environment (by name)
        let scheme = ctx.env.lookup_local(x).unwrap();
        assert_eq!(scheme.ty, ty);

        // Also bound by DefId
        let scheme_by_id = ctx.env.lookup_global(def_id).unwrap();
        assert_eq!(scheme_by_id.ty, ty);
    }

    #[test]
    fn test_lit_pattern() {
        let mut ctx = test_context();
        let pat = Pat::Lit(Lit::Int(42), Span::DUMMY);

        let ty = infer_pattern(&mut ctx, &pat);

        // A numeric literal pattern is overloaded (`Num a => a`): a fresh type
        // variable, not a monomorphic `Int`, so it can match e.g. `Double`.
        assert!(
            matches!(ty, Ty::Var(_)),
            "expected an overloaded (fresh-var) numeric literal type, got {ty:?}"
        );
    }

    #[test]
    fn test_as_pattern() {
        use bhc_hir::DefId;
        use bhc_index::Idx;

        let mut ctx = test_context();
        let x = Symbol::intern("x");
        let def_id = DefId::new(1001); // Dummy DefId for test
        let inner = Box::new(Pat::Lit(Lit::Int(42), Span::DUMMY));
        let pat = Pat::As(x, def_id, inner, Span::DUMMY);

        let ty = infer_pattern(&mut ctx, &pat);

        // Type is the overloaded numeric literal's fresh variable.
        assert!(
            matches!(ty, Ty::Var(_)),
            "expected an overloaded (fresh-var) numeric literal type, got {ty:?}"
        );

        // x is bound (by name and by DefId) to that same type.
        let scheme = ctx.env.lookup_local(x).unwrap();
        assert_eq!(scheme.ty, ty);
        let scheme_by_id = ctx.env.lookup_global(def_id).unwrap();
        assert_eq!(scheme_by_id.ty, ty);
    }
}
