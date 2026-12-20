//! Type inference for expressions (Algorithm W).
//!
//! This module implements the core type inference algorithm for HIR
//! expressions. It follows Algorithm W from Hindley-Milner type inference
//! with extensions for Haskell-specific constructs.
//!
//! ## Algorithm Overview
//!
//! 1. **Literals**: Return the literal's type
//! 2. **Variables**: Instantiate the variable's type scheme
//! 3. **Application**: Infer function and argument, unify with fresh result
//! 4. **Lambda**: Infer body with parameter bindings, build function type
//! 5. **Let**: Infer binding, generalize, then infer body

use bhc_hir::DefId;
use bhc_hir::{Binding, CaseAlt, Expr, Lit};
use bhc_intern::Symbol;
use bhc_types::{Constraint, Scheme, Ty};
use rustc_hash::FxHashMap;

use crate::context::TyCtxt;
use crate::diagnostics;
use crate::instantiate::substitute;

/// Infer the type of an expression.
///
/// This is the main entry point for expression type inference.
/// Returns the inferred type (which may contain type variables).
#[allow(clippy::too_many_lines)]
pub fn infer_expr(ctx: &mut TyCtxt, expr: &Expr) -> Ty {
    let ty = infer_expr_compute(ctx, expr);
    // Record this node's type for typed Core IR (spec/BHC-BRIEF-0002), keyed by
    // source span. `into_typed_module` applies the final substitution to the
    // stored (possibly-unsolved) type. Recording the parent after its children
    // means the outer node wins if a desugared child shares its span.
    ctx.expr_types.insert(expr.span(), ty.clone());
    ty
}

fn infer_expr_compute(ctx: &mut TyCtxt, expr: &Expr) -> Ty {
    match expr {
        Expr::Lit(lit, span) => infer_lit(ctx, lit, *span),

        Expr::Var(def_ref) => {
            // Look up variable and instantiate its type scheme
            let scheme = ctx.env.lookup_def_id(def_ref.def_id).cloned();
            if let Some(s) = scheme {
                let result = if ctx.local_num_abstracted.contains(&def_ref.def_id) {
                    instantiate_emitting_num(ctx, &s, def_ref.span)
                } else if ctx.local_fractional_vars.contains_key(&def_ref.def_id) {
                    instantiate_fractional_local(ctx, &s, def_ref)
                } else {
                    ctx.instantiate(&s)
                };
                if let Some(class) = ctx.local_class_methods.get(&def_ref.def_id).copied() {
                    record_class_method_use(ctx, class, def_ref, &result);
                }
                if let Some((class, of_result)) = ctx.class_op_defs.get(&def_ref.def_id).copied() {
                    // `mempty` is not a function: the class applies to its
                    // whole type, so `mempty :: Int` is checked at `Int`.
                    let whole;
                    let operand = match &result {
                        Ty::Fun(argument, returned) => {
                            Some(if of_result { returned } else { argument })
                        }
                        other if of_result => {
                            whole = Box::new(other.clone());
                            Some(&whole)
                        }
                        _ => None,
                    };
                    if let Some(operand) = operand {
                        if matches!(class, "Fractional" | "Floating" | "RealFrac" | "RealFloat") {
                            ctx.fractional_operands.push(operand.as_ref().clone());
                        }
                        // A wanted constraint, as a user class method's: the
                        // builtin `/`'s scheme has none, so `avg xs = sum xs /
                        // fromIntegral (length xs)` generalized to `[a] -> a`,
                        // `avg [1,2,3,4]` defaulted to `Integer` and printed
                        // `2`; `half x = x / 2` (`Num a`, from the literal)
                        // printed `half 5` as a Double's bits.
                        // The superclass for the other classes of fractional
                        // numbers, which are not dictionary-passed.
                        if matches!(class, "Fractional" | "Floating" | "RealFrac" | "RealFloat")
                            && bhc_types::numeric_class_dict_passed("Fractional")
                        {
                            ctx.emit_constraint_multi(
                                Symbol::intern("Fractional"),
                                vec![operand.as_ref().clone()],
                                def_ref.span,
                            );
                        }
                        ctx.class_op_uses
                            .push((class, operand.as_ref().clone(), def_ref.span));
                    }
                }
                // For rank-2: if the result resolves to a Forall type (e.g., a lambda
                // parameter with type `forall a. a -> a`), instantiate it so each use
                // gets independent type variables.
                let resolved = ctx.subst.apply(&result);
                if let Ty::Forall(vars, body) = resolved {
                    let inner = Scheme::poly(vars, *body);
                    ctx.instantiate(&inner)
                } else if let Some(instantiated) = instantiate_result(ctx, &resolved) {
                    instantiated
                } else {
                    result
                }
            } else {
                diagnostics::emit_unbound_var(ctx, def_ref.def_id, def_ref.span);
                Ty::Error
            }
        }

        Expr::Con(def_ref) => {
            // Look up data constructor
            let scheme = ctx
                .env
                .lookup_data_con_by_id(def_ref.def_id)
                .map(|i| i.scheme.clone())
                // Some builtin newtype constructors are registered only as
                // VALUES with a constructor-shaped scheme (`Identity ::
                // a -> Identity a`, DefId 10000). An expression use resolves
                // to that DefId, which the data-con registry doesn't know —
                // fall back to the value scheme (constructors are functions).
                .or_else(|| ctx.env.lookup_def_id(def_ref.def_id).cloned());
            if let Some(s) = scheme {
                ctx.instantiate(&s)
            } else {
                diagnostics::emit_unbound_constructor(ctx, def_ref.def_id, def_ref.span);
                Ty::Error
            }
        }

        Expr::App(func, arg, span) => {
            let func_ty = infer_expr(ctx, func);

            // Check if the function type expects a higher-rank (forall) argument.
            // Resolve through substitution to see the actual structure.
            let resolved_func = ctx.subst.apply(&func_ty);
            if let Ty::Fun(ref expected_arg, ref expected_ret) = resolved_func {
                if matches!(expected_arg.as_ref(), Ty::Forall(..)) {
                    // Higher-rank argument: use subsumption instead of plain unification.
                    // The argument must be at least as polymorphic as expected.
                    let arg_ty = infer_expr(ctx, arg);
                    subsume_polymorphic_arg(ctx, &arg_ty, expected_arg, *span);
                    return expected_ret.as_ref().clone();
                }
            }

            // A lambda passed where its parameter is expected to be
            // polymorphic (`mask $ \restore -> …`, with `restore :: forall a.
            // IO a -> IO a`) must see that type while its body is inferred,
            // or the first use fixes the parameter to one type.
            if let (Ty::Fun(expected_arg, _), Expr::Lam(pats, _, _)) =
                (ctx.subst.apply_resolved(&func_ty), arg.as_ref())
            {
                prebind_rank2_lambda_params(ctx, pats, &expected_arg);
            }

            // Standard case: infer argument type and unify
            let arg_ty = infer_expr(ctx, arg);
            let result_ty = ctx.fresh_ty();
            let expected_func_ty = Ty::fun(arg_ty.clone(), result_ty.clone());
            ctx.unify(&func_ty, &expected_func_ty, *span);

            // `try` is typed `a -> b` (it may be Parsec's); applied to an IO
            // action it is Control.Exception's, and `Right v`'s `v` needs
            // the action's result type (`print v` printed an address). The
            // monad may be known only later (`try (return x)`), so the
            // application is looked at again when its binding is checked.
            if let Expr::Var(def_ref) = func.as_ref() {
                if ctx.exception_try_defs.contains(&def_ref.def_id)
                    && !ctx.refine_exception_try(&arg_ty, &result_ty, *span)
                {
                    ctx.pending_try_apps
                        .push((arg_ty, result_ty.clone(), *span));
                }
            }

            result_ty
        }

        Expr::Lam(pats, body, _span) => {
            // Enter scope for lambda bindings
            ctx.env.push_scope();

            // Infer types for each pattern (left to right)
            let mut arg_types = Vec::new();
            for pat in pats {
                let pat_ty = ctx.infer_pattern(pat);
                arg_types.push(pat_ty);
            }

            // Infer body type
            let body_ty = infer_expr(ctx, body);

            // Exit lambda scope
            ctx.env.pop_scope();

            // Build function type: arg1 -> arg2 -> ... -> body
            arg_types
                .into_iter()
                .rev()
                .fold(body_ty, |acc, arg_ty| Ty::fun(arg_ty, acc))
        }

        Expr::Let(bindings, body, _span) => {
            use bhc_hir::{DefId, Pat};

            // Where this group's uses of the standard classes' operations
            // start (`abstract_local_num_constraints`).
            let class_op_start = ctx.class_op_uses.len();
            let literal_pattern_start = ctx.literal_pattern_tys.len();

            // Enter scope for let bindings
            ctx.env.push_scope();

            // For recursive let bindings (Haskell's default), we need to:
            // 1. Pre-register all binding variables with fresh type variables
            // 2. Infer the RHS types (which can now reference other bindings)
            // 3. Unify and generalize

            // Helper to extract (name, def_id) pairs from a pattern
            fn extract_var_ids(pat: &Pat, out: &mut Vec<(Symbol, DefId)>) {
                match pat {
                    Pat::Var(name, def_id, _) => out.push((*name, *def_id)),
                    Pat::As(name, def_id, inner, _) => {
                        out.push((*name, *def_id));
                        extract_var_ids(inner, out);
                    }
                    Pat::Con(_, sub_pats, _) => {
                        for p in sub_pats {
                            extract_var_ids(p, out);
                        }
                    }
                    Pat::RecordCon(_, field_pats, _) => {
                        for fp in field_pats {
                            extract_var_ids(&fp.pat, out);
                        }
                    }
                    Pat::Ann(inner, _, _) | Pat::View(_, inner, _) => {
                        extract_var_ids(inner, out);
                    }
                    Pat::Or(left, _, _) => extract_var_ids(left, out),
                    Pat::Wild(_) | Pat::Lit(_, _) | Pat::Error(_) => {}
                }
            }

            // Step 1: Pre-register all bound variables with fresh types
            let mut binding_types: Vec<(Vec<(Symbol, DefId)>, Ty)> = Vec::new();
            for binding in bindings {
                let fresh_ty = ctx.fresh_ty();
                let mut var_ids = Vec::new();
                extract_var_ids(&binding.pat, &mut var_ids);

                // Register EACH variable with its OWN fresh type var — not the
                // shared whole-binding type. For a multi-variable pattern (tuple,
                // constructor, …) the variables have DIFFERENT types (the pattern's
                // components); `check_pattern` in Step 2 unifies each with the
                // matching part of the RHS. Sharing one type var made every
                // variable of `(pre, sp) = …` take the whole binding type, so a
                // forward reference — e.g. `h = pre` appearing before the tuple
                // binding — resolved `pre` to the entire tuple (`expected Int,
                // found (t, t)`).
                for (name, def_id) in &var_ids {
                    let var_ty = ctx.fresh_ty();
                    let scheme = Scheme::mono(var_ty);
                    ctx.env.insert_local(*name, scheme.clone());
                    ctx.env.insert_global(*def_id, scheme);
                }
                binding_types.push((var_ids, fresh_ty));
            }

            // Steps 2 and 3, per DEPENDENCY GROUP. A `where` block is not one
            // monomorphic pass: a binding nothing else in the block depends on
            // is generalized before its users are checked, so it may be used
            // at two types. `Readers.Pod`'s `linkDest sp close ex` takes
            // `char '>'` in one clause and a Text-valued parser in the other.
            let group_order = {
                let binds: Vec<Vec<DefId>> = binding_types
                    .iter()
                    .map(|(vars, _)| vars.iter().map(|(_, id)| *id).collect())
                    .collect();
                let refs: Vec<Vec<DefId>> = bindings
                    .iter()
                    .map(|b| {
                        let mut r = Vec::new();
                        crate::binding_groups::collect_expr_references(&b.rhs, &mut r);
                        r
                    })
                    .collect();
                crate::binding_groups::local_binding_order(&binds, &refs)
            };

            // Local functions passed or stored as values somewhere in the
            // block or its body: those may be used at more than one monad
            // (EPUB's `writeHtml`, called at `m` and handed to
            // `createCoverPage` at `StateT EPUBState m`), so they stay
            // generalized below.
            let escaping: Vec<DefId> = {
                let mut r = Vec::new();
                for b in bindings.iter() {
                    crate::binding_groups::collect_escaping_references(
                        &b.rhs,
                        ctx.dollar_def,
                        &mut r,
                    );
                }
                crate::binding_groups::collect_escaping_references(body, ctx.dollar_def, &mut r);
                r
            };
            // Every reference to a local in the block and its body, with
            // repeats: a local used once gains nothing from generalizing.
            let all_references: Vec<DefId> = {
                let mut r = Vec::new();
                for b in bindings.iter() {
                    crate::binding_groups::collect_expr_references(&b.rhs, &mut r);
                }
                crate::binding_groups::collect_expr_references(body, &mut r);
                r
            };

            for group in &group_order {
                // Local functions that call each other are used at their
                // signatures, which may be at another type than the one
                // being checked: parser-combinators' `runPermEff ::
                // Permutation m a -> m a` and `runBranchEff :: Branch m a ->
                // m a` recur at `b -> a`.
                if group.len() > 1 {
                    for &i in group {
                        let (Some(sig), [(name, def_id)]) =
                            (&bindings[i].sig, binding_types[i].0.as_slice())
                        else {
                            continue;
                        };
                        if !sig.vars.is_empty() {
                            ctx.env.insert_local(*name, sig.clone());
                            ctx.env.insert_global(*def_id, sig.clone());
                        }
                    }
                }
                // Step 2: Check each binding's RHS and unify with pre-registered type
                for &i in group {
                    let binding = &bindings[i];
                    let expected_ty = &binding_types[i].1;
                    let rhs_ty = infer_expr(ctx, &binding.rhs);

                    // If there's a signature, unify with it
                    if let Some(sig) = &binding.sig {
                        ctx.unify(&rhs_ty, &sig.ty, binding.span);
                    }

                    // Unify with the pre-registered type
                    ctx.unify(&rhs_ty, expected_ty, binding.span);

                    // Check pattern. It gives each variable its type anew, so
                    // tie that to the one the group's recursive uses have
                    // seen: `(c, d) = (True : d, 3 :: Int)` was accepted, and
                    // `d` in `(n : take 2 d, c)` kept an unsolved type.
                    let seen: Vec<(DefId, Ty)> = if binding.sig.is_some() {
                        Vec::new()
                    } else {
                        binding_types[i]
                            .0
                            .iter()
                            .filter_map(|(_, id)| {
                                let scheme = ctx.env.lookup_def_id(*id)?;
                                scheme.vars.is_empty().then(|| (*id, scheme.ty.clone()))
                            })
                            .collect()
                    };
                    ctx.check_pattern(&binding.pat, &rhs_ty);
                    for (id, seen_ty) in seen {
                        if let Some(ty) = ctx.env.lookup_def_id(id).map(|s| s.ty.clone()) {
                            // Resolved fully: unifying a variable that is
                            // bound through another overwrites its type.
                            let seen_ty = ctx.subst.apply_resolved(&seen_ty);
                            let ty = ctx.subst.apply_resolved(&ty);
                            ctx.unify(&seen_ty, &ty, binding.span);
                        }
                    }
                }

                // Step 3: Generalize binding types (update the environment)
                // For pattern bindings, check_pattern has already set the correct types.
                // We need to look up each variable's actual type and generalize it,
                // rather than using the whole binding type.
                ctx.generalizing = group
                    .iter()
                    .flat_map(|&i| binding_types[i].0.iter().map(|(name, _)| *name))
                    .collect();
                for &i in group {
                    let binding = &bindings[i];
                    let var_ids = &binding_types[i].0;
                    // For simple variable patterns, the var's type is the binding type
                    // For complex patterns (Con, As, etc.), each var has its own type
                    for (name, def_id) in var_ids {
                        // Look up the current type for this variable (set by check_pattern)
                        let var_ty = ctx
                            .env
                            .lookup_def_id(*def_id)
                            .map(|s| ctx.apply_subst(&s.ty))
                            .unwrap_or_else(|| ctx.fresh_ty());
                        // A guard-fallthrough join point (`$caseresumeN`, and
                        // the shared scrutinee `$cscrut`) is used exactly once,
                        // at the enclosing case's own type. Generalizing it made
                        // `return x` inside a `StateT s m` alternative a
                        // `forall n. Monad n => n a`, whose `return` then
                        // resolved through the only dictionary in scope — the
                        // inner `m`'s — returning an `m` action where a StateT
                        // computation belonged.
                        let scheme = if is_join_point_name(name.as_str()) {
                            Scheme::mono(var_ty)
                        } else if binding.sig.is_none()
                            && (!matches!(binding.rhs, Expr::Lam(..))
                                || (crate::io_closure_mode() && !escaping.contains(def_id)))
                        {
                            // The monomorphism restriction, for the variables
                            // it matters for here: a local VALUE binding with no
                            // signature does not generalize its monad. `where
                            // go = do { a <- one; s <- get; … }` run as
                            // `evalStateT go s` must stay at THAT StateT; made
                            // `forall n. n String`, its binds resolved through
                            // the enclosing `Monad m` dictionary instead.
                            //
                            // Under the closure IO model a local FUNCTION keeps
                            // its monad too: Core does not abstract a local
                            // binding over dictionaries, so pandoc's
                            // `getTranslations`' `getTrans fp = readDataFile fp
                            // >>= toTextM fp …`, made `forall m. PandocMonad m
                            // => …`, had its dictionary resolved at a bogus
                            // instance and its binds left to IO's builtin.
                            let mut scheme = ctx.generalize(&var_ty);
                            let mut applied = Vec::new();
                            applied_head_vars(&var_ty, &mut applied);
                            // Likewise a variable a pending constraint of a
                            // DICTIONARY-PASSED class mentions: generalizing
                            // `space' wrap = if wrap then space else char ' '`
                            // (pandoc's Writers.Blaze) to `forall a. HasChars
                            // a => …` left `char` with no dictionary.
                            if crate::io_closure_mode() {
                                constrained_local_vars(ctx, &mut applied);
                                value_class_constrained_vars(ctx, &mut applied);
                            }
                            // A VALUE binding keeps its numeric literal's
                            // variable, as the restriction says, so it is
                            // defaulted once: generalized, `let m = M.fromList
                            // [(1, "a")]` was instantiated afresh at `print
                            // (M.toList m)`, whose key type was never
                            // defaulted, and the strings printed as addresses.
                            // A bare number (`let n = 2`) stays general, as
                            // before: each use fixes its type.
                            if !matches!(binding.rhs, Expr::Lam(..))
                                && !matches!(ctx.apply_subst(&var_ty), Ty::Var(_))
                            {
                                numeric_constrained_vars(ctx, &mut applied);
                            }
                            scheme
                                .vars
                                .retain(|v| !applied.iter().any(|a| a.id == v.id));
                            // A numeric conversion's result is constrained
                            // (`Num b`), which the restriction keeps
                            // monomorphic: `where w = fromInteger n` takes its
                            // type from the use `w + 1 :: Int`. Builtin
                            // numeric classes leave no constraint here, so
                            // generalized, `w` stayed `forall b. b`, the
                            // conversion was typed `Integer -> b`, and codegen
                            // compiled it as the identity (an Integer box read
                            // as an Int).
                            if !ctx.numeric_conversion_defs.is_empty() {
                                let mut refs = Vec::new();
                                crate::binding_groups::collect_expr_references(
                                    &binding.rhs,
                                    &mut refs,
                                );
                                if refs.iter().any(|r| ctx.numeric_conversion_defs.contains(r)) {
                                    scheme.vars.clear();
                                }
                            }
                            // Likewise a value binding that uses a method or
                            // function of a DICTIONARY-passed class: a use of
                            // one leaves no constraint here (a method's scheme
                            // is registered without its class), so nothing
                            // above kept its variable. Generalized, `let c =
                            // pick def def in useV c` instantiated a fresh copy
                            // at `V` while `def` itself stayed unresolved, and
                            // printed an address. This is the monomorphism
                            // restriction, which Haskell applies here too.
                            if crate::io_closure_mode()
                                && !matches!(binding.rhs, Expr::Lam(..))
                                && !scheme.vars.is_empty()
                            {
                                let mut refs = Vec::new();
                                crate::binding_groups::collect_expr_references(
                                    &binding.rhs,
                                    &mut refs,
                                );
                                // A local function abstracted over its `Num`
                                // dictionary counts too (`total = count xs +
                                // 0`): generalized, `count`'s result type was
                                // never solved and it got no dictionary.
                                let dict_constrained = refs.iter().any(|r| {
                                    ctx.local_num_abstracted.contains(r)
                                        || ctx.def_schemes.get(r).is_some_and(|s| {
                                            s.constraints.iter().any(|c| !is_builtin_class(c.class))
                                        })
                                });
                                if dict_constrained {
                                    scheme.vars.clear();
                                }
                            }
                            scheme
                        } else if crate::io_closure_mode() {
                            // A local function used as a value stays general
                            // over its monad (EPUB's `writeHtml` runs at two),
                            // but not over a value-class variable: the body is
                            // compiled once, so generalizing `toDoc t | t ==
                            // " " = space | otherwise = literal t` (pandoc's
                            // Writers.Blaze) to `forall t. (Eq t, IsString t)
                            // => …` let the literal default `t` to `String` —
                            // the use at `Text` instantiated a fresh copy — and
                            // `literal` got the `[Char]` HasChars dictionary.
                            let mut scheme = ctx.generalize(&var_ty);
                            let mut fixed = Vec::new();
                            value_class_constrained_vars(ctx, &mut fixed);
                            // Used only once (binary's `get = getWord8 >>=
                            // toBool where toBool c = fail …`), it is not run
                            // at two monads, and generalized, its `fail` had
                            // no dictionary: keep its monad and any variable
                            // a dictionary-passed class constrains, as a local
                            // function that does not escape keeps them.
                            // (Its own recursive calls are at its own type.)
                            let total = all_references.iter().filter(|r| *r == def_id).count();
                            let recursive = {
                                let mut r = Vec::new();
                                crate::binding_groups::collect_expr_references(
                                    &binding.rhs,
                                    &mut r,
                                );
                                r.iter().filter(|r| *r == def_id).count()
                            };
                            if total - recursive <= 1 {
                                // Its monad too, as a local function that does
                                // not escape keeps it (`fail` is typed with no
                                // constraint, so only the applied head shows it).
                                applied_head_vars(&var_ty, &mut fixed);
                                constrained_local_vars(ctx, &mut fixed);
                            }
                            scheme.vars.retain(|v| !fixed.iter().any(|a| a.id == v.id));
                            scheme
                        } else {
                            ctx.generalize(&var_ty)
                        };
                        let mut scheme = scheme;
                        // Only a binding written with arguments (`twice y =
                        // …`): its lambda spans the whole binding. `f =
                        // (,10)` or `f = \x -> …` is a simple pattern
                        // binding, which the monomorphism restriction keeps
                        // monomorphic in its constrained variables.
                        let has_arguments = matches!(
                            &binding.rhs,
                            Expr::Lam(_, _, lam_span) if *lam_span == binding.span
                        );
                        // The monomorphism restriction: a binding with no
                        // arguments is not generalized over a variable a
                        // dictionary-passed numeric class constrains. `let v =
                        // k () ()` (`k x y = 1`) was `forall t. t`, its `Num t`
                        // was dropped, and `print (v * 2)` passed no
                        // dictionary and printed an address.
                        if binding.sig.is_none() && !has_arguments {
                            let mut fixed = Vec::new();
                            numeric_constrained_vars(ctx, &mut fixed);
                            scheme.vars.retain(|v| !fixed.iter().any(|a| a.id == v.id));
                        }
                        if binding.sig.is_none() && has_arguments {
                            abstract_local_num_constraints(
                                ctx,
                                &mut scheme,
                                *def_id,
                                class_op_start,
                                literal_pattern_start,
                                &binding.rhs,
                            );
                        }
                        record_fractional_vars(ctx, &scheme, *def_id);
                        ctx.local_generalized_vars
                            .extend(scheme.vars.iter().cloned());
                        ctx.env.insert_local(*name, scheme.clone());
                        ctx.env.insert_global(*def_id, scheme);
                    }
                    // For simple variable bindings, also add the generalized type annotation if present
                    if let Some(sig) = &binding.sig {
                        if var_ids.len() == 1 {
                            let (_name, def_id) = &var_ids[0];
                            ctx.env.insert_global(*def_id, sig.clone());
                        }
                    }
                }
                ctx.generalizing.clear();
            }

            // Infer body type
            let body_ty = infer_expr(ctx, body);

            // Exit let scope
            ctx.env.pop_scope();

            body_ty
        }

        Expr::Case(scrutinee, alts, span) => {
            // Infer scrutinee type
            let scrut_ty = infer_expr(ctx, scrutinee);

            // Check if the scrutinee type involves a GADT. When its type is
            // not known yet (a function's argument, before its signature is
            // applied), an alternative's constructor still says so: give the
            // scrutinee the GADT's general type `T t1 .. tn` first, so each
            // branch refines only its own copy of the indices (#33).
            let mut is_gadt_case = is_gadt_scrutinee(ctx, &scrut_ty);
            if !is_gadt_case {
                if let Some(general) = alts.iter().find_map(|alt| gadt_general_type(ctx, &alt.pat))
                {
                    ctx.unify(&scrut_ty, &general, *span);
                    is_gadt_case = true;
                }
            }

            // All alternatives must produce the same type
            let result_ty = ctx.fresh_ty();

            for alt in alts {
                if is_gadt_case {
                    ctx.in_gadt_branch(|ctx| {
                        let alt_ty = infer_case_alt(ctx, alt, &scrut_ty);
                        ctx.unify(&alt_ty, &result_ty, *span);
                    });
                } else {
                    let alt_ty = infer_case_alt(ctx, alt, &scrut_ty);
                    ctx.unify(&alt_ty, &result_ty, *span);
                }
            }

            result_ty
        }

        Expr::If(cond, then_branch, else_branch, span) => {
            // Condition must be Bool
            let cond_ty = infer_expr(ctx, cond);
            ctx.unify(&cond_ty, &ctx.builtins.bool_ty.clone(), *span);

            // Both branches must have the same type
            let then_ty = infer_expr(ctx, then_branch);
            let else_ty = infer_expr(ctx, else_branch);
            ctx.unify(&then_ty, &else_ty, *span);

            then_ty
        }

        Expr::Tuple(elems, _span) => {
            let elem_types: Vec<Ty> = elems.iter().map(|e| infer_expr(ctx, e)).collect();
            Ty::Tuple(elem_types)
        }

        Expr::List(elems, span) => {
            let elem_ty = ctx.fresh_ty();

            // All elements must have the same type
            for elem in elems {
                let ty = infer_expr(ctx, elem);
                ctx.unify(&ty, &elem_ty, *span);
            }

            Ty::List(Box::new(elem_ty))
        }

        Expr::Record(con_ref, fields, span) => {
            // Look up constructor
            let scheme = ctx
                .env
                .lookup_data_con_by_id(con_ref.def_id)
                .map(|i| i.scheme.clone());
            if let Some(s) = scheme {
                let con_ty = ctx.instantiate(&s);
                // As for a constructor applied to its fields: what the
                // dictionaries of an existential one are for.
                ctx.expr_types.insert(con_ref.span, con_ty.clone());

                // Extract the result type from the constructor type
                // Con type is: T1 -> T2 -> ... -> Tn -> Result
                let mut current = &con_ty;
                while let Ty::Fun(_, ret) = current {
                    current = ret.as_ref();
                }
                let result_ty = current.clone();

                // Try to use named field definitions for proper field matching
                if let Some(field_defs) = ctx.get_con_fields(con_ref.def_id) {
                    // Build a map from field name to expected type
                    // We need to instantiate the field types with the same substitution
                    // as the constructor type. Since we already instantiated the con_ty,
                    // the field types from field_defs need to be instantiated consistently.
                    // For now, we extract types from the instantiated constructor function type.
                    let mut expected_field_types = Vec::new();
                    let mut current = &con_ty;
                    while let Ty::Fun(arg, ret) = current {
                        expected_field_types.push(arg.as_ref().clone());
                        current = ret.as_ref();
                    }

                    // Build name -> type map using field definitions for names
                    // and instantiated types from expected_field_types
                    let field_type_map: std::collections::HashMap<Symbol, Ty> = field_defs
                        .iter()
                        .zip(expected_field_types.iter())
                        .map(|((name, _), ty): (&(Symbol, Ty), &Ty)| (*name, ty.clone()))
                        .collect();

                    // For each field in the record construction, look up by name
                    for field in fields {
                        let expected = field_type_map.get(&field.name);
                        check_record_field(ctx, field, expected);
                        // If field name not found, that's an error but we continue
                    }
                } else {
                    // Fallback: positional matching for constructors without named fields
                    let mut expected_field_types = Vec::new();
                    let mut current = &con_ty;
                    while let Ty::Fun(arg, ret) = current {
                        expected_field_types.push(arg.as_ref().clone());
                        current = ret.as_ref();
                    }

                    for (i, field) in fields.iter().enumerate() {
                        check_record_field(ctx, field, expected_field_types.get(i));
                    }
                }

                result_ty
            } else {
                diagnostics::emit_unbound_constructor(ctx, con_ref.def_id, *span);
                Ty::Error
            }
        }

        Expr::FieldAccess(record, field_name, span) => {
            let record_ty = infer_expr(ctx, record);

            // Look up which constructor(s) this field belongs to
            if let Some(infos) = ctx.field_name_to_con.get(field_name).cloned() {
                let (_, field_def_id) = infos[0]; // Take first match
                                                  // Look up the accessor function's type scheme
                if let Some(scheme) = ctx.env.lookup_def_id(field_def_id).cloned() {
                    let accessor_ty = ctx.instantiate(&scheme);
                    // accessor_ty is: RecordType -> FieldType
                    let result_ty = ctx.fresh_ty();
                    let expected_fn = Ty::fun(record_ty, result_ty.clone());
                    ctx.unify(&accessor_ty, &expected_fn, *span);
                    result_ty
                } else {
                    ctx.fresh_ty()
                }
            } else {
                // Unknown field name — return fresh type for error recovery
                ctx.fresh_ty()
            }
        }

        Expr::RecordUpdate(record, fields, span) => {
            // Record update produces same type as input record
            let record_ty = infer_expr(ctx, record);

            // Resolve the record type to find its type constructor name
            let resolved = ctx.apply_subst(&record_ty);
            // A base whose type inference has not pinned — `def{ stateOptions =
            // opts }` — names no type of its own, but its FIELDS do. Unifying
            // through them is what lets the nullary `def` resolve to an
            // instance; without it pandoc's `readMarkdown` built its parser
            // state from whichever `Default` the fallback happened to pick.
            let type_name = extract_type_con_name(&resolved).or_else(|| {
                let names: Vec<Symbol> = fields.iter().map(|f| f.name).collect();
                ctx.type_owning_fields(&names)
            });

            if let Some(name) = type_name {
                if let Some(con_ids) = ctx.type_to_data_cons.get(&name).cloned() {
                    // Collect field type expectations from constructors
                    let mut all_field_types: std::collections::HashMap<Symbol, Ty> =
                        std::collections::HashMap::new();

                    for con_id in &con_ids {
                        if let Some(field_defs) = ctx.get_con_fields(*con_id).map(|f| f.to_vec()) {
                            // Instantiate the constructor type to get fresh types
                            if let Some(info) = ctx.env.lookup_data_con_by_id(*con_id).cloned() {
                                let con_ty = ctx.instantiate(&info.scheme);

                                // Extract field types from instantiated constructor
                                let mut field_types = Vec::new();
                                let mut current = &con_ty;
                                while let Ty::Fun(arg, ret) = current {
                                    field_types.push(arg.as_ref().clone());
                                    current = ret.as_ref();
                                }
                                // Unify result type with record_ty to propagate type args
                                ctx.unify(current, &record_ty, *span);

                                for ((name, _), ty) in field_defs.iter().zip(field_types.iter()) {
                                    all_field_types.insert(*name, ty.clone());
                                }
                            }
                        }
                    }

                    // Type-check each updated field
                    for field in fields {
                        let expected = all_field_types.get(&field.name);
                        let field_val_ty = check_record_field(ctx, field, expected);
                        // An imported record's constructor carries fresh field
                        // types; its declared ones type the new value
                        // (closure IO model).
                        if let Some((owner, declared)) =
                            ctx.record_field_types.get(&field.name).cloned()
                        {
                            if owner == name {
                                ctx.unify(&field_val_ty, &declared, field.span);
                            }
                        }
                    }
                } else {
                    // Type has no registered constructors — just infer field values
                    for field in fields {
                        let _field_ty = infer_expr(ctx, &field.value);
                    }
                }
            } else {
                // Can't resolve record type — fall back to just inferring field values
                for field in fields {
                    let _field_ty = infer_expr(ctx, &field.value);
                }
            }

            record_ty
        }

        Expr::Ann(inner, ty, span) => {
            // Type annotation: check inner against declared type.
            // If ScopedTypeVariables is enabled, resolve any scoped type variables
            // in the annotation type so they refer to the same types as the
            // enclosing function's forall-bound variables.
            let resolved_ty = if ctx.scoped_type_variables {
                ctx.resolve_scoped_type_vars(ty)
            } else {
                ty.clone()
            };
            let inner_ty = infer_expr(ctx, inner);
            ctx.unify(&inner_ty, &resolved_ty, *span);
            resolved_ty
        }

        Expr::TypeApp(inner, ty_arg, _span) => {
            // Explicit type application: f @Int
            // Collect all nested type applications to handle f @A @B
            let mut type_args = vec![ty_arg];
            let mut base = inner.as_ref();
            while let Expr::TypeApp(inner2, ty_arg2, _) = base {
                type_args.push(ty_arg2);
                base = inner2.as_ref();
            }
            type_args.reverse();
            // With ScopedTypeVariables a variable in `@g` is the enclosing
            // binding's, as in an annotation. Taken raw, the `g` of `seedSize
            // @g` in an instance method was the variable every `g` of the
            // module shares: unified with the instance's own copy, it bound
            // them all, and `typeOf (Proxy @g)` elsewhere lost its `Typeable
            // g` (random's `seedGenTypeName`).
            let scoped_args: Vec<Ty> = if ctx.scoped_type_variables {
                type_args
                    .iter()
                    .map(|t| ctx.resolve_scoped_type_vars(t))
                    .collect()
            } else {
                type_args.iter().map(|t| (*t).clone()).collect()
            };
            let type_args: Vec<&Ty> = scoped_args.iter().collect();

            // Look up the scheme for the base expression
            let scheme = match base {
                Expr::Var(def_ref) => ctx.env.lookup_def_id(def_ref.def_id).cloned(),
                Expr::Con(def_ref) => ctx
                    .env
                    .lookup_data_con_by_id(def_ref.def_id)
                    .map(|i| i.scheme.clone()),
                _ => None,
            };

            // A permissive placeholder scheme (`forall a. a` — what imported
            // values without an interface type get) carries no real type
            // parameters: substituting the explicit type arg into it would pin
            // the WHOLE base expression to that type (`tshow @Double x` would
            // make `tshow` itself `Double`, then fail to apply). Ignore the
            // type application and infer the base normally instead.
            let scheme = scheme.filter(|s| {
                !(s.constraints.is_empty()
                    && matches!(&s.ty, Ty::Var(v) if s.vars.iter().any(|sv| sv.id == v.id)))
            });

            if let Some(scheme) = scheme {
                // Instantiate the scheme with a FRESH type var for every
                // forall-bound var, then unify the first N fresh vars with the
                // explicitly-applied type arguments. Routing the type args
                // through unification (rather than substituting them straight
                // into the scheme's constraints) canonicalizes them exactly as
                // a type annotation does, so the class constraints they produce
                // (e.g. `ToValue Text` from `toValue @Text`) match instances
                // loaded from a `.bhi`. Substituting the raw lowered con
                // directly left `method @ConcreteType` unable to resolve an
                // imported instance, even though `toValue (x :: Text)` did.
                let mut subst: FxHashMap<u32, Ty> = FxHashMap::default();
                for var in scheme.vars.iter() {
                    let fresh = ctx.fresh_ty_var_with_kind(var.kind.clone());
                    subst.insert(var.id, Ty::Var(fresh));
                }
                for (i, ty_arg) in type_args.iter().enumerate() {
                    // `@_` leaves this parameter to inference.
                    if matches!(ty_arg, Ty::Error) {
                        continue;
                    }
                    if let Some(fresh_ty) = scheme.vars.get(i).and_then(|v| subst.get(&v.id)) {
                        let fresh_ty = fresh_ty.clone();
                        ctx.unify(&fresh_ty, ty_arg, *_span);
                    }
                }

                // Emit constraints with substitution applied
                for constraint in &scheme.constraints {
                    let substituted_args: Vec<Ty> = constraint
                        .args
                        .iter()
                        .map(|t| substitute(t, &subst))
                        .collect();
                    ctx.emit_constraint_multi(constraint.class, substituted_args, constraint.span);
                }

                // The base occurrence has this type too: lowering dispatches
                // a class method by its occurrence's type, and `measure @Box
                // @Char` (vector's `G.basicLength @MV.MVector @a`) had none,
                // so the method reached code generation unresolved.
                let result = substitute(&scheme.ty, &subst);
                ctx.expr_types.insert(base.span(), result.clone());
                if let Expr::Var(def_ref) = base {
                    if let Some(class) = ctx.local_class_methods.get(&def_ref.def_id).copied() {
                        record_class_method_use(ctx, class, def_ref, &result);
                    }
                }
                result
            } else {
                // Not a simple var/con — fall back to inferring normally
                infer_expr(ctx, inner)
            }
        }

        Expr::Error(_) => {
            // Lowering reported this expression's error already.
            ctx.saw_error_expr = true;
            Ty::Error
        }
    }
}

/// Infer the type of a literal.
///
/// For numeric literals, this now generates type class constraints:
/// - Integer literals: `Num a => a` (but defaults to Int)
/// - Float literals: `Fractional a => a` (but defaults to Float)
///
/// The constraints are collected during inference and solved after,
/// potentially defaulting ambiguous type variables to standard types.
/// Record the type `class`'s variable takes at this use of one of its
/// methods, whose instantiated type is `used_at`, for
/// [`TyCtxt::check_class_method_instances`].
fn record_class_method_use(
    ctx: &mut TyCtxt,
    class: Symbol,
    def_ref: &bhc_hir::DefRef,
    used_at: &Ty,
) {
    let Some(scheme) = ctx.def_schemes.get(&def_ref.def_id).cloned() else {
        return;
    };
    let Some(constraint) = scheme.constraints.iter().find(|c| c.class == class) else {
        return;
    };
    let [class_arg] = constraint.args.as_slice() else {
        return;
    };
    let (ty, fresh) = crate::instantiate::instantiate_scoped(ctx, &scheme);
    let class_arg = substitute(class_arg, &fresh);
    // The two instantiations have one shape; tying them together only
    // connects the class variable to this use, so its errors are not the
    // program's.
    let saved = ctx.take_diagnostics();
    ctx.unify(&ty, used_at, def_ref.span);
    let _ = ctx.take_diagnostics();
    ctx.restore_diagnostics(saved);
    ctx.class_method_uses.push((class, class_arg, def_ref.span));
}

/// Check an argument of type `actual` against the `forall` type `expected`
/// of its parameter. The quantified variables are the argument's to work at
/// any type, so none of them is defaulted afterwards: in `num (\x -> x * x +
/// 1)` with `num :: (forall a. Num a => a -> a) -> …`, `x` became an `Int`
/// and the lambda multiplied the bits of the `Double` it was given.
fn subsume_polymorphic_arg(ctx: &mut TyCtxt, actual: &Ty, expected: &Ty, span: bhc_span::Span) {
    let Ty::Forall(vars, body) = expected else {
        ctx.subsume(actual, expected, span);
        return;
    };
    let scheme = Scheme::poly(vars.clone(), body.as_ref().clone());
    let (instantiated, fresh) = crate::instantiate::instantiate_scoped(ctx, &scheme);
    ctx.subsume(actual, &instantiated, span);
    for ty in fresh.values() {
        if let Ty::Var(v) = ctx.subst.apply_resolved(ty) {
            ctx.local_generalized_vars.insert(v);
        }
    }
}

/// Infer the value given for a record field and check it against the type
/// the field is `expected` to have, which may be polymorphic. Returns the
/// value's own type.
fn check_record_field(ctx: &mut TyCtxt, field: &bhc_hir::FieldExpr, expected: Option<&Ty>) -> Ty {
    if let (Some(expected), Expr::Lam(pats, _, _)) = (expected, &field.value) {
        prebind_rank2_lambda_params(ctx, pats, expected);
    }
    let actual = infer_expr(ctx, &field.value);
    if let Some(expected) = expected {
        let expected = ctx.subst.apply_resolved(expected);
        if matches!(expected, Ty::Forall(..)) {
            subsume_polymorphic_arg(ctx, &actual, &expected, field.span);
        } else {
            ctx.unify(&actual, &expected, field.span);
        }
    }
    actual
}

/// `ty` with a `forall` in its result instantiated, if it has one: the
/// selector of a polymorphic field, `runSh :: Sh -> forall a. Show a => a ->
/// String`, is used at one type per occurrence.
fn instantiate_result(ctx: &mut TyCtxt, ty: &Ty) -> Option<Ty> {
    match ty {
        Ty::Fun(from, to) => {
            let to = match to.as_ref() {
                Ty::Forall(vars, body) => {
                    let inner = Scheme::poly(vars.clone(), body.as_ref().clone());
                    ctx.instantiate(&inner)
                }
                other => instantiate_result(ctx, other)?,
            };
            Some(Ty::fun(from.as_ref().clone(), to))
        }
        _ => None,
    }
}

/// Give each variable parameter of a lambda whose expected type (`expected`,
/// a function type) is a `forall` that polymorphic type, so every use in
/// the body instantiates it afresh (the pattern keeps it: see
/// `infer_pattern`).
fn prebind_rank2_lambda_params(ctx: &mut TyCtxt, pats: &[bhc_hir::Pat], expected: &Ty) {
    let mut expected = ctx.subst.apply_resolved(expected);
    for pat in pats {
        let Ty::Fun(param, rest) = expected else {
            return;
        };
        if let (Ty::Forall(vars, body), bhc_hir::Pat::Var(_, def_id, _)) = (param.as_ref(), pat) {
            ctx.env
                .insert_global(*def_id, Scheme::poly(vars.clone(), body.as_ref().clone()));
        }
        expected = ctx.subst.apply_resolved(&rest);
    }
}

fn infer_lit(ctx: &mut TyCtxt, lit: &Lit, span: bhc_span::Span) -> Ty {
    match lit {
        Lit::Int(_) => {
            // Integer literals have type `Num a => a`
            // For now, we generate the constraint but default to Int
            // This allows overloaded numeric literals
            let ty = ctx.fresh_ty();
            let num_class = Symbol::intern("Num");
            ctx.emit_constraint(num_class, ty.clone(), span);
            ty
        }
        Lit::Float(_) => {
            // Float literals have type `Fractional a => a`
            let ty = ctx.fresh_ty();
            let fractional_class = Symbol::intern("Fractional");
            ctx.emit_constraint(fractional_class, ty.clone(), span);
            ty
        }
        Lit::Char(_) => ctx.builtins.char_ty.clone(),
        Lit::String(_) => {
            if ctx.overloaded_strings {
                // With OverloadedStrings, string literals have type `IsString a => a`
                let ty = ctx.fresh_ty();
                let is_string_class = Symbol::intern("IsString");
                ctx.emit_constraint(is_string_class, ty.clone(), span);
                ty
            } else {
                ctx.builtins.string_ty.clone()
            }
        }
    }
}

/// Names `bhc-lower` gives the bindings of a desugared guard-fallthrough
/// `case` (see `lower_case_with_guard_fallthrough`).
/// Type variables in the HEAD of a type application (`m` in `m a`): the
/// monad (or other constructor) variables of a type.
/// The type variables mentioned by pending constraints of classes whose
/// methods are dictionary-passed (not the builtin classes, whose operations
/// codegen implements directly). A local binding cannot be abstracted over a
/// dictionary, so such a variable must stay monomorphic.
/// The builtin classes, whose operations codegen implements directly rather
/// than through dictionaries.
pub(crate) fn is_builtin_class(class: Symbol) -> bool {
    matches!(
        class.as_str(),
        "Eq" | "Ord"
            | "Show"
            | "Read"
            | "Enum"
            | "Bounded"
            | "Num"
            | "Real"
            | "Integral"
            | "Fractional"
            | "Floating"
            | "RealFrac"
            | "RealFloat"
            | "Functor"
            | "Applicative"
            | "Monad"
            | "MonadFail"
            | "Foldable"
            | "Traversable"
            | "Semigroup"
            | "Monoid"
            | "IsString"
    )
}

/// Variables mentioned by a pending `IsString` constraint, which a local
/// function must not generalize over under the closure IO model: its body is
/// compiled once, so `toDoc t | t == " " = space | otherwise = literal t`
/// (pandoc's Writers.Blaze) made `forall t. (Eq t, IsString t) => …` let the
/// literal default `t` to `String`.
///
/// The other builtin value classes (`Eq`, `Ord`, `Show`, the numeric ones)
/// are not listed: Core's numeric specialization gives each use type its own
/// copy, as under the eager model, so `let inc x = x + 1` works at `Integer`
/// and `Double` alike (#57).
///
/// Every variable along the substitution's chain counts, not only the one a
/// single application reaches: the substitution is triangular, and the
/// binding's own type is often a later link. Read one layer deep, `let c =
/// "pre " <> a` saw only the literal's variable, generalized `c` over its own,
/// and the use at a user `IsString` type instantiated a fresh copy while the
/// literals defaulted to `String` (pandoc's footnote `className` was built
/// with list append and read as an attribute value).
/// The variables of pending numeric-class constraints (a literal's `Num a`),
/// along the substitution's chain as [`value_class_constrained_vars`] reads it.
fn numeric_constrained_vars(ctx: &TyCtxt, out: &mut Vec<bhc_types::TyVar>) {
    for c in &ctx.constraints {
        if !matches!(
            c.class.as_str(),
            "Num" | "Integral" | "Fractional" | "Floating" | "Real" | "RealFrac" | "RealFloat"
        ) {
            continue;
        }
        for arg in &c.args {
            let mut layer = arg.clone();
            for _ in 0..100 {
                out.extend(layer.free_vars());
                let next = ctx.apply_subst(&layer);
                if next == layer {
                    break;
                }
                layer = next;
            }
        }
    }
}

fn value_class_constrained_vars(ctx: &TyCtxt, out: &mut Vec<bhc_types::TyVar>) {
    for c in &ctx.constraints {
        if c.class.as_str() != "IsString" {
            continue;
        }
        for arg in &c.args {
            let mut layer = arg.clone();
            // Bounded like `apply_resolved`, against a cyclic chain.
            for _ in 0..100 {
                out.extend(layer.free_vars());
                let next = ctx.apply_subst(&layer);
                if next == layer {
                    break;
                }
                layer = next;
            }
        }
    }
}

/// A local function generalized over a numeric type variable takes that
/// variable's dictionaries, as in GHC, once `Num` is dictionary-passed
/// (spec/BHC-BRIEF-0011, the numeric step): `where twice y = y + y` is
/// `forall t. Num t => t -> t`.
///
/// The pending `Num` constraint on such a variable (and its `Eq`, `Ord` and
/// `Show`, the other dictionary-passed builtin classes) moves onto the
/// scheme, so defaulting no longer fixes the variable, and the scheme is
/// recorded for lowering, which abstracts the local over the dictionaries
/// and applies them at each use. Without it, `g v = (twice v, twice 3)`
/// under `Num a` ran `twice 3`'s `Int` arithmetic through `a`'s dictionary.
///
/// A variable that also carries any other class (`Integral`, `Fractional`,
/// …) is left as it was: those are not dictionary-passed, so the local
/// could not be abstracted over all of its constraints.
fn abstract_local_num_constraints(
    ctx: &mut TyCtxt,
    scheme: &mut Scheme,
    def_id: DefId,
    class_op_start: usize,
    literal_pattern_start: usize,
    rhs: &Expr,
) {
    if !crate::io_closure_mode() || !bhc_types::num_dicts_enabled() || scheme.vars.is_empty() {
        return;
    }
    // A local calling a function with class constraints of its own stays as
    // it was: those constraints leave nothing pending here, so they cannot be
    // abstracted with the rest. pandoc's JATS reader has `toWidth c = do { …;
    // n <- safeRead …; if n > 0 then Just n else Nothing }`, whose `n` also
    // needs `safeRead`'s `Read`. The local itself and the locals abstracted
    // here are fine.
    let mut references = Vec::new();
    crate::binding_groups::collect_expr_references(rhs, &mut references);
    let calls_constrained = references.iter().any(|r| {
        *r != def_id
            && !ctx.local_num_abstracted.contains(r)
            && ctx
                .env
                .lookup_def_id(*r)
                .is_some_and(|s| !s.constraints.is_empty())
    });
    if calls_constrained {
        return;
    }
    let quantified: Vec<u32> = scheme.vars.iter().map(|v| v.id).collect();
    // The quantified variable a pending single-argument constraint is on.
    let on_var = |ctx: &TyCtxt, c: &Constraint| -> Option<u32> {
        match c.args.as_slice() {
            [arg] => match ctx.subst.apply_resolved(arg) {
                Ty::Var(v) if quantified.contains(&v.id) => Some(v.id),
                _ => None,
            },
            _ => None,
        }
    };
    let mut numeric: Vec<u32> = Vec::new();
    let mut other: Vec<u32> = Vec::new();
    for c in &ctx.constraints {
        let Some(id) = on_var(ctx, c) else {
            // A constraint mentioning a quantified variable some other way
            // (`Num [t]`, two arguments): leave the variable alone.
            for arg in &c.args {
                for v in ctx.subst.apply_resolved(arg).free_vars() {
                    if quantified.contains(&v.id) {
                        other.push(v.id);
                    }
                }
            }
            continue;
        };
        match c.class.as_str() {
            "Num" => numeric.push(id),
            "Eq" | "Ord" | "Show" => {}
            _ => other.push(id),
        }
    }
    // The builtin operations leave no constraint (`(+) :: a -> a -> a`), so
    // their uses in this let group (`TyCtxt::class_op_uses`) say which
    // classes a variable needs: `twice y = y + y` has no pending constraint.
    let mut used: Vec<(&'static str, u32)> = Vec::new();
    for (class, operand, _) in ctx.class_op_uses.get(class_op_start..).unwrap_or_default() {
        let operand = ctx.subst.apply_resolved(operand);
        for v in operand.free_vars() {
            if !quantified.contains(&v.id) {
                continue;
            }
            match (*class, &operand) {
                ("Num", Ty::Var(w)) if w.id == v.id => numeric.push(v.id),
                ("Eq" | "Ord" | "Show", Ty::Var(w)) if w.id == v.id => {
                    if !used.contains(&(*class, v.id)) {
                        used.push((*class, v.id));
                    }
                }
                // `Show [t]`, `Eq (t, u)`: lowering builds those from the
                // element's dictionaries, which this does not abstract.
                _ => other.push(v.id),
            }
        }
    }
    // A local matching one of its variables against an integer literal
    // (`isZ 0 = True`, `cnt 0 = 0; cnt n = 1 + cnt (n - 1)`) stays as it
    // was: a literal pattern at a dictionary-passed type is not compiled
    // through the dictionary. With `Integral` dictionaries it is (the
    // lowering's `dictionary_literal_test`), and `go acc 0 = acc` under
    // `sumTo :: Integral a => a -> a` takes `a`'s dictionaries.
    let literal_pattern = !bhc_types::integral_dicts_enabled()
        && ctx
            .literal_pattern_tys
            .get(literal_pattern_start..)
            .unwrap_or_default()
            .iter()
            .any(|ty| {
                ctx.subst
                    .apply_resolved(ty)
                    .free_vars()
                    .iter()
                    .any(|v| quantified.contains(&v.id))
            });
    if literal_pattern {
        return;
    }
    // With `Integral` dictionaries a literal pattern is compiled through
    // `Eq`'s `==`: the variable it is at needs `Eq` (`cnt 0 = 0` is `(Eq
    // t, Num t, Num u) => t -> u`).
    if bhc_types::integral_dicts_enabled() {
        let tys: Vec<Ty> = ctx
            .literal_pattern_tys
            .get(literal_pattern_start..)
            .unwrap_or_default()
            .to_vec();
        for ty in tys {
            if let Ty::Var(v) = ctx.subst.apply_resolved(&ty) {
                if quantified.contains(&v.id) && !used.contains(&("Eq", v.id)) {
                    used.push(("Eq", v.id));
                }
            }
        }
    }
    numeric.retain(|id| !other.contains(id));
    if numeric.is_empty() {
        return;
    }
    let mut taken: Vec<Constraint> = Vec::new();
    let mut kept: Vec<Constraint> = Vec::new();
    for c in std::mem::take(&mut ctx.constraints) {
        match on_var(ctx, &c) {
            Some(id) if numeric.contains(&id) => {
                let v = scheme.vars.iter().find(|v| v.id == id).cloned();
                let Some(v) = v else {
                    kept.push(c);
                    continue;
                };
                let abstracted = Constraint {
                    class: c.class,
                    args: vec![Ty::Var(v)],
                    span: c.span,
                };
                if !taken
                    .iter()
                    .any(|t| t.class == abstracted.class && t.args == abstracted.args)
                {
                    taken.push(abstracted);
                }
            }
            _ => kept.push(c),
        }
    }
    ctx.constraints = kept;
    for id in &numeric {
        let Some(v) = scheme.vars.iter().find(|v| v.id == *id).cloned() else {
            continue;
        };
        let classes =
            std::iter::once("Num").chain(used.iter().filter(|(_, u)| u == id).map(|(c, _)| *c));
        for class in classes {
            let c = Constraint {
                class: Symbol::intern(class),
                args: vec![Ty::Var(v.clone())],
                span: bhc_span::Span::default(),
            };
            if !taken.iter().any(|t| t.class == c.class && t.args == c.args) {
                taken.push(c);
            }
        }
    }
    scheme.constraints.extend(taken);
    ctx.def_schemes.insert(def_id, scheme.clone());
    ctx.local_num_abstracted.insert(def_id);
}

/// Instantiate a local function's scheme from
/// `abstract_local_num_constraints`, emitting its `Num` constraints at the
/// instantiated types. `instantiate` emits none for a builtin class, and the
/// use site then lost the constraint the local's body had put there: `total =
/// count xs + 0` left `count`'s result type unsolved, and no dictionary was
/// passed.
fn instantiate_emitting_num(ctx: &mut TyCtxt, scheme: &Scheme, span: bhc_span::Span) -> Ty {
    let mut subst: FxHashMap<u32, Ty> = FxHashMap::default();
    for var in &scheme.vars {
        let fresh = ctx.fresh_ty_var_with_kind(var.kind.clone());
        subst.insert(var.id, Ty::Var(fresh));
    }
    for c in &scheme.constraints {
        if c.class.as_str() == "Num" {
            for arg in &c.args {
                ctx.emit_constraint(c.class, substitute(arg, &subst), span);
            }
        }
    }
    substitute(&scheme.ty, &subst)
}

/// Note which variables a local function is general over its body uses as
/// fractional numbers (`let g x = sqrt x + 1`). Its scheme is `t -> t`:
/// without the note `g 9` had only the literal's `Num`, ran at `Int` and
/// printed the bits of a `Double`.
fn record_fractional_vars(ctx: &mut TyCtxt, scheme: &Scheme, def_id: DefId) {
    if !bhc_types::numeric_class_dict_passed("Fractional") || scheme.vars.is_empty() {
        return;
    }
    let asked = ctx
        .constraints
        .iter()
        .filter(|c| c.class.as_str() == "Fractional")
        .filter_map(|c| c.args.first());
    let mut fractional: Vec<u32> = Vec::new();
    for ty in ctx.fractional_operands.iter().chain(asked) {
        if let Ty::Var(v) = ctx.subst.apply_resolved(ty) {
            if scheme.vars.iter().any(|s| s.id == v.id) && !fractional.contains(&v.id) {
                fractional.push(v.id);
            }
        }
    }
    if !fractional.is_empty() {
        ctx.local_fractional_vars.insert(def_id, fractional);
    }
}

/// Instantiate the scheme of a local function noted by
/// [`record_fractional_vars`], asking for `Fractional` at its variables.
fn instantiate_fractional_local(
    ctx: &mut TyCtxt,
    scheme: &Scheme,
    def_ref: &bhc_hir::DefRef,
) -> Ty {
    let (ty, fresh) = crate::instantiate::instantiate_scoped(ctx, scheme);
    let fractional = ctx
        .local_fractional_vars
        .get(&def_ref.def_id)
        .cloned()
        .unwrap_or_default();
    for var in fractional {
        if let Some(at) = fresh.get(&var) {
            ctx.emit_constraint(Symbol::intern("Fractional"), at.clone(), def_ref.span);
        }
    }
    ty
}

fn constrained_local_vars(ctx: &TyCtxt, out: &mut Vec<bhc_types::TyVar>) {
    fn vars(ty: &Ty, out: &mut Vec<bhc_types::TyVar>) {
        match ty {
            Ty::Var(v) => out.push(v.clone()),
            Ty::App(f, a) | Ty::Fun(f, a) => {
                vars(f, out);
                vars(a, out);
            }
            Ty::List(a) => vars(a, out),
            Ty::Tuple(ts) => ts.iter().for_each(|t| vars(t, out)),
            _ => {}
        }
    }
    for c in &ctx.constraints {
        if is_builtin_class(c.class) {
            continue;
        }
        for arg in &c.args {
            vars(&ctx.apply_subst(arg), out);
        }
    }
    for arg in &ctx.dict_constraint_args {
        vars(&ctx.apply_subst(arg), out);
    }
}

fn applied_head_vars(ty: &Ty, out: &mut Vec<bhc_types::TyVar>) {
    match ty {
        Ty::App(f, a) => {
            let mut head = f.as_ref();
            while let Ty::App(g, _) = head {
                head = g.as_ref();
            }
            if let Ty::Var(v) = head {
                out.push(v.clone());
            }
            applied_head_vars(f, out);
            applied_head_vars(a, out);
        }
        Ty::Fun(a, b) => {
            applied_head_vars(a, out);
            applied_head_vars(b, out);
        }
        Ty::List(a) => applied_head_vars(a, out),
        Ty::Tuple(ts) => ts.iter().for_each(|t| applied_head_vars(t, out)),
        _ => {}
    }
}

fn is_join_point_name(name: &str) -> bool {
    name.starts_with("$caseresume") || name == "$cscrut"
}

/// Check a binding (pattern = expression).
pub fn check_binding(ctx: &mut TyCtxt, binding: &Binding) {
    // Infer RHS type
    let rhs_ty = infer_expr(ctx, &binding.rhs);

    // If there's a signature, unify with it
    if let Some(sig) = &binding.sig {
        ctx.unify(&rhs_ty, &sig.ty, binding.span);
    }

    // Check pattern and bind variables
    ctx.check_pattern(&binding.pat, &rhs_ty);

    // Generalize and add to environment for each bound variable
    for var in binding.pat.bound_vars() {
        let scheme = ctx.generalize(&rhs_ty);
        ctx.env.insert_local(var, scheme);
    }
}

/// Infer the type of a case alternative.
fn infer_case_alt(ctx: &mut TyCtxt, alt: &CaseAlt, scrut_ty: &Ty) -> Ty {
    // Enter scope for pattern bindings
    ctx.env.push_scope();

    // Save given constraints state (existential patterns may add given constraints)
    let given_save = ctx.given_constraints_len();

    // Check pattern against scrutinee type
    ctx.check_pattern(&alt.pat, scrut_ty);

    // Check guards (must all be Bool)
    for guard in &alt.guards {
        let guard_ty = infer_expr(ctx, &guard.cond);
        ctx.unify(&guard_ty, &ctx.builtins.bool_ty.clone(), guard.span);
    }

    // Infer RHS type
    let rhs_ty = infer_expr(ctx, &alt.rhs);

    // Restore given constraints (existential evidence is scoped to this alternative)
    ctx.restore_given_constraints(given_save);

    // Exit scope
    ctx.env.pop_scope();

    rhs_ty
}

/// Check if a scrutinee type involves a GADT.
///
/// Applies the current substitution to resolve type variables, then extracts
/// the type constructor head and checks if it's registered as a GADT.
fn is_gadt_scrutinee(ctx: &TyCtxt, scrut_ty: &Ty) -> bool {
    if ctx.gadt_types.is_empty() {
        return false;
    }
    let resolved = ctx.subst.apply(scrut_ty);
    let head = extract_type_head(&resolved);
    if let Ty::Con(tc) = head {
        ctx.gadt_types.contains(&tc.name)
    } else {
        false
    }
}

/// The general type `T t1 .. tn` (fresh indices) of a GADT whose constructor
/// `pat` matches, or `None` when `pat` is not a GADT constructor pattern.
pub(crate) fn gadt_general_type(ctx: &mut TyCtxt, pat: &bhc_hir::Pat) -> Option<Ty> {
    use bhc_hir::Pat;
    if ctx.gadt_types.is_empty() {
        return None;
    }
    let def_ref = match pat {
        Pat::Con(def_ref, _, _) | Pat::RecordCon(def_ref, _, _) => def_ref,
        Pat::As(_, _, inner, _) | Pat::Ann(inner, _, _) => return gadt_general_type(ctx, inner),
        _ => return None,
    };
    let scheme = ctx
        .env
        .lookup_data_con_by_id(def_ref.def_id)?
        .scheme
        .clone();
    let mut result = &scheme.ty;
    while let Ty::Fun(_, r) = result {
        result = r;
    }
    let mut n_args = 0;
    let mut head = result;
    while let Ty::App(f, _) = head {
        n_args += 1;
        head = f;
    }
    let Ty::Con(tc) = head else { return None };
    if !ctx.gadt_types.contains(&tc.name) {
        return None;
    }
    let head = head.clone();
    Some((0..n_args).fold(head, |acc, _| {
        Ty::App(Box::new(acc), Box::new(ctx.fresh_ty()))
    }))
}

/// Extract the head type constructor from a type.
///
/// Given `T a b`, returns `T`. Given `a -> b`, returns `->`.
fn extract_type_head(ty: &Ty) -> Ty {
    match ty {
        Ty::App(f, _) => extract_type_head(f),
        _ => ty.clone(),
    }
}

/// Extract the result type from a constructor type.
///
/// Given `a -> b -> T a b`, returns `T a b`.
#[allow(dead_code)] // helper for upcoming constructor-result inference
fn extract_result_type(ty: &Ty) -> Ty {
    match ty {
        Ty::Fun(_, result) => extract_result_type(result),
        _ => ty.clone(),
    }
}

/// Extract the head type constructor name from a type.
///
/// For example: `Person` → `Some("Person")`, `Maybe Int` → `Some("Maybe")`, `t0` → `None`
fn extract_type_con_name(ty: &Ty) -> Option<Symbol> {
    match ty {
        Ty::Con(tc) => Some(tc.name),
        Ty::App(f, _) => extract_type_con_name(f),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bhc_hir::{DefId, Pat};
    use bhc_index::Idx;
    use bhc_intern::Symbol;
    use bhc_span::{FileId, Span};

    fn test_context() -> TyCtxt {
        let mut ctx = TyCtxt::new(FileId::new(0));
        ctx.register_builtins();
        ctx
    }

    #[test]
    fn test_infer_int_lit() {
        let mut ctx = test_context();
        let expr = Expr::Lit(Lit::Int(42), Span::DUMMY);

        let ty = infer_expr(&mut ctx, &expr);

        // Integer literals now have type `Num a => a` (fresh type variable with constraint)
        // After solving constraints, it should default to Int
        ctx.solve_constraints();
        let resolved_ty = ctx.apply_subst(&ty);
        assert_eq!(resolved_ty, ctx.builtins.int_ty);
    }

    #[test]
    fn test_infer_tuple() {
        let mut ctx = test_context();
        let expr = Expr::Tuple(
            vec![
                Expr::Lit(Lit::Int(1), Span::DUMMY),
                Expr::Lit(Lit::Char('a'), Span::DUMMY),
            ],
            Span::DUMMY,
        );

        let ty = infer_expr(&mut ctx, &expr);

        // Solve constraints first to resolve numeric literals
        ctx.solve_constraints();

        match ty {
            Ty::Tuple(elems) => {
                assert_eq!(elems.len(), 2);
                // Apply substitution to resolve defaulted types
                let elem0 = ctx.apply_subst(&elems[0]);
                let elem1 = ctx.apply_subst(&elems[1]);
                assert_eq!(elem0, ctx.builtins.int_ty);
                assert_eq!(elem1, ctx.builtins.char_ty);
            }
            _ => panic!("expected tuple type"),
        }
    }

    #[test]
    fn test_infer_list() {
        let mut ctx = test_context();
        let expr = Expr::List(
            vec![
                Expr::Lit(Lit::Int(1), Span::DUMMY),
                Expr::Lit(Lit::Int(2), Span::DUMMY),
            ],
            Span::DUMMY,
        );

        let ty = infer_expr(&mut ctx, &expr);

        // Solve constraints to resolve numeric literals
        ctx.solve_constraints();

        match ty {
            Ty::List(elem) => {
                let elem_ty = ctx.apply_subst(&elem);
                assert_eq!(elem_ty, ctx.builtins.int_ty);
            }
            _ => panic!("expected list type"),
        }
    }

    #[test]
    fn test_infer_lambda() {
        let mut ctx = test_context();
        let x = Symbol::intern("x");
        let expr = Expr::Lam(
            vec![Pat::Var(x, DefId::new(100), Span::DUMMY)],
            Box::new(Expr::Lit(Lit::Int(42), Span::DUMMY)),
            Span::DUMMY,
        );

        let ty = infer_expr(&mut ctx, &expr);

        // Solve constraints first
        ctx.solve_constraints();

        // Should be a -> Int for some a (after constraint solving, body is Int)
        match ty {
            Ty::Fun(from, to) => {
                assert!(matches!(*from, Ty::Var(_)));
                let body_ty = ctx.apply_subst(&to);
                assert_eq!(body_ty, ctx.builtins.int_ty);
            }
            _ => panic!("expected function type"),
        }
    }

    #[test]
    fn test_infer_if() {
        let mut ctx = test_context();
        let expr = Expr::If(
            Box::new(Expr::Lit(Lit::Int(1), Span::DUMMY)), // Wrong, but tests unification
            Box::new(Expr::Lit(Lit::Int(1), Span::DUMMY)),
            Box::new(Expr::Lit(Lit::Int(2), Span::DUMMY)),
            Span::DUMMY,
        );

        let _ty = infer_expr(&mut ctx, &expr);

        // Solve constraints - this will detect that the condition's type
        // (which was unified with Bool) doesn't have a Num instance
        ctx.solve_constraints();

        // The condition has a numeric type variable that gets unified with Bool
        // This causes a "no instance for Num Bool" error during constraint solving
        assert!(ctx.has_errors());

        // Note: With overloaded numeric literals, the exact resolved type
        // when there are errors is implementation-dependent. The key thing
        // is that we detect the error.
    }

    #[test]
    fn test_infer_char_lit() {
        let mut ctx = test_context();
        let expr = Expr::Lit(Lit::Char('a'), Span::DUMMY);

        let ty = infer_expr(&mut ctx, &expr);

        // Char literals have a fixed type (no constraint)
        assert_eq!(ty, ctx.builtins.char_ty);
    }

    #[test]
    fn test_infer_string_lit() {
        let mut ctx = test_context();
        let expr = Expr::Lit(Lit::String(Symbol::intern("hello")), Span::DUMMY);

        let ty = infer_expr(&mut ctx, &expr);

        // String literals have a fixed type (no constraint)
        assert_eq!(ty, ctx.builtins.string_ty);
    }
}
