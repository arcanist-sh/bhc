//! `Data.List` functions the backends have no implementation of, written
//! as Core over the list builtins they do have.
//!
//! Each is lowered where the library variable occurs (not only at saturated
//! calls), so partial applications such as `foldr (insertBy cmp) []` work,
//! and the simplifier beta-reduces the saturated ones. A program's own
//! definition of the same name is left alone.
//!
//! The parameters are typed from the occurrence's type, and a list result is
//! let-bound at its type: codegen's `show` and list builtins read element
//! types from Core (an untyped `[Char]` prints as numbers).

use bhc_core::{self as core, Alt, AltCon, Bind, DataCon, Literal, Var, VarId};
use bhc_hir::DefRef;
use bhc_index::Idx;
use bhc_intern::Symbol;
use bhc_span::Span;
use bhc_types::{Kind, Ty, TyCon};

use crate::context::LowerContext;

/// Small constructors for the Core of one definition.
struct Build {
    span: Span,
}

impl Build {
    /// A global (builtin) variable by name, typed by the backend.
    fn named(&self, name: &str) -> core::Expr {
        self.typed_named(name, Ty::Error)
    }

    fn typed_named(&self, name: &str, ty: Ty) -> core::Expr {
        core::Expr::Var(
            Var {
                name: Symbol::intern(name),
                id: VarId::new(0),
                ty,
                checked_ty: Ty::Error,
            },
            self.span,
        )
    }

    fn var(&self, v: &Var) -> core::Expr {
        core::Expr::Var(v.clone(), self.span)
    }

    fn app(&self, f: core::Expr, args: impl IntoIterator<Item = core::Expr>) -> core::Expr {
        args.into_iter().fold(f, |acc, a| {
            core::Expr::App(Box::new(acc), Box::new(a), self.span)
        })
    }

    fn call(&self, name: &str, args: impl IntoIterator<Item = core::Expr>) -> core::Expr {
        self.app(self.named(name), args)
    }

    fn lam(&self, params: Vec<Var>, body: core::Expr) -> core::Expr {
        params.into_iter().rev().fold(body, |inner, p| {
            core::Expr::Lam(p, Box::new(inner), self.span)
        })
    }

    fn case(&self, scrutinee: core::Expr, alts: Vec<Alt>) -> core::Expr {
        core::Expr::Case(Box::new(scrutinee), alts, Ty::Error, self.span)
    }

    fn alt(type_name: &str, con: &str, tag: u32, binders: Vec<Var>, rhs: core::Expr) -> Alt {
        Alt {
            con: AltCon::DataCon(DataCon {
                name: Symbol::intern(con),
                ty_con: TyCon::new(Symbol::intern(type_name), Kind::Star),
                tag,
                arity: binders.len() as u32,
            }),
            binders,
            rhs,
        }
    }

    fn default(rhs: core::Expr) -> Alt {
        Alt {
            con: AltCon::Default,
            binders: vec![],
            rhs,
        }
    }

    /// `case cond of True -> yes; False -> no`.
    fn if_(&self, cond: core::Expr, yes: core::Expr, no: core::Expr) -> core::Expr {
        self.case(
            cond,
            vec![
                Self::alt("Bool", "True", 1, vec![], yes),
                Self::alt("Bool", "False", 0, vec![], no),
            ],
        )
    }

    fn cons(&self, head: core::Expr, tail: core::Expr) -> core::Expr {
        self.call(":", [head, tail])
    }

    /// `[]` typed `[elem]`.
    fn nil(&self, elem: &Ty) -> core::Expr {
        let list = Ty::List(Box::new(elem.clone()));
        self.typed_named("[]", crate::context::canonical_list_spelling(&list))
    }

    fn tuple(&self, elems: Vec<core::Expr>) -> core::Expr {
        let name = format!("({})", ",".repeat(elems.len() - 1));
        self.call(&name, elems)
    }

    /// `==` at the element type.
    fn eq_at(&self, elem: &Ty) -> core::Expr {
        let bool_ty = Ty::Con(TyCon::new(Symbol::intern("Bool"), Kind::Star));
        self.typed_named("==", Ty::fun(elem.clone(), Ty::fun(elem.clone(), bool_ty)))
    }

    fn int(&self, n: i64) -> core::Expr {
        core::Expr::Lit(
            Literal::Int(n),
            Ty::Con(TyCon::new(Symbol::intern("Int"), Kind::Star)),
            self.span,
        )
    }
}

/// The parameter types and result of `ty` taken `arity` arrows deep, with
/// `Ty::Error` for what the type does not say.
fn split_fun(ty: Option<Ty>, arity: usize) -> (Vec<Ty>, Ty) {
    let mut params = Vec::with_capacity(arity);
    let mut t = ty.unwrap_or(Ty::Error);
    while let Ty::Forall(_, body) = t {
        t = *body;
    }
    for _ in 0..arity {
        match t {
            Ty::Fun(p, r) => {
                params.push(*p);
                t = *r;
            }
            _ => {
                params.push(Ty::Error);
                t = Ty::Error;
            }
        }
    }
    (params, t)
}

/// The element type of a list type, or `Ty::Error`.
fn elem_of(ty: &Ty) -> Ty {
    match ty {
        Ty::List(e) => e.as_ref().clone(),
        Ty::App(f, e) if matches!(f.as_ref(), Ty::Con(c) if matches!(c.name.as_str(), "[]" | "List")) => {
            e.as_ref().clone()
        }
        _ => Ty::Error,
    }
}

/// Whether `ty` is a list type (`String` included).
fn is_list_ty(ty: &Ty) -> bool {
    !matches!(elem_of(ty), Ty::Error) || matches!(ty, Ty::Con(c) if c.name.as_str() == "String")
}

/// The library definition of the variable at `def_ref`, when it is one of
/// the `Data.List` functions defined here.
pub(crate) fn lower_list_library_fn(
    ctx: &mut LowerContext,
    def_ref: &DefRef,
) -> Option<core::Expr> {
    if ctx.is_local_value_def(def_ref.def_id) {
        return None;
    }
    let name = ctx.lookup_var(def_ref.def_id)?.name;
    let base = name
        .as_str()
        .strip_prefix("Data.List.")
        .unwrap_or(name.as_str());
    let arity = match base {
        "zipWith4" => 5,
        "zip4" => 4,
        "insertBy" | "deleteFirstsBy" => 3,
        "dropWhileEnd" | "findIndices" | "elemIndices" | "isSubsequenceOf" | "iterate'" => 2,
        "uncons" | "unsnoc" | "subsequences" | "permutations" | "singleton" => 1,
        _ => return None,
    };
    let span = def_ref.span;
    let b = Build { span };
    let (params, result) = split_fun(ctx.resolved_expr_ty_opt(span), arity);
    // Another library's function of the same name (`Data.ByteString.Short`'s
    // `uncons`, say) is typed at its own container; only a use whose last
    // argument is a list is the `Data.List` one; `singleton` and `iterate'`
    // take no list, so their result is what must be one.
    let list_side = if matches!(base, "singleton" | "iterate'") {
        &result
    } else {
        &params[arity - 1]
    };
    if !is_list_ty(list_side) {
        return None;
    }
    // iterate' = iterate (the elements are forced as they are shown). The
    // builtin itself, typed at the occurrence, not a wrapper: the WASM
    // backend unrolls `take n (iterate f x)` by the head's name.
    if base == "iterate'" {
        return ctx
            .resolved_expr_ty_opt(span)
            .map(|ty| b.typed_named("iterate", ty));
    }
    let vars: Vec<Var> = params
        .iter()
        .enumerate()
        .map(|(i, t)| ctx.fresh_var(&format!("${base}_{i}"), t.clone(), span))
        .collect();
    let p = |i: usize| b.var(&vars[i]);
    let body = match base {
        // insertBy cmp x ys = takeWhile gt ys ++ (x : dropWhile gt ys)
        //   where gt y = cmp x y == GT
        "insertBy" => {
            let elem = params[1].clone();
            let y = ctx.fresh_var("$insertBy_y", elem, span);
            let greater = b.case(
                b.app(p(0), [p(1), b.var(&y)]),
                vec![
                    Build::alt("Ordering", "GT", 2, vec![], b.named("True")),
                    Build::default(b.named("False")),
                ],
            );
            let gt = b.lam(vec![y], greater);
            b.call(
                "++",
                [
                    b.call("takeWhile", [gt.clone(), p(2)]),
                    b.cons(p(1), b.call("dropWhile", [gt, p(2)])),
                ],
            )
        }
        // deleteFirstsBy eq xs ys = foldl (\acc y -> deleteBy eq y acc) xs ys
        "deleteFirstsBy" => {
            let elem = elem_of(&params[1]);
            let acc = ctx.fresh_var("$dfb_acc", params[1].clone(), span);
            let y = ctx.fresh_var("$dfb_y", elem, span);
            let step = b.lam(
                vec![acc.clone(), y.clone()],
                b.call("deleteBy", [p(0), b.var(&y), b.var(&acc)]),
            );
            b.call("foldl", [step, p(1), p(2)])
        }
        // dropWhileEnd p = foldr (\x r -> if p x && null r then [] else x : r) []
        "dropWhileEnd" => {
            let elem = elem_of(&params[1]);
            let x = ctx.fresh_var("$dwe_x", elem.clone(), span);
            let r = ctx.fresh_var("$dwe_r", params[1].clone(), span);
            let kept = b.cons(b.var(&x), b.var(&r));
            let step_body = b.if_(
                b.app(p(0), [b.var(&x)]),
                b.if_(b.call("null", [b.var(&r)]), b.nil(&elem), kept.clone()),
                kept,
            );
            let step = b.lam(vec![x, r], step_body);
            b.call("foldr", [step, b.nil(&elem), p(1)])
        }
        // findIndices p xs = map fst (filter (p . snd) (zip [0 .. length xs] xs))
        // elemIndices x = findIndices (x ==)
        "findIndices" | "elemIndices" => {
            let elem = elem_of(&params[1]);
            let int_ty = Ty::Con(TyCon::new(Symbol::intern("Int"), Kind::Star));
            let pair_ty = Ty::Tuple(vec![int_ty, elem.clone()]);
            let pr = ctx.fresh_var("$fi_pair", pair_ty, span);
            let item = b.call("snd", [b.var(&pr)]);
            let test = if base == "findIndices" {
                b.app(p(0), [item])
            } else {
                b.app(b.eq_at(&elem), [p(0), item])
            };
            let keep = b.lam(vec![pr], test);
            let indices = b.call("enumFromTo", [b.int(0), b.call("length", [p(1)])]);
            b.call(
                "map",
                [
                    b.named("fst"),
                    b.call("filter", [keep, b.call("zip", [indices, p(1)])]),
                ],
            )
        }
        // isSubsequenceOf xs ys = null (foldl step xs ys)
        //   where step (a:as) y | a == y = as
        //         step as     _          = as
        "isSubsequenceOf" => {
            let elem = elem_of(&params[0]);
            let rest = ctx.fresh_var("$iso_rest", params[0].clone(), span);
            let y = ctx.fresh_var("$iso_y", elem.clone(), span);
            let a = ctx.fresh_var("$iso_a", elem.clone(), span);
            let tail = ctx.fresh_var("$iso_tail", params[0].clone(), span);
            let step_body = b.case(
                b.var(&rest),
                vec![
                    Build::alt(
                        "List",
                        ":",
                        1,
                        vec![a.clone(), tail.clone()],
                        b.if_(
                            b.app(b.eq_at(&elem), [b.var(&a), b.var(&y)]),
                            b.var(&tail),
                            b.var(&rest),
                        ),
                    ),
                    Build::default(b.var(&rest)),
                ],
            );
            let step = b.lam(vec![rest, y], step_body);
            b.call("null", [b.call("foldl", [step, p(0), p(1)])])
        }
        // uncons [] = Nothing; uncons (y:ys) = Just (y, ys)
        "uncons" => {
            let elem = elem_of(&params[0]);
            let y = ctx.fresh_var("$uncons_y", elem, span);
            let ys = ctx.fresh_var("$uncons_ys", params[0].clone(), span);
            b.case(
                p(0),
                vec![
                    Build::alt(
                        "List",
                        ":",
                        1,
                        vec![y.clone(), ys.clone()],
                        b.call("Just", [b.tuple(vec![b.var(&y), b.var(&ys)])]),
                    ),
                    Build::default(b.named("Nothing")),
                ],
            )
        }
        // subsequences xs = [] : nonEmpty xs, where
        //   nonEmpty = foldr (\x r -> [x] : foldr (\s acc -> s : (x : s) : acc) [] r) []
        // which gives GHC's order ([[],[1],[2],[1,2],[3],…]).
        "subsequences" => {
            let elem = elem_of(&params[0]);
            let x = ctx.fresh_var("$subs_x", elem.clone(), span);
            let r = ctx.fresh_var("$subs_r", result.clone(), span);
            let s = ctx.fresh_var("$subs_s", params[0].clone(), span);
            let acc = ctx.fresh_var("$subs_acc", result.clone(), span);
            let nil_lists =
                || b.typed_named("[]", crate::context::canonical_list_spelling(&result));
            let inner_step = b.lam(
                vec![s.clone(), acc.clone()],
                b.cons(b.var(&s), b.cons(b.cons(b.var(&x), b.var(&s)), b.var(&acc))),
            );
            let outer_body = b.cons(
                b.cons(b.var(&x), b.nil(&elem)),
                b.call("foldr", [inner_step, nil_lists(), b.var(&r)]),
            );
            let outer = b.lam(vec![x, r], outer_body);
            b.cons(b.nil(&elem), b.call("foldr", [outer, nil_lists(), p(0)]))
        }
        // zip4 as bs cs ds = zipWith3 (\a b (c, d) -> (a, b, c, d)) as bs (zip cs ds)
        "zip4" => {
            let elems: Vec<Ty> = params.iter().map(elem_of).collect();
            let a = ctx.fresh_var("$zip4_a", elems[0].clone(), span);
            let bb = ctx.fresh_var("$zip4_b", elems[1].clone(), span);
            let cd = ctx.fresh_var(
                "$zip4_cd",
                Ty::Tuple(vec![elems[2].clone(), elems[3].clone()]),
                span,
            );
            let c = ctx.fresh_var("$zip4_c", elems[2].clone(), span);
            let d = ctx.fresh_var("$zip4_d", elems[3].clone(), span);
            let quad = b.case(
                b.var(&cd),
                vec![Build::alt(
                    "(,)",
                    "(,)",
                    0,
                    vec![c.clone(), d.clone()],
                    b.tuple(vec![b.var(&a), b.var(&bb), b.var(&c), b.var(&d)]),
                )],
            );
            let f = b.lam(vec![a, bb, cd], quad);
            b.call("zipWith3", [f, p(0), p(1), b.call("zip", [p(2), p(3)])])
        }
        // zipWith4 f as bs cs ds = zipWith3 (\a b (c, d) -> f a b c d) as bs (zip cs ds)
        "zipWith4" => {
            let elems: Vec<Ty> = params[1..].iter().map(elem_of).collect();
            let a = ctx.fresh_var("$zw4_a", elems[0].clone(), span);
            let bb = ctx.fresh_var("$zw4_b", elems[1].clone(), span);
            let cd = ctx.fresh_var(
                "$zw4_cd",
                Ty::Tuple(vec![elems[2].clone(), elems[3].clone()]),
                span,
            );
            let c = ctx.fresh_var("$zw4_c", elems[2].clone(), span);
            let d = ctx.fresh_var("$zw4_d", elems[3].clone(), span);
            let applied = b.case(
                b.var(&cd),
                vec![Build::alt(
                    "(,)",
                    "(,)",
                    0,
                    vec![c.clone(), d.clone()],
                    b.app(p(0), [b.var(&a), b.var(&bb), b.var(&c), b.var(&d)]),
                )],
            );
            let f = b.lam(vec![a, bb, cd], applied);
            b.call("zipWith3", [f, p(1), p(2), b.call("zip", [p(3), p(4)])])
        }
        // singleton x = [x]
        "singleton" => b.cons(p(0), b.nil(&params[0])),
        // unsnoc [] = Nothing; unsnoc xs = Just (init xs, last xs)
        "unsnoc" => {
            let elem = elem_of(&params[0]);
            let y = ctx.fresh_var("$unsnoc_y", elem, span);
            let ys = ctx.fresh_var("$unsnoc_ys", params[0].clone(), span);
            b.case(
                p(0),
                vec![
                    Build::alt(
                        "List",
                        ":",
                        1,
                        vec![y, ys],
                        b.call(
                            "Just",
                            [b.tuple(vec![b.call("init", [p(0)]), b.call("last", [p(0)])])],
                        ),
                    ),
                    Build::default(b.named("Nothing")),
                ],
            )
        }
        // GHC's `permutations`, with its `interleave'` pair unfolded (the
        // pair's first component is always `xs ++ ts`):
        //   go xs = xs : perms xs []
        //   perms []     _  = []
        //   perms (t:ts) is = foldr (\xs r -> il t ts [] xs r) (perms ts (t:is)) (go is)
        //   il t ts pre []     r = r
        //   il t ts pre (y:ys) r = (pre ++ t : y : ys ++ ts) : il t ts (pre ++ [y]) ys r
        "permutations" => {
            let elem = elem_of(&params[0]);
            let list = params[0].clone();
            let lists = if matches!(result, Ty::Error) {
                Ty::List(Box::new(list.clone()))
            } else {
                result.clone()
            };
            let nil_lists = || b.typed_named("[]", crate::context::canonical_list_spelling(&lists));
            let go = ctx.fresh_var("$perm_go", Ty::fun(list.clone(), lists.clone()), span);
            let perms = ctx.fresh_var(
                "$perm_perms",
                Ty::fun(list.clone(), Ty::fun(list.clone(), lists.clone())),
                span,
            );
            let il = ctx.fresh_var(
                "$perm_il",
                Ty::fun(
                    elem.clone(),
                    Ty::fun(
                        list.clone(),
                        Ty::fun(
                            list.clone(),
                            Ty::fun(list.clone(), Ty::fun(lists.clone(), lists.clone())),
                        ),
                    ),
                ),
                span,
            );
            // go
            let gx = ctx.fresh_var("$perm_gx", list.clone(), span);
            let go_rhs = b.lam(
                vec![gx.clone()],
                b.cons(b.var(&gx), b.app(b.var(&perms), [b.var(&gx), b.nil(&elem)])),
            );
            // perms
            let lst = ctx.fresh_var("$perm_lst", list.clone(), span);
            let is = ctx.fresh_var("$perm_is", list.clone(), span);
            let t = ctx.fresh_var("$perm_t", elem.clone(), span);
            let ts = ctx.fresh_var("$perm_ts", list.clone(), span);
            let sx = ctx.fresh_var("$perm_sx", list.clone(), span);
            let sr = ctx.fresh_var("$perm_sr", lists.clone(), span);
            let step = b.lam(
                vec![sx.clone(), sr.clone()],
                b.app(
                    b.var(&il),
                    [b.var(&t), b.var(&ts), b.nil(&elem), b.var(&sx), b.var(&sr)],
                ),
            );
            let perms_cons = b.call(
                "foldr",
                [
                    step,
                    b.app(b.var(&perms), [b.var(&ts), b.cons(b.var(&t), b.var(&is))]),
                    b.app(b.var(&go), [b.var(&is)]),
                ],
            );
            let perms_rhs = b.lam(
                vec![lst.clone(), is.clone()],
                b.case(
                    b.var(&lst),
                    vec![
                        Build::alt("List", ":", 1, vec![t.clone(), ts.clone()], perms_cons),
                        Build::default(nil_lists()),
                    ],
                ),
            );
            // il
            let it = ctx.fresh_var("$perm_it", elem.clone(), span);
            let its = ctx.fresh_var("$perm_its", list.clone(), span);
            let pre = ctx.fresh_var("$perm_pre", list.clone(), span);
            let xs = ctx.fresh_var("$perm_xs", list.clone(), span);
            let r = ctx.fresh_var("$perm_r", lists.clone(), span);
            let y = ctx.fresh_var("$perm_y", elem.clone(), span);
            let ys = ctx.fresh_var("$perm_ys", list.clone(), span);
            let built = b.call(
                "++",
                [
                    b.var(&pre),
                    b.cons(
                        b.var(&it),
                        b.cons(b.var(&y), b.call("++", [b.var(&ys), b.var(&its)])),
                    ),
                ],
            );
            let rest = b.app(
                b.var(&il),
                [
                    b.var(&it),
                    b.var(&its),
                    b.call("++", [b.var(&pre), b.cons(b.var(&y), b.nil(&elem))]),
                    b.var(&ys),
                    b.var(&r),
                ],
            );
            let il_rhs = b.lam(
                vec![it, its, pre, xs.clone(), r.clone()],
                b.case(
                    b.var(&xs),
                    vec![
                        Build::alt("List", ":", 1, vec![y, ys], b.cons(built, rest)),
                        Build::default(b.var(&r)),
                    ],
                ),
            );
            core::Expr::Let(
                Box::new(Bind::Rec(vec![
                    (go.clone(), Box::new(go_rhs)),
                    (perms.clone(), Box::new(perms_rhs)),
                    (il, Box::new(il_rhs)),
                ])),
                // `go xs` unfolded: a cons headed by the typed input is
                // typed for `show`, the call of the local `go` is not.
                Box::new(b.cons(p(0), b.app(b.var(&perms), [p(0), b.nil(&elem)]))),
                span,
            )
        }
        _ => return None,
    };
    // A list result let-bound at its (ground) type.
    let body = if !matches!(elem_of(&result), Ty::Error) && result.free_vars().is_empty() {
        let r = ctx.fresh_var(
            &format!("${base}_result"),
            crate::context::canonical_list_spelling(&result),
            span,
        );
        core::Expr::Let(
            Box::new(Bind::NonRec(r.clone(), Box::new(body))),
            Box::new(b.var(&r)),
            span,
        )
    } else {
        body
    };
    Some(b.lam(vars, body))
}

/// `uncons`/`unsnoc` of the strict `ByteString` (and `Data.ByteString.Char8`,
/// which hir-to-core renames to it), over the primitives the backend has:
///
/// ```text
/// uncons b = if null b then Nothing else Just (head b, tail b)
/// unsnoc b = if null b then Nothing else Just (init b, last b)
/// ```
///
/// The pair is let-bound at the occurrence's result type, so `show` prints a
/// `Char8` element as a character and a `Data.ByteString` one as a number.
pub(crate) fn lower_bytestring_uncons(
    ctx: &mut LowerContext,
    span: Span,
    unsnoc: bool,
) -> core::Expr {
    let b = Build { span };
    let (params, result) = split_fun(ctx.resolved_expr_ty_opt(span), 1);
    let bytes = ctx.fresh_var("$bs_uncons", params[0].clone(), span);
    let pair_ty = match &result {
        Ty::App(_, pair) => pair.as_ref().clone(),
        _ => Ty::Error,
    };
    let (first, second) = if unsnoc {
        ("Data.ByteString.init", "Data.ByteString.last")
    } else {
        ("Data.ByteString.head", "Data.ByteString.tail")
    };
    let component = |i: usize| match &pair_ty {
        Ty::Tuple(ts) if ts.len() == 2 => ts[i].clone(),
        _ => Ty::Error,
    };
    let part = |name: &str, ty: Ty| {
        let f = b.typed_named(name, Ty::fun(params[0].clone(), ty));
        b.app(f, [b.var(&bytes)])
    };
    let pair = b.tuple(vec![part(first, component(0)), part(second, component(1))]);
    let just = b.call("Just", [pair]);
    let just = if result.free_vars().is_empty() && !matches!(result, Ty::Error) {
        let r = ctx.fresh_var("$bs_uncons_result", result.clone(), span);
        core::Expr::Let(
            Box::new(Bind::NonRec(r.clone(), Box::new(just))),
            Box::new(b.var(&r)),
            span,
        )
    } else {
        just
    };
    let null = b.app(
        b.typed_named(
            "Data.ByteString.null",
            Ty::fun(
                params[0].clone(),
                Ty::Con(TyCon::new(Symbol::intern("Bool"), Kind::Star)),
            ),
        ),
        [b.var(&bytes)],
    );
    let body = b.if_(null, b.named("Nothing"), just);
    b.lam(vec![bytes], body)
}

/// The `Data.Map` functions the backends have no implementation of, written
/// as Core over the map builtins they do have (`toAscList`, `toDescList`,
/// `fromList`, `filter`, `filterWithKey`, `unionWith`, …). As for the list
/// functions, the parameters are typed from the occurrence's type and the
/// result is let-bound at it when it is ground.
///
/// ```text
/// lookupMin m       = case toAscList m of (p:_) -> Just p; _ -> Nothing
/// findMin m         = head (toAscList m)
/// deleteMin m       = fromList (drop 1 (toAscList m))
/// minViewWithKey m  = case toAscList m of (p:r) -> Just (p, fromList r); _ -> Nothing
/// minView m         = case toAscList m of ((_, v):r) -> Just (v, fromList r); _ -> Nothing
/// partition f m     = (filter f m, filter (not . f) m)
/// elemAt i m        = toAscList m !! i
/// restrictKeys m s  = filterWithKey (\k _ -> member k s) m
/// unionsWith f ms   = foldl (unionWith f) empty ms
/// lookupLT k m      = case filter ((< k) . fst) (toDescList m) of (p:_) -> Just p; _ -> Nothing
/// ```
///
/// (`…Max`/`maxView…` and `lookupGT`/`lookupGE` walk `toDescList`/`toAscList`
/// the other way round; `foldr'` is `foldr`.)
pub(crate) fn lower_map_library_fn(ctx: &mut LowerContext, def_ref: &DefRef) -> Option<core::Expr> {
    if ctx.is_local_value_def(def_ref.def_id) {
        return None;
    }
    let name = ctx.lookup_var(def_ref.def_id)?.name;
    let base = name
        .as_str()
        .strip_prefix("Data.Map.")
        .or_else(|| name.as_str().strip_prefix("Data.IntMap."))?;
    if !bhc_types::container_library::MAP_LIBRARY.contains(&base) {
        return None;
    }
    let arity = match base {
        "foldr'" => 3,
        "partition" | "elemAt" | "restrictKeys" | "withoutKeys" | "unionsWith" | "lookupLT"
        | "lookupGT" | "lookupLE" | "lookupGE" => 2,
        "lookupMin" | "lookupMax" | "findMin" | "findMax" | "deleteMin" | "deleteMax"
        | "minView" | "maxView" | "minViewWithKey" | "maxViewWithKey" => 1,
        "insertWithKey" | "insertLookupWithKey" => 4,
        "adjustWithKey"
        | "mapKeysWith"
        | "mapAccum"
        | "mapAccumWithKey"
        | "updateLookupWithKey" => 3,
        "split" | "splitLookup" | "lookupIndex" | "findIndex" | "take" | "drop" | "splitAt"
        | "fromSet" | "partitionWithKey" | "mapEither" | "spanAntitone" | "takeWhileAntitone"
        | "dropWhileAntitone" | "deleteAt" | "fromListWithKey" => 2,
        _ => return None,
    };
    let span = def_ref.span;
    let b = Build { span };
    let occurrence = ctx.resolved_expr_ty_opt(span);
    if base == "foldr'" {
        return Some(b.typed_named("Data.Map.foldr", occurrence.unwrap_or(Ty::Error)));
    }
    let (params, result) = split_fun(occurrence, arity);
    // The map is the last parameter, except for `restrictKeys`/`withoutKeys`
    // (first) and `unionsWith` (a list of maps).
    let map_ty = match base {
        "restrictKeys" | "withoutKeys" => params[0].clone(),
        "unionsWith" => elem_of(&params[1]),
        "fromSet" | "fromListWithKey" => result.clone(),
        _ => params[arity - 1].clone(),
    };
    let (key, val) = match &map_ty {
        // `IntMap v`: the keys are `Int`.
        Ty::App(f, v) if matches!(f.as_ref(), Ty::Con(c) if c.name.as_str() == "IntMap") => (
            Ty::Con(TyCon::new(Symbol::intern("Int"), Kind::Star)),
            v.as_ref().clone(),
        ),
        Ty::App(f, v) => match f.as_ref() {
            Ty::App(c, k)
                if matches!(c.as_ref(), Ty::Con(con)
                    if runtime_map_name(con.name.as_str())) =>
            {
                (k.as_ref().clone(), v.as_ref().clone())
            }
            _ => (Ty::Error, Ty::Error),
        },
        _ => (Ty::Error, Ty::Error),
    };
    let pair_ty = Ty::Tuple(vec![key.clone(), val.clone()]);
    let pairs_ty = Ty::List(Box::new(pair_ty.clone()));
    let bool_ty = Ty::Con(TyCon::new(Symbol::intern("Bool"), Kind::Star));
    let vars: Vec<Var> = params
        .iter()
        .enumerate()
        .map(|(i, t)| ctx.fresh_var(&format!("$map_{base}_{i}"), t.clone(), span))
        .collect();
    let p = |i: usize| b.var(&vars[i]);
    let listing = |b: &Build, descending: bool, m: core::Expr| {
        let f = if descending {
            "Data.Map.toDescList"
        } else {
            "Data.Map.toAscList"
        };
        b.app(
            b.typed_named(f, Ty::fun(map_ty.clone(), pairs_ty.clone())),
            [m],
        )
    };
    let from_list = |b: &Build, list: core::Expr| {
        b.app(
            b.typed_named(
                "Data.Map.fromList",
                Ty::fun(pairs_ty.clone(), map_ty.clone()),
            ),
            [list],
        )
    };
    let descending = base.contains("Max") || base.contains("max");
    let body = match base {
        "lookupMin" | "lookupMax" => {
            let first = ctx.fresh_var("$map_first", pair_ty.clone(), span);
            let rest = ctx.fresh_var("$map_rest", pairs_ty.clone(), span);
            b.case(
                listing(&b, descending, p(0)),
                vec![
                    Build::alt(
                        "List",
                        ":",
                        1,
                        vec![first.clone(), rest],
                        b.call("Just", [b.var(&first)]),
                    ),
                    Build::default(b.named("Nothing")),
                ],
            )
        }
        "findMin" | "findMax" => b.app(
            b.typed_named("head", Ty::fun(pairs_ty.clone(), pair_ty.clone())),
            [listing(&b, descending, p(0))],
        ),
        "deleteMin" | "deleteMax" => {
            let rest = b.app(
                b.typed_named(
                    "drop",
                    Ty::fun(
                        Ty::Con(TyCon::new(Symbol::intern("Int"), Kind::Star)),
                        Ty::fun(pairs_ty.clone(), pairs_ty.clone()),
                    ),
                ),
                [b.int(1), listing(&b, descending, p(0))],
            );
            from_list(&b, rest)
        }
        "minViewWithKey" | "maxViewWithKey" | "minView" | "maxView" => {
            let first = ctx.fresh_var("$map_first", pair_ty.clone(), span);
            let rest = ctx.fresh_var("$map_rest", pairs_ty.clone(), span);
            let remaining = from_list(&b, b.var(&rest));
            let found = if base.ends_with("WithKey") {
                b.call("Just", [b.tuple(vec![b.var(&first), remaining])])
            } else {
                let k = ctx.fresh_var("$map_k", key.clone(), span);
                let v = ctx.fresh_var("$map_v", val.clone(), span);
                b.case(
                    b.var(&first),
                    vec![Build::alt(
                        "(,)",
                        "(,)",
                        0,
                        vec![k, v.clone()],
                        b.call("Just", [b.tuple(vec![b.var(&v), remaining])]),
                    )],
                )
            };
            b.case(
                listing(&b, descending, p(0)),
                vec![
                    Build::alt("List", ":", 1, vec![first, rest], found),
                    Build::default(b.named("Nothing")),
                ],
            )
        }
        "partition" => {
            let filter = || {
                b.typed_named(
                    "Data.Map.filter",
                    Ty::fun(
                        Ty::fun(val.clone(), bool_ty.clone()),
                        Ty::fun(map_ty.clone(), map_ty.clone()),
                    ),
                )
            };
            let v = ctx.fresh_var("$map_v", val.clone(), span);
            let rejected = b.lam(
                vec![v.clone()],
                b.if_(b.app(p(0), [b.var(&v)]), b.named("False"), b.named("True")),
            );
            b.tuple(vec![
                b.app(filter(), [p(0), p(1)]),
                b.app(filter(), [rejected, p(1)]),
            ])
        }
        "elemAt" => b.app(
            b.typed_named(
                "!!",
                Ty::fun(
                    pairs_ty.clone(),
                    Ty::fun(params[0].clone(), pair_ty.clone()),
                ),
            ),
            [listing(&b, false, p(1)), p(0)],
        ),
        "restrictKeys" | "withoutKeys" => {
            let k = ctx.fresh_var("$map_k", key.clone(), span);
            let v = ctx.fresh_var("$map_v", val.clone(), span);
            let member = b.app(
                b.typed_named(
                    "Data.Set.member",
                    Ty::fun(key.clone(), Ty::fun(params[1].clone(), bool_ty.clone())),
                ),
                [b.var(&k), p(1)],
            );
            let keep = if base == "restrictKeys" {
                member
            } else {
                b.if_(member, b.named("False"), b.named("True"))
            };
            b.app(
                b.typed_named(
                    "Data.Map.filterWithKey",
                    Ty::fun(
                        Ty::fun(key.clone(), Ty::fun(val.clone(), bool_ty.clone())),
                        Ty::fun(map_ty.clone(), map_ty.clone()),
                    ),
                ),
                [b.lam(vec![k, v], keep), p(0)],
            )
        }
        "unionsWith" => {
            let acc = ctx.fresh_var("$map_acc", map_ty.clone(), span);
            let next = ctx.fresh_var("$map_next", map_ty.clone(), span);
            let union_with = b.typed_named(
                "Data.Map.unionWith",
                Ty::fun(
                    params[0].clone(),
                    Ty::fun(map_ty.clone(), Ty::fun(map_ty.clone(), map_ty.clone())),
                ),
            );
            let step = b.lam(
                vec![acc.clone(), next.clone()],
                b.app(union_with, [p(0), b.var(&acc), b.var(&next)]),
            );
            b.call(
                "foldl",
                [step, b.typed_named("Data.Map.empty", map_ty.clone()), p(1)],
            )
        }
        "lookupLT" | "lookupGT" | "lookupLE" | "lookupGE" => {
            let (op, descending) = match base {
                "lookupLT" => ("<", true),
                "lookupLE" => ("<=", true),
                "lookupGT" => (">", false),
                _ => (">=", false),
            };
            let entry = ctx.fresh_var("$map_entry", pair_ty.clone(), span);
            let k = ctx.fresh_var("$map_k", key.clone(), span);
            let v = ctx.fresh_var("$map_v", val.clone(), span);
            let compare = b.app(
                b.typed_named(
                    op,
                    Ty::fun(key.clone(), Ty::fun(key.clone(), bool_ty.clone())),
                ),
                [b.var(&k), p(0)],
            );
            let test = b.lam(
                vec![entry.clone()],
                b.case(
                    b.var(&entry),
                    vec![Build::alt("(,)", "(,)", 0, vec![k, v], compare)],
                ),
            );
            let candidates = b.app(
                b.typed_named(
                    "filter",
                    Ty::fun(
                        Ty::fun(pair_ty.clone(), bool_ty.clone()),
                        Ty::fun(pairs_ty.clone(), pairs_ty.clone()),
                    ),
                ),
                [test, listing(&b, descending, p(1))],
            );
            let first = ctx.fresh_var("$map_first", pair_ty.clone(), span);
            let rest = ctx.fresh_var("$map_rest", pairs_ty.clone(), span);
            b.case(
                candidates,
                vec![
                    Build::alt(
                        "List",
                        ":",
                        1,
                        vec![first.clone(), rest],
                        b.call("Just", [b.var(&first)]),
                    ),
                    Build::default(b.named("Nothing")),
                ],
            )
        }
        _ => {
            return more_map_fns(
                ctx,
                &b,
                base,
                &vars,
                &params,
                &result,
                MapTys {
                    map: map_ty.clone(),
                    key: key.clone(),
                    val: val.clone(),
                },
            )
            .map(|body| {
                let body = typed_result(ctx, &b, base, &result, body);
                b.lam(vars.clone(), body)
            });
        }
    };
    // The result let-bound at its type when it is ground: `show` reads the
    // pair's and the `Maybe`'s element types from it.
    let body = typed_result(ctx, &b, base, &result, body);
    Some(b.lam(vars, body))
}

/// `body` let-bound at `result` when that is ground.
fn typed_result(
    ctx: &mut LowerContext,
    b: &Build,
    base: &str,
    result: &Ty,
    body: core::Expr,
) -> core::Expr {
    if result.free_vars().is_empty() && !matches!(result, Ty::Error) {
        let r = ctx.fresh_var(&format!("$map_{base}_result"), result.clone(), b.span);
        core::Expr::Let(
            Box::new(Bind::NonRec(r.clone(), Box::new(body))),
            Box::new(b.var(&r)),
            b.span,
        )
    } else {
        body
    }
}

/// The map, key and value types of a [`more_map_fns`] occurrence.
struct MapTys {
    map: Ty,
    key: Ty,
    val: Ty,
}

/// The rest of `Data.Map`'s API, over the ascending entry list:
///
/// ```text
/// split k m             = (fromList [e | e <- l, fst e < k], fromList [e | e <- l, fst e > k])
/// splitLookup k m       = (.., lookup k m, ..)
/// insertWithKey f k v m = insertWith (f k) k v m
/// adjustWithKey f k m   = adjust (f k) k m
/// mapKeysWith c f m     = fromListWith c [(f k, v) | (k, v) <- l]
/// take/drop/splitAt n   = over l
/// ...
/// ```
#[allow(clippy::too_many_arguments)]
fn more_map_fns(
    ctx: &mut LowerContext,
    b: &Build,
    base: &str,
    vars: &[Var],
    params: &[Ty],
    result: &Ty,
    tys: MapTys,
) -> Option<core::Expr> {
    let span = b.span;
    let MapTys {
        map: map_ty,
        key,
        val,
    } = tys;
    let p = |i: usize| b.var(&vars[i]);
    let pair_ty = Ty::Tuple(vec![key.clone(), val.clone()]);
    let pairs_ty = Ty::List(Box::new(pair_ty.clone()));
    let int_ty = Ty::Con(TyCon::new(Symbol::intern("Int"), Kind::Star));
    let bool_ty = Ty::Con(TyCon::new(Symbol::intern("Bool"), Kind::Star));
    // The ascending entries of a map expression.
    let listing = |m: core::Expr| {
        b.app(
            b.typed_named(
                "Data.Map.toAscList",
                Ty::fun(map_ty.clone(), pairs_ty.clone()),
            ),
            [m],
        )
    };
    // A map of type `at` from its entry list.
    let from_list_at = |at: &Ty, list: core::Expr| {
        let entries = match at {
            Ty::App(f, v) if matches!(f.as_ref(), Ty::Con(c) if c.name.as_str() == "IntMap") => {
                Ty::List(Box::new(Ty::Tuple(vec![
                    Ty::Con(TyCon::new(Symbol::intern("Int"), Kind::Star)),
                    v.as_ref().clone(),
                ])))
            }
            Ty::App(f, v) => match f.as_ref() {
                Ty::App(_, k) => Ty::List(Box::new(Ty::Tuple(vec![
                    k.as_ref().clone(),
                    v.as_ref().clone(),
                ]))),
                _ => Ty::Error,
            },
            _ => Ty::Error,
        };
        b.app(
            b.typed_named("Data.Map.fromList", Ty::fun(entries, at.clone())),
            [list],
        )
    };
    let from_list = |list: core::Expr| from_list_at(&map_ty, list);
    // `\(k, v) -> body k v` over an entry.
    let on_entry =
        |ctx: &mut LowerContext, body: &dyn Fn(&Build, core::Expr, core::Expr) -> core::Expr| {
            let e = ctx.fresh_var("$map_e", pair_ty.clone(), span);
            let k = ctx.fresh_var("$map_k", key.clone(), span);
            let v = ctx.fresh_var("$map_v", val.clone(), span);
            let rhs = body(b, b.var(&k), b.var(&v));
            b.lam(
                vec![e.clone()],
                b.case(
                    b.var(&e),
                    vec![Build::alt("(,)", "(,)", 0, vec![k, v], rhs)],
                ),
            )
        };
    let typed_list_fn = |name: &str, pred_ty: Ty| {
        b.typed_named(
            name,
            Ty::fun(pred_ty, Ty::fun(pairs_ty.clone(), pairs_ty.clone())),
        )
    };
    let entry_pred = Ty::fun(pair_ty.clone(), bool_ty.clone());
    let key_cmp = |op: &str, k: core::Expr, against: core::Expr| {
        b.app(
            b.typed_named(
                op,
                Ty::fun(key.clone(), Ty::fun(key.clone(), bool_ty.clone())),
            ),
            [k, against],
        )
    };
    let tuple_part = |i: usize| match result {
        Ty::Tuple(ts) => ts.get(i).cloned().unwrap_or(Ty::Error),
        _ => Ty::Error,
    };
    Some(match base {
        "split" | "splitLookup" => {
            let k0 = vars[0].clone();
            let below = on_entry(ctx, &|_, k, _| {
                key_cmp("<", k, core::Expr::Var(k0.clone(), span))
            });
            let above = on_entry(ctx, &|_, k, _| {
                key_cmp(">", k, core::Expr::Var(k0.clone(), span))
            });
            let lo = from_list(b.app(
                typed_list_fn("filter", entry_pred.clone()),
                [below, listing(p(1))],
            ));
            let hi = from_list(b.app(
                typed_list_fn("filter", entry_pred.clone()),
                [above, listing(p(1))],
            ));
            if base == "split" {
                b.tuple(vec![lo, hi])
            } else {
                let found = b.app(
                    b.typed_named(
                        "Data.Map.lookup",
                        Ty::fun(key.clone(), Ty::fun(map_ty.clone(), tuple_part(1))),
                    ),
                    [p(0), p(1)],
                );
                b.tuple(vec![lo, found, hi])
            }
        }
        "insertWithKey" => b.call(
            "Data.Map.insertWith",
            [b.app(p(0), [p(1)]), p(1), p(2), p(3)],
        ),
        "insertLookupWithKey" => b.tuple(vec![
            b.app(
                b.typed_named(
                    "Data.Map.lookup",
                    Ty::fun(key.clone(), Ty::fun(map_ty.clone(), tuple_part(0))),
                ),
                [p(1), p(3)],
            ),
            b.call(
                "Data.Map.insertWith",
                [b.app(p(0), [p(1)]), p(1), p(2), p(3)],
            ),
        ]),
        "adjustWithKey" => b.call("Data.Map.adjust", [b.app(p(0), [p(1)]), p(1), p(2)]),
        "updateLookupWithKey" => {
            let old = ctx.fresh_var("$map_old", val.clone(), span);
            let new = ctx.fresh_var("$map_new", val.clone(), span);
            let looked = b.app(
                b.typed_named(
                    "Data.Map.lookup",
                    Ty::fun(key.clone(), Ty::fun(map_ty.clone(), tuple_part(0))),
                ),
                [p(1), p(2)],
            );
            let updated = b.case(
                b.app(p(0), [p(1), b.var(&old)]),
                vec![
                    Build::alt(
                        "Maybe",
                        "Nothing",
                        0,
                        vec![],
                        b.tuple(vec![
                            b.call("Just", [b.var(&old)]),
                            b.call("Data.Map.delete", [p(1), p(2)]),
                        ]),
                    ),
                    Build::alt(
                        "Maybe",
                        "Just",
                        1,
                        vec![new.clone()],
                        b.tuple(vec![
                            b.call("Just", [b.var(&new)]),
                            b.call("Data.Map.insert", [p(1), b.var(&new), p(2)]),
                        ]),
                    ),
                ],
            );
            b.case(
                looked,
                vec![
                    Build::alt(
                        "Maybe",
                        "Nothing",
                        0,
                        vec![],
                        b.tuple(vec![b.named("Nothing"), p(2)]),
                    ),
                    Build::alt("Maybe", "Just", 1, vec![old], updated),
                ],
            )
        }
        "mapKeysWith" => {
            let f = vars[1].clone();
            let rekey = on_entry(ctx, &|b, k, v| {
                b.tuple(vec![b.app(core::Expr::Var(f.clone(), span), [k]), v])
            });
            let entries = match result {
                Ty::App(f, v) => match f.as_ref() {
                    Ty::App(_, k) => Ty::List(Box::new(Ty::Tuple(vec![
                        k.as_ref().clone(),
                        v.as_ref().clone(),
                    ]))),
                    _ => Ty::Error,
                },
                _ => Ty::Error,
            };
            b.app(
                b.typed_named(
                    "Data.Map.fromListWith",
                    Ty::fun(params[0].clone(), Ty::fun(entries, result.clone())),
                ),
                [p(0), b.call("map", [rekey, listing(p(2))])],
            )
        }
        "mapAccum" | "mapAccumWithKey" => {
            let acc = ctx.fresh_var("$map_acc", params[1].clone(), span);
            let e = ctx.fresh_var("$map_e", pair_ty.clone(), span);
            let k = ctx.fresh_var("$map_k", key.clone(), span);
            let v = ctx.fresh_var("$map_v", val.clone(), span);
            let acc2 = ctx.fresh_var("$map_acc2", params[1].clone(), span);
            let v2 = ctx.fresh_var("$map_v2", Ty::Error, span);
            let call = if base == "mapAccum" {
                b.app(p(0), [b.var(&acc), b.var(&v)])
            } else {
                b.app(p(0), [b.var(&acc), b.var(&k), b.var(&v)])
            };
            let step_body = b.case(
                call,
                vec![Build::alt(
                    "(,)",
                    "(,)",
                    0,
                    vec![acc2.clone(), v2.clone()],
                    b.tuple(vec![b.var(&acc2), b.tuple(vec![b.var(&k), b.var(&v2)])]),
                )],
            );
            let step = b.lam(
                vec![acc, e.clone()],
                b.case(
                    b.var(&e),
                    vec![Build::alt("(,)", "(,)", 0, vec![k.clone(), v], step_body)],
                ),
            );
            let out_acc = ctx.fresh_var("$map_out_acc", params[1].clone(), span);
            let out = ctx.fresh_var("$map_out", Ty::Error, span);
            b.case(
                b.call("mapAccumL", [step, p(1), listing(p(2))]),
                vec![Build::alt(
                    "(,)",
                    "(,)",
                    0,
                    vec![out_acc.clone(), out.clone()],
                    b.tuple(vec![
                        b.var(&out_acc),
                        from_list_at(&tuple_part(1), b.var(&out)),
                    ]),
                )],
            )
        }
        "lookupIndex" | "findIndex" => {
            let k0 = vars[0].clone();
            let is_key = on_entry(ctx, &|_, k, _| {
                key_cmp("==", k, core::Expr::Var(k0.clone(), span))
            });
            let found = b.app(
                b.typed_named(
                    "findIndex",
                    Ty::fun(
                        entry_pred.clone(),
                        Ty::fun(
                            pairs_ty.clone(),
                            Ty::App(
                                Box::new(Ty::Con(TyCon::new(
                                    Symbol::intern("Maybe"),
                                    Kind::star_to_star(),
                                ))),
                                Box::new(int_ty.clone()),
                            ),
                        ),
                    ),
                ),
                [is_key, listing(p(1))],
            );
            if base == "lookupIndex" {
                found
            } else {
                let i = ctx.fresh_var("$map_i", int_ty.clone(), span);
                b.case(
                    found,
                    vec![
                        Build::alt("Maybe", "Just", 1, vec![i.clone()], b.var(&i)),
                        Build::default(b.call(
                            "error",
                            [core::Expr::Lit(
                                Literal::String(Symbol::intern(
                                    "Map.findIndex: element is not in the map",
                                )),
                                Ty::Error,
                                span,
                            )],
                        )),
                    ],
                )
            }
        }
        "take" | "drop" => from_list(b.app(
            b.typed_named(
                base,
                Ty::fun(int_ty.clone(), Ty::fun(pairs_ty.clone(), pairs_ty.clone())),
            ),
            [p(0), listing(p(1))],
        )),
        "splitAt" => b.tuple(vec![
            from_list(b.call("take", [p(0), listing(p(1))])),
            from_list(b.call("drop", [p(0), listing(p(1))])),
        ]),
        "deleteAt" => from_list(b.call(
            "++",
            [
                b.call("take", [p(0), listing(p(1))]),
                b.call("drop", [b.call("+", [p(0), b.int(1)]), listing(p(1))]),
            ],
        )),
        "fromSet" => {
            let k = ctx.fresh_var("$map_k", key.clone(), span);
            let entry = b.lam(
                vec![k.clone()],
                b.tuple(vec![b.var(&k), b.app(p(0), [b.var(&k)])]),
            );
            from_list(b.call("map", [entry, b.call("Data.Set.toList", [p(1)])]))
        }
        "fromListWithKey" => {
            let acc = ctx.fresh_var("$map_acc", map_ty.clone(), span);
            let e = ctx.fresh_var("$map_e", pair_ty.clone(), span);
            let k = ctx.fresh_var("$map_k", key.clone(), span);
            let v = ctx.fresh_var("$map_v", val.clone(), span);
            let insert = b.call(
                "Data.Map.insertWith",
                [b.app(p(0), [b.var(&k)]), b.var(&k), b.var(&v), b.var(&acc)],
            );
            let step = b.lam(
                vec![acc, e.clone()],
                b.case(
                    b.var(&e),
                    vec![Build::alt("(,)", "(,)", 0, vec![k, v], insert)],
                ),
            );
            b.call(
                "foldl",
                [step, b.typed_named("Data.Map.empty", map_ty.clone()), p(1)],
            )
        }
        "partitionWithKey" => {
            let f = vars[0].clone();
            let keep = on_entry(ctx, &|b, k, v| {
                b.app(core::Expr::Var(f.clone(), span), [k, v])
            });
            let drop = on_entry(ctx, &|b, k, v| {
                let kept = b.app(core::Expr::Var(f.clone(), span), [k, v]);
                b.if_(kept, b.named("False"), b.named("True"))
            });
            b.tuple(vec![
                from_list(b.app(
                    typed_list_fn("filter", entry_pred.clone()),
                    [keep, listing(p(1))],
                )),
                from_list(b.app(
                    typed_list_fn("filter", entry_pred.clone()),
                    [drop, listing(p(1))],
                )),
            ])
        }
        "spanAntitone" | "takeWhileAntitone" | "dropWhileAntitone" => {
            let f = vars[0].clone();
            let test = on_entry(ctx, &|b, k, _| b.app(core::Expr::Var(f.clone(), span), [k]));
            let taken = from_list(b.app(
                typed_list_fn("takeWhile", entry_pred.clone()),
                [test.clone(), listing(p(1))],
            ));
            let dropped = from_list(b.app(
                typed_list_fn("dropWhile", entry_pred.clone()),
                [test, listing(p(1))],
            ));
            match base {
                "spanAntitone" => b.tuple(vec![taken, dropped]),
                "takeWhileAntitone" => taken,
                _ => dropped,
            }
        }
        "mapEither" => {
            let f = vars[0].clone();
            let side = |ctx: &mut LowerContext, left: bool| {
                let e = ctx.fresh_var("$map_e", pair_ty.clone(), span);
                let k = ctx.fresh_var("$map_k", key.clone(), span);
                let v = ctx.fresh_var("$map_v", val.clone(), span);
                let x = ctx.fresh_var("$map_x", Ty::Error, span);
                let (hit, tag) = if left { ("Left", 0) } else { ("Right", 1) };
                let picked = b.case(
                    b.app(core::Expr::Var(f.clone(), span), [b.var(&v)]),
                    vec![
                        Build::alt(
                            "Either",
                            hit,
                            tag,
                            vec![x.clone()],
                            b.call(":", [b.tuple(vec![b.var(&k), b.var(&x)]), b.named("[]")]),
                        ),
                        Build::default(b.named("[]")),
                    ],
                );
                b.lam(
                    vec![e.clone()],
                    b.case(
                        b.var(&e),
                        vec![Build::alt("(,)", "(,)", 0, vec![k, v], picked)],
                    ),
                )
            };
            let lefts = side(ctx, true);
            let rights = side(ctx, false);
            b.tuple(vec![
                from_list_at(&tuple_part(0), b.call("concatMap", [lefts, listing(p(1))])),
                from_list_at(&tuple_part(1), b.call("concatMap", [rights, listing(p(1))])),
            ])
        }
        _ => return None,
    })
}

/// Whether a type constructor name is `Data.Map`'s `Map`.
fn runtime_map_name(name: &str) -> bool {
    matches!(
        name,
        "Map" | "Data.Map.Map" | "Data.Map.Internal.Map" | "Data.Map.Strict.Map"
    )
}

/// `Data.Set` functions the backends have no implementation of, written as
/// Core over the set's ascending element list (`toAscList`/`fromList`):
///
/// ```text
/// split x s       = (fromList (filter (< x) l), fromList (filter (> x) l))
/// splitMember x s = (.., member x s, ..)
/// minView s       = case l of y : ys -> Just (y, fromList ys); [] -> Nothing
/// lookupLT x s    = the first of filter (< x) (toDescList s)
/// disjoint a b    = null (intersection a b)
/// ```
pub(crate) fn lower_set_library_fn(ctx: &mut LowerContext, def_ref: &DefRef) -> Option<core::Expr> {
    if ctx.is_local_value_def(def_ref.def_id) {
        return None;
    }
    let name = ctx.lookup_var(def_ref.def_id)?.name;
    let base = name.as_str().strip_prefix("Data.Set.")?;
    if !bhc_types::container_library::SET_LIBRARY.contains(&base) {
        return None;
    }
    let arity = match base {
        "minView" | "maxView" => 1,
        "split" | "splitMember" | "elemAt" | "findIndex" | "lookupIndex" | "take" | "drop"
        | "splitAt" | "deleteAt" | "lookupLT" | "lookupGT" | "lookupLE" | "lookupGE"
        | "disjoint" | "cartesianProduct" | "mapMonotonic" | "takeWhileAntitone"
        | "dropWhileAntitone" | "spanAntitone" => 2,
        _ => return None,
    };
    let span = def_ref.span;
    let b = Build { span };
    let occurrence = ctx.resolved_expr_ty_opt(span);
    let (params, result) = split_fun(occurrence, arity);
    if base == "mapMonotonic" {
        let ty = Ty::fun(params[0].clone(), Ty::fun(params[1].clone(), result));
        return Some(b.typed_named("Data.Set.map", ty));
    }
    let set_ty = params[arity - 1].clone();
    let elem = match &set_ty {
        Ty::App(_, e) => e.as_ref().clone(),
        _ => Ty::Error,
    };
    let list_ty = Ty::List(Box::new(elem.clone()));
    let bool_ty = Ty::Con(TyCon::new(Symbol::intern("Bool"), Kind::Star));
    let vars: Vec<Var> = params
        .iter()
        .enumerate()
        .map(|(i, t)| ctx.fresh_var(&format!("$set_{base}_{i}"), t.clone(), span))
        .collect();
    let p = |i: usize| b.var(&vars[i]);
    let listing = |descending: bool, s: core::Expr| {
        let f = if descending {
            "Data.Set.toDescList"
        } else {
            "Data.Set.toAscList"
        };
        b.app(
            b.typed_named(f, Ty::fun(set_ty.clone(), list_ty.clone())),
            [s],
        )
    };
    let from_list = |l: core::Expr| {
        b.app(
            b.typed_named(
                "Data.Set.fromList",
                Ty::fun(list_ty.clone(), set_ty.clone()),
            ),
            [l],
        )
    };
    // `filter (`op` x) l`, the elements compared against the first argument.
    let compared = |ctx: &mut LowerContext, op: &str, descending: bool| {
        let y = ctx.fresh_var("$set_y", elem.clone(), span);
        let test = b.lam(
            vec![y.clone()],
            b.app(
                b.typed_named(
                    op,
                    Ty::fun(elem.clone(), Ty::fun(elem.clone(), bool_ty.clone())),
                ),
                [b.var(&y), p(0)],
            ),
        );
        b.app(
            b.typed_named(
                "filter",
                Ty::fun(
                    Ty::fun(elem.clone(), bool_ty.clone()),
                    Ty::fun(list_ty.clone(), list_ty.clone()),
                ),
            ),
            [test, listing(descending, p(1))],
        )
    };
    let first =
        |ctx: &mut LowerContext, l: core::Expr, found: &dyn Fn(&Build, Var, Var) -> core::Expr| {
            let y = ctx.fresh_var("$set_first", elem.clone(), span);
            let ys = ctx.fresh_var("$set_rest", list_ty.clone(), span);
            b.case(
                l,
                vec![
                    Build::alt(
                        "List",
                        ":",
                        1,
                        vec![y.clone(), ys.clone()],
                        found(&b, y, ys),
                    ),
                    Build::default(b.named("Nothing")),
                ],
            )
        };
    let below = |ctx: &mut LowerContext| from_list(compared(ctx, "<", false));
    let above = |ctx: &mut LowerContext| from_list(compared(ctx, ">", false));
    let body = match base {
        "split" => {
            let lo = below(ctx);
            let hi = above(ctx);
            b.tuple(vec![lo, hi])
        }
        "splitMember" => {
            let lo = below(ctx);
            let hi = above(ctx);
            b.tuple(vec![lo, b.call("Data.Set.member", [p(0), p(1)]), hi])
        }
        "minView" | "maxView" => {
            let l = listing(base == "maxView", p(0));
            first(ctx, l, &|b, y, ys| {
                b.call("Just", [b.tuple(vec![b.var(&y), from_list(b.var(&ys))])])
            })
        }
        "lookupLT" | "lookupLE" | "lookupGT" | "lookupGE" => {
            let (op, descending) = match base {
                "lookupLT" => ("<", true),
                "lookupLE" => ("<=", true),
                "lookupGT" => (">", false),
                _ => (">=", false),
            };
            let l = compared(ctx, op, descending);
            first(ctx, l, &|b, y, _| b.call("Just", [b.var(&y)]))
        }
        "elemAt" => b.call("!!", [listing(false, p(1)), p(0)]),
        // The index of an element is how many smaller elements there are.
        "findIndex" | "lookupIndex" => {
            let index = b.call("length", [compared(ctx, "<", false)]);
            if base == "findIndex" {
                index
            } else {
                b.if_(
                    b.call("Data.Set.member", [p(0), p(1)]),
                    b.call("Just", [index]),
                    b.named("Nothing"),
                )
            }
        }
        "take" | "drop" => from_list(b.call(base, [p(0), listing(false, p(1))])),
        "splitAt" => b.tuple(vec![
            from_list(b.call("take", [p(0), listing(false, p(1))])),
            from_list(b.call("drop", [p(0), listing(false, p(1))])),
        ]),
        "deleteAt" => from_list(b.call(
            "++",
            [
                b.call("take", [p(0), listing(false, p(1))]),
                b.call(
                    "drop",
                    [b.call("+", [p(0), b.int(1)]), listing(false, p(1))],
                ),
            ],
        )),
        "disjoint" => b.call(
            "Data.Set.null",
            [b.call("Data.Set.intersection", [p(0), p(1)])],
        ),
        // fromList [(x, y) | x <- toAscList a, y <- toAscList b]
        "cartesianProduct" => {
            let x = ctx.fresh_var("$set_x", Ty::Error, span);
            let y = ctx.fresh_var("$set_y", Ty::Error, span);
            let pairs = b.call(
                "concatMap",
                [
                    b.lam(
                        vec![x.clone()],
                        b.call(
                            "map",
                            [
                                b.lam(vec![y.clone()], b.tuple(vec![b.var(&x), b.var(&y)])),
                                b.call("Data.Set.toAscList", [p(1)]),
                            ],
                        ),
                    ),
                    b.call("Data.Set.toAscList", [p(0)]),
                ],
            );
            b.call("Data.Set.fromList", [pairs])
        }
        "takeWhileAntitone" | "dropWhileAntitone" | "spanAntitone" => {
            let taken = from_list(b.call("takeWhile", [p(0), listing(false, p(1))]));
            let dropped = from_list(b.call("dropWhile", [p(0), listing(false, p(1))]));
            match base {
                "takeWhileAntitone" => taken,
                "dropWhileAntitone" => dropped,
                _ => b.tuple(vec![taken, dropped]),
            }
        }
        _ => return None,
    };
    let body = typed_result(ctx, &b, base, &result, body);
    Some(b.lam(vars, body))
}
