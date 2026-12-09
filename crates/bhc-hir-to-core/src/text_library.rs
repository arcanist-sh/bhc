//! `Data.Text` functions the backends have no implementation of, written as
//! Core over `Data.Text.pack`/`unpack` and the list builtins.
//!
//! Like `list_library`, each is lowered where the library variable occurs, so
//! partial applications work, and the simplifier beta-reduces the saturated
//! ones. Parameters and results carry the functions' (monomorphic) types:
//! codegen's `show` reads element types from Core.

use bhc_core::{self as core, Alt, AltCon, Bind, DataCon, Literal, Var, VarId};
use bhc_hir::DefRef;
use bhc_index::Idx;
use bhc_intern::Symbol;
use bhc_span::Span;
use bhc_types::{Kind, Ty, TyCon};

use crate::context::LowerContext;

fn con(name: &str) -> Ty {
    Ty::Con(TyCon::new(Symbol::intern(name), Kind::Star))
}

fn text() -> Ty {
    con("Text")
}

fn char_ty() -> Ty {
    con("Char")
}

fn int() -> Ty {
    con("Int")
}

fn string() -> Ty {
    Ty::List(Box::new(char_ty()))
}

fn list(t: Ty) -> Ty {
    Ty::List(Box::new(t))
}

fn maybe(t: Ty) -> Ty {
    Ty::App(
        Box::new(Ty::Con(TyCon::new(
            Symbol::intern("Maybe"),
            Kind::star_to_star(),
        ))),
        Box::new(t),
    )
}

struct Build {
    span: Span,
}

impl Build {
    fn named(&self, name: &str) -> core::Expr {
        core::Expr::Var(
            Var {
                name: Symbol::intern(name),
                id: VarId::new(0),
                ty: Ty::Error,
                checked_ty: Ty::Error,
            },
            self.span,
        )
    }

    fn var(&self, v: &Var) -> core::Expr {
        core::Expr::Var(v.clone(), self.span)
    }

    fn call(&self, name: &str, args: impl IntoIterator<Item = core::Expr>) -> core::Expr {
        self.app(self.named(name), args)
    }

    fn app(&self, f: core::Expr, args: impl IntoIterator<Item = core::Expr>) -> core::Expr {
        args.into_iter().fold(f, |acc, a| {
            core::Expr::App(Box::new(acc), Box::new(a), self.span)
        })
    }

    fn lam(&self, params: Vec<Var>, body: core::Expr) -> core::Expr {
        params.into_iter().rev().fold(body, |inner, p| {
            core::Expr::Lam(p, Box::new(inner), self.span)
        })
    }

    fn int(&self, n: i64) -> core::Expr {
        core::Expr::Lit(Literal::Int(n), int(), self.span)
    }

    fn pack(&self, s: core::Expr) -> core::Expr {
        self.call("Data.Text.pack", [s])
    }

    fn unpack(&self, t: core::Expr) -> core::Expr {
        self.call("Data.Text.unpack", [t])
    }

    fn tuple(&self, elems: Vec<core::Expr>) -> core::Expr {
        let name = format!("({})", ",".repeat(elems.len() - 1));
        self.call(&name, elems)
    }

    fn if_(&self, cond: core::Expr, yes: core::Expr, no: core::Expr) -> core::Expr {
        core::Expr::Case(
            Box::new(cond),
            vec![
                Self::alt("Bool", "True", 1, vec![], yes),
                Self::alt("Bool", "False", 0, vec![], no),
            ],
            Ty::Error,
            self.span,
        )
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

    /// `case e of (a, b) -> rhs`.
    fn case_pair(&self, e: core::Expr, a: Var, b: Var, rhs: core::Expr) -> core::Expr {
        core::Expr::Case(
            Box::new(e),
            vec![Self::alt("(,)", "(,)", 0, vec![a, b], rhs)],
            Ty::Error,
            self.span,
        )
    }

    /// `let r :: ty = e in r`.
    fn typed(&self, ctx: &mut LowerContext, ty: Ty, e: core::Expr) -> core::Expr {
        let r = ctx.fresh_var(
            "$text_result",
            crate::context::canonical_list_spelling(&ty),
            self.span,
        );
        core::Expr::Let(
            Box::new(Bind::NonRec(r.clone(), Box::new(e))),
            Box::new(self.var(&r)),
            self.span,
        )
    }
}

/// The parameter types and result of each supported `Data.Text` function.
fn signature(name: &str) -> Option<(Vec<Ty>, Ty)> {
    let t = text;
    let c = char_ty;
    let pred = || Ty::fun(c(), con("Bool"));
    Some(match name {
        "justifyLeft" | "justifyRight" | "center" => (vec![int(), c(), t()], t()),
        "transpose" => (vec![list(t())], list(t())),
        "maximum" | "minimum" => (vec![t()], c()),
        "splitAt" => (vec![int(), t()], Ty::Tuple(vec![t(), t()])),
        "breakOn" | "breakOnEnd" => (vec![t(), t()], Ty::Tuple(vec![t(), t()])),
        "breakOnAll" => (vec![t(), t()], list(Ty::Tuple(vec![t(), t()]))),
        "inits" | "tails" => (vec![t()], list(t())),
        "chunksOf" => (vec![int(), t()], list(t())),
        "commonPrefixes" => (vec![t(), t()], maybe(Ty::Tuple(vec![t(), t(), t()]))),
        "elem" => (vec![c(), t()], con("Bool")),
        "find" => (vec![pred(), t()], maybe(c())),
        "findIndex" => (vec![pred(), t()], maybe(int())),
        "partition" => (vec![pred(), t()], Ty::Tuple(vec![t(), t()])),
        "index" => (vec![t(), int()], c()),
        "compareLength" => (vec![t(), int()], con("Ordering")),
        "zip" => (vec![t(), t()], list(Ty::Tuple(vec![c(), c()]))),
        "zipWith" => (vec![Ty::fun(c(), Ty::fun(c(), c())), t(), t()], t()),
        "scanl" => (vec![Ty::fun(c(), Ty::fun(c(), c())), c(), t()], t()),
        _ => return None,
    })
}

/// The polymorphic folds and builders, over the unpacked text:
///
/// ```text
/// foldr f z t     = foldr f z (unpack t)          -- likewise foldl
/// unfoldr f x     = pack (unfoldr f x)
/// mapAccumL f z t = case mapAccumL f z (unpack t) of (a, cs) -> (a, pack cs)
/// ```
fn polymorphic(ctx: &mut LowerContext, b: &Build, base: &str) -> Option<core::Expr> {
    let span = b.span;
    let arity = match base {
        "foldr" | "foldl" | "mapAccumL" => 3,
        "unfoldr" => 2,
        _ => return None,
    };
    let vars: Vec<Var> = (0..arity)
        .map(|i| ctx.fresh_var(&format!("$text_{base}_{i}"), Ty::Error, span))
        .collect();
    let p = |i: usize| b.var(&vars[i]);
    let body = match base {
        "foldr" | "foldl" => b.call(base, [p(0), p(1), b.unpack(p(2))]),
        "unfoldr" => {
            let packed = b.pack(b.call("unfoldr", [p(0), p(1)]));
            b.typed(ctx, text(), packed)
        }
        _ => {
            let a = ctx.fresh_var("$tacc_a", Ty::Error, span);
            let cs = ctx.fresh_var("$tacc_cs", string(), span);
            let rhs = b.tuple(vec![b.var(&a), b.pack(b.var(&cs))]);
            b.case_pair(
                b.call("mapAccumL", [p(0), p(1), b.unpack(p(2))]),
                a,
                cs,
                rhs,
            )
        }
    };
    Some(b.lam(vars, body))
}

/// `Data.Text.<name>` as Core, for the functions [`signature`] lists.
pub(crate) fn lower_text_library_fn(
    ctx: &mut LowerContext,
    def_ref: &DefRef,
) -> Option<core::Expr> {
    if ctx.is_local_value_def(def_ref.def_id) {
        return None;
    }
    let name = ctx.lookup_var(def_ref.def_id)?.name;
    let base = name.as_str().strip_prefix("Data.Text.")?;
    let span = def_ref.span;
    let b = Build { span };
    if let Some(e) = polymorphic(ctx, &b, base) {
        return Some(e);
    }
    let (params, result) = signature(base)?;
    let vars: Vec<Var> = params
        .iter()
        .enumerate()
        .map(|(i, t)| ctx.fresh_var(&format!("$text_{base}_{i}"), t.clone(), span))
        .collect();
    let p = |i: usize| b.var(&vars[i]);
    // The text argument, unpacked.
    let s = |i: usize| b.unpack(b.var(&vars[i]));
    let body = match base {
        // justifyLeft k c t = pack (s ++ replicate (k - length s) c)
        "justifyLeft" | "justifyRight" => {
            let pad = b.call(
                "replicate",
                [b.call("-", [p(0), b.call("length", [s(2)])]), p(1)],
            );
            let (l, r) = if base == "justifyLeft" {
                (s(2), pad)
            } else {
                (pad, s(2))
            };
            b.pack(b.call("++", [l, r]))
        }
        // center k c t: d = k - length s; r = d `div` 2; l = d - r;
        //   pack (replicate l c ++ s ++ replicate r c)
        "center" => {
            let d = ctx.fresh_var("$center_d", int(), span);
            let r = ctx.fresh_var("$center_r", int(), span);
            let body = b.pack(b.call(
                "++",
                [
                    b.call("replicate", [b.call("-", [b.var(&d), b.var(&r)]), p(1)]),
                    b.call("++", [s(2), b.call("replicate", [b.var(&r), p(1)])]),
                ],
            ));
            let with_r = core::Expr::Let(
                Box::new(Bind::NonRec(
                    r,
                    Box::new(b.call("div", [b.var(&d), b.int(2)])),
                )),
                Box::new(body),
                span,
            );
            core::Expr::Let(
                Box::new(Bind::NonRec(
                    d,
                    Box::new(b.call("-", [p(0), b.call("length", [s(2)])])),
                )),
                Box::new(with_r),
                span,
            )
        }
        // transpose ts = map pack (transpose (map unpack ts))
        "transpose" => b.call(
            "map",
            [
                b.named("Data.Text.pack"),
                b.call(
                    "transpose",
                    [b.call("map", [b.named("Data.Text.unpack"), p(0)])],
                ),
            ],
        ),
        "maximum" | "minimum" => b.call(base, [s(0)]),
        "elem" => b.call("elem", [p(0), s(1)]),
        "find" | "findIndex" => b.call(base, [p(0), s(1)]),
        "index" => b.call("!!", [s(0), p(1)]),
        // compareLength t n = compare (length s) n
        "compareLength" => b.call("compare", [b.call("length", [s(0)]), p(1)]),
        "zip" => b.call("zip", [s(0), s(1)]),
        "zipWith" => b.pack(b.call("zipWith", [p(0), s(1), s(2)])),
        "scanl" => b.pack(b.call("scanl", [p(0), p(1), s(2)])),
        "inits" | "tails" => b.call("map", [b.named("Data.Text.pack"), b.call(base, [s(0)])]),
        // splitAt n t = (pack (take n s), pack (drop n s))
        "splitAt" => b.tuple(vec![
            b.pack(b.call("take", [p(0), s(1)])),
            b.pack(b.call("drop", [p(0), s(1)])),
        ]),
        // partition f t = case partition f s of (a, c) -> (pack a, pack c)
        "partition" => {
            let a = ctx.fresh_var("$tpart_a", string(), span);
            let c = ctx.fresh_var("$tpart_b", string(), span);
            let rhs = b.tuple(vec![b.pack(b.var(&a)), b.pack(b.var(&c))]);
            b.case_pair(b.call("partition", [p(0), s(1)]), a, c, rhs)
        }
        // chunksOf k t = if k <= 0 then [] else go s
        //   where go xs = if null xs then [] else pack (take k xs) : go (drop k xs)
        "chunksOf" => {
            let go = ctx.fresh_var("$chunks_go", Ty::fun(string(), list(text())), span);
            let xs = ctx.fresh_var("$chunks_xs", string(), span);
            let go_body = b.if_(
                b.call("null", [b.var(&xs)]),
                b.named("[]"),
                b.call(
                    ":",
                    [
                        b.pack(b.call("take", [p(0), b.var(&xs)])),
                        b.app(b.var(&go), [b.call("drop", [p(0), b.var(&xs)])]),
                    ],
                ),
            );
            let go_rhs = b.lam(vec![xs], go_body);
            b.if_(
                b.call("<=", [p(0), b.int(0)]),
                b.named("[]"),
                core::Expr::Let(
                    Box::new(Bind::Rec(vec![(go.clone(), Box::new(go_rhs))])),
                    Box::new(b.app(b.var(&go), [s(1)])),
                    span,
                ),
            )
        }
        // commonPrefixes a c: n = length (takeWhile id (zipWith (==) sa sc));
        //   if n == 0 then Nothing
        //   else Just (pack (take n sa), pack (drop n sa), pack (drop n sc))
        "commonPrefixes" => {
            let n = ctx.fresh_var("$cp_n", int(), span);
            let x = ctx.fresh_var("$cp_x", con("Bool"), span);
            let same = b.call("zipWith", [b.named("=="), s(0), s(1)]);
            let id = b.lam(vec![x.clone()], b.var(&x));
            let len = b.call("length", [b.call("takeWhile", [id, same])]);
            let just = b.call(
                "Just",
                [b.tuple(vec![
                    b.pack(b.call("take", [b.var(&n), s(0)])),
                    b.pack(b.call("drop", [b.var(&n), s(0)])),
                    b.pack(b.call("drop", [b.var(&n), s(1)])),
                ])],
            );
            core::Expr::Let(
                Box::new(Bind::NonRec(n.clone(), Box::new(len))),
                Box::new(b.if_(
                    b.call("==", [b.var(&n), b.int(0)]),
                    b.named("Nothing"),
                    just,
                )),
                span,
            )
        }
        // With ps = splitOn pat t (pattern pieces) and n = length ps:
        //   breakOn:    n < 2 -> (t, "");  else (head ps, pat ++ join (tail ps))
        //   breakOnEnd: n < 2 -> ("", t);  else (join (init ps) ++ pat, last ps)
        //   breakOnAll: [(join (take i ps), pat ++ join (drop i ps)) | i <- [1 .. n-1]]
        // where join = intercalate pat (on Text, so the pieces stay Text).
        "breakOn" | "breakOnEnd" | "breakOnAll" => {
            let ps = ctx.fresh_var("$bo_ps", list(text()), span);
            let n = ctx.fresh_var("$bo_n", int(), span);
            let join = |e: core::Expr| b.call("Data.Text.intercalate", [p(0), e]);
            let with_pat = |e: core::Expr, pat_first: bool| {
                let (l, r) = if pat_first {
                    (s(0), b.unpack(e))
                } else {
                    (b.unpack(e), s(0))
                };
                b.pack(b.call("++", [l, r]))
            };
            let empty = b.pack(b.named("[]"));
            let found = match base {
                "breakOn" => b.tuple(vec![
                    b.call("head", [b.var(&ps)]),
                    with_pat(join(b.call("tail", [b.var(&ps)])), true),
                ]),
                "breakOnEnd" => b.tuple(vec![
                    with_pat(join(b.call("init", [b.var(&ps)])), false),
                    b.call("last", [b.var(&ps)]),
                ]),
                _ => {
                    let i = ctx.fresh_var("$bo_i", int(), span);
                    let pair = b.tuple(vec![
                        join(b.call("take", [b.var(&i), b.var(&ps)])),
                        with_pat(join(b.call("drop", [b.var(&i), b.var(&ps)])), true),
                    ]);
                    b.call(
                        "map",
                        [
                            b.lam(vec![i], pair),
                            b.call("enumFromTo", [b.int(1), b.call("-", [b.var(&n), b.int(1)])]),
                        ],
                    )
                }
            };
            let missing = match base {
                "breakOn" => b.tuple(vec![p(1), empty]),
                "breakOnEnd" => b.tuple(vec![empty, p(1)]),
                _ => b.named("[]"),
            };
            let body = b.if_(b.call("<", [b.var(&n), b.int(2)]), missing, found);
            let with_n = core::Expr::Let(
                Box::new(Bind::NonRec(n, Box::new(b.call("length", [b.var(&ps)])))),
                Box::new(body),
                span,
            );
            core::Expr::Let(
                Box::new(Bind::NonRec(
                    ps,
                    Box::new(b.call("Data.Text.splitOn", [p(0), p(1)])),
                )),
                Box::new(with_n),
                span,
            )
        }
        _ => return None,
    };
    let body = b.typed(ctx, result, body);
    Some(b.lam(vars, body))
}
