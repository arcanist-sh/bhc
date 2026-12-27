//! Witness dictionaries for the builtin value monads: `Maybe`, lists, `Either`
//! and functions, and pairs as a `Functor`.
//!
//! A `Monad m =>` (or `MonadPlus m =>`) function takes its monad as a
//! dictionary (see `LowerContext::constraint_is_dict_passed`). The builtin
//! value monads have no instance declarations to build one from, so a call at
//! `Maybe` or a list passed nothing: `inc :: Monad m => Int -> m Int` returned
//! garbage at `Maybe`, and pandoc's `safeRead :: (MonadPlus m, Read a) => …`
//! could not fail. These dictionaries are written out in Core here, in the
//! layout `dictionary::select_method` reads: superclass dictionaries first,
//! then the methods in class-registry order.

use bhc_core::{self as core, Alt, AltCon, DataCon, Var, VarId};
use bhc_index::Idx;
use bhc_intern::Symbol;
use bhc_span::Span;
use bhc_types::{Constraint, Kind, Ty, TyCon};

use crate::context::LowerContext;

/// The builtin value monad a constraint's type names.
#[derive(Clone, Copy)]
enum ValueMonad {
    Maybe,
    List,
    /// `Either e`: `Maybe`'s code, with `Left e` handed on for `Nothing`.
    Either,
    /// `(->) r`.
    Function,
    /// `(,) a`, a `Functor` only: its `Applicative` needs a `Monoid a`.
    Pair,
    /// `Map k`, a `Functor` only.
    Map,
    /// `IntMap`, a `Functor` only.
    IntMap,
    /// `s -> (s, a)`, an `Applicative` no source type names
    /// ([`state_applicative_dict`]).
    State,
}

fn value_monad_of(ty: &Ty) -> Option<ValueMonad> {
    match ty {
        Ty::List(_) => Some(ValueMonad::List),
        Ty::App(f, _) => value_monad_of(f),
        Ty::Fun(..) => Some(ValueMonad::Function),
        Ty::Tuple(parts) if parts.len() == 2 => Some(ValueMonad::Pair),
        Ty::Con(tc) => match tc.name.as_str() {
            "Maybe" => Some(ValueMonad::Maybe),
            "[]" | "List" => Some(ValueMonad::List),
            "Either" => Some(ValueMonad::Either),
            "->" | "(->)" => Some(ValueMonad::Function),
            "(,)" => Some(ValueMonad::Pair),
            name => match crate::expr::runtime_container_elems(name) {
                Some("Data.Map.elems") => Some(ValueMonad::Map),
                Some("Data.IntMap.elems") => Some(ValueMonad::IntMap),
                _ => None,
            },
        },
        _ => None,
    }
}

/// The dictionary for `constraint` when it is one of the monad-family
/// classes at `Maybe` or a list, else `None`.
pub(crate) fn value_monad_dict(
    ctx: &mut LowerContext,
    constraint: &Constraint,
    span: Span,
) -> Option<core::Expr> {
    let mut fresh = |base: &str| ctx.fresh_var(base, Ty::Error, span);
    value_monad_dict_with(&mut fresh, constraint, span)
}

/// [`value_monad_dict`] with fresh variables from `fresh`, for building
/// outside a `LowerContext` (an instance context's dictionary built in
/// `DictContext`: `Alternative Maybe` for `Semigroup (Alt Maybe a)`).
pub(crate) fn value_monad_dict_with(
    fresh: &mut dyn FnMut(&str) -> Var,
    constraint: &Constraint,
    span: Span,
) -> Option<core::Expr> {
    let monad = value_monad_of(constraint.args.first()?)?;
    let class = constraint.class.as_str();
    let has_instance = match monad {
        ValueMonad::Maybe | ValueMonad::List => true,
        ValueMonad::Either | ValueMonad::Function => {
            matches!(class, "Functor" | "Applicative" | "Monad")
        }
        ValueMonad::Pair | ValueMonad::Map | ValueMonad::IntMap | ValueMonad::State => {
            class == "Functor"
        }
    };
    if !has_instance {
        return None;
    }
    let mut b = Builder { fresh, span, monad };
    match class {
        "Functor" => Some(b.functor()),
        "Applicative" => Some(b.applicative()),
        "Monad" => Some(b.monad()),
        "Alternative" => Some(b.alternative()),
        "MonadPlus" => Some(b.monad_plus()),
        "MonadFail" => Some(b.monad_fail()),
        _ => None,
    }
}

/// The `Applicative` dictionary of `s -> (s, a)`, the applicative
/// `mapAccumL` traverses a container with.
pub(crate) fn state_applicative_dict(ctx: &mut LowerContext, span: Span) -> core::Expr {
    let mut fresh = |base: &str| ctx.fresh_var(base, Ty::Error, span);
    let monad = ValueMonad::State;
    let mut b = Builder {
        fresh: &mut fresh,
        span,
        monad,
    };
    b.applicative()
}

/// `>>=` and `pure` of `s -> (s, a)`, as [`state_applicative_dict`].
pub(crate) fn state_monad_ops(ctx: &mut LowerContext, span: Span) -> (core::Expr, core::Expr) {
    let mut fresh = |base: &str| ctx.fresh_var(base, Ty::Error, span);
    let monad = ValueMonad::State;
    let mut b = Builder {
        fresh: &mut fresh,
        span,
        monad,
    };
    (b.bind(), b.pure())
}

struct Builder<'a> {
    fresh: &'a mut dyn FnMut(&str) -> Var,
    span: Span,
    monad: ValueMonad,
}

impl Builder<'_> {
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

    fn fresh(&mut self, base: &str) -> Var {
        (self.fresh)(base)
    }

    fn var(&self, v: &Var) -> core::Expr {
        core::Expr::Var(v.clone(), self.span)
    }

    fn app(&self, f: core::Expr, x: core::Expr) -> core::Expr {
        core::Expr::App(Box::new(f), Box::new(x), self.span)
    }

    fn app2(&self, f: core::Expr, x: core::Expr, y: core::Expr) -> core::Expr {
        self.app(self.app(f, x), y)
    }

    fn lam(&self, v: Var, body: core::Expr) -> core::Expr {
        core::Expr::Lam(v, Box::new(body), self.span)
    }

    fn tuple(&self, fields: Vec<core::Expr>) -> core::Expr {
        let name = format!("({})", ",".repeat(fields.len() - 1));
        fields
            .into_iter()
            .fold(self.named(&name), |acc, f| self.app(acc, f))
    }

    fn nothing(&self) -> core::Expr {
        self.named("Nothing")
    }

    /// `Just x`, or `Right x`.
    fn just(&self, x: core::Expr) -> core::Expr {
        let con = if matches!(self.monad, ValueMonad::Either) {
            "Right"
        } else {
            "Just"
        };
        self.app(self.named(con), x)
    }

    fn nil(&self) -> core::Expr {
        self.named("[]")
    }

    fn singleton(&self, x: core::Expr) -> core::Expr {
        self.app2(self.named(":"), x, self.nil())
    }

    /// `case m of { Nothing -> on_nothing; Just x -> on_just x }`, or the same
    /// on `Right x`, where `Left e` answers `Left e`.
    fn case_maybe(
        &mut self,
        m: core::Expr,
        on_nothing: core::Expr,
        on_just: impl FnOnce(&mut Self, &Var) -> core::Expr,
    ) -> core::Expr {
        let con = |ty: &str, name: &str, tag: u32, arity: u32| {
            AltCon::DataCon(DataCon {
                name: Symbol::intern(name),
                ty_con: TyCon::new(Symbol::intern(ty), Kind::Star),
                tag,
                arity,
            })
        };
        let failed = if matches!(self.monad, ValueMonad::Either) {
            let e = self.fresh("e");
            let rhs = self.app(self.named("Left"), self.var(&e));
            Alt {
                con: con("Either", "Left", 0, 1),
                binders: vec![e],
                rhs,
            }
        } else {
            Alt {
                con: con("Maybe", "Nothing", 0, 0),
                binders: vec![],
                rhs: on_nothing,
            }
        };
        let x = self.fresh("x");
        let rhs = on_just(self, &x);
        let succeeded = Alt {
            con: if matches!(self.monad, ValueMonad::Either) {
                con("Either", "Right", 1, 1)
            } else {
                con("Maybe", "Just", 1, 1)
            },
            binders: vec![x],
            rhs,
        };
        core::Expr::Case(Box::new(m), vec![failed, succeeded], Ty::Error, self.span)
    }

    /// `case p of { (a, x) -> body a x }`.
    fn case_pair(
        &mut self,
        p: &Var,
        body: impl FnOnce(&mut Self, &Var, &Var) -> core::Expr,
    ) -> core::Expr {
        self.case_pair_of(self.var(p), body)
    }

    /// `case e of { (a, x) -> body a x }`.
    fn case_pair_of(
        &mut self,
        e: core::Expr,
        body: impl FnOnce(&mut Self, &Var, &Var) -> core::Expr,
    ) -> core::Expr {
        let (a, x) = (self.fresh("a"), self.fresh("x"));
        let rhs = body(self, &a, &x);
        let pair = DataCon {
            name: Symbol::intern("(,)"),
            ty_con: TyCon::new(Symbol::intern("(,)"), Kind::Star),
            tag: 0,
            arity: 2,
        };
        let alt = Alt {
            con: AltCon::DataCon(pair),
            binders: vec![a, x],
            rhs,
        };
        core::Expr::Case(Box::new(e), vec![alt], Ty::Error, self.span)
    }

    /// `\s -> case m s of { (s1, x) -> body s1 x }`.
    fn state_step(
        &mut self,
        m: &Var,
        body: impl FnOnce(&mut Self, &Var, &Var) -> core::Expr,
    ) -> core::Expr {
        let s = self.fresh("s");
        let run = self.app(self.var(m), self.var(&s));
        let stepped = self.case_pair_of(run, body);
        self.lam(s, stepped)
    }

    /// `\r -> body r`, a function's reader argument.
    fn reader(&mut self, body: impl FnOnce(&Self, core::Expr) -> core::Expr) -> core::Expr {
        let r = self.fresh("r");
        let inner = body(self, self.var(&r));
        self.lam(r, inner)
    }

    /// `\a b -> body a b`.
    fn lam2(&mut self, body: impl FnOnce(&mut Self, &Var, &Var) -> core::Expr) -> core::Expr {
        let a = self.fresh("a");
        let b = self.fresh("b");
        let inner = body(self, &a, &b);
        self.lam(a, self.lam(b, inner))
    }

    /// `concatMap f xs`.
    fn concat_map(&self, f: core::Expr, xs: core::Expr) -> core::Expr {
        self.app2(self.named("concatMap"), f, xs)
    }

    fn fmap(&mut self) -> core::Expr {
        match self.monad {
            ValueMonad::State => self.lam2(|b, f, m| {
                b.state_step(m, |b, s, x| {
                    let mapped = b.app(b.var(f), b.var(x));
                    b.tuple(vec![b.var(s), mapped])
                })
            }),
            ValueMonad::Maybe | ValueMonad::Either => self.lam2(|b, f, m| {
                let nothing = b.nothing();
                b.case_maybe(b.var(m), nothing, |b, x| b.just(b.app(b.var(f), b.var(x))))
            }),
            // Applied, not the bare builtin: `map` reached as a value took
            // its list as already evaluated, and a recursive `Applicative f
            // =>` function hands it the recursive call as a thunk
            // (`go n = fmap (n :) (go (n - 1))` at lists crashed; #66).
            ValueMonad::Function => self.lam2(|b, f, g| {
                let (f, g) = (b.var(f), b.var(g));
                b.reader(|b, r| b.app(f, b.app(g, r)))
            }),
            ValueMonad::Pair => self.lam2(|b, f, p| {
                b.case_pair(p, |b, a, x| {
                    let mapped = b.app(b.var(f), b.var(x));
                    b.tuple(vec![b.var(a), mapped])
                })
            }),
            ValueMonad::List => self.lam2(|b, f, xs| b.app2(b.named("map"), b.var(f), b.var(xs))),
            ValueMonad::Map => {
                self.lam2(|b, f, m| b.app2(b.named("Data.Map.map"), b.var(f), b.var(m)))
            }
            ValueMonad::IntMap => {
                self.lam2(|b, f, m| b.app2(b.named("Data.IntMap.map"), b.var(f), b.var(m)))
            }
        }
    }

    fn replace(&mut self) -> core::Expr {
        match self.monad {
            ValueMonad::State => {
                self.lam2(|b, y, m| b.state_step(m, |b, s, _| b.tuple(vec![b.var(s), b.var(y)])))
            }
            ValueMonad::Maybe | ValueMonad::Either => self.lam2(|b, y, m| {
                let nothing = b.nothing();
                b.case_maybe(b.var(m), nothing, |b, _| b.just(b.var(y)))
            }),
            ValueMonad::Function => self.lam2(|b, y, _| b.reader(|b, _| b.var(y))),
            ValueMonad::Pair => {
                self.lam2(|b, y, p| b.case_pair(p, |b, a, _| b.tuple(vec![b.var(a), b.var(y)])))
            }
            ValueMonad::List => self.lam2(|b, y, xs| {
                let ignored = b.fresh("_");
                let k = b.lam(ignored, b.var(y));
                b.app2(b.named("map"), k, b.var(xs))
            }),
            ValueMonad::Map | ValueMonad::IntMap => self.lam2(|b, y, m| {
                let map = if matches!(b.monad, ValueMonad::Map) {
                    b.named("Data.Map.map")
                } else {
                    b.named("Data.IntMap.map")
                };
                let ignored = b.fresh("_");
                let k = b.lam(ignored, b.var(y));
                b.app2(map, k, b.var(m))
            }),
        }
    }

    fn pure(&mut self) -> core::Expr {
        let x = self.fresh("x");
        let body = match self.monad {
            ValueMonad::State => {
                let s = self.fresh("s");
                let pair = self.tuple(vec![self.var(&s), self.var(&x)]);
                self.lam(s, pair)
            }
            ValueMonad::Maybe | ValueMonad::Either => self.just(self.var(&x)),
            ValueMonad::List => self.singleton(self.var(&x)),
            ValueMonad::Function => self.reader(|b, _| b.var(&x)),
            ValueMonad::Pair | ValueMonad::Map | ValueMonad::IntMap => self.no_instance(),
        };
        self.lam(x, body)
    }

    fn ap(&mut self) -> core::Expr {
        match self.monad {
            ValueMonad::State => self.lam2(|b, mf, mx| {
                b.state_step(mf, |b, s, f| {
                    let run = b.app(b.var(mx), b.var(s));
                    b.case_pair_of(run, |b, s, x| {
                        let applied = b.app(b.var(f), b.var(x));
                        b.tuple(vec![b.var(s), applied])
                    })
                })
            }),
            ValueMonad::Maybe | ValueMonad::Either => self.lam2(|b, mf, mx| {
                let nothing = b.nothing();
                b.case_maybe(b.var(mf), nothing, |b, f| {
                    let nothing = b.nothing();
                    b.case_maybe(b.var(mx), nothing, |b, x| b.just(b.app(b.var(f), b.var(x))))
                })
            }),
            ValueMonad::Function => self.lam2(|b, f, g| {
                let (f, g) = (b.var(f), b.var(g));
                b.reader(|b, r| b.app2(f, r.clone(), b.app(g, r)))
            }),
            ValueMonad::List => self.lam2(|b, fs, xs| {
                let f = b.fresh("f");
                let inner = b.app2(b.named("map"), b.var(&f), b.var(xs));
                let k = b.lam(f, inner);
                b.concat_map(k, b.var(fs))
            }),
            _ => self.no_instance(),
        }
    }

    /// `*>` (and `>>`): run the first, keep the second.
    fn then(&mut self) -> core::Expr {
        match self.monad {
            ValueMonad::State => {
                self.lam2(|b, x, y| b.state_step(x, |b, s, _| b.app(b.var(y), b.var(s))))
            }
            ValueMonad::Maybe | ValueMonad::Either => self.lam2(|b, x, y| {
                let nothing = b.nothing();
                b.case_maybe(b.var(x), nothing, |b, _| b.var(y))
            }),
            ValueMonad::Function => self.lam2(|b, _, g| b.reader(|b, r| b.app(b.var(g), r))),
            ValueMonad::List => self.lam2(|b, xs, ys| {
                let ignored = b.fresh("_");
                let k = b.lam(ignored, b.var(ys));
                b.concat_map(k, b.var(xs))
            }),
            _ => self.no_instance(),
        }
    }

    /// `<*`: run both, keep the first.
    fn before(&mut self) -> core::Expr {
        match self.monad {
            ValueMonad::State => self.lam2(|b, mx, my| {
                b.state_step(mx, |b, s, x| {
                    let run = b.app(b.var(my), b.var(s));
                    b.case_pair_of(run, |b, s, _| b.tuple(vec![b.var(s), b.var(x)]))
                })
            }),
            ValueMonad::Maybe | ValueMonad::Either => self.lam2(|b, x, y| {
                let nothing = b.nothing();
                b.case_maybe(b.var(x), nothing, |b, v| {
                    let nothing = b.nothing();
                    b.case_maybe(b.var(y), nothing, |b, _| b.just(b.var(v)))
                })
            }),
            ValueMonad::Function => self.lam2(|b, f, _| b.reader(|b, r| b.app(b.var(f), r))),
            ValueMonad::List => self.lam2(|b, xs, ys| {
                let v = b.fresh("v");
                let ignored = b.fresh("_");
                let keep = b.lam(ignored, b.singleton(b.var(&v)));
                let inner = b.concat_map(keep, b.var(ys));
                let k = b.lam(v, inner);
                b.concat_map(k, b.var(xs))
            }),
            _ => self.no_instance(),
        }
    }

    fn bind(&mut self) -> core::Expr {
        match self.monad {
            ValueMonad::State => {
                self.lam2(|b, m, k| b.state_step(m, |b, s, x| b.app2(b.var(k), b.var(x), b.var(s))))
            }
            ValueMonad::Maybe | ValueMonad::Either => self.lam2(|b, m, k| {
                let nothing = b.nothing();
                b.case_maybe(b.var(m), nothing, |b, x| b.app(b.var(k), b.var(x)))
            }),
            ValueMonad::Function => self.lam2(|b, m, k| {
                let (m, k) = (b.var(m), b.var(k));
                b.reader(|b, r| b.app2(k, b.app(m, r.clone()), r))
            }),
            ValueMonad::List => self.lam2(|b, xs, k| b.concat_map(b.var(k), b.var(xs))),
            _ => self.no_instance(),
        }
    }

    fn plus(&mut self) -> core::Expr {
        match self.monad {
            ValueMonad::Maybe => self.lam2(|b, x, y| {
                let y_e = b.var(y);
                b.case_maybe(b.var(x), y_e, |b, v| b.just(b.var(v)))
            }),
            ValueMonad::List => self.named("++"),
            _ => self.no_instance(),
        }
    }

    fn zero(&self) -> core::Expr {
        match self.monad {
            ValueMonad::Maybe => self.nothing(),
            ValueMonad::List => self.nil(),
            _ => self.no_instance(),
        }
    }

    /// A method of a class the type has no dictionary of
    /// ([`value_monad_dict_with`] builds none).
    fn no_instance(&self) -> core::Expr {
        self.named("undefined")
    }

    // Layouts follow the class registry: Functor [fmap, <$]; Applicative
    // [Functor | pure, <*>, *>, <*]; Monad [Applicative | >>=, >>];
    // Alternative [Applicative | <|>, empty]; MonadPlus [Monad, Alternative | mplus, mzero];
    // MonadFail [Monad | fail].

    fn functor(&mut self) -> core::Expr {
        let fields = vec![self.fmap(), self.replace()];
        self.tuple(fields)
    }

    fn applicative(&mut self) -> core::Expr {
        let fields = vec![
            self.functor(),
            self.pure(),
            self.ap(),
            self.then(),
            self.before(),
        ];
        self.tuple(fields)
    }

    fn monad(&mut self) -> core::Expr {
        let fields = vec![self.applicative(), self.bind(), self.then()];
        self.tuple(fields)
    }

    fn alternative(&mut self) -> core::Expr {
        let fields = vec![self.applicative(), self.plus(), self.zero()];
        self.tuple(fields)
    }

    fn monad_plus(&mut self) -> core::Expr {
        let fields = vec![self.monad(), self.alternative(), self.plus(), self.zero()];
        self.tuple(fields)
    }

    /// MonadFail [Monad | fail]: `fail _ = Nothing` / `[]`.
    fn monad_fail(&mut self) -> core::Expr {
        let message = self.fresh("$fail_msg");
        let fail = self.lam(message, self.zero());
        let fields = vec![self.monad(), fail];
        self.tuple(fields)
    }
}
