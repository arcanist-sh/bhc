//! `newtype W a = W a deriving (Semigroup, Num, …)`, written out as the
//! instances it stands for.
//!
//! The instance of a newtype over a type parameter is the parameter's, whose
//! dictionary only the use site has. Taken for a newtype over a known type, as
//! the other newtype derivations are, `W "a" <> W "b"` did not compile and
//! `W 1 / W 4` computed with a `Double`'s bits.
//!
//! ```text
//! instance Num a => Num (W a) where
//!   W x + W y     = W (x + y)
//!   fromInteger n = W (fromInteger n)
//!   …
//! ```
//!
//! A newtype over anything else (`newtype L a = L [a]`) keeps its `deriving`
//! clause and the derivation that goes with it.

use crate::context::{DefKind, LowerContext};
use crate::derive_traversable::Writer;
use bhc_hir as hir;
use bhc_intern::Symbol;
use bhc_span::Span;
use bhc_types::{Constraint, Kind, Ty, TyCon};

/// The classes derived here, with their methods. A method's shape names its
/// arguments and, after `>`, its result: `w` the newtype, `r` a pair of it,
/// `x` any other type; for a result also `l` a list of the newtype and `q` a
/// pair with it second.
const CLASSES: &[(&str, &[(&str, &str)])] = &[
    ("Semigroup", &[("<>", "ww>w")]),
    ("Monoid", &[("mempty", ">w")]),
    (
        "Num",
        &[
            ("+", "ww>w"),
            ("-", "ww>w"),
            ("*", "ww>w"),
            ("negate", "w>w"),
            ("abs", "w>w"),
            ("signum", "w>w"),
            ("fromInteger", "x>w"),
        ],
    ),
    ("Real", &[("toRational", "w>x")]),
    (
        "Integral",
        &[
            ("quot", "ww>w"),
            ("rem", "ww>w"),
            ("div", "ww>w"),
            ("mod", "ww>w"),
            ("quotRem", "ww>r"),
            ("divMod", "ww>r"),
            ("toInteger", "w>x"),
        ],
    ),
    (
        "Fractional",
        &[("/", "ww>w"), ("recip", "w>w"), ("fromRational", "x>w")],
    ),
    (
        "Floating",
        &[
            ("pi", ">w"),
            ("exp", "w>w"),
            ("log", "w>w"),
            ("sqrt", "w>w"),
            ("**", "ww>w"),
            ("logBase", "ww>w"),
            ("sin", "w>w"),
            ("cos", "w>w"),
            ("tan", "w>w"),
            ("asin", "w>w"),
            ("acos", "w>w"),
            ("atan", "w>w"),
            ("sinh", "w>w"),
            ("cosh", "w>w"),
            ("tanh", "w>w"),
            ("asinh", "w>w"),
            ("acosh", "w>w"),
            ("atanh", "w>w"),
        ],
    ),
    (
        "RealFrac",
        &[
            ("properFraction", "w>q"),
            ("truncate", "w>x"),
            ("round", "w>x"),
            ("ceiling", "w>x"),
            ("floor", "w>x"),
        ],
    ),
    (
        "Enum",
        &[
            ("succ", "w>w"),
            ("pred", "w>w"),
            ("toEnum", "x>w"),
            ("fromEnum", "w>x"),
            ("enumFrom", "w>l"),
            ("enumFromThen", "ww>l"),
            ("enumFromTo", "ww>l"),
            ("enumFromThenTo", "www>l"),
        ],
    ),
];

/// The methods generated instances call, for their `builtin$` names.
pub(crate) fn methods() -> impl Iterator<Item = &'static str> {
    CLASSES
        .iter()
        .flat_map(|(_, methods)| methods.iter().map(|(name, _)| *name))
}

/// Replaces the `deriving`s of these classes on newtypes over a parameter
/// with their instances.
pub(crate) fn expand(ctx: &mut LowerContext, items: &mut Vec<hir::Item>) {
    if !bhc_types::io_closure_mode() {
        return;
    }
    let mut instances = Vec::new();
    for item in items.iter_mut() {
        let hir::Item::Newtype(newtype) = item else {
            continue;
        };
        let field = match Writer::fields(&newtype.con).as_slice() {
            [Ty::Var(field)] => field.clone(),
            _ => continue,
        };
        if !newtype.params.iter().any(|p| p.id == field.id) {
            continue;
        }
        let aliases = crate::derive_traversable::Aliases::default();
        let mut writer = Writer::new(ctx, &aliases, &field, newtype.span);
        // `derive_traversable` writes instances for the same declaration.
        writer.skip_spans();
        let mut written = Vec::new();
        for clause in &newtype.deriving {
            let by_wrapped_type = matches!(
                clause.strategy,
                hir::DerivingStrategy::Newtype | hir::DerivingStrategy::Default
            );
            let class = clause.class;
            let Some((_, methods)) = CLASSES.iter().find(|(c, _)| class.as_str() == *c) else {
                continue;
            };
            if !by_wrapped_type || !clause.args.is_empty() {
                continue;
            }
            let Some(methods) = methods
                .iter()
                .map(|(name, shape)| method(&mut writer, &newtype.con, name, shape))
                .collect::<Option<Vec<_>>>()
            else {
                continue;
            };
            let head = newtype.params.iter().fold(
                Ty::Con(TyCon::new(newtype.name, Kind::Star)),
                |applied, p| Ty::App(Box::new(applied), Box::new(Ty::Var(p.clone()))),
            );
            instances.push(hir::Item::Instance(hir::InstanceDef {
                class,
                types: vec![head],
                constraints: vec![Constraint::new(class, Ty::Var(field.clone()), newtype.span)],
                assoc_type_impls: Vec::new(),
                methods,
                span: newtype.span,
            }));
            written.push(class);
        }
        newtype.deriving.retain(|c| !written.contains(&c.class));
    }
    items.extend(instances);
}

/// The method `name` of the instance for the newtype with constructor `con`.
fn method(
    writer: &mut Writer<'_>,
    con: &hir::ConDef,
    name: &str,
    shape: &str,
) -> Option<hir::ValueDef> {
    let (arguments, result) = shape.split_once('>')?;
    let mut pats = Vec::new();
    let mut call = writer.builtin(name)?;
    for argument in arguments.chars() {
        let value = match argument {
            'w' => {
                let (pat, x) = wrapped_pattern(writer, con);
                pats.push(pat);
                writer.var(x)
            }
            _ => {
                let (pat, x) = writer.variable("derived$x");
                pats.push(pat);
                writer.var(x)
            }
        };
        call = writer.app(call, value);
    }
    let rhs = match result {
        "w" => writer.construct(con, vec![call]),
        "l" => {
            let wrap = writer.construct(con, Vec::new());
            let map = writer.builtin("map")?;
            let map = writer.app(map, wrap);
            writer.app(map, call)
        }
        "r" | "q" => {
            let (first_pat, first) = writer.variable("derived$a");
            let (second_pat, second) = writer.variable("derived$b");
            let first = writer.var(first);
            let second = writer.var(second);
            let first = if result == "r" {
                writer.construct(con, vec![first])
            } else {
                first
            };
            let second = writer.construct(con, vec![second]);
            let (pat_span, pair_span, span) = (writer.span(), writer.span(), writer.span());
            let alt = hir::CaseAlt {
                pat: pair_pattern(writer, first_pat, second_pat, pat_span)?,
                guards: Vec::new(),
                rhs: hir::Expr::Tuple(vec![first, second], pair_span),
                span: pat_span,
            };
            hir::Expr::Case(Box::new(call), vec![alt], span)
        }
        _ => call,
    };
    let name = Symbol::intern(name);
    let span = writer.within;
    let id = writer.ctx.fresh_def_id();
    writer.ctx.define(id, name, DefKind::Value, span);
    let equation = writer.equation(pats, rhs);
    Some(hir::ValueDef {
        id,
        name,
        sig: None,
        equations: vec![equation],
        span,
    })
}

/// The pattern `W x` and its variable.
fn wrapped_pattern(writer: &mut Writer<'_>, con: &hir::ConDef) -> (hir::Pat, hir::DefId) {
    let fields = Writer::fields(con);
    let (pat, variables) = writer.fields_pattern(con, &fields);
    (pat, variables[0])
}

fn pair_pattern(
    writer: &Writer<'_>,
    first: hir::Pat,
    second: hir::Pat,
    span: Span,
) -> Option<hir::Pat> {
    let def_id = writer.ctx.lookup_constructor(Symbol::intern("(,)"))?;
    let pair = hir::DefRef { def_id, span };
    Some(hir::Pat::Con(pair, vec![first, second], span))
}
