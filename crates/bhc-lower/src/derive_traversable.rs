//! `deriving (Traversable)`, written out as the instance it stands for.
//!
//! The instance is an ordinary one: its `traverse` takes the applicative's
//! dictionary, so any module that imports the type can call it. The traversal
//! bhc generated at each use instead was known only in the module that
//! declares the type, and `traverse f t` at an imported tree did not compile.
//!
//! ```text
//! instance Traversable Tree where
//!   traverse _ Leaf         = pure Leaf
//!   traverse f (Node l x r) = fmap (\a b c -> Node a b c) (traverse f l) <*> f x <*> traverse f r
//! ```
//!
//! `Functor` and `Foldable` are written out likewise, but only for a type with
//! a container that is a type variable (`data Nest f a = Nest (f a)`): their
//! generated versions take no dictionary for `f`, and `sum` of such a value
//! was 0. The others keep theirs.
//!
//! ```text
//! instance Foldable f => Foldable (Nest f) where
//!   foldr f z (Nest x y) = foldr f (foldr (\m r -> foldr f r m) z y) x
//! ```
//!
//! A type this does not cover (existential constructors, a field that is a
//! function, the parameter outside a type's last argument) keeps its
//! `deriving` clause and the generated traversal.

use crate::context::{DefKind, LowerContext};
use bhc_hir as hir;
use bhc_hir::DefId;
use bhc_intern::Symbol;
use bhc_span::Span;
use bhc_types::{Constraint, Kind, Subst, Ty, TyCon, TyVar};
use rustc_hash::FxHashMap;

/// The type synonyms in scope: parameters and right-hand side by name.
pub(crate) type Aliases = FxHashMap<Symbol, (Vec<TyVar>, Ty)>;

/// A class whose instances are written out here.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Class {
    Functor,
    Foldable,
    Traversable,
}

impl Class {
    fn name(self) -> Symbol {
        Symbol::intern(match self {
            Class::Functor => "Functor",
            Class::Foldable => "Foldable",
            Class::Traversable => "Traversable",
        })
    }

    /// The method the instance defines.
    fn method(self) -> Symbol {
        Symbol::intern(match self {
            Class::Functor => "fmap",
            Class::Foldable => "foldr",
            Class::Traversable => "traverse",
        })
    }
}

/// Replaces the `deriving`s of `Functor`, `Foldable` and `Traversable` in
/// `items` that need it with their instances.
/// Only under the closure IO model, whose instance methods take the
/// applicative's dictionary.
pub(crate) fn expand(ctx: &mut LowerContext, items: &mut Vec<hir::Item>) {
    if !bhc_types::io_closure_mode() {
        return;
    }
    let mut aliases = Aliases::default();
    for (name, params, body) in ctx
        .transitive_type_aliases
        .iter()
        .chain(&ctx.interface_type_aliases)
    {
        aliases.insert(*name, (params.clone(), body.clone()));
    }
    for item in items.iter() {
        if let hir::Item::TypeAlias(alias) = item {
            aliases.insert(alias.name, (alias.params.clone(), alias.ty.clone()));
        }
    }
    // Where each type's instances go on giving out spans: types are recorded
    // by span, so the instances of one type must not share any.
    let mut spans = FxHashMap::default();
    for class in [Class::Functor, Class::Foldable, Class::Traversable] {
        expand_class(ctx, &aliases, class, items, &mut spans);
    }
}

fn expand_class(
    ctx: &mut LowerContext,
    aliases: &Aliases,
    class: Class,
    items: &mut Vec<hir::Item>,
    spans: &mut FxHashMap<Symbol, (u32, u32)>,
) {
    let class_name = class.name();
    let standalone: Vec<Symbol> = items
        .iter()
        .filter_map(|item| match item {
            hir::Item::StandaloneDeriving(sd) if sd.class == class_name => Some(sd.type_name),
            _ => None,
        })
        .collect();

    let mut instances = Vec::new();
    let mut written: Vec<Symbol> = Vec::new();
    for item in items.iter_mut() {
        let (name, params, cons, deriving, span) = match item {
            hir::Item::Data(d) if !d.is_gadt => (
                d.name,
                &d.params,
                d.cons.as_slice(),
                &mut d.deriving,
                d.span,
            ),
            hir::Item::Newtype(n) => (
                n.name,
                &n.params,
                std::slice::from_ref(&n.con),
                &mut n.deriving,
                n.span,
            ),
            _ => continue,
        };
        let stock = |clause: &hir::DerivingClause| {
            clause.class == class_name
                && matches!(
                    clause.strategy,
                    hir::DerivingStrategy::Stock | hir::DerivingStrategy::Default
                )
        };
        if !deriving.iter().any(stock) && !standalone.contains(&name) {
            continue;
        }
        let next = spans.entry(name).or_default();
        if let Some(instance) = instance_for(ctx, aliases, class, name, params, cons, span, next) {
            deriving.retain(|clause| !stock(clause));
            written.push(name);
            instances.push(hir::Item::Instance(instance));
        }
    }
    items.retain(|item| {
        !matches!(item, hir::Item::StandaloneDeriving(sd)
            if sd.class == class_name && written.contains(&sd.type_name))
    });
    items.extend(instances);
}

/// The instance of `class` for one type, or `None` if it is not covered.
#[allow(clippy::too_many_arguments)]
fn instance_for(
    ctx: &mut LowerContext,
    aliases: &Aliases,
    class: Class,
    name: Symbol,
    params: &[TyVar],
    cons: &[hir::ConDef],
    span: Span,
    next: &mut (u32, u32),
) -> Option<hir::InstanceDef> {
    let (param, outer) = params.split_last()?;
    if cons.is_empty()
        || cons
            .iter()
            .any(|c| !c.existential_vars.is_empty() || c.gadt_return_ty.is_some())
    {
        return None;
    }
    let mut writer = Writer {
        ctx,
        aliases,
        param,
        within: span,
        next: *next,
        context: Vec::new(),
    };
    let equations = cons
        .iter()
        .map(|con| match class {
            Class::Functor => writer.fmap_equation(con),
            Class::Foldable => writer.foldr_equation(con),
            Class::Traversable => writer.traverse_equation(con),
        })
        .collect::<Option<Vec<_>>>()?;
    let context = std::mem::take(&mut writer.context);
    *next = writer.next;
    if context.is_empty() && class != Class::Traversable {
        return None;
    }
    let constraints = context
        .into_iter()
        .map(|container| Constraint::new(class.name(), container, span))
        .collect();
    let method = class.method();
    let id = ctx.fresh_def_id();
    ctx.define(id, method, DefKind::Value, span);
    let head = outer.iter().fold(
        Ty::Con(TyCon::new(name, Kind::Star)),
        |applied, variable| Ty::App(Box::new(applied), Box::new(Ty::Var(variable.clone()))),
    );
    Some(hir::InstanceDef {
        class: class.name(),
        types: vec![head],
        constraints,
        assoc_type_impls: Vec::new(),
        methods: vec![hir::ValueDef {
            id,
            name: method,
            sig: None,
            equations,
            span,
        }],
        span,
    })
}

/// Writes the equations of one instance.
pub(crate) struct Writer<'a> {
    pub(crate) ctx: &'a mut LowerContext,
    aliases: &'a Aliases,
    /// The type's last parameter, whose occurrences are traversed.
    param: &'a TyVar,
    /// The declaration's span, which the nodes' spans lie in.
    pub(crate) within: Span,
    /// The next node's span: its offset and length.
    next: (u32, u32),
    /// The containers that are type variables (`f` in `data T f a = T (f
    /// a)`), each of which the instance needs the class of.
    context: Vec<Ty>,
}

impl<'a> Writer<'a> {
    pub(crate) fn new(
        ctx: &'a mut LowerContext,
        aliases: &'a Aliases,
        param: &'a TyVar,
        within: Span,
    ) -> Self {
        Writer {
            ctx,
            aliases,
            param,
            within,
            next: (0, 0),
            context: Vec::new(),
        }
    }

    /// Moves on to spans that another writer for the same declaration has not
    /// used: it starts at the narrowest.
    pub(crate) fn skip_spans(&mut self) {
        self.next = (0, self.within.hi.0.saturating_sub(self.within.lo.0) / 4);
    }

    /// A span no other node has: the type checker records types by span.
    pub(crate) fn span(&mut self) -> Span {
        let length = self.within.hi.0.saturating_sub(self.within.lo.0);
        let (offset, width) = self.next;
        self.next = if offset + width + 1 < length {
            (offset + 1, width)
        } else {
            (0, width + 1)
        };
        let lo = self.within.lo.0 + offset;
        Span::from_raw(lo, (lo + width).min(self.within.hi.0))
    }

    pub(crate) fn builtin(&mut self, name: &str) -> Option<hir::Expr> {
        let def_id = self
            .ctx
            .lookup_value(Symbol::intern(&format!("builtin${name}")))?;
        let span = self.span();
        Some(hir::Expr::Var(hir::DefRef { def_id, span }))
    }

    pub(crate) fn app(&mut self, f: hir::Expr, x: hir::Expr) -> hir::Expr {
        let span = self.span();
        hir::Expr::App(Box::new(f), Box::new(x), span)
    }

    /// A fresh variable: its pattern and its definition.
    pub(crate) fn variable(&mut self, name: &str) -> (hir::Pat, DefId) {
        let name = Symbol::intern(name);
        let id = self.ctx.fresh_def_id();
        let span = self.span();
        self.ctx.define(id, name, DefKind::PatVar, span);
        (hir::Pat::Var(name, id, span), id)
    }

    pub(crate) fn var(&mut self, def_id: DefId) -> hir::Expr {
        let span = self.span();
        hir::Expr::Var(hir::DefRef { def_id, span })
    }

    pub(crate) fn fields(con: &hir::ConDef) -> Vec<Ty> {
        match &con.fields {
            hir::ConFields::Positional(tys) => tys.clone(),
            hir::ConFields::Named(named) => named.iter().map(|f| f.ty.clone()).collect(),
        }
    }

    /// A pattern variable for each field of `con`, and the pattern `Con x1 …
    /// xn` they make.
    pub(crate) fn fields_pattern(
        &mut self,
        con: &hir::ConDef,
        fields: &[Ty],
    ) -> (hir::Pat, Vec<DefId>) {
        let (patterns, variables) = (0..fields.len())
            .map(|i| self.variable(&format!("derived$x{i}")))
            .unzip();
        let span = self.span();
        let con_ref = hir::DefRef {
            def_id: con.id,
            span,
        };
        (hir::Pat::Con(con_ref, patterns, span), variables)
    }

    pub(crate) fn construct(&mut self, con: &hir::ConDef, arguments: Vec<hir::Expr>) -> hir::Expr {
        let span = self.span();
        let mut built = hir::Expr::Con(hir::DefRef {
            def_id: con.id,
            span,
        });
        for argument in arguments {
            built = self.app(built, argument);
        }
        built
    }

    pub(crate) fn equation(&self, pats: Vec<hir::Pat>, rhs: hir::Expr) -> hir::Equation {
        hir::Equation {
            pats,
            guards: Vec::new(),
            rhs,
            span: self.within,
        }
    }

    /// `fmap f (Con x1 … xn) = Con (m1 x1) … (mn xn)`
    fn fmap_equation(&mut self, con: &hir::ConDef) -> Option<hir::Equation> {
        let fields = Self::fields(con);
        let (f_pat, f) = self.variable("derived$f");
        let (con_pat, variables) = self.fields_pattern(con, &fields);
        let mut arguments = Vec::new();
        for (ty, x) in fields.iter().zip(variables) {
            let field = self.var(x);
            arguments.push(match self.lifted("fmap", ty, f)? {
                Some(map) => self.app(map, field),
                None => field,
            });
        }
        let rhs = self.construct(con, arguments);
        Some(self.equation(vec![f_pat, con_pat], rhs))
    }

    /// `foldr f z (Con x1 … xn)`: each field's elements folded into the rest.
    fn foldr_equation(&mut self, con: &hir::ConDef) -> Option<hir::Equation> {
        let fields = Self::fields(con);
        let (f_pat, f) = self.variable("derived$f");
        let (z_pat, z) = self.variable("derived$z");
        let (con_pat, variables) = self.fields_pattern(con, &fields);
        let mut rhs = self.var(z);
        for (ty, x) in fields.iter().zip(variables).rev() {
            if self.mentions_param(ty) {
                rhs = self.folded(ty, f, x, rhs)?;
            }
        }
        Some(self.equation(vec![f_pat, z_pat, con_pat], rhs))
    }

    /// The elements in `x`, of type `ty`, folded into `rest`: `f x rest` at
    /// the parameter, `foldr step rest x` at a container.
    fn folded(&mut self, ty: &Ty, f: DefId, x: DefId, rest: hir::Expr) -> Option<hir::Expr> {
        let ty = self.without_aliases(ty);
        let step = match self.element_of(&ty)? {
            None => {
                let function = self.var(f);
                let value = self.var(x);
                let partial = self.app(function, value);
                return Some(self.app(partial, rest));
            }
            Some(element) if matches!(self.without_aliases(&element), Ty::Var(_)) => self.var(f),
            Some(element) => {
                let (x_pat, inner) = self.variable("derived$y");
                let (rest_pat, inner_rest) = self.variable("derived$r");
                let inner_rest = self.var(inner_rest);
                let body = self.folded(&element, f, inner, inner_rest)?;
                let span = self.span();
                hir::Expr::Lam(vec![x_pat, rest_pat], Box::new(body), span)
            }
        };
        let foldr = self.builtin("foldr")?;
        let with_step = self.app(foldr, step);
        let with_rest = self.app(with_step, rest);
        let container = self.var(x);
        Some(self.app(with_rest, container))
    }

    /// `traverse f (Con x1 … xn) = fmap (\b… -> Con …) a1 <*> … <*> ak`, with
    /// an action for each field the parameter occurs in.
    fn traverse_equation(&mut self, con: &hir::ConDef) -> Option<hir::Equation> {
        let fields = Self::fields(con);
        let (f_pat, f) = self.variable("derived$f");
        let (con_pat, variables) = self.fields_pattern(con, &fields);
        let mut arguments = Vec::new();
        let mut results = Vec::new();
        let mut actions = Vec::new();
        for (i, (ty, x)) in fields.iter().zip(variables).enumerate() {
            let field = self.var(x);
            if let Some(action) = self.lifted("traverse", ty, f)? {
                actions.push(self.app(action, field));
                let (pat, result) = self.variable(&format!("derived$b{i}"));
                results.push(pat);
                arguments.push(self.var(result));
            } else {
                arguments.push(field);
            }
        }
        let built = self.construct(con, arguments);
        let mut actions = actions.into_iter();
        let rhs = if let Some(first) = actions.next() {
            let span = self.span();
            let build = hir::Expr::Lam(results, Box::new(built), span);
            let fmap = self.builtin("fmap")?;
            let mapped = self.app(fmap, build);
            let mut applied = self.app(mapped, first);
            for action in actions {
                let ap = self.builtin("<*>")?;
                let partial = self.app(ap, applied);
                applied = self.app(partial, action);
            }
            applied
        } else {
            let pure = self.builtin("pure")?;
            self.app(pure, built)
        };
        Some(self.equation(vec![f_pat, con_pat], rhs))
    }

    fn mentions_param(&self, ty: &Ty) -> bool {
        self.without_aliases(ty)
            .free_vars()
            .iter()
            .any(|v| v.id == self.param.id)
    }

    /// `f` lifted to a value of type `ty` by `method` (`fmap` or `traverse`):
    /// `f` at the parameter, `method g` at a container of it. `Some(None)`
    /// where the parameter does not occur, `None` where it occurs in a way
    /// that is not covered.
    #[allow(clippy::option_option)]
    fn lifted(&mut self, method: &str, ty: &Ty, f: DefId) -> Option<Option<hir::Expr>> {
        if !self.mentions_param(ty) {
            return Some(None);
        }
        let ty = self.without_aliases(ty);
        let Some(element) = self.element_of(&ty)? else {
            return Some(Some(self.var(f)));
        };
        let inner = self.lifted(method, &element, f)??;
        let method = self.builtin(method)?;
        Some(Some(self.app(method, inner)))
    }

    /// The element type of `ty`, a container whose last argument mentions the
    /// parameter: `Some(None)` for the parameter itself, `None` for a type
    /// that is not covered. A container that is a type variable joins the
    /// instance's context.
    #[allow(clippy::option_option)]
    fn element_of(&mut self, ty: &Ty) -> Option<Option<Ty>> {
        let (container, element) = match ty {
            Ty::Var(_) => return Some(None),
            Ty::List(element) => return Some(Some(element.as_ref().clone())),
            Ty::App(container, element) => (container.as_ref(), element.as_ref()),
            Ty::Tuple(parts) if parts.len() == 2 && !self.mentions_param(&parts[0]) => {
                return Some(Some(parts[1].clone()));
            }
            _ => return None,
        };
        if container.free_vars().iter().any(|v| v.id == self.param.id) {
            return None;
        }
        let mut head = container;
        while let Ty::App(inner, _) = head {
            head = inner;
        }
        if matches!(head, Ty::Var(_)) && !self.context.contains(container) {
            self.context.push(container.clone());
        }
        Some(Some(element.clone()))
    }

    /// `ty` with a type synonym at its head written out.
    fn without_aliases(&self, ty: &Ty) -> Ty {
        let mut ty = ty.clone();
        for _ in 0..16 {
            let mut arguments = Vec::new();
            let mut head = &ty;
            while let Ty::App(inner, argument) = head {
                arguments.push(argument.as_ref().clone());
                head = inner;
            }
            arguments.reverse();
            let Ty::Con(con) = head else { break };
            let Some((params, body)) = self.aliases.get(&con.name) else {
                break;
            };
            if arguments.len() < params.len() {
                break;
            }
            let mut subst = Subst::new();
            for (param, argument) in params.iter().zip(&arguments) {
                subst.insert(param, argument.clone());
            }
            ty = arguments[params.len()..]
                .iter()
                .fold(subst.apply(body), |applied, argument| {
                    Ty::App(Box::new(applied), Box::new(argument.clone()))
                });
        }
        ty
    }
}
