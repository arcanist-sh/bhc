//! Type synonyms that carry a context, and `forall`s in a result.
//!
//! ```text
//! type Lens s a = forall f. Functor f => (a -> f a) -> s -> f s
//!
//! at :: Int -> Lens [a] a
//! at :: forall a f. Functor f => Int -> (a -> f a) -> [a] -> f [a]
//! ```
//!
//! The type checker's types have no place for a context except in front of a
//! whole signature ([`bhc_types::Scheme`]). A signature is therefore written
//! out before it is lowered: a synonym whose definition has a context is
//! replaced by that definition, and a `forall` in the result of a function
//! moves to the front, which is the same type with its dictionaries passed
//! first. A `forall` in an argument stays: it is a higher-rank argument (see
//! `record_rank_n_context`).
//!
//! Such a synonym lost its context before, so `at` had no `Functor`
//! dictionary and the `fmap` in it read the functor as a list.

use bhc_ast::{ConDecl, ConFields, Constraint, Decl, Module, TyVar, Type};
use bhc_intern::{Ident, Symbol};
use rustc_hash::{FxHashMap, FxHashSet};

/// A synonym whose definition has a context: its parameters, and the
/// definition with every such synonym in it written out.
#[derive(Clone, Debug)]
pub struct QualifiedSynonym {
    /// The synonym's parameters.
    pub params: Vec<Symbol>,
    /// What it stands for.
    pub body: Type,
}

/// The synonyms with a context that are in scope, by name.
pub type QualifiedSynonyms = FxHashMap<Symbol, QualifiedSynonym>;

type Renaming = FxHashMap<Symbol, Type>;

/// Adds the synonyms with a context among `aliases` (name, parameters and
/// definition) to `known`, also those that have one through another synonym
/// (`type Lens' s a = Lens s s a a`).
pub fn collect<'a>(
    known: &mut QualifiedSynonyms,
    aliases: impl Iterator<Item = (Symbol, &'a [TyVar], &'a Type)> + Clone,
) {
    // A declaration here hides an imported synonym of the name.
    for (name, _, _) in aliases.clone() {
        known.remove(&name);
    }
    loop {
        let mut found = Vec::new();
        for (name, params, ty) in aliases.clone() {
            if known.contains_key(&name) {
                continue;
            }
            let body = expand(known, ty);
            if has_context(&body) {
                let params = params.iter().map(|p| p.name.name).collect();
                found.push((name, QualifiedSynonym { params, body }));
            }
        }
        if found.is_empty() {
            return;
        }
        known.extend(found);
    }
}

/// The signature `ty` with its synonyms with a context written out and the
/// `forall`s and contexts of its result moved to the front. `None` if that
/// changes nothing.
pub(crate) fn written_out(known: &QualifiedSynonyms, ty: &Type) -> Option<Type> {
    let uses_synonym = !known.is_empty() && mentions(known, ty);
    if !uses_synonym && !result_is_qualified(ty) {
        return None;
    }
    let expanded = if uses_synonym {
        expand(known, ty)
    } else {
        ty.clone()
    };
    let explicit = matches!(without_parens(ty), Type::Forall(..));
    Some(with_prenex_result(&expanded, explicit))
}

/// As [`written_out`], for the type of an argument or a field, whose own
/// `forall` stays its own.
pub(crate) fn argument_written_out(known: &QualifiedSynonyms, ty: &Type) -> Option<Type> {
    let uses_synonym = !known.is_empty() && mentions(known, ty);
    if !uses_synonym && !result_is_qualified(ty) {
        return None;
    }
    Some(argument_form(&if uses_synonym {
        expand(known, ty)
    } else {
        ty.clone()
    }))
}

/// The module `module` with its signatures, fields and synonyms written out,
/// for its interface to show an importer the types this compilation gave
/// them. `None` if nothing changes.
#[must_use]
pub fn module_written_out(known: &QualifiedSynonyms, module: &Module) -> Option<Module> {
    let decls: Vec<Option<Decl>> = module
        .decls
        .iter()
        .map(|d| decl_written_out(known, d))
        .collect();
    if decls.iter().all(Option::is_none) {
        return None;
    }
    let mut written = module.clone();
    for (decl, new) in written.decls.iter_mut().zip(decls) {
        if let Some(new) = new {
            *decl = new;
        }
    }
    Some(written)
}

fn decl_written_out(known: &QualifiedSynonyms, decl: &Decl) -> Option<Decl> {
    match decl {
        Decl::TypeSig(sig) => {
            let mut sig = sig.clone();
            sig.ty = written_out(known, &sig.ty)?;
            Some(Decl::TypeSig(sig))
        }
        Decl::TypeAlias(alias) => {
            let mut alias = alias.clone();
            alias.ty = known.get(&alias.name.name)?.body.clone();
            Some(Decl::TypeAlias(alias))
        }
        Decl::DataDecl(data) => {
            let mut data = data.clone();
            let mut changed = false;
            for con in &mut data.constrs {
                changed |= fields_written_out(known, con);
            }
            changed.then_some(Decl::DataDecl(data))
        }
        Decl::Newtype(newtype) => {
            let mut newtype = newtype.clone();
            fields_written_out(known, &mut newtype.constr).then_some(Decl::Newtype(newtype))
        }
        Decl::ClassDecl(class) => {
            let mut class = class.clone();
            let mut changed = false;
            for method in &mut class.methods {
                if let Some(new) = decl_written_out(known, method) {
                    *method = new;
                    changed = true;
                }
            }
            changed.then_some(Decl::ClassDecl(class))
        }
        _ => None,
    }
}

/// Write out the fields of `con`; whether that changed any.
pub(crate) fn fields_written_out(known: &QualifiedSynonyms, con: &mut ConDecl) -> bool {
    let mut changed = false;
    let mut on = |ty: &mut Type| {
        if let Some(written) = argument_written_out(known, ty) {
            *ty = written;
            changed = true;
        }
    };
    match &mut con.fields {
        ConFields::Positional(types) => types.iter_mut().for_each(&mut on),
        ConFields::Record(fields) => fields.iter_mut().for_each(|f| on(&mut f.ty)),
    }
    changed
}

/// Whether a context occurs anywhere in `ty`.
#[must_use]
pub fn has_context(ty: &Type) -> bool {
    matches!(ty, Type::Constrained(..)) || children(ty).into_iter().any(has_context)
}

fn mentions(known: &QualifiedSynonyms, ty: &Type) -> bool {
    matches!(ty, Type::Con(name, _) | Type::QualCon(_, name, _) if known.contains_key(&name.name))
        || children(ty).into_iter().any(|t| mentions(known, t))
}

fn without_parens(mut ty: &Type) -> &Type {
    while let Type::Paren(inner, _) = ty {
        ty = inner;
    }
    ty
}

/// Whether a `forall` or a context follows an arrow on the way to the result.
fn result_is_qualified(ty: &Type) -> bool {
    let mut ty = without_parens(ty);
    while let Type::Forall(_, inner, _) | Type::Constrained(_, inner, _) = ty {
        ty = without_parens(inner);
    }
    while let Type::Fun(_, rest, _) = ty {
        ty = without_parens(rest);
        if matches!(ty, Type::Forall(..) | Type::Constrained(..)) {
            return true;
        }
    }
    false
}

fn children(ty: &Type) -> Vec<&Type> {
    match ty {
        Type::Var(..) | Type::Con(..) | Type::QualCon(..) | Type::NatLit(..) => Vec::new(),
        Type::App(a, b, _) | Type::Fun(a, b, _) | Type::InfixOp(a, _, b, _) => vec![a, b],
        Type::Tuple(ts, _) | Type::PromotedList(ts, _) => ts.iter().collect(),
        Type::List(t, _)
        | Type::Paren(t, _)
        | Type::Forall(_, t, _)
        | Type::Bang(t, _)
        | Type::Lazy(t, _) => vec![t],
        Type::Constrained(cs, t, _) => cs
            .iter()
            .flat_map(|c| &c.args)
            .chain(std::iter::once(t.as_ref()))
            .collect(),
    }
}

/// `ty` with `f` applied to each of its direct parts.
fn map_children(ty: &Type, f: &mut dyn FnMut(&Type) -> Type) -> Type {
    let mut on = |t: &Type| Box::new(f(t));
    match ty {
        Type::Var(..) | Type::Con(..) | Type::QualCon(..) | Type::NatLit(..) => ty.clone(),
        Type::App(a, b, s) => Type::App(on(a), on(b), *s),
        Type::Fun(a, b, s) => Type::Fun(on(a), on(b), *s),
        Type::InfixOp(a, op, b, s) => Type::InfixOp(on(a), *op, on(b), *s),
        Type::List(t, s) => Type::List(on(t), *s),
        Type::Paren(t, s) => Type::Paren(on(t), *s),
        Type::Forall(vs, t, s) => Type::Forall(vs.clone(), on(t), *s),
        Type::Bang(t, s) => Type::Bang(on(t), *s),
        Type::Lazy(t, s) => Type::Lazy(on(t), *s),
        Type::Tuple(ts, s) => Type::Tuple(ts.iter().map(f).collect(), *s),
        Type::PromotedList(ts, s) => Type::PromotedList(ts.iter().map(f).collect(), *s),
        Type::Constrained(cs, t, s) => {
            let cs = cs
                .iter()
                .map(|c| Constraint {
                    class: c.class,
                    args: c.args.iter().map(&mut *f).collect(),
                    span: c.span,
                })
                .collect();
            Type::Constrained(cs, Box::new(f(t)), *s)
        }
    }
}

/// `ty` with the synonyms in `known` replaced by their definitions.
fn expand(known: &QualifiedSynonyms, ty: &Type) -> Type {
    let mut arguments = Vec::new();
    let mut head = ty;
    while let Type::App(function, argument, _) = head {
        arguments.push(argument.as_ref());
        head = function;
    }
    if let Type::Con(name, span) | Type::QualCon(_, name, span) = head {
        if let Some(synonym) = known.get(&name.name) {
            if arguments.len() >= synonym.params.len() {
                arguments.reverse();
                let arguments: Vec<Type> = arguments.iter().map(|t| expand(known, t)).collect();
                let (own, rest) = arguments.split_at(synonym.params.len());
                let renaming = synonym
                    .params
                    .iter()
                    .copied()
                    .zip(own.iter().cloned())
                    .collect();
                let body = Type::Paren(Box::new(substitute(&synonym.body, &renaming)), *span);
                return rest.iter().fold(body, |applied, argument| {
                    Type::App(Box::new(applied), Box::new(argument.clone()), *span)
                });
            }
        }
    }
    map_children(ty, &mut |t| expand(known, t))
}

fn variables(ty: &Type, out: &mut FxHashSet<Symbol>) {
    match ty {
        Type::Var(v, _) => {
            out.insert(v.name.name);
        }
        Type::Forall(vs, _, _) => out.extend(vs.iter().map(|v| v.name.name)),
        _ => {}
    }
    for child in children(ty) {
        variables(child, out);
    }
}

/// `ty` with type variables replaced. A variable bound in `ty` that occurs in
/// a replacement is given another name.
fn substitute(ty: &Type, renaming: &Renaming) -> Type {
    match ty {
        Type::Var(v, _) => renaming
            .get(&v.name.name)
            .cloned()
            .unwrap_or_else(|| ty.clone()),
        Type::Forall(vs, inner, span) => {
            let mut taken = FxHashSet::default();
            for replacement in renaming.values() {
                variables(replacement, &mut taken);
            }
            let mut renaming = renaming.clone();
            for v in vs {
                renaming.remove(&v.name.name);
            }
            let vs = renamed_apart(vs, &taken, &mut renaming);
            Type::Forall(vs, Box::new(substitute(inner, &renaming)), *span)
        }
        _ => map_children(ty, &mut |t| substitute(t, renaming)),
    }
}

/// `vs` with other names for those in `taken`, which `renaming` records.
fn renamed_apart(vs: &[TyVar], taken: &FxHashSet<Symbol>, renaming: &mut Renaming) -> Vec<TyVar> {
    vs.iter()
        .map(|v| {
            if !taken.contains(&v.name.name) {
                return v.clone();
            }
            let name = (1..)
                .map(|n| Symbol::intern(&format!("{}'{n}", v.name.name.as_str())))
                .find(|name| !taken.contains(name) && vs.iter().all(|o| o.name.name != *name))
                .unwrap_or(v.name.name);
            let fresh = TyVar {
                name: Ident::new(name),
                span: v.span,
            };
            renaming.insert(v.name.name, Type::Var(fresh.clone(), v.span));
            fresh
        })
        .collect()
}

/// The `forall`s and the contexts in front of a type, and the type.
struct Prenex {
    vars: Vec<TyVar>,
    context: Vec<Constraint>,
    ty: Type,
}

/// The signature with the quantifiers of its result in front. They stay
/// implicit, as the signature's own, unless it was written with a `forall`
/// (`explicit`).
fn with_prenex_result(ty: &Type, explicit: bool) -> Type {
    let span = ty.span();
    let Prenex { vars, context, ty } = prenex(ty);
    let ty = if context.is_empty() {
        ty
    } else {
        Type::Constrained(context, Box::new(ty), span)
    };
    if explicit {
        Type::Forall(vars, Box::new(ty), span)
    } else {
        ty
    }
}

fn prenex(ty: &Type) -> Prenex {
    match ty {
        Type::Paren(inner, _) => prenex(inner),
        Type::Forall(vs, inner, _) => {
            let mut inner = prenex(inner);
            let mut vars = vs.clone();
            vars.append(&mut inner.vars);
            Prenex { vars, ..inner }
        }
        Type::Constrained(cs, inner, _) => {
            let mut inner = prenex(inner);
            let mut context = cs.clone();
            context.append(&mut inner.context);
            Prenex { context, ..inner }
        }
        Type::Fun(argument, result, span) => {
            let result = prenex(result);
            // `(a -> b) -> forall a. …`: the result's `a` is another one.
            let mut taken = FxHashSet::default();
            variables(argument, &mut taken);
            let mut renaming = Renaming::default();
            let vars = renamed_apart(&result.vars, &taken, &mut renaming);
            let context = result
                .context
                .iter()
                .map(|c| Constraint {
                    class: c.class,
                    args: c.args.iter().map(|t| substitute(t, &renaming)).collect(),
                    span: c.span,
                })
                .collect();
            Prenex {
                vars,
                context,
                ty: Type::Fun(
                    Box::new(argument_form(argument)),
                    Box::new(substitute(&result.ty, &renaming)),
                    *span,
                ),
            }
        }
        _ => Prenex {
            vars: Vec::new(),
            context: Vec::new(),
            ty: ty.clone(),
        },
    }
}

/// A higher-rank argument with its own quantifiers in front.
fn argument_form(ty: &Type) -> Type {
    if !result_is_qualified(ty) {
        return ty.clone();
    }
    let span = ty.span();
    let Prenex { vars, context, ty } = prenex(ty);
    let ty = if context.is_empty() {
        ty
    } else {
        Type::Constrained(context, Box::new(ty), span)
    };
    Type::Paren(Box::new(Type::Forall(vars, Box::new(ty), span)), span)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `ty` as source, every application and arrow in parentheses.
    fn shown(ty: &Type) -> String {
        let all = |ts: &[Type]| ts.iter().map(shown).collect::<Vec<_>>().join(", ");
        match ty {
            Type::Var(v, _) => v.name.name.as_str().to_string(),
            Type::Con(c, _) | Type::QualCon(_, c, _) => c.name.as_str().to_string(),
            Type::App(f, x, _) => format!("({} {})", shown(f), shown(x)),
            Type::Fun(a, b, _) => format!("({} -> {})", shown(a), shown(b)),
            Type::Tuple(ts, _) => format!("({})", all(ts)),
            Type::List(t, _) => format!("[{}]", shown(t)),
            Type::Paren(t, _) => shown(t),
            Type::Forall(vs, t, _) => {
                let names: Vec<&str> = vs.iter().map(|v| v.name.name.as_str()).collect();
                format!("forall {}. {}", names.join(" "), shown(t))
            }
            Type::Constrained(cs, t, _) => {
                let cs: Vec<String> = cs
                    .iter()
                    .map(|c| format!("{} {}", c.class.name.as_str(), all(&c.args)))
                    .collect();
                format!("({}) => {}", cs.join(", "), shown(t))
            }
            other => format!("{other:?}"),
        }
    }

    /// The signatures of a module with these declarations, written out where
    /// that changes them.
    fn signatures(decls: &str) -> Vec<String> {
        let source = format!("{{-# LANGUAGE RankNTypes #-}}\nmodule M where\n{decls}");
        let (module, _) = bhc_parser::parse_module(&source, bhc_span::FileId::new(0));
        let module = module.expect("the module parses");
        let mut known = QualifiedSynonyms::default();
        collect(
            &mut known,
            module.decls.iter().filter_map(|d| match d {
                Decl::TypeAlias(a) => Some((a.name.name, a.params.as_slice(), &a.ty)),
                _ => None,
            }),
        );
        let module = module_written_out(&known, &module).unwrap_or(module);
        module
            .decls
            .iter()
            .filter_map(|d| match d {
                Decl::TypeSig(sig) => Some(shown(&sig.ty)),
                _ => None,
            })
            .collect()
    }

    const LENSES: &str = "type Lens s t a b = forall f. Functor f => (a -> f b) -> s -> f t\n\
                          type Lens' s a = Lens s s a a\n";

    #[test]
    fn a_synonym_in_the_result_brings_its_context_to_the_front() {
        assert_eq!(
            signatures(&format!("{LENSES}at :: Int -> Lens' [x] x\n")),
            ["(Functor f) => (Int -> ((x -> (f x)) -> ([x] -> (f [x]))))"]
        );
    }

    #[test]
    fn a_synonym_in_an_argument_keeps_its_forall_there() {
        assert_eq!(
            signatures(&format!("{LENSES}view :: Lens' s a -> s -> a\n")),
            ["(forall f. (Functor f) => ((a -> (f a)) -> (s -> (f s))) -> (s -> a))"]
        );
    }

    #[test]
    fn an_argument_is_not_captured_by_the_synonyms_forall() {
        let sig = &signatures(&format!("{LENSES}inner :: Lens' (f x) x\n"))[0];
        assert!(
            sig.starts_with("(Functor f'1) => ((x -> (f'1 x)) -> ((f x) -> (f'1 (f x))))"),
            "{sig}"
        );
    }

    #[test]
    fn a_plain_synonym_stays() {
        assert_eq!(
            signatures("type P a = (a, a)\nswap :: P a -> P a\n"),
            ["((P a) -> (P a))"]
        );
    }
}
