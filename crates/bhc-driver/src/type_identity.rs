//! Distinct names for same-named types of different modules
//! (spec/BHC-BRIEF-0012).
//!
//! A type constructor is its bare name from the parser on, so two modules
//! that each declare a `Tok` declared one type: the checker unified them, and
//! codegen showed one's values with the other's derived `show`. A build that
//! has every module's source renames the colliding types as they are parsed,
//! to `Tok'X1` and `Tok'X2` (a valid type name, with no dot to be taken for a
//! qualifier). Types that do not collide keep their names.

use bhc_ast::{Decl, Export, Import, ImportSpec, Module};
use bhc_intern::{Ident, Symbol};
use rustc_hash::{FxHashMap, FxHashSet};

/// One module's renames.
#[derive(Clone, Debug, Default)]
pub(crate) struct ModuleRenames {
    /// For the parser: a reference, by its qualifier (none when bare).
    pub references: FxHashMap<(Option<Symbol>, Symbol), Symbol>,
    /// The types this module declares.
    declared: FxHashMap<Symbol, Symbol>,
    /// The types each imported module exports, for import lists.
    imported: FxHashMap<String, FxHashMap<Symbol, Symbol>>,
}

/// A declared type: its name and the index of its module.
type Origin = (usize, Symbol);

fn module_name(m: &bhc_ast::ModuleName) -> String {
    m.parts
        .iter()
        .map(|s| s.as_str())
        .collect::<Vec<_>>()
        .join(".")
}

/// The types (and classes and synonyms, which are in the same namespace) `m`
/// declares; `true` for the data types and newtypes, which can be renamed.
fn declared(m: &Module) -> FxHashMap<Symbol, bool> {
    m.decls
        .iter()
        .filter_map(|d| match d {
            Decl::DataDecl(d) => Some((d.name.name, true)),
            Decl::Newtype(n) => Some((n.name.name, true)),
            Decl::TypeAlias(t) => Some((t.name.name, false)),
            Decl::ClassDecl(c) => Some((c.name.name, false)),
            Decl::TypeFamilyDecl(f) => Some((f.name.name, false)),
            Decl::DataFamilyDecl(f) => Some((f.name.name, false)),
            _ => None,
        })
        .collect()
}

fn listed(items: &[Import], name: Symbol) -> bool {
    items
        .iter()
        .any(|i| matches!(i, Import::Type(t, _, _) if t.name == name))
        // A type with no constructor list parses as a type or a variable.
        || items
            .iter()
            .any(|i| matches!(i, Import::Var(v, _) if v.name == name))
}

/// Whether an import with this specification brings `name` in.
fn brings(spec: Option<&ImportSpec>, name: Symbol) -> bool {
    match spec {
        None => true,
        Some(ImportSpec::Only(items)) => listed(items, name),
        Some(ImportSpec::Hiding(items)) => !listed(items, name),
    }
}

/// The renames for each of `modules` (name and AST); empty when no two declare
/// a data type of one name.
pub(crate) fn renames(modules: &[(String, Module)]) -> FxHashMap<String, ModuleRenames> {
    let decls: Vec<FxHashMap<Symbol, bool>> = modules.iter().map(|(_, m)| declared(m)).collect();
    let mut owners: FxHashMap<Symbol, usize> = FxHashMap::default();
    for d in &decls {
        for (name, is_data) in d {
            if *is_data {
                *owners.entry(*name).or_default() += 1;
            }
        }
    }
    owners.retain(|_, n| *n > 1);
    if owners.is_empty() {
        return FxHashMap::default();
    }
    let index: FxHashMap<&str, usize> = modules
        .iter()
        .enumerate()
        .map(|(i, (n, _))| (n.as_str(), i))
        .collect();

    // What each module has in scope and exports, to a fixpoint (re-exports).
    type Scope = FxHashMap<(Option<Symbol>, Symbol), FxHashSet<Origin>>;
    let mut exports: Vec<FxHashMap<Symbol, FxHashSet<Origin>>> =
        vec![FxHashMap::default(); modules.len()];
    let mut scopes: Vec<Scope> = vec![Scope::default(); modules.len()];
    loop {
        let mut changed = false;
        for (i, (name, m)) in modules.iter().enumerate() {
            let mut scope = Scope::default();
            for import in &m.imports {
                let Some(&from) = index.get(module_name(&import.module).as_str()) else {
                    continue;
                };
                let qualifier = import
                    .alias
                    .as_ref()
                    .map_or_else(|| module_name(&import.module), module_name);
                let qualifier = Symbol::intern(&qualifier);
                for (ty, origins) in &exports[from] {
                    if !brings(import.spec.as_ref(), *ty) {
                        continue;
                    }
                    if !import.qualified {
                        scope.entry((None, *ty)).or_default().extend(origins);
                    }
                    scope
                        .entry((Some(qualifier), *ty))
                        .or_default()
                        .extend(origins);
                }
            }
            for ty in decls[i].keys().filter(|t| owners.contains_key(t)) {
                // A module's own declaration is what its bare name means.
                let own: FxHashSet<Origin> = std::iter::once((i, *ty)).collect();
                scope.insert((None, *ty), own.clone());
                scope.insert((Some(Symbol::intern(name)), *ty), own);
            }
            let mut out: FxHashMap<Symbol, FxHashSet<Origin>> = FxHashMap::default();
            match &m.exports {
                None => {
                    for ty in decls[i].keys().filter(|t| owners.contains_key(t)) {
                        out.entry(*ty).or_default().insert((i, *ty));
                    }
                }
                Some(items) => {
                    for item in items {
                        match item {
                            Export::Type(t, _, _)
                            | Export::Var(t, _)
                            | Export::QualVar(_, t, _) => {
                                // The export keeps no qualifier: any meaning
                                // of the name that is in scope.
                                let bare = scope.get(&(None, t.name));
                                let any = scope
                                    .iter()
                                    .filter(|((_, n), _)| *n == t.name)
                                    .flat_map(|(_, o)| o);
                                match bare {
                                    Some(o) => out.entry(t.name).or_default().extend(o),
                                    None => {
                                        let all: Vec<Origin> = any.copied().collect();
                                        if !all.is_empty() {
                                            out.entry(t.name).or_default().extend(all);
                                        }
                                    }
                                }
                            }
                            Export::Module(q, _) => {
                                let q = Symbol::intern(&module_name(q));
                                for ((qualifier, ty), o) in &scope {
                                    let bare = scope.get(&(None, *ty));
                                    if *qualifier == Some(q) && bare.is_some_and(|b| o.is_subset(b))
                                    {
                                        out.entry(*ty).or_default().extend(o);
                                    }
                                }
                            }
                            Export::Pattern(..) => {}
                        }
                    }
                }
            }
            if out != exports[i] || scope != scopes[i] {
                changed = true;
                exports[i] = out;
                scopes[i] = scope;
            }
        }
        if !changed {
            break;
        }
    }

    let renamed = |origins: &FxHashSet<Origin>| -> Option<Symbol> {
        let mut it = origins.iter();
        // Ambiguous: left for the checker to see as it is written.
        let (Some((i, ty)), None) = (it.next(), it.next()) else {
            return None;
        };
        (decls[*i].get(ty) == Some(&true)).then(|| {
            let module = modules[*i].0.replace('.', "'");
            Symbol::intern(&format!("{}'{module}", ty.as_str()))
        })
    };
    modules
        .iter()
        .enumerate()
        .map(|(i, (name, m))| {
            let references = scopes[i]
                .iter()
                .filter_map(|(k, o)| renamed(o).map(|n| (*k, n)))
                .collect();
            let own = decls[i]
                .iter()
                .filter(|(t, is_data)| **is_data && owners.contains_key(t))
                .filter_map(|(t, _)| renamed(&std::iter::once((i, *t)).collect()).map(|n| (*t, n)))
                .collect();
            let imported = m
                .imports
                .iter()
                .filter_map(|import| {
                    let from = module_name(&import.module);
                    let exported = exports[*index.get(from.as_str())?]
                        .iter()
                        .filter_map(|(t, o)| renamed(o).map(|n| (*t, n)))
                        .collect();
                    Some((from, exported))
                })
                .collect();
            (
                name.clone(),
                ModuleRenames {
                    references,
                    declared: own,
                    imported,
                },
            )
        })
        .collect()
}

/// Apply `renames` to what the parser does not build as a type: the heads of
/// the declarations, the export list and the import lists.
pub(crate) fn rename_heads(m: &mut Module, renames: &ModuleRenames) {
    let rename = |ident: &mut Ident, map: &FxHashMap<Symbol, Symbol>| {
        if let Some(new) = map.get(&ident.name) {
            ident.name = *new;
        }
    };
    for decl in &mut m.decls {
        match decl {
            Decl::DataDecl(d) => rename(&mut d.name, &renames.declared),
            Decl::Newtype(n) => rename(&mut n.name, &renames.declared),
            _ => {}
        }
    }
    for item in m.exports.iter_mut().flatten() {
        if let Export::Type(t, _, _) = item {
            let bare = renames.references.get(&(None, t.name));
            let meant = bare.or_else(|| {
                let mut any = renames
                    .references
                    .iter()
                    .filter(|((_, n), _)| *n == t.name)
                    .map(|(_, new)| new);
                let first = any.next()?;
                any.all(|n| n == first).then_some(first)
            });
            if let Some(new) = meant {
                t.name = *new;
            }
        }
    }
    for import in &mut m.imports {
        let Some(map) = renames.imported.get(&module_name(&import.module)) else {
            continue;
        };
        if let Some(ImportSpec::Only(items) | ImportSpec::Hiding(items)) = &mut import.spec {
            for item in items {
                if let Import::Type(t, _, _) = item {
                    rename(t, map);
                }
            }
        }
    }
}
