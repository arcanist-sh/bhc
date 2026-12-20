//! Operator fixities across modules.
//!
//! Infix expressions are grouped while parsing, so the parser must know the
//! fixity of every operator a module imports. The driver compiles modules in
//! dependency order: it parses each one under [`with_imported_fixities`],
//! keeps the fixities the module exports, and answers for it when a later
//! module imports it. Without this, an operator declared `infixr 4` in one
//! module was `infixl 9` in every other.

use std::cell::RefCell;
use std::collections::HashMap;

use bhc_ast::{Export, Import, ImportDecl, ImportSpec, Module};

use crate::expr::Assoc;

/// An operator's precedence and associativity.
pub(crate) type Fixity = (u8, Assoc);

/// The fixities a module exports, by operator name (`|+|`; `` `cat` `` is
/// `cat`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Fixities(pub(crate) HashMap<String, Fixity>);

impl Fixities {
    /// Whether there are none.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// The fixities as `(operator, precedence, associativity)`, sorted, with
    /// the associativity `'l'`, `'r'` or `'n'`: the form stored in an
    /// interface file.
    #[must_use]
    pub fn to_entries(&self) -> Vec<(String, u8, char)> {
        let mut entries: Vec<_> = self
            .0
            .iter()
            .map(|(op, (prec, assoc))| {
                let assoc = match assoc {
                    Assoc::Left => 'l',
                    Assoc::Right => 'r',
                    Assoc::None => 'n',
                };
                (op.clone(), *prec, assoc)
            })
            .collect();
        entries.sort();
        entries
    }

    /// The inverse of [`Fixities::to_entries`].
    #[must_use]
    pub fn from_entries(entries: &[(String, u8, char)]) -> Self {
        Self(
            entries
                .iter()
                .map(|(op, prec, assoc)| {
                    let assoc = match assoc {
                        'l' => Assoc::Left,
                        'r' => Assoc::Right,
                        _ => Assoc::None,
                    };
                    (op.clone(), (*prec, assoc))
                })
                .collect(),
        )
    }
}

/// Answers for an imported module by name.
type Resolver = Box<dyn Fn(&str) -> Option<Fixities>>;

thread_local! {
    static RESOLVER: RefCell<Option<Resolver>> = const { RefCell::new(None) };
    static EXPORTED: RefCell<Fixities> = RefCell::new(Fixities::default());
}

/// Run `parse` (a call of [`crate::parse_module`]), taking the fixities of
/// the modules it imports from `resolver`. Returns its result and the
/// fixities the parsed module exports.
pub fn with_imported_fixities<T>(
    resolver: impl Fn(&str) -> Option<Fixities> + 'static,
    parse: impl FnOnce() -> T,
) -> (T, Fixities) {
    let before = RESOLVER.with(|r| r.replace(Some(Box::new(resolver))));
    EXPORTED.with(|e| e.replace(Fixities::default()));
    let out = parse();
    RESOLVER.with(|r| r.replace(before));
    (out, EXPORTED.with(|e| e.replace(Fixities::default())))
}

/// The fixities `import` brings into scope, under the names the module can
/// write: `op`, and `Q.op` for its qualifier `Q`.
pub(crate) fn imported(import: &ImportDecl, scope: &mut HashMap<String, Fixity>) {
    let module = import.module.to_string();
    let Some(Fixities(fixities)) = RESOLVER
        .with(|r| r.borrow().as_ref().and_then(|resolve| resolve(&module)))
        .or_else(|| builtin_module_fixities(&module))
    else {
        return;
    };
    let qualifier = import.alias.as_ref().map_or(module, ToString::to_string);
    for (op, fixity) in fixities {
        let in_scope = match &import.spec {
            None => true,
            Some(ImportSpec::Only(items)) => items.iter().any(|i| names(i, &op, true)),
            Some(ImportSpec::Hiding(items)) => !items.iter().any(|i| names(i, &op, false)),
        };
        if !in_scope {
            continue;
        }
        scope.insert(format!("{qualifier}.{op}"), fixity);
        if !import.qualified {
            scope.insert(op, fixity);
        }
    }
}

/// The fixities of a module bhc provides itself, where they are not the ones
/// of the parser's table: `m1 \\ m2` is `infixl 9` in containers, `infix 5`
/// in `Data.List`.
fn builtin_module_fixities(module: &str) -> Option<Fixities> {
    let container = ["Data.Map", "Data.Set", "Data.IntMap", "Data.IntSet"]
        .iter()
        .any(|m| module == *m || module.strip_prefix(m).is_some_and(|r| r.starts_with('.')));
    container.then(|| Fixities(HashMap::from([("\\\\".to_string(), (9, Assoc::Left))])))
}

/// Whether an import item names `op`. `T(..)` does not say which
/// constructors or methods it brings; `open` is the answer for it.
fn names(item: &Import, op: &str, open: bool) -> bool {
    match item {
        Import::Var(name, _) | Import::Pattern(name, _) => name.name.as_str() == op,
        Import::Type(name, children, _) => {
            name.name.as_str() == op
                || children
                    .as_ref()
                    .is_some_and(|c| names_child(c.iter().map(|i| i.name.as_str()), op, open))
        }
    }
}

fn names_child<'a>(children: impl Iterator<Item = &'a str>, op: &str, open: bool) -> bool {
    let mut children = children.peekable();
    if children.peek().is_none() {
        // `T(..)` is parsed as an empty list.
        return open;
    }
    children.into_iter().any(|c| c == op)
}

/// Record what `module` exports: the operators it declares a fixity for, and
/// the imported ones its export list names.
pub(crate) fn record_exported(
    module: &Module,
    declared: &HashMap<String, Fixity>,
    scope: &HashMap<String, Fixity>,
) {
    let mut exported = HashMap::new();
    for export in module.exports.iter().flatten() {
        match export {
            Export::Var(name, _) | Export::QualVar(_, name, _) | Export::Pattern(name, _) => {
                let name = name.name.as_str();
                if let Some(fixity) = scope.get(name) {
                    let bare = crate::expr::unqualified(name);
                    exported.insert(bare.to_string(), *fixity);
                }
            }
            Export::Type(_, Some(children), _) => {
                for (op, fixity) in scope {
                    if crate::expr::unqualified(op) == op
                        && names_child(children.iter().map(|i| i.name.as_str()), op, true)
                    {
                        exported.insert(op.clone(), *fixity);
                    }
                }
            }
            Export::Type(..) => {}
            Export::Module(name, _) => {
                let prefix = format!("{name}.");
                for (op, fixity) in scope {
                    if let Some(bare) = op.strip_prefix(&prefix) {
                        exported.insert(bare.to_string(), *fixity);
                    }
                }
            }
        }
    }
    exported.extend(declared.iter().map(|(op, fixity)| (op.clone(), *fixity)));
    EXPORTED.with(|e| e.replace(Fixities(exported)));
}
