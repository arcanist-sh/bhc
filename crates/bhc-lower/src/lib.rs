//! # BHC AST to HIR Lowering
//!
//! This crate implements the lowering pass from surface AST to HIR (High-Level
//! Intermediate Representation). This pass performs:
//!
//! - **Desugaring**: Expand syntactic sugar like do-notation, list comprehensions,
//!   operator sections, and if-then-else expressions
//! - **Name resolution**: Resolve all identifiers to their definitions
//! - **Pattern compilation**: Convert complex patterns and guards
//!
//! ## Pipeline Position
//!
//! ```text
//! Source Code
//!     |
//!     v
//! [Parse/AST]  <- Surface syntax
//!     |
//!     v
//! [Lower]      <- THIS CRATE
//!     |
//!     v
//! [HIR]        <- Desugared, resolved
//!     |
//!     v
//! [Type Check] <- Type inference
//! ```
//!
//! ## Usage
//!
//! ```ignore
//! use bhc_lower::{lower_module, LowerConfig, LowerContext};
//! use camino::Utf8PathBuf;
//!
//! let ast_module: bhc_ast::Module = parse(...)?;
//! let mut ctx = LowerContext::new();
//! let config = LowerConfig {
//!     include_builtins: true,
//!     warn_unused: false,
//!     search_paths: vec![Utf8PathBuf::from("/path/to/sources")],
//! };
//! let hir_module = lower_module(&mut ctx, &ast_module, &config)?;
//! ```

#![warn(missing_docs)]

mod context;
mod desugar;
pub mod loader;
mod lower;
mod resolve;
mod th_expand;

pub use context::{
    ClassFunDep, DefKind, DefMap, InterfaceClassEntry, InterfaceConstructorEntry,
    InterfaceInstanceEntry, LowerContext, Scope, ScopeId, BUILTIN_DEF_LIMIT,
};
pub use loader::{ConstructorInfo, LoadError, ModuleCache, ModuleExports};
pub use lower::{builtin_export_alias, lower_module, lower_module_with_cache, LowerConfig};

use bhc_ast as ast;
use bhc_intern::Symbol;
use bhc_span::Span;
use thiserror::Error;

/// Errors that can occur during lowering.
#[derive(Debug, Error)]
pub enum LowerError {
    /// An unbound variable was referenced.
    #[error("unbound variable: {name}")]
    UnboundVar {
        /// The variable name.
        name: String,
        /// Source location.
        span: Span,
    },

    /// An unbound type was referenced.
    #[error("unbound type: {name}")]
    UnboundType {
        /// The type name.
        name: String,
        /// Source location.
        span: Span,
    },

    /// An unbound constructor was referenced.
    #[error("unbound constructor: {name}")]
    UnboundCon {
        /// The constructor name.
        name: String,
        /// Source location.
        span: Span,
    },

    /// Duplicate definition in the same scope.
    #[error("duplicate definition: {name}")]
    DuplicateDefinition {
        /// The duplicate name.
        name: String,
        /// Location of the new definition.
        new_span: Span,
        /// Location of the existing definition.
        existing_span: Span,
    },

    /// Invalid pattern in binding position.
    #[error("invalid pattern in binding: {reason}")]
    InvalidPattern {
        /// Why the pattern is invalid.
        reason: String,
        /// Source location.
        span: Span,
    },

    /// Unsupported syntax that hasn't been implemented yet.
    #[error("unsupported syntax: {feature}")]
    Unsupported {
        /// Description of the unsupported feature.
        feature: String,
        /// Source location.
        span: Span,
    },

    /// A `do` block that ends in a binding or a `let`: it has no result.
    #[error("the last statement in a `do` block must be an expression")]
    DoWithoutResult {
        /// Source location of the block.
        span: Span,
    },

    /// Two equations of one name without arguments: `f = 1; f = 2`.
    #[error("conflicting definitions for `{name}`")]
    ConflictingDefinitions {
        /// The defined name.
        name: String,
        /// The second definition.
        span: Span,
        /// The first definition.
        first_span: Span,
    },

    /// Equations of one function with different numbers of arguments.
    #[error("equations for `{name}` have different numbers of arguments")]
    ClauseArity {
        /// The function's name.
        name: String,
        /// The equation whose argument count differs from the first's.
        span: Span,
        /// The first equation.
        first_span: Span,
    },

    /// Multiple errors collected during lowering.
    #[error("{}", display_multiple(.0))]
    Multiple(Vec<LowerError>),
}

impl LowerError {
    /// The errors as diagnostics with a code and the source location, to be
    /// rendered with a snippet like the type checker's (#146): they printed
    /// as `1: unbound variable: b` with no location.
    #[must_use]
    pub fn diagnostics(&self) -> Vec<bhc_diagnostics::Diagnostic> {
        use bhc_diagnostics::Diagnostic;
        let at = |span: Span| bhc_span::FullSpan::new(bhc_span::FileId::new(0), span);
        let labelled = |diag: Diagnostic, span: Span, label: &str| {
            if span.is_dummy() {
                diag
            } else {
                diag.with_label(at(span), label)
            }
        };
        let diag = match self {
            Self::Multiple(errors) => return errors.iter().flat_map(Self::diagnostics).collect(),
            Self::UnboundVar { name, span } => labelled(
                Diagnostic::error(format!("cannot find `{name}` in this scope")).with_code("E0003"),
                *span,
                "not in scope",
            ),
            Self::UnboundCon { name, span } => labelled(
                Diagnostic::error(format!("cannot find constructor `{name}` in this scope"))
                    .with_code("E0004"),
                *span,
                "not in scope",
            ),
            Self::UnboundType { name, span } => labelled(
                Diagnostic::error(format!("cannot find type `{name}` in this scope"))
                    .with_code("E0011"),
                *span,
                "not in scope",
            ),
            Self::DuplicateDefinition { name, new_span, .. } => labelled(
                Diagnostic::error(format!("`{name}` is bound more than once in one pattern"))
                    .with_code("E0012"),
                *new_span,
                "bound again here",
            ),
            Self::ConflictingDefinitions {
                name,
                span,
                first_span,
            } => {
                let diag = labelled(
                    Diagnostic::error(format!("conflicting definitions for `{name}`"))
                        .with_code("E0012"),
                    *span,
                    "defined again here",
                );
                labelled(diag, *first_span, "first defined here")
            }
            Self::ClauseArity {
                name,
                span,
                first_span,
            } => {
                let diag = labelled(
                    Diagnostic::error(format!(
                        "equations for `{name}` have different numbers of arguments"
                    ))
                    .with_code("E0013"),
                    *span,
                    "this equation",
                );
                labelled(diag, *first_span, "differs from this one")
            }
            Self::InvalidPattern { reason, span } => labelled(
                Diagnostic::error(format!("invalid pattern in binding: {reason}")),
                *span,
                "",
            ),
            Self::Unsupported { feature, span } => labelled(
                Diagnostic::error(format!("unsupported syntax: {feature}")),
                *span,
                "not supported by bhc",
            ),
            Self::DoWithoutResult { span } => labelled(
                Diagnostic::error("the last statement in a `do` block must be an expression"),
                *span,
                "",
            ),
        };
        vec![diag]
    }
}

fn display_multiple(errors: &[LowerError]) -> String {
    use std::fmt::Write;
    let mut s = format!("{} lowering error(s):\n", errors.len());
    for (i, err) in errors.iter().enumerate() {
        writeln!(&mut s, "  {}: {}", i + 1, err).unwrap();
    }
    s
}

/// Result type for lowering operations.
pub type LowerResult<T> = Result<T, LowerError>;

/// Warnings that can occur during lowering.
#[derive(Debug)]
pub enum LowerWarning {
    /// A stub definition was used (external package placeholder).
    StubUsed {
        /// The stub name.
        name: String,
        /// Source location where stub was used.
        span: Span,
        /// What kind of stub (value, type, or constructor).
        kind: &'static str,
    },
    /// A builtin that type-checks but has no implementation on this target,
    /// so calling it aborts at run time (the concurrency primitives on
    /// WebAssembly, #75).
    NotImplemented {
        /// The builtin's name.
        name: String,
        /// Source location of the first use.
        span: Span,
    },
    /// A Template Haskell declaration splice bhc does not recognize was
    /// skipped: the declarations it would generate do not exist.
    SpliceSkipped {
        /// The function the splice applies (`deriveJSON`).
        name: String,
        /// Source location of the splice.
        span: Span,
    },
    /// A `deriving` clause names a standard class bhc cannot derive, so no
    /// instance is generated.
    DerivingUnsupported {
        /// The class name.
        class: String,
        /// Source location of the type declaration.
        span: Span,
    },
    /// A LANGUAGE pragma extension is not yet implemented.
    UnimplementedExtension {
        /// The extension name.
        name: String,
        /// Source location of the pragma.
        span: Span,
    },
    /// A LANGUAGE pragma extension is not recognized.
    UnknownExtension {
        /// The extension name.
        name: String,
        /// Source location of the pragma.
        span: Span,
    },
    /// An imported module was not found on the search paths, in a package
    /// database, or among the modules bhc provides.
    ModuleNotFound {
        /// The module name.
        name: String,
        /// Source location of the import.
        span: Span,
    },
    /// An import list names something the imported module does not export
    /// (`import A (Hidden)`). GHC rejects this; it is a warning here because
    /// some module interfaces bhc provides are not complete.
    NotExported {
        /// The imported module.
        module: String,
        /// The name it does not export.
        name: String,
        /// Source location of the import.
        span: Span,
    },
}

impl LowerWarning {
    /// Where the warning applies.
    #[must_use]
    pub fn span(&self) -> Span {
        match self {
            LowerWarning::StubUsed { span, .. }
            | LowerWarning::NotImplemented { span, .. }
            | LowerWarning::SpliceSkipped { span, .. }
            | LowerWarning::DerivingUnsupported { span, .. }
            | LowerWarning::UnimplementedExtension { span, .. }
            | LowerWarning::UnknownExtension { span, .. }
            | LowerWarning::ModuleNotFound { span, .. }
            | LowerWarning::NotExported { span, .. } => *span,
        }
    }

    /// The warning's flag name, as `-W<name>` / `-Wno-<name>` turn it on
    /// and off.
    #[must_use]
    pub fn flag(&self) -> &'static str {
        match self {
            LowerWarning::StubUsed { .. } => "bhc-stubs",
            LowerWarning::NotImplemented { .. } => "bhc-unimplemented",
            LowerWarning::SpliceSkipped { .. } => "bhc-splices",
            LowerWarning::DerivingUnsupported { .. } => "bhc-deriving",
            // An extension GHC has and bhc does not yet is bhc's limitation.
            LowerWarning::UnimplementedExtension { .. } => "bhc-extensions",
            LowerWarning::UnknownExtension { .. } => "unsupported-extensions",
            LowerWarning::ModuleNotFound { .. } => "missing-modules",
            LowerWarning::NotExported { .. } => "unexported-imports",
        }
    }
}

impl std::fmt::Display for LowerWarning {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LowerWarning::StubUsed { name, kind, .. } => {
                write!(
                    f,
                    "stub {kind} `{name}` used (external package not implemented)"
                )
            }
            LowerWarning::UnimplementedExtension { name, .. } => {
                write!(
                    f,
                    "extension `{name}` is not yet implemented and will be ignored"
                )
            }
            LowerWarning::NotImplemented { name, .. } => {
                write!(
                    f,
                    "`{name}` is not implemented on WebAssembly yet: calling it aborts \
                     at run time (threads run on native targets only, see issue #75)"
                )
            }
            LowerWarning::SpliceSkipped { name, .. } => {
                write!(
                    f,
                    "Template Haskell splice `{name}` is not supported and was skipped: \
                     the declarations it generates do not exist"
                )
            }
            LowerWarning::DerivingUnsupported { class, .. } => {
                write!(
                    f,
                    "bhc cannot derive `{class}`: no instance is generated, so using one \
                     is a compile error"
                )
            }
            LowerWarning::UnknownExtension { name, .. } => {
                write!(f, "unknown extension `{name}`")
            }
            LowerWarning::NotExported { module, name, .. } => {
                write!(f, "module `{module}` does not export `{name}`")
            }
            LowerWarning::ModuleNotFound { name, .. } => {
                write!(
                    f,
                    "could not find module `{name}` (add its source directory with -I \
                     or its package with --package-db)"
                )
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lower_error_display() {
        let err = LowerError::UnboundVar {
            name: "foo".to_string(),
            span: Span::default(),
        };
        assert!(err.to_string().contains("unbound variable"));
    }
}

/// GHC's comparison primops, which bhc's boxed approximation answers as an
/// `Int` (`GHC.PrimOps`).
const PRIM_COMPARISONS: &[&str] = &[
    "isTrue#", "==#", "/=#", "<#", "<=#", ">#", ">=#", "==##", "/=##", "<##", "<=##", ">##",
    ">=##", "eqChar#", "neChar#", "ltChar#", "leChar#", "gtChar#", "geChar#", "eqWord#", "neWord#",
    "ltWord#", "leWord#", "gtWord#", "geWord#", "eqFloat#", "neFloat#", "ltFloat#", "leFloat#",
    "gtFloat#", "geFloat#", "eqAddr#", "neAddr#", "ltAddr#", "leAddr#", "gtAddr#", "geAddr#",
];

/// The bundled modules an import of a builtin module also brings in, for
/// the names the builtin's table lacks: `(builtin, companion, its types)`.
const COMPANION_IMPORTS: &[(&str, &str, &[&str])] = &[
    (
        "GHC.Exts",
        "GHC.RuntimeRep",
        &["RuntimeRep", "VecCount", "VecElem", "Levity"],
    ),
    ("GHC.Exts", "GHC.PrimOps", PRIM_COMPARISONS),
    ("GHC.Base", "GHC.PrimOps", PRIM_COMPARISONS),
    ("GHC.Prim", "GHC.PrimOps", PRIM_COMPARISONS),
    (
        "Control.Monad",
        "Control.Monad.Lift",
        &["liftM3", "liftM4", "liftM5"],
    ),
    ("Control.Applicative", "Control.Monad.Lift", &["liftA3"]),
    (
        "GHC.Read",
        "GHC.Read.Prec",
        &[
            "readPrec",
            "readListPrec",
            "lexP",
            "expectP",
            "paren",
            "parens",
            "list",
            "choose",
            "readListDefault",
            "readListPrecDefault",
            "readNumber",
            "readField",
        ],
    ),
    (
        "Text.Read",
        "GHC.Read.Prec",
        &[
            "Lexeme",
            "ReadPrec",
            "Prec",
            "readPrec",
            "readListPrec",
            "lexP",
            "parens",
            "readListDefault",
            "readListPrecDefault",
            "minPrec",
            "lift",
            "prec",
            "step",
            "reset",
            "get",
            "look",
            "+++",
            "<++",
            "pfail",
            "choice",
            "readPrec_to_P",
            "readP_to_Prec",
            "readPrec_to_S",
            "readS_to_Prec",
        ],
    ),
    (
        "GHC.Show",
        "GHC.Show.Prec",
        &[
            "appPrec",
            "appPrec1",
            "showSpace",
            "showCommaSpace",
            "showList__",
        ],
    ),
];

/// Add, after each import of a builtin module with a companion, an import
/// of the companion with the same qualification and alias and the import
/// list restricted to the companion's names: `import GHC.Exts
/// (RuntimeRep(..))` also imports `GHC.RuntimeRep (RuntimeRep(..))`.
/// Closure IO model only (the companions are bundled source).
///
/// Run on every parsed module, before its imports are read, so dependency
/// discovery, ordering and lowering all see the companion.
pub fn add_companion_imports(module: &mut ast::Module) {
    if !bhc_types::io_closure_mode() {
        return;
    }
    let mut added = Vec::new();
    for import in &module.imports {
        let name = import.module.to_string();
        for (_, companion, names) in COMPANION_IMPORTS.iter().filter(|(b, _, _)| *b == name) {
            let keep = |item: &ast::Import| match item {
                ast::Import::Type(ident, _, _) | ast::Import::Var(ident, _) => {
                    names.contains(&ident.name.as_str())
                }
                ast::Import::Pattern(_, _) => false,
            };
            let spec = match &import.spec {
                Some(ast::ImportSpec::Only(items)) => {
                    let mut items: Vec<_> = items.iter().filter(|i| keep(i)).cloned().collect();
                    // `Read(..)` brings `readPrec` and `readListPrec`, methods in
                    // base and the companion's functions here.
                    for item in import.spec.iter().flat_map(|s| match s {
                        ast::ImportSpec::Only(items) => items.as_slice(),
                        ast::ImportSpec::Hiding(_) => &[],
                    }) {
                        let ast::Import::Type(ident, Some(children), span) = item else {
                            continue;
                        };
                        if ident.name.as_str() != "Read" {
                            continue;
                        }
                        for method in ["readPrec", "readListPrec"] {
                            if names.contains(&method)
                                && (children.is_empty()
                                    || children.iter().any(|c| c.name.as_str() == method))
                            {
                                items.push(ast::Import::Var(
                                    bhc_intern::Ident::new(Symbol::intern(method)),
                                    *span,
                                ));
                            }
                        }
                    }
                    if items.is_empty() {
                        continue;
                    }
                    Some(ast::ImportSpec::Only(items))
                }
                Some(ast::ImportSpec::Hiding(items)) => Some(ast::ImportSpec::Hiding(
                    items.iter().filter(|i| keep(i)).cloned().collect(),
                )),
                // Only this builtin's names when the companion serves several
                // builtins (`Control.Monad.Lift`, `GHC.Read.Prec`); a type comes
                // with its constructors.
                None => Some(ast::ImportSpec::Only(
                    names
                        .iter()
                        .map(|n| {
                            let ident = bhc_intern::Ident::new(Symbol::intern(n));
                            if n.starts_with(char::is_uppercase) {
                                ast::Import::Type(ident, Some(Vec::new()), import.span)
                            } else {
                                ast::Import::Var(ident, import.span)
                            }
                        })
                        .collect(),
                )),
            };
            let span = import.module.span;
            let companion_name = ast::ModuleName {
                parts: companion.split('.').map(Symbol::intern).collect(),
                span,
            };
            added.push(ast::ImportDecl {
                module: companion_name,
                qualified: import.qualified,
                alias: Some(
                    import
                        .alias
                        .clone()
                        .unwrap_or_else(|| import.module.clone()),
                ),
                spec,
                span: import.span,
            });
        }
    }
    module.imports.extend(added);
}

/// Whether `name` of the builtin `module` comes from its bundled companion
/// (see [`add_companion_imports`]) under the closure IO model.
#[must_use]
pub fn companion_provides(module: &str, name: &str) -> bool {
    bhc_types::io_closure_mode()
        && COMPANION_IMPORTS
            .iter()
            .any(|(builtin, _, names)| *builtin == module && names.contains(&name))
}
