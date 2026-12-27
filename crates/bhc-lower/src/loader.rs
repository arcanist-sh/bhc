//! Module loading and resolution.
//!
//! This module provides functionality to load Haskell modules from the file system,
//! parse them, and collect their exports for name resolution.
//!
//! # Architecture
//!
//! ```text
//! load_module()
//!       │
//!       ▼
//! ┌──────────────────┐    ┌─────────────────┐
//! │  find_module()   │───▶│  ModuleCache    │
//! │  (file lookup)   │    │  (memoization)  │
//! └──────────────────┘    └─────────────────┘
//!       │
//!       ▼
//! ┌──────────────────┐
//! │  parse_module()  │
//! └──────────────────┘
//!       │
//!       ▼
//! ┌──────────────────┐
//! │ collect_exports()│
//! └──────────────────┘
//! ```

use bhc_ast as ast;
use bhc_hir::DefId;
use bhc_intern::Symbol;
use bhc_span::FileId;
use camino::Utf8PathBuf;
use rustc_hash::{FxHashMap, FxHashSet};
use thiserror::Error;

use crate::context::{DefKind, LowerContext};

/// Errors that can occur during module loading.
#[derive(Debug, Error)]
pub enum LoadError {
    /// Module file not found in search paths.
    #[error("module not found: {0}")]
    ModuleNotFound(String),

    /// Circular import detected.
    #[error("circular import detected: {0}")]
    CircularImport(String),

    /// IO error while reading module file.
    #[error("IO error reading {path}: {message}")]
    IoError {
        /// The path that failed to read.
        path: Utf8PathBuf,
        /// The error message.
        message: String,
    },

    /// Parse error in module file.
    #[error("parse error in {path}: {message}")]
    ParseError {
        /// The path with parse errors.
        path: Utf8PathBuf,
        /// The error message.
        message: String,
    },
}

/// Information about an exported constructor.
#[derive(Clone, Debug)]
pub struct ConstructorInfo {
    /// The `DefId` of the constructor.
    pub def_id: DefId,
    /// The number of fields/arguments the constructor takes.
    pub arity: usize,
    /// The name of the type constructor this belongs to.
    pub type_con_name: Symbol,
    /// The number of type parameters the type has.
    pub type_param_count: usize,
    /// The 0-based tag (position among the type's constructors).
    pub tag: u32,
    /// For record constructors, the ordered list of field names.
    /// None for positional constructors.
    pub field_names: Option<Vec<Symbol>>,
    /// Whether this constructor is a newtype constructor (identity at runtime).
    pub is_newtype: bool,
    /// The constructor's real type, read from the interface. `None` when it did
    /// not come from one, or when no field mentions a type parameter.
    pub type_scheme: Option<bhc_types::Scheme>,
}

/// Exports collected from a loaded module.
///
/// Contains mappings from names to their `DefIds` for values, types, and constructors
/// exported by a module.
#[derive(Clone, Debug)]
pub struct ModuleExports {
    /// The module name as a symbol.
    pub name: Symbol,
    /// Exported values (functions, variables).
    pub values: FxHashMap<Symbol, DefId>,
    /// Exported types.
    pub types: FxHashMap<Symbol, DefId>,
    /// Exported data constructors with their arities.
    pub constructors: FxHashMap<Symbol, ConstructorInfo>,
    /// Class name → method names mapping for re-export resolution.
    pub class_methods: FxHashMap<Symbol, Vec<Symbol>>,
}

impl ModuleExports {
    /// Creates a new empty exports collection for the given module name.
    #[must_use]
    pub fn new(name: Symbol) -> Self {
        Self {
            name,
            values: FxHashMap::default(),
            types: FxHashMap::default(),
            constructors: FxHashMap::default(),
            class_methods: FxHashMap::default(),
        }
    }

    /// Returns true if the module exports nothing.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty() && self.types.is_empty() && self.constructors.is_empty()
    }
}

/// Cache for loaded modules.
///
/// Stores exports from already-loaded modules and tracks modules currently being
/// loaded (for cycle detection).
#[derive(Debug, Default)]
pub struct ModuleCache {
    /// Cached exports from loaded modules.
    exports: FxHashMap<Symbol, ModuleExports>,
    /// Modules currently being loaded (for cycle detection).
    loading: FxHashSet<Symbol>,
}

impl ModuleCache {
    /// Creates a new empty module cache.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns cached exports for a module, if available.
    #[must_use]
    pub fn get(&self, name: Symbol) -> Option<&ModuleExports> {
        self.exports.get(&name)
    }

    /// Inserts exports for a module into the cache.
    pub fn insert(&mut self, name: Symbol, exports: ModuleExports) {
        self.exports.insert(name, exports);
    }

    /// Marks a module as currently loading. Returns false if already loading (cycle).
    pub fn begin_loading(&mut self, name: Symbol) -> bool {
        self.loading.insert(name)
    }

    /// Marks a module as finished loading.
    pub fn end_loading(&mut self, name: Symbol) {
        self.loading.remove(&name);
    }

    /// Returns an iterator over all cached module exports.
    pub fn all_exports(&self) -> impl Iterator<Item = &ModuleExports> {
        self.exports.values()
    }

    /// Returns true if the module is currently being loaded.
    #[must_use]
    pub fn is_loading(&self, name: Symbol) -> bool {
        self.loading.contains(&name)
    }
}

/// Convert a module name to a relative file path.
///
/// Transforms dots in the module name to directory separators.
///
/// # Examples
///
/// ```ignore
/// assert_eq!(module_name_to_path("XMonad.StackSet"), "XMonad/StackSet.hs");
/// assert_eq!(module_name_to_path("Data.Map.Strict"), "Data/Map/Strict.hs");
/// ```
#[must_use]
pub fn module_name_to_path(name: &str) -> Utf8PathBuf {
    Utf8PathBuf::from(format!("{}.hs", name.replace('.', "/")))
}

/// Find a module file in the search paths.
///
/// Returns the full path to the module file if found, or `None` if not found
/// in any of the search paths.
#[must_use]
pub fn find_module_file(name: &str, search_paths: &[Utf8PathBuf]) -> Option<Utf8PathBuf> {
    let relative = module_name_to_path(name);
    search_paths
        .iter()
        .map(|base| base.join(&relative))
        .find(|p| p.exists())
}

/// The methods of a Prelude class that bhc provides as a builtin, for a source
/// module re-exporting it as `Class(..)`: bhc's own `Data.Semigroup` exports
/// `Semigroup(..)`, and `import Data.Semigroup (Semigroup((<>)))` (pretty)
/// must find `<>` through it. Builtin classes are not definitions in the
/// lowering context, so there is nothing else to take the methods from.
#[must_use]
pub fn builtin_class_methods(class: &str) -> Option<&'static [&'static str]> {
    Some(match class {
        "Semigroup" => &["<>", "sconcat", "stimes"],
        "Monoid" => &["mempty", "mappend", "mconcat"],
        "Functor" => &["fmap", "<$"],
        "Applicative" => &["pure", "<*>", "*>", "<*", "liftA2"],
        "Monad" => &[">>=", ">>", "return"],
        "MonadFail" => &["fail"],
        "Alternative" => &["empty", "<|>", "some", "many"],
        "MonadPlus" => &["mzero", "mplus"],
        "Foldable" => &[
            "foldMap", "foldr", "foldl", "foldr'", "foldl'", "foldr1", "foldl1", "toList", "null",
            "length", "elem", "maximum", "minimum", "sum", "product", "fold",
        ],
        "Traversable" => &["traverse", "sequenceA", "mapM", "sequence"],
        "Eq" => &["==", "/="],
        "Ord" => &["compare", "<", "<=", ">", ">=", "max", "min"],
        "Show" => &["showsPrec", "show", "showList"],
        "Read" => &["readsPrec", "readList"],
        "Enum" => &[
            "succ",
            "pred",
            "toEnum",
            "fromEnum",
            "enumFrom",
            "enumFromThen",
            "enumFromTo",
            "enumFromThenTo",
        ],
        "Bounded" => &["minBound", "maxBound"],
        "Num" => &["+", "-", "*", "negate", "abs", "signum", "fromInteger"],
        "Real" => &["toRational"],
        "Integral" => &[
            "quot",
            "rem",
            "div",
            "mod",
            "quotRem",
            "divMod",
            "toInteger",
        ],
        "Fractional" => &["/", "recip", "fromRational"],
        "IsString" => &["fromString"],
        _ => return None,
    })
}

/// Collect exports from an AST module.
///
/// Examines the module's declarations and export list to determine which names
/// are exported and creates `DefIds` for them.
///
/// # Export Rules
///
/// - If there is no export list, all top-level declarations are exported.
/// - If there is an export list, only explicitly listed items are exported.
/// - For data types, constructors and record fields may be exported depending
///   on the export specification.
pub fn collect_exports(
    module: &ast::Module,
    ctx: &mut LowerContext,
    cache: &ModuleCache,
) -> ModuleExports {
    let module_name = module.name.as_ref().map_or_else(
        || Symbol::intern("Main"),
        |n| {
            let full_name = n
                .parts
                .iter()
                .map(|s| s.as_str())
                .collect::<Vec<_>>()
                .join(".");
            Symbol::intern(&full_name)
        },
    );

    let mut exports = ModuleExports::new(module_name);

    // Determine if we export everything or have an explicit export list
    let export_all = module.exports.is_none();

    // Build set of explicitly exported names if we have an export list
    let explicit_exports: FxHashSet<Symbol> = module
        .exports
        .as_ref()
        .map(|exps| {
            exps.iter()
                .filter_map(|exp| match exp {
                    ast::Export::Var(ident, _) | ast::Export::QualVar(_, ident, _) => {
                        Some(ident.name)
                    }
                    ast::Export::Type(ident, _, _) => Some(ident.name),
                    ast::Export::Pattern(ident, _) => Some(ident.name),
                    ast::Export::Module(_, _) => None, // Module re-exports handled separately
                })
                .collect()
        })
        .unwrap_or_default();

    // Collect exports from declarations
    for decl in &module.decls {
        collect_decl_exports(ctx, decl, &mut exports, export_all, &explicit_exports);
    }

    // Second pass: pattern synonyms. Run after all data constructors are
    // collected so each synonym's result type can be inherited from the head
    // constructor of its RHS pattern (e.g. `pattern SimpleFigure .. <- Para [..]`
    // has result type `Block`, the type of `Para`). A pattern synonym is
    // exported as an opaque constructor `forall f1..fn. f1 -> .. -> fn -> Result`,
    // so importing modules can resolve and typecheck uses of it without needing
    // the synonym's (possibly private) RHS helpers in scope — matching GHC's
    // opaque cross-module pattern-synonym semantics.
    for decl in &module.decls {
        if let ast::Decl::PatternSynonym(ps) = decl {
            collect_pattern_synonym_export(ctx, ps, &mut exports, export_all, &explicit_exports);
        }
    }

    // Handle re-exported names: if the module has an explicit export list,
    // any exported name not yet in our exports map is likely re-exported from
    // an import. Create stub entries for these so downstream modules can
    // resolve the names. Without this, re-exports like
    //   module Foo (bar) where import Baz (bar)
    // would lose `bar` when Foo is loaded as a dependency.
    if let Some(export_list) = &module.exports {
        for exp in export_list {
            match exp {
                ast::Export::Var(ident, span) | ast::Export::QualVar(_, ident, span) => {
                    exports.values.entry(ident.name).or_insert_with(|| {
                        let def_id = ctx.fresh_def_id();
                        ctx.define(def_id, ident.name, DefKind::Value, *span);
                        def_id
                    });
                }
                ast::Export::Type(ident, cons, span) => {
                    exports.types.entry(ident.name).or_insert_with(|| {
                        let def_id = ctx.fresh_def_id();
                        ctx.define(def_id, ident.name, DefKind::Type, *span);
                        def_id
                    });
                    // Also export constructors listed with the type
                    if let Some(con_list) = cons {
                        if con_list.is_empty() {
                            // Type(..) — export all children (constructors + class methods)
                            // Search the module cache for the originating module
                            let type_name = ident.name;
                            // A builtin class's methods are the builtins
                            // themselves (bhc's own Data.Semigroup exports
                            // `Semigroup(..)`); fresh definitions would be
                            // untyped.
                            if let Some(methods) = builtin_class_methods(type_name.as_str()) {
                                let mut names = Vec::new();
                                for method in methods {
                                    let method = Symbol::intern(method);
                                    if let Some(def) = ctx.lookup_value(method).filter(|d| {
                                        bhc_index::Idx::index(*d)
                                            < crate::context::BUILTIN_DEF_LIMIT
                                    }) {
                                        exports.values.insert(method, def);
                                        names.push(method);
                                    }
                                }
                                exports.class_methods.insert(type_name, names);
                                continue;
                            }
                            for cached_exports in cache.all_exports() {
                                // Check if this cached module has class methods for this type
                                if let Some(methods) = cached_exports.class_methods.get(&type_name)
                                {
                                    for method_name in methods {
                                        if !exports.values.contains_key(method_name) {
                                            let m_def_id = ctx.fresh_def_id();
                                            ctx.define(
                                                m_def_id,
                                                *method_name,
                                                DefKind::Value,
                                                *span,
                                            );
                                            exports.values.insert(*method_name, m_def_id);
                                        }
                                    }
                                    // Also copy the class_methods entry for transitive re-exports
                                    exports
                                        .class_methods
                                        .entry(type_name)
                                        .or_insert_with(|| methods.clone());
                                    break;
                                }
                                // Check if this cached module has constructors for this type
                                for (con_name, con_info) in &cached_exports.constructors {
                                    if con_info.type_con_name == type_name
                                        && !exports.values.contains_key(con_name)
                                        && !exports.constructors.contains_key(con_name)
                                    {
                                        let c_def_id = ctx.fresh_def_id();
                                        ctx.define(c_def_id, *con_name, DefKind::Value, *span);
                                        exports.values.insert(*con_name, c_def_id);
                                    }
                                }
                            }
                        } else {
                            for con_ident in con_list {
                                if !exports.values.contains_key(&con_ident.name)
                                    && !exports.constructors.contains_key(&con_ident.name)
                                {
                                    let con_def_id = ctx.fresh_def_id();
                                    ctx.define(con_def_id, con_ident.name, DefKind::Value, *span);
                                    exports.values.insert(con_ident.name, con_def_id);
                                }
                            }
                        }
                    }
                }
                ast::Export::Module(_, _) => {
                    // Module re-exports (e.g., `module Data.Text`) — would need
                    // recursive module loading to handle fully. Skip for now.
                }
                ast::Export::Pattern(ident, span) => {
                    exports.values.entry(ident.name).or_insert_with(|| {
                        let def_id = ctx.fresh_def_id();
                        ctx.define(def_id, ident.name, DefKind::Value, *span);
                        def_id
                    });
                }
            }
        }
    }

    exports
}

/// Collect exports from a single declaration.
fn collect_decl_exports(
    ctx: &mut LowerContext,
    decl: &ast::Decl,
    exports: &mut ModuleExports,
    export_all: bool,
    explicit_exports: &FxHashSet<Symbol>,
) {
    match decl {
        ast::Decl::FunBind(fun_bind) => {
            // Skip pattern bindings (special name $patbind)
            if fun_bind.name.name.as_str() == "$patbind" {
                // For pattern bindings, we'd need to extract the bound variables
                // For now, skip them
                return;
            }

            let name = fun_bind.name.name;
            if export_all || explicit_exports.contains(&name) {
                let def_id = ctx.fresh_def_id();
                ctx.define(def_id, name, DefKind::Value, fun_bind.span);
                exports.values.insert(name, def_id);
            }
        }

        ast::Decl::TypeSig(_type_sig) => {
            // Type signatures don't create new exports; they just annotate
            // function bindings which are handled separately.
        }

        ast::Decl::DataDecl(data_decl) => {
            let type_name = data_decl.name.name;

            // Check if type should be exported
            if export_all || explicit_exports.contains(&type_name) {
                // Export the type
                let type_def_id = ctx.fresh_def_id();
                ctx.define(type_def_id, type_name, DefKind::Type, data_decl.span);
                exports.types.insert(type_name, type_def_id);

                // Determine if constructors should be exported
                // In export_all mode, export all constructors
                // With explicit exports, check for Type(..) syntax
                let export_constructors =
                    export_all || should_export_constructors(type_name, explicit_exports);

                if export_constructors {
                    let type_param_count = data_decl.params.len();

                    for (tag, con) in data_decl.constrs.iter().enumerate() {
                        let con_name = con.name.name;
                        let con_def_id = ctx.fresh_def_id();

                        // Calculate constructor arity and extract field names from fields
                        let (arity, field_names) = match &con.fields {
                            ast::ConFields::Positional(fields) => (fields.len(), None),
                            ast::ConFields::Record(fields) => {
                                let names: Vec<Symbol> =
                                    fields.iter().map(|f| f.name.name).collect();
                                (fields.len(), Some(names))
                            }
                        };
                        ctx.define_constructor_with_type(
                            con_def_id,
                            con_name,
                            con.span,
                            arity,
                            type_name,
                            type_param_count,
                            field_names.clone(),
                            None,
                        );
                        exports.constructors.insert(
                            con_name,
                            ConstructorInfo {
                                def_id: con_def_id,
                                arity,
                                type_con_name: type_name,
                                type_param_count,
                                tag: tag as u32,
                                field_names,
                                is_newtype: false,
                                type_scheme: None,
                            },
                        );

                        // Export record field accessors
                        if let ast::ConFields::Record(fields) = &con.fields {
                            for field in fields {
                                let field_name = field.name.name;
                                let field_def_id = ctx.fresh_def_id();
                                ctx.define(field_def_id, field_name, DefKind::Value, field.span);
                                exports.values.insert(field_name, field_def_id);
                            }
                        }
                    }
                    // GADT constructors (`C :: Int -> T a`): left out, a
                    // module importing this one from source found none.
                    for (offset, con) in data_decl.gadt_constrs.iter().enumerate() {
                        let con_name = con.name.name;
                        let con_def_id = ctx.fresh_def_id();
                        let arity = gadt_con_arity(&con.ty);
                        ctx.define_constructor_with_type(
                            con_def_id,
                            con_name,
                            con.span,
                            arity,
                            type_name,
                            type_param_count,
                            None,
                            None,
                        );
                        exports.constructors.insert(
                            con_name,
                            ConstructorInfo {
                                def_id: con_def_id,
                                arity,
                                type_con_name: type_name,
                                type_param_count,
                                tag: (data_decl.constrs.len() + offset) as u32,
                                field_names: None,
                                is_newtype: false,
                                type_scheme: None,
                            },
                        );
                    }
                }
            }
        }

        ast::Decl::Newtype(newtype_decl) => {
            let type_name = newtype_decl.name.name;

            if export_all || explicit_exports.contains(&type_name) {
                // Export the type
                let type_def_id = ctx.fresh_def_id();
                ctx.define(type_def_id, type_name, DefKind::Type, newtype_decl.span);
                exports.types.insert(type_name, type_def_id);

                // Export the constructor
                let export_constructors =
                    export_all || should_export_constructors(type_name, explicit_exports);
                if export_constructors {
                    let con_name = newtype_decl.constr.name.name;
                    let con_def_id = ctx.fresh_def_id();
                    let type_param_count = newtype_decl.params.len();

                    // Extract field names for record newtypes
                    let field_names = match &newtype_decl.constr.fields {
                        ast::ConFields::Record(fields) => {
                            Some(fields.iter().map(|f| f.name.name).collect())
                        }
                        ast::ConFields::Positional(_) => None,
                    };

                    // Newtypes always have arity 1
                    ctx.define_constructor_with_type(
                        con_def_id,
                        con_name,
                        newtype_decl.constr.span,
                        1,
                        type_name,
                        type_param_count,
                        field_names.clone(),
                        None,
                    );
                    exports.constructors.insert(
                        con_name,
                        ConstructorInfo {
                            def_id: con_def_id,
                            arity: 1,
                            type_con_name: type_name,
                            type_param_count,
                            tag: 0,
                            field_names,
                            is_newtype: true,
                            type_scheme: None,
                        },
                    );

                    // Export record field if present
                    if let ast::ConFields::Record(fields) = &newtype_decl.constr.fields {
                        for field in fields {
                            let field_name = field.name.name;
                            let field_def_id = ctx.fresh_def_id();
                            ctx.define(field_def_id, field_name, DefKind::Value, field.span);
                            exports.values.insert(field_name, field_def_id);
                        }
                    }
                }
            }
        }

        ast::Decl::TypeAlias(type_alias) => {
            let name = type_alias.name.name;
            if export_all || explicit_exports.contains(&name) {
                let def_id = ctx.fresh_def_id();
                ctx.define(def_id, name, DefKind::Type, type_alias.span);
                exports.types.insert(name, def_id);
            }
        }

        ast::Decl::ClassDecl(class_decl) => {
            let class_name = class_decl.name.name;
            if export_all || explicit_exports.contains(&class_name) {
                // Export the class
                let class_def_id = ctx.fresh_def_id();
                ctx.define(class_def_id, class_name, DefKind::Class, class_decl.span);
                exports.types.insert(class_name, class_def_id);

                // Export class methods and record class→method mapping
                let mut method_names = Vec::new();
                for method_decl in &class_decl.methods {
                    if let ast::Decl::TypeSig(type_sig) = method_decl {
                        for name_ident in &type_sig.names {
                            let method_name = name_ident.name;
                            let method_def_id = ctx.fresh_def_id();
                            ctx.define(method_def_id, method_name, DefKind::Value, type_sig.span);
                            exports.values.insert(method_name, method_def_id);
                            method_names.push(method_name);
                        }
                    }
                }
                if !method_names.is_empty() {
                    exports.class_methods.insert(class_name, method_names);
                }
            }
        }

        ast::Decl::InstanceDecl(_) => {
            // Instance declarations don't directly export names
        }

        ast::Decl::Foreign(foreign) => {
            let name = foreign.name.name;
            if export_all || explicit_exports.contains(&name) {
                let def_id = ctx.fresh_def_id();
                // Lower the foreign import's type and quantify free vars
                // so the type checker sees a proper polymorphic scheme.
                let raw_ty = crate::lower::lower_type(ctx, &foreign.ty);
                let free_vars = raw_ty.free_vars();
                let scheme = if free_vars.is_empty() {
                    bhc_types::Scheme::mono(raw_ty)
                } else {
                    bhc_types::Scheme::poly(free_vars, raw_ty)
                };
                ctx.define_with_type(def_id, name, DefKind::Value, foreign.span, scheme);
                exports.values.insert(name, def_id);
            }
        }

        ast::Decl::Fixity(_)
        | ast::Decl::PragmaDecl(_)
        | ast::Decl::StandaloneDeriving(_)
        | ast::Decl::PatternSynonym(_)
        | ast::Decl::TypeFamilyDecl(_)
        | ast::Decl::TypeInstanceDecl(_)
        | ast::Decl::DataFamilyDecl(_)
        | ast::Decl::DataInstanceDecl(_)
        | ast::Decl::Splice(_, _) => {
            // These don't create exports (data/type families are type-level only,
            // constructors from data instances are handled via their family name;
            // TH splices are expanded before this pass)
        }
    }
}

/// Export a pattern synonym as an opaque constructor.
///
/// The synonym's result type is inferred from the head constructor of its RHS
/// pattern (the constructor a match desugars to), and its fields are left
/// polymorphic. For `pattern SimpleFigure attr cap tgt <- Para [Image ..]` this
/// yields the scheme `forall a b c. a -> b -> c -> Block` (the type of `Para`).
///
/// This is enough for importing modules to resolve and typecheck uses of the
/// synonym in both pattern and expression position. The full RHS is not
/// propagated — importers treat the synonym opaquely (as GHC does), so private
/// helpers used by the synonym's definition (e.g. view-pattern functions) need
/// not be exported.
///
/// If the head constructor cannot be resolved to a known data type (e.g. it is
/// itself imported and not in this module's collected constructors), the synonym
/// is skipped: its uses stay unresolved, exactly as before this pass existed.
fn collect_pattern_synonym_export(
    ctx: &mut LowerContext,
    ps: &ast::PatternSynonymDecl,
    exports: &mut ModuleExports,
    export_all: bool,
    explicit_exports: &FxHashSet<Symbol>,
) {
    let name = ps.name.name;
    if !(export_all || explicit_exports.contains(&name)) {
        return;
    }
    // A real data constructor of the same name takes precedence.
    if exports.constructors.contains_key(&name) {
        return;
    }
    let Some((arity, type_con_name, type_param_count)) =
        pattern_synonym_con_shape(ps, &exports.constructors)
    else {
        return;
    };

    let def_id = ctx.fresh_def_id();
    ctx.define_constructor_with_type(
        def_id,
        name,
        ps.span,
        arity,
        type_con_name,
        type_param_count,
        None,
        None,
    );
    exports.constructors.insert(
        name,
        ConstructorInfo {
            def_id,
            arity,
            type_con_name,
            type_param_count,
            tag: 0,
            field_names: None,
            is_newtype: false,
            type_scheme: None,
        },
    );
}

/// Compute the opaque constructor shape to export for a pattern synonym.
///
/// Returns `(arity, result_type_constructor, result_type_param_count)` where the
/// result type is inherited from the head constructor of the synonym's RHS
/// pattern (looked up in `constructors`, which must already contain the module's
/// data constructors). Returns `None` if the head constructor is absent or the
/// RHS has no head constructor — in which case the synonym is left unexported.
///
/// The importer builds the scheme `forall f1..fn. f1 -> .. -> fn -> Result` from
/// this, which is enough to resolve and typecheck opaque uses of the synonym.
#[must_use]
pub fn pattern_synonym_con_shape(
    ps: &ast::PatternSynonymDecl,
    constructors: &FxHashMap<Symbol, ConstructorInfo>,
) -> Option<(usize, Symbol, usize)> {
    pattern_synonym_con_shape_from_parts(ps.args.len(), &ps.pattern, constructors)
}

/// Like [`pattern_synonym_con_shape`], but taking the synonym's arity and RHS
/// pattern directly rather than an AST decl. Used where synonyms are
/// re-surfaced from the lowering context (which stores them decomposed) instead
/// of from the AST.
#[must_use]
pub fn pattern_synonym_con_shape_from_parts(
    arity: usize,
    pattern: &ast::Pat,
    constructors: &FxHashMap<Symbol, ConstructorInfo>,
) -> Option<(usize, Symbol, usize)> {
    let head = pattern_head_constructor(pattern)?;
    let info = constructors.get(&head)?;
    Some((arity, info.type_con_name, info.type_param_count))
}

/// Return the name of the outermost constructor of a pattern, if any.
///
/// Used to find the data type a pattern synonym's RHS matches, so the synonym
/// can inherit that result type. Looks through parentheses and irrefutable/bang
/// wrappers and annotations.
fn pattern_head_constructor(pat: &ast::Pat) -> Option<Symbol> {
    match pat {
        ast::Pat::Con(ident, _, _) | ast::Pat::Record(ident, _, _, _) => Some(ident.name),
        ast::Pat::QualCon(_, ident, _, _) | ast::Pat::QualRecord(_, ident, _, _, _) => {
            Some(ident.name)
        }
        ast::Pat::Infix(_, op, _, _) => Some(op.name),
        ast::Pat::Paren(inner, _)
        | ast::Pat::Bang(inner, _)
        | ast::Pat::Lazy(inner, _)
        | ast::Pat::Ann(inner, _, _) => pattern_head_constructor(inner),
        _ => None,
    }
}

/// Check if constructors should be exported for a type.
///
/// Returns true if the export list contains `Type(..)` for the given type name.
/// Since we don't track the `..` syntax in the simple `explicit_exports` set,
/// we conservatively return true if the type is exported.
fn should_export_constructors(_type_name: Symbol, _explicit_exports: &FxHashSet<Symbol>) -> bool {
    // TODO: Properly parse export specs to distinguish Type vs Type(..)
    // For now, if the type is explicitly exported, assume constructors are too
    true
}

/// Load a module from the file system, parse it, and collect its exports.
///
/// This function:
/// 1. Checks the cache for already-loaded modules
/// 2. Detects circular imports
/// 3. Finds the module file in the search paths
/// 4. Parses the module
/// 5. Collects and caches the exports
///
/// # Arguments
///
/// * `name` - The module name (e.g., "XMonad.StackSet")
/// * `search_paths` - Directories to search for the module file
/// * `cache` - Module cache for memoization and cycle detection
/// * `ctx` - Lowering context for creating `DefIds`
///
/// # Returns
///
/// Returns the module exports on success, or a `LoadError` on failure.
pub fn load_module(
    name: &str,
    search_paths: &[Utf8PathBuf],
    cache: &mut ModuleCache,
    ctx: &mut LowerContext,
) -> Result<ModuleExports, LoadError> {
    let sym = Symbol::intern(name);

    // Check cache first
    if let Some(exports) = cache.get(sym) {
        return Ok(exports.clone());
    }

    // Find the module file. Before the cycle check: a module with no file
    // (one the compiler provides, like `Prelude` or `Data.Set`) left its
    // "loading" mark behind on the way out, so importing it a second time
    // (`import Prelude hiding (..)` and `import qualified Prelude`) was
    // reported as a circular import.
    let path = find_module_file(name, search_paths)
        .ok_or_else(|| LoadError::ModuleNotFound(name.to_string()))?;

    // Cycle detection
    if !cache.begin_loading(sym) {
        return Err(LoadError::CircularImport(name.to_string()));
    }

    // Read the file
    let source = match std::fs::read_to_string(&path) {
        Ok(source) => source,
        Err(e) => {
            cache.end_loading(sym);
            return Err(LoadError::IoError {
                path: path.clone(),
                message: e.to_string(),
            });
        }
    };

    // Apply CPP preprocessing if needed
    let source = if needs_cpp(&source) {
        preprocess_cpp(&source)
    } else {
        source
    };

    // Parse the module
    // Use a fresh FileId - in a real implementation we'd track these
    let file_id = FileId::new(0);
    let (mut module, diagnostics) = bhc_parser::parse_module(&source, file_id);
    if let Some(m) = module.as_mut() {
        crate::add_companion_imports(m, &source);
    }

    // Only fail if module couldn't be parsed at all (match driver behavior —
    // diagnostics may include non-fatal warnings that don't prevent parsing)
    let module = if let Some(m) = module {
        m
    } else {
        cache.end_loading(sym);
        let messages: Vec<_> = diagnostics.iter().map(|d| d.message.clone()).collect();
        return Err(LoadError::ParseError {
            path,
            message: messages.join("; "),
        });
    };

    // Collect exports
    let mut exports = collect_exports(&module, ctx, cache);
    add_module_reexports(&module, name, search_paths, cache, ctx, &mut exports);

    // Cache the result
    cache.end_loading(sym);
    cache.insert(sym, exports.clone());

    Ok(exports)
}

/// Add what an export list's `module M` items re-export: everything this
/// module imports through an import named or aliased `M`, filtered by that
/// import's list. A library module made of re-exports
/// (`module Control.Monad.Trans.State (module Control.Monad.Trans.State.Strict)`)
/// exported nothing here, so under `-c`, where library modules are only
/// loaded for their exports, `import Control.Monad.Trans.State` brought in
/// no names. `module M` naming this module itself is covered by
/// [`collect_exports`]. A module the compiler provides (no source file)
/// is left to the builtin fallback, as before.
fn add_module_reexports(
    module: &ast::Module,
    own_name: &str,
    search_paths: &[Utf8PathBuf],
    cache: &mut ModuleCache,
    ctx: &mut LowerContext,
    exports: &mut ModuleExports,
) {
    let Some(list) = &module.exports else {
        return;
    };
    let dotted = |m: &ast::ModuleName| {
        m.parts
            .iter()
            .map(|p| p.as_str())
            .collect::<Vec<_>>()
            .join(".")
    };
    for item in list {
        let ast::Export::Module(target, _) = item else {
            continue;
        };
        let target = dotted(target);
        if target == own_name {
            continue;
        }
        for import in &module.imports {
            let imported = dotted(&import.module);
            let visible_as = import
                .alias
                .as_ref()
                .map_or_else(|| imported.clone(), dotted);
            if visible_as != target || import.qualified {
                continue;
            }
            let Ok(sub) = load_module(&imported, search_paths, cache, ctx) else {
                continue;
            };
            let sub = apply_import_spec(&sub, &import.spec);
            for (k, v) in sub.values {
                exports.values.entry(k).or_insert(v);
            }
            for (k, v) in sub.types {
                exports.types.entry(k).or_insert(v);
            }
            for (k, v) in sub.constructors {
                exports.constructors.entry(k).or_insert(v);
            }
            for (k, v) in sub.class_methods {
                exports.class_methods.entry(k).or_insert(v);
            }
        }
    }
}

/// The names an `import M (…)` list asks for that `exports` does not have.
///
/// A capitalised item counts as present when it is a type, a class, the type
/// of an exported constructor, a constructor or a value, so an interface
/// that records a type only through its constructors is not reported. The
/// members listed inside `T(…)` are not checked.
#[must_use]
pub fn missing_imports(exports: &ModuleExports, spec: &Option<ast::ImportSpec>) -> Vec<Symbol> {
    let Some(ast::ImportSpec::Only(items)) = spec else {
        return Vec::new();
    };
    let mut missing = Vec::new();
    for item in items {
        let (name, present) = match item {
            ast::Import::Var(ident, _) | ast::Import::Pattern(ident, _) => (
                ident.name,
                exports.values.contains_key(&ident.name)
                    || exports.constructors.contains_key(&ident.name),
            ),
            ast::Import::Type(ident, _, _) => (
                ident.name,
                exports.types.contains_key(&ident.name)
                    || exports.class_methods.contains_key(&ident.name)
                    || exports.constructors.contains_key(&ident.name)
                    || exports
                        .constructors
                        .values()
                        .any(|info| info.type_con_name == ident.name)
                    || exports.values.contains_key(&ident.name),
            ),
        };
        if !present {
            missing.push(name);
        }
    }
    missing
}

/// Apply an import specification to filter module exports.
///
/// Handles both `import M (a, b, c)` (Only) and `import M hiding (a, b)` (Hiding).
#[must_use]
pub fn apply_import_spec(exports: &ModuleExports, spec: &Option<ast::ImportSpec>) -> ModuleExports {
    match spec {
        None => exports.clone(), // Import everything
        Some(ast::ImportSpec::Only(items)) => {
            let mut filtered = ModuleExports::new(exports.name);
            for item in items {
                match item {
                    ast::Import::Var(ident, _) => {
                        if let Some(&def_id) = exports.values.get(&ident.name) {
                            filtered.values.insert(ident.name, def_id);
                        }
                    }
                    ast::Import::Type(ident, cons, _) => {
                        if let Some(&def_id) = exports.types.get(&ident.name) {
                            filtered.types.insert(ident.name, def_id);
                        }
                        // Handle constructors/class methods
                        if let Some(constructors) = cons {
                            if constructors.is_empty() {
                                // Type(..) or Class(..) — import constructors belonging to this type
                                // AND all values (class methods are lowercase values)
                                let mut is_data_type = false;
                                for (&name, info) in &exports.constructors {
                                    if info.type_con_name == ident.name {
                                        filtered.constructors.insert(name, info.clone());
                                        is_data_type = true;
                                        // `T(..)` brings T's record selectors,
                                        // which are exported as values.
                                        if let Some(fields) = &info.field_names {
                                            for field in fields {
                                                if let Some(&fid) = exports.values.get(field) {
                                                    filtered.values.insert(*field, fid);
                                                }
                                            }
                                        }
                                    }
                                }
                                // Import class methods if this is a class
                                if let Some(methods) = exports.class_methods.get(&ident.name) {
                                    for method_name in methods {
                                        if let Some(&def_id) = exports.values.get(method_name) {
                                            filtered.values.insert(*method_name, def_id);
                                        }
                                    }
                                    filtered.class_methods.insert(ident.name, methods.clone());
                                } else if !is_data_type {
                                    // Neither a known class nor a known data
                                    // type: nothing says which values belong to
                                    // it, so take them all. A DATA type's
                                    // `(..)` must not, though — `import
                                    // Text.Pandoc.CSV (CSVOptions(..), …)`
                                    // then brought in CSV's own unexported
                                    // `escaped :: … -> Parser Char`, which
                                    // shadowed `Text.Pandoc.Parsing.escaped`
                                    // and typed every `escaped anyChar` in
                                    // Readers.RST at `Parsec Text ()`.
                                    for (&name, &def_id) in &exports.values {
                                        filtered.values.insert(name, def_id);
                                    }
                                }
                            } else {
                                for con in constructors {
                                    if let Some(info) = exports.constructors.get(&con.name) {
                                        filtered.constructors.insert(con.name, info.clone());
                                    }
                                    // Also check values (class methods listed explicitly)
                                    if let Some(&def_id) = exports.values.get(&con.name) {
                                        filtered.values.insert(con.name, def_id);
                                    }
                                    // A member may be a record FIELD
                                    // (`ReaderOptions(readerTabStop, …)`).
                                    // Field selectors are not exported as
                                    // values — importers synthesize them from
                                    // constructor info (`register_field_selector`)
                                    // — so carry every constructor of this
                                    // type that declares the field, or the
                                    // selector is unbound and stubs at
                                    // runtime.
                                    for (&cname, info) in &exports.constructors {
                                        if info.type_con_name == ident.name
                                            && info
                                                .field_names
                                                .as_ref()
                                                .is_some_and(|fs| fs.contains(&con.name))
                                        {
                                            filtered
                                                .constructors
                                                .entry(cname)
                                                .or_insert_with(|| info.clone());
                                        }
                                    }
                                }
                            }
                        } else {
                            // Type with no constructor list: import M (Foo)
                            // Don't import constructors
                        }
                    }
                    ast::Import::Pattern(ident, _) => {
                        // Pattern synonyms are imported as values
                        if let Some(&def_id) = exports.values.get(&ident.name) {
                            filtered.values.insert(ident.name, def_id);
                        }
                        // Also check constructors (pattern synonyms may be registered there)
                        if let Some(info) = exports.constructors.get(&ident.name) {
                            filtered.constructors.insert(ident.name, info.clone());
                        }
                    }
                }
            }
            filtered
        }
        Some(ast::ImportSpec::Hiding(items)) => {
            let mut filtered = exports.clone();
            for item in items {
                match item {
                    ast::Import::Var(ident, _) => {
                        filtered.values.remove(&ident.name);
                    }
                    ast::Import::Type(ident, cons, _) => {
                        filtered.types.remove(&ident.name);
                        match cons {
                            // `hiding (T)`: a capitalized name hides the type
                            // AND a data constructor of that name. Pandoc's
                            // `import Text.DocLayout hiding (Text, Empty)`
                            // relies on it so blaze's `Empty`/`Text`
                            // constructors are the ones in scope.
                            None => {
                                filtered.constructors.remove(&ident.name);
                            }
                            // `hiding (T(..))` (the parser's empty list): every
                            // constructor of `T`.
                            // `hiding (T(..))` hides `T`'s field selectors
                            // too: `import Data.Monoid hiding (First(..))`
                            // next to `Data.Semigroup` left Monoid's
                            // `getFirst` in scope.
                            Some(constructors) if constructors.is_empty() => {
                                let fields: Vec<Symbol> = filtered
                                    .constructors
                                    .values()
                                    .filter(|info| info.type_con_name == ident.name)
                                    .flat_map(|info| info.field_names.iter().flatten().copied())
                                    .collect();
                                for field in fields {
                                    filtered.values.remove(&field);
                                }
                                filtered
                                    .constructors
                                    .retain(|_, info| info.type_con_name != ident.name);
                            }
                            Some(constructors) => {
                                for con in constructors {
                                    filtered.constructors.remove(&con.name);
                                    // A listed member may be a field.
                                    filtered.values.remove(&con.name);
                                }
                            }
                        }
                    }
                    ast::Import::Pattern(ident, _) => {
                        // Pattern synonyms are removed as values/constructors
                        filtered.values.remove(&ident.name);
                        filtered.constructors.remove(&ident.name);
                    }
                }
            }
            filtered
        }
    }
}

/// Register imported names in the lowering context.
///
/// Registers both the qualified names (Module.name) and, for non-qualified imports,
/// the unqualified names.
pub fn register_imported_names(
    ctx: &mut LowerContext,
    import: &ast::ImportDecl,
    exports: &ModuleExports,
) {
    let module_name = import
        .module
        .parts
        .iter()
        .map(|s| s.as_str())
        .collect::<Vec<_>>()
        .join(".");

    // Determine the qualifier to use for qualified access
    let qualifier = if let Some(alias) = &import.alias {
        alias
            .parts
            .iter()
            .map(|s| s.as_str())
            .collect::<Vec<_>>()
            .join(".")
    } else {
        module_name.clone()
    };

    // Names that are explicitly imported class methods (via `Class(..)` or by
    // name). A class method is a real definition and MUST shadow a same-named
    // hardcoded builtin — e.g. `import Text.Pandoc.Class (PandocMonad(..))`
    // brings `lookupEnv :: PandocMonad m => Text -> m (Maybe Text)`, which must
    // win over the always-in-scope `System.Environment.lookupEnv` builtin.
    // Without this, the builtin's `IO`-typed scheme leaks into the class method's
    // use sites (e.g. `readFileFromTexinputs` in Text.Pandoc.Readers.LaTeX).
    let imported_methods: rustc_hash::FxHashSet<Symbol> =
        exports.class_methods.values().flatten().copied().collect();

    // The library modules bundled with the compiler (compiled from source in
    // whole-program builds) define what the builtins only stub: their names —
    // `Endo`, `appEndo`, `getAll` — must win over the always-in-scope
    // builtins, or `Endo (+ 1)` built the stub, which has no `<>` (#60).
    // The stm and ST libraries' modules likewise define `atomically`,
    // `runST`, `newSTRef` and the rest, which the builtins only stub.
    let from_bundled_library = matches!(
        module_name.as_str(),
        "Data.Monoid" | "Data.Semigroup" | "Data.Semigroup.Internal"
    ) || module_name == "Control.Concurrent.STM"
        || module_name.starts_with("Control.Concurrent.STM.")
        || module_name == "Control.Monad.STM"
        || module_name.starts_with("Control.Monad.STM.")
        || module_name == "Control.Monad.ST"
        || module_name.starts_with("Control.Monad.ST.")
        || module_name == "Data.STRef"
        // ReadP's `many`, `get`, `optional`, `count` … are its own: the
        // builtins of those names (Alternative's `many`, MonadState's `get`)
        // are not Prelude names, and `many (satisfy isDigit)` ran the
        // builtin `many` on a ReadP.
        || module_name.starts_with("Text.ParserCombinators.")
        // The array library's `(!)`, `elems`, `index`, `range` … are its
        // own; the builtin table's array names were stubs.
        || matches!(
            module_name.as_str(),
            "Data.Ix"
                | "GHC.Ix"
                | "Data.List.NonEmpty"
                | "Data.Foldable1"
                | "Data.Array"
                | "Data.Array.IArray"
                | "Data.Array.Unboxed"
                | "Data.Array.Base"
                | "GHC.Arr"
        )
        // GHC.Generics' representation types and classes (BHC-BRIEF-0010)
        // are its own; the builtin table's were placeholders.
        || module_name == "GHC.Generics"
        // Functions the container and string tables lack or have as stubs.
        || crate::library_companions::is_library_companion(&module_name)
        // Type.Reflection's `TypeRep` is its own type-indexed one; the
        // builtin `TypeRep` (Data.Typeable's) is another type.
        || module_name.starts_with("Type.Reflection")
        // Data.Void's `absurd` was a stub in the builtin table.
        || module_name == "Data.Void"
        // liftM2.., liftA3 and mfilter, stubs in the builtin tables.
        || module_name == "Control.Monad.Lift"
        // toIntegralSized, which the Data.Bits table lacks.
        || module_name == "Data.Bits.Sized"
        || module_name == "GHC.IORef.Atomic"
        // readPrec, a stub in the GHC.Read and Text.Read tables.
        || module_name == "GHC.Read.Prec"
        // Data.Data's representations, Data.Proxy's `Proxy`.
        || module_name == "Data.Data.Rep"
        // Data.Typeable's `TypeRep`, `typeOf` and `typeRep`.
        || module_name == "Data.Typeable.Rep"
        // IsList, a stub class in the GHC.Exts table.
        || module_name == "GHC.IsList"
        // The foreign-pointer modules: stubs in the builtin tables.
        || module_name == "GHC.ForeignPtr"
        || module_name.starts_with("Foreign.ForeignPtr")
        || module_name == "Data.Proxy"
        // The C types are newtypes with numeric instances there.
        || module_name == "Foreign.C.Types"
        || module_name == "System.Posix.Types"
        || module_name == "Data.ByteString.Internal.Create"
        || module_name == "Control.Concurrent.Capabilities"
        || module_name == "Data.Tree"
        || module_name == "Data.Functor.Classes"
        // The classes; the builtin tables had names only.
        || module_name == "Control.Category"
        || module_name == "Control.Arrow";
    let is_builtin_def =
        |def: DefId| bhc_index::Idx::index(def) < crate::context::BUILTIN_DEF_LIMIT;

    // Register values
    for (&name, &def_id) in &exports.values {
        // Data.Monoid / Data.Semigroup re-export the builtin Semigroup and
        // Monoid classes' methods. They are the Prelude's: as the module's
        // own imported names they were not class methods, and parsec's
        // `Semigroup.sconcat` reached codegen unimplemented (`-c` builds read
        // these modules from the library package).
        let def_id = if matches!(
            module_name.as_str(),
            "Data.Monoid" | "Data.Semigroup" | "Data.Semigroup.Internal"
        ) && matches!(
            name.as_str(),
            "<>" | "sconcat" | "stimes" | "mempty" | "mappend" | "mconcat"
        ) {
            ctx.lookup_value(name).unwrap_or(def_id)
        } else {
            def_id
        };
        // Register qualified name: Module.name -> name
        let qualified = Symbol::intern(&format!("{}.{}", qualifier, name.as_str()));
        ctx.register_qualified_name(qualified, name);
        // Also bind the qualified name directly so that resolve_qualified_var
        // finds it via lookup_value(aliased_name) without going through the
        // qualified_names indirection (which maps to the unqualified name and
        // might find a different DefId — e.g., a Prelude builtin).
        ctx.bind_value(qualified, def_id);

        // For non-qualified imports, also bind the unqualified name. Bind when
        // nothing is bound yet, OR when this is an imported class method (which
        // must shadow a same-named builtin).
        let leaked = ctx.qualified_leak_names.contains(&name);
        // A genuine definition whose name is also a codegen BUILTIN must win
        // over that always-in-scope builtin, as it does in Haskell, where the
        // builtin would only be in scope through its own import. The interface
        // loader marks such a definition by giving it a module-qualified Core
        // name. Without this, `import Text.Parsec (try)` left bare `try` as
        // `Control.Exception.try`, and every backtracking parser in pandoc ran
        // its argument as an IO action. A Prelude name in scope is left alone:
        // using an imported one bare would be ambiguous in Haskell anyway; one
        // the module hides from the Prelude (os-string's `import Prelude
        // hiding (null)` with `null` from its short-string module) is the
        // import's.
        let shadows_builtin = ctx.lookup_value(name).is_some_and(|existing| {
            bhc_index::Idx::index(existing) < crate::context::BUILTIN_DEF_LIMIT
        }) && ctx.defs.get(&def_id).is_some_and(|info| {
            (info.name != name && info.name.as_str().ends_with(name.as_str()))
                    // Nor does it lose to a builtin only typeck knows by name:
                    // parsec's `optional` was typed as Control.Applicative's.
                    || (bhc_types::io_closure_mode()
                        && info.kind != DefKind::StubValue
                        && info.type_scheme.is_some()
                        && !is_builtin_def(def_id))
        }) && !(crate::lower::is_prelude_export(name.as_str())
            && ctx.prelude_in_scope(name));
        // A name the import lists explicitly is the import's, not a same-named
        // builtin's — unless it is a Prelude name, which would be ambiguous in
        // Haskell. `import Text.Pandoc.Class (PandocMonad, lookupEnv)` re-exports
        // the class method, and the builtin System.Environment.lookupEnv kept
        // the name. Closure IO model only for now (spec/BHC-BRIEF-0005).
        let explicitly_listed = bhc_types::io_closure_mode()
            && matches!(&import.spec, Some(ast::ImportSpec::Only(items))
            if items.iter().any(|i| match i {
                ast::Import::Var(id, _) => id.name == name,
                // `PandocMonad(lookupEnv)`: a listed class method.
                ast::Import::Type(_, Some(children), _) => {
                    children.iter().any(|c| c.name == name)
                }
                _ => false,
            }))
            && ctx.lookup_value(name).is_some_and(|existing| {
                bhc_index::Idx::index(existing) < crate::context::BUILTIN_DEF_LIMIT
            })
            && !(crate::lower::is_prelude_export(name.as_str()) && ctx.prelude_in_scope(name));
        // A stub too (a builtin module's table entry with no implementation,
        // `import Control.Monad (liftM3)`): the bundled definition is the
        // real one. Left bound to the stub, `liftM3` type-checked as anything
        // and `print` of its result showed an address.
        let bundled_over_builtin = from_bundled_library
            && ctx.lookup_value(name).is_some_and(|existing| {
                (is_builtin_def(existing) || ctx.is_stub(existing)) && existing != def_id
            });
        if !import.qualified
            && (ctx.lookup_value(name).is_none()
                || imported_methods.contains(&name)
                || leaked
                || shadows_builtin
                || explicitly_listed
                || bundled_over_builtin)
        {
            ctx.bind_value(name, def_id);
            // A name held only by a qualified import's alias-backing stub is
            // now genuinely in scope; it must not be taken back again.
            ctx.qualified_leak_names.remove(&name);
        }
    }

    // Register types
    for (&name, &def_id) in &exports.types {
        let qualified = Symbol::intern(&format!("{}.{}", qualifier, name.as_str()));
        ctx.register_qualified_name(qualified, name);
        ctx.bind_type(qualified, def_id);

        // Type.Reflection's type-indexed `TypeRep` is not the builtin
        // `TypeRep` (Data.Typeable's), so it must win; the other bundled
        // modules keep the builtin types they have always resolved to.
        let bundled_over_builtin = module_name.starts_with("Type.Reflection")
            && ctx
                .lookup_type(name)
                .is_some_and(|existing| is_builtin_def(existing) && existing != def_id);
        // A placeholder for an external package's type (`define_stubs`)
        // never keeps a real import's name.
        let over_stub = ctx
            .lookup_type(name)
            .is_some_and(|existing| ctx.is_stub(existing));
        if !import.qualified
            && (ctx.lookup_type(name).is_none() || bundled_over_builtin || over_stub)
        {
            ctx.bind_type(name, def_id);
        }
    }

    // Register constructors
    for (&name, info) in &exports.constructors {
        let qualified = Symbol::intern(&format!("{}.{}", qualifier, name.as_str()));
        ctx.register_qualified_name(qualified, name);
        ctx.bind_constructor(qualified, info.def_id);

        let bundled_over_builtin = from_bundled_library
            && ctx
                .lookup_constructor(name)
                .is_some_and(|existing| is_builtin_def(existing) && existing != info.def_id);
        // Nor a placeholder constructor a real one's: X11's stub `Full`
        // shadowed unordered-containers' `HashMap`'s `Full`, typing its
        // matches and applications as the stub's.
        let over_stub = ctx
            .lookup_constructor(name)
            .is_some_and(|existing| ctx.is_stub(existing));
        if !import.qualified
            && (ctx.lookup_constructor(name).is_none() || bundled_over_builtin || over_stub)
        {
            ctx.bind_constructor(name, info.def_id);
        }
    }
}

/// Check if source needs CPP preprocessing by scanning for `{-# LANGUAGE CPP #-}`.
fn needs_cpp(source: &str) -> bool {
    for line in source.lines().take(50) {
        let trimmed = line.trim();
        if trimmed.starts_with("{-#") && trimmed.contains("LANGUAGE") && trimmed.contains("CPP") {
            return true;
        }
        // Stop scanning after module declaration
        if trimmed.starts_with("module ") {
            break;
        }
    }
    false
}

/// Minimal CPP preprocessor for imported modules.
///
/// Handles `#if`/`#ifdef`/`#ifndef`/`#else`/`#elif`/`#endif`/`#define`/`#undef`.
/// Unrecognized `#` directives (like `#include`) are replaced with blank lines.
/// All undefined macros evaluate to false/0.
///
/// This is intentionally minimal — the driver's full CPP preprocessor handles
/// the primary compilation unit. This just needs to be good enough to parse
/// imported modules that use CPP for platform guards.
fn preprocess_cpp(source: &str) -> String {
    let mut output = String::with_capacity(source.len());
    let mut defines: FxHashSet<String> = FxHashSet::default();
    // Pre-define some common macros
    defines.insert("__GLASGOW_HASKELL__".to_string());
    // As the driver's preprocessor defines it (`cpp::default_cpp_config`).
    if bhc_types::io_closure_mode() {
        defines.insert("__BHC_IO_CLOSURE__".to_string());
    }

    // Stack of (active, seen_true_branch) for nested #if
    let mut condition_stack: Vec<(bool, bool)> = Vec::new();

    fn is_active(stack: &[(bool, bool)]) -> bool {
        stack.iter().all(|(active, _)| *active)
    }

    for line in source.lines() {
        let trimmed = line.trim();

        if trimmed.starts_with('#') {
            let directive = trimmed.trim_start_matches('#').trim();

            if let Some(rest) = directive.strip_prefix("ifdef ") {
                let macro_name = rest.trim();
                let macro_name = strip_cpp_line_comment(macro_name);
                let defined = defines.contains(macro_name);
                let parent_active = is_active(&condition_stack);
                let active = parent_active && defined;
                condition_stack.push((active, active));
                output.push('\n');
            } else if let Some(rest) = directive.strip_prefix("ifndef ") {
                let macro_name = rest.trim();
                let macro_name = strip_cpp_line_comment(macro_name);
                let defined = defines.contains(macro_name);
                let parent_active = is_active(&condition_stack);
                let active = parent_active && !defined;
                condition_stack.push((active, active));
                output.push('\n');
            } else if let Some(rest) = directive.strip_prefix("if ") {
                // Simplified: treat #if as false unless it references a defined macro
                let expr = rest.trim();
                let parent_active = is_active(&condition_stack);
                let value = eval_simple_cpp_expr(expr, &defines);
                let active = parent_active && value;
                condition_stack.push((active, active));
                output.push('\n');
            } else if let Some(elif_rest) = directive.strip_prefix("elif ") {
                let parent_active = if condition_stack.len() > 1 {
                    condition_stack[..condition_stack.len() - 1]
                        .iter()
                        .all(|(a, _)| *a)
                } else {
                    true
                };
                if let Some(last) = condition_stack.last_mut() {
                    if last.1 {
                        // Already found a true branch, skip this
                        last.0 = false;
                    } else {
                        let expr = elif_rest.trim();
                        let value = eval_simple_cpp_expr(expr, &defines);
                        let active = parent_active && value;
                        last.0 = active;
                        if active {
                            last.1 = true;
                        }
                    }
                }
                output.push('\n');
            } else if directive == "else"
                || directive.starts_with("else ")
                || directive.starts_with("else/")
            {
                let parent_active = if condition_stack.len() > 1 {
                    condition_stack[..condition_stack.len() - 1]
                        .iter()
                        .all(|(a, _)| *a)
                } else {
                    true
                };
                if let Some(last) = condition_stack.last_mut() {
                    if last.1 {
                        // Already found a true branch
                        last.0 = false;
                    } else {
                        last.0 = parent_active;
                        last.1 = true;
                    }
                }
                output.push('\n');
            } else if directive == "endif"
                || directive.starts_with("endif ")
                || directive.starts_with("endif/")
            {
                condition_stack.pop();
                output.push('\n');
            } else if directive.starts_with("define ") && is_active(&condition_stack) {
                let rest = directive["define ".len()..].trim();
                if let Some(name) = rest.split_whitespace().next() {
                    defines.insert(name.to_string());
                }
                output.push('\n');
            } else if directive.starts_with("undef ") && is_active(&condition_stack) {
                let name = directive["undef ".len()..].trim();
                let name = strip_cpp_line_comment(name);
                defines.remove(name);
                output.push('\n');
            } else {
                // #include, #warning, #error, etc. — skip
                output.push('\n');
            }
        } else if is_active(&condition_stack) {
            output.push_str(line);
            output.push('\n');
        } else {
            // Inactive branch — emit blank line to preserve line numbers
            output.push('\n');
        }
    }

    output
}

/// Strip trailing C-style line comment from a CPP macro name.
fn strip_cpp_line_comment(s: &str) -> &str {
    if let Some(idx) = s.find("//") {
        s[..idx].trim()
    } else if let Some(idx) = s.find("/*") {
        s[..idx].trim()
    } else {
        s.trim()
    }
}

/// Evaluate a simple CPP `#if` expression.
/// Handles: `defined(X)`, `defined X`, `!defined(X)`, integer literals,
/// `X >= Y` comparisons, `&&`, `||`. Very simplified.
fn eval_simple_cpp_expr(expr: &str, defines: &FxHashSet<String>) -> bool {
    let expr = expr.trim();

    // Handle negation
    if let Some(rest) = expr.strip_prefix('!') {
        return !eval_simple_cpp_expr(rest.trim(), defines);
    }

    // Handle parenthesized expression
    if expr.starts_with('(') {
        if let Some(end) = find_matching_paren(expr) {
            let inner = &expr[1..end];
            if end + 1 >= expr.len() {
                return eval_simple_cpp_expr(inner, defines);
            }
        }
    }

    // Handle defined(X) or defined X
    if let Some(rest) = expr.strip_prefix("defined") {
        let rest = rest.trim();
        let name = if rest.starts_with('(') {
            rest.trim_start_matches('(').trim_end_matches(')').trim()
        } else {
            rest.split_whitespace().next().unwrap_or("")
        };
        return defines.contains(name);
    }

    // Handle && (logical AND)
    if let Some(idx) = expr.find("&&") {
        let left = &expr[..idx];
        let right = &expr[idx + 2..];
        return eval_simple_cpp_expr(left, defines) && eval_simple_cpp_expr(right, defines);
    }

    // Handle || (logical OR)
    if let Some(idx) = expr.find("||") {
        let left = &expr[..idx];
        let right = &expr[idx + 2..];
        return eval_simple_cpp_expr(left, defines) || eval_simple_cpp_expr(right, defines);
    }

    // Handle integer comparisons (>=, <=, >, <, ==, !=)
    // For simplicity, just check if expr is a non-zero integer
    if let Ok(n) = expr.parse::<i64>() {
        return n != 0;
    }

    // Handle __GLASGOW_HASKELL__ >= NNN patterns
    if expr.contains(">=") || expr.contains("<=") || expr.contains("==") || expr.contains("!=") {
        // For GHC version checks, assume we're a modern GHC (9.x = 908)
        // This is a simplification but works for most real-world CPP guards
        if expr.contains("__GLASGOW_HASKELL__") {
            // Pretend GHC 9.8 (908)
            let expr = expr.replace("__GLASGOW_HASKELL__", "908");
            return eval_comparison(&expr);
        }
        return false;
    }

    // Treat unknown identifiers as false (0)
    false
}

/// Evaluate a simple numeric comparison expression.
fn eval_comparison(expr: &str) -> bool {
    if let Some(idx) = expr.find(">=") {
        let left: i64 = expr[..idx].trim().parse().unwrap_or(0);
        let right: i64 = expr[idx + 2..].trim().parse().unwrap_or(0);
        left >= right
    } else if let Some(idx) = expr.find("<=") {
        let left: i64 = expr[..idx].trim().parse().unwrap_or(0);
        let right: i64 = expr[idx + 2..].trim().parse().unwrap_or(0);
        left <= right
    } else if let Some(idx) = expr.find("==") {
        let left: i64 = expr[..idx].trim().parse().unwrap_or(0);
        let right: i64 = expr[idx + 2..].trim().parse().unwrap_or(0);
        left == right
    } else if let Some(idx) = expr.find("!=") {
        let left: i64 = expr[..idx].trim().parse().unwrap_or(0);
        let right: i64 = expr[idx + 2..].trim().parse().unwrap_or(0);
        left != right
    } else if let Some(idx) = expr.find('>') {
        let left: i64 = expr[..idx].trim().parse().unwrap_or(0);
        let right: i64 = expr[idx + 1..].trim().parse().unwrap_or(0);
        left > right
    } else if let Some(idx) = expr.find('<') {
        let left: i64 = expr[..idx].trim().parse().unwrap_or(0);
        let right: i64 = expr[idx + 1..].trim().parse().unwrap_or(0);
        left < right
    } else {
        false
    }
}

/// Find the matching closing parenthesis.
fn find_matching_paren(s: &str) -> Option<usize> {
    let mut depth = 0;
    for (i, c) in s.char_indices() {
        match c {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    return Some(i);
                }
            }
            _ => {}
        }
    }
    None
}
/// The number of fields of a GADT constructor: the arguments of its
/// signature, under any `forall` and context.
fn gadt_con_arity(ty: &ast::Type) -> usize {
    match ty {
        ast::Type::Forall(_, inner, _)
        | ast::Type::Constrained(_, inner, _)
        | ast::Type::Paren(inner, _) => gadt_con_arity(inner),
        ast::Type::Fun(_, rest, _) => 1 + gadt_con_arity(rest),
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bhc_index::Idx;

    #[test]
    fn test_module_name_to_path() {
        assert_eq!(
            module_name_to_path("XMonad.StackSet"),
            Utf8PathBuf::from("XMonad/StackSet.hs")
        );
        assert_eq!(
            module_name_to_path("Data.Map.Strict"),
            Utf8PathBuf::from("Data/Map/Strict.hs")
        );
        assert_eq!(module_name_to_path("Main"), Utf8PathBuf::from("Main.hs"));
    }

    #[test]
    fn test_module_cache() {
        let mut cache = ModuleCache::new();
        let name = Symbol::intern("Test.Module");

        // Initially empty
        assert!(cache.get(name).is_none());
        assert!(!cache.is_loading(name));

        // Begin loading
        assert!(cache.begin_loading(name));
        assert!(cache.is_loading(name));

        // Can't begin loading again (cycle detection)
        assert!(!cache.begin_loading(name));

        // End loading
        cache.end_loading(name);
        assert!(!cache.is_loading(name));

        // Insert exports
        let exports = ModuleExports::new(name);
        cache.insert(name, exports);
        assert!(cache.get(name).is_some());
    }

    #[test]
    fn test_module_exports_is_empty() {
        let name = Symbol::intern("Test");
        let mut exports = ModuleExports::new(name);
        assert!(exports.is_empty());

        exports.values.insert(Symbol::intern("foo"), DefId::new(0));
        assert!(!exports.is_empty());
    }
}
