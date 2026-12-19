//! Main AST to HIR lowering pass.
//!
//! This module contains the core lowering logic that transforms surface AST
//! into HIR by:
//!
//! 1. Resolving names (identifiers -> `DefIds`)
//! 2. Desugaring syntactic constructs
//! 3. Building HIR nodes

use bhc_ast as ast;
use bhc_hir as hir;
use bhc_intern::{Ident, Symbol};
use bhc_span::Span;
use camino::Utf8PathBuf;
use rustc_hash::FxHashMap;

use crate::context::{DefKind, LowerContext};
use crate::desugar;
use crate::loader::{self, LoadError, ModuleCache};
use crate::resolve::{bind_pattern, collect_module_definitions, resolve_constructor, resolve_var};
use crate::{LowerError, LowerResult};

/// Configuration for the lowering pass.
#[derive(Clone, Debug, Default)]
pub struct LowerConfig {
    /// Whether to include builtins in the context.
    pub include_builtins: bool,
    /// Whether to report warnings for unused bindings.
    pub warn_unused: bool,
    /// Search paths for module imports.
    pub search_paths: Vec<Utf8PathBuf>,
}

/// Lower an AST module to HIR.
///
/// # Arguments
///
/// * `ctx` - The lowering context containing scope and definition information
/// * `module` - The AST module to lower
/// * `config` - Configuration including search paths for module imports
pub fn lower_module(
    ctx: &mut LowerContext,
    module: &ast::Module,
    config: &LowerConfig,
) -> LowerResult<hir::Module> {
    lower_module_with_cache(ctx, module, config, ModuleCache::new())
}

/// Lower an AST module to HIR with a pre-seeded module cache.
///
/// This is used during multi-module compilation: modules compiled earlier
/// have their exports inserted into the cache so that later modules can
/// resolve imports without loading from disk.
pub fn lower_module_with_cache(
    ctx: &mut LowerContext,
    module: &ast::Module,
    config: &LowerConfig,
    cache: ModuleCache,
) -> LowerResult<hir::Module> {
    let mut cache = cache;

    // Expand recognized Template Haskell declaration splices (e.g.
    // `$(makeLenses ''T)`) into real declarations before any resolution pass.
    // Only clones the module when a splice is actually present.
    let expanded_holder;
    let module = if module
        .decls
        .iter()
        .any(|d| matches!(d, ast::Decl::Splice(_, _)))
    {
        let (decls, skipped) = crate::th_expand::expand_th_splices(module.decls.clone());
        for (name, span) in skipped {
            ctx.warnings
                .push(crate::LowerWarning::SpliceSkipped { name, span });
        }
        expanded_holder = ast::Module {
            decls,
            ..module.clone()
        };
        &expanded_holder
    } else {
        module
    };

    // The synonyms this module declares: a qualified use of the same bare
    // name means an imported type (see `ast::Type::QualCon`).
    ctx.current_module_name = module.name.as_ref().map(|n| Symbol::intern(&n.to_string()));
    // Only a synonym for a type of its own name (`type Bundle = M.Bundle
    // Id`) matters: there a qualified `M.Bundle` means the other type.
    ctx.local_type_alias_names = module
        .decls
        .iter()
        .filter_map(|d| match d {
            ast::Decl::TypeAlias(a) if ast_type_head_is(&a.ty, a.name.name) => Some(a.name.name),
            _ => None,
        })
        .collect();

    // Determine if we should inject an implicit Prelude import.
    // Skip if:
    // 1. The module is the Prelude itself
    // 2. The module has {-# LANGUAGE NoImplicitPrelude #-}
    // 3. The module already explicitly imports Prelude
    let module_name_str = module.name.as_ref().map(bhc_ast::ModuleName::to_string);
    let is_prelude_module = module_name_str.as_deref() == Some("Prelude")
        || module_name_str.as_deref() == Some("BHC.Prelude");

    let has_no_implicit_prelude = module.pragmas.iter().any(|p| {
        if let ast::PragmaKind::Language(exts) = &p.kind {
            exts.iter().any(|e| e.as_str() == "NoImplicitPrelude")
        } else {
            false
        }
    });

    let has_overloaded_strings = module.pragmas.iter().any(|p| {
        if let ast::PragmaKind::Language(exts) = &p.kind {
            exts.iter().any(|e| e.as_str() == "OverloadedStrings")
        } else {
            false
        }
    });

    let has_scoped_type_variables = module.pragmas.iter().any(|p| {
        if let ast::PragmaKind::Language(exts) = &p.kind {
            exts.iter().any(|e| e.as_str() == "ScopedTypeVariables")
        } else {
            false
        }
    });

    let has_generalized_newtype_deriving = module.pragmas.iter().any(|p| {
        if let ast::PragmaKind::Language(exts) = &p.kind {
            exts.iter()
                .any(|e| e.as_str() == "GeneralizedNewtypeDeriving")
        } else {
            false
        }
    });

    let has_flexible_instances = module.pragmas.iter().any(|p| {
        if let ast::PragmaKind::Language(exts) = &p.kind {
            exts.iter().any(|e| e.as_str() == "FlexibleInstances")
        } else {
            false
        }
    });

    let has_flexible_contexts = module.pragmas.iter().any(|p| {
        if let ast::PragmaKind::Language(exts) = &p.kind {
            exts.iter().any(|e| e.as_str() == "FlexibleContexts")
        } else {
            false
        }
    });

    let has_gadts = module.pragmas.iter().any(|p| {
        if let ast::PragmaKind::Language(exts) = &p.kind {
            exts.iter().any(|e| e.as_str() == "GADTs")
        } else {
            false
        }
    });

    let has_strict_data = module.pragmas.iter().any(|p| {
        if let ast::PragmaKind::Language(exts) = &p.kind {
            exts.iter().any(|e| e.as_str() == "StrictData")
        } else {
            false
        }
    });

    let has_overloaded_lists = module.pragmas.iter().any(|p| {
        if let ast::PragmaKind::Language(exts) = &p.kind {
            exts.iter().any(|e| e.as_str() == "OverloadedLists")
        } else {
            false
        }
    });

    // Validate LANGUAGE pragmas — warn about unknown or unimplemented extensions
    for pragma in &module.pragmas {
        if let ast::PragmaKind::Language(exts) = &pragma.kind {
            for ext_sym in exts {
                let ext = ast::Extension::from_name(ext_sym.as_str());
                match ext.status() {
                    ast::ExtensionStatus::Supported => {}
                    ast::ExtensionStatus::Unimplemented => {
                        ctx.warnings
                            .push(crate::LowerWarning::UnimplementedExtension {
                                name: ext_sym.as_str().to_string(),
                                span: pragma.span,
                            });
                    }
                    ast::ExtensionStatus::Unknown => {
                        ctx.warnings.push(crate::LowerWarning::UnknownExtension {
                            name: ext_sym.as_str().to_string(),
                            span: pragma.span,
                        });
                    }
                }
            }
        }
    }

    let already_imports_prelude = module.imports.iter().any(|imp| {
        let name = imp
            .module
            .parts
            .iter()
            .map(|s| s.as_str())
            .collect::<Vec<_>>()
            .join(".");
        name == "Prelude"
    });

    let should_inject_prelude =
        !is_prelude_module && !has_no_implicit_prelude && !already_imports_prelude;

    // Build the effective imports list, possibly prepending an implicit Prelude import
    let mut effective_imports = Vec::new();
    if should_inject_prelude {
        effective_imports.push(ast::ImportDecl {
            module: ast::ModuleName {
                parts: vec![Symbol::intern("Prelude")],
                span: Span::default(),
            },
            qualified: false,
            alias: None,
            spec: None,
            span: Span::default(),
        });
    }
    effective_imports.extend(module.imports.iter().cloned());

    // Process imports first to register aliases
    process_imports(ctx, &effective_imports, &config.search_paths, &mut cache);

    // First pass: collect all top-level definitions
    collect_module_definitions(ctx, module);

    // Second pass: lower all declarations
    let mut items = Vec::new();
    for decl in &module.decls {
        let new_items = lower_decl(ctx, decl)?;
        items.extend(new_items);
    }

    // Lower imports
    let imports = module.imports.iter().map(lower_import).collect();

    // Lower exports
    let exports = module
        .exports
        .as_ref()
        .map(|exps| exps.iter().map(lower_export).collect());

    // Check for errors
    if ctx.has_errors() {
        let errors = ctx.take_errors();
        return Err(LowerError::Multiple(errors));
    }

    // Types this module declares and also names qualified, meaning an
    // imported type of the same name: pretty's `newtype Doc = Doc (Ann.Doc ())`.
    let mut shadowed_type_names: Vec<Symbol> = items
        .iter()
        .filter_map(|item| match item {
            hir::Item::Data(d) => Some(d.name),
            hir::Item::Newtype(n) => Some(n.name),
            hir::Item::TypeAlias(a) => Some(a.name),
            _ => None,
        })
        .filter(|name| ctx.qualified_type_names.contains(name))
        .collect();
    shadowed_type_names.sort_unstable_by_key(|s| s.as_str());
    shadowed_type_names.dedup();
    ctx.qualified_type_names.clear();

    Ok(hir::Module {
        name: module.name.as_ref().map_or_else(
            || Symbol::intern("Main"),
            |n| {
                // Combine module name parts into a single symbol
                let full_name = n
                    .parts
                    .iter()
                    .map(|s| s.as_str())
                    .collect::<Vec<_>>()
                    .join(".");
                Symbol::intern(&full_name)
            },
        ),
        exports,
        imports,
        items,
        span: module.span,
        overloaded_strings: has_overloaded_strings,
        scoped_type_variables: has_scoped_type_variables,
        generalized_newtype_deriving: has_generalized_newtype_deriving,
        flexible_instances: has_flexible_instances,
        flexible_contexts: has_flexible_contexts,
        gadts: has_gadts,
        strict_data: has_strict_data,
        overloaded_lists: has_overloaded_lists,
        shadowed_type_names,
        rank_n_contexts: std::mem::take(&mut ctx.rank_n_contexts),
    })
}

/// Process imports and register aliases.
///
/// This function attempts to load modules from the file system first. If a module
/// is not found in the search paths, it falls back to the hardcoded standard
/// library exports.
fn process_imports(
    ctx: &mut LowerContext,
    imports: &[ast::ImportDecl],
    search_paths: &[Utf8PathBuf],
    cache: &mut ModuleCache,
) {
    ctx.bare_bytestring_lazy = ast::bare_bytestring_is_lazy(imports);
    ctx.prelude_imports = imports
        .iter()
        .filter(|i| !i.qualified && i.module.to_string() == "Prelude")
        .map(|i| i.spec.clone())
        .collect();
    for import in imports {
        // Get the full module name
        let module_name = import
            .module
            .parts
            .iter()
            .map(|s| s.as_str())
            .collect::<Vec<_>>()
            .join(".");
        let module_sym = Symbol::intern(&module_name);

        // Determine the alias to use
        let alias = if let Some(alias_name) = &import.alias {
            // Explicit alias: import qualified Data.Map as M
            let alias_str = alias_name
                .parts
                .iter()
                .map(|s| s.as_str())
                .collect::<Vec<_>>()
                .join(".");
            Symbol::intern(&alias_str)
        } else if import.qualified {
            // No explicit alias for qualified import: use full module name
            // import qualified Data.Map means M.lookup is Data.Map.lookup
            module_sym
        } else {
            // Non-qualified import: no alias needed for qualified access
            // but we might still want to track it
            module_sym
        };

        // Register the alias
        ctx.register_import_alias(alias, module_sym);

        // For non-qualified imports, also register the last component as an alias
        // This handles `import Data.Map` allowing both `Data.Map.lookup` and `Map.lookup`
        if !import.qualified && import.module.parts.len() > 1 {
            if let Some(last_part) = import.module.parts.last() {
                let short_alias = Symbol::intern(last_part.as_str());
                ctx.register_import_alias(short_alias, module_sym);
            }
        }

        // Try to load the module from the file system
        match loader::load_module(&module_name, search_paths, cache, ctx) {
            Ok(exports) => {
                for name in loader::missing_imports(&exports, &import.spec) {
                    ctx.warnings.push(crate::LowerWarning::NotExported {
                        module: module_name.clone(),
                        name: name.as_str().to_string(),
                        span: import.span,
                    });
                }
                // Apply import specification (Only/Hiding)
                let filtered = loader::apply_import_spec(&exports, &import.spec);
                // Register the imported names
                loader::register_imported_names(ctx, import, &filtered);
                tracing::debug!(
                    module = %module_name,
                    values = filtered.values.len(),
                    types = filtered.types.len(),
                    constructors = filtered.constructors.len(),
                    "loaded module exports"
                );
            }
            Err(LoadError::ModuleNotFound(_)) => {
                // Module not found in search paths - fall back to standard library
                tracing::debug!(
                    module = %module_name,
                    "module not found in search paths, using standard library fallback"
                );
                let known = register_standard_module_exports(ctx, &module_name, Some(import))
                    || BUILTIN_ONLY_MODULES.contains(&module_name.as_str());
                let qualifier = import.alias.as_ref().map_or_else(
                    || module_name.clone(),
                    |a| {
                        a.parts
                            .iter()
                            .map(|p| p.as_str())
                            .collect::<Vec<_>>()
                            .join(".")
                    },
                );
                ctx.mark_unimplemented_imports(&module_name, &qualifier);
                if !known {
                    ctx.warnings.push(crate::LowerWarning::ModuleNotFound {
                        name: module_name.clone(),
                        span: import.span,
                    });
                }
            }
            Err(LoadError::CircularImport(ref cycle_module)) => {
                // Log circular import but don't fail - allow compilation to continue
                tracing::warn!(
                    module = %module_name,
                    cycle = %cycle_module,
                    "circular import detected"
                );
                // Still register standard exports as fallback
                register_standard_module_exports(ctx, &module_name, Some(import));
            }
            Err(e) => {
                // Other errors (IO, parse) - log and fall back
                tracing::warn!(
                    module = %module_name,
                    error = %e,
                    "failed to load module, using standard library fallback"
                );
                register_standard_module_exports(ctx, &module_name, Some(import));
            }
        }
    }
}

/// Modules whose exports are all builtins, so they have no export table in
/// `register_standard_module_exports` but importing them is not an error.
// `GHC.Types` exports the builtin types themselves (`Int`, `Char`, `Bool`,
// `IO`, …) and, through its companion, `SPEC`; importing it was "could not
// find module" (vector-stream's `import GHC.Types (SPEC (..))`).
const BUILTIN_ONLY_MODULES: &[&str] = &["Data.Kind", "GHC.Types"];

/// What `Prelude` exports, as far as bhc models it. An unqualified import
/// never displaces one of these builtins (see `is_prelude_export`).
pub(crate) const PRELUDE_EXPORTS: &[&str] = &[
    // Numeric
    "+",
    "-",
    "*",
    "negate",
    "abs",
    "signum",
    "fromInteger",
    "fromIntegral",
    "div",
    "mod",
    "even",
    "odd",
    "sum",
    "product",
    // Comparison
    "==",
    "/=",
    "<",
    "<=",
    ">",
    ">=",
    "compare",
    "min",
    "max",
    // Boolean
    "&&",
    "||",
    "not",
    "otherwise",
    // List operations
    "map",
    "filter",
    "head",
    "tail",
    "last",
    "init",
    "null",
    "length",
    "reverse",
    "foldl",
    "foldl'",
    "foldr",
    "concat",
    "concatMap",
    "zip",
    "zipWith",
    "unzip",
    "take",
    "drop",
    "splitAt",
    "takeWhile",
    "dropWhile",
    "span",
    "break",
    "elem",
    "notElem",
    "lookup",
    "replicate",
    "iterate",
    "repeat",
    "cycle",
    "any",
    "all",
    "and",
    "or",
    "lines",
    "unlines",
    "words",
    "unwords",
    "++",
    // Tuple
    "fst",
    "snd",
    "curry",
    "uncurry",
    "swap",
    // Function
    "id",
    "const",
    "flip",
    "$",
    "$!",
    ".",
    "seq",
    "error",
    "undefined",
    // Maybe
    "maybe",
    "fromMaybe",
    "isJust",
    "isNothing",
    // Either
    "either",
    // IO
    "putStrLn",
    "putStr",
    "print",
    "getLine",
    "readLn",
    ">>",
    ">>=",
    "return",
    // Show
    "show",
    "showString",
    "showChar",
    "showParen",
    // Enum
    "enumFromTo",
    "succ",
    "pred",
    "toEnum",
    "fromEnum",
    // Integral
    "gcd",
    "lcm",
    "quot",
    "rem",
    "quotRem",
    "divMod",
    "subtract",
    "realToFrac",
    // List extras
    "maximum",
    "minimum",
    "scanl",
    "scanr",
    "scanl1",
    "scanr1",
    "zip3",
    "zipWith3",
    "unzip3",
    // Function
    "until",
    "asTypeOf",
    // IO
    "getChar",
    "getContents",
    "readFile",
    "writeFile",
    "appendFile",
    "interact",
    // Read/lex
    "lex",
    "read",
    "reads",
    "readParen",
    // MonadFail
    "fail",
    // Error
    "userError",
    "ioError",
];

/// Whether `name` is exported by Haskell's `Prelude`: bhc's own list plus the
/// class methods and combinators it models elsewhere.
pub(crate) fn is_prelude_export(name: &str) -> bool {
    const MORE: &[&str] = &[
        "fmap",
        "<$>",
        "<$",
        "<*>",
        "pure",
        "*>",
        "<*",
        "mapM",
        "mapM_",
        "sequence",
        "sequence_",
        "=<<",
        "<>",
        "mempty",
        "mappend",
        "mconcat",
        "traverse",
        "sequenceA",
        "foldMap",
        "foldl1",
        "foldr1",
        "!!",
        "^",
        "^^",
        "**",
        "sqrt",
        "exp",
        "log",
        "sin",
        "cos",
        "tan",
        "pi",
        "truncate",
        "round",
        "ceiling",
        "floor",
        "toInteger",
        "fromRational",
        "toRational",
        "minBound",
        "maxBound",
        "showsPrec",
        "showList",
        "readsPrec",
        "readIO",
        "shows",
        "words",
        "unwords",
    ];
    PRELUDE_EXPORTS.contains(&name) || MORE.contains(&name)
}

/// Register standard module exports.
///
/// This is a temporary solution until we have proper module loading.
/// It registers common functions from well-known modules.
/// When `import_decl` is provided, qualified names are also registered under the
/// import alias (e.g., `T.pack` for `import qualified Data.Text as T`).
///
/// Returns whether bhc knows the module, i.e. it has an export table here.
/// Exports of a module bhc otherwise stubs that codegen implements by name
/// (`Numeric.showFFloat`, …): they are values, not stubs, so using one
/// neither warns nor aborts.
fn is_implemented_module_export(module_name: &str, export: &str) -> bool {
    (module_name == "Numeric"
        && matches!(
            export,
            "showFFloat"
                | "showEFloat"
                | "showGFloat"
                | "showHex"
                | "showOct"
                | "readHex"
                | "readOct"
                | "readDec"
        ))
        || (module_name == "Data.Time.Clock.POSIX" && export == "getPOSIXTime")
        || (module_name == "System.CPUTime" && matches!(export, "getCPUTime" | "cpuTimePrecision"))
        || (module_name == "GHC.Float"
            && matches!(
                export,
                "castWord64ToDouble"
                    | "castDoubleToWord64"
                    | "castWord32ToFloat"
                    | "castFloatToWord32"
            ))
}

/// The builtin a name of a module bhc provides stands for, when it is
/// another builtin under a different name: `Data.ByteString.Unsafe`'s
/// unchecked operations are the checked ones, and
/// `accursedUnutterablePerformIO` is `unsafePerformIO`. Used where the module
/// is imported and where another module re-exports the name (the driver's
/// interface loading).
#[must_use]
pub fn builtin_export_alias(module: &str, export: &str) -> Option<&'static str> {
    Some(match (module, export) {
        ("Data.ByteString.Internal", "accursedUnutterablePerformIO" | "unsafeDupablePerformIO") => {
            "unsafePerformIO"
        }
        // `chr` without its range check; the same for every valid code point
        // (vector-stream's enumeration of Char).
        ("GHC.Base" | "GHC.Char", "unsafeChr") => "chr",
        // Distinct ascending input builds the same container as `fromList`.
        ("Data.Set" | "Data.Set.Internal", "fromDistinctAscList" | "fromAscList") => {
            "Data.Set.fromList"
        }
        ("Data.Map" | "Data.Map.Strict" | "Data.Map.Lazy", "fromDistinctAscList") => {
            "Data.Map.fromList"
        }
        ("Data.IntMap" | "Data.IntMap.Strict", "fromDistinctAscList" | "fromAscList") => {
            "Data.IntMap.fromList"
        }
        ("Data.IntSet", "fromDistinctAscList" | "fromAscList") => "Data.IntSet.fromList",
        // An IntSet/IntMap lists in ascending order.
        ("Data.IntSet", "toAscList") => "Data.IntSet.toList",
        ("Data.IntMap" | "Data.IntMap.Strict", "toAscList") => "Data.IntMap.toList",
        // The strict folds give the lazy ones' results (strictness only
        // forces the accumulator earlier). hashable folds Map, IntMap, Set.
        ("Data.Map" | "Data.Map.Strict" | "Data.Map.Lazy", "foldlWithKey'") => {
            "Data.Map.foldlWithKey"
        }
        ("Data.IntMap" | "Data.IntMap.Strict", "foldlWithKey'") => "Data.IntMap.foldlWithKey",
        ("Data.Set" | "Data.Set.Internal", "foldl'") => "Data.Set.foldl",
        ("Data.ByteString.Lazy", "foldrChunks") => "Data.ByteString.Lazy.Internal.foldrChunks",
        ("Data.ByteString.Lazy", "foldlChunks") => "Data.ByteString.Lazy.Internal.foldlChunks",
        ("Data.ByteString.Lazy.Internal", "fromChunks") => "Data.ByteString.Lazy.fromChunks",
        ("Data.ByteString.Lazy.Internal", "toChunks") => "Data.ByteString.Lazy.toChunks",
        ("Data.ByteString.Unsafe", "unsafeTake") => "Data.ByteString.take",
        ("Data.ByteString.Unsafe", "unsafeDrop") => "Data.ByteString.drop",
        ("Data.ByteString.Unsafe", "unsafeIndex") => "Data.ByteString.index",
        ("Data.ByteString.Unsafe", "unsafeHead") => "Data.ByteString.head",
        ("Data.ByteString.Unsafe", "unsafeTail") => "Data.ByteString.tail",
        // Binary mode only changes newline translation, which bhc's handles
        // (POSIX) never do.
        ("System.IO", "openBinaryFile") => "openFile",
        ("System.IO", "withBinaryFile") => "withFile",
        ("Data.ByteString.Unsafe", "unsafeLast") => "Data.ByteString.last",
        ("Data.ByteString.Unsafe", "unsafeInit") => "Data.ByteString.init",
        _ => return None,
    })
}

fn register_standard_module_exports(
    ctx: &mut LowerContext,
    module_name: &str,
    import_decl: Option<&ast::ImportDecl>,
) -> bool {
    let exports: &[&str] = match module_name {
        "Prelude" => PRELUDE_EXPORTS,
        "Data.Map"
        | "Data.Map.Strict"
        | "Data.Map.Lazy"
        | "Data.Map.Strict.Internal"
        | "Data.Map.Internal" => &[
            "split",
            "insertWithKey",
            "insertLookupWithKey",
            "adjustWithKey",
            "updateLookupWithKey",
            "mapKeysWith",
            "mapAccum",
            "mapAccumWithKey",
            "lookupIndex",
            "findIndex",
            "take",
            "drop",
            "splitAt",
            "deleteAt",
            "fromSet",
            "fromListWithKey",
            "partitionWithKey",
            "mapEither",
            "spanAntitone",
            "takeWhileAntitone",
            "dropWhileAntitone",
            "fromDistinctAscList",
            "Map",
            "fromAscList",
            "foldMapWithKey",
            "empty",
            "singleton",
            "insert",
            "insertWith",
            "delete",
            "lookup",
            "member",
            "notMember",
            "null",
            "size",
            "union",
            "unionWith",
            "unionWithKey",
            "unions",
            "intersection",
            "intersectionWith",
            "difference",
            "differenceWith",
            "map",
            "mapWithKey",
            "mapKeys",
            "filter",
            "filterWithKey",
            "foldr",
            "foldl",
            "foldrWithKey",
            "foldlWithKey",
            "keys",
            "elems",
            "assocs",
            "toList",
            "fromList",
            "fromListWith",
            "toAscList",
            "toDescList",
            "findWithDefault",
            "splitLookup",
            "maxView",
            "minView",
            "maxViewWithKey",
            "minViewWithKey",
            "adjust",
            "update",
            "alter",
            "keysSet",
            "isSubmapOf",
            "!",
            "foldlWithKey'",
            // Written over the builtins above by hir-to-core
            // (`bhc_hir_to_core::list_library::lower_map_library_fn`).
            "lookupMin",
            "lookupMax",
            "findMin",
            "findMax",
            "deleteMin",
            "deleteMax",
            "partition",
            "foldr'",
            "elemAt",
            "restrictKeys",
            "withoutKeys",
            "unionsWith",
            "lookupLT",
            "lookupGT",
            "lookupLE",
            "lookupGE",
        ],
        "Data.Set" | "Data.Set.Internal" => &[
            "split",
            "splitMember",
            "minView",
            "maxView",
            "elemAt",
            "findIndex",
            "lookupIndex",
            "take",
            "drop",
            "splitAt",
            "deleteAt",
            "lookupLT",
            "lookupGT",
            "lookupLE",
            "lookupGE",
            "disjoint",
            "cartesianProduct",
            "mapMonotonic",
            "takeWhileAntitone",
            "dropWhileAntitone",
            "spanAntitone",
            "fromDistinctAscList",
            "fromAscList",
            "Set",
            "empty",
            "singleton",
            "insert",
            "delete",
            "member",
            "notMember",
            "null",
            "size",
            "union",
            "unions",
            "intersection",
            "difference",
            "isSubsetOf",
            "isProperSubsetOf",
            "map",
            "filter",
            "partition",
            "foldr",
            "foldl",
            "toList",
            "fromList",
            "toAscList",
            "toDescList",
            "elems",
            "findMin",
            "findMax",
            "lookupMin",
            "lookupMax",
            "deleteMin",
            "deleteMax",
            "foldl'",
        ],
        "Data.IntMap" | "Data.IntMap.Strict" => &[
            "fromListWith",
            "alter",
            "foldrWithKey",
            "unions",
            "notMember",
            "filterWithKey",
            "mapMaybe",
            "mapMaybeWithKey",
            "toDescList",
            "intersectionWith",
            "unionWithKey",
            "differenceWith",
            "insertWithKey",
            "insertLookupWithKey",
            "adjustWithKey",
            "updateLookupWithKey",
            "lookupMin",
            "lookupMax",
            "findMin",
            "findMax",
            "deleteMin",
            "deleteMax",
            "minView",
            "maxView",
            "minViewWithKey",
            "maxViewWithKey",
            "partition",
            "lookupLT",
            "lookupGT",
            "lookupLE",
            "lookupGE",
            "split",
            "splitLookup",
            "partitionWithKey",
            "mapEither",
            "mapAccum",
            "mapAccumWithKey",
            "fromListWithKey",
            "unionsWith",
            "fromDistinctAscList",
            "fromAscList",
            "empty",
            "singleton",
            "insert",
            "insertWith",
            "delete",
            "lookup",
            "member",
            "null",
            "size",
            "union",
            "unionWith",
            "intersection",
            "difference",
            "map",
            "mapWithKey",
            "filter",
            "foldr",
            "foldlWithKey",
            "keys",
            "elems",
            "toList",
            "toAscList",
            "fromList",
            "findWithDefault",
            "splitLookup",
            "maxView",
            "minView",
            "maxViewWithKey",
            "minViewWithKey",
            "adjust",
            "lookupMax",
            "lookupMin",
            "lookupGT",
            "lookupLT",
            "lookupGE",
            "lookupLE",
            "foldlWithKey'",
        ],
        "Data.IntSet" => &[
            "toAscList",
            "fromDistinctAscList",
            "fromAscList",
            "empty",
            "singleton",
            "insert",
            "delete",
            "member",
            "null",
            "size",
            "union",
            "intersection",
            "difference",
            "isSubsetOf",
            "filter",
            "foldr",
            "toList",
            "fromList",
        ],
        "Data.Sequence" => &[
            "Seq",
            "dropWhileL",
            "dropWhileR",
            "breakl",
            "breakr",
            "spanr",
            "takeWhileL",
            "takeWhileR",
            "empty",
            "singleton",
            "null",
            "length",
            "index",
            "lookup",
            "<|",
            "|>",
            "><",
            // Pattern synonyms (Readers.HTML matches `... Seq.:<| rest`)
            ":<|",
            ":|>",
            "Empty",
            "take",
            "drop",
            "reverse",
            "update",
            "insertAt",
            "deleteAt",
            "fromList",
            "toList",
            "replicate",
            "viewl",
            "viewr",
            "filter",
            "spanl",
            "spanr",
            "ViewL",
            "ViewR",
            "EmptyL",
            "EmptyR",
            ":<",
            ":>",
            "sort",
            "sortBy",
            "sortOn",
            "zip",
            "zipWith",
            "unzip",
            "foldlWithIndex",
            "foldrWithIndex",
            "mapWithIndex",
        ],
        "Data.List" => &[
            "sort",
            "sortBy",
            "sortOn",
            "nub",
            "nubBy",
            "delete",
            "deleteBy",
            "deleteFirstsBy",
            "union",
            "unionBy",
            "intersect",
            "intersectBy",
            "group",
            "groupBy",
            "intersperse",
            "intercalate",
            "transpose",
            "subsequences",
            "permutations",
            "foldl'",
            "find",
            "partition",
            "span",
            "break",
            "stripPrefix",
            "isPrefixOf",
            "isSuffixOf",
            "isInfixOf",
            "tails",
            "inits",
            "mapAccumL",
            "mapAccumR",
            "unfoldr",
            "genericLength",
            "genericTake",
            "genericDrop",
            "\\\\",
            // The Prelude's list functions, which `Data.List` re-exports:
            // `Data.List.sum` and `L.product` (colour) resolve to them.
            "map",
            "filter",
            "foldr",
            "foldl",
            "foldr1",
            "foldl1",
            "sum",
            "product",
            "maximum",
            "minimum",
            "maximumBy",
            "minimumBy",
            "length",
            "null",
            "head",
            "last",
            "tail",
            "init",
            "reverse",
            "concat",
            "concatMap",
            "and",
            "or",
            "any",
            "all",
            "elem",
            "notElem",
            "lookup",
            "zip",
            "zip3",
            "zipWith",
            "zipWith3",
            "unzip",
            "unzip3",
            "take",
            "drop",
            "splitAt",
            "takeWhile",
            "dropWhile",
            "dropWhileEnd",
            "replicate",
            "iterate",
            "repeat",
            "cycle",
            "lines",
            "words",
            "unlines",
            "unwords",
            "scanl",
            "scanl1",
            "scanr",
            "scanr1",
            "!!",
            "++",
            "insert",
            "insertBy",
            "elemIndex",
            "elemIndices",
            "findIndex",
            "findIndices",
            "isSubsequenceOf",
            "uncons",
            "genericReplicate",
            "genericSplitAt",
            "genericIndex",
            "zip4",
            "zipWith4",
            "singleton",
            "unsnoc",
            "iterate'",
            "foldl1'",
        ],
        "Data.Maybe" => &[
            "maybe",
            "isJust",
            "isNothing",
            "fromJust",
            "fromMaybe",
            "listToMaybe",
            "maybeToList",
            "catMaybes",
            "mapMaybe",
        ],
        "Data.Either" => &[
            "either",
            "isLeft",
            "isRight",
            "fromLeft",
            "fromRight",
            "lefts",
            "rights",
            "partitionEithers",
        ],
        "Data.Semigroup" => &[
            "(<>)", "sconcat", "stimes", // Min/Max wrappers
            "Min", "getMin", "Max", "getMax", // Arg
            "Arg", "First", "Last",
        ],
        "Control.Monad" => &[
            "when",
            "unless",
            "guard",
            "void",
            "<$!>",
            "join",
            "filterM",
            "mapM",
            "forM",
            "sequence",
            "replicateM",
            "replicateM_",
            "forever",
            "liftM",
            "liftM2",
            "liftM3",
            "liftM4",
            "liftM5",
            "ap",
            "mzero",
            "mplus",
            "msum",
            "mfilter",
            "mapAndUnzipM",
            "zipWithM",
            "zipWithM_",
            "foldM",
            "foldM_",
            ">=>",
            "<=<",
        ],
        "Control.Applicative" => &[
            "pure", "(<*>)", "(<$>)", "(*>)", "(<*)", "empty", "(<|>)", "some", "many", "optional",
            "liftA", "liftA2", "liftA3",
        ],
        "Control.Exception" => &[
            "Exception",
            "SomeException",
            "SomeAsyncException",
            "AsyncException",
            "IOException",
            "ErrorCall",
            // `ArithException`'s constructors, matched by their message
            // (`arith_exception_view`).
            "Overflow",
            "Underflow",
            "LossOfPrecision",
            "DivideByZero",
            "Denormal",
            "RatioZeroDenominator",
            "catch",
            "try",
            "throw",
            "throwIO",
            "bracket",
            "bracket_",
            "bracketOnError",
            "finally",
            "onException",
            "handle",
            "handleJust",
            "catchJust",
            "tryJust",
            "evaluate",
            "mask",
            "mask_",
            "uninterruptibleMask",
            "uninterruptibleMask_",
            "getMaskingState",
            "throwTo",
            "toException",
            "fromException",
            "displayException",
            "userError",
            "ioError",
        ],
        "Control.Concurrent" => &[
            "forkIO",
            "forkOS",
            "killThread",
            "threadDelay",
            "myThreadId",
            "throwTo",
            "ThreadId",
            // Re-exports from Control.Concurrent.MVar
            "MVar",
            "newMVar",
            "newEmptyMVar",
            "readMVar",
            "putMVar",
            "takeMVar",
            "tryPutMVar",
            "tryTakeMVar",
            "modifyMVar",
            "modifyMVar_",
            "swapMVar",
            "withMVar",
            // Re-exports from Control.Concurrent.Chan
            "Chan",
            "newChan",
            "readChan",
            "writeChan",
        ],
        "Control.Concurrent.Chan" => &["Chan", "newChan", "readChan", "writeChan"],
        "Control.Concurrent.MVar" => &[
            "MVar",
            "newMVar",
            "newEmptyMVar",
            "takeMVar",
            "putMVar",
            "readMVar",
            "modifyMVar",
            "modifyMVar_",
            "withMVar",
            "tryTakeMVar",
            "tryPutMVar",
            "swapMVar",
        ],
        "Data.Foldable" => &[
            "fold",
            "foldMap",
            "foldMap'",
            "foldr",
            "foldr'",
            "foldl",
            "foldl'",
            "foldr1",
            "foldl1",
            "toList",
            "null",
            "length",
            "elem",
            "notElem",
            "maximum",
            "minimum",
            "maximumBy",
            "minimumBy",
            "sum",
            "product",
            "any",
            "all",
            "and",
            "or",
            "find",
            "concat",
            "concatMap",
            "asum",
            "msum",
            "traverse_",
            "for_",
            "sequenceA_",
            "sequence_",
            "mapM_",
            "forM_",
        ],
        "Data.Traversable" => &[
            "traverse",
            "fmapDefault",
            "sequenceA",
            "mapM",
            "sequence",
            "for",
            "forM",
            "mapAccumL",
            "mapAccumR",
        ],
        "Data.Monoid" => &[
            "mempty",
            "mappend",
            "mconcat",
            "(<>)",
            "Sum",
            "Product",
            "Any",
            "All",
            "First",
            "Last",
            "Endo",
            "Dual",
            "Alt",
            "getAlt",
            // Accessor/unwrapper functions for newtypes
            "getSum",
            "getProduct",
            "getAny",
            "getAll",
            "getFirst",
            "getLast",
            "getDual",
            "appEndo",
        ],
        "Data.Bits" => &[
            "(.&.)",
            "(.|.)",
            "xor",
            "complement",
            "shift",
            "rotate",
            "bit",
            "setBit",
            "clearBit",
            "complementBit",
            "testBit",
            "shiftL",
            "shiftR",
            "rotateL",
            "rotateR",
            "popCount",
            "zeroBits",
            "countLeadingZeros",
            "countTrailingZeros",
            "finiteBitSize",
            "bitSize",
            "unsafeShiftL",
            "unsafeShiftR",
            "isSigned",
            "bitSizeMaybe",
        ],
        "Data.Bool" => &["bool"],
        "Data.Char" => &[
            "ord",
            "chr",
            "isAlpha",
            "isAlphaNum",
            "isAscii",
            "isControl",
            "isDigit",
            "isHexDigit",
            "isOctDigit",
            "isLetter",
            "isLower",
            "isNumber",
            "isPrint",
            "isPunctuation",
            "isSpace",
            "isSymbol",
            "isUpper",
            "toLower",
            "toUpper",
            "toTitle",
            "digitToInt",
            "intToDigit",
            "isLatin1",
            "isAsciiLower",
            "isAsciiUpper",
            "readLitChar",
            // Unicode category predicates
            "isMark",
            "isSeparator",
            "isOtherLetter",
            "isTitleCase",
            "isModifierLetter",
            "isNonSpacingMark",
            "isSpacingCombiningMark",
            "isEnclosingMark",
            "isDecimalNumber",
            "isLetterNumber",
            "isOtherNumber",
            "isConnectorPunctuation",
            "isDashPunctuation",
            "isOpenPunctuation",
            "isClosePunctuation",
            "isInitialQuote",
            "isFinalQuote",
            "isOtherPunctuation",
            "isMathSymbol",
            "isCurrencySymbol",
            "isModifierSymbol",
            "isOtherSymbol",
            // Conversion
            "generalCategory",
            "GeneralCategory",
            "UppercaseLetter",
            "LowercaseLetter",
            "TitlecaseLetter",
            "ModifierLetter",
            "OtherLetter",
            "NonSpacingMark",
            "SpacingCombiningMark",
            "EnclosingMark",
            "DecimalNumber",
            "LetterNumber",
            "OtherNumber",
            "ConnectorPunctuation",
            "DashPunctuation",
            "OpenPunctuation",
            "ClosePunctuation",
            "InitialQuote",
            "FinalQuote",
            "OtherPunctuation",
            "MathSymbol",
            "CurrencySymbol",
            "ModifierSymbol",
            "OtherSymbol",
            "Space",
            "LineSeparator",
            "ParagraphSeparator",
            "Control",
            "Format",
            "Surrogate",
            "PrivateUse",
            "NotAssigned",
        ],
        "Data.Function" => &["id", "const", "flip", "($)", "(&)", "on", "fix"],
        "Data.Tuple" => &["fst", "snd", "curry", "uncurry", "swap"],
        // ghc-bignum's and text's internal modules: their types, and their
        // constructors through the companion views (`state_view_con`).
        "GHC.Num.Integer" => &["Integer"],
        "Data.Text.Internal" => &["Text"],
        "Data.Ord" => &[
            "compare",
            "(<)",
            "(<=)",
            "(>)",
            "(>=)",
            "max",
            "min",
            "comparing",
            "clamp",
            "Down",
        ],
        "Data.Eq" => &["(==)", "(/=)"],
        "Text.Read" => &[
            "read",
            "reads",
            "readMaybe",
            "readEither",
            "readPrec",
            "lex",
        ],
        "Text.Show" => &["show", "shows", "showString", "showChar", "showParen"],
        "System.IO" => &[
            "IO",
            "FilePath",
            "Handle",
            "IOMode",
            "BufferMode",
            "ReadMode",
            "WriteMode",
            "AppendMode",
            "ReadWriteMode",
            "NewlineMode",
            "Newline",
            "nativeNewline",
            "noNewlineTranslation",
            "universalNewlineMode",
            "stdin",
            "stdout",
            "stderr",
            "openFile",
            "hClose",
            "hGetChar",
            "hGetLine",
            "hGetContents",
            "hPutChar",
            "hPutStr",
            "hPutStrLn",
            "hPrint",
            "hFlush",
            "hIsEOF",
            "hSetBuffering",
            "hGetBuffering",
            "hSetNewlineMode",
            "hSetEncoding",
            "utf8",
            "hSeek",
            "hTell",
            "hFileSize",
            "withFile",
            "readFile",
            "writeFile",
            "appendFile",
            "getLine",
            "readLn",
            "getContents",
            "putStr",
            "putStrLn",
            "print",
            "isEOF",
            "hSetBinaryMode",
            "withBinaryFile",
            "openBinaryFile",
            "SeekMode",
            "AbsoluteSeek",
            "RelativeSeek",
            "SeekFromEnd",
            "LineBuffering",
            "BlockBuffering",
            "NoBuffering",
            "hIsOpen",
            "hIsClosed",
            "hIsReadable",
            "hIsWritable",
            "hIsSeekable",
            "hReady",
            "hWaitForInput",
            "hLookAhead",
            "CRLF",
            "LF",
        ],
        "Data.IORef" => &[
            "IORef",
            "newIORef",
            "readIORef",
            "writeIORef",
            "modifyIORef",
            "modifyIORef'",
            "atomicModifyIORef",
            "atomicModifyIORef'",
        ],
        "System.Exit" => &[
            "ExitCode",
            "ExitSuccess",
            "ExitFailure",
            "exitSuccess",
            "exitFailure",
            "exitWith",
        ],
        "System.Environment" => &[
            "getArgs",
            "getProgName",
            "getEnv",
            "lookupEnv",
            "setEnv",
            "getEnvironment",
        ],
        "System.Directory" => &[
            "doesFileExist",
            "doesDirectoryExist",
            "createDirectory",
            "createDirectoryIfMissing",
            "removeFile",
            "removeDirectory",
            "getCurrentDirectory",
            "setCurrentDirectory",
            "findExecutable",
            "getPermissions",
            "executable",
            "getDirectoryContents",
            "listDirectory",
            "renameFile",
            "copyFile",
            "getTemporaryDirectory",
            "getHomeDirectory",
            "getModificationTime",
        ],
        "Data.String" => &[
            "IsString",
            "fromString",
            "lines",
            "words",
            "unlines",
            "unwords",
        ],
        "Data.Proxy" => &["Proxy", "asProxyTypeOf"],
        "Data.Void" => &["Void", "absurd", "vacuous"],
        "Data.Word" => &[
            "Word",
            "Word8",
            "Word16",
            "Word32",
            "Word64",
            "bitReverse32",
        ],
        "Data.Text.IO" => &[
            "readFile",
            "writeFile",
            "appendFile",
            "hGetContents",
            "hGetLine",
            "hPutStr",
            "hPutStrLn",
            "putStr",
            "putStrLn",
            "getLine",
            "readLn",
            "getContents",
        ],
        "GHC.Generics" => &[
            "Generic", "Rep", "from", "to", "V1", "U1", "K1", "Rec0", "M1", "D1", "C1", "S1", "L1",
            "R1", ":+:", ":*:",
        ],
        "Control.DeepSeq" => &["NFData", "rnf", "deepseq", "force", "$!!", "rwhnf"],
        "Data.Text.Lazy" => &[
            "uncons",
            "Text",
            "empty",
            "fromStrict",
            "toStrict",
            "pack",
            "unpack",
            "null",
            "length",
            "append",
            "fromChunks",
            "toChunks",
            "head",
            "tail",
            "take",
            "drop",
        ],
        "Data.ByteString.Lazy" => &[
            "ByteString",
            "empty",
            "fromStrict",
            "toStrict",
            "fromChunks",
            "toChunks",
            "null",
            "length",
            "pack",
            "unpack",
            "append",
            "head",
            "tail",
            "take",
            "drop",
            "filter",
            "isPrefixOf",
            "readFile",
            "writeFile",
            "putStr",
            "hPutStr",
            "hGetContents",
            "getContents",
            "interact",
            "foldrChunks",
            "foldlChunks",
        ],
        "Data.ByteString.Lazy.Char8" => &[
            "uncons",
            "ByteString",
            "empty",
            "pack",
            "unpack",
            "singleton",
            "null",
            "length",
            "head",
            "tail",
            "take",
            "drop",
            "dropWhile",
            "takeWhile",
            "cons",
            "snoc",
            "append",
            "filter",
            "map",
            "reverse",
            "concat",
            "concatMap",
            "intercalate",
            "lines",
            "unlines",
            "words",
            "unwords",
            "isPrefixOf",
            "isSuffixOf",
            "readFile",
            "writeFile",
            "putStr",
            "putStrLn",
            "hGetContents",
            "hGet",
            "hPut",
            "hPutStr",
            "hPutStrLn",
            "fromStrict",
            "toStrict",
            "fromChunks",
            "toChunks",
            "foldr",
            "foldl",
            "foldl'",
            "any",
            "all",
            "elem",
            "index",
            "splitAt",
            "break",
            "span",
            "zip",
            "zipWith",
        ],
        "Data.ByteString.Builder" => &[
            "empty",
            "singleton",
            "word8",
            "byteString",
            "shortByteString",
            "lazyByteString",
            "toLazyByteString",
            "toStrictByteString",
            "append",
            "hPutBuilder",
            "charUtf8",
            "stringUtf8",
            "intDec",
            "int8Dec",
            "int16Dec",
            "int32Dec",
            "int64Dec",
            "integerDec",
            "wordDec",
            "word8Dec",
            "word16Dec",
            "word32Dec",
            "word64Dec",
            "char7",
            "char8",
            "string7",
            "string8",
            "word16BE",
            "word32BE",
            "word64BE",
            "int16BE",
            "int32BE",
            "int64BE",
            "word16LE",
            "word32LE",
            "word64LE",
            "int16LE",
            "int32LE",
            "int64LE",
            "word16Host",
            "word32Host",
            "word64Host",
            "int16Host",
            "int32Host",
            "int64Host",
            "wordHex",
            "word8Hex",
            "word16Hex",
            "word32Hex",
            "word64Hex",
            "word8HexFixed",
            "word16HexFixed",
            "word32HexFixed",
            "word64HexFixed",
            "floatBE",
            "doubleBE",
            "floatLE",
            "doubleLE",
            "floatHost",
            "doubleHost",
        ],
        // === Data.Text family ===
        "Data.Text" => &[
            "Text",
            "pack",
            "unpack",
            "singleton",
            "null",
            "length",
            "head",
            "last",
            "tail",
            "init",
            "cons",
            "snoc",
            "append",
            "uncons",
            "unsnoc",
            "map",
            "intercalate",
            "intersperse",
            "foldl",
            "foldl'",
            "foldr",
            "concat",
            "concatMap",
            "any",
            "all",
            "filter",
            "take",
            "takeWhile",
            "takeWhileEnd",
            "drop",
            "dropWhile",
            "dropWhileEnd",
            "dropAround",
            "strip",
            "stripStart",
            "stripEnd",
            "stripPrefix",
            "stripSuffix",
            "split",
            "splitAt",
            "splitOn",
            "breakOn",
            "breakOnEnd",
            "break",
            "span",
            "words",
            "unwords",
            "lines",
            "unlines",
            "isPrefixOf",
            "isSuffixOf",
            "isInfixOf",
            "replace",
            "toLower",
            "toUpper",
            "toTitle",
            "toCaseFold",
            "justifyLeft",
            "justifyRight",
            "center",
            "replicate",
            "empty",
            "index",
            "findIndex",
            "count",
            "zip",
            "zipWith",
            "reverse",
            "transpose",
            "chunksOf",
            "compareLength",
            "groupBy",
            "group",
            "breakOnAll",
            "tails",
            "inits",
            "scanl",
            "scanr",
            "maximum",
            "minimum",
            "mapAccumL",
            "unfoldr",
            "commonPrefixes",
            "find",
            "elem",
            "partition",
        ],
        "Data.Text.Encoding" => &[
            "encodeUtf8",
            "decodeUtf8",
            "decodeUtf8'",
            "decodeUtf8With",
            "decodeLatin1",
            "encodeUtf16BE",
            "encodeUtf16LE",
            "decodeUtf16BE",
            "decodeUtf16LE",
        ],
        "Data.Text.Encoding.Error" => &[
            "lenientDecode",
            "strictDecode",
            "ignore",
            "replace",
            "UnicodeException",
            "OnDecodeError",
            "OnError",
            "DecodeError",
        ],
        "Data.Text.Read" => &[
            "decimal",
            "hexadecimal",
            "signed",
            "rational",
            "double",
            "Reader",
        ],
        // === Monad transformers ===
        "Control.Monad.Except" | "Control.Monad.Trans.Except" | "Control.Monad.Error.Class" => &[
            "ExceptT",
            "Except",
            "runExceptT",
            "runExcept",
            "mapExceptT",
            "withExceptT",
            "throwError",
            "catchError",
            "MonadError",
            "liftEither",
        ],
        "Control.Monad.Cont" | "Control.Monad.Cont.Class" | "Control.Monad.Trans.Cont" => &[
            "ContT",
            "Cont",
            "runContT",
            "runCont",
            "callCC",
            "MonadCont",
        ],
        "Control.Monad.State"
        | "Control.Monad.State.Strict"
        | "Control.Monad.State.Lazy"
        | "Control.Monad.State.Class"
        | "Control.Monad.Trans.State"
        | "Control.Monad.Trans.State.Strict"
        | "Control.Monad.Trans.State.Lazy" => &[
            "StateT",
            "State",
            "runStateT",
            "runState",
            "evalStateT",
            "evalState",
            "execStateT",
            "execState",
            "get",
            "put",
            "modify",
            "modify'",
            "gets",
            "MonadState",
            "state",
        ],
        "Control.Monad.Reader" | "Control.Monad.Reader.Class" | "Control.Monad.Trans.Reader" => &[
            "ReaderT",
            "Reader",
            "runReaderT",
            "runReader",
            "mapReaderT",
            "withReaderT",
            "ask",
            "asks",
            "local",
            "MonadReader",
            "reader",
        ],
        "Control.Monad.Writer"
        | "Control.Monad.Writer.Strict"
        | "Control.Monad.Writer.Lazy"
        | "Control.Monad.Writer.Class"
        | "Control.Monad.Trans.Writer"
        | "Control.Monad.Trans.Writer.Strict"
        | "Control.Monad.Trans.Writer.Lazy" => &[
            "WriterT",
            "Writer",
            "runWriterT",
            "runWriter",
            "execWriterT",
            "execWriter",
            "tell",
            "listen",
            "pass",
            "censor",
            "MonadWriter",
            "writer",
        ],
        "Control.Monad.Trans" | "Control.Monad.Trans.Class" => &["lift", "MonadTrans"],
        "Control.Monad.IO.Class" => &["liftIO", "MonadIO"],
        "Control.Monad.Identity" | "Data.Functor.Identity" => &["Identity", "runIdentity"],
        "Control.Monad.Fail" => &["MonadFail", "fail"],
        // === ByteString ===
        // The unchecked operations are the builtins of the checked ones
        // (bound in the alias table below); the CString ones are lowered in
        // hir-to-core (spec/BHC-BRIEF-0007).
        // A ShortByteString is a strict ByteString at run time (the Builder
        // treats them alike); typed by name, lowered to the strict builtins.
        "Data.ByteString.Short" => &[
            "ShortByteString",
            "toShort",
            "fromShort",
            // bhc_types::SHORT_BYTESTRING_STRICT_OPS; the rest of the API is
            // the companion Data.ByteString.Short.View's.
            "length",
            "null",
            "empty",
            "pack",
            "unpack",
            "index",
            "singleton",
            "cons",
            "snoc",
            "append",
            "head",
            "tail",
            "last",
            "init",
            "map",
            "reverse",
            "take",
            "drop",
            "isPrefixOf",
            "isSuffixOf",
            "elem",
        ],
        // The lazy ByteString's constructors and chunk functions
        // (spec/BHC-BRIEF-0007; binary's Get).
        "Data.ByteString.Lazy.Internal" => &[
            "ByteString",
            "Empty",
            "Chunk",
            "chunk",
            "foldrChunks",
            "foldlChunks",
            "fromChunks",
            "toChunks",
            "defaultChunkSize",
            "smallChunkSize",
        ],
        // `accursedUnutterablePerformIO` is `unsafePerformIO` (aliased below).
        "Data.ByteString.Internal" => &["accursedUnutterablePerformIO", "unsafeDupablePerformIO"],
        "Data.ByteString.Unsafe" => &[
            "unsafeTake",
            "unsafeDrop",
            "unsafeIndex",
            "unsafeHead",
            "unsafeTail",
            "unsafeLast",
            "unsafeInit",
            "unsafeUseAsCString",
            "unsafeUseAsCStringLen",
        ],
        "Data.ByteString" => &[
            "ByteString",
            "empty",
            "singleton",
            "pack",
            "unpack",
            "null",
            "length",
            "cons",
            "snoc",
            "append",
            "head",
            "uncons",
            "unsnoc",
            "tail",
            "last",
            "init",
            "map",
            "reverse",
            "foldl",
            "foldl'",
            "foldr",
            "concat",
            "concatMap",
            "any",
            "all",
            "filter",
            "take",
            "drop",
            "splitAt",
            "isPrefixOf",
            "isSuffixOf",
            "isInfixOf",
            "intercalate",
            "breakSubstring",
            "stripPrefix",
            "readFile",
            "writeFile",
            "hPut",
            "hPutStr",
            "hGet",
            "hGetContents",
            "hGetLine",
            "putStr",
            "getContents",
            "elemIndex",
            "findIndex",
            "elem",
            "find",
            "index",
            "breakByte",
            "span",
            "break",
            "dropWhile",
            "takeWhile",
            "strip",
            "intersperse",
            "zip",
            "unzip",
            "copy",
            "replicate",
            "unfoldr",
            "unfoldrN",
            "sort",
            "group",
            "groupBy",
            "tails",
            "inits",
            "transpose",
            "interact",
            "hGetSome",
            "hPutNonBlocking",
        ],
        "Data.ByteString.Char8" => &[
            "putStr",
            "putStrLn",
            "reverse",
            "uncons",
            "unsnoc",
            "ByteString",
            "pack",
            "unpack",
            "lines",
            "unlines",
            "words",
            "readFile",
            "writeFile",
            "hPutStrLn",
            "hPutStr",
            "hGetContents",
            "hGet",
            "hPut",
            "break",
            "span",
            "drop",
            "take",
            "length",
            "null",
            "empty",
            "singleton",
            "append",
            "concat",
            "map",
            "filter",
            "elem",
            "find",
            "intercalate",
            "intersperse",
            "dropWhile",
            "takeWhile",
            "strip",
            "cons",
            "snoc",
            "head",
            "tail",
            "init",
            "last",
            "index",
            "isPrefixOf",
            "isSuffixOf",
            "isInfixOf",
            "any",
            "all",
            "foldr",
            "foldl",
            "foldl'",
        ],
        // === System modules ===
        "System.FilePath" | "System.FilePath.Posix" => &[
            "takeExtension",
            "takeBaseName",
            "takeDirectory",
            "takeFileName",
            "replaceExtension",
            "dropExtension",
            "addExtension",
            "hasExtension",
            "splitExtension",
            "splitFileName",
            "splitPath",
            "joinPath",
            "combine",
            "</>",
            "<.>",
            "splitDirectories",
            "normalise",
            "makeRelative",
            "isRelative",
            "isAbsolute",
            "isValid",
            "pathSeparator",
            "searchPathSeparator",
            "extSeparator",
            "isPathSeparator",
            "isExtSeparator",
            "dropTrailingPathSeparator",
            "dropFileName",
            "splitSearchPath",
            "getSearchPath",
            "equalFilePath",
        ],
        "System.IO.Error" => &[
            "isDoesNotExistError",
            "isPermissionError",
            "isAlreadyExistsError",
            "isEOFError",
            "isUserError",
            "isFullError",
            "isAlreadyInUseError",
            "isIllegalOperation",
            "ioError",
            "userError",
            "catchIOError",
            "tryIOError",
            "mkIOError",
            "IOErrorType",
        ],
        "System.IO.Unsafe" => &[
            "unsafePerformIO",
            "unsafeDupablePerformIO",
            "unsafeInterleaveIO",
        ],
        "System.Process" => &[
            "readProcess",
            "readProcessWithExitCode",
            "readCreateProcess",
            "readCreateProcessWithExitCode",
            "callProcess",
            "callCommand",
            "createProcess",
            "createProcess_",
            "proc",
            "shell",
            "CreateProcess",
            "ProcessHandle",
            // CreateProcess record fields
            "cmdspec",
            "cwd",
            "env",
            "std_in",
            "std_out",
            "std_err",
            "close_fds",
            "create_group",
            "delegate_ctlc",
            "detach_console",
            "create_new_console",
            "new_session",
            "child_group",
            "child_user",
            "use_process_jobs",
            // StdStream type and constructors
            "StdStream",
            "Inherit",
            "UseHandle",
            "CreatePipe",
            "NoStream",
            // CmdSpec type and constructors
            "CmdSpec",
            "ShellCommand",
            "RawCommand",
            "waitForProcess",
            "terminateProcess",
            "interruptProcessGroupOf",
            "withCreateProcess",
            "cleanupProcess",
            "getProcessExitCode",
            "getPid",
        ],
        "System.Info" => &["os", "arch", "compilerName", "compilerVersion"],
        "System.Timeout" => &["timeout"],
        // === Data modules ===
        "Data.Functor" => &["<$>", "<$!>", "$>", "<&>", "void", "fmap"],
        "Data.Default" | "Data.Default.Class" => &["Default", "def"],
        "Data.Typeable" => &[
            "Typeable", "typeOf", "typeRep", "cast", "Proxy", "gcast", "gcast1", "gcast2",
        ],
        // `Data.Data` re-exports `Data.Typeable`, `Proxy (..)` with it.
        "Data.Data" => &[
            "Data",
            "toConstr",
            "showConstr",
            "dataTypeOf",
            "dataTypeName",
            "Typeable",
            "typeOf",
            "typeRep",
            "cast",
            "Proxy",
            "gcast",
            "gcast1",
            "gcast2",
        ],
        "Data.Coerce" => &["coerce", "Coercible"],
        "Data.STRef" => &[
            "STRef",
            "newSTRef",
            "readSTRef",
            "writeSTRef",
            "modifySTRef",
            "modifySTRef'",
        ],
        "Data.List.NonEmpty" => &[
            "NonEmpty", ":|", "head", "tail", "last", "init", "toList", "nonEmpty", "fromList",
            "(<>)", "sconcat", "stimes", "map", "cons", "uncons", "unfoldr", "sort", "reverse",
            "length", "take", "drop", "filter", "group", "groupBy", "zip", "zipWith",
        ],
        "Data.Complex" => &[
            "Complex",
            "realPart",
            "imagPart",
            "mkPolar",
            "cis",
            "polar",
            "magnitude",
            "phase",
            "conjugate",
        ],
        "Data.Ratio" => &[
            "Ratio",
            "Rational",
            "(%)",
            "numerator",
            "denominator",
            "approxRational",
        ],
        "Data.Int" => &["Int", "Int8", "Int16", "Int32", "Int64"],
        "Data.Fixed" => &[
            "Fixed",
            "HasResolution",
            "resolution",
            "Pico",
            "Nano",
            "Micro",
            "Milli",
            "Centi",
            "Deci",
            "Uni",
        ],
        "Data.Dynamic" => &[
            "Dynamic",
            "toDyn",
            "fromDyn",
            "fromDynamic",
            "dynApply",
            "dynTypeRep",
        ],
        "Data.Unique" => &["Unique", "newUnique", "hashUnique"],
        "Data.Version" => &[
            "Version",
            "showVersion",
            "parseVersion",
            "makeVersion",
            "versionBranch",
        ],
        // === Aeson ===
        "Data.Aeson" | "Data.Aeson.Types" => &[
            "encode",
            "decode",
            "decode'",
            "eitherDecode",
            "eitherDecode'",
            "decodeStrict",
            "decodeStrict'",
            "eitherDecodeStrict",
            "eitherDecodeStrict'",
            "object",
            ".=",
            ".:",
            ".:?",
            ".!=",
            "Value",
            "Object",
            "Array",
            "String",
            "Number",
            "Bool",
            "Null",
            "toJSON",
            "fromJSON",
            "parseJSON",
            "ToJSON",
            "FromJSON",
            "Result",
            "Success",
            "Error",
            "Parser",
            "parse",
            "parseEither",
            "parseMaybe",
            "pairs",
            "withObject",
            "withArray",
            "withText",
            "withScientific",
            "withBool",
            "typeMismatch",
            "prependFailure",
            "modifyFailure",
            "formatRelativePath",
            "genericToJSON",
            "genericParseJSON",
            "genericToEncoding",
            "fieldLabelModifier",
            "camelTo2",
            // Re-exports from Data.Aeson.TH
            "deriveJSON",
            "deriveToJSON",
            "deriveFromJSON",
            "defaultOptions",
            "fieldLabelModifier",
            "constructorTagModifier",
            "omitNothingFields",
            "allNullaryToStringTag",
            "Options",
            "SumEncoding",
            "camelTo2",
            "toEncoding",
            // SumEncoding's TaggedObject constructor + its record fields
            // (used by hand-written ToJSON instances, e.g. pandoc-types).
            "TaggedObject",
            "tagFieldName",
            "contentsFieldName",
        ],
        // === Network ===
        "Network.URI" => &[
            "URI",
            "parseURI",
            "parseURIReference",
            "parseRelativeReference",
            "escapeURIString",
            "unEscapeString",
            "isAllowedInURI",
            "isUnescapedInURI",
            "uriScheme",
            "uriAuthority",
            "uriPath",
            "uriQuery",
            "uriFragment",
            "nullURI",
            "relativeTo",
            "nonStrictRelativeTo",
            "isURI",
            "isAbsoluteURI",
            "isRelativeReference",
            "isURIReference",
            "uriRegName",
            "URIAuth",
            "uriUserInfo",
            "uriPort",
        ],
        // === Text modules ===
        "Text.Printf" => &[
            "printf",
            "hPrintf",
            "sprintf",
            "formatString",
            "PrintfArg",
            "HPrintfType",
            "PrintfType",
        ],
        "Text.ParserCombinators.ReadP" => &[
            "ReadP",
            "get",
            "look",
            "pfail",
            "eof",
            "satisfy",
            "char",
            "string",
            "munch",
            "munch1",
            "skipSpaces",
            "choice",
            "between",
            "option",
            "optional",
            "many",
            "many1",
            "sepBy",
            "sepBy1",
            "readP_to_S",
            "readS_to_P",
        ],
        // === Control modules ===
        "Control.Monad.ST" => &["ST", "runST", "stToIO"],
        "Control.Monad.ST.Unsafe" => &["unsafeIOToST", "unsafeSTToIO", "unsafeInterleaveST"],
        "Control.Arrow" => &[
            "Arrow",
            "ArrowChoice",
            "ArrowApply",
            "ArrowZero",
            "ArrowPlus",
            "arr",
            "first",
            "second",
            "left",
            "right",
            "(***)",
            "(&&&)",
            "(>>>)",
            "(<<<)",
            "|||",
            "+++",
            ">>^",
            "^>>",
            "<<^",
            "^<<",
            "returnA",
            "app",
        ],
        "Control.Category" => &["Category", "id", "(.)", "<<<", ">>>"],
        "Control.Concurrent.STM" | "Control.Monad.STM" => &[
            "STM",
            "atomically",
            "retry",
            "orElse",
            "throwSTM",
            "catchSTM",
            "TVar",
            "newTVar",
            "newTVarIO",
            "readTVar",
            "readTVarIO",
            "writeTVar",
            "modifyTVar",
            "modifyTVar'",
            "TMVar",
            "newTMVar",
            "newEmptyTMVar",
            "takeTMVar",
            "putTMVar",
            "readTMVar",
            "TQueue",
            "newTQueue",
            "readTQueue",
            "writeTQueue",
            "TChan",
            "newTChan",
            "readTChan",
            "writeTChan",
        ],
        // === GHC modules ===
        "GHC.Stack" | "GHC.Stack.Types" => &[
            "HasCallStack",
            "CallStack",
            "SrcLoc",
            "callStack",
            "emptyCallStack",
            "prettyCallStack",
            "prettySrcLoc",
            "getCallStack",
            "withFrozenCallStack",
        ],
        "GHC.Exts" | "GHC.Prim" => &[
            "IsList",
            "Item",
            "fromList",
            "toList",
            "fromListN",
            "the",
            "sortWith",
            "groupWith",
            "inline",
            "lazy",
            "oneShot",
            "coerce",
            "IsString",
            "fromString",
        ],
        "GHC.TypeLits" | "GHC.TypeNats" => &[
            "Nat",
            "Symbol",
            "KnownNat",
            "KnownSymbol",
            "natVal",
            "natVal'",
            "symbolVal",
            "symbolVal'",
            "SomeNat",
            "SomeSymbol",
            "someNatVal",
            "someSymbolVal",
            "TypeError",
            "ErrorMessage",
        ],
        "GHC.IO" | "GHC.IO.Handle" => &["IO", "Handle", "hFlush", "hClose"],
        "GHC.Base" => &[
            "unsafeChr",
            "id",
            "const",
            "flip",
            "($)",
            "(.)",
            "seq",
            "map",
            "(++)",
            "foldr",
            "otherwise",
        ],
        "GHC.Show" => &[
            "Show",
            "show",
            "showString",
            "showChar",
            "showParen",
            "showsPrec",
        ],
        "GHC.Read" => &[
            "Read",
            "read",
            "reads",
            "readPrec",
            "readMaybe",
            "readEither",
        ],
        "GHC.Num" => &[
            "Num",
            "+",
            "-",
            "*",
            "negate",
            "abs",
            "signum",
            "fromInteger",
        ],
        "GHC.Real" => &[
            "Integral",
            "Fractional",
            "Real",
            "RealFrac",
            "div",
            "mod",
            "quot",
            "rem",
            "divMod",
            "quotRem",
            "toInteger",
            "toRational",
            "fromIntegral",
            "realToFrac",
            "(%)",
            "numerator",
            "denominator",
        ],
        "GHC.Enum" => &[
            "Enum",
            "Bounded",
            "succ",
            "pred",
            "toEnum",
            "fromEnum",
            "enumFrom",
            "enumFromThen",
            "enumFromTo",
            "enumFromThenTo",
            "minBound",
            "maxBound",
        ],
        "GHC.Float" => &[
            "castWord64ToDouble",
            "castDoubleToWord64",
            "castWord32ToFloat",
            "castFloatToWord32",
            "Float",
            "Double",
            "Floating",
            "RealFloat",
            "pi",
            "exp",
            "log",
            "sqrt",
            "sin",
            "cos",
            "tan",
            "asin",
            "acos",
            "atan",
            "sinh",
            "cosh",
            "tanh",
            "float2Double",
            "double2Float",
        ],
        "GHC.Err" => &["error", "undefined", "errorWithoutStackTrace"],
        "GHC.List" => &[
            "map",
            "filter",
            "head",
            "tail",
            "last",
            "init",
            "null",
            "length",
            "reverse",
            "foldl",
            "foldr",
            "zip",
            "zipWith",
            "take",
            "drop",
            "splitAt",
            "iterate",
            "repeat",
            "replicate",
            "cycle",
        ],
        "GHC.Word" | "GHC.Int" => &[
            "Word", "Word8", "Word16", "Word32", "Word64", "Int", "Int8", "Int16", "Int32", "Int64",
        ],
        "GHC.Ptr" | "GHC.ForeignPtr" => &[
            "Ptr",
            "nullPtr",
            "castPtr",
            "plusPtr",
            "minusPtr",
            "ForeignPtr",
            "newForeignPtr",
            "withForeignPtr",
        ],
        "GHC.Conc" => &[
            "ThreadId",
            "forkIO",
            "killThread",
            "threadDelay",
            "myThreadId",
            "throwTo",
        ],
        "GHC.IORef" | "GHC.STRef" => &[
            "IORef",
            "newIORef",
            "readIORef",
            "writeIORef",
            "modifyIORef",
            "modifyIORef'",
            "atomicModifyIORef",
            "atomicModifyIORef'",
            "STRef",
            "newSTRef",
            "readSTRef",
            "writeSTRef",
        ],
        // === Foreign modules ===
        // `Foreign` re-exports Foreign.Ptr, Foreign.Storable, Foreign.Marshal
        // and Data.Bits (binary's `Data.Binary.Get` takes `peek` from it).
        "Foreign" => &[
            "Ptr",
            "nullPtr",
            "castPtr",
            "plusPtr",
            "minusPtr",
            "alignPtr",
            "FunPtr",
            "nullFunPtr",
            "castFunPtr",
            "castPtrToFunPtr",
            "castFunPtrToPtr",
            "IntPtr",
            "WordPtr",
            "ptrToIntPtr",
            "intPtrToPtr",
            "ptrToWordPtr",
            "wordPtrToPtr",
            "Storable",
            "sizeOf",
            "alignment",
            "peek",
            "poke",
            "peekByteOff",
            "pokeByteOff",
            "peekElemOff",
            "pokeElemOff",
            "malloc",
            "calloc",
            "callocBytes",
            "free",
            "alloca",
            "allocaBytes",
            "mallocBytes",
            "(.&.)",
            "(.|.)",
            "xor",
            "complement",
            "shift",
            "rotate",
            "bit",
            "setBit",
            "clearBit",
            "complementBit",
            "testBit",
            "shiftL",
            "shiftR",
            "unsafeShiftL",
            "unsafeShiftR",
            "rotateL",
            "rotateR",
            "popCount",
            "zeroBits",
            "countLeadingZeros",
            "countTrailingZeros",
            "finiteBitSize",
            "bitSize",
            "isSigned",
            "bitSizeMaybe",
        ],
        "Foreign.Ptr" => &[
            "Ptr",
            "nullPtr",
            "castPtr",
            "plusPtr",
            "minusPtr",
            "alignPtr",
            "FunPtr",
            "nullFunPtr",
            "castFunPtr",
            "castPtrToFunPtr",
            "castFunPtrToPtr",
            "IntPtr",
            "WordPtr",
            "ptrToIntPtr",
            "intPtrToPtr",
            "ptrToWordPtr",
            "wordPtrToPtr",
        ],
        "Foreign.C" | "Foreign.C.Types" => &[
            "CInt",
            "CUInt",
            "CLong",
            "CULong",
            "CLLong",
            "CULLong",
            "CFloat",
            "CDouble",
            "CSize",
            "CChar",
            "CUChar",
            "CSChar",
            "CShort",
            "CUShort",
            "CWchar",
            "CIntPtr",
            "CUIntPtr",
            "CBool",
            // Re-exports from Foreign.C.String
            "CString",
            "CStringLen",
            "withCString",
            "peekCString",
            "newCString",
            // Re-exports from Foreign.C.Error
            "Errno",
            "getErrno",
            "resetErrno",
            "throwErrno",
            "throwErrnoIf",
            "throwErrnoIfMinus1",
            "throwErrnoIfNull",
            "throwErrnoPath",
            "errnoToIOError",
            "isValidErrno",
            "eOK",
            "e2BIG",
            "eACCES",
            "eADDRINUSE",
            "eAGAIN",
            "eALREADY",
            "eBADF",
            "eBUSY",
            "eCHILD",
            "eCONNABORTED",
            "eCONNREFUSED",
            "eCONNRESET",
            "eDEADLK",
            "eEXIST",
            "eFAULT",
            "eFBIG",
            "eHOSTUNREACH",
            "eINPROGRESS",
            "eINTR",
            "eINVAL",
            "eIO",
            "eISCONN",
            "eISDIR",
            "eMFILE",
            "eMLINK",
            "eMSGSIZE",
            "eNAMETOOLONG",
            "eNETDOWN",
            "eNETUNREACH",
            "eNFILE",
            "eNOBUFS",
            "eNODEV",
            "eNOENT",
            "eNOEXEC",
            "eNOLCK",
            "eNOMEM",
            "eNOMSG",
            "eNOSPC",
            "eNOSYS",
            "eNOTCONN",
            "eNOTDIR",
            "eNOTEMPTY",
            "eNOTSOCK",
            "eNOTTY",
            "eNXIO",
            "ePERM",
            "ePIPE",
            "eRANGE",
            "eROFS",
            "eSPIPE",
            "eSRCH",
            "eTIMEDOUT",
            "eWOULDBLOCK",
            "eXDEV",
        ],
        "Foreign.C.String" => &[
            "CString",
            "CStringLen",
            "withCString",
            "peekCString",
            "newCString",
            "withCStringLen",
            "peekCStringLen",
        ],
        "Foreign.C.Error" => &[
            "Errno",
            "getErrno",
            "resetErrno",
            "throwErrno",
            "throwErrnoIf",
            "throwErrnoIf_",
            "throwErrnoIfRetry",
            "throwErrnoIfMinus1",
            "throwErrnoIfMinus1_",
            "throwErrnoIfNull",
            "throwErrnoIfRetryMayBlock",
            "throwErrnoPath",
            "throwErrnoPathIf",
            "throwErrnoPathIfNull",
            "throwErrnoPathIfMinus1",
            "errnoToIOError",
            "eOK",
            "e2BIG",
            "eACCES",
            "eADDRINUSE",
            "eADDRNOTAVAIL",
            "eADV",
            "eAFNOSUPPORT",
            "eAGAIN",
            "eALREADY",
            "eBADF",
            "eBADMSG",
            "eBADRPC",
            "eBUSY",
            "eCHILD",
            "eCOMM",
            "eCONNABORTED",
            "eCONNREFUSED",
            "eCONNRESET",
            "eDEADLK",
            "eDESTADDRREQ",
            "eDIRTY",
            "eDOM",
            "eDQUOT",
            "eEXIST",
            "eFAULT",
            "eFBIG",
            "eFTYPE",
            "eHOSTDOWN",
            "eHOSTUNREACH",
            "eIDRM",
            "eILSEQ",
            "eINPROGRESS",
            "eINTR",
            "eINVAL",
            "eIO",
            "eISCONN",
            "eISDIR",
            "eLOOP",
            "eMFILE",
            "eMLINK",
            "eMSGSIZE",
            "eMULTIHOP",
            "eNAMETOOLONG",
            "eNETDOWN",
            "eNETRESET",
            "eNETUNREACH",
            "eNFILE",
            "eNOBUFS",
            "eNODATA",
            "eNODEV",
            "eNOENT",
            "eNOEXEC",
            "eNOLCK",
            "eNOLINK",
            "eNOMEM",
            "eNOMSG",
            "eNONET",
            "eNOPROTOOPT",
            "eNOSPC",
            "eNOSR",
            "eNOSTR",
            "eNOSYS",
            "eNOTBLK",
            "eNOTCONN",
            "eNOTDIR",
            "eNOTEMPTY",
            "eNOTSOCK",
            "eNOTSUP",
            "eNOTTY",
            "eNXIO",
            "eOPNOTSUPP",
            "ePERM",
            "ePFNOSUPPORT",
            "ePIPE",
            "ePROCLIM",
            "ePROCUNAVAIL",
            "ePROGMISMATCH",
            "ePROGUNAVAIL",
            "ePROTO",
            "ePROTONOSUPPORT",
            "ePROTOTYPE",
            "eRANGE",
            "eREMCHG",
            "eREMOTE",
            "eROFS",
            "eRPCMISMATCH",
            "eRRPCERR",
            "eSHUTDOWN",
            "eSOCKTNOSUPPORT",
            "eSPIPE",
            "eSRCH",
            "eSTALE",
            "eTIME",
            "eTIMEDOUT",
            "eTOOMANYREFS",
            "eTXTBSY",
            "eUSERS",
            "eWOULDBLOCK",
            "eXDEV",
            "isValidErrno",
        ],
        "Foreign.Storable" => &[
            "Storable",
            "sizeOf",
            "alignment",
            "peek",
            "poke",
            "peekByteOff",
            "pokeByteOff",
            "peekElemOff",
            "pokeElemOff",
        ],
        "Foreign.Marshal" | "Foreign.Marshal.Alloc" => &[
            "malloc",
            "calloc",
            "callocBytes",
            "free",
            "alloca",
            "allocaBytes",
            "mallocBytes",
            "reallocBytes",
            "finalizerFree",
        ],
        "Foreign.ForeignPtr" => &[
            "ForeignPtr",
            "newForeignPtr",
            "newForeignPtr_",
            "withForeignPtr",
            "mallocForeignPtr",
            "finalizeForeignPtr",
        ],
        // === Numeric/Debug/Unsafe ===
        "Numeric" => &[
            "showInt",
            "showHex",
            "showOct",
            "showFloat",
            "showFFloat",
            "showEFloat",
            "showGFloat",
            "readInt",
            "readHex",
            "readOct",
            "readFloat",
            "readDec",
            "fromRat",
        ],
        "Debug.Trace" => &[
            "trace",
            "traceShow",
            "traceShowId",
            "traceIO",
            "traceM",
            "traceShowM",
        ],
        "Unsafe.Coerce" => &["unsafeCoerce"],
        "Data.Text.Lazy.Encoding" => &["encodeUtf8", "decodeUtf8", "decodeUtf8'", "decodeUtf8With"],
        // =====================================================================
        // Pandoc ecosystem stubs
        // =====================================================================
        "Text.DocLayout" => &[
            "Doc",
            "HasChars",
            "empty",
            "blankline",
            "space",
            "cr",
            "text",
            "char",
            "nest",
            "nestle",
            "hang",
            // Doc constructors Writers.Markdown pattern-matches. NOTE: the
            // rest of the Doc ctor family (Text/Empty/NewLine) is deliberately
            // absent — `Text` would collide with the curated XML.Light `Text`
            // constructor via the unqualified indirection.
            "BlankLines",
            "CarriageReturn",
            "Concat",
            "vcat",
            "hcat",
            "hsep",
            "vsep",
            "chomp",
            "render",
            "literal",
            "height",
            "minOffset",
            "offset",
            "realLength",
            "prefixed",
            "flush",
            "afterBreak",
            "beforeNonBlank",
            "nowrap",
            "lblock",
            "cblock",
            "rblock",
            "isEmpty",
            "braces",
            "brackets",
            "parens",
            "quotes",
            "doubleQuotes",
            "$$",
            "$+$",
            "<+>",
            "<>",
            "</>",
            "inside",
            "charWidth",
            "updateColumn",
            "blanklines",
            // Constructors (for pattern matching)
            "AfterBreak",
            "BreakingSpace",
            "NewLine",
            "Concat",
            "Text",
            "vfill",
            "hfill",
            // ANSI styling and color (rendered as escape sequences)
            "bold",
            "italic",
            "underlined",
            "strikeout",
            "fg",
            "bg",
            "link",
            "red",
            "green",
            "blue",
            "yellow",
            "cyan",
            "magenta",
            "white",
            "black",
            "renderANSI",
            "replicateChar",
        ],
        "Text.Pandoc.Definition" => &[
            // Core types
            "Pandoc",
            "Meta",
            "MetaValue",
            "Block",
            "Inline",
            "Alignment",
            "ListAttributes",
            "ListNumberStyle",
            "ListNumberDelim",
            "Format",
            "Attr",
            "Target",
            "TableHead",
            "TableBody",
            "TableFoot",
            "Caption",
            "Cell",
            "Row",
            "ColSpec",
            "ColWidth",
            "RowSpan",
            "ColSpan",
            "RowHeadColumns",
            "Citation",
            "CitationMode",
            "MathType",
            "QuoteType",
            // Block constructors
            "Plain",
            "Para",
            "LineBlock",
            "CodeBlock",
            "RawBlock",
            "BlockQuote",
            "OrderedList",
            "BulletList",
            "DefinitionList",
            "Header",
            "HorizontalRule",
            "Table",
            "Figure",
            "Div",
            "Null",
            // Inline constructors
            "Str",
            "Emph",
            "Underline",
            "Strong",
            "Strikeout",
            "Superscript",
            "Subscript",
            "SmallCaps",
            "Quoted",
            "Cite",
            "Code",
            "Space",
            "SoftBreak",
            "LineBreak",
            "Math",
            "RawInline",
            "Link",
            "Image",
            "Note",
            "Span",
            // MetaValue constructors
            "MetaMap",
            "MetaList",
            "MetaString",
            "MetaBool",
            "MetaInlines",
            "MetaBlocks",
            // Enum constructors
            "SingleQuote",
            "DoubleQuote",
            "DisplayMath",
            "InlineMath",
            "AuthorInText",
            "SuppressAuthor",
            "NormalCitation",
            "AlignLeft",
            "AlignRight",
            "AlignCenter",
            "AlignDefault",
            "DefaultStyle",
            "Example",
            "Decimal",
            "LowerRoman",
            "UpperRoman",
            "LowerAlpha",
            "UpperAlpha",
            "DefaultDelim",
            "Period",
            "OneParen",
            "TwoParens",
            "ColWidthDefault",
            // Pattern synonyms
            "SimpleFigure",
            // Record fields
            "citationId",
            "citationPrefix",
            "citationSuffix",
            "citationMode",
            "citationHash",
            "citationNoteNum",
            // Functions
            "nullAttr",
            "nullMeta",
            "pandocTypesVersion",
            "lookupMeta",
            "docTitle",
            "docAuthors",
            "docDate",
            "lookupContext",
        ],
        "Text.Pandoc.Builder" => &[
            "doc",
            "setTitle",
            "setAuthors",
            "setDate",
            "setMeta",
            "deleteMeta",
            "HasMeta",
            "text",
            "str",
            "emph",
            "underline",
            "strong",
            "strikeout",
            "superscript",
            "subscript",
            "smallcaps",
            "singleQuoted",
            "doubleQuoted",
            "cite",
            "codeWith",
            "code",
            "space",
            "softbreak",
            "linebreak",
            "math",
            "displayMath",
            "rawInline",
            "link",
            "linkWith",
            "image",
            "imageWith",
            "note",
            "spanWith",
            "trimInlines",
            "para",
            "plain",
            "lineBlock",
            "codeBlockWith",
            "codeBlock",
            "rawBlock",
            "blockQuote",
            "orderedList",
            "orderedListWith",
            "bulletList",
            "definitionList",
            "header",
            "headerWith",
            "horizontalRule",
            "table",
            "tableWith",
            "simpleTable",
            "figure",
            "figureWith",
            "divWith",
            "Blocks",
            "Inlines",
            "Many",
            "toList",
            "fromList",
            "singleton",
            "isNull",
            "<>",
            "unMany",
            // Table utilities (from pandoc-types Text.Pandoc.Builder)
            "emptyCell",
            "simpleCell",
            "emptyCaption",
            "simpleFigureWith",
            "clipRows",
            "clipColumns",
            "cell",
            "cellWith",
            "simpleCaption",
            "simpleRow",
            "toRow",
            "toColSpec",
            "normalizeTableHead",
            "normalizeTableBody",
            "normalizeTableFoot",
            // Re-exports from Text.Pandoc.Definition
            "Pandoc",
            "Meta",
            "MetaValue",
            "Block",
            "Inline",
            "Alignment",
            "ListAttributes",
            "ListNumberStyle",
            "ListNumberDelim",
            "Format",
            "Attr",
            "Target",
            "TableHead",
            "TableBody",
            "TableFoot",
            "Caption",
            "Cell",
            "Row",
            "ColSpec",
            "ColWidth",
            "RowSpan",
            "ColSpan",
            "RowHeadColumns",
            "Citation",
            "CitationMode",
            "MathType",
            "QuoteType",
            "Plain",
            "Para",
            "LineBlock",
            "CodeBlock",
            "RawBlock",
            "BlockQuote",
            "OrderedList",
            "BulletList",
            "DefinitionList",
            "Header",
            "HorizontalRule",
            "Table",
            "Figure",
            "Div",
            "Null",
            "Str",
            "Emph",
            "Underline",
            "Strong",
            "Strikeout",
            "Superscript",
            "Subscript",
            "SmallCaps",
            "Quoted",
            "Cite",
            "Code",
            "Space",
            "SoftBreak",
            "LineBreak",
            "Math",
            "RawInline",
            "Link",
            "Image",
            "Note",
            "Span",
            "MetaMap",
            "MetaList",
            "MetaString",
            "MetaBool",
            "MetaInlines",
            "MetaBlocks",
            "SingleQuote",
            "DoubleQuote",
            "DisplayMath",
            "InlineMath",
            "AuthorInText",
            "SuppressAuthor",
            "NormalCitation",
            "AlignLeft",
            "AlignRight",
            "AlignCenter",
            "AlignDefault",
            "DefaultStyle",
            "Example",
            "Decimal",
            "LowerRoman",
            "UpperRoman",
            "LowerAlpha",
            "UpperAlpha",
            "DefaultDelim",
            "Period",
            "OneParen",
            "TwoParens",
            "ColWidthDefault",
            "nullAttr",
            "nullMeta",
            "lookupMeta",
            "docTitle",
            "docAuthors",
            "docDate",
            // Pattern synonyms
            "SimpleFigure",
            // Citation record fields
            "citationId",
            "citationPrefix",
            "citationSuffix",
            "citationMode",
            "citationHash",
            "citationNoteNum",
            // ToMetaValue class
            "ToMetaValue",
            "toMetaValue",
        ],
        "Text.Pandoc.Walk" => &["Walkable", "walk", "walkM", "query", "queryM"],
        "Text.Pandoc.MediaBag" => &[
            "MediaBag",
            "emptyMediaBag",
            "insertMedia",
            "lookupMedia",
            "mediaDirectory",
            "mediaItems",
        ],
        "Text.Pandoc.Translations" => &["Term", "Translations", "lookupTerm", "readTranslations"],
        // =====================================================================
        // Parsec stubs
        // =====================================================================
        "Text.Parsec" => &[
            // Re-exports from sub-modules
            "Parsec",
            "ParsecT",
            "Stream",
            "parse",
            "runParser",
            "runParserT",
            "try",
            "char",
            "string",
            "anyChar",
            "letter",
            "digit",
            "space",
            "spaces",
            "newline",
            "satisfy",
            "oneOf",
            "noneOf",
            "many1",
            "manyTill",
            "lookAhead",
            "notFollowedBy",
            "skipMany",
            "skipMany1",
            "option",
            "optionMaybe",
            "optional",
            "choice",
            "count",
            "between",
            "sepBy",
            "sepBy1",
            "endBy",
            "endBy1",
            "eof",
            "anyToken",
            "sepEndBy",
            "sepEndBy1",
            "getState",
            "putState",
            "setState",
            "updateState",
            "modifyState",
            "getPosition",
            "setPosition",
            "getInput",
            "setInput",
            "SourcePos",
            "sourceLine",
            "sourceColumn",
            "sourceName",
            "<?>",
            "label",
            "unexpected",
            "many",
            "skipMany",
            "ParseError",
            "updatePosChar",
            "tokenPrim",
            "errorPos",
            "errorMessages",
        ],
        "Text.Parsec.Char" => &[
            "char",
            "string",
            "anyChar",
            "letter",
            "digit",
            "space",
            "spaces",
            "newline",
            "satisfy",
            "oneOf",
            "noneOf",
            "upper",
            "lower",
            "alphaNum",
            "hexDigit",
            "octDigit",
            "tab",
            "crlf",
            "endOfLine",
        ],
        "Text.Parsec.Combinator" => &[
            "many1",
            "manyTill",
            "lookAhead",
            "notFollowedBy",
            "skipMany",
            "skipMany1",
            "option",
            "optionMaybe",
            "optional",
            "try",
            "choice",
            "count",
            "between",
            "sepBy",
            "sepBy1",
            "endBy",
            "endBy1",
            "chainl1",
            "chainr1",
            "eof",
            "anyToken",
            "sepEndBy",
            "sepEndBy1",
        ],
        "Text.Parsec.Prim" => &[
            "Parsec",
            "ParsecT",
            "Stream",
            "runParser",
            "runParserT",
            "parse",
            "getState",
            "putState",
            "updateState",
            "modifyState",
            "getPosition",
            "setPosition",
            "getInput",
            "setInput",
            "try",
            "unexpected",
            "label",
            "<?>",
            "token",
            "tokens",
            "tokenPrim",
            "many",
            "skipMany",
            "parserFail",
        ],
        "Text.Parsec.Pos" => &[
            "SourcePos",
            "sourceLine",
            "sourceColumn",
            "sourceName",
            "newPos",
            "initialPos",
            "incSourceLine",
            "incSourceColumn",
            "setSourceLine",
            "setSourceColumn",
            "setSourceName",
            "SourceName",
            "updatePosChar",
            "updatePosString",
        ],
        "Text.Parsec.Error" => &[
            "ParseError",
            "Message",
            "errorPos",
            "errorMessages",
            "showErrorMessages",
            "messageString",
            "newErrorMessage",
            "newErrorUnknown",
        ],
        "Text.Parsec.String" | "Text.Parsec.Text" => &["Parser", "GenParser"],
        // =====================================================================
        // HTML TagSoup stubs
        // =====================================================================
        "Text.HTML.TagSoup" => &[
            "Tag",
            "TagOpen",
            "TagClose",
            "TagText",
            "TagComment",
            "TagWarning",
            "TagPosition",
            "parseTags",
            "parseTagsOptions",
            "renderTags",
            "renderTagsOptions",
            "isTagOpen",
            "isTagClose",
            "isTagOpenName",
            "isTagCloseName",
            "isTagText",
            "isTagComment",
            "isTagWarning",
            "isTagPosition",
            "fromAttrib",
            "fromTagText",
            "innerText",
            "canonicalizeTags",
            "sections",
            "partitions",
            "~==",
            "~/=",
            // RenderOptions
            "RenderOptions",
            "renderOptions",
            "optMinimize",
            "optRawTag",
            "optEscape",
            // ParseOptions (Readers.HTML updates the defaults record)
            "ParseOptions",
            "parseOptions",
            "optTagPosition",
            "optTagWarning",
            "optEntityData",
        ],
        "Text.HTML.TagSoup.Tree" => &[
            "TagTree",
            "tagTree",
            "flattenTree",
            "universeTree",
            "TagBranch",
            "TagLeaf",
        ],
        // =====================================================================
        // TagSoup Entity stubs
        // =====================================================================
        "Text.HTML.TagSoup.Entity" => &[
            "lookupEntity",
            "lookupNamedEntity",
            "lookupNumericEntity",
            "escapeXML",
            "xmlEntities",
            "htmlEntities",
        ],
        // =====================================================================
        // Commonmark stubs
        // =====================================================================
        "Commonmark" | "Commonmark.Entity" | "Commonmark.Extensions" => &[
            "lookupEntity",
            "pEntity",
            "unEntity",
            "commonmark",
            "defaultSyntaxSpec",
            "SyntaxSpec",
            "gfmExtensions",
            // HasAttributes class
            "HasAttributes",
            "addAttributes",
            // Readers.CommonMark surface
            "parseCommonmarkWith",
            "tokenize",
            "tokPos",
            "ParseError",
            "Tok",
            "TokType",
            "SourcePos",
            // commonmark re-exports parsec's SourcePos accessors, and
            // Readers.CommonMark uses them without listing them in its
            // `Text.Pandoc.Parsing` import.
            "sourceName",
            "sourceLine",
            "sourceColumn",
            // Commonmark.Extensions syntax specs
            "alertSpec",
            "attributesSpec",
            "autoIdentifiersSpec",
            "autoIdentifiersAsciiSpec",
            "autolinkSpec",
            "bracketedSpanSpec",
            "definitionListSpec",
            "emojiSpec",
            "fancyListSpec",
            "fencedDivSpec",
            "footnoteSpec",
            "hardLineBreaksSpec",
            "implicitHeadingReferencesSpec",
            "mathSpec",
            "pipeTableSpec",
            "rawAttributeSpec",
            "rebaseRelativePathsSpec",
            "smartPunctuationSpec",
            "strikethroughSpec",
            "subscriptSpec",
            "superscriptSpec",
            "taskListSpec",
            "wikilinksSpec",
            "TitleBeforePipe",
            "TitleAfterPipe",
        ],
        // =====================================================================
        // Pandoc XML.Light stubs
        // =====================================================================
        "Text.Pandoc.XML.Light"
        | "Text.Pandoc.XML.Light.Types"
        | "Text.Pandoc.XML.Light.Proc"
        | "Text.Pandoc.XML.Light.Output" => &[
            "Element",
            "Content",
            "CData",
            "CDataKind",
            "QName",
            "Attr",
            "Line",
            "Node",
            "node",
            "elName",
            "elAttribs",
            "elContent",
            "elChildren",
            "elLine",
            "qName",
            "qURI",
            "qPrefix",
            "cdVerbatim",
            "cdData",
            "cdLine",
            "attrKey",
            "attrVal",
            "unqual",
            "unode",
            "blank_element",
            "blank_cdata",
            "add_attr",
            "add_attrs",
            "findAttr",
            "lookupAttr",
            "lookupAttrBy",
            "findElement",
            "findElements",
            "findChild",
            "findChildren",
            "filterChildren",
            "filterChildrenName",
            "filterChild",
            "filterChildName",
            "filterElement",
            "filterElements",
            "unode",
            "filterElementName",
            "filterElementsName",
            "findAttrBy",
            "strContent",
            "showElement",
            "showContent",
            "ppElement",
            "ppTopElement",
            "ppContent",
            "showTopElement",
            "showQName",
            "parseXML",
            "parseXMLElement",
            "parseXMLContents",
            "parseXMLContentsWithEntities",
            "onlyElems",
            "elsByTag",
            "Elem",
            "Text",
            "CRef",
            "CDataText",
            "CDataVerbatim",
            "CDataRaw",
            // xml-light <-> pandoc element conversions
            "fromXLElement",
            "toXLElement",
        ],
        // =====================================================================
        // Data.Bifunctor, Data.Tree, Data.Containers.ListUtils
        // =====================================================================
        "Data.Bifunctor" => &["Bifunctor", "bimap", "first", "second"],
        "Data.Tree" => &[
            "Tree",
            "Node",
            "Forest",
            "rootLabel",
            "subForest",
            "foldTree",
            "flatten",
            "levels",
            "unfoldTree",
            "unfoldForest",
            "drawTree",
            "drawForest",
        ],
        "Data.Containers.ListUtils" => &["nubOrd", "nubOrdOn", "nubInt", "nubIntOn"],
        // =====================================================================
        // Safe / Safe.Foldable stubs
        // =====================================================================
        "Safe" => &[
            "headMay",
            "headDef",
            "headNote",
            "tailMay",
            "tailDef",
            "tailNote",
            "tailSafe",
            "initMay",
            "initDef",
            "initNote",
            "initSafe",
            "lastMay",
            "lastDef",
            "lastNote",
            "minimumMay",
            "maximumMay",
            "readMay",
            "readDef",
            "readNote",
            "atMay",
            "atDef",
            "atNote",
            "fromJustDef",
            "fromJustNote",
            "toEnumMay",
            "succMay",
            "predMay",
            "lookupJustDef",
            "lookupJustNote",
            "findJustDef",
            "findJustNote",
            "abort",
        ],
        "Safe.Foldable" => &[
            "foldl1May",
            "foldr1May",
            "minimumMay",
            "maximumMay",
            "minimumByMay",
            "maximumByMay",
            "maximumBounded",
            "minimumBounded",
            "findJust",
            "findJustDef",
            "findJustNote",
        ],
        // =====================================================================
        // DocTemplates stubs
        // =====================================================================
        "Text.DocTemplates" => &[
            "Template",
            "Context",
            "Val",
            // Val constructors
            "SimpleVal",
            "MapVal",
            "ListVal",
            "BoolVal",
            "NullVal",
            "compileTemplate",
            "renderTemplate",
            "applyTemplate",
            "compileTemplateFile",
            "toVal",
            "fromVal",
            "toContext",
            "WithDefaultPartials",
            "WithPartials",
            "runWithDefaultPartials",
            "runWithPartials",
            "TemplateMonad",
            "TemplateTarget",
            "ToContext",
            "FromContext",
            "lookupContext",
            "unContext",
        ],
        // Writers.HTML's variable-substituted table of contents walks the
        // template AST via `import qualified Text.DocTemplates.Internal as DT`.
        "Text.DocTemplates.Internal" => &[
            "Template",
            "ToContext",
            "FromContext",
            "renderTemplate",
            "compileTemplate",
            "Literal",
            "Interpolate",
            "Conditional",
            "Iterate",
            "Nested",
            "Partial",
            "Concat",
            "Empty",
            "Variable",
            "varParts",
            "varPipes",
            "Context",
            "Val",
            "SimpleVal",
            "MapVal",
            "ListVal",
            "BoolVal",
            "NullVal",
            "unContext",
            "Pipe",
        ],
        // =====================================================================
        // Skylighting stubs
        // =====================================================================
        "Skylighting" | "Skylighting.Types" => &[
            "Syntax",
            "SyntaxMap",
            "Token",
            "TokenType",
            "SourceLine",
            "TokenStyle",
            "Style",
            "Color",
            "defaultSyntaxMap",
            "lookupSyntax",
            "parseTheme",
            // Syntax record fields
            "sName",
            "sShortname",
            "sAuthor",
            "sVersion",
            "sLicense",
            "sExtensions",
            "sContexts",
            "defaultStyle",
            "pygments",
            "kate",
            "espresso",
            "tango",
            "haddock",
            "monochrome",
            "breezeDark",
            "zenburn",
            "formatHtmlBlock",
            "formatHtmlInline",
            "formatHtml4Block",
            "formatHtml4Inline",
            "formatLaTeXBlock",
            "formatLaTeXInline",
            "formatConTeXtBlock",
            "formatConTeXtInline",
            "formatANSI",
            "styleToCss",
            "styleToLaTeX",
            "styleToConTeXt",
            "tokenize",
            "TokenizerConfig",
            "defaultTokenizerConfig",
            "syntaxesByExtension",
            "syntaxesByFilename",
            // FormatOptions and record fields
            "FormatOptions",
            "defaultFormatOpts",
            "startNumber",
            "lineAnchors",
            "numberLines",
            "lineIdPrefix",
            "codeClasses",
            "containerClasses",
            // Token type constructors
            "NormalTok",
            "KeywordTok",
            "DataTypeTok",
            "DecValTok",
            "BaseNTok",
            "FloatTok",
            "CharTok",
            "StringTok",
            "CommentTok",
            "OtherTok",
            "AlertTok",
            "FunctionTok",
            "RegionMarkerTok",
            "ErrorTok",
            "AnnotationTok",
            "AttributeTok",
            "InformationTok",
            "WarningTok",
            "ConstantTok",
            "SpecialCharTok",
            "VerbatimStringTok",
            "SpecialStringTok",
            "ImportTok",
            "DocumentationTok",
            "PreprocessorTok",
            "ExtensionTok",
            "OperatorTok",
            "BuiltInTok",
            "VariableTok",
            "ControlFlowTok",
            "CommentVarTok",
            // Style fields
            "backgroundColor",
            "defaultColor",
            "lineNumberColor",
            "lineNumberBackgroundColor",
            "tokenStyles",
            // TokenStyle default value and record fields
            "defStyle",
            "tokenColor",
            "tokenBackground",
            "tokenBold",
            "tokenItalic",
            "tokenUnderline",
            // Color conversions
            "fromColor",
            "toColor",
            // Color constructor (Writers.Ms's `hexColor (RGB r g b)`)
            "RGB",
        ],
        "Skylighting.Parser" => &[
            "addSyntaxDefinition",
            "parseSyntaxDefinition",
            "parseSyntaxDefinitionFromString",
        ],
        // =====================================================================
        // Data.Time stubs
        // =====================================================================
        "Data.Time" | "Data.Time.Clock" => &[
            "UTCTime",
            "NominalDiffTime",
            "DiffTime",
            "getCurrentTime",
            "addUTCTime",
            "diffUTCTime",
            "secondsToNominalDiffTime",
            "nominalDiffTimeToSeconds",
            // Re-exports from Data.Time.Calendar
            "Day",
            "fromGregorian",
            "toGregorian",
            "addDays",
            "diffDays",
            "showGregorian",
            "addGregorianMonthsClip",
            "addGregorianYearsClip",
            // Re-exports from Data.Time.Format
            "formatTime",
            "parseTimeM",
            "defaultTimeLocale",
            "iso8601DateFormat",
            "rfc822DateFormat",
            "FormatTime",
            "ParseTime",
            "TimeLocale",
            // Re-exports from Data.Time.LocalTime
            "LocalTime",
            "ZonedTime",
            "TimeZone",
            "TimeOfDay",
            "utcToLocalTime",
            "localTimeToUTC",
            "getCurrentTimeZone",
            "utc",
            "zonedTimeToUTC",
            "utcToZonedTime",
            // Record field accessors
            "zonedTimeToLocalTime",
            "zonedTimeZone",
            "localDay",
            "localTimeOfDay",
            "todHour",
            "todMin",
            "todSec",
            "getZonedTime",
        ],
        "Data.Time.Clock.POSIX" => &[
            "POSIXTime",
            "posixSecondsToUTCTime",
            "utcTimeToPOSIXSeconds",
            "getPOSIXTime",
        ],
        "Data.Time.Format" => &[
            "formatTime",
            "parseTimeM",
            "defaultTimeLocale",
            "iso8601DateFormat",
            "rfc822DateFormat",
            "FormatTime",
            "ParseTime",
            "TimeLocale",
        ],
        "Data.Time.Calendar" => &[
            "Day",
            "fromGregorian",
            "toGregorian",
            "addDays",
            "diffDays",
            "showGregorian",
            "addGregorianMonthsClip",
            "addGregorianYearsClip",
        ],
        "Data.Time.LocalTime" => &[
            "LocalTime",
            "ZonedTime",
            "TimeZone",
            "TimeOfDay",
            "utcToLocalTime",
            "localTimeToUTC",
            "getCurrentTimeZone",
            "utc",
            "zonedTimeToUTC",
            "utcToZonedTime",
            "zonedTimeToLocalTime",
            "localDay",
            "localTimeOfDay",
            "todHour",
            "todMin",
            "todSec",
        ],
        // =====================================================================
        // Codec.Archive.Zip stubs
        // =====================================================================
        "Codec.Archive.Zip" => &[
            "Archive",
            "Entry",
            "CompressionMethod",
            "toArchive",
            "toArchiveOrFail",
            "extractFilesFromArchive",
            "ZipOption",
            "OptRecursive",
            "OptDestination",
            "OptVerbose",
            "OptLocation",
            "fromArchive",
            "toEntry",
            "fromEntry",
            "findEntryByPath",
            "filesInArchive",
            "zEntries",
            "addEntryToArchive",
            "deleteEntryFromArchive",
            "emptyArchive",
            "eRelativePath",
            "eCompressedData",
            "eUncompressedSize",
            "Deflate",
            "NoCompression",
        ],
        // =====================================================================
        // Text.TeXMath stubs
        // =====================================================================
        "Text.TeXMath" | "Text.TeXMath.Types" => &[
            "Exp",
            "TextType",
            "Alignment",
            "DisplayType",
            "readTeX",
            "writeMathML",
            "writeTeX",
            "writeLaTeX",
            "writeOMML",
            "readMathML",
            "readOMML",
            "writePandoc",
            "writeTypst",
            "writeEqn",
            // Exp/Alignment/FractionType/InEDelimited ctors Readers.Typst.Math
            // builds (beyond the read/write functions above)
            "EGrouped",
            "EDelimited",
            "EFraction",
            "ESub",
            "ESuper",
            "ESubsup",
            "EOver",
            "EUnder",
            "EUnderover",
            "ESqrt",
            "ERoot",
            "EPhantom",
            "EBoxed",
            "EScaled",
            "EText",
            "ESpace",
            "EArray",
            "EStyled",
            "TUnder",
            "TOver",
            "Accent",
            "AlignLeft",
            "AlignRight",
            "AlignCenter",
            "NormalFrac",
            "NoLineFrac",
            "InlineFrac",
            "RatioFrac",
            "LExact",
            "LPt",
            "LEm",
            "Pun",
            "TextNormal",
            "TextBold",
            "TextItalic",
            "TextMonospace",
            "TextSansSerif",
            "TextDoubleStruck",
            "TextScript",
            "TextFraktur",
            "TextBoldItalic",
            "TextSansSerifBold",
            "TextBoldScript",
            "TextBoldFraktur",
            "TextSansSerifItalic",
            "TextSansSerifBoldItalic",
            "DisplayBlock",
            "DisplayInline",
            "Grouped",
            "ESymbol",
            "ENumber",
            "EIdentifier",
            "EMathOperator",
            "EText",
            "EDelimited",
            "EStyled",
            "ESub",
            "ESuper",
            "ESubsup",
            "EOver",
            "EUnder",
            "EUnderover",
            "EPhantom",
            "EBoxed",
            "EFraction",
            "ERoot",
            "ESqrt",
            "EScaled",
            "EArray",
            "ESpace",
            "TextNormal",
            "TextBold",
            "TextItalic",
            "TextMonospace",
            "TextSansSerif",
            "TextDoubleStruck",
            "TextScript",
            "TextFraktur",
            "TextBoldItalic",
            "TextSansSerifBold",
            "TextSansSerifBoldItalic",
            "TextBoldScript",
            "TextBoldFraktur",
            "TextSansSerifItalic",
        ],
        // =====================================================================
        // Data.Attoparsec stubs
        // =====================================================================
        "Data.Attoparsec.ByteString" => &[
            "Parser",
            "Result",
            "IResult",
            "parse",
            "parseOnly",
            "feed",
            "string",
            "word8",
            "anyWord8",
            "satisfy",
            "satisfyWith",
            "take",
            "takeWhile",
            "takeWhile1",
            "takeTill",
            "skipWhile",
            "takeByteString",
            "takeLazyByteString",
            "notWord8",
            "inClass",
            "notInClass",
            "try",
            "choice",
            "count",
            "option",
            "many'",
            "many1'",
            "manyTill'",
            "sepBy",
            "sepBy'",
            "sepBy1",
            "sepBy1'",
            "skipMany",
            "skipMany1",
            "eitherP",
            "match",
            "endOfInput",
            "atEnd",
            "Partial",
            "Done",
            "Fail",
        ],
        "Data.Attoparsec.ByteString.Char8" => &[
            "Parser",
            "Result",
            "IResult",
            "parse",
            "parseOnly",
            "char8",
            "anyChar",
            "satisfy",
            "satisfyWith",
            "char",
            "notChar",
            "digit",
            "letter_iso8859_15",
            "letter_ascii",
            "space",
            "isDigit",
            "isAlpha_iso8859_15",
            "isAlpha_ascii",
            "isSpace",
            "decimal",
            "hexadecimal",
            "double",
            "number",
            "rational",
            "signed",
            "scientific",
            "string",
            "stringCI",
            "take",
            "takeWhile",
            "takeWhile1",
            "takeTill",
            "skipWhile",
            "skipSpace",
            "endOfLine",
            "endOfInput",
            "atEnd",
            "try",
            "match",
            "scan",
            "choice",
            "count",
            "option",
            "many'",
            "many1'",
            "manyTill'",
            "many1",
            "manyTill",
            "sepBy",
            "sepBy'",
            "sepBy1",
            "sepBy1'",
            "Partial",
            "Done",
            "Fail",
            "inClass",
            "notInClass",
        ],
        "Data.Attoparsec.Text" => &[
            "Parser",
            "Result",
            "IResult",
            "parse",
            "parseOnly",
            "feed",
            "char",
            "anyChar",
            "satisfy",
            "satisfyWith",
            "notChar",
            "string",
            "stringCI",
            "take",
            "takeWhile",
            "takeWhile1",
            "takeTill",
            "takeText",
            "skipWhile",
            "skipSpace",
            "decimal",
            "hexadecimal",
            "double",
            "number",
            "rational",
            "signed",
            "scientific",
            "endOfLine",
            "endOfInput",
            "atEnd",
            "try",
            "match",
            "scan",
            "choice",
            "count",
            "option",
            "many'",
            "many1'",
            "manyTill'",
            "many1",
            "manyTill",
            "sepBy",
            "sepBy'",
            "sepBy1",
            "sepBy1'",
            "Partial",
            "Done",
            "Fail",
            "inClass",
            "notInClass",
        ],
        // =====================================================================
        // Text.Collate stubs
        // =====================================================================
        "Text.Collate" | "Text.Collate.Lang" => &[
            "Lang",
            "parseLang",
            "renderLang",
            // Lang record fields
            "langLanguage",
            "langScript",
            "langRegion",
            "langVariants",
            "langExtensions",
            "langPrivateUse",
            "Collator",
            "collate",
            "sortBy",
            "rootCollator",
            "collatorFor",
        ],
        // =====================================================================
        // Data.Generics (SYB) stubs
        // =====================================================================
        "Data.Generics" => &[
            "Data",
            "Typeable",
            "Generic",
            "everywhere",
            "everywhere'",
            "everything",
            "mkT",
            "mkQ",
            "mkM",
            "extQ",
            "extT",
            "gmapQ",
            "gmapT",
            "gmapM",
            "toConstr",
            "gunfold",
            "dataTypeOf",
            "listify",
            "everywhereM",
        ],
        // =====================================================================
        // Commonmark.Pandoc stubs
        // =====================================================================
        "Commonmark.Pandoc" => &[
            "commonmarkToNode",
            "nodeToBlocks",
            "nodeToInlines",
            "Cm",
            "unCm",
        ],
        // =====================================================================
        // Text.Pandoc.Generic stubs (internal module)
        // =====================================================================
        "Text.Pandoc.Generic" => &["bottomUp", "topDown", "queryWith"],
        // =====================================================================
        // System extras stubs
        // =====================================================================
        "System.Random" => &[
            "StdGen",
            "Random",
            "RandomGen",
            "randomRIO",
            "randomIO",
            "randomR",
            "random",
            "mkStdGen",
            "newStdGen",
            "getStdGen",
            "setStdGen",
            "randoms",
            "randomRs",
            "split",
            "next",
            "genRange",
        ],
        "System.Console.GetOpt" => &[
            "OptDescr",
            "ArgDescr",
            "ArgOrder",
            "Option",
            "NoArg",
            "ReqArg",
            "OptArg",
            "Permute",
            "RequireOrder",
            "ReturnInOrder",
            "getOpt",
            "getOpt'",
            "usageInfo",
        ],
        "System.CPUTime" => &["getCPUTime", "cpuTimePrecision"],
        "System.FilePath.Windows" => &[
            "takeExtension",
            "takeBaseName",
            "takeDirectory",
            "takeFileName",
            "replaceExtension",
            "dropExtension",
            "addExtension",
            "hasExtension",
            "splitExtension",
            "splitFileName",
            "splitPath",
            "joinPath",
            "combine",
            "</>",
            "<.>",
            "splitDirectories",
            "normalise",
            "makeRelative",
            "isRelative",
            "isAbsolute",
            "pathSeparator",
            "searchPathSeparator",
            "extSeparator",
        ],
        "System.Posix.IO" => &[
            "openFd",
            "closeFd",
            "fdRead",
            "fdWrite",
            "dupTo",
            "dup",
            "setFdOption",
            "queryFdOption",
            "stdInput",
            "stdOutput",
            "stdError",
        ],
        "System.Posix.Terminal" => &[
            "queryTerminal",
            "getTerminalName",
            "TerminalAttributes",
            "getTerminalAttributes",
            "setTerminalAttributes",
        ],
        // =====================================================================
        // Data extras stubs
        // =====================================================================
        "Data.Vector" => &[
            "Vector",
            "empty",
            "singleton",
            "null",
            "length",
            "head",
            "last",
            "tail",
            "init",
            "fromList",
            "toList",
            "map",
            "filter",
            "foldl",
            "foldl'",
            "foldr",
            "zip",
            "zipWith",
            "unzip",
            "concat",
            "cons",
            "snoc",
            "take",
            "drop",
            "splitAt",
            "replicate",
            "generate",
            "(!)",
            "(!?)",
            "freeze",
            "thaw",
            "imap",
            "imapM_",
            "forM_",
            "mapM_",
            "uncons",
        ],
        "Data.List.Split" => &[
            "splitOn",
            "splitWhen",
            "splitOneOf",
            "chunksOf",
            "splitPlaces",
            "endBy",
            "wordsBy",
            "linesBy",
            "split",
            "Splitter",
            "onSublist",
            "whenElt",
            "keepDelimsL",
            "keepDelimsR",
            "condense",
            "dropInitBlank",
            "dropFinalBlank",
            "dropInnerBlanks",
            "dropBlanks",
        ],
        "Data.Aeson.Encode.Pretty" => &[
            "encodePretty",
            "encodePretty'",
            "encodePrettyToTextBuilder",
            "Config",
            "defConfig",
            "confIndent",
            "confCompare",
            "confNumFormat",
            "keyOrder",
            "Indent",
            "Spaces",
            "Tab",
            // NumberFormat and its constructors
            "NumberFormat",
            "Generic",
            "Decimal",
            "Scientific",
            "Custom",
        ],
        "Data.Aeson.TH" => &[
            "deriveJSON",
            "deriveToJSON",
            "deriveFromJSON",
            "defaultOptions",
            "fieldLabelModifier",
            "constructorTagModifier",
            "omitNothingFields",
            "allNullaryToStringTag",
            "Options",
            "SumEncoding",
            "TaggedObject",
            "UntaggedValue",
            "ObjectWithSingleField",
            "TwoElemArray",
            "camelTo2",
        ],
        "Data.Yaml" => &[
            "encode",
            "decode",
            "decodeEither",
            "decodeFileEither",
            "decodeThrow",
            "decodeFileThrow",
            "decodeEither'",
            "decodeAllEither'",
            "ParseException",
            "AesonException",
            "prettyPrintParseException",
            "ToJSON",
            "FromJSON",
        ],
        "Data.Ipynb" => &[
            "Notebook",
            "Cell",
            "CellType",
            "Output",
            "Source",
            "decodeNotebook",
            "encodeNotebook",
            "CodeCell",
            "MarkdownCell",
            "RawCell",
            // Readers.Ipynb / Writers.Ipynb surface
            "Heading",
            "Markdown",
            "Raw",
            "Code",
            "notebookMetadata",
            "notebookFormat",
            "notebookCells",
            "cellId",
            "cellType",
            "cellSource",
            "cellMetadata",
            "cellAttachments",
            "unSource",
            "JSONMeta",
            "unJSONMeta",
            "MimeType",
            "MimeData",
            "MimeBundle",
            "unMimeBundle",
            "MimeAttachments",
            "unMimeAttachments",
            "TextualData",
            "JsonData",
            "BinaryData",
            "Stream",
            "DisplayData",
            "ExecuteResult",
            "Err",
            "streamName",
            "streamText",
            "displayData",
            "displayMetadata",
            "executeCount",
            "executeData",
            "executeMetadata",
            "errName",
            "errValue",
            "errTraceback",
            "breakLines",
        ],
        "Data.ByteString.Base64" => &["encode", "decode", "decodeLenient"],
        "Data.ByteString.Base64.Lazy" => &["encode", "decode", "decodeLenient"],
        "Data.Text.Normalize" => &[
            "normalize",
            "NormalizationMode",
            "NFC",
            "NFD",
            "NFKC",
            "NFKD",
        ],
        "Data.FileEmbed" => &[
            "embedFile",
            "embedDir",
            "embedStringFile",
            "makeRelativeToProject",
        ],
        // =====================================================================
        // Control extras stubs
        // =====================================================================
        "Control.Monad.Catch" => &[
            "MonadThrow",
            "MonadCatch",
            "MonadMask",
            "throwM",
            "catch",
            "catchAll",
            "try",
            "tryJust",
            "handle",
            "handleAll",
            "bracket",
            "bracket_",
            "finally",
            "onException",
            "mask",
            "uninterruptibleMask",
            "SomeException",
            "Exception",
        ],
        "Control.Monad.RWS" => &[
            "RWS", "RWST", "runRWS", "evalRWS", "execRWS", "runRWST", "evalRWST", "execRWST",
            "ask", "asks", "tell", "get", "put", "modify", "reader", "writer", "state",
        ],
        // =====================================================================
        // Crypto.Hash stubs
        // =====================================================================
        "Crypto.Hash" => &[
            "Digest",
            "SHA1",
            "SHA256",
            "MD5",
            "hash",
            "hashlazy",
            "hashWith",
            "digestToHexByteString",
            "HashAlgorithm",
            "Context",
            "hashInit",
            "hashUpdate",
            "hashFinalize",
        ],
        // =====================================================================
        // Citeproc stubs
        // =====================================================================
        "Citeproc" => &[
            "citeproc",
            "evalStyle",
            "processStyle",
            "Citation",
            "CitationItem",
            "Reference",
            "Style",
            "Locale",
            "Lang",
            "parseLang",
            "renderLang",
            "Result",
            "resultBibliography",
            "resultCitations",
            "CiteprocError",
            "prettyCiteprocError",
            "ItemId",
            "unItemId",
            "Val",
            "TextVal",
            "FancyVal",
            "NamesVal",
            "DateVal",
            "Date",
            "DateParts",
            "toVariable",
            "referenceId",
            "referenceType",
            "referenceVariables",
            // CitationItemType constructors (Readers.EndNote sets
            // `citationItemType = Citeproc.NormalCite`)
            "CitationItemType",
            "NormalCite",
            "AuthorOnly",
            "SuppressAuthor",
            // Citation/CitationItem accessors (Readers.Docx builds citations)
            "citationId",
            "citationNoteNumber",
            "citationItems",
            "citationItemId",
            "citationItemLabel",
            "citationItemLocator",
            "citationItemType",
            "citationItemPrefix",
            "citationItemSuffix",
            "citationItemData",
            // Text.Pandoc.Citeproc's `import Citeproc` surface
            "parseStyle",
            "mergeLocales",
            "getLocale",
            "rawDateEDTF",
            "styleOptions",
            "styleIsNoteStyle",
            "styleLineSpacing",
            "styleHangingIndent",
            "styleEntrySpacing",
            "resultWarnings",
            "NumVal",
            "SubstitutedVal",
            "movePunctuationInsideQuotes",
            "localePunctuationInQuote",
            "defaultCiteprocOptions",
            "dateParts",
            "dateLiteral",
            "dateCirca",
            "CiteprocParseError",
            "addTextCase",
            "TextCase",
            "TitleCase",
            "SentenceCase",
            "CapitalizeFirst",
            "CapitalizeAll",
            "Lowercase",
            "Uppercase",
            // CiteprocOutput class methods
            "toText",
            "fromText",
            "dropTextWhile",
            "dropTextWhileEnd",
            "addFontVariant",
            "addFontStyle",
            "addFontWeight",
            "addQuotes",
            "inNote",
            "mapText",
            "localizeQuotes",
        ],
        "Citeproc.Types" => &[
            "Reference",
            "Val",
            "ItemId",
            "CiteprocOutput",
            "Name",
            "Date",
            "DateParts",
            "Variable",
            "Lang",
            "Locale",
            "Style",
            "Citation",
            "CitationItem",
            "NormalCitation",
            "AuthorOnly",
            "SuppressAuthor",
            "Formatted",
            "unFormatted",
            // Reference field accessors
            "referenceId",
            "referenceType",
            "referenceVariables",
            // Name field accessors
            "nameFamily",
            "nameGiven",
            "nameDroppingParticle",
            "nameNonDroppingParticle",
            "nameSuffix",
            "nameLiteral",
            "nameCommaSuffix",
            "nameStaticOrdering",
            // Date field accessors
            "dateLiteral",
            "dateParts",
            "dateCirca",
            // Val constructors
            "TextVal",
            "FancyVal",
            "NumVal",
            "NamesVal",
            "DateVal",
            // Val/Reference functions
            "lookupVariable",
            "valToText",
            "valToNumber",
            "unItemId",
            // Conversion functions
            "toVariable",
            "fromVariable",
            // Date utilities
            "rawDateEDTF",
            "emptyDate",
            // Variable sets
            "dateVariables",
            "nameVariables",
            // extractParticles helper
            "extractParticles",
            // Locale accessors
            "localeTerms",
            "localeLanguage",
            // Lang (Text.Collate.Lang re-exports)
            "parseLang",
            "renderLang",
            "langLanguage",
            "langRegion",
            "langScript",
            "langVariants",
            // Text-case transforms (Citeproc.CaseTransform re-exports)
            "addTextCase",
            "TextCase",
            "TitleCase",
            "SentenceCase",
            "Lowercase",
            "Uppercase",
            "CapitalizeFirst",
            "CapitalizeAll",
            // Val constructor for substituted variables
            "SubstitutedVal",
        ],
        "Citeproc.Pandoc" => &["citeproc", "getReferences", "getStyle", "CiteprocOutput"],
        "Citeproc.Locale" => &["Locale", "getLocale", "mergeLocales", "lookupTerm"],
        "Citeproc.CslJson" => &[
            "readCslJson",
            "writeCslJson",
            "parseCslJson",
            "renderCslJson",
            "CslJson",
            "CslText",
            "CslEmpty",
            "CslConcat",
            "CslQuoted",
            "CslItalic",
            "CslNormal",
            "CslBold",
            "CslUnderline",
            "CslNoDecoration",
            "CslSmallCaps",
            "CslBaseline",
            "CslSub",
            "CslSup",
            "CslNoCase",
            "CslDiv",
            "CslLink",
        ],
        // =====================================================================
        // XML / Emoji stubs
        // =====================================================================
        "Text.XML.Light" => &[
            "Element",
            "Content",
            "CData",
            "CDataKind",
            "QName",
            "Attr",
            "elName",
            "elAttribs",
            "elContent",
            "elChildren",
            "qName",
            "qURI",
            "qPrefix",
            "cdVerbatim",
            "cdData",
            "attrKey",
            "attrVal",
            "unqual",
            "unode",
            "blank_element",
            "blank_cdata",
            "add_attr",
            "add_attrs",
            "findAttr",
            "lookupAttr",
            "findChild",
            "findChildren",
            "filterChildren",
            "strContent",
            "showElement",
            "showContent",
            "ppElement",
            "ppTopElement",
            // Text.XML.Light re-exports the config pretty-printer from
            // Text.XML.Light.Output
            "ppcElement",
            "ppcContent",
            "ppcTopElement",
            "defaultConfigPP",
            "useShortEmptyTags",
            "parseXML",
            "onlyElems",
            "Elem",
            "Text",
            "CRef",
            "CDataText",
            "CDataVerbatim",
            "CDataRaw",
        ],
        "Text.Emoji" => &[
            "emojis",
            "emojiFromAlias",
            "aliasesFromEmoji",
            "replaceEmojis",
            "emojisToAliases",
        ],
        // =====================================================================
        // Data.Array stubs
        // =====================================================================
        "Data.Array" | "Data.Array.IArray" => &[
            "Array",
            "Ix",
            "IArray",
            "array",
            "listArray",
            "accumArray",
            "(!)",
            "bounds",
            "indices",
            "elems",
            "assocs",
            "accum",
            "ixmap",
            "amap",
            "range",
            "index",
            "inRange",
            "rangeSize",
        ],
        "Data.Array.MArray" => &[
            "MArray",
            "IOArray",
            "newArray",
            "newArray_",
            "newListArray",
            "readArray",
            "writeArray",
            "getBounds",
            "getElems",
            "getAssocs",
            "freeze",
            "thaw",
            "mapArray",
            "mapIndices",
        ],
        "Data.Array.ST" => &[
            "STArray",
            "runSTArray",
            "newSTArray",
            "readSTArray",
            "writeSTArray",
            "freezeSTArray",
            "thawSTArray",
        ],
        "Data.Array.IO" => &[
            "IOArray",
            "IOUArray",
            "newArray",
            "newArray_",
            "readArray",
            "writeArray",
            "hGetArray",
            "hPutArray",
        ],
        // =====================================================================
        // Control.Monad.RWS.Strict
        // =====================================================================
        "Control.Monad.RWS.Strict" => &[
            "RWS", "RWST", "rws", "runRWS", "evalRWS", "execRWS", "runRWST", "evalRWST",
            "execRWST", "ask", "local", "asks", "tell", "listen", "pass", "censor", "get", "put",
            "modify", "gets",
        ],
        // =====================================================================
        // Network stubs
        // =====================================================================
        "Network.HTTP.Client" | "Network.HTTP.Client.Internal" => &[
            "Manager",
            "newManager",
            "defaultManagerSettings",
            "Request",
            "Response",
            "HttpException",
            "httpLbs",
            "httpNoBody",
            "httpBS",
            "parseRequest",
            "parseRequest_",
            "parseUrlThrow",
            "responseBody",
            "responseStatus",
            "responseHeaders",
            "method",
            "requestBody",
            "requestHeaders",
            "setRequestBodyLBS",
            "setRequestBodyBS",
            "responseTimeoutNone",
            "responseTimeoutMicro",
            "managerResponseTimeout",
            "managerConnCount",
            // Request record field accessors
            "host",
            "port",
            "secure",
            "path",
            "queryString",
            "proxy",
            "redirectCount",
            "checkResponse",
            // Internal functions
            "addProxy",
        ],
        "Network.HTTP.Client.TLS" => &[
            "tlsManagerSettings",
            "newTlsManager",
            "newTlsManagerWith",
            "mkManagerSettings",
        ],
        "Network.HTTP.Types" | "Network.HTTP.Types.Header" | "Network.HTTP.Types.Status" => &[
            "Status",
            "status200",
            "status301",
            "status302",
            "status404",
            "status500",
            "statusCode",
            "statusMessage",
            "Header",
            "HeaderName",
            "RequestHeaders",
            "ResponseHeaders",
            "hContentType",
            "hAccept",
            "hAuthorization",
            "methodGet",
            "methodPost",
            "methodPut",
            "methodDelete",
            "renderQuery",
            "parseQuery",
            "urlEncode",
            "urlDecode",
        ],
        "Network.Mime" => &[
            "defaultMimeLookup",
            "defaultMimeMap",
            "defaultMimeType",
            "MimeType",
            "MimeMap",
            "FileName",
        ],
        "Network.Socket" => &[
            "Socket",
            "SockAddr",
            "SockAddrUnix",
            "SocketType",
            "Family",
            "AF_UNIX",
            "AF_INET",
            "AF_INET6",
            "Stream",
            "Datagram",
            "socket",
            "connect",
            "bind",
            "listen",
            "accept",
            "close",
            "withSocketsDo",
            "gracefulClose",
            "defaultProtocol",
            "setSocketOption",
            "getSocketName",
        ],
        "Network.Connection" => &["TLSSettings", "initConnectionContext", "ConnectionParams"],
        "Network.TLS" | "Network.TLS.Extra" => &[
            "ClientParams",
            "Supported",
            "Shared",
            "defaultParamsClient",
            "supportedCiphers",
            "ciphersuite_default",
            // Record field accessors
            "clientSupported",
            "clientShared",
            "supportedExtendedMainSecret",
            "sharedCAStore",
            "sharedValidationCache",
            // Data constructors
            "AllowEMS",
            "RequireEMS",
            "NoEMS",
            "ValidationCache",
            "ValidationCachePass",
            "ValidationCacheDeny",
        ],
        // =====================================================================
        // Text.Blaze stubs
        // =====================================================================
        "Text.Blaze" | "Text.Blaze.Internal" => &[
            "Markup",
            "MarkupM",
            "Tag",
            "Attribute",
            "AttributeValue",
            "ChoiceString",
            "StaticString",
            // MarkupM constructors
            "Parent",
            "CustomParent",
            "Leaf",
            "CustomLeaf",
            "AddAttribute",
            "AddCustomAttribute",
            "Content",
            "Comment",
            "Append",
            "Empty",
            // ChoiceString constructors
            "Static",
            "String",
            "PreEscaped",
            "External",
            "AppendChoiceString",
            "EmptyChoiceString",
            // Functions
            "toMarkup",
            "toValue",
            "preEscapedToMarkup",
            "string",
            "text",
            "lazyText",
            "textTag",
            "textValue",
            "customAttribute",
            "customParent",
            "customLeaf",
            "(!)",
            "(!?)",
            "contents",
            "getText",
            "ToMarkup",
            "ToValue",
        ],
        // Text.Blaze.Html re-exports the whole Text.Blaze surface in the real
        // blaze-html package — Writers.HTML gets `toValue`/`!`/`customAttribute`
        // etc. from `import Text.Blaze.Html hiding (contents)`.
        "Text.Blaze.Html" => &[
            "Html",
            "toHtml",
            "preEscapedToHtml",
            "preEscapedString",
            "preEscapedText",
            "Markup",
            "MarkupM",
            "Tag",
            "Attribute",
            "AttributeValue",
            "toMarkup",
            "toValue",
            "preEscapedToMarkup",
            "string",
            "text",
            "lazyText",
            "textTag",
            "textValue",
            "stringValue",
            "preEscapedTextValue",
            "customAttribute",
            "customParent",
            "customLeaf",
            "dataAttribute",
            "(!)",
            "(!?)",
            "contents",
            "ToMarkup",
            "ToValue",
        ],
        "Text.Blaze.Html.Renderer.Text" => &["renderHtml"],
        "Text.Blaze.XHtml5" | "Text.Blaze.XHtml1.Transitional" => &[
            "docType",
            "docTypeHtml",
            "html",
            "head",
            "title",
            "body",
            "div",
            "span",
            "p",
            "a",
            "img",
            "br",
            "hr",
            "h1",
            "h2",
            "h3",
            "h4",
            "h5",
            "h6",
            "ul",
            "ol",
            "li",
            "dl",
            "dt",
            "dd",
            "table",
            "thead",
            "tbody",
            "tr",
            "th",
            "td",
            "form",
            "input",
            "button",
            "select",
            "option",
            "textarea",
            "pre",
            "code",
            "blockquote",
            "em",
            "strong",
            "i",
            "b",
            "link",
            "meta",
            "script",
            "style",
            "noscript",
            "sup",
            "sub",
            "small",
            "abbr",
            "cite",
            "q",
            "section",
            "article",
            "nav",
            "aside",
            "header",
            "footer",
            "figure",
            "figcaption",
            "video",
            "audio",
            "source",
            "embed",
            "u",
            "label",
            "customAttribute",
            "customParent",
            "customLeaf",
            "toValue",
            "toHtml",
            "textTag",
            "preEscapedToHtml",
            "stringValue",
            "textValue",
            "object",
            "iframe",
            "main",
            "mark",
            "col",
            "colgroup",
            "tfoot",
            "caption",
            "dfn",
            "kbd",
            "samp",
            "var",
            "del",
            "ins",
            "s",
        ],
        "Text.Blaze.XHtml5.Attributes" | "Text.Blaze.XHtml1.Transitional.Attributes" => &[
            "class_",
            "id",
            "href",
            "src",
            "alt",
            "title",
            "style",
            "type_",
            "name",
            "value",
            "action",
            "method",
            "width",
            "height",
            "colspan",
            "rowspan",
            "rel",
            "target",
            "placeholder",
            "role",
            "lang",
            "dir",
            "tabindex",
            "accesskey",
            "start",
            "defer",
            "async",
            "reversed",
            "download",
            "srcset",
            "controls",
            "autoplay",
            "loop",
            "muted",
            "poster",
            "preload",
            "onclick",
            "checked",
            "disabled",
            "readonly",
            "selected",
            "size",
            "maxlength",
            "min",
            "max",
            "step",
            "pattern",
            "required",
            "charset",
            "content",
            "httpEquiv",
            "media",
            "xmlns",
        ],
        // =====================================================================
        // Djot stubs
        // =====================================================================
        "Djot" => &[
            "parseDjot",
            "renderDjot",
            "renderHtml",
            "parseDoc",
            "ParseOptions",
            "RenderOptions",
            "defaultParseOptions",
            "defaultRenderOptions",
            // SourcePosOption + constructors (Readers/Djot pattern-matches these)
            "SourcePosOption",
            "AllSourcePos",
            "NoSourcePos",
            // Pos + constructors
            "Pos",
            "NoPos",
            "sourcePositions",
            // Re-exported utilities
            "toIdentifier",
        ],
        "Djot.AST" => &[
            // Core types
            "Doc",
            "Block",
            "Blocks",
            "Inline",
            "Inlines",
            "Attr",
            "Node",
            "Section",
            "Caption",
            "Format",
            "Reference",
            "ReferenceMap",
            "NoteMap",
            "OrderedListAttributes",
            "Cell",
            // Block constructors (used in pattern matching by Readers/Djot.hs)
            "Para",
            "Heading",
            "CodeBlock",
            "BlockQuote",
            "BulletList",
            "OrderedList",
            "DefinitionList",
            "TaskList",
            "Table",
            "Div",
            "ThematicBreak",
            "RawBlock",
            // Inline constructors
            "Str",
            "Emph",
            "Strong",
            "Link",
            "Image",
            "Verbatim",
            "RawInline",
            "SoftBreak",
            "HardBreak",
            "Span",
            "Superscript",
            "Subscript",
            "Delete",
            "Insert",
            "Highlight",
            "Quoted",
            "Math",
            "Symbol",
            "FootnoteReference",
            "NonBreakingSpace",
            "UrlLink",
            "EmailLink",
            // Quote / math / alignment / list-style / link-type enums
            "SingleQuotes",
            "DoubleQuotes",
            "DisplayMath",
            "InlineMath",
            "AlignLeft",
            "AlignRight",
            "AlignCenter",
            "AlignDefault",
            "Direct",
            "Section",
            "Decimal",
            "LetterLower",
            "LetterUpper",
            "RomanLower",
            "RomanUpper",
            "RightPeriod",
            "RightParen",
            "LeftRightParen",
            "Loose",
            "Tight",
            "Complete",
            "HeadCell",
            "BodyCell",
            "TaskStatus",
            // Doc record fields (Readers/Djot reads these)
            "docBlocks",
            "docReferences",
            "docFootnotes",
            "docAutoReferences",
            "docAutoIdentifiers",
            // OrderedListAttributes record fields
            "orderedListStart",
            "orderedListStyle",
            "orderedListDelim",
            // Smart constructors / functions (Writers/Djot)
            "para",
            "heading",
            "codeBlock",
            "blockQuote",
            "bulletList",
            "orderedList",
            "definitionList",
            "table",
            "div",
            "thematicBreak",
            "rawBlock",
            "str",
            "emph",
            "strong",
            "link",
            "image",
            "verbatim",
            "rawInline",
            "softBreak",
            "hardBreak",
            "span_",
            "superscript",
            "subscript",
            "delete",
            "highlight",
            "singleQuoted",
            "doubleQuoted",
            "inlineMath",
            "displayMath",
            "section",
            "footnoteReference",
            "urlLink",
            "emailLink",
            "addAttr",
            // Utility/lookup functions
            "lookupReference",
            "lookupNote",
            "insertReference",
            "insertNote",
            "normalizeLabel",
            "inlinesToByteString",
            "unMany",
        ],
        // =====================================================================
        // Data.Scientific
        // =====================================================================
        "Data.Scientific" => &[
            "Scientific",
            "scientific",
            "coefficient",
            "base10Exponent",
            "toRealFloat",
            "fromRealFloat",
            "toDecimalDigits",
            "normalize",
            "toBoundedInteger",
            "toBoundedRealFloat",
            "fromFloatDigits",
            "isFloating",
            "isInteger",
        ],
        // =====================================================================
        // Text.HTML.TagSoup.Match
        // =====================================================================
        "Text.HTML.TagSoup.Match" => &[
            "tagOpen",
            "tagClose",
            "tagText",
            "tagComment",
            "tagOpenLit",
            "tagCloseLit",
            "tagOpenAttr",
            "tagOpenAttrLit",
            "tagOpenAttrNameLit",
            "(~==)",
            "(/~==)",
        ],
        // =====================================================================
        // Data.Text.Lazy.Builder
        // =====================================================================
        "Data.Text.Lazy.Builder" => &[
            "Builder",
            "toLazyText",
            "fromText",
            "fromLazyText",
            "fromString",
            "singleton",
            "flush",
        ],
        // =====================================================================
        // Codec.Compression stubs
        // =====================================================================
        "Codec.Compression.GZip" | "Codec.Compression.Zlib" => &[
            "compress",
            "decompress",
            "compressWith",
            "decompressWith",
            "defaultCompressParams",
            "defaultDecompressParams",
            "CompressParams",
            "DecompressParams",
            "compressLevel",
            "bestCompression",
            "bestSpeed",
            "noCompression",
        ],
        // =====================================================================
        // Codec.Picture stubs
        // =====================================================================
        "Codec.Picture" | "Codec.Picture.Metadata" => &[
            "DynamicImage",
            "Image",
            "PixelRGBA8",
            "PixelRGB8",
            "decodePng",
            "decodeJpeg",
            "decodeGif",
            "decodeImage",
            "decodeImageWithMetadata",
            "readImage",
            "encodePng",
            "encodeJpeg",
            "savePngImage",
            "dynamicMap",
            "imageWidth",
            "imageHeight",
            "Metadatas",
            "Keys",
            "lookup",
            "Width",
            "Height",
            "DpiX",
            "DpiY",
        ],
        // =====================================================================
        // Data.Binary.Get
        // =====================================================================
        "Data.Binary.Get" => &[
            "Get",
            "runGet",
            "runGetOrFail",
            "getWord8",
            "getWord16be",
            "getWord16le",
            "getWord32be",
            "getWord32le",
            "getWord64be",
            "getWord64le",
            "getByteString",
            "getLazyByteString",
            "getRemainingLazyByteString",
            "skip",
            "isEmpty",
            "bytesRead",
            "lookAhead",
        ],
        // =====================================================================
        // Data.CaseInsensitive
        // =====================================================================
        "Data.CaseInsensitive" => &[
            "CI",
            "mk",
            "original",
            "foldedCase",
            "map",
            "FoldCase",
            "foldCase",
        ],
        // =====================================================================
        // System extras
        // =====================================================================
        "System.IO.Temp" => &[
            "withSystemTempFile",
            "withSystemTempDirectory",
            "withTempFile",
            "withTempDirectory",
            "openTempFile",
            "openBinaryTempFile",
            "createTempDirectory",
            "getCanonicalTemporaryDirectory",
        ],
        "System.X509" => &["getSystemCertificateStore", "CertificateStore"],
        "System.FilePath.Glob" => &["glob", "globDir", "globDir1", "compile", "match", "Pattern"],
        "GHC.IO.Exception" => &[
            "IOException",
            "IOError",
            "IOErrorType",
            // IOException record fields
            "ioe_handle",
            "ioe_type",
            "ioe_location",
            "ioe_description",
            "ioe_errno",
            "ioe_filename",
            // IOErrorType constructors
            "AlreadyExists",
            "NoSuchThing",
            "ResourceBusy",
            "ResourceExhausted",
            "EOF",
            "IllegalOperation",
            "PermissionDenied",
            "UserError",
            "UnsatisfiedConstraints",
            "SystemError",
            "ProtocolError",
            "OtherError",
            "InvalidArgument",
            "InappropriateType",
            "HardwareFault",
            "UnsupportedOperation",
            "TimeExpired",
            "ResourceVanished",
            "Interrupted",
        ],
        // =====================================================================
        // Text extras
        // =====================================================================
        "Text.Pandoc.JSON" => &[
            "toJSONFilter",
            "toJSONFilter'",
            "Block",
            "Inline",
            "Pandoc",
            "Format",
        ],
        "Text.TeXMath.Readers.OMML" => &["readOMML"],
        "Text.TeXMath.Readers.MathML.EntityMap" => &["getEntity", "entityMap", "getUnicode"],
        "Text.TeXMath.Unicode.ToTeX" => &[
            "getSymbolType",
            "toTeX",
            "toUnicode",
            "getTeXMath",
            "lookupChar",
        ],
        "Text.TeXMath.Shared" => &["getSpaceChars", "getLaTeXTextCommand"],
        "Text.XML.Light.Output" => &[
            "showElement",
            "showContent",
            "ppElement",
            "ppContent",
            "showTopElement",
            "ppTopElement",
            "ppcElement",
            "ppcContent",
            "ppcTopElement",
            "useShortEmptyTags",
            "defaultConfigPP",
        ],
        "Text.Show.Pretty" => &["ppShow", "ppDoc", "ppValue", "Value", "parseValue"],
        "Text.PrettyPrint" => &[
            "Doc",
            "text",
            "char",
            "int",
            "integer",
            "nest",
            "hang",
            "punctuate",
            "(<>)",
            "(<+>)",
            "($$)",
            "($+$)",
            "hcat",
            "hsep",
            "vcat",
            "sep",
            "cat",
            "fsep",
            "fcat",
            "parens",
            "brackets",
            "braces",
            "quotes",
            "doubleQuotes",
            "empty",
            "render",
            "renderStyle",
            "Style",
            "style",
            "lineLength",
            "ribbonsPerLine",
            "mode",
            "Mode",
            "PageMode",
            "ZigZagMode",
            "LeftMode",
            "OneLineMode",
        ],
        "Text.GridTable" => &[
            "gridTable",
            "parseGridTable",
            "GridTable",
            "Cell",
            "Row",
            "arrayTableFoot",
            "arrayTableHead",
            "arrayTableBody",
            "fromRowIndex",
            "toRowIndex",
            "RowIndex",
            "ColIndex",
            "fromColIndex",
            "toColIndex",
            "arrayTable",
            "lookupCell",
            "arrayTableColSpecs",
            "RowSpan",
            "ColSpan",
            "rows",
            "mapCells",
            "AlignLeft",
            "AlignRight",
            "AlignCenter",
            "AlignDefault",
            "Alignment",
        ],
        // =====================================================================
        // Typst stubs
        // =====================================================================
        "Typst" => &["parseTypst", "evaluateTypst"],
        "Typst.Types" => &[
            "Val",
            "Content",
            "Selector",
            "Function",
            "VString",
            "VInteger",
            "VFloat",
            "VBool",
            "VBoolean",
            "valToContent",
            "VContent",
            "VArray",
            "VDict",
            "VNone",
            "VAuto",
            "Identifier",
            "fromVal",
            "toVal",
            // Content constructors
            "Elt",
            "Txt",
            "Lab",
            "Seq",
            // FromVal typeclass
            "FromVal",
            // Readers.Typst surface
            "VLabel",
            "VFunction",
            "VFraction",
            "VAlignment",
            "VTermItem",
            "VDirection",
            "VLength",
            "Function",
            "Arguments",
            "Attempt",
            "Success",
            "Failure",
            "Operations",
            "repr",
            "renderLength",
            "Length",
            "LExact",
            "LPt",
            "LEm",
            "LFr",
            "LRatio",
            "Direction",
            "Ltr",
            "Rtl",
            "Ttb",
            "Btt",
            "Horiz",
            "HorizStart",
            "HorizEnd",
            "HorizLeft",
            "HorizRight",
            "HorizCenter",
            "Vert",
            "VertTop",
            "VertBottom",
            "VertHorizon",
        ],
        "Typst.Methods" => &["applyPureFunction", "lookupMethod", "formatNumber"],
        // =====================================================================
        // Jira stubs
        // =====================================================================
        "Text.Jira.Parser" => &["parse", "doc", "plainText"],
        "Text.Jira.Printer" => &[
            "prettyBlocks",
            "prettyBlock",
            "prettyInlines",
            "prettyInline",
        ],
        // Full jira-wiki-markup surface used by Readers.Jira/Writers.Jira.
        // NOTE: this module is on the dedicated-stub path (see the Djot branch
        // in register_module_stub_exports) — many of these names (Str, Space,
        // Citation, Table, ...) collide with pandoc-types constructors and must
        // not resolve through the unqualified indirection.
        "Text.Jira.Markup" => &[
            "Doc",
            "Block",
            "Inline",
            "Para",
            "Header",
            "List",
            "Table",
            "Code",
            "Panel",
            "Str",
            "Emph",
            "Strong",
            "Monospaced",
            "Link",
            "Image",
            "Linebreak",
            "Anchor",
            "Citation",
            "Attachment",
            "AutoLink",
            "BlockQuote",
            "BodyCell",
            "Cell",
            "CircleBullets",
            "Color",
            "ColorInline",
            "ColorName",
            "Email",
            "Emoji",
            "Emphasis",
            "Entity",
            "Enumeration",
            "External",
            "fromURL",
            "HeaderCell",
            "HorizontalRule",
            "Icon",
            "IconAttention",
            "IconCheckmark",
            "IconFlag",
            "IconFlagOff",
            "IconFrowning",
            "IconInfo",
            "IconMinus",
            "IconOff",
            "IconOn",
            "IconPlus",
            "IconQuestionmark",
            "IconSlightlySmiling",
            "IconSmiling",
            "IconStar",
            "IconStarBlue",
            "IconStarGreen",
            "IconStarRed",
            "IconStarYellow",
            "IconThumbsDown",
            "IconThumbsUp",
            "IconTongue",
            "IconWinking",
            "IconX",
            "InlineStyle",
            "Insert",
            "Language",
            "LinkType",
            "ListStyle",
            "NoFormat",
            "Parameter",
            "parameterKey",
            "parameterValue",
            "Row",
            "SmartCard",
            "SmartLink",
            "Space",
            "SpecialChar",
            "Strikeout",
            "Styled",
            "Subscript",
            "Superscript",
            "URL",
            "User",
        ],
        // =====================================================================
        // Haddock stubs
        // =====================================================================
        "Documentation.Haddock.Parser" => &["parseParas", "parseString", "toRegular"],
        "Documentation.Haddock.Types" => &[
            "DocH",
            "Doc",
            "DocEmpty",
            "DocAppend",
            "DocString",
            "DocParagraph",
            "DocIdentifier",
            "DocModule",
            "DocWarning",
            "DocEmphasis",
            "DocMonospaced",
            "DocBold",
            "DocHeader",
            "DocUnorderedList",
            "DocOrderedList",
            "DocDefList",
            "DocCodeBlock",
            "DocHyperlink",
            "DocAName",
            "DocProperty",
            "DocTable",
            "DocPic",
            "DocMathInline",
            "DocMathDisplay",
            "DocExamples",
            "DocIdentifierUnchecked",
            "Hyperlink",
            "hyperlinkUrl",
            "hyperlinkLabel",
            "Header",
            "headerLevel",
            "headerTitle",
            "Picture",
            "pictureUri",
            "pictureTitle",
            "Example",
            "exampleExpression",
            "exampleResult",
            "Table",
            "TableRow",
            "TableCell",
            "tableHeaderRows",
            "tableBodyRows",
            "tableRowCells",
            "tableCellColspan",
            "tableCellRowspan",
            "tableCellContents",
            "ModLink",
            "modLinkName",
            "modLinkLabel",
            "MetaDoc",
            "_doc",
            "_meta",
        ],
        // =====================================================================
        // Yaml stubs
        // =====================================================================
        "Data.Yaml.Internal" => &[
            "rawParser",
            "parseRawDoc",
            // Readers.Metadata's yamlBsToMeta pipeline
            "decodeAllHelper",
            "Warning",
            "DuplicateKey",
        ],
        "Text.Libyaml" => &[
            "Event",
            "Style",
            "Tag",
            "EventStreamStart",
            "EventStreamEnd",
            "EventDocumentStart",
            "EventDocumentEnd",
            "EventMappingStart",
            "EventMappingEnd",
            "EventSequenceStart",
            "EventSequenceEnd",
            "EventScalar",
            "EventAlias",
            "decode",
        ],
        // =====================================================================
        // Paths_pandoc (auto-generated by Cabal)
        // =====================================================================
        "Paths_pandoc" => &["version", "getDataDir", "getDataFileName"],
        // =====================================================================
        // Unicode
        // =====================================================================
        "Unicode.Char" => &[
            "isLetter",
            "isNumber",
            "isSpace",
            "isPunctuation",
            "isSymbol",
            "isSeparator",
            "isMark",
            "generalCategory",
            "GeneralCategory",
        ],
        // =====================================================================
        // Data.Text.Conversions
        // =====================================================================
        "Data.Text.Conversions" => &[
            "ToText",
            "FromText",
            "toText",
            "fromText",
            "convertText",
            "decodeConvertText",
            "UTF8",
            "Base16",
            "Base64",
        ],
        // =====================================================================
        // AsciiDoc
        // =====================================================================
        "AsciiDoc" => &[
            "parseAsciiDoc",
            "defaultOptions",
            "AsciiDoc",
            "Block",
            "Inline",
        ],
        // =====================================================================
        // Powerpoint output
        // =====================================================================
        "Text.Pandoc.Writers.Powerpoint.Output" => &["presentationToArchive"],
        // =====================================================================
        // aeson (extended)
        // =====================================================================
        "Data.Aeson.Key" => &["Key", "fromText", "toText", "fromString"],
        "Data.Aeson.KeyMap" => &[
            "KeyMap",
            "empty",
            "singleton",
            "null",
            "size",
            "member",
            "lookup",
            "insert",
            "delete",
            "union",
            "intersection",
            "difference",
            "map",
            "mapWithKey",
            "filter",
            "filterWithKey",
            "foldMapWithKey",
            "foldrWithKey",
            "toList",
            "fromList",
            "toHashMap",
            "fromHashMap",
            "toMap",
            "fromMap",
            "keys",
            "elems",
        ],

        // =====================================================================
        // time (extended)
        // =====================================================================
        "Data.Time.Clock.System" => &[
            "SystemTime",
            "getSystemTime",
            "systemToUTCTime",
            "utcToSystemTime",
            "systemSeconds",
            "systemNanoseconds",
        ],

        // =====================================================================
        // network (extended)
        // =====================================================================
        "Network.Socket.ByteString" | "Network.Socket.ByteString.Lazy" => {
            &["recv", "recvFrom", "send", "sendTo", "sendAll", "sendAllTo"]
        }

        // =====================================================================
        // hashable
        // =====================================================================
        "Data.Hashable" | "Data.Hashable.Class" => {
            &["Hashable", "hashWithSalt", "hash", "hashUsing"]
        }

        // =====================================================================
        // unordered-containers
        // =====================================================================
        "Data.HashMap.Strict" | "Data.HashMap.Lazy" | "Data.HashMap.Internal" => &[
            "HashMap",
            "empty",
            "singleton",
            "null",
            "size",
            "member",
            "lookup",
            "lookupDefault",
            "findWithDefault",
            "insert",
            "insertWith",
            "delete",
            "adjust",
            "alter",
            "union",
            "unionWith",
            "unionWithKey",
            "intersection",
            "intersectionWith",
            "difference",
            "differenceWith",
            "map",
            "mapWithKey",
            "mapKeys",
            "filter",
            "filterWithKey",
            "foldlWithKey'",
            "foldrWithKey",
            "keys",
            "elems",
            "toList",
            "fromList",
            "fromListWith",
        ],
        "Data.HashSet" | "Data.HashSet.Internal" => &[
            "HashSet",
            "empty",
            "singleton",
            "null",
            "size",
            "member",
            "insert",
            "delete",
            "union",
            "intersection",
            "difference",
            "map",
            "filter",
            "foldl'",
            "foldr",
            "toList",
            "fromList",
            "toMap",
            "fromMap",
        ],

        // =====================================================================
        // optparse-applicative
        // =====================================================================
        "Options.Applicative" | "Options.Applicative.Extra" => &[
            "Parser",
            "ParserInfo",
            "ParserPrefs",
            "execParser",
            "customExecParser",
            "info",
            "infoOption",
            "helper",
            "fullDesc",
            "progDesc",
            "header",
            "footer",
            "strOption",
            "option",
            "strArgument",
            "argument",
            "switch",
            "flag",
            "flag'",
            "long",
            "short",
            "metavar",
            "value",
            "showDefault",
            "help",
            "many",
            "some",
            "optional",
            "command",
            "subparser",
            "hsubparser",
            "auto",
            "str",
            "eitherReader",
            "maybeReader",
            "(<>)",
            "(<**>)",
            "(<|>)",
            "<**>",
            "helper",
        ],
        "Options.Applicative.Builder" => &[
            "strOption",
            "option",
            "strArgument",
            "argument",
            "switch",
            "flag",
            "flag'",
            "long",
            "short",
            "metavar",
            "value",
            "showDefault",
            "help",
            "command",
            "subparser",
            "hsubparser",
            "auto",
            "str",
            "eitherReader",
            "maybeReader",
            "info",
            "fullDesc",
            "progDesc",
            "header",
            "footer",
        ],
        "Options.Applicative.Common" => &["runParser", "evalParser"],
        "Options.Applicative.Help" => &["renderHelp"],
        "Options.Applicative.Types" => &[
            "Parser",
            "ParserInfo",
            "ParserPrefs",
            "ParserResult",
            "ReadM",
            "readerAsk",
            "readerAbort",
            "readerError",
        ],

        _ => &[],
    };
    let known = !exports.is_empty();

    // Determine the qualifier to use for qualified access
    let qualifier = if let Some(import) = import_decl {
        if let Some(alias) = &import.alias {
            alias
                .parts
                .iter()
                .map(|s| s.as_str())
                .collect::<Vec<_>>()
                .join(".")
        } else {
            module_name.to_string()
        }
    } else {
        module_name.to_string()
    };

    // For non-qualified imports, we should override existing bindings
    // (e.g., `import Data.Set (fromList)` should override OverloadedLists' fromList).
    let is_unqualified_import = import_decl.is_some_and(|imp| !imp.qualified);

    // A `qualified` import brings ONLY `Alias.name` into scope, never the bare
    // `name`. Registering the unqualified name for a qualified import leaks the
    // module's bindings into the unqualified namespace — e.g. `import qualified
    // Data.Text as T` would make bare `count` resolve to `Data.Text.count`
    // (`Text -> Text -> Int`) and shadow `Text.Parsec.count`, forcing a parser's
    // repeat count to `Text` and producing spurious `No instance Num Text`.
    let is_qualified_import = import_decl.is_some_and(|imp| imp.qualified);

    // Build a set of explicitly imported names, if the import has an explicit list.
    // This prevents `import Data.Text (Text)` from overriding Prelude's `foldr` etc.
    // Names admitted ONLY by a `T(..)` wildcard, not listed by name. The
    // wildcard admits every export of a stubbed module, so without this
    // `import Data.Sequence (ViewL (..), viewl)` — pandoc's Shared.hs — rebound
    // bare `zipWith` to the unimplemented `Data.Sequence.zipWith`, and
    // `makeSectionsWithOffsets` aborted on a stub.
    let mut wildcard_only: rustc_hash::FxHashSet<&str> = rustc_hash::FxHashSet::default();
    let explicit_imports: Option<rustc_hash::FxHashSet<&str>> = import_decl.and_then(|imp| {
        if let Some(ast::ImportSpec::Only(items)) = &imp.spec {
            let mut names = rustc_hash::FxHashSet::default();
            let mut has_dotdot_import = false;
            for item in items {
                match item {
                    ast::Import::Var(ident, _) => {
                        names.insert(ident.name.as_str());
                    }
                    ast::Import::Type(ident, ctors, _) => {
                        names.insert(ident.name.as_str());
                        match ctors {
                            Some(cs) if !cs.is_empty() => {
                                for c in cs {
                                    names.insert(c.name.as_str());
                                }
                            }
                            Some(_) => {
                                // Type(..) — all constructors of this type are imported.
                                // The parser returns Some(vec![]) for (..).
                                // We don't know which constructors belong to this type,
                                // so mark that we have a wildcard constructor import.
                                has_dotdot_import = true;
                            }
                            None => {
                                // Just the type name, no constructors (e.g., `import Foo (Bar)`)
                            }
                        }
                    }
                    ast::Import::Pattern(ident, _) => {
                        names.insert(ident.name.as_str());
                    }
                }
            }
            // If any type/class uses (..) import, allow all exports through the
            // filter. We can't distinguish Type(..) (constructors) from Class(..)
            // (methods) at import time, and class methods are lowercase (e.g.,
            // `walkM`, `query`), so we must allow all names, not just uppercase.
            if has_dotdot_import {
                for export in exports {
                    if names.insert(export) {
                        wildcard_only.insert(*export);
                    }
                }
            }
            Some(names)
        } else {
            None // No explicit list (import everything) or hiding list
        }
    });
    // `import Prelude hiding (length)` binds no bare `length`: written after
    // `import Data.Text (length)`, it rebound the name to the Prelude's.
    let hidden: rustc_hash::FxHashSet<&str> = match import_decl.and_then(|imp| imp.spec.as_ref()) {
        Some(ast::ImportSpec::Hiding(items)) => items
            .iter()
            .flat_map(|item| match item {
                ast::Import::Var(ident, _) | ast::Import::Pattern(ident, _) => {
                    vec![ident.name.as_str()]
                }
                ast::Import::Type(ident, ctors, _) => std::iter::once(ident.name.as_str())
                    .chain(ctors.iter().flatten().map(|c| c.name.as_str()))
                    .collect(),
            })
            .collect(),
        _ => rustc_hash::FxHashSet::default(),
    };

    for &raw_export in exports {
        // Operator names may appear in the export list wrapped in parens
        // (e.g., "(<>)", "(!)"). Normalize to the bare operator name so
        // lookups at infix use sites match — `arr ! x` resolves `!`, not `(!)`.
        let export = raw_export
            .strip_prefix('(')
            .and_then(|s| s.strip_suffix(')'))
            .unwrap_or(raw_export);
        // A name the module's bundled companion defines (`liftM3` from
        // Control.Monad.Lift, crate::add_companion_imports) is the
        // companion's; a stub here would shadow it.
        if crate::companion_provides(module_name, export) {
            continue;
        }
        let unqualified = Symbol::intern(export);

        // `fmapDefault`/`foldMapDefault` ARE `fmap`/`foldMap` for every lawful
        // Traversable: bind them to those definitions, so dispatch (and, in
        // a function generic in the container, the dictionary) is fmap's.
        // pandoc-types' `Walkable a (t b)` walks with `T.fmapDefault`; as a
        // stub, its partial application miscompiled `walk` over lists.
        //
        // Likewise `nubOrd`/`nubInt` are `nub` (same result, only faster for
        // `Ord` keys); stubbed, pandoc's header identifiers aborted on them.
        //
        // `Data.Foldable`'s `for_`, `traverse_` and `foldl'` are the builtins
        // of those names; as `Data.Foldable.for_` stubs they aborted at run
        // time, on lists too.
        if matches!(
            module_name,
            "Data.Traversable"
                | "Data.Containers.ListUtils"
                | "Data.Foldable"
                | "Data.Semigroup"
                | "Data.Monoid"
                | "Data.ByteString.Unsafe"
                | "Data.ByteString.Internal"
                | "Data.ByteString.Lazy.Internal"
                | "Data.Set"
                | "Data.Set.Internal"
                | "Data.Map"
                | "Data.Map.Strict"
                | "Data.Map.Lazy"
                | "Data.IntMap"
                | "Data.IntMap.Strict"
                | "Data.IntSet"
                | "System.IO"
                | "Data.ByteString.Lazy"
                | "GHC.Base"
                | "GHC.Char"
        ) && builtin_export_alias(module_name, export).is_some()
            || matches!(
                module_name,
                "Data.Traversable"
                    | "Data.Containers.ListUtils"
                    | "Data.Foldable"
                    | "Data.Semigroup"
                    | "Data.Monoid"
                    | "Data.ByteString.Unsafe"
                    | "Data.ByteString.Internal"
                    | "Data.ByteString.Lazy.Internal"
                    | "Control.Monad.Fail"
            )
        {
            // The lazy ByteString's constructors, at their fixed DefIds.
            if module_name == "Data.ByteString.Lazy.Internal" && matches!(export, "Empty" | "Chunk")
            {
                let full = Symbol::intern(&format!("Data.ByteString.Lazy.Internal.{export}"));
                if let Some(def) = ctx.lookup_constructor(full) {
                    let qualified = Symbol::intern(&format!("{qualifier}.{export}"));
                    ctx.bind_constructor(qualified, def);
                    ctx.bind_value(qualified, def);
                    if !is_qualified_import {
                        ctx.bind_constructor(unqualified, def);
                        ctx.bind_value(unqualified, def);
                    }
                    continue;
                }
            }
            let target = match (module_name, export) {
                (m, e) if builtin_export_alias(m, e).is_some() => builtin_export_alias(m, e),
                (_, "fmapDefault") => Some("fmap"),
                (_, "foldMapDefault") => Some("foldMap"),
                (_, "nubOrd" | "nubInt") => Some("nub"),
                (
                    "Data.Foldable",
                    "for_" | "traverse_" | "foldl'" | "foldMap" | "mapM_" | "forM_" | "sequence_"
                    | "sequenceA_",
                ) => Some(export),
                // The Prelude's folds reach a user `Foldable` instance too;
                // `F.sum` (primitive's SmallArray, under `import qualified
                // Data.Foldable as F`) was a stub that failed codegen.
                (
                    "Data.Foldable",
                    "sum" | "product" | "maximum" | "minimum" | "elem" | "notElem" | "any" | "all"
                    | "and" | "or" | "concat" | "concatMap" | "find" | "foldl1" | "foldr1"
                    | "maximumBy" | "minimumBy",
                ) => Some(export),
                // `length` and `null` are the Prelude's builtins:
                // `Data.Foldable.length` had no implementation, and
                // primitive's `length ary` (under `import Data.Foldable as
                // Foldable`) failed to compile. (Not `foldr`: the Prelude's is
                // typed at lists, pandoc's `F.foldr (>>>) Cat.id` at any
                // Foldable.)
                ("Data.Foldable", "null" | "length") => Some(export),
                // `foldr'` is `foldr` with the accumulator forced as it goes:
                // the same result whenever either terminates. Like `foldr`,
                // over lists only (os-string's `Foldable.foldr' k v . unpack`).
                ("Data.Foldable", "foldr'") => Some("foldr"),
                // The class methods these modules re-export are Prelude's;
                // a stub `Semi.<>` had no type, and `(Semi.<>) (Foo 3)
                // (Foo 4)` printed the newtype's bare `7`.
                (
                    "Data.Semigroup" | "Data.Monoid",
                    "<>" | "sconcat" | "stimes" | "mempty" | "mappend" | "mconcat",
                ) => Some(export),
                // `Fail.fail` (`import qualified Control.Monad.Fail as Fail`)
                // is the Prelude's `fail`; as a stub it warned "external
                // package not implemented" although it ran.
                ("Control.Monad.Fail", "fail") => Some(export),
                _ => None,
            };
            if let Some(def) = target.and_then(|t| ctx.lookup_value(Symbol::intern(t))) {
                ctx.bind_value(Symbol::intern(&format!("{qualifier}.{export}")), def);
                // Only a name the import brings: `import Data.Set ((\\))`
                // bound Set's `foldl'` bare too (pandoc's JATS reader).
                let imported = explicit_imports
                    .as_ref()
                    .is_none_or(|names| names.contains(export) || names.contains(raw_export))
                    && !hidden.contains(export)
                    && !hidden.contains(raw_export);
                if !is_qualified_import && imported {
                    ctx.bind_value(unqualified, def);
                }
                continue;
            }
        }

        // Detect if this export is a constructor (starts with uppercase or ':')
        let is_constructor = export
            .chars()
            .next()
            .is_some_and(|c| c.is_uppercase() || c == ':');

        // Only use fully-qualified names for modules that have explicit type
        // signatures in the type checker's register_lowered_builtins.
        // Other modules get unqualified names (→ fresh type variables).
        let has_typed_sigs = matches!(
            module_name,
            "Data.Map"
                | "Data.Map.Strict"
                | "Data.Map.Lazy"
                | "Data.IntMap"
                | "Data.IntMap.Strict"
                | "Data.IntMap.Lazy"
                | "Data.IntSet"
                | "Data.Set"
                | "Data.Text"
                | "Data.Text.IO"
                | "Data.Text.Encoding"
                | "Data.Text.Lazy"
                | "Data.Text.Lazy.Encoding"
                | "Data.ByteString"
                | "Data.ByteString.Char8"
                | "Data.ByteString.Lazy"
                | "Data.ByteString.Lazy.Char8"
                | "Data.ByteString.Lazy.Internal"
                | "Data.ByteString.Short"
                | "Data.Sequence"
                | "Data.Foldable"
                | "Control.Category"
                | "Text.DocLayout"
                | "Text.Emoji"
                | "Network.Mime"
                | "Network.URI"
                | "Network.HTTP.Types"
                | "Data.Attoparsec.Text"
                | "Data.Attoparsec.ByteString"
                | "Data.Attoparsec.ByteString.Char8"
                | "Data.ByteString.Base64"
                | "Text.Parsec"
                | "Text.Parsec.Prim"
                | "Text.Parsec.Pos"
                | "Text.Parsec.Char"
                | "Text.Parsec.Combinator"
        );

        // Register qualified name under the alias: e.g. T.pack -> pack
        let aliased_qualified = Symbol::intern(&format!("{qualifier}.{export}"));
        if has_typed_sigs {
            // For modules with typed sigs, create a direct value binding for
            // qualified names (e.g., T.groupBy -> DefId named "Data.Text.groupBy").
            // This prevents T.groupBy from resolving to the Prelude's groupBy.
            let full_qualified = Symbol::intern(&format!("{module_name}.{export}"));
            // A curated set of modules whose full-name primops (`Data.Map.empty`,
            // `Data.Text.length`, `Data.Text.IO.readFile`, ...) are registered as
            // REAL, correctly-typed, working builtins in `define_builtins`. For
            // these we bind the import alias straight to the primop (see below).
            // Other `has_typed_sigs` modules keep the fresh-stub behavior even
            // though a same-named builtin may exist: `Data.Text.Lazy`'s primops
            // carry strict-`Text` result sigs (an alias binding surfaced
            // "expected LazyText, found Text"), and `Data.Foldable` primops are
            // reached correctly only through the by-name codegen path a stub
            // dispatch takes — binding the alias to their real DefId crashed at
            // runtime. Widen this set only after verifying the primop end to end.
            //
            // `Data.Sequence` was in that excluded group while its Seq was an
            // opaque Vec (generic `Foldable.toList` could not walk it); now that a
            // Seq IS an ordinary cons list (bhc-containers), `Seq.singleton`,
            // `<|`, `><`, `fromList`, `toList`, … resolve to the real primops and
            // interoperate with lists/Foldable — which is what pandoc's Builder
            // (`Inlines`/`Blocks` = `Many (Seq a)`) needs.
            let prefer_real_builtin = matches!(
                module_name,
                "Data.Map"
                    | "Data.Map.Strict"
                    | "Data.Map.Lazy"
                    | "Data.IntMap"
                    | "Data.IntMap.Strict"
                    | "Data.IntMap.Lazy"
                    | "Data.IntSet"
                    | "Data.Set"
                    | "Data.Sequence"
                    | "Data.Text"
                    | "Data.Text.IO"
            );
            if ctx.lookup_value(aliased_qualified).is_none() {
                // Prefer an existing REAL builtin bound under the full module
                // name. `define_builtins` registers the container/text primops
                // (`Data.Map.empty`, `Data.Text.length`, ...) as real values;
                // unconditionally binding the alias to a fresh `StubValue` here
                // clobbered them, so `M.empty` / `T.length` resolved to a stub and
                // warned "external package not implemented" even though the primop
                // exists and runs. Bind the alias straight to the primop when one
                // is present; only synthesize a stub when there is genuinely no
                // builtin (e.g. `T.groupBy`), keeping it distinct from Prelude's.
                //
                // The strict and lazy container modules export the same
                // functions as their base module, and the primops are
                // registered under the base name only (`Data.Map.toList`);
                // a `Data.Map.Strict.toList` stub ran as "not implemented".
                let builtin_module = match module_name {
                    "Data.Map.Strict" | "Data.Map.Lazy" => "Data.Map",
                    "Data.IntMap.Strict" | "Data.IntMap.Lazy" => "Data.IntMap",
                    other => other,
                };
                let builtin_qualified = Symbol::intern(&format!("{builtin_module}.{export}"));
                let real_builtin = ctx
                    .lookup_value(builtin_qualified)
                    .filter(|d| prefer_real_builtin && !ctx.is_stub(*d));
                if let Some(def_id) = real_builtin {
                    ctx.bind_value(aliased_qualified, def_id);
                } else {
                    let qual_def_id = ctx.fresh_def_id();
                    let qual_def_name = builtin_qualified;
                    if is_constructor {
                        ctx.define(
                            qual_def_id,
                            qual_def_name,
                            DefKind::StubConstructor,
                            Span::default(),
                        );
                    } else {
                        // A function the backend implements is an ordinary
                        // value: as a stub it warned "external package not
                        // implemented" at every use.
                        let kind = if implemented_bytestring_export(module_name, export) {
                            DefKind::Value
                        } else {
                            DefKind::StubValue
                        };
                        ctx.define(qual_def_id, qual_def_name, kind, Span::default());
                    }
                    ctx.bind_value(aliased_qualified, qual_def_id);
                }
            }
            // Also register under the full module name if different from alias
            if qualifier != module_name && ctx.lookup_value(full_qualified).is_none() {
                // Re-use the aliased DefId
                if let Some(def_id) = ctx.lookup_value(aliased_qualified) {
                    ctx.bind_value(full_qualified, def_id);
                }
            }
        } else if module_name == "Djot"
            // `Data.Text.Read`'s `decimal`/`hexadecimal`/`signed` are the names
            // of pandoc's own list-marker parsers (`Text.Pandoc.Parsing.Lists`
            // exports `decimal :: … ParsecT s st m (ListNumberStyle, Int)`),
            // which every reader has in scope unqualified. Readers.Pod writes
            // `TR.decimal @Integer` and got the PARSER — the type application
            // landed on the STREAM parameter and it asked for `Stream Integer
            // Text Char`. Read's exports are unimplemented externals, so a stub
            // of their own is what they should be.
            || module_name == "Data.Text.Read"
            || module_name == "Djot.AST"
            || module_name == "Text.Jira.Markup"
            || module_name == "Data.Ipynb"
            // The Blaze element/attribute modules are full of names that
            // collide with Prelude builtins — `H.div` resolved to integer
            // `div :: a -> a -> a` (so `secttag $ x` failed as a partial
            // application in Writers.HTML), plus `head`/`span`/`id`/`min`/
            // `max`/`length`. They are only ever imported qualified.
            || module_name == "Text.Blaze.XHtml5"
            || module_name == "Text.Blaze.XHtml1.Transitional"
            || module_name == "Text.Blaze.XHtml5.Attributes"
            || module_name == "Text.Blaze.XHtml1.Transitional.Attributes"
            // haddock-library's Table/Header/Example/Picture records collide
            // with pandoc-types constructors (`H.Table{ tableHeaderRows = .. }`
            // in Readers.Haddock must not hit pandoc's Table).
            || module_name == "Documentation.Haddock.Types"
            || (matches!(module_name, "Citeproc" | "Citeproc.Types")
                && matches!(
                    export,
                    // `Citation` collides with pandoc-types' constructor;
                    // `SuppressAuthor` with its CitationMode constructor;
                    // `citationId`/`citationNoteNumber` with its accessors.
                    // The whole citation family stays dedicated so the
                    // qualified names never leak to the pandoc-types ones
                    // (Readers.Docx's convertCitationMode/handleCitation).
                    "Citation"
                        | "CitationItemType"
                        | "NormalCite"
                        | "AuthorOnly"
                        | "SuppressAuthor"
                        | "citationId"
                        | "citationNoteNumber"
                        | "citationItems"
                        | "citationItemId"
                        | "citationItemLabel"
                        | "citationItemLocator"
                        | "citationItemType"
                        | "citationItemPrefix"
                        | "citationItemSuffix"
                        | "citationItemData"
                ))
        {
            // The djot stub modules export djot-specific names that must NOT be
            // conflated with a same-named builtin — e.g. `Djot.AST.div` is a
            // block constructor (`Blocks -> Blocks`), not integer `div`
            // (`a -> a -> a`). The generic indirection below would resolve
            // `D.div` through the unqualified `div` to that builtin (so
            // `fmap f . D.div` saw a 2-arg function, not a functor). Give each
            // djot export its own permissive stub instead.
            //
            // Citeproc's `Citation` record has the same hazard against
            // pandoc-types' unrelated `Citation` constructor: with
            // Text.Pandoc.Definition in scope the indirection resolved
            // `Citeproc.Citation{..}` to the real pandoc-types constructor
            // (Readers.EndNote: `expected (Citeproc.Citation Text), found
            // Citation`). Only the colliding export gets a dedicated stub; the
            // rest of the Citeproc lists keep the shared-name wiring.
            let full_qualified = Symbol::intern(&format!("{module_name}.{export}"));
            if ctx.lookup_value(aliased_qualified).is_none() {
                let def_id = ctx.fresh_def_id();
                let kind = if is_constructor {
                    DefKind::StubConstructor
                } else {
                    DefKind::StubValue
                };
                ctx.define(def_id, full_qualified, kind, Span::default());
                ctx.bind_value(aliased_qualified, def_id);
                if is_constructor {
                    ctx.bind_constructor(aliased_qualified, def_id);
                }
                if qualifier != module_name {
                    ctx.bind_value(full_qualified, def_id);
                    if is_constructor {
                        ctx.bind_constructor(full_qualified, def_id);
                    }
                }
            }
        } else {
            // For modules without typed sigs, prefer an existing binding of the
            // fully-qualified name (e.g. fixed-DefId prelude bindings like
            // Data.ByteString.Builder.toLazyByteString) — codegen dispatches on
            // that name. Only fall back to the unqualified indirect mapping
            // when no such binding exists; otherwise the alias would resolve to
            // an unqualified stub that panics at runtime.
            let full_qualified = Symbol::intern(&format!("{module_name}.{export}"));
            let prelude_bound = ctx.lookup_value(full_qualified);
            // The builtin the bare name means at the import: `E.throw` must
            // stay `Control.Exception.throw` when the module defines a
            // `throw` of its own (safe-exceptions does), which the indirect
            // mapping, resolved at the use, found instead.
            //
            // When the module defines the bare name itself (colour's
            // `Data.Colour.Chan.sum`, written as `Data.List.sum` over
            // channels), the scope already holds that; the builtin is found
            // by name instead. Only for Prelude modules' re-exports.
            let builtin_now = ctx
                .lookup_value(unqualified)
                .filter(|d| bhc_index::Idx::index(*d) < crate::context::BUILTIN_DEF_LIMIT)
                .or_else(|| {
                    matches!(module_name, "Data.List" | "Prelude")
                        .then(|| ctx.builtin_values.get(&unqualified).copied())
                        .flatten()
                });
            if ctx.lookup_value(aliased_qualified).is_none() {
                if let Some(def_id) = prelude_bound.or(builtin_now) {
                    ctx.bind_value(aliased_qualified, def_id);
                } else if ctx.lookup_value(unqualified).is_some() {
                    // The bare name already means something else here (an
                    // import, or what the module defines): resolved through
                    // it at the use, os-string's `List.foldl1'` in a module
                    // defining its own `foldl1'` was that definition. The
                    // alias gets the module's export of its own.
                    let def_id = ctx.fresh_def_id();
                    let kind = if is_implemented_module_export(module_name, export) {
                        DefKind::Value
                    } else {
                        DefKind::StubValue
                    };
                    ctx.define(def_id, unqualified, kind, Span::default());
                    ctx.bind_value(aliased_qualified, def_id);
                } else {
                    ctx.register_qualified_name(aliased_qualified, unqualified);
                }
            }
            if qualifier != module_name && prelude_bound.is_none() {
                ctx.register_qualified_name(full_qualified, unqualified);
            }
        }

        // Ensure the unqualified name is defined.
        // Non-qualified imports override existing bindings (e.g., `import Data.Set
        // (fromList)` overrides OverloadedLists). Exception: GHC.Generics, whose
        // `from`/`to` exports would clash with well-typed builtins.
        //
        // IMPORTANT: If the import has an explicit import list (e.g., `import Data.Text (Text)`),
        // only register unqualified names that are actually imported. Otherwise, importing
        // Data.Text (Text) would override Prelude's foldr/map/etc. with Data.Text's versions.
        let is_explicitly_imported = explicit_imports
            .as_ref()
            .is_none_or(|names| names.contains(export))
            && !hidden.contains(export)
            && !hidden.contains(raw_export);
        // A lowercase name only the wildcard let through must not displace a
        // name that is already bound (a Prelude builtin): it cannot be a
        // constructor of the `T(..)` type, and a class method of the same
        // name would be the builtin anyway.
        let is_explicitly_imported = is_explicitly_imported
            && !(!is_constructor
                && (wildcard_only.contains(raw_export) || wildcard_only.contains(export))
                && ctx.lookup_value(unqualified).is_some());
        // A `qualified` import must not leak the module's *typed* scheme into the
        // unqualified namespace. Historically the bare stub was registered even
        // for `import qualified Data.Text as T`, and with `has_typed_sigs` it got
        // the typed name `Data.Text.count` — so bare `count` resolved to
        // `Data.Text.count :: Text -> Text -> Int` and shadowed `Text.Parsec.count`,
        // forcing a parser's repeat count to `Text` and producing spurious
        // `No instance Num Text`. We still register the bare stub (some modules and
        // the non-typed-sigs qualified-alias resolution rely on it existing), but
        // for a *qualified* import we give it the permissive unqualified name so it
        // carries a fresh-var scheme instead of the concrete typed one — see the
        // `def_name` choices below.
        if !is_explicitly_imported {
            // Skip unqualified registration — this name wasn't in the explicit
            // import list. Qualified names (e.g., T.foldr) are still registered above.
        } else if !is_qualified_import
            && ctx.lookup_value(unqualified).is_none()
            && ctx
                .lookup_value(Symbol::intern(&format!("{module_name}.{export}")))
                .is_some_and(|d| !ctx.is_stub(d))
        {
            // The full-name primop is a REAL builtin (the curated `has_typed_sigs`
            // set bound `Module.name` straight to it above). An unqualified import
            // brings the bare name into scope, so bind it to that same primop
            // instead of a fresh stub. `import Data.Sequence ((|>), viewr, viewl)`
            // in pandoc-types' Builder needs bare `|>`/`viewr`/`viewl` to be the
            // real Seq ops, not stubs — its `Inlines <> Inlines` is written with
            // them. (Non-curated `has_typed_sigs` modules leave a stub at the full
            // name, so this branch is skipped and the stub path below runs.)
            let def_id = ctx
                .lookup_value(Symbol::intern(&format!("{module_name}.{export}")))
                .unwrap();
            ctx.bind_value(unqualified, def_id);
            if is_constructor {
                ctx.bind_constructor(unqualified, def_id);
            }
        } else if ctx.lookup_value(unqualified).is_none() {
            // No existing binding — create a stub for this imported name.
            let def_id = ctx.fresh_def_id();
            // For a QUALIFIED import, back the bare name with the permissive
            // unqualified scheme (fresh vars) rather than the module's concrete
            // typed scheme: the bare name is only a leak/alias-backing and must not
            // shadow a real binding with a wrong type (e.g. `Data.Text.count`).
            let def_name = if has_typed_sigs && !is_qualified_import {
                Symbol::intern(&format!("{module_name}.{export}"))
            } else {
                unqualified
            };
            if is_constructor {
                ctx.define(def_id, def_name, DefKind::StubConstructor, Span::default());
            } else if is_implemented_module_export(module_name, export) {
                // Implemented by codegen by name; not a stub.
                ctx.define(def_id, def_name, DefKind::Value, Span::default());
            } else {
                ctx.define(def_id, def_name, DefKind::StubValue, Span::default());
            }
            ctx.bind_value(unqualified, def_id);
            if is_qualified_import {
                // A `qualified` import does not put the bare name in scope; the
                // binding exists only so `Alias.name` can resolve through it.
                // Record it so a later import that genuinely exports the name
                // may take it back — `import qualified Data.Attoparsec.Text as
                // A` claimed bare `anyChar` in pandoc's Markdown reader, and
                // the later `import Text.Pandoc.Parsing`, which binds a bare
                // name only when nothing holds it, could not; every `anyChar`
                // in the reader was attoparsec's stub.
                ctx.qualified_leak_names.insert(unqualified);
            }
            // Bind the qualified alias directly to this stub as well. Otherwise
            // `Qualifier.name` resolves only through the shadowable unqualified
            // indirection (`register_qualified_name` above), so a module that
            // *locally* defines `name` (e.g. `Text.Pandoc.Class.PandocMonad`'s
            // `trace` class method vs. imported `Debug.Trace.trace`) would have
            // its qualified use hijacked by the local binding. A direct value
            // binding wins in `resolve_qualified_var` before that indirection.
            if ctx.lookup_value(aliased_qualified).is_none() {
                ctx.bind_value(aliased_qualified, def_id);
            }
        } else if is_unqualified_import && module_name != "GHC.Generics" {
            // There's already a binding. Create a fresh DefId to avoid sharing
            // DefIds across function boundaries in multi-module compilation
            // (which causes LLVM "referring to argument in another function" errors).
            // Preserve the existing DefKind so builtins keep their codegen support.
            let existing_def_id = ctx.lookup_value(unqualified).unwrap();
            let existing_kind = ctx.defs.get(&existing_def_id).map(|info| info.kind);
            let def_id = ctx.fresh_def_id();
            // A Prelude name keeps its bare name, under which codegen
            // implements it, unless the module's own name for it is a real
            // builtin (`Data.Map.foldr`). `import Data.Foldable as Foldable`
            // renamed the Prelude's `foldr` to `Data.Foldable.foldr`, which
            // nothing implements (primitive's SmallArray). Other names keep
            // the module's name: `Data.Foldable.fold` is lowered by that name.
            let full = Symbol::intern(&format!("{module_name}.{export}"));
            let full_is_real = ctx.lookup_value(full).is_some_and(|d| !ctx.is_stub(d));
            let keeps_builtin = existing_kind.is_some_and(|k| !k.is_stub());
            // Only for a module whose export IS the Prelude's function: a
            // container module's own `length` (`Data.ByteString.Short.Internal
            // (length)`, os-string) is not Foldable's, and keeping its full
            // name keeps its own type.
            let reexports_prelude = matches!(
                module_name,
                "Prelude"
                    | "Data.Foldable"
                    | "Data.List"
                    | "Data.OldList"
                    | "GHC.List"
                    | "GHC.OldList"
                    | "Data.Traversable"
                    | "Control.Monad"
                    | "Data.Functor"
                    | "GHC.Base"
            );
            let bare_builtin =
                keeps_builtin && !full_is_real && reexports_prelude && is_prelude_export(export);
            let def_name = if has_typed_sigs && !bare_builtin {
                full
            } else {
                unqualified
            };
            let kind = match existing_kind {
                Some(kind) if !kind.is_stub() => {
                    // Preserve real builtin kind (DefKind::Value) — codegen
                    // uses name-based matching, so a new DefId with the same
                    // name and kind will still be recognized as a builtin.
                    kind
                }
                _ => {
                    // Existing is a stub or unknown; create appropriate stub.
                    if is_constructor {
                        DefKind::StubConstructor
                    } else {
                        DefKind::StubValue
                    }
                }
            };
            ctx.define(def_id, def_name, kind, Span::default());
            ctx.bind_value(unqualified, def_id);
        }

        // Also register in constructor namespace for pattern matching
        if is_constructor && ctx.lookup_constructor(unqualified).is_none() {
            // Re-use the same def_id from the value namespace
            if let Some(def_id) = ctx.lookup_value(unqualified) {
                ctx.bind_constructor(unqualified, def_id);

                // Also register qualified constructor names
                let aliased_qual_sym = Symbol::intern(&format!("{qualifier}.{export}"));
                if ctx.lookup_constructor(aliased_qual_sym).is_none() {
                    ctx.bind_constructor(aliased_qual_sym, def_id);
                }
                if qualifier != module_name {
                    let full_qual_sym = Symbol::intern(&format!("{module_name}.{export}"));
                    if ctx.lookup_constructor(full_qual_sym).is_none() {
                        ctx.bind_constructor(full_qual_sym, def_id);
                    }
                }
            }
        } else if is_constructor
            && ctx.lookup_constructor(unqualified).is_some_and(|d| {
                bhc_index::Idx::index(d) < crate::context::BUILTIN_DEF_LIMIT && !ctx.is_stub(d)
            })
        {
            // The bare name is the builtin constructor this builtin module
            // provides (`:|` of Data.List.NonEmpty): the qualified name is
            // that constructor too (`x NE.:| xs`).
            if let Some(def_id) = ctx.lookup_constructor(unqualified) {
                for qualified in [
                    Symbol::intern(&format!("{qualifier}.{export}")),
                    Symbol::intern(&format!("{module_name}.{export}")),
                ] {
                    if ctx.lookup_constructor(qualified).is_none() {
                        ctx.bind_constructor(qualified, def_id);
                    }
                    if ctx.lookup_value(qualified).is_none() {
                        ctx.bind_value(qualified, def_id);
                    }
                }
            }
        } else if is_constructor {
            // The bare name is already some OTHER module's constructor
            // (`Text.Pandoc.Definition.Cell` when `import qualified
            // Text.GridTable as GT` follows it). The qualified name must not
            // fall back to it: `GT.Cell c rs cs` then matched pandoc's `Cell`
            // and typed `c` as its `Attr`. Give the qualified name its own
            // stub constructor.
            let aliased_qual_sym = Symbol::intern(&format!("{qualifier}.{export}"));
            if ctx.lookup_constructor(aliased_qual_sym).is_none() {
                let def_id = ctx.fresh_def_id();
                let full = Symbol::intern(&format!("{module_name}.{export}"));
                ctx.define(def_id, full, DefKind::StubConstructor, Span::default());
                ctx.bind_constructor(aliased_qual_sym, def_id);
                if ctx.lookup_value(aliased_qual_sym).is_none() {
                    ctx.bind_value(aliased_qual_sym, def_id);
                }
                if qualifier != module_name && ctx.lookup_constructor(full).is_none() {
                    ctx.bind_constructor(full, def_id);
                }
            }
        }
    }
    known
}

/// Lower a top-level declaration.
fn lower_decl(ctx: &mut LowerContext, decl: &ast::Decl) -> LowerResult<Vec<hir::Item>> {
    match decl {
        ast::Decl::FunBind(fun_bind) => {
            // Check for pattern binding (special name $patbind)
            if fun_bind.name.name.as_str() == "$patbind"
                && fun_bind.clauses.len() == 1
                && fun_bind.clauses[0].pats.len() == 1
            {
                // Pattern binding: (x, y) = expr
                // Generate a value definition for each variable in the pattern
                let items = lower_pattern_binding(ctx, fun_bind)?;
                Ok(items)
            } else {
                let item = lower_fun_bind(ctx, fun_bind)?;
                Ok(vec![hir::Item::Value(item)])
            }
        }

        ast::Decl::DataDecl(data_decl) => {
            let (data_def, accessors) = lower_data_decl_with_accessors(ctx, data_decl)?;
            let mut items = vec![hir::Item::Data(data_def)];
            for accessor in accessors {
                items.push(hir::Item::Value(accessor));
            }
            Ok(items)
        }

        ast::Decl::Newtype(newtype_decl) => {
            let (newtype_def, accessors) = lower_newtype_decl_with_accessors(ctx, newtype_decl)?;
            let mut items = Vec::with_capacity(1 + accessors.len());
            items.push(hir::Item::Newtype(newtype_def));
            for accessor in accessors {
                items.push(hir::Item::Value(accessor));
            }
            Ok(items)
        }

        ast::Decl::TypeAlias(type_alias) => {
            let item = lower_type_alias(ctx, type_alias)?;
            Ok(vec![hir::Item::TypeAlias(item)])
        }

        ast::Decl::ClassDecl(class_decl) => {
            let item = lower_class_decl(ctx, class_decl)?;
            Ok(vec![hir::Item::Class(item)])
        }

        ast::Decl::InstanceDecl(instance_decl) => {
            let item = lower_instance_decl(ctx, instance_decl)?;
            Ok(vec![hir::Item::Instance(item)])
        }

        ast::Decl::Fixity(fixity_decl) => {
            let item = lower_fixity_decl(fixity_decl);
            Ok(vec![hir::Item::Fixity(item)])
        }

        ast::Decl::Foreign(foreign) => {
            let item = lower_foreign_decl(ctx, foreign)?;
            Ok(vec![hir::Item::Foreign(item)])
        }

        // Type signatures are associated with their definitions
        ast::Decl::TypeSig(_) => Ok(vec![]),

        // TH declaration splices are expanded before lowering; any left here
        // (unrecognized deriver) produce no items.
        ast::Decl::Splice(_, _) => Ok(vec![]),

        // Pragmas in declarations are handled at parse time or ignored
        ast::Decl::PragmaDecl(_) => Ok(vec![]),

        ast::Decl::StandaloneDeriving(sd) => {
            let class = sd.class.name;
            let type_name = extract_type_name(&sd.ty);
            Ok(vec![hir::Item::StandaloneDeriving(
                hir::StandaloneDeriving {
                    class,
                    type_name,
                    span: sd.span,
                },
            )])
        }

        ast::Decl::PatternSynonym(_) => {
            // Pattern synonyms are fully handled during name collection
            // (collect_module_definitions) and expanded inline during
            // lower_pat / lower_expr. No HIR item needed.
            Ok(vec![])
        }

        ast::Decl::TypeFamilyDecl(tf_decl) => {
            let item = lower_type_family_decl(ctx, tf_decl)?;
            Ok(vec![hir::Item::TypeFamily(item)])
        }

        ast::Decl::TypeInstanceDecl(ti_decl) => {
            let item = lower_type_instance_decl(ctx, ti_decl);
            Ok(vec![hir::Item::TypeFamilyInst(item)])
        }

        ast::Decl::DataFamilyDecl(df_decl) => {
            let item = lower_data_family_decl(ctx, df_decl)?;
            Ok(vec![hir::Item::DataFamily(item)])
        }

        ast::Decl::DataInstanceDecl(di_decl) => {
            let item = lower_data_instance_decl(ctx, di_decl);
            Ok(vec![hir::Item::DataFamilyInst(item)])
        }
    }
}

/// Extract the type constructor name from a type (e.g., `Maybe Int` -> `Maybe`, `Foo` -> `Foo`).
fn extract_type_name(ty: &ast::Type) -> Symbol {
    match ty {
        ast::Type::Con(ident, _) => ident.name,
        ast::Type::App(f, _, _) => extract_type_name(f),
        ast::Type::Paren(inner, _) => extract_type_name(inner),
        _ => Symbol::intern("<unknown>"),
    }
}

/// Substitute pattern synonym arguments into the RHS pattern.
///
/// For `pattern Succ n = Add n One` used as `Succ x`:
/// - `syn_args` = ["n"], `syn_pat` = `Add n One`, `actual_args` = [`Pat::Var("x`")]
/// - Result: `Add x One` (substitute `n` → `x` in the pattern)
fn substitute_pattern_synonym(
    syn_pat: &ast::Pat,
    syn_args: &[Symbol],
    actual_args: &[ast::Pat],
    span: Span,
) -> ast::Pat {
    // Build substitution map: syn_arg_name -> actual_arg_pattern
    let subst: FxHashMap<Symbol, &ast::Pat> = syn_args
        .iter()
        .zip(actual_args.iter())
        .map(|(name, pat)| (*name, pat))
        .collect();

    subst_pat(syn_pat, &subst, span)
}

/// Convert a pattern to an expression (for bidirectional pattern synonyms).
///
/// `Con A B` → `App(App(Con(A), ...), ...)`, `Lit 42` → `Lit(42)`, `Var x` → `Var(x)`
fn pat_to_expr(pat: &ast::Pat, span: Span) -> ast::Expr {
    match pat {
        ast::Pat::Con(ident, args, _) => {
            let mut result = ast::Expr::Con(*ident, span);
            for arg in args {
                let arg_expr = pat_to_expr(arg, span);
                result = ast::Expr::App(Box::new(result), Box::new(arg_expr), span);
            }
            result
        }
        ast::Pat::Lit(lit, _) => ast::Expr::Lit(lit.clone(), span),
        ast::Pat::Var(ident, _) => ast::Expr::Var(*ident, span),
        ast::Pat::Tuple(pats, _) => {
            let exprs: Vec<ast::Expr> = pats.iter().map(|p| pat_to_expr(p, span)).collect();
            ast::Expr::Tuple(exprs, span)
        }
        ast::Pat::List(pats, _) => {
            let exprs: Vec<ast::Expr> = pats.iter().map(|p| pat_to_expr(p, span)).collect();
            ast::Expr::List(exprs, span)
        }
        ast::Pat::Paren(inner, _) => {
            let inner_expr = pat_to_expr(inner, span);
            ast::Expr::Paren(Box::new(inner_expr), span)
        }
        ast::Pat::Infix(lhs, op, rhs, _) => {
            let l = pat_to_expr(lhs, span);
            let r = pat_to_expr(rhs, span);
            ast::Expr::Infix(Box::new(l), *op, Box::new(r), span)
        }
        ast::Pat::Wildcard(_) => {
            // Wildcards in expression position shouldn't happen for bidirectional synonyms
            ast::Expr::Var(Ident::from_str("_"), span)
        }
        _ => ast::Expr::Var(Ident::from_str("_"), span),
    }
}

/// Recursively substitute variables in a pattern.
// `span` is threaded through for spans on rebuilt patterns (WIP: not all arms use it yet).
#[allow(clippy::only_used_in_recursion)]
fn subst_pat(pat: &ast::Pat, subst: &FxHashMap<Symbol, &ast::Pat>, span: Span) -> ast::Pat {
    match pat {
        ast::Pat::Var(ident, _) => {
            if let Some(replacement) = subst.get(&ident.name) {
                (*replacement).clone()
            } else {
                // Not a synonym arg — keep as variable
                pat.clone()
            }
        }
        ast::Pat::Con(ident, pats, s) => {
            let new_pats = pats.iter().map(|p| subst_pat(p, subst, span)).collect();
            ast::Pat::Con(*ident, new_pats, *s)
        }
        ast::Pat::Infix(lhs, op, rhs, s) => {
            let l = subst_pat(lhs, subst, span);
            let r = subst_pat(rhs, subst, span);
            ast::Pat::Infix(Box::new(l), *op, Box::new(r), *s)
        }
        ast::Pat::Tuple(pats, s) => {
            let new_pats = pats.iter().map(|p| subst_pat(p, subst, span)).collect();
            ast::Pat::Tuple(new_pats, *s)
        }
        ast::Pat::List(pats, s) => {
            let new_pats = pats.iter().map(|p| subst_pat(p, subst, span)).collect();
            ast::Pat::List(new_pats, *s)
        }
        ast::Pat::As(name, inner, s) => {
            let new_inner = subst_pat(inner, subst, span);
            ast::Pat::As(*name, Box::new(new_inner), *s)
        }
        ast::Pat::Paren(inner, s) => {
            let new_inner = subst_pat(inner, subst, span);
            ast::Pat::Paren(Box::new(new_inner), *s)
        }
        // A view pattern's RESULT is where the synonym's arguments live:
        // pandoc-types' `SimpleFigure` binds its target through
        // `(isFigureTarget -> Just tgt)`. Without this the whole view was
        // copied verbatim and `tgt` stayed the synonym's own variable, which
        // nothing had bound. The view function itself is not a pattern and is
        // carried through unchanged.
        ast::Pat::View(expr, inner, s) => {
            let new_inner = subst_pat(inner, subst, span);
            ast::Pat::View(expr.clone(), Box::new(new_inner), *s)
        }
        ast::Pat::Lazy(inner, s) => {
            let new_inner = subst_pat(inner, subst, span);
            ast::Pat::Lazy(Box::new(new_inner), *s)
        }
        ast::Pat::Bang(inner, s) => {
            let new_inner = subst_pat(inner, subst, span);
            ast::Pat::Bang(Box::new(new_inner), *s)
        }
        // Literals, wildcards, etc. pass through unchanged
        _ => pat.clone(),
    }
}

/// Lower a top-level pattern binding to multiple value definitions.
///
/// Look up (or dynamically register) a tuple constructor of the given arity.
pub(crate) fn ensure_tuple_constructor(
    ctx: &mut LowerContext,
    arity: usize,
    span: Span,
) -> hir::DefId {
    let tuple_sym = Symbol::intern(&format!("({})", ",".repeat(arity.saturating_sub(1))));
    if let Some(id) = ctx.lookup_constructor(tuple_sym) {
        return id;
    }
    // Register on-the-fly for large tuples beyond the builtins
    let type_name = Symbol::intern(&format!("Tuple{arity}"));
    let id = ctx.fresh_def_id();
    ctx.define_constructor_with_type(id, tuple_sym, span, arity, type_name, arity, None, None);
    id
}

/// For `(x, y) = (1, 2)`, generates:
/// - `x = let (x, y) = (1, 2) in x`
/// - `y = let (x, y) = (1, 2) in y`
fn lower_pattern_binding(
    ctx: &mut LowerContext,
    fun_bind: &ast::FunBind,
) -> LowerResult<Vec<hir::Item>> {
    let clause = &fun_bind.clauses[0];
    let pat = &clause.pats[0];

    // Collect all variables bound by the pattern
    let bound_vars = collect_pattern_vars(pat);
    if bound_vars.is_empty() {
        return Ok(vec![]);
    }

    // For each variable, generate a value definition
    let mut items = Vec::new();
    for (var_name, var_span) in bound_vars {
        // Look up the DefId for this variable (should have been bound in collect_module_definitions)
        let def_id = ctx
            .lookup_value(var_name)
            .expect("pattern variable should be pre-bound");

        // Create a let expression: let pat = rhs in var
        let rhs_expr = ctx.in_scope(|ctx| {
            // Bind pattern variables in this scope
            bind_pattern(ctx, pat);

            // Lower the pattern
            let hir_pat = lower_pat(ctx, pat);

            // Lower the RHS
            let hir_rhs = lower_rhs(ctx, &clause.rhs);

            // Create the binding
            let binding = hir::Binding {
                pat: hir_pat,
                sig: None,
                rhs: hir_rhs,
                span: fun_bind.span,
            };

            // Look up the variable's def_id in this scope
            let var_def_id = ctx
                .lookup_value(var_name)
                .expect("pattern variable should be bound");

            // Create the body: just reference the variable
            let body = hir::Expr::Var(ctx.def_ref(var_def_id, var_span));

            // Create the let expression
            hir::Expr::Let(vec![binding], Box::new(body), fun_bind.span)
        });

        // Create the value definition
        let value_def = hir::ValueDef {
            id: def_id,
            name: var_name,
            sig: None,
            equations: vec![hir::Equation {
                pats: vec![],
                guards: vec![],
                rhs: rhs_expr,
                span: fun_bind.span,
            }],
            span: fun_bind.span,
        };

        items.push(hir::Item::Value(value_def));
    }

    Ok(items)
}

/// Collect all variable names bound by a pattern.
fn collect_pattern_vars(pat: &ast::Pat) -> Vec<(Symbol, Span)> {
    let mut vars = Vec::new();
    collect_pattern_vars_impl(pat, &mut vars);
    vars
}

fn collect_pattern_vars_impl(pat: &ast::Pat, vars: &mut Vec<(Symbol, Span)>) {
    match pat {
        ast::Pat::Var(ident, span) => {
            vars.push((ident.name, *span));
        }
        ast::Pat::As(ident, inner, span) => {
            vars.push((ident.name, *span));
            collect_pattern_vars_impl(inner, vars);
        }
        ast::Pat::Con(_, pats, _)
        | ast::Pat::QualCon(_, _, pats, _)
        | ast::Pat::Tuple(pats, _)
        | ast::Pat::List(pats, _) => {
            for p in pats {
                collect_pattern_vars_impl(p, vars);
            }
        }
        ast::Pat::Infix(left, _, right, _) => {
            collect_pattern_vars_impl(left, vars);
            collect_pattern_vars_impl(right, vars);
        }
        ast::Pat::Record(_, fields, _, _) | ast::Pat::QualRecord(_, _, fields, _, _) => {
            for field in fields {
                if let Some(p) = &field.pat {
                    collect_pattern_vars_impl(p, vars);
                } else {
                    // Punning: Foo { x } binds x
                    vars.push((field.name.name, field.span));
                }
            }
        }
        ast::Pat::Paren(inner, _) | ast::Pat::Ann(inner, _, _) => {
            collect_pattern_vars_impl(inner, vars);
        }
        ast::Pat::Lazy(inner, _) | ast::Pat::Bang(inner, _) => {
            collect_pattern_vars_impl(inner, vars);
        }
        ast::Pat::View(_, result_pat, _) => {
            collect_pattern_vars_impl(result_pat, vars);
        }
        ast::Pat::Wildcard(_) | ast::Pat::Lit(_, _) => {}
    }
}

/// Report a function's equations that GHC rejects: two definitions of a
/// name without arguments (`f = 1; f = 2`, where the second was dead code)
/// and equations with different numbers of arguments (`f 0 = 1; f = id`).
/// Consecutive equations of one name are merged into one binding by the
/// parser, so both arrive here as clauses.
fn check_equation_arities(ctx: &mut LowerContext, fun_bind: &ast::FunBind) {
    let Some((first, rest)) = fun_bind.clauses.split_first() else {
        return;
    };
    let name = fun_bind.name.name.as_str().to_string();
    if let Some(second) = rest.first().filter(|_| first.pats.is_empty()) {
        ctx.error(LowerError::ConflictingDefinitions {
            name,
            span: second.span,
            first_span: first.span,
        });
    } else if let Some(other) = rest.iter().find(|c| c.pats.len() != first.pats.len()) {
        ctx.error(LowerError::ClauseArity {
            name,
            span: other.span,
            first_span: first.span,
        });
    }
}

/// Lower a function binding.
fn lower_fun_bind(ctx: &mut LowerContext, fun_bind: &ast::FunBind) -> LowerResult<hir::ValueDef> {
    let name = fun_bind.name.name;
    let def_id = ctx
        .lookup_value(name)
        .expect("function should be pre-bound");

    check_equation_arities(ctx, fun_bind);
    let mut equations = Vec::new();
    let sole = fun_bind.clauses.len() == 1;
    for clause in &fun_bind.clauses {
        let eq = lower_clause_in(ctx, clause, sole)?;
        equations.push(eq);
    }

    // Look up the type signature if one was declared
    let sig_ast = ctx.lookup_type_signature(name).cloned();
    if let Some(ty) = &sig_ast {
        record_rank_n_params(ctx, def_id, ty);
    }
    let sig = sig_ast.map(|ty| lower_type_to_scheme(ctx, &ty));

    Ok(hir::ValueDef {
        id: def_id,
        name,
        sig,
        equations,
        span: fun_bind.span,
    })
}

/// Record a function's higher-rank constrained parameters from its
/// signature (`apply :: (forall s. Sink s => s -> String) -> String`): the
/// argument types along the signature's arrows, under its own `forall` and
/// context.
fn record_rank_n_params(ctx: &mut LowerContext, owner: hir::DefId, sig: &ast::Type) {
    let mut ty = sig;
    while let ast::Type::Paren(inner, _)
    | ast::Type::Forall(_, inner, _)
    | ast::Type::Constrained(_, inner, _) = ty
    {
        ty = inner;
    }
    let mut i = 0;
    while let ast::Type::Fun(arg, rest, _) = ty {
        record_rank_n_context(ctx, owner, i, arg);
        i += 1;
        ty = rest;
    }
}

/// Lower an instance method binding with a specific `DefId`.
/// Unlike `lower_fun_bind`, this takes a pre-assigned `DefId` rather than looking
/// it up by name, since instance methods should NOT overwrite the builtin
/// method binding (e.g. `show` should still resolve to the polymorphic builtin
/// inside the method body).
fn lower_instance_method(
    ctx: &mut LowerContext,
    fun_bind: &ast::FunBind,
    def_id: hir::DefId,
) -> LowerResult<hir::ValueDef> {
    let name = fun_bind.name.name;

    let mut equations = Vec::new();
    let sole = fun_bind.clauses.len() == 1;
    for clause in &fun_bind.clauses {
        let eq = lower_clause_in(ctx, clause, sole)?;
        equations.push(eq);
    }

    // Look up the type signature if one was declared
    let sig = ctx
        .lookup_type_signature(name)
        .cloned()
        .map(|ty| lower_type_to_scheme(ctx, &ty));

    Ok(hir::ValueDef {
        id: def_id,
        name,
        sig,
        equations,
        span: fun_bind.span,
    })
}

/// Lower a function clause.
/// [`lower_clause`] for a clause that may be its function's only one (`sole`).
fn lower_clause_in(
    ctx: &mut LowerContext,
    clause: &ast::Clause,
    sole: bool,
) -> LowerResult<hir::Equation> {
    ctx.in_scope(|ctx| {
        // Bind pattern variables
        let mut pats = Vec::new();
        for ast_pat in &clause.pats {
            bind_pattern(ctx, ast_pat);
            let pat = lower_pat(ctx, ast_pat);
            pats.push(pat);
        }

        // Lower where bindings first (they're in scope for RHS)
        if !clause.wheres.is_empty() {
            // Enter a scope for where bindings
            ctx.enter_scope();
            for where_decl in &clause.wheres {
                if let ast::Decl::FunBind(fb) = where_decl {
                    // Check for pattern binding (special name $patbind)
                    if fb.name.name.as_str() == "$patbind"
                        && fb.clauses.len() == 1
                        && fb.clauses[0].pats.len() == 1
                    {
                        // Pattern binding: bind all variables in the pattern
                        bind_pattern(ctx, &fb.clauses[0].pats[0]);
                    } else {
                        // Regular function binding
                        let def_id = ctx.fresh_def_id();
                        ctx.define(def_id, fb.name.name, DefKind::Value, fb.span);
                        ctx.bind_value(fb.name.name, def_id);
                    }
                }
            }
        }

        // Lower RHS
        let (rhs, mut guards) = match &clause.rhs {
            ast::Rhs::Simple(expr, _) => (lower_expr(ctx, expr), Vec::new()),
            ast::Rhs::Guarded(guarded_rhss, _) => {
                // Desugaring a guarded RHS here can only fall through to an
                // error, but a guard that fails must fall through to the next
                // EQUATION. Where the patterns are irrefutable that matters
                // most: nothing after such an equation is reachable by
                // matching, so `f v | p v = a` followed by `f v = b` returned a
                // pattern-match error for every `v` failing `p` — and warned
                // that the second equation was unreachable.
                //
                // For one alternative whose guards are all boolean, keep the
                // guards in the HIR instead. The equation compiler chains them
                // to the following equations. Anything else — several
                // alternatives, or a pattern guard, which HIR's `Guard` cannot
                // hold — keeps the old desugaring.
                // Only a SINGLE-argument clause keeps its guards in HIR. The
                // equation compiler's fallthrough re-cases on args[0], which
                // is the whole scrutinee only when there is one argument; a
                // multi-argument clause's alternatives are built over ALL the
                // arguments by `compile_tuple_pattern`, and routing a guard
                // failure into those crashed the program —
                // `lookup' k ((k', v) : rest) | k == k' = v` segfaulted where
                // desugaring the guards here works.
                // A SOLE clause with `where` bindings has nothing to fall
                // through to, and the HIR guard below is tested OUTSIDE the
                // `where` (only the RHS is wrapped), so a guard calling a
                // where-bound helper hit a "not implemented" stub — pandoc's
                // `strToHtml` (`| T.any isSpecial t = … where isSpecial …`)
                // aborted the HTML writer. Desugar into the RHS instead.
                let sole_with_wheres = sole && !clause.wheres.is_empty();
                // A multi-argument clause keeps its guards too when it has no
                // `where` (whose bindings the HIR guard would sit outside of):
                // the equation compiler resumes at the next equation by
                // re-casing on the argument tuple. Desugared, pandoc's
                // `strToHtml` helper `go h txt | T.length txt == 1 && … = …`
                // raised "Non-exhaustive patterns" for every other
                // one-character text instead of reaching `go h txt = …`.
                let single_scrutinee = (clause.pats.len() == 1 && !sole_with_wheres)
                    || (clause.pats.len() > 1 && clause.wheres.is_empty());
                let single_boolean = guarded_rhss.len() == 1
                    && guarded_rhss[0]
                        .guards
                        .iter()
                        .all(|g| matches!(g, ast::Guard::Expr(_, _)));
                // Refutability no longer matters: the equation compiler now
                // sends a failing guard to the NEXT equation whatever the
                // patterns look like (a join point in `compile_equations_
                // linear`). Desugaring here instead can only fall through to
                // an error, which is what made `f (x:xs) | p x = … ; f (x:xs)
                // = …` raise "Non-exhaustive patterns" the moment `p x` was
                // False — pandoc's `preprocessArgs` refused every command line
                // that way.
                // Several guarded alternatives, all boolean, are handled the
                // same way: the RHS keeps its nested ifs and the HIR guard
                // becomes their DISJUNCTION, so the equation compiler falls
                // through to the next equation exactly when no alternative
                // fires. pandoc's `preprocessArgs` has two such alternatives
                // and refused every command line without this.
                let all_boolean = !guarded_rhss.is_empty()
                    && guarded_rhss.iter().all(|g| {
                        !g.guards.is_empty()
                            && g.guards.iter().all(|x| matches!(x, ast::Guard::Expr(_, _)))
                    });
                if !single_boolean && all_boolean && single_scrutinee {
                    let span = clause.span;
                    let mk_bool = |ctx: &mut LowerContext, name: &str| -> hir::Expr {
                        let sym = Symbol::intern(name);
                        match ctx
                            .lookup_constructor(sym)
                            .or_else(|| ctx.lookup_value(sym))
                        {
                            Some(id) => hir::Expr::Con(ctx.def_ref(id, span)),
                            None => {
                                let id = ctx.fresh_def_id();
                                ctx.define(id, sym, DefKind::Constructor, span);
                                hir::Expr::Con(ctx.def_ref(id, span))
                            }
                        }
                    };
                    let mut disjunction: Option<hir::Expr> = None;
                    for grhs in guarded_rhss.iter().rev() {
                        let mut conj: Option<hir::Expr> = None;
                        for g in grhs.guards.iter().rev() {
                            let ast::Guard::Expr(e, gsp) = g else {
                                continue;
                            };
                            let cond = lower_expr(ctx, e);
                            conj = Some(match conj {
                                None => cond,
                                Some(rest) => {
                                    let f = mk_bool(ctx, "False");
                                    hir::Expr::If(Box::new(cond), Box::new(rest), Box::new(f), *gsp)
                                }
                            });
                        }
                        if let Some(c) = conj {
                            disjunction = Some(match disjunction {
                                None => c,
                                Some(rest) => {
                                    let t = mk_bool(ctx, "True");
                                    hir::Expr::If(Box::new(c), Box::new(t), Box::new(rest), span)
                                }
                            });
                        }
                    }
                    let rhs = desugar::desugar_guarded_rhs(
                        ctx,
                        guarded_rhss,
                        clause.span,
                        &|ctx, e| lower_expr(ctx, e),
                        &|ctx, p| lower_pat(ctx, p),
                    );
                    let guards = disjunction
                        .map(|cond| vec![hir::Guard { cond, span }])
                        .unwrap_or_default();
                    (rhs, guards)
                } else if single_boolean && single_scrutinee {
                    let grhs = &guarded_rhss[0];
                    let conds: Vec<hir::Guard> = grhs
                        .guards
                        .iter()
                        .map(|g| match g {
                            ast::Guard::Expr(e, sp) => hir::Guard {
                                cond: lower_expr(ctx, e),
                                span: *sp,
                            },
                            ast::Guard::Pattern(_, _, sp) => hir::Guard {
                                cond: lower_expr(ctx, &grhs.body),
                                span: *sp,
                            },
                        })
                        .collect();
                    (lower_expr(ctx, &grhs.body), conds)
                } else {
                    // For guarded RHS, we desugar to nested if expressions
                    let rhs = desugar::desugar_guarded_rhs(
                        ctx,
                        guarded_rhss,
                        clause.span,
                        &|ctx, e| lower_expr(ctx, e),
                        &|ctx, p| lower_pat(ctx, p),
                    );

                    // We don't need guards in HIR for this; they're already desugared
                    (rhs, Vec::new())
                }
            }
        };

        // Wrap in let if there are where bindings
        let final_rhs = if clause.wheres.is_empty() {
            rhs
        } else {
            let bindings: Vec<hir::Binding> = clause
                .wheres
                .iter()
                .filter_map(|d| {
                    if let ast::Decl::FunBind(fb) = d {
                        // Check for pattern binding (special name $patbind)
                        if fb.name.name.as_str() == "$patbind"
                            && fb.clauses.len() == 1
                            && fb.clauses[0].pats.len() == 1
                        {
                            // Pattern binding: (x, y) = expr
                            let pat = lower_pat(ctx, &fb.clauses[0].pats[0]);
                            let rhs_expr = lower_clause_rhs_with_wheres(ctx, &fb.clauses[0]);
                            return Some(hir::Binding {
                                pat,
                                sig: None,
                                rhs: rhs_expr,
                                span: fb.span,
                            });
                        }

                        // Look up the DefId that was bound for this where binding
                        let def_id = ctx
                            .lookup_value(fb.name.name)
                            .expect("where binding should be bound");

                        // For simple bindings (no parameters)
                        if fb.clauses.len() == 1 && fb.clauses[0].pats.is_empty() {
                            let inner_clause = &fb.clauses[0];
                            let rhs_expr = if inner_clause.wheres.is_empty() {
                                lower_rhs(ctx, &inner_clause.rhs)
                            } else {
                                lower_body_with_wheres(
                                    ctx,
                                    &inner_clause.rhs,
                                    &inner_clause.wheres,
                                    fb.span,
                                )
                            };
                            return Some(hir::Binding {
                                pat: hir::Pat::Var(fb.name.name, def_id, fb.span),
                                sig: None,
                                rhs: rhs_expr,
                                span: fb.span,
                            });
                        }

                        // For function bindings with parameters, lower to a lambda
                        // f x y = expr  =>  f = \x -> \y -> expr
                        if fb.clauses.len() == 1 {
                            let clause = &fb.clauses[0];
                            // Enter scope and bind pattern variables
                            ctx.enter_scope();
                            for p in &clause.pats {
                                bind_pattern(ctx, p);
                            }
                            let mut pats: Vec<hir::Pat> = Vec::new();
                            for p in &clause.pats {
                                pats.push(lower_pat(ctx, p));
                            }

                            // Handle nested where bindings
                            let body = if clause.wheres.is_empty() {
                                lower_rhs(ctx, &clause.rhs)
                            } else {
                                lower_body_with_wheres(ctx, &clause.rhs, &clause.wheres, fb.span)
                            };

                            ctx.exit_scope();
                            // Create a lambda expression
                            let lam = hir::Expr::Lam(pats, Box::new(body), fb.span);
                            return Some(hir::Binding {
                                pat: hir::Pat::Var(fb.name.name, def_id, fb.span),
                                sig: None,
                                rhs: lam,
                                span: fb.span,
                            });
                        }

                        // For multi-clause functions, create a lambda with case
                        // f 0 = a; f n = b  =>  f = \x -> case x of { 0 -> a; n -> b }
                        if !fb.clauses.is_empty() && !fb.clauses[0].pats.is_empty() {
                            let arity = fb.clauses[0].pats.len();
                            // Create fresh variables for the lambda parameters
                            let mut param_names = Vec::new();
                            let mut param_pats = Vec::new();
                            for i in 0..arity {
                                let name = Symbol::intern(&format!("_arg{i}"));
                                let param_def_id = ctx.fresh_def_id();
                                // A lambda parameter is a pattern variable: as a
                                // `Value` the type checker pre-registered it with a
                                // polymorphic placeholder scheme, so each use got a
                                // fresh type and the clauses' constructor patterns
                                // never fixed the parameter's type (pandoc's local
                                // `getLevel (Header …) = …` stayed `t -> Min Int`).
                                ctx.define(param_def_id, name, DefKind::PatVar, fb.span);
                                ctx.bind_value(name, param_def_id);
                                param_names.push((name, param_def_id));
                                param_pats.push(hir::Pat::Var(name, param_def_id, fb.span));
                            }

                            // Build case alternatives from clauses
                            let mut alts = Vec::new();
                            for clause in &fb.clauses {
                                // Enter a scope for this alternative's pattern bindings
                                ctx.enter_scope();

                                // First bind all pattern variables
                                for p in &clause.pats {
                                    bind_pattern(ctx, p);
                                }

                                // Create a tuple pattern from clause patterns
                                let pat = if clause.pats.len() == 1 {
                                    lower_pat(ctx, &clause.pats[0])
                                } else {
                                    // Create a tuple pattern for multi-argument case
                                    let tuple_def_id =
                                        ensure_tuple_constructor(ctx, clause.pats.len(), fb.span);
                                    let tuple_ref = ctx.def_ref(tuple_def_id, fb.span);
                                    hir::Pat::Con(
                                        tuple_ref,
                                        clause.pats.iter().map(|p| lower_pat(ctx, p)).collect(),
                                        fb.span,
                                    )
                                };

                                // Handle per-clause where bindings
                                let mut clause_guards = Vec::new();
                                let body = if clause.wheres.is_empty() {
                                    let (body, guards) = lower_alt_rhs_and_guards(ctx, &clause.rhs);
                                    clause_guards = guards;
                                    body
                                } else {
                                    ctx.enter_scope();
                                    // Pre-bind where names
                                    for wd in &clause.wheres {
                                        if let ast::Decl::FunBind(wfb) = wd {
                                            if wfb.name.name.as_str() == "$patbind"
                                                && wfb.clauses.len() == 1
                                                && wfb.clauses[0].pats.len() == 1
                                            {
                                                bind_pattern(ctx, &wfb.clauses[0].pats[0]);
                                            } else {
                                                let wd_id = ctx.fresh_def_id();
                                                ctx.define(
                                                    wd_id,
                                                    wfb.name.name,
                                                    DefKind::Value,
                                                    wfb.span,
                                                );
                                                ctx.bind_value(wfb.name.name, wd_id);
                                            }
                                        }
                                    }
                                    let rhs_expr = lower_rhs(ctx, &clause.rhs);
                                    // Lower where bindings
                                    let wbs: Vec<hir::Binding> = clause
                                        .wheres
                                        .iter()
                                        .filter_map(|wd| {
                                            if let ast::Decl::FunBind(wfb) = wd {
                                                if wfb.name.name.as_str() == "$patbind"
                                                    && wfb.clauses.len() == 1
                                                    && wfb.clauses[0].pats.len() == 1
                                                {
                                                    let wpat =
                                                        lower_pat(ctx, &wfb.clauses[0].pats[0]);
                                                    let wrhs = lower_clause_rhs_with_wheres(
                                                        ctx,
                                                        &wfb.clauses[0],
                                                    );
                                                    return Some(hir::Binding {
                                                        pat: wpat,
                                                        sig: None,
                                                        rhs: wrhs,
                                                        span: wfb.span,
                                                    });
                                                }
                                                let wd_id = ctx
                                                    .lookup_value(wfb.name.name)
                                                    .expect("where binding should be bound");
                                                if wfb.clauses.len() == 1
                                                    && wfb.clauses[0].pats.is_empty()
                                                {
                                                    let wrhs = lower_clause_rhs_with_wheres(
                                                        ctx,
                                                        &wfb.clauses[0],
                                                    );
                                                    return Some(hir::Binding {
                                                        pat: hir::Pat::Var(
                                                            wfb.name.name,
                                                            wd_id,
                                                            wfb.span,
                                                        ),
                                                        sig: None,
                                                        rhs: wrhs,
                                                        span: wfb.span,
                                                    });
                                                }
                                                // For where-bindings with parameters, lower to lambda
                                                if wfb.clauses.len() == 1 {
                                                    let wc = &wfb.clauses[0];
                                                    ctx.enter_scope();
                                                    for wp in &wc.pats {
                                                        bind_pattern(ctx, wp);
                                                    }
                                                    let wpats: Vec<hir::Pat> = wc
                                                        .pats
                                                        .iter()
                                                        .map(|wp| lower_pat(ctx, wp))
                                                        .collect();
                                                    let wbody =
                                                        lower_clause_rhs_with_wheres(ctx, wc);
                                                    ctx.exit_scope();
                                                    let wlam = hir::Expr::Lam(
                                                        wpats,
                                                        Box::new(wbody),
                                                        wfb.span,
                                                    );
                                                    return Some(hir::Binding {
                                                        pat: hir::Pat::Var(
                                                            wfb.name.name,
                                                            wd_id,
                                                            wfb.span,
                                                        ),
                                                        sig: None,
                                                        rhs: wlam,
                                                        span: wfb.span,
                                                    });
                                                }
                                            }
                                            None
                                        })
                                        .collect();
                                    ctx.exit_scope();
                                    hir::Expr::Let(wbs, Box::new(rhs_expr), clause.span)
                                };
                                ctx.exit_scope();
                                alts.push(hir::CaseAlt {
                                    pat,
                                    guards: clause_guards,
                                    rhs: body,
                                    span: clause.span,
                                });
                            }

                            // Create the scrutinee (tuple of params or single param)
                            let scrutinee = if param_names.len() == 1 {
                                hir::Expr::Var(hir::DefRef {
                                    def_id: param_names[0].1,
                                    span: fb.span,
                                })
                            } else {
                                hir::Expr::Tuple(
                                    param_names
                                        .iter()
                                        .map(|(_, def_id)| {
                                            hir::Expr::Var(hir::DefRef {
                                                def_id: *def_id,
                                                span: fb.span,
                                            })
                                        })
                                        .collect(),
                                    fb.span,
                                )
                            };

                            let case_expr = hir::Expr::Case(Box::new(scrutinee), alts, fb.span);

                            let lam = hir::Expr::Lam(param_pats, Box::new(case_expr), fb.span);
                            return Some(hir::Binding {
                                pat: hir::Pat::Var(fb.name.name, def_id, fb.span),
                                sig: None,
                                rhs: lam,
                                span: fb.span,
                            });
                        }
                    }
                    None
                })
                .collect();
            let mut bindings = bindings;
            attach_local_sigs(ctx, &clause.wheres, &mut bindings);

            ctx.exit_scope();

            if bindings.is_empty() {
                rhs
            } else {
                // A guard kept in HIR (so a failing one falls through to the
                // next equation) is tested outside the RHS: it needs the
                // `where` bindings too. binary's `put n | n >= lo && n <= hi
                // = … where lo = …` followed by `put n = …` referred to an
                // unbound `lo`.
                for guard in &mut guards {
                    let cond = std::mem::replace(
                        &mut guard.cond,
                        hir::Expr::Tuple(Vec::new(), guard.span),
                    );
                    guard.cond = hir::Expr::Let(bindings.clone(), Box::new(cond), guard.span);
                }
                hir::Expr::Let(bindings, Box::new(rhs), clause.span)
            }
        };

        Ok(hir::Equation {
            pats,
            guards,
            rhs: final_rhs,
            span: clause.span,
        })
    })
}

/// Lower one local (`let`/`where`) function or pattern binding whose names
/// are already bound in scope: a pattern binding, a simple binding, a
/// single-clause function, or a multi-clause function (a lambda over a case).
/// Every local binding form goes through here, so a `where` nested in another
/// `where` binding keeps its multi-clause functions (pandoc-types'
/// `dropAtMostWhile p n = go 0 where go acc (l:ls) | … ; go acc l = …` had its
/// `go` dropped and ran as a stub).
fn lower_local_fun_bind(ctx: &mut LowerContext, fb: &ast::FunBind) -> Option<hir::Binding> {
    // Check for pattern binding (special name $patbind)
    if fb.name.name.as_str() == "$patbind" && fb.clauses.len() == 1 && fb.clauses[0].pats.len() == 1
    {
        // Pattern binding: (x, y) = expr
        let pat = lower_pat(ctx, &fb.clauses[0].pats[0]);
        let rhs_expr = lower_clause_rhs_with_wheres(ctx, &fb.clauses[0]);
        return Some(hir::Binding {
            pat,
            sig: None,
            rhs: rhs_expr,
            span: fb.span,
        });
    }

    let def_id = ctx
        .lookup_value(fb.name.name)
        .expect("let binding should be bound");
    check_equation_arities(ctx, fb);

    // Simple binding (no parameters): let x = expr
    if fb.clauses.len() == 1 && fb.clauses[0].pats.is_empty() {
        let clause = &fb.clauses[0];
        let rhs_expr = if clause.wheres.is_empty() {
            lower_rhs(ctx, &clause.rhs)
        } else {
            lower_body_with_wheres(ctx, &clause.rhs, &clause.wheres, fb.span)
        };
        return Some(hir::Binding {
            pat: hir::Pat::Var(fb.name.name, def_id, fb.span),
            sig: None,
            rhs: rhs_expr,
            span: fb.span,
        });
    }

    // Single-clause function: let f x y = expr => f = \x -> \y -> expr
    if fb.clauses.len() == 1 {
        let clause = &fb.clauses[0];
        ctx.enter_scope();
        for p in &clause.pats {
            bind_pattern(ctx, p);
        }
        let mut pats: Vec<hir::Pat> = Vec::new();
        for p in &clause.pats {
            pats.push(lower_pat(ctx, p));
        }
        let body_expr = if clause.wheres.is_empty() {
            lower_rhs(ctx, &clause.rhs)
        } else {
            lower_body_with_wheres(ctx, &clause.rhs, &clause.wheres, fb.span)
        };
        ctx.exit_scope();
        let lam = hir::Expr::Lam(pats, Box::new(body_expr), fb.span);
        return Some(hir::Binding {
            pat: hir::Pat::Var(fb.name.name, def_id, fb.span),
            sig: None,
            rhs: lam,
            span: fb.span,
        });
    }

    // Multi-clause function: let f 0 = a; f n = b => f = \x -> case x of ...
    if !fb.clauses.is_empty() && !fb.clauses[0].pats.is_empty() {
        let arity = fb.clauses[0].pats.len();
        // Create fresh variables for the lambda parameters
        let mut param_names = Vec::new();
        let mut param_pats = Vec::new();
        for i in 0..arity {
            let name = Symbol::intern(&format!("_arg{i}"));
            let param_def_id = ctx.fresh_def_id();
            // A lambda parameter is a pattern variable: as a
            // `Value` the type checker pre-registered it with a
            // polymorphic placeholder scheme, so each use got a
            // fresh type and the clauses' constructor patterns
            // never fixed the parameter's type (pandoc's local
            // `getLevel (Header …) = …` stayed `t -> Min Int`).
            ctx.define(param_def_id, name, DefKind::PatVar, fb.span);
            ctx.bind_value(name, param_def_id);
            param_names.push((name, param_def_id));
            param_pats.push(hir::Pat::Var(name, param_def_id, fb.span));
        }

        // Build case alternatives from clauses
        let mut alts = Vec::new();
        for clause in &fb.clauses {
            ctx.enter_scope();
            for p in &clause.pats {
                bind_pattern(ctx, p);
            }
            let pat = if clause.pats.len() == 1 {
                lower_pat(ctx, &clause.pats[0])
            } else {
                let tuple_def_id = ensure_tuple_constructor(ctx, clause.pats.len(), fb.span);
                let tuple_ref = ctx.def_ref(tuple_def_id, fb.span);
                hir::Pat::Con(
                    tuple_ref,
                    clause.pats.iter().map(|p| lower_pat(ctx, p)).collect(),
                    fb.span,
                )
            };
            let (clause_body, clause_guards) = if clause.wheres.is_empty() {
                lower_alt_rhs_and_guards(ctx, &clause.rhs)
            } else {
                let body = lower_body_with_wheres(ctx, &clause.rhs, &clause.wheres, fb.span);
                (body, Vec::new())
            };
            ctx.exit_scope();
            alts.push(hir::CaseAlt {
                pat,
                guards: clause_guards,
                rhs: clause_body,
                span: clause.span,
            });
        }

        // Create the scrutinee (tuple of params or single param)
        let scrutinee = if param_names.len() == 1 {
            hir::Expr::Var(hir::DefRef {
                def_id: param_names[0].1,
                span: fb.span,
            })
        } else {
            let tuple_elems: Vec<hir::Expr> = param_names
                .iter()
                .map(|(_n, id)| {
                    hir::Expr::Var(hir::DefRef {
                        def_id: *id,
                        span: fb.span,
                    })
                })
                .collect();
            hir::Expr::Tuple(tuple_elems, fb.span)
        };

        let case_expr = hir::Expr::Case(Box::new(scrutinee), alts, fb.span);
        let lam = hir::Expr::Lam(param_pats, Box::new(case_expr), fb.span);
        return Some(hir::Binding {
            pat: hir::Pat::Var(fb.name.name, def_id, fb.span),
            sig: None,
            rhs: lam,
            span: fb.span,
        });
    }
    None
}

/// Lower a right-hand side.
/// Lower a function body that has where-clause bindings.
/// Enters a scope, pre-binds where names, lowers the body, wraps in Let.
fn lower_body_with_wheres(
    ctx: &mut LowerContext,
    rhs: &ast::Rhs,
    wheres: &[ast::Decl],
    span: Span,
) -> hir::Expr {
    ctx.enter_scope();
    // Pre-bind nested where names
    for nested_decl in wheres {
        if let ast::Decl::FunBind(nested_fb) = nested_decl {
            if nested_fb.name.name.as_str() == "$patbind"
                && nested_fb.clauses.len() == 1
                && nested_fb.clauses[0].pats.len() == 1
            {
                bind_pattern(ctx, &nested_fb.clauses[0].pats[0]);
            } else {
                let nested_def_id = ctx.fresh_def_id();
                ctx.define(
                    nested_def_id,
                    nested_fb.name.name,
                    DefKind::Value,
                    nested_fb.span,
                );
                ctx.bind_value(nested_fb.name.name, nested_def_id);
            }
        }
    }
    let rhs_expr = lower_rhs(ctx, rhs);
    // Lower nested where bindings
    let nested_bindings: Vec<hir::Binding> = wheres
        .iter()
        .filter_map(|d| {
            if let ast::Decl::FunBind(nested_fb) = d {
                lower_local_fun_bind(ctx, nested_fb)
            } else {
                None
            }
        })
        .collect();
    let mut nested_bindings = nested_bindings;
    attach_local_sigs(ctx, wheres, &mut nested_bindings);
    ctx.exit_scope();
    hir::Expr::Let(nested_bindings, Box::new(rhs_expr), span)
}

/// Attach each local (`where`/`let`) type signature to its binding.
///
/// Local signatures were dropped, so typeck generalised a local function
/// from its body alone — `where go :: Int -> Parsec String () String` came
/// out as `a -> ParsecT s u m [Char]`, and every `Stream` dictionary inside
/// it went unresolved (silently shifting arguments).
///
/// Signature type variables are keyed by NAME and typeck unifies a local
/// signature without instantiating it, so a local `m` is the enclosing
/// signature's `m` — ScopedTypeVariables behaviour, which is what pandoc's
/// `go :: PandocMonad m => Int -> MarkdownParser m ()` helpers rely on. The
/// full pandoc sweep type-checks with them attached.
pub(crate) fn attach_local_sigs(
    ctx: &mut LowerContext,
    decls: &[ast::Decl],
    bindings: &mut [hir::Binding],
) {
    for decl in decls {
        let ast::Decl::TypeSig(sig) = decl else {
            continue;
        };
        let scheme = lower_type_to_scheme(ctx, &sig.ty);
        for name in &sig.names {
            for binding in bindings.iter_mut() {
                if let hir::Pat::Var(bound, _, _) = &binding.pat {
                    if *bound == name.name && binding.sig.is_none() {
                        binding.sig = Some(scheme.clone());
                    }
                }
            }
        }
    }
}

/// Lower a clause's RHS, threading its own `where` clause (if any). This keeps
/// nested `where` handling fully recursive: a `where`-binding that itself has a
/// `where` (`a = b where b = c where c = ...`) is lowered correctly at any
/// depth, rather than dropping the innermost `where` bindings.
fn lower_clause_rhs_with_wheres(ctx: &mut LowerContext, clause: &ast::Clause) -> hir::Expr {
    if clause.wheres.is_empty() {
        lower_rhs(ctx, &clause.rhs)
    } else {
        lower_body_with_wheres(ctx, &clause.rhs, &clause.wheres, clause.span)
    }
}

/// A local multi-clause function's clause RHS as a case alternative's RHS and
/// guards. Boolean guards stay in the HIR, so a clause whose guards all fail
/// resumes at the NEXT clause (`lower_case` routes guard failure to its
/// resume point); desugared, they could only end in "Non-exhaustive
/// patterns". Several boolean alternatives become one guard, their
/// disjunction, over the desugared nested ifs. A pattern guard keeps the old
/// desugaring.
fn lower_alt_rhs_and_guards(
    ctx: &mut LowerContext,
    rhs: &ast::Rhs,
) -> (hir::Expr, Vec<hir::Guard>) {
    let ast::Rhs::Guarded(guarded_rhss, span) = rhs else {
        return (lower_rhs(ctx, rhs), Vec::new());
    };
    let all_boolean = !guarded_rhss.is_empty()
        && guarded_rhss.iter().all(|g| {
            !g.guards.is_empty() && g.guards.iter().all(|x| matches!(x, ast::Guard::Expr(_, _)))
        });
    if !all_boolean {
        return (lower_rhs(ctx, rhs), Vec::new());
    }
    if guarded_rhss.len() == 1 {
        let grhs = &guarded_rhss[0];
        let guards = grhs
            .guards
            .iter()
            .filter_map(|g| match g {
                ast::Guard::Expr(e, sp) => Some(hir::Guard {
                    cond: lower_expr(ctx, e),
                    span: *sp,
                }),
                ast::Guard::Pattern(..) => None,
            })
            .collect();
        return (lower_expr(ctx, &grhs.body), guards);
    }
    let mk_bool = |ctx: &mut LowerContext, name: &str| -> hir::Expr {
        let sym = Symbol::intern(name);
        match ctx
            .lookup_constructor(sym)
            .or_else(|| ctx.lookup_value(sym))
        {
            Some(id) => hir::Expr::Con(ctx.def_ref(id, *span)),
            None => {
                let id = ctx.fresh_def_id();
                ctx.define(id, sym, DefKind::Constructor, *span);
                hir::Expr::Con(ctx.def_ref(id, *span))
            }
        }
    };
    let mut disjunction: Option<hir::Expr> = None;
    for grhs in guarded_rhss.iter().rev() {
        let mut conj: Option<hir::Expr> = None;
        for g in grhs.guards.iter().rev() {
            let ast::Guard::Expr(e, gsp) = g else {
                continue;
            };
            let cond = lower_expr(ctx, e);
            conj = Some(match conj {
                None => cond,
                Some(rest) => {
                    let f = mk_bool(ctx, "False");
                    hir::Expr::If(Box::new(cond), Box::new(rest), Box::new(f), *gsp)
                }
            });
        }
        if let Some(c) = conj {
            disjunction = Some(match disjunction {
                None => c,
                Some(rest) => {
                    let t = mk_bool(ctx, "True");
                    hir::Expr::If(Box::new(c), Box::new(t), Box::new(rest), *span)
                }
            });
        }
    }
    let body = lower_rhs(ctx, rhs);
    let guards = disjunction
        .map(|cond| vec![hir::Guard { cond, span: *span }])
        .unwrap_or_default();
    (body, guards)
}

fn lower_rhs(ctx: &mut LowerContext, rhs: &ast::Rhs) -> hir::Expr {
    match rhs {
        ast::Rhs::Simple(expr, _) => lower_expr(ctx, expr),
        ast::Rhs::Guarded(guards, span) => desugar::desugar_guarded_rhs(
            ctx,
            guards,
            *span,
            &|ctx, e| lower_expr(ctx, e),
            &|ctx, p| lower_pat(ctx, p),
        ),
    }
}

/// Whether `fun arg` is an application of `printf` whose first argument (the
/// format) is a string literal.
fn printf_with_literal_format(fun: &ast::Expr, arg: &ast::Expr) -> bool {
    let mut head = fun;
    let mut first = arg;
    while let ast::Expr::App(g, a, _) = head {
        first = a.as_ref();
        head = g.as_ref();
    }
    let is_printf = match head {
        ast::Expr::Var(ident, _) | ast::Expr::QualVar(_, ident, _) => {
            ident.name.as_str() == "printf"
        }
        _ => false,
    };
    is_printf && matches!(first, ast::Expr::Lit(ast::Lit::String(_), _))
}

/// Lower an expression.
fn lower_expr(ctx: &mut LowerContext, expr: &ast::Expr) -> hir::Expr {
    match expr {
        ast::Expr::Var(ident, span) => {
            let name = ident.name;
            // `?callStack` (the lexer's spelling of the implicit parameter
            // `HasCallStack` stands for) is `GHC.Stack.callStack`, whether or
            // not the module imports it: bhc keeps no call stacks, and
            // `callStack` lowers to the empty one.
            if name.as_str() == "?callStack" {
                let def_id = ctx.fresh_def_id();
                ctx.define(def_id, Symbol::intern("callStack"), DefKind::Value, *span);
                return hir::Expr::Var(ctx.def_ref(def_id, *span));
            }
            if let Some(desugared) = desugar_base_helper(ctx, None, name, *span) {
                return desugared;
            }
            // A constructor operator in parentheses (`zipWith (:&:) xs ys`,
            // `(:*:) <$> a <*> b`) is a constructor, which only some imports
            // also bind as a value.
            if name.as_str().starts_with(':')
                && name.as_str() != ":"
                && ctx.lookup_constructor(name).is_some()
            {
                return lower_expr(ctx, &ast::Expr::Con(*ident, *span));
            }
            if let Some(def_id) = resolve_var(ctx, name, *span) {
                hir::Expr::Var(ctx.def_ref(def_id, *span))
            } else {
                // Create placeholder for error recovery
                let def_id = ctx.fresh_def_id();
                ctx.define(def_id, name, DefKind::Value, *span);
                hir::Expr::Var(ctx.def_ref(def_id, *span))
            }
        }

        ast::Expr::QualVar(module_name, ident, span) => {
            // Qualified variable like M.foo or Data.Map.lookup
            let qualifier = Symbol::intern(&module_name.to_string());
            let name = ident.name;
            if let Some(desugared) = desugar_base_helper(ctx, Some(qualifier), name, *span) {
                return desugared;
            }

            // Use the qualified name resolution which handles aliases
            if let Some(def_id) = ctx.resolve_qualified_var(qualifier, name) {
                // Warn if this is a stub
                let qual_name = format!("{}.{}", module_name, name.as_str());
                if std::env::var("BHC_DBG_QV").is_ok() {
                    eprintln!(
                        "QV {} -> {:?} name={:?} kind={:?}",
                        qual_name,
                        def_id,
                        ctx.defs.get(&def_id).map(|i| i.name.as_str().to_string()),
                        ctx.defs.get(&def_id).map(|i| i.kind)
                    );
                }
                ctx.warn_if_stub(def_id, &qual_name, *span);
                hir::Expr::Var(ctx.def_ref(def_id, *span))
            } else {
                // Fall back to creating a placeholder with the full qualified name
                let qual_name = format!("{}.{}", module_name, name.as_str());
                let qual_sym = Symbol::intern(&qual_name);
                ctx.error(crate::LowerError::UnboundVar {
                    name: qual_name,
                    span: *span,
                });
                let def_id = ctx.fresh_def_id();
                ctx.define(def_id, qual_sym, DefKind::Value, *span);
                hir::Expr::Var(ctx.def_ref(def_id, *span))
            }
        }

        ast::Expr::Con(ident, span) => {
            let name = ident.name;
            // GHC's `IO`/`ST` constructor over a state transformer: a
            // conversion (`GHC.PrimState`), bhc's IO being its own.
            if let Some((from, _)) = state_view_con(ctx, name) {
                return lower_expr(
                    ctx,
                    &ast::Expr::Var(Ident::new(Symbol::intern(from)), *span),
                );
            }
            // Check if this is a bidirectional pattern synonym in expression position
            if let Some((syn_args, syn_pat)) = ctx.lookup_pattern_synonym(name).cloned() {
                if syn_args.is_empty() {
                    // 0-arg synonym: convert RHS pattern to expression
                    let expr = pat_to_expr(&syn_pat, *span);
                    return lower_expr(ctx, &expr);
                } else {
                    // N-arg synonym: create a lambda
                    // pattern Succ n = Add n One  →  \n -> Add n One
                    let body = pat_to_expr(&syn_pat, *span);
                    let mut result = body;
                    for arg in syn_args.iter().rev() {
                        result = ast::Expr::Lam(
                            vec![ast::Pat::Var(Ident::new(*arg), *span)],
                            Box::new(result),
                            *span,
                        );
                    }
                    return lower_expr(ctx, &result);
                }
            }
            if let Some(def_id) = resolve_constructor(ctx, name, *span) {
                hir::Expr::Con(ctx.def_ref(def_id, *span))
            } else {
                let def_id = ctx.fresh_def_id();
                ctx.define(def_id, name, DefKind::Constructor, *span);
                hir::Expr::Con(ctx.def_ref(def_id, *span))
            }
        }

        ast::Expr::QualCon(module_name, ident, span) => {
            // Qualified constructor like M.Just or Data.Maybe.Just
            let qualifier = Symbol::intern(&module_name.to_string());
            let name = ident.name;
            // `GHCST.ST $ \s -> …`: GHC's `ST` constructor, qualified (a
            // builtin table's stub constructor of the name does not count).
            if ctx
                .resolve_qualified_constructor(qualifier, name)
                .is_none_or(|def| ctx.is_stub(def))
            {
                if let Some((from, _)) = state_view_con(ctx, name) {
                    return lower_expr(
                        ctx,
                        &ast::Expr::Var(Ident::new(Symbol::intern(from)), *span),
                    );
                }
            }

            // Use the qualified constructor resolution which handles aliases
            if let Some(def_id) = ctx.resolve_qualified_constructor(qualifier, name) {
                // Warn if this is a stub
                let qual_name = format!("{}.{}", module_name, name.as_str());
                ctx.warn_if_stub(def_id, &qual_name, *span);
                hir::Expr::Con(ctx.def_ref(def_id, *span))
            } else {
                // Fall back to creating a placeholder with the full qualified name
                let qual_name = format!("{}.{}", module_name, name.as_str());
                let qual_sym = Symbol::intern(&qual_name);
                ctx.error(crate::LowerError::UnboundCon {
                    name: qual_name,
                    span: *span,
                });
                let def_id = ctx.fresh_def_id();
                ctx.define(def_id, qual_sym, DefKind::Constructor, *span);
                hir::Expr::Con(ctx.def_ref(def_id, *span))
            }
        }

        ast::Expr::Lit(lit, span) => {
            let hir_lit = lower_lit(lit);
            hir::Expr::Lit(hir_lit, *span)
        }

        ast::Expr::App(fun, arg, span) => {
            // MagicHash: a boxing constructor application `I# e` is the identity
            // `e` (boxed approximation of unboxed values) — lower the argument
            // directly so the `#` constructor never needs to resolve.
            if let ast::Expr::Con(ident, _) = fun.as_ref() {
                if is_magic_hash_box_con(ident.name.as_str()) || is_addr_box_con(ctx, ident.name) {
                    return lower_expr(ctx, arg);
                }
            }
            let warnings_before = ctx.warnings.len();
            let f = lower_expr(ctx, fun);
            // `printf "<literal>" …` is implemented (hir-to-core formats it);
            // only a computed format string is left to the stub.
            if printf_with_literal_format(fun, arg) {
                let mut i = warnings_before;
                while i < ctx.warnings.len() {
                    let is_printf_stub = matches!(&ctx.warnings[i],
                        crate::LowerWarning::StubUsed { name, .. }
                            if name.rsplit('.').next() == Some("printf"));
                    if is_printf_stub {
                        ctx.warnings.remove(i);
                    } else {
                        i += 1;
                    }
                }
            }
            let a = lower_expr(ctx, arg);
            hir::Expr::App(Box::new(f), Box::new(a), *span)
        }

        ast::Expr::Infix(lhs, op, rhs, span) => {
            // A backtick-infix base helper (``(==) `on` isDigit``,
            // ``f `comparing` g`` is rare but legal): the desugared lambda
            // applied to both operands, as for the prefix spelling.
            if matches!(op.name.as_str(), "on" | "comparing") {
                if let Some(helper) = desugar_base_helper(ctx, None, op.name, *span) {
                    let l = lower_expr(ctx, lhs);
                    let r = lower_expr(ctx, rhs);
                    let app1 = hir::Expr::App(Box::new(helper), Box::new(l), *span);
                    return hir::Expr::App(Box::new(app1), Box::new(r), *span);
                }
            }
            // `f =<< m` IS `m >>= f` (Haskell report: `(=<<) = flip (>>=)`).
            // Carried through as its own operator, every later stage needs a
            // flipped twin of whatever it does for `>>=` — and the monad
            // dispatch in hir-to-core has none, so a parser bind written this
            // way fell through to the generic builtin bind and
            // `(\c -> return [c,c]) =<< letter` returned "" instead of "aa".
            // Rewriting here, ahead of typeck, means there is one bind to
            // support rather than two.
            if op.name.as_str() == "=<<" && operator_is_builtin(ctx, op.name) {
                if let Some(bind) = ctx.lookup_value(Symbol::intern(">>=")) {
                    let bind_expr = hir::Expr::Var(ctx.def_ref(bind, *span));
                    let action = lower_expr(ctx, rhs);
                    let k = lower_expr(ctx, lhs);
                    let app1 = hir::Expr::App(Box::new(bind_expr), Box::new(action), *span);
                    return hir::Expr::App(Box::new(app1), Box::new(k), *span);
                }
            }
            // `f $ x` IS `f x`, and keeping the operator hides the head: every
            // later stage sees an application of `$`, so a CLASS METHOD on the
            // left is never dispatched. `return $ return $ B.str t` in pandoc's
            // `symbol` left both `return`s as the builtin's identity and the
            // parser's action became the `Text` itself ("not a closure").
            // pandoc writes `$` 7755 times, so this is not a corner.
            //
            // `$!` goes the same way: bhc evaluates a call's arguments eagerly
            // unless `arg_should_thunk` finds the argument can diverge — and
            // forcing one of those is exactly what must not happen — so direct
            // application already gives `$!` its strictness. (The `$!` builtin
            // stays for the non-infix spellings, `($!) f x` and sections.)
            // `m $> x` IS `fmap (const x) m`, and `$>` has no implementation at
            // all — the RTS aborts with `stub: $> not implemented`, which is
            // where `readMarkdown` stops on a one-line document. `fmap` is
            // implemented for every functor, builtin and user-defined, and its
            // dispatch reads the LAST operand — the action, which keeps its own
            // span here. pandoc writes `$>` 33 times.
            // Only `$>`: `<$` has a dispatch path of its own for user instances
            // (`is_fmap_like_method`, rewritten through the instance's `fmap`),
            // and routing its 407 pandoc call sites through synthesized nodes
            // would lose the element type that `show`/`==` need.
            if op.name.as_str() == "$>" && operator_is_builtin(ctx, op.name) {
                let (value, action) = (rhs, lhs);
                if let (Some(fmap_id), Some(const_id)) = (
                    ctx.lookup_value(Symbol::intern("fmap")),
                    ctx.lookup_value(Symbol::intern("const")),
                ) {
                    let value_core = lower_expr(ctx, value);
                    let action_core = lower_expr(ctx, action);
                    let const_fn = hir::Expr::App(
                        Box::new(hir::Expr::Var(ctx.def_ref(const_id, *span))),
                        Box::new(value_core),
                        *span,
                    );
                    let fmapped = hir::Expr::App(
                        Box::new(hir::Expr::Var(ctx.def_ref(fmap_id, *span))),
                        Box::new(const_fn),
                        *span,
                    );
                    return hir::Expr::App(Box::new(fmapped), Box::new(action_core), *span);
                }
            }
            // `f >=> g` IS `\x -> f x >>= g`, and `<=<` is the same flipped. The
            // lambda's parameter is spelled so no source name can capture it.
            if matches!(op.name.as_str(), ">=>" | "<=<") && operator_is_builtin(ctx, op.name) {
                let (first, second) = if op.name.as_str() == ">=>" {
                    (lhs, rhs)
                } else {
                    (rhs, lhs)
                };
                let param = bhc_intern::Ident::new(Symbol::intern("kleisli$arg"));
                let call_first =
                    ast::Expr::App(first.clone(), Box::new(ast::Expr::Var(param, *span)), *span);
                let bind = ast::Expr::Infix(
                    Box::new(call_first),
                    bhc_intern::Ident::new(Symbol::intern(">>=")),
                    second.clone(),
                    *span,
                );
                let lambda =
                    ast::Expr::Lam(vec![ast::Pat::Var(param, *span)], Box::new(bind), *span);
                return lower_expr(ctx, &lambda);
            }
            if matches!(op.name.as_str(), "$" | "$!") && operator_is_builtin(ctx, op.name) {
                let f = lower_expr(ctx, lhs);
                let a = lower_expr(ctx, rhs);
                return hir::Expr::App(Box::new(f), Box::new(a), *span);
            }
            // Desugar infix to prefix: a `op` b -> op a b
            // For qualified names like "E.catch", check the last part (after the last dot)
            let op_name_str = op.name.as_str();
            let is_con = if let Some(dot_pos) = op_name_str.rfind('.') {
                // Only treat as qualified if the part before the dot looks like a module
                // (starts with uppercase). Otherwise `.:` would incorrectly split into
                // qualifier="" and operator ":" which starts with ':'.
                let before_dot = &op_name_str[..dot_pos];
                let is_qualified = before_dot.chars().next().is_some_and(char::is_uppercase);
                if is_qualified {
                    // Qualified name - check the part after the last dot
                    op_name_str[dot_pos + 1..]
                        .chars()
                        .next()
                        .is_some_and(|c| c.is_uppercase() || c == ':')
                } else {
                    // Not a real qualifier (e.g. `.:` operator) - check first char
                    op_name_str
                        .chars()
                        .next()
                        .is_some_and(|c| c.is_uppercase() || c == ':')
                }
            } else {
                // Unqualified name - check the first character
                op_name_str
                    .chars()
                    .next()
                    .is_some_and(|c| c.is_uppercase() || c == ':')
            };
            // The operator gets a span of its own — the text between its
            // operands — under the closure IO model (spec/BHC-BRIEF-0005).
            // Sharing the application's span, its recorded type was the
            // application's RESULT, so a class method written infix
            // (``m `catchError` h``) could not be dispatched from its type.
            let op_span = if bhc_types::io_closure_mode() && lhs.span().hi < rhs.span().lo {
                Span::new(lhs.span().hi, rhs.span().lo)
            } else {
                *span
            };
            let op_expr = if is_con {
                // Constructor
                if let Some(def_id) = resolve_constructor(ctx, op.name, *span) {
                    hir::Expr::Con(ctx.def_ref(def_id, *span))
                } else {
                    hir::Expr::Error(*span)
                }
            } else if let Some(dot_pos) = op_name_str.rfind('.') {
                // Qualified variable/operator in backtick position, e.g. `B.isPrefixOf`
                let qualifier = Symbol::intern(&op_name_str[..dot_pos]);
                let base_name = Symbol::intern(&op_name_str[dot_pos + 1..]);
                if let Some(def_id) = ctx.resolve_qualified_var(qualifier, base_name) {
                    ctx.warn_if_stub(def_id, op_name_str, *span);
                    hir::Expr::Var(ctx.def_ref(def_id, op_span))
                } else {
                    ctx.error(crate::LowerError::UnboundVar {
                        name: op_name_str.to_string(),
                        span: *span,
                    });
                    let def_id = ctx.fresh_def_id();
                    ctx.define(def_id, op.name, DefKind::Value, *span);
                    hir::Expr::Var(ctx.def_ref(def_id, op_span))
                }
            } else {
                // Unqualified variable/operator
                if let Some(def_id) = resolve_var(ctx, op.name, *span) {
                    hir::Expr::Var(ctx.def_ref(def_id, op_span))
                } else {
                    // Create placeholder
                    let def_id = ctx.fresh_def_id();
                    ctx.define(def_id, op.name, DefKind::Value, *span);
                    hir::Expr::Var(ctx.def_ref(def_id, op_span))
                }
            };
            let l = lower_expr(ctx, lhs);
            let r = lower_expr(ctx, rhs);
            let app1 = hir::Expr::App(Box::new(op_expr), Box::new(l), *span);
            hir::Expr::App(Box::new(app1), Box::new(r), *span)
        }

        ast::Expr::Neg(inner, span) => {
            // Desugar negation: -e -> negate e
            let negate_sym = Symbol::intern("negate");
            if let Some(def_id) = ctx.lookup_value(negate_sym) {
                let negate = hir::Expr::Var(ctx.def_ref(def_id, *span));
                let e = lower_expr(ctx, inner);
                hir::Expr::App(Box::new(negate), Box::new(e), *span)
            } else {
                hir::Expr::Error(*span)
            }
        }

        ast::Expr::Lam(pats, body, span) => ctx.in_scope(|ctx| {
            let mut hir_pats = Vec::new();
            for p in pats {
                bind_pattern(ctx, p);
                hir_pats.push(lower_pat(ctx, p));
            }
            let e = lower_expr(ctx, body);
            hir::Expr::Lam(hir_pats, Box::new(e), *span)
        }),

        ast::Expr::Let(decls, body, span) => ctx.in_scope(|ctx| {
            // Bind all declarations first
            for decl in decls {
                if let ast::Decl::FunBind(fb) = decl {
                    // Check for pattern binding (special name $patbind)
                    if fb.name.name.as_str() == "$patbind"
                        && fb.clauses.len() == 1
                        && fb.clauses[0].pats.len() == 1
                    {
                        // Pattern binding: (x, y) = expr
                        // Bind variables from the pattern
                        bind_pattern(ctx, &fb.clauses[0].pats[0]);
                    } else {
                        // Regular function binding
                        let def_id = ctx.fresh_def_id();
                        ctx.define(def_id, fb.name.name, DefKind::Value, fb.span);
                        ctx.bind_value(fb.name.name, def_id);
                    }
                }
            }

            // Lower bindings
            let bindings: Vec<hir::Binding> = decls
                .iter()
                .filter_map(|d| {
                    if let ast::Decl::FunBind(fb) = d {
                        lower_local_fun_bind(ctx, fb)
                    } else {
                        None
                    }
                })
                .collect();
            let mut bindings = bindings;
            attach_local_sigs(ctx, decls, &mut bindings);

            let e = lower_expr(ctx, body);
            hir::Expr::Let(bindings, Box::new(e), *span)
        }),

        ast::Expr::If(cond, then_branch, else_branch, span) => {
            let c = lower_expr(ctx, cond);
            let t = lower_expr(ctx, then_branch);
            let e = lower_expr(ctx, else_branch);
            hir::Expr::If(Box::new(c), Box::new(t), Box::new(e), *span)
        }

        ast::Expr::Case(scrutinee, alts, span) => {
            let s = lower_expr(ctx, scrutinee);
            let guarded_before_last = alts.len() > 1
                && alts[..alts.len() - 1]
                    .iter()
                    .any(|alt| matches!(alt.rhs, ast::Rhs::Guarded(..)));
            if guarded_before_last {
                return lower_case_with_guard_fallthrough(ctx, s, alts, *span);
            }
            let hir_alts: Vec<hir::CaseAlt> =
                alts.iter().map(|alt| lower_alt(ctx, alt, None)).collect();
            hir::Expr::Case(Box::new(s), hir_alts, *span)
        }

        ast::Expr::Do(stmts, span) => desugar::desugar_do(ctx, stmts, *span, lower_expr, lower_pat),

        ast::Expr::ListComp(expr, stmts, span) => {
            desugar::desugar_list_comp(ctx, expr, stmts, *span, lower_expr, lower_pat)
        }

        ast::Expr::Tuple(exprs, span) => {
            let es: Vec<hir::Expr> = exprs.iter().map(|e| lower_expr(ctx, e)).collect();
            hir::Expr::Tuple(es, *span)
        }

        ast::Expr::List(exprs, span) => {
            let es: Vec<hir::Expr> = exprs.iter().map(|e| lower_expr(ctx, e)).collect();
            hir::Expr::List(es, *span)
        }

        ast::Expr::ArithSeq(seq, span) => {
            // Desugar arithmetic sequences
            lower_arith_seq(ctx, seq, *span)
        }

        ast::Expr::RecordCon(con, fields, has_wildcard, span) => {
            let con_name = con.name;
            if let Some(def_id) = resolve_constructor(ctx, con_name, *span) {
                let con_ref = ctx.def_ref(def_id, *span);
                let mut hir_fields = Vec::with_capacity(fields.len());
                for f in fields {
                    let value = if let Some(e) = &f.value {
                        lower_expr(ctx, e)
                    } else {
                        // Punning: Foo { x } means Foo { x = x }
                        let name = f.name.name;
                        if let Some(def_id) = ctx.lookup_value(name) {
                            hir::Expr::Var(ctx.def_ref(def_id, f.span))
                        } else {
                            hir::Expr::Error(f.span)
                        }
                    };
                    hir_fields.push(hir::FieldExpr {
                        name: f.name.name,
                        value,
                        span: f.span,
                    });
                }
                // RecordWildCards: expand `..` to include remaining fields from scope
                if *has_wildcard {
                    if let Some(field_names) = ctx.get_constructor_field_names(def_id) {
                        let existing: rustc_hash::FxHashSet<_> =
                            hir_fields.iter().map(|f| f.name).collect();
                        for field_name in field_names {
                            if !existing.contains(&field_name) {
                                if let Some(val_id) = ctx.lookup_value(field_name) {
                                    hir_fields.push(hir::FieldExpr {
                                        name: field_name,
                                        value: hir::Expr::Var(ctx.def_ref(val_id, *span)),
                                        span: *span,
                                    });
                                }
                            }
                        }
                    }
                }
                hir::Expr::Record(con_ref, hir_fields, *span)
            } else {
                hir::Expr::Error(*span)
            }
        }

        ast::Expr::QualRecordCon(module_name, con, fields, has_wildcard, span) => {
            let qualifier = Symbol::intern(&module_name.to_string());
            let con_name = con.name;
            if let Some(def_id) = ctx.resolve_qualified_constructor(qualifier, con_name) {
                let con_ref = ctx.def_ref(def_id, *span);
                let mut hir_fields = Vec::with_capacity(fields.len());
                for f in fields {
                    let value = if let Some(e) = &f.value {
                        lower_expr(ctx, e)
                    } else {
                        // Punning: Foo { x } means Foo { x = x }
                        let name = f.name.name;
                        if let Some(def_id) = ctx.lookup_value(name) {
                            hir::Expr::Var(ctx.def_ref(def_id, f.span))
                        } else {
                            hir::Expr::Error(f.span)
                        }
                    };
                    hir_fields.push(hir::FieldExpr {
                        name: f.name.name,
                        value,
                        span: f.span,
                    });
                }
                if *has_wildcard {
                    if let Some(field_names) = ctx.get_constructor_field_names(def_id) {
                        let existing: rustc_hash::FxHashSet<_> =
                            hir_fields.iter().map(|f| f.name).collect();
                        for field_name in field_names {
                            if !existing.contains(&field_name) {
                                if let Some(val_id) = ctx.lookup_value(field_name) {
                                    hir_fields.push(hir::FieldExpr {
                                        name: field_name,
                                        value: hir::Expr::Var(ctx.def_ref(val_id, *span)),
                                        span: *span,
                                    });
                                }
                            }
                        }
                    }
                }
                hir::Expr::Record(con_ref, hir_fields, *span)
            } else {
                let qual_name = format!("{}.{}", module_name, con_name.as_str());
                ctx.error(crate::LowerError::UnboundCon {
                    name: qual_name,
                    span: *span,
                });
                hir::Expr::Error(*span)
            }
        }

        ast::Expr::RecordUpd(base, fields, span) => {
            let b = lower_expr(ctx, base);
            let mut hir_fields = Vec::with_capacity(fields.len());
            for f in fields {
                let value = match &f.value {
                    Some(e) => lower_expr(ctx, e),
                    None => hir::Expr::Error(f.span),
                };
                hir_fields.push(hir::FieldExpr {
                    name: f.name.name,
                    value,
                    span: f.span,
                });
            }
            hir::Expr::RecordUpdate(Box::new(b), hir_fields, *span)
        }

        ast::Expr::Ann(expr, ty, span) => {
            let e = lower_expr(ctx, expr);
            let t = lower_type(ctx, ty);
            hir::Expr::Ann(Box::new(e), t, *span)
        }

        ast::Expr::TypeApp(expr, ty, span) => {
            let e = lower_expr(ctx, expr);
            let t = lower_type(ctx, ty);
            hir::Expr::TypeApp(Box::new(e), t, *span)
        }

        ast::Expr::Paren(inner, _) => lower_expr(ctx, inner),

        ast::Expr::Lazy(inner, _span) => {
            // For now, just lower the inner expression
            // TODO: Handle lazy block semantics
            lower_expr(ctx, inner)
        }

        // Wildcard in expression context is a typed hole
        ast::Expr::Wildcard(span) => hir::Expr::Error(*span),
    }
}

/// Lower a case alternative.
/// Lower a `case` in which a guarded alternative is not the last one.
///
/// When every guard of an alternative fails, matching continues with the
/// NEXT alternative: `case s of { (x:_) | x == c -> Just x; _ -> Nothing }`
/// is `Nothing` for a non-matching `x`. Guards are desugared to `if`
/// chains here, so each alternative becomes its own case whose guard
/// failure — and whose pattern failure — resumes at the next one:
///
/// ```text
/// let s = e
///     f2 = case s of { p2 … ; _ -> error }
///     f1 = case s of { p1 | g -> e1 | otherwise-fail -> f2 ; _ -> f2 }
/// in case s of { p0 … -> … f1 … ; _ -> f1 }
/// ```
///
/// Each resume point is a `let`, so later alternatives are shared rather
/// than copied into every failure branch.
fn lower_case_with_guard_fallthrough(
    ctx: &mut LowerContext,
    scrutinee: hir::Expr,
    alts: &[ast::Alt],
    span: Span,
) -> hir::Expr {
    let scrut_name = Symbol::intern("$cscrut");
    let scrut_id = ctx.fresh_def_id();
    ctx.define(scrut_id, scrut_name, DefKind::Value, span);
    let scrut_ref = || {
        hir::Expr::Var(hir::DefRef {
            def_id: scrut_id,
            span,
        })
    };

    let mut resume: Option<hir::Expr> = None;
    let mut resume_binds: Vec<hir::Binding> = Vec::new(); // f_{n-1} first
    let mut body = None;
    for (i, alt) in alts.iter().enumerate().rev() {
        let mut case_alts = vec![lower_alt(ctx, alt, resume.clone())];
        if let Some(next) = &resume {
            case_alts.push(hir::CaseAlt {
                pat: hir::Pat::Wild(span),
                guards: vec![],
                rhs: next.clone(),
                span,
            });
        }
        let case_i = hir::Expr::Case(Box::new(scrut_ref()), case_alts, span);
        if i == 0 {
            body = Some(case_i);
        } else {
            let name = Symbol::intern(&format!("$caseresume{i}"));
            let id = ctx.fresh_def_id();
            ctx.define(id, name, DefKind::Value, span);
            resume_binds.push(hir::Binding {
                pat: hir::Pat::Var(name, id, span),
                sig: None,
                rhs: case_i,
                span,
            });
            resume = Some(hir::Expr::Var(hir::DefRef { def_id: id, span }));
        }
    }
    let mut result = body.unwrap_or_else(|| hir::Expr::Case(Box::new(scrut_ref()), vec![], span));
    // f_1 innermost, f_{n-1} outermost: each f_i sees f_{i+1}. The vector
    // holds f_{n-1} first, so wrap from its far end.
    for bind in resume_binds.into_iter().rev() {
        result = hir::Expr::Let(vec![bind], Box::new(result), span);
    }
    let scrut_bind = hir::Binding {
        pat: hir::Pat::Var(scrut_name, scrut_id, span),
        sig: None,
        rhs: scrutinee,
        span,
    };
    hir::Expr::Let(vec![scrut_bind], Box::new(result), span)
}

/// Lower one `case` alternative. `guard_fallback` is the result when every
/// guard fails (the next alternative); `None` keeps the pattern-match error.
fn lower_alt(
    ctx: &mut LowerContext,
    alt: &ast::Alt,
    guard_fallback: Option<hir::Expr>,
) -> hir::CaseAlt {
    ctx.in_scope(|ctx| {
        // Bind pattern variables first
        bind_pattern(ctx, &alt.pat);
        let pat = lower_pat(ctx, &alt.pat);

        // Handle where bindings (they scope over the RHS)
        if !alt.wheres.is_empty() {
            ctx.enter_scope();
            // Pre-bind all where clause names
            for where_decl in &alt.wheres {
                if let ast::Decl::FunBind(fb) = where_decl {
                    if fb.name.name.as_str() == "$patbind"
                        && fb.clauses.len() == 1
                        && fb.clauses[0].pats.len() == 1
                    {
                        // Pattern binding: bind all variables in the pattern
                        bind_pattern(ctx, &fb.clauses[0].pats[0]);
                    } else {
                        // Regular function binding
                        let def_id = ctx.fresh_def_id();
                        ctx.define(def_id, fb.name.name, DefKind::Value, fb.span);
                        ctx.bind_value(fb.name.name, def_id);
                    }
                }
            }
        }

        // Lower the RHS (where clause bindings are now in scope)
        let rhs_expr = match (&alt.rhs, guard_fallback) {
            (ast::Rhs::Guarded(guards, gspan), Some(fallback)) => desugar::desugar_guarded_rhs_or(
                ctx,
                guards,
                fallback,
                *gspan,
                &|ctx, e| lower_expr(ctx, e),
                &|ctx, p| lower_pat(ctx, p),
            ),
            (rhs, _) => lower_rhs(ctx, rhs),
        };

        // Wrap in let if there are where bindings
        let final_rhs = if alt.wheres.is_empty() {
            rhs_expr
        } else {
            let bindings: Vec<hir::Binding> = alt
                .wheres
                .iter()
                .filter_map(|d| {
                    if let ast::Decl::FunBind(fb) = d {
                        // Check for pattern binding (special name $patbind)
                        if fb.name.name.as_str() == "$patbind"
                            && fb.clauses.len() == 1
                            && fb.clauses[0].pats.len() == 1
                        {
                            // Pattern binding: (x, y) = expr or (x :| xs) = expr
                            let pat = lower_pat(ctx, &fb.clauses[0].pats[0]);
                            let rhs = lower_clause_rhs_with_wheres(ctx, &fb.clauses[0]);
                            return Some(hir::Binding {
                                pat,
                                sig: None,
                                rhs,
                                span: fb.span,
                            });
                        }

                        // Look up the DefId that was bound for this where binding
                        let def_id = ctx
                            .lookup_value(fb.name.name)
                            .expect("where binding should be bound");

                        // For simple bindings (no parameters)
                        if fb.clauses.len() == 1 && fb.clauses[0].pats.is_empty() {
                            let rhs = lower_clause_rhs_with_wheres(ctx, &fb.clauses[0]);
                            return Some(hir::Binding {
                                pat: hir::Pat::Var(fb.name.name, def_id, fb.span),
                                sig: None,
                                rhs,
                                span: fb.span,
                            });
                        }

                        // For function bindings with parameters, lower to a lambda
                        if fb.clauses.len() == 1 {
                            let clause = &fb.clauses[0];
                            ctx.enter_scope();
                            for p in &clause.pats {
                                bind_pattern(ctx, p);
                            }
                            let mut pats: Vec<hir::Pat> = Vec::new();
                            for p in &clause.pats {
                                pats.push(lower_pat(ctx, p));
                            }
                            let body = lower_rhs(ctx, &clause.rhs);
                            ctx.exit_scope();

                            let lam = hir::Expr::Lam(pats, Box::new(body), fb.span);
                            return Some(hir::Binding {
                                pat: hir::Pat::Var(fb.name.name, def_id, fb.span),
                                sig: None,
                                rhs: lam,
                                span: fb.span,
                            });
                        }

                        // Multi-clause where bindings would need more work
                        None
                    } else {
                        None
                    }
                })
                .collect();

            ctx.exit_scope();
            hir::Expr::Let(bindings, Box::new(rhs_expr), alt.span)
        };

        hir::CaseAlt {
            pat,
            guards: vec![],
            rhs: final_rhs,
            span: alt.span,
        }
    })
}

/// Lower a pattern.
fn lower_pat(ctx: &mut LowerContext, pat: &ast::Pat) -> hir::Pat {
    match pat {
        ast::Pat::Var(ident, span) => {
            // Look up the DefId that was bound by bind_pattern
            let def_id = ctx
                .lookup_value(ident.name)
                .expect("pattern variable should be bound");
            hir::Pat::Var(ident.name, def_id, *span)
        }

        ast::Pat::Wildcard(span) => hir::Pat::Wild(*span),

        ast::Pat::Lit(lit, span) => {
            let hir_lit = lower_lit(lit);
            hir::Pat::Lit(hir_lit, *span)
        }

        ast::Pat::Con(ident, pats, span) => {
            let con_name = ident.name;
            if let Some(view) = error_call_view(ctx, con_name, pats, *span) {
                return lower_pat(ctx, &view);
            }
            if let Some(view) = arith_exception_view(ctx, con_name, pats, *span) {
                return lower_pat(ctx, &view);
            }
            // MagicHash: a boxing-constructor pattern `I# n` is identity — bind
            // `n` to the (boxed) scrutinee directly.
            if let Some((_, to)) = state_view_con(ctx, con_name).filter(|_| !pats.is_empty()) {
                // A view of several fields answers them as a tuple (`BS fp n`).
                let target = if pats.len() == 1 {
                    pats[0].clone()
                } else {
                    ast::Pat::Tuple(pats.clone(), *span)
                };
                // A partial view answers `Just` the fields.
                let target = if is_partial_view_con(con_name) {
                    ast::Pat::Con(Ident::new(Symbol::intern("Just")), vec![target], *span)
                } else {
                    target
                };
                let view = ast::Pat::View(
                    Box::new(ast::Expr::Var(Ident::new(Symbol::intern(to)), *span)),
                    Box::new(target),
                    *span,
                );
                return lower_pat(ctx, &view);
            }
            if (is_magic_hash_box_con(con_name.as_str()) || is_addr_box_con(ctx, con_name))
                && pats.len() == 1
            {
                return lower_pat(ctx, &pats[0]);
            }
            // Check if this is a pattern synonym and expand it
            if let Some((syn_args, syn_pat)) = ctx.lookup_pattern_synonym(con_name).cloned() {
                let expanded = substitute_pattern_synonym(&syn_pat, &syn_args, pats, *span);
                return lower_pat(ctx, &expanded);
            }
            if let Some(def_id) = resolve_constructor(ctx, con_name, *span) {
                let con_ref = ctx.def_ref(def_id, *span);
                let hir_pats: Vec<hir::Pat> = pats.iter().map(|p| lower_pat(ctx, p)).collect();
                hir::Pat::Con(con_ref, hir_pats, *span)
            } else {
                hir::Pat::Error(*span)
            }
        }

        ast::Pat::Infix(lhs, op, rhs, span) => {
            // Desugar infix pattern: x : xs -> (:) x xs
            let con_name = op.name;
            if let Some(def_id) = resolve_constructor(ctx, con_name, *span) {
                let con_ref = ctx.def_ref(def_id, *span);
                let l = lower_pat(ctx, lhs);
                let r = lower_pat(ctx, rhs);
                hir::Pat::Con(con_ref, vec![l, r], *span)
            } else {
                hir::Pat::Error(*span)
            }
        }

        ast::Pat::Tuple(pats, span) => {
            // Tuple pattern is sugar for tuple constructor
            let tuple_sym =
                Symbol::intern(&format!("({})", ",".repeat(pats.len().saturating_sub(1))));
            // Use existing constructor if available, otherwise create one
            let def_id = ctx.lookup_constructor(tuple_sym).unwrap_or_else(|| {
                let id = ctx.fresh_def_id();
                ctx.define(id, tuple_sym, DefKind::Constructor, *span);
                id
            });
            let tuple_ref = ctx.def_ref(def_id, *span);

            let hir_pats: Vec<hir::Pat> = pats.iter().map(|p| lower_pat(ctx, p)).collect();
            hir::Pat::Con(tuple_ref, hir_pats, *span)
        }

        ast::Pat::List(pats, span) => {
            // Desugar list pattern to cons chain
            desugar_list_pat(ctx, pats, *span)
        }

        ast::Pat::As(ident, inner, span) => {
            // Look up the DefId that was bound by bind_pattern
            let def_id = ctx
                .lookup_value(ident.name)
                .expect("as-pattern should be bound");
            let p = lower_pat(ctx, inner);
            hir::Pat::As(ident.name, def_id, Box::new(p), *span)
        }

        ast::Pat::Lazy(inner, _span) => {
            // For now, just lower the inner pattern
            lower_pat(ctx, inner)
        }

        ast::Pat::Bang(inner, _span) => {
            // For now, just lower the inner pattern
            lower_pat(ctx, inner)
        }

        ast::Pat::Record(con, fields, has_wildcard, span) => {
            let con_name = con.name;
            // `SimpleFigure {}` names a pattern synonym and matches it whatever
            // its arguments are — pandoc's `Writers.Texinfo` uses exactly that
            // to ask "is this a figure?". Expand with a wildcard per argument.
            if fields.is_empty() && !*has_wildcard {
                if let Some((syn_args, syn_pat)) = ctx.lookup_pattern_synonym(con_name).cloned() {
                    let wilds: Vec<ast::Pat> =
                        syn_args.iter().map(|_| ast::Pat::Wildcard(*span)).collect();
                    let expanded = substitute_pattern_synonym(&syn_pat, &syn_args, &wilds, *span);
                    return lower_pat(ctx, &expanded);
                }
            }
            if let Some(def_id) = resolve_constructor(ctx, con_name, *span) {
                let con_ref = ctx.def_ref(def_id, *span);
                let mut hir_field_pats: Vec<hir::FieldPat> = Vec::with_capacity(fields.len());
                for f in fields {
                    let pat = if let Some(p) = &f.pat {
                        lower_pat(ctx, p)
                    } else {
                        // Punned field: Foo { x } binds x
                        let field_def_id = ctx
                            .lookup_value(f.name.name)
                            .expect("punned field should be bound");
                        hir::Pat::Var(f.name.name, field_def_id, f.span)
                    };
                    hir_field_pats.push(hir::FieldPat {
                        name: f.name.name,
                        pat,
                        span: f.span,
                    });
                }
                // RecordWildCards: expand `..` to bind remaining fields as variables
                if *has_wildcard {
                    if let Some(field_names) = ctx.get_constructor_field_names(def_id) {
                        let existing: rustc_hash::FxHashSet<_> =
                            hir_field_pats.iter().map(|f| f.name).collect();
                        for field_name in field_names {
                            if !existing.contains(&field_name) {
                                // Reuse the DefId already bound by collect_pattern_bindings
                                let field_def_id = ctx
                                    .lookup_value(field_name)
                                    .expect("wildcard field should be bound");
                                hir_field_pats.push(hir::FieldPat {
                                    name: field_name,
                                    pat: hir::Pat::Var(field_name, field_def_id, *span),
                                    span: *span,
                                });
                            }
                        }
                    }
                }
                hir::Pat::RecordCon(con_ref, hir_field_pats, *span)
            } else {
                hir::Pat::Error(*span)
            }
        }

        ast::Pat::QualCon(module_name, ident, pats, span) => {
            if let Some(view) = error_call_view(ctx, ident.name, pats, *span) {
                return lower_pat(ctx, &view);
            }
            if let Some(view) = arith_exception_view(ctx, ident.name, pats, *span) {
                return lower_pat(ctx, &view);
            }
            // `GHCST.ST m`: GHC's `ST` constructor, qualified (see
            // `state_view_con`).
            if let Some((_, to)) = state_view_con(ctx, ident.name).filter(|_| !pats.is_empty()) {
                let target = if pats.len() == 1 {
                    pats[0].clone()
                } else {
                    ast::Pat::Tuple(pats.clone(), *span)
                };
                // A partial view answers `Just` the fields.
                let target = if is_partial_view_con(ident.name) {
                    ast::Pat::Con(Ident::new(Symbol::intern("Just")), vec![target], *span)
                } else {
                    target
                };
                let view = ast::Pat::View(
                    Box::new(ast::Expr::Var(Ident::new(Symbol::intern(to)), *span)),
                    Box::new(target),
                    *span,
                );
                return lower_pat(ctx, &view);
            }
            // Qualified constructor like W.StackSet x y
            let qualifier = Symbol::intern(&module_name.to_string());
            let con_name = ident.name;
            if let Some(def_id) = ctx.resolve_qualified_constructor(qualifier, con_name) {
                let con_ref = ctx.def_ref(def_id, *span);
                let hir_pats: Vec<hir::Pat> = pats.iter().map(|p| lower_pat(ctx, p)).collect();
                hir::Pat::Con(con_ref, hir_pats, *span)
            } else {
                // Fall back to creating a placeholder with the full qualified name
                let qual_name = format!("{}.{}", module_name, con_name.as_str());
                let qual_sym = Symbol::intern(&qual_name);
                ctx.error(crate::LowerError::UnboundCon {
                    name: qual_name,
                    span: *span,
                });
                let def_id = ctx.fresh_def_id();
                ctx.define(def_id, qual_sym, DefKind::Constructor, *span);
                let con_ref = ctx.def_ref(def_id, *span);
                let hir_pats: Vec<hir::Pat> = pats.iter().map(|p| lower_pat(ctx, p)).collect();
                hir::Pat::Con(con_ref, hir_pats, *span)
            }
        }

        ast::Pat::QualRecord(module_name, con, fields, _has_wildcard, span) => {
            // Qualified record pattern like XMonad.XConfig { modMask = m }
            let qualifier = Symbol::intern(&module_name.to_string());
            let con_name = con.name;
            if let Some(def_id) = ctx.resolve_qualified_constructor(qualifier, con_name) {
                let con_ref = ctx.def_ref(def_id, *span);
                let mut hir_field_pats: Vec<hir::FieldPat> = Vec::with_capacity(fields.len());
                for f in fields {
                    let pat = if let Some(p) = &f.pat {
                        lower_pat(ctx, p)
                    } else {
                        // Punned field: Foo { x } binds x
                        let field_def_id = ctx
                            .lookup_value(f.name.name)
                            .expect("punned field should be bound");
                        hir::Pat::Var(f.name.name, field_def_id, f.span)
                    };
                    hir_field_pats.push(hir::FieldPat {
                        name: f.name.name,
                        pat,
                        span: f.span,
                    });
                }
                hir::Pat::RecordCon(con_ref, hir_field_pats, *span)
            } else {
                // Fall back to creating a placeholder with the full qualified name
                let qual_name = format!("{}.{}", module_name, con_name.as_str());
                let qual_sym = Symbol::intern(&qual_name);
                ctx.error(crate::LowerError::UnboundCon {
                    name: qual_name,
                    span: *span,
                });
                let def_id = ctx.fresh_def_id();
                ctx.define(def_id, qual_sym, DefKind::Constructor, *span);
                let con_ref = ctx.def_ref(def_id, *span);
                let mut hir_field_pats: Vec<hir::FieldPat> = Vec::with_capacity(fields.len());
                for f in fields {
                    let pat = if let Some(p) = &f.pat {
                        lower_pat(ctx, p)
                    } else {
                        let field_def_id = ctx
                            .lookup_value(f.name.name)
                            .expect("punned field should be bound");
                        hir::Pat::Var(f.name.name, field_def_id, f.span)
                    };
                    hir_field_pats.push(hir::FieldPat {
                        name: f.name.name,
                        pat,
                        span: f.span,
                    });
                }
                hir::Pat::RecordCon(con_ref, hir_field_pats, *span)
            }
        }

        ast::Pat::Paren(inner, _) => lower_pat(ctx, inner),

        ast::Pat::Ann(inner, ty, span) => {
            let p = lower_pat(ctx, inner);
            let t = lower_type(ctx, ty);
            hir::Pat::Ann(Box::new(p), t, *span)
        }

        // View patterns: (expr -> pat)
        // Lower both the view expression and result pattern into HIR.
        // The actual desugaring happens in HIR→Core pattern compilation.
        ast::Pat::View(view_expr, result_pat, span) => {
            let hir_view_expr = lower_expr(ctx, view_expr);
            let hir_result_pat = lower_pat(ctx, result_pat);
            hir::Pat::View(Box::new(hir_view_expr), Box::new(hir_result_pat), *span)
        }
    }
}

/// Desugar a list pattern [p1, p2, ...] to p1 : p2 : ... : []
fn desugar_list_pat(ctx: &mut LowerContext, pats: &[ast::Pat], span: Span) -> hir::Pat {
    let nil_sym = Symbol::intern("[]");
    let cons_sym = Symbol::intern(":");

    // Start with nil pattern
    let nil_def = ctx.lookup_constructor(nil_sym).unwrap_or_else(|| {
        let id = ctx.fresh_def_id();
        ctx.define(id, nil_sym, DefKind::Constructor, span);
        id
    });
    let nil_ref = ctx.def_ref(nil_def, span);

    pats.iter()
        .rev()
        .fold(hir::Pat::Con(nil_ref, vec![], span), |acc, p| {
            let cons_def = ctx.lookup_constructor(cons_sym).unwrap_or_else(|| {
                let id = ctx.fresh_def_id();
                ctx.define(id, cons_sym, DefKind::Constructor, span);
                id
            });
            let cons_ref = ctx.def_ref(cons_def, span);
            let hir_p = lower_pat(ctx, p);
            hir::Pat::Con(cons_ref, vec![hir_p, acc], span)
        })
}

/// Whether an operator name still resolves to bhc's own builtin, rather than to
/// a definition from the module being compiled or one of its imports. The
/// desugarings of `$`, `$!` and `=<<` below rest on their standard meanings, so
/// they must not fire for a module that defines an operator of the same name.
fn operator_is_builtin(ctx: &LowerContext, name: Symbol) -> bool {
    // Builtins (and interface imports) are defined with a dummy span; a
    // definition in the module being compiled has a real one. DefId ranges do
    // not answer this — `$` is allocated above `BUILTIN_DEF_LIMIT`.
    ctx.lookup_value(name)
        .and_then(|d| ctx.lookup_def(d))
        .is_some_and(|info| info.span == Span::DUMMY)
}

/// `Debug.Trace`'s helpers, in terms of `trace` and `show`, as base defines
/// them:
///
/// - `traceShow a b`  is `trace (show a) b`
/// - `traceShowId a`  is `trace (show a) a`
/// - `traceM s`       is `trace s (pure ())`
/// - `traceShowM a`   is `trace (show a) (pure ())`
///
/// two `Data.Function`/`Data.Ord` combinators:
///
/// - `on op f a b`    is `op (f a) (f b)`
/// - `comparing f a b` is `compare (f a) (f b)`
///
/// `liftA2 f a b`, which is `fmap f a <*> b`, `subtract x y`, which is
/// `y - x`, and (under the eager IO model, whose built-in State typed it but
/// never generated code for it) `MonadState`'s `state f`, which is
/// `get >>= \s -> let (a, s') = f s in put s' >> return a`, and the
/// containers' `foldMapWithKey f m`, which is `foldMap (\(k, v) -> f k v)
/// (toList m)` (`IntMap` and `HashMap` share `Map`'s representation).
///
/// Desugared here rather than given codegen of their own so `show` and
/// `compare` resolve through the usual class machinery, user types with
/// derived instances included. Only a reference that resolves to the builtin
/// (or the `Debug.Trace` stub) is rewritten; a user's own `traceM` or `on` is
/// left alone.
fn desugar_base_helper(
    ctx: &mut LowerContext,
    qualifier: Option<Symbol>,
    name: Symbol,
    span: Span,
) -> Option<hir::Expr> {
    let helper = name.as_str();
    if !matches!(
        helper,
        "traceShow"
            | "traceShowId"
            | "traceM"
            | "traceShowM"
            | "comparing"
            | "on"
            | "liftA2"
            | "subtract"
            | "state"
            | "foldMapWithKey"
    ) {
        return None;
    }
    // `liftA2` through the class's `fmap`/`<*>` needs their dictionaries at a
    // type variable, which only the closure IO model passes; the eager
    // model keeps its own `liftA2`.
    if helper == "liftA2" && !bhc_types::io_closure_mode() {
        return None;
    }
    // `state` is the eager model's: its built-in State has a scheme for it but
    // no code. The closure model's transformers library defines its own.
    if helper == "state" && bhc_types::io_closure_mode() {
        return None;
    }
    let def_id = match qualifier {
        Some(q) => ctx.resolve_qualified_var(q, name)?,
        None => ctx.lookup_value(name)?,
    };
    let info = ctx.lookup_def(def_id)?;
    if matches!(helper, "comparing" | "on" | "liftA2" | "subtract" | "state") {
        // `comparing` is a real builtin, but its codegen compared the keys as
        // machine integers (and its scheme fixed them to `Int`): `sortBy
        // (comparing area)` with a `Double` key was a type error. As in base,
        // `comparing f a b = compare (f a) (f b)`, so `compare` dispatches on
        // the key's type. Only the builtin (no source span), not a user's
        // own `comparing`. Likewise `on op f a b = op (f a) (f b)`: lowered
        // only as a saturated builtin, `(==) \`on\` isDigit` passed to
        // `groupBy` and applied there crashed.
        if !matches!(info.kind, DefKind::Value | DefKind::StubValue) || info.span != Span::default()
        {
            return None;
        }
    } else if info.kind != DefKind::StubValue {
        return None;
    }
    let ident = |s: &str| bhc_intern::Ident::new(Symbol::intern(s));
    let var = |s: &str| ast::Expr::Var(ident(s), span);
    // A class method the helper calls gets its own zero-width span inside the
    // occurrence: every other node shares the occurrence's span, and the
    // method's type, looked up by span, was then another node's. `comparing
    // (Down . snd)`'s `compare` went untyped and compared the keys as
    // machine ints, not through `Down`'s `Ord`.
    let method = |s: &str, k: u32| {
        let at = span.lo + k.min(span.hi.0.saturating_sub(span.lo.0));
        ast::Expr::Var(ident(s), Span::new(at, at))
    };
    let app = |f: ast::Expr, a: ast::Expr| ast::Expr::App(Box::new(f), Box::new(a), span);
    let lam = |param: &str, body: ast::Expr| {
        ast::Expr::Lam(
            vec![ast::Pat::Var(ident(param), span)],
            Box::new(body),
            span,
        )
    };
    let shown = |param: &str| app(method("builtin$show", 0), var(param));
    let trace = |msg: ast::Expr, value: ast::Expr| app(app(var("builtin$trace"), msg), value);
    let unit_action = || app(method("builtin$pure", 1), ast::Expr::Con(ident("()"), span));
    let desugared = match helper {
        "traceShow" => lam(
            "trace$shown",
            lam(
                "trace$value",
                trace(shown("trace$shown"), var("trace$value")),
            ),
        ),
        "traceShowId" => lam(
            "trace$value",
            trace(shown("trace$value"), var("trace$value")),
        ),
        "traceM" => lam("trace$message", trace(var("trace$message"), unit_action())),
        "on" => lam(
            "on$op",
            lam(
                "on$key",
                lam(
                    "on$a",
                    lam(
                        "on$b",
                        app(
                            app(var("on$op"), app(var("on$key"), var("on$a"))),
                            app(var("on$key"), var("on$b")),
                        ),
                    ),
                ),
            ),
        ),
        // `liftA2 f a b = fmap f a <*> b`, Applicative's default: with a
        // dictionary at a type variable, the class's `fmap` and `<*>`
        // (bhc's Applicative dictionary has no `liftA2` slot).
        "liftA2" => lam(
            "liftA2$f",
            lam(
                "liftA2$a",
                lam(
                    "liftA2$b",
                    app(
                        app(
                            method("builtin$<*>", 0),
                            app(
                                app(method("builtin$fmap", 1), var("liftA2$f")),
                                var("liftA2$a"),
                            ),
                        ),
                        var("liftA2$b"),
                    ),
                ),
            ),
        ),
        // `subtract x y = y - x`, at any `Num` (its builtin was `Int`-only:
        // `map (subtract 1.5) ds` did not type-check).
        "subtract" => lam(
            "subtract$x",
            lam(
                "subtract$y",
                app(
                    app(method("builtin$-", 0), var("subtract$y")),
                    var("subtract$x"),
                ),
            ),
        ),
        "comparing" => lam(
            "comparing$key",
            lam(
                "comparing$a",
                lam(
                    "comparing$b",
                    app(
                        app(
                            method("builtin$compare", 0),
                            app(var("comparing$key"), var("comparing$a")),
                        ),
                        app(var("comparing$key"), var("comparing$b")),
                    ),
                ),
            ),
        ),
        // `state f = get >>= \s -> (\r -> put (snd r) >> return (fst r)) (f s)`:
        // the eager model's built-in State has no `state` of its own.
        "state" => lam(
            "state$f",
            app(
                app(var(">>="), var("get")),
                lam(
                    "state$s",
                    app(
                        lam(
                            "state$r",
                            app(
                                app(var(">>"), app(var("put"), app(var("snd"), var("state$r")))),
                                app(var("return"), app(var("fst"), var("state$r"))),
                            ),
                        ),
                        app(var("state$f"), var("state$s")),
                    ),
                ),
            ),
        ),
        // `foldMap` gets its own span, so its Monoid comes from its type.
        "foldMapWithKey" => lam(
            "fmwk$f",
            lam(
                "fmwk$m",
                app(
                    app(
                        method("builtin$foldMap", 0),
                        ast::Expr::Lam(
                            vec![ast::Pat::Tuple(
                                vec![
                                    ast::Pat::Var(ident("fmwk$k"), span),
                                    ast::Pat::Var(ident("fmwk$v"), span),
                                ],
                                span,
                            )],
                            Box::new(app(app(var("fmwk$f"), var("fmwk$k")), var("fmwk$v"))),
                            span,
                        ),
                    ),
                    app(var("builtin$Data.Map.toList"), var("fmwk$m")),
                ),
            ),
        ),
        _ => lam("trace$shown", trace(shown("trace$shown"), unit_action())),
    };
    Some(lower_expr(ctx, &desugared))
}

/// Whether `name` is a MagicHash boxing constructor (`I#`, `C#`, `D#`, `F#`,
/// `W#`). Under the boxed approximation these are identity wrappers: `I# x` is
/// `x` and the pattern `I# n` binds `n` to the scrutinee.
fn is_magic_hash_box_con(name: &str) -> bool {
    matches!(
        name,
        "I#" | "C#"
            | "D#"
            | "F#"
            | "W#"
            | "I8#"
            | "I16#"
            | "I32#"
            | "I64#"
            | "W8#"
            | "W16#"
            | "W32#"
            | "W64#"
    )
}

/// Whether `name` is GHC's `Ptr` constructor (`Ptr :: Addr# -> Ptr a`), or
/// `FunPtr`'s or `StablePtr`'s, which bhc does not define: with `Addr#`
/// approximated by `Ptr ()` (`lower_type`), `Ptr a` is the identity like
/// `I#` (a `FunPtr` and a `StablePtr` are addresses too). A constructor named
/// `Ptr` that is in scope is the program's own and is left alone.
fn is_addr_box_con(ctx: &LowerContext, name: Symbol) -> bool {
    matches!(name.as_str(), "Ptr" | "FunPtr" | "StablePtr")
        && ctx.lookup_constructor(name).is_none()
}

/// GHC's `IO` and `ST` constructors, which wrap a state transformer
/// (`State# s -> (# State# s, a #)`): the conversions `GHC.PrimState`
/// defines for them, `(to the action, to the transformer)`. bhc's `IO` and
/// `ST` are not such wrappers (`ST`'s own constructor is `MkST`), so a
/// constructor of that name that is in scope is the program's own.
fn state_view_con(ctx: &LowerContext, name: Symbol) -> Option<(&'static str, &'static str)> {
    let names = match name.as_str() {
        "IO" => ("ioFromState#", "ioToState#"),
        "ST" => ("stFromState#", "stToState#"),
        // GHC's `SBS :: ByteArray# -> ShortByteString` (Data.ByteString.Short.View).
        "SBS" => ("sbsFromByteArray#", "sbsToByteArray#"),
        // bytestring's `BS :: ForeignPtr Word8 -> Int -> ByteString`
        // (Data.ByteString.Internal.View); its pattern views a pair.
        "BS" => ("bsFromForeignPtr#", "bsToForeignPtr#"),
        // Its older `PS :: ForeignPtr Word8 -> Int -> Int -> ByteString`
        // (pointer, offset, length), still a pattern synonym in bytestring
        // (random's `System.Random.Array`).
        "PS" => ("bsFromPS#", "bsToPS#"),
        // text's `Text :: Array -> Int -> Int -> Text` (Data.Text.Internal.View).
        "Text" => ("textFromArray#", "textToArray#"),
        // GHC.Num.Integer's constructors (GHC.Num.Integer.View); each matches
        // only some integers, so their patterns are partial views
        // (`is_partial_view_con`).
        "IS" => ("integerFromIS#", "integerIS#"),
        "IP" => ("integerFromIP#", "integerIP#"),
        "IN" => ("integerFromIN#", "integerIN#"),
        // GHC.Conc's `ThreadId :: ThreadId# -> ThreadId` (GHC.Conc.Fork).
        "ThreadId" => ("threadIdFromId#", "threadIdToId#"),
        _ => return None,
    };
    // Only when the conversions are in scope, which an import of the module
    // the constructor belongs to brings (the companion imports): pandoc's
    // doclayout, doctemplates and XML types have `Text` constructors of
    // their own. A builtin table's type name is also bound as a stub
    // constructor (`Data.Text`'s `Text`), which is not the program's own.
    (ctx.lookup_value(Symbol::intern(names.1)).is_some()
        && ctx
            .lookup_constructor(name)
            .is_none_or(|def| ctx.is_stub(def)))
    .then_some(names)
}

/// base's `ErrorCall msg` pattern (a pattern synonym over
/// `ErrorCallWithLocation` in GHC) as the view `((show :: ErrorCall -> String)
/// -> msg)`: bhc's `ErrorCall` exception is an RTS object whose `show` is the
/// message, not a constructor a pattern can match. The annotation also types
/// a handler `\(ErrorCall m) -> …` at `ErrorCall`, so `catch`/`handle` catch
/// only that. A program's own `ErrorCall` constructor is left alone.
fn error_call_view(
    ctx: &LowerContext,
    name: Symbol,
    pats: &[ast::Pat],
    span: Span,
) -> Option<ast::Pat> {
    if name.as_str() != "ErrorCall"
        || pats.len() != 1
        || ctx
            .lookup_constructor(name)
            .is_some_and(|def| !ctx.is_stub(def))
    {
        return None;
    }
    let con = |s: &str| ast::Type::Con(Ident::new(Symbol::intern(s)), span);
    let shown = ast::Expr::Ann(
        Box::new(ast::Expr::Var(
            Ident::new(Symbol::intern("builtin$show")),
            span,
        )),
        ast::Type::Fun(Box::new(con("ErrorCall")), Box::new(con("String")), span),
        span,
    );
    Some(ast::Pat::View(
        Box::new(shown),
        Box::new(pats[0].clone()),
        span,
    ))
}

/// base's `ArithException` constructors (`DivideByZero`, `Overflow`, …) as
/// the view `((show :: ArithException -> String) -> "divide by zero")`:
/// bhc's `ArithException` is an RTS object carrying GHC's message, not a
/// constructor a pattern can match. The annotation types the scrutinee at
/// `ArithException`, so a `Left DivideByZero` alternative of a `try` result
/// fixes the exception type `try` catches. A program's own constructor of
/// the same name is left alone.
fn arith_exception_view(
    ctx: &LowerContext,
    name: Symbol,
    pats: &[ast::Pat],
    span: Span,
) -> Option<ast::Pat> {
    let message = match name.as_str() {
        "Overflow" => "arithmetic overflow",
        "Underflow" => "arithmetic underflow",
        "LossOfPrecision" => "loss of precision",
        "DivideByZero" => "divide by zero",
        "Denormal" => "denormal",
        "RatioZeroDenominator" => "Ratio has zero denominator",
        _ => return None,
    };
    if !pats.is_empty()
        || ctx
            .lookup_constructor(name)
            .is_none_or(|def| !ctx.is_stub(def))
    {
        return None;
    }
    let con = |s: &str| ast::Type::Con(Ident::new(Symbol::intern(s)), span);
    let shown = ast::Expr::Ann(
        Box::new(ast::Expr::Var(
            Ident::new(Symbol::intern("builtin$show")),
            span,
        )),
        ast::Type::Fun(
            Box::new(con("ArithException")),
            Box::new(con("String")),
            span,
        ),
        span,
    );
    Some(ast::Pat::View(
        Box::new(shown),
        Box::new(ast::Pat::Lit(ast::Lit::String(message.to_string()), span)),
        span,
    ))
}

/// Whether a constructor view of `state_view_con` matches only some values:
/// its pattern's view answers a `Maybe` (`IS n` is `(integerIS# -> Just n)`).
fn is_partial_view_con(name: Symbol) -> bool {
    matches!(name.as_str(), "IS" | "IP" | "IN")
}

/// Lower a literal.
fn lower_lit(lit: &ast::Lit) -> hir::Lit {
    match lit {
        ast::Lit::Int(n) => hir::Lit::Int(*n),
        ast::Lit::Float(f) => hir::Lit::Float(*f),
        ast::Lit::Char(c) => hir::Lit::Char(*c),
        ast::Lit::String(s) => hir::Lit::String(Symbol::intern(s)),
    }
}

/// Lower a type.
/// Lower an AST type into a type scheme, preserving constraints.
///
/// If the type has a `Constrained` wrapper (`Eq a => a -> Bool`), the
/// constraints are extracted and placed in the scheme. Free type variables
/// in the type are quantified over.
fn lower_type_to_scheme(ctx: &mut LowerContext, ty: &ast::Type) -> bhc_types::Scheme {
    match ty {
        ast::Type::Constrained(constraints, inner, _span) => {
            // Flatten nested contexts: `C1 a => C2 a => T` (two `=>`, as in
            // indentWith's `(Stream ..) => HasReaderOptions st => ..`) must
            // carry BOTH C1 and C2 into the scheme. Walk the `Constrained`
            // spine, accumulating every context, and take the innermost type.
            let mut all_constraints: Vec<&ast::Constraint> = constraints.iter().collect();
            let mut inner_ref = inner.as_ref();
            while let ast::Type::Constrained(more, deeper, _) = inner_ref {
                all_constraints.extend(more.iter());
                inner_ref = deeper.as_ref();
            }
            let inner_ty = lower_type(ctx, inner_ref);

            // Lower AST constraints to bhc_types::Constraint
            let type_constraints: Vec<bhc_types::Constraint> = all_constraints
                .iter()
                .map(|c| {
                    let args: Vec<bhc_types::Ty> =
                        c.args.iter().map(|a| lower_type(ctx, a)).collect();
                    bhc_types::Constraint::new_multi(c.class.name, args, c.span)
                })
                .collect();

            // Collect free type variables for quantification, in GHC's order
            // for an implicit `forall`: first appearance in the context, then
            // in the type. A type application fills them in that order:
            // os-string's `trySafe @SomeException` with `trySafe :: Exception
            // e => IO a -> IO (Either e a)` instantiates `e`.
            let mut fvs: Vec<bhc_types::TyVar> = Vec::new();
            let constraint_vars = type_constraints
                .iter()
                .flat_map(|c| c.args.iter().flat_map(|arg| arg.free_vars()));
            for v in constraint_vars.chain(inner_ty.free_vars()) {
                if !fvs.iter().any(|fv| fv.id == v.id) {
                    fvs.push(v);
                }
            }

            if fvs.is_empty() && type_constraints.is_empty() {
                bhc_types::Scheme::mono(inner_ty)
            } else {
                bhc_types::Scheme::qualified(fvs, type_constraints, inner_ty)
            }
        }
        ast::Type::Forall(vars, inner, _) => {
            // Handle explicit forall: `forall a. C a => a -> a`
            let ty_vars: Vec<bhc_types::TyVar> = vars
                .iter()
                .map(|v| bhc_types::TyVar::new_star(v.name.name.as_u32()))
                .collect();
            let inner_scheme = lower_type_to_scheme(ctx, inner);
            bhc_types::Scheme {
                vars: ty_vars,
                constraints: inner_scheme.constraints,
                ty: inner_scheme.ty,
            }
        }
        _ => {
            // No constraints — quantify over free type variables
            let raw_ty = lower_type(ctx, ty);
            let free_vars = raw_ty.free_vars();
            if free_vars.is_empty() {
                bhc_types::Scheme::mono(raw_ty)
            } else {
                bhc_types::Scheme::poly(free_vars, raw_ty)
            }
        }
    }
}

// `ctx` is threaded through for resolving named types (WIP: most arms are structural for now).
#[allow(clippy::only_used_in_recursion)]
pub(crate) fn lower_type(ctx: &mut LowerContext, ty: &ast::Type) -> bhc_types::Ty {
    match ty {
        // A wildcard (`@_`, which the parser names `_w<offset>`) is a type
        // left to inference: `Error`, which a type application skips.
        ast::Type::Var(tyvar, _)
            if tyvar
                .name
                .name
                .as_str()
                .strip_prefix("_w")
                .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit())) =>
        {
            bhc_types::Ty::Error
        }
        ast::Type::Var(tyvar, _) => {
            bhc_types::Ty::Var(bhc_types::TyVar::new_star(tyvar.name.name.as_u32()))
        }

        ast::Type::Con(ident, _) => {
            let name = if ident.name.as_str() == "ByteString" && ctx.bare_bytestring_lazy {
                Symbol::intern("LazyByteString")
            } else if ident.name.as_str() == "Addr#" {
                // An address is a `Ptr ()` (see `is_addr_box_con`).
                return bhc_types::Ty::App(
                    Box::new(bhc_types::Ty::Con(bhc_types::TyCon::new(
                        Symbol::intern("Ptr"),
                        bhc_types::Kind::Star,
                    ))),
                    Box::new(bhc_types::Ty::Tuple(Vec::new())),
                );
            } else if let Some(boxed) = bhc_types::boxed_approximation_type(ident.name.as_str()) {
                // `C# c` binds `c` at `Char` (`is_magic_hash_box_con`), so a
                // field or signature written `Char#` must mean `Char` too.
                Symbol::intern(boxed)
            } else {
                ident.name
            };
            bhc_types::Ty::Con(bhc_types::TyCon::new(name, bhc_types::Kind::Star))
        }

        ast::Type::App(f, a, _) => {
            let fun_ty = lower_type(ctx, f);
            let arg_ty = lower_type(ctx, a);
            bhc_types::Ty::App(Box::new(fun_ty), Box::new(arg_ty))
        }

        ast::Type::Fun(from, to, _) => {
            let from_ty = lower_type(ctx, from);
            let to_ty = lower_type(ctx, to);
            bhc_types::Ty::Fun(Box::new(from_ty), Box::new(to_ty))
        }

        ast::Type::Tuple(tys, _) => {
            let hir_tys: Vec<bhc_types::Ty> = tys.iter().map(|t| lower_type(ctx, t)).collect();
            bhc_types::Ty::Tuple(hir_tys)
        }

        ast::Type::List(elem, _) => {
            let elem_ty = lower_type(ctx, elem);
            bhc_types::Ty::List(Box::new(elem_ty))
        }

        ast::Type::Paren(inner, _) => lower_type(ctx, inner),

        ast::Type::Forall(vars, inner, _) => {
            let ty_vars: Vec<bhc_types::TyVar> = vars
                .iter()
                .map(|v| bhc_types::TyVar::new_star(v.name.name.as_u32()))
                .collect();
            let inner_ty = lower_type(ctx, inner);
            bhc_types::Ty::Forall(ty_vars, Box::new(inner_ty))
        }

        ast::Type::Constrained(_, inner, _) => {
            // TODO: handle constraints properly
            lower_type(ctx, inner)
        }

        ast::Type::QualCon(module_name, ident, _) => {
            // Qualified type constructor like `M.Map`. The qualifier is the
            // IMPORTING module's alias, not part of the type's identity, so
            // keeping it made the same type have different names depending on
            // how each module imported it: parsec's `import qualified Data.Text
            // as Text` recorded `instance Stream Text.Text m Char`, which no
            // use site spelling `Text` could ever match.
            //
            // Lazy `Text` is the exception: it shares the strict type's name
            // and only its module tells them apart. Lowered as `Text`,
            // `TL.Text` in a signature reached an importing module's interface
            // as strict Text, and `toStrict (renderANSI …)` in pandoc's ANSI
            // writer failed to check (`expected LazyText, found Text`).
            let qualifier = Symbol::intern(&module_name.to_string());
            ctx.qualified_type_names.insert(ident.name);
            // Lazy `ByteString` likewise: binary's `fromLazyByteString ::
            // L.ByteString -> Builder` was typed at the strict ByteString.
            let symbol =
                if ident.name.as_str() == "Text" && ctx.qualifier_names_lazy_text(qualifier) {
                    Symbol::intern("LazyText")
                } else if ident.name.as_str() == "ByteString"
                    && ctx.qualifier_names_lazy_bytestring(qualifier)
                {
                    Symbol::intern("LazyByteString")
                } else if ctx.qualified_type_bypasses_synonym(qualifier, ident.name) {
                    if !ctx
                        .bypassed_qualified_types
                        .contains(&(qualifier, ident.name))
                    {
                        ctx.bypassed_qualified_types.push((qualifier, ident.name));
                    }
                    // A synonym of this module has the same bare name
                    // (vector's `type Bundle = M.Bundle Id`): the qualified
                    // name is the imported type, and keeps its qualifier so
                    // the synonym is not expanded in its place. Type names
                    // still unify by bare name.
                    Symbol::intern(&format!("{qualifier}.{}", ident.name.as_str()))
                } else {
                    ident.name
                };
            bhc_types::Ty::Con(bhc_types::TyCon::new(symbol, bhc_types::Kind::Star))
        }

        ast::Type::NatLit(n, _) => bhc_types::Ty::nat_lit(*n),

        ast::Type::Bang(inner, _) | ast::Type::Lazy(inner, _) => {
            // Strip strictness/laziness annotations and lower the inner type
            lower_type(ctx, inner)
        }

        ast::Type::PromotedList(_, _) => {
            // TODO: handle promoted lists
            bhc_types::Ty::Error
        }

        ast::Type::InfixOp(lhs, op, rhs, _) => {
            let op_ty = bhc_types::Ty::Con(bhc_types::TyCon::new(op.name, bhc_types::Kind::Star));
            let lhs_ty = lower_type(ctx, lhs);
            let rhs_ty = lower_type(ctx, rhs);
            bhc_types::Ty::App(
                Box::new(bhc_types::Ty::App(Box::new(op_ty), Box::new(lhs_ty))),
                Box::new(rhs_ty),
            )
        }
    }
}

/// Lower an arithmetic sequence.
fn lower_arith_seq(ctx: &mut LowerContext, seq: &ast::ArithSeq, span: Span) -> hir::Expr {
    // Desugar arithmetic sequences to enumFrom* calls
    let (func_name, args) = match seq {
        ast::ArithSeq::From(start) => ("enumFrom", vec![lower_expr(ctx, start)]),
        ast::ArithSeq::FromThen(start, next) => (
            "enumFromThen",
            vec![lower_expr(ctx, start), lower_expr(ctx, next)],
        ),
        ast::ArithSeq::FromTo(start, end) => (
            "enumFromTo",
            vec![lower_expr(ctx, start), lower_expr(ctx, end)],
        ),
        ast::ArithSeq::FromThenTo(start, next, end) => (
            "enumFromThenTo",
            vec![
                lower_expr(ctx, start),
                lower_expr(ctx, next),
                lower_expr(ctx, end),
            ],
        ),
    };

    let func_sym = Symbol::intern(func_name);
    // The Prelude's `Enum` method whatever the module binds over the name,
    // as in GHC: vector-stream defines a Stream `enumFromTo` of its own and
    // writes `fromList [x .. y]` beside it.
    let func = if let Some(&def_id) = ctx.builtin_values.get(&func_sym) {
        hir::Expr::Var(ctx.def_ref(def_id, span))
    } else if let Some(def_id) = ctx.lookup_value(func_sym) {
        hir::Expr::Var(ctx.def_ref(def_id, span))
    } else {
        let def_id = ctx.fresh_def_id();
        ctx.define(def_id, func_sym, DefKind::Value, span);
        hir::Expr::Var(ctx.def_ref(def_id, span))
    };

    args.into_iter()
        .fold(func, |f, a| hir::Expr::App(Box::new(f), Box::new(a), span))
}

/// Lower an import declaration.
fn lower_import(imp: &ast::ImportDecl) -> hir::Import {
    let module_name = imp
        .module
        .parts
        .iter()
        .map(|s| s.as_str())
        .collect::<Vec<_>>()
        .join(".");

    hir::Import {
        module: Symbol::intern(&module_name),
        qualified: imp.qualified,
        alias: imp.alias.as_ref().map(|a| {
            let alias_name = a
                .parts
                .iter()
                .map(|s| s.as_str())
                .collect::<Vec<_>>()
                .join(".");
            Symbol::intern(&alias_name)
        }),
        items: imp.spec.as_ref().map(|spec| match spec {
            ast::ImportSpec::Only(items) | ast::ImportSpec::Hiding(items) => items
                .iter()
                .map(|item| match item {
                    ast::Import::Var(ident, span) => hir::ImportItem {
                        name: ident.name,
                        children: hir::ExportChildren::None,
                        span: *span,
                    },
                    ast::Import::Type(ident, children, span) => hir::ImportItem {
                        name: ident.name,
                        children: children.as_ref().map_or(hir::ExportChildren::None, |cs| {
                            if cs.is_empty() {
                                hir::ExportChildren::All
                            } else {
                                hir::ExportChildren::Some(cs.iter().map(|c| c.name).collect())
                            }
                        }),
                        span: *span,
                    },
                    ast::Import::Pattern(ident, span) => hir::ImportItem {
                        name: ident.name,
                        children: hir::ExportChildren::None,
                        span: *span,
                    },
                })
                .collect(),
        }),
        hiding: matches!(imp.spec, Some(ast::ImportSpec::Hiding(_))),
        span: imp.span,
    }
}

/// Lower an export specification.
fn lower_export(exp: &ast::Export) -> hir::Export {
    match exp {
        ast::Export::Var(ident, span) => hir::Export {
            name: ident.name,
            children: hir::ExportChildren::None,
            span: *span,
        },
        ast::Export::Type(ident, children, span) => hir::Export {
            name: ident.name,
            children: children.as_ref().map_or(hir::ExportChildren::None, |cs| {
                if cs.is_empty() {
                    // Type(..) — export all constructors/methods
                    hir::ExportChildren::All
                } else {
                    hir::ExportChildren::Some(cs.iter().map(|c| c.name).collect())
                }
            }),
            span: *span,
        },
        ast::Export::Module(module_name, span) => {
            let name = module_name
                .parts
                .iter()
                .map(|s| s.as_str())
                .collect::<Vec<_>>()
                .join(".");
            hir::Export {
                name: Symbol::intern(&name),
                children: hir::ExportChildren::All,
                span: *span,
            }
        }
        ast::Export::Pattern(ident, span) => hir::Export {
            name: ident.name,
            children: hir::ExportChildren::None,
            span: *span,
        },
    }
}

/// The C symbol of a `foreign import ccall` entity string, which GHC writes
/// `[static] [header.h] [&]name`: `"stdlib.h labs"` is `labs`. `None` for
/// an entity that names no symbol (`""`, `"dynamic"`, `"wrapper"`), when the
/// Haskell name is used.
/// The [`crate::context::CapiStub`] for a `capi` import with this entity
/// string, or `None` when it names no header and is not a `value` (then the
/// symbol is called directly, as for `ccall`).
fn capi_stub(
    entity: Option<&str>,
    c_name: Symbol,
    ty: &bhc_types::Ty,
) -> Option<crate::context::CapiStub> {
    use std::hash::{Hash, Hasher};
    let words: Vec<&str> = entity.unwrap_or("").split_whitespace().collect();
    let headers: Vec<String> = words
        .iter()
        .filter(|w| w.ends_with(".h"))
        .map(|w| (*w).to_string())
        .collect();
    let value = words.contains(&"value");
    let address = words.iter().any(|w| w.starts_with('&'));
    if headers.is_empty() && !value {
        return None;
    }
    let c_name = c_name.as_str().to_string();
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    (&headers, &c_name, value, address, format!("{ty:?}")).hash(&mut hasher);
    let ident: String = c_name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    Some(crate::context::CapiStub {
        wrapper: format!("bhc_capi_{ident}_{:016x}", hasher.finish()),
        headers,
        c_name,
        value,
        address,
        ty: ty.clone(),
    })
}

fn c_entity_name(entity: &str) -> Option<String> {
    let name = entity
        .split_whitespace()
        .rfind(|w| *w != "static" && !w.ends_with(".h"))?
        .trim_start_matches('&');
    (!name.is_empty() && name != "dynamic" && name != "wrapper").then(|| name.to_string())
}

/// Lower a data declaration and generate field accessor functions for records.
fn lower_data_decl_with_accessors(
    ctx: &mut LowerContext,
    data: &ast::DataDecl,
) -> LowerResult<(hir::DataDef, Vec<hir::ValueDef>)> {
    let data_def = lower_data_decl(ctx, data)?;

    // Generate field accessor functions for record constructors
    let mut accessors = Vec::new();
    for con in &data_def.cons {
        if let hir::ConFields::Named(fields) = &con.fields {
            for (field_idx, field) in fields.iter().enumerate() {
                let accessor = generate_field_accessor(ctx, con, fields.len(), field_idx, field);
                accessors.push(accessor);
            }
        }
    }

    Ok((data_def, accessors))
}

/// Generate a field accessor function for a record field.
///
/// For `data Point = Point { px :: Int, py :: Int }`, generates:
/// - `px (Point x _) = x`
/// - `py (Point _ y) = y`
fn generate_field_accessor(
    ctx: &mut LowerContext,
    con: &hir::ConDef,
    num_fields: usize,
    field_idx: usize,
    field: &hir::FieldDef,
) -> hir::ValueDef {
    // Create a pattern for matching the constructor
    // e.g., Point x _ for accessing the first field
    let mut sub_pats = Vec::with_capacity(num_fields);
    let mut result_var_def_id = None;
    let result_var_name = Symbol::intern("_field_val");

    for i in 0..num_fields {
        if i == field_idx {
            // This is the field we're extracting
            let var_def_id = ctx.fresh_def_id();
            result_var_def_id = Some(var_def_id);
            ctx.define(var_def_id, result_var_name, DefKind::Value, field.span);
            sub_pats.push(hir::Pat::Var(result_var_name, var_def_id, field.span));
        } else {
            // Other fields are wildcards
            sub_pats.push(hir::Pat::Wild(field.span));
        }
    }

    let result_var_def_id = result_var_def_id.expect("field_idx should be valid");

    // Build the constructor pattern
    let con_pat = hir::Pat::Con(ctx.def_ref(con.id, con.span), sub_pats, field.span);

    // The RHS is just the variable we bound
    let rhs = hir::Expr::Var(ctx.def_ref(result_var_def_id, field.span));

    // Create the equation: accessor (Con ... x ...) = x
    let equation = hir::Equation {
        pats: vec![con_pat],
        guards: vec![],
        rhs,
        span: field.span,
    };

    hir::ValueDef {
        id: field.id,
        name: field.name,
        sig: None, // Type is inferred from the registered type
        equations: vec![equation],
        span: field.span,
    }
}

/// Infer the kind of a type parameter from how it's used in constructor field types.
/// Returns the number of arguments the parameter takes (0 = kind *, 1 = kind * -> *, etc.)
fn infer_param_arity(param_name: Symbol, tys: &[&ast::Type]) -> usize {
    let mut max_arity: usize = 0;
    for ty in tys {
        max_arity = max_arity.max(infer_param_arity_in_type(param_name, ty));
    }
    max_arity
}

/// Recursively find the maximum arity for a type parameter in a type expression.
fn infer_param_arity_in_type(param_name: Symbol, ty: &ast::Type) -> usize {
    match ty {
        ast::Type::Var(_, _) => {
            // A bare type variable has arity 0 (it appears as itself), whether or
            // not it is the parameter we are looking for.
            0
        }
        ast::Type::App(f, a, _) => {
            // Check if this application chain has our parameter at the base
            // e.g., for `f a b`, if f is our param, it takes 2 args
            let chain_arity = count_app_chain_arity(param_name, ty);
            // Also check recursively in both parts for nested uses
            let f_recursive = infer_param_arity_in_type(param_name, f);
            let a_recursive = infer_param_arity_in_type(param_name, a);
            chain_arity.max(f_recursive).max(a_recursive)
        }
        ast::Type::Fun(from, to, _) => infer_param_arity_in_type(param_name, from)
            .max(infer_param_arity_in_type(param_name, to)),
        ast::Type::Tuple(tys, _) => tys
            .iter()
            .map(|t| infer_param_arity_in_type(param_name, t))
            .max()
            .unwrap_or(0),
        ast::Type::List(elem, _) => infer_param_arity_in_type(param_name, elem),
        ast::Type::Paren(inner, _) => infer_param_arity_in_type(param_name, inner),
        ast::Type::Forall(_, inner, _) => infer_param_arity_in_type(param_name, inner),
        // Type constructors, qualified constructors, constrained types, promoted lists,
        // type-level literals, etc. don't contain our type parameter in a way that matters.
        ast::Type::InfixOp(lhs, _, rhs, _) => infer_param_arity_in_type(param_name, lhs)
            .max(infer_param_arity_in_type(param_name, rhs)),
        ast::Type::Con(_, _)
        | ast::Type::QualCon(_, _, _)
        | ast::Type::Constrained(_, _, _)
        | ast::Type::PromotedList(_, _)
        | ast::Type::NatLit(_, _)
        | ast::Type::Bang(_, _)
        | ast::Type::Lazy(_, _) => 0,
    }
}

/// Count how many arguments a type parameter takes in a chain of applications.
/// For example, in `f a b`, if f is the param, it takes 2 arguments.
fn count_app_chain_arity(param_name: Symbol, ty: &ast::Type) -> usize {
    // Walk up the application spine to count args
    fn count_args(param_name: Symbol, ty: &ast::Type, depth: usize) -> usize {
        match ty {
            ast::Type::Var(v, _) if v.name.name == param_name => depth,
            ast::Type::App(f, _, _) => count_args(param_name, f, depth + 1),
            ast::Type::Paren(inner, _) => count_args(param_name, inner, depth),
            _ => 0,
        }
    }
    count_args(param_name, ty, 0)
}

/// Build a kind from an arity (0 = *, 1 = * -> *, 2 = * -> * -> *, etc.)
fn kind_from_arity(arity: usize) -> bhc_types::Kind {
    let mut kind = bhc_types::Kind::Star;
    for _ in 0..arity {
        kind = bhc_types::Kind::Arrow(Box::new(bhc_types::Kind::Star), Box::new(kind));
    }
    kind
}

/// Collect all field types from constructor declarations.
fn collect_field_types(constrs: &[ast::ConDecl]) -> Vec<&ast::Type> {
    let mut types = Vec::new();
    for con in constrs {
        match &con.fields {
            ast::ConFields::Positional(tys) => {
                for ty in tys {
                    types.push(ty);
                }
            }
            ast::ConFields::Record(fields) => {
                for field in fields {
                    types.push(&field.ty);
                }
            }
        }
    }
    types
}

/// Lower a data declaration.
fn lower_data_decl(ctx: &mut LowerContext, data: &ast::DataDecl) -> LowerResult<hir::DataDef> {
    let type_def_id = ctx
        .lookup_type(data.name.name)
        .expect("type should be pre-bound");

    let is_gadt = !data.gadt_constrs.is_empty();

    // Collect all field types from constructors to infer parameter kinds
    let field_types = collect_field_types(&data.constrs);

    // Infer kinds for each type parameter based on usage
    let params: Vec<bhc_types::TyVar> = data
        .params
        .iter()
        .map(|p| {
            let arity = infer_param_arity(p.name.name, &field_types);
            let kind = kind_from_arity(arity);
            bhc_types::TyVar::new(p.name.name.as_u32(), kind)
        })
        .collect();

    let cons: Vec<hir::ConDef> = if is_gadt {
        data.gadt_constrs
            .iter()
            .map(|c| lower_gadt_con_def(ctx, c))
            .collect()
    } else {
        data.constrs.iter().map(|c| lower_con_def(ctx, c)).collect()
    };

    let deriving: Vec<hir::DerivingClause> = data
        .deriving
        .iter()
        .map(|clause| lower_deriving_clause(ctx, clause, data.span))
        .collect();

    Ok(hir::DataDef {
        id: type_def_id,
        name: data.name.name,
        params,
        cons,
        is_gadt,
        deriving,
        span: data.span,
    })
}

/// Whether `ty`'s head is a type constructor of bare name `name`, written
/// qualified or not (`M.Bundle Id` for `Bundle`).
fn ast_type_head_is(ty: &ast::Type, name: Symbol) -> bool {
    let mut head = ty;
    loop {
        match head {
            ast::Type::App(f, _, _) | ast::Type::Paren(f, _) => head = f,
            ast::Type::Con(ident, _) | ast::Type::QualCon(_, ident, _) => {
                return ident.name == name;
            }
            _ => return false,
        }
    }
}

/// A higher-rank constrained type, `forall vars. C => t` (under any
/// parentheses, with nested contexts flattened): its variables, its
/// constraints and `t`, lowered. `None` for any other type.
fn rank_n_context(
    ctx: &mut LowerContext,
    ty: &ast::Type,
) -> Option<(
    Vec<bhc_types::TyVar>,
    Vec<bhc_types::Constraint>,
    bhc_types::Ty,
)> {
    let mut ty = ty;
    while let ast::Type::Paren(inner, _) = ty {
        ty = inner;
    }
    let ast::Type::Forall(vars, inner, _) = ty else {
        return None;
    };
    let mut body = inner.as_ref();
    while let ast::Type::Paren(inner, _) = body {
        body = inner;
    }
    let mut constraints = Vec::new();
    while let ast::Type::Constrained(cs, deeper, _) = body {
        for c in cs {
            let args: Vec<bhc_types::Ty> = c.args.iter().map(|a| lower_type(ctx, a)).collect();
            constraints.push(bhc_types::Constraint::new_multi(c.class.name, args, c.span));
        }
        body = deeper;
    }
    if constraints.is_empty() {
        return None;
    }
    let vars = vars
        .iter()
        .map(|v| bhc_types::TyVar::new_star(v.name.name.as_u32()))
        .collect();
    Some((vars, constraints, lower_type(ctx, body)))
}

/// Record argument `arg` of `owner` in the module's higher-rank constrained
/// arguments when its type is one.
fn record_rank_n_context(ctx: &mut LowerContext, owner: hir::DefId, arg: usize, ty: &ast::Type) {
    if let Some((vars, constraints, ty)) = rank_n_context(ctx, ty) {
        ctx.rank_n_contexts.push(hir::RankNContext {
            owner,
            arg,
            vars,
            constraints,
            ty,
        });
    }
}

/// Lower a constructor definition.
fn lower_con_def(ctx: &mut LowerContext, con: &ast::ConDecl) -> hir::ConDef {
    let con_def_id = ctx
        .lookup_constructor(con.name.name)
        .expect("constructor should be pre-bound");
    match &con.fields {
        ast::ConFields::Positional(tys) => {
            for (i, t) in tys.iter().enumerate() {
                record_rank_n_context(ctx, con_def_id, i, t);
            }
        }
        ast::ConFields::Record(fields) => {
            for (i, f) in fields.iter().enumerate() {
                record_rank_n_context(ctx, con_def_id, i, &f.ty);
            }
        }
    }

    let fields = match &con.fields {
        ast::ConFields::Positional(tys) => {
            let hir_tys: Vec<bhc_types::Ty> = tys.iter().map(|t| lower_type(ctx, t)).collect();
            hir::ConFields::Positional(hir_tys)
        }
        ast::ConFields::Record(fields) => {
            let hir_fields: Vec<hir::FieldDef> = fields
                .iter()
                .map(|f| {
                    // Look up the DefId for the field accessor that was bound during
                    // collect_module_definitions
                    let field_def_id = ctx
                        .lookup_value(f.name.name)
                        .expect("field accessor should be pre-bound");
                    hir::FieldDef {
                        id: field_def_id,
                        name: f.name.name,
                        ty: lower_type(ctx, &f.ty),
                        span: f.span,
                    }
                })
                .collect();
            hir::ConFields::Named(hir_fields)
        }
    };

    // Lower existential type variables
    let existential_vars: Vec<bhc_types::TyVar> = con
        .existential_vars
        .iter()
        .map(|tv| bhc_types::TyVar::new_star(tv.name.name.as_u32()))
        .collect();

    // Lower existential context constraints
    let existential_context: Vec<bhc_types::Constraint> = con
        .existential_context
        .iter()
        .map(|c| {
            let args: Vec<bhc_types::Ty> = c.args.iter().map(|t| lower_type(ctx, t)).collect();
            bhc_types::Constraint::new_multi(c.class.name, args, c.span)
        })
        .collect();

    hir::ConDef {
        id: con_def_id,
        name: con.name.name,
        fields,
        gadt_return_ty: None,
        existential_vars,
        existential_context,
        span: con.span,
    }
}

/// Lower a GADT constructor definition.
///
/// Decomposes the full constructor type `A -> B -> ... -> RetType` into
/// field types `[A, B, ...]` and a return type `RetType`.
fn lower_gadt_con_def(ctx: &mut LowerContext, con: &ast::GadtConDecl) -> hir::ConDef {
    let con_def_id = ctx
        .lookup_constructor(con.name.name)
        .expect("GADT constructor should be pre-bound");

    // Decompose the constructor type: strip forall, then peel function arrows
    let full_ty = &con.ty;

    // Strip forall if present
    let inner_ty = match full_ty {
        ast::Type::Forall(_, inner, _) => inner.as_ref(),
        _ => full_ty,
    };

    // Walk the function arrow chain to separate argument types from return type
    let mut arg_types = Vec::new();
    let mut current = inner_ty;
    while let ast::Type::Fun(from, to, _) = current {
        arg_types.push(lower_type(ctx, from));
        current = to.as_ref();
    }
    let return_ty = lower_type(ctx, current);

    hir::ConDef {
        id: con_def_id,
        name: con.name.name,
        fields: hir::ConFields::Positional(arg_types),
        gadt_return_ty: Some(return_ty),
        existential_vars: Vec::new(),
        existential_context: Vec::new(),
        span: con.span,
    }
}

/// Stock-derivable standard classes bhc cannot derive: a `deriving` clause
/// naming one generates no instance. (`Typeable` is not listed: every type
/// has it, so deriving it adds nothing.)
const UNDERIVABLE_CLASSES: &[&str] = &["Data", "Ix", "Lift"];

/// Lower one `deriving` clause, warning when it names a class bhc cannot
/// derive, so the missing instance is not a surprise later (#99).
fn lower_deriving_clause(
    ctx: &mut LowerContext,
    clause: &ast::DerivingClause,
    span: Span,
) -> hir::DerivingClause {
    let class = clause.class.name.as_str();
    let stock = matches!(
        clause.strategy,
        ast::DerivingStrategy::Default | ast::DerivingStrategy::Stock
    );
    if stock && UNDERIVABLE_CLASSES.contains(&class.rsplit('.').next().unwrap_or(class)) {
        ctx.warnings.push(crate::LowerWarning::DerivingUnsupported {
            class: class.to_string(),
            span,
        });
    }
    hir::DerivingClause {
        strategy: lower_deriving_strategy(ctx, &clause.strategy),
        class: clause.class.name,
        args: clause.args.iter().map(|t| lower_type(ctx, t)).collect(),
    }
}

/// Lower a deriving strategy from AST to HIR.
fn lower_deriving_strategy(
    ctx: &mut LowerContext,
    strategy: &ast::DerivingStrategy,
) -> hir::DerivingStrategy {
    match strategy {
        ast::DerivingStrategy::Default => hir::DerivingStrategy::Default,
        ast::DerivingStrategy::Stock => hir::DerivingStrategy::Stock,
        ast::DerivingStrategy::Newtype => hir::DerivingStrategy::Newtype,
        ast::DerivingStrategy::Anyclass => hir::DerivingStrategy::Anyclass,
        ast::DerivingStrategy::Via(ty) => hir::DerivingStrategy::Via(lower_type(ctx, ty)),
    }
}

/// Lower a newtype declaration.
/// Lower a newtype declaration and generate field accessor functions for records.
fn lower_newtype_decl_with_accessors(
    ctx: &mut LowerContext,
    newtype: &ast::NewtypeDecl,
) -> LowerResult<(hir::NewtypeDef, Vec<hir::ValueDef>)> {
    let type_def_id = ctx
        .lookup_type(newtype.name.name)
        .expect("type should be pre-bound");

    let params: Vec<bhc_types::TyVar> = newtype
        .params
        .iter()
        .map(|p| bhc_types::TyVar::new_star(p.name.name.as_u32()))
        .collect();

    let con = lower_con_def(ctx, &newtype.constr);

    let deriving: Vec<hir::DerivingClause> = newtype
        .deriving
        .iter()
        .map(|clause| lower_deriving_clause(ctx, clause, newtype.span))
        .collect();

    // The newtype's applied type `N a1 .. an`, for accessor signatures.
    let nt_kind = params.iter().fold(bhc_types::Kind::Star, |acc, _| {
        bhc_types::Kind::Arrow(Box::new(bhc_types::Kind::Star), Box::new(acc))
    });
    let nt_con = bhc_types::Ty::Con(bhc_types::TyCon::new(newtype.name.name, nt_kind));
    let newtype_applied = params.iter().fold(nt_con, |acc, p| {
        bhc_types::Ty::App(Box::new(acc), Box::new(bhc_types::Ty::Var(p.clone())))
    });

    // Generate field accessor functions for record constructors.
    //
    // A NEWTYPE accessor must be IDENTITY, not a constructor match: the
    // constructor is erased at runtime (constructor_wrapper is `mov x0,x1`),
    // so the runtime value of `ParsecT f` IS `f` — often a raw closure.
    // The generic `\(Con x) -> x` form compiles through the decision-tree
    // pattern path, which reads an ADT field at offset +8; applied to the
    // erased value that returned the CLOSURE'S ARITY WORD (parsec's
    // `unParser` handed `5` to the CPS machinery, which forced it —
    // the readMarkdown runtime crash).
    let mut accessors = Vec::new();
    if let hir::ConFields::Named(fields) = &con.fields {
        for field in fields.iter() {
            let arg_id = ctx.fresh_def_id();
            let arg_name = Symbol::intern("_nt_val");
            ctx.define(arg_id, arg_name, DefKind::Value, field.span);
            let equation = hir::Equation {
                pats: vec![hir::Pat::Var(arg_name, arg_id, field.span)],
                guards: vec![],
                rhs: hir::Expr::Var(ctx.def_ref(arg_id, field.span)),
                span: field.span,
            };
            let mut accessor = hir::ValueDef {
                id: field.id,
                name: field.name,
                sig: None,
                equations: vec![equation],
                span: field.span,
            };
            // Give the accessor an explicit signature `N a1..an -> field.ty`.
            // Its generated body `\(N x) -> x` otherwise infers a type that
            // over-generalizes the field to a free var (forall a b. N a -> b);
            // applying the accessor (`unPandocIO ma`) then loses the field's
            // real type — the ExceptT/StateT transformer stack — so downstream
            // inference (`flip evalStateT def $ runExceptT $ unPandocIO ma`)
            // can't pin the state type and `def` never resolves. In eta-form
            // (`f = unX`) an outer signature masked this; applied use exposed
            // the bare var.
            accessor.sig = Some(bhc_types::Scheme::poly(
                params.clone(),
                bhc_types::Ty::fun(newtype_applied.clone(), field.ty.clone()),
            ));
            accessors.push(accessor);
        }
    }

    let newtype_def = hir::NewtypeDef {
        id: type_def_id,
        name: newtype.name.name,
        params,
        con,
        deriving,
        span: newtype.span,
    };

    Ok((newtype_def, accessors))
}

/// Lower a type alias declaration.
fn lower_type_alias(
    ctx: &mut LowerContext,
    type_alias: &ast::TypeAlias,
) -> LowerResult<hir::TypeAlias> {
    let def_id = ctx
        .lookup_type(type_alias.name.name)
        .expect("type should be pre-bound");

    let params: Vec<bhc_types::TyVar> = type_alias
        .params
        .iter()
        .map(|p| bhc_types::TyVar::new_star(p.name.name.as_u32()))
        .collect();

    let ty = lower_type(ctx, &type_alias.ty);

    Ok(hir::TypeAlias {
        id: def_id,
        name: type_alias.name.name,
        params,
        ty,
        span: type_alias.span,
    })
}

/// Lower a standalone type family declaration to HIR.
fn lower_type_family_decl(
    ctx: &mut LowerContext,
    tf: &ast::TypeFamilyDecl,
) -> LowerResult<hir::TypeFamilyDef> {
    let def_id = ctx
        .lookup_type(tf.name.name)
        .expect("type family should be pre-bound");

    let params: Vec<bhc_types::TyVar> = tf
        .params
        .iter()
        .map(|p| bhc_types::TyVar::new_star(p.name.name.as_u32()))
        .collect();

    let kind = tf.kind.as_ref().map_or(bhc_types::Kind::Star, lower_kind);

    let family_kind = match tf.family_kind {
        ast::TypeFamilyKind::Open => hir::TypeFamilyKind::Open,
        ast::TypeFamilyKind::Closed => hir::TypeFamilyKind::Closed,
    };

    let equations: Vec<hir::TypeFamilyEqn> = tf
        .equations
        .iter()
        .map(|eq| hir::TypeFamilyEqn {
            args: eq.args.iter().map(|a| lower_type(ctx, a)).collect(),
            rhs: lower_type(ctx, &eq.rhs),
            span: eq.span,
        })
        .collect();

    Ok(hir::TypeFamilyDef {
        id: def_id,
        name: tf.name.name,
        params,
        kind,
        family_kind,
        equations,
        span: tf.span,
    })
}

/// Lower a standalone type instance declaration to HIR.
fn lower_type_instance_decl(
    ctx: &mut LowerContext,
    ti: &ast::TypeInstanceDecl,
) -> hir::TypeFamilyInstance {
    hir::TypeFamilyInstance {
        name: ti.name.name,
        args: ti.args.iter().map(|a| lower_type(ctx, a)).collect(),
        rhs: lower_type(ctx, &ti.rhs),
        span: ti.span,
    }
}

/// Lower a standalone data family declaration to HIR.
fn lower_data_family_decl(
    ctx: &mut LowerContext,
    df: &ast::DataFamilyDecl,
) -> LowerResult<hir::DataFamilyDef> {
    let def_id = ctx
        .lookup_type(df.name.name)
        .expect("data family should be pre-bound");

    let params: Vec<bhc_types::TyVar> = df
        .params
        .iter()
        .map(|p| bhc_types::TyVar::new_star(p.name.name.as_u32()))
        .collect();

    let kind = df.kind.as_ref().map_or(bhc_types::Kind::Star, lower_kind);

    Ok(hir::DataFamilyDef {
        id: def_id,
        name: df.name.name,
        params,
        kind,
        span: df.span,
    })
}

/// Lower a data family instance declaration to HIR.
fn lower_data_instance_decl(
    ctx: &mut LowerContext,
    di: &ast::DataInstanceDecl,
) -> hir::DataFamilyInstance {
    let cons: Vec<hir::ConDef> = if di.gadt_constrs.is_empty() {
        di.constrs.iter().map(|c| lower_con_def(ctx, c)).collect()
    } else {
        di.gadt_constrs
            .iter()
            .map(|c| lower_gadt_con_def(ctx, c))
            .collect()
    };

    let deriving: Vec<hir::DerivingClause> = di
        .deriving
        .iter()
        .map(|clause| lower_deriving_clause(ctx, clause, di.span))
        .collect();

    hir::DataFamilyInstance {
        family_name: di.family_name.name,
        args: di.args.iter().map(|a| lower_type(ctx, a)).collect(),
        cons,
        deriving,
        span: di.span,
    }
}

/// Lower an AST kind to a `bhc_types` kind.
fn lower_kind(kind: &ast::Kind) -> bhc_types::Kind {
    match kind {
        ast::Kind::Star => bhc_types::Kind::Star,
        ast::Kind::Arrow(left, right) => {
            bhc_types::Kind::Arrow(Box::new(lower_kind(left)), Box::new(lower_kind(right)))
        }
        ast::Kind::Var(_ident) => {
            // For now, treat kind variables as Star
            // A more sophisticated implementation would do kind inference
            bhc_types::Kind::Star
        }
    }
}

/// Lower an AST associated type declaration to HIR.
fn lower_assoc_type(ctx: &mut LowerContext, assoc: &ast::AssocType) -> hir::AssocTypeSig {
    let id = ctx.fresh_def_id();

    // Convert type parameters
    let params: Vec<bhc_types::TyVar> = assoc
        .params
        .iter()
        .map(|p| bhc_types::TyVar::new_star(p.name.name.as_u32()))
        .collect();

    // Convert kind, defaulting to Star
    let kind = assoc
        .kind
        .as_ref()
        .map_or(bhc_types::Kind::Star, lower_kind);

    // Convert optional default type
    let default = assoc.default.as_ref().map(|ty| lower_type(ctx, ty));

    hir::AssocTypeSig {
        id,
        name: assoc.name.name,
        params,
        kind,
        default,
        span: assoc.span,
    }
}

/// Lower an AST associated type definition to HIR.
fn lower_assoc_type_def(ctx: &mut LowerContext, def: &ast::AssocTypeDef) -> hir::AssocTypeImpl {
    let args: Vec<bhc_types::Ty> = def.args.iter().map(|ty| lower_type(ctx, ty)).collect();

    let rhs = lower_type(ctx, &def.rhs);

    hir::AssocTypeImpl {
        name: def.name.name,
        args,
        rhs,
        span: def.span,
    }
}

/// Lower a class declaration.
fn lower_class_decl(ctx: &mut LowerContext, class: &ast::ClassDecl) -> LowerResult<hir::ClassDef> {
    let def_id = ctx
        .lookup_type(class.name.name)
        .expect("class should be pre-bound");

    let params: Vec<bhc_types::TyVar> = class
        .params
        .iter()
        .map(|p| bhc_types::TyVar::new_star(p.name.name.as_u32()))
        .collect();

    // Build a map from param name to index for fundep conversion
    let param_indices: std::collections::HashMap<Symbol, usize> = class
        .params
        .iter()
        .enumerate()
        .map(|(i, p)| (p.name.name, i))
        .collect();

    // Convert AST fundeps to HIR fundeps (names -> indices)
    let fundeps: Vec<hir::FunDep> = class
        .fundeps
        .iter()
        .map(|fd| {
            let from: Vec<usize> = fd
                .from
                .iter()
                .filter_map(|ident| param_indices.get(&ident.name).copied())
                .collect();
            let to: Vec<usize> = fd
                .to
                .iter()
                .filter_map(|ident| param_indices.get(&ident.name).copied())
                .collect();
            hir::FunDep {
                from,
                to,
                span: fd.span,
            }
        })
        .collect();

    let supers: Vec<Symbol> = class.context.iter().map(|c| c.class.name).collect();
    // Which of this class's parameters each superclass constrains. For
    // `class Monad m => Stream s m t` this is `[[1]]` — the superclass is
    // about `m`, not about the first parameter. Reuses the same name->index
    // map the fundeps above are built from.
    let super_params: Vec<Vec<usize>> = class
        .context
        .iter()
        .map(|c| {
            c.args
                .iter()
                .filter_map(|t| match t {
                    ast::Type::Var(tv, _) => param_indices.get(&tv.name.name).copied(),
                    _ => None,
                })
                .collect()
        })
        .collect();

    let super_args: Vec<Vec<bhc_types::Ty>> = class
        .context
        .iter()
        .map(|c| c.args.iter().map(|t| lower_type(ctx, t)).collect())
        .collect();

    // Extract method signatures
    let methods: Vec<hir::MethodSig> = class
        .methods
        .iter()
        .filter_map(|m| {
            if let ast::Decl::TypeSig(sig) = m {
                Some(
                    sig.names
                        .iter()
                        .map(|n| hir::MethodSig {
                            name: n.name,
                            id: ctx
                                .lookup_value(n.name)
                                .unwrap_or_else(|| ctx.fresh_def_id()),
                            ty: lower_type_to_scheme(ctx, &sig.ty),
                            span: sig.span,
                        })
                        .collect::<Vec<_>>(),
                )
            } else {
                None
            }
        })
        .flatten()
        .collect();

    // Pre-bind default method implementations before lowering them
    // (TypeSig names are already bound in collect_module_definitions, but
    // default implementations may have names not in TypeSig or may appear first)
    for method in &class.methods {
        if let ast::Decl::FunBind(fb) = method {
            let name = fb.name.name;
            if ctx.lookup_value(name).is_none() {
                let def_id = ctx.fresh_def_id();
                ctx.define(def_id, name, DefKind::Value, fb.span);
                ctx.bind_value(name, def_id);
            }
        }
    }

    // Extract default implementations. A `default m :: ctx => t` signature
    // (DefaultSignatures) becomes the default's own signature: it is checked
    // at it and takes its constraints' dictionaries (BHC-BRIEF-0010).
    let mut default_sigs: FxHashMap<Symbol, bhc_types::Scheme> = FxHashMap::default();
    for d in &class.default_sigs {
        if let ast::Decl::TypeSig(sig) = d {
            let scheme = lower_type_to_scheme(ctx, &sig.ty);
            for n in &sig.names {
                default_sigs.insert(n.name, scheme.clone());
            }
        }
    }
    let defaults: Vec<hir::ValueDef> = class
        .methods
        .iter()
        .filter_map(|m| {
            if let ast::Decl::FunBind(fb) = m {
                let mut def = lower_fun_bind(ctx, fb).ok()?;
                if let Some(scheme) = default_sigs.get(&def.name) {
                    def.sig = Some(scheme.clone());
                }
                Some(def)
            } else {
                None
            }
        })
        .collect();

    // Lower associated type declarations
    let assoc_types: Vec<hir::AssocTypeSig> = class
        .assoc_types
        .iter()
        .map(|at| lower_assoc_type(ctx, at))
        .collect();

    Ok(hir::ClassDef {
        id: def_id,
        name: class.name.name,
        params,
        fundeps,
        supers,
        super_params,
        super_args,
        methods,
        defaults,
        assoc_types,
        span: class.span,
    })
}

/// Lower an instance declaration.
/// Flatten an AST type application spine into individual types.
///
/// For multi-param type classes, the parser produces a single type like
/// `App(Con("Int"), Con("String"))` for `instance C Int String`.
/// This function decomposes the spine into `[Int, String]` based on the
/// expected parameter count.
///
/// For single-param classes (`param_count=1`), returns the type as-is in a vec.
fn flatten_instance_type(ty: &ast::Type, param_count: usize) -> Vec<&ast::Type> {
    if param_count <= 1 {
        return vec![ty];
    }

    // Walk the App spine leftward to collect all types
    let mut spine = Vec::new();
    let mut current = ty;
    loop {
        if let ast::Type::App(f, x, _) = current {
            spine.push(x.as_ref());
            current = f.as_ref();
        } else {
            spine.push(current);
            break;
        }
    }
    // spine is in reverse order (rightmost arg first), so reverse it
    spine.reverse();

    // If we have more types than params, take only the last param_count
    // (the excess would be a partially applied type constructor)
    if spine.len() > param_count {
        spine.split_off(spine.len() - param_count)
    } else {
        spine
    }
}

fn lower_instance_decl(
    ctx: &mut LowerContext,
    instance: &ast::InstanceDecl,
) -> LowerResult<hir::InstanceDef> {
    // Decompose the instance type based on class parameter count.
    // For multi-param classes like `instance Convertible Int String`,
    // the parser produces a single type App(Con("Int"), Con("String"))
    // which we flatten into [Int, String].
    let param_count = ctx
        .lookup_class_param_count(instance.class.name)
        .unwrap_or(1);
    let flattened = flatten_instance_type(&instance.ty, param_count);
    let types: Vec<bhc_types::Ty> = flattened.iter().map(|t| lower_type(ctx, t)).collect();

    let constraints: Vec<bhc_types::Constraint> = instance
        .context
        .iter()
        .map(|c| {
            let args: Vec<bhc_types::Ty> = c.args.iter().map(|a| lower_type(ctx, a)).collect();
            bhc_types::Constraint {
                class: c.class.name,
                args,
                span: c.span,
            }
        })
        .collect();

    // Lower instance methods with FRESH DefIds. We do NOT bind the method name
    // to the fresh DefId — this ensures that references to `show` in the method
    // body resolve to the builtin polymorphic `show`, not the instance method
    // itself (which would cause infinite recursion).
    let methods: Vec<hir::ValueDef> = instance
        .methods
        .iter()
        .filter_map(|m| {
            if let ast::Decl::FunBind(fb) = m {
                let def_id = ctx.fresh_def_id();
                ctx.define(def_id, fb.name.name, DefKind::Value, fb.span);
                lower_instance_method(ctx, fb, def_id).ok()
            } else {
                None
            }
        })
        .collect();

    // Lower associated type definitions
    let assoc_type_impls: Vec<hir::AssocTypeImpl> = instance
        .assoc_type_defs
        .iter()
        .map(|def| lower_assoc_type_def(ctx, def))
        .collect();

    Ok(hir::InstanceDef {
        class: instance.class.name,
        types,
        constraints,
        methods,
        assoc_type_impls,
        span: instance.span,
    })
}

/// Lower a fixity declaration.
fn lower_fixity_decl(fixity: &ast::FixityDecl) -> hir::FixityDecl {
    let hir_fixity = match fixity.fixity {
        ast::Fixity::Left => hir::Fixity::Left,
        ast::Fixity::Right => hir::Fixity::Right,
        ast::Fixity::None => hir::Fixity::None,
    };

    hir::FixityDecl {
        fixity: hir_fixity,
        precedence: fixity.prec,
        ops: fixity.ops.iter().map(|o| o.name).collect(),
        span: fixity.span,
    }
}

/// Lower a foreign declaration.
fn lower_foreign_decl(
    ctx: &mut LowerContext,
    foreign: &ast::ForeignDecl,
) -> LowerResult<hir::ForeignDecl> {
    let def_id = ctx
        .lookup_value(foreign.name.name)
        .expect("foreign import should be pre-bound");

    // Map convention string to ForeignConvention
    let convention = match foreign.convention.as_str() {
        "ccall" | "capi" => hir::ForeignConvention::CCall,
        "stdcall" => hir::ForeignConvention::StdCall,
        "javascript" => hir::ForeignConvention::JavaScript,
        _ => hir::ForeignConvention::CCall, // Default
    };

    // Lower the type and quantify free type variables so the scheme
    // is properly polymorphic (e.g. `a -> IO (TVar a)` becomes
    // `forall a. a -> IO (TVar a)`). Without this, multiple uses of
    // the same foreign import would share type variables.
    let raw_ty = lower_type(ctx, &foreign.ty);
    let free_vars = raw_ty.free_vars();
    let ty = if free_vars.is_empty() {
        bhc_types::Scheme::mono(raw_ty)
    } else {
        bhc_types::Scheme::poly(free_vars, raw_ty)
    };

    // Update the DefInfo so the type checker can find the proper type scheme
    // for this foreign import (needed for imported stub modules).
    if let Some(def_info) = ctx.defs.get_mut(&def_id) {
        def_info.type_scheme = Some(ty.clone());
    }

    // Map safety annotation from AST to HIR
    let safety = match foreign.safety {
        ast::ForeignSafety::Safe => hir::ForeignSafety::Safe,
        ast::ForeignSafety::Unsafe => hir::ForeignSafety::Unsafe,
        ast::ForeignSafety::Interruptible => hir::ForeignSafety::Interruptible,
    };

    let mut foreign_name = foreign
        .external_name
        .as_ref()
        .and_then(|s| c_entity_name(s))
        .map_or(foreign.name.name, |s| Symbol::intern(&s));
    // `capi` with a header (or `value`): the import calls a C wrapper that
    // includes it, as GHC compiles it, so a macro or `static inline` function
    // is reachable.
    if foreign.convention.as_str() == "capi" {
        if let Some(stub) = capi_stub(foreign.external_name.as_deref(), foreign_name, &ty.ty) {
            foreign_name = Symbol::intern(&stub.wrapper);
            ctx.capi_stubs.push(stub);
        }
    }

    Ok(hir::ForeignDecl {
        id: def_id,
        name: foreign.name.name,
        foreign_name,
        convention,
        safety,
        ty,
        span: foreign.span,
    })
}

/// Whether `export` of the strict `Data.ByteString` or of
/// `Data.ByteString.Char8` is implemented: by a strict-ByteString primitive
/// (the Char8 functions are those primitives at `Char`; hir-to-core renames
/// them) or by a rewrite there (`map`).
fn implemented_bytestring_export(module: &str, export: &str) -> bool {
    matches!(module, "Data.ByteString" | "Data.ByteString.Char8")
        && matches!(
            export,
            "empty"
                | "singleton"
                | "pack"
                | "unpack"
                | "null"
                | "length"
                | "head"
                | "last"
                | "uncons"
                | "unsnoc"
                | "tail"
                | "init"
                | "append"
                | "cons"
                | "snoc"
                | "take"
                | "drop"
                | "reverse"
                | "elem"
                | "index"
                | "isPrefixOf"
                | "isSuffixOf"
                | "readFile"
                | "writeFile"
                | "putStr"
                | "putStrLn"
                | "map"
        )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prelude_exports_cover_the_names_an_import_must_not_displace() {
        // An unqualified import may shadow a codegen builtin whose name is not
        // a Prelude export (`try` from parsec); using an imported Prelude name
        // bare would be ambiguous in Haskell, so those stay with the builtin.
        for name in ["map", "foldr", "show", "fmap", "<>", "mapM", "mempty"] {
            assert!(is_prelude_export(name), "{name} is a Prelude export");
        }
        for name in ["try", "catch", "when", "unless", "viewl", "manyTill"] {
            assert!(
                !is_prelude_export(name),
                "{name} is not exported by Prelude, so an import of it must win"
            );
        }
    }

    #[test]
    fn test_lower_simple_var() {
        let mut ctx = LowerContext::with_builtins();

        // Create a variable reference to a builtin
        let ident = bhc_intern::Ident::from_str("map");
        let expr = ast::Expr::Var(ident, Span::default());

        let result = lower_expr(&mut ctx, &expr);

        assert!(matches!(result, hir::Expr::Var(_)));
        assert!(!ctx.has_errors());
    }

    #[test]
    fn test_lower_literal() {
        let mut ctx = LowerContext::with_builtins();

        let expr = ast::Expr::Lit(ast::Lit::Int(42), Span::default());

        let result = lower_expr(&mut ctx, &expr);

        match result {
            hir::Expr::Lit(hir::Lit::Int(n), _) => assert_eq!(n, 42),
            _ => panic!("expected integer literal"),
        }
    }

    #[test]
    fn test_lower_application() {
        let mut ctx = LowerContext::with_builtins();

        // map id
        let map_ident = bhc_intern::Ident::from_str("map");
        let id_ident = bhc_intern::Ident::from_str("id");

        let expr = ast::Expr::App(
            Box::new(ast::Expr::Var(map_ident, Span::default())),
            Box::new(ast::Expr::Var(id_ident, Span::default())),
            Span::default(),
        );

        let result = lower_expr(&mut ctx, &expr);

        assert!(matches!(result, hir::Expr::App(_, _, _)));
    }
}
