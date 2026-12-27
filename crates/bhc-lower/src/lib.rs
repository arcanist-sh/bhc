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
mod derive_traversable;
mod derive_wrapped;
mod desugar;
mod library_companions;
pub mod loader;
mod lower;
pub mod qualified_synonyms;
mod resolve;
mod strictness;
mod th_expand;

pub use context::{
    CapiStub, ClassFunDep, DefKind, DefMap, InterfaceClassEntry, InterfaceConstructorEntry,
    InterfaceInstanceEntry, LowerContext, Scope, ScopeId, BUILTIN_DEF_LIMIT,
};
pub use loader::{ConstructorInfo, LoadError, ModuleCache, ModuleExports};
pub use lower::{builtin_export_alias, lower_module, lower_module_with_cache, LowerConfig};

use bhc_ast as ast;
use bhc_intern::Symbol;
use bhc_span::Span;
use library_companions::{Mentioned, LIBRARY_COMPANIONS};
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
/// GHC's comparison primops, which bhc's boxed approximation answers as an
/// `Int`, and `build`/`augment` (`GHC.PrimOps`).
const PRIM_COMPARISONS: &[&str] = &[
    "plusWord#",
    "minusWord#",
    "timesWord#",
    "quotWord#",
    "remWord#",
    "quotRemWord#",
    "timesWord2#",
    "plusWord2#",
    "and#",
    "or#",
    "xor#",
    "not#",
    "andI#",
    "orI#",
    "xorI#",
    "notI#",
    "uncheckedShiftL#",
    "uncheckedShiftRL#",
    "uncheckedIShiftL#",
    "uncheckedIShiftRA#",
    "uncheckedIShiftRL#",
    "int2Word#",
    "word2Int#",
    "narrow8Word#",
    "narrow16Word#",
    "narrow32Word#",
    "narrow8Int#",
    "narrow16Int#",
    "narrow32Int#",
    "popCnt#",
    "popCnt8#",
    "popCnt16#",
    "popCnt32#",
    "popCnt64#",
    "clz#",
    "clz8#",
    "clz16#",
    "clz32#",
    "clz64#",
    "ctz#",
    "ctz8#",
    "ctz16#",
    "ctz32#",
    "ctz64#",
    "byteSwap#",
    "byteSwap16#",
    "byteSwap32#",
    "byteSwap64#",
    "addIntC#",
    "subIntC#",
    "mulIntMayOflo#",
    "isTrue#",
    "tagToEnum#",
    "==#",
    "/=#",
    "<#",
    "<=#",
    ">#",
    ">=#",
    "==##",
    "/=##",
    "<##",
    "<=##",
    ">##",
    ">=##",
    "eqChar#",
    "neChar#",
    "ltChar#",
    "leChar#",
    "gtChar#",
    "geChar#",
    "eqWord#",
    "neWord#",
    "ltWord#",
    "leWord#",
    "gtWord#",
    "geWord#",
    "eqFloat#",
    "neFloat#",
    "ltFloat#",
    "leFloat#",
    "gtFloat#",
    "geFloat#",
    "eqAddr#",
    "neAddr#",
    "ltAddr#",
    "leAddr#",
    "gtAddr#",
    "geAddr#",
    "build",
    "augment",
];

/// `GHC.PrimState`'s names: GHC's state-token primops under bhc's boxed
/// approximation.
const PRIM_STATE: &[&str] = &[
    "State#",
    "RealWorld",
    "STRep",
    "realWorld#",
    "runRW#",
    "ioFromState#",
    "ioToState#",
    "stFromState#",
    "stToState#",
    "seq#",
    "touch#",
    "keepAlive#",
    "noDuplicate#",
    "unsafeCoerce#",
    "reallyUnsafePtrEquality#",
    "Proxy#",
    "proxy#",
    "int2Word#",
    "word2Int#",
    "int2Double#",
    "double2Int#",
    "int2Float#",
    "float2Int#",
    "chr#",
    "ord#",
    "int8ToInt#",
    "intToInt8#",
    "int16ToInt#",
    "intToInt16#",
    "int32ToInt#",
    "intToInt32#",
    "int64ToInt#",
    "intToInt64#",
    "word8ToWord#",
    "wordToWord8#",
    "word16ToWord#",
    "wordToWord16#",
    "word32ToWord#",
    "wordToWord32#",
    "word64ToWord#",
    "wordToWord64#",
    "MutVar#",
    "newMutVar#",
    "readMutVar#",
    "writeMutVar#",
    "atomicModifyMutVar#",
    "atomicModifyMutVar2#",
    "atomicModifyMutVar_#",
    "casMutVar#",
    "sameMutVar#",
    "MVar#",
    "newMVar#",
    "takeMVar#",
    "putMVar#",
    "readMVar#",
    "tryTakeMVar#",
    "tryPutMVar#",
    "tryReadMVar#",
    "isEmptyMVar#",
    "sameMVar#",
    "ByteArray#",
    "MutableByteArray#",
    "newByteArray#",
    "newPinnedByteArray#",
    "newAlignedPinnedByteArray#",
    "sizeofByteArray#",
    "sizeofMutableByteArray#",
    "getSizeofMutableByteArray#",
    "unsafeFreezeByteArray#",
    "unsafeThawByteArray#",
    "shrinkMutableByteArray#",
    "resizeMutableByteArray#",
    "byteArrayContents#",
    "mutableByteArrayContents#",
    "isByteArrayPinned#",
    "isMutableByteArrayPinned#",
    "copyByteArray#",
    "copyMutableByteArray#",
    "copyMutableByteArrayNonOverlapping#",
    "copyByteArrayToAddr#",
    "copyMutableByteArrayToAddr#",
    "copyAddrToByteArray#",
    "setByteArray#",
    "compareByteArrays#",
    "sameMutableByteArray#",
    "casIntArray#",
    "atomicReadIntArray#",
    "atomicWriteIntArray#",
    "fetchAddIntArray#",
    "fetchSubIntArray#",
    "fetchAndIntArray#",
    "fetchNandIntArray#",
    "fetchOrIntArray#",
    "fetchXorIntArray#",
    "indexIntArray#",
    "readIntArray#",
    "writeIntArray#",
    "indexIntOffAddr#",
    "readIntOffAddr#",
    "writeIntOffAddr#",
    "indexWordArray#",
    "readWordArray#",
    "writeWordArray#",
    "indexWordOffAddr#",
    "readWordOffAddr#",
    "writeWordOffAddr#",
    "indexInt8Array#",
    "readInt8Array#",
    "writeInt8Array#",
    "indexInt8OffAddr#",
    "readInt8OffAddr#",
    "writeInt8OffAddr#",
    "indexInt16Array#",
    "readInt16Array#",
    "writeInt16Array#",
    "indexInt16OffAddr#",
    "readInt16OffAddr#",
    "writeInt16OffAddr#",
    "indexInt32Array#",
    "readInt32Array#",
    "writeInt32Array#",
    "indexInt32OffAddr#",
    "readInt32OffAddr#",
    "writeInt32OffAddr#",
    "indexInt64Array#",
    "readInt64Array#",
    "writeInt64Array#",
    "indexInt64OffAddr#",
    "readInt64OffAddr#",
    "writeInt64OffAddr#",
    "indexWord8Array#",
    "readWord8Array#",
    "writeWord8Array#",
    "indexWord8OffAddr#",
    "readWord8OffAddr#",
    "writeWord8OffAddr#",
    "indexWord16Array#",
    "readWord16Array#",
    "writeWord16Array#",
    "indexWord16OffAddr#",
    "readWord16OffAddr#",
    "writeWord16OffAddr#",
    "indexWord32Array#",
    "readWord32Array#",
    "writeWord32Array#",
    "indexWord32OffAddr#",
    "readWord32OffAddr#",
    "writeWord32OffAddr#",
    "indexWord64Array#",
    "readWord64Array#",
    "writeWord64Array#",
    "indexWord64OffAddr#",
    "readWord64OffAddr#",
    "writeWord64OffAddr#",
    "indexFloatArray#",
    "readFloatArray#",
    "writeFloatArray#",
    "indexFloatOffAddr#",
    "readFloatOffAddr#",
    "writeFloatOffAddr#",
    "indexDoubleArray#",
    "readDoubleArray#",
    "writeDoubleArray#",
    "indexDoubleOffAddr#",
    "readDoubleOffAddr#",
    "writeDoubleOffAddr#",
    "indexCharArray#",
    "readCharArray#",
    "writeCharArray#",
    "indexCharOffAddr#",
    "readCharOffAddr#",
    "writeCharOffAddr#",
    "indexWideCharArray#",
    "readWideCharArray#",
    "writeWideCharArray#",
    "indexWideCharOffAddr#",
    "readWideCharOffAddr#",
    "writeWideCharOffAddr#",
    "indexAddrArray#",
    "readAddrArray#",
    "writeAddrArray#",
    "indexAddrOffAddr#",
    "readAddrOffAddr#",
    "writeAddrOffAddr#",
    "indexStablePtrArray#",
    "readStablePtrArray#",
    "writeStablePtrArray#",
    "indexStablePtrOffAddr#",
    "readStablePtrOffAddr#",
    "writeStablePtrOffAddr#",
    "indexWord8ArrayAsInt#",
    "readWord8ArrayAsInt#",
    "writeWord8ArrayAsInt#",
    "indexWord8ArrayAsWord#",
    "readWord8ArrayAsWord#",
    "writeWord8ArrayAsWord#",
    "indexWord8ArrayAsInt16#",
    "readWord8ArrayAsInt16#",
    "writeWord8ArrayAsInt16#",
    "indexWord8ArrayAsInt32#",
    "readWord8ArrayAsInt32#",
    "writeWord8ArrayAsInt32#",
    "indexWord8ArrayAsInt64#",
    "readWord8ArrayAsInt64#",
    "writeWord8ArrayAsInt64#",
    "indexWord8ArrayAsWord16#",
    "readWord8ArrayAsWord16#",
    "writeWord8ArrayAsWord16#",
    "indexWord8ArrayAsWord32#",
    "readWord8ArrayAsWord32#",
    "writeWord8ArrayAsWord32#",
    "indexWord8ArrayAsWord64#",
    "readWord8ArrayAsWord64#",
    "writeWord8ArrayAsWord64#",
    "indexWord8ArrayAsFloat#",
    "readWord8ArrayAsFloat#",
    "writeWord8ArrayAsFloat#",
    "indexWord8ArrayAsDouble#",
    "readWord8ArrayAsDouble#",
    "writeWord8ArrayAsDouble#",
    "indexWord8ArrayAsChar#",
    "readWord8ArrayAsChar#",
    "writeWord8ArrayAsChar#",
    "indexWord8ArrayAsWideChar#",
    "readWord8ArrayAsWideChar#",
    "writeWord8ArrayAsWideChar#",
    "indexWord8ArrayAsAddr#",
    "readWord8ArrayAsAddr#",
    "writeWord8ArrayAsAddr#",
    "indexWord8ArrayAsStablePtr#",
    "readWord8ArrayAsStablePtr#",
    "writeWord8ArrayAsStablePtr#",
    "nullAddr#",
    "plusAddr#",
    "minusAddr#",
    "addr2Int#",
    "int2Addr#",
    "Array#",
    "MutableArray#",
    "SmallArray#",
    "SmallMutableArray#",
    "newArray#",
    "readArray#",
    "writeArray#",
    "indexArray#",
    "sizeofArray#",
    "sizeofMutableArray#",
    "unsafeFreezeArray#",
    "unsafeThawArray#",
    "freezeArray#",
    "thawArray#",
    "copyArray#",
    "copyMutableArray#",
    "cloneArray#",
    "cloneMutableArray#",
    "casArray#",
    "sameMutableArray#",
    "newSmallArray#",
    "readSmallArray#",
    "writeSmallArray#",
    "indexSmallArray#",
    "sizeofSmallArray#",
    "sizeofSmallMutableArray#",
    "getSizeofSmallMutableArray#",
    "unsafeFreezeSmallArray#",
    "unsafeThawSmallArray#",
    "freezeSmallArray#",
    "thawSmallArray#",
    "copySmallArray#",
    "copySmallMutableArray#",
    "cloneSmallArray#",
    "cloneSmallMutableArray#",
    "casSmallArray#",
    "shrinkSmallMutableArray#",
    "resizeSmallMutableArray#",
    "sameSmallMutableArray#",
];

/// The conversions bhc-lower uses for GHC's `IO`/`ST` constructors, which a
/// companion import always brings (`is_view_helper`).
const STATE_VIEW_HELPERS: &[&str] = &["ioFromState#", "ioToState#", "stFromState#", "stToState#"];

/// The names `Data.ByteString.Short.View` gives a short-string import: the
/// conversions bhc-lower uses for GHC's `SBS` constructor (always brought),
/// bytestring's pointer copies, and the operations bhc has no strict
/// builtin for.
const SHORT_BYTESTRING_VIEW: &[&str] = &[
    "sbsFromByteArray#",
    "sbsToByteArray#",
    "createFromPtr",
    "copyToPtr",
    "packCString",
    "packCStringLen",
    "useAsCString",
    "useAsCStringLen",
    "concat",
    "splitAt",
    "span",
    "break",
    "foldl",
    "foldl'",
    "foldl1",
    "foldl1'",
    "foldr",
    "foldr'",
    "foldr1",
    "foldr1'",
    "any",
    "all",
    "filter",
    "partition",
    "isInfixOf",
    "intercalate",
    "breakSubstring",
    "stripPrefix",
    "stripSuffix",
    "elemIndex",
    "elemIndices",
    "findIndex",
    "findIndices",
    "count",
    "find",
    "dropWhile",
    "dropWhileEnd",
    "dropEnd",
    "takeWhile",
    "takeWhileEnd",
    "takeEnd",
    "spanEnd",
    "breakEnd",
    "split",
    "splitWith",
    "replicate",
    "unfoldr",
    "unfoldrN",
    "uncons",
    "unsnoc",
    "indexMaybe",
    "!?",
    "isValidUtf8",
];

/// Whether `name` is a constructor conversion bhc-lower refers to by name
/// (`state_view_con`), which a companion import brings whatever the import
/// list says.
fn is_view_helper(name: &str) -> bool {
    STATE_VIEW_HELPERS.contains(&name)
        || matches!(
            name,
            "sbsFromByteArray#"
                | "sbsToByteArray#"
                | "bsFromForeignPtr#"
                | "bsToForeignPtr#"
                | "bsFromPS#"
                | "bsToPS#"
                | "textFromArray#"
                | "textToArray#"
                | "integerFromIS#"
                | "integerFromIP#"
                | "integerFromIN#"
                | "integerIS#"
                | "integerIP#"
                | "integerIN#"
                | "threadIdFromId#"
                | "threadIdToId#"
        )
}

/// GHC.Conc.Fork's names: the forking primops and the conversions behind
/// GHC.Conc's `ThreadId` constructor.
const FORK_PRIMOPS: &[&str] = &[
    "ThreadId#",
    "fork#",
    "forkOn#",
    "threadIdFromId#",
    "threadIdToId#",
];

/// Foreign.Marshal.Array's functions.
const MARSHAL_ARRAY: &[&str] = &[
    "mallocArray",
    "mallocArray0",
    "allocaArray",
    "allocaArray0",
    "reallocArray",
    "reallocArray0",
    "callocArray",
    "callocArray0",
    "peekArray",
    "peekArray0",
    "pokeArray",
    "pokeArray0",
    "newArray",
    "newArray0",
    "withArray",
    "withArray0",
    "withArrayLen",
    "withArrayLen0",
    "copyArray",
    "moveArray",
    "lengthArray0",
    "advancePtr",
];

/// What the bundled `Data.Typeable.Rep` gives `Data.Typeable` and
/// `Data.Data`.
const TYPEABLE_REP: &[&str] = &[
    "TypeRep",
    "typeOf",
    "typeRep",
    "showsTypeRep",
    "typeRepArgs",
    "typeRepTyCon",
    "splitTyConApp",
    "rnfTypeRep",
    "TyCon",
    "tyConName",
];

/// The names of `Data.ByteString.Internal.Create`.
const BYTESTRING_CREATE: &[&str] = &[
    "mallocByteString",
    "create",
    "createUptoN",
    "createAndTrim",
    "createAndTrim'",
    "unsafeCreate",
    "unsafeCreateUptoN",
    "toForeignPtr",
    "toForeignPtr0",
    "fromForeignPtr",
    "fromForeignPtr0",
    "w2c",
    "c2w",
    "isSpaceWord8",
    "isSpaceChar8",
];

/// The names of `Control.Concurrent.Capabilities`.
const CAPABILITIES: &[&str] = &[
    "getNumCapabilities",
    "setNumCapabilities",
    "getNumProcessors",
    "threadCapability",
    "rtsSupportsBoundThreads",
];

/// The bundled modules an import of a builtin module also brings in, for
/// the names the builtin's table lacks: `(builtin, companion, its names)`.
const COMPANION_IMPORTS: &[(&str, &str, &[&str])] = &[
    (
        "GHC.Exts",
        "GHC.RuntimeRep",
        &["RuntimeRep", "VecCount", "VecElem", "Levity"],
    ),
    ("GHC.Exts", "GHC.PrimOps", PRIM_COMPARISONS),
    ("GHC.Exts", "GHC.PrimState", PRIM_STATE),
    (
        "GHC.Exts",
        "GHC.IsList",
        &["IsList", "Item", "fromList", "fromListN", "toList"],
    ),
    ("GHC.Base", "GHC.PrimState", PRIM_STATE),
    ("GHC.Prim", "GHC.PrimState", PRIM_STATE),
    ("GHC.Types", "GHC.PrimState", PRIM_STATE),
    ("GHC.ST", "GHC.PrimState", STATE_VIEW_HELPERS),
    (
        "Data.ByteString.Short",
        "Data.ByteString.Short.View",
        SHORT_BYTESTRING_VIEW,
    ),
    (
        "Data.ByteString.Internal",
        "Data.ByteString.Internal.View",
        &[
            "bsFromForeignPtr#",
            "bsToForeignPtr#",
            "bsFromPS#",
            "bsToPS#",
        ],
    ),
    (
        "Data.Text.Internal",
        "Data.Text.Internal.View",
        &["textFromArray#", "textToArray#"],
    ),
    (
        "GHC.Num.Integer",
        "GHC.Num.Integer.View",
        &[
            "integerFromIS#",
            "integerFromIP#",
            "integerFromIN#",
            "integerIS#",
            "integerIP#",
            "integerIN#",
        ],
    ),
    // `Proxy`, which `Data.Typeable` (and through it `Data.Data`)
    // re-exports: Data.Proxy's, not the builtin table's stub.
    ("Data.Typeable", "Data.Proxy", &["Proxy"]),
    ("Data.Data", "Data.Proxy", &["Proxy"]),
    // `TypeRep`, `typeOf`, `typeRep`, rendered as GHC shows them.
    ("Data.Typeable", "Data.Typeable.Rep", TYPEABLE_REP),
    ("Data.Data", "Data.Typeable.Rep", TYPEABLE_REP),
    (
        "Data.Data",
        "Data.Data.Rep",
        &[
            "DataType",
            "DataRep",
            "mkDataType",
            "mkIntType",
            "mkFloatType",
            "mkCharType",
            "mkNoRepType",
            "dataTypeName",
            "dataTypeRep",
            "dataTypeConstrs",
            "indexConstr",
            "maxConstrIndex",
            "isAlgType",
            "isNorepType",
            "Constr",
            "ConstrRep",
            "ConIndex",
            "Fixity",
            "mkConstr",
            "mkConstrTag",
            "constrType",
            "constrRep",
            "constrFields",
            "constrFixity",
            "constrIndex",
            "showConstr",
            "readConstr",
            "gcast1",
            "gcast2",
        ],
    ),
    (
        "Data.Semigroup",
        "Data.Semigroup.Idempotent",
        &["stimesIdempotent", "stimesIdempotentMonoid"],
    ),
    ("GHC.IO", "GHC.PrimState", STATE_VIEW_HELPERS),
    ("GHC.Base", "GHC.PrimOps", PRIM_COMPARISONS),
    ("GHC.Prim", "GHC.PrimOps", PRIM_COMPARISONS),
    (
        "Control.Monad",
        "Control.Monad.Lift",
        &[
            "liftM2",
            "liftM3",
            "liftM4",
            "liftM5",
            "mfilter",
            "mapAndUnzipM",
            "<$!>",
        ],
    ),
    ("Data.Foldable", "Control.Monad.Lift", &["foldrM", "foldlM"]),
    (
        "Control.Applicative",
        "Control.Monad.Lift",
        &["liftA3", "<**>"],
    ),
    ("Data.Functor", "Control.Monad.Lift", &["<&>", "$>", "<$!>"]),
    ("Data.Bits", "Data.Bits.Sized", &["toIntegralSized"]),
    ("GHC.IORef", "GHC.IORef.Atomic", &["atomicModifyIORef2Lazy"]),
    ("Control.Exception", "Control.Exception.Assert", &["assert"]),
    (
        "Control.Exception",
        "Control.Exception.Async",
        &[
            "BlockedIndefinitelyOnMVar",
            "BlockedIndefinitelyOnSTM",
            "asyncExceptionToException",
            "asyncExceptionFromException",
        ],
    ),
    ("GHC.IO", "GHC.IO.Unmask", &["unsafeUnmask"]),
    ("System.IO", "System.IO.Fix", &["fixIO"]),
    ("Control.Concurrent", "Control.Concurrent.Yield", &["yield"]),
    (
        "Control.Concurrent",
        "Control.Concurrent.Capabilities",
        CAPABILITIES,
    ),
    ("GHC.Conc", "Control.Concurrent.Capabilities", CAPABILITIES),
    (
        "Data.ByteString.Internal",
        "Data.ByteString.Internal.Create",
        BYTESTRING_CREATE,
    ),
    ("GHC.Types", "GHC.Types.Spec", &["SPEC"]),
    ("GHC.Exts", "GHC.Types.Spec", &["SPEC"]),
    ("Data.Ord", "Data.Ord.Down", &["Down", "getDown"]),
    (
        "Control.Applicative",
        "Control.Applicative.Wrapped",
        &["WrappedMonad", "WrapMonad", "unwrapMonad"],
    ),
    (
        "Data.Word",
        "Data.Word.ByteSwap",
        &["byteSwap16", "byteSwap32", "byteSwap64"],
    ),
    (
        "GHC.Word",
        "Data.Word.ByteSwap",
        &["byteSwap16", "byteSwap32", "byteSwap64"],
    ),
    ("GHC.Exts", "Data.Ord.Down", &["Down", "getDown"]),
    (
        "GHC.Stack",
        "GHC.Stack.SrcLoc",
        &[
            "SrcLoc",
            "srcLocPackage",
            "srcLocModule",
            "srcLocFile",
            "srcLocStartLine",
            "srcLocStartCol",
            "srcLocEndLine",
            "srcLocEndCol",
        ],
    ),
    (
        "Control.Exception",
        "Control.Exception.Catches",
        &["Handler", "catches"],
    ),
    (
        "Control.Applicative",
        "Control.Applicative.ZipList",
        &["ZipList", "getZipList"],
    ),
    (
        "Control.Exception",
        "Control.Exception.Masking",
        &[
            "MaskingState",
            "Unmasked",
            "MaskedInterruptible",
            "MaskedUninterruptible",
            "getMaskingState",
        ],
    ),
    ("GHC.Conc", "GHC.Conc.Fork", FORK_PRIMOPS),
    ("GHC.Exts", "GHC.Conc.Fork", FORK_PRIMOPS),
    ("GHC.Base", "GHC.Conc.Fork", FORK_PRIMOPS),
    ("GHC.Prim", "GHC.Conc.Fork", FORK_PRIMOPS),
    (
        "Data.Tuple",
        "Data.Tuple.Solo",
        &["Solo", "MkSolo", "getSolo"],
    ),
    ("Data.IntSet", "Data.IntSet.Folds", &["foldl", "foldl'"]),
    (
        "Data.Text.Lazy",
        "Data.Text.Lazy.Chunks",
        &["foldrChunks", "foldlChunks"],
    ),
    // System.IO's encodings beyond its builtin `utf8` (os-string imports
    // `utf16le` from it).
    (
        "System.IO",
        "GHC.IO.Encoding",
        &["utf16le", "utf16be", "utf16", "utf8_bom", "mkTextEncoding"],
    ),
    // `Foreign` and `Foreign.Marshal` re-export Foreign.Marshal.Array.
    ("Foreign", "Foreign.Marshal.Array", MARSHAL_ARRAY),
    ("Foreign.Marshal", "Foreign.Marshal.Array", MARSHAL_ARRAY),
    (
        "Control.Exception.Base",
        "Control.Exception.Assert",
        &["assert"],
    ),
    (
        "Control.DeepSeq",
        "Control.DeepSeq.Lifted",
        &["NFData1", "liftRnf", "rnf1", "NFData2", "liftRnf2", "rnf2"],
    ),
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
pub fn add_companion_imports(module: &mut ast::Module, source: &str) {
    canonicalize_builtin_imports(module);
    strictness::expand_strictness_patterns(module);
    if !bhc_types::io_closure_mode() {
        return;
    }
    let own_name = module.name.as_ref().map(ToString::to_string);
    let mut added = Vec::new();
    for import in &module.imports {
        let name = import.module.to_string();
        // A companion does not import itself (`Data.ByteString.Short.View`
        // is written over `Data.ByteString.Short`).
        for (_, companion, names) in COMPANION_IMPORTS
            .iter()
            .filter(|(b, c, _)| *b == name && own_name.as_deref() != Some(*c))
        {
            let keep = |item: &ast::Import| match item {
                ast::Import::Type(ident, _, _) | ast::Import::Var(ident, _) => {
                    names.contains(&ident.name.as_str())
                }
                ast::Import::Pattern(_, _) => false,
            };
            let spec = match &import.spec {
                Some(ast::ImportSpec::Only(items)) => {
                    let mut items: Vec<_> = items.iter().filter(|i| keep(i)).cloned().collect();
                    // The constructor conversions, whatever is listed: `import
                    // GHC.IO (IO (..))` uses them for `IO`.
                    for helper in names.iter().filter(|n| is_view_helper(n)) {
                        if !items.iter().any(
                            |i| matches!(i, ast::Import::Var(id, _) if id.name.as_str() == *helper),
                        ) {
                            items.push(ast::Import::Var(
                                bhc_intern::Ident::new(Symbol::intern(helper)),
                                import.span,
                            ));
                        }
                    }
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
            // The constructor conversions are referred to unqualified by
            // bhc-lower, so a qualified import (`import qualified GHC.ST as
            // GHCST`, for `GHCST.ST`) brings them unqualified as well.
            if import.qualified && names.iter().any(|n| is_view_helper(n)) {
                added.push(ast::ImportDecl {
                    module: companion_name.clone(),
                    qualified: false,
                    alias: None,
                    spec: Some(ast::ImportSpec::Only(
                        names
                            .iter()
                            .filter(|n| is_view_helper(n))
                            .map(|n| {
                                ast::Import::Var(
                                    bhc_intern::Ident::new(Symbol::intern(n)),
                                    import.span,
                                )
                            })
                            .collect(),
                    )),
                    span: import.span,
                });
            }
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
    added.extend(library_companion_imports(module, source));
    module.imports.extend(added);
}

/// The imports of the bundled modules that complete the container and string
/// modules, each restricted to the names `source` uses.
fn library_companion_imports(module: &ast::Module, source: &str) -> Vec<ast::ImportDecl> {
    let own_name = module.name.as_ref().map(ToString::to_string);
    let mut added = Vec::new();
    let mut mentioned = None;
    for import in &module.imports {
        let name = import.module.to_string();
        let alias = import.alias.as_ref().unwrap_or(&import.module);
        let reexported = module.exports.iter().flatten().any(|export| {
            matches!(export, ast::Export::Module(m, _) if m.to_string() == alias.to_string())
        });
        // A companion, written over the module it completes, is not its own
        // import: a cycle left the importer without its definitions.
        for (_, companion, names) in LIBRARY_COMPANIONS
            .iter()
            .filter(|(b, c, _)| *b == name && own_name.as_deref() != Some(*c))
        {
            let var = |ident: bhc_intern::Ident, span| ast::Import::Var(ident, span);
            let items: Vec<ast::Import> = match &import.spec {
                Some(ast::ImportSpec::Only(items)) => items
                    .iter()
                    .filter(|item| {
                        matches!(item, ast::Import::Var(id, _) if names.contains(&id.name.as_str()))
                    })
                    .cloned()
                    .collect(),
                spec => {
                    let hidden = |n: &str| match spec {
                        Some(ast::ImportSpec::Hiding(items)) => items.iter().any(
                            |item| matches!(item, ast::Import::Var(id, _) if id.name.as_str() == n),
                        ),
                        _ => false,
                    };
                    let mentioned = mentioned.get_or_insert_with(|| Mentioned::in_source(source));
                    let qualifier = import.qualified.then(|| alias.to_string());
                    names
                        .iter()
                        .filter(|n| !hidden(n))
                        .filter(|n| reexported || mentioned.mentions(qualifier.as_deref(), n))
                        .map(|n| var(bhc_intern::Ident::new(Symbol::intern(n)), import.span))
                        .collect()
                }
            };
            if items.is_empty() {
                continue;
            }
            added.push(ast::ImportDecl {
                module: ast::ModuleName {
                    parts: companion.split('.').map(Symbol::intern).collect(),
                    span: import.module.span,
                },
                qualified: import.qualified,
                alias: Some(alias.clone()),
                spec: Some(ast::ImportSpec::Only(items)),
                span: import.span,
            });
        }
    }
    added
}

/// Builtin modules whose operations typeck and hir-to-core know by their
/// full names (`Data.ByteString.Short.null`), so a re-export of one is
/// that name, not the bare builtin of the same name (bhc-driver).
pub const FULL_NAME_BUILTIN_MODULES: &[&str] = &["Data.ByteString.Short"];

/// Builtin modules another module name stands for: bytestring's
/// `Data.ByteString.Short.Internal` exports the short-string API that
/// bhc's `Data.ByteString.Short` builtins implement (by their full names).
const BUILTIN_MODULE_SYNONYMS: &[(&str, &str)] =
    &[("Data.ByteString.Short.Internal", "Data.ByteString.Short")];

/// Import each builtin module synonym as the module it stands for, keeping
/// the qualifier the program wrote (`import qualified
/// Data.ByteString.Short.Internal` still refers to
/// `Data.ByteString.Short.Internal.length`).
fn canonicalize_builtin_imports(module: &mut ast::Module) {
    for import in &mut module.imports {
        let name = import.module.to_string();
        let Some((_, canonical)) = BUILTIN_MODULE_SYNONYMS.iter().find(|(s, _)| *s == name) else {
            continue;
        };
        if import.alias.is_none() {
            import.alias = Some(import.module.clone());
        }
        import.module = ast::ModuleName {
            parts: canonical.split('.').map(Symbol::intern).collect(),
            span: import.module.span,
        };
    }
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
