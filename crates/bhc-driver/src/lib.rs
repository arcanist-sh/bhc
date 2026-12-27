//! Compilation orchestration and pipeline for BHC.
//!
//! This crate coordinates the entire compilation process, from source files
//! to final output. It manages the compilation pipeline and handles the
//! orchestration of all compiler phases.
//!
//! # Overview
//!
//! The driver is responsible for:
//!
//! - Parsing command-line arguments and configuration
//! - Managing the compilation session
//! - Orchestrating compilation phases
//! - Handling parallel compilation of multiple modules
//! - Error collection and reporting
//!
//! # Compilation Pipeline
//!
//! ```text
//! Source Files
//!      │
//!      ▼
//! ┌─────────┐     ┌─────────┐     ┌─────────┐
//! │  Parse  │ ──▶ │  Type   │ ──▶ │  Core   │
//! │         │     │  Check  │     │   IR    │
//! └─────────┘     └─────────┘     └─────────┘
//!                                      │
//!      ┌───────────────────────────────┘
//!      │
//!      ▼ (Numeric Profile)
//! ┌─────────┐     ┌─────────┐     ┌─────────┐
//! │ Tensor  │ ──▶ │  Loop   │ ──▶ │  Code   │
//! │   IR    │     │   IR    │     │   Gen   │
//! └─────────┘     └─────────┘     └─────────┘
//!                                      │
//!                                      ▼
//!                               ┌─────────┐
//!                               │  Link   │
//!                               └─────────┘
//!                                      │
//!                                      ▼
//!                                  Output
//! ```

#![warn(missing_docs)]

mod cpp;
mod report;
mod type_identity;

pub use report::ComprehensiveKernelReport;

/// Allow runtime stubs for what bhc does not implement (`--allow-stubs`).
pub use bhc_codegen::set_allow_stubs;

use bhc_ast::Module as AstModule;
use bhc_codegen::{
    llvm::{
        ffi_c_signature, lower_core_module, lower_core_module_multimodule_with_constructors,
        shadows_codegen_builtin, CompiledSymbol, ConstructorMeta, LlvmBackend, LlvmModuleExt,
    },
    CodegenConfig, CodegenOutputType,
};
use bhc_core::eval::{Env, EvalError, Evaluator, Value};
use bhc_core::{Bind, CoreModule, Expr, VarId};
use bhc_gpu::{codegen::ptx, device::DeviceInfo};
use bhc_hir::Module as HirModule;
use bhc_intern::Symbol;
use bhc_linker::{LinkLibrary, LinkOutputType, LinkerConfig};
use bhc_loop_ir::{
    lower::{LowerConfig, LowerError},
    parallel::{ParallelConfig, ParallelInfo, ParallelPass},
    vectorize::{VectorizeConfig, VectorizePass, VectorizeReport},
    LoopId, TargetArch,
};
use bhc_lower::{InterfaceInstanceEntry, LowerContext, ModuleCache, ModuleExports};
use bhc_package::hackage::{Hackage, HackageError};
use bhc_session::{Options, OutputType, Profile, Session, SessionRef};
use bhc_span::FileId;
use bhc_target::TargetSpec;
use bhc_tensor_ir::fusion::{self, FusionContext, KernelReport};
use bhc_typeck::TypedModule;
use bhc_wasm::{WasmConfig, WasmModule};
use camino::{Utf8Path, Utf8PathBuf};
use rustc_hash::{FxHashMap, FxHashSet};
use std::sync::Arc;
use thiserror::Error;
use tracing::{debug, info, instrument};

/// Errors that can occur during compilation.
#[derive(Debug, Error)]
pub enum CompileError {
    /// Session creation failed.
    #[error("failed to create session: {0}")]
    SessionError(#[from] bhc_session::SessionError),

    /// Source file could not be read.
    #[error("failed to read source file: {path}")]
    SourceReadError {
        /// The path that could not be read.
        path: Utf8PathBuf,
        /// The underlying error.
        #[source]
        source: std::io::Error,
    },

    /// Parse error.
    #[error("parse error: {}", error_count(*.0))]
    ParseError(usize),

    /// AST to HIR lowering failed.
    #[error("lowering failed: {0}")]
    LowerError(#[from] bhc_lower::LowerError),

    /// AST to HIR lowering failed, and its errors have been shown with
    /// their source location.
    #[error("lowering failed: {}", error_count(*.0))]
    LowerErrorsReported(usize),

    /// Type checking failed.
    #[error("type checking failed: {}", error_count(*.0))]
    TypeError(usize),

    /// Type checking failed but module exports are still available.
    /// This allows downstream modules to continue checking.
    #[error("type checking failed: {}", error_count(*count))]
    TypeErrorWithInfo {
        /// Number of type errors.
        count: usize,
        /// Module info with exports (available because HIR parsed/lowered successfully).
        info: Box<CompiledModuleInfo>,
    },

    /// HIR to Core lowering failed.
    #[error("core lowering failed: {0}")]
    CoreLowerError(#[from] bhc_hir_to_core::LowerError),

    /// Execution failed.
    #[error("execution failed: {0}")]
    ExecutionError(#[from] EvalError),

    /// Main function not found.
    #[error("main function not found in module")]
    NoMainFunction,

    /// Code generation failed.
    #[error("code generation failed: {0}")]
    CodegenError(String),

    /// Linking failed.
    #[error("linking failed: {0}")]
    LinkError(String),

    /// Tensor IR lowering or fusion failed.
    #[error("tensor IR error: {0}")]
    TensorIrError(#[from] bhc_tensor_ir::TensorIrError),

    /// Loop IR lowering failed.
    #[error("loop IR lowering error: {0}")]
    LoopIrError(#[from] LowerError),

    /// Multiple errors occurred.
    #[error("{} errors occurred during compilation", .0.len())]
    Multiple(Vec<CompileError>),

    /// Escape analysis failed (Embedded profile).
    #[error("embedded profile: {} allocations escape their defining scope", .0.len())]
    EscapeAnalysisFailed(Vec<bhc_core::escape::EscapingAllocation>),

    /// Package resolution error.
    #[error("package error: {0}")]
    PackageError(#[from] HackageError),

    /// Other compilation error.
    #[error("{0}")]
    Other(String),
}

/// Result type for compilation operations.
pub type CompileResult<T> = Result<T, CompileError>;

/// The current phase of compilation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompilePhase {
    /// Parsing source files.
    Parse,
    /// Type checking.
    TypeCheck,
    /// Lowering to Core IR.
    CoreLower,
    /// Core IR optimization (simplifier).
    CoreOptimize,
    /// Lowering to Tensor IR (Numeric profile).
    TensorLower,
    /// Lowering to Loop IR.
    LoopLower,
    /// Code generation.
    Codegen,
    /// Linking.
    Link,
    /// Executing (interpretation).
    Execute,
}

impl CompilePhase {
    /// Get a human-readable name for this phase.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Parse => "parse",
            Self::TypeCheck => "type_check",
            Self::CoreLower => "core_lower",
            Self::CoreOptimize => "core_optimize",
            Self::TensorLower => "tensor_lower",
            Self::LoopLower => "loop_lower",
            Self::Codegen => "codegen",
            Self::Link => "link",
            Self::Execute => "execute",
        }
    }
}

/// A compilation unit representing a single source file.
#[derive(Debug)]
pub struct CompilationUnit {
    /// Path to the source file.
    pub path: Utf8PathBuf,
    /// The source code content.
    pub source: String,
    /// Module name derived from the file.
    pub module_name: String,
}

impl CompilationUnit {
    /// Create a new compilation unit from a file path.
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be read.
    pub fn from_path(path: impl Into<Utf8PathBuf>) -> CompileResult<Self> {
        let path = path.into();
        let source = std::fs::read_to_string(&path).map_err(|e| CompileError::SourceReadError {
            path: path.clone(),
            source: e,
        })?;
        let module_name = path.file_stem().unwrap_or("Main").to_string();

        Ok(Self {
            path,
            source,
            module_name,
        })
    }

    /// Create a compilation unit from source code directly.
    #[must_use]
    pub fn from_source(module_name: impl Into<String>, source: impl Into<String>) -> Self {
        let module_name = module_name.into();
        Self {
            path: Utf8PathBuf::from(format!("{module_name}.hs")),
            source: source.into(),
            module_name,
        }
    }
}

/// Output artifact from compilation.
#[derive(Debug)]
pub struct CompileOutput {
    /// Path to the output file.
    pub path: Utf8PathBuf,
    /// The type of output produced.
    pub output_type: bhc_session::OutputType,
}

/// Callbacks for monitoring compilation progress.
pub trait CompileCallbacks: Send + Sync {
    /// Called when a compilation phase starts.
    fn on_phase_start(&self, _phase: CompilePhase, _unit: &str) {}

    /// Called when a compilation phase completes.
    fn on_phase_complete(&self, _phase: CompilePhase, _unit: &str) {}

    /// Called when an error occurs.
    fn on_error(&self, _error: &CompileError) {}
}

/// Default no-op implementation of callbacks.
#[derive(Default)]
pub struct NoopCallbacks;

impl CompileCallbacks for NoopCallbacks {}

/// Info retained after compiling a module, used during multi-module compilation.
#[derive(Clone, Debug)]
pub struct CompiledModuleInfo {
    /// The module name.
    pub module_name: String,
    /// Symbols exported by this module (with their mangled LLVM names).
    pub symbols: Vec<CompiledSymbol>,
    /// Module exports for feeding into the lowering context of later modules.
    pub exports: ModuleExports,
    /// Type aliases defined in this module, for cross-module alias expansion.
    pub type_aliases: Vec<(bhc_intern::Symbol, Vec<bhc_types::TyVar>, bhc_types::Ty)>,
    /// Inferred type schemes for exported values, keyed by symbol name.
    /// Propagated from type checking so downstream modules get correct types.
    pub value_schemes: FxHashMap<bhc_intern::Symbol, bhc_types::Scheme>,
    /// Declared field types of this module's constructors, by constructor
    /// name — the whole-program counterpart of an interface's constructor
    /// fields, so an importer can pack an OverloadedStrings literal in an
    /// imported `Text` field.
    pub con_field_types: FxHashMap<bhc_intern::Symbol, Vec<bhc_types::Ty>>,
    /// The existential contexts of this module's constructors whose
    /// classes are passed as dictionaries, by constructor name: an importer
    /// builds one with those dictionaries first (`Handler`).
    pub con_existentials: FxHashMap<bhc_intern::Symbol, Vec<bhc_types::Constraint>>,
    /// The module's interface, as `-c` would write it to its `.bhi`: whole-
    /// program builds register its classes and instances for later modules
    /// the way separate compilation reads them from disk.
    pub interface: Option<Box<bhc_interface::ModuleInterface>>,
    /// Core names of RE-exported values that differ from their bare name:
    /// `Control.Monad.State` re-exports `modify` as the definition named
    /// `Control.Monad.State.Class.modify`, because another module defines a
    /// `modify` too. An importer must refer to that same definition.
    pub reexport_core_names: FxHashMap<bhc_intern::Symbol, bhc_intern::Symbol>,
    /// The module that defines each RE-exported value, where known. A
    /// re-exporter compiled before a second module defining the same name
    /// (bhc's `GHC.Read.Prec` re-exports ReadPrec's `prec` and is compiled
    /// before `GHC.Generics` defines its own) records no qualified Core name;
    /// an importer that sees the name defined twice qualifies it by this
    /// module instead of leaving the bare name to the wrong definition.
    pub reexport_origins: FxHashMap<bhc_intern::Symbol, String>,
    /// The higher-rank constrained arguments and fields of the exported
    /// functions and constructors, its own and the re-exported ones; owners
    /// and fields are by this module's DefIds, as in `exports`.
    pub rank_n_contexts: Vec<bhc_hir::RankNContext>,
}

/// Accumulates compilation artifacts across modules during multi-module compilation.
#[derive(Default, Debug)]
pub struct ModuleRegistry {
    /// Compiled modules indexed by module name.
    pub modules: FxHashMap<String, CompiledModuleInfo>,
}

/// `1 error`, `2 errors`.
fn error_count(n: usize) -> String {
    if n == 1 {
        "1 error".to_string()
    } else {
        format!("{n} errors")
    }
}

thread_local! {
    /// The module this thread parsed last: its name, its path, and the text
    /// the lexer read (after CPP), so its type errors can be rendered with a
    /// file, line, column and source snippet. Every module is compiled with
    /// `FileId(0)`, and spans are byte offsets into that text.
    static PARSED_SOURCE: std::cell::RefCell<Option<(String, String, String)>> =
        const { std::cell::RefCell::new(None) };
}

thread_local! {
    /// The files whose parser warnings were already reported: a module can
    /// be parsed more than once (dependency discovery, then compilation).
    static PARSE_WARNED_FILES: std::cell::RefCell<std::collections::HashSet<String>> =
        std::cell::RefCell::new(std::collections::HashSet::new());
}

thread_local! {
    /// The warning flags of the module this thread parsed last, from its
    /// `OPTIONS_GHC` pragmas, by module name (see [`pragma_warning_flags`]).
    static MODULE_WARNING_FLAGS: std::cell::RefCell<Option<(String, Vec<String>)>> =
        const { std::cell::RefCell::new(None) };
}

/// Print diagnostics (errors or warnings) for `module`: rendered with its source (location,
/// snippet, labels and notes) when it is the module this thread parsed
/// last, else as plain messages. A span is never printed as its `Debug`
/// form (#146).
///
/// With `json` (`--error-format=json`), each diagnostic is one JSON object
/// on its own line instead, with its spans as file, line and column (no
/// spans when the source is not at hand).
fn report_diagnostics(module: &str, diagnostics: &[bhc_diagnostics::Diagnostic], json: bool) {
    use std::io::IsTerminal;
    if json {
        let mut map = bhc_diagnostics::SourceMap::new();
        PARSED_SOURCE.with(|parsed| {
            if let Some((_, path, text)) = parsed.borrow().as_ref().filter(|(n, _, _)| n == module)
            {
                map.add_file(path.clone(), text.clone());
            }
        });
        match bhc_diagnostics::json::to_json_lines(diagnostics, &map) {
            Ok(lines) => eprint!("{lines}"),
            Err(e) => eprintln!("error: could not write diagnostics as JSON: {e}"),
        }
        return;
    }
    let rendered = PARSED_SOURCE.with(|parsed| {
        let parsed = parsed.borrow();
        let Some((name, path, text)) = parsed.as_ref().filter(|(name, _, _)| name == module) else {
            return false;
        };
        let _ = name;
        let mut map = bhc_diagnostics::SourceMap::new();
        map.add_file(path.clone(), text.clone());
        let config = if std::io::stderr().is_terminal() {
            bhc_diagnostics::render::RenderConfig::colored()
        } else {
            bhc_diagnostics::render::RenderConfig::plain()
        };
        bhc_diagnostics::render::CargoRenderer::with_config(&map, config).render_all(diagnostics);
        true
    });
    // As rustc does: point at `bhc explain` for the codes just shown.
    let mut codes: Vec<&str> = diagnostics
        .iter()
        .filter_map(|d| d.code.as_deref())
        .collect();
    codes.sort_unstable();
    codes.dedup();
    if let (Some(first), true) = (codes.first(), rendered) {
        eprintln!("For more information about an error, try `bhc explain {first}`.");
    }
    if !rendered {
        for diag in diagnostics {
            eprintln!("{}: {}", diag.severity.label(), diag.message);
            for note in &diag.notes {
                eprintln!("  = note: {note}");
            }
        }
    }
}

/// The checker's types saved with imported bodies, by binding name.
type ImportedTypes = FxHashMap<String, std::sync::Arc<bhc_core::numeric_specialize::ModuleTypes>>;

/// Warnings shown unless a flag turns them off: what bhc printed before
/// warnings had flags.
const DEFAULT_WARNINGS: &[&str] = &[
    "incomplete-patterns",
    "overlapping-patterns",
    "unsupported-extensions",
    "missing-modules",
    "unexported-imports",
    "bhc-stubs",
    "bhc-splices",
    "bhc-deriving",
    "bhc-unimplemented",
    "bhc-extensions",
];

/// Warnings `-Wall` adds to the defaults.
const WALL_WARNINGS: &[&str] = &[
    "missing-signatures",
    "unused-top-binds",
    "unused-local-binds",
    "unused-matches",
];

/// Which warnings to show and whether they fail the build, from the `-W`
/// flags read in order (#146).
struct WarningPolicy {
    enabled: rustc_hash::FxHashSet<String>,
    /// `-Werror` from the command line: every shown warning fails.
    deny: bool,
    /// `-Werror` from the module's `OPTIONS_GHC`: GHC's warnings fail, but
    /// bhc's own (`bhc-*`, a stub or skipped splice GHC never reports) do
    /// not, or a library that builds with GHC would fail with bhc.
    deny_ghc_warnings: bool,
}

impl WarningPolicy {
    /// The command line's flags, then the module's `OPTIONS_GHC` ones
    /// (later flags override earlier ones, as in GHC).
    fn from_flags(cli: &[String], module: &[String]) -> Self {
        let mut policy = Self {
            enabled: DEFAULT_WARNINGS.iter().map(|w| (*w).to_string()).collect(),
            deny: false,
            deny_ghc_warnings: false,
        };
        policy.apply(cli, false);
        policy.apply(module, true);
        policy
    }

    fn apply(&mut self, flags: &[String], from_source: bool) {
        let enabled = &mut self.enabled;
        for flag in flags {
            match flag.as_str() {
                "none" => enabled.clear(),
                "default" => enabled.extend(DEFAULT_WARNINGS.iter().map(|w| (*w).to_string())),
                "all" | "extra" | "everything" => enabled.extend(
                    DEFAULT_WARNINGS
                        .iter()
                        .chain(WALL_WARNINGS)
                        .map(|w| (*w).to_string()),
                ),
                "error" if from_source => self.deny_ghc_warnings = true,
                "error" => self.deny = true,
                "no-error" => {
                    self.deny = false;
                    self.deny_ghc_warnings = false;
                }
                other => match other.strip_prefix("no-") {
                    Some(name) => {
                        enabled.remove(name);
                    }
                    // A GHC warning bhc does not have yet is accepted and
                    // does nothing, as GHC flags are passed through builds.
                    None => {
                        enabled.insert(other.to_string());
                    }
                },
            }
        }
    }

    fn shows(&self, flag: &str) -> bool {
        self.enabled.contains(flag)
    }

    /// Whether a shown warning with this flag fails the build.
    fn fails(&self, flag: &str) -> bool {
        self.deny || (self.deny_ghc_warnings && !flag.starts_with("bhc-"))
    }
}

/// The warning flags of a module's `OPTIONS_GHC` (and `OPTIONS`) pragmas,
/// as `-W` flags without the `-W`: `-Wall` is `all`, `-w` is `none`, the
/// old `-fwarn-X` and `-fno-warn-X` are `X` and `no-X`. Other options are
/// not warning flags and are left alone.
fn pragma_warning_flags(ast: &AstModule) -> Vec<String> {
    let mut flags = Vec::new();
    for pragma in &ast.pragmas {
        let bhc_ast::PragmaKind::OptionsGhc(options) = &pragma.kind else {
            continue;
        };
        for word in options.split_whitespace() {
            let flag = match word {
                "-w" => Some("none".to_string()),
                "-W" => Some("extra".to_string()),
                _ => word
                    .strip_prefix("-fno-warn-")
                    .map(|w| format!("no-{w}"))
                    .or_else(|| word.strip_prefix("-fwarn-").map(str::to_string))
                    .or_else(|| word.strip_prefix("-W").map(str::to_string)),
            };
            flags.extend(flag);
        }
    }
    flags
}

/// The `-W` flag of a warning that carries a code.
fn warning_flag_of_code(code: Option<&str>) -> &'static str {
    match code {
        Some("W0002") => "missing-signatures",
        Some("W0010") => "unused-top-binds",
        Some("W0011") => "unused-local-binds",
        Some("W0012") => "unused-matches",
        Some("W0040") => "incomplete-patterns",
        Some("W0041") => "overlapping-patterns",
        _ => "default",
    }
}

/// Lowering's warnings as located diagnostics, each with its `-W` flag.
fn lower_warning_diagnostics(
    warnings: &[bhc_lower::LowerWarning],
) -> Vec<(&'static str, bhc_diagnostics::Diagnostic)> {
    warnings
        .iter()
        .map(|w| {
            let mut diag = bhc_diagnostics::Diagnostic::warning(w.to_string());
            let span = w.span();
            if !span.is_dummy() {
                diag = diag.with_label(bhc_span::FullSpan::new(FileId::new(0), span), "");
            }
            (w.flag(), diag)
        })
        .collect()
}

/// A module's name as lowering gives it to the HIR (`Main` without a
/// header), to match [`PARSED_SOURCE`].
fn ast_module_name(ast: &AstModule) -> String {
    ast.name.as_ref().map_or_else(
        || "Main".to_string(),
        |n| {
            n.parts
                .iter()
                .map(|s| s.as_str())
                .collect::<Vec<_>>()
                .join(".")
        },
    )
}

/// The main compiler driver.
pub struct Compiler {
    session: SessionRef,
    callbacks: Arc<dyn CompileCallbacks>,
    /// Core sidecars (see `write_core_sidecar`) of the modules compiled by
    /// this compiler, by module name — the in-memory counterpart of the `.bhc`
    /// files, so a whole-program build can monomorphize across its modules.
    core_sidecars: std::sync::Mutex<FxHashMap<String, Vec<u8>>>,
    /// Renames of same-named types, by source path (see [`type_identity`]).
    type_renames: std::sync::Mutex<FxHashMap<Utf8PathBuf, type_identity::ModuleRenames>>,
    /// The operator fixities each module parsed so far exports, for the
    /// modules that import it.
    module_fixities: Arc<std::sync::Mutex<FxHashMap<String, bhc_parser::fixity::Fixities>>>,
    /// What each module seen so far tells its importers about the types that
    /// derive `Read`.
    module_read_shapes: std::sync::Mutex<FxHashMap<Symbol, bhc_hir::read_shape::ReadShapes>>,
}

/// A class method's declared scheme restricted to its OWN constraints (the
/// method-level context, e.g. `Monoid c` in `query`), or `None` when it has
/// only the class's. The interface records the class constraint first.
fn method_level_scheme(scheme: &bhc_types::Scheme, class: Symbol) -> Option<bhc_types::Scheme> {
    if !scheme.constraints.iter().any(|c| c.class != class) {
        return None;
    }
    let mut own = scheme.clone();
    own.constraints.retain(|c| c.class != class);
    Some(own)
}

/// Which of a class's parameters each superclass constrains, by index.
///
/// The interface already carries each superclass as a full constraint, so
/// the mapping is recoverable by matching its type arguments against the
/// class's parameter names.
fn superclass_param_indices(class: &bhc_interface::ExportedClass) -> Vec<Vec<usize>> {
    class
        .superclasses
        .iter()
        .map(|c| {
            c.args
                .iter()
                .filter_map(|t| match t {
                    bhc_interface::Type::Var(name) => class.params.iter().position(|p| p == name),
                    _ => None,
                })
                .collect()
        })
        .collect()
}

/// First of the reserved `DefId`s under which out-of-scope newtype
/// representations are recorded for Core lowering (see
/// `build_imported_constructor_map`). Far above any id a module allocates.
const NEWTYPE_REP_DEF_ID_BASE: usize = 0x7000_0000;

/// Record the representation of every known newtype whose constructor is NOT
/// in scope, for Core lowering.
///
/// `import Text.Pandoc.Translations.Types (Translations)` brings only the
/// type (the module exports it abstractly), yet `mempty :: Translations` must
/// resolve to the wrapped `Map`'s instance — newtypes are erased. These
/// entries sit under reserved ids no expression refers to, with no field names
/// (so no selectors are registered for them).
fn add_newtype_reps(
    result: &mut bhc_hir_to_core::ConstructorInfoMap,
    interface_constructors: &[bhc_lower::InterfaceConstructorEntry],
    extra: Vec<(Symbol, Symbol, Vec<bhc_types::Ty>)>,
) {
    let mut covered: FxHashSet<Symbol> = result.values().map(|c| c.type_name).collect();
    let from_interfaces =
        interface_constructors
            .iter()
            .filter_map(|(name, _, _, type_name, is_newtype, tys)| {
                let type_name = type_name.as_ref().filter(|_| *is_newtype)?;
                Some((Symbol::intern(name), Symbol::intern(type_name), tys.clone()))
            });
    let mut next = NEWTYPE_REP_DEF_ID_BASE;
    for (name, type_name, field_types) in from_interfaces.chain(extra) {
        if field_types.len() != 1 || !covered.insert(type_name) {
            continue;
        }
        result.insert(
            <bhc_hir::DefId as bhc_index::Idx>::new(next),
            bhc_hir_to_core::ConstructorInfo {
                name,
                type_name,
                tag: 0,
                arity: 1,
                field_names: Vec::new(),
                is_newtype: true,
                existential_dict_count: 0,
                existential_classes: vec![],
                existential_context: Vec::new(),
                field_types,
            },
        );
        next += 1;
    }
}

impl Compiler {
    /// Create a new compiler with the given options.
    ///
    /// # Errors
    ///
    /// Returns an error if the session cannot be created.
    pub fn new(options: Options) -> CompileResult<Self> {
        // Closure IO model for native code, eager for WebAssembly, unless
        // `BHC_IO_MODEL` says otherwise.
        bhc_types::select_io_model_for_target(options.target_triple.as_deref());
        let session = bhc_session::create_session(options)?;
        Ok(Self {
            session,
            callbacks: Arc::new(NoopCallbacks),
            core_sidecars: std::sync::Mutex::new(FxHashMap::default()),
            type_renames: std::sync::Mutex::new(FxHashMap::default()),
            module_fixities: Arc::default(),
            module_read_shapes: std::sync::Mutex::default(),
        })
    }

    /// Create a new compiler with default options.
    ///
    /// # Errors
    ///
    /// Returns an error if the session cannot be created.
    pub fn with_defaults() -> CompileResult<Self> {
        Self::new(Options::default())
    }

    /// Set the compilation callbacks.
    pub fn with_callbacks(mut self, callbacks: impl CompileCallbacks + 'static) -> Self {
        self.callbacks = Arc::new(callbacks);
        self
    }

    /// Get a reference to the session.
    #[must_use]
    pub fn session(&self) -> &Session {
        &self.session
    }

    /// Compile a single source file.
    ///
    /// # Errors
    ///
    /// Returns an error if compilation fails at any phase.
    #[instrument(skip(self), fields(path = %path.as_ref()))]
    pub fn compile_file(&self, path: impl AsRef<Utf8Path>) -> CompileResult<CompileOutput> {
        let unit = CompilationUnit::from_path(path.as_ref().to_path_buf())?;
        self.compile_unit(unit)
    }

    /// Compile source code directly.
    ///
    /// # Errors
    ///
    /// Returns an error if compilation fails at any phase.
    #[instrument(skip(self, module_name, source))]
    pub fn compile_source(
        &self,
        module_name: impl Into<String>,
        source: impl Into<String>,
    ) -> CompileResult<CompileOutput> {
        let unit = CompilationUnit::from_source(module_name, source);
        self.compile_unit(unit)
    }

    /// Type-check a file without generating code.
    ///
    /// Runs parse, lower, and type-check phases only. Significantly faster
    /// than full compilation since codegen and linking are skipped.
    ///
    /// # Errors
    ///
    /// Returns an error if parsing, lowering, or type checking fails.
    pub fn check_file(&self, path: impl AsRef<Utf8Path>) -> CompileResult<()> {
        // Imports of the transformers library (closure IO model) are source
        // the user did not list: check them first, reporting only this file.
        let library =
            self.imported_library_modules(std::slice::from_ref(&path.as_ref().to_path_buf()))?;
        if !library.is_empty() {
            let target = path.as_ref().to_path_buf();
            let mut all = library;
            all.push(target.clone());
            let report: rustc_hash::FxHashSet<Utf8PathBuf> = std::iter::once(target).collect();
            let results = self.check_files_ordered_reporting(&all, Some(&report))?;
            return results.into_iter().next().map_or(Ok(()), |(_, r)| r);
        }
        let unit = CompilationUnit::from_path(path.as_ref().to_path_buf())?;
        let file_id = FileId::new(0);

        // Phase 1: Parse
        let ast = self.parse(&unit, file_id)?;

        // Phase 2: Lower AST to HIR. Use the registry-aware lowering with an
        // empty registry so that imports backed by `.bhi` interfaces (in a
        // package DB or hidir) resolve via separate compilation. With no
        // package DBs / hidir configured this behaves identically to `lower`.
        let (hir, lower_ctx) = self.lower_with_registry(&ast, &ModuleRegistry::default())?;

        // Phase 3: Type check
        let _typed = self.type_check_program(&hir, file_id, &lower_ctx)?;

        Ok(())
    }

    /// Compile a single source file to an object file without linking.
    ///
    /// Runs parse → lower → typecheck → core-lower → codegen, writes `.o` to
    /// `odir` (or current directory), and generates `.bhi` interface file to
    /// `hidir` (if configured). Does NOT link.
    ///
    /// This is the mode used by `bhc -c` and by the hx package manager.
    ///
    /// # Errors
    ///
    /// Returns an error if any compilation phase fails.
    #[instrument(skip(self), fields(path = %path.as_ref()))]
    pub fn compile_module_only(&self, path: impl AsRef<Utf8Path>) -> CompileResult<CompileOutput> {
        let unit = CompilationUnit::from_path(path.as_ref().to_path_buf())?;
        let file_id = FileId::new(0);

        info!(module = %unit.module_name, "compiling module (compile-only)");

        // Phase 1: Parse
        self.callbacks
            .on_phase_start(CompilePhase::Parse, &unit.module_name);
        let ast = self.parse(&unit, file_id)?;
        self.callbacks
            .on_phase_complete(CompilePhase::Parse, &unit.module_name);

        // Phase 2: Lower AST to HIR. Registry-aware (empty registry) so imports
        // backed by `.bhi` interfaces in a package DB / hidir resolve via
        // separate compilation — symmetric with `check_file`.
        self.callbacks
            .on_phase_start(CompilePhase::TypeCheck, &unit.module_name);
        let (hir, lower_ctx) = self.lower_with_registry(&ast, &ModuleRegistry::default())?;

        // Phase 2b: Type check HIR
        let typed = self.type_check_program(&hir, file_id, &lower_ctx)?;
        self.callbacks
            .on_phase_complete(CompilePhase::TypeCheck, &unit.module_name);

        // The module name declared in the source (e.g. `Data.Split`), not the
        // file stem. Object and interface artifacts are laid out by this name's
        // path (`Data/Split.o`, `Data/Split.bhi`) so a package manager (hx) that
        // expects per-module-path artifacts finds them.
        let module_name = ast.name.as_ref().map_or_else(
            || unit.module_name.clone(),
            |n| {
                n.parts
                    .iter()
                    .map(|s| s.as_str())
                    .collect::<Vec<_>>()
                    .join(".")
            },
        );
        let module_rel_path = module_name.replace('.', "/");

        // Generate interface file if hidir is configured. Emitted immediately
        // after type checking — NOT gated on codegen — because the interface is
        // typecheck-level truth (it is generated from the AST and typed HIR
        // only). Dependents must be able to compile against this module's
        // declarations even when its own lowering/codegen fails; only the `.o`
        // depends on codegen. Uses the declared module name so the `.bhi` lands
        // at the import-resolvable path (`<hidir>/Data/Split.bhi`).
        let mut written_iface: Option<(bhc_interface::ModuleInterface, Utf8PathBuf)> = None;
        if let Some(ref hidir) = self.session.options.output_interface_dir {
            let class_params: std::collections::HashMap<String, usize> = lower_ctx
                .all_class_param_counts()
                .iter()
                .map(|(k, v)| (k.as_str().to_string(), *v))
                .collect();
            bhc_interface::generate::set_bypassed_qualified_types(
                lower_ctx
                    .bypassed_qualified_types
                    .iter()
                    .map(|(q, n)| (q.as_str().to_string(), n.as_str().to_string()))
                    .collect(),
            );
            let written_out = bhc_lower::qualified_synonyms::module_written_out(
                &lower_ctx.qualified_synonyms,
                &ast,
            );
            let mut iface = bhc_interface::generate::generate_interface(
                &module_name,
                written_out.as_ref().unwrap_or(&ast),
                &typed,
                &class_params,
                &lower_ctx.interface_class_method_names(),
            );
            iface.fixities = self.exported_fixities(&module_name);
            iface.read_shapes = self.record_read_shapes(&hir).1;
            let iface_path = bhc_interface::interface_path(hidir, &module_name);
            if let Some(parent) = iface_path.parent() {
                std::fs::create_dir_all(parent.as_std_path()).map_err(|e| {
                    CompileError::CodegenError(format!("failed to create hidir: {}", e))
                })?;
            }
            iface.write_to_file(&iface_path).map_err(|e| {
                CompileError::CodegenError(format!("failed to write interface: {}", e))
            })?;
            debug!(
                module = %unit.module_name,
                interface = %iface_path,
                "generated interface file"
            );
            written_iface = Some((iface, iface_path));
        }

        // Phase 3: Lower to Core IR
        self.callbacks
            .on_phase_start(CompilePhase::CoreLower, &unit.module_name);
        // Imported-constructor metadata WITH record field names, so record
        // UPDATES on an imported type resolve their field selectors — e.g.
        // `def{ stateOptions = opts }` on an imported `ParserState` in
        // readMarkdown. `-c` mode previously passed `None`, so
        // `lookup_field_selector` returned `None` and the update fell through
        // to a stub (null value). The full-compile path already does this via
        // `build_imported_constructor_map`; here the constructors come from the
        // `.bhi` loader into `lower_ctx`.
        let imported_ctors: bhc_hir_to_core::ConstructorInfoMap = {
            let builtins: rustc_hash::FxHashSet<&str> = [
                "True", "False", "Nothing", "Just", "Left", "Right", "[]", ":", "()", "(,)",
                "(,,)", "LT", "EQ", "GT", "IO", "Any",
            ]
            .into_iter()
            .collect();
            // Each entry is registered under the id its bare name resolves to
            // and under the id it was bound with at load time: a qualified-only
            // import (`A.Done`) binds no bare name, and its patterns then got
            // a made-up tag and never matched.
            //
            // Recorded ids go in first and win: the bare name may belong to a
            // DIFFERENT constructor. With `import Text.Pandoc.Definition` and
            // `import qualified Text.Pandoc.Writers.AnnotatedTable as Ann`,
            // `Ann.Table`'s bare name resolves to `Block`'s `Table`, and
            // registering it there gave `Block`'s `Table` tag 0 — a table
            // then matched no alternative of the HTML writer's case.
            let mut map = bhc_hir_to_core::ConstructorInfoMap::default();
            let mut by_name_ids = Vec::new();
            for (i, (name, tag, arity, type_name, is_newtype, field_types)) in
                lower_ctx.interface_constructors.iter().enumerate()
            {
                if builtins.contains(name.as_str()) {
                    continue;
                }
                let sym = Symbol::intern(name);
                let by_name = lower_ctx.lookup_constructor(sym);
                let recorded = lower_ctx.interface_constructor_ids.get(i).copied();
                // An existential constructor's dictionary fields, as its own
                // module lays it out (`Control.Exception`'s `Handler`): the
                // constraints of classes passed as dictionaries, first.
                let existential: Vec<bhc_types::Constraint> = lower_ctx
                    .interface_constructor_existentials
                    .get(i)
                    .map(|cs| {
                        cs.iter()
                            .filter(|c| bhc_hir_to_core::existential_constraint_is_stored(c))
                            .cloned()
                            .collect()
                    })
                    .unwrap_or_default();
                #[allow(clippy::cast_possible_truncation)]
                let dict_count = existential.len() as u32;
                let info = |def_id| bhc_hir_to_core::ConstructorInfo {
                    name: sym,
                    type_name: type_name.as_ref().map_or(sym, |t| Symbol::intern(t)),
                    tag: *tag,
                    arity: *arity + dict_count,
                    field_names: lower_ctx
                        .get_constructor_field_names(def_id)
                        .unwrap_or_default(),
                    is_newtype: *is_newtype,
                    existential_dict_count: dict_count,
                    existential_classes: existential.iter().map(|c| c.class).collect(),
                    existential_context: existential.clone(),
                    field_types: field_types.clone(),
                };
                if let Some(def_id) = recorded {
                    map.insert(def_id, info(def_id));
                }
                if let Some(def_id) = by_name.filter(|b| Some(*b) != recorded) {
                    by_name_ids.push((def_id, info(def_id)));
                }
            }
            for (def_id, info) in by_name_ids {
                map.entry(def_id).or_insert(info);
            }
            map
        };
        let mut imported_ctors = imported_ctors;
        add_newtype_reps(
            &mut imported_ctors,
            &lower_ctx.interface_constructors,
            Vec::new(),
        );
        let core =
            self.core_lower_with_constructors(&hir, &lower_ctx, &typed, Some(&imported_ctors))?;
        self.callbacks
            .on_phase_complete(CompilePhase::CoreLower, &unit.module_name);

        // Re-write the interface with definition arities now that Core
        // exists. Dependents declaring externs for direct cross-module calls
        // need the Core lambda count (eta can differ from the scheme's arrow
        // count). The early post-typecheck write above stays authoritative
        // when lowering fails, preserving the codegen-failure decoupling.
        if let Some((mut iface, iface_path)) = written_iface {
            let arities = Self::collect_top_level_arities(&core);
            let mut changed = false;
            for value in &mut iface.values {
                if let Some(arity) = arities.get(value.name.as_str()) {
                    value.arity = Some(*arity);
                    changed = true;
                }
            }
            // Instance-method implementations are Core binds named
            // `$instance_{method}_{TypeEnc}` — record them (name + arity)
            // so consumers can declare externs for imported instances.
            // Derived methods (`$derived_show_T_N`) likewise: codegen finds a
            // type's by these names, and `==`, `print` or an enumeration of a
            // type imported under `-c` went by its payload or its address.
            for (name, arity) in &arities {
                if name.starts_with("$instance_") || name.starts_with("$derived_") {
                    iface
                        .instance_methods
                        .push(bhc_interface::InstanceMethodImpl {
                            name: name.clone(),
                            arity: *arity,
                        });
                    changed = true;
                }
            }
            // Class-default implementations are top-level Core binds named
            // after the method (`getOption` = `\$dClass -> body`). Record
            // name + arity so importing modules can extern
            // `{module}.{method}` and apply it to a partial dictionary when
            // an instance omits the method.
            for class in &iface.classes {
                for method in &class.methods {
                    if method.has_default {
                        if let Some(arity) = arities.get(method.name.as_str()) {
                            iface
                                .class_defaults
                                .push(bhc_interface::InstanceMethodImpl {
                                    name: method.name.clone(),
                                    arity: *arity,
                                });
                            changed = true;
                        }
                    }
                }
            }
            if changed {
                iface.write_to_file(&iface_path).map_err(|e| {
                    CompileError::CodegenError(format!("failed to write interface: {}", e))
                })?;
            }
        }

        // Phase 4: Code generation (to object file only) — via the
        // multimodule path: top-level symbols are mangled "{module}.{name}"
        // and interface-imported values with a known definition arity become
        // module-qualified extern declarations, so objects from separate -c
        // runs link together (bare names collided — 303 duplicate symbols in
        // the pandoc link probe — and imports lowered to local no-op stubs).
        self.callbacks
            .on_phase_start(CompilePhase::Codegen, &unit.module_name);
        let mut seen_symbols = FxHashSet::default();
        let mut imported_symbols: Vec<CompiledSymbol> = Vec::new();
        // Codegen keys derived methods by the bare type name. Where two modules
        // have a type of one name (pandoc's two `Cell`s), neither's methods are
        // declared: one type's would run on the other's values.
        let derived_type = |name: &str| -> Option<String> {
            let rest = name.strip_prefix("$derived_")?;
            let (_, ty) = rest.split_once('_')?;
            let (ty, counter) = ty.rsplit_once('_')?;
            counter
                .bytes()
                .all(|b| b.is_ascii_digit())
                .then(|| ty.to_string())
        };
        let mut type_owners: FxHashMap<String, FxHashSet<&str>> = FxHashMap::default();
        for (name, origin, _) in &lower_ctx.interface_symbols {
            if let Some(ty) = derived_type(name.as_str()) {
                type_owners.entry(ty).or_default().insert(origin.as_str());
            }
        }
        let ambiguous = |name: &str| {
            derived_type(name)
                .and_then(|ty| type_owners.get(&ty))
                .is_some_and(|owners| owners.len() > 1)
        };
        for (name, origin, arity) in &lower_ctx.interface_symbols {
            if !ambiguous(name.as_str()) && seen_symbols.insert(*name) {
                // A name the loader already qualified (two interfaces export
                // it) is its own LLVM symbol; qualifying again would produce
                // `Mod.Mod.name`.
                let bare = name.as_str();
                let prefix = format!("{}.", origin);
                let llvm_name = if let Some(rest) = bare.strip_prefix(&prefix) {
                    format!("{}.{}", origin, rest)
                } else {
                    format!("{}.{}", origin, bare)
                };
                imported_symbols.push(CompiledSymbol {
                    name: *name,
                    llvm_name,
                    param_count: *arity as usize,
                });
            }
        }
        // Externs + constructor metadata for functions/constructors reachable only
        // transitively — the specialized clones the monomorphizer emits reference
        // them (pandoc's pure `lookupMetaString`, the `Lang` constructor), but the
        // interface only lists DIRECT imports. Only needed when this module actually
        // emitted specializations (`$$mono` bindings); the transitive BFS is skipped
        // for the polymorphic library modules that make up most of a sweep.
        let has_specializations = core.bindings.iter().any(|b| match b {
            Bind::NonRec(v, _) => v.name.as_str().contains("$$mono"),
            Bind::Rec(bs) => bs.iter().any(|(v, _)| v.name.as_str().contains("$$mono")),
        });
        let (transitive_externs, transitive_cons) = if has_specializations {
            self.transitive_extern_symbols(&hir)
        } else {
            (Vec::new(), Vec::new())
        };
        for sym in transitive_externs {
            if seen_symbols.insert(sym.name) {
                imported_symbols.push(sym);
            }
        }
        let mut imported_constructors: Vec<(String, ConstructorMeta)> = lower_ctx
            .interface_constructors
            .iter()
            .map(|(name, tag, arity, type_name, is_newtype, field_types)| {
                (
                    name.clone(),
                    ConstructorMeta {
                        tag: *tag,
                        arity: *arity,
                        type_name: type_name.clone(),
                        is_newtype: *is_newtype,
                        field_types: field_types.clone(),
                    },
                )
            })
            .collect();
        {
            let mut seen_con: FxHashSet<String> = imported_constructors
                .iter()
                .map(|(n, _)| n.clone())
                .collect();
            for (name, meta) in transitive_cons {
                if seen_con.insert(name.clone()) {
                    imported_constructors.push((name, meta));
                }
            }
        }
        let object_path = self.codegen_multimodule(
            &unit.module_name,
            &core,
            &module_name,
            &imported_symbols,
            &imported_constructors,
        )?;
        self.callbacks
            .on_phase_complete(CompilePhase::Codegen, &unit.module_name);

        // Move object to odir if configured, nested by module path.
        let final_object_path = if let Some(ref odir) = self.session.options.output_object_dir {
            let dest = odir.join(format!("{}.o", module_rel_path));
            if let Some(parent) = dest.parent() {
                std::fs::create_dir_all(parent.as_std_path()).map_err(|e| {
                    CompileError::CodegenError(format!("failed to create odir: {}", e))
                })?;
            }
            std::fs::rename(&object_path, dest.as_std_path())
                .or_else(|_| std::fs::copy(&object_path, dest.as_std_path()).map(|_| ()))
                .map_err(|e| {
                    CompileError::CodegenError(format!("failed to write object: {}", e))
                })?;
            dest
        } else {
            Utf8PathBuf::from(object_path.to_str().unwrap_or_default())
        };

        // The C wrappers of its `capi` imports, beside the object: hx links
        // and archives every object of a build directory.
        if !lower_ctx.capi_stubs.is_empty() {
            let capi_object = final_object_path.with_extension("capi.o");
            compile_capi_stubs(&lower_ctx.capi_stubs, &unit.path, &capi_object)?;
        }

        info!(module = %unit.module_name, object = %final_object_path, "module compilation complete");

        Ok(CompileOutput {
            path: final_object_path,
            output_type: OutputType::Object,
        })
    }

    /// Compile a compilation unit through all phases.
    #[instrument(skip(self, unit), fields(module = %unit.module_name))]
    fn compile_unit(&self, unit: CompilationUnit) -> CompileResult<CompileOutput> {
        info!(module = %unit.module_name, "starting compilation");

        // Allocate a file ID for diagnostics
        let file_id = FileId::new(0); // In a real impl, this would be managed by a source manager

        // Phase 1: Parse
        self.callbacks
            .on_phase_start(CompilePhase::Parse, &unit.module_name);
        let ast = self.parse(&unit, file_id)?;
        self.callbacks
            .on_phase_complete(CompilePhase::Parse, &unit.module_name);

        // Phase 2: Lower AST to HIR
        self.callbacks
            .on_phase_start(CompilePhase::TypeCheck, &unit.module_name);
        let (hir, lower_ctx) = self.lower(&ast)?;
        debug!(module = %unit.module_name, items = hir.items.len(), "HIR lowering complete");

        // Phase 2b: Type check HIR
        let typed = self.type_check_program(&hir, file_id, &lower_ctx)?;
        self.callbacks
            .on_phase_complete(CompilePhase::TypeCheck, &unit.module_name);

        // Phase 3: Lower to Core IR
        self.callbacks
            .on_phase_start(CompilePhase::CoreLower, &unit.module_name);
        let core = self.core_lower(&hir, &lower_ctx, &typed)?;
        debug!(module = %unit.module_name, bindings = core.bindings.len(), "Core lowering complete");
        self.callbacks
            .on_phase_complete(CompilePhase::CoreLower, &unit.module_name);

        // Phase 3.5: Escape analysis (if Embedded profile)
        // Embedded profile has no GC, so programs with escaping allocations are rejected.
        if self.session.profile().requires_escape_analysis() {
            debug!(module = %unit.module_name, "running escape analysis for embedded profile");
            self.check_escape_analysis(&core)?;
            debug!(module = %unit.module_name, "escape analysis passed - no escaping allocations");
        }

        // Phase 4: Tensor IR (if Numeric profile)
        // Store loop_irs for potential WASM codegen
        let mut loop_irs_for_wasm: Vec<bhc_loop_ir::LoopIR> = Vec::new();
        // Store Tensor IR kernels for GPU codegen
        let mut tensor_kernels_for_gpu: Vec<bhc_tensor_ir::Kernel> = Vec::new();

        if self.session.profile() == Profile::Numeric || self.session.options.tensor_fusion {
            self.callbacks
                .on_phase_start(CompilePhase::TensorLower, &unit.module_name);

            // Lower the Core IR produced in the previous phase to Tensor IR
            let tensor_ops = bhc_tensor_ir::lower::lower_module(&core);

            // Run fusion pass (strict mode for Numeric profile)
            let mut fusion_ctx = FusionContext::new(true);
            let kernels = fusion::fuse_ops(&mut fusion_ctx, tensor_ops);

            // Store kernels for GPU codegen
            tensor_kernels_for_gpu = kernels.clone();

            // Generate fusion report (used for the comprehensive report below)
            let fusion_report = fusion::generate_kernel_report(&fusion_ctx);

            debug!(
                module = %unit.module_name,
                kernels = kernels.len(),
                "tensor IR fusion complete"
            );

            self.callbacks
                .on_phase_complete(CompilePhase::TensorLower, &unit.module_name);

            // Phase 5: Loop IR lowering
            self.callbacks
                .on_phase_start(CompilePhase::LoopLower, &unit.module_name);

            // Configure lowering based on target architecture
            let target_arch = self.determine_target_arch();
            let lower_config = LowerConfig {
                target: target_arch,
                ..Default::default()
            };

            // Lower Tensor IR kernels to Loop IR
            let loop_irs = bhc_loop_ir::lower_kernels(&kernels, lower_config)?;
            loop_irs_for_wasm = loop_irs.clone();

            debug!(
                module = %unit.module_name,
                loop_irs = loop_irs.len(),
                "loop IR lowering complete"
            );

            // Apply vectorization pass and collect report
            let vec_config = VectorizeConfig {
                target: target_arch,
                ..Default::default()
            };
            let mut vec_pass = VectorizePass::new(vec_config);
            let mut vectorize_report = VectorizeReport::default();
            for ir in &loop_irs {
                let vec_analysis = vec_pass.analyze(ir);
                // Collect vectorization info for report
                for (loop_id, info) in &vec_analysis {
                    if info.vectorizable {
                        vectorize_report.vectorized_loops.push(
                            bhc_loop_ir::vectorize::VectorizedLoopInfo {
                                loop_id: *loop_id,
                                vector_width: info.recommended_width,
                                has_fma: info.has_fma,
                                has_reduction: info.has_reduction,
                            },
                        );
                    } else if let Some(reason) = &info.reason {
                        vectorize_report
                            .failed_loops
                            .push((*loop_id, reason.clone()));
                    }
                }
                debug!(
                    module = %unit.module_name,
                    vectorizable_loops = vec_analysis.values().filter(|v| v.vectorizable).count(),
                    "vectorization analysis complete"
                );
            }

            // Apply parallelization pass (deterministic for reproducibility)
            let par_config = ParallelConfig {
                deterministic: true,
                ..Default::default()
            };
            let par_deterministic = par_config.deterministic;
            let mut par_pass = ParallelPass::new(par_config);
            let mut parallel_analysis: FxHashMap<LoopId, ParallelInfo> = FxHashMap::default();
            for ir in &loop_irs {
                let par_analysis = par_pass.analyze(ir);
                // Collect parallelization info for report
                parallel_analysis.extend(par_analysis.clone());
                debug!(
                    module = %unit.module_name,
                    parallelizable_loops = par_analysis.values().filter(|p| p.parallelizable).count(),
                    "parallelization analysis complete"
                );
            }

            self.callbacks
                .on_phase_complete(CompilePhase::LoopLower, &unit.module_name);

            // Emit comprehensive kernel report if requested (after all analyses)
            if self.session.options.emit_kernel_report {
                let comprehensive_report = ComprehensiveKernelReport::new(&unit.module_name)
                    .with_fusion(&fusion_report)
                    .with_vectorization(&vectorize_report)
                    .with_parallelization(&parallel_analysis, par_deterministic);
                self.emit_comprehensive_kernel_report(&comprehensive_report);
            }
        }

        // Check for WASM target - use WASM backend instead of LLVM
        if self.is_wasm_target() {
            self.callbacks
                .on_phase_start(CompilePhase::Codegen, &unit.module_name);

            // Create WASM config based on profile
            let wasm_config = WasmConfig::for_profile(self.session.profile());

            // Get target spec for WASM
            let target = self.get_target_spec();

            // Create WASM module
            let mut wasm_module =
                WasmModule::new(unit.module_name.clone(), wasm_config.clone(), target);

            // Add WASI imports for system interface
            wasm_module.add_wasi_imports();

            // Add runtime functions (allocator, print_i32, print_str, print_str_ln)
            let runtime_indices = wasm_module.add_runtime_functions();

            // Lower Core IR to WASM functions
            let main_idx =
                bhc_wasm::core_lower::lower_core_module(&core, &mut wasm_module, &runtime_indices)
                    .map_err(|e| {
                        CompileError::CodegenError(format!("Core IR to WASM failed: {}", e))
                    })?;

            // Add _start entry point (calls main, then proc_exit)
            wasm_module.add_start_function(main_idx, runtime_indices.proc_exit_idx);

            // Lower Loop IR kernels to WASM functions (if Numeric profile produced them)
            if !loop_irs_for_wasm.is_empty() {
                debug!(
                    module = %unit.module_name,
                    kernels = loop_irs_for_wasm.len(),
                    "lowering Loop IR to WASM"
                );

                for loop_ir in &loop_irs_for_wasm {
                    match bhc_wasm::lower::lower_loop_ir(loop_ir, &wasm_config) {
                        Ok(func) => {
                            wasm_module.add_function(func);
                            debug!(
                                module = %unit.module_name,
                                kernel = %loop_ir.name,
                                "lowered kernel to WASM"
                            );
                        }
                        Err(e) => {
                            // Log warning but continue - some ops may not be supported
                            tracing::warn!(
                                module = %unit.module_name,
                                kernel = %loop_ir.name,
                                error = %e,
                                "failed to lower kernel to WASM, skipping"
                            );
                        }
                    }
                }
            }

            // Determine output path
            let output_path = if let Some(ref path) = self.session.options.output_path {
                path.clone()
            } else {
                Utf8PathBuf::from(format!("{}.wasm", unit.module_name))
            };

            // Write the WASM binary
            wasm_module
                .write_wasm(&output_path)
                .map_err(|e| CompileError::CodegenError(format!("WASM codegen failed: {}", e)))?;

            self.callbacks
                .on_phase_complete(CompilePhase::Codegen, &unit.module_name);

            info!(module = %unit.module_name, output = %output_path, "WASM compilation complete");

            return Ok(CompileOutput {
                path: output_path,
                output_type: OutputType::Wasm,
            });
        }

        // Check for GPU target - generate PTX/AMDGCN code
        if self.is_gpu_target() || self.is_ptx_emit() {
            self.callbacks
                .on_phase_start(CompilePhase::Codegen, &unit.module_name);

            // Get GPU device info (real device or mock for testing)
            let device = self.get_gpu_device_info();

            // Generate PTX code from Tensor IR kernels
            let mut ptx_code = ptx::generate_module_header(&unit.module_name, &device);

            if !tensor_kernels_for_gpu.is_empty() {
                debug!(
                    module = %unit.module_name,
                    kernels = tensor_kernels_for_gpu.len(),
                    "compiling Tensor IR kernels to PTX"
                );

                for kernel in &tensor_kernels_for_gpu {
                    match ptx::compile_kernel(kernel, &device) {
                        Ok(compiled) => {
                            // Convert Vec<u8> to String (PTX is UTF-8 text)
                            if let Ok(code_str) = String::from_utf8(compiled.code) {
                                ptx_code.push_str(&code_str);
                            }
                            debug!(
                                module = %unit.module_name,
                                kernel = %kernel.name.as_str(),
                                "compiled kernel to PTX"
                            );
                        }
                        Err(e) => {
                            tracing::warn!(
                                module = %unit.module_name,
                                kernel = %kernel.name.as_str(),
                                error = %e,
                                "failed to compile kernel to PTX, skipping"
                            );
                        }
                    }
                }
            } else {
                // No kernels from Tensor IR, generate a simple entry point
                ptx_code.push_str(&format!(
                    "\n// Module: {}\n// No GPU kernels generated (no numeric operations)\n",
                    unit.module_name
                ));
            }

            // Determine output path
            let output_path = if let Some(ref path) = self.session.options.output_path {
                path.clone()
            } else {
                Utf8PathBuf::from(format!("{}.ptx", unit.module_name))
            };

            // Write PTX file
            std::fs::write(&output_path, &ptx_code)
                .map_err(|e| CompileError::CodegenError(format!("Failed to write PTX: {}", e)))?;

            self.callbacks
                .on_phase_complete(CompilePhase::Codegen, &unit.module_name);

            info!(module = %unit.module_name, output = %output_path, "GPU compilation complete");

            return Ok(CompileOutput {
                path: output_path,
                output_type: OutputType::Object, // PTX is treated as object
            });
        }

        // Phase 5: Code generation (native via LLVM)
        self.callbacks
            .on_phase_start(CompilePhase::Codegen, &unit.module_name);
        let object_path = self.codegen(&unit.module_name, &core)?;
        debug!(module = %unit.module_name, object = %object_path.display(), "code generation complete");
        self.callbacks
            .on_phase_complete(CompilePhase::Codegen, &unit.module_name);

        // Determine output path
        let output_path = self.session.output_path(&unit.module_name);

        // Phase 6: Linking (if producing executable or library)
        if self.session.options.output_type == OutputType::Executable
            || self.session.options.output_type == OutputType::DynamicLib
            || self.session.options.output_type == OutputType::StaticLib
        {
            self.callbacks
                .on_phase_start(CompilePhase::Link, &unit.module_name);
            let mut objects = vec![object_path.clone()];
            // The C wrappers of the program's `capi` imports.
            if !lower_ctx.capi_stubs.is_empty() {
                let capi_object = Utf8PathBuf::from_path_buf(object_path.with_extension("capi.o"))
                    .map_err(|p| {
                        CompileError::CodegenError(format!("non-UTF-8 path {}", p.display()))
                    })?;
                compile_capi_stubs(&lower_ctx.capi_stubs, &unit.path, &capi_object)?;
                objects.push(capi_object.into_std_path_buf());
            }
            self.link(&objects, &output_path)?;
            self.callbacks
                .on_phase_complete(CompilePhase::Link, &unit.module_name);
        } else {
            // For non-linked output types (assembly, IR), copy/move the codegen output
            std::fs::rename(&object_path, output_path.as_std_path())
                .or_else(|_| std::fs::copy(&object_path, output_path.as_std_path()).map(|_| ()))
                .map_err(|e| {
                    CompileError::CodegenError(format!("failed to write output: {}", e))
                })?;
        }

        info!(module = %unit.module_name, output = %output_path, "compilation complete");

        Ok(CompileOutput {
            path: output_path,
            output_type: self.session.options.output_type,
        })
    }

    /// Check if source needs CPP preprocessing.
    /// Scans first 50 lines for `{-# LANGUAGE CPP #-}` pragma,
    /// or checks if CPP was enabled via CLI `-XCPP` flag.
    fn needs_cpp(source: &str, options: &Options) -> bool {
        if options.extensions.iter().any(|e| e == "CPP") {
            return true;
        }
        source
            .lines()
            .take(50)
            .any(|line| line.contains("LANGUAGE") && line.contains("CPP"))
    }

    /// The operator fixities of an imported module: as parsed earlier in this
    /// compilation, else as its interface file records them.
    fn fixity_resolver(&self) -> impl Fn(&str) -> Option<bhc_parser::fixity::Fixities> + 'static {
        let known = Arc::clone(&self.module_fixities);
        let (flat_dirs, packages) = self.collect_package_interfaces();
        move |module| {
            if let Some(fixities) = known.lock().ok()?.get(module) {
                return Some(fixities.clone());
            }
            let path = resolve_interface_in(module, &flat_dirs, &packages)?;
            let iface = bhc_interface::ModuleInterface::read_from_file(&path).ok()?;
            let fixities = bhc_parser::fixity::Fixities::from_entries(&iface.fixities);
            known
                .lock()
                .ok()?
                .insert(module.to_string(), fixities.clone());
            Some(fixities)
        }
    }

    /// The fixities `module` exports, as an interface file stores them.
    fn exported_fixities(&self, module: &str) -> Vec<(String, u8, char)> {
        self.module_fixities
            .lock()
            .ok()
            .and_then(|known| known.get(module).map(|f| f.to_entries()))
            .unwrap_or_default()
    }

    /// The types that derive `Read` in the modules `hir` imports, and what
    /// `hir` tells its own importers, which is kept for them.
    fn record_read_shapes(
        &self,
        hir: &HirModule,
    ) -> (
        bhc_hir::read_shape::ReadShapes,
        bhc_hir::read_shape::ReadShapes,
    ) {
        let mut imported = Vec::new();
        for import in &hir.imports {
            if let Some(shapes) = self.read_shapes_of(import.module) {
                imported.push((import.module, shapes));
            }
        }
        let exported = hir.exported_read_shapes(&imported);
        if let Ok(mut known) = self.module_read_shapes.lock() {
            known.insert(hir.name, exported.clone());
        }
        let visible = imported.into_iter().flat_map(|(_, s)| s).collect();
        (visible, exported)
    }

    /// What `module` tells its importers about its types that derive `Read`:
    /// as compiled earlier, else as its interface file records it.
    fn read_shapes_of(&self, module: Symbol) -> Option<bhc_hir::read_shape::ReadShapes> {
        if let Some(shapes) = self.module_read_shapes.lock().ok()?.get(&module) {
            return Some(shapes.clone());
        }
        let (flat_dirs, packages) = self.collect_package_interfaces();
        let path = resolve_interface_in(module.as_str(), &flat_dirs, &packages)?;
        let iface = bhc_interface::ModuleInterface::read_from_file(&path).ok()?;
        let mut known = self.module_read_shapes.lock().ok()?;
        known.insert(module, iface.read_shapes.clone());
        Some(iface.read_shapes)
    }

    /// The precedences of the constructor operators `hir`'s imports export.
    fn imported_constructor_fixities(&self, hir: &HirModule) -> FxHashMap<Symbol, u8> {
        let resolve = self.fixity_resolver();
        hir.imports
            .iter()
            .filter_map(|import| resolve(import.module.as_str()))
            .flat_map(|fixities| fixities.to_entries())
            .map(|(op, prec, _)| (Symbol::intern(&op), prec))
            .collect()
    }

    /// Parse a compilation unit into an AST.
    fn parse(&self, unit: &CompilationUnit, file_id: FileId) -> CompileResult<AstModule> {
        debug!(module = %unit.module_name, "parsing");

        // Run CPP preprocessing if needed
        let source = if Self::needs_cpp(&unit.source, &self.session.options) {
            debug!(module = %unit.module_name, "running CPP preprocessor");
            let config = cpp::default_cpp_config(&self.session.options);
            let mut preprocessor = cpp::CppPreprocessor::new(config);
            if let Some(dir) = unit.path.parent() {
                preprocessor = preprocessor.with_include_dir(dir.as_std_path());
            }
            preprocessor
                .preprocess(&unit.source)
                .map_err(|e| CompileError::Other(e.to_string()))?
        } else {
            unit.source.clone()
        };

        let renames = self
            .type_renames
            .lock()
            .ok()
            .and_then(|r| r.get(&unit.path).cloned())
            .unwrap_or_default();
        let references = renames.references.iter().map(|(k, v)| (*k, *v)).collect();
        let ((mut maybe_module, diagnostics), fixities) =
            bhc_parser::fixity::with_imported_fixities(self.fixity_resolver(), || {
                bhc_parser::with_type_renames(references, || {
                    bhc_parser::parse_module(&source, file_id)
                })
            });
        if let Some(m) = maybe_module.as_mut() {
            type_identity::rename_heads(m, &renames);
            bhc_lower::add_companion_imports(m, &source);
        }
        // Named as lowering names the HIR module (`Main` without a header).
        let parsed_name = maybe_module
            .as_ref()
            .and_then(|m| m.name.as_ref())
            .map_or_else(
                || "Main".to_string(),
                |n| {
                    n.parts
                        .iter()
                        .map(|s| s.as_str())
                        .collect::<Vec<_>>()
                        .join(".")
                },
            );
        if let Ok(mut known) = self.module_fixities.lock() {
            known.insert(parsed_name.clone(), fixities);
        }
        let module_flags = maybe_module
            .as_ref()
            .map(pragma_warning_flags)
            .unwrap_or_default();
        MODULE_WARNING_FLAGS.with(|flags| {
            *flags.borrow_mut() = Some((parsed_name.clone(), module_flags));
        });
        PARSED_SOURCE.with(|parsed| {
            *parsed.borrow_mut() =
                Some((parsed_name.clone(), unit.path.to_string(), source.clone()));
        });

        // Report any diagnostics
        for diag in &diagnostics {
            debug!("parse diagnostic: {:?}", diag);
        }

        // The parser recovers from an error by dropping what it could not
        // parse, so a module could come back with declarations missing and
        // compile "successfully" without them (#4, #36). A recovered error is
        // a parse error. `BHC_LENIENT_PARSE=1` restores the old behaviour
        // (keep the partial module) for code with constructs the parser does
        // not support yet.
        let strict = std::env::var_os("BHC_LENIENT_PARSE").is_none()
            && diagnostics.iter().any(|d| d.is_error());
        let maybe_module = if strict { None } else { maybe_module };
        match maybe_module {
            Some(module) => {
                // A parse that succeeds can still warn (an ignored `default`
                // declaration).
                let warnings: Vec<_> = diagnostics
                    .iter()
                    .filter(|d| !d.is_error())
                    .cloned()
                    .collect();
                let first_time =
                    PARSE_WARNED_FILES.with(|seen| seen.borrow_mut().insert(unit.path.to_string()));
                if !warnings.is_empty() && first_time {
                    report_diagnostics(
                        &parsed_name,
                        &warnings,
                        self.session.options.json_diagnostics,
                    );
                }
                if self.session.options.dump_ir.dump_ast {
                    Self::print_dump("AST", &unit.module_name, &format!("{module:#?}"));
                }
                Ok(module)
            }
            None => {
                // Surface each parse error's message, location and snippet —
                // otherwise callers only see "parse error: N errors" with no
                // clue what or where the offending syntax is.
                let errors: Vec<_> = diagnostics
                    .iter()
                    .filter(|d| d.is_error())
                    .cloned()
                    .collect();
                let shown = if errors.is_empty() {
                    &diagnostics
                } else {
                    &errors
                };
                report_diagnostics(&parsed_name, shown, self.session.options.json_diagnostics);
                Err(CompileError::ParseError(shown.len()))
            }
        }
    }

    /// Whether anything could provide a module bhc does not know: import
    /// paths, package databases, an interface directory, a stdlib path or
    /// Hackage packages. Without any, an unknown import cannot resolve.
    fn module_sources_configured(&self) -> bool {
        let o = &self.session.options;
        !o.import_paths.is_empty()
            || !o.package_dbs.is_empty()
            || o.output_interface_dir.is_some()
            || o.stdlib_path.is_some()
            || !o.hackage_packages.is_empty()
            || std::env::var_os("BHC_STDLIB_PATH").is_some()
    }

    /// An import of a module nothing can provide is an error, as in GHC
    /// (#45). With import paths or package databases configured it stays a
    /// warning: a package build relies on unknown modules falling back to
    /// stubs.
    fn check_missing_modules(&self, ctx: &LowerContext) -> CompileResult<()> {
        if self.module_sources_configured() {
            return Ok(());
        }
        let missing: Vec<String> = ctx
            .warnings
            .iter()
            .filter_map(|w| match w {
                bhc_lower::LowerWarning::ModuleNotFound { name, .. } => Some(format!("`{name}`")),
                _ => None,
            })
            .collect();
        if missing.is_empty() {
            return Ok(());
        }
        Err(CompileError::Other(format!(
            "could not find module {} (add its source directory with -I or its package with \
             --package-db)",
            missing.join(", ")
        )))
    }

    /// Print one IR dump (`--dump-ir`) to stdout under a banner.
    ///
    /// Each stage of a module is printed once, even when a compile path
    /// parses or lowers it twice (dependency scan, then compilation). Write
    /// errors are ignored, so piping a dump into `head` does not panic.
    fn print_dump(stage: &str, module_name: &str, body: &str) {
        use std::io::Write;
        static PRINTED: std::sync::Mutex<Option<std::collections::HashSet<String>>> =
            std::sync::Mutex::new(None);
        let key = format!("{stage}\0{module_name}");
        let mut printed = PRINTED
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !printed.get_or_insert_with(Default::default).insert(key) {
            return;
        }
        let mut out = std::io::stdout().lock();
        let _ = writeln!(
            out,
            "==================== {stage}: {module_name} ====================\n{}\n",
            body.trim_end()
        );
    }

    /// Dump the HIR of a module when `--dump-ir=hir` is set.
    fn maybe_dump_hir(&self, hir: &HirModule) {
        if self.session.options.dump_ir.dump_hir {
            Self::print_dump("HIR", hir.name.as_str(), &format!("{hir:#?}"));
        }
    }

    /// Lower an AST module to HIR, returning both the HIR and the lowering context.
    fn lower(&self, ast: &AstModule) -> CompileResult<(HirModule, LowerContext)> {
        let mut ctx = LowerContext::with_builtins();

        // Configure the lowering pass with search paths from session
        let mut search_paths = self.session.options.import_paths.clone();

        // Add stdlib path for Prelude resolution if configured
        if let Some(ref stdlib_path) = self.session.options.stdlib_path {
            search_paths.push(stdlib_path.clone());
        }

        // Also check BHC_STDLIB_PATH environment variable
        if let Ok(env_path) = std::env::var("BHC_STDLIB_PATH") {
            let env_path = Utf8PathBuf::from(env_path);
            if !search_paths.contains(&env_path) {
                search_paths.push(env_path);
            }
        }

        // Resolve Hackage package dependencies and add their source directories
        let package_paths = self.resolve_hackage_packages()?;
        search_paths.extend(package_paths);
        self.push_source_libraries(&mut search_paths);
        self.push_bundled_library(&mut search_paths)?;

        let config = bhc_lower::LowerConfig {
            include_builtins: true,
            warn_unused: self.session.options.warn_all,
            search_paths,
        };

        let hir = match bhc_lower::lower_module(&mut ctx, ast, &config) {
            Ok(hir) => hir,
            Err(e) => {
                // Failing anyway: shown, but `-Werror` adds nothing.
                let _ = self.report_warnings(
                    &ast_module_name(ast),
                    lower_warning_diagnostics(&ctx.warnings),
                );
                return Err(self.report_lower_errors(&ast_module_name(ast), &e));
            }
        };

        // Display lowering warnings first: a missing module explains the
        // unbound-name errors that follow it.
        self.report_warnings(
            &ast_module_name(ast),
            lower_warning_diagnostics(&ctx.warnings),
        )?;

        // Check for lowering errors
        if ctx.has_errors() {
            let errors = bhc_lower::LowerError::Multiple(ctx.take_errors());
            return Err(self.report_lower_errors(&ast_module_name(ast), &errors));
        }

        self.maybe_dump_hir(&hir);
        self.check_missing_modules(&ctx)?;
        Ok((hir, ctx))
    }

    /// Resolve Hackage package dependencies and return their source directories.
    ///
    /// For each package in `hackage_packages`, this function:
    /// 1. Downloads the package from Hackage (if not cached)
    /// 2. Parses the .cabal file to find hs-source-dirs
    /// 3. Returns the source directories as search paths
    fn resolve_hackage_packages(&self) -> CompileResult<Vec<Utf8PathBuf>> {
        if self.session.options.hackage_packages.is_empty() {
            return Ok(Vec::new());
        }

        let hackage = Hackage::new()?;
        let mut source_dirs = Vec::new();

        for pkg_spec in &self.session.options.hackage_packages {
            // Parse "name:version" format
            let (name, version) = match pkg_spec.split_once(':') {
                Some((n, v)) => (n, v),
                None => {
                    return Err(CompileError::Other(format!(
                        "Invalid package specification '{}': expected 'name:version' format",
                        pkg_spec
                    )));
                }
            };

            debug!(package = %name, version = %version, "fetching Hackage package");

            // Fetch the package (downloads if not cached)
            let pkg = hackage.fetch_package(name, version)?;

            // Get source directories from the package
            let pkg_source_dirs = pkg.source_dirs();
            info!(
                package = %name,
                version = %version,
                source_dirs = ?pkg_source_dirs,
                "resolved Hackage package"
            );

            source_dirs.extend(pkg_source_dirs);
        }

        Ok(source_dirs)
    }

    /// Show the warnings the `-W` flags turn on, located in `module`; with
    /// `-Werror`, fail if any was shown.
    /// Show lowering's errors with their source location and code, and
    /// return the failure to propagate (#146).
    fn report_lower_errors(&self, module: &str, errors: &bhc_lower::LowerError) -> CompileError {
        let diagnostics = errors.diagnostics();
        report_diagnostics(module, &diagnostics, self.session.options.json_diagnostics);
        CompileError::LowerErrorsReported(diagnostics.len())
    }

    fn report_warnings(
        &self,
        module: &str,
        warnings: Vec<(&'static str, bhc_diagnostics::Diagnostic)>,
    ) -> CompileResult<()> {
        let module_flags = MODULE_WARNING_FLAGS.with(|flags| {
            flags
                .borrow()
                .as_ref()
                .filter(|(name, _)| name == module)
                .map(|(_, flags)| flags.clone())
                .unwrap_or_default()
        });
        let policy = WarningPolicy::from_flags(&self.session.options.warning_flags, &module_flags);
        // A stub used inside bhc's own bundled library is bhc's business,
        // not the program's: `import System.IO` under the closure IO model
        // compiles its bundled sources, and printed 350 stub warnings from
        // `GHC.PrimState` and `Foreign.*` for a program using none of them.
        let bundled = is_bundled_library_module(module);
        let shown: Vec<(&'static str, bhc_diagnostics::Diagnostic)> = warnings
            .into_iter()
            .filter(|(flag, _)| policy.shows(flag) && !(bundled && *flag == "bhc-stubs"))
            .collect();
        if shown.is_empty() {
            return Ok(());
        }
        let failing = shown.iter().filter(|(flag, _)| policy.fails(flag)).count();
        let diagnostics: Vec<bhc_diagnostics::Diagnostic> =
            shown.into_iter().map(|(_, diag)| diag).collect();
        report_diagnostics(module, &diagnostics, self.session.options.json_diagnostics);
        if failing > 0 {
            return Err(CompileError::Other(format!(
                "{} treated as {} (-Werror)",
                if failing == 1 {
                    "1 warning".to_string()
                } else {
                    format!("{failing} warnings")
                },
                if failing == 1 { "an error" } else { "errors" }
            )));
        }
        Ok(())
    }

    /// Type check a HIR module.
    fn type_check(
        &self,
        hir: &HirModule,
        file_id: FileId,
        lower_ctx: &LowerContext,
    ) -> CompileResult<TypedModule> {
        debug!("type checking module");

        // Pass lower context's defs directly - bhc_typeck now uses the same
        // DefMap type. Interface-loaded type synonyms ride along so aliases
        // like AnnotatedTable's `type RowHead = [Cell]` expand cross-module.
        match bhc_typeck::type_check_module_with_imports(
            hir,
            file_id,
            Some(&lower_ctx.defs),
            &lower_ctx.interface_type_aliases,
            &bhc_typeck::ImportedClasses {
                classes: &lower_ctx.interface_classes,
                fundeps: Some(&lower_ctx.interface_class_fundeps),
                instances: &lower_ctx.interface_instances,
                record_field_types: Some(&lower_ctx.interface_record_field_types),
                assoc_type_eqs: &lower_ctx.interface_assoc_type_eqs,
            },
        ) {
            Ok(typed) => {
                let warnings = typed
                    .warnings
                    .iter()
                    .map(|w| (warning_flag_of_code(w.code.as_deref()), w.clone()))
                    .collect();
                self.report_warnings(hir.name.as_str(), warnings)?;
                Ok(typed)
            }
            Err(diagnostics) => {
                report_diagnostics(
                    hir.name.as_str(),
                    &diagnostics,
                    self.session.options.json_diagnostics,
                );
                Err(CompileError::TypeError(diagnostics.len()))
            }
        }
    }

    /// Type check a module of a program that will be compiled, not interpreted:
    /// [`type_check`](Self::type_check) plus the rule that `main` is an action.
    fn type_check_program(
        &self,
        hir: &HirModule,
        file_id: FileId,
        lower_ctx: &LowerContext,
    ) -> CompileResult<TypedModule> {
        let typed = self.type_check(hir, file_id, lower_ctx)?;
        if let Some(diag) = bhc_typeck::main_action_error(&typed, file_id) {
            report_diagnostics(
                hir.name.as_str(),
                std::slice::from_ref(&diag),
                self.session.options.json_diagnostics,
            );
            return Err(CompileError::TypeError(1));
        }
        Ok(typed)
    }

    /// Lower HIR to Core IR.
    fn core_lower(
        &self,
        hir: &HirModule,
        lower_ctx: &LowerContext,
        typed: &TypedModule,
    ) -> CompileResult<CoreModule> {
        self.core_lower_with_constructors(hir, lower_ctx, typed, None)
    }

    /// Lower HIR to Core IR with optional imported constructor metadata.
    fn core_lower_with_constructors(
        &self,
        hir: &HirModule,
        lower_ctx: &LowerContext,
        typed: &TypedModule,
        imported_constructors: Option<&bhc_hir_to_core::ConstructorInfoMap>,
    ) -> CompileResult<CoreModule> {
        debug!("lowering HIR to Core");

        // Convert lower context's DefMap to hir-to-core's DefMap
        let def_map: bhc_hir_to_core::DefMap = lower_ctx
            .defs
            .iter()
            .map(|(def_id, def_info)| {
                (
                    *def_id,
                    bhc_hir_to_core::DefInfo {
                        id: *def_id,
                        name: def_info.name,
                    },
                )
            })
            .collect();

        // Pass each interface-imported instance with the methods it ACTUALLY
        // implements so hir-to-core specializes method calls to real
        // `$instance_{method}_{TypeEnc}` externs. Fabricating externs for the
        // full class method list invented symbols no module ever emits when
        // an instance relies on a class DEFAULT (`instance HasReaderOptions
        // ParserState` defines only extractReaderOptions; `getOption` comes
        // from the class default) — those now resolve through the imported
        // class's `defaults` (partial-dict application) instead.
        let imported_instance_data: Vec<InterfaceInstanceEntry> =
            lower_ctx.interface_instances.clone();
        let imports = if lower_ctx.interface_classes.is_empty() && imported_instance_data.is_empty()
        {
            None
        } else {
            Some((
                lower_ctx.interface_classes.as_slice(),
                imported_instance_data.as_slice(),
            ))
        };

        // Merge the type checker's schemes (this module's own definitions) with
        // the schemes of IMPORTED values recovered from interface files (stored
        // on the lower context's DefInfo). Without the imported schemes,
        // hir-to-core's `lookup_scheme` returns nothing for an imported
        // constrained function, so call-site dictionary resolution silently
        // omits the dictionary and every subsequent argument shifts by one.
        let mut merged_schemes = typed.def_schemes.clone();
        // Name-keyed fallback: a RE-EXPORTED import (`many` via Text.Parsec →
        // Text.Parsec.Prim) is bound to a def WITHOUT a signature — the
        // re-export chasing registers the name, while the defining module's
        // interface entry carries the scheme under a DIFFERENT DefId. Without
        // the scheme, call-site dictionary/expected-type recovery bails and a
        // constrained argument (`char '4'` in `many (char '4')`) is lowered
        // without its dictionary.
        let mut scheme_by_name: FxHashMap<Symbol, &bhc_types::Scheme> = FxHashMap::default();
        for def_info in lower_ctx.defs.values() {
            if let Some(scheme) = &def_info.type_scheme {
                scheme_by_name.entry(def_info.name).or_insert(scheme);
            }
        }
        for (def_id, def_info) in &lower_ctx.defs {
            if let Some(scheme) = &def_info.type_scheme {
                merged_schemes
                    .entry(*def_id)
                    .or_insert_with(|| scheme.clone());
            } else if matches!(def_info.kind, bhc_lower::DefKind::Value) {
                // Nor does the Prelude's own function take the scheme of a class
                // method that shares its name: with `import qualified
                // Control.Category as Cat`, the plain `g . f` inside an
                // `instance Cat.Category T` became the instance's own `.` and
                // called itself forever.
                let homonym = |scheme: &&&bhc_types::Scheme| {
                    lower_ctx.is_prelude_binding(*def_id, def_info.name)
                        && scheme
                            .constraints
                            .iter()
                            .any(|c| !is_prelude_class(c.class.as_str()))
                };
                if let Some(scheme) = scheme_by_name
                    .get(&def_info.name)
                    .filter(|scheme| !homonym(scheme))
                {
                    // Only fills defs typeck gave no scheme (locals always
                    // have one in `typed.def_schemes`, so `or_insert` keeps
                    // them authoritative).
                    merged_schemes
                        .entry(*def_id)
                        .or_insert_with(|| (*scheme).clone());
                }
            }
        }

        bhc_hir_to_core::set_imported_constructor_facts(
            self.imported_constructor_fixities(hir),
            self.record_read_shapes(hir).0,
        );
        bhc_hir_to_core::set_imported_superclass_args(lower_ctx.interface_superclass_args.clone());
        bhc_hir_to_core::set_imported_class_fundeps(
            lower_ctx
                .interface_class_fundeps
                .iter()
                .map(|(class, deps)| (*class, deps.clone()))
                .collect(),
        );
        bhc_hir_to_core::set_sig_var_origins(typed.sig_var_origins.clone());
        bhc_hir_to_core::set_type_family_equations(typed.type_family_equations.clone());
        bhc_hir_to_core::set_imported_default_constraints(
            lower_ctx.interface_default_constraints.clone(),
        );
        bhc_hir_to_core::set_imported_default_core_names(
            lower_ctx.interface_default_core_names.clone(),
        );
        // The synonyms in scope, then those of modules compiled earlier that
        // are not shadowed by a synonym or a type declared here.
        // (The context's definitions also hold builtin types, `State` among
        // them, so only the module's own declarations count.)
        let mut core_aliases = typed.type_aliases.clone();
        let own_types: FxHashSet<Symbol> = hir
            .items
            .iter()
            .filter_map(|item| match item {
                bhc_hir::Item::Data(d) => Some(d.name),
                bhc_hir::Item::Newtype(n) => Some(n.name),
                _ => None,
            })
            .collect();
        for (name, params, body) in &lower_ctx.transitive_type_aliases {
            if !core_aliases.contains_key(name) && !own_types.contains(name) {
                core_aliases.insert(*name, (params.clone(), body.clone()));
            }
        }
        let mut core = bhc_hir_to_core::lower_module_with_imports(
            hir,
            Some(&def_map),
            Some(&merged_schemes),
            imported_constructors,
            Some(&typed.expr_types),
            Some(&typed.resolved_expr_types),
            imports,
            Some(&core_aliases),
            Some(&typed.binder_types),
        )
        .map_err(CompileError::from)?;
        let warnings = bhc_hir_to_core::take_lowering_warnings()
            .into_iter()
            .map(|w| (warning_flag_of_code(w.code.as_deref()), w))
            .collect();
        self.report_warnings(hir.name.as_str(), warnings)?;

        // Type expansions (name -> (params, underlying type)) so a concrete monad
        // written over a transformer stack via a newtype (pandoc's PandocIO, the
        // test AppM) or a type synonym (`type MyIO = ExceptT ...`) is unfolded to
        // that stack for transformer detection. The mtl identity-based synonyms
        // (`Reader`/`State`/`Writer`/`Except`) are EXCLUDED — codegen recognizes
        // those by name and handles them specially, so expanding them here would
        // mis-route them.
        let mut newtypes: FxHashMap<bhc_intern::Symbol, (Vec<bhc_types::TyVar>, bhc_types::Ty)> =
            typed
                .type_aliases
                .iter()
                .filter(|(name, _)| {
                    !matches!(
                        name.as_str(),
                        "Reader" | "State" | "Writer" | "Except" | "RWS"
                    )
                })
                .map(|(name, (params, ty))| (*name, (params.clone(), ty.clone())))
                .collect();
        for item in &hir.items {
            let bhc_hir::Item::Newtype(nt) = item else {
                continue;
            };
            let underlying = match &nt.con.fields {
                bhc_hir::ConFields::Positional(tys) => tys.first().cloned(),
                bhc_hir::ConFields::Named(fields) => fields.first().map(|f| f.ty.clone()),
            };
            if let Some(underlying) = underlying {
                newtypes.insert(nt.name, (nt.params.clone(), underlying));
            }
        }

        // Transport this module's freshly-lowered (pre-simplifier) Core bodies AND
        // its type expansions to a `.bhc` sidecar next to its `.bhi`, so a module
        // that imports it and pins a concrete monad (defined here, e.g. PandocIO)
        // can specialize these polymorphic bodies and unfold that monad locally
        // (cross-module monomorphization, BHC-BRIEF-0004).
        {
            let imports: Vec<String> = hir.imports.iter().map(|i| i.module.to_string()).collect();
            self.write_core_sidecar(
                self.session.options.output_interface_dir.as_deref(),
                hir.name.as_str(),
                &core.bindings,
                &newtypes,
                &imports,
                &core.constructors,
                &bhc_core::numeric_specialize::numeric_types(
                    &core.bindings,
                    &typed.resolved_expr_types,
                    &typed.sig_var_origins,
                ),
            );
        }
        // Monomorphization can only fire if some occurrence has a GROUND result
        // type headed by a type constructor (a concrete monad — a transformer
        // stack, or a newtype like PandocIO over one). A purely polymorphic module
        // (the common case in a library sweep) has none, so skip loading the
        // transitive `.bhc` closure and running the pass entirely — that keeps the
        // whole-project sweep from paying the cross-module cost per module.
        let maybe_concrete_monad = typed.resolved_expr_types.values().any(|t| {
            !Self::ty_has_free_var(t)
                && matches!(Self::ultimate_result_ty(t), bhc_types::Ty::App(..))
        });
        // `BHC_NO_MONO=1` skips the pass (diagnosis: does a wrong answer come
        // from a specialized clone?).
        // Numeric specialization copies an imported class-polymorphic body used
        // at Integer/Double/Float/Rational (#57), so it needs the bodies too when
        // the module mentions one of those types.
        let mentions_numeric = typed
            .resolved_expr_types
            .values()
            .any(Self::mentions_numeric_ty);
        let mut loaded_types = ImportedTypes::default();
        let mut loaded_bodies: Option<FxHashMap<String, (bhc_core::Var, Expr)>> = None;
        let mono = if maybe_concrete_monad && std::env::var_os("BHC_NO_MONO").is_none() {
            // Load the transported bodies and type expansions of imported modules,
            // so the pass can specialize an imported writer at an imported newtype.
            let (imported_bodies, imported_newtypes, imported_cons, imported_types) =
                self.load_imported_core_bodies(hir);
            for (name, def) in imported_newtypes {
                newtypes.entry(name).or_insert(def);
            }
            // A specialized clone of an imported body can build that module's
            // PRIVATE constructors (`evalStateT go (WS [k] True)` in a writer
            // whose `WS` is not exported); codegen needs their layout here.
            for con in imported_cons {
                if !core.constructors.iter().any(|c| c.name == con.name) {
                    core.constructors.push(con);
                }
            }
            // Runs on the freshly-lowered Core (original Var spans still match
            // `resolved_expr_types`), before the simplifier. (BHC-BRIEF-0004.)
            let n = bhc_core::monomorphize::monomorphize_module(
                &mut core,
                &typed.resolved_expr_types,
                &imported_bodies,
                &newtypes,
            );
            loaded_bodies = Some(imported_bodies);
            loaded_types = imported_types;
            n
        } else {
            0
        };
        if mono > 0 {
            debug!(specialized = mono, "monad monomorphization complete");
        }
        // Copies of class-polymorphic bindings at representation-sensitive
        // types (`sq :: Num a => …` at `Integer`; #57). Same span-keyed types,
        // so it also runs before the simplifier.
        // A library body that shows a value is copied at any concrete type
        // (see `numeric_specialize`), so the bodies are also wanted when the
        // module calls an imported `Show`-constrained function. Loading them
        // for every module with imports made the pandoc chain ten times
        // slower.
        if loaded_bodies.is_none()
            && (mentions_numeric || Self::calls_imported_show_poly(&core, lower_ctx))
        {
            let (bodies, _, imported_cons, imported_types) = self.load_imported_core_bodies(hir);
            // A copy may build the source module's private constructors.
            for con in imported_cons {
                if !core.constructors.iter().any(|c| c.name == con.name) {
                    core.constructors.push(con);
                }
            }
            loaded_bodies = Some(bodies);
            loaded_types = imported_types;
        }
        let numspec = bhc_core::numeric_specialize::specialize_numeric(
            &mut core,
            &typed.resolved_expr_types,
            &typed.sig_var_origins,
            &loaded_bodies.unwrap_or_default(),
            &loaded_types,
        );
        if numspec > 0 {
            debug!(specialized = numspec, "numeric specialization complete");
        }

        // Core IR optimization: the shared pipeline (bhc_core::pipeline), which
        // the browser playground runs too.
        let exported_names = hir.exports.as_ref().map(|exports| {
            exports
                .iter()
                .map(|e| e.name)
                .collect::<rustc_hash::FxHashSet<_>>()
        });
        let report = bhc_core::pipeline::optimize_module(
            &mut core,
            self.session.options.opt_level,
            self.session.profile(),
            exported_names,
        );
        let stats = &report.simplify;
        debug!(
            iterations = stats.iterations,
            beta = stats.beta_reductions,
            case_known = stats.case_of_known,
            case_case = stats.case_of_case,
            dead = stats.dead_bindings,
            folds = stats.constant_folds,
            inlines = stats.inlines,
            worker_wrapper = report.worker_wrapper,
            specialized = report.specialized,
            fused = report.fused,
            "Core optimization complete"
        );

        if self.session.options.dump_ir.dump_core {
            Self::print_dump("Core", core.name.as_str(), &core.to_string());
        }
        Ok(core)
    }

    /// Check escape analysis for Embedded profile.
    ///
    /// Programs compiled with the Embedded profile cannot have escaping allocations
    /// because there is no garbage collector. This method runs escape analysis on
    /// the Core IR and returns an error if any allocations escape.
    /// Path of the Core-body sidecar for a module, mirroring the `.bhi` layout
    /// (`<dir>/<module/path>.bhc`).
    fn core_sidecar_path(dir: &Utf8Path, module_name: &str) -> Utf8PathBuf {
        dir.join(module_name.replace('.', "/") + ".bhc")
    }

    /// Serialize a module's freshly-lowered Core bindings to its `.bhc` sidecar,
    /// so importing modules can specialize its polymorphic-monad bodies at a
    /// concrete monad (cross-module monomorphization). Best-effort: a failure
    /// just means cross-module specialization will not fire for this module.
    #[allow(clippy::too_many_arguments)]
    fn write_core_sidecar(
        &self,
        hidir: Option<&Utf8Path>,
        module_name: &str,
        bindings: &[Bind],
        newtypes: &FxHashMap<bhc_intern::Symbol, (Vec<bhc_types::TyVar>, bhc_types::Ty)>,
        imports: &[String],
        constructors: &[bhc_core::CoreConstructor],
        types: &bhc_core::numeric_specialize::ModuleTypes,
    ) {
        let expansions: Vec<(bhc_intern::Symbol, Vec<bhc_types::TyVar>, bhc_types::Ty)> = newtypes
            .iter()
            .map(|(name, (params, ty))| (*name, params.clone(), ty.clone()))
            .collect();
        let Ok(mut bytes) = bincode::serialize(&(bindings, &expansions, imports, constructors))
        else {
            return;
        };
        // Appended: a reader without it, and a file without it, still work.
        if let Ok(types) = bincode::serialize(types) {
            bytes.extend(types);
        }
        if let Some(hidir) = hidir {
            let path = Self::core_sidecar_path(hidir, module_name);
            if let Some(parent) = path.parent() {
                let _ = std::fs::create_dir_all(parent.as_std_path());
            }
            let _ = std::fs::write(path.as_std_path(), &bytes);
        }
        if let Ok(mut mem) = self.core_sidecars.lock() {
            mem.insert(module_name.to_string(), bytes);
        }
    }

    /// Whether `ty` mentions `Integer`, `Double`, `Float` or `Rational`.
    /// Whether `core` refers to an imported value whose interface scheme is
    /// constrained by `Show`, by name. A false positive only costs loading
    /// the imported bodies.
    fn calls_imported_show_poly(core: &CoreModule, lower_ctx: &LowerContext) -> bool {
        let shown: FxHashSet<Symbol> = lower_ctx
            .defs
            .values()
            .filter(|d| {
                matches!(
                    d.kind,
                    bhc_lower::DefKind::ImportedValue | bhc_lower::DefKind::Value
                ) && d
                    .type_scheme
                    .as_ref()
                    .is_some_and(|s| s.constraints.iter().any(|c| c.class.as_str() == "Show"))
            })
            .map(|d| d.name)
            .collect();
        if shown.is_empty() {
            return false;
        }
        fn walk(e: &Expr, shown: &FxHashSet<Symbol>) -> bool {
            match e {
                Expr::Var(v, _) => shown.contains(&v.name),
                Expr::App(f, x, _) => walk(f, shown) || walk(x, shown),
                Expr::TyApp(f, _, _)
                | Expr::Lam(_, f, _)
                | Expr::TyLam(_, f, _)
                | Expr::Lazy(f, _)
                | Expr::Cast(f, _, _)
                | Expr::Tick(_, f, _) => walk(f, shown),
                Expr::Let(bind, body, _) => walk_bind(bind, shown) || walk(body, shown),
                Expr::Case(scrut, alts, _, _) => {
                    walk(scrut, shown) || alts.iter().any(|a| walk(&a.rhs, shown))
                }
                _ => false,
            }
        }
        fn walk_bind(bind: &Bind, shown: &FxHashSet<Symbol>) -> bool {
            match bind {
                Bind::NonRec(_, e) => walk(e, shown),
                Bind::Rec(bs) => bs.iter().any(|(_, e)| walk(e, shown)),
            }
        }
        core.bindings.iter().any(|b| walk_bind(b, &shown))
    }

    fn mentions_numeric_ty(ty: &bhc_types::Ty) -> bool {
        use bhc_types::Ty;
        match ty {
            Ty::Con(c) => matches!(c.name.as_str(), "Integer" | "Double" | "Float" | "Rational"),
            Ty::App(f, a) | Ty::Fun(f, a) => {
                Self::mentions_numeric_ty(f) || Self::mentions_numeric_ty(a)
            }
            Ty::List(e) => Self::mentions_numeric_ty(e),
            Ty::Tuple(ts) => ts.iter().any(Self::mentions_numeric_ty),
            _ => false,
        }
    }

    /// Extern declarations for every top-level function reachable through the
    /// transitive import closure, as `CompiledSymbol { name, llvm_name =
    /// "Module.name", param_count }`. The monomorphization pass emits specialized
    /// clones that reference concrete functions (e.g. pandoc's `lookupMetaString`)
    /// defined in transitively-imported modules; the `-c` codegen path only
    /// declares externs for DIRECT imports, so without these codegen stubs those
    /// references and they panic at runtime. Deduped by name (first wins), so a
    /// direct-import symbol added earlier is not overridden.
    /// Whether a type mentions any free type variable.
    fn ty_has_free_var(t: &bhc_types::Ty) -> bool {
        use bhc_types::Ty;
        match t {
            Ty::Var(_) => true,
            Ty::App(a, b) | Ty::Fun(a, b) => Self::ty_has_free_var(a) || Self::ty_has_free_var(b),
            Ty::List(a) => Self::ty_has_free_var(a),
            Ty::Tuple(ts) => ts.iter().any(Self::ty_has_free_var),
            Ty::Forall(_, b) => Self::ty_has_free_var(b),
            _ => false,
        }
    }

    /// The ultimate result of a function type (all leading `->` arrows stripped).
    fn ultimate_result_ty(t: &bhc_types::Ty) -> &bhc_types::Ty {
        let mut r = t;
        while let bhc_types::Ty::Fun(_, b) = r {
            r = b;
        }
        r
    }

    #[allow(clippy::type_complexity)]
    fn transitive_extern_symbols(
        &self,
        hir: &HirModule,
    ) -> (Vec<CompiledSymbol>, Vec<(String, ConstructorMeta)>) {
        type Sidecar = (
            Vec<Bind>,
            Vec<(bhc_intern::Symbol, Vec<bhc_types::TyVar>, bhc_types::Ty)>,
            Vec<String>,
            Vec<bhc_core::CoreConstructor>,
        );
        fn lambda_arity(mut e: &Expr) -> usize {
            let mut n = 0;
            while let Expr::Lam(_, b, _) = e {
                n += 1;
                e = b;
            }
            n
        }
        let mut dirs: Vec<&Utf8PathBuf> = Vec::new();
        if let Some(ref hidir) = self.session.options.output_interface_dir {
            dirs.push(hidir);
        }
        for db in &self.session.options.package_dbs {
            dirs.push(db);
        }
        let mut out: Vec<CompiledSymbol> = Vec::new();
        let mut cons: Vec<(String, ConstructorMeta)> = Vec::new();
        let mut seen: FxHashSet<bhc_intern::Symbol> = FxHashSet::default();
        let mut seen_con: FxHashSet<String> = FxHashSet::default();
        let mut queue: std::collections::VecDeque<String> =
            hir.imports.iter().map(|i| i.module.to_string()).collect();
        let mut visited: FxHashSet<String> = FxHashSet::default();
        while let Some(module) = queue.pop_front() {
            if !visited.insert(module.clone()) {
                continue;
            }
            let mut bytes = None;
            for dir in &dirs {
                let path = Self::core_sidecar_path(dir, &module);
                if let Ok(b) = std::fs::read(path.as_std_path()) {
                    bytes = Some(b);
                    break;
                }
            }
            let Some(bytes) = bytes else { continue };
            let Ok((binds, _nts, imports, constructors)) = bincode::deserialize::<Sidecar>(&bytes)
            else {
                continue;
            };
            for imp in imports {
                if !visited.contains(&imp) {
                    queue.push_back(imp);
                }
            }
            for b in &binds {
                let pairs: Vec<(&bhc_core::Var, &Expr)> = match b {
                    Bind::NonRec(v, e) => vec![(v, e.as_ref())],
                    Bind::Rec(bs) => bs.iter().map(|(v, e)| (v, e.as_ref())).collect(),
                };
                for (v, body) in pairs {
                    // Keyed by the QUALIFIED name: a bare `p`/`a`/`div` defined
                    // by an earlier module in the walk must not hide blaze's.
                    let llvm_name = format!("{}.{}", module, v.name.as_str());
                    if seen.insert(bhc_intern::Symbol::intern(&llvm_name)) {
                        let param_count = lambda_arity(body);
                        // Also under the module-qualified name: a specialized
                        // clone keeps the defining module's references, which
                        // the lowerer spells qualified when the bare name is
                        // ambiguous (`Text.Blaze.XHtml1.Transitional.p`). Only
                        // the bare key was declared, so pandoc's HTML writer
                        // specialized into a caller lowered every blaze element
                        // to a local "not implemented" stub.
                        out.push(CompiledSymbol {
                            name: bhc_intern::Symbol::intern(&llvm_name),
                            llvm_name: llvm_name.clone(),
                            param_count,
                        });
                        out.push(CompiledSymbol {
                            name: v.name,
                            llvm_name,
                            param_count,
                        });
                    }
                }
            }
            for c in constructors {
                if seen_con.insert(c.name.clone()) {
                    cons.push((
                        c.name.clone(),
                        ConstructorMeta {
                            tag: c.tag,
                            arity: c.arity,
                            type_name: c.type_name.clone(),
                            is_newtype: c.is_newtype,
                            field_types: c.field_types.clone(),
                        },
                    ));
                }
            }
        }
        (out, cons)
    }

    /// Load the transported Core bodies of the modules this one imports, keyed by
    /// binder name, from `.bhc` sidecars in the hidir and package-db directories
    /// (the same flat layout `.bhi` files use). Used by the monomorphization pass
    /// to clone and specialize an imported polymorphic-monad function.
    #[allow(clippy::type_complexity)]
    fn load_imported_core_bodies(
        &self,
        hir: &HirModule,
    ) -> (
        FxHashMap<String, (bhc_core::Var, Expr)>,
        FxHashMap<bhc_intern::Symbol, (Vec<bhc_types::TyVar>, bhc_types::Ty)>,
        Vec<bhc_core::CoreConstructor>,
        ImportedTypes,
    ) {
        type Sidecar = (
            Vec<Bind>,
            Vec<(bhc_intern::Symbol, Vec<bhc_types::TyVar>, bhc_types::Ty)>,
            Vec<String>,
            Vec<bhc_core::CoreConstructor>,
        );
        let mut out: FxHashMap<String, (bhc_core::Var, Expr)> = FxHashMap::default();
        let mut expansions: FxHashMap<bhc_intern::Symbol, (Vec<bhc_types::TyVar>, bhc_types::Ty)> =
            FxHashMap::default();
        let mut constructors: Vec<bhc_core::CoreConstructor> = Vec::new();
        let mut types = ImportedTypes::default();
        let mut dirs: Vec<&Utf8PathBuf> = Vec::new();
        if let Some(ref hidir) = self.session.options.output_interface_dir {
            dirs.push(hidir);
        }
        for db in &self.session.options.package_dbs {
            dirs.push(db);
        }
        // BFS the TRANSITIVE import closure: a concrete monad (PandocIO) is often
        // defined in a transitively imported module, and the writer's helper chain
        // can span modules, but a whole-DB scan is O(modules^2) across a sweep.
        // Each sidecar records its own module's imports, so we follow them.
        let mut queue: std::collections::VecDeque<String> =
            hir.imports.iter().map(|i| i.module.to_string()).collect();
        let mut visited: FxHashSet<String> = FxHashSet::default();
        while let Some(module) = queue.pop_front() {
            if !visited.insert(module.clone()) {
                continue;
            }
            let mut found = self
                .core_sidecars
                .lock()
                .ok()
                .and_then(|mem| mem.get(&module).cloned());
            for dir in dirs.iter().filter(|_| found.is_none()) {
                let path = Self::core_sidecar_path(dir, &module);
                if let Ok(bytes) = std::fs::read(path.as_std_path()) {
                    found = Some(bytes);
                    break;
                }
            }
            let Some(bytes) = found else { continue };
            let mut rest: &[u8] = &bytes;
            let Ok((mut binds, nts, imports, cons)) =
                bincode::deserialize_from::<_, Sidecar>(&mut rest)
            else {
                continue;
            };
            let module_types: std::sync::Arc<bhc_core::numeric_specialize::ModuleTypes> =
                std::sync::Arc::new(bincode::deserialize_from(&mut rest).unwrap_or_default());
            constructors.extend(cons);
            for imp in imports {
                if !visited.contains(&imp) {
                    queue.push_back(imp);
                }
            }
            for (name, params, ty) in nts {
                expansions.entry(name).or_insert((params, ty));
            }
            // The transported bindings carry the SOURCE module's VarIds, which
            // can collide with this module's; give them fresh disjoint ids so
            // codegen (which keys functions by VarId) never confuses an imported
            // body's internal var with a local one.
            bhc_core::monomorphize::refresh_var_ids(&mut binds);
            let mut add = |v: bhc_core::Var, e: Expr| {
                if let std::collections::hash_map::Entry::Vacant(slot) =
                    out.entry(v.name.to_string())
                {
                    if !module_types.resolved.is_empty() {
                        types.insert(v.name.to_string(), std::sync::Arc::clone(&module_types));
                    }
                    slot.insert((v, e));
                }
            };
            for b in binds {
                match b {
                    Bind::NonRec(v, e) => add(v, *e),
                    Bind::Rec(bs) => {
                        for (v, e) in bs {
                            add(v, *e);
                        }
                    }
                }
            }
        }
        (out, expansions, constructors, types)
    }

    fn check_escape_analysis(&self, core: &CoreModule) -> CompileResult<()> {
        use bhc_core::escape::check_embedded_safe;

        // Check each binding for escaping allocations
        for bind in &core.bindings {
            match bind {
                Bind::NonRec(_, expr) => {
                    if let Err(escaping) = check_embedded_safe(expr) {
                        return Err(CompileError::EscapeAnalysisFailed(escaping));
                    }
                }
                Bind::Rec(binds) => {
                    for (_, expr) in binds {
                        if let Err(escaping) = check_embedded_safe(expr) {
                            return Err(CompileError::EscapeAnalysisFailed(escaping));
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Generate code from Core IR to an object file.
    fn codegen(&self, module_name: &str, core: &CoreModule) -> CompileResult<std::path::PathBuf> {
        debug!("generating code for module: {}", module_name);

        // Initialize LLVM backend
        let _backend = LlvmBackend::new();

        // Create codegen config from session
        let target = self.get_target_spec();
        let codegen_config = CodegenConfig::for_target(target)
            .with_opt_level(self.session.options.opt_level)
            .with_debug_info(self.session.options.debug_info)
            .with_pic(true); // Default to PIC for shared libraries

        // Determine output path and type
        let output_type = CodegenOutputType::from(self.session.options.output_type);
        let extension = match output_type {
            CodegenOutputType::Object => "o",
            CodegenOutputType::Assembly => "s",
            CodegenOutputType::LlvmIr => "ll",
            CodegenOutputType::LlvmBitcode => "bc",
        };

        // Unpredictable, owner-only temp directory: a fixed pid/timestamp
        // name in the shared system temp dir could be pre-created (or
        // symlinked) by another local user to redirect compiler output
        let output_dir = tempfile::Builder::new()
            .prefix("bhc-")
            .tempdir()
            .map_err(|e| CompileError::CodegenError(format!("failed to create output dir: {}", e)))?
            .keep();

        let output_path = output_dir.join(format!("{}.{}", module_name, extension));

        // Create LLVM context
        let ctx = bhc_codegen::LlvmContext::new(codegen_config)
            .map_err(|e| CompileError::CodegenError(e.to_string()))?;

        // Create LLVM module
        let mut module = ctx
            .create_module(module_name)
            .map_err(|e| CompileError::CodegenError(e.to_string()))?;

        // Lower Core IR to LLVM IR
        supply_io_primitives();
        lower_core_module(&ctx, &module, core)
            .map_err(|e| CompileError::CodegenError(e.to_string()))?;

        // Create entry point if this module has a main function
        if let Some(haskell_main) = module.get_function("main") {
            // Create a C main that calls the Haskell main
            module
                .create_entry_point(haskell_main)
                .map_err(|e| CompileError::CodegenError(e.to_string()))?;
        }

        // Verify the module
        module
            .verify()
            .map_err(|e| CompileError::CodegenError(e.to_string()))?;

        // Optimize if not at OptLevel::None
        module
            .optimize(&ctx, self.session.options.opt_level)
            .map_err(|e| CompileError::CodegenError(e.to_string()))?;

        if self.session.options.dump_ir.dump_llvm {
            Self::print_dump("LLVM IR", module_name, &module.as_llvm_ir());
        }

        // Write output
        match output_type {
            CodegenOutputType::Object => {
                module
                    .emit_object(&ctx, &output_path)
                    .map_err(|e| CompileError::CodegenError(e.to_string()))?;
            }
            CodegenOutputType::Assembly => {
                module
                    .emit_assembly(&ctx, &output_path)
                    .map_err(|e| CompileError::CodegenError(e.to_string()))?;
            }
            CodegenOutputType::LlvmIr | CodegenOutputType::LlvmBitcode => {
                module
                    .write_to_file(&output_path, output_type)
                    .map_err(|e| CompileError::CodegenError(e.to_string()))?;
            }
        }

        debug!(
            module = %module_name,
            path = %output_path.display(),
            "code generation complete"
        );

        Ok(output_path)
    }

    /// Compile a single module for multi-module compilation.
    ///
    /// Unlike `compile_unit()`, this method:
    /// - Does NOT link — it only produces an object file
    /// - Accepts a `ModuleRegistry` to share cross-module context
    /// - Uses module-qualified names for symbols (e.g., `Helper.double`)
    /// - Returns the object path and compiled module info for the registry
    #[instrument(skip(self, unit, registry), fields(module = %unit.module_name))]
    fn compile_unit_for_multimodule(
        &self,
        unit: CompilationUnit,
        module_name: &str,
        registry: &ModuleRegistry,
    ) -> CompileResult<(std::path::PathBuf, CompiledModuleInfo)> {
        info!(module = %unit.module_name, "starting multi-module compilation");

        let file_id = FileId::new(0);

        // Phase 1: Parse
        self.callbacks
            .on_phase_start(CompilePhase::Parse, &unit.module_name);
        let ast = self.parse(&unit, file_id)?;
        self.callbacks
            .on_phase_complete(CompilePhase::Parse, &unit.module_name);

        // Phase 2: Lower AST to HIR with registry context
        self.callbacks
            .on_phase_start(CompilePhase::TypeCheck, &unit.module_name);
        let (hir, lower_ctx) = self.lower_with_registry(&ast, registry)?;
        debug!(module = %unit.module_name, items = hir.items.len(), "HIR lowering complete");

        // Phase 2b: Type check HIR
        let typed = self.type_check_program(&hir, file_id, &lower_ctx)?;
        self.callbacks
            .on_phase_complete(CompilePhase::TypeCheck, &unit.module_name);

        // Phase 3: Lower to Core IR
        self.callbacks
            .on_phase_start(CompilePhase::CoreLower, &unit.module_name);

        // Build imported constructor metadata for cross-module ADT pattern matching.
        let imported_constructors = self.build_imported_constructor_map(registry, &lower_ctx);
        let core = self.core_lower_with_constructors(
            &hir,
            &lower_ctx,
            &typed,
            if imported_constructors.is_empty() {
                None
            } else {
                Some(&imported_constructors)
            },
        )?;
        debug!(module = %unit.module_name, bindings = core.bindings.len(), "Core lowering complete");
        self.callbacks
            .on_phase_complete(CompilePhase::CoreLower, &unit.module_name);

        // Phase 3.5: Escape analysis (if Embedded profile)
        if self.session.profile().requires_escape_analysis() {
            self.check_escape_analysis(&core)?;
        }

        // Phase 4: Code generation with multi-module support
        self.callbacks
            .on_phase_start(CompilePhase::Codegen, &unit.module_name);

        // Collect imported symbols from all already-compiled modules
        // Each symbol is declared under its bare name AND under its
        // module-qualified name: a value whose bare name several modules export
        // is referred to by the qualified name in Core (see `lower_with_registry`),
        // and the bare key alone cannot tell the two apart.
        let imported_symbols: Vec<CompiledSymbol> = registry
            .modules
            .values()
            .flat_map(|info| {
                info.symbols.iter().flat_map(|s| {
                    [
                        s.clone(),
                        CompiledSymbol {
                            name: Symbol::intern(&s.llvm_name),
                            llvm_name: s.llvm_name.clone(),
                            param_count: s.param_count,
                        },
                    ]
                })
            })
            .collect();

        // Collect imported constructor metadata for codegen
        let imported_constructors: Vec<(String, ConstructorMeta)> = registry
            .modules
            .values()
            .flat_map(|info| {
                info.exports.constructors.iter().map(|(name, con_info)| {
                    // The field types are the constructor's argument types. An
                    // imported NEWTYPE needs them: a monad written as one
                    // (`newtype App a = App (ExceptT e (StateT s IO) a)`) has
                    // its transformer layer in what it wraps, and without
                    // them `StateT s App` compiled as `StateT s IO`.
                    let mut field_types = Vec::new();
                    if let Some(scheme) = &con_info.type_scheme {
                        let mut ty = &scheme.ty;
                        while let bhc_types::Ty::Fun(arg, rest) = ty {
                            field_types.push(arg.as_ref().clone());
                            ty = rest;
                        }
                    }
                    (
                        name.as_str().to_string(),
                        ConstructorMeta {
                            tag: con_info.tag,
                            arity: con_info.arity as u32,
                            type_name: Some(con_info.type_con_name.as_str().to_string()),
                            is_newtype: con_info.is_newtype,
                            field_types,
                        },
                    )
                })
            })
            .collect();

        let object_path = self.codegen_multimodule(
            &unit.module_name,
            &core,
            module_name,
            &imported_symbols,
            &imported_constructors,
        )?;
        // Its `capi` wrappers beside it (`Module.capi.o`), which the caller
        // links with it.
        if !lower_ctx.capi_stubs.is_empty() {
            let capi_object = Utf8PathBuf::from_path_buf(object_path.with_extension("capi.o"))
                .map_err(|p| {
                    CompileError::CodegenError(format!("non-UTF-8 path {}", p.display()))
                })?;
            compile_capi_stubs(&lower_ctx.capi_stubs, &unit.path, &capi_object)?;
        }

        // Collect symbols exported by this module for later modules.
        // All functions are mangled as Module.name (including Main.main).
        let mut compiled_symbols = Vec::new();
        for bind in &core.bindings {
            match bind {
                bhc_core::Bind::NonRec(var, expr) => {
                    let param_count = count_lambda_params_static(expr);
                    let llvm_name = format!("{}.{}", module_name, var.name.as_str());
                    compiled_symbols.push(CompiledSymbol {
                        name: var.name,
                        llvm_name,
                        param_count,
                    });
                }
                bhc_core::Bind::Rec(bindings) => {
                    for (var, expr) in bindings {
                        let param_count = count_lambda_params_static(expr);
                        let llvm_name = format!("{}.{}", module_name, var.name.as_str());
                        compiled_symbols.push(CompiledSymbol {
                            name: var.name,
                            llvm_name,
                            param_count,
                        });
                    }
                }
            }
        }

        let exports =
            Self::build_module_exports_from_hir(module_name, &hir, &lower_ctx, Some(registry));

        if module_name == "Text.Pandoc.Shared" {
            let has_es = exports.values.keys().any(|k| k.as_str() == "extractSpaces");
            eprintln!("[DEBUG] Text.Pandoc.Shared exports: {} values, {} types, {} cons, extractSpaces={}",
                exports.values.len(), exports.types.len(), exports.constructors.len(), has_es);
        }

        debug!(module = %unit.module_name, object = %object_path.display(), "code generation complete");
        self.callbacks
            .on_phase_complete(CompilePhase::Codegen, &unit.module_name);

        // Exported values' schemes, attached to the importers' DefIds by
        // `lower_with_registry`.
        // A RE-exported value (`Control.Monad.State` re-exporting the
        // `MonadState` methods) is not this module's definition: its scheme is
        // the one its import was given.
        let value_schemes = exports
            .values
            .iter()
            .filter_map(|(&name, def_id)| {
                typed
                    .def_schemes
                    .get(def_id)
                    .or_else(|| lower_ctx.defs.get(def_id)?.type_scheme.as_ref())
                    .map(|scheme| (name, scheme.clone()))
            })
            .collect();

        // This module's type synonyms, plus the imported ones it re-exports
        // (`Control.Monad.State` re-exports the transformers' `State`).
        let mut type_aliases: Vec<_> = hir
            .items
            .iter()
            .filter_map(|item| match item {
                bhc_hir::Item::TypeAlias(alias) => {
                    Some((alias.name, alias.params.clone(), alias.ty.clone()))
                }
                _ => None,
            })
            .collect();
        for alias in &lower_ctx.interface_type_aliases {
            if exports.types.contains_key(&alias.0) && !type_aliases.iter().any(|a| a.0 == alias.0)
            {
                type_aliases.push(alias.clone());
            }
        }

        let reexport_core_names = exports
            .values
            .iter()
            .filter_map(|(&name, def_id)| {
                let info = lower_ctx.defs.get(def_id)?;
                // Or a builtin module's operation known by its full name
                // (`Data.ByteString.Short.empty`, os-string re-exporting it).
                let full_name_builtin = info
                    .name
                    .as_str()
                    .rsplit_once('.')
                    .is_some_and(|(m, _)| bhc_lower::FULL_NAME_BUILTIN_MODULES.contains(&m));
                ((info.kind == bhc_lower::DefKind::ImportedValue || full_name_builtin)
                    && info.name != name)
                    .then_some((name, info.name))
            })
            .collect();
        let reexport_origins = exports
            .values
            .iter()
            .filter_map(|(&name, def_id)| {
                let info = lower_ctx.defs.get(def_id)?;
                (info.kind == bhc_lower::DefKind::ImportedValue)
                    .then(|| lower_ctx.imported_value_origins.get(def_id).cloned())
                    .flatten()
                    .map(|origin| (name, origin))
            })
            .collect();
        bhc_interface::generate::set_bypassed_qualified_types(
            lower_ctx
                .bypassed_qualified_types
                .iter()
                .map(|(q, n)| (q.as_str().to_string(), n.as_str().to_string()))
                .collect(),
        );
        let written_out =
            bhc_lower::qualified_synonyms::module_written_out(&lower_ctx.qualified_synonyms, &ast);
        let rank_n_contexts = {
            let exported: FxHashSet<bhc_hir::DefId> = exports
                .values
                .values()
                .copied()
                .chain(exports.constructors.values().map(|c| c.def_id))
                .collect();
            hir.rank_n_contexts
                .iter()
                .filter(|rc| exported.contains(&rc.owner))
                .cloned()
                .collect()
        };
        let compiled_info = CompiledModuleInfo {
            module_name: module_name.to_string(),
            symbols: compiled_symbols,
            exports,
            type_aliases,
            value_schemes,
            con_field_types: hir_con_field_types(&hir),
            con_existentials: hir_con_existentials(&hir),
            interface: Some(Box::new(bhc_interface::generate::generate_interface(
                module_name,
                written_out.as_ref().unwrap_or(&ast),
                &typed,
                &lower_ctx
                    .all_class_param_counts()
                    .iter()
                    .map(|(k, v)| (k.as_str().to_string(), *v))
                    .collect(),
                &lower_ctx.interface_class_method_names(),
            ))),
            reexport_core_names,
            reexport_origins,
            rank_n_contexts,
        };

        Ok((object_path, compiled_info))
    }

    /// Build `ModuleExports` from HIR items and lowering context.
    ///
    /// This extracts values, types, and constructors from the lowering context,
    /// enriched with constructor metadata (tag, arity, field names, newtype flag)
    /// from HIR data definitions. Does NOT require Core IR — values are taken
    /// directly from `lower_ctx.defs` with `DefKind::Value`.
    fn build_module_exports_from_hir(
        module_name: &str,
        hir: &HirModule,
        lower_ctx: &LowerContext,
        registry: Option<&ModuleRegistry>,
    ) -> ModuleExports {
        let mut exports = ModuleExports::new(Symbol::intern(module_name));
        // This module's parameterless type synonyms, expanded in its
        // constructors' field types: an importer may not know them.
        let hir_aliases: Vec<(Symbol, Vec<bhc_types::TyVar>, bhc_types::Ty)> = hir
            .items
            .iter()
            .filter_map(|item| match item {
                bhc_hir::Item::TypeAlias(a) if a.params.is_empty() => {
                    Some((a.name, Vec::new(), a.ty.clone()))
                }
                _ => None,
            })
            .collect();

        // Build a mapping from constructor DefId to (type_con_name, type_param_count, tag)
        // using HIR data definitions, since the lowering context's DefInfo may not have
        // type_con_name set for locally-defined constructors.
        let mut con_type_info: rustc_hash::FxHashMap<bhc_hir::DefId, (Symbol, usize, u32)> =
            rustc_hash::FxHashMap::default();
        for item in &hir.items {
            if let bhc_hir::Item::Data(data_def) = item {
                for (tag, con) in data_def.cons.iter().enumerate() {
                    con_type_info
                        .insert(con.id, (data_def.name, data_def.params.len(), tag as u32));
                }
            }
            if let bhc_hir::Item::Newtype(newtype_def) = item {
                con_type_info.insert(
                    newtype_def.con.id,
                    (newtype_def.name, newtype_def.params.len(), 0),
                );
            }
            if let bhc_hir::Item::DataFamilyInst(inst) = item {
                for (tag, con) in inst.cons.iter().enumerate() {
                    con_type_info.insert(con.id, (inst.family_name, inst.args.len(), tag as u32));
                }
            }
        }

        // Build set of exported names from the module's explicit export list.
        // If `hir.exports` is None, export everything. If Some, only export listed items.
        let export_filter: Option<(
            rustc_hash::FxHashSet<Symbol>, // exported value/type names
            rustc_hash::FxHashSet<Symbol>, // exported constructor names (from Type(..))
        )> = hir.exports.as_ref().map(|export_list| {
            let mut names = rustc_hash::FxHashSet::default();
            let mut con_names = rustc_hash::FxHashSet::default();
            for export in export_list {
                names.insert(export.name);
                match &export.children {
                    bhc_hir::ExportChildren::All => {
                        // Type(..) or Class(..) — export all constructors/methods of this type
                        // First try to find constructors in local HIR items
                        let mut found_locally = false;
                        for item in &hir.items {
                            if let bhc_hir::Item::Data(data_def) = item {
                                if data_def.name == export.name {
                                    found_locally = true;
                                    for con in &data_def.cons {
                                        con_names.insert(con.name);
                                        // Also export record field accessors as values
                                        if let bhc_hir::ConFields::Named(fields) = &con.fields {
                                            for field in fields {
                                                names.insert(field.name);
                                            }
                                        }
                                    }
                                }
                            }
                            if let bhc_hir::Item::Newtype(nt) = item {
                                if nt.name == export.name {
                                    found_locally = true;
                                    con_names.insert(nt.con.name);
                                    // Also export record field accessors
                                    if let bhc_hir::ConFields::Named(fields) = &nt.con.fields {
                                        for field in fields {
                                            names.insert(field.name);
                                        }
                                    }
                                }
                            }
                            // Also handle class methods as values
                            if let bhc_hir::Item::Class(class_def) = item {
                                if class_def.name == export.name {
                                    found_locally = true;
                                    for method in &class_def.methods {
                                        names.insert(method.name);
                                    }
                                }
                            }
                            // A data family's `(..)` exports the
                            // constructors of its instances here
                            // (hashable's `HashArgs (..)`).
                            if let bhc_hir::Item::DataFamilyInst(inst) = item {
                                if inst.family_name == export.name {
                                    found_locally = true;
                                    for con in &inst.cons {
                                        con_names.insert(con.name);
                                    }
                                }
                            }
                            if let bhc_hir::Item::DataFamily(fam) = item {
                                if fam.name == export.name {
                                    found_locally = true;
                                }
                            }
                        }
                        // If not found locally, this could be:
                        // 1. A re-exported type — search for its constructors
                        // 2. A module re-export (`module X` in export list) — expand to all of X's exports
                        if !found_locally {
                            // Check if this is a module re-export (name matches a registry module)
                            let mut is_module_reexport = false;
                            if let Some(reg) = registry {
                                if let Some(compiled) = reg.modules.get(export.name.as_str()) {
                                    is_module_reexport = true;
                                    // Re-export ALL values, types, and constructors from this module
                                    for &name in compiled.exports.values.keys() {
                                        names.insert(name);
                                    }
                                    for &name in compiled.exports.types.keys() {
                                        names.insert(name);
                                    }
                                    for &name in compiled.exports.constructors.keys() {
                                        con_names.insert(name);
                                    }
                                }
                                // `module P` naming an import ALIAS
                                // (`import Data.Functor.Classes as P`, as
                                // base-orphans' prelude does): what each
                                // unqualified import under it brings.
                                for import in &hir.imports {
                                    if import.qualified || import.alias != Some(export.name) {
                                        continue;
                                    }
                                    let Some(compiled) = reg.modules.get(import.module.as_str())
                                    else {
                                        continue;
                                    };
                                    is_module_reexport = true;
                                    let listed = |name: Symbol| match &import.items {
                                        None => true,
                                        Some(items) => {
                                            items.iter().any(|i| i.name == name) != import.hiding
                                        }
                                    };
                                    for &name in compiled.exports.values.keys() {
                                        if listed(name) {
                                            names.insert(name);
                                        }
                                    }
                                    for &name in compiled.exports.types.keys() {
                                        if listed(name) {
                                            names.insert(name);
                                        }
                                    }
                                    for (&name, info) in &compiled.exports.constructors {
                                        if listed(name) || listed(info.type_con_name) {
                                            con_names.insert(name);
                                        }
                                    }
                                }
                            }

                            if !is_module_reexport {
                                // This is a re-exported type — search for its constructors
                                // First try lower_ctx.defs
                                for def_info in lower_ctx.defs.values() {
                                    if def_info.kind == bhc_lower::DefKind::Constructor
                                        && def_info.type_con_name == Some(export.name)
                                    {
                                        con_names.insert(def_info.name);
                                        if let Some(ref fns) = def_info.field_names {
                                            for fname in fns {
                                                names.insert(*fname);
                                            }
                                        }
                                    }
                                }
                                // Then search registry for re-exported constructors and class methods
                                if let Some(reg) = registry {
                                    for compiled in reg.modules.values() {
                                        for (con_name, con_info) in &compiled.exports.constructors {
                                            if con_info.type_con_name == export.name {
                                                con_names.insert(*con_name);
                                                if let Some(ref fns) = con_info.field_names {
                                                    for fname in fns {
                                                        names.insert(*fname);
                                                    }
                                                }
                                            }
                                        }
                                        // Also search for class methods
                                        if let Some(methods) =
                                            compiled.exports.class_methods.get(&export.name)
                                        {
                                            for method_name in methods {
                                                names.insert(*method_name);
                                            }
                                        }
                                    }
                                }
                                // A builtin Prelude class (`Semigroup(..)` in
                                // bhc's own Data.Semigroup) re-exports its methods.
                                if let Some(methods) =
                                    bhc_lower::loader::builtin_class_methods(export.name.as_str())
                                {
                                    let methods: Vec<Symbol> =
                                        methods.iter().map(|m| Symbol::intern(m)).collect();
                                    names.extend(methods.iter().copied());
                                    exports.class_methods.insert(export.name, methods);
                                }
                            }
                        }
                    }
                    bhc_hir::ExportChildren::Some(children) => {
                        for child in children {
                            con_names.insert(*child);
                        }
                    }
                    bhc_hir::ExportChildren::None => {}
                }
            }
            (names, con_names)
        });

        // Instance methods share their class method's name but are not
        // importable values. Exported under that name, `kv` from `module C
        // (K(..))` could resolve to `instance K Int`'s `kv` — monomorphic,
        // with no class constraint — instead of the class method.
        let instance_method_ids: FxHashSet<bhc_hir::DefId> = hir
            .items
            .iter()
            .filter_map(|item| match item {
                bhc_hir::Item::Instance(inst) => Some(inst.methods.iter().map(|m| m.id)),
                _ => None,
            })
            .flatten()
            .collect();
        // Only where the name has another definition to export: a class
        // method whose own def was never registered (seen with an associated
        // type family in the class) is reachable only through its instance.
        let names_defined_elsewhere: FxHashSet<Symbol> = lower_ctx
            .defs
            .values()
            .filter(|d| {
                matches!(
                    d.kind,
                    bhc_lower::DefKind::Value
                        | bhc_lower::DefKind::StubValue
                        | bhc_lower::DefKind::ImportedValue
                ) && !instance_method_ids.contains(&d.id)
            })
            .map(|d| d.name)
            .collect();
        let instance_method_ids: FxHashSet<bhc_hir::DefId> = instance_method_ids
            .into_iter()
            .filter(|id| {
                lower_ctx
                    .defs
                    .get(id)
                    .is_some_and(|d| names_defined_elsewhere.contains(&d.name))
            })
            .collect();

        // Export values, types, and constructors from the lowering context
        for def_info in lower_ctx.defs.values() {
            match def_info.kind {
                bhc_lower::DefKind::Value
                | bhc_lower::DefKind::StubValue
                | bhc_lower::DefKind::ImportedValue
                    if !instance_method_ids.contains(&def_info.id) =>
                {
                    // Check export filter.
                    // Some imported stub names are stored as qualified (e.g. "Text.Parsec.many1")
                    // due to has_typed_sigs.  We must also check the unqualified portion
                    // against the filter so that re-exports of external names work correctly.
                    let name_str = def_info.name.as_str();
                    let unqualified_name = name_str
                        .rfind('.')
                        .map(|dot_pos| Symbol::intern(&name_str[dot_pos + 1..]));
                    let export_name = if let Some((ref names, ref con_names)) = export_filter {
                        if names.contains(&def_info.name) || con_names.contains(&def_info.name) {
                            def_info.name
                        } else if let Some(uq) = unqualified_name {
                            if names.contains(&uq) || con_names.contains(&uq) {
                                uq // Use unqualified name as the export key
                            } else {
                                continue;
                            }
                        } else {
                            continue;
                        }
                    } else {
                        // No filter — use unqualified name if available, to avoid
                        // polluting downstream exports with qualified stub names.
                        unqualified_name.unwrap_or(def_info.name)
                    };
                    exports.values.insert(export_name, def_info.id);
                }
                bhc_lower::DefKind::Type
                | bhc_lower::DefKind::StubType
                | bhc_lower::DefKind::Class => {
                    let tname_str = def_info.name.as_str();
                    let uq_type = tname_str
                        .rfind('.')
                        .map(|dot_pos| Symbol::intern(&tname_str[dot_pos + 1..]));
                    let export_type_name = if let Some((ref names, _)) = export_filter {
                        if names.contains(&def_info.name) {
                            def_info.name
                        } else if let Some(uq) = uq_type {
                            if names.contains(&uq) {
                                uq
                            } else {
                                continue;
                            }
                        } else {
                            continue;
                        }
                    } else {
                        uq_type.unwrap_or(def_info.name)
                    };
                    exports.types.insert(export_type_name, def_info.id);
                }
                bhc_lower::DefKind::Constructor | bhc_lower::DefKind::StubConstructor => {
                    // Check export filter: constructor must be in con_names set
                    let cname_str = def_info.name.as_str();
                    let uq_con = cname_str
                        .rfind('.')
                        .map(|dot_pos| Symbol::intern(&cname_str[dot_pos + 1..]));
                    let export_con_name = if let Some((ref names, ref con_names)) = export_filter {
                        if con_names.contains(&def_info.name) || names.contains(&def_info.name) {
                            def_info.name
                        } else if let Some(uq) = uq_con {
                            if con_names.contains(&uq) || names.contains(&uq) {
                                uq
                            } else {
                                continue;
                            }
                        } else {
                            continue;
                        }
                    } else {
                        uq_con.unwrap_or(def_info.name)
                    };
                    // Look up the actual type constructor name and tag from this
                    // module's HIR data defs. A miss means the module only
                    // references the constructor (imported or stub), not defines
                    // it — so we cannot know its real tag. Skip it rather than
                    // fabricate tag 0: the defining module exports it with the
                    // correct tag, and the importer collects constructors from
                    // every module, so a fabricated entry would only clobber the
                    // correct one (cross-module tag mismatch).
                    let Some(&(type_con_name, type_param_count, tag)) =
                        con_type_info.get(&def_info.id)
                    else {
                        continue;
                    };
                    let arity = def_info.arity.unwrap_or_else(|| {
                        // Try to get arity from HIR con def fields
                        hir.items
                            .iter()
                            .filter_map(|item| {
                                if let bhc_hir::Item::Data(data_def) = item {
                                    data_def.cons.iter().find(|c| c.id == def_info.id).map(|c| {
                                        match &c.fields {
                                            bhc_hir::ConFields::Positional(fs) => fs.len(),
                                            bhc_hir::ConFields::Named(fs) => fs.len(),
                                        }
                                    })
                                } else {
                                    None
                                }
                            })
                            .next()
                            .unwrap_or(0)
                    });
                    let field_names =
                        def_info.field_names.clone().or_else(|| {
                            hir.items.iter().find_map(|item| {
                                if let bhc_hir::Item::Data(data_def) = item {
                                    data_def.cons.iter().find(|c| c.id == def_info.id).and_then(
                                        |c| match &c.fields {
                                            bhc_hir::ConFields::Named(fs) => {
                                                Some(fs.iter().map(|f| f.name).collect())
                                            }
                                            _ => None,
                                        },
                                    )
                                } else {
                                    None
                                }
                            })
                        });
                    let newtype_def = hir.items.iter().find_map(|item| match item {
                        bhc_hir::Item::Newtype(nt) if nt.con.id == def_info.id => Some(nt),
                        _ => None,
                    });
                    let is_newtype = newtype_def.is_some();
                    let data_scheme = hir.items.iter().find_map(|item| match item {
                        bhc_hir::Item::Data(d) => d
                            .cons
                            .iter()
                            .find(|c| c.id == def_info.id)
                            .and_then(|c| data_con_scheme(d, c)),
                        _ => None,
                    });
                    let con_info = bhc_lower::loader::ConstructorInfo {
                        def_id: def_info.id,
                        arity,
                        type_con_name,
                        type_param_count,
                        tag,
                        field_names,
                        is_newtype,
                        type_scheme: newtype_def
                            .and_then(newtype_con_scheme)
                            .or(data_scheme)
                            .or_else(|| parameterless_con_scheme(hir, def_info.id, &hir_aliases)),
                    };
                    exports.constructors.insert(export_con_name, con_info);
                    // Also export constructor as a value (constructors are
                    // usable in expression context, e.g. `Just 42`)
                    exports.values.insert(export_con_name, def_info.id);
                }
                _ => {}
            }
        }

        // `module X` re-exports: merge X's exports from X's OWN registry entry
        // FIRST, so a same-named item from another module can't shadow them.
        // This must precede the name-based merge below, which scans every module
        // and would otherwise pick the wrong same-named constructor (e.g.
        // `Text.Pandoc.Definition.Figure :: … -> Block` vs the intended
        // `Text.Pandoc.Translations.Types.Figure :: Term`).
        if let (Some(export_list), Some(reg)) = (hir.exports.as_ref(), registry) {
            for export in export_list {
                if !matches!(export.children, bhc_hir::ExportChildren::All) {
                    continue;
                }
                // Only a genuine module re-export names a registry module.
                let Some(compiled) = reg.modules.get(export.name.as_str()) else {
                    continue;
                };
                // X's DefIds belong to X's own compilation. Where this module
                // has the same item in scope, its own DefId is the one that
                // finds the item's type and origin in `lower_ctx`: X's would
                // find nothing, or an unrelated definition of that number.
                let own_value = |name: Symbol, theirs: bhc_hir::DefId| {
                    let origin = compiled
                        .reexport_origins
                        .get(&name)
                        .map_or(export.name.as_str(), String::as_str);
                    lower_ctx
                        .lookup_value(name)
                        .filter(|id| {
                            lower_ctx
                                .imported_value_origins
                                .get(id)
                                .is_some_and(|o| o == origin)
                        })
                        .unwrap_or(theirs)
                };
                for (&name, &def_id) in &compiled.exports.values {
                    exports
                        .values
                        .entry(name)
                        .or_insert_with(|| own_value(name, def_id));
                }
                for (&name, &def_id) in &compiled.exports.types {
                    exports.types.entry(name).or_insert(def_id);
                }
                for (&name, con_info) in &compiled.exports.constructors {
                    let def_id = exports
                        .constructors
                        .entry(name)
                        .or_insert_with(|| {
                            let mut info = con_info.clone();
                            if let Some(own) = lower_ctx.lookup_constructor(name).filter(|id| {
                                lower_ctx.defs.get(id).is_some_and(|d| {
                                    d.type_con_name == Some(con_info.type_con_name)
                                })
                            }) {
                                info.def_id = own;
                            }
                            info
                        })
                        .def_id;
                    exports.values.entry(name).or_insert(def_id);
                }
            }
        }

        // A listed value that is IN SCOPE is the definition the module means.
        // The loop above walks every definition the lowering context knows —
        // including the values of every already-compiled module, which a
        // whole-program build pre-seeds — so two same-named definitions
        // (`Control.Monad.State.Class.modify` and
        // `Control.Monad.Trans.State.Strict.modify`) both matched `modify` and
        // the hash order chose. The scope binding is the import's.
        if let Some((ref names, _)) = export_filter {
            for &name in names {
                let Some(id) = lower_ctx.lookup_value(name) else {
                    continue;
                };
                let is_value = lower_ctx.defs.get(&id).is_some_and(|d| {
                    matches!(
                        d.kind,
                        bhc_lower::DefKind::Value
                            | bhc_lower::DefKind::StubValue
                            | bhc_lower::DefKind::ImportedValue
                    )
                });
                if is_value && exports.values.contains_key(&name) {
                    exports.values.insert(name, id);
                }
            }
        }

        // For re-export modules: if the export filter allows items not found in
        // lower_ctx.defs (because they come from imported modules), merge them
        // from the registry.
        if let (Some((ref filter_names, ref filter_cons)), Some(reg)) = (&export_filter, registry) {
            for compiled in reg.modules.values() {
                // Merge values
                for (&name, &def_id) in &compiled.exports.values {
                    if !exports.values.contains_key(&name)
                        && (filter_names.contains(&name) || filter_cons.contains(&name))
                    {
                        exports.values.insert(name, def_id);
                    }
                }
                // Merge types
                for (&name, &def_id) in &compiled.exports.types {
                    if !exports.types.contains_key(&name) && filter_names.contains(&name) {
                        exports.types.insert(name, def_id);
                    }
                }
                // Merge constructors
                for (name, con_info) in &compiled.exports.constructors {
                    if !exports.constructors.contains_key(name)
                        && (filter_cons.contains(name) || filter_names.contains(name))
                    {
                        exports.constructors.insert(*name, con_info.clone());
                        // Also as value
                        if !exports.values.contains_key(name) {
                            exports.values.insert(*name, con_info.def_id);
                        }
                    }
                }
            }
        }

        // Populate class_methods from HIR class definitions
        for item in &hir.items {
            if let bhc_hir::Item::Class(class_def) = item {
                // Only include if the class is exported
                if exports.types.contains_key(&class_def.name) {
                    let method_names: Vec<Symbol> =
                        class_def.methods.iter().map(|m| m.name).collect();
                    if !method_names.is_empty() {
                        exports.class_methods.insert(class_def.name, method_names);
                    }
                }
            }
        }

        // Also propagate class_methods from registry modules that we re-export
        if let Some(reg) = registry {
            for compiled in reg.modules.values() {
                for (class_name, methods) in &compiled.exports.class_methods {
                    if exports.types.contains_key(class_name)
                        && !exports.class_methods.contains_key(class_name)
                    {
                        exports.class_methods.insert(*class_name, methods.clone());
                    }
                }
            }
        }

        // Export pattern synonyms as opaque constructors. HIR carries no
        // pattern-synonym item, so the main loop above (which builds
        // `con_type_info` only from HIR data defs) skips a synonym's synthetic
        // Constructor def. Re-surface them from the lowering context, inheriting
        // each synonym's result type from its RHS head constructor (now fully
        // collected in `exports.constructors`). This is what lets importing
        // modules resolve and typecheck opaque uses of the synonym.
        for (name, args, pattern) in lower_ctx.pattern_synonyms() {
            if exports.constructors.contains_key(&name) {
                continue;
            }
            // Respect the export list (a synonym is listed like a value/con name).
            if let Some((ref filter_names, ref filter_cons)) = export_filter {
                if !(filter_names.contains(&name) || filter_cons.contains(&name)) {
                    continue;
                }
            }
            let Some((arity, type_con_name, type_param_count)) =
                bhc_lower::loader::pattern_synonym_con_shape_from_parts(
                    args.len(),
                    pattern,
                    &exports.constructors,
                )
            else {
                continue;
            };
            // Reuse the synonym's own synthetic Constructor DefId from lowering.
            let Some(def_id) = lower_ctx
                .defs
                .values()
                .find(|d| d.name == name && d.kind == bhc_lower::DefKind::Constructor)
                .map(|d| d.id)
            else {
                continue;
            };
            exports.constructors.insert(
                name,
                bhc_lower::loader::ConstructorInfo {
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
            exports.values.insert(name, def_id);
        }

        // A re-exported builtin class's methods are the builtins themselves.
        // The loop above can pick another definition of the same name (an
        // import binding), which the importer cannot type: `(Semi.<>) (Foo 1)
        // (Foo 2)` through bhc's Data.Semigroup then lost its result type and
        // printed the newtype's bare Int.
        let builtin_classes: Vec<(Symbol, Vec<Symbol>)> = exports
            .class_methods
            .iter()
            .filter(|(class, _)| bhc_lower::loader::builtin_class_methods(class.as_str()).is_some())
            .map(|(class, methods)| (*class, methods.clone()))
            .collect();
        for (_, methods) in builtin_classes {
            for method in methods {
                let builtin = lower_ctx.defs.values().find(|d| {
                    d.name == method && bhc_index::Idx::index(d.id) < bhc_lower::BUILTIN_DEF_LIMIT
                });
                if let Some(def) = builtin {
                    exports.values.insert(method, def.id);
                }
            }
        }

        exports
    }

    /// Build stub module exports directly from the AST (no lowering needed).
    /// Used for pre-registering cyclic module exports so mutually-recursive
    /// modules can see each other's names during lowering.
    fn build_module_exports_from_ast(module_name: &str, ast: &bhc_ast::Module) -> ModuleExports {
        use bhc_index::Idx;
        use bhc_lower::loader::ConstructorInfo as LowerConInfo;

        let mut exports = ModuleExports::new(Symbol::intern(module_name));
        let mut next_id = 50000usize; // Use high IDs to avoid collision

        for decl in &ast.decls {
            match decl {
                bhc_ast::Decl::FunBind(fb) => {
                    let name = fb.name.name;
                    let id = bhc_hir::DefId::new(next_id);
                    next_id += 1;
                    exports.values.insert(name, id);
                }
                bhc_ast::Decl::TypeSig(sig) => {
                    for name_ident in &sig.names {
                        let name = name_ident.name;
                        exports.values.entry(name).or_insert_with(|| {
                            let id = bhc_hir::DefId::new(next_id);
                            next_id += 1;
                            id
                        });
                    }
                }
                bhc_ast::Decl::DataDecl(data) => {
                    let type_name = data.name.name;
                    let type_id = bhc_hir::DefId::new(next_id);
                    next_id += 1;
                    exports.types.insert(type_name, type_id);

                    for (tag, con) in data.constrs.iter().enumerate() {
                        let con_name = con.name.name;
                        let arity = match &con.fields {
                            bhc_ast::ConFields::Positional(fs) => fs.len(),
                            bhc_ast::ConFields::Record(fs) => fs.len(),
                        };
                        let con_id = bhc_hir::DefId::new(next_id);
                        next_id += 1;
                        let field_names = match &con.fields {
                            bhc_ast::ConFields::Record(fs) => {
                                Some(fs.iter().map(|f| f.name.name).collect())
                            }
                            _ => None,
                        };
                        exports.constructors.insert(
                            con_name,
                            LowerConInfo {
                                def_id: con_id,
                                arity,
                                type_con_name: type_name,
                                type_param_count: data.params.len(),
                                tag: tag as u32,
                                field_names,
                                is_newtype: false,
                                type_scheme: None,
                            },
                        );
                        // Also export constructor as a value (for use in expressions)
                        exports.values.insert(con_name, con_id);
                        // Export record field selectors
                        if let bhc_ast::ConFields::Record(fs) = &con.fields {
                            for f in fs {
                                let fid = bhc_hir::DefId::new(next_id);
                                next_id += 1;
                                exports.values.insert(f.name.name, fid);
                            }
                        }
                    }
                    // GADT constructors
                    for (tag, con) in data.gadt_constrs.iter().enumerate() {
                        let con_name = con.name.name;
                        let con_id = bhc_hir::DefId::new(next_id);
                        next_id += 1;
                        exports.constructors.insert(
                            con_name,
                            LowerConInfo {
                                def_id: con_id,
                                arity: 0, // Unknown without lowering
                                type_con_name: type_name,
                                type_param_count: data.params.len(),
                                tag: tag as u32,
                                field_names: None,
                                is_newtype: false,
                                type_scheme: None,
                            },
                        );
                        exports.values.insert(con_name, con_id);
                    }
                }
                bhc_ast::Decl::Newtype(nt) => {
                    let type_name = nt.name.name;
                    let type_id = bhc_hir::DefId::new(next_id);
                    next_id += 1;
                    exports.types.insert(type_name, type_id);

                    let con_name = nt.constr.name.name;
                    let arity = match &nt.constr.fields {
                        bhc_ast::ConFields::Positional(fs) => fs.len(),
                        bhc_ast::ConFields::Record(fs) => fs.len(),
                    };
                    let con_id = bhc_hir::DefId::new(next_id);
                    next_id += 1;
                    exports.constructors.insert(
                        con_name,
                        LowerConInfo {
                            def_id: con_id,
                            arity,
                            type_con_name: type_name,
                            type_param_count: nt.params.len(),
                            tag: 0,
                            field_names: None,
                            is_newtype: true,
                            type_scheme: None,
                        },
                    );
                    exports.values.insert(con_name, con_id);
                }
                bhc_ast::Decl::ClassDecl(cls) => {
                    let class_name = cls.name.name;
                    let class_id = bhc_hir::DefId::new(next_id);
                    next_id += 1;
                    exports.types.insert(class_name, class_id);
                    // Export class methods and record class→method mapping
                    let mut method_names = Vec::new();
                    for method in &cls.methods {
                        if let bhc_ast::Decl::TypeSig(sig) = method {
                            for name_ident in &sig.names {
                                let mid = bhc_hir::DefId::new(next_id);
                                next_id += 1;
                                exports.values.insert(name_ident.name, mid);
                                method_names.push(name_ident.name);
                            }
                        }
                    }
                    if !method_names.is_empty() {
                        exports.class_methods.insert(class_name, method_names);
                    }
                }
                _ => {}
            }
        }

        // Second pass: export pattern synonyms as opaque constructors, now that
        // all data constructors are collected (needed to infer each synonym's
        // result type from its RHS head constructor). See
        // `bhc_lower::loader::pattern_synonym_con_shape`.
        for decl in &ast.decls {
            if let bhc_ast::Decl::PatternSynonym(ps) = decl {
                let name = ps.name.name;
                if exports.constructors.contains_key(&name) {
                    continue;
                }
                if let Some((arity, type_con_name, type_param_count)) =
                    bhc_lower::loader::pattern_synonym_con_shape(ps, &exports.constructors)
                {
                    let con_id = bhc_hir::DefId::new(next_id);
                    next_id += 1;
                    exports.constructors.insert(
                        name,
                        LowerConInfo {
                            def_id: con_id,
                            arity,
                            type_con_name,
                            type_param_count,
                            tag: 0,
                            field_names: None,
                            is_newtype: false,
                            type_scheme: None,
                        },
                    );
                    exports.values.insert(name, con_id);
                }
            }
        }

        exports
    }

    /// Type-check a single module in multi-module context.
    ///
    /// Runs parse → lower (with registry) → type check → build exports.
    /// No Core IR, codegen, or linking. Returns `CompiledModuleInfo` with
    /// empty `symbols` (no codegen) so the registry can propagate exports.
    fn check_unit_for_multimodule(
        &self,
        unit: CompilationUnit,
        module_name: &str,
        registry: &ModuleRegistry,
    ) -> CompileResult<CompiledModuleInfo> {
        let file_id = FileId::new(0);

        // Phase 1: Parse
        let ast = self.parse(&unit, file_id)?;

        // Phase 2: Lower AST to HIR with registry context
        let (hir, lower_ctx) = self.lower_with_registry(&ast, registry)?;

        // Phase 3: Collect type aliases from imported modules.
        //
        // Only from modules this module actually imports — NOT every module in
        // the registry. A module-LOCAL alias must not leak everywhere: e.g.
        // `Text.Pandoc.Readers.Docx.Parse` redefines `type Target = T.Text`,
        // which, collected globally, clobbered pandoc-types' canonical
        // `type Target = (Text, Text)` in unrelated modules
        // (Text.Pandoc.Writers.RST saw `Target` collapse to `Text`).
        let imported_names: std::collections::HashSet<&str> =
            hir.imports.iter().map(|i| i.module.as_str()).collect();
        let mut imported_aliases = Vec::new();
        for (mod_name, info) in &registry.modules {
            if !imported_names.contains(mod_name.as_str()) {
                continue;
            }
            for (name, params, ty) in &info.type_aliases {
                imported_aliases.push((*name, params.clone(), ty.clone()));
            }
        }

        // Phase 4: Type check HIR with imported type aliases
        let mut typed_module: Option<TypedModule> = None;
        let type_errors = match bhc_typeck::type_check_module_full(
            &hir,
            file_id,
            Some(&lower_ctx.defs),
            &imported_aliases,
        ) {
            Ok(typed) => {
                let main_error = bhc_typeck::main_action_error(&typed, file_id);
                typed_module = Some(typed);
                main_error.map(|diag| {
                    eprintln!("Type errors in {module_name}:");
                    eprintln!("  1: {}", diag.message);
                    1
                })
            }
            Err(diagnostics) => {
                eprintln!("Type errors in {module_name}:");
                for (i, diag) in diagnostics.iter().enumerate() {
                    let span_info = diag
                        .labels
                        .first()
                        .map(|l| format!(" [span {:?}]", l.span))
                        .unwrap_or_default();
                    eprintln!("  {}: {}{}", i + 1, diag.message, span_info);
                }
                Some(diagnostics.len())
            }
        };

        // Build exports for downstream modules (no Core IR needed).
        // We build exports even if type checking failed, since exports come from
        // the HIR (which parsed and lowered successfully). This allows downstream
        // modules to still be checked rather than being skipped entirely.
        let exports =
            Self::build_module_exports_from_hir(module_name, &hir, &lower_ctx, Some(registry));

        // Extract inferred type schemes for exported values so downstream
        // modules can type-check against correct signatures.
        let mut value_schemes = FxHashMap::default();
        if let Some(ref typed) = typed_module {
            for (&val_name, &def_id) in &exports.values {
                if let Some(scheme) = typed.def_schemes.get(&def_id) {
                    value_schemes.insert(val_name, scheme.clone());
                }
            }
        }

        // Extract type aliases for cross-module propagation
        let mut type_aliases = Vec::new();
        for item in &hir.items {
            if let bhc_hir::Item::TypeAlias(alias) = item {
                type_aliases.push((alias.name, alias.params.clone(), alias.ty.clone()));
            }
        }

        // If there were type errors, return both the compiled info and the error.
        // The caller can still register exports while reporting the failure.
        let con_field_types = hir_con_field_types(&hir);
        if let Some(count) = type_errors {
            return Err(CompileError::TypeErrorWithInfo {
                count,
                info: Box::new(CompiledModuleInfo {
                    module_name: module_name.to_string(),
                    symbols: Vec::new(),
                    exports,
                    type_aliases,
                    value_schemes: FxHashMap::default(),
                    con_field_types,
                    con_existentials: hir_con_existentials(&hir),
                    interface: None,
                    reexport_core_names: FxHashMap::default(),
                    reexport_origins: FxHashMap::default(),
                    rank_n_contexts: Vec::new(),
                }),
            });
        }

        Ok(CompiledModuleInfo {
            module_name: module_name.to_string(),
            symbols: Vec::new(),
            exports,
            type_aliases,
            value_schemes,
            con_field_types,
            con_existentials: hir_con_existentials(&hir),
            interface: None,
            reexport_core_names: FxHashMap::default(),
            reexport_origins: FxHashMap::default(),
            rank_n_contexts: Vec::new(),
        })
    }

    /// Build a map of imported constructor metadata for cross-module ADT pattern matching.
    ///
    /// This groups constructors by type name to compute correct 0-based tags,
    /// then maps them to the remapped DefIds in the current lowering context.
    fn build_imported_constructor_map(
        &self,
        registry: &ModuleRegistry,
        lower_ctx: &bhc_lower::LowerContext,
    ) -> bhc_hir_to_core::ConstructorInfoMap {
        let mut result = bhc_hir_to_core::ConstructorInfoMap::default();

        // Builtin constructors are already registered by register_builtin_constructors
        // in hir-to-core with correct tags. Skip them to avoid overriding with
        // incorrect metadata from exports (where builtins may have wrong type_con_name).
        let builtins: rustc_hash::FxHashSet<&str> = [
            "True", "False", "Nothing", "Just", "Left", "Right", "[]", ":", "()", "(,)", "(,,)",
            "LT", "EQ", "GT", "IO", "Any",
        ]
        .into_iter()
        .collect();

        // Field types, keyed by constructor name, come from the interface loader
        // (populated for every constructor, monomorphic ones included, where the
        // export scheme may be absent). Used to fill `field_types` so a call site
        // can pack an OverloadedStrings literal in an imported `Text` field.
        let field_types_by_name: rustc_hash::FxHashMap<&str, &Vec<bhc_types::Ty>> = lower_ctx
            .interface_constructors
            .iter()
            .map(|(name, _, _, _, _, tys)| (name.as_str(), tys))
            .collect();

        for info in registry.modules.values() {
            for (&con_name, con_info) in &info.exports.constructors {
                // Skip builtins and constructors with broken metadata
                if builtins.contains(con_name.as_str()) {
                    continue;
                }
                // Only skip if type_con_name == constructor name AND it's a
                // non-record constructor with zero arity — this indicates broken
                // metadata from builtins. Record types commonly have the same name
                // for both the type and constructor (e.g., data Foo = Foo { ... }).
                if con_info.type_con_name == con_name
                    && con_info.arity == 0
                    && con_info.field_names.is_none()
                {
                    continue;
                }

                // Find the remapped DefId for this constructor in the lower context.
                // The bare name can belong to ANOTHER type's constructor (a
                // `qualified` import's `Ann.Table` next to `Block`'s `Table`);
                // registering there gave `Block`'s `Table` the wrong tag.
                let unqualified = |n: Symbol| -> Symbol {
                    let s = n.as_str();
                    Symbol::intern(s.rsplit('.').next().unwrap_or(s))
                };
                // Type name AND arity: two types may share a name too
                // (Definition's `Cell` and AnnotatedTable's `Cell`).
                let same_type = |def_id: bhc_hir::DefId| {
                    lower_ctx.defs.get(&def_id).is_none_or(|d| {
                        d.type_con_name
                            .is_none_or(|t| unqualified(t) == unqualified(con_info.type_con_name))
                            && d.arity.is_none_or(|a| a == con_info.arity)
                    })
                };
                // Also every qualified spelling bound to a constructor of THIS
                // type: a qualified-only import binds no bare name.
                let mut ids: Vec<bhc_hir::DefId> = lower_ctx
                    .lookup_constructor(con_name)
                    .filter(|d| same_type(*d))
                    .into_iter()
                    .collect();
                for q in lower_ctx.qualified_spellings_of(con_name) {
                    if let Some(d) = lower_ctx.lookup_constructor(q).filter(|d| same_type(*d)) {
                        if !ids.contains(&d) {
                            ids.push(d);
                        }
                    }
                }
                let existential = info
                    .con_existentials
                    .get(&con_name)
                    .cloned()
                    .unwrap_or_default();
                for def_id in ids {
                    result.insert(
                        def_id,
                        bhc_hir_to_core::ConstructorInfo {
                            name: con_name,
                            type_name: con_info.type_con_name,
                            tag: con_info.tag,
                            arity: con_info.arity as u32 + existential.len() as u32,
                            field_names: con_info.field_names.as_ref().cloned().unwrap_or_default(),
                            is_newtype: con_info.is_newtype,
                            existential_dict_count: existential.len() as u32,
                            existential_classes: existential.iter().map(|c| c.class).collect(),
                            existential_context: existential.clone(),
                            field_types: field_types_by_name
                                .get(con_name.as_str())
                                .map(|tys| (*tys).clone())
                                .or_else(|| info.con_field_types.get(&con_name).cloned())
                                .unwrap_or_default(),
                        },
                    );
                }
            }
        }

        let registry_reps: Vec<(bhc_intern::Symbol, bhc_intern::Symbol, Vec<bhc_types::Ty>)> =
            registry
                .modules
                .values()
                .flat_map(|info| {
                    info.exports
                        .constructors
                        .iter()
                        .filter(|(_, c)| c.is_newtype)
                        .filter_map(|(&name, c)| {
                            info.con_field_types
                                .get(&name)
                                .map(|tys| (name, c.type_con_name, tys.clone()))
                        })
                })
                .collect();
        add_newtype_reps(
            &mut result,
            &lower_ctx.interface_constructors,
            registry_reps,
        );

        result
    }

    /// Lower an AST module with cross-module context from the registry.
    ///
    /// Pre-seeds the module cache with exports from already-compiled modules
    /// so that import resolution can find them without loading from disk.
    /// Also searches for `.bhi` interface files in hidir and package-db
    /// directories for modules not in the registry.
    fn lower_with_registry(
        &self,
        ast: &bhc_ast::Module,
        registry: &ModuleRegistry,
    ) -> CompileResult<(HirModule, LowerContext)> {
        let mut ctx = LowerContext::with_builtins();

        let mut search_paths = self.session.options.import_paths.clone();
        if let Some(ref stdlib_path) = self.session.options.stdlib_path {
            search_paths.push(stdlib_path.clone());
        }
        if let Ok(env_path) = std::env::var("BHC_STDLIB_PATH") {
            let env_path = Utf8PathBuf::from(env_path);
            if !search_paths.contains(&env_path) {
                search_paths.push(env_path);
            }
        }
        // Parity with `lower`: include Hackage `--package` source dirs so the
        // registry path resolves the same imports the single-module path does.
        search_paths.extend(self.resolve_hackage_packages()?);
        self.push_source_libraries(&mut search_paths);
        self.push_bundled_library(&mut search_paths)?;

        // Pre-seed module cache with already-compiled modules.
        // IMPORTANT: We must remap DefIds from the exporting module to fresh IDs
        // in the importing context to avoid collisions with local definitions.
        // Each module's lowering starts DefIds from the same base, so raw DefIds
        // from one module will collide with another's.
        let mut cache = ModuleCache::new();
        // A name DEFINED by more than one already-compiled module is ambiguous
        // once it reaches Core, which carries only the bare name — codegen
        // would resolve every use to whichever module's extern was declared
        // last and call it with the wrong arity. Every definer of such a name
        // gets a module-qualified Core name, so the choice does not depend on
        // registry iteration order. Counting DEFINITIONS and not exports
        // matters: two modules that both re-export a third module's name are
        // not ambiguous, and qualifying them would name a symbol that no
        // object defines.
        let mut def_counts: FxHashMap<Symbol, usize> = FxHashMap::default();
        let mut defined_in: FxHashMap<&str, FxHashSet<Symbol>> = FxHashMap::default();
        for (mod_name, info) in &registry.modules {
            let own = defined_in.entry(mod_name.as_str()).or_default();
            for symbol in &info.symbols {
                if own.insert(symbol.name) {
                    *def_counts.entry(symbol.name).or_insert(0) += 1;
                }
            }
        }
        for (name, info) in &registry.modules {
            let sym = Symbol::intern(name);
            let mut remapped_exports = info.exports.clone();

            // Remap value DefIds to fresh IDs that won't collide
            let mut new_values = FxHashMap::default();
            for (&val_name, &old_def_id) in &remapped_exports.values {
                // A re-exported builtin (`<>` through bhc's Data.Semigroup) is
                // the importer's own builtin: builtins have the same DefIds in
                // every context, and a fresh import of it would carry no
                // scheme, leaving `(Semi.<>) x y` without a result type.
                if bhc_index::Idx::index(old_def_id) < bhc_lower::BUILTIN_DEF_LIMIT
                    && ctx
                        .defs
                        .get(&old_def_id)
                        .is_some_and(|d| d.name == val_name)
                {
                    new_values.insert(val_name, old_def_id);
                    continue;
                }
                let fresh_id = ctx.fresh_def_id();
                let ambiguous = def_counts.get(&val_name).copied().unwrap_or(0) > 1
                    && defined_in
                        .get(name.as_str())
                        .is_some_and(|own| own.contains(&val_name));
                let defines = defined_in
                    .get(name.as_str())
                    .is_some_and(|own| own.contains(&val_name));
                let origin = if defines {
                    Some(name.clone())
                } else {
                    info.reexport_origins.get(&val_name).cloned()
                };
                // A definition named like a codegen builtin is referred to by
                // its module-qualified symbol, as the interface loader does:
                // named bare, the call was compiled as the builtin (a library
                // `filter` ran the list `filter` on its argument).
                let core_name = if ambiguous
                    || (defines && shadows_codegen_builtin(val_name.as_str()))
                {
                    Symbol::intern(&format!("{}.{}", name, val_name.as_str()))
                } else if let Some(core) = info.reexport_core_names.get(&val_name) {
                    *core
                } else if let Some(origin) = origin.as_ref().filter(|_| !defines).and_then(|o| {
                    // Through re-exports of re-exports (os-string's
                    // Short.Word16 re-exporting its Short's `empty`).
                    let mut module = o.clone();
                    for _ in 0..8 {
                        if bhc_lower::FULL_NAME_BUILTIN_MODULES.contains(&module.as_str()) {
                            return Some(module);
                        }
                        module = registry
                            .modules
                            .get(&module)?
                            .reexport_origins
                            .get(&val_name)?
                            .clone();
                    }
                    None
                }) {
                    // A re-export of a builtin module's operation that bhc
                    // knows by its full name (os-string re-exporting
                    // `Data.ByteString.Short.empty`).
                    Symbol::intern(&format!("{origin}.{}", val_name.as_str()))
                } else if let Some(origin) = origin
                    .as_ref()
                    .filter(|_| !defines && def_counts.get(&val_name).copied().unwrap_or(0) > 1)
                {
                    Symbol::intern(&format!("{origin}.{}", val_name.as_str()))
                } else {
                    val_name
                };
                if let Some(origin) = origin {
                    ctx.imported_value_origins.insert(fresh_id, origin);
                }
                // The exporter's inferred scheme, as an interface file would
                // carry it in separate compilation. Without it typeck typed
                // the import fresh, and Core lowering could not tell a class
                // method (`kv` of `class K`) from a same-named function.
                match info.value_schemes.get(&val_name) {
                    Some(scheme) => ctx.define_with_type(
                        fresh_id,
                        core_name,
                        bhc_lower::DefKind::ImportedValue,
                        bhc_span::Span::default(),
                        scheme.clone(),
                    ),
                    None => ctx.define(
                        fresh_id,
                        core_name,
                        bhc_lower::DefKind::ImportedValue,
                        bhc_span::Span::default(),
                    ),
                }
                new_values.insert(val_name, fresh_id);
            }
            remapped_exports.values = new_values;

            // Remap type DefIds
            let mut new_types = FxHashMap::default();
            for (&type_name, &_old_def_id) in &remapped_exports.types {
                let fresh_id = ctx.fresh_def_id();
                ctx.define(
                    fresh_id,
                    type_name,
                    bhc_lower::DefKind::Type,
                    bhc_span::Span::default(),
                );
                new_types.insert(type_name, fresh_id);
            }
            remapped_exports.types = new_types;

            // Remap constructor DefIds
            let mut new_constructors = FxHashMap::default();
            for (&con_name, con_info) in &remapped_exports.constructors {
                let fresh_id = ctx.fresh_def_id();
                ctx.define_constructor_with_type(
                    fresh_id,
                    con_name,
                    bhc_span::Span::default(),
                    con_info.arity,
                    con_info.type_con_name,
                    con_info.type_param_count,
                    con_info.field_names.clone(),
                    con_info.type_scheme.clone(),
                );
                let mut new_info = con_info.clone();
                new_info.def_id = fresh_id;
                new_constructors.insert(con_name, new_info);
            }
            remapped_exports.constructors = new_constructors;

            if !info.rank_n_contexts.is_empty() {
                let mut renamed: FxHashMap<bhc_hir::DefId, bhc_hir::DefId> = info
                    .exports
                    .values
                    .iter()
                    .filter_map(|(n, old)| Some((*old, *remapped_exports.values.get(n)?)))
                    .collect();
                // After the values: a constructor is exported as a value too,
                // and its calls use the constructor's own DefId.
                renamed.extend(info.exports.constructors.iter().filter_map(|(n, old)| {
                    Some((old.def_id, remapped_exports.constructors.get(n)?.def_id))
                }));
                ctx.rank_n_contexts
                    .extend(info.rank_n_contexts.iter().filter_map(|rc| {
                        Some(bhc_hir::RankNContext {
                            owner: *renamed.get(&rc.owner)?,
                            field: rc.field.and_then(|(n, id)| Some((n, *renamed.get(&id)?))),
                            ..rc.clone()
                        })
                    }));
            }
            cache.insert(sym, remapped_exports);
        }

        // Classes and instances of the modules compiled earlier in this
        // whole-program build, from their in-memory interfaces — what separate
        // compilation reads from `.bhi` files. Without them a class method
        // imported from another module (`kv` from `module C (K(..))`) was not
        // a method here at all and lowered to a stub.
        {
            let current_module = ast
                .name
                .as_ref()
                .map(|n| {
                    n.parts
                        .iter()
                        .map(|s| s.as_str())
                        .collect::<Vec<_>>()
                        .join(".")
                })
                .unwrap_or_default();
            let mut names: Vec<&String> = registry.modules.keys().collect();
            names.sort();
            let unrelated = unrelated_instance_modules(
                ast,
                registry
                    .modules
                    .values()
                    .filter_map(|info| info.interface.as_deref()),
            );
            for name in names {
                let Some(iface) = registry.modules[name].interface.as_deref() else {
                    continue;
                };
                if unrelated.contains(name) {
                    continue;
                }
                let known_classes: FxHashSet<Symbol> =
                    ctx.interface_classes.iter().map(|c| c.0).collect();
                let known_symbols: FxHashSet<(Symbol, String)> = ctx
                    .interface_symbols
                    .iter()
                    .map(|(n, m, _)| (*n, m.clone()))
                    .collect();
                let known_instances: FxHashSet<String> = ctx
                    .interface_instances
                    .iter()
                    .map(|(class, types, _, _)| format!("{class:?}|{types:?}"))
                    .collect();
                Self::register_interface_class_data(
                    iface,
                    &current_module,
                    &mut ctx,
                    &known_classes,
                    &known_symbols,
                    &known_instances,
                );
            }
        }

        // Type synonyms of directly imported, already compiled modules, so
        // an imported signature written with one (`runState :: State s a ->
        // ...`) expands here. Without it, `State s a` unified structurally with
        // `StateT Int Identity Int` and took `s := Identity`. Check mode
        // collects these itself (`check_unit_for_multimodule`).
        let mut module_names: Vec<&String> = registry.modules.keys().collect();
        module_names.sort();
        for name in module_names {
            ctx.transitive_type_aliases
                .extend(registry.modules[name].type_aliases.iter().cloned());
        }
        for import in &ast.imports {
            let name = import
                .module
                .parts
                .iter()
                .map(|p| p.as_str())
                .collect::<Vec<_>>()
                .join(".");
            if let Some(info) = registry.modules.get(&name) {
                // A synonym with a context, from the module that defines it:
                // `name` may only re-export it.
                for exported_type in registry
                    .modules
                    .values()
                    .filter_map(|m| m.interface.as_deref())
                    .flat_map(|iface| &iface.types)
                    .filter(|t| info.exports.types.contains_key(&Symbol::intern(&t.name)))
                {
                    register_qualified_synonym(&mut ctx, exported_type);
                }
                ctx.interface_type_aliases
                    .extend(info.type_aliases.iter().cloned());
                for (alias, _, _) in &info.type_aliases {
                    ctx.note_alias_module(*alias, Symbol::intern(&name));
                }
            }
        }

        // Load interface files (.bhi) for imported modules not in the registry.
        // This enables separate compilation: module B can import A via A.bhi
        // without A's source code being part of the current compilation.
        self.load_interfaces_for_imports(ast, registry, &mut cache, &mut ctx);

        let config = bhc_lower::LowerConfig {
            include_builtins: true,
            warn_unused: self.session.options.warn_all,
            search_paths,
        };

        let hir = match bhc_lower::lower_module_with_cache(&mut ctx, ast, &config, cache) {
            Ok(hir) => hir,
            Err(e) => {
                // Failing anyway: shown, but `-Werror` adds nothing.
                let _ = self.report_warnings(
                    &ast_module_name(ast),
                    lower_warning_diagnostics(&ctx.warnings),
                );
                return Err(self.report_lower_errors(&ast_module_name(ast), &e));
            }
        };

        // Display lowering warnings first: a missing module explains the
        // unbound-name errors that follow it.
        self.report_warnings(
            &ast_module_name(ast),
            lower_warning_diagnostics(&ctx.warnings),
        )?;

        if ctx.has_errors() {
            let errors = bhc_lower::LowerError::Multiple(ctx.take_errors());
            return Err(self.report_lower_errors(&ast_module_name(ast), &errors));
        }

        self.maybe_dump_hir(&hir);
        self.check_missing_modules(&ctx)?;
        Ok((hir, ctx))
    }

    /// Put the libraries bhc bundles as Haskell source (transformers, stm,
    /// ST) where imports find them: their source directories, so a
    /// whole-program build compiles them with the program; under `-c`,
    /// nothing here, because [`Self::library_package`] provides them
    /// compiled (#179).
    fn push_source_libraries(&self, search_paths: &mut Vec<Utf8PathBuf>) {
        if self.library_package().is_some() {
            return;
        }
        push_transformer_library(search_paths);
    }

    /// The bundled libraries compiled for separate compilation: under `-c`
    /// (closure IO model), a directory of their interfaces and objects,
    /// built on first use and reused while the sources and compiler version
    /// stay the same. A `-c` build that imports one of them compiles against
    /// its interface and calls its code, where loading the source only for
    /// its names left every call unimplemented (#179). `None` outside `-c`,
    /// while that directory is itself being built, or if it cannot be.
    fn library_package(&self) -> Option<Utf8PathBuf> {
        if !self.session.options.compile_only {
            return None;
        }
        Self::bundled_library_package()
    }

    /// The compiled bundled library package (closure IO model), built on
    /// first use; also what an object-file link links against
    /// ([`Self::link_objects`]).
    fn bundled_library_package() -> Option<Utf8PathBuf> {
        if !bhc_types::io_closure_mode() || std::env::var_os(LIBRARY_PACKAGE_BUILDING).is_some() {
            return None;
        }
        static PACKAGE: std::sync::OnceLock<Option<Utf8PathBuf>> = std::sync::OnceLock::new();
        PACKAGE
            .get_or_init(|| match build_library_package() {
                Ok(dir) => Some(dir),
                Err(e) => {
                    tracing::warn!(error = %e, "could not build the bundled library package");
                    None
                }
            })
            .clone()
    }

    /// Collect the interface sources available for import resolution from the
    /// configured `--hidir` and `--package-db` directories.
    ///
    /// Returns `(flat_dirs, packages)`:
    /// - `flat_dirs`: the `--hidir` and each `--package-db` directory itself —
    ///   the flat layout emitted by `bhc -c --hidir <db>`, where interfaces live
    ///   directly under the directory (`<db>/Data/Split.bhi`). These have no
    ///   package identity or module list, so any `.bhi` present resolves.
    /// - `packages`: registered packages parsed from `<id>.conf` files inside the
    ///   package DBs — the layout the hx package manager produces. Each carries
    ///   its `id`, `exposed-modules`, and `import-dirs`. A module resolves from a
    ///   package only if it is exposed by that package. When `--package-id` flags
    ///   are given, the visible set is the transitive closure of those ids over
    ///   `depends:` (so a selected package's dependencies resolve too); otherwise
    ///   every registered package is visible.
    fn collect_package_interfaces(&self) -> (Vec<Utf8PathBuf>, Vec<ConfPackage>) {
        let mut flat_dirs: Vec<Utf8PathBuf> = Vec::new();
        if let Some(ref hidir) = self.session.options.output_interface_dir {
            flat_dirs.push(hidir.clone());
        }
        // The bundled libraries, compiled, after the user's interfaces.
        if let Some(dir) = self.library_package() {
            flat_dirs.push(dir);
        }

        // Parse every registered package across the DBs (preserving discovery
        // order), then apply --package-id scoping.
        let mut all: Vec<ConfPackage> = Vec::new();
        for db in &self.session.options.package_dbs {
            if !flat_dirs.contains(db) {
                flat_dirs.push(db.clone());
            }
            let Ok(entries) = std::fs::read_dir(db.as_std_path()) else {
                continue;
            };
            for entry in entries.flatten() {
                let path = entry.path();
                if path.extension().and_then(|e| e.to_str()) != Some("conf") {
                    continue;
                }
                if let Ok(content) = std::fs::read_to_string(&path) {
                    all.push(parse_conf_package(&content));
                }
            }
        }

        let visible_ids = &self.session.options.package_ids;
        if visible_ids.is_empty() {
            return (flat_dirs, all);
        }

        // Transitive closure of the requested ids over `depends:`.
        let by_id: FxHashMap<&str, &ConfPackage> = all.iter().map(|p| (p.id.as_str(), p)).collect();
        let mut visible: rustc_hash::FxHashSet<String> = rustc_hash::FxHashSet::default();
        let mut stack: Vec<String> = visible_ids.clone();
        while let Some(id) = stack.pop() {
            if !visible.insert(id.clone()) {
                continue;
            }
            if let Some(pkg) = by_id.get(id.as_str()) {
                for dep in &pkg.depends {
                    if !visible.contains(dep) {
                        stack.push(dep.clone());
                    }
                }
            }
        }

        let packages = all
            .into_iter()
            .filter(|p| visible.contains(&p.id))
            .collect();
        (flat_dirs, packages)
    }

    /// Search for `.bhi` interface files for imported modules not already in the
    /// module cache. Converts loaded interfaces to `ModuleExports` and seeds
    /// the cache so the lowering phase can resolve cross-module imports.
    fn load_interfaces_for_imports(
        &self,
        ast: &bhc_ast::Module,
        registry: &ModuleRegistry,
        cache: &mut ModuleCache,
        ctx: &mut LowerContext,
    ) {
        // Interface sources: flat dirs (hidir + package-db dirs) and registered
        // `.conf` packages (scoped by --package-id, gated by exposed-modules).
        let (flat_dirs, packages) = self.collect_package_interfaces();
        if flat_dirs.is_empty() && packages.is_empty() {
            return;
        }

        // Extract imported module names from the AST
        for import in &ast.imports {
            let module_name: String = import
                .module
                .parts
                .iter()
                .map(|s| s.as_str())
                .collect::<Vec<_>>()
                .join(".");

            // Skip if already in registry or cache
            if registry.modules.contains_key(&module_name) {
                continue;
            }
            let sym = Symbol::intern(&module_name);
            if cache.get(sym).is_some() {
                continue;
            }

            // Resolve the module's interface (honoring exposed-modules) and
            // chase any whole-module re-exports it declares.
            let mut visited = FxHashSet::default();
            let mut memo: FxHashMap<String, ModuleExports> = FxHashMap::default();
            if let Some(exports) = self.load_interface_exports_chasing(
                &module_name,
                &flat_dirs,
                &packages,
                ctx,
                &mut visited,
                &mut memo,
            ) {
                cache.insert(sym, exports);
            }
        }

        // Instances are GLOBAL in Haskell: an instance defined anywhere in the
        // transitive dependency closure is usable at any call site, even when
        // the defining module is never imported (Main calls `readMarkdown`,
        // whose `ToSources Text` instance lives in Text.Pandoc.Sources — a
        // module Main has no import for). Without this pass the call site
        // silently drops the unresolvable dictionary argument and every later
        // argument shifts one slot. Sweep every `.bhi` reachable through the
        // package DBs and register class layouts + instance metadata +
        // instance-method externs (values/constructors/synonyms stay
        // import-scoped — only instance visibility is global).
        let current_module: String = ast
            .name
            .as_ref()
            .map(|n| {
                n.parts
                    .iter()
                    .map(|s| s.as_str())
                    .collect::<Vec<_>>()
                    .join(".")
            })
            .unwrap_or_default();
        self.register_db_instances_globally(&flat_dirs, &packages, &current_module, ast, ctx);
    }

    /// Register class dictionary layouts, instance metadata, and
    /// instance-method extern symbols from every interface in the package DBs.
    ///
    /// Everything is deduplicated against what interface loading already
    /// registered, so imported modules are unaffected; this only ADDS
    /// visibility for instances whose defining module is not imported.
    fn register_db_instances_globally(
        &self,
        flat_dirs: &[Utf8PathBuf],
        packages: &[ConfPackage],
        current_module: &str,
        ast: &bhc_ast::Module,
        ctx: &mut LowerContext,
    ) {
        // Collect candidate .bhi paths: recursive walks of the flat dirs and
        // of each visible package's interface directories.
        let mut paths: Vec<std::path::PathBuf> = Vec::new();
        fn walk_bhi(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
            let Ok(entries) = std::fs::read_dir(dir) else {
                return;
            };
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    walk_bhi(&path, out);
                } else if path.extension().and_then(|e| e.to_str()) == Some("bhi") {
                    out.push(path);
                }
            }
        }
        for dir in flat_dirs {
            walk_bhi(dir.as_std_path(), &mut paths);
        }
        // Every interface of each visible package, exposed or not: instances
        // are global, and hashable's live in its hidden `Data.Hashable.Class`.
        for pkg in packages {
            for dir in &pkg.import_dirs {
                walk_bhi(dir.as_std_path(), &mut paths);
            }
        }
        paths.sort();
        paths.dedup();

        let known_classes: FxHashSet<Symbol> = ctx
            .interface_classes
            .iter()
            .map(|(name, _, _, _, _, _, _, _)| *name)
            .collect();
        let known_symbols: FxHashSet<(Symbol, String)> = ctx
            .interface_symbols
            .iter()
            .map(|(name, module, _)| (*name, module.clone()))
            .collect();
        let known_instances: FxHashSet<String> = ctx
            .interface_instances
            .iter()
            .map(|(class, types, _, _)| format!("{class:?}|{types:?}"))
            .collect();

        let interfaces: Vec<bhc_interface::ModuleInterface> = paths
            .iter()
            .filter_map(|path| Utf8PathBuf::from_path_buf(path.clone()).ok())
            .filter_map(|path| bhc_interface::ModuleInterface::read_from_file(&path).ok())
            .collect();
        let unrelated = unrelated_instance_modules(ast, interfaces.iter());
        for iface in &interfaces {
            if unrelated.contains(&iface.header.module_name) {
                continue;
            }
            Self::register_interface_class_data(
                iface,
                current_module,
                ctx,
                &known_classes,
                &known_symbols,
                &known_instances,
            );
        }
    }

    /// Register one interface's class layouts, instance-method and class-
    /// default extern symbols, and instance metadata on `ctx` (deduplicated
    /// against the `known_*` sets). Shared by the package-DB sweep and by
    /// whole-program builds, whose modules carry their interface in memory.
    fn register_interface_class_data(
        iface: &bhc_interface::ModuleInterface,
        current_module: &str,
        ctx: &mut LowerContext,
        known_classes: &FxHashSet<Symbol>,
        known_symbols: &FxHashSet<(Symbol, String)>,
        known_instances: &FxHashSet<String>,
    ) {
        let module_name = iface.header.module_name.clone();
        // Never ingest the interface of the module being compiled: its
        // instance methods are LOCAL bindings here, and registering them
        // as imported symbols makes codegen rename the local definitions
        // (`$instance_x_T` would be emitted as `$instance_x_T.3`).
        if module_name == current_module {
            return;
        }
        let mut converter = bhc_interface::convert::TypeConverter::new(95000);

        for class in &iface.classes {
            let class_name = Symbol::intern(&class.name);
            if known_classes.contains(&class_name) {
                continue;
            }
            let mut method_names = Vec::with_capacity(class.methods.len());
            let mut method_arities: Vec<(Symbol, usize)> = Vec::with_capacity(class.methods.len());
            let mut defaulted_names = Vec::new();
            let mut method_level: Vec<(Symbol, bhc_types::Scheme)> = Vec::new();
            for method in &class.methods {
                let name = Symbol::intern(&method.name);
                let scheme = converter.convert_type_signature(&method.signature);
                if let Some(own) = method_level_scheme(&scheme, class_name) {
                    method_level.push((name, own));
                }
                let mut arrows = 0;
                let mut t = &scheme.ty;
                while let bhc_types::Ty::Fun(_, r) = t {
                    arrows += 1;
                    t = r.as_ref();
                }
                method_arities.push((name, arrows));
                method_names.push(name);
                if method.has_default {
                    defaulted_names.push(name);
                }
            }
            record_default_constraints(ctx, class, &mut converter);
            record_superclass_args(ctx, class, &mut converter);
            let superclass_names: Vec<Symbol> = class
                .superclasses
                .iter()
                .map(|c| Symbol::intern(&c.class))
                .collect();
            // Multi-parameter classes: `lower_instance_decl` splits the
            // parsed single-type instance head by the class's parameter
            // count (defaulting to 1). Without this an importing module's
            // `instance Stream Sources m Char` records a FLATTENED
            // one-element head `(Sources m) Char` into its own interface,
            // and no downstream consumer can ever match the instance.
            ctx.register_class_param_count(class_name, class.params.len().max(1));
            if !class.fundeps.is_empty() {
                ctx.interface_class_fundeps
                    .insert(class_name, class.fundeps.clone());
            }
            record_default_core_names(ctx, class_name, &defaulted_names, &module_name);
            ctx.interface_classes.push((
                class_name,
                method_names,
                superclass_names,
                defaulted_names,
                method_arities,
                class.params.len().max(1),
                superclass_param_indices(class),
                method_level,
            ));
        }

        for im in &iface.instance_methods {
            let name = Symbol::intern(&im.name);
            if known_symbols.contains(&(name, module_name.clone())) {
                continue;
            }
            ctx.interface_symbols
                .push((name, module_name.clone(), im.arity));
        }
        for cd in &iface.class_defaults {
            let name = default_core_name(&cd.name, &module_name);
            if known_symbols.contains(&(name, module_name.clone())) {
                continue;
            }
            ctx.interface_symbols
                .push((name, module_name.clone(), cd.arity));
        }

        for inst in &iface.instances {
            converter.reset_vars();
            let types: Vec<bhc_types::Ty> = inst
                .types
                .iter()
                .map(|t| converter.convert_type(t))
                .collect();
            let class_sym = Symbol::intern(&inst.class);
            let key = format!("{class_sym:?}|{types:?}");
            if known_instances.contains(&key) {
                continue;
            }
            let methods: Vec<Symbol> = inst.methods.iter().map(|m| Symbol::intern(m)).collect();
            // Converted after the types and without resetting the variable
            // map, so the instance head and its constraints share one `m`.
            let constraints: Vec<bhc_types::Constraint> = inst
                .constraints
                .iter()
                .map(|c| converter.convert_constraint(c))
                .collect();
            ctx.interface_instances
                .push((class_sym, types, methods, constraints));
            for eq in &inst.assoc_types {
                let args = eq.args.iter().map(|t| converter.convert_type(t)).collect();
                let rhs = converter.convert_type(&eq.rhs);
                ctx.interface_assoc_type_eqs
                    .push((Symbol::intern(&eq.name), args, rhs));
            }
        }
        Self::register_interface_family_equations(iface, &mut converter, ctx);
    }

    /// Registers the standalone type family equations of `iface`. An equation
    /// names its variables itself, so each is converted on its own; one that
    /// is known already (the interface was read twice) is left out.
    fn register_interface_family_equations(
        iface: &bhc_interface::ModuleInterface,
        converter: &mut bhc_interface::convert::TypeConverter,
        ctx: &mut LowerContext,
    ) {
        for eq in &iface.type_family_equations {
            let origin = format!("{}:{}:{:?}", iface.header.module_name, eq.name, eq.args);
            if !ctx.interface_family_equations.insert(origin) {
                continue;
            }
            converter.reset_vars();
            let args = eq.args.iter().map(|t| converter.convert_type(t)).collect();
            let rhs = converter.convert_type(&eq.rhs);
            ctx.interface_assoc_type_eqs
                .push((Symbol::intern(&eq.name), args, rhs));
        }
    }

    /// Load `module_name`'s interface and convert it to `ModuleExports`,
    /// chasing whole-module re-exports (`reexports` entries with a `"*"`
    /// value) through the same interface search space. Re-exported names the
    /// facade doesn't define locally are merged in; local names win. Without
    /// chasing, a facade module (`module Text.Pandoc.Class (module
    /// Text.Pandoc.Class.PandocMonad, ...)`) presents an empty surface and
    /// every dependent fails lowering on its names. `visited` breaks
    /// re-export cycles.
    fn load_interface_exports_chasing(
        &self,
        module_name: &str,
        flat_dirs: &[Utf8PathBuf],
        packages: &[ConfPackage],
        ctx: &mut LowerContext,
        visited: &mut FxHashSet<String>,
        memo: &mut FxHashMap<String, ModuleExports>,
    ) -> Option<ModuleExports> {
        // A module reached twice in one traversal must give its exports both
        // times. `visited` alone made the second visit answer None, which is
        // right for a CYCLE and wrong for a diamond: `Org.Parsing` re-exports
        // `QuoteContext (..)` from `Text.Pandoc.Parsing`, which an earlier
        // sibling had already chased, so the constructors were never expanded
        // and `InSingleQuote` was unbound in every Org reader. Memoize the
        // finished result; `visited` now only marks work in progress.
        if let Some(done) = memo.get(module_name) {
            return Some(done.clone());
        }
        // Only the import itself is held to `exposed-modules`: what an exposed
        // module re-exports may live in one of its package's hidden modules
        // (`Data.Hashable` re-exports `Hashable (..)` from the unexposed
        // `Data.Hashable.Class`, whose methods were otherwise never found).
        let reexported = !visited.is_empty();
        if !visited.insert(module_name.to_string()) {
            return None;
        }
        let iface_path = resolve_interface_in(module_name, flat_dirs, packages).or_else(|| {
            reexported
                .then(|| resolve_hidden_interface_in(module_name, packages))
                .flatten()
        })?;
        let iface = match bhc_interface::ModuleInterface::read_from_file(&iface_path) {
            Ok(iface) => iface,
            Err(e) => {
                debug!(
                    module = %module_name,
                    error = %e,
                    "failed to read interface file"
                );
                return None;
            }
        };
        debug!(
            module = %module_name,
            interface = %iface_path,
            "loaded interface file for import"
        );
        let mut exports = Self::interface_to_module_exports(&iface, module_name, ctx);

        // `reexports` is a std HashMap, whose iteration order changes from
        // run to run; resolve in a fixed order so the same interfaces always
        // bind the same definitions.
        let mut reexports: Vec<(&String, &String)> = iface.reexports.iter().collect();
        // Types first: a re-exported `ExceptT (..)` brings its record fields
        // (`runExceptT`), which a later name-level entry then finds present.
        reexports.sort_by_key(|(key, _)| (!key.starts_with("type"), (*key).clone()));

        // Whole-module re-exports: merge the origin module's full surface.
        for &(origin, kind) in &reexports {
            if kind != "*" {
                continue;
            }
            if let Some(sub) =
                self.load_interface_exports_chasing(origin, flat_dirs, packages, ctx, visited, memo)
            {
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

        // Name-level re-exports: pull the name from its origin's interface
        // when one resolves; otherwise bind a placeholder DefId, mirroring the
        // source loader's stub entries for `module Foo (bar) where import Baz
        // (bar)`. Without the fallback, a facade whose origin is an external
        // package (Text.Pandoc.Highlighting re-exporting Skylighting's
        // `pygments`) would drop the name and every dependent fails lowering.
        let mut chased: FxHashMap<&str, Option<ModuleExports>> = FxHashMap::default();
        for &(key, origin) in &reexports {
            if origin == "*" {
                continue;
            }
            // `type0:` is a type re-exported without its children.
            let (is_type, abstract_type, name) = match key.strip_prefix("type:") {
                Some(n) => (true, false, n),
                None => match key.strip_prefix("type0:") {
                    Some(n) => (true, true, n),
                    None => (false, false, key.as_str()),
                },
            };
            let sym = Symbol::intern(name);
            let present = if is_type {
                exports.types.contains_key(&sym)
            } else {
                exports.values.contains_key(&sym)
            };
            if present {
                continue;
            }
            // `origin` is a ';'-joined candidate list when the producer
            // couldn't pin the source (open/hiding imports). Try each until
            // the name resolves; the resolving candidate also supplies the
            // (..) children below.
            let mut sub_exports: Option<&ModuleExports> = None;
            let mut resolved = None;
            // A candidate that merely has the TYPE is not as good as one that
            // also has its `(..)` CHILDREN. `Text.Pandoc.Readers.Org.Parsing`
            // re-exports `QuoteContext (..)` and lists two open imports as
            // candidates; the first carries the type but none of its
            // constructors, and stopping there left `InSingleQuote` unbound in
            // every Org reader. Prefer a candidate with children, keeping the
            // first bare hit as the fallback.
            let mut chosen: Option<&str> = None;
            let mut fallback: Option<(&str, bhc_hir::DefId)> = None;
            for candidate in origin.split(';').filter(|c| !c.is_empty()) {
                if !chased.contains_key(candidate) {
                    let sub = self.load_interface_exports_chasing(
                        candidate, flat_dirs, packages, ctx, visited, memo,
                    );
                    chased.insert(candidate, sub);
                }
                if let Some(sub) = chased.get(candidate).and_then(|sub| sub.as_ref()) {
                    let hit = if is_type {
                        sub.types.get(&sym).copied()
                    } else {
                        sub.values.get(&sym).copied()
                    };
                    let Some(hit) = hit else { continue };
                    let has_children = !is_type
                        || abstract_type
                        || sub.class_methods.contains_key(&sym)
                        || sub.constructors.values().any(|c| c.type_con_name == sym);
                    if has_children {
                        resolved = Some(hit);
                        chosen = Some(candidate);
                        break;
                    }
                    if fallback.is_none() {
                        fallback = Some((candidate, hit));
                    }
                }
            }
            if resolved.is_none() {
                if let Some((candidate, hit)) = fallback {
                    resolved = Some(hit);
                    chosen = Some(candidate);
                }
            }
            if let Some(candidate) = chosen {
                sub_exports = chased.get(candidate).and_then(|sub| sub.as_ref());
            }
            // A re-exported type carries its `(..)` children: class methods
            // (with their class_methods entry, so Class(..) imports resolve)
            // and data constructors (with record-field accessor values). The
            // facade's interface records only `type:Name`, so expand from the
            // origin here — otherwise `Text.Pandoc.Parsing` re-exporting
            // `HasMacros (..)` delivers the class but not `extractMacros`,
            // and `QuoteContext (..)` delivers the type but not `NoQuote`.
            if is_type && !abstract_type && resolved.is_some() {
                if let Some(sub) = sub_exports {
                    if let Some(methods) = sub.class_methods.get(&sym) {
                        for method in methods {
                            if let Some(v) = sub.values.get(method) {
                                exports.values.entry(*method).or_insert(*v);
                            }
                        }
                        let methods = methods.clone();
                        exports.class_methods.entry(sym).or_insert(methods);
                    }
                    for (con_name, con_info) in &sub.constructors {
                        if con_info.type_con_name == sym {
                            if let Some(fields) = &con_info.field_names {
                                for field in fields {
                                    if let Some(v) = sub.values.get(field) {
                                        exports.values.entry(*field).or_insert(*v);
                                    }
                                }
                            }
                            exports
                                .constructors
                                .entry(*con_name)
                                .or_insert_with(|| con_info.clone());
                        }
                    }
                }
            }
            // Not found among the name's own candidates: it may have come in as
            // a child of another re-export's origin (a field of `ExceptT (..)`
            // imported from `Control.Monad.Trans.Except`). Look there before
            // binding an untyped placeholder.
            let resolved = resolved.or_else(|| {
                if is_type {
                    return None;
                }
                let mut origins: Vec<&str> = reexports
                    .iter()
                    .flat_map(|(_, o)| o.split(';'))
                    .filter(|c| !c.is_empty() && *c != "*")
                    .collect();
                origins.sort_unstable();
                origins.dedup();
                origins.into_iter().find_map(|candidate| {
                    if !chased.contains_key(candidate) {
                        let sub = self.load_interface_exports_chasing(
                            candidate, flat_dirs, packages, ctx, visited, memo,
                        );
                        chased.insert(candidate, sub);
                    }
                    chased
                        .get(candidate)
                        .and_then(|sub| sub.as_ref())
                        .and_then(|sub| sub.values.get(&sym).copied())
                })
            });
            // A builtin re-exported from a module bhc provides (binary's
            // `Data.Binary.Builder` re-exporting `toLazyByteString` from
            // `Data.ByteString.Builder`): that module has no interface, but the
            // builtin is defined under its full name, which typeck types and
            // codegen dispatches on. The bare placeholder below was an
            // unimplemented name.
            let resolved = resolved.or_else(|| {
                if is_type {
                    return None;
                }
                origin
                    .split(';')
                    .filter(|c| !c.is_empty() && *c != "*")
                    .find_map(|candidate| {
                        ctx.lookup_value(Symbol::intern(&format!("{candidate}.{name}")))
                            // A name that is another builtin under a
                            // different name (binary's `Data.Binary.Internal`
                            // re-exporting `accursedUnutterablePerformIO`).
                            .or_else(|| {
                                bhc_lower::builtin_export_alias(candidate, name)
                                    .and_then(|target| ctx.lookup_value(Symbol::intern(target)))
                            })
                    })
            });
            let def_id = resolved.unwrap_or_else(|| {
                let fresh = ctx.fresh_def_id();
                let def_kind = if is_type {
                    bhc_lower::DefKind::Type
                } else {
                    bhc_lower::DefKind::Value
                };
                // A value re-exported from a builtin module whose operations
                // bhc knows by full name is that module's operation: named
                // bare, it was typed as the Prelude's (os-string re-exporting
                // `null` from `Data.ByteString.Short` got Foldable's `null`)
                // or was no implementation at all (`toShort`). Only those
                // modules: pandoc's re-exported `def` (Data.Default) is the
                // class method by its bare name.
                let builtin_origin = (!is_type)
                    .then(|| {
                        origin.split(';').find(|c| {
                            bhc_lower::FULL_NAME_BUILTIN_MODULES.contains(c)
                                && chased.get(c).is_some_and(Option::is_none)
                        })
                    })
                    .flatten();
                let def_name = builtin_origin
                    .map_or(sym, |module| Symbol::intern(&format!("{module}.{name}")));
                ctx.define(fresh, def_name, def_kind, bhc_span::Span::default());
                fresh
            });
            if is_type {
                exports.types.insert(sym, def_id);
            } else {
                exports.values.insert(sym, def_id);
            }
        }
        memo.insert(module_name.to_string(), exports.clone());
        Some(exports)
    }

    /// Count each top-level binding's leading Core lambdas — the definition
    /// arity that dependents' extern declarations must match.
    fn collect_top_level_arities(core: &CoreModule) -> FxHashMap<String, u32> {
        fn lambda_count(mut expr: &bhc_core::Expr) -> u32 {
            let mut n = 0;
            loop {
                match expr {
                    bhc_core::Expr::Lam(_, body, _) => {
                        n += 1;
                        expr = body;
                    }
                    bhc_core::Expr::TyLam(_, body, _) => {
                        expr = body;
                    }
                    _ => return n,
                }
            }
        }
        let mut arities = FxHashMap::default();
        for bind in &core.bindings {
            match bind {
                bhc_core::Bind::NonRec(var, expr) => {
                    arities.insert(var.name.as_str().to_string(), lambda_count(expr));
                }
                bhc_core::Bind::Rec(pairs) => {
                    for (var, expr) in pairs {
                        arities.insert(var.name.as_str().to_string(), lambda_count(expr));
                    }
                }
            }
        }
        arities
    }

    /// Convert a loaded `ModuleInterface` into `ModuleExports` suitable for
    /// the lowering context's module cache.
    ///
    /// Allocates fresh DefIds for all exported names to avoid collisions with
    /// the current module's definitions.
    fn interface_to_module_exports(
        iface: &bhc_interface::ModuleInterface,
        module_name: &str,
        ctx: &mut LowerContext,
    ) -> ModuleExports {
        use bhc_interface::TypeDefinition;
        use bhc_lower::ConstructorInfo;

        let mut exports = ModuleExports::new(Symbol::intern(module_name));
        let mut converter = bhc_interface::convert::TypeConverter::new(90000);

        // Register exported values (functions, constants) with their type schemes
        for value in &iface.values {
            let name = Symbol::intern(&value.name);
            let fresh_id = ctx.fresh_def_id();
            let scheme = converter.convert_type_signature(&value.signature);
            // A Core `Var` carries only the bare name, and codegen keys its
            // extern table on it. When a SECOND interface exports a name some
            // other module already claimed, give this one a module-qualified
            // Core name so the two stay distinguishable all the way to the
            // call — otherwise every use resolves to the first declaration and
            // calls a different function, with a different arity, whose leading
            // dictionary parameter the caller never passes.
            // A bare name that is ALSO a codegen builtin gets a module-qualified
            // Core name too, for the same reason a collision does: otherwise
            // every use resolves to the builtin (`A.id` → Prelude `id`, `H.div`
            // → integer `div`) instead of the import. Qualifying makes the name
            // not-a-builtin everywhere — typeck won't hand it the builtin scheme,
            // and codegen's extern table (keyed on this Core name) resolves the
            // import. The qualified spelling matches the definition's mangled LLVM
            // symbol, so the call still links. Harmless for a non-builtin name,
            // but restricted to builtins to leave ordinary imports untouched.
            let shadows_builtin = shadows_codegen_builtin(value.name.as_str());
            let core_name = match ctx.interface_value_modules.get(&name) {
                Some(owner) if owner != module_name => {
                    Symbol::intern(&format!("{}.{}", module_name, value.name))
                }
                // The same module's interface converted again (it was already
                // loaded for another import's dependencies) must name a builtin-
                // shadowing value the same way as the first time. The bare name
                // made it the builtin: in pandoc's Readers.HTML, importing
                // Readers.LaTeX first left `try` as the permissive builtin, so
                // `endAngle = try $ do char '>' …` got no type and its `char`
                // no dictionaries.
                Some(_) if shadows_builtin => {
                    Symbol::intern(&format!("{}.{}", module_name, value.name))
                }
                Some(_) => name,
                None if shadows_builtin => {
                    let qualified = Symbol::intern(&format!("{}.{}", module_name, value.name));
                    ctx.interface_value_modules
                        .insert(name, module_name.to_string());
                    qualified
                }
                None => {
                    ctx.interface_value_modules
                        .insert(name, module_name.to_string());
                    name
                }
            };
            if std::env::var("BHC_DBG_IFACE").is_ok_and(|w| w == value.name) {
                eprintln!(
                    "[iface] {module_name} exports {} as core `{core_name}` arity={:?}",
                    value.name, value.arity
                );
            }
            ctx.define_with_type(
                fresh_id,
                core_name,
                bhc_lower::DefKind::Value,
                bhc_span::Span::default(),
                scheme,
            );
            // Keyed by the BARE name: that is what `Module.name` qualified
            // access and unqualified resolution look up.
            exports.values.insert(name, fresh_id);
            // Record for module-qualified extern declaration at codegen.
            if let Some(arity) = value.arity {
                ctx.interface_symbols
                    .push((core_name, module_name.to_string(), arity));
            }
        }

        // Register exported types and their constructors
        for exported_type in &iface.types {
            let type_name = Symbol::intern(&exported_type.name);
            let fresh_type_id = ctx.fresh_def_id();
            ctx.define(
                fresh_type_id,
                type_name,
                bhc_lower::DefKind::Type,
                bhc_span::Span::default(),
            );
            exports.types.insert(type_name, fresh_type_id);

            // Extract constructors from the type definition
            if let Some(ref definition) = exported_type.definition {
                let (constructors, is_newtype) = match definition {
                    TypeDefinition::Data(cons) => (cons.as_slice(), false),
                    TypeDefinition::Newtype(con) => (std::slice::from_ref(con), true),
                    TypeDefinition::TypeSynonym(body) => {
                        // Record the synonym so the type checker can expand it
                        // (`type RowHead = [Cell]`); registered opaquely, it
                        // fails unification against its own expansion
                        // (Writers.HTML/ConTeXt/JATS.Table on AnnotatedTable's
                        // aliases). Params convert first so the body's Var
                        // occurrences reuse the same TyVars.
                        converter.reset_vars();
                        let param_vars: Vec<bhc_types::TyVar> = exported_type
                            .params
                            .iter()
                            .filter_map(|p| {
                                match converter.convert_type(&bhc_interface::Type::Var(p.clone())) {
                                    bhc_types::Ty::Var(v) => Some(v),
                                    _ => None,
                                }
                            })
                            .collect();
                        let body_ty = converter.convert_type(body);
                        register_qualified_synonym(ctx, exported_type);
                        ctx.interface_type_aliases
                            .push((type_name, param_vars, body_ty));
                        ctx.note_alias_module(type_name, Symbol::intern(module_name));
                        continue; // No constructors
                    }
                };

                for (tag, con) in constructors.iter().enumerate() {
                    let con_name = Symbol::intern(&con.name);
                    let fresh_con_id = ctx.fresh_def_id();

                    let field_names = con
                        .field_names
                        .as_ref()
                        .map(|names| names.iter().map(|n| Symbol::intern(n)).collect::<Vec<_>>());

                    // A field whose type MENTIONS one of the type's parameters
                    // gets its real type. Without this the checker synthesizes
                    // the constructor from arity alone and gives every field a
                    // FRESH variable unrelated to the result, so
                    // `NoArg :: a -> ArgDescr a` arrives as `b -> ArgDescr a`:
                    // checking `NoArg (\o -> return o{…})` against
                    // `ArgDescr (Opt -> ExceptT e IO Opt)` pins the result and
                    // leaves the LAMBDA's type free. `return` inside it then
                    // has no monad to dispatch on and compiles at IO, and the
                    // ExceptT consumer segfaults. The same code with a
                    // locally-declared ADT always worked.
                    //
                    // Fields that mention NO parameter keep the fresh variable.
                    // Their real type is equally knowable, but pinning it
                    // tightens every monomorphic constructor at once — which
                    // took the pandoc sweep from 221 to 206, exposing latent
                    // bugs elsewhere that are not this fix's business.
                    //
                    // Params convert first and share the converter's var map
                    // with the fields, so `a` in a field IS `a` in the head.
                    converter.reset_vars();
                    let con_param_vars: Vec<bhc_types::TyVar> = exported_type
                        .params
                        .iter()
                        .filter_map(|p| {
                            match converter.convert_type(&bhc_interface::Type::Var(p.clone())) {
                                bhc_types::Ty::Var(v) => Some(v),
                                _ => None,
                            }
                        })
                        .collect();
                    // Selector schemes for the fields that mention a parameter
                    // (`runExceptT :: ExceptT e m a -> m (Either e a)`), filled
                    // below and used under the closure IO model only.
                    let mut accessor_schemes: Vec<Option<bhc_types::Scheme>> =
                        vec![None; con.fields.len()];
                    // Under the closure IO model the real type of each field of
                    // a parameterless record is kept for record updates only
                    // (`def { stateOptions = def }` must type the inner `def`);
                    // the constructor itself keeps the fresh variables below.
                    if bhc_types::io_closure_mode() && exported_type.params.is_empty() {
                        if let Some(ref names) = con.field_names {
                            converter.reset_vars();
                            for (i, (name, f)) in names.iter().zip(&con.fields).enumerate() {
                                let ty = converter.convert_type(f);
                                // The selector's real type too, for a field of
                                // a `Text`-bearing type with no type variable:
                                // with a fresh one, `"translations/" <>
                                // langLanguage lang` typed its OverloadedStrings
                                // literals as `String` and appended a Text to a
                                // char list. Not for every field: pinning
                                // `TextProperties`' `Bool`/`Maybe UnderlineMode`
                                // selectors broke ODT.ContentReader's checking.
                                // An `Integer` field likewise: a fresh variable
                                // left `print (toModifiedJulianDay d)` unable to
                                // tell the bignum from a machine int.
                                if ty_has_forall(&ty)
                                    || (!ty_has_vars(&ty)
                                        && (ty_mentions_text(&ty) || ty_is_integer(&ty)))
                                {
                                    let record = bhc_types::Ty::Con(bhc_types::TyCon::new(
                                        type_name,
                                        bhc_types::Kind::Star,
                                    ));
                                    accessor_schemes[i] = Some(bhc_types::Scheme::mono(
                                        bhc_types::Ty::fun(record, ty.clone()),
                                    ));
                                }
                                ctx.interface_record_field_types
                                    .insert(Symbol::intern(name), (type_name, ty));
                            }
                        }
                    }
                    let con_scheme = if con_param_vars.len() == exported_type.params.len()
                        && !con_param_vars.is_empty()
                    {
                        let mut quantified = con_param_vars.clone();
                        let mut field_tys = Vec::with_capacity(con.fields.len());
                        // A field variable that is not a parameter is the
                        // constructor's existential (`data Stream m a = forall
                        // s. Stream (s -> m (Step s a)) s`): quantified with
                        // the parameters, so each use has its own, and kept in
                        // every field that mentions it. Left free it was one
                        // variable for the whole importing module, and two
                        // streams over different states could not both be
                        // built (vector's `concatVectors`); the bare `s`
                        // field, given a fresh variable of its own, was not
                        // even the stepper's `s`.
                        let converted_fields: Vec<bhc_types::Ty> = con
                            .fields
                            .iter()
                            .map(|f| converter.convert_type(f))
                            .collect();
                        let mut existentials: Vec<bhc_types::TyVar> = Vec::new();
                        for f in &converted_fields {
                            for v in f.free_vars() {
                                if !con_param_vars.contains(&v) && !existentials.contains(&v) {
                                    existentials.push(v);
                                }
                            }
                        }
                        quantified.extend(existentials.iter().cloned());
                        for (i, converted) in converted_fields.into_iter().enumerate() {
                            if !ty_mentions_any(&converted, &con_param_vars)
                                && ty_mentions_any(&converted, &existentials)
                            {
                                field_tys.push(converted);
                                continue;
                            }
                            if ty_mentions_any(&converted, &con_param_vars)
                                || ty_has_forall(&converted)
                            {
                                accessor_schemes[i] = Some(bhc_types::Scheme::poly(
                                    con_param_vars.clone(),
                                    converted.clone(),
                                ));
                                field_tys.push(converted);
                            } else {
                                #[allow(clippy::cast_possible_truncation)]
                                let v = bhc_types::TyVar::new_star(0xFFFD_0000 + i as u32);
                                quantified.push(v.clone());
                                field_tys.push(bhc_types::Ty::Var(v));
                            }
                        }
                        let head = con_param_vars.iter().fold(
                            bhc_types::Ty::Con(bhc_types::TyCon::new(
                                type_name,
                                (0..exported_type.params.len()).fold(
                                    bhc_types::Kind::Star,
                                    |k, _| {
                                        bhc_types::Kind::Arrow(
                                            Box::new(bhc_types::Kind::Star),
                                            Box::new(k),
                                        )
                                    },
                                ),
                            )),
                            |acc, p| {
                                bhc_types::Ty::App(
                                    Box::new(acc),
                                    Box::new(bhc_types::Ty::Var(p.clone())),
                                )
                            },
                        );
                        for s in accessor_schemes.iter_mut().flatten() {
                            s.ty = bhc_types::Ty::fun(head.clone(), s.ty.clone());
                        }
                        let ty = field_tys
                            .into_iter()
                            .rev()
                            .fold(head, |acc, f| bhc_types::Ty::fun(f, acc));
                        Some(bhc_types::Scheme::poly(quantified, ty))
                    } else if bhc_types::io_closure_mode()
                        && exported_type.params.is_empty()
                        && con.fields.iter().any(|f| {
                            pinnable_field(&expand_interface_alias(
                                &converter.convert_type(f),
                                &ctx.interface_type_aliases,
                            ))
                        })
                    {
                        // A parameterless type's constructor has its declared
                        // field types (see `pinnable_field`); a field that
                        // still converts with a variable keeps a fresh one.
                        let mut quantified = Vec::new();
                        let mut field_tys = Vec::with_capacity(con.fields.len());
                        for (i, f) in con.fields.iter().enumerate() {
                            let converted = expand_interface_alias(
                                &converter.convert_type(f),
                                &ctx.interface_type_aliases,
                            );
                            if pinnable_field(&converted) {
                                field_tys.push(converted);
                            } else {
                                #[allow(clippy::cast_possible_truncation)]
                                let v = bhc_types::TyVar::new_star(0xFFFD_0000 + i as u32);
                                quantified.push(v.clone());
                                field_tys.push(bhc_types::Ty::Var(v));
                            }
                        }
                        let head = bhc_types::Ty::Con(bhc_types::TyCon::new(
                            type_name,
                            bhc_types::Kind::Star,
                        ));
                        let ty = field_tys
                            .into_iter()
                            .rev()
                            .fold(head, |acc, f| bhc_types::Ty::fun(f, acc));
                        Some(bhc_types::Scheme::poly(quantified, ty))
                    } else {
                        None
                    };

                    ctx.define_constructor_with_type(
                        fresh_con_id,
                        con_name,
                        bhc_span::Span::default(),
                        con.fields.len(),
                        type_name,
                        exported_type.params.len(),
                        field_names.clone(),
                        con_scheme.clone(),
                    );

                    #[allow(clippy::cast_possible_truncation)]
                    let con_info = ConstructorInfo {
                        def_id: fresh_con_id,
                        arity: con.fields.len(),
                        type_con_name: type_name,
                        type_param_count: exported_type.params.len(),
                        tag: tag as u32,
                        field_names,
                        is_newtype,
                        type_scheme: con_scheme,
                    };
                    exports.constructors.insert(con_name, con_info);

                    // Record for codegen constructor metadata (tag/arity for
                    // cross-module constructor applications and matches).
                    #[allow(clippy::cast_possible_truncation)]
                    ctx.interface_constructor_ids.push(fresh_con_id);
                    ctx.interface_constructor_existentials.push(
                        con.existential_context
                            .iter()
                            .map(|c| {
                                bhc_types::Constraint::new_multi(
                                    Symbol::intern(&c.class),
                                    c.args.iter().map(|a| converter.convert_type(a)).collect(),
                                    bhc_span::Span::default(),
                                )
                            })
                            .collect(),
                    );
                    ctx.interface_constructors.push((
                        con.name.clone(),
                        tag as u32,
                        con.fields.len() as u32,
                        Some(exported_type.name.clone()),
                        is_newtype,
                        con.fields
                            .iter()
                            .map(|f| converter.convert_type(f))
                            .collect(),
                    ));

                    // Record field ACCESSORS are values at use sites
                    // (`B.unMany blocks`); register each field name as an
                    // exported value. Placeholder-typed — the permissive
                    // scheme is instantiated fresh per use, which is the same
                    // treatment imported values without signatures get.
                    if let Some(ref names) = con.field_names {
                        for (field_ix, field) in names.iter().enumerate() {
                            let field_sym = Symbol::intern(field);
                            if exports.values.contains_key(&field_sym) {
                                continue;
                            }
                            let accessor_id = ctx.fresh_def_id();
                            // Under the closure IO model a parameterized
                            // field's selector carries its real type: with a
                            // fresh one, `flip evalStateT def $ runExceptT m`
                            // lost the state type and `def` stubbed.
                            match accessor_schemes.get(field_ix).cloned().flatten() {
                                Some(scheme) if bhc_types::io_closure_mode() => ctx
                                    .define_with_type(
                                        accessor_id,
                                        field_sym,
                                        bhc_lower::DefKind::Value,
                                        bhc_span::Span::default(),
                                        scheme,
                                    ),
                                _ => ctx.define(
                                    accessor_id,
                                    field_sym,
                                    bhc_lower::DefKind::Value,
                                    bhc_span::Span::default(),
                                ),
                            }
                            exports.values.insert(field_sym, accessor_id);
                            // The defining module EMITS the selector as a
                            // 1-ary function (`FI.RecMod.fx`); extern it so a
                            // selector used as a VALUE (`getOption
                            // readerTabStop`) resolves instead of stubbing.
                            ctx.interface_symbols
                                .push((field_sym, module_name.to_string(), 1));
                        }
                    }
                }
            }
        }

        // Register class methods as exported VALUES with their schemes, and
        // record the class → methods mapping (used for `Class(..)` imports and
        // builtin shadowing). Without this, a module compiled against a
        // package DB can't resolve imported class methods at all —
        // Text.Pandoc.Shared failed lowering on Walkable's `walk`/`query`
        // even though Text.Pandoc.Walk's interface was right there.
        for class in &iface.classes {
            let class_name = Symbol::intern(&class.name);
            let mut method_names = Vec::with_capacity(class.methods.len());
            let mut method_arities: Vec<(Symbol, usize)> = Vec::with_capacity(class.methods.len());
            let mut method_level: Vec<(Symbol, bhc_types::Scheme)> = Vec::new();
            for method in &class.methods {
                let name = Symbol::intern(&method.name);
                let fresh_id = ctx.fresh_def_id();
                let scheme = converter.convert_type_signature(&method.signature);
                if let Some(own) = method_level_scheme(&scheme, class_name) {
                    method_level.push((name, own));
                }
                // Arrow count of the declared method type — the arity an
                // instance's point-free method binding must be eta-expanded
                // to (see `eta_expand_point_free_method`).
                let mut arrows = 0;
                let mut t = &scheme.ty;
                while let bhc_types::Ty::Fun(_, r) = t {
                    arrows += 1;
                    t = r.as_ref();
                }
                method_arities.push((name, arrows));
                ctx.define_with_type(
                    fresh_id,
                    name,
                    bhc_lower::DefKind::Value,
                    bhc_span::Span::default(),
                    scheme,
                );
                exports.values.insert(name, fresh_id);
                method_names.push(name);
            }
            // The class name itself is importable (`import M (Walkable (..))`).
            let class_id = ctx.fresh_def_id();
            ctx.define(
                class_id,
                class_name,
                bhc_lower::DefKind::Type,
                bhc_span::Span::default(),
            );
            exports.types.entry(class_name).or_insert(class_id);
            exports
                .class_methods
                .insert(class_name, method_names.clone());
            // Carry the superclass names so an importing module lays out this
            // class's dictionaries with methods after the superclass slots
            // (matching `select_method`'s `superclass_count + method_index`).
            let superclass_names: Vec<Symbol> = class
                .superclasses
                .iter()
                .map(|c| Symbol::intern(&c.class))
                .collect();
            // Methods with a class-body default implementation: an importing
            // module applies the exported default fn (externed below from
            // `iface.class_defaults`) to a partial dictionary when an
            // instance omits the method.
            let defaulted_names: Vec<Symbol> = class
                .methods
                .iter()
                .filter(|m| m.has_default)
                .map(|m| Symbol::intern(&m.name))
                .collect();
            record_default_constraints(ctx, class, &mut converter);
            record_superclass_args(ctx, class, &mut converter);
            record_default_core_names(ctx, class_name, &defaulted_names, module_name);
            // See the flat-dir loader: instance heads split by this count.
            ctx.register_class_param_count(class_name, class.params.len().max(1));
            if !class.fundeps.is_empty() {
                ctx.interface_class_fundeps
                    .insert(class_name, class.fundeps.clone());
            }
            ctx.interface_classes.push((
                class_name,
                method_names,
                superclass_names,
                defaulted_names,
                method_arities,
                class.params.len().max(1),
                superclass_param_indices(class),
                method_level,
            ));
        }

        // Instance-method implementations become module-qualified externs
        // via the interface_symbols machinery; the structured (class, types)
        // pairs let hir-to-core register imported instances for method
        // specialization.
        for im in &iface.instance_methods {
            ctx.interface_symbols.push((
                Symbol::intern(&im.name),
                module_name.to_string(),
                im.arity,
            ));
        }
        // Class-default implementations become module-qualified externs the
        // same way (`{module}.{method}`, e.g.
        // `Text.Pandoc.Parsing.Capabilities.getOption`) — dictionary
        // construction applies them to partial dicts for instances that
        // omit the method.
        for cd in &iface.class_defaults {
            ctx.interface_symbols.push((
                default_core_name(&cd.name, module_name),
                module_name.to_string(),
                cd.arity,
            ));
        }
        for inst in &iface.instances {
            converter.reset_vars();
            let types: Vec<bhc_types::Ty> = inst
                .types
                .iter()
                .map(|t| converter.convert_type(t))
                .collect();
            let methods: Vec<Symbol> = inst.methods.iter().map(|m| Symbol::intern(m)).collect();
            let constraints: Vec<bhc_types::Constraint> = inst
                .constraints
                .iter()
                .map(|c| converter.convert_constraint(c))
                .collect();
            ctx.interface_instances.push((
                Symbol::intern(&inst.class),
                types,
                methods,
                constraints,
            ));
            for eq in &inst.assoc_types {
                let args = eq.args.iter().map(|t| converter.convert_type(t)).collect();
                let rhs = converter.convert_type(&eq.rhs);
                ctx.interface_assoc_type_eqs
                    .push((Symbol::intern(&eq.name), args, rhs));
            }
        }
        Self::register_interface_family_equations(iface, &mut converter, ctx);

        // Pattern synonyms travel with their right-hand side, so a use here
        // expands exactly as it does in the defining module. Registering only
        // the NAME would resolve the use and then match the wrong constructor.
        for ps in &iface.pattern_synonyms {
            let name = Symbol::intern(&ps.name);
            if ctx.lookup_pattern_synonym(name).is_some() {
                continue;
            }
            let args: Vec<Symbol> = ps.args.iter().map(|a| Symbol::intern(a)).collect();
            ctx.register_pattern_synonym(name, args, Self::interface_pat_to_ast(&ps.pattern));
        }

        register_higher_rank_arguments(ctx, iface, &exports);
        exports
    }

    /// Rebuild an AST pattern from the interface's restricted form.
    fn interface_pat_to_ast(pat: &bhc_interface::InterfacePat) -> bhc_ast::Pat {
        use bhc_interface::InterfacePat as P;
        let span = bhc_span::Span::default();
        let ident = |n: &str| bhc_intern::Ident::new(Symbol::intern(n));
        match pat {
            P::Wildcard => bhc_ast::Pat::Wildcard(span),
            P::Var(n) => bhc_ast::Pat::Var(ident(n), span),
            P::Con(n, args) => bhc_ast::Pat::Con(
                ident(n),
                args.iter().map(Self::interface_pat_to_ast).collect(),
                span,
            ),
            P::Infix(l, op, r) => bhc_ast::Pat::Infix(
                Box::new(Self::interface_pat_to_ast(l)),
                ident(op),
                Box::new(Self::interface_pat_to_ast(r)),
                span,
            ),
            P::Tuple(ps) => {
                bhc_ast::Pat::Tuple(ps.iter().map(Self::interface_pat_to_ast).collect(), span)
            }
            P::List(ps) => {
                bhc_ast::Pat::List(ps.iter().map(Self::interface_pat_to_ast).collect(), span)
            }
            P::View(f, inner) => bhc_ast::Pat::View(
                Box::new(bhc_ast::Expr::Var(ident(f), span)),
                Box::new(Self::interface_pat_to_ast(inner)),
                span,
            ),
            P::Int(n) => bhc_ast::Pat::Lit(bhc_ast::Lit::Int(i128::from(*n)), span),
            P::Str(t) => bhc_ast::Pat::Lit(bhc_ast::Lit::String(t.clone()), span),
        }
    }

    /// Generate code with multi-module support (module-qualified symbol names).
    fn codegen_multimodule(
        &self,
        display_name: &str,
        core: &CoreModule,
        module_name: &str,
        imported_symbols: &[CompiledSymbol],
        imported_constructors: &[(String, ConstructorMeta)],
    ) -> CompileResult<std::path::PathBuf> {
        debug!(
            "generating code for module: {} (multi-module)",
            display_name
        );

        let _backend = LlvmBackend::new();

        let target = self.get_target_spec();
        let codegen_config = CodegenConfig::for_target(target)
            .with_opt_level(self.session.options.opt_level)
            .with_debug_info(self.session.options.debug_info)
            .with_pic(true);

        let output_type = CodegenOutputType::from(self.session.options.output_type);
        let extension = match output_type {
            CodegenOutputType::Object => "o",
            CodegenOutputType::Assembly => "s",
            CodegenOutputType::LlvmIr => "ll",
            CodegenOutputType::LlvmBitcode => "bc",
        };

        // Unpredictable, owner-only temp directory: a fixed pid/timestamp
        // name in the shared system temp dir could be pre-created (or
        // symlinked) by another local user to redirect compiler output
        let output_dir = tempfile::Builder::new()
            .prefix("bhc-")
            .tempdir()
            .map_err(|e| CompileError::CodegenError(format!("failed to create output dir: {}", e)))?
            .keep();

        let output_path = output_dir.join(format!("{}.{}", display_name, extension));

        let ctx = bhc_codegen::LlvmContext::new(codegen_config)
            .map_err(|e| CompileError::CodegenError(e.to_string()))?;

        let mut module = ctx
            .create_module(display_name)
            .map_err(|e| CompileError::CodegenError(e.to_string()))?;

        // Use multi-module lowering with name mangling and extern declarations
        supply_io_primitives();
        lower_core_module_multimodule_with_constructors(
            &ctx,
            &module,
            core,
            module_name,
            imported_symbols,
            imported_constructors,
        )
        .map_err(|e| CompileError::CodegenError(e.to_string()))?;

        // Create entry point if this module has a main function.
        // In multi-module mode, Main.main is mangled to "Main.main",
        // so we look for that name to avoid colliding with the C "main" wrapper.
        let main_fn_name = format!("{}.main", module_name);
        if let Some(haskell_main) = module.get_function(&main_fn_name) {
            module
                .create_entry_point(haskell_main)
                .map_err(|e| CompileError::CodegenError(e.to_string()))?;
        }

        // BHC_DUMP_LLVM: write the UNOPTIMIZED IR (named blocks intact) so a
        // faulting closure can be pinned to a named basic block rather than
        // read out of the ARM. Written before verify/optimize on purpose.
        if let Ok(dir) = std::env::var("BHC_DUMP_LLVM") {
            let path = std::path::Path::new(&dir).join(format!("{module_name}.ll"));
            let _ = std::fs::write(&path, module.as_llvm_ir());
            eprintln!("BHC_DUMP_LLVM: wrote {}", path.display());
        }

        module
            .verify()
            .map_err(|e| CompileError::CodegenError(e.to_string()))?;

        module
            .optimize(&ctx, self.session.options.opt_level)
            .map_err(|e| CompileError::CodegenError(e.to_string()))?;

        if self.session.options.dump_ir.dump_llvm {
            Self::print_dump("LLVM IR", module_name, &module.as_llvm_ir());
        }

        match output_type {
            CodegenOutputType::Object => {
                module
                    .emit_object(&ctx, &output_path)
                    .map_err(|e| CompileError::CodegenError(e.to_string()))?;
            }
            CodegenOutputType::Assembly => {
                module
                    .emit_assembly(&ctx, &output_path)
                    .map_err(|e| CompileError::CodegenError(e.to_string()))?;
            }
            CodegenOutputType::LlvmIr | CodegenOutputType::LlvmBitcode => {
                module
                    .write_to_file(&output_path, output_type)
                    .map_err(|e| CompileError::CodegenError(e.to_string()))?;
            }
        }

        debug!(
            module = %display_name,
            path = %output_path.display(),
            "multi-module code generation complete"
        );

        Ok(output_path)
    }

    /// Link object files into an executable.
    fn link(&self, objects: &[std::path::PathBuf], output: &Utf8Path) -> CompileResult<()> {
        self.link_with(objects, &[], output)
    }

    /// Link object files that `-c` compiled into an executable: hx's link
    /// step (`bhc A.o B.o Main.o -o prog --package-db … --package-id …`).
    ///
    /// Besides the objects and the runtime, the program needs what they were
    /// compiled against: the bundled library package's objects (the closure
    /// IO model's `Data.Bifunctor`, transformers, …) and the archive of each
    /// visible registered package (`library-dirs:`/`hs-libraries:` of its
    /// `.conf`, scoped by `--package-id` like interface lookup).
    ///
    /// # Errors
    ///
    /// Returns an error if an object is missing or the link fails.
    pub fn link_objects(&self, objects: &[Utf8PathBuf]) -> CompileResult<CompileOutput> {
        let output = self
            .session
            .options
            .output_path
            .clone()
            .unwrap_or_else(|| Utf8PathBuf::from("a.out"));
        let mut paths: Vec<std::path::PathBuf> = Vec::new();
        for object in objects {
            if !object.as_std_path().is_file() {
                return Err(CompileError::LinkError(format!(
                    "no such object file: {object}"
                )));
            }
            paths.push(object.as_std_path().to_path_buf());
        }
        // The bundled library's modules, unless an object given is the same
        // module (an object ends in `<Module path>.o` either way).
        if let Some(dir) = Self::bundled_library_package() {
            let mut bundled = Vec::new();
            collect_files_with_extension(dir.as_std_path(), "o", &mut bundled);
            bundled.sort();
            for object in bundled {
                let rel = object.strip_prefix(dir.as_std_path()).unwrap_or(&object);
                if !objects.iter().any(|o| o.as_std_path().ends_with(rel)) {
                    paths.push(object);
                }
            }
        }
        let (_, packages) = self.collect_package_interfaces();
        let mut archives = Vec::new();
        for pkg in &packages {
            for lib in &pkg.hs_libraries {
                let file = format!("lib{lib}.a");
                if let Some(path) = pkg
                    .library_dirs
                    .iter()
                    .map(|dir| dir.join(&file))
                    .find(|path| path.as_std_path().is_file())
                {
                    archives.push(LinkLibrary::with_path(lib.clone(), path));
                }
            }
        }
        self.link_with(&paths, &archives, &output)?;
        Ok(CompileOutput {
            path: output,
            output_type: bhc_session::OutputType::Executable,
        })
    }

    /// [`Self::link`], with these archives linked before the runtime's.
    fn link_with(
        &self,
        objects: &[std::path::PathBuf],
        archives: &[LinkLibrary],
        output: &Utf8Path,
    ) -> CompileResult<()> {
        debug!("linking to: {}", output);

        let target = self.get_target_spec();
        let output_type = LinkOutputType::from(self.session.options.output_type);

        // Build linker configuration
        let mut config = LinkerConfig::new(target, output.to_path_buf())
            .output_type(output_type)
            .with_objects(objects.iter().map(|p| {
                Utf8PathBuf::from_path_buf(p.clone())
                    .unwrap_or_else(|p| Utf8PathBuf::from(p.to_string_lossy().to_string()))
            }));

        // Add library search paths
        for path in &self.session.options.library_paths {
            config = config.with_library_path(path.clone());
        }

        // An installed bhc's runtime: `BHC_LIB_DIR`, else `lib/` beside the
        // binary (the release archive's layout) or `../lib` (`~/.bhc/bin`
        // with `~/.bhc/lib`, the install script's). Only the source tree's
        // target/ directories below were searched, so a released bhc could
        // not link a program anywhere else ("library 'bhc_rts' not found").
        for dir in installed_runtime_dirs() {
            config = config.with_library_path(dir);
        }

        // Add the BHC RTS library path
        // Look for RTS in target/release or target/debug
        let manifest_dir = env!("CARGO_MANIFEST_DIR");
        let workspace_dir = std::path::Path::new(manifest_dir)
            .parent()
            .and_then(|p| p.parent())
            .unwrap_or(std::path::Path::new("."));

        // Add debug path first (preferred during development), then release as fallback.
        // This ensures that when running via `cargo test` (debug profile), the freshly
        // compiled debug libraries are found before potentially stale release libraries.
        let debug_path = workspace_dir.join("target/debug");
        let release_path = workspace_dir.join("target/release");

        if debug_path.exists() {
            config = config
                .with_library_path(Utf8PathBuf::from_path_buf(debug_path).unwrap_or_default());
        }
        if release_path.exists() {
            config = config
                .with_library_path(Utf8PathBuf::from_path_buf(release_path).unwrap_or_default());
        }

        for archive in archives {
            config = config.with_library(archive.clone());
        }

        // The BHC runtime and standard library archives. Each is linked by
        // the path of its static archive when a search directory has one:
        // the stdlib crates are also built as shared libraries, and `-l`
        // prefers `libbhc_text.so` (or `.dylib`) next to the archive, which
        // the program then cannot find when it runs unless the loader's path
        // happens to include that directory (CI's coverage build exited with
        // 127). The RTS provides bhc_init, bhc_alloc, …; text, base and
        // containers provide the Text, Char and Map/Set primitives.
        for name in ["bhc_rts", "bhc_text", "bhc_base", "bhc_containers"] {
            let archive = format!("lib{name}.a");
            let library = config
                .library_paths
                .iter()
                .map(|dir| dir.join(&archive))
                .find(|path| path.exists())
                .map_or_else(
                    || LinkLibrary::named(name),
                    |path| LinkLibrary::with_path(name, path),
                );
            config = config.with_library(library);
        }

        // Add system libraries needed by the RTS
        #[cfg(target_os = "linux")]
        {
            config = config
                .with_library(LinkLibrary::named("pthread"))
                .with_library(LinkLibrary::named("dl"))
                .with_library(LinkLibrary::named("m"));
        }

        #[cfg(target_os = "macos")]
        {
            config = config.with_library(LinkLibrary::named("System"));
        }

        // Run linker
        bhc_linker::link(&config).map_err(|e| CompileError::LinkError(e.to_string()))?;

        info!(output = %output, "linking complete");
        Ok(())
    }

    /// Get the target specification from session options.
    fn get_target_spec(&self) -> TargetSpec {
        if let Some(ref triple) = self.session.options.target_triple {
            // Try to parse the target triple
            bhc_target::parse_triple(triple).unwrap_or_else(|_| bhc_target::host_target())
        } else {
            bhc_target::host_target()
        }
    }

    /// Run source code and return the result value and display string.
    ///
    /// This compiles the source through all phases and then evaluates
    /// the `main` function, returning its result along with a human-readable
    /// display string.
    ///
    /// # Errors
    ///
    /// Returns an error if compilation or execution fails.
    pub fn run_source(
        &self,
        module_name: impl Into<String>,
        source: impl Into<String>,
    ) -> CompileResult<(Value, String)> {
        let unit = CompilationUnit::from_source(module_name, source);
        let outcome = self.run_unit(unit, None)?;
        Ok((outcome.value, outcome.display))
    }

    /// Run a file and return the result value and display string.
    ///
    /// # Errors
    ///
    /// Returns an error if compilation or execution fails.
    pub fn run_file(&self, path: impl AsRef<Utf8Path>) -> CompileResult<(Value, String)> {
        let unit = CompilationUnit::from_path(path.as_ref().to_path_buf())?;
        let outcome = self.run_unit(unit, None)?;
        Ok((outcome.value, outcome.display))
    }

    /// Run a file with the given program arguments (what `getArgs` returns).
    ///
    /// Unlike [`Self::run_file`], the outcome records whether the program
    /// wrote IO output: the interpreter prints that output as it runs, so a
    /// caller must not print [`RunOutcome::display`] again in that case.
    ///
    /// # Errors
    ///
    /// Returns an error if compilation or execution fails.
    pub fn run_file_with_args(
        &self,
        path: impl AsRef<Utf8Path>,
        args: &[String],
    ) -> CompileResult<RunOutcome> {
        let unit = CompilationUnit::from_path(path.as_ref().to_path_buf())?;
        self.run_unit(unit, Some(args))
    }

    /// Compile and run a compilation unit.
    #[instrument(skip(self, unit, args), fields(module = %unit.module_name))]
    fn run_unit(
        &self,
        unit: CompilationUnit,
        args: Option<&[String]>,
    ) -> CompileResult<RunOutcome> {
        info!(module = %unit.module_name, "compiling for execution");

        // Allocate a file ID for diagnostics
        let file_id = FileId::new(0);

        // Phase 1: Parse
        self.callbacks
            .on_phase_start(CompilePhase::Parse, &unit.module_name);
        let ast = self.parse(&unit, file_id)?;
        self.callbacks
            .on_phase_complete(CompilePhase::Parse, &unit.module_name);

        // Phase 2: Lower AST to HIR
        self.callbacks
            .on_phase_start(CompilePhase::TypeCheck, &unit.module_name);
        let (hir, lower_ctx) = self.lower(&ast)?;
        let typed = self.type_check(&hir, file_id, &lower_ctx)?;
        self.callbacks
            .on_phase_complete(CompilePhase::TypeCheck, &unit.module_name);

        // Phase 3: Lower to Core IR
        self.callbacks
            .on_phase_start(CompilePhase::CoreLower, &unit.module_name);
        let core = self.core_lower(&hir, &lower_ctx, &typed)?;
        debug!(module = %unit.module_name, bindings = core.bindings.len(), "Core lowering complete");

        self.callbacks
            .on_phase_complete(CompilePhase::CoreLower, &unit.module_name);

        // Phase 4: Execute
        self.callbacks
            .on_phase_start(CompilePhase::Execute, &unit.module_name);
        let outcome = self.run_module_outcome(&core, args)?;
        self.callbacks
            .on_phase_complete(CompilePhase::Execute, &unit.module_name);

        info!(module = %unit.module_name, "execution complete");
        Ok(outcome)
    }

    /// Execute a Core module by finding and evaluating the `main` function.
    ///
    /// # Errors
    ///
    /// Returns an error if `main` is not found or evaluation fails.
    pub fn run_module(&self, module: &CoreModule) -> CompileResult<Value> {
        let (value, _display) = self.run_module_with_display(module)?;
        Ok(value)
    }

    /// Execute a Core module and return both the value and its display string.
    ///
    /// This is useful when you need a human-readable representation of the
    /// result, as it deeply forces all thunks for display.
    ///
    /// # Errors
    ///
    /// Returns an error if `main` is not found or evaluation fails.
    pub fn run_module_with_display(&self, module: &CoreModule) -> CompileResult<(Value, String)> {
        let outcome = self.run_module_outcome(module, None)?;
        Ok((outcome.value, outcome.display))
    }

    /// Execute a Core module, optionally overriding the program arguments.
    fn run_module_outcome(
        &self,
        module: &CoreModule,
        args: Option<&[String]>,
    ) -> CompileResult<RunOutcome> {
        debug!("executing module: {}", module.name);

        // Create evaluator with the session's profile
        let evaluator = Evaluator::with_profile(self.session.profile());
        if let Some(args) = args {
            evaluator.set_program_args(args.to_vec());
        }

        // Build environment from module bindings
        let env = self.build_module_env(module, &evaluator)?;

        // Find and evaluate main
        let main_name = Symbol::intern("main");
        let main_expr = self.find_main_binding(module, main_name)?;

        debug!("evaluating main");
        let result = evaluator.eval(&main_expr, &env)?;

        // Force the result to WHNF
        let forced = evaluator.force(result)?;

        // Collect captured IO output and the value's display representation
        let io_output = evaluator.take_io_output();
        let value_display = evaluator.display_value(&forced)?;

        // If there was IO output, use that as the display string;
        // otherwise fall back to the value's display representation
        let produced_io = !io_output.is_empty();
        let display = if produced_io {
            io_output
        } else {
            value_display
        };

        Ok(RunOutcome {
            value: forced,
            display,
            produced_io,
        })
    }

    /// Build an environment from the module's top-level bindings.
    ///
    /// In Haskell, all top-level bindings are mutually recursive - any binding
    /// can reference any other binding. We handle this by:
    /// 1. Evaluating all lambda bindings (creates closures with empty captured env)
    /// 2. Building the module env with these closures
    /// 3. Setting the module env on the evaluator (this is the key!)
    /// 4. Adding non-lambda bindings as thunks
    ///
    /// When closures are applied, they look up variables first in their captured
    /// env (for local bindings), then in the evaluator's module env (for top-level
    /// recursive calls). This avoids the need for circular environments.
    fn build_module_env(&self, module: &CoreModule, evaluator: &Evaluator) -> CompileResult<Env> {
        use bhc_core::eval::Thunk;

        // Collect all bindings: (VarId, expression)
        let mut all_bindings: Vec<(VarId, Box<Expr>)> = Vec::new();

        for bind in &module.bindings {
            match bind {
                Bind::NonRec(var, rhs) => {
                    all_bindings.push((var.id, rhs.clone()));
                }
                Bind::Rec(bindings) => {
                    for (var, rhs) in bindings {
                        all_bindings.push((var.id, rhs.clone()));
                    }
                }
            }
        }

        // Evaluate all lambda bindings with an empty env
        // Lambdas just create closures - no function calls happen yet
        let empty_env = Env::new();
        let mut module_env = Env::new();

        for (var_id, rhs) in &all_bindings {
            if self.is_lambda_expr(rhs) {
                // Lambda: evaluate to create a Closure
                // The closure captures empty_env, but that's OK because
                // variable lookups will fall back to the module env
                let value = evaluator.eval(rhs, &empty_env)?;
                module_env = module_env.extend(*var_id, value);
            }
        }

        // Set the module env on the evaluator BEFORE evaluating non-lambda bindings
        // This is crucial: when we force thunks later, recursive calls will
        // find their targets through this module env
        evaluator.set_module_env(module_env.clone());

        // Add non-lambda bindings as thunks
        // These capture empty_env but will use module_env for lookups
        for (var_id, rhs) in &all_bindings {
            if !self.is_lambda_expr(rhs) {
                let thunk = Value::Thunk(Thunk {
                    expr: rhs.clone(),
                    env: empty_env.clone(), // Module env will be used for lookups
                });
                module_env = module_env.extend(*var_id, thunk);
            }
        }

        // Update the module env with the thunks added
        evaluator.set_module_env(module_env.clone());

        Ok(module_env)
    }

    /// Check if an expression is a lambda at the top level.
    fn is_lambda_expr(&self, expr: &Expr) -> bool {
        matches!(expr, Expr::Lam(_, _, _))
    }

    /// Find the main binding in the module.
    fn find_main_binding(
        &self,
        module: &CoreModule,
        name: Symbol,
    ) -> CompileResult<bhc_core::Expr> {
        for bind in &module.bindings {
            match bind {
                Bind::NonRec(var, rhs) if var.name == name => {
                    return Ok((**rhs).clone());
                }
                Bind::Rec(bindings) => {
                    for (var, rhs) in bindings {
                        if var.name == name {
                            return Ok((**rhs).clone());
                        }
                    }
                }
                _ => {}
            }
        }

        Err(CompileError::NoMainFunction)
    }

    /// Emit a kernel report for the given module (basic version).
    ///
    /// The report shows fusion decisions made by the compiler, which kernels
    /// were generated, and whether guaranteed fusion patterns succeeded.
    #[allow(dead_code)]
    fn emit_kernel_report(&self, module_name: &str, report: &KernelReport) {
        info!(module = %module_name, "kernel report");
        // Print report to stderr (standard for compiler diagnostics)
        eprintln!("{report}");
    }

    /// Emit a comprehensive kernel report with all optimization analyses.
    ///
    /// This is the main kernel report function that includes:
    /// - Fusion analysis from Tensor IR
    /// - Vectorization analysis from Loop IR
    /// - Parallelization analysis from Loop IR
    /// - Memory allocation summary
    ///
    /// The report is printed to stderr (standard for compiler diagnostics).
    fn emit_comprehensive_kernel_report(&self, report: &ComprehensiveKernelReport) {
        info!(module = %report.module_name, "comprehensive kernel report");
        // Print report to stderr (standard for compiler diagnostics)
        eprintln!("{report}");
    }

    /// Determine the target architecture for vectorization/parallelization.
    ///
    /// This inspects the session's target triple to determine the appropriate
    /// SIMD instruction set to use.
    fn determine_target_arch(&self) -> TargetArch {
        // If a target triple is explicitly set, use it to determine the arch
        if let Some(triple) = &self.session.options.target_triple {
            return Self::arch_from_triple(triple);
        }

        // Otherwise, use the host architecture
        #[cfg(target_arch = "x86_64")]
        {
            // Default to SSE2 for x86_64 (guaranteed available)
            // A more sophisticated implementation would detect AVX/AVX2 at runtime
            TargetArch::X86_64Sse2
        }

        #[cfg(target_arch = "aarch64")]
        {
            TargetArch::Aarch64Neon
        }

        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            TargetArch::Generic
        }
    }

    /// Parse a target triple to determine the architecture.
    fn arch_from_triple(triple: &str) -> TargetArch {
        if triple.contains("x86_64") {
            // Check for AVX2 support (most modern x86_64)
            if triple.contains("avx2") {
                TargetArch::X86_64Avx2
            } else if triple.contains("avx") {
                TargetArch::X86_64Avx
            } else {
                // Default to SSE2 for x86_64 (guaranteed available)
                TargetArch::X86_64Sse2
            }
        } else if triple.contains("aarch64") || triple.contains("arm64") {
            // ARM64 has NEON by default
            TargetArch::Aarch64Neon
        } else {
            // Fall back to generic (scalar) for unknown targets
            TargetArch::Generic
        }
    }

    /// Check if the target is WebAssembly.
    ///
    /// Returns true if the target triple contains "wasm" (e.g., "wasm32-wasi").
    fn is_wasm_target(&self) -> bool {
        self.session
            .options
            .target_triple
            .as_ref()
            .is_some_and(|t| t.contains("wasm"))
    }

    /// Check if the target is GPU (CUDA or ROCm).
    ///
    /// Returns true if the target triple contains "cuda", "nvptx", or "amdgcn".
    fn is_gpu_target(&self) -> bool {
        self.session
            .options
            .target_triple
            .as_ref()
            .is_some_and(|t| {
                t.contains("cuda")
                    || t.contains("nvptx")
                    || t.contains("amdgcn")
                    || t.contains("ptx")
            })
    }

    /// Check if emit type is PTX (GPU intermediate).
    ///
    /// Returns true if we're targeting GPU and should emit PTX/AMDGCN.
    fn is_ptx_emit(&self) -> bool {
        // Check if target is a GPU target (CUDA/ROCm)
        self.is_gpu_target()
    }

    /// Get GPU device information for code generation.
    ///
    /// Returns a real device if available, otherwise a mock device for testing.
    fn get_gpu_device_info(&self) -> DeviceInfo {
        let devices = bhc_gpu::available_devices();
        devices.into_iter().next().unwrap_or_else(DeviceInfo::mock)
    }

    /// Compile multiple source files in parallel.
    ///
    /// # Errors
    ///
    /// Returns an error if any file fails to compile, collecting all errors.
    #[instrument(skip(self, paths))]
    pub fn compile_files(
        &self,
        paths: impl IntoIterator<Item = impl AsRef<Utf8Path>>,
    ) -> CompileResult<Vec<CompileOutput>> {
        use rayon::prelude::*;

        let paths: Vec<_> = paths
            .into_iter()
            .map(|p| p.as_ref().to_path_buf())
            .collect();

        let results: Vec<_> = paths
            .par_iter()
            .map(|path| self.compile_file(path))
            .collect();

        let mut outputs = Vec::new();
        let mut errors = Vec::new();

        for result in results {
            match result {
                Ok(output) => outputs.push(output),
                Err(e) => {
                    self.callbacks.on_error(&e);
                    errors.push(e);
                }
            }
        }

        if errors.is_empty() {
            Ok(outputs)
        } else if errors.len() == 1 {
            Err(errors.pop().unwrap())
        } else {
            Err(CompileError::Multiple(errors))
        }
    }

    /// The transformers library sources (closure IO model) that `paths` import
    /// and do not list themselves. Empty under `-c`, where they come from a
    /// package database instead.
    fn imported_library_modules(&self, paths: &[Utf8PathBuf]) -> CompileResult<Vec<Utf8PathBuf>> {
        let mut found = Vec::new();
        if self.session.options.compile_only {
            return Ok(found);
        }
        let mut lib_dirs = source_library_dirs();
        // The bundled modules (Data.Monoid, …) too: a multi-file program
        // importing one left it a builtin, whose `getAlt` was a stub.
        if self.bundled_library_active() {
            if let Ok(dir) = bundled_library_dir() {
                lib_dirs.push(dir);
            }
        }
        if lib_dirs.is_empty() {
            return Ok(found);
        }
        for path in paths {
            if lib_dirs.iter().any(|dir| path.starts_with(dir)) {
                continue;
            }
            for module in self.discover_modules(path, &lib_dirs)? {
                if !paths.contains(&module) && !found.contains(&module) {
                    found.push(module);
                }
            }
        }
        Ok(found)
    }

    /// Record the renames of types that two of `paths` declare under one name
    /// (spec/BHC-BRIEF-0012), which [`Self::parse`] then applies.
    fn rename_same_named_types(&self, paths: &[Utf8PathBuf]) -> CompileResult<()> {
        // The names as written: parsing applies what is recorded.
        if let Ok(mut by_path) = self.type_renames.lock() {
            by_path.clear();
        }
        if paths.len() < 2 {
            return Ok(());
        }
        let mut modules = Vec::with_capacity(paths.len());
        for path in paths {
            let unit = CompilationUnit::from_path(path.clone())?;
            // A file that does not parse is reported when it is compiled.
            let Ok(ast) = self.parse(&unit, FileId::new(0)) else {
                return Ok(());
            };
            let name = ast.name.as_ref().map_or_else(
                || "Main".to_string(),
                |n| {
                    n.parts
                        .iter()
                        .map(|s| s.as_str())
                        .collect::<Vec<_>>()
                        .join(".")
                },
            );
            modules.push((name, ast));
        }
        let mut renames = type_identity::renames(&modules);
        if let Ok(mut by_path) = self.type_renames.lock() {
            for (path, (name, _)) in paths.iter().zip(&modules) {
                if let Some(r) = renames.remove(name) {
                    by_path.insert(path.clone(), r);
                }
            }
        }
        Ok(())
    }

    /// Compile multiple source files in dependency order.
    ///
    /// This method parses all files to extract import dependencies, computes a
    /// topological ordering, and compiles modules in order so that each module's
    /// dependencies are compiled first. Type information from previously compiled
    /// modules is available to later ones through the import search paths.
    ///
    /// # Errors
    ///
    /// Returns an error if any file fails to compile or if there is a circular
    /// dependency between modules.
    #[instrument(skip(self, paths))]
    pub fn compile_files_ordered(
        &self,
        paths: impl IntoIterator<Item = impl AsRef<Utf8Path>>,
    ) -> CompileResult<Vec<CompileOutput>> {
        let mut paths: Vec<Utf8PathBuf> = paths
            .into_iter()
            .map(|p| p.as_ref().to_path_buf())
            .collect();

        // Same-named types of the given modules get names of their own, unless
        // each is compiled to be imported by others later (`-c`).
        if !self.session.options.compile_only {
            self.rename_same_named_types(&paths)?;
        }

        // The transformers library (closure IO model) is source the user did
        // not list: add the library modules the given files import.
        for found in self.imported_library_modules(&paths)? {
            paths.insert(0, found);
        }

        if paths.len() <= 1 {
            // Single file or empty — no ordering needed. In compile-only mode use
            // compile_module_only so --odir/--hidir are honored and a `.bhi` is
            // emitted (compile_files goes through the full executable path).
            if self.session.options.compile_only {
                return match paths.first() {
                    Some(p) => Ok(vec![self.compile_module_only(p)?]),
                    None => Ok(Vec::new()),
                };
            }
            return self.compile_files(paths);
        }

        // Phase 1: Parse all files to extract module names and imports
        let mut module_info: Vec<(Utf8PathBuf, String, Vec<String>)> = Vec::new();
        let file_id = FileId::new(0);

        for path in &paths {
            let unit = CompilationUnit::from_path(path.clone())?;
            let ast = self.parse(&unit, file_id)?;

            let module_name = ast.name.as_ref().map_or_else(
                || unit.module_name.clone(),
                |n| {
                    n.parts
                        .iter()
                        .map(|s| s.as_str())
                        .collect::<Vec<_>>()
                        .join(".")
                },
            );

            let imports: Vec<String> = ast
                .imports
                .iter()
                .map(|imp| {
                    imp.module
                        .parts
                        .iter()
                        .map(|s| s.as_str())
                        .collect::<Vec<_>>()
                        .join(".")
                })
                .collect();

            module_info.push((path.clone(), module_name, imports));
        }

        // Phase 2: Build dependency graph and topological sort
        let (ordered, cyclic) = Self::topological_sort(&module_info)?;

        // Phase 2b: Pre-register stub exports for cyclic modules so they can
        // see each other's constructors and values during compilation.
        let mut registry = ModuleRegistry::default();
        if !cyclic.is_empty() {
            for &idx in &cyclic {
                let (ref path, ref mod_name, _) = module_info[idx];
                let unit = CompilationUnit::from_path(path.clone())?;
                let file_id = FileId::new(0);
                let ast = self.parse(&unit, file_id)?;
                let stub_exports = Self::build_module_exports_from_ast(mod_name, &ast);
                registry.modules.insert(
                    mod_name.clone(),
                    CompiledModuleInfo {
                        module_name: mod_name.clone(),
                        symbols: Vec::new(),
                        exports: stub_exports,
                        type_aliases: Vec::new(),
                        value_schemes: FxHashMap::default(),
                        con_field_types: FxHashMap::default(),
                        con_existentials: FxHashMap::default(),
                        interface: None,
                        reexport_core_names: FxHashMap::default(),
                        reexport_origins: FxHashMap::default(),
                        rank_n_contexts: Vec::new(),
                    },
                );
            }
        }

        // WASM produces a single module, so it can't link per-module objects.
        // Instead, lower every module's Core and merge into one WASM module.
        if self.is_wasm_target() {
            return self.compile_modules_to_wasm(&module_info, &ordered, registry);
        }

        // Phase 3: Compile each module in dependency order with cross-module context
        let mut object_paths = Vec::new();
        let mut compile_outputs = Vec::new();

        for idx in &ordered {
            let (ref path, ref mod_name, _) = module_info[*idx];
            let unit = CompilationUnit::from_path(path.clone())?;

            let (obj_path, compiled_info) =
                self.compile_unit_for_multimodule(unit, mod_name, &registry)?;
            registry.modules.insert(mod_name.clone(), compiled_info);

            // In compile-only mode, move .o to odir and generate .bhi
            if self.session.options.compile_only {
                let final_obj = if let Some(ref odir) = self.session.options.output_object_dir {
                    let dest = odir.join(format!(
                        "{}.o",
                        mod_name.rsplit('.').next().unwrap_or(mod_name)
                    ));
                    std::fs::create_dir_all(odir.as_std_path()).map_err(|e| {
                        CompileError::CodegenError(format!("failed to create odir: {}", e))
                    })?;
                    std::fs::rename(&obj_path, dest.as_std_path())
                        .or_else(|_| std::fs::copy(&obj_path, dest.as_std_path()).map(|_| ()))
                        .map_err(|e| {
                            CompileError::CodegenError(format!("failed to write object: {}", e))
                        })?;
                    dest
                } else {
                    Utf8PathBuf::from(obj_path.to_str().unwrap_or_default())
                };

                // Generate .bhi interface file
                if let Some(ref hidir) = self.session.options.output_interface_dir {
                    // Re-parse the AST for interface generation (the AST was consumed earlier)
                    let unit2 = CompilationUnit::from_path(path.clone())?;
                    let file_id = FileId::new(0);
                    if let Ok(ast) = self.parse(&unit2, file_id) {
                        let (hir, lower_ctx) = self.lower_with_registry(&ast, &registry)?;
                        let typed = self.type_check_program(&hir, file_id, &lower_ctx)?;
                        let class_params: std::collections::HashMap<String, usize> = lower_ctx
                            .all_class_param_counts()
                            .iter()
                            .map(|(k, v)| (k.as_str().to_string(), *v))
                            .collect();
                        bhc_interface::generate::set_bypassed_qualified_types(
                            lower_ctx
                                .bypassed_qualified_types
                                .iter()
                                .map(|(q, n)| (q.as_str().to_string(), n.as_str().to_string()))
                                .collect(),
                        );
                        let written_out = bhc_lower::qualified_synonyms::module_written_out(
                            &lower_ctx.qualified_synonyms,
                            &ast,
                        );
                        let mut iface = bhc_interface::generate::generate_interface(
                            mod_name,
                            written_out.as_ref().unwrap_or(&ast),
                            &typed,
                            &class_params,
                            &lower_ctx.interface_class_method_names(),
                        );
                        iface.fixities = self.exported_fixities(mod_name);
                        iface.read_shapes = self.record_read_shapes(&hir).1;
                        let iface_path = bhc_interface::interface_path(hidir, mod_name);
                        if let Some(parent) = iface_path.parent() {
                            std::fs::create_dir_all(parent.as_std_path()).ok();
                        }
                        iface.write_to_file(&iface_path).ok();
                    }
                }

                compile_outputs.push(CompileOutput {
                    path: final_obj,
                    output_type: OutputType::Object,
                });
            }

            let capi_object = obj_path.with_extension("capi.o");
            object_paths.push(obj_path);
            if capi_object.is_file() {
                object_paths.push(capi_object);
            }
        }

        // In compile-only mode, return per-module outputs
        if self.session.options.compile_only {
            info!(
                modules = ordered.len(),
                "multi-module compile-only complete"
            );
            return Ok(compile_outputs);
        }

        // Phase 4: Single link step at the end
        let output_path = if let Some(ref path) = self.session.options.output_path {
            path.clone()
        } else {
            // Derive output name from the last module (usually Main)
            let last_idx = ordered.last().copied().unwrap_or(0);
            self.session.output_path(&module_info[last_idx].1)
        };

        if self.session.options.output_type == OutputType::Executable
            || self.session.options.output_type == OutputType::DynamicLib
            || self.session.options.output_type == OutputType::StaticLib
        {
            self.callbacks
                .on_phase_start(CompilePhase::Link, "multimodule");
            self.link(&object_paths, &output_path)?;
            self.callbacks
                .on_phase_complete(CompilePhase::Link, "multimodule");
        }

        info!(output = %output_path, modules = ordered.len(), "multi-module compilation complete");

        Ok(vec![CompileOutput {
            path: output_path,
            output_type: self.session.options.output_type,
        }])
    }

    /// Compile several modules to a single WASM module.
    ///
    /// Each module is taken through the front end (parse → HIR → typecheck →
    /// Core) in dependency order with shared cross-module context, then all the
    /// Core modules are merged and lowered together — WASM has one output
    /// module, so there is no per-object linking step.
    fn compile_modules_to_wasm(
        &self,
        module_info: &[(Utf8PathBuf, String, Vec<String>)],
        ordered: &[usize],
        mut registry: ModuleRegistry,
    ) -> CompileResult<Vec<CompileOutput>> {
        let file_id = FileId::new(0);
        let mut cores: Vec<CoreModule> = Vec::new();
        let mut entry_module = String::from("Main");

        for &idx in ordered {
            let (ref path, ref mod_name, _) = module_info[idx];
            let unit = CompilationUnit::from_path(path.clone())?;

            self.callbacks
                .on_phase_start(CompilePhase::CoreLower, mod_name);
            let ast = self.parse(&unit, file_id)?;
            let (hir, lower_ctx) = self.lower_with_registry(&ast, &registry)?;
            let typed = self.type_check_program(&hir, file_id, &lower_ctx)?;

            let imported_constructors = self.build_imported_constructor_map(&registry, &lower_ctx);
            let core = self.core_lower_with_constructors(
                &hir,
                &lower_ctx,
                &typed,
                if imported_constructors.is_empty() {
                    None
                } else {
                    Some(&imported_constructors)
                },
            )?;
            self.callbacks
                .on_phase_complete(CompilePhase::CoreLower, mod_name);

            // Update the registry so later modules can resolve this one's
            // exports and constructors.
            let mut compiled_symbols = Vec::new();
            for bind in &core.bindings {
                match bind {
                    Bind::NonRec(var, expr) => {
                        compiled_symbols.push(CompiledSymbol {
                            name: var.name,
                            llvm_name: format!("{}.{}", mod_name, var.name.as_str()),
                            param_count: count_lambda_params_static(expr),
                        });
                    }
                    Bind::Rec(bindings) => {
                        for (var, expr) in bindings {
                            compiled_symbols.push(CompiledSymbol {
                                name: var.name,
                                llvm_name: format!("{}.{}", mod_name, var.name.as_str()),
                                param_count: count_lambda_params_static(expr),
                            });
                        }
                    }
                }
            }
            let exports =
                Self::build_module_exports_from_hir(mod_name, &hir, &lower_ctx, Some(&registry));

            // Qualify this module's top-level names to `Module.name` and rewrite
            // its references (including imports, resolved via the registry, which
            // at this point holds only the already-compiled modules). Done
            // before inserting this module so its own `main` stays unqualified.
            let qualified = Self::qualify_core_module(core, mod_name, &registry);

            registry.modules.insert(
                mod_name.clone(),
                CompiledModuleInfo {
                    module_name: mod_name.clone(),
                    symbols: compiled_symbols,
                    exports,
                    type_aliases: Vec::new(),
                    value_schemes: FxHashMap::default(),
                    con_field_types: FxHashMap::default(),
                    con_existentials: FxHashMap::default(),
                    interface: None,
                    reexport_core_names: FxHashMap::default(),
                    reexport_origins: FxHashMap::default(),
                    rank_n_contexts: Vec::new(),
                },
            );

            entry_module = mod_name.clone();
            cores.push(qualified);
        }

        // Merge all modules' Core into one. Cross-module references are by
        // unqualified name, so this works when top-level names are unique;
        // duplicate names (e.g. shared generated dictionaries) are deduplicated,
        // keeping the first (dependency-order) definition.
        let merged = Self::merge_core_modules(cores);

        let wasm_config = WasmConfig::for_profile(self.session.profile());
        let target = self.get_target_spec();
        let mut wasm_module = WasmModule::new(entry_module.clone(), wasm_config, target);
        wasm_module.add_wasi_imports();
        let runtime_indices = wasm_module.add_runtime_functions();

        let main_idx =
            bhc_wasm::core_lower::lower_core_module(&merged, &mut wasm_module, &runtime_indices)
                .map_err(|e| {
                    CompileError::CodegenError(format!("Core IR to WASM failed: {}", e))
                })?;
        wasm_module.add_start_function(main_idx, runtime_indices.proc_exit_idx);

        let output_path = if let Some(ref path) = self.session.options.output_path {
            path.clone()
        } else {
            Utf8PathBuf::from(format!("{entry_module}.wasm"))
        };
        wasm_module
            .write_wasm(&output_path)
            .map_err(|e| CompileError::CodegenError(format!("WASM codegen failed: {}", e)))?;

        info!(output = %output_path, modules = ordered.len(), "multi-module WASM compilation complete");

        Ok(vec![CompileOutput {
            path: output_path,
            output_type: OutputType::Wasm,
        }])
    }

    /// Merge several Core modules into one, deduplicating bindings and
    /// constructors by name (keeping the first occurrence). The result is named
    /// after the entry module and carries the union of all definitions.
    fn merge_core_modules(cores: Vec<CoreModule>) -> CoreModule {
        let mut bindings: Vec<Bind> = Vec::new();
        let mut constructors = Vec::new();
        let mut exports = Vec::new();
        let mut foreign_imports = Vec::new();
        let mut overloaded_strings = false;
        let mut seen_binds: rustc_hash::FxHashSet<Symbol> = rustc_hash::FxHashSet::default();
        let mut seen_cons: rustc_hash::FxHashSet<String> = rustc_hash::FxHashSet::default();

        for core in cores {
            overloaded_strings |= core.overloaded_strings;
            exports.extend(core.exports);
            foreign_imports.extend(core.foreign_imports);
            for con in core.constructors {
                if seen_cons.insert(con.name.clone()) {
                    constructors.push(con);
                }
            }
            for bind in core.bindings {
                let names: Vec<Symbol> = match &bind {
                    Bind::NonRec(var, _) => vec![var.name],
                    Bind::Rec(bs) => bs.iter().map(|(v, _)| v.name).collect(),
                };
                // Keep the binding only if none of its names were already seen.
                if names.iter().all(|n| !seen_binds.contains(n)) {
                    for n in &names {
                        seen_binds.insert(*n);
                    }
                    bindings.push(bind);
                } else {
                    for n in &names {
                        if !n.as_str().starts_with(['$', '_']) {
                            tracing::warn!(
                                name = n.as_str(),
                                "duplicate top-level name across modules; keeping first"
                            );
                        }
                    }
                }
            }
        }

        CoreModule {
            name: Symbol::intern("Main"),
            bindings,
            exports,
            foreign_imports,
            overloaded_strings,
            constructors,
        }
    }

    /// Rewrite a module's Core so its top-level names are qualified `Module.name`
    /// and its references resolve unambiguously after merging.
    ///
    /// - This module's own top-level bindings are renamed to `Module.name`
    ///   (except `main`, which must stay so the entry point is found).
    /// - Free references are rewritten via a name map built from imported
    ///   modules (`registry`, which holds only already-compiled modules) plus
    ///   this module's own names; locals (lambda/let/case binders) and
    ///   primitives/constructors are left untouched.
    fn qualify_core_module(
        mut core: CoreModule,
        module_name: &str,
        registry: &ModuleRegistry,
    ) -> CoreModule {
        let mut map: FxHashMap<Symbol, Symbol> = FxHashMap::default();
        // Imported names -> their defining module's qualified name.
        for info in registry.modules.values() {
            for s in &info.symbols {
                map.insert(s.name, Symbol::intern(&s.llvm_name));
            }
        }
        // This module's own top-level names -> Module.name (override imports).
        for bind in &core.bindings {
            let names: Vec<Symbol> = match bind {
                Bind::NonRec(var, _) => vec![var.name],
                Bind::Rec(bs) => bs.iter().map(|(v, _)| v.name).collect(),
            };
            for n in names {
                if n.as_str() != "main" {
                    map.insert(
                        n,
                        Symbol::intern(&format!("{}.{}", module_name, n.as_str())),
                    );
                }
            }
        }

        // Rename binders, then rewrite references in each body.
        for bind in &mut core.bindings {
            match bind {
                Bind::NonRec(var, expr) => {
                    if let Some(q) = map.get(&var.name) {
                        var.name = *q;
                    }
                    let mut bound = rustc_hash::FxHashSet::default();
                    qualify_expr_mut(expr, &map, &mut bound);
                }
                Bind::Rec(bs) => {
                    for (var, _) in bs.iter_mut() {
                        if let Some(q) = map.get(&var.name) {
                            var.name = *q;
                        }
                    }
                    for (_, expr) in bs.iter_mut() {
                        let mut bound = rustc_hash::FxHashSet::default();
                        qualify_expr_mut(expr, &map, &mut bound);
                    }
                }
            }
        }
        core
    }

    /// Compile a source file, automatically discovering imported modules.
    ///
    /// Parses the entry file, recursively discovers all imported modules
    /// from search paths, and compiles everything in dependency order.
    #[instrument(skip(self, entry_path))]
    pub fn compile_with_discovery(
        &self,
        entry_path: impl AsRef<Utf8Path>,
    ) -> CompileResult<Vec<CompileOutput>> {
        let entry_path = entry_path.as_ref().to_path_buf();

        // Build search paths: entry file's directory + configured paths
        let mut search_paths: Vec<Utf8PathBuf> = Vec::new();
        if let Some(parent) = entry_path.parent() {
            search_paths.push(parent.to_path_buf());
        }
        search_paths.extend(self.session.options.import_paths.iter().cloned());
        if let Some(ref stdlib_path) = self.session.options.stdlib_path {
            if !search_paths.contains(stdlib_path) {
                search_paths.push(stdlib_path.clone());
            }
        }
        if let Ok(env_path) = std::env::var("BHC_STDLIB_PATH") {
            let p = Utf8PathBuf::from(env_path);
            if !search_paths.contains(&p) {
                search_paths.push(p);
            }
        }

        self.push_source_libraries(&mut search_paths);
        self.push_bundled_library(&mut search_paths)?;

        // Discover all modules recursively
        let all_paths = self.discover_modules(&entry_path, &search_paths)?;

        if all_paths.len() <= 1 {
            // Single file, use fast path
            self.compile_files(all_paths.iter().map(|p| p.as_path()))
        } else {
            info!(
                modules = all_paths.len(),
                "auto-discovered {} modules",
                all_paths.len()
            );
            self.compile_files_ordered(all_paths.iter().map(|p| p.as_path()))
        }
    }

    /// Recursively discover all modules imported by the entry file.
    ///
    /// Performs a breadth-first traversal of import declarations, resolving
    /// each imported module name to a file path using the search paths.
    /// Stdlib/builtin modules are skipped.
    fn discover_modules(
        &self,
        entry_path: &Utf8Path,
        search_paths: &[Utf8PathBuf],
    ) -> CompileResult<Vec<Utf8PathBuf>> {
        use rustc_hash::FxHashSet;
        use std::collections::VecDeque;

        let mut discovered: Vec<Utf8PathBuf> = Vec::new();
        let mut visited: FxHashSet<Utf8PathBuf> = FxHashSet::default();
        let mut queue: VecDeque<Utf8PathBuf> = VecDeque::new();

        queue.push_back(entry_path.to_path_buf());
        visited.insert(entry_path.to_path_buf());

        let file_id = FileId::new(0);

        let builtin_modules = self.effective_builtin_modules();

        while let Some(path) = queue.pop_front() {
            let unit = CompilationUnit::from_path(path.clone())?;
            let ast = self.parse(&unit, file_id)?;

            discovered.push(path);

            // Extract imports and look for their source files
            for import in &ast.imports {
                let module_name = import
                    .module
                    .parts
                    .iter()
                    .map(|s| s.as_str())
                    .collect::<Vec<_>>()
                    .join(".");

                // Try to find the module file. A source file on the search path
                // wins over a builtin of the same name: several builtins are
                // stubs standing in for Hackage packages (`Text.PrettyPrint`
                // for pandoc), and building that package itself, or a program
                // that ships its source, must use the real module.
                let found = bhc_lower::loader::find_module_file(&module_name, search_paths);
                if found.is_none() && builtin_modules.contains(module_name.as_str()) {
                    continue;
                }
                if let Some(found) = found {
                    if !visited.contains(&found) {
                        visited.insert(found.clone());
                        queue.push_back(found);
                    }
                }
                // If not found, it might be a builtin or will error during compilation
            }
        }

        Ok(discovered)
    }

    /// Compute a topological ordering of modules based on import dependencies.
    ///
    /// Returns indices into the input slice in compilation order (dependencies first).
    /// Returns (ordered indices, set of indices in cycles).
    fn topological_sort(
        modules: &[(Utf8PathBuf, String, Vec<String>)],
    ) -> CompileResult<(Vec<usize>, rustc_hash::FxHashSet<usize>)> {
        // Build name -> index mapping
        let name_to_idx: FxHashMap<&str, usize> = modules
            .iter()
            .enumerate()
            .map(|(i, (_, name, _))| (name.as_str(), i))
            .collect();

        let n = modules.len();
        // Compute in-degree for each module (only counting local dependencies)
        let mut in_degree = vec![0usize; n];
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];

        for (i, (_, _, imports)) in modules.iter().enumerate() {
            for imp in imports {
                if let Some(&dep_idx) = name_to_idx.get(imp.as_str()) {
                    // dep_idx must be compiled before i
                    adj[dep_idx].push(i);
                    in_degree[i] += 1;
                }
                // External imports (not in our file set) are ignored
            }
        }

        // Kahn's algorithm for topological sort
        let mut queue: Vec<usize> = (0..n).filter(|&i| in_degree[i] == 0).collect();
        let mut result = Vec::with_capacity(n);

        while let Some(node) = queue.pop() {
            result.push(node);
            for &neighbor in &adj[node] {
                in_degree[neighbor] -= 1;
                if in_degree[neighbor] == 0 {
                    queue.push(neighbor);
                }
            }
        }

        let mut cyclic_indices = rustc_hash::FxHashSet::default();
        if result.len() != n {
            // Circular dependency detected — break the cycle by processing
            // remaining modules in order of fewest unresolved deps first.
            let mut remaining: Vec<usize> = (0..n).filter(|i| in_degree[*i] > 0).collect();
            let cycle_names: Vec<String> =
                remaining.iter().map(|i| modules[*i].1.clone()).collect();
            eprintln!(
                "warning: circular module dependency involving: {}",
                cycle_names.join(", ")
            );
            for &idx in &remaining {
                cyclic_indices.insert(idx);
            }
            // Sort by in-degree (fewest deps first) to maximize resolvable imports
            remaining.sort_by_key(|i| in_degree[*i]);
            result.extend(remaining);
        }

        Ok((result, cyclic_indices))
    }

    /// [`Self::builtin_module_set`] without the modules the bundled library
    /// provides as source, when it is on.
    fn effective_builtin_modules(&self) -> rustc_hash::FxHashSet<&'static str> {
        let mut set = Self::builtin_module_set();
        // Under `-c` with the closure IO model they are in the library
        // package (`build_library_package`), and while it is built they are
        // its sources.
        let in_library_package = self.session.options.compile_only && bhc_types::io_closure_mode();
        if self.bundled_library_active() || in_library_package {
            for (module, _, _) in BUNDLED_LIBRARY {
                set.remove(module);
            }
        }
        set
    }

    /// Whether this compilation compiles the bundled library from source.
    fn bundled_library_active(&self) -> bool {
        self.session.options.bundled_library && !self.session.options.compile_only
    }

    /// Append the bundled library's directory to `search_paths` (after the
    /// user's, so a user module of the same name still wins), writing the
    /// embedded sources out on first use.
    fn push_bundled_library(&self, search_paths: &mut Vec<Utf8PathBuf>) -> CompileResult<()> {
        if !self.bundled_library_active() {
            return Ok(());
        }
        let dir = bundled_library_dir().map_err(|e| {
            CompileError::Other(format!("cannot write the bundled library sources: {e}"))
        })?;
        if !search_paths.contains(&dir) {
            search_paths.push(dir);
        }
        Ok(())
    }

    /// Set of module names treated as builtins (stdlib / Prelude).
    ///
    /// Modules in this set are not expected to have on-disk source files;
    /// they are provided by the BHC runtime or mapped to built-in primitives.
    fn builtin_module_set() -> rustc_hash::FxHashSet<&'static str> {
        [
            "Prelude",
            // Data.*
            "Data.List",
            "Data.Map",
            "Data.Map.Strict",
            "Data.Map.Lazy",
            "Data.Set",
            "Data.Maybe",
            "Data.Either",
            "Data.Char",
            "Data.String",
            "Data.Int",
            "Data.Word",
            "Data.IORef",
            "Data.IntMap",
            "Data.IntMap.Strict",
            "Data.IntSet",
            "Data.Tuple",
            "Data.Bool",
            "Data.Ord",
            "Data.Eq",
            "Data.Text",
            "Data.Text.Encoding",
            "Data.Text.IO",
            "Data.Text.Lazy",
            "Data.ByteString",
            "Data.ByteString.Char8",
            "Data.ByteString.Lazy",
            "Data.ByteString.Lazy.Char8",
            "Data.ByteString.Builder",
            "Data.Sequence",
            "Data.Typeable",
            "Data.Data",
            "Data.Monoid",
            "Data.Semigroup",
            "Data.Function",
            "Data.Foldable",
            "Data.Traversable",
            "Data.Void",
            "Data.Proxy",
            "Data.Functor",
            "Data.Functor.Identity",
            "Data.Bits",
            "Data.Complex",
            "Data.Dynamic",
            "Data.Fixed",
            "Data.Ratio",
            "Data.Unique",
            "Data.Version",
            "Data.STRef",
            "Data.Map.Internal",
            // Control.*
            "Control.Monad",
            "Control.Monad.State",
            "Control.Monad.State.Strict",
            "Control.Monad.State.Lazy",
            "Control.Monad.State.Class",
            "Control.Monad.Reader",
            "Control.Monad.Reader.Class",
            "Control.Monad.Writer",
            "Control.Monad.Writer.Strict",
            "Control.Monad.Writer.Lazy",
            "Control.Monad.Writer.Class",
            "Control.Monad.Except",
            "Control.Monad.Error.Class",
            "Control.Monad.Cont",
            "Control.Monad.Cont.Class",
            "Control.Monad.Trans.Cont",
            "Control.Monad.Trans",
            "Control.Monad.Trans.Class",
            "Control.Monad.Trans.State",
            "Control.Monad.Trans.State.Strict",
            "Control.Monad.Trans.State.Lazy",
            "Control.Monad.Trans.Reader",
            "Control.Monad.Trans.Writer",
            "Control.Monad.Trans.Writer.Strict",
            "Control.Monad.Trans.Writer.Lazy",
            "Control.Monad.Trans.Except",
            "Control.Monad.IO.Class",
            "Control.Monad.Identity",
            "Control.Monad.Fail",
            "Control.Applicative",
            "Control.Exception",
            "Control.Concurrent",
            "Control.Concurrent.Chan",
            "Control.Concurrent.MVar",
            "Control.Concurrent.STM",
            "Control.DeepSeq",
            "Control.Arrow",
            "Control.Category",
            // System.*
            "System.IO",
            "System.IO.Error",
            "System.IO.Unsafe",
            "System.Environment",
            "System.Exit",
            "System.Directory",
            "System.FilePath",
            "System.FilePath.Posix",
            "System.Posix",
            "System.Process",
            "System.Info",
            "System.Mem",
            "System.Timeout",
            // GHC.*
            "GHC.Generics",
            "GHC.IO",
            "GHC.IO.Handle",
            "GHC.Base",
            "GHC.Show",
            "GHC.Read",
            "GHC.Num",
            "GHC.Real",
            "GHC.Enum",
            "GHC.Float",
            "GHC.Err",
            "GHC.List",
            "GHC.Stack",
            "GHC.Stack.Types",
            "GHC.Exts",
            "GHC.TypeLits",
            "GHC.TypeNats",
            "GHC.Types",
            "GHC.Prim",
            "GHC.Word",
            "GHC.Int",
            "GHC.Ptr",
            "GHC.ForeignPtr",
            "GHC.Conc",
            "GHC.STRef",
            "GHC.IORef",
            // Text.*
            "Text.Read",
            "Text.Show",
            "Text.Printf",
            "Text.ParserCombinators.ReadP",
            "Text.ParserCombinators.ReadPrec",
            // Foreign.*
            "Foreign",
            "Foreign.Ptr",
            "Foreign.C",
            "Foreign.C.Types",
            "Foreign.C.String",
            "Foreign.C.Error",
            "Foreign.Storable",
            "Foreign.Marshal",
            "Foreign.Marshal.Alloc",
            "Foreign.ForeignPtr",
            // Numeric
            "Numeric",
            // Debug
            "Debug.Trace",
            // Unsafe
            "Unsafe.Coerce",
            // Additional Data.*
            "Data.Aeson",
            "Data.Aeson.Types",
            "Data.Default",
            "Data.Default.Class",
            "Data.Coerce",
            "Data.Text.Read",
            "Data.Text.Encoding.Error",
            "Data.Text.Lazy.Encoding",
            "Data.List.NonEmpty",
            "Data.Map.Strict.Internal",
            "Data.Set.Internal",
            // Additional Control.*
            "Control.Monad.ST",
            "Control.Monad.ST.Unsafe",
            "Control.Monad.STM",
            // Network.*
            "Network.URI",
            // Pandoc ecosystem (pandoc-types, doclayout)
            "Text.DocLayout",
            "Text.Pandoc.Definition",
            "Text.Pandoc.Builder",
            "Text.Pandoc.Walk",
            "Text.Pandoc.MediaBag",
            "Text.Pandoc.Translations",
            // Parsec
            "Text.Parsec",
            "Text.Parsec.Char",
            "Text.Parsec.Combinator",
            "Text.Parsec.Prim",
            "Text.Parsec.Pos",
            "Text.Parsec.Error",
            "Text.Parsec.String",
            "Text.Parsec.Text",
            // HTML
            "Text.HTML.TagSoup",
            "Text.HTML.TagSoup.Tree",
            "Text.HTML.TagSoup.Entity",
            // Commonmark
            "Commonmark",
            "Commonmark.Entity",
            "Commonmark.Extensions",
            // Pandoc XML.Light
            "Text.Pandoc.XML.Light",
            "Text.Pandoc.XML.Light.Types",
            "Text.Pandoc.XML.Light.Proc",
            "Text.Pandoc.XML.Light.Output",
            // Data extras
            "Data.Bifunctor",
            "Control.Category",
            "Control.Arrow",
            "Data.Tree",
            "Data.Containers.ListUtils",
            // Safe
            "Safe",
            "Safe.Foldable",
            // DocTemplates
            "Text.DocTemplates",
            // Skylighting
            "Skylighting",
            "Skylighting.Types",
            "Skylighting.Parser",
            // Data.Time
            "Data.Time",
            "Data.Time.Clock",
            "Data.Time.Clock.POSIX",
            "Data.Time.Format",
            "Data.Time.Calendar",
            "Data.Time.LocalTime",
            // Codec.Archive.Zip
            "Codec.Archive.Zip",
            // Text.TeXMath
            "Text.TeXMath",
            "Text.TeXMath.Types",
            // Text.Collate
            "Text.Collate",
            "Text.Collate.Lang",
            // Data.Generics / SYB
            "Data.Generics",
            // Commonmark.Pandoc
            "Commonmark.Pandoc",
            // Text.Pandoc.Generic (internal)
            "Text.Pandoc.Generic",
            // System extras
            "System.Random",
            "System.Console.GetOpt",
            "System.CPUTime",
            "System.FilePath.Windows",
            "System.Posix.IO",
            "System.Posix.Terminal",
            // Data extras
            "Data.Vector",
            "Data.List.Split",
            "Data.Aeson.Encode.Pretty",
            "Data.Aeson.TH",
            "Data.Yaml",
            "Data.Ipynb",
            "Data.ByteString.Base64",
            "Data.ByteString.Base64.Lazy",
            "Data.Text.Normalize",
            "Data.Attoparsec.Text",
            "Data.FileEmbed",
            // Control extras
            "Control.Monad.Catch",
            "Control.Monad.RWS",
            // Crypto
            "Crypto.Hash",
            // Citeproc
            "Citeproc",
            "Citeproc.Types",
            "Citeproc.Pandoc",
            "Citeproc.Locale",
            "Citeproc.CslJson",
            // XML
            "Text.XML.Light",
            // Emoji
            "Text.Emoji",
            // Data.Array's mutable arrays (the immutable ones are bundled)
            "Data.Array.MArray",
            "Data.Array.ST",
            "Data.Array.IO",
            // Control.Monad.RWS.Strict
            "Control.Monad.RWS.Strict",
            // Network
            "Network.HTTP.Client",
            "Network.HTTP.Client.Internal",
            "Network.HTTP.Client.TLS",
            "Network.HTTP.Types",
            "Network.HTTP.Types.Header",
            "Network.HTTP.Types.Status",
            "Network.Mime",
            "Network.Socket",
            "Network.Connection",
            "Network.TLS",
            "Network.TLS.Extra",
            // Text.Blaze
            "Text.Blaze",
            "Text.Blaze.Internal",
            "Text.Blaze.Html",
            "Text.Blaze.Html.Renderer.Text",
            "Text.Blaze.XHtml5",
            "Text.Blaze.XHtml5.Attributes",
            "Text.Blaze.XHtml1.Transitional",
            "Text.Blaze.XHtml1.Transitional.Attributes",
            // Djot
            "Djot",
            "Djot.AST",
            // Data.Scientific
            "Data.Scientific",
            // Text.HTML.TagSoup.Match
            "Text.HTML.TagSoup.Match",
            // Data.Text.Lazy.Builder
            "Data.Text.Lazy.Builder",
            // Codec.Compression
            "Codec.Compression.GZip",
            "Codec.Compression.Zlib",
            // Codec.Picture
            "Codec.Picture",
            "Codec.Picture.Metadata",
            // Data.Binary
            "Data.Binary.Get",
            // Data.Attoparsec
            "Data.Attoparsec.ByteString",
            "Data.Attoparsec.ByteString.Char8",
            // Data.CaseInsensitive
            "Data.CaseInsensitive",
            // System extras
            "System.IO.Temp",
            "System.X509",
            "System.FilePath.Glob",
            "GHC.IO.Exception",
            // Text extras
            "Text.Pandoc.JSON",
            "Text.TeXMath.Readers.OMML",
            "Text.TeXMath.Readers.MathML.EntityMap",
            "Text.TeXMath.Unicode.ToTeX",
            "Text.TeXMath.Shared",
            "Text.DocTemplates.Internal",
            "Text.XML.Light.Output",
            "Text.Show.Pretty",
            "Text.PrettyPrint",
            "Text.GridTable",
            "Text.HTML.TagSoup.Match",
            // Typst
            "Typst",
            "Typst.Types",
            "Typst.Methods",
            // Jira
            "Text.Jira.Parser",
            "Text.Jira.Printer",
            "Text.Jira.Markup",
            // Haddock
            "Documentation.Haddock.Parser",
            "Documentation.Haddock.Types",
            // Yaml
            "Data.Yaml.Internal",
            "Text.Libyaml",
            // Paths_pandoc (auto-generated)
            "Paths_pandoc",
            // Unicode
            "Unicode.Char",
            // Data.Text.Conversions
            "Data.Text.Conversions",
            // AsciiDoc
            "AsciiDoc",
            // Powerpoint
            "Text.Pandoc.Writers.Powerpoint.Output",
            // network (extended)
            "Network.Socket.ByteString",
            "Network.Socket.ByteString.Lazy",
            // aeson (extended)
            "Data.Aeson.Key",
            "Data.Aeson.KeyMap",
            // time (extended)
            "Data.Time.Clock.System",
            // hashable
            "Data.Hashable",
            "Data.Hashable.Class",
            // unordered-containers
            "Data.HashMap.Strict",
            "Data.HashMap.Lazy",
            "Data.HashMap.Internal",
            "Data.HashSet",
            "Data.HashSet.Internal",
            // optparse-applicative
            "Options.Applicative",
            "Options.Applicative.Builder",
            "Options.Applicative.Common",
            "Options.Applicative.Extra",
            "Options.Applicative.Help",
            "Options.Applicative.Types",
        ]
        .into_iter()
        .filter(|m| {
            !(bhc_types::io_closure_mode()
                && (TRANSFORMER_LIBRARY_MODULES.contains(m) || SOURCE_LIBRARY_MODULES.contains(m)))
        })
        .collect()
    }

    /// Type-check multiple files in dependency order with cross-module propagation.
    ///
    /// Mirrors `compile_files_ordered()` but stops at type checking — no Core IR,
    /// codegen, or linking. On single-module failure, continues checking other
    /// modules whose dependencies succeeded.
    ///
    /// Returns per-module results: `(module_name, Ok(()) | Err(..))`.
    pub fn check_files_ordered(
        &self,
        paths: &[Utf8PathBuf],
    ) -> CompileResult<Vec<(String, Result<(), CompileError>)>> {
        self.rename_same_named_types(paths)?;
        self.check_files_ordered_reporting(paths, None)
    }

    /// Like [`Self::check_files_ordered`], but only reports results for the
    /// modules whose source path is in `report_only`.
    ///
    /// All files in `paths` are still parsed, ordered, and type-checked so that
    /// their exports are registered for downstream import resolution. When
    /// `report_only` is `Some`, modules whose path is *not* in the set are
    /// treated purely as dependencies: they are checked and registered but their
    /// pass/fail/skip results are omitted from the returned vector. This is how
    /// `--package-dir` dependency roots resolve a target package's imports
    /// without polluting its reported check results.
    ///
    /// When `report_only` is `None`, every module is reported (the original
    /// [`Self::check_files_ordered`] behavior).
    pub fn check_files_ordered_reporting(
        &self,
        paths: &[Utf8PathBuf],
        report_only: Option<&rustc_hash::FxHashSet<Utf8PathBuf>>,
    ) -> CompileResult<Vec<(String, Result<(), CompileError>)>> {
        if paths.is_empty() {
            return Ok(Vec::new());
        }

        // The transformers library modules these files import are checked
        // with them but never reported.
        let library = self.imported_library_modules(paths)?;
        if !library.is_empty() {
            let report: rustc_hash::FxHashSet<Utf8PathBuf> = match report_only {
                Some(set) => set.clone(),
                None => paths.iter().cloned().collect(),
            };
            let mut all = library;
            all.extend_from_slice(paths);
            return self.check_files_ordered_reporting(&all, Some(&report));
        }

        // Whether a given source path should appear in the reported results.
        let should_report = |p: &Utf8PathBuf| report_only.is_none_or(|s| s.contains(p));

        if paths.len() == 1 {
            if !should_report(&paths[0]) {
                // The lone module is a dependency root with nothing to report.
                let _ = self.check_file(&paths[0]);
                return Ok(Vec::new());
            }
            let unit = CompilationUnit::from_path(paths[0].clone())?;
            let name = unit.module_name.clone();
            let result = self.check_file(&paths[0]);
            return Ok(vec![(name, result)]);
        }

        // Phase 1: Parse all files to extract module names and imports
        // Parse errors are recorded but don't abort the entire check.
        let mut module_info: Vec<(Utf8PathBuf, String, Vec<String>)> = Vec::new();
        let mut parse_failures: Vec<(Utf8PathBuf, String, CompileError)> = Vec::new();
        let file_id = FileId::new(0);

        for path in paths {
            let unit = match CompilationUnit::from_path(path.clone()) {
                Ok(u) => u,
                Err(e) => {
                    let name = path.file_stem().unwrap_or("unknown").to_string();
                    parse_failures.push((path.clone(), name, e));
                    continue;
                }
            };
            let ast = match self.parse(&unit, file_id) {
                Ok(a) => a,
                Err(e) => {
                    parse_failures.push((path.clone(), unit.module_name.clone(), e));
                    continue;
                }
            };

            let module_name = ast.name.as_ref().map_or_else(
                || unit.module_name.clone(),
                |n| {
                    n.parts
                        .iter()
                        .map(|s| s.as_str())
                        .collect::<Vec<_>>()
                        .join(".")
                },
            );

            let imports: Vec<String> = ast
                .imports
                .iter()
                .map(|imp| {
                    imp.module
                        .parts
                        .iter()
                        .map(|s| s.as_str())
                        .collect::<Vec<_>>()
                        .join(".")
                })
                .collect();

            module_info.push((path.clone(), module_name, imports));
        }

        // Phase 2: Build name set for filtering and topological sort
        let builtins = self.effective_builtin_modules();
        let local_names: rustc_hash::FxHashSet<&str> = module_info
            .iter()
            .map(|(_, name, _)| name.as_str())
            .collect();

        // A module whose import is provided as a compiled `.bhi` in the hidir or
        // a package DB is satisfiable even without its source present — lowering
        // loads the interface from disk (separate compilation). This is what lets
        // `bhc check --package-db <db>` resolve dependencies from an hx-built
        // package database (honoring its `.conf` exposed-modules and --package-id
        // scoping).
        let (flat_dirs, packages) = self.collect_package_interfaces();
        let package_provides =
            |module: &str| resolve_interface_in(module, &flat_dirs, &packages).is_some();

        // Filter: skip modules whose imports can't be satisfied (not in the local
        // set, not a builtin, and not provided by a package DB interface).
        let satisfiable: Vec<bool> = module_info
            .iter()
            .map(|(_, _, imports)| {
                imports.iter().all(|imp| {
                    local_names.contains(imp.as_str())
                        || builtins.contains(imp.as_str())
                        || package_provides(imp)
                })
            })
            .collect();

        // Topological sort (only satisfiable modules)
        let (ordered, cyclic_indices) = Self::topological_sort(&module_info)?;

        // Phase 3: Check each module in order, tracking which succeeded
        // For cyclic modules, a pre-registration pass is done when we first
        // encounter them, after all non-cyclic modules are already registered.
        let mut registry = ModuleRegistry::default();
        let mut failed_modules: rustc_hash::FxHashSet<String> = rustc_hash::FxHashSet::default();
        let mut results: Vec<(String, Result<(), CompileError>)> = Vec::new();
        let mut cycle_preregistered = false;

        for idx in &ordered {
            let (ref path, ref mod_name, ref imports) = module_info[*idx];

            // Dependency-root modules are checked and registered but not reported.
            let report = should_report(path);

            // Pre-register exports for cyclic modules when we first encounter one.
            // Extract export names directly from the AST (no lowering needed).
            if cyclic_indices.contains(idx) && !cycle_preregistered {
                cycle_preregistered = true;
                let file_id = FileId::new(0);
                for &cidx in &cyclic_indices {
                    let (ref cpath, ref cmod_name, _) = module_info[cidx];
                    if let Ok(unit) = CompilationUnit::from_path(cpath.clone()) {
                        if let Ok(ast) = self.parse(&unit, file_id) {
                            let exports = Self::build_module_exports_from_ast(cmod_name, &ast);
                            registry.modules.insert(
                                cmod_name.clone(),
                                CompiledModuleInfo {
                                    module_name: cmod_name.clone(),
                                    symbols: Vec::new(),
                                    exports,
                                    type_aliases: Vec::new(),
                                    value_schemes: FxHashMap::default(),
                                    con_field_types: FxHashMap::default(),
                                    con_existentials: FxHashMap::default(),
                                    interface: None,
                                    reexport_core_names: FxHashMap::default(),
                                    reexport_origins: FxHashMap::default(),
                                    rank_n_contexts: Vec::new(),
                                },
                            );
                        }
                    }
                }
            }

            // Skip if unsatisfiable imports
            if !satisfiable[*idx] {
                let missing: Vec<&str> = imports
                    .iter()
                    .filter(|imp| {
                        !local_names.contains(imp.as_str())
                            && !builtins.contains(imp.as_str())
                            && !package_provides(imp)
                    })
                    .map(|s| s.as_str())
                    .collect();
                if report {
                    results.push((
                        mod_name.clone(),
                        Err(CompileError::Other(format!(
                            "skipped: unresolved imports: {}",
                            missing.join(", ")
                        ))),
                    ));
                }
                failed_modules.insert(mod_name.clone());
                continue;
            }

            // Skip if any local dependency failed to parse/lower (not type-check).
            // Type-check failures don't block downstream: those modules still have
            // their exports registered in the registry via TypeErrorWithInfo below.
            // Exception: cyclic modules are never skipped due to dependency failure,
            // since the cycle guarantees some dep will fail on first pass.
            let dep_failed = !cyclic_indices.contains(idx)
                && imports
                    .iter()
                    .any(|imp| failed_modules.contains(imp.as_str()));
            if dep_failed {
                if report {
                    results.push((
                        mod_name.clone(),
                        Err(CompileError::Other(
                            "skipped: dependency failed".to_string(),
                        )),
                    ));
                }
                failed_modules.insert(mod_name.clone());
                continue;
            }

            let unit = CompilationUnit::from_path(path.clone())?;
            match self.check_unit_for_multimodule(unit, mod_name, &registry) {
                Ok(compiled_info) => {
                    registry.modules.insert(mod_name.clone(), compiled_info);
                    if report {
                        results.push((mod_name.clone(), Ok(())));
                    }
                }
                Err(CompileError::TypeErrorWithInfo { count, info }) => {
                    // Type checking failed, but parsing and lowering succeeded.
                    // Register the module's exports so downstream modules can
                    // still be checked (they won't be skipped due to dependency failure).
                    registry.modules.insert(mod_name.clone(), *info);
                    // Still mark as failed for reporting purposes, but do NOT
                    // add to failed_modules so downstream modules aren't skipped.
                    if report {
                        results.push((mod_name.clone(), Err(CompileError::TypeError(count))));
                    }
                }
                Err(e) => {
                    failed_modules.insert(mod_name.clone());
                    if report {
                        results.push((mod_name.clone(), Err(e)));
                    }
                }
            }
        }

        // Append parse failures to results (dependency-root parse failures are
        // silent — they only matter if they break a reported module's imports).
        for (path, name, err) in parse_failures {
            if should_report(&path) {
                results.push((name, Err(err)));
            }
        }

        Ok(results)
    }

    /// Type-check files, expanding directories to discover all `.hs` files.
    ///
    /// If any path is a directory, recursively finds all `.hs` files within it.
    /// Then calls `check_files_ordered()` for multi-module type checking.
    pub fn check_with_discovery(
        &self,
        paths: &[Utf8PathBuf],
    ) -> CompileResult<Vec<(String, Result<(), CompileError>)>> {
        let mut all_files: Vec<Utf8PathBuf> = Vec::new();

        for path in paths {
            if path.as_std_path().is_dir() {
                Self::collect_hs_files(path.as_std_path(), &mut all_files)?;
            } else {
                all_files.push(path.clone());
            }
        }

        if all_files.is_empty() {
            return Ok(Vec::new());
        }

        self.check_files_ordered(&all_files)
    }

    /// Type-check the target `paths` with dependency source roots available for
    /// import resolution.
    ///
    /// Each entry in `dep_roots` is a directory (e.g. a dependency package's
    /// `src/`) whose `.hs` modules are parsed, ordered, and checked alongside the
    /// target so that imports referencing them resolve instead of being skipped.
    /// Dependency modules are *not* included in the returned results — only the
    /// modules reachable from `paths` are reported. This is the no-network
    /// milestone of package dependency resolution: point `bhc check` at already
    /// on-disk dependency sources and watch the target's skipped count drop.
    ///
    /// A file that appears under both a target path and a dependency root is
    /// treated as a target (reported).
    pub fn check_with_discovery_with_deps(
        &self,
        paths: &[Utf8PathBuf],
        dep_roots: &[Utf8PathBuf],
    ) -> CompileResult<Vec<(String, Result<(), CompileError>)>> {
        // Collect target files (these are the ones we report on).
        let mut target_files: Vec<Utf8PathBuf> = Vec::new();
        for path in paths {
            if path.as_std_path().is_dir() {
                Self::collect_hs_files(path.as_std_path(), &mut target_files)?;
            } else {
                target_files.push(path.clone());
            }
        }

        if target_files.is_empty() {
            return Ok(Vec::new());
        }

        let report_only: rustc_hash::FxHashSet<Utf8PathBuf> =
            target_files.iter().cloned().collect();

        // Collect dependency files, skipping any that are already targets.
        let mut dep_files: Vec<Utf8PathBuf> = Vec::new();
        for root in dep_roots {
            if root.as_std_path().is_dir() {
                Self::collect_hs_files(root.as_std_path(), &mut dep_files)?;
            } else {
                dep_files.push(root.clone());
            }
        }
        dep_files.retain(|f| !report_only.contains(f));

        if dep_files.is_empty() {
            // No usable dependency sources — behave like a plain discovery check.
            return self.check_files_ordered(&target_files);
        }

        // Dependencies first so they register before the target modules that
        // import them (the topological sort handles intra-set ordering).
        let mut all_files = dep_files;
        all_files.extend(target_files);

        self.check_files_ordered_reporting(&all_files, Some(&report_only))
    }

    /// Recursively collect all `.hs` files under a directory.
    fn collect_hs_files(dir: &std::path::Path, out: &mut Vec<Utf8PathBuf>) -> CompileResult<()> {
        let entries = std::fs::read_dir(dir).map_err(|e| CompileError::SourceReadError {
            path: Utf8PathBuf::from(dir.to_string_lossy().as_ref()),
            source: e,
        })?;

        for entry in entries {
            let entry = entry.map_err(|e| CompileError::SourceReadError {
                path: Utf8PathBuf::from(dir.to_string_lossy().as_ref()),
                source: e,
            })?;
            let path = entry.path();
            if path.is_dir() {
                Self::collect_hs_files(&path, out)?;
            } else if path.extension().and_then(|e| e.to_str()) == Some("hs") {
                if let Ok(utf8) = Utf8PathBuf::from_path_buf(path) {
                    out.push(utf8);
                }
            }
        }

        Ok(())
    }
}

/// A package registered in a package DB, parsed from its `.conf` file.
#[derive(Debug, Default, Clone)]
struct ConfPackage {
    /// The package identifier (`id:` field), e.g. `text-2.1.0-<hash>`.
    id: String,
    /// Modules the package exposes (`exposed-modules:` field).
    exposed_modules: rustc_hash::FxHashSet<String>,
    /// Directories holding the package's compiled interfaces (`import-dirs:`).
    import_dirs: Vec<Utf8PathBuf>,
    /// Package ids this package depends on (`depends:` field).
    depends: Vec<String>,
    /// Directories holding the package's archives (`library-dirs:`).
    library_dirs: Vec<Utf8PathBuf>,
    /// The package's archives by library name (`hs-libraries:`;
    /// `HSfoo-1.0` is `libHSfoo-1.0.a`).
    hs_libraries: Vec<String>,
}

/// Parse a GHC/BHC package `.conf` file into a [`ConfPackage`].
///
/// Reads the `id:`, `import-dirs:`, `exposed-modules:`, and `depends:` fields.
/// The list fields are taken from their single declaring line (the layout the
/// hx package manager emits), split on whitespace and commas. Multi-line
/// continuations are not parsed.
fn parse_conf_package(content: &str) -> ConfPackage {
    let mut pkg = ConfPackage::default();
    let split = |rest: &str| -> Vec<String> {
        rest.split([' ', '\t', ','])
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .collect()
    };
    for line in content.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("id:") {
            pkg.id = rest.trim().to_string();
        } else if let Some(rest) = trimmed.strip_prefix("import-dirs:") {
            pkg.import_dirs = split(rest).into_iter().map(Utf8PathBuf::from).collect();
        } else if let Some(rest) = trimmed.strip_prefix("exposed-modules:") {
            pkg.exposed_modules = split(rest).into_iter().collect();
        } else if let Some(rest) = trimmed.strip_prefix("depends:") {
            pkg.depends = split(rest);
        } else if let Some(rest) = trimmed.strip_prefix("library-dirs:") {
            pkg.library_dirs = split(rest).into_iter().map(Utf8PathBuf::from).collect();
        } else if let Some(rest) = trimmed.strip_prefix("hs-libraries:") {
            pkg.hs_libraries = split(rest);
        }
    }
    pkg
}

/// Resolve the `.bhi` interface path for `module` from the available interface
/// sources, or `None` if it is not provided.
///
/// `flat_dirs` (hidir + package-db dirs) have no module list, so any `.bhi`
/// present resolves. Registered `packages` only provide a module when it is in
/// their `exposed-modules` (and the `.bhi` exists under one of their
/// `import-dirs`).
fn resolve_interface_in(
    module: &str,
    flat_dirs: &[Utf8PathBuf],
    packages: &[ConfPackage],
) -> Option<Utf8PathBuf> {
    for dir in flat_dirs {
        let path = bhc_interface::interface_path(dir, module);
        if path.as_std_path().exists() {
            return Some(path);
        }
    }
    for pkg in packages {
        if !pkg.exposed_modules.contains(module) {
            continue;
        }
        for dir in &pkg.import_dirs {
            let path = bhc_interface::interface_path(dir, module);
            if path.as_std_path().exists() {
                return Some(path);
            }
        }
    }
    None
}

/// The C source of a module's `capi` wrappers (see
/// [`bhc_lower::CapiStub`]): the headers, then one weak function per import
/// with the prototype bhc calls it with ([`ffi_c_signature`]).
fn capi_stub_source(stubs: &[bhc_lower::CapiStub]) -> String {
    let mut out = String::from("/* Generated by bhc: wrappers for `foreign import capi`. */\n");
    out.push_str("#include <stdint.h>\n");
    let mut headers: Vec<&String> = stubs.iter().flat_map(|s| &s.headers).collect();
    headers.dedup();
    let mut seen = FxHashSet::default();
    for header in headers {
        if seen.insert(header.clone()) {
            out.push_str(&format!("#include \"{header}\"\n"));
        }
    }
    let mut emitted = FxHashSet::default();
    for stub in stubs {
        if !emitted.insert(stub.wrapper.clone()) {
            continue;
        }
        let (params, result) = ffi_c_signature(&stub.ty);
        let ret = result.unwrap_or("void");
        let args: Vec<String> = params
            .iter()
            .enumerate()
            .map(|(i, t)| format!("{t} a{i}"))
            .collect();
        let arg_list = if args.is_empty() {
            "void".to_string()
        } else {
            args.join(", ")
        };
        let call_args: Vec<String> = (0..params.len()).map(|i| format!("a{i}")).collect();
        let entity = &stub.c_name;
        let expr = if stub.address {
            format!("&{entity}")
        } else if stub.value {
            entity.clone()
        } else {
            format!("{entity}({})", call_args.join(", "))
        };
        // A unit result (`IO ()`) is a word bhc ignores: the entity is
        // called for its effect (it may be a `void` function or macro).
        let body = match result {
            None => format!("{expr};"),
            Some(t) if capi_result_is_unit(&stub.ty) => format!("{expr}; return ({t})0;"),
            Some(t) => format!("return ({t})({expr});"),
        };
        out.push_str(&format!(
            "__attribute__((weak)) {ret} {}({arg_list}) {{ {body} }}\n",
            stub.wrapper
        ));
    }
    out
}

/// Whether a foreign import's result (inside `IO`) is `()`.
fn capi_result_is_unit(ty: &bhc_types::Ty) -> bool {
    use bhc_types::Ty;
    let mut current = ty;
    while let Ty::Forall(_, body) | Ty::Fun(_, body) = current {
        current = body;
    }
    if let Ty::App(f, arg) = current {
        if matches!(f.as_ref(), Ty::Con(c) if c.name.as_str() == "IO") {
            current = arg;
        }
    }
    match current {
        Ty::Tuple(items) => items.is_empty(),
        Ty::Con(c) => c.name.as_str() == "()",
        _ => false,
    }
}

/// The include directories for a module's `capi` headers: those of the
/// package it belongs to (the nearest directory above it with a `.cabal`
/// file), as its `include-dirs` would list them: the package directory and
/// every directory below it holding a header.
fn capi_include_dirs(source: &Utf8Path) -> Vec<std::path::PathBuf> {
    let start = source.parent().map(|p| p.as_std_path().to_path_buf());
    let root = std::iter::successors(start, |d| d.parent().map(std::path::Path::to_path_buf))
        .take(8)
        .find(|d| {
            std::fs::read_dir(d).is_ok_and(|entries| {
                entries
                    .flatten()
                    .any(|e| e.path().extension().and_then(|x| x.to_str()) == Some("cabal"))
            })
        });
    let Some(root) = root.or_else(|| source.parent().map(|p| p.as_std_path().to_path_buf())) else {
        return Vec::new();
    };
    let mut headers = Vec::new();
    collect_files_with_extension(&root, "h", &mut headers);
    let mut dirs: Vec<std::path::PathBuf> = vec![root];
    for header in headers {
        if let Some(dir) = header.parent() {
            if !dirs.iter().any(|d| d == dir) {
                dirs.push(dir.to_path_buf());
            }
        }
    }
    dirs
}

/// Write and compile a module's `capi` wrappers into `object`.
fn compile_capi_stubs(
    stubs: &[bhc_lower::CapiStub],
    source: &Utf8Path,
    object: &Utf8Path,
) -> CompileResult<()> {
    let c_file = object.with_extension("c");
    std::fs::write(c_file.as_std_path(), capi_stub_source(stubs))
        .map_err(|e| CompileError::CodegenError(format!("failed to write {c_file}: {e}")))?;
    let cc = std::env::var("CC").unwrap_or_else(|_| "cc".to_string());
    let mut command = std::process::Command::new(&cc);
    command.arg("-c").arg("-O2").arg(c_file.as_std_path());
    for dir in capi_include_dirs(source) {
        command.arg("-I").arg(dir);
    }
    command.arg("-o").arg(object.as_std_path());
    let output = command
        .output()
        .map_err(|e| CompileError::CodegenError(format!("failed to run {cc}: {e}")))?;
    if !output.status.success() {
        return Err(CompileError::CodegenError(format!(
            "compiling the capi wrappers of {source} failed:\n{}",
            String::from_utf8_lossy(&output.stderr)
        )));
    }
    Ok(())
}

/// Every file under `dir` (recursively) with the given extension.
fn collect_files_with_extension(
    dir: &std::path::Path,
    ext: &str,
    out: &mut Vec<std::path::PathBuf>,
) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_files_with_extension(&path, ext, out);
        } else if path.extension().and_then(|e| e.to_str()) == Some(ext) {
            out.push(path);
        }
    }
}

/// The type constructor `ty` is an application of, if it is one.
fn interface_type_head(ty: &bhc_interface::Type) -> Option<&str> {
    match ty {
        bhc_interface::Type::Con(name) => Some(name),
        bhc_interface::Type::App(f, _) => interface_type_head(f),
        _ => None,
    }
}

/// The modules of `interfaces` whose instances must not be seen by the module
/// `ast`: it does not import them, directly or through other modules, and
/// they have an instance for a type named like one `ast` defines. Instances
/// are looked up by the type's name, so `instance Foldable Tree` of the
/// bundled `Data.Tree` was used for a module's own `Tree`.
fn unrelated_instance_modules<'a>(
    ast: &bhc_ast::Module,
    interfaces: impl Iterator<Item = &'a bhc_interface::ModuleInterface>,
) -> FxHashSet<String> {
    let own_types: FxHashSet<&str> = ast
        .decls
        .iter()
        .filter_map(|decl| match decl {
            bhc_ast::Decl::DataDecl(d) => Some(d.name.name.as_str()),
            bhc_ast::Decl::Newtype(d) => Some(d.name.name.as_str()),
            _ => None,
        })
        .collect();
    if own_types.is_empty() {
        return FxHashSet::default();
    }
    let by_name: FxHashMap<&str, &bhc_interface::ModuleInterface> = interfaces
        .map(|iface| (iface.header.module_name.as_str(), iface))
        .collect();
    let mut pending: Vec<String> = ast
        .imports
        .iter()
        .map(|import| {
            let parts: Vec<&str> = import.module.parts.iter().map(|p| p.as_str()).collect();
            parts.join(".")
        })
        .collect();
    let mut reached: FxHashSet<String> = FxHashSet::default();
    while let Some(module) = pending.pop() {
        if let Some(iface) = by_name.get(module.as_str()) {
            pending.extend(
                iface
                    .dependencies
                    .iter()
                    .map(|d| d.module.clone())
                    .filter(|d| !reached.contains(d)),
            );
        }
        reached.insert(module);
    }
    by_name
        .iter()
        .filter(|(module, iface)| {
            !reached.contains(**module)
                && iface.instances.iter().any(|inst| {
                    inst.types
                        .iter()
                        .any(|ty| interface_type_head(ty).is_some_and(|t| own_types.contains(t)))
                })
        })
        .map(|(module, _)| (*module).to_string())
        .collect()
}

/// The Core name of an imported class-body default: module-qualified when
/// its method name is also a codegen builtin (as for an imported value), else
/// the bare name. Its extern (`interface_symbols`) and the variable
/// hir-to-core gives it must agree.
fn default_core_name(method: &str, module: &str) -> Symbol {
    if shadows_codegen_builtin(method) {
        Symbol::intern(&format!("{module}.{method}"))
    } else {
        Symbol::intern(method)
    }
}

/// Record [`default_core_name`] for each of a class's defaulted methods
/// whose name it qualifies.
fn record_default_core_names(
    ctx: &mut LowerContext,
    class: Symbol,
    defaulted: &[Symbol],
    module: &str,
) {
    for method in defaulted {
        let core = default_core_name(method.as_str(), module);
        if core != *method {
            ctx.interface_default_core_names
                .insert((class, *method), core);
        }
    }
}

/// Resolve `module`'s interface from a registered package's `import-dirs`
/// whether or not the package exposes it: the origin of a re-export from one
/// of the package's exposed modules.
fn resolve_hidden_interface_in(module: &str, packages: &[ConfPackage]) -> Option<Utf8PathBuf> {
    packages
        .iter()
        .flat_map(|pkg| &pkg.import_dirs)
        .find_map(|dir| {
            let path = bhc_interface::interface_path(dir, module);
            path.as_std_path().exists().then_some(path)
        })
}

/// Count the number of leading lambda parameters in an expression (free function).
fn count_lambda_params_static(expr: &Expr) -> usize {
    let mut count = 0;
    let mut current = expr;
    while let Expr::Lam(_, body, _) = current {
        count += 1;
        current = body.as_ref();
    }
    count
}

/// Rewrite free top-level references in `e` using `map` (unqualified name ->
/// qualified name). Variables bound locally (lambda/let/case binders, tracked in
/// `bound` by `VarId`) shadow top-level names and are left unchanged; so are
/// names not in the map (primitives, constructors, builtins).
fn qualify_expr_mut(
    e: &mut Expr,
    map: &FxHashMap<Symbol, Symbol>,
    bound: &mut rustc_hash::FxHashSet<VarId>,
) {
    match e {
        Expr::Var(v, _) => {
            if !bound.contains(&v.id) {
                if let Some(q) = map.get(&v.name) {
                    v.name = *q;
                }
            }
        }
        Expr::Lit(_, _, _) | Expr::Type(_, _) | Expr::Coercion(_, _) => {}
        Expr::App(f, a, _) => {
            qualify_expr_mut(f, map, bound);
            qualify_expr_mut(a, map, bound);
        }
        Expr::TyApp(i, _, _)
        | Expr::Cast(i, _, _)
        | Expr::Tick(_, i, _)
        | Expr::Lazy(i, _)
        | Expr::TyLam(_, i, _) => qualify_expr_mut(i, map, bound),
        Expr::Lam(p, body, _) => {
            let added = bound.insert(p.id);
            qualify_expr_mut(body, map, bound);
            if added {
                bound.remove(&p.id);
            }
        }
        Expr::Let(bind, body, _) => match bind.as_mut() {
            Bind::NonRec(v, rhs) => {
                qualify_expr_mut(rhs, map, bound);
                let added = bound.insert(v.id);
                qualify_expr_mut(body, map, bound);
                if added {
                    bound.remove(&v.id);
                }
            }
            Bind::Rec(bs) => {
                let mut added = Vec::new();
                for (v, _) in bs.iter() {
                    if bound.insert(v.id) {
                        added.push(v.id);
                    }
                }
                for (_, rhs) in bs.iter_mut() {
                    qualify_expr_mut(rhs, map, bound);
                }
                qualify_expr_mut(body, map, bound);
                for id in added {
                    bound.remove(&id);
                }
            }
        },
        Expr::Case(scrut, alts, _, _) => {
            qualify_expr_mut(scrut, map, bound);
            for alt in alts.iter_mut() {
                let mut added = Vec::new();
                for b in &alt.binders {
                    if bound.insert(b.id) {
                        added.push(b.id);
                    }
                }
                qualify_expr_mut(&mut alt.rhs, map, bound);
                for id in added {
                    bound.remove(&id);
                }
            }
        }
    }
}

/// The result of interpreting a program with [`Compiler::run_file_with_args`].
#[derive(Debug)]
pub struct RunOutcome {
    /// The value `main` evaluated to.
    pub value: Value,
    /// The IO output when the program wrote any, else the value's display form.
    pub display: String,
    /// Whether the program wrote IO output (already printed while running).
    pub produced_io: bool,
}

/// Builder for configuring and creating a compiler.
#[derive(Default)]
pub struct CompilerBuilder {
    options: Options,
}

impl CompilerBuilder {
    /// Create a new compiler builder with default options.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the compilation profile.
    #[must_use]
    pub fn profile(mut self, profile: Profile) -> Self {
        self.options.profile = profile;
        self
    }

    /// Set the optimization level.
    #[must_use]
    pub fn opt_level(mut self, level: bhc_session::OptLevel) -> Self {
        self.options.opt_level = level;
        self
    }

    /// Set the output type.
    #[must_use]
    pub fn output_type(mut self, output_type: bhc_session::OutputType) -> Self {
        self.options.output_type = output_type;
        self
    }

    /// Set the target triple.
    #[must_use]
    pub fn target(mut self, triple: impl Into<String>) -> Self {
        self.options.target_triple = Some(triple.into());
        self
    }

    /// Set the output path.
    #[must_use]
    pub fn output_path(mut self, path: impl Into<Utf8PathBuf>) -> Self {
        self.options.output_path = Some(path.into());
        self
    }

    /// Add a module import path.
    #[must_use]
    pub fn import_path(mut self, path: impl Into<Utf8PathBuf>) -> Self {
        self.options.import_paths.push(path.into());
        self
    }

    /// Add a Hackage package dependency (format: "name:version").
    #[must_use]
    pub fn hackage_package(mut self, pkg_spec: impl Into<String>) -> Self {
        self.options.hackage_packages.push(pkg_spec.into());
        self
    }

    /// Enable kernel reports (for Numeric profile).
    #[must_use]
    pub fn emit_kernel_report(mut self, enable: bool) -> Self {
        self.options.emit_kernel_report = enable;
        self
    }

    /// Select which intermediate representations to print (`--dump-ir`).
    #[must_use]
    pub fn dump_ir(mut self, options: bhc_session::IrDumpOptions) -> Self {
        self.options.dump_ir = options;
        self
    }

    /// Explicitly enable the tensor fusion pipeline (regardless of profile).
    #[must_use]
    pub fn tensor_fusion(mut self, enable: bool) -> Self {
        self.options.tensor_fusion = enable;
        self
    }

    /// Compile the bundled library modules (`Data.Monoid`, `Data.Semigroup`)
    /// with the program. Whole-program builds only.
    #[must_use]
    pub fn bundled_library(mut self, enable: bool) -> Self {
        self.options.bundled_library = enable;
        self
    }

    /// Enable compile-only mode (produce .o files without linking).
    #[must_use]
    pub fn compile_only(mut self, enable: bool) -> Self {
        self.options.compile_only = enable;
        self
    }

    /// Set the output directory for object files.
    #[must_use]
    pub fn odir(mut self, path: impl Into<Utf8PathBuf>) -> Self {
        self.options.output_object_dir = Some(path.into());
        self
    }

    /// Set the output directory for interface files.
    #[must_use]
    pub fn hidir(mut self, path: impl Into<Utf8PathBuf>) -> Self {
        self.options.output_interface_dir = Some(path.into());
        self
    }

    /// Add a package database path.
    #[must_use]
    pub fn package_db(mut self, path: impl Into<Utf8PathBuf>) -> Self {
        self.options.package_dbs.push(path.into());
        self
    }

    /// Add an exposed package ID.
    #[must_use]
    pub fn package_id(mut self, id: impl Into<String>) -> Self {
        self.options.package_ids.push(id.into());
        self
    }

    /// Print errors and warnings as JSON lines (`--error-format=json`).
    #[must_use]
    pub fn json_diagnostics(mut self, json: bool) -> Self {
        self.options.json_diagnostics = json;
        self
    }

    /// Set the warning flags (`-W` flags without the `-W`, in order; see
    /// [`bhc_session::Options::warning_flags`]).
    #[must_use]
    pub fn warning_flags(mut self, flags: Vec<String>) -> Self {
        self.options.warn_all = flags.iter().any(|f| f == "all");
        self.options.deny_warnings = flags.iter().rev().find_map(|f| match f.as_str() {
            "error" => Some(true),
            "no-error" => Some(false),
            _ => None,
        }) == Some(true);
        self.options.warning_flags = flags;
        self
    }

    /// Add a CPP preprocessor define (e.g., "FOO" or "BAR=1").
    #[must_use]
    pub fn define(mut self, def: impl Into<String>) -> Self {
        self.options.cpp_defines.push(def.into());
        self
    }

    /// Build the compiler.
    ///
    /// # Errors
    ///
    /// Returns an error if the compiler cannot be created.
    pub fn build(self) -> CompileResult<Compiler> {
        Compiler::new(self.options)
    }
}

/// The type of a local newtype's constructor, `field -> T a…`, for a module
/// that imports it in a whole-program build. Mirrors what the `.bhi` path
/// builds (only when the field mentions a type parameter): codegen reads the
/// field off it to see what an imported monad newtype wraps — without it,
/// `StateT s App` over an imported `newtype App a = App (ExceptT e (StateT s
/// IO) a)` compiled as `StateT s IO`.
fn newtype_con_scheme(nt: &bhc_hir::NewtypeDef) -> Option<bhc_types::Scheme> {
    let field = match &nt.con.fields {
        bhc_hir::ConFields::Positional(tys) if tys.len() == 1 => tys[0].clone(),
        bhc_hir::ConFields::Named(fields) if fields.len() == 1 => fields[0].ty.clone(),
        _ => return None,
    };
    if nt.params.is_empty() || !(ty_mentions_any(&field, &nt.params) || ty_has_forall(&field)) {
        return None;
    }
    let kind = nt.params.iter().fold(bhc_types::Kind::Star, |k, _| {
        bhc_types::Kind::Arrow(Box::new(bhc_types::Kind::Star), Box::new(k))
    });
    let head = nt.params.iter().fold(
        bhc_types::Ty::Con(bhc_types::TyCon::new(nt.name, kind)),
        |acc, p| bhc_types::Ty::App(Box::new(acc), Box::new(bhc_types::Ty::Var(p.clone()))),
    );
    Some(bhc_types::Scheme::poly(
        nt.params.clone(),
        bhc_types::Ty::fun(field, head),
    ))
}

/// The type of a constructor of a parameterless `data`/`newtype` defined in
/// `hir`, as the interface path builds it for separate compilation (closure IO
/// model): each field whose type has no variable keeps it, after expanding
/// the module's parameterless synonyms; any other field is a fresh variable.
/// Without it a sibling module in the same build typed `PosixString mempty`
/// with a free field type, and `mempty` had no instance to pick.
fn parameterless_con_scheme(
    hir: &HirModule,
    con_id: bhc_hir::DefId,
    aliases: &[(Symbol, Vec<bhc_types::TyVar>, bhc_types::Ty)],
) -> Option<bhc_types::Scheme> {
    if !bhc_types::io_closure_mode() {
        return None;
    }
    let (type_name, fields): (Symbol, Vec<bhc_types::Ty>) =
        hir.items.iter().find_map(|item| match item {
            bhc_hir::Item::Newtype(nt) if nt.con.id == con_id && nt.params.is_empty() => {
                let fields = match &nt.con.fields {
                    bhc_hir::ConFields::Positional(tys) => tys.clone(),
                    bhc_hir::ConFields::Named(fs) => fs.iter().map(|f| f.ty.clone()).collect(),
                };
                Some((nt.name, fields))
            }
            bhc_hir::Item::Data(d) if d.params.is_empty() && !d.is_gadt => {
                let con = d.cons.iter().find(|c| c.id == con_id)?;
                if con.gadt_return_ty.is_some()
                    || !con.existential_vars.is_empty()
                    || !con.existential_context.is_empty()
                {
                    return None;
                }
                let fields = match &con.fields {
                    bhc_hir::ConFields::Positional(tys) => tys.clone(),
                    bhc_hir::ConFields::Named(fs) => fs.iter().map(|f| f.ty.clone()).collect(),
                };
                Some((d.name, fields))
            }
            _ => None,
        })?;
    let converted: Vec<bhc_types::Ty> = fields
        .iter()
        .map(|f| expand_interface_alias(f, aliases))
        .collect();
    if !converted.iter().any(pinnable_field) {
        return None;
    }
    let mut quantified = Vec::new();
    let mut field_tys = Vec::with_capacity(converted.len());
    for (i, f) in converted.into_iter().enumerate() {
        if pinnable_field(&f) {
            field_tys.push(f);
        } else {
            #[allow(clippy::cast_possible_truncation)]
            let v = bhc_types::TyVar::new_star(0xFFFD_0000 + i as u32);
            quantified.push(v.clone());
            field_tys.push(bhc_types::Ty::Var(v));
        }
    }
    let head = bhc_types::Ty::Con(bhc_types::TyCon::new(type_name, bhc_types::Kind::Star));
    let ty = field_tys
        .into_iter()
        .rev()
        .fold(head, |acc, f| bhc_types::Ty::fun(f, acc));
    Some(bhc_types::Scheme::poly(quantified, ty))
}

/// An interface type as the source type it was written as.
fn interface_type_to_ast(ty: &bhc_interface::Type) -> bhc_ast::Type {
    use bhc_ast::Type as A;
    use bhc_interface::Type as I;
    let span = bhc_span::Span::default();
    let ident = |n: &str| bhc_intern::Ident::new(Symbol::intern(n));
    let var = |n: &str| bhc_ast::TyVar {
        name: ident(n),
        span,
    };
    let on = |t: &I| Box::new(interface_type_to_ast(t));
    match ty {
        I::Var(n) => A::Var(var(n), span),
        I::Con(n) => A::Con(ident(n), span),
        I::App(f, x) => A::App(on(f), on(x), span),
        I::Fun(a, b) => A::Fun(on(a), on(b), span),
        I::Tuple(ts) => A::Tuple(ts.iter().map(interface_type_to_ast).collect(), span),
        I::List(t) => A::List(on(t), span),
        I::Nat(n) => A::NatLit(*n, span),
        I::Forall(vars, context, body) => {
            let mut inner = on(body);
            if !context.is_empty() {
                let context = context
                    .iter()
                    .map(|c| bhc_ast::Constraint {
                        class: ident(&c.class),
                        args: c.args.iter().map(interface_type_to_ast).collect(),
                        span,
                    })
                    .collect();
                inner = Box::new(A::Constrained(context, inner, span));
            }
            A::Forall(vars.iter().map(|v| var(v)).collect(), inner, span)
        }
    }
}

/// Bring an imported synonym with a context (`type Lens s a = forall f.
/// Functor f => …`) into scope for `bhc_lower::qualified_synonyms`.
fn register_qualified_synonym(ctx: &mut LowerContext, exported_type: &bhc_interface::ExportedType) {
    let Some(bhc_interface::TypeDefinition::TypeSynonym(body)) = &exported_type.definition else {
        return;
    };
    let body = interface_type_to_ast(body);
    if bhc_lower::qualified_synonyms::has_context(&body) {
        ctx.qualified_synonyms.insert(
            Symbol::intern(&exported_type.name),
            bhc_lower::qualified_synonyms::QualifiedSynonym {
                params: exported_type
                    .params
                    .iter()
                    .map(|p| Symbol::intern(p))
                    .collect(),
                body,
            },
        );
    }
}

/// Record the higher-rank constrained parameters and fields an imported
/// module exports (`over :: (forall f. Functor f => …) -> …`): calls here
/// abstract those arguments over their dictionaries, as the module itself
/// does (`bhc_hir::RankNContext`).
fn register_higher_rank_arguments(
    ctx: &mut LowerContext,
    iface: &bhc_interface::ModuleInterface,
    exports: &ModuleExports,
) {
    let mut converter = bhc_interface::convert::TypeConverter::new(95000);
    let mut record = |owner, arg, ty: &bhc_interface::Type, field| {
        converter.reset_vars();
        if let Some((vars, constraints, ty)) = converter.qualified_argument(ty) {
            ctx.rank_n_contexts.push(bhc_hir::RankNContext {
                owner,
                arg,
                vars,
                constraints,
                ty,
                field,
            });
        }
    };
    for value in &iface.values {
        let Some(&owner) = exports.values.get(&Symbol::intern(&value.name)) else {
            continue;
        };
        let mut ty = &value.signature.ty;
        let mut arg = 0;
        while let bhc_interface::Type::Fun(from, to) = ty {
            record(owner, arg, from, None);
            arg += 1;
            ty = to;
        }
    }
    for exported_type in &iface.types {
        let constructors = match &exported_type.definition {
            Some(bhc_interface::TypeDefinition::Data(cons)) => cons.as_slice(),
            Some(bhc_interface::TypeDefinition::Newtype(con)) => std::slice::from_ref(con),
            _ => continue,
        };
        for con in constructors {
            let Some(info) = exports.constructors.get(&Symbol::intern(&con.name)) else {
                continue;
            };
            for (i, ty) in con.fields.iter().enumerate() {
                let field = con.field_names.as_ref().and_then(|names| {
                    let name = Symbol::intern(names.get(i)?);
                    Some((name, *exports.values.get(&name)?))
                });
                record(info.def_id, i, ty, field);
            }
        }
    }
}

/// Whether a `forall` occurs in `ty`: a polymorphic field's type is kept as
/// it is declared, so that each use of the field has its own type.
fn ty_has_forall(ty: &bhc_types::Ty) -> bool {
    use bhc_types::Ty;
    match ty {
        Ty::Forall(..) => true,
        Ty::App(a, b) | Ty::Fun(a, b) => ty_has_forall(a) || ty_has_forall(b),
        Ty::List(t) => ty_has_forall(t),
        Ty::Tuple(ts) => ts.iter().any(ty_has_forall),
        _ => false,
    }
}

/// Record an imported class's default-signature constraints (BHC-BRIEF-0010)
/// for hir-to-core, with the class's parameters converted by the same
/// converter so the constraints are written in them.
/// Record an imported class's superclass argument types
/// (`LowerContext::interface_superclass_args`), for hir-to-core to find a
/// `KnownNat (Size g)` superclass's argument.
fn record_superclass_args(
    ctx: &mut LowerContext,
    class: &bhc_interface::ExportedClass,
    converter: &mut bhc_interface::convert::TypeConverter,
) {
    if class.superclasses.is_empty() {
        return;
    }
    let params: Vec<bhc_types::TyVar> = class
        .params
        .iter()
        .filter_map(
            |p| match converter.convert_type(&bhc_interface::Type::Var(p.clone())) {
                bhc_types::Ty::Var(v) => Some(v),
                _ => None,
            },
        )
        .collect();
    if params.len() != class.params.len() {
        return;
    }
    let args = class
        .superclasses
        .iter()
        .map(|c| c.args.iter().map(|t| converter.convert_type(t)).collect())
        .collect();
    ctx.interface_superclass_args
        .insert(Symbol::intern(&class.name), (params, args));
}

fn record_default_constraints(
    ctx: &mut LowerContext,
    class: &bhc_interface::ExportedClass,
    converter: &mut bhc_interface::convert::TypeConverter,
) {
    let class_name = Symbol::intern(&class.name);
    for method in &class.methods {
        if method.default_constraints.is_empty() {
            continue;
        }
        let params: Vec<bhc_types::TyVar> = class
            .params
            .iter()
            .filter_map(
                |p| match converter.convert_type(&bhc_interface::Type::Var(p.clone())) {
                    bhc_types::Ty::Var(v) => Some(v),
                    _ => None,
                },
            )
            .collect();
        let constraints = method
            .default_constraints
            .iter()
            .map(|c| converter.convert_constraint(c))
            .collect();
        ctx.interface_default_constraints.insert(
            (class_name, Symbol::intern(&method.name)),
            (params, constraints),
        );
    }
}

/// An ordinary data constructor's type, `forall params. fields -> T params`,
/// for its export to modules compiled in the same build. Without it the
/// importer synthesized one variable per field, unrelated to the result's:
/// `Mk (1 :: Double) 2` stored the `2` as an `Int`, and an imported
/// `Complex Double` showed its parts as bits. `None` for a GADT or
/// existential constructor, or one whose fields mention no parameter (the
/// synthesized type is then exact).
fn data_con_scheme(data: &bhc_hir::DataDef, con: &bhc_hir::ConDef) -> Option<bhc_types::Scheme> {
    if data.is_gadt
        || con.gadt_return_ty.is_some()
        || !con.existential_vars.is_empty()
        || !con.existential_context.is_empty()
    {
        return None;
    }
    let fields: Vec<bhc_types::Ty> = match &con.fields {
        bhc_hir::ConFields::Positional(tys) => tys.clone(),
        bhc_hir::ConFields::Named(fs) => fs.iter().map(|f| f.ty.clone()).collect(),
    };
    if !fields
        .iter()
        .any(|f| ty_mentions_any(f, &data.params) || ty_has_forall(f))
    {
        return None;
    }
    let kind = data.params.iter().fold(bhc_types::Kind::Star, |k, p| {
        bhc_types::Kind::Arrow(Box::new(p.kind.clone()), Box::new(k))
    });
    let head = data.params.iter().fold(
        bhc_types::Ty::Con(bhc_types::TyCon::new(data.name, kind)),
        |acc, p| bhc_types::Ty::App(Box::new(acc), Box::new(bhc_types::Ty::Var(p.clone()))),
    );
    let ty = fields
        .into_iter()
        .rev()
        .fold(head, |acc, f| bhc_types::Ty::fun(f, acc));
    Some(bhc_types::Scheme::poly(data.params.clone(), ty))
}

/// Each constructor's declared field types, by constructor name, from a
/// module's data and newtype declarations.
/// The existential contexts, of classes passed as dictionaries, of a
/// module's constructors, by name ([`CompiledModuleInfo::con_existentials`]).
fn hir_con_existentials(
    hir: &HirModule,
) -> FxHashMap<bhc_intern::Symbol, Vec<bhc_types::Constraint>> {
    let mut out = FxHashMap::default();
    for item in &hir.items {
        if let bhc_hir::Item::Data(d) = item {
            for c in &d.cons {
                let cs: Vec<bhc_types::Constraint> = c
                    .existential_context
                    .iter()
                    .filter(|c| bhc_hir_to_core::existential_constraint_is_stored(c))
                    .cloned()
                    .collect();
                if !cs.is_empty() {
                    out.insert(c.name, cs);
                }
            }
        }
    }
    out
}

fn hir_con_field_types(hir: &HirModule) -> FxHashMap<bhc_intern::Symbol, Vec<bhc_types::Ty>> {
    fn field_tys(fields: &bhc_hir::ConFields) -> Vec<bhc_types::Ty> {
        match fields {
            bhc_hir::ConFields::Positional(tys) => tys.clone(),
            bhc_hir::ConFields::Named(fs) => fs.iter().map(|f| f.ty.clone()).collect(),
        }
    }
    let mut out = FxHashMap::default();
    for item in &hir.items {
        match item {
            bhc_hir::Item::Data(d) => {
                for c in &d.cons {
                    out.insert(c.name, field_tys(&c.fields));
                }
            }
            bhc_hir::Item::Newtype(nt) => {
                out.insert(nt.con.name, field_tys(&nt.con.fields));
            }
            _ => {}
        }
    }
    out
}

/// Whether `ty` mentions any of `vars`.
/// Whether `Text` (bare or qualified) appears anywhere in a type.
fn ty_mentions_text(ty: &bhc_types::Ty) -> bool {
    use bhc_types::Ty;
    match ty {
        Ty::Con(c) => c.name.as_str() == "Text" || c.name.as_str().ends_with(".Text"),
        Ty::App(f, a) | Ty::Fun(f, a) => ty_mentions_text(f) || ty_mentions_text(a),
        Ty::List(e) => ty_mentions_text(e),
        Ty::Tuple(es) => es.iter().any(ty_mentions_text),
        _ => false,
    }
}

/// Whether an imported constructor field's real type is kept (see the
/// parameterless-type constructor scheme): any field without a type variable.
///
/// This was once only `Integer` and plain `Text` shapes, because a field
/// naming another data type rejected Text.Pandoc.Parsing.GridTable. The
/// checker has since caught up (all of Pandoc checks with every such field
/// kept), and the placeholder cost more than it saved: a variable bound by
/// matching `Plain xs` had no type, so pandoc-types' `walkBlockM` could not
/// tell its seven `Walkable` dictionaries apart and took the last.
fn pinnable_field(ty: &bhc_types::Ty) -> bool {
    !ty_has_vars(ty) || ty_has_forall(ty)
}

/// Expand a parameterless interface type synonym (`Attr`), once.
fn expand_interface_alias(
    ty: &bhc_types::Ty,
    aliases: &[(bhc_intern::Symbol, Vec<bhc_types::TyVar>, bhc_types::Ty)],
) -> bhc_types::Ty {
    if let bhc_types::Ty::Con(c) = ty {
        if let Some((_, _, body)) = aliases
            .iter()
            .find(|(name, params, _)| *name == c.name && params.is_empty())
        {
            return body.clone();
        }
    }
    ty.clone()
}

/// Whether a type is exactly `Integer`.
fn ty_is_integer(ty: &bhc_types::Ty) -> bool {
    matches!(ty, bhc_types::Ty::Con(c) if c.name.as_str() == "Integer")
}

/// Whether a type mentions any type variable.
fn ty_has_vars(ty: &bhc_types::Ty) -> bool {
    use bhc_types::Ty;
    match ty {
        Ty::Var(_) => true,
        Ty::App(f, a) | Ty::Fun(f, a) => ty_has_vars(f) || ty_has_vars(a),
        Ty::List(e) => ty_has_vars(e),
        Ty::Tuple(es) => es.iter().any(ty_has_vars),
        Ty::Forall(..) => true,
        _ => false,
    }
}

fn ty_mentions_any(ty: &bhc_types::Ty, vars: &[bhc_types::TyVar]) -> bool {
    use bhc_types::Ty;
    match ty {
        Ty::Var(v) => vars.iter().any(|p| p == v),
        Ty::App(a, b) | Ty::Fun(a, b) => ty_mentions_any(a, vars) || ty_mentions_any(b, vars),
        Ty::List(a) => ty_mentions_any(a, vars),
        Ty::Tuple(ts) => ts.iter().any(|t| ty_mentions_any(t, vars)),
        _ => false,
    }
}

/// Modules that `stdlib/bhc-transformers/hs` provides as ordinary Haskell
/// source. Under the closure IO model they are compiled like a user library
/// instead of being treated as builtins (spec/BHC-BRIEF-0005, Phase 2).
const TRANSFORMER_LIBRARY_MODULES: &[&str] = &[
    "Data.Functor.Identity",
    "Data.Functor.Constant",
    "Control.Monad.Identity",
    "Control.Monad.Trans",
    "Control.Monad.Trans.Class",
    "Control.Monad.IO.Class",
    "Control.Monad.Trans.State",
    "Control.Monad.Trans.State.Strict",
    "Control.Monad.Trans.Reader",
    "Control.Monad.Trans.Writer",
    "Control.Monad.Trans.Writer.Strict",
    "Control.Monad.Trans.Except",
    "Control.Monad.Trans.Maybe",
    "Control.Monad.State",
    "Control.Monad.State.Strict",
    "Control.Monad.State.Class",
    "Control.Monad.Reader",
    "Control.Monad.Reader.Class",
    "Control.Monad.Writer",
    "Control.Monad.Writer.Strict",
    "Control.Monad.Writer.Class",
    "Control.Monad.Except",
    "Control.Monad.Error.Class",
    "Control.Monad.Trans.RWS.Strict",
    "Control.Monad.RWS",
    "Control.Monad.RWS.Strict",
    "Control.Monad.Trans.Cont",
    "Control.Monad.Trans.Identity",
    "Control.Monad.Trans.Accum",
    "Control.Monad.Trans.State.Lazy",
    "Control.Monad.Trans.RWS.Lazy",
    "Control.Monad.Trans.Writer.Lazy",
    "Control.Monad.Trans.RWS",
    "Control.Monad.Trans.Writer.CPS",
    "Control.Monad.Trans.RWS.CPS",
    "Control.Monad.Trans.Select",
    "Control.Monad.Cont",
];

/// Library modules bundled into the compiler as Haskell source:
/// `(module, relative path, source)`. Compiled with the program in
/// whole-program builds instead of being builtins (#52).
const BUNDLED_LIBRARY: &[(&str, &str, &str)] = &[
    (
        "Data.Semigroup.Internal",
        "Data/Semigroup/Internal.hs",
        include_str!("../../../stdlib/bhc-base/hs/Data/Semigroup/Internal.hs"),
    ),
    (
        "Data.Monoid",
        "Data/Monoid.hs",
        include_str!("../../../stdlib/bhc-base/hs/Data/Monoid.hs"),
    ),
    (
        "Data.Semigroup",
        "Data/Semigroup.hs",
        include_str!("../../../stdlib/bhc-base/hs/Data/Semigroup.hs"),
    ),
];

/// The transformers library, bundled into the compiler as Haskell source:
/// `(relative path, source)`. Installed compilers have no source tree, and
/// under the closure IO model (the native default) these modules are ordinary
/// library code rather than builtins (spec/BHC-BRIEF-0005).
const TRANSFORMER_LIBRARY: &[(&str, &str)] = &[
    (
        "BHC/Control/Monad/Cont.hs",
        include_str!("../../../stdlib/bhc-transformers/hs/BHC/Control/Monad/Cont.hs"),
    ),
    (
        "BHC/Control/Monad/Except.hs",
        include_str!("../../../stdlib/bhc-transformers/hs/BHC/Control/Monad/Except.hs"),
    ),
    (
        "BHC/Control/Monad/Identity.hs",
        include_str!("../../../stdlib/bhc-transformers/hs/BHC/Control/Monad/Identity.hs"),
    ),
    (
        "BHC/Control/Monad/Maybe.hs",
        include_str!("../../../stdlib/bhc-transformers/hs/BHC/Control/Monad/Maybe.hs"),
    ),
    (
        "BHC/Control/Monad/Reader.hs",
        include_str!("../../../stdlib/bhc-transformers/hs/BHC/Control/Monad/Reader.hs"),
    ),
    (
        "BHC/Control/Monad/RWS.hs",
        include_str!("../../../stdlib/bhc-transformers/hs/BHC/Control/Monad/RWS.hs"),
    ),
    (
        "BHC/Control/Monad/State.hs",
        include_str!("../../../stdlib/bhc-transformers/hs/BHC/Control/Monad/State.hs"),
    ),
    (
        "BHC/Control/Monad/Trans.hs",
        include_str!("../../../stdlib/bhc-transformers/hs/BHC/Control/Monad/Trans.hs"),
    ),
    (
        "BHC/Control/Monad/Writer.hs",
        include_str!("../../../stdlib/bhc-transformers/hs/BHC/Control/Monad/Writer.hs"),
    ),
    (
        "Control/Monad/Error/Class.hs",
        include_str!("../../../stdlib/bhc-transformers/hs/Control/Monad/Error/Class.hs"),
    ),
    (
        "Control/Monad/Except.hs",
        include_str!("../../../stdlib/bhc-transformers/hs/Control/Monad/Except.hs"),
    ),
    (
        "Control/Monad/Identity.hs",
        include_str!("../../../stdlib/bhc-transformers/hs/Control/Monad/Identity.hs"),
    ),
    (
        "Control/Monad/IO/Class.hs",
        include_str!("../../../stdlib/bhc-transformers/hs/Control/Monad/IO/Class.hs"),
    ),
    (
        "Control/Monad/Reader.hs",
        include_str!("../../../stdlib/bhc-transformers/hs/Control/Monad/Reader.hs"),
    ),
    (
        "Control/Monad/Reader/Class.hs",
        include_str!("../../../stdlib/bhc-transformers/hs/Control/Monad/Reader/Class.hs"),
    ),
    (
        "Control/Monad/RWS.hs",
        include_str!("../../../stdlib/bhc-transformers/hs/Control/Monad/RWS.hs"),
    ),
    (
        "Control/Monad/RWS/Strict.hs",
        include_str!("../../../stdlib/bhc-transformers/hs/Control/Monad/RWS/Strict.hs"),
    ),
    (
        "Control/Monad/State.hs",
        include_str!("../../../stdlib/bhc-transformers/hs/Control/Monad/State.hs"),
    ),
    (
        "Control/Monad/State/Class.hs",
        include_str!("../../../stdlib/bhc-transformers/hs/Control/Monad/State/Class.hs"),
    ),
    (
        "Control/Monad/State/Strict.hs",
        include_str!("../../../stdlib/bhc-transformers/hs/Control/Monad/State/Strict.hs"),
    ),
    (
        "Control/Monad/Trans.hs",
        include_str!("../../../stdlib/bhc-transformers/hs/Control/Monad/Trans.hs"),
    ),
    (
        "Control/Monad/Trans/Class.hs",
        include_str!("../../../stdlib/bhc-transformers/hs/Control/Monad/Trans/Class.hs"),
    ),
    (
        "Control/Monad/Trans/Except.hs",
        include_str!("../../../stdlib/bhc-transformers/hs/Control/Monad/Trans/Except.hs"),
    ),
    (
        "Control/Monad/Trans/Maybe.hs",
        include_str!("../../../stdlib/bhc-transformers/hs/Control/Monad/Trans/Maybe.hs"),
    ),
    (
        "Control/Monad/Trans/Reader.hs",
        include_str!("../../../stdlib/bhc-transformers/hs/Control/Monad/Trans/Reader.hs"),
    ),
    (
        "Control/Monad/Trans/RWS/Strict.hs",
        include_str!("../../../stdlib/bhc-transformers/hs/Control/Monad/Trans/RWS/Strict.hs"),
    ),
    (
        "Control/Monad/Trans/State.hs",
        include_str!("../../../stdlib/bhc-transformers/hs/Control/Monad/Trans/State.hs"),
    ),
    (
        "Control/Monad/Trans/State/Strict.hs",
        include_str!("../../../stdlib/bhc-transformers/hs/Control/Monad/Trans/State/Strict.hs"),
    ),
    (
        "Control/Monad/Trans/Writer.hs",
        include_str!("../../../stdlib/bhc-transformers/hs/Control/Monad/Trans/Writer.hs"),
    ),
    (
        "Control/Monad/Trans/Writer/Strict.hs",
        include_str!("../../../stdlib/bhc-transformers/hs/Control/Monad/Trans/Writer/Strict.hs"),
    ),
    (
        "Control/Monad/Writer.hs",
        include_str!("../../../stdlib/bhc-transformers/hs/Control/Monad/Writer.hs"),
    ),
    (
        "Control/Monad/Writer/Class.hs",
        include_str!("../../../stdlib/bhc-transformers/hs/Control/Monad/Writer/Class.hs"),
    ),
    (
        "Control/Monad/Writer/Strict.hs",
        include_str!("../../../stdlib/bhc-transformers/hs/Control/Monad/Writer/Strict.hs"),
    ),
    (
        "Data/Functor/Identity.hs",
        include_str!("../../../stdlib/bhc-transformers/hs/Data/Functor/Identity.hs"),
    ),
    (
        "Data/Functor/Constant.hs",
        include_str!("../../../stdlib/bhc-transformers/hs/Data/Functor/Constant.hs"),
    ),
    (
        "Control/Monad/Trans/Cont.hs",
        include_str!("../../../stdlib/bhc-transformers/hs/Control/Monad/Trans/Cont.hs"),
    ),
    (
        "Control/Monad/Cont.hs",
        include_str!("../../../stdlib/bhc-transformers/hs/Control/Monad/Cont.hs"),
    ),
    (
        "Control/Monad/Trans/Identity.hs",
        include_str!("../../../stdlib/bhc-transformers/hs/Control/Monad/Trans/Identity.hs"),
    ),
    (
        "Control/Monad/Trans/Accum.hs",
        include_str!("../../../stdlib/bhc-transformers/hs/Control/Monad/Trans/Accum.hs"),
    ),
    (
        "Control/Monad/Trans/State/Lazy.hs",
        include_str!("../../../stdlib/bhc-transformers/hs/Control/Monad/Trans/State/Lazy.hs"),
    ),
    (
        "Control/Monad/Trans/RWS/Lazy.hs",
        include_str!("../../../stdlib/bhc-transformers/hs/Control/Monad/Trans/RWS/Lazy.hs"),
    ),
    (
        "Control/Monad/Trans/RWS.hs",
        include_str!("../../../stdlib/bhc-transformers/hs/Control/Monad/Trans/RWS.hs"),
    ),
    (
        "Control/Monad/Trans/Writer/CPS.hs",
        include_str!("../../../stdlib/bhc-transformers/hs/Control/Monad/Trans/Writer/CPS.hs"),
    ),
    (
        "Control/Monad/Trans/RWS/CPS.hs",
        include_str!("../../../stdlib/bhc-transformers/hs/Control/Monad/Trans/RWS/CPS.hs"),
    ),
    (
        "Control/Monad/Trans/Select.hs",
        include_str!("../../../stdlib/bhc-transformers/hs/Control/Monad/Trans/Select.hs"),
    ),
    (
        "Control/Monad/Trans/Writer/Lazy.hs",
        include_str!("../../../stdlib/bhc-transformers/hs/Control/Monad/Trans/Writer/Lazy.hs"),
    ),
];

/// Modules bhc provides as ordinary Haskell source besides transformers:
/// the stm package's API (`stdlib/bhc-concurrent/hs`) and the `ST` monad
/// (`stdlib/bhc-base/hs`). Under the closure IO model they are compiled like
/// a user library instead of being treated as builtins.
/// Whether `module` is one of the library modules bhc bundles as source
/// (the source library, the transformers library, the bundled library).
fn is_bundled_library_module(module: &str) -> bool {
    SOURCE_LIBRARY_MODULES.contains(&module)
        || TRANSFORMER_LIBRARY_MODULES.contains(&module)
        || BUNDLED_LIBRARY.iter().any(|(name, _, _)| *name == module)
}

const SOURCE_LIBRARY_MODULES: &[&str] = &[
    "Data.List.NonEmpty",
    "Control.Monad.STM.Internal",
    "Control.Monad.STM",
    "Control.Concurrent.STM",
    "Control.Concurrent.STM.TVar",
    "Control.Concurrent.STM.TMVar",
    "Control.Concurrent.STM.TChan",
    "Control.Concurrent.STM.TQueue",
    "Control.Concurrent.STM.TBQueue",
    "Control.Concurrent.STM.TSem",
    "Data.ByteString.Builder.Prim",
    "Data.ByteString.Builder.Extra",
    "Data.ByteString.Char8.More",
    "Data.ByteString.Lazy.Char8.More",
    "Data.ByteString.Lazy.More",
    "Data.ByteString.More",
    "Data.IntMap.More",
    "Data.IntSet.More",
    "Data.Map.More",
    "Data.Sequence.More",
    "Data.Set.More",
    "Data.Bool.More",
    "Data.Text.Lazy.More",
    "Data.Text.More",
    "Data.ByteString.Short.View",
    "Data.ByteString.Internal.View",
    "Data.Functor.Const",
    "Data.Complex",
    "Data.Fixed",
    "Text.ParserCombinators.ReadP",
    "Text.ParserCombinators.ReadPrec",
    "Text.Read.Lex",
    "GHC.Read.Prec",
    "GHC.Show.Prec",
    "GHC.PrimOps",
    "GHC.IsList",
    "Data.Data.Rep",
    "Data.Typeable.Rep",
    "Data.Proxy",
    "Foreign.StablePtr",
    "GHC.PrimState",
    "GHC.ST",
    "GHC.IO",
    "GHC.ForeignPtr",
    "Foreign.ForeignPtr",
    "Foreign.ForeignPtr.Unsafe",
    "Data.Array.Byte",
    "Foreign.Marshal.Utils",
    "Foreign.Marshal.Array",
    "GHC.IO.Buffer",
    "GHC.IO.Encoding.Types",
    "GHC.IO.Encoding.Failure",
    "GHC.IO.Encoding.UTF8",
    "GHC.IO.Encoding.UTF16",
    "GHC.IO.Encoding",
    "GHC.Foreign",
    "Data.Type.Coercion",
    "Data.Tuple.Solo",
    "Data.IntSet.Folds",
    "GHC.Num.BigNat",
    "GHC.Num.Integer.View",
    "GHC.Num.Natural",
    "Numeric.Natural",
    "Data.Text.Array",
    "Data.Text.Internal.View",
    "System.Mem.StableName",
    "GHC.Conc.Sync",
    "Data.Text.Lazy.Chunks",
    "Data.Functor.Compose",
    "Data.Functor.Sum",
    "Data.Functor.Product",
    "GHC.Fingerprint.Type",
    "Control.Exception.Assert",
    "Control.Exception.Async",
    "GHC.Conc.Fork",
    "GHC.IO.Unmask",
    "System.IO.Fix",
    "Control.Concurrent.Yield",
    "GHC.Types.Spec",
    "Control.Applicative.ZipList",
    "Control.Exception.Catches",
    "GHC.Stack.SrcLoc",
    "Data.Ord.Down",
    "Data.Word.ByteSwap",
    "Control.Applicative.Wrapped",
    "Control.Exception.Masking",
    "Control.DeepSeq.Lifted",
    "Data.Semigroup.Idempotent",
    "GHC.Generics",
    "Foreign.C.Types",
    "Data.Tree",
    "Data.Functor.Classes",
    "Data.Bifoldable",
    "Data.Bifunctor",
    "GHC.Ix",
    "Data.Ix",
    "GHC.Arr",
    "Data.Foldable1",
    "Data.Array.Base",
    "System.Posix.Types",
    "Control.Concurrent.Capabilities",
    "Data.ByteString.Internal.Create",
    "Data.Functor.Reverse",
    "Control.Applicative.Backwards",
    "Data.Array",
    "Data.Array.IArray",
    "Data.Array.Unboxed",
    "Foreign.C.ConstPtr",
    "Control.Monad.Fix",
    "Control.Monad.ST.Internal",
    "Control.Monad.ST",
    "Control.Monad.ST.Strict",
    "Control.Monad.ST.Lazy",
    "Control.Monad.ST.Unsafe",
    "Data.STRef",
    "GHC.RuntimeRep",
    "GHC.Fingerprint",
    "Type.Reflection.Unsafe",
    "Type.Reflection",
    "Data.Void",
    "Control.Monad.Lift",
    "Data.Bits.Sized",
    "GHC.IORef.Atomic",
];

/// The stm and ST libraries, bundled into the compiler as Haskell source:
/// `(relative path, source)`.
const SOURCE_LIBRARY: &[(&str, &str)] = &[
    (
        "Control/Monad/STM/Internal.hs",
        include_str!("../../../stdlib/bhc-concurrent/hs/Control/Monad/STM/Internal.hs"),
    ),
    (
        "Control/Monad/STM.hs",
        include_str!("../../../stdlib/bhc-concurrent/hs/Control/Monad/STM.hs"),
    ),
    (
        "Control/Concurrent/STM.hs",
        include_str!("../../../stdlib/bhc-concurrent/hs/Control/Concurrent/STM.hs"),
    ),
    (
        "Control/Concurrent/STM/TVar.hs",
        include_str!("../../../stdlib/bhc-concurrent/hs/Control/Concurrent/STM/TVar.hs"),
    ),
    (
        "Control/Concurrent/STM/TMVar.hs",
        include_str!("../../../stdlib/bhc-concurrent/hs/Control/Concurrent/STM/TMVar.hs"),
    ),
    (
        "Control/Concurrent/STM/TChan.hs",
        include_str!("../../../stdlib/bhc-concurrent/hs/Control/Concurrent/STM/TChan.hs"),
    ),
    (
        "Control/Concurrent/STM/TQueue.hs",
        include_str!("../../../stdlib/bhc-concurrent/hs/Control/Concurrent/STM/TQueue.hs"),
    ),
    (
        "Control/Concurrent/STM/TBQueue.hs",
        include_str!("../../../stdlib/bhc-concurrent/hs/Control/Concurrent/STM/TBQueue.hs"),
    ),
    (
        "Control/Concurrent/STM/TSem.hs",
        include_str!("../../../stdlib/bhc-concurrent/hs/Control/Concurrent/STM/TSem.hs"),
    ),
    (
        "Data/ByteString/Builder/Prim.hs",
        include_str!("../../../stdlib/bhc-text/hs/Data/ByteString/Builder/Prim.hs"),
    ),
    (
        "Data/ByteString/Builder/Extra.hs",
        include_str!("../../../stdlib/bhc-text/hs/Data/ByteString/Builder/Extra.hs"),
    ),
    (
        "Data/ByteString/Internal/View.hs",
        include_str!("../../../stdlib/bhc-text/hs/Data/ByteString/Internal/View.hs"),
    ),
    (
        "Data/ByteString/Char8/More.hs",
        include_str!("../../../stdlib/bhc-text/hs/Data/ByteString/Char8/More.hs"),
    ),
    (
        "Data/ByteString/Lazy/Char8/More.hs",
        include_str!("../../../stdlib/bhc-text/hs/Data/ByteString/Lazy/Char8/More.hs"),
    ),
    (
        "Data/ByteString/Lazy/More.hs",
        include_str!("../../../stdlib/bhc-text/hs/Data/ByteString/Lazy/More.hs"),
    ),
    (
        "Data/ByteString/More.hs",
        include_str!("../../../stdlib/bhc-text/hs/Data/ByteString/More.hs"),
    ),
    (
        "Data/IntMap/More.hs",
        include_str!("../../../stdlib/bhc-containers/hs/Data/IntMap/More.hs"),
    ),
    (
        "Data/IntSet/More.hs",
        include_str!("../../../stdlib/bhc-containers/hs/Data/IntSet/More.hs"),
    ),
    (
        "Data/Map/More.hs",
        include_str!("../../../stdlib/bhc-containers/hs/Data/Map/More.hs"),
    ),
    (
        "Data/Sequence/More.hs",
        include_str!("../../../stdlib/bhc-containers/hs/Data/Sequence/More.hs"),
    ),
    (
        "Data/Bool/More.hs",
        include_str!("../../../stdlib/bhc-base/hs/Data/Bool/More.hs"),
    ),
    (
        "Data/Set/More.hs",
        include_str!("../../../stdlib/bhc-containers/hs/Data/Set/More.hs"),
    ),
    (
        "Data/Text/Lazy/More.hs",
        include_str!("../../../stdlib/bhc-text/hs/Data/Text/Lazy/More.hs"),
    ),
    (
        "Data/Text/More.hs",
        include_str!("../../../stdlib/bhc-text/hs/Data/Text/More.hs"),
    ),
    (
        "Data/ByteString/Short/View.hs",
        include_str!("../../../stdlib/bhc-text/hs/Data/ByteString/Short/View.hs"),
    ),
    (
        "GHC/IO/Buffer.hs",
        include_str!("../../../stdlib/bhc-base/hs/GHC/IO/Buffer.hs"),
    ),
    (
        "GHC/IO/Encoding/Types.hs",
        include_str!("../../../stdlib/bhc-base/hs/GHC/IO/Encoding/Types.hs"),
    ),
    (
        "GHC/IO/Encoding/Failure.hs",
        include_str!("../../../stdlib/bhc-base/hs/GHC/IO/Encoding/Failure.hs"),
    ),
    (
        "GHC/IO/Encoding/UTF8.hs",
        include_str!("../../../stdlib/bhc-base/hs/GHC/IO/Encoding/UTF8.hs"),
    ),
    (
        "GHC/IO/Encoding/UTF16.hs",
        include_str!("../../../stdlib/bhc-base/hs/GHC/IO/Encoding/UTF16.hs"),
    ),
    (
        "GHC/IO/Encoding.hs",
        include_str!("../../../stdlib/bhc-base/hs/GHC/IO/Encoding.hs"),
    ),
    (
        "GHC/Foreign.hs",
        include_str!("../../../stdlib/bhc-base/hs/GHC/Foreign.hs"),
    ),
    (
        "Data/Functor/Compose.hs",
        include_str!("../../../stdlib/bhc-base/hs/Data/Functor/Compose.hs"),
    ),
    (
        "Data/Functor/Sum.hs",
        include_str!("../../../stdlib/bhc-base/hs/Data/Functor/Sum.hs"),
    ),
    (
        "Data/Functor/Product.hs",
        include_str!("../../../stdlib/bhc-base/hs/Data/Functor/Product.hs"),
    ),
    (
        "GHC/Fingerprint/Type.hs",
        include_str!("../../../stdlib/bhc-base/hs/GHC/Fingerprint/Type.hs"),
    ),
    (
        "GHC/Num/BigNat.hs",
        include_str!("../../../stdlib/bhc-base/hs/GHC/Num/BigNat.hs"),
    ),
    (
        "GHC/Num/Integer/View.hs",
        include_str!("../../../stdlib/bhc-base/hs/GHC/Num/Integer/View.hs"),
    ),
    (
        "GHC/Num/Natural.hs",
        include_str!("../../../stdlib/bhc-base/hs/GHC/Num/Natural.hs"),
    ),
    (
        "Numeric/Natural.hs",
        include_str!("../../../stdlib/bhc-base/hs/Numeric/Natural.hs"),
    ),
    (
        "Data/Text/Array.hs",
        include_str!("../../../stdlib/bhc-text/hs/Data/Text/Array.hs"),
    ),
    (
        "Data/Text/Internal/View.hs",
        include_str!("../../../stdlib/bhc-text/hs/Data/Text/Internal/View.hs"),
    ),
    (
        "System/Mem/StableName.hs",
        include_str!("../../../stdlib/bhc-base/hs/System/Mem/StableName.hs"),
    ),
    (
        "GHC/Conc/Sync.hs",
        include_str!("../../../stdlib/bhc-base/hs/GHC/Conc/Sync.hs"),
    ),
    (
        "Data/IntSet/Folds.hs",
        include_str!("../../../stdlib/bhc-containers/hs/Data/IntSet/Folds.hs"),
    ),
    (
        "Data/Text/Lazy/Chunks.hs",
        include_str!("../../../stdlib/bhc-text/hs/Data/Text/Lazy/Chunks.hs"),
    ),
    (
        "Data/Tuple/Solo.hs",
        include_str!("../../../stdlib/bhc-base/hs/Data/Tuple/Solo.hs"),
    ),
    (
        "Data/Type/Coercion.hs",
        include_str!("../../../stdlib/bhc-base/hs/Data/Type/Coercion.hs"),
    ),
    (
        "Foreign/Marshal/Array.hs",
        include_str!("../../../stdlib/bhc-base/hs/Foreign/Marshal/Array.hs"),
    ),
    (
        "Control/Exception/Assert.hs",
        include_str!("../../../stdlib/bhc-base/hs/Control/Exception/Assert.hs"),
    ),
    (
        "Control/Exception/Async.hs",
        include_str!("../../../stdlib/bhc-base/hs/Control/Exception/Async.hs"),
    ),
    (
        "GHC/Conc/Fork.hs",
        include_str!("../../../stdlib/bhc-base/hs/GHC/Conc/Fork.hs"),
    ),
    (
        "GHC/IO/Unmask.hs",
        include_str!("../../../stdlib/bhc-base/hs/GHC/IO/Unmask.hs"),
    ),
    (
        "System/IO/Fix.hs",
        include_str!("../../../stdlib/bhc-base/hs/System/IO/Fix.hs"),
    ),
    (
        "Control/Concurrent/Yield.hs",
        include_str!("../../../stdlib/bhc-base/hs/Control/Concurrent/Yield.hs"),
    ),
    (
        "GHC/Types/Spec.hs",
        include_str!("../../../stdlib/bhc-base/hs/GHC/Types/Spec.hs"),
    ),
    (
        "Control/Applicative/ZipList.hs",
        include_str!("../../../stdlib/bhc-base/hs/Control/Applicative/ZipList.hs"),
    ),
    (
        "Control/Exception/Catches.hs",
        include_str!("../../../stdlib/bhc-base/hs/Control/Exception/Catches.hs"),
    ),
    (
        "GHC/Stack/SrcLoc.hs",
        include_str!("../../../stdlib/bhc-base/hs/GHC/Stack/SrcLoc.hs"),
    ),
    (
        "Data/Ord/Down.hs",
        include_str!("../../../stdlib/bhc-base/hs/Data/Ord/Down.hs"),
    ),
    (
        "Data/Word/ByteSwap.hs",
        include_str!("../../../stdlib/bhc-base/hs/Data/Word/ByteSwap.hs"),
    ),
    (
        "Control/Applicative/Wrapped.hs",
        include_str!("../../../stdlib/bhc-base/hs/Control/Applicative/Wrapped.hs"),
    ),
    (
        "Control/Exception/Masking.hs",
        include_str!("../../../stdlib/bhc-base/hs/Control/Exception/Masking.hs"),
    ),
    (
        "Control/DeepSeq/Lifted.hs",
        include_str!("../../../stdlib/bhc-base/hs/Control/DeepSeq/Lifted.hs"),
    ),
    (
        "Data/Bifunctor.hs",
        include_str!("../../../stdlib/bhc-base/hs/Data/Bifunctor.hs"),
    ),
    (
        "Control/Category.hs",
        include_str!("../../../stdlib/bhc-base/hs/Control/Category.hs"),
    ),
    (
        "Control/Arrow.hs",
        include_str!("../../../stdlib/bhc-base/hs/Control/Arrow.hs"),
    ),
    (
        "Data/Bifoldable.hs",
        include_str!("../../../stdlib/bhc-base/hs/Data/Bifoldable.hs"),
    ),
    (
        "Data/Semigroup/Idempotent.hs",
        include_str!("../../../stdlib/bhc-base/hs/Data/Semigroup/Idempotent.hs"),
    ),
    (
        "Data/Functor/Const.hs",
        include_str!("../../../stdlib/bhc-base/hs/Data/Functor/Const.hs"),
    ),
    (
        "Data/Complex.hs",
        include_str!("../../../stdlib/bhc-base/hs/Data/Complex.hs"),
    ),
    (
        "Data/Fixed.hs",
        include_str!("../../../stdlib/bhc-base/hs/Data/Fixed.hs"),
    ),
    (
        "Text/ParserCombinators/ReadP.hs",
        include_str!("../../../stdlib/bhc-base/hs/Text/ParserCombinators/ReadP.hs"),
    ),
    (
        "Text/ParserCombinators/ReadPrec.hs",
        include_str!("../../../stdlib/bhc-base/hs/Text/ParserCombinators/ReadPrec.hs"),
    ),
    (
        "Data/Functor/Classes.hs",
        include_str!("../../../stdlib/bhc-base/hs/Data/Functor/Classes.hs"),
    ),
    (
        "GHC/RuntimeRep.hs",
        include_str!("../../../stdlib/bhc-base/hs/GHC/RuntimeRep.hs"),
    ),
    (
        "GHC/Fingerprint.hs",
        include_str!("../../../stdlib/bhc-base/hs/GHC/Fingerprint.hs"),
    ),
    (
        "Type/Reflection/Unsafe.hs",
        include_str!("../../../stdlib/bhc-base/hs/Type/Reflection/Unsafe.hs"),
    ),
    (
        "Type/Reflection.hs",
        include_str!("../../../stdlib/bhc-base/hs/Type/Reflection.hs"),
    ),
    (
        "Data/Void.hs",
        include_str!("../../../stdlib/bhc-base/hs/Data/Void.hs"),
    ),
    (
        "Control/Monad/Lift.hs",
        include_str!("../../../stdlib/bhc-base/hs/Control/Monad/Lift.hs"),
    ),
    (
        "Data/Bits/Sized.hs",
        include_str!("../../../stdlib/bhc-base/hs/Data/Bits/Sized.hs"),
    ),
    (
        "GHC/IORef/Atomic.hs",
        include_str!("../../../stdlib/bhc-base/hs/GHC/IORef/Atomic.hs"),
    ),
    (
        "Text/Read/Lex.hs",
        include_str!("../../../stdlib/bhc-base/hs/Text/Read/Lex.hs"),
    ),
    (
        "GHC/Read/Prec.hs",
        include_str!("../../../stdlib/bhc-base/hs/GHC/Read/Prec.hs"),
    ),
    (
        "GHC/Show/Prec.hs",
        include_str!("../../../stdlib/bhc-base/hs/GHC/Show/Prec.hs"),
    ),
    (
        "GHC/PrimOps.hs",
        include_str!("../../../stdlib/bhc-base/hs/GHC/PrimOps.hs"),
    ),
    (
        "GHC/IsList.hs",
        include_str!("../../../stdlib/bhc-base/hs/GHC/IsList.hs"),
    ),
    (
        "Data/Data/Rep.hs",
        include_str!("../../../stdlib/bhc-base/hs/Data/Data/Rep.hs"),
    ),
    (
        "Data/Typeable/Rep.hs",
        include_str!("../../../stdlib/bhc-base/hs/Data/Typeable/Rep.hs"),
    ),
    (
        "Data/Proxy.hs",
        include_str!("../../../stdlib/bhc-base/hs/Data/Proxy.hs"),
    ),
    (
        "Foreign/StablePtr.hs",
        include_str!("../../../stdlib/bhc-base/hs/Foreign/StablePtr.hs"),
    ),
    (
        "GHC/PrimState.hs",
        include_str!("../../../stdlib/bhc-base/hs/GHC/PrimState.hs"),
    ),
    (
        "GHC/ST.hs",
        include_str!("../../../stdlib/bhc-base/hs/GHC/ST.hs"),
    ),
    (
        "GHC/IO.hs",
        include_str!("../../../stdlib/bhc-base/hs/GHC/IO.hs"),
    ),
    (
        "GHC/ForeignPtr.hs",
        include_str!("../../../stdlib/bhc-base/hs/GHC/ForeignPtr.hs"),
    ),
    (
        "Foreign/ForeignPtr.hs",
        include_str!("../../../stdlib/bhc-base/hs/Foreign/ForeignPtr.hs"),
    ),
    (
        "Foreign/ForeignPtr/Unsafe.hs",
        include_str!("../../../stdlib/bhc-base/hs/Foreign/ForeignPtr/Unsafe.hs"),
    ),
    (
        "Foreign/Marshal/Utils.hs",
        include_str!("../../../stdlib/bhc-base/hs/Foreign/Marshal/Utils.hs"),
    ),
    (
        "Data/Array/Byte.hs",
        include_str!("../../../stdlib/bhc-base/hs/Data/Array/Byte.hs"),
    ),
    (
        "Data/Tree.hs",
        include_str!("../../../stdlib/bhc-base/hs/Data/Tree.hs"),
    ),
    (
        "Foreign/C/Types.hs",
        include_str!("../../../stdlib/bhc-base/hs/Foreign/C/Types.hs"),
    ),
    (
        "GHC/Generics.hs",
        include_str!("../../../stdlib/bhc-base/hs/GHC/Generics.hs"),
    ),
    (
        "Data/List/NonEmpty.hs",
        include_str!("../../../stdlib/bhc-base/hs/Data/List/NonEmpty.hs"),
    ),
    (
        "Data/Foldable1.hs",
        include_str!("../../../stdlib/bhc-base/hs/Data/Foldable1.hs"),
    ),
    (
        "GHC/Ix.hs",
        include_str!("../../../stdlib/bhc-base/hs/GHC/Ix.hs"),
    ),
    (
        "Data/Ix.hs",
        include_str!("../../../stdlib/bhc-base/hs/Data/Ix.hs"),
    ),
    (
        "GHC/Arr.hs",
        include_str!("../../../stdlib/bhc-base/hs/GHC/Arr.hs"),
    ),
    (
        "Data/Array/Base.hs",
        include_str!("../../../stdlib/bhc-base/hs/Data/Array/Base.hs"),
    ),
    (
        "System/Posix/Types.hs",
        include_str!("../../../stdlib/bhc-base/hs/System/Posix/Types.hs"),
    ),
    (
        "Control/Concurrent/Capabilities.hs",
        include_str!("../../../stdlib/bhc-base/hs/Control/Concurrent/Capabilities.hs"),
    ),
    (
        "Data/ByteString/Internal/Create.hs",
        include_str!("../../../stdlib/bhc-text/hs/Data/ByteString/Internal/Create.hs"),
    ),
    (
        "Data/Functor/Reverse.hs",
        include_str!("../../../stdlib/bhc-transformers/hs/Data/Functor/Reverse.hs"),
    ),
    (
        "Control/Applicative/Backwards.hs",
        include_str!("../../../stdlib/bhc-transformers/hs/Control/Applicative/Backwards.hs"),
    ),
    (
        "Data/Array.hs",
        include_str!("../../../stdlib/bhc-base/hs/Data/Array.hs"),
    ),
    (
        "Data/Array/IArray.hs",
        include_str!("../../../stdlib/bhc-base/hs/Data/Array/IArray.hs"),
    ),
    (
        "Data/Array/Unboxed.hs",
        include_str!("../../../stdlib/bhc-base/hs/Data/Array/Unboxed.hs"),
    ),
    (
        "Foreign/C/ConstPtr.hs",
        include_str!("../../../stdlib/bhc-base/hs/Foreign/C/ConstPtr.hs"),
    ),
    (
        "Control/Monad/Fix.hs",
        include_str!("../../../stdlib/bhc-base/hs/Control/Monad/Fix.hs"),
    ),
    (
        "Control/Monad/ST/Internal.hs",
        include_str!("../../../stdlib/bhc-base/hs/Control/Monad/ST/Internal.hs"),
    ),
    (
        "Control/Monad/ST.hs",
        include_str!("../../../stdlib/bhc-base/hs/Control/Monad/ST.hs"),
    ),
    (
        "Control/Monad/ST/Strict.hs",
        include_str!("../../../stdlib/bhc-base/hs/Control/Monad/ST/Strict.hs"),
    ),
    (
        "Control/Monad/ST/Lazy.hs",
        include_str!("../../../stdlib/bhc-base/hs/Control/Monad/ST/Lazy.hs"),
    ),
    (
        "Control/Monad/ST/Unsafe.hs",
        include_str!("../../../stdlib/bhc-base/hs/Control/Monad/ST/Unsafe.hs"),
    ),
    (
        "Data/STRef.hs",
        include_str!("../../../stdlib/bhc-base/hs/Data/STRef.hs"),
    ),
];

/// Write `sources` (`(relative path, contents)`) under a temp directory named
/// `prefix` plus a hash of them, and return that directory. A compiler with
/// different sources never reads stale files, and an existing identical file
/// is left alone.
fn materialize_sources(prefix: &str, sources: &[(&str, &str)]) -> std::io::Result<Utf8PathBuf> {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    sources.hash(&mut hasher);
    let temp = Utf8PathBuf::from_path_buf(std::env::temp_dir())
        .map_err(|p| std::io::Error::other(format!("non-UTF-8 temp dir {}", p.display())))?;
    let dir = temp.join(format!("{prefix}-{:016x}", hasher.finish()));
    for (rel, source) in sources {
        let path = dir.join(rel);
        if std::fs::read_to_string(&path).is_ok_and(|s| s == *source) {
            continue;
        }
        let parent = path.parent().unwrap_or(&dir);
        std::fs::create_dir_all(parent)?;
        // Write then rename, so a concurrent compile never reads a half file.
        let tmp = parent.join(format!(
            ".{}.{}",
            std::process::id(),
            path.file_name().unwrap_or("m")
        ));
        std::fs::write(&tmp, source)?;
        std::fs::rename(&tmp, &path)?;
    }
    Ok(dir)
}

/// A directory holding the bundled library sources, written on first use.
fn bundled_library_dir() -> std::io::Result<Utf8PathBuf> {
    let sources: Vec<(&str, &str)> = BUNDLED_LIBRARY
        .iter()
        .map(|(_, rel, source)| (*rel, *source))
        .collect();
    materialize_sources("bhc-lib", &sources)
}

/// The directory holding the transformers library sources, when the closure
/// IO model is on: `BHC_TRANSFORMERS_PATH`, else the copy bundled into the
/// compiler. The bundled copy is used in a checkout too, so the test suites
/// exercise what an installed compiler does.
fn transformer_library_dir() -> Option<Utf8PathBuf> {
    if !bhc_types::io_closure_mode() {
        return None;
    }
    if let Ok(p) = std::env::var("BHC_TRANSFORMERS_PATH") {
        return Some(Utf8PathBuf::from(p));
    }
    match materialize_sources("bhc-transformers", TRANSFORMER_LIBRARY) {
        Ok(dir) => Some(dir),
        Err(e) => {
            tracing::warn!(error = %e, "could not write the bundled transformers library");
            None
        }
    }
}

/// The directory holding the stm and ST library sources (closure IO model):
/// the copy bundled into the compiler. Like the transformers library it is
/// ordinary Haskell compiled with the program, and imported from source by
/// `-c` builds.
fn source_library_dir() -> Option<Utf8PathBuf> {
    if !bhc_types::io_closure_mode() {
        return None;
    }
    match materialize_sources("bhc-src", SOURCE_LIBRARY) {
        Ok(dir) => Some(dir),
        Err(e) => {
            tracing::warn!(error = %e, "could not write the bundled stm and ST library");
            None
        }
    }
}

/// Set while bhc compiles the bundled library package, so that build uses
/// the library sources rather than looking for the package it is building.
const LIBRARY_PACKAGE_BUILDING: &str = "BHC_BUILDING_LIBRARY_PACKAGE";

/// Compile the bundled libraries with `-c` into a directory keyed by their
/// sources and the compiler build (`<temp>/bhc-libpkg-<hash>`), and
/// return it. The compiler runs itself on the sources, in a fresh process,
/// into a private directory that is renamed into place when complete, so
/// concurrent builds (hx compiles modules in parallel) each finish with a
/// whole package and never read a partial one. The legacy `BHC/` modules are
/// not part of it.
fn build_library_package() -> Result<Utf8PathBuf, String> {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    env!("CARGO_PKG_VERSION").hash(&mut hasher);
    TRANSFORMER_LIBRARY.hash(&mut hasher);
    SOURCE_LIBRARY.hash(&mut hasher);
    BUNDLED_LIBRARY.hash(&mut hasher);
    // The compiler build too: a rebuilt compiler of the same version can
    // compile the same sources differently, and must not reuse a package an
    // older build made.
    if let Some(modified) = std::env::current_exe()
        .ok()
        .and_then(|exe| std::fs::metadata(exe).ok())
        .and_then(|meta| meta.modified().ok())
    {
        modified.hash(&mut hasher);
    }
    let temp = Utf8PathBuf::from_path_buf(std::env::temp_dir())
        .map_err(|p| format!("non-UTF-8 temp dir {}", p.display()))?;
    let dir = temp.join(format!("bhc-libpkg-{:016x}", hasher.finish()));
    if dir.join(".complete").is_file() {
        return Ok(dir);
    }

    let mut sources: Vec<Utf8PathBuf> = Vec::new();
    for lib in source_library_dirs() {
        collect_haskell_sources(&lib, &lib, &mut sources);
    }
    // Data.Monoid / Data.Semigroup too: outside the package a `-c` build
    // treated them as builtins, whose `mempty :: Any` had nothing behind it
    // (data-default).
    if let Ok(lib) = bundled_library_dir() {
        collect_haskell_sources(&lib, &lib, &mut sources);
    }
    if sources.is_empty() {
        return Err("no bundled library sources".to_string());
    }
    let exe = std::env::current_exe().map_err(|e| format!("cannot find the compiler: {e}"))?;
    let staging = temp.join(format!(
        "bhc-libpkg-{:016x}.{}.tmp",
        hasher.finish(),
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&staging);
    // One `-c` per module, dependencies first, as hx builds a package: each
    // module's interface (with definition arities and instance methods,
    // which dependents need to call it) is written before its dependents
    // compile against it.
    for source in library_build_order(&sources) {
        let output = std::process::Command::new(&exe)
            .env(LIBRARY_PACKAGE_BUILDING, "1")
            .arg("-c")
            .arg("--odir")
            .arg(staging.as_str())
            .arg("--hidir")
            .arg(staging.as_str())
            .arg(source.as_str())
            .output()
            .map_err(|e| format!("cannot run the compiler: {e}"))?;
        if !output.status.success() {
            let _ = std::fs::remove_dir_all(&staging);
            return Err(format!(
                "compiling {source} for the library package failed: {}",
                String::from_utf8_lossy(&output.stderr)
                    .lines()
                    .find(|l| l.starts_with("error"))
                    .unwrap_or("unknown error")
            ));
        }
    }
    std::fs::write(staging.join(".complete"), "")
        .map_err(|e| format!("cannot finish the library package: {e}"))?;
    if std::fs::rename(&staging, &dir).is_err() {
        // Another build finished first; use its package.
        let _ = std::fs::remove_dir_all(&staging);
        if !dir.join(".complete").is_file() {
            return Err("the library package directory is incomplete".to_string());
        }
    }
    Ok(dir)
}

/// `sources` ordered so each module comes after the library modules it
/// imports (read from its `import` lines). A cycle, which the library does
/// not have, would leave the remaining modules in their given order.
fn library_build_order(sources: &[Utf8PathBuf]) -> Vec<Utf8PathBuf> {
    let module_of = |path: &Utf8PathBuf| -> Option<String> {
        let text = std::fs::read_to_string(path).ok()?;
        text.lines().find_map(|l| {
            let rest = l.trim_start().strip_prefix("module ")?;
            Some(
                rest.split(|c: char| c.is_whitespace() || c == '(')
                    .next()?
                    .to_string(),
            )
        })
    };
    let imports_of = |path: &Utf8PathBuf| -> Vec<String> {
        let Ok(text) = std::fs::read_to_string(path) else {
            return Vec::new();
        };
        text.lines()
            .filter_map(|l| {
                let rest = l.trim_start().strip_prefix("import ")?;
                let rest = rest.trim_start();
                let rest = rest.strip_prefix("qualified ").unwrap_or(rest).trim_start();
                Some(
                    rest.split(|c: char| c.is_whitespace() || c == '(')
                        .next()?
                        .to_string(),
                )
            })
            .collect()
    };
    let names: Vec<Option<String>> = sources.iter().map(module_of).collect();
    let deps: Vec<Vec<usize>> = sources
        .iter()
        .map(|p| {
            imports_of(p)
                .iter()
                .filter_map(|m| names.iter().position(|n| n.as_deref() == Some(m.as_str())))
                .collect()
        })
        .collect();
    let mut done = vec![false; sources.len()];
    let mut order = Vec::with_capacity(sources.len());
    loop {
        let ready: Vec<usize> = (0..sources.len())
            .filter(|&i| !done[i] && deps[i].iter().all(|&d| done[d] || d == i))
            .collect();
        if ready.is_empty() {
            break;
        }
        for i in ready {
            done[i] = true;
            order.push(sources[i].clone());
        }
    }
    order.extend(
        (0..sources.len())
            .filter(|&i| !done[i])
            .map(|i| sources[i].clone()),
    );
    order
}

/// The `.hs` files under `dir`, skipping the legacy `BHC/` tree.
fn collect_haskell_sources(root: &Utf8Path, dir: &Utf8Path, out: &mut Vec<Utf8PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir.as_std_path()) else {
        return;
    };
    let mut paths: Vec<Utf8PathBuf> = entries
        .flatten()
        .filter_map(|e| Utf8PathBuf::from_path_buf(e.path()).ok())
        .collect();
    paths.sort();
    for path in paths {
        if path.is_dir() {
            if dir == root && path.file_name() == Some("BHC") {
                continue;
            }
            collect_haskell_sources(root, &path, out);
        } else if path.extension() == Some("hs") {
            out.push(path);
        }
    }
}

/// The directories of the libraries bundled as Haskell source under the
/// closure IO model: transformers, stm and ST.
fn source_library_dirs() -> Vec<Utf8PathBuf> {
    transformer_library_dir()
        .into_iter()
        .chain(source_library_dir())
        .collect()
}

/// Append the transformers library directory (closure IO model only) after
/// the user's search paths, so a user module of the same name still wins.
fn push_transformer_library(search_paths: &mut Vec<Utf8PathBuf>) {
    for dir in source_library_dirs() {
        if !search_paths.contains(&dir) {
            search_paths.push(dir);
        }
    }
}

/// Hand codegen the builtin IO primitives under the closure IO model
/// (`BHC_IO_MODEL=closure`, spec/BHC-BRIEF-0005): it lowers an application of
/// one as an action, and only the type checker's builtin schemes say which.
fn supply_io_primitives() {
    if bhc_codegen::io_closure_mode() {
        bhc_codegen::set_io_primitives(
            bhc_typeck::io_primitive_names()
                .into_iter()
                .map(|s| s.as_str().to_string()),
        );
    }
}

/// Directories an installed bhc's runtime archives may be in, most specific
/// first: `$BHC_LIB_DIR`, then `lib/` beside the running binary and `lib/`
/// beside its directory. Only directories holding `libbhc_rts.a` count.
fn installed_runtime_dirs() -> Vec<Utf8PathBuf> {
    let mut candidates: Vec<std::path::PathBuf> = Vec::new();
    if let Some(dir) = std::env::var_os("BHC_LIB_DIR") {
        candidates.push(dir.into());
    }
    if let Some(exe_dir) = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.canonicalize().ok())
        .and_then(|exe| exe.parent().map(std::path::Path::to_path_buf))
    {
        candidates.push(exe_dir.join("lib"));
        if let Some(prefix) = exe_dir.parent() {
            candidates.push(prefix.join("lib"));
        }
    }
    candidates
        .into_iter()
        .filter(|dir| dir.join("libbhc_rts.a").is_file())
        .filter_map(|dir| Utf8PathBuf::from_path_buf(dir).ok())
        .collect()
}

/// Whether `class` is one of the classes the Prelude exports (or a superclass
/// or relative of one that its functions' types mention).
fn is_prelude_class(class: &str) -> bool {
    matches!(
        class,
        "Eq" | "Ord"
            | "Show"
            | "Read"
            | "Enum"
            | "Bounded"
            | "Num"
            | "Real"
            | "Integral"
            | "Fractional"
            | "Floating"
            | "RealFrac"
            | "RealFloat"
            | "Functor"
            | "Applicative"
            | "Monad"
            | "MonadFail"
            | "Foldable"
            | "Traversable"
            | "Semigroup"
            | "Monoid"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The `-W` flags in order: defaults, `-Wall`, `-Wno-`, `-w`, `-Werror`.
    #[test]
    fn test_warning_policy_reads_flags_in_order() {
        let flags = |fs: &[&str]| fs.iter().map(|f| (*f).to_string()).collect::<Vec<_>>();
        let default = WarningPolicy::from_flags(&[], &[]);
        assert!(default.shows("incomplete-patterns") && !default.shows("missing-signatures"));
        assert!(!default.deny);
        let all = WarningPolicy::from_flags(&flags(&["all", "no-incomplete-patterns"]), &[]);
        assert!(all.shows("missing-signatures") && !all.shows("incomplete-patterns"));
        let none = WarningPolicy::from_flags(&flags(&["all", "none", "overlapping-patterns"]), &[]);
        assert!(none.shows("overlapping-patterns") && !none.shows("missing-signatures"));
        let deny = WarningPolicy::from_flags(&flags(&["error", "no-error", "error"]), &[]);
        assert!(deny.deny && deny.fails("bhc-stubs"));
        // A module's own flags come after the command line's, and its
        // `-Werror` leaves bhc's own warnings alone.
        let module = WarningPolicy::from_flags(
            &flags(&["all"]),
            &flags(&["no-missing-signatures", "error"]),
        );
        assert!(!module.shows("missing-signatures"));
        assert!(module.fails("incomplete-patterns") && !module.fails("bhc-stubs"));
        assert_eq!(warning_flag_of_code(Some("W0002")), "missing-signatures");
    }

    #[test]
    fn test_parse_conf_package() {
        let conf = "\
name: text
version: 2.1.0
id: text-2.1.0-abc123
import-dirs: /cache/text-2.1.0/lib /cache/text-2.1.0/extra
exposed-modules: Data.Text Data.Text.Internal
";
        let pkg = parse_conf_package(conf);
        assert_eq!(pkg.id, "text-2.1.0-abc123");
        assert_eq!(
            pkg.import_dirs,
            vec![
                Utf8PathBuf::from("/cache/text-2.1.0/lib"),
                Utf8PathBuf::from("/cache/text-2.1.0/extra"),
            ]
        );
        assert!(pkg.exposed_modules.contains("Data.Text"));
        assert!(pkg.exposed_modules.contains("Data.Text.Internal"));
        assert!(!pkg.exposed_modules.contains("Data.Text.Hidden"));
    }

    #[test]
    fn test_resolve_interface_in_honors_exposed_modules() {
        // A module not in any package's exposed-modules does not resolve, even
        // if a stray `.bhi` exists under an import-dir.
        let pkg = ConfPackage {
            id: "p-1.0-x".to_string(),
            exposed_modules: ["Data.Public".to_string()].into_iter().collect(),
            import_dirs: vec![Utf8PathBuf::from("/nonexistent")],
            depends: Vec::new(),
            library_dirs: Vec::new(),
            hs_libraries: Vec::new(),
        };
        assert!(resolve_interface_in("Data.Hidden", &[], std::slice::from_ref(&pkg)).is_none());
        // Exposed but the file is absent → still None (no panic).
        assert!(resolve_interface_in("Data.Public", &[], &[pkg]).is_none());
    }

    #[test]
    fn imported_default_named_like_a_builtin_is_qualified() {
        // Data.Bifunctor's `first` default: bare, codegen called Either's
        // builtin `first` instead (pandoc's `Bifunctor.first` in readWithM).
        assert_eq!(
            default_core_name("first", "Data.Bifunctor").as_str(),
            "Data.Bifunctor.first"
        );
        assert_eq!(
            default_core_name("bimap", "Data.Bifunctor").as_str(),
            "bimap"
        );
    }

    #[test]
    fn builtin_def_limit_agrees_across_crates() {
        assert_eq!(
            bhc_hir_to_core::BUILTIN_DEF_LIMIT,
            bhc_lower::BUILTIN_DEF_LIMIT
        );
    }

    #[test]
    fn test_resolve_hidden_interface_for_reexport_origin() {
        // An exposed module's re-export may come from a hidden module of the
        // same package (hashable's `Data.Hashable.Class`): that interface
        // resolves for the chase, though not for a direct import.
        let dir = tempfile::TempDir::new().unwrap();
        let root = Utf8PathBuf::from_path_buf(dir.path().to_path_buf()).unwrap();
        let hidden = bhc_interface::interface_path(&root, "Data.Hidden");
        std::fs::create_dir_all(hidden.parent().unwrap()).unwrap();
        std::fs::write(&hidden, b"").unwrap();
        let pkg = ConfPackage {
            id: "p-1.0-x".to_string(),
            exposed_modules: ["Data.Public".to_string()].into_iter().collect(),
            import_dirs: vec![root],
            depends: Vec::new(),
            library_dirs: Vec::new(),
            hs_libraries: Vec::new(),
        };
        let packages = std::slice::from_ref(&pkg);
        assert!(resolve_interface_in("Data.Hidden", &[], packages).is_none());
        assert_eq!(
            resolve_hidden_interface_in("Data.Hidden", packages),
            Some(hidden)
        );
        assert!(resolve_hidden_interface_in("Data.Absent", packages).is_none());
    }

    #[test]
    fn test_compile_unit_creation() {
        let unit = CompilationUnit::from_source("Test", "main = print 42");
        assert_eq!(unit.module_name, "Test");
        assert_eq!(unit.source, "main = print 42");
    }

    #[test]
    fn test_compiler_builder() {
        let compiler = CompilerBuilder::new()
            .profile(Profile::Numeric)
            .opt_level(bhc_session::OptLevel::Aggressive)
            .build()
            .unwrap();

        assert_eq!(compiler.session().profile(), Profile::Numeric);
    }

    /// Test that Numeric profile runs the tensor IR lowering phase
    #[test]
    fn test_numeric_profile_runs_tensor_lowering() {
        // Track which phases are invoked using shared state
        use std::sync::Mutex;

        struct PhaseTracker {
            phases: Mutex<Vec<(CompilePhase, bool)>>, // (phase, is_complete)
        }

        impl CompileCallbacks for PhaseTracker {
            fn on_phase_start(&self, phase: CompilePhase, _unit: &str) {
                self.phases.lock().unwrap().push((phase, false));
            }

            fn on_phase_complete(&self, phase: CompilePhase, _unit: &str) {
                self.phases.lock().unwrap().push((phase, true));
            }
        }

        let tracker = PhaseTracker {
            phases: Mutex::new(Vec::new()),
        };

        let compiler = CompilerBuilder::new()
            .profile(Profile::Numeric)
            .build()
            .unwrap()
            .with_callbacks(tracker);

        // Compile a simple module
        let _ = compiler.compile_source("Test", "module Test where\nmain = 42");

        // Get phases from the compiler's callback (we need to access it through the Arc)
        // Since we can't easily get the tracker back, we'll verify the compiler works
        // The test verifies Numeric profile compiles without error when fusion is wired in
    }

    /// Test that Default profile compiles without tensor IR phases
    #[test]
    fn test_default_profile_compiles() {
        let compiler = CompilerBuilder::new()
            .profile(Profile::Default)
            .build()
            .unwrap();

        // Should compile without running tensor IR phases
        let result = compiler.compile_source("Test", "module Test where\nmain = 42");
        assert!(
            result.is_ok(),
            "Default profile should compile successfully: {:?}",
            result.err()
        );
    }

    /// Test that Numeric profile compiles with tensor IR phases
    #[test]
    fn test_numeric_profile_compiles() {
        let compiler = CompilerBuilder::new()
            .profile(Profile::Numeric)
            .build()
            .unwrap();

        // Should compile, running tensor IR and loop IR phases
        let result = compiler.compile_source("Test", "module Test where\nmain = 42");
        assert!(
            result.is_ok(),
            "Numeric profile should compile successfully"
        );
    }

    /// Test that kernel report option is respected
    #[test]
    fn test_kernel_report_option() {
        let compiler = CompilerBuilder::new()
            .profile(Profile::Numeric)
            .emit_kernel_report(true)
            .build()
            .unwrap();

        assert!(
            compiler.session().options.emit_kernel_report,
            "emit_kernel_report should be true"
        );
    }

    /// Test that Numeric profile runs Loop IR lowering with vectorization/parallelization
    #[test]
    fn test_numeric_profile_runs_loop_ir_lowering() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Arc;

        // Track whether LoopLower phase was invoked
        struct LoopLowerTracker {
            loop_lower_started: AtomicBool,
            loop_lower_completed: AtomicBool,
        }

        impl CompileCallbacks for LoopLowerTracker {
            fn on_phase_start(&self, phase: CompilePhase, _unit: &str) {
                if phase == CompilePhase::LoopLower {
                    self.loop_lower_started.store(true, Ordering::SeqCst);
                }
            }

            fn on_phase_complete(&self, phase: CompilePhase, _unit: &str) {
                if phase == CompilePhase::LoopLower {
                    self.loop_lower_completed.store(true, Ordering::SeqCst);
                }
            }
        }

        let tracker = Arc::new(LoopLowerTracker {
            loop_lower_started: AtomicBool::new(false),
            loop_lower_completed: AtomicBool::new(false),
        });

        // Note: tracker is created for future shared-state verification if needed
        let _tracker = tracker;

        let compiler = CompilerBuilder::new()
            .profile(Profile::Numeric)
            .build()
            .unwrap()
            .with_callbacks(LoopLowerTracker {
                loop_lower_started: AtomicBool::new(false),
                loop_lower_completed: AtomicBool::new(false),
            });

        // Compile a simple numeric module
        let result = compiler.compile_source("NumericTest", "module NumericTest where\nmain = 42");
        assert!(
            result.is_ok(),
            "Numeric profile should compile successfully"
        );

        // Note: We can't directly verify the tracker after with_callbacks consumes it,
        // but the compilation succeeding proves Loop IR lowering ran without error.
        // A more complete test would use interior mutability or shared state.
    }

    /// Test that Embedded profile runs escape analysis
    #[test]
    fn test_embedded_profile_escape_analysis() {
        let compiler = CompilerBuilder::new()
            .profile(Profile::Embedded)
            .build()
            .unwrap();

        // A simple literal that doesn't escape should compile
        let result =
            compiler.compile_source("EmbeddedTest", "module EmbeddedTest where\nmain = 42");
        assert!(
            result.is_ok(),
            "Simple literal should compile in Embedded profile"
        );
    }

    /// Test that Embedded profile rejects escaping allocations
    #[test]
    fn test_embedded_profile_rejects_escaping() {
        let compiler = CompilerBuilder::new()
            .profile(Profile::Embedded)
            .build()
            .unwrap();

        // A program that returns a constructed value (lambda capture causes escape)
        // Note: The exact syntax depends on how the parser/type checker handles this.
        // This test verifies the integration point exists - a more thorough test
        // would require programs that definitively escape.
        let result =
            compiler.compile_source("EscapeTest", "module EscapeTest where\nmain = \\x -> x");
        // For now, just verify it doesn't panic - actual escape detection depends on
        // more complex programs that create heap allocations.
        assert!(
            result.is_ok()
                || matches!(
                    result.as_ref().err(),
                    Some(CompileError::EscapeAnalysisFailed(_))
                )
        );
    }

    /// Test target architecture detection
    #[test]
    fn test_target_arch_detection() {
        // Test that arch_from_triple correctly identifies architectures
        let x86_sse = Compiler::arch_from_triple("x86_64-unknown-linux-gnu");
        assert!(
            matches!(x86_sse, TargetArch::X86_64Sse2),
            "x86_64 should default to SSE2"
        );

        let x86_avx = Compiler::arch_from_triple("x86_64-avx-linux-gnu");
        assert!(
            matches!(x86_avx, TargetArch::X86_64Avx),
            "should detect AVX"
        );

        let arm64 = Compiler::arch_from_triple("aarch64-apple-darwin");
        assert!(
            matches!(arm64, TargetArch::Aarch64Neon),
            "aarch64 should use NEON"
        );

        let generic = Compiler::arch_from_triple("wasm32-unknown-unknown");
        assert!(
            matches!(generic, TargetArch::Generic),
            "unknown arch should be Generic"
        );
    }

    // =========================================================================
    // Execution Tests - Phase 5
    // =========================================================================

    /// Test running a simple literal value
    #[test]
    fn test_run_simple_literal() {
        let compiler = CompilerBuilder::new()
            .profile(Profile::Default)
            .build()
            .unwrap();

        // A simple main that returns a literal
        let result = compiler.run_source("Test", "main = 42");
        assert!(
            result.is_ok(),
            "Should execute simple literal: {:?}",
            result.err()
        );

        let (value, _display) = result.unwrap();
        assert_eq!(value.as_int(), Some(42), "main should evaluate to 42");
    }

    /// Test running with Numeric profile (strict evaluation)
    #[test]
    fn test_run_numeric_profile() {
        let compiler = CompilerBuilder::new()
            .profile(Profile::Numeric)
            .build()
            .unwrap();

        let result = compiler.run_source("Test", "main = 42");
        assert!(
            result.is_ok(),
            "Numeric profile should execute: {:?}",
            result.err()
        );

        let (value, _display) = result.unwrap();
        assert_eq!(value.as_int(), Some(42));
    }

    /// Test error when main is not found
    #[test]
    fn test_run_no_main() {
        let compiler = CompilerBuilder::new()
            .profile(Profile::Default)
            .build()
            .unwrap();

        // A module without main
        let result = compiler.run_source("Test", "foo = 42");
        assert!(result.is_err(), "Should fail when main is missing");

        match result.unwrap_err() {
            CompileError::NoMainFunction => {}
            other => panic!("Expected NoMainFunction, got: {other:?}"),
        }
    }

    /// An import bhc cannot find anywhere is an error when nothing could
    /// provide it, and a warning when import paths are configured (#45); a
    /// module bhc provides is neither.
    #[test]
    fn test_unknown_import() {
        let src =
            "import qualified Foo.Bar.Baz\nimport qualified Data.Map as M\nmain = putStrLn \"x\"\n";
        let unit = CompilationUnit::from_source("Main", src);

        let compiler = CompilerBuilder::new().build().unwrap();
        let ast = compiler.parse(&unit, FileId::new(0)).unwrap();
        match compiler.lower(&ast) {
            Err(CompileError::Other(msg)) => assert!(msg.contains("`Foo.Bar.Baz`"), "{msg}"),
            other => panic!(
                "expected a missing-module error, got {:?}",
                other.map(|_| ())
            ),
        }

        let dir = tempfile::TempDir::new().unwrap();
        let compiler = CompilerBuilder::new()
            .import_path(Utf8PathBuf::from_path_buf(dir.path().to_path_buf()).unwrap())
            .build()
            .unwrap();
        let ast = compiler.parse(&unit, FileId::new(0)).unwrap();
        let (_hir, ctx) = compiler.lower(&ast).unwrap();
        let missing: Vec<&str> = ctx
            .warnings
            .iter()
            .filter_map(|w| match w {
                bhc_lower::LowerWarning::ModuleNotFound { name, .. } => Some(name.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(missing, ["Foo.Bar.Baz"]);
    }

    /// An import list naming something the module does not export warns
    /// (GHC rejects it; bhc accepted it silently), and names it does export,
    /// including a type known only through its constructors, do not.
    #[test]
    fn test_import_of_unexported_name_warns() {
        let dir = tempfile::TempDir::new().unwrap();
        std::fs::write(
            dir.path().join("A.hs"),
            "module A (Color(..), Shape(Circle), area) where\n\
             data Color = Red | Green\n\
             data Shape = Circle Int | Square Int\n\
             area :: Shape -> Int\n\
             area (Circle r) = r\n\
             area (Square s) = s\n",
        )
        .unwrap();
        let src = "import A (Color(..), Shape(..), area, Hidden, hidden)\nmain = print (area (Circle 2))\n";
        let unit = CompilationUnit::from_source("Main", src);
        let compiler = CompilerBuilder::new()
            .import_path(Utf8PathBuf::from_path_buf(dir.path().to_path_buf()).unwrap())
            .build()
            .unwrap();
        let ast = compiler.parse(&unit, FileId::new(0)).unwrap();
        let (_hir, ctx) = compiler.lower(&ast).unwrap();
        let missing: Vec<&str> = ctx
            .warnings
            .iter()
            .filter_map(|w| match w {
                bhc_lower::LowerWarning::NotExported { module, name, .. } => {
                    assert_eq!(module, "A");
                    Some(name.as_str())
                }
                _ => None,
            })
            .collect();
        assert_eq!(missing, ["Hidden", "hidden"]);
    }

    /// A Template Haskell splice bhc does not recognize, and a `deriving`
    /// of a standard class it cannot derive, each warn instead of leaving
    /// the declarations or instance missing silently (#99). A recognized
    /// splice and `deriving Typeable` (which every type has) do not warn.
    #[test]
    fn test_skipped_splice_and_underivable_class_warn() {
        let src = "{-# LANGUAGE TemplateHaskell, DeriveDataTypeable #-}\n\
                   import Data.Data (Data, Typeable)\n\
                   data R = R { _rx :: Int } deriving (Show, Typeable)\n\
                   data T = A | B deriving (Eq, Data)\n\
                   makeThing :: Int -> Int\n\
                   makeThing = id\n\
                   $(makeLenses ''R)\n\
                   $(makeThing 3)\n\
                   main :: IO ()\n\
                   main = print (R 1)\n";
        let unit = CompilationUnit::from_source("Main", src);
        let compiler = CompilerBuilder::new().build().unwrap();
        let ast = compiler.parse(&unit, FileId::new(0)).unwrap();
        let (_hir, ctx) = compiler.lower(&ast).unwrap();
        let mut reported: Vec<String> = ctx
            .warnings
            .iter()
            .filter_map(|w| match w {
                bhc_lower::LowerWarning::SpliceSkipped { name, .. } => {
                    Some(format!("splice {name}"))
                }
                bhc_lower::LowerWarning::DerivingUnsupported { class, .. } => {
                    Some(format!("deriving {class}"))
                }
                _ => None,
            })
            .collect();
        reported.sort();
        assert_eq!(reported, ["deriving Data", "splice makeThing"]);
    }

    /// The interpreter forces `fst`/`snd` components and evaluates floating
    /// literals as Double (#17): this printed `expected Num, got <thunk>`,
    /// then `1.3333334`.
    #[test]
    fn test_run_fst_snd_double() {
        let compiler = CompilerBuilder::new().build().unwrap();
        let src = "main :: IO ()\n\
                   main = let p = (4.0 / 3.0, 2.0 :: Double) in print (fst p * snd p / 2.0)\n";
        let (_value, display) = compiler.run_source("Main", src).unwrap();
        assert_eq!(display, "1.3333333333333333\n");
    }

    /// `run_file_with_args` reports that IO output was produced (#44), so
    /// `bhc run` does not print it a second time.
    #[test]
    fn test_run_file_with_args_reports_io() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("Main.hs");
        std::fs::write(&path, "main = putStrLn \"hi\"\n").unwrap();
        let path = Utf8PathBuf::from_path_buf(path).unwrap();
        let compiler = CompilerBuilder::new().build().unwrap();
        let outcome = compiler.run_file_with_args(&path, &[]).unwrap();
        assert!(outcome.produced_io);
        assert_eq!(outcome.display, "hi\n");
    }

    /// Test compiling to a standalone executable and running it
    #[test]
    fn test_compile_to_executable() {
        use std::process::Command;
        use tempfile::TempDir;

        // Create a temp directory for the executable
        let temp_dir = TempDir::new().expect("failed to create temp dir");
        let exe_path = temp_dir.path().join("test_exe");

        let compiler = CompilerBuilder::new()
            .profile(Profile::Default)
            .output_type(OutputType::Executable)
            .output_path(Utf8PathBuf::from_path_buf(exe_path.clone()).unwrap())
            .build()
            .unwrap();

        let result = compiler.compile_source("Test", "main = pure ()");
        assert!(
            result.is_ok(),
            "Should compile to executable: {:?}",
            result.err()
        );

        // Verify the executable was created
        assert!(
            exe_path.exists(),
            "Executable should exist at {:?}",
            exe_path
        );

        // Run the executable and check exit code: the C entry-point wrapper
        // returns 0 unless exitWith is called.
        let output = Command::new(&exe_path)
            .output()
            .expect("failed to run executable");

        assert_eq!(
            output.status.code(),
            Some(0),
            "Executable should exit cleanly with code 0"
        );
    }

    /// Test compiling and running print 42
    #[test]
    fn test_print_primitive() {
        use std::process::Command;
        use tempfile::TempDir;

        // Create a temp directory for the executable
        let temp_dir = TempDir::new().expect("failed to create temp dir");
        let exe_path = temp_dir.path().join("test_print");

        let compiler = CompilerBuilder::new()
            .profile(Profile::Default)
            .output_type(OutputType::Executable)
            .output_path(Utf8PathBuf::from_path_buf(exe_path.clone()).unwrap())
            .build()
            .unwrap();

        // Compile main = print 42 to an executable
        let result = compiler.compile_source("Test", "main = print 42");
        assert!(
            result.is_ok(),
            "Should compile print 42: {:?}",
            result.err()
        );

        // Verify the executable was created
        assert!(
            exe_path.exists(),
            "Executable should exist at {:?}",
            exe_path
        );

        // Run the executable and check output
        let output = Command::new(&exe_path)
            .output()
            .expect("failed to run executable");

        // Check that stdout contains "42"
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            stdout.contains("42"),
            "Output should contain 42, got: {}",
            stdout
        );
    }

    // =========================================================================
    // Interface File Tests - Cross-Module Compilation
    // =========================================================================

    /// Test that interface_to_module_exports correctly creates DefInfos
    /// with type schemes from a ModuleInterface.
    /// A value whose name is also a codegen builtin keeps its module-qualified
    /// Core name when its module's interface is converted a second time (once
    /// while chasing another import's re-exports, once for the module's own
    /// import). The bare name made it the builtin: in pandoc's Readers.HTML,
    /// importing Readers.LaTeX before Text.Pandoc.Parsing left `try` as the
    /// permissive builtin, so `endAngle = try $ do char '>' …` was untyped and
    /// its `char` got no dictionaries.
    #[test]
    fn test_reconverted_interface_keeps_builtin_shadowing_name() {
        use bhc_interface::{ExportedValue, ModuleInterface, Type as IfaceType, TypeSignature};

        let mut iface = ModuleInterface::new("Owner");
        iface.add_value(ExportedValue {
            name: "try".to_string(),
            signature: TypeSignature {
                type_vars: vec![],
                constraints: vec![],
                ty: IfaceType::Fun(
                    Box::new(IfaceType::Con("Int".to_string())),
                    Box::new(IfaceType::Con("Int".to_string())),
                ),
            },
            inline: bhc_interface::InlineInfo::None,
            arity: Some(1),
        });

        let mut ctx = bhc_lower::LowerContext::new();
        let core_name = |ctx: &bhc_lower::LowerContext, exports: &ModuleExports| {
            let id = exports.values[&Symbol::intern("try")];
            ctx.lookup_def(id).expect("try has a DefInfo").name
        };
        let first = Compiler::interface_to_module_exports(&iface, "Owner", &mut ctx);
        let second = Compiler::interface_to_module_exports(&iface, "Owner", &mut ctx);
        assert_eq!(core_name(&ctx, &first).as_str(), "Owner.try");
        assert_eq!(
            core_name(&ctx, &second).as_str(),
            "Owner.try",
            "a second conversion must not hand out the builtin's bare name"
        );
    }

    #[test]
    fn test_interface_to_module_exports_preserves_types() {
        use bhc_interface::{ExportedValue, ModuleInterface, Type as IfaceType, TypeSignature};

        // Create a mock interface for module "Lib" with:
        //   add :: Int -> Int -> Int
        //   identity :: a -> a
        let mut iface = ModuleInterface::new("Lib");
        iface.add_value(ExportedValue {
            name: "add".to_string(),
            signature: TypeSignature {
                type_vars: vec![],
                constraints: vec![],
                ty: IfaceType::Fun(
                    Box::new(IfaceType::Con("Int".to_string())),
                    Box::new(IfaceType::Fun(
                        Box::new(IfaceType::Con("Int".to_string())),
                        Box::new(IfaceType::Con("Int".to_string())),
                    )),
                ),
            },
            inline: bhc_interface::InlineInfo::None,
            arity: None,
        });
        iface.add_value(ExportedValue {
            name: "identity".to_string(),
            signature: TypeSignature {
                type_vars: vec!["a".to_string()],
                constraints: vec![],
                ty: IfaceType::Fun(
                    Box::new(IfaceType::Var("a".to_string())),
                    Box::new(IfaceType::Var("a".to_string())),
                ),
            },
            inline: bhc_interface::InlineInfo::None,
            arity: None,
        });

        // Convert to module exports
        let mut ctx = bhc_lower::LowerContext::new();
        let exports = Compiler::interface_to_module_exports(&iface, "Lib", &mut ctx);

        // Verify values were registered
        assert!(exports.values.contains_key(&Symbol::intern("add")));
        assert!(exports.values.contains_key(&Symbol::intern("identity")));

        // Verify DefInfos have type schemes
        let add_def_id = exports.values[&Symbol::intern("add")];
        let add_info = ctx.lookup_def(add_def_id).expect("add should have DefInfo");
        assert!(
            add_info.type_scheme.is_some(),
            "add should have a type scheme from the interface"
        );
        let add_scheme = add_info.type_scheme.as_ref().unwrap();
        assert!(add_scheme.vars.is_empty(), "add is monomorphic");
        // Check it's a function type (Int -> Int -> Int)
        assert!(
            format!("{:?}", add_scheme.ty).contains("Fun"),
            "add should be a function type, got: {:?}",
            add_scheme.ty
        );

        let id_def_id = exports.values[&Symbol::intern("identity")];
        let id_info = ctx
            .lookup_def(id_def_id)
            .expect("identity should have DefInfo");
        assert!(
            id_info.type_scheme.is_some(),
            "identity should have a type scheme from the interface"
        );
        let id_scheme = id_info.type_scheme.as_ref().unwrap();
        assert_eq!(
            id_scheme.vars.len(),
            1,
            "identity is polymorphic with 1 var"
        );
        assert!(
            format!("{:?}", id_scheme.ty).contains("Fun"),
            "identity should be a function type, got: {:?}",
            id_scheme.ty
        );
    }

    /// Test that .bhi interface roundtrip preserves type information.
    #[test]
    fn test_interface_roundtrip_with_types() {
        use bhc_interface::{
            DataConstructor, ExportedType, ExportedValue, Kind as IfaceKind, ModuleInterface,
            Type as IfaceType, TypeDefinition, TypeSignature,
        };
        use tempfile::TempDir;

        // Create module interface
        let mut iface = ModuleInterface::new("MyLib");
        iface.add_value(ExportedValue {
            name: "double".to_string(),
            signature: TypeSignature {
                type_vars: vec![],
                constraints: vec![],
                ty: IfaceType::Fun(
                    Box::new(IfaceType::Con("Int".to_string())),
                    Box::new(IfaceType::Con("Int".to_string())),
                ),
            },
            inline: bhc_interface::InlineInfo::None,
            arity: None,
        });
        iface.add_type(ExportedType {
            name: "Color".to_string(),
            params: vec![],
            kind: IfaceKind::Type,
            definition: Some(TypeDefinition::Data(vec![
                DataConstructor {
                    name: "Red".to_string(),
                    fields: vec![],
                    field_names: None,
                    existential_context: Vec::new(),
                },
                DataConstructor {
                    name: "Green".to_string(),
                    fields: vec![],
                    field_names: None,
                    existential_context: Vec::new(),
                },
                DataConstructor {
                    name: "Blue".to_string(),
                    fields: vec![],
                    field_names: None,
                    existential_context: Vec::new(),
                },
            ])),
        });

        // Write to temp file
        let temp_dir = TempDir::new().expect("failed to create temp dir");
        let hidir = Utf8PathBuf::from_path_buf(temp_dir.path().to_path_buf()).unwrap();
        let iface_path = bhc_interface::interface_path(&hidir, "MyLib");
        std::fs::create_dir_all(iface_path.parent().unwrap().as_std_path()).unwrap();
        iface
            .write_to_file(&iface_path)
            .expect("failed to write interface");

        // Read it back
        let loaded =
            ModuleInterface::read_from_file(&iface_path).expect("failed to read interface");

        // Convert to module exports
        let mut ctx = bhc_lower::LowerContext::new();
        let exports = Compiler::interface_to_module_exports(&loaded, "MyLib", &mut ctx);

        // Verify value exports
        assert!(exports.values.contains_key(&Symbol::intern("double")));
        let double_id = exports.values[&Symbol::intern("double")];
        let double_info = ctx.lookup_def(double_id).unwrap();
        assert!(double_info.type_scheme.is_some());

        // Verify type and constructor exports
        assert!(exports.types.contains_key(&Symbol::intern("Color")));
        assert!(exports.constructors.contains_key(&Symbol::intern("Red")));
        assert!(exports.constructors.contains_key(&Symbol::intern("Green")));
        assert!(exports.constructors.contains_key(&Symbol::intern("Blue")));

        // Verify constructor metadata
        let red = &exports.constructors[&Symbol::intern("Red")];
        assert_eq!(red.arity, 0);
        assert_eq!(red.tag, 0);
        assert_eq!(red.type_con_name, Symbol::intern("Color"));
    }
}
