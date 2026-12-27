//! Lowering context and scope management.
//!
//! This module provides the context needed during AST to HIR lowering,
//! including:
//!
//! - Unique ID generation for definitions
//! - Scope management for name resolution
//! - Symbol tables mapping names to definitions

use bhc_ast as ast;
use bhc_hir::{DefId, DefRef, HirId};
use bhc_index::Idx;
use bhc_intern::Symbol;
use bhc_span::Span;
use bhc_types::Scheme;
use indexmap::IndexMap;
use rustc_hash::{FxHashMap, FxHashSet};

/// A unique identifier for scopes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ScopeId(u32);

impl Idx for ScopeId {
    #[allow(clippy::cast_possible_truncation)]
    fn new(idx: usize) -> Self {
        Self(idx as u32)
    }

    fn index(self) -> usize {
        self.0 as usize
    }
}

/// The kind of definition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DefKind {
    /// A value binding (function or variable).
    Value,
    /// A data type.
    Type,
    /// A data constructor.
    Constructor,
    /// A type class.
    Class,
    /// A type variable.
    TyVar,
    /// A local variable: one a pattern binds, or the name of a `let` or
    /// `where` binding. Never a builtin, whatever its name (a local `sum` or
    /// `try` took the Prelude's type and constraints), and never exported.
    PatVar,
    /// A stub value (external package function not yet implemented).
    StubValue,
    /// A stub type (external package type not yet implemented).
    StubType,
    /// A stub constructor (external package constructor not yet implemented).
    StubConstructor,
    /// An imported value from another module in the same compilation unit.
    /// Distinguished from Value to prevent the type checker from assigning
    /// hardcoded Prelude types to cross-module values with common names
    /// (e.g., `Cache.lookup` should not get Prelude's `lookup` type).
    ImportedValue,
}

impl DefKind {
    /// Returns true if this definition kind is a stub (placeholder for external package).
    #[must_use]
    pub fn is_stub(self) -> bool {
        matches!(
            self,
            DefKind::StubValue | DefKind::StubType | DefKind::StubConstructor
        )
    }
}

/// Builtins that type-check but abort at run time on WebAssembly, which has no
/// threads yet; every native target runs them, under either IO model (#38,
/// #75). Using one is a warning rather than an error, so a module that merely
/// mentions them (pandoc's `Text.Pandoc.Process`) still compiles.
const UNIMPLEMENTED_BUILTINS: &[&str] = &[
    "forkIO",
    "forkOS",
    "killThread",
    "threadDelay",
    "myThreadId",
    "throwTo",
    "newMVar",
    "newEmptyMVar",
    "takeMVar",
    "putMVar",
    "readMVar",
    "tryPutMVar",
    "tryTakeMVar",
    "modifyMVar",
    "modifyMVar_",
    "swapMVar",
    "withMVar",
    "newChan",
    "readChan",
    "writeChan",
];

/// Every builtin definition has a DefId below this; the first user or
/// imported definition is allocated at it (see `define_builtins`).
pub const BUILTIN_DEF_LIMIT: usize = 12323;

/// Information about a definition.
#[derive(Clone, Debug)]
pub struct DefInfo {
    /// The unique ID.
    pub id: DefId,
    /// The name.
    pub name: Symbol,
    /// The kind of definition.
    pub kind: DefKind,
    /// Source location.
    pub span: Span,
    /// For constructors, the number of fields/arguments. None for non-constructors.
    pub arity: Option<usize>,
    /// For constructors, the name of the type constructor. None for non-constructors.
    pub type_con_name: Option<Symbol>,
    /// For constructors, the number of type parameters the type has. None for non-constructors.
    pub type_param_count: Option<usize>,
    /// For record constructors, the ordered list of field names. None for positional constructors.
    pub field_names: Option<Vec<Symbol>>,
    /// For imported values from interface files, the type scheme. None for source-defined values.
    pub type_scheme: Option<Scheme>,
}

/// A scope containing name bindings.
#[derive(Debug)]
pub struct Scope {
    /// The scope ID.
    pub id: ScopeId,
    /// Parent scope, if any.
    pub parent: Option<ScopeId>,
    /// Value bindings (variables, functions).
    pub values: FxHashMap<Symbol, DefId>,
    /// Type bindings (types, type constructors).
    types: FxHashMap<Symbol, DefId>,
    /// Constructor bindings.
    constructors: FxHashMap<Symbol, DefId>,
}

impl Scope {
    /// Creates a new scope with the given ID and optional parent.
    fn new(id: ScopeId, parent: Option<ScopeId>) -> Self {
        Self {
            id,
            parent,
            values: FxHashMap::default(),
            types: FxHashMap::default(),
            constructors: FxHashMap::default(),
        }
    }

    /// Binds a value name in this scope.
    pub fn bind_value(&mut self, name: Symbol, def_id: DefId) -> Option<DefId> {
        self.values.insert(name, def_id)
    }

    /// Binds a type name in this scope.
    pub fn bind_type(&mut self, name: Symbol, def_id: DefId) -> Option<DefId> {
        self.types.insert(name, def_id)
    }

    /// Binds a constructor name in this scope.
    pub fn bind_constructor(&mut self, name: Symbol, def_id: DefId) -> Option<DefId> {
        self.constructors.insert(name, def_id)
    }

    /// Looks up a value in this scope only (not parents).
    #[must_use]
    pub fn lookup_value_local(&self, name: Symbol) -> Option<DefId> {
        self.values.get(&name).copied()
    }

    /// Looks up a type in this scope only (not parents).
    #[must_use]
    pub fn lookup_type_local(&self, name: Symbol) -> Option<DefId> {
        self.types.get(&name).copied()
    }

    /// Looks up a constructor in this scope only (not parents).
    #[must_use]
    pub fn lookup_constructor_local(&self, name: Symbol) -> Option<DefId> {
        self.constructors.get(&name).copied()
    }
}

/// Map from `DefId` to definition information.
pub type DefMap = IndexMap<DefId, DefInfo>;

/// A functional dependency as (determining, determined) class parameter
/// indices: `m -> s` of `class MonadState s m` is `([1], [0])`.
pub type ClassFunDep = (Vec<usize>, Vec<usize>);

/// An imported class as threaded from module interfaces:
/// (class name, method names, superclass names, defaulted-method names,
/// per-method declared-type arrow counts, class type-parameter count).
/// The parameter count matters downstream: dictionary machinery guards
/// (e.g. superclass method selection) must know a multi-parameter class
/// (`Stream s m t`) from a single-parameter one — hardcoding 1 let
/// selection walk through Stream's deliberately-null Monad slot.
///
/// The final element records, per superclass, WHICH of the class's
/// parameters it constrains: `class Monad m => Stream s m t` gives `[[1]]`.
/// An instance's superclass dictionary is otherwise looked up at the
/// instance's FIRST type, which for a multi-parameter class is the wrong
/// one and matches no instance.
/// An imported data constructor as threaded from module interfaces:
/// (name, tag, arity, owning type, whether it is a newtype, field types).
///
/// The field types are what let codegen see through an imported NEWTYPE: a
/// monad defined as one has its transformer layer in whatever it wraps.
pub type InterfaceConstructorEntry = (String, u32, u32, Option<String>, bool, Vec<bhc_types::Ty>);

/// A `foreign import capi` lowered to a call of a generated C wrapper, as
/// GHC compiles it: the wrapper includes the declared headers, so the import
/// can name a macro or a `static inline` function (hashable's
/// `hs_XXH3_64bits_withSeed_u64`) or, with `value`, a constant.
#[derive(Clone, Debug)]
pub struct CapiStub {
    /// The wrapper's symbol, which the import calls. It depends only on what
    /// it wraps, and the driver emits it weak, so two modules importing the
    /// same thing share it.
    pub wrapper: String,
    /// Headers to include (`"HsXXHash.h"`).
    pub headers: Vec<String>,
    /// The C entity: a function, a macro, or (`value`) an expression.
    pub c_name: String,
    /// `value`: the wrapper returns the entity rather than calling it.
    pub value: bool,
    /// `&entity`: the wrapper returns the entity's address.
    pub address: bool,
    /// The import's Haskell type.
    pub ty: bhc_types::Ty,
}

/// An imported class as threaded from module interfaces: (name, method names,
/// superclass names, defaulted method names, method arities, parameter count,
/// superclass parameter indices, method-level schemes). See
/// `LowerContext::interface_classes`.
pub type InterfaceClassEntry = (
    Symbol,
    Vec<Symbol>,
    Vec<Symbol>,
    Vec<Symbol>,
    Vec<(Symbol, usize)>,
    usize,
    Vec<Vec<usize>>,
    // Methods with constraints of their own (`query :: Monoid c => …`): the
    // declared scheme, its constraints being exactly the method-level ones.
    Vec<(Symbol, bhc_types::Scheme)>,
);

/// An imported instance as threaded from module interfaces:
/// (class name, instance types, own method names, the instance's OWN
/// constraints).
///
/// The constraints matter because a constrained instance's methods each take a
/// dictionary parameter. Dropping them made consumers build the dictionary with
/// the method BARE while the defining module had compiled it expecting the
/// dictionary — parsec's `instance Monad m => Stream [tok] m tok` then had
/// `tokenPrimEx` apply the stream into `uncons`'s dictionary slot and every
/// token read failed.
pub type InterfaceInstanceEntry = (
    Symbol,
    Vec<bhc_types::Ty>,
    Vec<Symbol>,
    Vec<bhc_types::Constraint>,
);

/// The lowering context, holding all state needed during lowering.
pub struct LowerContext {
    /// The module's higher-rank constrained arguments, collected as its
    /// constructors and signatures are lowered (`hir::Module::rank_n_contexts`).
    pub rank_n_contexts: Vec<bhc_hir::RankNContext>,
    /// The type synonyms in scope that stand for a type with a context
    /// (`type Lens s a = forall f. Functor f => …`).
    pub qualified_synonyms: crate::qualified_synonyms::QualifiedSynonyms,
    /// The type synonyms the module being lowered declares.
    pub local_type_alias_names: FxHashSet<Symbol>,
    /// The modules each imported type synonym comes from.
    alias_modules: FxHashMap<Symbol, Vec<Symbol>>,
    /// The name of the module being lowered.
    pub current_module_name: Option<Symbol>,
    /// The qualified type names lowered with their qualifier kept
    /// (`qualified_type_bypasses_synonym`), for the interface generator.
    pub bypassed_qualified_types: Vec<(Symbol, Symbol)>,
    /// Next `DefId` to allocate.
    next_def_id: u32,
    /// Next `HirId` to allocate.
    next_hir_id: u32,
    /// Next scope ID to allocate.
    next_scope_id: u32,
    /// Bare names of the type constructors this module wrote qualified
    /// (`Ann.Doc`). Type identity is by bare name, so a qualified use of a
    /// name the module also declares cannot be told apart from the local
    /// type after lowering; see `hir::Module::shadowed_type_names`.
    pub qualified_type_names: rustc_hash::FxHashSet<Symbol>,
    /// All scopes.
    scopes: Vec<Scope>,
    /// Current scope.
    current_scope: ScopeId,
    /// Definition information.
    pub defs: DefMap,
    /// The placeholder constructors `define_stubs` declares for external
    /// packages (X11's `Full`, System.Posix's `Default`, …). They are
    /// defined as constructors, with their arities, but are stubs: a real
    /// import of the same name replaces them.
    stub_constructors: FxHashSet<DefId>,
    /// The Prelude's own value bindings, as defined before any module is
    /// lowered. A module may define a `show` or an `==` of its own, which
    /// shadows the unqualified name; `Prelude.show` still means this one.
    prelude_values: FxHashMap<Symbol, DefId>,
    /// Type synonyms loaded from `.bhi` interfaces (name, params, body).
    /// The interface loader fills this; the driver hands it to the type
    /// checker so synonyms like `type RowHead = [Cell]` expand across
    /// module boundaries instead of unifying as opaque constructors.
    pub interface_type_aliases: Vec<(Symbol, Vec<bhc_types::TyVar>, bhc_types::Ty)>,
    /// Type synonyms of every module compiled before this one in a
    /// whole-program build, imported or not. Only dictionary resolution in
    /// HIR->Core sees them (merged under the synonyms in scope): an imported
    /// signature can name a synonym from a module this one does not import
    /// (`runStateGen`'s `State g a`, from mtl via random), and the instance
    /// for it is found only through its expansion (`StateT g Identity`).
    pub transitive_type_aliases: Vec<(Symbol, Vec<bhc_types::TyVar>, bhc_types::Ty)>,
    /// Values loaded from `.bhi` interfaces with a known definition arity:
    /// (bare name, defining module, Core lambda count). The driver turns
    /// these into module-qualified extern declarations so cross-module
    /// calls link against the real symbol instead of a local stub.
    pub interface_symbols: Vec<(Symbol, String, u32)>,
    /// The defining module of each bare name already claimed by a loaded
    /// interface. Two imported modules can export the SAME name (parsec's
    /// `Text.Parsec.Char.satisfy` and pandoc's `Text.Pandoc.Sources.satisfy`),
    /// and Core `Var`s carry only the bare name — so codegen would resolve
    /// both to whichever extern was declared first and call the wrong
    /// function with the wrong arity. The interface loader consults this to
    /// give the SECOND claimant a module-qualified Core name.
    pub interface_value_modules: FxHashMap<Symbol, String>,
    /// The defining module of each value imported from an already-compiled
    /// module in a whole-program build, so a module that re-exports it can
    /// say where it comes from (`CompiledModuleInfo::reexport_origins`).
    pub imported_value_origins: FxHashMap<DefId, String>,
    /// Bare names bound only because a QUALIFIED import of a stub module needed
    /// something for its alias to resolve through. Such a name is not really in
    /// scope, so an import that genuinely exports it may take it back.
    pub qualified_leak_names: FxHashSet<Symbol>,
    /// The import specs of the module's unqualified `import Prelude`
    /// declarations; empty when it has none (the whole Prelude is implicitly
    /// in scope). See [`LowerContext::prelude_in_scope`].
    pub prelude_imports: Vec<Option<ast::ImportSpec>>,
    /// Every builtin value by name (DefIds below [`BUILTIN_DEF_LIMIT`]),
    /// whatever the module later binds over the name: `Data.List.sum` is
    /// the Prelude's `sum` even in a module that defines a `sum` of its own.
    pub builtin_values: FxHashMap<Symbol, DefId>,
    /// Constructors loaded from `.bhi` interfaces for codegen metadata:
    /// (name, tag, arity, owning type name, is_newtype).
    pub interface_constructors: Vec<InterfaceConstructorEntry>,
    /// The `DefId` each `interface_constructors` entry was bound under, index
    /// for index. A qualified-only import (`A.Done`) binds no bare name, so the
    /// constructor cannot be found again by name alone.
    pub interface_constructor_ids: Vec<DefId>,
    /// Each interface constructor's existential context, index for index
    /// with `interface_constructors` (empty for most).
    pub interface_constructor_existentials: Vec<Vec<bhc_types::Constraint>>,
    /// Instances loaded from `.bhi` interfaces: (class name, instance types,
    /// the instance's own method names). hir-to-core registers these so
    /// class-method calls on concrete types specialize to
    /// `$instance_{method}_{TypeEnc}` vars, which codegen then resolves
    /// against the module-qualified externs from `interface_symbols`. The
    /// method names let instances of externally-defined classes (Default)
    /// dispatch without the class's own interface.
    pub interface_instances: Vec<InterfaceInstanceEntry>,
    /// Associated type equations of imported instances, `(family, args,
    /// rhs)`: `type PrimState (ST s) = s` from primitive's interface.
    pub interface_assoc_type_eqs: Vec<(Symbol, Vec<bhc_types::Ty>, bhc_types::Ty)>,
    /// Standalone type family equations already taken from an interface
    /// (module, family and arguments): one interface can be read twice.
    pub interface_family_equations: FxHashSet<String>,
    /// Classes loaded from `.bhi` interfaces: (class name, method names,
    /// superclass names). Needed alongside `interface_instances` so hir-to-core
    /// knows which method names belong to an imported class. The superclass
    /// names matter for dictionary layout: `select_method` places methods after
    /// `superclasses.len()` slots, so an importing module must know a class's
    /// superclass count or it builds dictionaries with methods at the wrong
    /// offset (e.g. `class Monad m => Stream s m t` — uncons lands at slot 0
    /// instead of slot 1, and the use site reads the wrong field).
    /// The fourth element lists methods with a class-body DEFAULT
    /// implementation (externed as `{module}.{method}` via
    /// `interface_symbols`), applied to partial dictionaries for instances
    /// that omit the method. The fifth carries each method's declared-type
    /// arrow count, used to eta-expand point-free instance-method bindings.
    pub interface_classes: Vec<InterfaceClassEntry>,
    /// Functional dependencies of the classes in `interface_classes`, as
    /// (determining, determined) parameter indices, so the type checker can
    /// improve constraints on imported classes (`MonadState ?s (StateT Int
    /// IO)` gives `?s := Int`).
    pub interface_class_fundeps: FxHashMap<Symbol, Vec<ClassFunDep>>,
    /// The superclass argument types of the classes in `interface_classes`,
    /// with the class's parameters: `class KnownNat (Size g) => Gen g` gives
    /// `([g], [[Size g]])`.
    pub interface_superclass_args:
        FxHashMap<Symbol, (Vec<bhc_types::TyVar>, Vec<Vec<bhc_types::Ty>>)>,
    /// The own constraints of imported classes' default implementations
    /// (DefaultSignatures), by (class, method), with the class's parameter
    /// variables they are written in (BHC-BRIEF-0010).
    pub interface_default_constraints:
        FxHashMap<(Symbol, Symbol), (Vec<bhc_types::TyVar>, Vec<bhc_types::Constraint>)>,
    /// The Core name of an imported class-body default whose method name is
    /// also a codegen builtin, by (class, method): module-qualified, as an
    /// imported value of such a name is, so codegen calls the default and
    /// not the builtin (Data.Bifunctor's `first` default was Either's builtin
    /// `first`). Absent for every other default, which keeps its bare name.
    pub interface_default_core_names: FxHashMap<(Symbol, Symbol), Symbol>,
    /// The C wrappers this module's `capi` foreign imports call (in the
    /// order declared); the driver writes and compiles them.
    pub capi_stubs: Vec<CapiStub>,
    /// The declared type of each field of a parameterless record loaded from
    /// an interface, with the record's type name — consulted by the type
    /// checker for record updates only (closure IO model).
    pub interface_record_field_types: FxHashMap<Symbol, (Symbol, bhc_types::Ty)>,
    /// Errors collected during lowering.
    pub errors: Vec<crate::LowerError>,
    /// Warnings collected during lowering.
    pub warnings: Vec<crate::LowerWarning>,
    /// Definitions bound by importing a module whose operations are not
    /// implemented ([`UNIMPLEMENTED_BUILTINS`]); using one warns.
    unimplemented_defs: FxHashSet<DefId>,
    /// Import aliases: maps alias (e.g., "M") to full module name (e.g., "Data.Map")
    import_aliases: FxHashMap<Symbol, Symbol>,
    /// Qualifiers that name `Data.Text.Lazy`. Kept apart from
    /// `import_aliases`, which holds one module per alias: pandoc imports
    /// `Data.Text.Lazy` and `Data.Text.Lazy.Encoding` both `as TL`.
    lazy_text_qualifiers: rustc_hash::FxHashSet<Symbol>,
    /// Likewise for the lazy ByteString modules (`L.ByteString`).
    lazy_bytestring_qualifiers: rustc_hash::FxHashSet<Symbol>,
    /// Whether this module's bare `ByteString` is the lazy one
    /// ([`bhc_ast::bare_bytestring_is_lazy`]).
    pub bare_bytestring_lazy: bool,
    /// Whether a bare `Text` is the lazy one ([`bhc_ast::bare_text_is_lazy`]).
    pub bare_text_lazy: bool,
    /// Qualified imports: maps "Module.name" to the unqualified name for resolution
    qualified_names: FxHashMap<Symbol, Symbol>,
    /// Type signatures: maps function name to its declared type
    type_signatures: FxHashMap<Symbol, ast::Type>,
    /// Class parameter counts: maps class name to number of type parameters.
    /// Used to decompose multi-param instance types during lowering.
    class_param_counts: FxHashMap<Symbol, usize>,
    /// Pattern synonym definitions: maps synonym name to (arg names, RHS pattern).
    pattern_synonyms: FxHashMap<Symbol, (Vec<Symbol>, ast::Pat)>,
}

impl Default for LowerContext {
    fn default() -> Self {
        Self::new()
    }
}

/// The constructors of builtin types that `module` exports.
fn builtin_module_constructors(module: &str) -> &'static [&'static str] {
    match module {
        "Data.Either" => &["Left", "Right"],
        "Data.Maybe" => &["Just", "Nothing"],
        "Data.Bool" => &["True", "False"],
        "Data.Ord" => &["LT", "EQ", "GT"],
        "Prelude" => &[
            "Left", "Right", "Just", "Nothing", "True", "False", "LT", "EQ", "GT",
        ],
        _ => &[],
    }
}

impl LowerContext {
    /// Whether `def_id` is what the plain `name` means in this module, and
    /// that is the Prelude's function.
    #[must_use]
    pub fn is_prelude_binding(&self, def_id: DefId, name: Symbol) -> bool {
        crate::lower::is_prelude_export(name.as_str())
            && self.lookup_value(name) == Some(def_id)
            && self.prelude_in_scope(name)
    }

    /// Whether the module's imports bring the Prelude's `name` into scope
    /// unqualified: always without an explicit `import Prelude`, otherwise
    /// when one of them lists it or does not hide it.
    #[must_use]
    pub fn prelude_in_scope(&self, name: Symbol) -> bool {
        if self.prelude_imports.is_empty() {
            return true;
        }
        let names = |items: &[ast::Import]| {
            items.iter().any(|item| match item {
                ast::Import::Var(ident, _) | ast::Import::Pattern(ident, _) => ident.name == name,
                ast::Import::Type(ident, children, _) => {
                    ident.name == name
                        || children.as_ref().is_some_and(|cs| {
                            if cs.is_empty() {
                                // `T (..)`: T's constructors, or a class's
                                // methods. `Bool (..)` matched every name,
                                // so `import Prelude (Bool (..), …)` kept
                                // the Prelude's `null`/`span` over an
                                // import's (filepath's OsPath modules).
                                let text = name.as_str();
                                text.starts_with(|c: char| c.is_uppercase() || c == ':')
                                    || prelude_class_methods(ident.name.as_str()).contains(&text)
                            } else {
                                cs.iter().any(|c| c.name == name)
                            }
                        })
                }
            })
        };
        self.prelude_imports.iter().any(|spec| match spec {
            None => true,
            Some(ast::ImportSpec::Only(items)) => names(items),
            Some(ast::ImportSpec::Hiding(items)) => !names(items),
        })
    }

    /// Creates a new lowering context.
    #[must_use]
    pub fn new() -> Self {
        // Create root scope
        let root_scope = Scope::new(ScopeId::new(0), None);
        Self {
            rank_n_contexts: Vec::new(),
            qualified_synonyms: FxHashMap::default(),
            local_type_alias_names: FxHashSet::default(),
            alias_modules: FxHashMap::default(),
            current_module_name: None,
            bypassed_qualified_types: Vec::new(),
            next_def_id: 0,
            next_hir_id: 0,
            next_scope_id: 1, // 0 is the root scope
            qualified_type_names: rustc_hash::FxHashSet::default(),
            scopes: vec![root_scope],
            current_scope: ScopeId::new(0),
            defs: IndexMap::default(),
            stub_constructors: FxHashSet::default(),
            interface_type_aliases: Vec::new(),
            transitive_type_aliases: Vec::new(),
            interface_symbols: Vec::new(),
            interface_value_modules: FxHashMap::default(),
            imported_value_origins: FxHashMap::default(),
            qualified_leak_names: FxHashSet::default(),
            prelude_imports: Vec::new(),
            builtin_values: FxHashMap::default(),
            interface_constructors: Vec::new(),
            interface_constructor_ids: Vec::new(),
            interface_constructor_existentials: Vec::new(),
            interface_instances: Vec::new(),
            interface_assoc_type_eqs: Vec::new(),
            interface_family_equations: FxHashSet::default(),
            interface_default_constraints: FxHashMap::default(),
            interface_default_core_names: FxHashMap::default(),
            capi_stubs: Vec::new(),
            interface_classes: Vec::new(),
            interface_class_fundeps: FxHashMap::default(),
            interface_superclass_args: FxHashMap::default(),
            interface_record_field_types: FxHashMap::default(),
            errors: Vec::new(),
            warnings: Vec::new(),
            unimplemented_defs: FxHashSet::default(),
            prelude_values: FxHashMap::default(),
            import_aliases: FxHashMap::default(),
            lazy_text_qualifiers: rustc_hash::FxHashSet::default(),
            lazy_bytestring_qualifiers: rustc_hash::FxHashSet::default(),
            bare_bytestring_lazy: false,
            bare_text_lazy: false,
            qualified_names: FxHashMap::default(),
            type_signatures: FxHashMap::default(),
            class_param_counts: FxHashMap::default(),
            pattern_synonyms: FxHashMap::default(),
        }
    }

    /// Creates a new lowering context with builtins pre-defined.
    #[must_use]
    pub fn with_builtins() -> Self {
        let mut ctx = Self::new();
        ctx.define_builtins();
        ctx.define_stubs();
        ctx.prelude_values = ctx.scopes[ctx.current_scope.index()].values.clone();
        ctx
    }

    /// Define builtin types and functions.
    fn define_builtins(&mut self) {
        // Define builtin types
        let builtin_types = [
            "Int",
            "Float",
            "Double",
            "Char",
            "Bool",
            "String",
            "IO",
            "Maybe",
            "Either",
            "Ordering",
            // Additional standard library types
            "NonEmpty",
            "ExitCode",
            "IOMode",
            "BufferMode",
            "Endo",
            "Backwards",
            "All",
            "Any",
            "XdgDirectory",
            "StdStream",
            "TypeRep",
            "SomeException",
            "Permissions",
            "Text", // Data.Text (packed UTF-8)
            "Rational",
        ];

        for name in builtin_types {
            let sym = Symbol::intern(name);
            let def_id = self.fresh_def_id();
            self.define(def_id, sym, DefKind::Type, Span::default());
            self.bind_type(sym, def_id);
        }

        // Define builtin constructors with their arities
        // Order MUST match bhc-typeck/src/builtins.rs BUILTIN_*_ID constants
        // Format: (name, type, arity)
        let builtin_cons: &[(&str, &str, usize)] = &[
            ("True", "Bool", 0),     // DefId 9
            ("False", "Bool", 0),    // DefId 10
            ("Nothing", "Maybe", 0), // DefId 11
            ("Just", "Maybe", 1),    // DefId 12
            ("Left", "Either", 1),   // DefId 13
            ("Right", "Either", 1),  // DefId 14
            ("LT", "Ordering", 0),   // Ordering constructors
            ("EQ", "Ordering", 0),
            ("GT", "Ordering", 0),
            ("[]", "List", 0),     // DefId 15 - list nil
            (":", "List", 2),      // DefId 16 - list cons
            ("()", "Unit", 0),     // DefId 17 - unit
            ("(,)", "Tuple2", 2),  // DefId 18 - pair constructor
            ("(,,)", "Tuple3", 3), // DefId 19 - triple constructor
            ("(,,,)", "Tuple4", 4),
            ("(,,,,)", "Tuple5", 5),
            ("(,,,,,)", "Tuple6", 6),
            ("(,,,,,,)", "Tuple7", 7),
            ("(,,,,,,,)", "Tuple8", 8),
            ("(,,,,,,,,)", "Tuple9", 9),
            ("(,,,,,,,,,)", "Tuple10", 10),
            ("(,,,,,,,,,,)", "Tuple11", 11),
            ("(,,,,,,,,,,,)", "Tuple12", 12),
            ("(,,,,,,,,,,,,)", "Tuple13", 13),
            ("(,,,,,,,,,,,,,)", "Tuple14", 14),
            ("(,,,,,,,,,,,,,,)", "Tuple15", 15),
            // NonEmpty constructor
            (":|", "NonEmpty", 2), // DefId 20 - NonEmpty cons (head :| tail)
            // Control.Applicative.Backwards
            ("Backwards", "Backwards", 1),
            // Data.Monoid
            ("Endo", "Endo", 1),
            // System.Exit
            ("ExitSuccess", "ExitCode", 0),
            ("ExitFailure", "ExitCode", 1),
            // Control.Exception
            ("SomeException", "SomeException", 1),
            // System.IO
            ("ReadMode", "IOMode", 0),
            ("WriteMode", "IOMode", 0),
            ("AppendMode", "IOMode", 0),
            ("ReadWriteMode", "IOMode", 0),
            ("NoBuffering", "BufferMode", 0),
            ("LineBuffering", "BufferMode", 0),
            ("BlockBuffering", "BufferMode", 1), // BlockBuffering (Maybe Int)
            // System.Directory
            ("XdgData", "XdgDirectory", 0),
            ("XdgConfig", "XdgDirectory", 0),
            ("XdgCache", "XdgDirectory", 0),
            // System.Process
            ("CreatePipe", "StdStream", 0),
            ("Inherit", "StdStream", 0),
            ("UseHandle", "StdStream", 1),
            ("NoStream", "StdStream", 0),
            // Data.Typeable
            ("TypeRep", "TypeRep", 1),
            // GHC.Generics
            ("All", "All", 1),
            ("Any", "Any", 1),
            // GHC.Generics representation constructors are at fixed DefIds 12410-12415 only
            // (NOT in this sequential array — dual registration causes DefId collision)
            // Note: X11/System.Posix stub constructors are now in define_stubs()
        ];

        for (con_name, _type_name, arity) in builtin_cons {
            let sym = Symbol::intern(con_name);
            let def_id = self.fresh_def_id();
            self.define_constructor(def_id, sym, Span::default(), *arity);
            self.bind_constructor(sym, def_id);
        }

        // Define builtin functions (starting at DefId 18)
        let builtin_funcs = [
            // Arithmetic operators
            "+",
            "-",
            "*",
            "/",
            "div",
            "mod",
            "^",
            "^^",
            "**",
            // Comparison operators
            "==",
            "/=",
            "<",
            "<=",
            ">",
            ">=",
            // Boolean operators
            "&&",
            "||",
            // List operators
            ":",
            "++",
            "!!",
            "\\\\", // List difference
            // Function composition
            ".",
            "$",
            // Monadic operators
            ">>=",
            ">>",
            "=<<",
            // Applicative/Functor operators
            "<*>",
            "<$>",
            "<$",
            "*>",
            "<*",
            "fmap",
            // Alternative operator
            "<|>",
            "empty",
            // Semigroup/Monoid operators
            "<>",
            "mempty",
            "mappend",
            "mconcat",
            // Monadic operations
            "return",
            "pure",
            "join",
            "liftM",
            "liftM2",
            "ap",
            "mapM",
            "mapM_",
            "forM",
            "forM_",
            "sequence",
            "sequence_",
            "when",
            "unless",
            "void",
            "liftIO",
            // Reader/State monad operations
            "ask",
            "asks",
            "local",
            "reader",
            "get",
            "gets",
            "put",
            "modify",
            "modify'",
            "state",
            "runReader",
            "runReaderT",
            "runState",
            "runStateT",
            "evalState",
            "evalStateT",
            "execState",
            "execStateT",
            "lift",
            // System.IO.Unsafe and Debug.Trace
            "unsafePerformIO",
            "unsafeDupablePerformIO",
            "trace",
            "traceIO",
            // Exception handling
            "catch",
            "try",
            "tryIOError",
            "catchIOError",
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
            // IO operations
            "hPutStr",
            "hPutStrLn",
            "hPrint",
            "hGetLine",
            "hGetContents",
            "hClose",
            "openFile",
            "withFile",
            "stdin",
            "stdout",
            "stderr",
            "hFlush",
            "hIsEOF",
            "isEOF",
            "getContents",
            "interact",
            "appendFile",
            // List operations
            "map",
            "filter",
            "foldr",
            "foldl",
            "foldl'",
            "concatMap",
            "head",
            "tail",
            "last",
            "init",
            "length",
            "null",
            "reverse",
            "take",
            "drop",
            "sum",
            "product",
            "maximum",
            "minimum",
            "zip",
            "zipWith",
            "zip3",
            "zipWith3",
            "unzip",
            "unzip3",
            "lines",
            "unlines",
            "words",
            "unwords",
            "concat",
            "intercalate",
            "intersperse",
            "transpose",
            "subsequences",
            "permutations",
            "scanl",
            "scanl'",
            "scanr",
            "iterate",
            "repeat",
            "replicate",
            "cycle",
            "splitAt",
            "span",
            "break",
            "takeWhile",
            "dropWhile",
            "group",
            "inits",
            "tails",
            "isPrefixOf",
            "isSuffixOf",
            "isInfixOf",
            "elem",
            "notElem",
            "lookup",
            "find",
            "partition",
            "nub",
            "delete",
            "union",
            "intersect",
            "sort",
            "sortBy",
            "sortOn",
            "insert",
            "genericLength",
            "genericTake",
            "genericDrop",
            "genericSplitAt",
            "genericIndex",
            "genericReplicate",
            // Prelude functions
            "id",
            "const",
            "flip",
            "error",
            "undefined",
            "seq",
            "until",
            "asTypeOf",
            // Numeric operations
            "fromInteger",
            "fromRational",
            "negate",
            "abs",
            "signum",
            "sqrt",
            "exp",
            "log",
            "sin",
            "cos",
            "tan",
            // Comparison
            "compare",
            "min",
            "max",
            // Show
            "show",
            // Boolean
            "not",
            "otherwise",
            // Maybe
            "maybe",
            "fromMaybe",
            // Either
            "either",
            // IO
            "print",
            "putStrLn",
            "putStr",
            "getLine",
            "readLn",
            "readFile",
            "writeFile",
            // Guard helper
            "guard",
            // Tuple functions
            "fst",
            "snd",
            "curry",
            "uncurry",
            "swap",
            // Character functions registered at fixed DefIds below (10200+)
            // Enum functions
            "succ",
            "pred",
            // toEnum/fromEnum registered at fixed DefIds below (12100+)
            "enumFrom",
            "enumFromThen",
            "enumFromTo",
            "enumFromThenTo",
            // minBound/maxBound registered at fixed DefIds below (12100+)
            // Read functions
            "read",
            "reads",
            "readMaybe",
            "readEither",
            // Numeric conversion
            "toInteger",
            "toRational",
            "realToFrac",
            "fromIntegral",
            "truncate",
            "round",
            "ceiling",
            "floor",
            "even",
            "odd",
            "gcd",
            "lcm",
            "quot",
            "rem",
            "quotRem",
            "divMod",
            "recip",
            // System operations
            "getArgs",
            "getProgName",
            "getEnv",
            "lookupEnv",
            "exitSuccess",
            "exitFailure",
            "exitWith",
            "doesFileExist",
            "doesDirectoryExist",
            "getDirectoryContents",
            "getCurrentDirectory",
            "setCurrentDirectory",
            "createDirectory",
            "removeFile",
            "removeDirectory",
            "renameFile",
            "copyFile",
            "takeFileName",
            "takeDirectory",
            "takeExtension",
            "dropExtension",
            "replaceExtension",
            "splitPath",
            "joinPath",
            "</>",
            // NonEmpty constructor used as infix operator
            ":|",
            // Concurrency
            "forkIO",
            "killThread",
            "threadDelay",
            "newMVar",
            "newEmptyMVar",
            "takeMVar",
            "putMVar",
            "readMVar",
            "modifyMVar",
            "modifyMVar_",
            "withMVar",
            "swapMVar",
            "tryTakeMVar",
            "tryPutMVar",
            "forkOS",
            "newChan",
            "readChan",
            "writeChan",
            "newIORef",
            "readIORef",
            "writeIORef",
            "modifyIORef",
            "modifyIORef'",
            "atomicModifyIORef",
            "atomicModifyIORef'",
            // Control flow
            "forever",
            "replicateM",
            "replicateM_",
            "filterM",
            "foldM",
            "foldM_",
            "zipWithM",
            "zipWithM_",
            "mapAndUnzipM",
            "whenJust",
            "whenM",
            "unlessM",
            // Data.Function
            "on",
            "fix",
            // Data.Maybe (additional)
            "isJust",
            "isNothing",
            "listToMaybe",
            "maybeToList",
            "catMaybes",
            "mapMaybe",
            // Data.Either (additional)
            "isLeft",
            "isRight",
            "lefts",
            "rights",
            "partitionEithers",
            // Control.Applicative
            "optional",
            "some",
            "many",
            // Data.Foldable
            "fold",
            "foldMap",
            "toList",
            "any",
            "all",
            "and",
            "or",
            "asum",
            "msum",
            // Data.Traversable — registered via fixed DefIds 12000-12005 below
            // Common type constructors used as functions
            "Just",
            "Nothing",
            "Left",
            "Right",
            // Monad fail
            "fail",
            // Control.Applicative.Backwards
            "forwards",
            // Data.Monoid
            "appEndo",
            "getAny",
            "getAll",
            // Control.Arrow
            "first",
            "second",
            "***",
            "&&&",
            "arr",
            "returnA",
            "<<<",
            ">>>",
            // Data.Bits
            ".|.",
            ".&.",
            "xor",
            "complement",
            "shiftL",
            "shiftR",
            "rotateL",
            "rotateR",
            "bit",
            "setBit",
            "clearBit",
            "complementBit",
            "testBit",
            "popCount",
            "zeroBits",
            // Data.Typeable
            "cast",
            "typeOf",
            "typeRep",
            // System.Directory
            "getAppUserDataDirectory",
            "getXdgDirectory",
            "createDirectoryIfMissing",
            "listDirectory",
            "getModificationTime",
            "getPermissions",
            "executable",
            "canonicalizePath",
            // System.FilePath
            "splitExtension",
            "splitDirectories",
            // System.Process
            "createProcess_",
            "waitForProcess",
            "proc",
            // System.Exit
            "exitSuccess",
            "exitFailure",
            "exitWith",
            // Data.Version
            "showVersion",
            "version",
            // System.Info
            "compilerName",
            "compilerVersion",
            "arch",
            "os",
            // Data.Ratio
            "%",
            "numerator",
            "denominator",
            // Data.Function (additional)
            "$!",
            // Control.Exception
            "fromException",
            "toException",
            "displayException",
            "userError",
            "ioError",
            // ---- Phase 1 new PrimOps ----
            // Scans
            "scanl1",
            "scanr1",
            // Integral
            "subtract",
            // Data.List "By" variants
            "nubBy",
            "groupBy",
            "deleteBy",
            "deleteFirstsBy",
            "unionBy",
            "intersectBy",
            "stripPrefix",
            // Accumulating maps
            "mapAccumL",
            "mapAccumR",
            "unfoldr",
            // Data.Char
            "toTitle",
            "isLatin1",
            "isAsciiLower",
            "isAsciiUpper",
            "isOctDigit",
            "isSeparator",
            // Show helpers
            "showString",
            "showChar",
            "showParen",
            // IO
            "getChar",
            // Data.Function
            "&",
            // Container PrimOps: Data.Map
            "Data.Map.empty",
            "Data.Map.singleton",
            "Data.Map.null",
            "Data.Map.size",
            "Data.Map.member",
            "Data.Map.notMember",
            "Data.Map.lookup",
            "Data.Map.findWithDefault",
            "Data.Map.!",
            "Data.Map.insert",
            "Data.Map.insertWith",
            "Data.Map.delete",
            "Data.Map.adjust",
            "Data.Map.update",
            "Data.Map.alter",
            "Data.Map.union",
            "Data.Map.unionWith",
            "Data.Map.unionWithKey",
            "Data.Map.unions",
            "Data.Map.intersection",
            "Data.Map.intersectionWith",
            "Data.Map.difference",
            "Data.Map.differenceWith",
            "Data.Map.map",
            "Data.Map.mapWithKey",
            "Data.Map.mapKeys",
            "Data.Map.filter",
            "Data.Map.filterWithKey",
            "Data.Map.foldr",
            "Data.Map.foldl",
            "Data.Map.foldrWithKey",
            "Data.Map.foldlWithKey",
            "Data.Map.keys",
            "Data.Map.elems",
            "Data.Map.assocs",
            "Data.Map.toList",
            "Data.Map.toAscList",
            "Data.Map.toDescList",
            "Data.Map.fromList",
            "Data.Map.fromListWith",
            "Data.Map.keysSet",
            "Data.Map.isSubmapOf",
            // Container PrimOps: Data.Set
            "Data.Set.empty",
            "Data.Set.singleton",
            "Data.Set.null",
            "Data.Set.size",
            "Data.Set.member",
            "Data.Set.notMember",
            "Data.Set.insert",
            "Data.Set.delete",
            "Data.Set.union",
            "Data.Set.unions",
            "Data.Set.intersection",
            "Data.Set.difference",
            "Data.Set.isSubsetOf",
            "Data.Set.isProperSubsetOf",
            "Data.Set.map",
            "Data.Set.filter",
            "Data.Set.partition",
            "Data.Set.foldr",
            "Data.Set.foldl",
            "Data.Set.toList",
            "Data.Set.toAscList",
            "Data.Set.toDescList",
            "Data.Set.fromList",
            "Data.Set.elems",
            "Data.Set.findMin",
            "Data.Set.findMax",
            "Data.Set.lookupMin",
            "Data.Set.lookupMax",
            "Data.Set.deleteMin",
            "Data.Set.deleteMax",
            // Container PrimOps: Data.IntMap
            "Data.IntMap.empty",
            "Data.IntMap.singleton",
            "Data.IntMap.null",
            "Data.IntMap.size",
            "Data.IntMap.member",
            "Data.IntMap.lookup",
            "Data.IntMap.findWithDefault",
            "Data.IntMap.insert",
            "Data.IntMap.insertWith",
            "Data.IntMap.delete",
            "Data.IntMap.adjust",
            "Data.IntMap.union",
            "Data.IntMap.unionWith",
            "Data.IntMap.intersection",
            "Data.IntMap.difference",
            "Data.IntMap.map",
            "Data.IntMap.mapWithKey",
            "Data.IntMap.filter",
            "Data.IntMap.foldr",
            "Data.IntMap.foldlWithKey",
            "Data.IntMap.keys",
            "Data.IntMap.elems",
            "Data.IntMap.toList",
            "Data.IntMap.toAscList",
            "Data.IntMap.fromList",
            // Container PrimOps: Data.IntSet
            "Data.IntSet.empty",
            "Data.IntSet.singleton",
            "Data.IntSet.null",
            "Data.IntSet.size",
            "Data.IntSet.member",
            "Data.IntSet.insert",
            "Data.IntSet.delete",
            "Data.IntSet.union",
            "Data.IntSet.intersection",
            "Data.IntSet.difference",
            "Data.IntSet.isSubsetOf",
            "Data.IntSet.filter",
            "Data.IntSet.foldr",
            "Data.IntSet.toList",
            "Data.IntSet.fromList",
            // Container PrimOps: Data.Sequence — registered via fixed DefIds 12300-12322 below
            // Container PrimOps: Data.Text (packed UTF-8)
            "Data.Text.empty",
            "Data.Text.singleton",
            "Data.Text.pack",
            "Data.Text.unpack",
            "Data.Text.null",
            "Data.Text.length",
            "Data.Text.head",
            "Data.Text.last",
            "Data.Text.tail",
            "Data.Text.init",
            "Data.Text.append",
            "Data.Text.<>",
            "Data.Text.reverse",
            "Data.Text.take",
            "Data.Text.takeEnd",
            "Data.Text.drop",
            "Data.Text.dropEnd",
            "Data.Text.isPrefixOf",
            "Data.Text.isSuffixOf",
            "Data.Text.isInfixOf",
            "Data.Text.toLower",
            "Data.Text.toUpper",
            "Data.Text.toCaseFold",
            "Data.Text.toTitle",
            "Data.Text.map",
            "Data.Text.eq",
            "Data.Text.==",
            "Data.Text.compare",
            // Additional Data.Text operations
            "Data.Text.filter",
            "Data.Text.foldl'",
            "Data.Text.concat",
            "Data.Text.intercalate",
            "Data.Text.strip",
            "Data.Text.words",
            "Data.Text.lines",
            "Data.Text.splitOn",
            "Data.Text.replace",
            // Predicate/scan/build functions whose codegen (bhc_text_*) and RTS
            // ids are already wired; only the builtin registration was missing,
            // so an aliased use (`T.any`, `T.takeWhile`, …) fell through to a
            // stub. Needed by pandoc's HTML writer.
            "Data.Text.any",
            "Data.Text.all",
            "Data.Text.takeWhile",
            "Data.Text.uncons",
            "Data.Text.unsnoc",
            "Data.Text.span",
            "Data.Text.break",
            "Data.Text.unwords",
            "Data.Text.unlines",
            "Data.Text.stripSuffix",
            // Data.Text.Encoding
            "Data.Text.Encoding.encodeUtf8",
            "Data.Text.Encoding.decodeUtf8",
            // Container PrimOps: Data.ByteString (packed bytes)
            "Data.ByteString.empty",
            "Data.ByteString.singleton",
            "Data.ByteString.pack",
            "Data.ByteString.unpack",
            "Data.ByteString.null",
            "Data.ByteString.length",
            "Data.ByteString.head",
            "Data.ByteString.last",
            "Data.ByteString.tail",
            "Data.ByteString.init",
            "Data.ByteString.append",
            "Data.ByteString.cons",
            "Data.ByteString.snoc",
            "Data.ByteString.take",
            "Data.ByteString.drop",
            "Data.ByteString.reverse",
            "Data.ByteString.elem",
            "Data.ByteString.index",
            "Data.ByteString.eq",
            "Data.ByteString.compare",
            "Data.ByteString.isPrefixOf",
            "Data.ByteString.isSuffixOf",
            "Data.ByteString.readFile",
            "Data.ByteString.writeFile",
            "Data.ByteString.putStr",
            "Data.ByteString.putStrLn",
            // Container PrimOps: Data.Text.Lazy (chunked lazy text)
            "Data.Text.Lazy.empty",
            "Data.Text.Lazy.fromStrict",
            "Data.Text.Lazy.toStrict",
            "Data.Text.Lazy.pack",
            "Data.Text.Lazy.unpack",
            "Data.Text.Lazy.null",
            "Data.Text.Lazy.length",
            "Data.Text.Lazy.append",
            "Data.Text.Lazy.<>",
            "Data.Text.Lazy.fromChunks",
            "Data.Text.Lazy.toChunks",
            "Data.Text.Lazy.head",
            "Data.Text.Lazy.tail",
            "Data.Text.Lazy.take",
            "Data.Text.Lazy.drop",
            // Container PrimOps: Data.ByteString.Lazy (chunked lazy bytestring)
            "Data.ByteString.Lazy.empty",
            "Data.ByteString.Lazy.fromStrict",
            "Data.ByteString.Lazy.toStrict",
            "Data.ByteString.Lazy.fromChunks",
            "Data.ByteString.Lazy.toChunks",
            "Data.ByteString.Lazy.null",
            "Data.ByteString.Lazy.length",
            "Data.ByteString.Lazy.pack",
            "Data.ByteString.Lazy.append",
            "Data.ByteString.Lazy.<>",
            "Data.ByteString.Lazy.head",
            "Data.ByteString.Lazy.tail",
            "Data.ByteString.Lazy.take",
            "Data.ByteString.Lazy.drop",
            "Data.ByteString.Lazy.isPrefixOf",
            "Data.ByteString.Lazy.readFile",
            "Data.ByteString.Lazy.writeFile",
            "Data.ByteString.Lazy.filter",
            "Data.ByteString.Lazy.putStr",
            "Data.ByteString.Lazy.hPutStr",
            "Data.ByteString.Lazy.hGetContents",
            // Container PrimOps: Data.ByteString.Lazy.Char8
            "Data.ByteString.Lazy.Char8.unpack",
            "Data.ByteString.Lazy.Char8.lines",
            "Data.ByteString.Lazy.Char8.unlines",
            "Data.ByteString.Lazy.Char8.take",
            "Data.ByteString.Lazy.Char8.cons",
            "Data.ByteString.Lazy.Char8.dropWhile",
            // Data.Text.Lazy.Encoding PrimOps
            "Data.Text.Lazy.Encoding.encodeUtf8",
            "Data.Text.Lazy.Encoding.decodeUtf8",
            // ---- Phase 3: IO PrimOps (genuinely new) ----
            "hGetChar",
            "hPutChar",
            "hSetBuffering",
            "hSetNewlineMode",
            "hSetEncoding",
            "hSetBinaryMode",
            "hGetBuffering",
            "hSeek",
            "hTell",
            "hFileSize",
            "setEnv",
            // ---- Phase 4: Control.* PrimOps (genuinely new) ----
            "liftM3",
            "liftM4",
            "liftM5",
            "mzero",
            "mplus",
            "mfilter",
            ">=>",
            "<=<",
            "liftA",
            "liftA2",
            "liftA3",
            "myThreadId",
            "throwTo",
            // ---- Phase 5: Data.* PrimOps (genuinely new) ----
            "comparing",
            "clamp",
            "foldr'",
            "foldl1",
            "foldr1",
            "maximumBy",
            "minimumBy",
            "fromString",
            "shift",
            "rotate",
            "countLeadingZeros",
            "countTrailingZeros",
            "asProxyTypeOf",
            "absurd",
            "vacuous",
            // Arrow notation: `proc pat -> cmd` desugars to `arr (\pat -> ..)`
            // and `f -< e` stays an infix use of `-<`. APPEND-ONLY here — the
            // ops scheme assignment is index-sensitive, inserting mid-list
            // drifts every later builtin onto a neighbor's scheme.
            "arr",
            "-<",
            "-<<",
            // Template Haskell expression splices: `$(embedFile "f")` parses
            // as `$splice (embedFile "f")` — the placeholder scheme gives the
            // splice a fresh result type per use.
            "$splice",
            // `Floating`/`RealFloat` functions the Prelude exports that were
            // not bound at all. Typed by name in typeck's
            // `register_lowered_builtins`, so their position here is free.
            "asin",
            "acos",
            "atan",
            "sinh",
            "cosh",
            "tanh",
            "asinh",
            "acosh",
            "atanh",
            "atan2",
            "logBase",
            "isNaN",
            "isInfinite",
            "isIEEE",
            "isDenormalized",
            "isNegativeZero",
            "floatRadix",
            "floatDigits",
            "floatRange",
            "exponent",
            "significand",
            "scaleFloat",
            // `Data.Bits`' `isSigned` and `bitSizeMaybe`, likewise typed by
            // name and lowered by the operand's type in hir-to-core.
            "isSigned",
            "bitSizeMaybe",
            // `Semigroup`'s `sconcat` and `stimes`, which `Data.Semigroup`
            // re-exports: unbound, an instance defining `stimes` in terms of
            // itself (tagged's, primitive's) did not resolve. Lowered by type
            // in hir-to-core (`lower_sconcat_stimes`).
            "sconcat",
            "stimes",
            // `Data.Typeable`'s `gcast`s, lowered by the types at their
            // occurrence in hir-to-core (`lower_typeable_cast`).
            "gcast",
            "gcast1",
            "gcast2",
            // Strict ByteString handle input, typed by name likewise; bound
            // here so the closure IO model knows them as IO primitives.
            "Data.ByteString.hGetContents",
            "Data.ByteString.hGet",
            // Last, so the DefIds above keep their values.
            "Data.IntMap.!",
        ];

        for name in builtin_funcs {
            if bhc_types::is_library_transformer_name(name) {
                continue;
            }
            let sym = Symbol::intern(name);
            let def_id = self.fresh_def_id();
            self.define(def_id, sym, DefKind::Value, Span::default());
            self.bind_value(sym, def_id);
        }

        // Builtins that live in a module bhc otherwise stubs: bind the
        // module-qualified name to the builtin too, so `Debug.Trace.trace`
        // does not resolve through the bare name to a same-named definition
        // of the importing module (pandoc's `PandocMonad` class has a `trace`
        // method and calls `Debug.Trace.trace` in it).
        for (module, name) in [
            ("Debug.Trace", "trace"),
            ("Debug.Trace", "traceIO"),
            ("System.IO.Unsafe", "unsafePerformIO"),
            ("System.IO.Unsafe", "unsafeDupablePerformIO"),
        ] {
            if let Some(def_id) = self.lookup_value(Symbol::intern(name)) {
                self.bind_value(Symbol::intern(&format!("{module}.{name}")), def_id);
            }
        }

        // The builtins that desugarings refer to, under names no source can
        // spell, so a user definition of the same name cannot capture them
        // (see `builtin_ref`).
        for name in [
            "show",
            "pure",
            "trace",
            "compare",
            "fmap",
            "<*>",
            ">>=",
            "-",
            "seq",
            "concatMap",
        ] {
            if let Some(def_id) = self.lookup_value(Symbol::intern(name)) {
                self.bind_value(Symbol::intern(&format!("builtin${name}")), def_id);
            }
        }

        // Register monad transformer builtins at fixed DefIds (10000+).
        // These use explicit DefIds to avoid interfering with the sequential
        // allocation above. Must match bhc-typeck register_transformer_ops
        // and bhc-hir-to-core context.rs.
        let transformer_builtins: &[(usize, &str)] = &[
            // Identity (10000-10006)
            (10000, "Identity"),
            (10001, "runIdentity"),
            // MonadTrans / MonadIO (10010-10012)
            (10010, "lift"),
            (10011, "liftIO"),
            // ReaderT (10020-10031)
            (10020, "ReaderT"),
            (10021, "runReaderT"),
            (10029, "ask"),
            (10030, "asks"),
            (10031, "local"),
            // StateT (10040-10055)
            (10040, "StateT"),
            (10041, "runStateT"),
            (10049, "get"),
            (10050, "put"),
            (10051, "modify"),
            (10053, "gets"),
            (10054, "evalStateT"),
            (10055, "execStateT"),
            // ExceptT (10060-10075)
            (10060, "ExceptT"),
            (10061, "runExceptT"),
            (10062, "throwE"),
            (10063, "catchE"),
            // MonadError standard names (mtl-style aliases)
            (10071, "throwError"),
            (10072, "catchError"),
            // WriterT (10080-10095)
            (10080, "WriterT"),
            (10081, "runWriterT"),
            (10082, "tell"),
            (10083, "execWriterT"),
            (10091, "runWriter"),
            (10092, "execWriter"),
        ];

        for &(id, name) in transformer_builtins {
            // Under the closure IO model these come from the transformers
            // library (spec/BHC-BRIEF-0005).
            if bhc_types::io_closure_mode() {
                break;
            }
            let sym = Symbol::intern(name);
            let def_id = DefId::new(id);
            self.define(def_id, sym, DefKind::Value, Span::default());
            self.bind_value(sym, def_id);
        }

        // Register type-specialized show functions at fixed DefIds (10100+).
        // Must match bhc-typeck builtins.rs register_primitive_ops.
        let show_builtins: &[(usize, &str)] = &[
            (10100, "showInt"),
            (10101, "showDouble"),
            (10102, "showFloat"),
            (10103, "showBool"),
            (10104, "showChar"),
            (10105, "showString"),
            (10106, "showList"),
            (10107, "showMaybe"),
            (10108, "showEither"),
            (10109, "showTuple2"),
            (10110, "showUnit"),
        ];

        for &(id, name) in show_builtins {
            let sym = Symbol::intern(name);
            let def_id = DefId::new(id);
            self.define(def_id, sym, DefKind::Value, Span::default());
            self.bind_value(sym, def_id);
        }

        // Register character functions at fixed DefIds (10200+).
        // Must match bhc-typeck builtins.rs register_primitive_ops.
        let char_builtins: &[(usize, &str)] = &[
            (10200, "ord"),
            (10201, "chr"),
            (10202, "isAlpha"),
            (10203, "isAlphaNum"),
            (10204, "isAscii"),
            (10205, "isControl"),
            (10206, "isDigit"),
            (10207, "isHexDigit"),
            (10208, "isLetter"),
            (10209, "isLower"),
            (10210, "isNumber"),
            (10211, "isPrint"),
            (10212, "isPunctuation"),
            (10213, "isSpace"),
            (10214, "isSymbol"),
            (10215, "isUpper"),
            (10216, "toLower"),
            (10217, "toUpper"),
            (10218, "digitToInt"),
            (10219, "intToDigit"),
        ];

        for &(id, name) in char_builtins {
            let sym = Symbol::intern(name);
            let def_id = DefId::new(id);
            self.define(def_id, sym, DefKind::Value, Span::default());
            self.bind_value(sym, def_id);
        }

        // Register Data.Text.IO functions at fixed DefIds (10300+).
        // Must match bhc-typeck builtins.rs register_primitive_ops.
        let text_io_builtins: &[(usize, &str)] = &[
            (10300, "Data.Text.IO.readFile"),
            (10301, "Data.Text.IO.writeFile"),
            (10302, "Data.Text.IO.appendFile"),
            (10303, "Data.Text.IO.hGetContents"),
            (10304, "Data.Text.IO.hGetLine"),
            (10305, "Data.Text.IO.hPutStr"),
            (10306, "Data.Text.IO.hPutStrLn"),
            (10307, "Data.Text.IO.putStr"),
            (10308, "Data.Text.IO.putStrLn"),
            (10309, "Data.Text.IO.getLine"),
            (10310, "Data.Text.IO.getContents"),
        ];

        for &(id, name) in text_io_builtins {
            let sym = Symbol::intern(name);
            let def_id = DefId::new(id);
            self.define(def_id, sym, DefKind::Value, Span::default());
            self.bind_value(sym, def_id);
        }

        // Numeric operations at fixed DefIds 10500-10507
        let numeric_builtins: &[(usize, &str)] = &[
            (10500, "even"),
            (10501, "odd"),
            (10502, "gcd"),
            (10503, "lcm"),
            (10504, "quot"),
            (10505, "rem"),
            (10506, "quotRem"),
            (10507, "divMod"),
        ];

        for &(id, name) in numeric_builtins {
            let sym = Symbol::intern(name);
            let def_id = DefId::new(id);
            self.define(def_id, sym, DefKind::Value, Span::default());
            self.bind_value(sym, def_id);
        }

        // data-default's `def` at fixed DefId 10350 (kept in sync with
        // bhc-typeck's registration). A result-type-determined value method
        // (`def :: Default a => a`) dispatched like `mempty`; a fixed id keeps
        // its scheme aligned across crates without depending on the sequential
        // builtin-array positions.
        {
            let sym = Symbol::intern("def");
            let def_id = DefId::new(10350);
            self.define(def_id, sym, DefKind::Value, Span::default());
            self.bind_value(sym, def_id);
        }

        // `pi` at fixed DefId 10351 (kept in sync with bhc-typeck and
        // bhc-hir-to-core, which lowers it to a `Double` literal).
        {
            let sym = Symbol::intern("pi");
            let def_id = DefId::new(10351);
            self.define(def_id, sym, DefKind::Value, Span::default());
            self.bind_value(sym, def_id);
        }

        // IORef operations at fixed DefIds 10400-10404
        let ioref_builtins: &[(usize, &str)] = &[
            (10400, "newIORef"),
            (10401, "readIORef"),
            (10402, "writeIORef"),
            (10403, "modifyIORef"),
            (10404, "modifyIORef'"),
        ];

        for &(id, name) in ioref_builtins {
            let sym = Symbol::intern(name);
            let def_id = DefId::new(id);
            self.define(def_id, sym, DefKind::Value, Span::default());
            self.bind_value(sym, def_id);
        }

        // Data.Maybe / Data.Either / guard at fixed DefIds 10600-10622
        // These override the sequential array registrations to fix DefId alignment.
        let maybe_either_builtins: &[(usize, &str)] = &[
            (10600, "fromLeft"),
            (10601, "fromRight"),
            (10610, "fromMaybe"),
            (10611, "maybe"),
            (10612, "listToMaybe"),
            (10613, "maybeToList"),
            (10614, "catMaybes"),
            (10615, "mapMaybe"),
            (10616, "either"),
            (10617, "isLeft"),
            (10618, "isRight"),
            (10619, "lefts"),
            (10620, "rights"),
            (10621, "partitionEithers"),
            (10622, "guard"),
        ];

        for &(id, name) in maybe_either_builtins {
            let sym = Symbol::intern(name);
            let def_id = DefId::new(id);
            self.define(def_id, sym, DefKind::Value, Span::default());
            self.bind_value(sym, def_id);
        }

        // Data.List completions at fixed DefIds 10700-10706
        let list_completions_builtins: &[(usize, &str)] = &[
            (10700, "scanr"),
            (10701, "scanl1"),
            (10702, "scanr1"),
            (10703, "unfoldr"),
            (10704, "intersect"),
            (10705, "zip3"),
            (10706, "zipWith3"),
        ];

        for &(id, name) in list_completions_builtins {
            let sym = Symbol::intern(name);
            let def_id = DefId::new(id);
            self.define(def_id, sym, DefKind::Value, Span::default());
            self.bind_value(sym, def_id);
        }

        // E.16: List operations and Foldable basics at fixed DefIds 10800-10809
        let e16_builtins: &[(usize, &str)] = &[
            (10800, "elemIndex"),
            (10801, "findIndex"),
            (10802, "isPrefixOf"),
            (10803, "isSuffixOf"),
            (10804, "isInfixOf"),
            (10805, "tails"),
            (10806, "inits"),
            (10807, "maximumBy"),
            (10808, "minimumBy"),
            (10809, "foldMap"),
        ];

        for &(id, name) in e16_builtins {
            let sym = Symbol::intern(name);
            let def_id = DefId::new(id);
            self.define(def_id, sym, DefKind::Value, Span::default());
            self.bind_value(sym, def_id);
        }

        // E.17: Ordering ADT - compare at fixed DefId
        let e17_builtins: &[(usize, &str)] = &[(10900, "compare")];

        for &(id, name) in e17_builtins {
            let sym = Symbol::intern(name);
            let def_id = DefId::new(id);
            self.define(def_id, sym, DefKind::Value, Span::default());
            self.bind_value(sym, def_id);
        }

        // E.18: Monadic combinators at fixed DefIds
        let e18_builtins: &[(usize, &str)] = &[
            (11000, "filterM"),
            (11001, "foldM"),
            (11002, "foldM_"),
            (11003, "replicateM"),
            (11004, "replicateM_"),
            (11005, "zipWithM"),
            (11006, "zipWithM_"),
        ];

        for &(id, name) in e18_builtins {
            let sym = Symbol::intern(name);
            let def_id = DefId::new(id);
            self.define(def_id, sym, DefKind::Value, Span::default());
            self.bind_value(sym, def_id);
        }

        // E.19: System.FilePath + System.Directory at fixed DefIds
        let e19_builtins: &[(usize, &str)] = &[
            (11100, "takeFileName"),
            (11101, "takeDirectory"),
            (11102, "takeExtension"),
            (11103, "dropExtension"),
            (11104, "takeBaseName"),
            (11105, "replaceExtension"),
            (11106, "isAbsolute"),
            (11107, "isRelative"),
            (11108, "hasExtension"),
            (11109, "splitExtension"),
            (11110, "setCurrentDirectory"),
            (11111, "removeDirectory"),
            (11112, "renameFile"),
            (11113, "copyFile"),
            (11114, "listDirectory"),
            (11115, "</>"),
        ];

        for &(id, name) in e19_builtins {
            let sym = Symbol::intern(name);
            let def_id = DefId::new(id);
            self.define(def_id, sym, DefKind::Value, Span::default());
            self.bind_value(sym, def_id);
        }

        // E.20: Data.Text at fixed DefIds (fixes sequential array misalignment)
        let e20_text_builtins: &[(usize, &str)] = &[
            (11200, "Data.Text.empty"),
            (11201, "Data.Text.singleton"),
            (11202, "Data.Text.pack"),
            (11203, "Data.Text.unpack"),
            (11204, "Data.Text.null"),
            (11205, "Data.Text.length"),
            (11206, "Data.Text.head"),
            (11207, "Data.Text.last"),
            (11208, "Data.Text.tail"),
            (11209, "Data.Text.init"),
            (11210, "Data.Text.append"),
            (11211, "Data.Text.<>"),
            (11212, "Data.Text.reverse"),
            (11213, "Data.Text.take"),
            (11214, "Data.Text.takeEnd"),
            (11215, "Data.Text.drop"),
            (11216, "Data.Text.dropEnd"),
            (11217, "Data.Text.isPrefixOf"),
            (11218, "Data.Text.isSuffixOf"),
            (11219, "Data.Text.isInfixOf"),
            (11220, "Data.Text.toLower"),
            (11221, "Data.Text.toUpper"),
            (11222, "Data.Text.toCaseFold"),
            (11223, "Data.Text.toTitle"),
            (11224, "Data.Text.map"),
            (11225, "Data.Text.eq"),
            (11226, "Data.Text.=="),
            (11227, "Data.Text.compare"),
            (11228, "Data.Text.filter"),
            (11229, "Data.Text.foldl'"),
            (11230, "Data.Text.concat"),
            (11231, "Data.Text.intercalate"),
            (11232, "Data.Text.strip"),
            (11233, "Data.Text.words"),
            (11234, "Data.Text.lines"),
            (11235, "Data.Text.splitOn"),
            (11236, "Data.Text.replace"),
            (11237, "Data.Text.split"),
            // Data.Text.Encoding
            (11238, "Data.Text.Encoding.encodeUtf8"),
            (11239, "Data.Text.Encoding.decodeUtf8"),
            // Predicate/scan/build primops (codegen + RTS already wired; see the
            // name list above). DefId block 11240-11249 (full).
            (11240, "Data.Text.any"),
            (11241, "Data.Text.all"),
            (11242, "Data.Text.takeWhile"),
            (11243, "Data.Text.uncons"),
            (11244, "Data.Text.span"),
            (11245, "Data.Text.break"),
            (11246, "Data.Text.unwords"),
            (11247, "Data.Text.unlines"),
            (11248, "Data.Text.stripSuffix"),
            (11249, "Data.Text.unsnoc"),
        ];

        for &(id, name) in e20_text_builtins {
            let sym = Symbol::intern(name);
            let def_id = DefId::new(id);
            self.define(def_id, sym, DefKind::Value, Span::default());
            self.bind_value(sym, def_id);
        }

        // E.20: Data.ByteString at fixed DefIds (fixes sequential array misalignment)
        let e20_bs_builtins: &[(usize, &str)] = &[
            (11250, "Data.ByteString.empty"),
            (11251, "Data.ByteString.singleton"),
            (11252, "Data.ByteString.pack"),
            (11253, "Data.ByteString.unpack"),
            (11254, "Data.ByteString.null"),
            (11255, "Data.ByteString.length"),
            (11256, "Data.ByteString.head"),
            (11257, "Data.ByteString.last"),
            (11258, "Data.ByteString.tail"),
            (11259, "Data.ByteString.init"),
            (11260, "Data.ByteString.append"),
            (11261, "Data.ByteString.cons"),
            (11262, "Data.ByteString.snoc"),
            (11263, "Data.ByteString.take"),
            (11264, "Data.ByteString.drop"),
            (11265, "Data.ByteString.reverse"),
            (11266, "Data.ByteString.elem"),
            (11267, "Data.ByteString.index"),
            (11268, "Data.ByteString.eq"),
            (11269, "Data.ByteString.compare"),
            (11270, "Data.ByteString.isPrefixOf"),
            (11271, "Data.ByteString.isSuffixOf"),
            (11272, "Data.ByteString.readFile"),
            (11273, "Data.ByteString.writeFile"),
            (11274, "Data.ByteString.putStr"),
            (11275, "Data.ByteString.putStrLn"),
        ];

        for &(id, name) in e20_bs_builtins {
            let sym = Symbol::intern(name);
            let def_id = DefId::new(id);
            self.define(def_id, sym, DefKind::Value, Span::default());
            self.bind_value(sym, def_id);
        }

        // E.25: String type class methods at fixed DefIds
        let e25_string_builtins: &[(usize, &str)] =
            &[(11300, "fromString"), (11301, "read"), (11302, "readMaybe")];

        for &(id, name) in e25_string_builtins {
            let sym = Symbol::intern(name);
            let def_id = DefId::new(id);
            self.define(def_id, sym, DefKind::Value, Span::default());
            self.bind_value(sym, def_id);
        }

        // E.64: OverloadedLists — fromList at fixed DefId
        {
            let sym = Symbol::intern("fromList");
            let def_id = DefId::new(11310);
            self.define(def_id, sym, DefKind::Value, Span::default());
            self.bind_value(sym, def_id);
        }

        // E.26: List *By variants, sortOn, stripPrefix, insert, mapAccumL/R
        let e26_list_builtins: &[(usize, &str)] = &[
            (11400, "sortOn"),
            (11401, "nubBy"),
            (11402, "groupBy"),
            (11403, "deleteBy"),
            (12416, "deleteFirstsBy"),
            (11404, "unionBy"),
            (11405, "intersectBy"),
            (11406, "stripPrefix"),
            (11407, "insert"),
            (11408, "mapAccumL"),
            (11409, "mapAccumR"),
        ];

        for &(id, name) in e26_list_builtins {
            let sym = Symbol::intern(name);
            let def_id = DefId::new(id);
            self.define(def_id, sym, DefKind::Value, Span::default());
            self.bind_value(sym, def_id);
        }

        // E.27: Data.Function / Data.Tuple builtins
        let e27_builtins: &[(usize, &str)] = &[
            (11500, "succ"),
            (11501, "pred"),
            (11502, "&"),
            (11503, "swap"),
            (11504, "curry"),
            (11505, "uncurry"),
        ];

        for &(id, name) in e27_builtins {
            let sym = Symbol::intern(name);
            let def_id = DefId::new(id);
            self.define(def_id, sym, DefKind::Value, Span::default());
            self.bind_value(sym, def_id);
        }

        // E.28: Arithmetic, enum, folds, higher-order, IO input
        let e28_builtins: &[(usize, &str)] = &[
            (11600, "min"),
            (11601, "max"),
            (11602, "subtract"),
            (11603, "enumFrom"),
            (11604, "enumFromThen"),
            (11605, "enumFromThenTo"),
            (11606, "foldl1"),
            (11607, "foldr1"),
            (11608, "comparing"),
            (11609, "until"),
            (11610, "getChar"),
            (11611, "isEOF"),
            (11612, "getContents"),
            (11613, "interact"),
        ];

        for &(id, name) in e28_builtins {
            let sym = Symbol::intern(name);
            let def_id = DefId::new(id);
            self.define(def_id, sym, DefKind::Value, Span::default());
            self.bind_value(sym, def_id);
        }

        // E.29: Map.mapMaybe
        let e29_builtins: &[(usize, &str)] = &[
            (11700, "Data.Map.mapMaybe"),
            (11701, "Data.Map.mapMaybeWithKey"),
        ];
        for &(id, name) in e29_builtins {
            let sym = Symbol::intern(name);
            let def_id = DefId::new(id);
            self.define(def_id, sym, DefKind::Value, Span::default());
            self.bind_value(sym, def_id);
        }

        // E.43: Word types at fixed DefIds 11800-11809
        // Types are registered at fixed DefIds to avoid sequential array misalignment.
        let word_types: &[(usize, &str)] = &[
            (11800, "Word"),
            (11801, "Word8"),
            (11802, "Word16"),
            (11803, "Word32"),
            (11804, "Word64"),
        ];
        for &(id, name) in word_types {
            let sym = Symbol::intern(name);
            let def_id = DefId::new(id);
            self.define(def_id, sym, DefKind::Type, Span::default());
            self.bind_type(sym, def_id);
        }
        // Qualified names for Data.Word module
        let word_qualified: &[(usize, &str)] = &[
            (11805, "Data.Word.Word"),
            (11806, "Data.Word.Word8"),
            (11807, "Data.Word.Word16"),
            (11808, "Data.Word.Word32"),
            (11809, "Data.Word.Word64"),
        ];
        for &(id, name) in word_qualified {
            let sym = Symbol::intern(name);
            let def_id = DefId::new(id);
            self.define(def_id, sym, DefKind::Value, Span::default());
            self.bind_value(sym, def_id);
        }

        // E.45: Integer type (arbitrary precision)
        {
            let def_id = DefId::new(11900);
            let sym = Symbol::intern("Integer");
            self.define(def_id, sym, DefKind::Type, Span::default());
            self.bind_type(sym, def_id);
        }

        // E.45: Integer RTS functions (fixed DefIds 11901-11920)
        let integer_fns: &[(usize, &str)] = &[
            (11901, "bhc_integer_from_i64"),
            (11902, "bhc_integer_from_str"),
            (11903, "bhc_integer_to_i64"),
            (11904, "bhc_integer_add"),
            (11905, "bhc_integer_sub"),
            (11906, "bhc_integer_mul"),
            (11907, "bhc_integer_div"),
            (11908, "bhc_integer_mod"),
            (11909, "bhc_integer_negate"),
            (11910, "bhc_integer_abs"),
            (11911, "bhc_integer_signum"),
            (11912, "bhc_integer_gcd"),
            (11913, "bhc_integer_eq"),
            (11914, "bhc_integer_lt"),
            (11915, "bhc_integer_le"),
            (11916, "bhc_integer_gt"),
            (11917, "bhc_integer_ge"),
            (11918, "bhc_integer_compare"),
            (11919, "bhc_integer_show"),
        ];
        for &(id, name) in integer_fns {
            let sym = Symbol::intern(name);
            let def_id = DefId::new(id);
            self.define(def_id, sym, DefKind::Value, Span::default());
            self.bind_value(sym, def_id);
        }

        // E.53: Data.Traversable (fixed DefIds 12000-12005)
        let traversable_fns = [
            (12000, "traverse"),
            (12001, "traverse_"),
            (12002, "for"),
            (12003, "for_"),
            (12004, "sequenceA"),
            (12005, "sequenceA_"),
        ];
        for &(id, name) in &traversable_fns {
            let sym = Symbol::intern(name);
            let def_id = DefId::new(id);
            self.define(def_id, sym, DefKind::Value, Span::default());
            self.bind_value(sym, def_id);
        }

        // E.54: Enum/Bounded (fixed DefIds 12100-12103)
        let enum_bounded_fns: &[(usize, &str)] = &[
            (12100, "fromEnum"),
            (12101, "toEnum"),
            (12102, "minBound"),
            (12103, "maxBound"),
        ];
        for &(id, name) in enum_bounded_fns {
            let sym = Symbol::intern(name);
            let def_id = DefId::new(id);
            self.define(def_id, sym, DefKind::Value, Span::default());
            self.bind_value(sym, def_id);
        }

        // E.63: Generic/NFData stubs (fixed DefIds 12200-12212)
        let generic_nfdata_fns: &[(usize, &str)] = &[
            (12200, "from"),
            (12201, "to"),
            (12210, "rnf"),
            (12211, "deepseq"),
            (12212, "force"),
        ];
        for &(id, name) in generic_nfdata_fns {
            let sym = Symbol::intern(name);
            let def_id = DefId::new(id);
            self.define(def_id, sym, DefKind::Value, Span::default());
            self.bind_value(sym, def_id);
        }

        // `Show`'s precedence functions (fixed DefIds 12220-12222,
        // BHC-BRIEF-0006): Prelude names, so they are builtins. The fixed
        // range keeps the sequential builtin DefIds, which the builtin
        // instances refer to by number, where they are.
        // `Read`'s, likewise (12223-12225).
        for &(id, name) in &[
            (12220, "showsPrec"),
            (12221, "shows"),
            (12222, "showSpace"),
            (12223, "readsPrec"),
            (12224, "readParen"),
            (12225, "lex"),
            (12226, "properFraction"),
            // RealFloat's decodeFloat/encodeFloat (binary's float instances).
            (12233, "decodeFloat"),
            (12234, "encodeFloat"),
        ] {
            let sym = Symbol::intern(name);
            let def_id = DefId::new(id);
            self.define(def_id, sym, DefKind::Value, Span::default());
            self.bind_value(sym, def_id);
        }

        // Data.ByteString.Lazy.Internal's constructors of the lazy ByteString
        // (fixed DefIds 12231-12232, spec/BHC-BRIEF-0007): under their full
        // names only, bound bare by importing the module, as `Empty` and
        // `Chunk` are common constructor names.
        for &(id, name) in &[
            (12231, "Data.ByteString.Lazy.Internal.Empty"),
            (12232, "Data.ByteString.Lazy.Internal.Chunk"),
        ] {
            let sym = Symbol::intern(name);
            let def_id = DefId::new(id);
            self.define(def_id, sym, DefKind::Constructor, Span::default());
            self.bind_constructor(sym, def_id);
            self.bind_value(sym, def_id);
        }

        // GHC.Generics representation constructors (fixed DefIds 12410-12415)
        let generics_cons: &[(usize, &str)] = &[
            (12410, "U1"),
            (12411, "K1"),
            (12412, "M1"),
            (12413, "L1"),
            (12414, "R1"),
            (12415, ":*:"),
        ];
        // Under the closure IO model GHC.Generics is bundled Haskell
        // (BHC-BRIEF-0010) and these names come from importing it; the
        // DefIds are still defined, for the derived `from`/`to`.
        for &(id, name) in generics_cons {
            let sym = Symbol::intern(name);
            let def_id = DefId::new(id);
            self.define(def_id, sym, DefKind::Constructor, Span::default());
            if !bhc_types::io_closure_mode() {
                self.bind_constructor(sym, def_id);
            }
        }

        // Data.ByteString.Builder at fixed DefIds 11450-11510
        // Note: 11500-11505 are taken by E.27 (succ/pred/&/swap/curry/uncurry)
        // so we use 11450-11498 then skip to 11510+
        let builder_fns: &[(usize, &str)] = &[
            (11450, "Data.ByteString.Builder.singleton"),
            (11451, "Data.ByteString.Builder.word8"),
            (11452, "Data.ByteString.Builder.charUtf8"),
            (11453, "Data.ByteString.Builder.intDec"),
            (11454, "Data.ByteString.Builder.int8Dec"),
            (11455, "Data.ByteString.Builder.int16Dec"),
            (11456, "Data.ByteString.Builder.int32Dec"),
            (11457, "Data.ByteString.Builder.int64Dec"),
            (11458, "Data.ByteString.Builder.integerDec"),
            (11459, "Data.ByteString.Builder.wordDec"),
            (11460, "Data.ByteString.Builder.word8Dec"),
            (11461, "Data.ByteString.Builder.word16Dec"),
            (11462, "Data.ByteString.Builder.word32Dec"),
            (11463, "Data.ByteString.Builder.word64Dec"),
            (11464, "Data.ByteString.Builder.char7"),
            (11465, "Data.ByteString.Builder.char8"),
            (11466, "Data.ByteString.Builder.word16BE"),
            (11467, "Data.ByteString.Builder.word32BE"),
            (11468, "Data.ByteString.Builder.word64BE"),
            (11469, "Data.ByteString.Builder.int16BE"),
            (11470, "Data.ByteString.Builder.int32BE"),
            (11471, "Data.ByteString.Builder.int64BE"),
            (11472, "Data.ByteString.Builder.word16LE"),
            (11473, "Data.ByteString.Builder.word32LE"),
            (11474, "Data.ByteString.Builder.word64LE"),
            (11475, "Data.ByteString.Builder.int16LE"),
            (11476, "Data.ByteString.Builder.int32LE"),
            (11477, "Data.ByteString.Builder.int64LE"),
            (11478, "Data.ByteString.Builder.word16Host"),
            (11479, "Data.ByteString.Builder.word32Host"),
            (11480, "Data.ByteString.Builder.word64Host"),
            (11481, "Data.ByteString.Builder.int16Host"),
            (11482, "Data.ByteString.Builder.int32Host"),
            (11483, "Data.ByteString.Builder.int64Host"),
            (11484, "Data.ByteString.Builder.wordHex"),
            (11485, "Data.ByteString.Builder.word8Hex"),
            (11486, "Data.ByteString.Builder.word16Hex"),
            (11487, "Data.ByteString.Builder.word32Hex"),
            (11488, "Data.ByteString.Builder.word64Hex"),
            (11489, "Data.ByteString.Builder.word8HexFixed"),
            (11490, "Data.ByteString.Builder.word16HexFixed"),
            (11491, "Data.ByteString.Builder.word32HexFixed"),
            (11492, "Data.ByteString.Builder.word64HexFixed"),
            (11493, "Data.ByteString.Builder.floatBE"),
            (11494, "Data.ByteString.Builder.doubleBE"),
            (11495, "Data.ByteString.Builder.floatLE"),
            (11496, "Data.ByteString.Builder.doubleLE"),
            (11497, "Data.ByteString.Builder.floatHost"),
            (11498, "Data.ByteString.Builder.doubleHost"),
            (11510, "Data.ByteString.Builder.stringUtf8"),
            (11511, "Data.ByteString.Builder.string7"),
            (11512, "Data.ByteString.Builder.string8"),
            (11513, "Data.ByteString.Builder.empty"),
            (11514, "Data.ByteString.Builder.byteString"),
            (11515, "Data.ByteString.Builder.shortByteString"),
            (11516, "Data.ByteString.Builder.lazyByteString"),
            (11517, "Data.ByteString.Builder.toLazyByteString"),
            (11518, "Data.ByteString.Builder.toStrictByteString"),
            (11519, "Data.ByteString.Builder.append"),
            (11520, "Data.ByteString.Builder.<>"),
            (11521, "Data.ByteString.Builder.hPutBuilder"),
        ];
        for &(id, name) in builder_fns {
            let sym = Symbol::intern(name);
            let def_id = DefId::new(id);
            self.define(def_id, sym, DefKind::Value, Span::default());
            self.bind_value(sym, def_id);
        }

        // Data.Sequence at fixed DefIds 12300-12322
        let seq_fns: &[(usize, &str)] = &[
            (12300, "Data.Sequence.empty"),
            (12301, "Data.Sequence.singleton"),
            (12302, "Data.Sequence.null"),
            (12303, "Data.Sequence.length"),
            (12304, "Data.Sequence.index"),
            (12305, "Data.Sequence.lookup"),
            (12306, "Data.Sequence.<|"),
            (12307, "Data.Sequence.|>"),
            (12308, "Data.Sequence.><"),
            (12309, "Data.Sequence.take"),
            (12310, "Data.Sequence.drop"),
            (12311, "Data.Sequence.reverse"),
            (12312, "Data.Sequence.update"),
            (12313, "Data.Sequence.insertAt"),
            (12314, "Data.Sequence.deleteAt"),
            (12315, "Data.Sequence.fromList"),
            (12316, "Data.Sequence.toList"),
            (12317, "Data.Sequence.replicate"),
            (12318, "Data.Sequence.viewl"),
            (12319, "Data.Sequence.viewr"),
            (12320, "Data.Sequence.filter"),
            (12321, "Data.Sequence.dropWhileL"),
            (12322, "Data.Sequence.dropWhileR"),
        ];
        for &(id, name) in seq_fns {
            let sym = Symbol::intern(name);
            let def_id = DefId::new(id);
            self.define(def_id, sym, DefKind::Value, Span::default());
            self.bind_value(sym, def_id);
        }

        // As the `builtin$` aliases above, but taken once every fixed-DefId
        // builtin is bound: `foldMap` is rebound to its Foldable DefId
        // (10809) after the aliases above are made.
        for name in ["foldMap", "foldr", "traverse", "Data.Map.toList", "map"]
            .into_iter()
            .chain(crate::derive_wrapped::methods())
        {
            if let Some(def_id) = self.lookup_value(Symbol::intern(name)) {
                self.bind_value(Symbol::intern(&format!("builtin${name}")), def_id);
            }
        }

        // Ensure next_def_id is past the fixed DefId ranges
        if self.next_def_id <= BUILTIN_DEF_LIMIT as u32 {
            self.next_def_id = BUILTIN_DEF_LIMIT as u32;
        }
    }

    /// Define stub types, constructors, and functions for external packages.
    ///
    /// These are placeholders for X11, System.Posix, and other external dependencies
    /// that allow the lowering phase to succeed. They are marked with `DefKind::Stub*`
    /// variants so they can be tracked and eventually warned about when resolved.
    fn define_stubs(&mut self) {
        // Stub types from external packages
        let stub_types = [
            // Graphics.X11
            "Event",
            "Rectangle",
            "WindowChanges",
            // System.Posix
            "OpenMode",
            "Handler",
            // X11.Xlib.Extras
            "Full",
            // System.Locale
            "LocaleCategory",
            // Text.Parsec
            "SourcePos",
            "ParsecT",
            "ParseError",
            // Network.URI
            "URI",
            "URIAuth",
        ];

        for name in stub_types {
            let sym = Symbol::intern(name);
            let def_id = self.fresh_def_id();
            self.define(def_id, sym, DefKind::StubType, Span::default());
            self.bind_type(sym, def_id);
        }

        // Stub constructors from external packages with arities
        // Format: (name, type, arity)
        let stub_cons: &[(&str, &str, usize)] = &[
            // Graphics.X11 - Event types (records with many fields, but pattern matched with {})
            ("KeyEvent", "Event", 0), // Actually has fields, but we use 0 for record-style
            ("ButtonEvent", "Event", 0),
            ("MotionEvent", "Event", 0),
            ("CrossingEvent", "Event", 0),
            ("ConfigureEvent", "Event", 0),
            ("ConfigureRequestEvent", "Event", 0),
            ("MapRequestEvent", "Event", 0),
            ("UnmapEvent", "Event", 0),
            ("DestroyWindowEvent", "Event", 0),
            ("PropertyEvent", "Event", 0),
            ("ClientMessageEvent", "Event", 0),
            ("MappingNotifyEvent", "Event", 0),
            // Graphics.X11 - Types
            ("Rectangle", "Rectangle", 4), // Rectangle x y width height
            ("WindowChanges", "WindowChanges", 0), // Record type
            // System.Posix
            ("ReadOnly", "OpenMode", 0),
            ("WriteOnly", "OpenMode", 0),
            ("ReadWrite", "OpenMode", 0),
            ("Default", "Handler", 0),
            ("Ignore", "Handler", 0),
            ("Catch", "Handler", 1), // Catch (Signal -> IO ())
            // X11.Xlib.Extras (LayoutClass)
            ("Full", "Full", 0),
            // System.Locale
            ("LC_ALL", "LocaleCategory", 0),
            ("LC_CTYPE", "LocaleCategory", 0),
        ];

        for (con_name, _type_name, arity) in stub_cons {
            let sym = Symbol::intern(con_name);
            let def_id = self.fresh_def_id();
            self.define_constructor(def_id, sym, Span::default(), *arity);
            self.bind_constructor(sym, def_id);
            self.stub_constructors.insert(def_id);
        }

        // Stub functions from external packages
        let stub_funcs = [
            // Graphics.X11 - Basic
            "openDisplay",
            "rootWindow",
            "defaultScreen",
            "selectInput",
            "sync",
            "internAtom",
            "allocaXEvent",
            "nextEvent",
            "getEvent",
            "sendEvent",
            "queryTree",
            "queryPointer",
            "mapWindow",
            "unmapWindow",
            "moveWindow",
            "resizeWindow",
            "moveResizeWindow",
            "configureWindow",
            "setInputFocus",
            "grabButton",
            "ungrabButton",
            "grabPointer",
            "ungrabPointer",
            "ungrabKeyboard",
            "warpPointer",
            "createWindow",
            "killClient",
            "restackWindows",
            "refreshKeyboardMapping",
            "keycodeToKeysym",
            "keysymToKeycodes",
            "getModifierMapping",
            "getWindowAttributes",
            "getWindowProperty8",
            "getWindowProperty32",
            "getTextProperty",
            "getClassHint",
            "getWMNormalHints",
            "getWMHints",
            "getWMProtocols",
            "getTransientForHint",
            "setWindowBorder",
            "setWindowBorderWidth",
            "changeProperty32",
            "allocNamedColor",
            "createFontCursor",
            "allowEvents",
            "checkMaskEvent",
            "setEventType",
            "setClientMessageEvent",
            "setClientMessageEvent'",
            "setConfigureEvent",
            "allocaSetWindowAttributes",
            "set_override_redirect",
            "set_event_mask",
            "xSetSelectionOwner",
            "xGetSelectionOwner",
            "xSetErrorHandler",
            "windowEvent",
            "xFree",
            "getScreenInfo",
            "xrrQueryExtension",
            "xrrUpdateConfiguration",
            "defaultColormap",
            "defaultScreenOfDisplay",
            "defaultVisualOfScreen",
            "copyFromParent",
            // Graphics.X11 - Constants
            "shiftMask",
            "mod1Mask",
            "mod2Mask",
            "mod3Mask",
            "mod4Mask",
            "mod5Mask",
            "lockMask",
            "controlMask",
            "anyModifier",
            "anyKey",
            "anyButton",
            "button1",
            "button2",
            "button3",
            "button4",
            "button5",
            "currentTime",
            "none",
            "grabModeAsync",
            "grabModeSync",
            "replayPointer",
            "revertToPointerRoot",
            "noEventMask",
            "keyPress",
            "keyRelease",
            "buttonPress",
            "buttonRelease",
            "enterNotify",
            "leaveNotify",
            "motionNotify",
            "propertyNotify",
            "configureNotify",
            "clientMessage",
            "destroyNotify",
            "mappingKeyboard",
            "mappingModifier",
            "notifyNormal",
            "enterWindowMask",
            "leaveWindowMask",
            "buttonPressMask",
            "buttonReleaseMask",
            "pointerMotionMask",
            "structureNotifyMask",
            "propertyChangeMask",
            "substructureNotifyMask",
            "substructureRedirectMask",
            "cWOverrideRedirect",
            "cWEventMask",
            "propModeReplace",
            "normalState",
            "iconicState",
            "withdrawnState",
            "waIsViewable",
            "inputHintBit",
            "selectionRequest",
            "xC_fleur",
            "xC_bottom_right_corner",
            "noSymbol",
            // Graphics.X11 - Keysyms
            "xK_Return",
            "xK_Tab",
            "xK_space",
            "xK_Escape",
            "xK_BackSpace",
            "xK_Delete",
            "xK_Home",
            "xK_End",
            "xK_Page_Up",
            "xK_Page_Down",
            "xK_Left",
            "xK_Right",
            "xK_Up",
            "xK_Down",
            "xK_Num_Lock",
            "xK_0",
            "xK_1",
            "xK_2",
            "xK_3",
            "xK_4",
            "xK_5",
            "xK_6",
            "xK_7",
            "xK_8",
            "xK_9",
            "xK_a",
            "xK_b",
            "xK_c",
            "xK_d",
            "xK_e",
            "xK_f",
            "xK_g",
            "xK_h",
            "xK_i",
            "xK_j",
            "xK_k",
            "xK_l",
            "xK_m",
            "xK_n",
            "xK_o",
            "xK_p",
            "xK_q",
            "xK_r",
            "xK_s",
            "xK_t",
            "xK_u",
            "xK_v",
            "xK_w",
            "xK_x",
            "xK_y",
            "xK_z",
            "xK_comma",
            "xK_period",
            "xK_slash",
            "xK_question",
            // Graphics.X11 - Event field accessors
            "ev_event_type",
            "ev_window",
            "ev_x_root",
            "ev_y_root",
            "ev_state",
            "ev_time",
            "ev_subwindow",
            "ev_mode",
            "ev_same_screen",
            "ev_request",
            "ev_value_mask",
            "ev_border_width",
            "ev_x",
            "ev_y",
            "ev_width",
            "ev_height",
            "ev_above",
            "ev_detail",
            // Graphics.X11 - Window attributes accessors
            "wa_x",
            "wa_y",
            "wa_width",
            "wa_height",
            "wa_border_width",
            "wa_override_redirect",
            "wa_map_state",
            "wa_colormap",
            // Graphics.X11 - Size hints accessors
            "sh_min_size",
            "sh_max_size",
            "sh_base_size",
            "sh_resize_inc",
            "sh_aspect",
            // Graphics.X11 - WM hints accessors
            "wmh_flags",
            "wmh_input",
            // Graphics.X11 - Class hint accessors
            "resName",
            "resClass",
            // Graphics.X11 - Text property accessors
            "tp_value",
            "extract",
            // Graphics.X11 - Color accessors
            "color_pixel",
            // Graphics.X11 - Rectangle accessors
            "rect_x",
            "rect_y",
            "rect_width",
            "rect_height",
            // Graphics.X11 - Other
            "get_EventType",
            "wM_NAME",
            "grab",
            "ungrabKey",
            "minCode",
            "maxCode",
            // System.Posix.Process
            "executeFile",
            "forkProcess",
            "createSession",
            "getAnyProcessStatus",
            // System.Posix.IO
            "openFd",
            "closeFd",
            "dupTo",
            "stdInput",
            "stdOutput",
            "stdError",
            "defaultFileFlags",
            // System.Posix.Signals
            "installHandler",
            "sigCHLD",
            "openEndedPipe",
            // System.Locale
            "setLocale",
            // System.IO (stubs) - hSetBuffering and hFlush moved to builtin_funcs
            "flush",
            // Data.Map/Set functions with no qualifier. The `M.`-prefixed
            // spellings used to be here too, and they SHADOWED the real
            // builtins: `Data.Map.member` is implemented, but a stub bound
            // under the exact alias `M` won the lookup, so `M.member` aborted
            // at runtime — in every pandoc module, which all write
            // `import qualified Data.Map as M`. `E.catch` sat here for the same
            // reason and lost the same way: `catch` IS a builtin, but the stub
            // bound under the alias `E` won `resolve_qualified_var`'s first
            // lookup, so pandoc's `E.catch` aborted.
            "member",
            "notMember",
            "fromListWith",
            // Misc XMonad internal stubs
            "buildScript",
            "stackYaml",
            "flakeNix",
            "defaultNix",
            "compiledWithXinerama",
            "launch'",
            "Default.def",
            "f", // generic variable
            "width",
            "height",
            "least",
            "subtract",
            "maybeShow",
        ];

        for name in stub_funcs {
            let sym = Symbol::intern(name);
            let def_id = self.fresh_def_id();
            self.define(def_id, sym, DefKind::StubValue, Span::default());
            self.bind_value(sym, def_id);
        }
    }

    /// Allocates a fresh `DefId`.
    pub fn fresh_def_id(&mut self) -> DefId {
        let id = DefId::new(self.next_def_id as usize);
        self.next_def_id += 1;
        id
    }

    /// Allocates a fresh `HirId`.
    pub fn fresh_hir_id(&mut self) -> HirId {
        let id = HirId::new(self.next_hir_id as usize);
        self.next_hir_id += 1;
        id
    }

    /// Records a definition.
    pub fn define(&mut self, id: DefId, name: Symbol, kind: DefKind, span: Span) {
        if id.index() < BUILTIN_DEF_LIMIT && kind == DefKind::Value {
            self.builtin_values.entry(name).or_insert(id);
        }
        self.defs.insert(
            id,
            DefInfo {
                id,
                name,
                kind,
                span,
                arity: None,
                type_con_name: None,
                type_param_count: None,
                field_names: None,
                type_scheme: None,
            },
        );
    }

    /// Records a value definition with its type scheme (from interface files).
    pub fn define_with_type(
        &mut self,
        id: DefId,
        name: Symbol,
        kind: DefKind,
        span: Span,
        scheme: Scheme,
    ) {
        self.defs.insert(
            id,
            DefInfo {
                id,
                name,
                kind,
                span,
                arity: None,
                type_con_name: None,
                type_param_count: None,
                field_names: None,
                type_scheme: Some(scheme),
            },
        );
    }

    /// Records a constructor definition with its arity.
    pub fn define_constructor(&mut self, id: DefId, name: Symbol, span: Span, arity: usize) {
        self.defs.insert(
            id,
            DefInfo {
                id,
                name,
                kind: DefKind::Constructor,
                span,
                arity: Some(arity),
                type_con_name: None,
                type_param_count: None,
                field_names: None,
                type_scheme: None,
            },
        );
    }

    /// Records a constructor definition with full type information.
    #[allow(clippy::too_many_arguments)] // each field is a distinct part of the constructor's type
    pub fn define_constructor_with_type(
        &mut self,
        id: DefId,
        name: Symbol,
        span: Span,
        arity: usize,
        type_con_name: Symbol,
        type_param_count: usize,
        field_names: Option<Vec<Symbol>>,
        type_scheme: Option<Scheme>,
    ) {
        self.defs.insert(
            id,
            DefInfo {
                id,
                name,
                kind: DefKind::Constructor,
                span,
                arity: Some(arity),
                type_con_name: Some(type_con_name),
                type_param_count: Some(type_param_count),
                field_names,
                type_scheme,
            },
        );
    }

    /// Creates a `DefRef` for a definition.
    #[must_use]
    pub fn def_ref(&self, def_id: DefId, span: Span) -> DefRef {
        DefRef { def_id, span }
    }

    /// Checks if a definition is a stub (external package placeholder).
    #[must_use]
    pub fn is_stub(&self, def_id: DefId) -> bool {
        self.stub_constructors.contains(&def_id)
            || self
                .defs
                .get(&def_id)
                .is_some_and(|info| info.kind.is_stub())
    }

    /// Gets the `DefKind` for a definition.
    #[must_use]
    pub fn def_kind(&self, def_id: DefId) -> Option<DefKind> {
        self.defs.get(&def_id).map(|info| info.kind)
    }

    /// Gets the full `DefInfo` for a definition.
    #[must_use]
    pub fn lookup_def(&self, def_id: DefId) -> Option<&DefInfo> {
        self.defs.get(&def_id)
    }

    /// Gets the field names for a record constructor, if any.
    #[must_use]
    pub fn get_constructor_field_names(&self, def_id: DefId) -> Option<Vec<Symbol>> {
        self.defs
            .get(&def_id)
            .and_then(|info| info.field_names.clone())
    }

    /// Record the `UNIMPLEMENTED_BUILTINS` that importing `module` just bound,
    /// bare and under `qualifier`, so their uses warn (#38).
    pub fn mark_unimplemented_imports(&mut self, module: &str, qualifier: &str) {
        // They all run on a native target.
        if !module.starts_with("Control.Concurrent") || bhc_types::target_has_threads() {
            return;
        }
        for name in UNIMPLEMENTED_BUILTINS {
            for spelled in [(*name).to_string(), format!("{qualifier}.{name}")] {
                if let Some(id) = self.lookup_value(Symbol::intern(&spelled)) {
                    self.unimplemented_defs.insert(id);
                }
            }
        }
    }

    /// Emits a warning if the given definition is a stub.
    /// Returns true if a warning was emitted.
    pub fn warn_if_stub(&mut self, def_id: DefId, name: &str, span: Span) -> bool {
        if let Some(info) = self.defs.get(&def_id) {
            // Declared with the stubs of its module, but code generation
            // implements it by name: the `System.IO.Error` predicates, and
            // `unsafeCoerce` and `coerce` (the identity: newtypes are erased).
            let implemented = info.kind == DefKind::StubValue
                && matches!(
                    name.rsplit('.').next().unwrap_or(name),
                    "isDoesNotExistError"
                        | "isAlreadyExistsError"
                        | "isPermissionError"
                        | "isUserError"
                        | "isEOFError"
                        | "isFullError"
                        | "isAlreadyInUseError"
                        | "isIllegalOperation"
                        | "unsafeCoerce"
                        | "coerce"
                        // `Data.Maybe (fromJust)` imports a stub; code
                        // generation implements it by name.
                        | "fromJust"
                        | "oneShot"
                        | "lazy"
                        | "inline"
                )
                // base's `ErrorCall msg`: code generation builds the RTS
                // exception, and a pattern on it is a view (`error_call_view`).
                || (info.kind == DefKind::StubConstructor
                    && name.rsplit('.').next().unwrap_or(name) == "ErrorCall");
            // The `Data.List` functions hir-to-core writes over the list
            // builtins (`bhc_hir_to_core::list_library`).
            // Tested on the definition's own name: the name as written may
            // carry an import alias (`L.zip4`).
            let def_name = info.name.as_str();
            let list_library = info.kind == DefKind::StubValue
                && matches!(
                    def_name.strip_prefix("Data.List.").unwrap_or(def_name),
                    "insertBy"
                        | "deleteFirstsBy"
                        | "dropWhileEnd"
                        | "findIndices"
                        | "elemIndices"
                        | "isSubsequenceOf"
                        | "uncons"
                        | "subsequences"
                        | "zip4"
                        | "zipWith4"
                        | "singleton"
                        | "unsnoc"
                        | "iterate'"
                );
            // Likewise the `Data.Map` functions it writes over the map
            // builtins (`list_library::lower_map_library_fn`). A qualified
            // import names the definition bare; a same-named stub of another
            // container module still fails in code generation, by name.
            let map_library = info.kind == DefKind::StubValue && {
                use bhc_types::container_library::{INTMAP_VIA_MAP, MAP_LIBRARY, SET_LIBRARY};
                if let Some(op) = def_name.strip_prefix("Data.Set.") {
                    SET_LIBRARY.contains(&op)
                } else if let Some(op) = def_name.strip_prefix("Data.IntMap.") {
                    MAP_LIBRARY.contains(&op) || INTMAP_VIA_MAP.contains(&op)
                } else {
                    MAP_LIBRARY.contains(&def_name.strip_prefix("Data.Map.").unwrap_or(def_name))
                }
            };
            if info.kind.is_stub() && !implemented && !list_library && !map_library {
                let kind = match info.kind {
                    DefKind::StubValue => "function",
                    DefKind::StubType => "type",
                    DefKind::StubConstructor => "constructor",
                    _ => return false,
                };
                self.warnings.push(crate::LowerWarning::StubUsed {
                    name: name.to_string(),
                    span,
                    kind,
                });
                return true;
            }
        }
        // A builtin with no implementation: once per name.
        let bare = name.rsplit('.').next().unwrap_or(name);
        if self.unimplemented_defs.contains(&def_id)
            && !self.warnings.iter().any(
                |w| matches!(w, crate::LowerWarning::NotImplemented { name: n, .. } if n == bare),
            )
        {
            self.warnings.push(crate::LowerWarning::NotImplemented {
                name: bare.to_string(),
                span,
            });
            return true;
        }
        false
    }

    /// Gets the current scope.
    #[must_use]
    pub fn current_scope(&self) -> &Scope {
        &self.scopes[self.current_scope.index()]
    }

    /// Gets the current scope ID (for debugging).
    #[must_use]
    pub fn current_scope_id(&self) -> ScopeId {
        self.current_scope
    }

    /// Gets all scopes (for debugging).
    #[must_use]
    pub fn all_scopes(&self) -> &[Scope] {
        &self.scopes
    }

    /// Gets the current scope mutably.
    pub fn current_scope_mut(&mut self) -> &mut Scope {
        let idx = self.current_scope.index();
        &mut self.scopes[idx]
    }

    /// Enters a new scope.
    pub fn enter_scope(&mut self) -> ScopeId {
        let parent = Some(self.current_scope);
        let id = ScopeId::new(self.next_scope_id as usize);
        self.next_scope_id += 1;
        let scope = Scope::new(id, parent);
        self.scopes.push(scope);
        self.current_scope = id;
        id
    }

    /// Exits the current scope, returning to the parent.
    pub fn exit_scope(&mut self) {
        if let Some(parent) = self.scopes[self.current_scope.index()].parent {
            self.current_scope = parent;
        }
    }

    /// Runs a function in a new scope.
    pub fn in_scope<T>(&mut self, f: impl FnOnce(&mut Self) -> T) -> T {
        self.enter_scope();
        let result = f(self);
        self.exit_scope();
        result
    }

    /// Binds a value in the current scope.
    pub fn bind_value(&mut self, name: Symbol, def_id: DefId) -> Option<DefId> {
        self.current_scope_mut().bind_value(name, def_id)
    }

    /// Binds a type in the current scope.
    pub fn bind_type(&mut self, name: Symbol, def_id: DefId) -> Option<DefId> {
        self.current_scope_mut().bind_type(name, def_id)
    }

    /// Binds a constructor in the current scope.
    pub fn bind_constructor(&mut self, name: Symbol, def_id: DefId) -> Option<DefId> {
        self.current_scope_mut().bind_constructor(name, def_id)
    }

    /// Looks up a value, searching parent scopes.
    #[must_use]
    pub fn lookup_value(&self, name: Symbol) -> Option<DefId> {
        let mut scope_id = Some(self.current_scope);
        while let Some(id) = scope_id {
            let scope = &self.scopes[id.index()];
            if let Some(def_id) = scope.lookup_value_local(name) {
                return Some(def_id);
            }
            scope_id = scope.parent;
        }
        None
    }

    /// Looks up a type, searching parent scopes.
    #[must_use]
    pub fn lookup_type(&self, name: Symbol) -> Option<DefId> {
        let mut scope_id = Some(self.current_scope);
        while let Some(id) = scope_id {
            let scope = &self.scopes[id.index()];
            if let Some(def_id) = scope.lookup_type_local(name) {
                return Some(def_id);
            }
            scope_id = scope.parent;
        }
        None
    }

    /// Looks up a constructor, searching parent scopes.
    #[must_use]
    pub fn lookup_constructor(&self, name: Symbol) -> Option<DefId> {
        let mut scope_id = Some(self.current_scope);
        while let Some(id) = scope_id {
            let scope = &self.scopes[id.index()];
            if let Some(def_id) = scope.lookup_constructor_local(name) {
                return Some(def_id);
            }
            scope_id = scope.parent;
        }
        None
    }

    /// Records an error.
    pub fn error(&mut self, err: crate::LowerError) {
        self.errors.push(err);
    }

    /// Returns true if any errors were recorded.
    #[must_use]
    pub fn has_errors(&self) -> bool {
        !self.errors.is_empty()
    }

    /// Takes all errors from the context.
    pub fn take_errors(&mut self) -> Vec<crate::LowerError> {
        std::mem::take(&mut self.errors)
    }

    /// Registers an import alias.
    ///
    /// For `import qualified Data.Map as M`, call:
    /// `register_import_alias("M", "Data.Map")`
    pub fn register_import_alias(&mut self, alias: Symbol, module: Symbol) {
        if matches!(
            module.as_str(),
            "Data.Text.Lazy" | "Data.Text.Internal.Lazy"
        ) {
            self.lazy_text_qualifiers.insert(alias);
        }
        if is_lazy_bytestring_module(module.as_str()) {
            self.lazy_bytestring_qualifiers.insert(alias);
        }
        self.import_aliases.insert(alias, module);
        // The constructors of the builtin types, which the modules' tables
        // don't list: `E.Left` under `import qualified Data.Either as E`.
        for name in builtin_module_constructors(module.as_str()) {
            let name = Symbol::intern(name);
            let qualified = Symbol::intern(&format!("{}.{}", alias.as_str(), name.as_str()));
            if let (None, Some(def_id)) = (
                self.lookup_constructor(qualified),
                self.lookup_constructor(name),
            ) {
                self.bind_constructor(qualified, def_id);
            }
        }
    }

    /// Record that the imported type synonym `alias` comes from `module`.
    pub fn note_alias_module(&mut self, alias: Symbol, module: Symbol) {
        let modules = self.alias_modules.entry(alias).or_default();
        if !modules.contains(&module) {
            modules.push(module);
        }
    }

    /// Whether `Qualifier.name` names a type OTHER than a synonym `name` in
    /// scope: there is such a synonym (the module's own, or imported), and
    /// the qualifier's module is not where it comes from. vector writes
    /// `M.Bundle` for the data type and has `type Bundle = M.Bundle Id`.
    #[must_use]
    pub fn qualified_type_bypasses_synonym(&self, qualifier: Symbol, name: Symbol) -> bool {
        let local = self.local_type_alias_names.contains(&name);
        // Only a synonym for a type of its own name: any other synonym
        // re-exported under the qualifier (`B.Attr`, Text.Pandoc.Builder's
        // re-export of Definition's) is the synonym, and expands.
        let bare = |s: Symbol| s.as_str().rsplit('.').next().unwrap_or("").to_string();
        let self_headed_import = self.interface_type_aliases.iter().any(|(n, _, body)| {
            *n == name && {
                let mut head = body;
                while let bhc_types::Ty::App(f, _) = head {
                    head = f;
                }
                matches!(head, bhc_types::Ty::Con(c) if bare(c.name) == bare(name))
            }
        });
        let imported = self.alias_modules.get(&name).filter(|_| self_headed_import);
        if !local && imported.is_none() {
            return false;
        }
        let module = self
            .import_aliases
            .get(&qualifier)
            .copied()
            .unwrap_or(qualifier);
        let provides = imported.is_some_and(|ms| ms.contains(&module))
            || (local && Some(module) == self.current_module_name);
        !provides
    }

    /// Whether a qualifier names the lazy Text module: an alias it was
    /// imported under (one alias may stand for several modules), or the full
    /// module name.
    #[must_use]
    pub fn qualifier_names_lazy_text(&self, qualifier: Symbol) -> bool {
        self.lazy_text_qualifiers.contains(&qualifier)
            || matches!(
                qualifier.as_str(),
                "Data.Text.Lazy" | "Data.Text.Internal.Lazy"
            )
    }

    /// Whether a qualifier names a lazy ByteString module, as
    /// [`Self::qualifier_names_lazy_text`] for Text.
    #[must_use]
    pub fn qualifier_names_lazy_bytestring(&self, qualifier: Symbol) -> bool {
        self.lazy_bytestring_qualifiers.contains(&qualifier)
            || is_lazy_bytestring_module(qualifier.as_str())
    }

    /// Every qualified spelling (`Alias.name`) registered for `unqualified`.
    #[must_use]
    pub fn qualified_spellings_of(&self, unqualified: Symbol) -> Vec<Symbol> {
        self.qualified_names
            .iter()
            .filter(|(_, u)| **u == unqualified)
            .map(|(q, _)| *q)
            .collect()
    }

    /// Registers a qualified name mapping.
    ///
    /// For `import Data.Map (lookup)`, register:
    /// `register_qualified_name("Data.Map.lookup", "lookup")`
    pub fn register_qualified_name(&mut self, qualified: Symbol, unqualified: Symbol) {
        self.qualified_names.insert(qualified, unqualified);
    }

    /// Resolves a qualified variable reference like `M.lookup`.
    ///
    /// Returns the `DefId` if found, or None if not resolvable.
    #[must_use]
    pub fn resolve_qualified_var(&self, qualifier: Symbol, name: Symbol) -> Option<DefId> {
        // A qualified member is looked up as "Qualifier.member" (registered during
        // import processing) and, failing that, via the qualifier's alias as
        // "Module.member". This handles shared qualifier aliases (e.g. both
        // `Data.Text as T` and `Data.Text.Encoding as T`).
        //
        // Operators are sometimes registered in parenthesized form — an export
        // listed as "(<>)" registers "Qualifier.(<>)" — yet a qualified operator
        // used as a value, `(M.<>)`, arrives here with the bare member `<>`.
        // (Infix `a M.<> b` resolves via the operator path.) Try the bare member
        // first, then the parenthesized form, so both conventions resolve.
        let member = name.as_str();
        let is_operator = member
            .chars()
            .next()
            .is_some_and(|c| !(c.is_alphanumeric() || c == '_' || c == '('));
        let mut variants: Vec<String> = vec![member.to_string()];
        if is_operator {
            variants.push(format!("({member})"));
        }

        let module = self.import_aliases.get(&qualifier).copied();
        // `Prelude.show` (or `P.show` under `import qualified Prelude as P`)
        // is the Prelude's, whatever the module defines under that name.
        // Resolved through the unqualified name, as below, it found the
        // module's own `show`: a definition written in terms of the
        // Prelude's called itself.
        let names_prelude =
            qualifier.as_str() == "Prelude" || module.is_some_and(|m| m.as_str() == "Prelude");
        if names_prelude {
            for m in &variants {
                if let Some(def_id) = self.prelude_values.get(&Symbol::intern(m)) {
                    return Some(*def_id);
                }
            }
        }
        for m in &variants {
            // Direct lookup of "Qualifier.member".
            let aliased_name = Symbol::intern(&format!("{}.{}", qualifier.as_str(), m));
            if let Some(def_id) = self.lookup_value(aliased_name) {
                return Some(def_id);
            }
            // Qualified-name mapping for the aliased name.
            if let Some(unqualified) = self.qualified_names.get(&aliased_name) {
                if let Some(def_id) = self.lookup_value(*unqualified) {
                    return Some(def_id);
                }
            }
            // Resolve the qualifier alias to its module and retry as "Module.member".
            if let Some(module) = module {
                let qualified_name = Symbol::intern(&format!("{}.{}", module.as_str(), m));
                if let Some(unqualified) = self.qualified_names.get(&qualified_name) {
                    if let Some(def_id) = self.lookup_value(*unqualified) {
                        return Some(def_id);
                    }
                }
                if let Some(def_id) = self.lookup_value(qualified_name) {
                    return Some(def_id);
                }
            }
        }

        // Try looking up the unqualified name directly (for builtins),
        // but only if the qualifier doesn't match a known import alias or module.
        // If the user wrote `Cache.lookup`, they want the Cache module's lookup,
        // not Prelude's lookup. Falling back would give the wrong builtin type.
        if self.import_aliases.contains_key(&qualifier) {
            // Qualifier is a known import alias — the name simply wasn't exported
            // from that module. Don't fall back to builtins.
            None
        } else {
            self.lookup_value(name)
        }
    }

    /// Resolves a qualified constructor reference like `M.Just`.
    ///
    /// Returns the `DefId` if found, or None if not resolvable.
    #[must_use]
    pub fn resolve_qualified_constructor(&self, qualifier: Symbol, name: Symbol) -> Option<DefId> {
        // First, try direct lookup of "Qualifier.Name" as registered during import processing.
        let aliased_name = Symbol::intern(&format!("{}.{}", qualifier.as_str(), name.as_str()));
        if let Some(def_id) = self.lookup_constructor(aliased_name) {
            return Some(def_id);
        }

        // Check qualified name mapping for the aliased name
        if let Some(unqualified) = self.qualified_names.get(&aliased_name) {
            if let Some(def_id) = self.lookup_constructor(*unqualified) {
                return Some(def_id);
            }
        }

        // Then, check if the qualifier is an alias and try the full module name
        if let Some(&module) = self.import_aliases.get(&qualifier) {
            let qualified_name = Symbol::intern(&format!("{}.{}", module.as_str(), name.as_str()));

            if let Some(unqualified) = self.qualified_names.get(&qualified_name) {
                if let Some(def_id) = self.lookup_constructor(*unqualified) {
                    return Some(def_id);
                }
            }

            if let Some(def_id) = self.lookup_constructor(qualified_name) {
                return Some(def_id);
            }
        }

        // Try looking up the unqualified name directly (for builtins),
        // but only if the qualifier doesn't match a known import alias.
        if self.import_aliases.contains_key(&qualifier) {
            None
        } else {
            self.lookup_constructor(name)
        }
    }

    /// Registers a type signature for a function.
    ///
    /// Called during the first pass of module lowering to collect all
    /// type signatures before lowering function definitions.
    pub fn register_type_signature(&mut self, name: Symbol, ty: ast::Type) {
        self.type_signatures.insert(name, ty);
    }

    /// Looks up a type signature for a function.
    ///
    /// Returns the AST type if a signature was declared, or None otherwise.
    #[must_use]
    pub fn lookup_type_signature(&self, name: Symbol) -> Option<&ast::Type> {
        self.type_signatures.get(&name)
    }

    /// Registers the number of type parameters for a class.
    ///
    /// Used to decompose multi-param instance types during lowering.
    pub fn register_class_param_count(&mut self, class_name: Symbol, count: usize) {
        self.class_param_counts.insert(class_name, count);
    }

    /// Looks up the number of type parameters for a class.
    #[must_use]
    pub fn lookup_class_param_count(&self, class_name: Symbol) -> Option<usize> {
        self.class_param_counts.get(&class_name).copied()
    }

    /// All known class parameter counts (local declarations and imported
    /// interface classes). Interface generation splits multi-parameter
    /// instance heads with these.
    #[must_use]
    pub fn all_class_param_counts(&self) -> &FxHashMap<Symbol, usize> {
        &self.class_param_counts
    }

    /// The method names of every class loaded from an interface, keyed by
    /// class name — what interface generation needs to record a newtype's
    /// derived instance of an imported class.
    #[must_use]
    pub fn interface_class_method_names(&self) -> std::collections::HashMap<String, Vec<String>> {
        self.interface_classes
            .iter()
            .map(|c| {
                (
                    c.0.as_str().to_string(),
                    c.1.iter().map(|m| m.as_str().to_string()).collect(),
                )
            })
            .collect()
    }

    /// Register a pattern synonym definition.
    pub fn register_pattern_synonym(&mut self, name: Symbol, args: Vec<Symbol>, pattern: ast::Pat) {
        self.pattern_synonyms.insert(name, (args, pattern));
    }

    /// Look up a pattern synonym definition.
    #[must_use]
    pub fn lookup_pattern_synonym(&self, name: Symbol) -> Option<&(Vec<Symbol>, ast::Pat)> {
        self.pattern_synonyms.get(&name)
    }

    /// Iterate over pattern synonyms defined while lowering this module,
    /// yielding `(name, args, rhs_pattern)`.
    ///
    /// Pattern synonyms produce no HIR item, so consumers that build a module's
    /// exports from HIR use this to re-surface them (exported as opaque
    /// constructors — see `loader::pattern_synonym_con_shape_from_parts`).
    pub fn pattern_synonyms(&self) -> impl Iterator<Item = (Symbol, &[Symbol], &ast::Pat)> {
        self.pattern_synonyms
            .iter()
            .map(|(name, (args, pat))| (*name, args.as_slice(), pat))
    }
}
/// The modules whose `ByteString` is the lazy one.
pub(crate) fn is_lazy_bytestring_module(module: &str) -> bool {
    matches!(
        module,
        "Data.ByteString.Lazy" | "Data.ByteString.Lazy.Char8" | "Data.ByteString.Lazy.Internal"
    )
}

/// The methods a Prelude class brings with `Class (..)`, for
/// [`LowerContext::prelude_in_scope`].
fn prelude_class_methods(class: &str) -> &'static [&'static str] {
    match class {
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
        "Floating" => &[
            "pi", "exp", "log", "sqrt", "**", "logBase", "sin", "cos", "tan", "asin", "acos",
            "atan", "sinh", "cosh", "tanh", "asinh", "acosh", "atanh",
        ],
        "RealFrac" => &["properFraction", "truncate", "round", "ceiling", "floor"],
        "RealFloat" => &[
            "floatRadix",
            "floatDigits",
            "floatRange",
            "decodeFloat",
            "encodeFloat",
            "exponent",
            "significand",
            "scaleFloat",
            "isNaN",
            "isInfinite",
            "isDenormalized",
            "isNegativeZero",
            "isIEEE",
            "atan2",
        ],
        "Semigroup" => &["<>", "sconcat", "stimes"],
        "Monoid" => &["mempty", "mappend", "mconcat"],
        "Functor" => &["fmap", "<$"],
        "Applicative" => &["pure", "<*>", "liftA2", "*>", "<*"],
        "Monad" => &[">>=", ">>", "return"],
        "MonadFail" => &["fail"],
        "Foldable" => &[
            "foldMap", "foldr", "foldl", "foldr1", "foldl1", "elem", "maximum", "minimum", "sum",
            "product", "null", "length", "foldl'", "foldr'", "toList", "fold",
        ],
        "Traversable" => &["traverse", "sequenceA", "mapM", "sequence"],
        _ => &[],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_scope_binding() {
        let mut ctx = LowerContext::new();

        let x = Symbol::intern("x");
        let def_id = ctx.fresh_def_id();
        ctx.define(def_id, x, DefKind::Value, Span::default());
        ctx.bind_value(x, def_id);

        assert_eq!(ctx.lookup_value(x), Some(def_id));
    }

    #[test]
    fn test_nested_scopes() {
        let mut ctx = LowerContext::new();

        // Bind x in outer scope
        let x = Symbol::intern("x");
        let outer_def = ctx.fresh_def_id();
        ctx.define(outer_def, x, DefKind::Value, Span::default());
        ctx.bind_value(x, outer_def);

        // Enter inner scope
        ctx.enter_scope();

        // y is only in inner scope
        let y = Symbol::intern("y");
        let inner_def = ctx.fresh_def_id();
        ctx.define(inner_def, y, DefKind::Value, Span::default());
        ctx.bind_value(y, inner_def);

        // Can see both x and y
        assert_eq!(ctx.lookup_value(x), Some(outer_def));
        assert_eq!(ctx.lookup_value(y), Some(inner_def));

        // Exit inner scope
        ctx.exit_scope();

        // Can see x but not y
        assert_eq!(ctx.lookup_value(x), Some(outer_def));
        assert_eq!(ctx.lookup_value(y), None);
    }

    #[test]
    fn test_shadowing() {
        let mut ctx = LowerContext::new();

        let x = Symbol::intern("x");

        // Bind x in outer scope
        let outer_def = ctx.fresh_def_id();
        ctx.define(outer_def, x, DefKind::Value, Span::default());
        ctx.bind_value(x, outer_def);

        // Enter inner scope and shadow x
        ctx.enter_scope();
        let inner_def = ctx.fresh_def_id();
        ctx.define(inner_def, x, DefKind::Value, Span::default());
        ctx.bind_value(x, inner_def);

        // Inner scope sees shadowed x
        assert_eq!(ctx.lookup_value(x), Some(inner_def));

        ctx.exit_scope();

        // Outer scope sees original x
        assert_eq!(ctx.lookup_value(x), Some(outer_def));
    }

    #[test]
    fn test_builtins() {
        let ctx = LowerContext::with_builtins();

        // Check builtin types are defined
        let int = Symbol::intern("Int");
        assert!(ctx.lookup_type(int).is_some());

        // Check builtin constructors are defined
        let true_con = Symbol::intern("True");
        assert!(ctx.lookup_constructor(true_con).is_some());

        // Check builtin functions are defined
        let map_fn = Symbol::intern("map");
        assert!(ctx.lookup_value(map_fn).is_some());
    }
}
