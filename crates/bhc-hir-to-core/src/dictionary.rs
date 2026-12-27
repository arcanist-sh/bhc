//! Type class dictionary construction and method selection.
//!
//! This module implements the dictionary-passing transformation for type classes.
//! During HIR-to-Core lowering, type class constraints are translated into
//! explicit dictionary parameters, and method calls become field selections
//! from dictionaries.
//!
//! ## Dictionary Representation
//!
//! A dictionary for a type class is represented as a tuple of method implementations.
//! For example, a class like:
//!
//! ```haskell
//! class Eq a where
//!   (==) :: a -> a -> Bool
//!   (/=) :: a -> a -> Bool
//! ```
//!
//! Has dictionaries represented as 2-tuples of functions.
//!
//! ## Instance Resolution
//!
//! When we encounter a constraint like `Eq Int`, we:
//! 1. Look up the `Eq Int` instance
//! 2. Construct a dictionary containing the method implementations
//! 3. Pass this dictionary where needed
//!
//! ## Superclass Dictionaries
//!
//! If a class has superclasses (e.g., `class Eq a => Ord a`), the dictionary
//! includes the superclass dictionaries as additional fields at the beginning.

use bhc_core::{self as core, Bind, Var, VarId};
use bhc_hir::DefId;
use bhc_index::Idx;
use bhc_intern::Symbol;
use bhc_span::Span;
use bhc_types::{Constraint, Kind, Scheme, Subst, Ty, TyCon, TyVar};
use rustc_hash::{FxHashMap, FxHashSet};

/// Information about an associated type in a class.
#[derive(Clone, Debug)]
pub struct AssocTypeInfo {
    /// The name of the associated type.
    pub name: Symbol,
    /// Additional type parameters beyond the class parameters.
    pub params: Vec<TyVar>,
    /// The result kind (usually `*`).
    pub kind: Kind,
    /// Optional default type definition.
    pub default: Option<Ty>,
}

/// Information about a type class for dictionary construction.
#[derive(Clone, Debug)]
pub struct ClassInfo {
    /// The class name.
    pub name: Symbol,
    /// Number of type parameters (1 for single-param, 2+ for multi-param).
    pub param_count: usize,
    /// Method names in order (defines dictionary field order).
    pub methods: Vec<Symbol>,
    /// Method type signatures.
    pub method_types: FxHashMap<Symbol, Scheme>,
    /// Superclass names.
    pub superclasses: Vec<Symbol>,
    /// For each entry in `superclasses`, which of this class's parameters it
    /// constrains, by index. `class Monad m => Stream s m t` records `[[1]]`.
    ///
    /// Empty means unknown, which keeps the historical behaviour of assuming
    /// the instance's FIRST type — right for a single-parameter class, and
    /// the reason a multi-parameter one looked its monad superclass up at the
    /// stream type and found nothing.
    pub superclass_params: Vec<Vec<usize>>,
    /// For each entry in `superclasses`, its argument types, with the class's
    /// parameter `j` written `class_param_placeholder(j)`: `class KnownNat
    /// (Size g) => Gen g` records `[[Size #0]]`. Empty when unknown.
    pub superclass_args: Vec<Vec<Ty>>,
    /// Default method implementations (method name -> `DefId`).
    pub defaults: FxHashMap<Symbol, DefId>,
    /// Associated type declarations.
    pub assoc_types: Vec<AssocTypeInfo>,
}

/// Information about a type class instance.
#[derive(Clone, Debug)]
pub struct InstanceInfo {
    /// The class being instantiated.
    pub class: Symbol,
    /// The instance types (e.g., `[Int]` for `instance Eq Int`,
    /// or `[Int, String]` for `instance Convert Int String`).
    pub instance_types: Vec<Ty>,
    /// Method implementations (method name -> `DefId`).
    pub methods: FxHashMap<Symbol, DefId>,
    /// Superclass instance types for resolving superclass dictionaries.
    pub superclass_instances: Vec<Ty>,
    /// Associated type implementations (assoc type name -> concrete type).
    pub assoc_type_impls: FxHashMap<Symbol, Ty>,
    /// Instance constraints (e.g., `Describable a` in `instance Describable a => Describable (Box a)`).
    /// These constraints require dictionaries to be passed to instance methods.
    pub instance_constraints: Vec<Constraint>,
}

impl InstanceInfo {
    /// Create a new single-parameter instance (most common case).
    #[must_use]
    pub fn new_single(class: Symbol, instance_type: Ty, methods: FxHashMap<Symbol, DefId>) -> Self {
        Self {
            class,
            instance_types: vec![instance_type],
            methods,
            superclass_instances: vec![],
            assoc_type_impls: FxHashMap::default(),
            instance_constraints: vec![],
        }
    }

    /// Create a new multi-parameter instance.
    #[must_use]
    pub fn new_multi(
        class: Symbol,
        instance_types: Vec<Ty>,
        methods: FxHashMap<Symbol, DefId>,
    ) -> Self {
        Self {
            class,
            instance_types,
            methods,
            superclass_instances: vec![],
            assoc_type_impls: FxHashMap::default(),
            instance_constraints: vec![],
        }
    }

    /// Create a new instance with associated types.
    #[must_use]
    pub fn new_with_assoc_types(
        class: Symbol,
        instance_types: Vec<Ty>,
        methods: FxHashMap<Symbol, DefId>,
        assoc_type_impls: FxHashMap<Symbol, Ty>,
    ) -> Self {
        Self {
            class,
            instance_types,
            methods,
            superclass_instances: vec![],
            assoc_type_impls,
            instance_constraints: vec![],
        }
    }

    /// Get the first instance type (for backward compatibility with single-param classes).
    #[must_use]
    pub fn first_type(&self) -> Option<&Ty> {
        self.instance_types.first()
    }

    /// Look up an associated type implementation.
    #[must_use]
    pub fn lookup_assoc_type(&self, name: Symbol) -> Option<&Ty> {
        self.assoc_type_impls.get(&name)
    }
}

/// An instance context with `Functor t` added for each `Traversable t` that
/// lacks one (closure IO model only, where `Functor` is dictionary-passed).
///
/// `Traversable` itself is not dictionary-passed, so a body generic in its
/// container — pandoc-types' `instance (Foldable t, Traversable t, Walkable a
/// b) => Walkable a (t b)` with `walk f = fmapDefault (walk f)` — had no way
/// to map: the builtin `fmap` guessed the functor from an unknown type. Its
/// `Functor` superclass, made a parameter of its own, carries the `fmap`.
/// Applied both where instance methods get their dictionary lambdas and where
/// instance dictionaries are built, so the slots line up.
#[must_use]
pub fn with_functor_from_traversable(constraints: &[Constraint]) -> Vec<Constraint> {
    let mut out = constraints.to_vec();
    if !bhc_types::io_closure_mode() {
        return out;
    }
    for c in constraints {
        if c.class.as_str() != "Traversable" {
            continue;
        }
        for superclass in ["Functor", "Foldable"] {
            let given = out
                .iter()
                .any(|o| o.class.as_str() == superclass && o.args == c.args);
            if !given && (superclass == "Functor" || foldable_dicts_enabled()) {
                out.push(Constraint::new_multi(
                    Symbol::intern(superclass),
                    c.args.clone(),
                    c.span,
                ));
            }
        }
    }
    out
}

/// Registry of classes and instances for dictionary construction.
#[derive(Clone, Debug, Default)]
pub struct ClassRegistry {
    /// Class information by name.
    pub classes: FxHashMap<Symbol, ClassInfo>,
    /// Parameterless newtypes over a builtin number (`CBool` → `Word8`),
    /// from their constructors. With dictionary-passed `Num`, such a type
    /// whose instance has no methods (newtype-derived in another module) is
    /// given the wrapped number's dictionary: the newtype is erased.
    pub num_newtype_reps: FxHashMap<Symbol, Ty>,
    /// The newtypes of this module whose `Num` instance is derived: it has
    /// methods here, which are still the wrapped number's.
    pub derived_num_newtypes: FxHashSet<Symbol>,
    /// Instances indexed by (class name, instance type hash).
    /// Since we can't use Ty as a key directly, we use a list and linear search.
    pub instances: FxHashMap<Symbol, Vec<InstanceInfo>>,
    /// Declared schemes of class methods that carry constraints of their
    /// OWN, beyond the class's (`query :: Monoid c => (a -> c) -> b -> c` in
    /// pandoc's `Walkable a b`), keyed by (class, method). The scheme's
    /// constraints are exactly those method-level ones; its type shares their
    /// variables, so matching it against an occurrence instantiates them.
    pub method_level: FxHashMap<(Symbol, Symbol), Scheme>,
    /// Type parameters of LOCALLY declared classes, the variables their
    /// `method_types` are written in. Instantiating a method's declared type
    /// at an instance head needs them.
    pub class_params: FxHashMap<Symbol, Vec<TyVar>>,
    /// A default implementation's own constraints, from its `default m ::
    /// ctx => t` signature (DefaultSignatures, BHC-BRIEF-0010), written in
    /// the class's parameter variables: `(Generic a, GDefault (Rep a))` for
    /// data-default's `def`. The default takes their dictionaries after the
    /// class's, and an instance using it supplies them at its type.
    pub default_constraints: FxHashMap<(Symbol, Symbol), Vec<Constraint>>,
    /// Functional dependencies by class, as (determining, determined)
    /// parameter indices: `MonadError e m | m -> e` is `[([1], [0])]`.
    /// A class absent here has no recorded dependencies.
    pub fundeps: ClassFunDeps,
}

/// Functional dependencies by class name, as (determining, determined)
/// parameter-index lists per dependency.
pub type ClassFunDeps = FxHashMap<Symbol, Vec<(Vec<usize>, Vec<usize>)>>;

/// Give `Monad`/`Applicative` constraints a runtime witness, so a
/// monad-polymorphic binding can dispatch `return`/`pure`.
///
/// Without one, codegen picks `return` from an AMBIENT transformer layer; a
/// binding polymorphic in its monad has no layer, falls back to
/// `TransformerLayer::IO`, and `lower_builtin_return` there is IDENTITY. So
/// `runParserT :: Monad m => ... -> m (Either ParseError a)` hands back a bare
/// `Right x`, and the caller's transformer bind reads that ADT's tag as a
/// function pointer (`blr 0x1`). See `VQ.hs`/`VR.hs` in the pandoc harness.
///
/// **On by default since 2026-08-28.** It was an opt-in experiment while two
/// defects made it worse than useless on real code: instance constraints were
/// dropped crossing a `.bhi` boundary, and a constrained occurrence could
/// select a dictionary for the wrong monad. With both fixed, a measurement on
/// DBs built from scratch under each setting showed it strictly better and
/// nowhere worse — pandoc sweep 197/221 with a byte-identical fail list under
/// both, e2e 211/0 under both, parsec probe battery 10/10 under both, and the
/// 24-probe parser ladder going 6 passing to 18. `readWithM`, the call
/// `readMarkdown` makes, runs correctly for the first time.
///
/// Set `BHC_MONAD_WITNESS=0` to opt back out.
pub(crate) fn monad_witness_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("BHC_MONAD_WITNESS") {
        Ok(v) => !matches!(v.as_str(), "0" | "off" | "false"),
        Err(_) => true,
    })
}

/// Whether `Foldable t =>` is passed as a dictionary: the function that lists
/// a container's elements ([`DictContext::foldable_dict`]), and `Traversable t
/// =>` as one with its `traverse` ([`DictContext::traversable_dict`]). Without it a
/// function over any `Foldable` walked every container as a list, and crashed
/// at a tree. `BHC_FOLDABLE_DICTS=0` opts out.
pub(crate) fn foldable_dicts_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        bhc_types::io_closure_mode()
            && !matches!(std::env::var("BHC_FOLDABLE_DICTS").as_deref(), Ok("0"))
    })
}

/// Builtin monad/value-family classes whose methods dispatch through the
/// resolved-type machinery (see `LowerContext::is_monad_family_class`).
pub(crate) const MONAD_FAMILY_CLASSES: &[&str] = &[
    "Functor",
    "Applicative",
    "Monad",
    "Alternative",
    "MonadPlus",
    "MonadFail",
    "Semigroup",
    "Monoid",
    // `Default`'s `def` is a bare result-type-determined value method, dispatched
    // by the same occurrence-type path as `mempty` (see the `is_value_class` set
    // in expr.rs). Gating that path requires membership here.
    "Default",
];

/// Builtin classes that are NOT user classes even when a `ClassInfo` is
/// registered for them (see `LowerContext::is_user_class`). Their methods
/// resolve through dedicated machinery (Show/Num/... codegen fast paths or
/// the monad-family dispatch), not user-class dictionary passing.
pub(crate) const BUILTIN_CLASS_NAMES: &[&str] = &[
    "Eq",
    "Ord",
    "Show",
    "Read",
    "Num",
    "Integral",
    "Fractional",
    "Floating",
    "Real",
    "RealFrac",
    "RealFloat",
    "Enum",
    "Bounded",
    "Functor",
    "Applicative",
    "Monad",
    "MonadFail",
    "MonadIO",
    "MonadTrans",
    "MonadReader",
    "MonadState",
    "MonadError",
    "MonadWriter",
    "Foldable",
    "Traversable",
    "Semigroup",
    "Monoid",
    "IsString",
    "Generic",
    "NFData",
    // Registered as builtin monad-family classes so their methods
    // (`<|>`, `mplus`) dispatch to user instances rather than being
    // treated as user classes (which would leave a bare reference
    // undispatched).
    "Alternative",
    "MonadPlus",
    // `def` dispatches through the value-class occurrence path, not user-class
    // dictionary passing; keep it out of the user-class set.
    "Default",
];

/// Whether `name` is one of `BUILTIN_CLASS_NAMES`. Under the closure IO
/// model the mtl classes (`MonadState`, `MonadIO`, ...) are library classes and
/// get ordinary dictionary passing (spec/BHC-BRIEF-0005).
pub fn is_builtin_class_name(name: &str) -> bool {
    // Under the closure IO model GHC.Generics is bundled Haskell
    // (BHC-BRIEF-0010): `Generic` is a class like any other.
    if name == "Generic" && bhc_types::io_closure_mode() {
        return false;
    }
    BUILTIN_CLASS_NAMES.contains(&name) && !bhc_types::is_library_transformer_name(name)
}

/// The representation suffix for a transformer whose methods depend on the
/// layer beneath it. Mirrors the copy in `resolve_dictionary`: `ExceptT e
/// (StateT s m)` needs `_st`, because its methods thread the state.
fn inner_layer_suffix(ty: &Ty) -> Option<&'static str> {
    fn head_con(ty: &Ty) -> Option<&bhc_types::TyCon> {
        match ty {
            Ty::Con(tc) => Some(tc),
            Ty::App(f, _) => head_con(f),
            _ => None,
        }
    }
    // `T a m` is App(App(Con T, a), m): the inner monad is the outer argument.
    let Ty::App(f, inner) = ty else {
        return None;
    };
    let is_except_t = matches!(f.as_ref(), Ty::App(g, _)
        if matches!(head_con(g), Some(tc) if tc.name.as_str() == "ExceptT"));
    if !is_except_t {
        return None;
    }
    match head_con(inner)?.name.as_str() {
        "StateT" => Some("_st"),
        _ => None,
    }
}

/// Whether two types share a head constructor, with a type variable matching
/// only another type variable.
fn same_head(a: &Ty, b: &Ty) -> bool {
    fn head(ty: &Ty) -> &Ty {
        match ty {
            Ty::App(f, _) => head(f),
            other => other,
        }
    }
    match (head(a), head(b)) {
        (Ty::Con(x), Ty::Con(y)) => x.name == y.name,
        (Ty::Var(_), Ty::Var(_)) => true,
        _ => false,
    }
}

impl ClassRegistry {
    /// Create a new empty registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The builtin number `ty` is a newtype over (see `num_newtype_reps`),
    /// directly or through further newtypes (`newtype Fd = Fd CInt`), when
    /// none of them has a `Num` instance with methods of its own.
    #[must_use]
    pub fn num_newtype_rep(&self, ty: &Ty) -> Option<Ty> {
        let mut current = ty.clone();
        let mut seen: Vec<Symbol> = Vec::new();
        loop {
            let Ty::Con(tc) = &current else {
                return None;
            };
            // `newtype T = T T` has no number in it.
            if seen.contains(&tc.name) {
                return None;
            }
            seen.push(tc.name);
            let rep = self.num_newtype_reps.get(&tc.name)?.clone();
            if !self.derived_num_newtypes.contains(&tc.name)
                && self
                    .resolve_instance(Symbol::intern("Num"), &current)
                    .is_some_and(|(inst, _)| !inst.methods.is_empty())
            {
                return None;
            }
            if builtin_num_type(&rep) {
                return Some(rep);
            }
            current = rep;
        }
    }

    /// The parameter positions of `class` that its functional dependencies
    /// determine once the positions in `fixed` are known (the closure, not
    /// including `fixed` itself). `None` when the class has no recorded
    /// dependencies, so callers can keep their previous behaviour.
    #[must_use]
    pub fn determined_positions(&self, class: Symbol, fixed: &[usize]) -> Option<Vec<usize>> {
        let deps = self.fundeps.get(&class).filter(|d| !d.is_empty())?;
        let mut known: Vec<usize> = fixed.to_vec();
        loop {
            let before = known.len();
            for (from, to) in deps {
                if from.iter().all(|f| known.contains(f)) {
                    for t in to {
                        if !known.contains(t) {
                            known.push(*t);
                        }
                    }
                }
            }
            if known.len() == before {
                break;
            }
        }
        Some(known.into_iter().filter(|k| !fixed.contains(k)).collect())
    }

    /// [`Self::constraint_needs_dict_param`] for a constraint of an
    /// instance of `instance_class`'s context. `Show` there takes a
    /// descriptor-backed dictionary (BHC-BRIEF-0011) except in the instances
    /// of the classes bhc dispatches by type (`Show`, `Eq`, `Ord`, `Read`),
    /// whose methods `print` and `==` call with none: those see their type
    /// arguments through descriptors (BHC-BRIEF-0008, -0009).
    #[must_use]
    pub fn instance_context_needs_dict_param(
        &self,
        instance_class: Symbol,
        class_name: Symbol,
    ) -> bool {
        if (is_desc_dict_class(class_name.as_str()) || class_name.as_str() == "Read")
            && builtin_show_dicts_enabled()
        {
            return !matches!(instance_class.as_str(), "Show" | "Eq" | "Ord" | "Read");
        }
        self.constraint_needs_dict_param(class_name)
    }

    /// Whether an instance-declaration constraint of this class becomes a
    /// runtime dictionary parameter on the instance's methods.
    ///
    /// This predicate MUST be used both when wrapping instance-method bodies
    /// in dictionary lambdas (instance lowering in `LowerContext`) and when
    /// applying `constraint_dicts` in `construct_dictionary`, so a method's
    /// dict-lambda arity always matches the dictionaries applied to it.
    /// User-defined classes count, and so do the builtin VALUE classes
    /// (Semigroup/Monoid): e.g.
    /// `instance (Semigroup a, Monoid a) => Monoid (Future s a)` needs the
    /// `Monoid a` dict so `mempty = return mempty` selects the inner `mempty`
    /// from the constraint dictionary instead of looping on its own instance.
    ///
    /// `Monad` and `Applicative` count when the monad witness is on, which it
    /// is by default — see `monad_witness_enabled`. The rest of the monadic
    /// family (Functor, Alternative, MonadPlus, ...) still does not: monadic
    /// ops on those constraint tyvars keep the builtin codegen fast path.
    ///
    /// Counting `Monad` used to be actively harmful, which is why it was long
    /// gated off. Wrapping e.g. parsec's `instance Monad m => Stream [tok] m
    /// tok` in a Monad dict lambda makes `uncons`'s `return` resolve via the
    /// dict — but the dict was a null placeholder, so every token read
    /// crashed. That had two causes, both since fixed: instance constraints
    /// were not serialized into `.bhi`, so a consumer rebuilt the dict with
    /// the wrong arity, and a constrained occurrence could select a dictionary
    /// for the wrong monad.
    #[must_use]
    pub fn constraint_needs_dict_param(&self, class_name: Symbol) -> bool {
        let name = class_name.as_str();
        // `MonadFail` too: `readColourName :: MonadFail m => String -> m
        // (Colour a)` (colour) fails in whatever monad it is used at.
        if name == "Storable" {
            return true;
        }
        if monad_witness_enabled() && matches!(name, "Monad" | "Applicative" | "MonadFail") {
            return true;
        }
        // Under the closure IO model `Functor` too: the transformers library's
        // `instance Functor m => Functor (StateT s m)` maps through the inner
        // functor's `fmap` (spec/BHC-BRIEF-0005).
        if bhc_types::io_closure_mode() && name == "Functor" {
            return true;
        }
        // And `Alternative` (spec/BHC-BRIEF-0011 step 3): `instance
        // Alternative f => Semigroup (Alt f a)` chooses with the inner `<|>`.
        // `MonadPlus` likewise: `instance MonadPlus m => ArrowZero (Kleisli
        // m)` fails with the inner `mzero`.
        if bhc_types::io_closure_mode() && matches!(name, "Alternative" | "MonadPlus") {
            return true;
        }
        // `Foldable`: its dictionary lists the container's elements
        // ([`DictContext::foldable_dict`]).
        if matches!(name, "Foldable" | "Traversable") && foldable_dicts_enabled() {
            return true;
        }
        // `Typeable`: its dictionary is the type's runtime representation
        // ([`typeable_rep`]), which `cast` and `gcast1` compare (#185).
        if name == "Typeable" {
            return true;
        }
        // `KnownNat`: its dictionary is the number ([`known_nat_value`]).
        if name == "KnownNat" {
            return true;
        }
        if bhc_types::numeric_class_dict_passed(name) {
            return true;
        }
        matches!(name, "Semigroup" | "Monoid")
            || (!is_builtin_class_name(name) && self.lookup_class(class_name).is_some())
    }

    /// Register a type class.
    pub fn register_class(&mut self, info: ClassInfo) {
        self.classes.insert(info.name, info);
    }

    /// Register a type class instance.
    pub fn register_instance(&mut self, mut info: InstanceInfo) {
        info.instance_constraints = with_functor_from_traversable(&info.instance_constraints);
        self.instances.entry(info.class).or_default().push(info);
    }

    /// Rewrite the method `DefId`s of every registered instance through `f`
    /// (given the method name and its current `DefId`).
    pub fn remap_instance_methods(&mut self, mut f: impl FnMut(Symbol, DefId) -> DefId) {
        for instances in self.instances.values_mut() {
            for inst in instances {
                for (name, def_id) in inst.methods.iter_mut() {
                    *def_id = f(*name, *def_id);
                }
            }
        }
    }

    /// Look up a class by name.
    #[must_use]
    pub fn lookup_class(&self, name: Symbol) -> Option<&ClassInfo> {
        self.classes.get(&name)
    }

    /// Resolve an instance for a class and a single concrete type.
    ///
    /// This is a convenience method for single-parameter type classes.
    /// Returns the instance info and the substitution binding type variables.
    #[must_use]
    pub fn resolve_instance(&self, class: Symbol, ty: &Ty) -> Option<(&InstanceInfo, Subst)> {
        self.resolve_instance_multi(class, std::slice::from_ref(ty))
    }

    /// Resolve an instance for a class with multiple type arguments.
    ///
    /// For example, `resolve_instance_multi("Convert", &[Int, String])` would
    /// find `instance Convert Int String`.
    ///
    /// Returns both the instance and a substitution mapping type variables
    /// in the instance head to concrete types. For example, matching
    /// `instance Eq a => Eq [a]` against `Eq [Int]` returns the substitution
    /// `{a -> Int}`.
    #[must_use]
    pub fn resolve_instance_multi(
        &self,
        class: Symbol,
        types: &[Ty],
    ) -> Option<(&InstanceInfo, Subst)> {
        let instances = self.instances.get(&class);
        let instances = instances?;

        // Most specific first. A VARIABLE-headed instance head matches
        // anything, so whichever such instance is registered first would
        // otherwise answer for every type: pandoc's `getCommonState` at
        // `ParsecT Sources ParserState m` picked up a `PandocMonad`
        // instance that is not ParsecT's, and the parser ran an action
        // belonging to another monad. Require the head constructors to
        // agree first, then fall back to the permissive match.
        //
        // `String` is tried a second time as `[Char]` before any permissive
        // match. It is the language's own synonym, so an occurrence carries
        // whichever spelling the source used, while the instance is declared at
        // the list: `Semigroup String` agreed with no head, fell through to the
        // permissive pass, and matched a variable-headed instance with no
        // methods — a dictionary whose `<>` was `error "No implementation for
        // method"`. Only `String`, and only as a second try: other synonyms
        // carry instances of their own (`instance Semigroup Inlines` is keyed at
        // `Inlines`), which an unconditional expansion would miss.
        let normalized: Vec<Ty> = types.iter().map(string_as_char_list).collect();
        let spellings: &[&[Ty]] = if normalized.as_slice() == types {
            &[types]
        } else {
            &[types, &normalized]
        };
        for require_head in [true, false] {
            for tys in spellings {
                for inst in instances {
                    if require_head && !instance_heads_agree(&inst.instance_types, tys) {
                        continue;
                    }
                    if let Some(subst) = types_match_multi(&inst.instance_types, tys) {
                        return Some((inst, subst));
                    }
                }
            }
        }
        None
    }

    /// Get all method names for a class in order.
    #[must_use]
    pub fn class_methods(&self, class: Symbol) -> Vec<Symbol> {
        self.classes
            .get(&class)
            .map(|c| c.methods.clone())
            .unwrap_or_default()
    }

    /// Get superclasses for a class.
    #[must_use]
    pub fn superclasses(&self, class: Symbol) -> Vec<Symbol> {
        self.classes
            .get(&class)
            .map(|c| c.superclasses.clone())
            .unwrap_or_default()
    }

    /// Get associated types for a class.
    #[must_use]
    pub fn class_assoc_types(&self, class: Symbol) -> Vec<Symbol> {
        self.classes
            .get(&class)
            .map(|c| c.assoc_types.iter().map(|at| at.name).collect())
            .unwrap_or_default()
    }

    /// Look up which class defines an associated type.
    #[must_use]
    pub fn lookup_assoc_type_class(&self, assoc_name: Symbol) -> Option<Symbol> {
        for (class_name, class_info) in &self.classes {
            for assoc in &class_info.assoc_types {
                if assoc.name == assoc_name {
                    return Some(*class_name);
                }
            }
        }
        None
    }

    /// Get information about an associated type.
    #[must_use]
    pub fn lookup_assoc_type(&self, assoc_name: Symbol) -> Option<&AssocTypeInfo> {
        for class_info in self.classes.values() {
            for assoc in &class_info.assoc_types {
                if assoc.name == assoc_name {
                    return Some(assoc);
                }
            }
        }
        None
    }

    /// Resolve an associated type for a given instance.
    ///
    /// Given an associated type name and concrete type arguments, looks up
    /// the matching instance and returns the concrete type that the associated
    /// type resolves to.
    ///
    /// For example, `resolve_assoc_type("Elem", &[List Int])` would return `Int`
    /// if there's an instance `instance Collection [a] where type Elem [a] = a`.
    #[must_use]
    pub fn resolve_assoc_type(&self, assoc_name: Symbol, types: &[Ty]) -> Option<Ty> {
        // Find which class defines this associated type
        let class_name = self.lookup_assoc_type_class(assoc_name)?;

        // Find the matching instance and get the substitution
        let (instance, subst) = self.resolve_instance_multi(class_name, types)?;

        // Look up the associated type implementation
        if let Some(ty) = instance.assoc_type_impls.get(&assoc_name) {
            // Apply the substitution to get the concrete type
            return Some(subst.apply(ty));
        }

        // Check for default (also apply substitution)
        let assoc_info = self.lookup_assoc_type(assoc_name)?;
        assoc_info.default.as_ref().map(|ty| subst.apply(ty))
    }
}

use bhc_types::types_match_multi;

/// Whether every instance-head argument names the same type CONSTRUCTOR as the
/// corresponding query argument. An instance head that is a bare variable does
/// not agree — it matches everything, and is only reached on the second,
/// permissive pass. See `resolve_instance_multi`.
fn instance_heads_agree(inst_tys: &[Ty], tys: &[Ty]) -> bool {
    fn head_con(ty: &Ty) -> Option<Symbol> {
        let mut cur = ty;
        while let Ty::App(f, _) = cur {
            cur = f;
        }
        match cur {
            Ty::Con(c) => Some(c.name),
            Ty::List(_) => Some(Symbol::intern("[]")),
            _ => None,
        }
    }
    inst_tys.len() == tys.len()
        && inst_tys
            .iter()
            .zip(tys)
            .all(|(i, t)| match (head_con(i), head_con(t)) {
                (Some(a), Some(b)) => a == b,
                // The query says nothing: any instance may still answer.
                (_, None) => true,
                // A variable-headed instance is the less specific choice.
                (None, Some(_)) => false,
            })
}

/// Above every other range of variable ids (see `LowerContext::new`).
const FIRST_DICT_VAR_ID: u32 = 1_000_000_000;

thread_local! {
    /// Numbers the variables of the dictionaries of one module. Each
    /// [`DictContext`] counted from 1000 before, so two dictionaries in one
    /// function had variables of the same id, and the specializer took one's
    /// parameter for the other's known dictionary.
    static FRESH_DICT_VAR: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Starts the numbering again for the next module, so that a module compiles
/// to the same code whatever was compiled before it.
pub(crate) fn reset_fresh_dict_vars() {
    FRESH_DICT_VAR.with(|next| next.set(0));
}

/// Context for dictionary construction during lowering.
pub struct DictContext<'a> {
    /// The class registry.
    pub registry: &'a ClassRegistry,
    /// Generated dictionary bindings to be added to the module.
    pub dict_bindings: Vec<Bind>,
    /// Cache of already-constructed dictionaries (class, type) -> Var.
    dict_cache: FxHashMap<(Symbol, String), Var>,
    /// Optional variable map for looking up registered variable names.
    /// When set, `method_reference` uses the registered name instead of the
    /// instance method name, which is important for instance methods that
    /// have been renamed (e.g., `$instance_describe_Color`).
    var_map: Option<FxHashMap<DefId, Var>>,
    /// Which representation a builtin transformer's methods should use, chosen
    /// from the FULL instance type before construction starts.
    ///
    /// ExceptT's runtime representation depends on the layer beneath it — over
    /// StateT a computation threads the state, plain it does not — and a
    /// dictionary slot cannot read that from codegen's ambient transformer
    /// stack, because the wrapper for a given method NAME is generated once per
    /// module under whatever layer happened to be current. So the variant
    /// travels in the name: `ExceptT.pure` vs `ExceptT_st.pure`.
    transformer_variant: Option<&'static str>,
    /// Nesting of `get_dictionary`: an instance context that leads back to
    /// itself through ever-different types never terminates otherwise.
    depth: u32,
    /// Dictionaries in scope at the construction site, with the constraint
    /// arguments each is for.
    ///
    /// A superclass slot can only be built from an instance when the type is
    /// concrete. `readWithM :: Monad m => …` constructs `Stream Sources m
    /// Char` while `m` is still ITS OWN variable, so the `Monad m` superclass
    /// resolved to nothing and the slot became a null placeholder — and
    /// `runPT`, which now selects its methods from that dictionary, read a
    /// field off null. But `readWithM` HAS a `Monad m` dictionary in scope, for
    /// exactly that `m`. This is how it reaches the slot.
    scope_dicts: Vec<(Symbol, Vec<Ty>, Var)>,
    /// Dictionaries reachable from one in scope by SUPERCLASS selection, as
    /// (superclass, arguments, base dictionary, field-index path).
    ///
    /// `scope_dicts` above only covers the classes a binding is constrained by
    /// directly. `myRead :: PandocMonad m => …` builds `Stream Sources m Char`,
    /// whose `Monad m` slot has no instance to come from because `m` is still a
    /// variable — and no `Monad` dictionary is in scope either, only
    /// `PandocMonad`, which HAS Monad as a superclass. Without this the slot
    /// stayed a null placeholder and `runPT` read a field off it.
    scope_super_dicts: Vec<(Symbol, Vec<Ty>, Var, Vec<usize>)>,
    /// The module's type synonyms, expanded in a requested constraint's
    /// arguments: `MonadState StdGen (State StdGen)`, an instance context at
    /// a type the checker left as written, matched no `StateT` instance, and
    /// random's `StatefulGen (StateGenM g) m` dictionary got a null slot.
    aliases: Option<&'a FxHashMap<Symbol, (Vec<bhc_types::TyVar>, Ty)>>,
}

impl<'a> DictContext<'a> {
    /// Create a new dictionary context.
    #[must_use]
    pub fn new(registry: &'a ClassRegistry) -> Self {
        Self {
            registry,
            dict_bindings: Vec::new(),
            dict_cache: FxHashMap::default(),
            var_map: None,
            transformer_variant: None,
            depth: 0,
            scope_dicts: Vec::new(),
            scope_super_dicts: Vec::new(),
            aliases: None,
        }
    }

    /// Expand the module's type synonyms in requested constraints (see
    /// `aliases`).
    #[must_use]
    pub fn with_aliases(
        mut self,
        aliases: &'a FxHashMap<Symbol, (Vec<bhc_types::TyVar>, Ty)>,
    ) -> Self {
        self.aliases = Some(aliases);
        self
    }

    /// Create a new dictionary context with a variable map for name resolution.
    #[must_use]
    pub fn new_with_var_map(registry: &'a ClassRegistry, var_map: FxHashMap<DefId, Var>) -> Self {
        Self {
            registry,
            dict_bindings: Vec::new(),
            dict_cache: FxHashMap::default(),
            var_map: Some(var_map),
            transformer_variant: None,
            depth: 0,
            scope_dicts: Vec::new(),
            scope_super_dicts: Vec::new(),
            aliases: None,
        }
    }

    /// Offer the dictionaries in scope at the construction site, so a
    /// superclass slot that cannot be built from an instance can still be
    /// filled. See `scope_dicts`.
    pub fn set_scope_dicts(&mut self, dicts: Vec<(Symbol, Vec<Ty>, Var)>) {
        self.scope_dicts = dicts;
    }

    /// The full arguments of the ONE instance of multi-parameter `class` whose
    /// last argument fits the last of `args`, when the instance pins every
    /// other argument (the class's fundep: `MonadError e m | m -> e`).
    /// `args` may be just that last argument (a superclass slot records only
    /// it). `None` when no such instance, more than one, or one that leaves
    /// an earlier argument a variable (`MonadError e (StateT s m)`).
    fn fill_by_unique_instance(&self, class: Symbol, args: &[Ty]) -> Option<Vec<Ty>> {
        let target = args.last()?;
        let mut fits = self
            .registry
            .instances
            .get(&class)?
            .iter()
            .filter_map(|inst| {
                let (last, _) = inst.instance_types.split_last()?;
                if inst.instance_types.len() < 2
                    || !instance_heads_agree(
                        std::slice::from_ref(last),
                        std::slice::from_ref(target),
                    )
                {
                    return None;
                }
                let s =
                    types_match_multi(std::slice::from_ref(last), std::slice::from_ref(target))?;
                Some(
                    inst.instance_types
                        .iter()
                        .map(|t| s.apply(t))
                        .collect::<Vec<_>>(),
                )
            });
        let filled = fits.next()?;
        if fits.next().is_some()
            || filled[..filled.len() - 1]
                .iter()
                .any(crate::context::has_type_variables)
        {
            return None;
        }
        Some(filled)
    }

    /// A dictionary in scope at the construction site for this very
    /// constraint, matched by HEAD so `m` lines up with `m` and never with a
    /// different monad.
    ///
    /// An instance's OWN constraint often stays a variable: building
    /// `PandocMonad (ParsecT s st m)` needs `PandocMonad m`, which no instance
    /// can supply — but the enclosing binding is constrained by exactly that
    /// and holds the dictionary. Without this the slot was a null placeholder
    /// and every method the instance defines through it read a field off null.
    fn dict_in_scope_by_head(&self, constraint: &Constraint, span: Span) -> Option<core::Expr> {
        let matches = |class: &Symbol, args: &Vec<Ty>| {
            *class == constraint.class
                && args.len() == constraint.args.len()
                && args
                    .iter()
                    .zip(&constraint.args)
                    .all(|(a, b)| same_head(a, b))
        };
        if let Some((_, _, var)) = self
            .scope_dicts
            .iter()
            .find(|(class, args, _)| matches(class, args))
        {
            return Some(core::Expr::Var(var.clone(), span));
        }
        // A superclass reached from a single-parameter holder records only
        // the holder's parameter: `PandocMonad m`'s `MonadError PandocError m`
        // is offered as `[m]`. Match it on the wanted LAST argument (the
        // position that parameter stands for), or the StateT instance's
        // `MonadError e m` context inside a `PandocMonad m =>` function was a
        // null placeholder and its `catchError` jumped through it.
        let matches_last = |class: &Symbol, args: &Vec<Ty>| {
            *class == constraint.class
                && args.len() == 1
                && constraint.args.len() > 1
                && constraint
                    .args
                    .last()
                    .is_some_and(|want| same_head(&args[0], want))
        };
        let (_, _, base, path) = self
            .scope_super_dicts
            .iter()
            .find(|(class, args, _, _)| matches(class, args))
            .or_else(|| {
                self.scope_super_dicts
                    .iter()
                    .find(|(class, args, _, _)| matches_last(class, args))
            })?;
        let mut cur = core::Expr::Var(base.clone(), span);
        for idx in path {
            cur = core::Expr::App(
                Box::new(core::Expr::Var(
                    Var {
                        name: Symbol::intern(&format!("$sel_{idx}")),
                        id: VarId::new(0),
                        ty: Ty::Error,
                        checked_ty: Ty::Error,
                    },
                    span,
                )),
                Box::new(cur),
                span,
            );
        }
        Some(cur)
    }

    /// Offer the dictionaries reachable from one in scope by superclass
    /// selection. See `scope_super_dicts`.
    pub fn set_scope_super_dicts(&mut self, dicts: Vec<(Symbol, Vec<Ty>, Var, Vec<usize>)>) {
        self.scope_super_dicts = dicts;
    }

    /// Select the representation for builtin transformer methods in the
    /// dictionaries this context builds. See `transformer_variant`.
    pub fn set_transformer_variant(&mut self, variant: Option<&'static str>) {
        self.transformer_variant = variant;
    }

    /// Take ownership of the generated dictionary bindings.
    ///
    /// These bindings define intermediate dictionaries that were constructed
    /// during dictionary resolution. They should be added to the enclosing
    /// let expression or module bindings.
    pub fn take_bindings(&mut self) -> Vec<Bind> {
        std::mem::take(&mut self.dict_bindings)
    }

    /// Generate a fresh variable.
    fn fresh_var(&mut self, prefix: &str, ty: Ty, _span: Span) -> Var {
        let number = FRESH_DICT_VAR.with(|next| next.replace(next.get() + 1));
        let name = Symbol::intern(&format!("{prefix}_{number}"));
        let checked_ty = bhc_core::fresh_checked_ty(prefix, &ty);
        Var {
            name,
            id: VarId::new((FIRST_DICT_VAR_ID + number) as usize),
            ty,
            checked_ty,
        }
    }

    /// A type variable for a compiler-generated binder's checked type. Only
    /// its being a variable matters ([`bhc_core::Rep::Polymorphic`]), so one
    /// id serves, far above any the type checker hands out. It must not draw
    /// on [`FRESH_DICT_VAR`]: that numbers the variables themselves.
    fn synthetic_ty_var(slot: u32) -> Ty {
        Ty::Var(TyVar::new(0xFFE0_0000 + slot, Kind::Star))
    }

    /// A fresh variable for a value at a type variable: an argument of a
    /// class default (`x` in `x <$ p`).
    fn fresh_poly_var(&mut self, prefix: &str, span: Span) -> Var {
        self.fresh_var(prefix, Ty::Error, span)
            .with_checked_ty(Self::synthetic_ty_var(0))
    }

    /// A fresh variable for a value of an applied type `f a` with both
    /// unknown: an operand of `>>`, `*>`, `<$`.
    fn fresh_applied_var(&mut self, prefix: &str, span: Span) -> Var {
        let ty = Ty::App(
            Box::new(Self::synthetic_ty_var(1)),
            Box::new(Self::synthetic_ty_var(0)),
        );
        self.fresh_var(prefix, Ty::Error, span).with_checked_ty(ty)
    }

    /// Get or create a dictionary for a constraint with concrete type(s).
    ///
    /// For single-parameter classes like `Num Int`, this returns a variable
    /// bound to the `Num Int` dictionary instance.
    ///
    /// For multi-parameter classes like `Convert Int String`, all type
    /// arguments are used to resolve the instance.
    ///
    /// For polymorphic instances like `instance Eq a => Eq [a]`, matching
    /// against `Eq [Int]` will:
    /// 1. Find the instance with substitution `{a -> Int}`
    /// 2. Apply the substitution to get the superclass constraint `Eq Int`
    /// 3. Recursively construct the `Eq Int` dictionary
    pub fn get_dictionary(&mut self, constraint: &Constraint, span: Span) -> Option<core::Expr> {
        if let Some(aliases) = self.aliases.filter(|a| !a.is_empty()) {
            let expanded: Vec<Ty> = constraint
                .args
                .iter()
                .map(|t| crate::context::expand_aliases_in(aliases, t, 0, false))
                .collect();
            if expanded != constraint.args {
                let mut constraint = constraint.clone();
                constraint.args = expanded;
                return self.get_dictionary_expanded(&constraint, span);
            }
        }
        self.get_dictionary_expanded(constraint, span)
    }

    fn get_dictionary_expanded(
        &mut self,
        constraint: &Constraint,
        span: Span,
    ) -> Option<core::Expr> {
        // Need at least one type argument
        if constraint.args.is_empty() {
            return None;
        }

        // Check cache first - use all type args for the key
        let cache_key = (constraint.class, format!("{:?}", constraint.args));
        if let Some(var) = self.dict_cache.get(&cache_key) {
            return Some(core::Expr::Var(var.clone(), span));
        }
        if constraint.class.as_str() == "Typeable" {
            let scope = typeable_scope_of_vars(&self.scope_dicts, span);
            return typeable_rep(&constraint.args[0], &scope, span).map(|rep| rep.into_expr(span));
        }
        if constraint.class.as_str() == "KnownNat" {
            return known_nat_value(&constraint.args[0], &self.scope_dicts, span);
        }
        if constraint.class.as_str() == "Foldable" && foldable_dicts_enabled() {
            return Some(self.foldable_dict(&constraint.args[0], span));
        }
        if constraint.class.as_str() == "Traversable" && foldable_dicts_enabled() {
            return Some(self.traversable_dict(&constraint.args[0], span));
        }
        if is_builtin_exception_class(self.registry, constraint)
            && !matches!(constraint.args[0], Ty::Var(_))
        {
            let ty = constraint.args[0].clone();
            let show = self.get_dictionary(
                &Constraint::new(Symbol::intern("Show"), ty.clone(), span),
                span,
            );
            let scope = typeable_scope_of_vars(&self.scope_dicts, span);
            return Some(exception_dict(&ty, &scope, show, span));
        }
        if let Some(dict) = self.generic_metadata_dict(constraint, span) {
            return Some(dict);
        }
        // A descriptor-backed Show dictionary at a concrete type
        // (BHC-BRIEF-0011); one with type variables comes from scope.
        // A type with variables here has no scope to take them from: the
        // unknown type's descriptor, never a missing dictionary.
        let class_in_scope = self
            .scope_dicts
            .iter()
            .any(|(c, _, _)| *c == constraint.class);
        let concrete = constraint
            .args
            .first()
            .is_some_and(|t| t.free_vars().is_empty());
        if is_desc_dict_class(constraint.class.as_str())
            && builtin_show_dicts_enabled()
            && (concrete || !class_in_scope)
        {
            let ty = match constraint.args.first() {
                Some(t) if concrete => t.clone(),
                _ => Ty::Error,
            };
            let mut fresh = |n: &str| self.fresh_var(n, Ty::Error, span);
            return desc_dict_expr(
                constraint.class.as_str(),
                type_desc_of(ty, span),
                &mut fresh,
                span,
            );
        }

        // A builtin number's `Num` dictionary, with each method typed at the
        // number (BHC-BRIEF-0011): the instance's untyped builtins compute
        // as `Int` whatever the type (`instance Num a => Num (Poly a)` at
        // `Poly Integer`).
        if constraint.class.as_str() == "Num" && num_dicts_enabled() {
            let rep = constraint
                .args
                .first()
                .and_then(|t| self.registry.num_newtype_rep(t));
            if let Some(t) = rep.or_else(|| {
                constraint
                    .args
                    .first()
                    .filter(|t| builtin_num_type(t))
                    .cloned()
            }) {
                let dict_expr =
                    builtin_num_dict(&t, &mut |n, ty| self.fresh_var(n, ty, span), span);
                let dict_var = self.fresh_var("$dictNum", Ty::Error, span);
                self.dict_bindings
                    .push(Bind::NonRec(dict_var.clone(), Box::new(dict_expr)));
                self.dict_cache.insert(cache_key, dict_var.clone());
                return Some(core::Expr::Var(dict_var, span));
            }
        }
        if matches!(constraint.class.as_str(), "Real" | "Integral")
            && bhc_types::integral_dicts_enabled()
        {
            let real = constraint.class.as_str() == "Real";
            if let Some(t) = constraint
                .args
                .first()
                .filter(|t| {
                    if real {
                        builtin_num_type(t)
                    } else {
                        builtin_integral_type(t)
                    }
                })
                .cloned()
            {
                let mut fresh = |n: &str, ty: Ty| self.fresh_var(n, ty, span);
                let dict_expr = if real {
                    builtin_real_dict(&t, &mut fresh, span)
                } else {
                    builtin_integral_dict(&t, &mut fresh, span)
                };
                if let Some(dict_expr) = dict_expr {
                    let dict_var = self.fresh_var(
                        &format!("$dict{}", constraint.class.as_str()),
                        Ty::Error,
                        span,
                    );
                    self.dict_bindings
                        .push(Bind::NonRec(dict_var.clone(), Box::new(dict_expr)));
                    self.dict_cache.insert(cache_key, dict_var.clone());
                    return Some(core::Expr::Var(dict_var, span));
                }
            }
        }
        if constraint.class.as_str() == "Fractional" && bhc_types::fractional_dicts_enabled() {
            if let Some(t) = constraint
                .args
                .first()
                .filter(|t| builtin_fractional_type(t))
                .cloned()
            {
                let dict_expr =
                    builtin_fractional_dict(&t, &mut |n, ty| self.fresh_var(n, ty, span), span);
                let dict_var = self.fresh_var("$dictFractional", Ty::Error, span);
                self.dict_bindings
                    .push(Bind::NonRec(dict_var.clone(), Box::new(dict_expr)));
                self.dict_cache.insert(cache_key, dict_var.clone());
                return Some(core::Expr::Var(dict_var, span));
            }
        }
        if let Some(dict_expr) = self.maybe_monoid_dict(constraint, span) {
            let dict_var = self.fresh_var(
                &format!("$dict{}_Maybe", constraint.class.as_str()),
                Ty::Error,
                span,
            );
            self.dict_bindings
                .push(Bind::NonRec(dict_var.clone(), Box::new(dict_expr)));
            self.dict_cache.insert(cache_key, dict_var.clone());
            return Some(core::Expr::Var(dict_var, span));
        }

        // Try to resolve the instance using all type arguments
        // This returns both the instance and a substitution mapping type variables
        // to concrete types (e.g., {a -> Int} when matching Eq [a] against Eq [Int])
        let (instance, subst) = self
            .registry
            .resolve_instance_multi(constraint.class, &constraint.args)?;
        let class = self.registry.lookup_class(constraint.class)?;

        // Construct the dictionary, applying the substitution to resolve
        // type variables in superclass constraints
        const MAX_DICT_DEPTH: u32 = 64;
        if self.depth >= MAX_DICT_DEPTH {
            if std::env::var_os("BHC_DBG_DICTDEPTH").is_some() {
                eprintln!(
                    "[dict-depth] giving up at {} {:?}",
                    constraint.class.as_str(),
                    constraint.args
                );
            }
            return None;
        }
        self.depth += 1;
        let dict_expr = self.construct_dictionary(class, instance, &subst, span);
        self.depth -= 1;
        let dict_expr = dict_expr?;

        // Create a variable for this dictionary and cache it
        let type_names: Vec<String> = constraint.args.iter().map(type_name).collect();
        let dict_var = self.fresh_var(
            &format!(
                "$dict{}_{}",
                constraint.class.as_str(),
                type_names.join("_")
            ),
            Ty::Error, // Dictionary type
            span,
        );

        // Add binding for the dictionary
        self.dict_bindings
            .push(Bind::NonRec(dict_var.clone(), Box::new(dict_expr)));

        self.dict_cache.insert(cache_key, dict_var.clone());
        Some(core::Expr::Var(dict_var, span))
    }

    /// The `Foldable` dictionary of the container `ty`: the function from a
    /// container to the list of its elements. Every fold is a fold of that
    /// list, so the class's other methods need no slot.
    ///
    /// A container nothing is known of is taken to be a list, which is what
    /// the builtin folds do with it.
    fn foldable_dict(&mut self, ty: &Ty, span: Span) -> core::Expr {
        let named = |name: &str| {
            core::Expr::Var(
                Var {
                    name: Symbol::intern(name),
                    id: VarId::new(0),
                    ty: Ty::Error,
                    checked_ty: Ty::Error,
                },
                span,
            )
        };
        let app = |f: core::Expr, x: core::Expr| core::Expr::App(Box::new(f), Box::new(x), span);
        if matches!(ty, Ty::Var(_)) {
            let constraint = Constraint::new(Symbol::intern("Foldable"), ty.clone(), span);
            if let Some(dict) = self.dict_in_scope_by_head(&constraint, span) {
                return dict;
            }
        }
        let c = self.fresh_var("$foldable_c", Ty::Error, span);
        let container = core::Expr::Var(c.clone(), span);
        let singleton = |x: core::Expr| app(app(named(":"), x), named("[]"));
        let mut head = ty;
        while let Ty::App(f, _) = head {
            head = f;
        }
        let name = match head {
            Ty::Con(tc) => tc.name.as_str(),
            Ty::Tuple(parts) if parts.len() == 2 => "(,)",
            _ => "[]",
        };
        let sum_shape = match name {
            "Maybe" => Some(("Nothing", 0, "Just")),
            "Either" => Some(("Left", 1, "Right")),
            _ => None,
        };
        let list = if let Some((empty, empty_arity, full)) = sum_shape {
            let ty_con = TyCon::new(Symbol::intern(name), Kind::Star);
            let x = self.fresh_var("$foldable_x", Ty::Error, span);
            let ignored: Vec<Var> = (0..empty_arity)
                .map(|_| self.fresh_var("$foldable_none", Ty::Error, span))
                .collect();
            let alt = |con: &str, tag, binders: Vec<Var>, rhs| core::Alt {
                con: core::AltCon::DataCon(core::DataCon {
                    name: Symbol::intern(con),
                    ty_con: ty_con.clone(),
                    tag,
                    arity: binders.len() as u32,
                }),
                binders,
                rhs,
            };
            let alts = vec![
                alt(empty, 0, ignored, named("[]")),
                alt(
                    full,
                    1,
                    vec![x.clone()],
                    singleton(core::Expr::Var(x, span)),
                ),
            ];
            core::Expr::Case(Box::new(container), alts, Ty::Error, span)
        } else if name == "(,)" {
            singleton(app(named("snd"), container))
        } else if let Some(elems) = crate::expr::runtime_container_elems(name) {
            app(named(elems), container)
        } else {
            self.instance_elements(ty, container.clone(), span)
                .unwrap_or(container)
        };
        core::Expr::Lam(c, Box::new(list), span)
    }

    /// The elements of `container`, at the type `ty` of a declared or derived
    /// `Foldable` instance: through its `foldr`, `foldMap` or `toList`.
    fn instance_elements(
        &mut self,
        ty: &Ty,
        container: core::Expr,
        span: Span,
    ) -> Option<core::Expr> {
        let (method, fold) =
            self.instance_method_at("Foldable", ty, &["foldr", "foldMap", "toList"], span)?;
        let named = |name: &str| {
            core::Expr::Var(
                Var {
                    name: Symbol::intern(name),
                    id: VarId::new(0),
                    ty: Ty::Error,
                    checked_ty: Ty::Error,
                },
                span,
            )
        };
        let app = |f: core::Expr, x: core::Expr| core::Expr::App(Box::new(f), Box::new(x), span);
        Some(match method {
            "foldr" => app(app(app(fold, named(":")), named("[]")), container),
            "foldMap" => {
                let monoid = crate::expr::list_monoid_dict(&Ty::List(Box::new(Ty::Error)), span)?;
                let x = self.fresh_var("$foldable_x", Ty::Error, span);
                let one = app(
                    app(named(":"), core::Expr::Var(x.clone(), span)),
                    named("[]"),
                );
                let one = core::Expr::Lam(x, Box::new(one), span);
                app(app(app(fold, monoid), one), container)
            }
            _ => app(fold, container),
        })
    }

    /// The first of `methods` that the instance of `class` at `ty` defines,
    /// applied to the dictionaries of the instance's context.
    fn instance_method_at(
        &mut self,
        class: &str,
        ty: &Ty,
        methods: &[&'static str],
        span: Span,
    ) -> Option<(&'static str, core::Expr)> {
        let class = Symbol::intern(class);
        if matches!(ty, Ty::Var(_)) {
            return None;
        }
        let (instance, subst) = self.registry.resolve_instance(class, ty)?;
        let (method, def_id) = methods
            .iter()
            .find_map(|m| Some((*m, *instance.methods.get(&Symbol::intern(m))?)))?;
        let wanted: Vec<Constraint> = instance
            .instance_constraints
            .iter()
            .filter(|c| {
                self.registry
                    .instance_context_needs_dict_param(class, c.class)
            })
            .map(|c| Constraint {
                class: c.class,
                args: c.args.iter().map(|a| subst.apply(a)).collect(),
                span,
            })
            .collect();
        let context: Vec<core::Expr> = wanted
            .iter()
            .map(|c| {
                self.dict_in_scope_by_head(c, span)
                    .or_else(|| self.get_dictionary(c, span))
                    .unwrap_or_else(|| {
                        crate::context::null_dict_placeholder(c.class, &c.args, span)
                    })
            })
            .collect();
        let applied = apply_constraint_dicts(self.method_reference(def_id, span), &context, span);
        Some((method, applied))
    }

    /// The `Traversable` dictionary of `ty`: its `Functor` and `Foldable`
    /// dictionaries and its `traverse`, which takes the `Applicative`
    /// dictionary first.
    fn traversable_dict(&mut self, ty: &Ty, span: Span) -> core::Expr {
        if matches!(ty, Ty::Var(_)) {
            let constraint = Constraint::new(Symbol::intern("Traversable"), ty.clone(), span);
            if let Some(dict) = self.dict_in_scope_by_head(&constraint, span) {
                return dict;
            }
        }
        let functor = Constraint::new(Symbol::intern("Functor"), ty.clone(), span);
        let builtin = {
            let mut fresh = |base: &str| self.fresh_var(base, Ty::Error, span);
            crate::builtin_dicts::value_monad_dict_with(&mut fresh, &functor, span)
        };
        let functor = builtin
            .or_else(|| self.get_dictionary(&functor, span))
            .unwrap_or_else(|| {
                crate::context::null_dict_placeholder(functor.class, &functor.args, span)
            });
        let foldable = self.foldable_dict(ty, span);
        let traverse = match self.instance_method_at("Traversable", ty, &["traverse"], span) {
            Some((_, traverse)) => traverse,
            None => self.builtin_traverse(ty, span),
        };
        make_dict(vec![functor, foldable, traverse], span)
    }

    /// `traverse` of a builtin container, as a function of the `Applicative`
    /// dictionary `d`:
    ///
    /// ```text
    /// \d f c -> foldr (\x r -> (:) <$> f x <*> r) (pure []) c            -- a list
    /// \d f c -> case c of { Nothing -> pure Nothing; Just x -> Just <$> f x }
    /// \d f c -> case c of { Left e -> pure (Left e); Right x -> Right <$> f x }
    /// \d f c -> case c of { (a, x) -> (,) a <$> f x }
    /// \d f c -> (\ys -> fromList (zip (keys c) ys)) <$> traverse f (elems c)
    /// ```
    fn builtin_traverse(&mut self, ty: &Ty, span: Span) -> core::Expr {
        let named = |name: &str| {
            core::Expr::Var(
                Var {
                    name: Symbol::intern(name),
                    id: VarId::new(0),
                    ty: Ty::Error,
                    checked_ty: Ty::Error,
                },
                span,
            )
        };
        let app = |f: core::Expr, x: core::Expr| core::Expr::App(Box::new(f), Box::new(x), span);
        let var = |v: &Var| core::Expr::Var(v.clone(), span);
        let lam = |v: &Var, body: core::Expr| core::Expr::Lam(v.clone(), Box::new(body), span);
        let dict = self.fresh_var("$trav_d", Ty::Error, span);
        let f = self.fresh_var("$trav_f", Ty::Error, span);
        let c = self.fresh_var("$trav_c", Ty::Error, span);
        // An `Applicative` dictionary is its `Functor`'s, `pure` and `<*>`.
        let pure = || app(named("$sel_1"), var(&dict));
        let ap = || app(named("$sel_2"), var(&dict));
        let fmap = || app(named("$sel_0"), app(named("$sel_0"), var(&dict)));
        let mut head = ty;
        while let Ty::App(inner, _) = head {
            head = inner;
        }
        let name = match head {
            Ty::Con(tc) => tc.name.as_str(),
            Ty::Tuple(_) => "(,)",
            _ => "[]",
        };
        let x = self.fresh_var("$trav_x", Ty::Error, span);
        let mapped = |build: core::Expr| app(app(fmap(), build), app(var(&f), var(&x)));
        let shape = match name {
            "Maybe" => Some(vec![("Nothing", 0), ("Just", 1)]),
            "Either" => Some(vec![("Left", 1), ("Right", 1)]),
            "(,)" => Some(vec![("(,)", 2)]),
            _ => None,
        };
        let body = if let Some(shape) = shape {
            let ty_con = TyCon::new(Symbol::intern(name), Kind::Star);
            let last = shape.len() - 1;
            let alts = shape
                .into_iter()
                .enumerate()
                .map(|(tag, (con, arity))| {
                    // Every field but the last constructor's last is kept.
                    let held = if tag == last { arity - 1 } else { arity };
                    let mut binders: Vec<Var> = (0..held)
                        .map(|_| self.fresh_var("$trav_k", Ty::Error, span))
                        .collect();
                    let kept = binders
                        .iter()
                        .fold(named(con), |built, v| app(built, var(v)));
                    let rhs = if tag == last {
                        binders.push(x.clone());
                        mapped(kept)
                    } else {
                        app(pure(), kept)
                    };
                    core::Alt {
                        con: core::AltCon::DataCon(core::DataCon {
                            name: Symbol::intern(con),
                            ty_con: ty_con.clone(),
                            tag: tag as u32,
                            arity: arity as u32,
                        }),
                        binders,
                        rhs,
                    }
                })
                .collect();
            core::Expr::Case(Box::new(var(&c)), alts, Ty::Error, span)
        } else {
            let rest = self.fresh_var("$trav_r", Ty::Error, span);
            let step = app(app(ap(), mapped(named(":"))), var(&rest));
            let step = lam(&x, lam(&rest, step));
            let fold = app(app(named("foldr"), step), app(pure(), named("[]")));
            match crate::expr::runtime_container_elems(name) {
                Some(elems @ ("Data.Map.elems" | "Data.IntMap.elems")) => {
                    let keys = if elems == "Data.Map.elems" {
                        "Data.Map.keys"
                    } else {
                        "Data.IntMap.keys"
                    };
                    // Typed at the map's keys, whose order `fromList` takes.
                    let key = match ty {
                        Ty::App(_, k) => k.as_ref().clone(),
                        _ => Ty::Con(TyCon::new(Symbol::intern("Int"), Kind::Star)),
                    };
                    let entries = Ty::List(Box::new(Ty::Tuple(vec![key, Ty::Error])));
                    let map_ty = Ty::App(Box::new(ty.clone()), Box::new(Ty::Error));
                    let mut from_list = named("Data.Map.fromList");
                    if let core::Expr::Var(v, _) = &mut from_list {
                        v.ty = Ty::fun(entries, map_ty);
                    }
                    let ys = self.fresh_var("$trav_ys", Ty::Error, span);
                    let pairs = app(app(named("zip"), app(named(keys), var(&c))), var(&ys));
                    let refill = lam(&ys, app(from_list, pairs));
                    app(app(fmap(), refill), app(fold, app(named(elems), var(&c))))
                }
                _ => app(fold, var(&c)),
            }
        };
        lam(&dict, lam(&f, lam(&c, body)))
    }

    /// `Semigroup (Maybe t)` / `Monoid (Maybe t)` at a concrete `t`, written
    /// out in Core from `t`'s own `Semigroup` dictionary: base's instance,
    /// `Nothing <> b = b`, `a <> Nothing = a`, `Just x <> Just y = Just (x <>
    /// y)`, and `mempty = Nothing`. The registered builtin `Semigroup (Maybe
    /// a)` has no element dictionary (two `Just`s aborted), and there was no
    /// `Monoid (Maybe a)` at all, so a `Monoid m =>` function at `Maybe`
    /// read its methods off a null dictionary.
    fn maybe_monoid_dict(&mut self, constraint: &Constraint, span: Span) -> Option<core::Expr> {
        let class = constraint.class.as_str();
        if !matches!(class, "Semigroup" | "Monoid") || constraint.args.len() != 1 {
            return None;
        }
        let maybe_ty = &constraint.args[0];
        let Ty::App(head, inner) = maybe_ty else {
            return None;
        };
        if !matches!(head.as_ref(), Ty::Con(c) if c.name.as_str() == "Maybe")
            || !inner.free_vars().is_empty()
        {
            return None;
        }
        let named = |name: &str| {
            core::Expr::Var(
                Var {
                    name: Symbol::intern(name),
                    id: VarId::new(0),
                    ty: Ty::Error,
                    checked_ty: Ty::Error,
                },
                span,
            )
        };
        let app = |f: core::Expr, x: core::Expr| core::Expr::App(Box::new(f), Box::new(x), span);
        if class == "Monoid" {
            let sg = self.get_dictionary(
                &Constraint::new(Symbol::intern("Semigroup"), maybe_ty.clone(), span),
                span,
            )?;
            let append = app(named("$sel_0"), sg.clone());
            let xs = self.fresh_var("$maybe_mconcat_xs", Ty::Error, span);
            let mconcat = core::Expr::Lam(
                xs.clone(),
                Box::new(app(
                    app(app(named("foldr"), append.clone()), named("Nothing")),
                    core::Expr::Var(xs, span),
                )),
                span,
            );
            return Some(make_dict(vec![sg, named("Nothing"), append, mconcat], span));
        }
        let elem = self.get_dictionary(
            &Constraint::new(Symbol::intern("Semigroup"), inner.as_ref().clone(), span),
            span,
        )?;
        let maybe = TyCon::new(Symbol::intern("Maybe"), Kind::star_to_star());
        let nothing = core::DataCon {
            name: Symbol::intern("Nothing"),
            ty_con: maybe.clone(),
            tag: 0,
            arity: 0,
        };
        let just = core::DataCon {
            name: Symbol::intern("Just"),
            ty_con: maybe,
            tag: 1,
            arity: 1,
        };
        let a = self.fresh_var("$maybe_sg_a", Ty::Error, span);
        let b = self.fresh_var("$maybe_sg_b", Ty::Error, span);
        let x = self.fresh_var("$maybe_sg_x", Ty::Error, span);
        let y = self.fresh_var("$maybe_sg_y", Ty::Error, span);
        let both = app(
            named("Just"),
            app(
                app(app(named("$sel_0"), elem), core::Expr::Var(x.clone(), span)),
                core::Expr::Var(y.clone(), span),
            ),
        );
        let alt = |con: core::DataCon, binders: Vec<Var>, rhs: core::Expr| core::Alt {
            con: core::AltCon::DataCon(con),
            binders,
            rhs,
        };
        let on_b = core::Expr::Case(
            Box::new(core::Expr::Var(b.clone(), span)),
            vec![
                alt(nothing.clone(), vec![], core::Expr::Var(a.clone(), span)),
                alt(just.clone(), vec![y], both),
            ],
            maybe_ty.clone(),
            span,
        );
        let body = core::Expr::Case(
            Box::new(core::Expr::Var(a.clone(), span)),
            vec![
                alt(nothing, vec![], core::Expr::Var(b.clone(), span)),
                alt(just, vec![x], on_b),
            ],
            maybe_ty.clone(),
            span,
        );
        let append = core::Expr::Lam(a, Box::new(core::Expr::Lam(b, Box::new(body), span)), span);
        Some(make_dict(vec![append], span))
    }

    /// `ty`, written in the class's parameter variables, at `instance`'s
    /// types.
    fn at_instance_args(&self, class: Symbol, instance: &InstanceInfo, ty: &Ty) -> Ty {
        let Some(params) = self.registry.class_params.get(&class) else {
            return ty.clone();
        };
        let mut s = Subst::new();
        for (p, t) in params.iter().zip(&instance.instance_types) {
            s.insert(p, t.clone());
        }
        s.apply(ty)
    }

    /// The `Datatype` / `Constructor` / `Selector` dictionary of a derived
    /// `Rep`'s metadata type (BHC-BRIEF-0010). The type's name carries the
    /// metadata (`$MD|T|Module|newtype`, `$MC|Con|infix|record`,
    /// `$MS|field`, `bhc_hir::generic_rep`); every method is `\_ -> value`,
    /// the ones the name does not give at base's defaults. `None` for any
    /// other constraint.
    fn generic_metadata_dict(&mut self, constraint: &Constraint, span: Span) -> Option<core::Expr> {
        let class = constraint.class.as_str();
        if !matches!(class, "Datatype" | "Constructor" | "Selector") {
            return None;
        }
        let Some(Ty::Con(meta)) = constraint.args.first() else {
            return None;
        };
        let parts: Vec<&str> = meta.name.as_str().split('|').collect();
        let methods = self
            .registry
            .lookup_class(constraint.class)?
            .methods
            .clone();
        let named = |n: &str| {
            core::Expr::Var(
                Var {
                    name: Symbol::intern(n),
                    id: VarId::new(0),
                    ty: Ty::Error,
                    checked_ty: Ty::Error,
                },
                span,
            )
        };
        let string =
            |s: &str| core::Expr::Lit(core::Literal::String(Symbol::intern(s)), Ty::Error, span);
        let app = |f: core::Expr, a: core::Expr| core::Expr::App(Box::new(f), Box::new(a), span);
        let flag = |i: usize| parts.get(i).is_some_and(|p| *p == "1");
        let bool_of = |b: bool| named(if b { "True" } else { "False" });
        let value = |method: &str| -> Option<core::Expr> {
            Some(match (parts.first().copied()?, method) {
                ("$MD", "datatypeName") => string(parts.get(1)?),
                ("$MD", "moduleName") => string(parts.get(2)?),
                ("$MD", "packageName") => string("main"),
                ("$MD", "isNewtype") => bool_of(flag(3)),
                ("$MC", "conName") => string(parts.get(1)?),
                // An operator constructor without a fixity declaration is
                // `infixl 9`, as GHC reports it.
                ("$MC", "conFixity") if flag(2) => app(
                    app(named("Infix"), named("LeftAssociative")),
                    core::Expr::Lit(core::Literal::Int(9), Ty::Error, span),
                ),
                ("$MC", "conFixity") => named("Prefix"),
                ("$MC", "conIsRecord") => bool_of(flag(3)),
                ("$MS", "selName") => string(parts.get(1)?),
                ("$MS", "selSourceUnpackedness") => named("NoSourceUnpackedness"),
                ("$MS", "selSourceStrictness") => named("NoSourceStrictness"),
                ("$MS", "selDecidedStrictness") => named("DecidedLazy"),
                _ => return None,
            })
        };
        let mut fields = Vec::new();
        for m in &methods {
            let body = value(m.as_str())?;
            let proxy = self.fresh_var("$meta_proxy", Ty::Error, span);
            fields.push(core::Expr::Lam(proxy, Box::new(body), span));
        }
        if fields.len() == 1 {
            return fields.pop();
        }
        let tuple = named(&format!("({})", ",".repeat(fields.len() - 1)));
        Some(fields.into_iter().fold(tuple, app))
    }

    /// Construct a dictionary expression for an instance.
    ///
    /// The dictionary is a tuple containing:
    /// 1. Superclass dictionaries (if any)
    /// 2. Method implementations
    ///
    /// The `subst` parameter maps type variables in the instance to concrete types.
    /// This is crucial for polymorphic instances: when we match `instance Eq a => Eq [a]`
    /// against `Eq [Int]`, the substitution is `{a -> Int}`, and we need to
    /// recursively construct the dictionary for `Eq Int` (not `Eq a`).
    ///
    /// When an instance omits methods that have defaults, we use a two-phase approach:
    /// 1. Build a "partial dict" with superclass dicts + instance methods + error placeholders
    /// 2. Build the final dict, applying default functions to the partial dict
    ///
    /// This works because default methods are lowered as `\$dClass -> body` where
    /// `body` uses `$sel_N $dClass` to call other class methods. Passing the partial
    /// dict gives the default access to the instance-provided methods.
    fn construct_dictionary(
        &mut self,
        class: &ClassInfo,
        instance: &InstanceInfo,
        subst: &Subst,
        span: Span,
    ) -> Option<core::Expr> {
        // Build superclass dictionaries (shared by both paths).
        //
        // One slot per superclass is ALWAYS reserved, so method fields land at
        // index `superclasses.len() + method_index` — exactly where
        // `select_method` reads them. When a superclass dictionary can't be
        // resolved at this call site — e.g. an imported multi-parameter class
        // whose superclass constrains a type parameter that isn't pinned to a
        // concrete instance here (`class Monad m => Stream s m t`, superclass
        // `Monad m`) — the slot is filled with a null placeholder rather than
        // abandoning the whole dictionary. The placeholder is only dereferenced
        // if a method actually uses that superclass; for an erased monad such
        // as Identity the superclass `>>=`/`return` never touch the dict.
        let mut super_fields: Vec<core::Expr> = Vec::new();
        for (i, superclass) in class.superclasses.iter().enumerate() {
            let super_dict = instance
                .superclass_instances
                .get(i)
                .and_then(|super_ty| {
                    let concrete_super_ty = subst.apply(super_ty);
                    let super_constraint =
                        Constraint::new(*superclass, concrete_super_ty.clone(), span);
                    let mut found = self.get_dictionary(&super_constraint, span);
                    // `Monad Maybe` has no instance to build from: it is
                    // written out (`class Monad m => C m` at `instance C
                    // Maybe` had a null `Monad` slot).
                    if found.is_none() && monad_witness_enabled() {
                        let mut fresh = |n: &str| self.fresh_var(n, Ty::Error, span);
                        found = crate::builtin_dicts::value_monad_dict_with(
                            &mut fresh,
                            &super_constraint,
                            span,
                        );
                    }
                    found.or_else(|| {
                        // A multi-parameter superclass is recorded at its LAST
                        // argument alone: `PandocMonad PandocIO`'s `MonadError
                        // PandocError m` slot asked for `MonadError PandocIO`,
                        // which no two-argument instance matches, so the slot
                        // was a null placeholder and every `catchError` inside
                        // a `PandocMonad m =>` function jumped through it.
                        let args = self.fill_by_unique_instance(
                            *superclass,
                            std::slice::from_ref(&concrete_super_ty),
                        )?;
                        self.get_dictionary(&Constraint::new_multi(*superclass, args, span), span)
                    })
                })
                .or_else(|| {
                    // The instance's OWN constraints name the right type when
                    // the head above does not resolve: `instance Monad m =>
                    // Stream Sources m Char` carries `Monad m` in its context,
                    // and with the parameter mapping recorded that is the same
                    // `m` the superclass is about. Without this the slot stays
                    // a null placeholder and selecting through it segfaults.
                    let matching = instance
                        .instance_constraints
                        .iter()
                        .find(|c| c.class == *superclass)?;
                    let args: Vec<Ty> = matching.args.iter().map(|a| subst.apply(a)).collect();
                    self.get_dictionary(
                        &Constraint::new_multi(*superclass, args.clone(), span),
                        span,
                    )
                    .or_else(|| {
                        // Builtin monad instances are registered under the
                        // BARE constructor (`Con StateT`) because codegen
                        // matches them by name, so an applied type such as
                        // `StateT Int IO` never matches. Retry at the head,
                        // as `resolve_dictionary` does for the same reason.
                        fn head_con(ty: &Ty) -> Option<&bhc_types::TyCon> {
                            match ty {
                                Ty::Con(tc) => Some(tc),
                                Ty::App(f, _) => head_con(f),
                                _ => None,
                            }
                        }
                        let head = args.first().and_then(head_con)?;
                        let bare = vec![Ty::Con(head.clone())];
                        if bare == args {
                            return None;
                        }
                        // Matching on the bare head throws away the layer
                        // BENEATH a transformer, and ExceptT's runtime
                        // representation depends on it: over StateT its methods
                        // thread the state, so the plain variant yields a value
                        // the `_st` bind then unwraps one level too far. A
                        // parser under `ExceptT e (StateT s IO)` had its own
                        // `Either ParseError a` result taken for ExceptT's error
                        // layer, and the character inside was forced as a
                        // pointer.
                        let saved = self.transformer_variant;
                        self.set_transformer_variant(args.first().and_then(inner_layer_suffix));
                        let built = self
                            .get_dictionary(&Constraint::new_multi(*superclass, bare, span), span);
                        self.set_transformer_variant(saved);
                        built
                    })
                })
                .or_else(|| {
                    // Last resort: a dictionary in scope AT THE CONSTRUCTION
                    // SITE for this very superclass. `readWithM :: Monad m =>`
                    // builds `Stream Sources m Char` while `m` is still its own
                    // variable, so no instance can supply the `Monad m` slot —
                    // but its own `Monad m` dictionary is right there. Without
                    // this the slot stayed null, and `runPT`, which now selects
                    // its methods from that dictionary, read a field off null.
                    //
                    // Matched by head, so `m` lines up with `m` and never with
                    // a different monad.
                    let want: Option<Vec<Ty>> = instance
                        .instance_constraints
                        .iter()
                        .find(|c| c.class == *superclass)
                        .map(|c| c.args.iter().map(|a| subst.apply(a)).collect());
                    let matches = |class: &Symbol, args: &Vec<Ty>| {
                        *class == *superclass
                            && want.as_ref().is_none_or(|w| {
                                w.len() == args.len()
                                    && w.iter().zip(args).all(|(a, b)| same_head(a, b))
                            })
                    };
                    self.scope_dicts
                        .iter()
                        .find(|(class, args, _)| matches(class, args))
                        .map(|(_, _, var)| core::Expr::Var(var.clone(), span))
                        .or_else(|| {
                            // Nothing in scope IS this class, but something in
                            // scope may HAVE it as a superclass: `myRead ::
                            // PandocMonad m => …` has only a `PandocMonad`
                            // dictionary, and Monad sits above it. Compose the
                            // selections directly rather than binding the
                            // intermediate — a Let-bound hop gets lowered as a
                            // thunk that captures the enclosing frame.
                            let (_, _, base, path) = self
                                .scope_super_dicts
                                .iter()
                                .find(|(class, args, _, _)| matches(class, args))?;
                            let mut cur = core::Expr::Var(base.clone(), span);
                            for idx in path {
                                let sel = Var {
                                    name: Symbol::intern(&format!("$sel_{idx}")),
                                    id: VarId::new(0),
                                    ty: Ty::Error,
                                    checked_ty: Ty::Error,
                                };
                                cur = core::Expr::App(
                                    Box::new(core::Expr::Var(sel, span)),
                                    Box::new(cur),
                                    span,
                                );
                            }
                            Some(cur)
                        })
                })
                .unwrap_or_else(|| crate::context::null_dict_placeholder(*superclass, &[], span));
            super_fields.push(super_dict);
        }

        // Build constraint dictionaries if the instance has constraints.
        // For example, `instance Describable a => Describable (Box a)` needs
        // a `Describable a` dictionary. With substitution `{a -> Int}`, we
        // recursively construct the `Describable Int` dictionary.
        // Arity alignment: the instance's methods were wrapped in exactly one
        // dict lambda per `constraint_needs_dict_param` constraint, so use the
        // SAME filter here and NEVER drop a slot — fall back to a null
        // placeholder when the dictionary cannot be resolved (e.g. when
        // constructing at a still-polymorphic type). Dropping a slot shifts
        // every value argument of every method by one.
        let constraint_dicts: Vec<core::Expr> = instance
            .instance_constraints
            .iter()
            .filter(|c| {
                self.registry
                    .instance_context_needs_dict_param(instance.class, c.class)
            })
            .map(|c| {
                let concrete = Constraint {
                    class: c.class,
                    args: c.args.iter().map(|a| subst.apply(a)).collect(),
                    span,
                };
                // A constraint that stays a bare variable (`Semigroup a` for
                // `Semigroup (Future s a)` built inside that instance's own
                // body) is the dictionary in scope; no instance can know it.
                // Instance-body dictionaries are registered without argument
                // types, so an empty argument list matches too.
                let var_only = !concrete.args.is_empty()
                    && concrete.args.iter().all(|a| matches!(a, Ty::Var(_)));
                let scoped = var_only
                    .then(|| {
                        self.scope_dicts
                            .iter()
                            .find(|(class, args, _)| {
                                *class == concrete.class
                                    && (args.is_empty()
                                        || (args.len() == concrete.args.len()
                                            && args
                                                .iter()
                                                .zip(&concrete.args)
                                                .all(|(a, b)| same_head(a, b))))
                            })
                            .map(|(_, _, var)| core::Expr::Var(var.clone(), span))
                    })
                    .flatten();
                // A context constraint whose leading arguments are still
                // variables but whose last is pinned: `MonadError e m` for
                // `MonadError e (StateT s m)` built at `StateT () PandocIO`
                // with `e` unknown at the use site. The class's fundep fixes
                // `e` from `PandocIO`; without it the slot was a null
                // placeholder and `catchError` at StateT jumped through it.
                let needs_fill = concrete.args.len() > 1
                    && concrete.args[..concrete.args.len() - 1]
                        .iter()
                        .any(crate::context::has_type_variables);
                scoped
                    .or_else(|| {
                        if !needs_fill {
                            return None;
                        }
                        let args = self.fill_by_unique_instance(concrete.class, &concrete.args)?;
                        self.get_dictionary(
                            &Constraint::new_multi(concrete.class, args, span),
                            span,
                        )
                    })
                    .or_else(|| self.get_dictionary(&concrete, span))
                    .or_else(|| self.dict_in_scope_by_head(&concrete, span))
                    // `Maybe` and lists have no instance declarations of the
                    // monad family: `Alternative Maybe` for `Semigroup (Alt
                    // Maybe a)` is written out (BHC-BRIEF-0011 step 3).
                    .or_else(|| {
                        if !monad_witness_enabled() {
                            return None;
                        }
                        let mut fresh = |n: &str| self.fresh_var(n, Ty::Error, span);
                        crate::builtin_dicts::value_monad_dict_with(&mut fresh, &concrete, span)
                    })
                    .unwrap_or_else(|| {
                        crate::context::null_dict_placeholder(concrete.class, &concrete.args, span)
                    })
            })
            .collect();

        // Check if any defaults are needed
        let needs_defaults = class
            .methods
            .iter()
            .any(|m| !instance.methods.contains_key(m) && class.defaults.contains_key(m));

        if needs_defaults {
            // Built in rounds. Round 0 holds the instance's own methods, with
            // null placeholders for the defaulted ones (an int literal 0: an
            // `error` there would end the basic block mid-tuple). Each later
            // round applies the defaults to the round before, so a default
            // that calls another default (random's `randomRs` default calls
            // `randomR`, itself defaulted for `Random Int`) finds it filled in
            // rather than null, for chains up to `MAX_DEFAULT_ROUNDS` long.
            // Plain non-recursive lets, which every backend lowers.
            const MAX_DEFAULT_ROUNDS: usize = 4;
            let defaulted = class
                .methods
                .iter()
                .filter(|m| !instance.methods.contains_key(m) && class.defaults.contains_key(m))
                .count();
            let rounds = defaulted.clamp(1, MAX_DEFAULT_ROUNDS);
            let mut partial_fields = super_fields.clone();
            for method_name in &class.methods {
                if let Some(&method_def_id) = instance.methods.get(method_name) {
                    let method_ref = Self::at_instance_ty(
                        self.method_reference(method_def_id, span),
                        class,
                        instance,
                        *method_name,
                        subst,
                    );
                    partial_fields.push(apply_constraint_dicts(
                        method_ref,
                        &constraint_dicts,
                        span,
                    ));
                } else {
                    partial_fields.push(core::Expr::Lit(core::Literal::Int(0), Ty::Error, span));
                }
            }

            let mut partial_dict_var = self.fresh_var("$partial_dict", Ty::Error, span);
            self.dict_bindings.push(Bind::NonRec(
                partial_dict_var.clone(),
                Box::new(make_dict(partial_fields, span)),
            ));

            for round in 1..=rounds {
                let is_final = round == rounds;
                let mut final_fields = super_fields.clone();
                for method_name in &class.methods {
                    if let Some(&method_def_id) = instance.methods.get(method_name) {
                        let method_ref = Self::at_instance_ty(
                            self.method_reference(method_def_id, span),
                            class,
                            instance,
                            *method_name,
                            subst,
                        );
                        final_fields.push(apply_constraint_dicts(
                            method_ref,
                            &constraint_dicts,
                            span,
                        ));
                    } else if let Some(&default_def_id) = class.defaults.get(method_name) {
                        // Default is `\$dClass -> body`, so `default dict`
                        // produces the method implementation.
                        let default_ref = Self::at_instance_ty(
                            self.method_reference(default_def_id, span),
                            class,
                            instance,
                            *method_name,
                            subst,
                        );
                        let mut applied = core::Expr::App(
                            Box::new(default_ref),
                            Box::new(core::Expr::Var(partial_dict_var.clone(), span)),
                            span,
                        );
                        // A default signature's own constraints, at this
                        // instance's type.
                        let extra = self
                            .registry
                            .default_constraints
                            .get(&(class.name, *method_name))
                            .cloned()
                            .unwrap_or_default();
                        for c in extra {
                            let args: Vec<Ty> = c
                                .args
                                .iter()
                                .map(|a| {
                                    let at_instance =
                                        self.at_instance_args(class.name, instance, a);
                                    reduce_generic_rep(self.registry, &subst.apply(&at_instance))
                                })
                                .collect();
                            // Unresolvable: the default is applied without it,
                            // as before default signatures were kept.
                            let Some(dict) = self
                                .get_dictionary(&Constraint::new_multi(c.class, args, span), span)
                            else {
                                continue;
                            };
                            applied = core::Expr::App(Box::new(applied), Box::new(dict), span);
                        }
                        final_fields.push(applied);
                    } else if !is_final {
                        final_fields.push(core::Expr::Lit(core::Literal::Int(0), Ty::Error, span));
                    } else if let Some(e) =
                        self.monad_plus_default(instance, subst, *method_name, span)
                    {
                        final_fields.push(e);
                    } else {
                        let error_msg = format!(
                            "No implementation for method '{}' in instance {} {}",
                            method_name.as_str(),
                            instance.class.as_str(),
                            instance
                                .instance_types
                                .iter()
                                .map(|t| format!("{t:?}"))
                                .collect::<Vec<_>>()
                                .join(" ")
                        );
                        final_fields.push(missing_method_field(
                            self,
                            class.name,
                            &final_fields[..class.superclasses.len()],
                            &instance.methods,
                            &constraint_dicts,
                            *method_name,
                            &error_msg,
                            span,
                        ));
                    }
                }
                if is_final {
                    return Some(make_dict(final_fields, span));
                }
                partial_dict_var = self.fresh_var("$partial_dict", Ty::Error, span);
                self.dict_bindings.push(Bind::NonRec(
                    partial_dict_var.clone(),
                    Box::new(make_dict(final_fields, span)),
                ));
            }
            unreachable!("the final round returns")
        } else {
            // No defaults needed — straightforward dictionary construction
            let mut fields = super_fields;
            for method_name in &class.methods {
                let method_expr = if let Some(&method_def_id) = instance.methods.get(method_name) {
                    let method_ref = Self::at_instance_ty(
                        self.method_reference(method_def_id, span),
                        class,
                        instance,
                        *method_name,
                        subst,
                    );
                    apply_constraint_dicts(method_ref, &constraint_dicts, span)
                } else if let Some(e) = self.monad_plus_default(instance, subst, *method_name, span)
                {
                    e
                } else {
                    let error_msg = format!(
                        "No implementation for method '{}' in instance {} {}",
                        method_name.as_str(),
                        instance.class.as_str(),
                        instance
                            .instance_types
                            .iter()
                            .map(|t| format!("{t:?}"))
                            .collect::<Vec<_>>()
                            .join(" ")
                    );
                    missing_method_field(
                        self,
                        class.name,
                        &fields[..class.superclasses.len()],
                        &instance.methods,
                        &constraint_dicts,
                        *method_name,
                        &error_msg,
                        span,
                    )
                };
                fields.push(method_expr);
            }
            Some(make_dict(fields, span))
        }
    }

    /// A method a `MonadPlus` instance leaves out (`instance MonadPlus P`):
    /// base's defaults, `mzero = empty` and `mplus = (<|>)`, from the type's
    /// `Alternative` dictionary.
    fn monad_plus_default(
        &mut self,
        instance: &InstanceInfo,
        subst: &Subst,
        method: Symbol,
        span: Span,
    ) -> Option<core::Expr> {
        if instance.class.as_str() != "MonadPlus" {
            return None;
        }
        let name = match method.as_str() {
            "mzero" => "empty",
            "mplus" => "<|>",
            _ => return None,
        };
        let class = Symbol::intern("Alternative");
        let ty = subst.apply(instance.instance_types.first()?);
        let dict = self.get_dictionary(&Constraint::new(class, ty, span), span)?;
        let dict_var = self.fresh_var("$dictAlternative", Ty::Error, span);
        self.dict_bindings
            .push(Bind::NonRec(dict_var.clone(), Box::new(dict)));
        select_method(&dict_var, class, Symbol::intern(name), self.registry, span)
    }

    /// Create a reference to a method implementation.
    /// An instance method reference carrying its type AT THIS INSTANCE: the
    /// class method's signature with the class parameter replaced by the
    /// (matched) instance head.
    ///
    /// The reference otherwise keeps its binder's scheme type. For pandoc's
    /// `instance … => PandocMonad (t m)` that is `t m CommonState`; in a clone
    /// of an imported caller (no span-keyed types to consult) monomorphization
    /// mapped only the head `t` to the concrete monad and specialized the
    /// method at an ill-kinded type, so the generic method ran instead of one
    /// built for `StateT s PandocIO`. Single-parameter classes only.
    fn at_instance_ty(
        method_ref: core::Expr,
        class: &ClassInfo,
        instance: &InstanceInfo,
        method: Symbol,
        subst: &Subst,
    ) -> core::Expr {
        let core::Expr::Var(mut var, span) = method_ref else {
            return method_ref;
        };
        if class.param_count != 1 || instance.instance_types.len() != 1 {
            return core::Expr::Var(var, span);
        }
        let Some(scheme) = class.method_types.get(&method) else {
            // The builtin `Show` records no method types: its `show` in a
            // dictionary at a ground type is typed there, or codegen's
            // builtin had nothing to show at (`(,) show 0` for `Show Bool`,
            // reached through a class default's superclass, printed an
            // address).
            if class.name.as_str() == "Show"
                && method.as_str() == "show"
                && matches!(var.ty, Ty::Error)
            {
                let head = subst.apply(&instance.instance_types[0]);
                if head.free_vars().is_empty() {
                    let string = Ty::List(Box::new(Ty::Con(TyCon::new(
                        Symbol::intern("Char"),
                        Kind::Star,
                    ))));
                    var.ty = Ty::fun(head, string);
                }
            }
            return core::Expr::Var(var, span);
        };
        let param = scheme
            .constraints
            .iter()
            .find(|c| c.class == class.name)
            .and_then(|c| match c.args.first() {
                Some(Ty::Var(v)) => Some(v.clone()),
                _ => None,
            });
        let head = subst.apply(&instance.instance_types[0]);
        if let Some(param) = param {
            let mut at = Subst::new();
            at.insert(&param, head);
            var.ty = at.apply(&scheme.ty);
        } else if crate::context::transformer_headed(&head) {
            // An IMPORTED class records only each method's arrow count
            // (`Fun(Error, … Error)`). For a monad-like class at a transformer
            // instance the method's result is an action in that transformer,
            // which is all monomorphization reads: `n` erased arguments to
            // `head <erased>`.
            let mut arrows = 0;
            let mut t = &scheme.ty;
            while let Ty::Fun(_, r) = t {
                arrows += 1;
                t = r;
            }
            let mut ty = Ty::App(Box::new(head), Box::new(Ty::Error));
            for _ in 0..arrows {
                ty = Ty::Fun(Box::new(Ty::Error), Box::new(ty));
            }
            var.ty = ty;
        }
        core::Expr::Var(var, span)
    }

    fn method_reference(&self, def_id: DefId, span: Span) -> core::Expr {
        // Builtin monad instance methods are SYNTHETIC: their DefIds are
        // hardcoded at registration and name nothing the program declared. They
        // must be resolved by name, not through the var_map, because that map
        // is keyed by the program's own DefIds and these numbers collide with
        // whatever happens to land on them — 150-154 hit `Control.Exception`'s
        // `throwIO`/`bracket`, and 10060-10064 hit `ExceptT`/`runExceptT`, each
        // silently filling an IO dictionary with unrelated functions. There is
        // no DefId range that is safe to assume free, so check the name table
        // first instead of hunting for one.
        if let Some(name) = self.transformer_method_name(def_id) {
            // Apply the representation chosen for this instance, if any:
            // `ExceptT.pure` becomes `ExceptT_st.pure` when the layer beneath
            // is StateT. See `transformer_variant`.
            let name = match (self.transformer_variant, name.as_str().split_once('.')) {
                (Some(suffix), Some((con, method))) => {
                    Symbol::intern(&format!("{con}{suffix}.{method}"))
                }
                _ => name,
            };
            return core::Expr::Var(
                Var {
                    name,
                    id: VarId::new(def_id.index()),
                    ty: Ty::Error,
                    checked_ty: Ty::Error,
                },
                span,
            );
        }

        // Otherwise the var_map holds the registered variable name. This
        // handles real instance methods that have been renamed (e.g.
        // $instance_describe_Color).
        if let Some(var_map) = &self.var_map {
            if let Some(var) = var_map.get(&def_id) {
                return core::Expr::Var(var.clone(), span);
            }
        }

        let name = self
            .find_method_name(def_id)
            .unwrap_or_else(|| Symbol::intern(&format!("$method_{}", def_id.index())));
        let var = Var {
            name,
            id: VarId::new(def_id.index()),
            ty: Ty::Error,
            checked_ty: Ty::Error,
        };
        core::Expr::Var(var, span)
    }

    /// Map transformer instance method `DefIds` to qualified names for codegen.
    fn transformer_method_name(&self, def_id: DefId) -> Option<Symbol> {
        let name = match def_id.index() {
            // IO instances. These MUST be qualified even though IO is the
            // default layer: `create_builtin_closure` caches one wrapper per
            // NAME per module, so an unqualified `pure` in the IO dictionary
            // and an unqualified `pure` reached from a StateT context would
            // share a single wrapper baked with whichever layer was lowered
            // first. The other layers are already qualified for the same
            // reason; IO fell through to `find_method_name`'s bare names.
            10060 => "IO.fmap",
            10061 => "IO.pure",
            10062 => "IO.<*>",
            10063 => "IO.>>=",
            10064 => "IO.>>",
            // ExceptT instances. Only the methods with a value form in
            // `lower_builtin_direct` are registered; `<*>`/`>>` deliberately
            // are NOT, so `missing_method_field` gives them a deferred-error
            // lambda rather than a slot that aborts with `unknown builtin`.
            10080 => "ExceptT.fmap",
            10081 => "ExceptT.pure",
            10083 => "ExceptT.>>=",
            // Identity instances
            10000 => "Identity",
            10001 => "runIdentity",
            10002 => "Identity.fmap",
            10003 => "Identity.pure",
            10004 => "Identity.<*>",
            10005 => "Identity.>>=",
            10006 => "Identity.>>",
            // ReaderT instances
            10020 => "ReaderT",
            10021 => "runReaderT",
            10022 => "ReaderT.fmap",
            10023 => "ReaderT.pure",
            10024 => "ReaderT.<*>",
            10025 => "ReaderT.>>=",
            10026 => "ReaderT.>>",
            10027 => "ReaderT.lift",
            10028 => "ReaderT.liftIO",
            10029 => "ask",
            10030 => "asks",
            10031 => "local",
            // StateT instances
            10040 => "StateT",
            10041 => "runStateT",
            10042 => "StateT.fmap",
            10043 => "StateT.pure",
            10044 => "StateT.<*>",
            10045 => "StateT.>>=",
            10046 => "StateT.>>",
            10047 => "StateT.lift",
            10048 => "StateT.liftIO",
            10049 => "get",
            10050 => "put",
            10051 => "modify",
            10053 => "gets",
            10054 => "evalStateT",
            10055 => "execStateT",
            _ => return None,
        };
        Some(Symbol::intern(name))
    }

    /// Find the method name for a given `DefId` by searching all registered instances.
    fn find_method_name(&self, def_id: DefId) -> Option<Symbol> {
        for instances in self.registry.instances.values() {
            for instance in instances {
                for (name, &id) in &instance.methods {
                    if id == def_id {
                        return Some(*name);
                    }
                }
            }
        }
        // Also check class defaults
        for class in self.registry.classes.values() {
            for (name, &id) in &class.defaults {
                if id == def_id {
                    return Some(*name);
                }
            }
        }
        None
    }
}

/// Extract a method from a dictionary.
///
/// Given a dictionary variable and a method name, generates the
/// expression to select that method from the dictionary.
///
/// # Arguments
///
/// * `dict_var` - The dictionary variable
/// * `class` - The class name (to determine field order)
/// * `method_name` - The method to extract
/// * `registry` - The class registry
/// * `span` - Source span
#[must_use]
pub fn select_method(
    dict_var: &Var,
    class: Symbol,
    method_name: Symbol,
    registry: &ClassRegistry,
    span: Span,
) -> Option<core::Expr> {
    // `Foldable`'s dictionary is one function and has no slots.
    if class.as_str() == "Foldable" && foldable_dicts_enabled() {
        return None;
    }
    let class_info = registry.lookup_class(class)?;

    // Calculate the field index
    // First come superclass dictionaries, then methods
    let superclass_count = class_info.superclasses.len();
    let method_index = class_info.methods.iter().position(|m| *m == method_name)?;

    let _total_fields = superclass_count + class_info.methods.len();

    // Note: even for single-method classes, the dictionary is always a proper
    // tuple (padded by make_dict), so $sel_0 is always used.

    let field_index = superclass_count + method_index;

    // Generate a selector expression
    Some(make_field_selector(dict_var, field_index, span))
}

/// Extract a superclass dictionary from a dictionary.
///
/// # Arguments
///
/// * `dict_var` - The dictionary variable
/// * `class` - The class name
/// * `superclass` - The superclass to extract
/// * `registry` - The class registry
/// * `span` - Source span
#[must_use]
pub fn select_superclass(
    dict_var: &Var,
    class: Symbol,
    superclass: Symbol,
    registry: &ClassRegistry,
    span: Span,
) -> Option<core::Expr> {
    let class_info = registry.lookup_class(class)?;

    // Find the superclass index
    let superclass_index = class_info
        .superclasses
        .iter()
        .position(|s| *s == superclass)?;

    // Generate a selector expression
    Some(make_field_selector(dict_var, superclass_index, span))
}

/// Create a tuple expression from a list of fields.
fn make_tuple(fields: Vec<core::Expr>, span: Span) -> core::Expr {
    if fields.is_empty() {
        // Unit
        let unit_var = Var {
            name: Symbol::intern("()"),
            id: VarId::new(0),
            ty: Ty::Error,
            checked_ty: Ty::Error,
        };
        return core::Expr::Var(unit_var, span);
    }

    if fields.len() == 1 {
        // Single element - no tuple needed
        return fields.into_iter().next().unwrap();
    }

    // Build tuple constructor application
    let tuple_name = Symbol::intern(&format!("({})", ",".repeat(fields.len() - 1)));
    let tuple_var = Var {
        name: tuple_name,
        id: VarId::new(0),
        ty: Ty::Error,
        checked_ty: Ty::Error,
    };

    let mut result = core::Expr::Var(tuple_var, span);
    for field in fields {
        result = core::Expr::App(Box::new(result), Box::new(field), span);
    }

    result
}

/// Apply constraint dictionaries to a method expression.
///
/// When an instance has constraints (e.g., `instance Describable a => Describable (Box a)`),
/// each method was lowered as `\$dDescribable -> body`. To build the dictionary,
/// we need to apply the resolved constraint dictionaries:
///   `method $dDescribable_Int` → fully applied method
fn apply_constraint_dicts(
    method_expr: core::Expr,
    constraint_dicts: &[core::Expr],
    span: Span,
) -> core::Expr {
    let mut result = method_expr;
    for dict in constraint_dicts {
        result = core::Expr::App(Box::new(result), Box::new(dict.clone()), span);
    }
    result
}

/// Build a dictionary tuple, padding single-element dictionaries to 2 elements.
///
/// Dictionaries are extracted with `$sel_N` which expects a proper tuple struct
/// (tag + fields). When a class has only 1 method and no superclasses, the
/// standard `make_tuple` would optimize away the tuple wrapper, causing
/// `$sel_0` to fail. This function pads 1-element dictionaries with a
/// `String` replaced by `[Char]` throughout a type.
pub(crate) fn string_as_char_list(ty: &Ty) -> Ty {
    match ty {
        Ty::Con(tc) if tc.name.as_str() == "String" => Ty::List(Box::new(Ty::Con(TyCon::new(
            Symbol::intern("Char"),
            bhc_types::Kind::Star,
        )))),
        // `[] a`, the constructor spelling of `[a]`: typeck leaves it when a
        // `t a` (a Foldable builtin's container, #63) is solved at a list.
        Ty::App(f, a) if matches!(f.as_ref(), Ty::Con(tc) if tc.name.as_str() == "[]") => {
            Ty::List(Box::new(string_as_char_list(a)))
        }
        Ty::App(f, a) => Ty::App(
            Box::new(string_as_char_list(f)),
            Box::new(string_as_char_list(a)),
        ),
        Ty::Fun(a, b) => Ty::Fun(
            Box::new(string_as_char_list(a)),
            Box::new(string_as_char_list(b)),
        ),
        Ty::List(e) => Ty::List(Box::new(string_as_char_list(e))),
        Ty::Tuple(ts) => Ty::Tuple(ts.iter().map(string_as_char_list).collect()),
        other => other.clone(),
    }
}

/// dummy field to ensure a valid 2-tuple is always created.
fn make_dict(fields: Vec<core::Expr>, span: Span) -> core::Expr {
    if fields.len() == 1 {
        // Pad to 2 elements so (,) creates a proper tuple for $sel_0
        let mut padded = fields;
        padded.push(core::Expr::Lit(core::Literal::Int(0), Ty::Error, span));
        return make_tuple(padded, span);
    }

    make_tuple(fields, span)
}

/// Create an error expression that will fail at runtime with a message.
///
/// This generates `error "message"` which will throw an exception at runtime.
/// Used for cases that should have been caught at type checking but weren't.
fn make_error_expr(msg: &str, span: Span) -> core::Expr {
    let error_var = Var {
        name: Symbol::intern("error"),
        id: VarId::new(0),
        ty: Ty::Error,
        checked_ty: Ty::Error,
    };
    let msg_lit = core::Expr::Lit(core::Literal::String(Symbol::intern(msg)), Ty::Error, span);
    core::Expr::App(
        Box::new(core::Expr::Var(error_var, span)),
        Box::new(msg_lit),
        span,
    )
}

/// Synthesize a missing `<$` from the instance's own `fmap`
/// (`\x p -> fmap (const x) p`), or defer a missing-method error to CALL time
/// by wrapping it in a lambda — building a dictionary must never throw.
#[allow(clippy::too_many_arguments)]
fn missing_method_field(
    ctx: &mut DictContext,
    class_name: Symbol,
    super_fields: &[core::Expr],
    class_methods: &FxHashMap<Symbol, bhc_hir::DefId>,
    constraint_dicts: &[core::Expr],
    method_name: Symbol,
    error_msg: &str,
    span: Span,
) -> core::Expr {
    // The builtin Monoid class carries no default bodies, so an instance that
    // defines only `mempty` (the usual modern shape — `<>` lives in the
    // Semigroup instance) got error closures in its `mappend`/`mconcat`
    // slots. `foldr mappend mempty` and `mconcat` over any user Monoid then
    // ran them, which is how pandoc's `query`/`foldMap` over `Min Int`
    // crashed. Fill them with the class defaults: `mappend = (<>)` via the
    // Semigroup superclass slot, `mconcat = foldr mappend mempty`.
    if class_name.as_str() == "Monoid" {
        let semigroup_append = || -> Option<core::Expr> {
            let sg = super_fields.first()?;
            if matches!(sg, core::Expr::Lit(..)) {
                return None; // unresolved superclass placeholder
            }
            let sel = Var {
                name: Symbol::intern("$sel_0"),
                id: VarId::new(0),
                ty: Ty::Error,
                checked_ty: Ty::Error,
            };
            Some(core::Expr::App(
                Box::new(core::Expr::Var(sel, span)),
                Box::new(sg.clone()),
                span,
            ))
        };
        match method_name.as_str() {
            "mappend" => {
                if let Some(append) = semigroup_append() {
                    return append;
                }
            }
            "mconcat" => {
                let mappend = match class_methods.get(&Symbol::intern("mappend")) {
                    Some(&id) => {
                        let r = ctx.method_reference(id, span);
                        Some(apply_constraint_dicts(r, constraint_dicts, span))
                    }
                    None => semigroup_append(),
                };
                let mempty = class_methods.get(&Symbol::intern("mempty")).map(|&id| {
                    let r = ctx.method_reference(id, span);
                    apply_constraint_dicts(r, constraint_dicts, span)
                });
                if let (Some(mappend), Some(mempty)) = (mappend, mempty) {
                    let foldr_var = Var {
                        name: Symbol::intern("foldr"),
                        id: VarId::new(0),
                        ty: Ty::Error,
                        checked_ty: Ty::Error,
                    };
                    let xs = ctx.fresh_var("$mconcat_xs", Ty::Error, span);
                    let body = core::Expr::App(
                        Box::new(core::Expr::App(
                            Box::new(core::Expr::App(
                                Box::new(core::Expr::Var(foldr_var, span)),
                                Box::new(mappend),
                                span,
                            )),
                            Box::new(mempty),
                            span,
                        )),
                        Box::new(core::Expr::Var(xs.clone(), span)),
                        span,
                    );
                    return core::Expr::Lam(xs, Box::new(body), span);
                }
            }
            _ => {}
        }
    }
    // `Fractional`'s class defaults (BHC-BRIEF-0011): `x / y = x * recip y`
    // and `recip x = fromInteger 1 / x`, with `*` and `fromInteger` from the
    // `Num` superclass field.
    if class_name.as_str() == "Fractional" {
        let num_field = |idx: usize| -> Option<core::Expr> {
            let num = super_fields.first()?;
            if matches!(num, core::Expr::Lit(..)) {
                return None; // unresolved superclass placeholder
            }
            let sel = Var {
                name: Symbol::intern(&format!("$sel_{idx}")),
                id: VarId::new(0),
                ty: Ty::Error,
                checked_ty: Ty::Error,
            };
            Some(core::Expr::App(
                Box::new(core::Expr::Var(sel, span)),
                Box::new(num.clone()),
                span,
            ))
        };
        let method = |ctx: &mut DictContext, name: &str| {
            class_methods.get(&Symbol::intern(name)).map(|&id| {
                let r = ctx.method_reference(id, span);
                apply_constraint_dicts(r, constraint_dicts, span)
            })
        };
        let position = |m: &str| NUM_METHODS.iter().position(|n| *n == m);
        let app = |f: core::Expr, x: core::Expr| core::Expr::App(Box::new(f), Box::new(x), span);
        match method_name.as_str() {
            "/" => {
                if let (Some(recip), Some(times)) =
                    (method(ctx, "recip"), position("*").and_then(num_field))
                {
                    let x = ctx.fresh_var("$frac_x", Ty::Error, span);
                    let y = ctx.fresh_var("$frac_y", Ty::Error, span);
                    let body = app(
                        app(times, core::Expr::Var(x.clone(), span)),
                        app(recip, core::Expr::Var(y.clone(), span)),
                    );
                    return core::Expr::Lam(
                        x,
                        Box::new(core::Expr::Lam(y, Box::new(body), span)),
                        span,
                    );
                }
            }
            "recip" => {
                if let (Some(divide), Some(from_integer)) = (
                    method(ctx, "/"),
                    position("fromInteger").and_then(num_field),
                ) {
                    let integer = Ty::Con(bhc_types::TyCon::new(
                        Symbol::intern("Integer"),
                        bhc_types::Kind::Star,
                    ));
                    let one = app(
                        from_integer,
                        core::Expr::Lit(core::Literal::Integer(1), integer, span),
                    );
                    let x = ctx.fresh_var("$frac_x", Ty::Error, span);
                    let body = app(app(divide, one), core::Expr::Var(x.clone(), span));
                    return core::Expr::Lam(x, Box::new(body), span);
                }
            }
            _ => {}
        }
    }
    // `Integral`'s class defaults (BHC-BRIEF-0011): `quot`/`rem` are
    // `quotRem`'s halves and `div`/`mod` `divMod`'s; with neither, the
    // operation on the values' `toInteger`s, back with `fromInteger` from
    // the `Num` dictionary inside the `Real` superclass field (the same
    // result for a lawful instance). `quotRem`/`divMod` pair their halves.
    if class_name.as_str() == "Integral" {
        let app = |f: core::Expr, x: core::Expr| core::Expr::App(Box::new(f), Box::new(x), span);
        let sel = |i: usize, d: core::Expr| app(named_var(&format!("$sel_{i}"), span), d);
        let method = |ctx: &mut DictContext, name: &str| {
            class_methods.get(&Symbol::intern(name)).map(|&id| {
                let r = ctx.method_reference(id, span);
                apply_constraint_dicts(r, constraint_dicts, span)
            })
        };
        let from_integer = super_fields
            .first()
            .filter(|real| !matches!(real, core::Expr::Lit(..)))
            .and_then(|real| {
                let at = NUM_METHODS.iter().position(|n| *n == "fromInteger")?;
                Some(sel(at, sel(0, real.clone())))
            });
        let x = ctx.fresh_var("$int_x", Ty::Error, span);
        let y = ctx.fresh_var("$int_y", Ty::Error, span);
        let (xe, ye) = (
            core::Expr::Var(x.clone(), span),
            core::Expr::Var(y.clone(), span),
        );
        // `op x y` from what the instance defines.
        let half = |ctx: &mut DictContext, op: &str| -> Option<core::Expr> {
            if let Some(m) = method(ctx, op) {
                return Some(app(app(m, xe.clone()), ye.clone()));
            }
            let (pair, first) = match op {
                "quot" => ("quotRem", true),
                "rem" => ("quotRem", false),
                "div" => ("divMod", true),
                _ => ("divMod", false),
            };
            if let Some(p) = method(ctx, pair) {
                let projection = named_var(if first { "fst" } else { "snd" }, span);
                return Some(app(projection, app(app(p, xe.clone()), ye.clone())));
            }
            let to_integer = method(ctx, "toInteger")?;
            let on = |v: &core::Expr| app(to_integer.clone(), v.clone());
            Some(app(
                from_integer.clone()?,
                app(app(named_var(op, span), on(&xe)), on(&ye)),
            ))
        };
        let body = match method_name.as_str() {
            op @ ("quot" | "rem" | "div" | "mod") => half(ctx, op),
            pair @ ("quotRem" | "divMod") => {
                let (a, b) = if pair == "quotRem" {
                    ("quot", "rem")
                } else {
                    ("div", "mod")
                };
                // A missing half defined by its pair would loop back here.
                let first = if method(ctx, a).is_some() {
                    half(ctx, a)
                } else {
                    None
                };
                let second = if method(ctx, b).is_some() {
                    half(ctx, b)
                } else {
                    None
                };
                match (first, second) {
                    (Some(f), Some(s)) => Some(app(app(named_var("(,)", span), f), s)),
                    _ => {
                        // Through `Integer`, neither half being defined.
                        let to_integer = method(ctx, "toInteger");
                        match (to_integer, from_integer.clone()) {
                            (Some(t), Some(fi)) => {
                                let on = |v: &core::Expr| app(t.clone(), v.clone());
                                let through = |op: &str| {
                                    app(fi.clone(), app(app(named_var(op, span), on(&xe)), on(&ye)))
                                };
                                Some(app(app(named_var("(,)", span), through(a)), through(b)))
                            }
                            _ => None,
                        }
                    }
                }
            }
            _ => None,
        };
        if let Some(body) = body {
            return core::Expr::Lam(x, Box::new(core::Expr::Lam(y, Box::new(body), span)), span);
        }
    }
    // `Num`'s class defaults, which the builtin class carries no bodies
    // for: `x - y = x + negate y`, `negate x = fromInteger 0 - x`. A
    // dictionary-passed `Num` (BHC-BRIEF-0011) reaches every slot, and an
    // instance without `-` had an error closure there.
    if class_name.as_str() == "Num" {
        let method = |ctx: &mut DictContext, name: &str| {
            class_methods.get(&Symbol::intern(name)).map(|&id| {
                let r = ctx.method_reference(id, span);
                apply_constraint_dicts(r, constraint_dicts, span)
            })
        };
        let app = |f: core::Expr, x: core::Expr| core::Expr::App(Box::new(f), Box::new(x), span);
        match method_name.as_str() {
            "-" => {
                if let (Some(plus), Some(negate)) = (method(ctx, "+"), method(ctx, "negate")) {
                    let x = ctx.fresh_var("$num_x", Ty::Error, span);
                    let y = ctx.fresh_var("$num_y", Ty::Error, span);
                    let body = app(
                        app(plus, core::Expr::Var(x.clone(), span)),
                        app(negate, core::Expr::Var(y.clone(), span)),
                    );
                    return core::Expr::Lam(
                        x,
                        Box::new(core::Expr::Lam(y, Box::new(body), span)),
                        span,
                    );
                }
            }
            "negate" => {
                if let (Some(minus), Some(from_integer)) =
                    (method(ctx, "-"), method(ctx, "fromInteger"))
                {
                    let integer = Ty::Con(bhc_types::TyCon::new(
                        Symbol::intern("Integer"),
                        bhc_types::Kind::Star,
                    ));
                    let zero = app(
                        from_integer,
                        core::Expr::Lit(core::Literal::Integer(0), integer, span),
                    );
                    let x = ctx.fresh_var("$num_x", Ty::Error, span);
                    let body = app(app(minus, zero), core::Expr::Var(x.clone(), span));
                    return core::Expr::Lam(x, Box::new(body), span);
                }
            }
            _ => {}
        }
    }
    if method_name.as_str() == "<$" {
        if let Some(&fmap_id) = class_methods.get(&Symbol::intern("fmap")) {
            let fmap_ref = ctx.method_reference(fmap_id, span);
            let fmap_applied = apply_constraint_dicts(fmap_ref, constraint_dicts, span);
            // `x <$ p`: `x` and the element `const` ignores are at type
            // variables, `p` is a functor value.
            let xv = ctx.fresh_poly_var("x", span);
            let pv = ctx.fresh_applied_var("p", span);
            let iv = ctx.fresh_poly_var("_i", span);
            let const_l = core::Expr::Lam(iv, Box::new(core::Expr::Var(xv.clone(), span)), span);
            let body = core::Expr::App(
                Box::new(core::Expr::App(
                    Box::new(fmap_applied),
                    Box::new(const_l),
                    span,
                )),
                Box::new(core::Expr::Var(pv.clone(), span)),
                span,
            );
            return core::Expr::Lam(
                xv,
                Box::new(core::Expr::Lam(pv, Box::new(body), span)),
                span,
            );
        }
    }
    // Class defaults for sequencing. An instance that defines only `>>=`
    // (or only `<*>`) is the ordinary shape, and its `>>` / `*>` / `<*`
    // slots held the error closure below — so `p >> q` on any such user
    // monad crashed. `m >> k = m >>= \_ -> k`; `a *> b = (id <$ a) <*> b`
    // and `a <* b = fmap const a <*> b`, with `fmap` from the Functor
    // superclass slot.
    let lam2 = |ctx: &mut DictContext, body: &dyn Fn(&Var, &Var) -> core::Expr| {
        // Both operands of `>>`, `*>` and `<*` are values in the monad.
        let a = ctx.fresh_applied_var("a", span);
        let b = ctx.fresh_applied_var("b", span);
        let inner = body(&a, &b);
        core::Expr::Lam(a, Box::new(core::Expr::Lam(b, Box::new(inner), span)), span)
    };
    let app = |f: core::Expr, x: core::Expr| core::Expr::App(Box::new(f), Box::new(x), span);
    let var = |v: &Var| core::Expr::Var(v.clone(), span);
    if class_name.as_str() == "Monad" && method_name.as_str() == ">>" {
        if let Some(&bind_id) = class_methods.get(&Symbol::intern(">>=")) {
            let bind_ref = ctx.method_reference(bind_id, span);
            let bind = apply_constraint_dicts(bind_ref, constraint_dicts, span);
            let ignored = ctx.fresh_poly_var("_", span);
            return lam2(ctx, &|m, k| {
                let cont = core::Expr::Lam(ignored.clone(), Box::new(var(k)), span);
                app(app(bind.clone(), var(m)), cont)
            });
        }
    }
    if class_name.as_str() == "Applicative" && matches!(method_name.as_str(), "*>" | "<*") {
        let functor_fmap = super_fields
            .first()
            .filter(|f| !matches!(f, core::Expr::Lit(..)))
            .map(|functor| {
                let sel0 = Var {
                    name: Symbol::intern("$sel_0"),
                    id: VarId::new(0),
                    ty: Ty::Error,
                    checked_ty: Ty::Error,
                };
                app(core::Expr::Var(sel0, span), functor.clone())
            });
        if let (Some(fmap), Some(&ap_id)) =
            (functor_fmap, class_methods.get(&Symbol::intern("<*>")))
        {
            let ap_ref = ctx.method_reference(ap_id, span);
            let ap = apply_constraint_dicts(ap_ref, constraint_dicts, span);
            let x = ctx.fresh_poly_var("x", span);
            let y = ctx.fresh_poly_var("y", span);
            // `*>` keeps the second result, `<*` the first.
            let keep = if method_name.as_str() == "*>" { &y } else { &x };
            let pick = core::Expr::Lam(
                x.clone(),
                Box::new(core::Expr::Lam(y.clone(), Box::new(var(keep)), span)),
                span,
            );
            return lam2(ctx, &|a, b| {
                app(
                    app(ap.clone(), app(app(fmap.clone(), pick.clone()), var(a))),
                    var(b),
                )
            });
        }
    }
    // Defer the error to call time: a raw error field would throw while the
    // dictionary itself is being BUILT.
    let dummy = ctx.fresh_var("_missing", Ty::Error, span);
    core::Expr::Lam(dummy, Box::new(make_error_expr(error_msg, span)), span)
}

/// Create a field selector expression for a tuple.
///
/// This generates a case expression that extracts the field at the given index.
pub(crate) fn make_field_selector(dict_var: &Var, field_index: usize, span: Span) -> core::Expr {
    // For now, create a simple selector function application
    // A more complete implementation would generate proper case expressions
    let selector_name = Symbol::intern(&format!("$sel_{field_index}"));
    let selector_var = Var {
        name: selector_name,
        id: VarId::new(field_index),
        ty: Ty::Error,
        checked_ty: Ty::Error,
    };

    core::Expr::App(
        Box::new(core::Expr::Var(selector_var, span)),
        Box::new(core::Expr::Var(dict_var.clone(), span)),
        span,
    )
}

/// Get a simple name for a type (for variable naming).
fn type_name(ty: &Ty) -> String {
    match ty {
        Ty::Con(c) => c.name.as_str().to_string(),
        Ty::Var(v) => format!("t{}", v.id),
        Ty::App(f, _) => type_name(f),
        Ty::Fun(_, _) => "Fun".to_string(),
        Ty::Tuple(_) => "Tuple".to_string(),
        Ty::List(_) => "List".to_string(),
        _ => "Unknown".to_string(),
    }
}
/// `ty` with each `Rep T …` replaced by `T`'s generic representation: its
/// `Generic` instance's `Rep`, the instance head's variables replaced by
/// `T`'s arguments (BHC-BRIEF-0010). A dictionary at `GDefault (Rep T)` is
/// then resolved structurally.
pub(crate) fn reduce_generic_rep(registry: &ClassRegistry, ty: &Ty) -> Ty {
    match ty {
        Ty::App(f, a) => {
            if let Ty::Con(c) = f.as_ref() {
                if c.name.as_str() == "Rep" {
                    if let Some(rep) = generic_rep_of(registry, a) {
                        return rep;
                    }
                }
            }
            Ty::App(
                Box::new(reduce_generic_rep(registry, f)),
                Box::new(reduce_generic_rep(registry, a)),
            )
        }
        Ty::Fun(a, b) => Ty::Fun(
            Box::new(reduce_generic_rep(registry, a)),
            Box::new(reduce_generic_rep(registry, b)),
        ),
        Ty::List(x) => Ty::List(Box::new(reduce_generic_rep(registry, x))),
        Ty::Tuple(xs) => Ty::Tuple(xs.iter().map(|x| reduce_generic_rep(registry, x)).collect()),
        other => other.clone(),
    }
}

/// The `Rep` of `t` from its `Generic` instance.
fn generic_rep_of(registry: &ClassRegistry, t: &Ty) -> Option<Ty> {
    let rep = Symbol::intern("Rep");
    for inst in registry.instances.get(&Symbol::intern("Generic"))? {
        let (Some(rhs), Some(head)) =
            (inst.assoc_type_impls.get(&rep), inst.instance_types.first())
        else {
            continue;
        };
        let mut binds: FxHashMap<u32, Ty> = FxHashMap::default();
        if match_head(head, t, &mut binds) {
            return Some(substitute_vars(rhs, &binds));
        }
    }
    None
}

/// Whether `pattern` (an instance head, its variables binding) matches `ty`.
fn match_head(pattern: &Ty, ty: &Ty, binds: &mut FxHashMap<u32, Ty>) -> bool {
    match (pattern, ty) {
        (Ty::Var(v), t) => {
            if let Some(bound) = binds.get(&v.id) {
                return bound == t;
            }
            binds.insert(v.id, t.clone());
            true
        }
        (Ty::Con(a), Ty::Con(b)) => a.name == b.name,
        (Ty::App(f1, a1), Ty::App(f2, a2)) => {
            match_head(f1, f2, binds) && match_head(a1, a2, binds)
        }
        (Ty::List(a), Ty::List(b)) => match_head(a, b, binds),
        (Ty::Tuple(xs), Ty::Tuple(ys)) => {
            xs.len() == ys.len() && xs.iter().zip(ys).all(|(x, y)| match_head(x, y, binds))
        }
        _ => false,
    }
}

/// `ty` with variables replaced by their bindings.
fn substitute_vars(ty: &Ty, binds: &FxHashMap<u32, Ty>) -> Ty {
    match ty {
        Ty::Var(v) => binds.get(&v.id).cloned().unwrap_or_else(|| ty.clone()),
        Ty::App(f, a) => Ty::App(
            Box::new(substitute_vars(f, binds)),
            Box::new(substitute_vars(a, binds)),
        ),
        Ty::Fun(a, b) => Ty::Fun(
            Box::new(substitute_vars(a, binds)),
            Box::new(substitute_vars(b, binds)),
        ),
        Ty::List(x) => Ty::List(Box::new(substitute_vars(x, binds))),
        Ty::Tuple(xs) => Ty::Tuple(xs.iter().map(|x| substitute_vars(x, binds)).collect()),
        other => other.clone(),
    }
}

/// Whether `Show` is dictionary-passed at type variables (BHC-BRIEF-0011):
/// under the closure IO model.
pub(crate) fn builtin_show_dicts_enabled() -> bool {
    bhc_types::io_closure_mode()
}

/// Whether a `Num` constraint on a type variable is dictionary-passed: see
/// [`bhc_types::num_dicts_enabled`].
pub(crate) fn num_dicts_enabled() -> bool {
    bhc_types::num_dicts_enabled()
}

/// The `Num` class's methods, in the class registry's (and so the
/// dictionary's) order.
pub(crate) const NUM_METHODS: &[&str] = &["+", "-", "*", "negate", "abs", "signum", "fromInteger"];

/// The builtin numeric types a `Num` dictionary is written out for: each
/// method is the type-directed operation at that type, which codegen
/// chooses from the operator's and the operands' types.
pub(crate) fn builtin_num_type(ty: &Ty) -> bool {
    matches!(ty, Ty::Con(c) if matches!(
        c.name.as_str(),
        "Int" | "Integer" | "Double" | "Float" | "Word"
            | "Int8" | "Int16" | "Int32" | "Int64"
            | "Word8" | "Word16" | "Word32" | "Word64"
    ))
}

/// The `Num` dictionary of a builtin numeric type `t`: a tuple of the
/// methods in [`NUM_METHODS`] order, each a lambda over typed binders around
/// the builtin operator typed at `t` (`\(x :: t) (y :: t) -> x + y`).
pub(crate) fn builtin_num_dict(
    t: &Ty,
    fresh: &mut dyn FnMut(&str, Ty) -> Var,
    span: Span,
) -> core::Expr {
    let integer = Ty::Con(bhc_types::TyCon::new(
        Symbol::intern("Integer"),
        bhc_types::Kind::Star,
    ));
    // No source span: the operator is typed here, at `t`. With the call's
    // span, numeric specialization gave it the checker's type of the call
    // (`IO (Word64, Int)` for `pairM (10 :: Word64)` in a copy at
    // `Integer`), and the `+` ran as `Integer`'s on machine words.
    let op = |name: &str, ty: Ty| {
        core::Expr::Var(
            Var {
                name: Symbol::intern(name),
                id: VarId::new(0),
                ty,
                checked_ty: Ty::Error,
            },
            Span::default(),
        )
    };
    let app = |f: core::Expr, x: core::Expr| core::Expr::App(Box::new(f), Box::new(x), span);
    // A method's argument can arrive as a thunk (an argument passed lazily to
    // the dictionary's method, such as a recursive call's result), and the
    // builtin operator takes evaluated operands: each is forced first,
    // `(\\x' -> …) $! x`. (A `case` with only a default alternative binds
    // without forcing.)
    // Only an `Integer` is a heap object that can be a thunk; the machine
    // numbers travel as evaluated immediates, which `$!` cannot force.
    let heap = matches!(t, Ty::Con(c) if c.name.as_str() == "Integer");
    let forced = |x: &Var, v: Var, rhs: core::Expr| {
        if !heap && !matches!(v.ty, Ty::Con(ref c) if c.name.as_str() == "Integer") {
            return core::Expr::App(
                Box::new(core::Expr::Lam(v, Box::new(rhs), span)),
                Box::new(core::Expr::Var(x.clone(), span)),
                span,
            );
        }
        app(
            app(
                named_var("$!", span),
                core::Expr::Lam(v, Box::new(rhs), span),
            ),
            core::Expr::Var(x.clone(), span),
        )
    };
    let mut fields = Vec::new();
    for m in NUM_METHODS {
        let field = match *m {
            "+" | "-" | "*" => {
                let x = fresh("$num_x", Ty::Error);
                let y = fresh("$num_y", Ty::Error);
                let xv = fresh("$num_v", t.clone());
                let yv = fresh("$num_v", t.clone());
                let call = app(
                    app(
                        op(m, Ty::fun(t.clone(), Ty::fun(t.clone(), t.clone()))),
                        core::Expr::Var(xv.clone(), span),
                    ),
                    core::Expr::Var(yv.clone(), span),
                );
                let body = forced(&x, xv, forced(&y, yv, call));
                core::Expr::Lam(x, Box::new(core::Expr::Lam(y, Box::new(body), span)), span)
            }
            "fromInteger" => {
                let n = fresh("$num_n", Ty::Error);
                let nv = fresh("$num_v", integer.clone());
                let call = app(
                    op(m, Ty::fun(integer.clone(), t.clone())),
                    core::Expr::Var(nv.clone(), span),
                );
                core::Expr::Lam(n.clone(), Box::new(forced(&n, nv, call)), span)
            }
            _ => {
                let x = fresh("$num_x", Ty::Error);
                let xv = fresh("$num_v", t.clone());
                let call = app(
                    op(m, Ty::fun(t.clone(), t.clone())),
                    core::Expr::Var(xv.clone(), span),
                );
                core::Expr::Lam(x.clone(), Box::new(forced(&x, xv, call)), span)
            }
        };
        fields.push(field);
    }
    let tuple = named_var(&format!("({})", ",".repeat(fields.len() - 1)), span);
    fields.into_iter().fold(tuple, app)
}

/// The `Fractional` class's own methods, in the dictionary's order (after
/// its `Num` superclass dictionary).
pub(crate) const FRACTIONAL_METHODS: &[&str] = &["/", "recip", "fromRational"];

/// The builtin types a `Fractional` dictionary is written out for.
pub(crate) fn builtin_fractional_type(ty: &Ty) -> bool {
    matches!(ty, Ty::Con(c) if matches!(c.name.as_str(), "Double" | "Float"))
}

/// The `Fractional` dictionary of a builtin fractional type `t`
/// (BHC-BRIEF-0011): its `Num` dictionary, then `/`, `recip` and
/// `fromRational`, each the builtin operation typed at `t`.
pub(crate) fn builtin_fractional_dict(
    t: &Ty,
    fresh: &mut dyn FnMut(&str, Ty) -> Var,
    span: Span,
) -> core::Expr {
    let rational = Ty::Con(bhc_types::TyCon::new(
        Symbol::intern("Rational"),
        bhc_types::Kind::Star,
    ));
    // No source span: the operator is typed here, at `t`. With the call's
    // span, numeric specialization gave it the checker's type of the call
    // (`IO (Word64, Int)` for `pairM (10 :: Word64)` in a copy at
    // `Integer`), and the `+` ran as `Integer`'s on machine words.
    let op = |name: &str, ty: Ty| {
        core::Expr::Var(
            Var {
                name: Symbol::intern(name),
                id: VarId::new(0),
                ty,
                checked_ty: Ty::Error,
            },
            Span::default(),
        )
    };
    let app = |f: core::Expr, x: core::Expr| core::Expr::App(Box::new(f), Box::new(x), span);
    // The machine numbers travel evaluated (see `builtin_num_dict`); a
    // `Rational` is a heap object, forced before the conversion.
    let bind = |x: &Var, v: Var, rhs: core::Expr| {
        core::Expr::App(
            Box::new(core::Expr::Lam(v, Box::new(rhs), span)),
            Box::new(core::Expr::Var(x.clone(), span)),
            span,
        )
    };
    let mut fields = vec![builtin_num_dict(t, fresh, span)];
    for m in FRACTIONAL_METHODS {
        let field = match *m {
            "/" => {
                let x = fresh("$frac_x", Ty::Error);
                let y = fresh("$frac_y", Ty::Error);
                let xv = fresh("$frac_v", t.clone());
                let yv = fresh("$frac_v", t.clone());
                let call = app(
                    app(
                        op("/", Ty::fun(t.clone(), Ty::fun(t.clone(), t.clone()))),
                        core::Expr::Var(xv.clone(), span),
                    ),
                    core::Expr::Var(yv.clone(), span),
                );
                let body = bind(&x, xv, bind(&y, yv, call));
                core::Expr::Lam(x, Box::new(core::Expr::Lam(y, Box::new(body), span)), span)
            }
            "recip" => {
                let x = fresh("$frac_x", Ty::Error);
                let xv = fresh("$frac_v", t.clone());
                let call = app(
                    op("recip", Ty::fun(t.clone(), t.clone())),
                    core::Expr::Var(xv.clone(), span),
                );
                core::Expr::Lam(x.clone(), Box::new(bind(&x, xv, call)), span)
            }
            _ => {
                let r = fresh("$frac_r", Ty::Error);
                let rv = fresh("$frac_v", rational.clone());
                let call = app(
                    op("fromRational", Ty::fun(rational.clone(), t.clone())),
                    core::Expr::Var(rv.clone(), span),
                );
                let body = app(
                    app(
                        named_var("$!", span),
                        core::Expr::Lam(rv, Box::new(call), span),
                    ),
                    core::Expr::Var(r.clone(), span),
                );
                core::Expr::Lam(r, Box::new(body), span)
            }
        };
        fields.push(field);
    }
    let tuple = named_var(&format!("({})", ",".repeat(fields.len() - 1)), span);
    fields.into_iter().fold(tuple, app)
}

/// The `Real` class's own method, after its `Num` and `Ord` superclass
/// dictionaries.
pub(crate) const REAL_METHODS: &[&str] = &["toRational"];

/// The `Integral` class's own methods, in the dictionary's order (after its
/// `Real` superclass dictionary). `Enum`, its other superclass, is not
/// dictionary-passed and has no field.
pub(crate) const INTEGRAL_METHODS: &[&str] = &[
    "quot",
    "rem",
    "div",
    "mod",
    "quotRem",
    "divMod",
    "toInteger",
];

/// The builtin types an `Integral` dictionary is written out for.
pub(crate) fn builtin_integral_type(ty: &Ty) -> bool {
    builtin_num_type(ty) && !builtin_fractional_type(ty)
}

/// A unary or binary builtin operation `name` of type `ty`, as a lambda over
/// its `arity` arguments, each bound evaluated first: with `$!` for an
/// `Integer` (a heap object that can be a thunk), by application for the
/// machine numbers, which travel evaluated (see `builtin_num_dict`).
fn builtin_typed_op(
    name: &str,
    t: &Ty,
    ty: Ty,
    arity: usize,
    fresh: &mut dyn FnMut(&str, Ty) -> Var,
    span: Span,
) -> core::Expr {
    let app = |f: core::Expr, x: core::Expr| core::Expr::App(Box::new(f), Box::new(x), span);
    let heap = matches!(t, Ty::Con(c) if c.name.as_str() == "Integer");
    let params: Vec<(Var, Var)> = (0..arity)
        .map(|_| (fresh("$int_x", Ty::Error), fresh("$int_v", t.clone())))
        .collect();
    // No source span, as in `builtin_num_dict`: typed here.
    let op = core::Expr::Var(
        Var {
            name: Symbol::intern(name),
            id: VarId::new(0),
            ty,
            checked_ty: Ty::Error,
        },
        Span::default(),
    );
    let mut body = params
        .iter()
        .fold(op, |f, (_, v)| app(f, core::Expr::Var(v.clone(), span)));
    for (x, v) in params.iter().rev() {
        let lam = core::Expr::Lam(v.clone(), Box::new(body), span);
        body = if heap {
            app(
                app(named_var("$!", span), lam),
                core::Expr::Var(x.clone(), span),
            )
        } else {
            app(lam, core::Expr::Var(x.clone(), span))
        };
    }
    params
        .into_iter()
        .rev()
        .fold(body, |b, (x, _)| core::Expr::Lam(x, Box::new(b), span))
}

/// The `Real` dictionary of a builtin numeric type `t` (BHC-BRIEF-0011): its
/// `Num` dictionary, its descriptor-backed `Ord` dictionary, and
/// `toRational` typed at `t`.
pub(crate) fn builtin_real_dict(
    t: &Ty,
    fresh: &mut dyn FnMut(&str, Ty) -> Var,
    span: Span,
) -> Option<core::Expr> {
    let rational = Ty::Con(bhc_types::TyCon::new(
        Symbol::intern("Rational"),
        bhc_types::Kind::Star,
    ));
    let num = builtin_num_dict(t, fresh, span);
    let ord = desc_dict_expr(
        "Ord",
        type_desc_of(t.clone(), span),
        &mut |n| fresh(n, Ty::Error),
        span,
    )?;
    let to_rational = builtin_typed_op(
        "toRational",
        t,
        Ty::fun(t.clone(), rational),
        1,
        fresh,
        span,
    );
    let app = |f: core::Expr, x: core::Expr| core::Expr::App(Box::new(f), Box::new(x), span);
    Some(
        [num, ord, to_rational]
            .into_iter()
            .fold(named_var("(,,)", span), app),
    )
}

/// The `Integral` dictionary of a builtin integral type `t`
/// (BHC-BRIEF-0011): its `Real` dictionary, then [`INTEGRAL_METHODS`], each
/// the builtin operation typed at `t`.
pub(crate) fn builtin_integral_dict(
    t: &Ty,
    fresh: &mut dyn FnMut(&str, Ty) -> Var,
    span: Span,
) -> Option<core::Expr> {
    let integer = Ty::Con(bhc_types::TyCon::new(
        Symbol::intern("Integer"),
        bhc_types::Kind::Star,
    ));
    let mut fields = vec![builtin_real_dict(t, fresh, span)?];
    let binary = Ty::fun(t.clone(), Ty::fun(t.clone(), t.clone()));
    let pair = Ty::fun(
        t.clone(),
        Ty::fun(t.clone(), Ty::Tuple(vec![t.clone(), t.clone()])),
    );
    for m in INTEGRAL_METHODS {
        fields.push(match *m {
            "quotRem" | "divMod" => builtin_typed_op(m, t, pair.clone(), 2, fresh, span),
            "toInteger" => {
                builtin_typed_op(m, t, Ty::fun(t.clone(), integer.clone()), 1, fresh, span)
            }
            _ => builtin_typed_op(m, t, binary.clone(), 2, fresh, span),
        });
    }
    let tuple = named_var(&format!("({})", ",".repeat(fields.len() - 1)), span);
    let app = |f: core::Expr, x: core::Expr| core::Expr::App(Box::new(f), Box::new(x), span);
    Some(fields.into_iter().fold(tuple, app))
}

/// The fields of a descriptor-backed `Show` dictionary (BHC-BRIEF-0011), in
/// order: the class's methods, then the descriptor itself.
pub(crate) const SHOW_DICT_METHODS: &[&str] = &["showsPrec", "show", "showList", "$desc"];

fn named_var(name: &str, span: Span) -> core::Expr {
    core::Expr::Var(
        Var {
            name: Symbol::intern(name),
            id: VarId::new(0),
            ty: Ty::Error,
            checked_ty: Ty::Error,
        },
        span,
    )
}

/// A value of type `ty` for codegen's descriptor building: unit, cast.
fn type_carrier(ty: Ty, span: Span) -> core::Expr {
    core::Expr::Cast(
        Box::new(named_var("()", span)),
        core::Coercion {
            source_ty: Ty::unit(),
            result_ty: ty,
            kind: core::CoercionKind::Refl,
        },
        span,
    )
}

/// `ty`'s static descriptor as a value (`ty` has no type variables).
pub(crate) fn type_desc_of(ty: Ty, span: Span) -> core::Expr {
    core::Expr::App(
        Box::new(named_var("$type_desc", span)),
        Box::new(type_carrier(ty, span)),
        span,
    )
}

/// `ty` with each of `vars` replaced by `$targ<position>`.
pub(crate) fn mark_vars(ty: &Ty, vars: &[TyVar]) -> Ty {
    match ty {
        Ty::Var(v) => match vars.iter().position(|w| w.id == v.id) {
            Some(i) => Ty::Con(bhc_types::TyCon::new(
                Symbol::intern(&format!("$targ{i}")),
                bhc_types::Kind::Star,
            )),
            None => ty.clone(),
        },
        Ty::App(f, a) => Ty::App(Box::new(mark_vars(f, vars)), Box::new(mark_vars(a, vars))),
        Ty::Fun(a, b) => Ty::Fun(Box::new(mark_vars(a, vars)), Box::new(mark_vars(b, vars))),
        Ty::List(x) => Ty::List(Box::new(mark_vars(x, vars))),
        Ty::Tuple(xs) => Ty::Tuple(xs.iter().map(|x| mark_vars(x, vars)).collect()),
        other => other.clone(),
    }
}

/// The descriptor of a template type (its variables marked `$targ<i>`)
/// filled at run time from `descs` (at most four).
pub(crate) fn desc_resolve(marked: Ty, descs: Vec<core::Expr>, span: Span) -> core::Expr {
    let prim = format!("$desc_resolve_{}", descs.len());
    let mut e = core::Expr::App(
        Box::new(named_var(&prim, span)),
        Box::new(type_carrier(marked, span)),
        span,
    );
    for d in descs {
        e = core::Expr::App(Box::new(e), Box::new(d), span);
    }
    e
}

/// A descriptor-backed `Show` dictionary (BHC-BRIEF-0011) for the type
/// `desc` describes: `showsPrec`, `show` and `showList` show by the
/// descriptor through the RTS; `$desc` is the descriptor.
pub(crate) fn show_dict_expr(
    desc: core::Expr,
    fresh: &mut dyn FnMut(&str) -> Var,
    span: Span,
) -> core::Expr {
    let app = |f: core::Expr, a: core::Expr| core::Expr::App(Box::new(f), Box::new(a), span);
    let v = |x: &Var| core::Expr::Var(x.clone(), span);
    let dv = fresh("$show_desc");
    let list_desc = desc_resolve(
        Ty::List(Box::new(Ty::Con(bhc_types::TyCon::new(
            Symbol::intern("$targ0"),
            bhc_types::Kind::Star,
        )))),
        vec![v(&dv)],
        span,
    );
    // showsPrec d x s = $shows_prec_desc desc d x ++ s
    let (d, x, s1) = (fresh("$sp_d"), fresh("$sp_x"), fresh("$sp_s"));
    let shows_prec = core::Expr::Lam(
        d.clone(),
        Box::new(core::Expr::Lam(
            x.clone(),
            Box::new(core::Expr::Lam(
                s1.clone(),
                Box::new(app(
                    app(
                        named_var("++", span),
                        app(
                            app(app(named_var("$shows_prec_desc", span), v(&dv)), v(&d)),
                            v(&x),
                        ),
                    ),
                    v(&s1),
                )),
                span,
            )),
            span,
        )),
        span,
    );
    // show x = $show_desc desc x
    let y = fresh("$sh_x");
    let show = core::Expr::Lam(
        y.clone(),
        Box::new(app(app(named_var("$show_desc", span), v(&dv)), v(&y))),
        span,
    );
    // showList xs s = $show_desc [desc] xs ++ s
    let (xs, s2) = (fresh("$sl_xs"), fresh("$sl_s"));
    let show_list = core::Expr::Lam(
        xs.clone(),
        Box::new(core::Expr::Lam(
            s2.clone(),
            Box::new(app(
                app(
                    named_var("++", span),
                    app(app(named_var("$show_desc", span), list_desc), v(&xs)),
                ),
                v(&s2),
            )),
            span,
        )),
        span,
    );
    let tuple = app(
        app(
            app(app(named_var("(,,,)", span), shows_prec), show),
            show_list,
        ),
        v(&dv),
    );
    core::Expr::Let(
        Box::new(Bind::NonRec(dv, Box::new(desc))),
        Box::new(tuple),
        span,
    )
}

/// The fields of a `Read` dictionary (BHC-BRIEF-0011): `readsPrec` at the
/// dictionary's type, padded to a pair as every one-method dictionary is.
pub(crate) const READ_DICT_METHODS: &[&str] = &["readsPrec"];

/// A `Read` dictionary whose `readsPrec` is `reads_prec`.
pub(crate) fn read_dict_expr(reads_prec: core::Expr, span: Span) -> core::Expr {
    make_dict(vec![reads_prec], span)
}

/// The classes whose dictionaries are descriptor-backed (BHC-BRIEF-0011).
pub(crate) fn is_desc_dict_class(class: &str) -> bool {
    matches!(class, "Show" | "Eq" | "Ord")
}

/// The fields of a descriptor-backed `Eq` dictionary: its methods, then the
/// descriptor.
pub(crate) const EQ_DICT_METHODS: &[&str] = &["==", "/=", "$desc"];

/// The methods of a descriptor-backed `Ord` dictionary (after its `Eq`
/// superclass dictionary), then the descriptor.
pub(crate) const ORD_DICT_METHODS: &[&str] =
    &["compare", "<", "<=", ">", ">=", "min", "max", "$desc"];

/// The descriptor-backed dictionary of `class` (`Show`, `Eq`, `Ord`) for the
/// type `desc` describes.
pub(crate) fn desc_dict_expr(
    class: &str,
    desc: core::Expr,
    fresh: &mut dyn FnMut(&str) -> Var,
    span: Span,
) -> Option<core::Expr> {
    let app = |f: core::Expr, a: core::Expr| core::Expr::App(Box::new(f), Box::new(a), span);
    match class {
        "Show" => Some(show_dict_expr(desc, fresh, span)),
        "Eq" => {
            let dv = fresh("$eq_desc");
            let body = eq_dict_fields(&dv, fresh, span);
            Some(core::Expr::Let(
                Box::new(Bind::NonRec(dv, Box::new(desc))),
                Box::new(body),
                span,
            ))
        }
        "Ord" => {
            let dv = fresh("$ord_desc");
            let eq = eq_dict_fields(&dv, fresh, span);
            let v = |x: &Var| core::Expr::Var(x.clone(), span);
            let binary = |fresh: &mut dyn FnMut(&str) -> Var, prim: &str| {
                let (a, b) = (fresh("$o_a"), fresh("$o_b"));
                core::Expr::Lam(
                    a.clone(),
                    Box::new(core::Expr::Lam(
                        b.clone(),
                        Box::new(app(app(app(named_var(prim, span), v(&dv)), v(&a)), v(&b))),
                        span,
                    )),
                    span,
                )
            };
            // min a b = if a <= b then a else b; max a b = if a <= b then b else a
            let pick = |fresh: &mut dyn FnMut(&str) -> Var, first_if_le: bool| {
                let (a, b) = (fresh("$m_a"), fresh("$m_b"));
                let cond = app(app(app(named_var("$le_desc", span), v(&dv)), v(&a)), v(&b));
                let (yes, no) = if first_if_le {
                    (v(&a), v(&b))
                } else {
                    (v(&b), v(&a))
                };
                let bool_con = |name: &str, tag: u32| {
                    core::AltCon::DataCon(core::DataCon {
                        name: Symbol::intern(name),
                        ty_con: bhc_types::TyCon::new(
                            Symbol::intern("Bool"),
                            bhc_types::Kind::Star,
                        ),
                        tag,
                        arity: 0,
                    })
                };
                let case = core::Expr::Case(
                    Box::new(cond),
                    vec![
                        core::Alt {
                            con: bool_con("True", 1),
                            binders: vec![],
                            rhs: yes,
                        },
                        core::Alt {
                            con: bool_con("False", 0),
                            binders: vec![],
                            rhs: no,
                        },
                    ],
                    Ty::Error,
                    span,
                );
                core::Expr::Lam(a, Box::new(core::Expr::Lam(b, Box::new(case), span)), span)
            };
            let fields = vec![
                eq,
                binary(fresh, "$compare_desc"),
                binary(fresh, "$lt_desc"),
                binary(fresh, "$le_desc"),
                binary(fresh, "$gt_desc"),
                binary(fresh, "$ge_desc"),
                pick(fresh, true),
                pick(fresh, false),
                v(&dv),
            ];
            let tuple = named_var(&format!("({})", ",".repeat(fields.len() - 1)), span);
            let body = fields.into_iter().fold(tuple, app);
            Some(core::Expr::Let(
                Box::new(Bind::NonRec(dv, Box::new(desc))),
                Box::new(body),
                span,
            ))
        }
        _ => None,
    }
}

/// `(==, /=, $desc)` over the descriptor bound to `dv`.
fn eq_dict_fields(dv: &Var, fresh: &mut dyn FnMut(&str) -> Var, span: Span) -> core::Expr {
    let app = |f: core::Expr, a: core::Expr| core::Expr::App(Box::new(f), Box::new(a), span);
    let v = |x: &Var| core::Expr::Var(x.clone(), span);
    let (a, b) = (fresh("$e_a"), fresh("$e_b"));
    let eq = core::Expr::Lam(
        a.clone(),
        Box::new(core::Expr::Lam(
            b.clone(),
            Box::new(app(
                app(app(named_var("$eq_desc", span), v(dv)), v(&a)),
                v(&b),
            )),
            span,
        )),
        span,
    );
    let (c, d) = (fresh("$e_c"), fresh("$e_d"));
    let ne = core::Expr::Lam(
        c.clone(),
        Box::new(core::Expr::Lam(
            d.clone(),
            Box::new(app(
                named_var("not", span),
                app(app(app(named_var("$eq_desc", span), v(dv)), v(&c)), v(&d)),
            )),
            span,
        )),
        span,
    );
    app(app(app(named_var("(,,)", span), eq), ne), v(dv))
}

/// A type's runtime representation, a `Typeable` dictionary (#185): its
/// structure as a string, a type constructor by its bare name and an
/// application `f x` as `{f x}` (`{[] Char}` for `String`). Equal types have
/// equal strings, which `cast` compares (`$typerep_eq`), and the bundled
/// `Data.Typeable` companion renders one as GHC shows a `TypeRep`. Known at
/// compile time for a type without variables; a type variable's comes from
/// its `Typeable` dictionary in scope.
pub(crate) enum TypeRep {
    /// Known now.
    Static(String),
    /// Computed at run time.
    Dynamic(core::Expr),
}

impl TypeRep {
    /// The representation as a Core `String` expression.
    pub(crate) fn into_expr(self, span: Span) -> core::Expr {
        match self {
            Self::Static(s) => string_lit(&s, span),
            Self::Dynamic(e) => e,
        }
    }
}

fn string_lit(s: &str, span: Span) -> core::Expr {
    core::Expr::Lit(
        core::Literal::String(Symbol::intern(s)),
        Ty::Con(TyCon::new(Symbol::intern("String"), Kind::Star)),
        span,
    )
}

fn typerep_con(name: &str) -> TypeRep {
    TypeRep::Static(name.rsplit('.').next().unwrap_or(name).to_string())
}

fn typerep_app(f: TypeRep, x: TypeRep, span: Span) -> TypeRep {
    match (f, x) {
        (TypeRep::Static(a), TypeRep::Static(b)) => TypeRep::Static(format!("{{{a} {b}}}")),
        (f, x) => {
            let append = |l: core::Expr, r: core::Expr| {
                let op = core::Expr::Var(
                    Var {
                        name: Symbol::intern("++"),
                        id: VarId::new(0),
                        ty: Ty::Error,
                        checked_ty: Ty::Error,
                    },
                    span,
                );
                core::Expr::App(
                    Box::new(core::Expr::App(Box::new(op), Box::new(l), span)),
                    Box::new(r),
                    span,
                )
            };
            // `"{" ++ f ++ " " ++ x ++ "}"`.
            let tail = append(
                string_lit(" ", span),
                append(x.into_expr(span), string_lit("}", span)),
            );
            TypeRep::Dynamic(append(
                string_lit("{", span),
                append(f.into_expr(span), tail),
            ))
        }
    }
}

/// The kind of `ty` as GHC writes it in a `TypeRep` (`*`, `* -> *`), when
/// known (`(*->*)` without spaces, so it is one name in the encoding):
/// `Proxy`'s kind argument, which GHC shows (`Proxy * Int`).
fn kind_shown(ty: &Ty) -> Option<&'static str> {
    let kind = match ty {
        Ty::Var(v) => v.kind.clone(),
        Ty::List(_) | Ty::Tuple(_) | Ty::Fun(_, _) => Kind::Star,
        _ => {
            let mut head = ty;
            let mut args = 0usize;
            while let Ty::App(f, _) = head {
                head = f;
                args += 1;
            }
            let Ty::Con(c) = head else { return None };
            let mut k = c.kind.clone();
            for _ in 0..args {
                let Kind::Arrow(_, r) = k else { return None };
                k = *r;
            }
            k
        }
    };
    match kind {
        Kind::Star => Some("*"),
        Kind::Arrow(a, r) if *a == Kind::Star && *r == Kind::Star => Some("(*->*)"),
        _ => None,
    }
}

/// The stand-in for a class's parameter `j` in
/// [`ClassInfo::superclass_args`].
pub(crate) fn class_param_placeholder(j: usize) -> bhc_types::TyVar {
    bhc_types::TyVar::new_star(u32::MAX - j as u32)
}

/// A class declaration's superclass arguments
/// ([`ClassInfo::superclass_args`]), its parameters replaced by
/// [`class_param_placeholder`]s.
pub(crate) fn superclass_arg_templates(class_def: &bhc_hir::ClassDef) -> Vec<Vec<Ty>> {
    superclass_arg_templates_of(&class_def.params, &class_def.super_args)
}

/// [`superclass_arg_templates`] from a class's parameters and its
/// superclasses' argument types.
pub(crate) fn superclass_arg_templates_of(
    params: &[bhc_types::TyVar],
    super_args: &[Vec<Ty>],
) -> Vec<Vec<Ty>> {
    let subst: FxHashMap<u32, Ty> = params
        .iter()
        .enumerate()
        .map(|(j, p)| (p.id, Ty::Var(class_param_placeholder(j))))
        .collect();
    super_args
        .iter()
        .map(|args| args.iter().map(|t| replace_vars(t, &subst)).collect())
        .collect()
}

/// The `i`th superclass's single argument of `class`, at the class's
/// arguments `args`: `KnownNat (Size A)` for `Gen A`. Only for `KnownNat`,
/// whose argument is commonly a type family of the parameter; other classes
/// keep the parameter mapping ([`ClassInfo::superclass_params`]).
pub(crate) fn known_nat_superclass_arg(class: &ClassInfo, i: usize, args: &[Ty]) -> Option<Ty> {
    if class.superclasses.get(i)?.as_str() != "KnownNat" {
        return None;
    }
    let [template] = class.superclass_args.get(i)?.as_slice() else {
        return None;
    };
    let subst: FxHashMap<u32, Ty> = args
        .iter()
        .enumerate()
        .map(|(j, a)| (class_param_placeholder(j).id, a.clone()))
        .collect();
    Some(replace_vars(template, &subst))
}

fn replace_vars(ty: &Ty, subst: &FxHashMap<u32, Ty>) -> Ty {
    match ty {
        Ty::Var(v) => subst.get(&v.id).cloned().unwrap_or_else(|| ty.clone()),
        Ty::App(f, a) => Ty::App(
            Box::new(replace_vars(f, subst)),
            Box::new(replace_vars(a, subst)),
        ),
        Ty::Fun(a, b) => Ty::Fun(
            Box::new(replace_vars(a, subst)),
            Box::new(replace_vars(b, subst)),
        ),
        Ty::List(e) => Ty::List(Box::new(replace_vars(e, subst))),
        Ty::Tuple(ts) => Ty::Tuple(ts.iter().map(|t| replace_vars(t, subst)).collect()),
        other => other.clone(),
    }
}

/// A `KnownNat` dictionary: the type-level number itself, an `Integer`.
/// A literal type (after reducing type families) is known now; any other
/// type takes the `KnownNat` dictionary in `scope` recorded at that type.
pub(crate) fn known_nat_value(
    ty: &Ty,
    scope: &[(Symbol, Vec<Ty>, Var)],
    span: Span,
) -> Option<core::Expr> {
    let ty = crate::reduce_type_families(ty);
    if let Ty::Nat(bhc_types::TyNat::Lit(n)) = ty {
        return Some(core::Expr::Lit(
            core::Literal::Integer(i128::from(n)),
            Ty::Con(TyCon::new(Symbol::intern("Integer"), Kind::Star)),
            span,
        ));
    }
    let known_nat = Symbol::intern("KnownNat");
    scope
        .iter()
        .find(|(class, args, _)| {
            *class == known_nat
                && args
                    .first()
                    .is_some_and(|a| crate::reduce_type_families(a) == ty)
        })
        .map(|(_, _, dict)| core::Expr::Var(dict.clone(), span))
}

/// The representation of `ty` ([`TypeRep`]), with the `Typeable`
/// dictionaries in `scope` for its variables. `None` when a variable has
/// none.
pub(crate) fn typeable_rep(
    ty: &Ty,
    scope: &[(Symbol, Vec<Ty>, core::Expr)],
    span: Span,
) -> Option<TypeRep> {
    Some(match ty {
        Ty::Con(c) => match c.name.as_str() {
            "String" => typerep_app(typerep_con("[]"), typerep_con("Char"), span),
            name => typerep_con(name),
        },
        Ty::App(f, x) => {
            let mut head = typeable_rep(f, scope, span)?;
            if matches!(f.as_ref(), Ty::Con(c) if c.name.as_str().rsplit('.').next() == Some("Proxy"))
            {
                if let Some(kind) = kind_shown(x) {
                    head = typerep_app(head, typerep_con(kind), span);
                }
            }
            typerep_app(head, typeable_rep(x, scope, span)?, span)
        }
        Ty::List(e) => typerep_app(typerep_con("[]"), typeable_rep(e, scope, span)?, span),
        Ty::Fun(a, b) => {
            let f = typerep_app(typerep_con("->"), typeable_rep(a, scope, span)?, span);
            typerep_app(f, typeable_rep(b, scope, span)?, span)
        }
        Ty::Tuple(ts) => {
            let con = if ts.is_empty() {
                "()".to_string()
            } else {
                format!("({})", ",".repeat(ts.len() - 1))
            };
            let mut rep = typerep_con(&con);
            for t in ts {
                rep = typerep_app(rep, typeable_rep(t, scope, span)?, span);
            }
            rep
        }
        Ty::Var(v) => {
            let typeable = Symbol::intern("Typeable");
            let candidates = scope.iter().filter(|(class, _, _)| *class == typeable);
            let by_var = candidates
                .clone()
                .find(|(_, args, _)| matches!(args.first(), Some(Ty::Var(w)) if w.id == v.id));
            let (_, _, dict) = match by_var {
                Some(found) => found,
                // One dictionary recorded without its type (an existential
                // pattern's, `peel (Async e) = cast e`): that one. Those with
                // a type are for other variables.
                None => {
                    let mut untyped = candidates.filter(|(_, args, _)| args.is_empty());
                    let only = untyped.next()?;
                    if untyped.next().is_some() {
                        return None;
                    }
                    only
                }
            };
            TypeRep::Dynamic(dict.clone())
        }
        _ => return None,
    })
}

/// Whether `constraint` is on the builtin `Exception` class, whose
/// dictionary is [`exception_dict`]'s: the class as registered has no
/// methods or superclasses.
pub(crate) fn is_builtin_exception_class(
    registry: &ClassRegistry,
    constraint: &Constraint,
) -> bool {
    constraint.class.as_str() == "Exception"
        && constraint.args.len() == 1
        && registry
            .lookup_class(constraint.class)
            .is_some_and(|c| c.methods.is_empty() && c.superclasses.is_empty())
}

/// The slot of an [`exception_dict`] that holds the type's representation.
pub(crate) const EXCEPTION_DICT_TYPEREP: usize = 1;

/// The slot of an [`exception_dict`] that holds the type's `Show` dictionary.
pub(crate) const EXCEPTION_DICT_SHOW: usize = 2;

/// The slot of a `Show` dictionary ([`show_dict_expr`]) that holds the
/// type's descriptor.
pub(crate) const SHOW_DICT_DESC: usize = 3;

/// An `Exception` dictionary: the type's handler tag, which `fromException`
/// through the dictionary compares (`$from_exception_dyn`, HUnit's `catches`
/// over existential `Handler`s), and its `Typeable` evidence, the class's
/// superclass in base (safe-exceptions' `asyncExceptionFromException`
/// `cast`s what it unpacks), and the `Show` dictionary `show`, the other
/// superclass (`show e` in `instance Show AsyncExceptionWrapper`).
///
/// A type without a tag gets one no exception carries: 0 would catch
/// anything. A type not pinned yet gets a representation equal to no type's.
pub(crate) fn exception_dict(
    ty: &Ty,
    scope: &[(Symbol, Vec<Ty>, core::Expr)],
    show: Option<core::Expr>,
    span: Span,
) -> core::Expr {
    #[allow(clippy::cast_possible_wrap)]
    let tag = match bhc_types::exception_type_tag(ty) {
        0 => -1,
        tag => tag as i64,
    };
    let tag = core::Expr::Lit(
        core::Literal::Int(tag),
        Ty::Con(TyCon::new(Symbol::intern("Int"), Kind::Star)),
        span,
    );
    let rep = typeable_rep(ty, scope, span).unwrap_or_else(|| typerep_con("?"));
    let show = show.unwrap_or(core::Expr::Lit(core::Literal::Int(0), Ty::Error, span));
    make_dict(vec![tag, rep.into_expr(span), show], span)
}

/// [`typeable_rep`]'s scope from dictionary variables in scope.
pub(crate) fn typeable_scope_of_vars(
    scope: &[(Symbol, Vec<Ty>, Var)],
    span: Span,
) -> Vec<(Symbol, Vec<Ty>, core::Expr)> {
    let mut evidence: Vec<_> = scope
        .iter()
        .map(|(c, args, v)| (*c, args.clone(), core::Expr::Var(v.clone(), span)))
        .collect();
    // After the `Typeable` ones: an `Exception`'s.
    evidence.extend(
        scope
            .iter()
            .filter(|(c, _, _)| c.as_str() == "Exception")
            .map(|(_, args, v)| {
                (
                    Symbol::intern("Typeable"),
                    args.clone(),
                    make_field_selector(v, EXCEPTION_DICT_TYPEREP, span),
                )
            }),
    );
    evidence
}

#[cfg(test)]
mod tests {
    use super::*;
    use bhc_types::{types_match, TyCon};

    #[test]
    fn test_types_match_simple() {
        let int_ty = Ty::Con(TyCon::new(Symbol::intern("Int"), Kind::Star));
        let bool_ty = Ty::Con(TyCon::new(Symbol::intern("Bool"), Kind::Star));

        // Same types match with empty substitution
        assert!(types_match(&int_ty, &int_ty).is_some());
        // Different types don't match
        assert!(types_match(&int_ty, &bool_ty).is_none());
    }

    #[test]
    fn test_class_registry() {
        let mut registry = ClassRegistry::new();

        // Register Eq class
        let eq_class = ClassInfo {
            name: Symbol::intern("Eq"),
            param_count: 1,
            methods: vec![Symbol::intern("=="), Symbol::intern("/=")],
            method_types: FxHashMap::default(),
            superclasses: vec![],
            superclass_params: vec![],
            superclass_args: Vec::new(),
            defaults: FxHashMap::default(),
            assoc_types: vec![],
        };
        registry.register_class(eq_class);

        // Register Eq Int instance
        let mut methods = FxHashMap::default();
        methods.insert(Symbol::intern("=="), DefId::new(100));
        methods.insert(Symbol::intern("/="), DefId::new(101));

        let eq_int = InstanceInfo {
            class: Symbol::intern("Eq"),
            instance_types: vec![Ty::Con(TyCon::new(Symbol::intern("Int"), Kind::Star))],
            methods,
            superclass_instances: vec![],
            assoc_type_impls: FxHashMap::default(),
            instance_constraints: vec![],
        };
        registry.register_instance(eq_int);

        // Test lookup
        let int_ty = Ty::Con(TyCon::new(Symbol::intern("Int"), Kind::Star));
        let result = registry.resolve_instance(Symbol::intern("Eq"), &int_ty);
        assert!(result.is_some());
        let (instance, subst) = result.unwrap();
        assert_eq!(instance.class, Symbol::intern("Eq"));
        // For concrete type matching, substitution should be empty
        assert!(subst.is_empty());

        let bool_ty = Ty::Con(TyCon::new(Symbol::intern("Bool"), Kind::Star));
        let no_instance = registry.resolve_instance(Symbol::intern("Eq"), &bool_ty);
        assert!(no_instance.is_none());
    }

    #[test]
    fn test_multi_param_type_class() {
        let mut registry = ClassRegistry::new();

        // Register Convert class (multi-parameter: class Convert a b where convert :: a -> b)
        let convert_class = ClassInfo {
            name: Symbol::intern("Convert"),
            param_count: 2,
            methods: vec![Symbol::intern("convert")],
            method_types: FxHashMap::default(),
            superclasses: vec![],
            superclass_params: vec![],
            superclass_args: Vec::new(),
            defaults: FxHashMap::default(),
            assoc_types: vec![],
        };
        registry.register_class(convert_class);

        // Register instance Convert Int String
        let int_ty = Ty::Con(TyCon::new(Symbol::intern("Int"), Kind::Star));
        let string_ty = Ty::Con(TyCon::new(Symbol::intern("String"), Kind::Star));

        let mut methods = FxHashMap::default();
        methods.insert(Symbol::intern("convert"), DefId::new(200));

        let convert_int_string = InstanceInfo::new_multi(
            Symbol::intern("Convert"),
            vec![int_ty.clone(), string_ty.clone()],
            methods.clone(),
        );
        registry.register_instance(convert_int_string);

        // Register instance Convert Int Bool
        let bool_ty = Ty::Con(TyCon::new(Symbol::intern("Bool"), Kind::Star));
        methods.insert(Symbol::intern("convert"), DefId::new(201));

        let convert_int_bool = InstanceInfo::new_multi(
            Symbol::intern("Convert"),
            vec![int_ty.clone(), bool_ty.clone()],
            methods,
        );
        registry.register_instance(convert_int_bool);

        // Test multi-param lookup: Convert Int String should resolve
        let result = registry.resolve_instance_multi(
            Symbol::intern("Convert"),
            &[int_ty.clone(), string_ty.clone()],
        );
        assert!(result.is_some());
        let (instance, _subst) = result.unwrap();
        assert_eq!(instance.instance_types.len(), 2);

        // Test multi-param lookup: Convert Int Bool should resolve
        let result2 = registry.resolve_instance_multi(
            Symbol::intern("Convert"),
            &[int_ty.clone(), bool_ty.clone()],
        );
        assert!(result2.is_some());

        // Test multi-param lookup: Convert String Int should NOT resolve
        let no_instance = registry.resolve_instance_multi(
            Symbol::intern("Convert"),
            &[string_ty.clone(), int_ty.clone()],
        );
        assert!(no_instance.is_none());

        // Test that wrong number of args fails
        let wrong_arity = registry.resolve_instance_multi(
            Symbol::intern("Convert"),
            std::slice::from_ref(&int_ty), // Only one arg instead of two
        );
        assert!(wrong_arity.is_none());
    }

    #[test]
    fn test_types_match_multi() {
        let int_ty = Ty::Con(TyCon::new(Symbol::intern("Int"), Kind::Star));
        let string_ty = Ty::Con(TyCon::new(Symbol::intern("String"), Kind::Star));
        let bool_ty = Ty::Con(TyCon::new(Symbol::intern("Bool"), Kind::Star));

        // Same types match (returns Some with empty substitution)
        let result = types_match_multi(
            &[int_ty.clone(), string_ty.clone()],
            &[int_ty.clone(), string_ty.clone()],
        );
        assert!(result.is_some());
        assert!(result.unwrap().is_empty());

        // Different types don't match
        assert!(types_match_multi(
            &[int_ty.clone(), string_ty.clone()],
            &[int_ty.clone(), bool_ty.clone()]
        )
        .is_none());

        // Different lengths don't match
        assert!(types_match_multi(
            &[int_ty.clone(), string_ty.clone()],
            std::slice::from_ref(&int_ty)
        )
        .is_none());

        // Empty matches empty
        assert!(types_match_multi(&[], &[]).is_some());
    }

    #[test]
    fn test_instance_info_constructors() {
        let int_ty = Ty::Con(TyCon::new(Symbol::intern("Int"), Kind::Star));
        let string_ty = Ty::Con(TyCon::new(Symbol::intern("String"), Kind::Star));
        let methods = FxHashMap::default();

        // Test single constructor
        let single =
            InstanceInfo::new_single(Symbol::intern("Eq"), int_ty.clone(), methods.clone());
        assert_eq!(single.instance_types.len(), 1);
        assert!(single.first_type().is_some());

        // Test multi constructor
        let multi = InstanceInfo::new_multi(
            Symbol::intern("Convert"),
            vec![int_ty.clone(), string_ty.clone()],
            methods,
        );
        assert_eq!(multi.instance_types.len(), 2);
        assert!(multi.first_type().is_some());
    }

    #[test]
    fn test_associated_types() {
        let mut registry = ClassRegistry::new();

        // Create a class with an associated type:
        // class Container c where
        //   type Element c
        //   empty :: c
        //   insert :: Element c -> c -> c
        let container_class = ClassInfo {
            name: Symbol::intern("Container"),
            param_count: 1,
            methods: vec![Symbol::intern("empty"), Symbol::intern("insert")],
            method_types: FxHashMap::default(),
            superclasses: vec![],
            superclass_params: vec![],
            superclass_args: Vec::new(),
            defaults: FxHashMap::default(),
            assoc_types: vec![AssocTypeInfo {
                name: Symbol::intern("Element"),
                params: vec![],
                kind: Kind::Star,
                default: None,
            }],
        };
        registry.register_class(container_class);

        // Register instance Container [a] where type Element [a] = a
        let a_tyvar = bhc_types::TyVar::new_star(0);
        let list_a = Ty::App(
            Box::new(Ty::Con(TyCon::new(Symbol::intern("[]"), Kind::Star))),
            Box::new(Ty::Var(a_tyvar.clone())),
        );

        let a_ty = Ty::Var(a_tyvar);

        let mut methods = FxHashMap::default();
        methods.insert(Symbol::intern("empty"), DefId::new(500));
        methods.insert(Symbol::intern("insert"), DefId::new(501));

        let mut assoc_impls = FxHashMap::default();
        assoc_impls.insert(Symbol::intern("Element"), a_ty.clone());

        let list_instance = InstanceInfo {
            class: Symbol::intern("Container"),
            instance_types: vec![list_a.clone()],
            methods,
            superclass_instances: vec![],
            assoc_type_impls: assoc_impls,
            instance_constraints: vec![],
        };
        registry.register_instance(list_instance);

        // Test associated type lookup
        let assoc_types = registry.class_assoc_types(Symbol::intern("Container"));
        assert_eq!(assoc_types.len(), 1);
        assert_eq!(assoc_types[0], Symbol::intern("Element"));

        // Test lookup_assoc_type_class
        let class_name = registry.lookup_assoc_type_class(Symbol::intern("Element"));
        assert_eq!(class_name, Some(Symbol::intern("Container")));

        // Test lookup_assoc_type
        let assoc_info = registry.lookup_assoc_type(Symbol::intern("Element"));
        assert!(assoc_info.is_some());
        assert_eq!(assoc_info.unwrap().name, Symbol::intern("Element"));

        // Test that non-existent associated types return None
        let no_assoc = registry.lookup_assoc_type(Symbol::intern("NotAnAssocType"));
        assert!(no_assoc.is_none());
    }

    #[test]
    fn test_polymorphic_instance_matching() {
        let mut registry = ClassRegistry::new();

        // Register Eq class
        let eq_class = ClassInfo {
            name: Symbol::intern("Eq"),
            param_count: 1,
            methods: vec![Symbol::intern("==")],
            method_types: FxHashMap::default(),
            superclasses: vec![],
            superclass_params: vec![],
            superclass_args: Vec::new(),
            defaults: FxHashMap::default(),
            assoc_types: vec![],
        };
        registry.register_class(eq_class);

        // Register a polymorphic instance: instance Eq a => Eq [a]
        // This means: if we have Eq a, we can derive Eq [a]
        let a_tyvar = bhc_types::TyVar::new_star(0);
        let a_ty = Ty::Var(a_tyvar.clone());

        // [a] type = List applied to a
        let list_a = Ty::App(
            Box::new(Ty::Con(TyCon::new(Symbol::intern("[]"), Kind::Star))),
            Box::new(a_ty.clone()),
        );

        let mut methods = FxHashMap::default();
        methods.insert(Symbol::intern("=="), DefId::new(100));

        let eq_list_instance = InstanceInfo {
            class: Symbol::intern("Eq"),
            instance_types: vec![list_a.clone()],
            methods,
            // Superclass instance: the Eq a constraint gets stored here as just `a`
            // When we match Eq [Int], we substitute a -> Int to get Eq Int
            superclass_instances: vec![a_ty.clone()],
            assoc_type_impls: FxHashMap::default(),
            instance_constraints: vec![],
        };
        registry.register_instance(eq_list_instance);

        // Now try to resolve Eq [Int]
        let int_ty = Ty::Con(TyCon::new(Symbol::intern("Int"), Kind::Star));
        let list_int = Ty::App(
            Box::new(Ty::Con(TyCon::new(Symbol::intern("[]"), Kind::Star))),
            Box::new(int_ty.clone()),
        );

        let result = registry.resolve_instance(Symbol::intern("Eq"), &list_int);
        assert!(result.is_some(), "Should find Eq [Int] via Eq [a] instance");

        let (instance, subst) = result.unwrap();
        assert_eq!(instance.class, Symbol::intern("Eq"));

        // The substitution should map type variable 'a' (id=0) to Int
        assert!(!subst.is_empty(), "Substitution should not be empty");

        // Apply the substitution to the superclass instance type
        // This should give us Int (the type for the Eq a constraint)
        let superclass_ty = &instance.superclass_instances[0];
        let concrete_superclass_ty = subst.apply(superclass_ty);

        // The concrete superclass type should be Int
        match &concrete_superclass_ty {
            Ty::Con(c) => assert_eq!(c.name, Symbol::intern("Int")),
            _ => panic!("Expected Int type, got {:?}", concrete_superclass_ty),
        }
    }

    #[test]
    fn test_polymorphic_multi_param_instance() {
        let mut registry = ClassRegistry::new();

        // Register a multi-param class: class Convert a b where convert :: a -> b
        let convert_class = ClassInfo {
            name: Symbol::intern("Convert"),
            param_count: 2,
            methods: vec![Symbol::intern("convert")],
            method_types: FxHashMap::default(),
            superclasses: vec![],
            superclass_params: vec![],
            superclass_args: Vec::new(),
            defaults: FxHashMap::default(),
            assoc_types: vec![],
        };
        registry.register_class(convert_class);

        // Register a polymorphic instance: instance Convert a [a]
        // This converts any type to a singleton list
        let a_tyvar = bhc_types::TyVar::new_star(0);
        let a_ty = Ty::Var(a_tyvar.clone());

        let list_a = Ty::App(
            Box::new(Ty::Con(TyCon::new(Symbol::intern("[]"), Kind::Star))),
            Box::new(a_ty.clone()),
        );

        let mut methods = FxHashMap::default();
        methods.insert(Symbol::intern("convert"), DefId::new(200));

        let convert_a_lista = InstanceInfo::new_multi(
            Symbol::intern("Convert"),
            vec![a_ty.clone(), list_a.clone()],
            methods,
        );
        registry.register_instance(convert_a_lista);

        // Try to resolve Convert Int [Int]
        let int_ty = Ty::Con(TyCon::new(Symbol::intern("Int"), Kind::Star));
        let list_int = Ty::App(
            Box::new(Ty::Con(TyCon::new(Symbol::intern("[]"), Kind::Star))),
            Box::new(int_ty.clone()),
        );

        let result = registry.resolve_instance_multi(
            Symbol::intern("Convert"),
            &[int_ty.clone(), list_int.clone()],
        );
        assert!(
            result.is_some(),
            "Should find Convert Int [Int] via Convert a [a]"
        );

        let (instance, subst) = result.unwrap();
        assert_eq!(instance.class, Symbol::intern("Convert"));
        assert!(!subst.is_empty(), "Substitution should map a -> Int");

        // Apply substitution to 'a' should give Int
        let applied = subst.apply(&a_ty);
        match &applied {
            Ty::Con(c) => assert_eq!(c.name, Symbol::intern("Int")),
            _ => panic!("Expected Int, got {:?}", applied),
        }

        // Try to resolve Convert Int [Bool] - should NOT match
        let bool_ty = Ty::Con(TyCon::new(Symbol::intern("Bool"), Kind::Star));
        let list_bool = Ty::App(
            Box::new(Ty::Con(TyCon::new(Symbol::intern("[]"), Kind::Star))),
            Box::new(bool_ty.clone()),
        );

        let no_match = registry
            .resolve_instance_multi(Symbol::intern("Convert"), &[int_ty.clone(), list_bool]);
        assert!(
            no_match.is_none(),
            "Convert Int [Bool] should NOT match Convert a [a]"
        );
    }
}
