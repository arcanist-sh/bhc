//! Interface file generation from compiled modules.
//!
//! Generates `.bhi` interface files that capture the public API of a module,
//! enabling separate compilation and type checking without source code.

use crate::{
    ClassMethod, Constraint, DataConstructor, ExportedClass, ExportedInstance,
    ExportedPatternSynonym, ExportedType, ExportedValue, InterfacePat, Kind, ModuleInterface, Type,
    TypeDefinition, TypeSignature,
};
use bhc_ast::Module as AstModule;
use bhc_types::Ty as TyckTy;
use std::collections::HashMap;

/// A resolved type synonym: (parameter placeholders, expanded RHS in interface form).
type AliasMap = HashMap<String, (Vec<String>, Type)>;

/// A module name as written, `Data.Map`.
fn dotted(module: &bhc_ast::ModuleName) -> String {
    let parts: Vec<&str> = module.parts.iter().map(|s| s.as_str()).collect();
    parts.join(".")
}

/// Generate a module interface from a parsed AST and type-checked module.
///
/// Extracts exported values, types, classes, and instances to produce a
/// `ModuleInterface` suitable for serialization to a `.bhi` file.
pub fn generate_interface(
    module_name: &str,
    ast: &AstModule,
    typed: &bhc_typeck::TypedModule,
    imported_class_params: &HashMap<String, usize>,
    imported_class_methods: &HashMap<String, Vec<String>>,
) -> ModuleInterface {
    let mut iface = ModuleInterface::new(module_name);

    // The qualifiers that name the lazy Text module, for `convert_ast_type`.
    let lazy_text_qualifiers: Vec<String> = ast
        .imports
        .iter()
        .filter(|imp| {
            matches!(
                imp.module.to_string().as_str(),
                "Data.Text.Lazy" | "Data.Text.Internal.Lazy"
            )
        })
        .flat_map(|imp| {
            let mut names = vec![imp.module.to_string()];
            if let Some(alias) = &imp.alias {
                names.push(alias.to_string());
            }
            names
        })
        .collect();
    LAZY_TEXT_QUALIFIERS.with(|q| *q.borrow_mut() = lazy_text_qualifiers);
    let lazy_bytestring_qualifiers: Vec<String> = ast
        .imports
        .iter()
        .filter(|imp| {
            matches!(
                imp.module.to_string().as_str(),
                "Data.ByteString.Lazy"
                    | "Data.ByteString.Lazy.Char8"
                    | "Data.ByteString.Lazy.Internal"
            )
        })
        .flat_map(|imp| {
            let mut names = vec![imp.module.to_string()];
            if let Some(alias) = &imp.alias {
                names.push(alias.to_string());
            }
            names
        })
        .collect();
    LAZY_BYTESTRING_QUALIFIERS.with(|q| *q.borrow_mut() = lazy_bytestring_qualifiers);
    BARE_BYTESTRING_LAZY.with(|b| b.set(bhc_ast::bare_bytestring_is_lazy(&ast.imports)));
    BARE_TEXT_LAZY.with(|b| b.set(bhc_ast::bare_text_is_lazy(&ast.imports)));

    // Compute a simple hash from the source for consistency checking
    iface.header.module_hash = compute_module_hash(module_name);

    // Build a type-synonym map from the module's typeck aliases (local AND
    // imported). Exported signatures are expanded against it so the `.bhi` is
    // self-contained: a consumer that does not import a synonym's defining
    // module can still unfold it (e.g. `Text.Parsec.String` uses `runP` whose
    // signature mentions `SourceName` from `Text.Parsec.Pos`, which it does not
    // import directly).
    let aliases = build_alias_map(typed);

    // Number of type parameters per class declared in this module, so a
    // multi-parameter instance head (`instance Stream S Int`, parsed as a single
    // App spine) can be split into its component types when serialized. Without
    // this, the interface records only one type and a consumer cannot complete a
    // functional dependency (`Stream S t | s -> t`), so the dictionary fails to
    // resolve at the call site.
    // Seed with IMPORTED classes' parameter counts (from the loaded
    // interfaces), then let local declarations override. Without the seed, a
    // module defining an instance of an imported multi-parameter class
    // (`instance Monad m => Stream Sources m Char` — Stream lives in parsec)
    // serialized a flattened one-element head that no consumer could match.
    let mut class_param_count: HashMap<String, usize> = imported_class_params.clone();
    for decl in &ast.decls {
        if let bhc_ast::Decl::ClassDecl(cls) = decl {
            class_param_count.insert(cls.name.name.as_str().to_string(), cls.params.len());
        }
    }

    // Extract exports from AST declarations
    for decl in &ast.decls {
        match decl {
            bhc_ast::Decl::TypeSig(sig) => {
                // Split off a leading constraint context `C a => t` (under an
                // optional `forall`) so it is serialized in the signature's
                // `constraints`. Without this, a consumer importing a
                // constrained function reconstructs a scheme with NO
                // constraints, so call-site dictionary resolution omits the
                // dictionary and every following argument shifts by one.
                let mut cursor = &sig.ty;
                if let bhc_ast::Type::Forall(_, inner, _) = cursor {
                    cursor = inner.as_ref();
                }
                let (sig_constraints, bare_ty): (Vec<Constraint>, &bhc_ast::Type) = match cursor {
                    bhc_ast::Type::Constrained(cs, inner, _) => (
                        cs.iter().map(convert_ast_constraint).collect(),
                        inner.as_ref(),
                    ),
                    other => (Vec::new(), other),
                };
                for name in &sig.names {
                    let exported_ty = expand_synonyms(convert_ast_type(bare_ty), &aliases, 0);
                    iface.add_value(ExportedValue {
                        name: name.name.as_str().to_string(),
                        signature: TypeSignature {
                            type_vars: Vec::new(),
                            constraints: sig_constraints.clone(),
                            ty: exported_ty,
                        },
                        inline: crate::InlineInfo::None,
                        arity: None,
                    });
                }
            }
            // A foreign import is a function of its declared type, whose
            // Haskell wrapper the module defines (bhc-hir-to-core).
            bhc_ast::Decl::Foreign(fd) if matches!(fd.kind, bhc_ast::ForeignKind::Import) => {
                iface.add_value(ExportedValue {
                    name: fd.name.name.as_str().to_string(),
                    signature: TypeSignature {
                        type_vars: Vec::new(),
                        constraints: Vec::new(),
                        ty: expand_synonyms(convert_ast_type(&fd.ty), &aliases, 0),
                    },
                    inline: crate::InlineInfo::None,
                    arity: None,
                });
            }
            bhc_ast::Decl::DataDecl(data) => {
                let params: Vec<String> = data
                    .params
                    .iter()
                    .map(|p| p.name.name.as_str().to_string())
                    .collect();
                // GADT constructors too (`data T a where C :: Int -> T a`):
                // left out, an importer found none of them under `-c`.
                let constructors: Vec<DataConstructor> = data
                    .constrs
                    .iter()
                    .map(convert_con_decl)
                    .chain(data.gadt_constrs.iter().map(convert_gadt_con_decl))
                    .collect();
                let kind = params_to_kind(params.len());
                iface.add_type(ExportedType {
                    name: data.name.name.as_str().to_string(),
                    params,
                    kind,
                    definition: Some(TypeDefinition::Data(constructors)),
                });
            }
            // A data family instance's constructors are exported under the
            // family's name, all instances' together (hashable's
            // `HashArgs (..)`); the importer types each at the family
            // applied to fresh variables.
            bhc_ast::Decl::DataInstanceDecl(inst) => {
                let constructors: Vec<DataConstructor> = inst
                    .constrs
                    .iter()
                    .map(convert_con_decl)
                    .chain(inst.gadt_constrs.iter().map(convert_gadt_con_decl))
                    .collect();
                let name = inst.family_name.name.as_str().to_string();
                let existing = iface.types.iter_mut().find(|t| t.name == name);
                match existing {
                    Some(ExportedType {
                        definition: Some(TypeDefinition::Data(cons)),
                        ..
                    }) => {
                        cons.extend(constructors);
                    }
                    Some(t) => t.definition = Some(TypeDefinition::Data(constructors)),
                    None => {
                        let params: Vec<String> =
                            (0..inst.args.len()).map(|i| format!("f{i}")).collect();
                        let kind = params_to_kind(params.len());
                        iface.add_type(ExportedType {
                            name,
                            params,
                            kind,
                            definition: Some(TypeDefinition::Data(constructors)),
                        });
                    }
                }
            }
            bhc_ast::Decl::Newtype(nt) => {
                let params: Vec<String> = nt
                    .params
                    .iter()
                    .map(|p| p.name.name.as_str().to_string())
                    .collect();
                let con = convert_con_decl(&nt.constr);
                let kind = params_to_kind(params.len());
                iface.add_type(ExportedType {
                    name: nt.name.name.as_str().to_string(),
                    params,
                    kind,
                    definition: Some(TypeDefinition::Newtype(con)),
                });
                // GeneralizedNewtypeDeriving: carry the monad-stack instances
                // (Functor/Applicative/Monad) so importing modules can dispatch
                // `fmap`/`pure`/`<*>`/`return`/`>>=` at this newtype. HIR->Core
                // emits the impls as external `$instance_{method}_{Name}`
                // symbols (matching the consumer's reconstruction), harvested as
                // interface instance methods. Only these classes take part in
                // transformer-newtype deriving. A newtype may carry parameters
                // BEFORE the one the class abstracts over (`Future s a` wraps
                // `Reader s a`), and the instance head is then the newtype
                // applied to the rest — pandoc's `Future` was invisible to
                // importing modules, so `liftA2 (<>)` in its `Semigroup`
                // instance had no `>>=` to build from.
                record_parameterless_user_class_instances(
                    &mut iface,
                    nt,
                    ast,
                    imported_class_methods,
                );
                if bhc_types::io_closure_mode() {
                    record_newtype_derived_instances(&mut iface, nt, ast, imported_class_methods);
                } else if !nt.params.is_empty() {
                    for clause in &nt.deriving {
                        let methods: Vec<String> = match clause.class.name.as_str() {
                            "Functor" => vec!["fmap".to_string()],
                            "Applicative" => {
                                vec!["pure".to_string(), "<*>".to_string()]
                            }
                            "Monad" => {
                                vec!["return".to_string(), ">>=".to_string(), ">>".to_string()]
                            }
                            _ => continue,
                        };
                        let head = nt.params[..nt.params.len() - 1].iter().fold(
                            Type::Con(nt.name.name.as_str().to_string()),
                            |acc, p| {
                                Type::App(
                                    Box::new(acc),
                                    Box::new(Type::Var(p.name.name.as_str().to_string())),
                                )
                            },
                        );
                        iface.add_instance(ExportedInstance {
                            class: clause.class.name.as_str().to_string(),
                            types: vec![head],
                            constraints: Vec::new(),
                            methods,
                            assoc_types: Vec::new(),
                        });
                    }
                }
            }
            bhc_ast::Decl::TypeAlias(ta) => {
                let params: Vec<String> = ta
                    .params
                    .iter()
                    .map(|p| p.name.name.as_str().to_string())
                    .collect();
                let kind = params_to_kind(params.len());
                iface.add_type(ExportedType {
                    name: ta.name.name.as_str().to_string(),
                    params,
                    kind,
                    definition: Some(TypeDefinition::TypeSynonym(convert_quantified_type(&ta.ty))),
                });
            }
            bhc_ast::Decl::ClassDecl(cls) => {
                let params: Vec<String> = cls
                    .params
                    .iter()
                    .map(|p| p.name.name.as_str().to_string())
                    .collect();
                let supers: Vec<Constraint> =
                    cls.context.iter().map(convert_ast_constraint).collect();
                // Methods with a default implementation in the class body
                // (a FunBind alongside the TypeSigs). Consumers use this to
                // apply the exported default fn when an instance omits the
                // method, instead of fabricating a nonexistent
                // `$instance_{method}_{Type}` extern.
                let default_names: std::collections::HashSet<&str> = cls
                    .methods
                    .iter()
                    .filter_map(|d| {
                        if let bhc_ast::Decl::FunBind(fb) = d {
                            Some(fb.name.name.as_str())
                        } else {
                            None
                        }
                    })
                    .collect();
                // Extract method signatures from class body declarations
                let methods: Vec<ClassMethod> = cls
                    .methods
                    .iter()
                    .filter_map(|d| {
                        if let bhc_ast::Decl::TypeSig(sig) = d {
                            let aliases = &aliases;
                            let default_names = &default_names;
                            let class_params = &params;
                            let class_name = cls.name.name.as_str();
                            Some(sig.names.iter().map(move |name| {
                                ClassMethod {
                                    name: name.name.as_str().to_string(),
                                    signature: TypeSignature {
                                        type_vars: Vec::new(),
                                        // The method's implicit class constraint
                                        // (`HasReaderOptions st => ...`), sharing
                                        // the class param var with the sig type.
                                        // Consumers use it to extract the class
                                        // param's instantiation from a recorded
                                        // occurrence type when the param appears
                                        // in neither argument nor result head.
                                        //
                                        // Followed by the method's OWN context
                                        // (`query :: Monoid c => …`): an
                                        // importer passes those constraints'
                                        // dictionaries at every use.
                                        constraints: std::iter::once(Constraint {
                                            class: class_name.to_string(),
                                            args: class_params
                                                .iter()
                                                .map(|p| Type::Var(p.clone()))
                                                .collect(),
                                        })
                                        .chain(method_own_context(&sig.ty))
                                        .collect(),
                                        ty: expand_synonyms(convert_ast_type(&sig.ty), aliases, 0),
                                    },
                                    has_default: default_names.contains(name.name.as_str()),
                                    default_constraints: cls
                                        .default_sigs
                                        .iter()
                                        .filter_map(|d| match d {
                                            bhc_ast::Decl::TypeSig(ds)
                                                if ds.names.iter().any(|n| n.name == name.name) =>
                                            {
                                                Some(method_own_context(&ds.ty))
                                            }
                                            _ => None,
                                        })
                                        .flatten()
                                        .filter(|c| c.class != *class_name)
                                        // The method's own constraints are
                                        // passed at the call, not by the
                                        // instance (see hir-to-core's
                                        // `register_class_def`).
                                        .filter(|c| !method_own_context(&sig.ty).contains(c))
                                        .collect(),
                                }
                            }))
                        } else {
                            None
                        }
                    })
                    .flatten()
                    .collect();
                let param_index = |ident: &bhc_intern::Ident| {
                    params.iter().position(|p| p == ident.name.as_str())
                };
                let fundeps = cls
                    .fundeps
                    .iter()
                    .map(|fd| {
                        (
                            fd.from.iter().filter_map(param_index).collect(),
                            fd.to.iter().filter_map(param_index).collect(),
                        )
                    })
                    .collect();
                iface.add_class(ExportedClass {
                    name: cls.name.name.as_str().to_string(),
                    params,
                    superclasses: supers,
                    methods,
                    fundeps,
                });
            }
            bhc_ast::Decl::InstanceDecl(inst) => {
                let constraints: Vec<Constraint> =
                    inst.context.iter().map(convert_ast_constraint).collect();
                let param_count = class_param_count
                    .get(inst.class.name.as_str())
                    .copied()
                    .unwrap_or(1);
                let types: Vec<Type> = flatten_instance_head(&inst.ty, param_count)
                    .iter()
                    .map(|t| convert_ast_type(t))
                    .collect();
                let methods: Vec<String> = inst
                    .methods
                    .iter()
                    .filter_map(|m| {
                        if let bhc_ast::Decl::FunBind(fb) = m {
                            Some(fb.name.name.as_str().to_string())
                        } else {
                            None
                        }
                    })
                    .collect();
                let assoc_types = inst
                    .assoc_type_defs
                    .iter()
                    .map(|d| crate::AssocTypeEquation {
                        name: d.name.name.as_str().to_string(),
                        args: d.args.iter().map(convert_ast_type).collect(),
                        rhs: convert_ast_type(&d.rhs),
                    })
                    .collect();
                iface.add_instance(ExportedInstance {
                    class: inst.class.name.as_str().to_string(),
                    types,
                    constraints,
                    methods,
                    assoc_types,
                });
            }
            bhc_ast::Decl::TypeFamilyDecl(family) => {
                for equation in &family.equations {
                    iface.type_family_equations.push(crate::AssocTypeEquation {
                        name: family.name.name.as_str().to_string(),
                        args: equation.args.iter().map(convert_ast_type).collect(),
                        rhs: convert_ast_type(&equation.rhs),
                    });
                }
            }
            bhc_ast::Decl::TypeInstanceDecl(inst) => {
                iface.type_family_equations.push(crate::AssocTypeEquation {
                    name: inst.name.name.as_str().to_string(),
                    args: inst.args.iter().map(convert_ast_type).collect(),
                    rhs: convert_ast_type(&inst.rhs),
                });
            }
            // `deriving instance Monoid Blocks`: HIR->Core emits the methods
            // as `$instance_{method}_{Type}` (see
            // `derive_value_class_via_synonym`), so importers must see the
            // instance or they fall onto another `Many` instance.
            bhc_ast::Decl::StandaloneDeriving(sd) => {
                // Only a synonym declared here: that is the case HIR->Core
                // derives (an unsupported direct newtype target emits nothing,
                // and advertising it would leave importers unlinked).
                let is_local_synonym = matches!(&sd.ty, bhc_ast::Type::Con(c, _)
                    if ast.decls.iter().any(|d| matches!(d,
                        bhc_ast::Decl::TypeAlias(ta) if ta.name.name == c.name)));
                if !is_local_synonym {
                    continue;
                }
                let methods: Vec<String> = match sd.class.name.as_str() {
                    "Semigroup" => vec!["<>".to_string()],
                    "Monoid" => vec!["mempty".to_string(), "mappend".to_string()],
                    _ => continue,
                };
                iface.add_instance(ExportedInstance {
                    class: sd.class.name.as_str().to_string(),
                    types: vec![convert_ast_type(&sd.ty)],
                    constraints: Vec::new(),
                    methods,
                    assoc_types: Vec::new(),
                });
            }
            // Other declarations (fixity, foreign, etc.); a FunBind without a
            // signature is exported below with its inferred type.
            _ => {}
        }
    }

    // Top-level functions written without a signature are exported with the
    // type the checker inferred. They were left out, so an importer could not
    // find them at all (colour's `Data.Colour.Chan.over`).
    let signed: std::collections::HashSet<&str> = ast
        .decls
        .iter()
        .filter_map(|d| match d {
            bhc_ast::Decl::TypeSig(sig) => Some(sig.names.iter().map(|n| n.name.as_str())),
            _ => None,
        })
        .flatten()
        .collect();
    let mut unsigned: Vec<&str> = ast
        .decls
        .iter()
        .filter_map(|d| match d {
            bhc_ast::Decl::FunBind(fb) => Some(fb.name.name.as_str()),
            _ => None,
        })
        .filter(|name| !name.starts_with('$') && !signed.contains(name))
        .collect();
    unsigned.dedup();
    for name in unsigned {
        let scheme = typed.hir.items.iter().find_map(|item| match item {
            bhc_hir::Item::Value(v) if v.name.as_str() == name => typed.def_schemes.get(&v.id),
            _ => None,
        });
        let Some(scheme) = scheme else {
            continue;
        };
        let Some(ty) = ty_to_iface(&scheme.ty) else {
            continue;
        };
        let constraints: Option<Vec<Constraint>> = scheme
            .constraints
            .iter()
            .map(|c| {
                Some(Constraint {
                    class: c.class.as_str().to_string(),
                    args: c.args.iter().map(ty_to_iface).collect::<Option<Vec<_>>>()?,
                })
            })
            .collect();
        let Some(constraints) = constraints else {
            continue;
        };
        iface.add_value(ExportedValue {
            name: name.to_string(),
            signature: TypeSignature {
                type_vars: Vec::new(),
                constraints,
                ty: expand_synonyms(ty, &aliases, 0),
            },
            inline: crate::InlineInfo::None,
            arity: None,
        });
    }

    record_generated_instances(&mut iface, typed);

    // Record re-exports so the consumer side can resolve names this module
    // exports but does not declare. Whole-module re-exports (`module X`)
    // become `(X, "*")` entries chased into X's interface — a facade like
    // Text.Pandoc.Class carries none of its submodules' declarations locally,
    // so without this its interface would be empty. Name-level re-exports
    // (`module Foo (bar) where import Baz (bar)`) become `(bar, origin)`
    // entries, with origin `""` when no explicit import list names them (an
    // open import); consumers chase the origin or fall back to a stub
    // binding, mirroring the source loader's re-export stubs. `module M`
    // naming the module itself re-exports the local declarations, already
    // included above.
    if let Some(export_list) = &ast.exports {
        let mut local_values: std::collections::HashSet<&str> = std::collections::HashSet::new();
        let mut local_types: std::collections::HashSet<&str> = std::collections::HashSet::new();
        for decl in &ast.decls {
            match decl {
                bhc_ast::Decl::TypeSig(sig) => {
                    local_values.extend(sig.names.iter().map(|n| n.name.as_str()));
                }
                bhc_ast::Decl::FunBind(fb) => {
                    local_values.insert(fb.name.name.as_str());
                }
                bhc_ast::Decl::DataDecl(d) => {
                    local_types.insert(d.name.name.as_str());
                }
                bhc_ast::Decl::Newtype(nt) => {
                    local_types.insert(nt.name.name.as_str());
                }
                bhc_ast::Decl::TypeAlias(ta) => {
                    local_types.insert(ta.name.name.as_str());
                }
                bhc_ast::Decl::ClassDecl(cls) => {
                    local_types.insert(cls.name.name.as_str());
                    for m in &cls.methods {
                        if let bhc_ast::Decl::TypeSig(sig) = m {
                            local_values.extend(sig.names.iter().map(|n| n.name.as_str()));
                        }
                    }
                }
                _ => {}
            }
        }

        // Origin module(s) for a re-exported name. An explicit import list
        // naming it gives the definitive origin. Otherwise, every unqualified
        // open/hiding import (that doesn't hide the name) is a CANDIDATE,
        // joined with ';' for the consumer to try in order — a facade like
        // Org.Parsing re-exports `QuoteContext (..)` obtained via `import
        // Text.Pandoc.Parsing hiding (..)`, and with no candidates the
        // consumer can only stub the type, losing its (..) children.
        let import_origin = |name: &str, want_type: bool, qualifier: Option<&str>| -> String {
            let module_of = |import: &bhc_ast::ImportDecl| -> String { dotted(&import.module) };
            let item_matches = |item: &bhc_ast::Import| match item {
                bhc_ast::Import::Var(i, _) => !want_type && i.name.as_str() == name,
                bhc_ast::Import::Type(i, _, _) => want_type && i.name.as_str() == name,
                bhc_ast::Import::Pattern(_, _) => false,
            };
            let mut candidates: Vec<String> = Vec::new();
            // A name exported under its qualifier (`module M (C.choice) where
            // import qualified N as C`) comes from the imports with that
            // qualifier. A bare one never comes from a qualified import:
            // pandoc-types' `(<>)`, the Prelude's, was recorded as coming from
            // its `import qualified Data.Text as T`, so every `B.<>` was
            // `Text`'s. A type's export keeps no qualifier, so for types the
            // qualified imports stay candidates, after the others.
            let mut qualified: Vec<String> = Vec::new();
            for import in &ast.imports {
                if let Some(qualifier) = qualifier {
                    if dotted(import.alias.as_ref().unwrap_or(&import.module)) != qualifier {
                        continue;
                    }
                } else if import.qualified && !want_type {
                    continue;
                }
                match &import.spec {
                    Some(bhc_ast::ImportSpec::Only(items)) => {
                        if items.iter().any(item_matches) {
                            return module_of(import);
                        }
                    }
                    Some(bhc_ast::ImportSpec::Hiding(items)) if items.iter().any(item_matches) => {}
                    _ if import.qualified => qualified.push(module_of(import)),
                    _ => candidates.push(module_of(import)),
                }
            }
            candidates.append(&mut qualified);
            candidates.join(";")
        };

        for exp in export_list {
            match exp {
                bhc_ast::Export::Module(m, _) => {
                    let name = m
                        .parts
                        .iter()
                        .map(|s| s.as_str())
                        .collect::<Vec<_>>()
                        .join(".");
                    if name == module_name {
                        continue;
                    }
                    // `module P` naming an import ALIAS (`import
                    // Data.Functor.Classes as P`): what each unqualified
                    // import under it brings, by the modules' real names.
                    let aliased: Vec<&bhc_ast::ImportDecl> = ast
                        .imports
                        .iter()
                        .filter(|i| {
                            !i.qualified
                                && i.alias.as_ref().is_some_and(|a| {
                                    a.parts
                                        .iter()
                                        .map(|s| s.as_str())
                                        .collect::<Vec<_>>()
                                        .join(".")
                                        == name
                                })
                        })
                        .collect();
                    if aliased.is_empty() {
                        iface.reexports.insert(name, "*".to_string());
                        continue;
                    }
                    for import in aliased {
                        let origin = import
                            .module
                            .parts
                            .iter()
                            .map(|s| s.as_str())
                            .collect::<Vec<_>>()
                            .join(".");
                        match &import.spec {
                            Some(bhc_ast::ImportSpec::Only(items)) => {
                                for item in items {
                                    match item {
                                        bhc_ast::Import::Var(ident, _) => {
                                            iface.reexports.insert(
                                                ident.name.as_str().to_string(),
                                                origin.clone(),
                                            );
                                        }
                                        bhc_ast::Import::Type(ident, children, _) => {
                                            let key =
                                                if children.is_none() { "type0" } else { "type" };
                                            iface.reexports.insert(
                                                format!("{key}:{}", ident.name.as_str()),
                                                origin.clone(),
                                            );
                                        }
                                        bhc_ast::Import::Pattern(_, _) => {}
                                    }
                                }
                            }
                            // An open or hiding import: the whole module (a
                            // hiding list is not subtracted).
                            _ => {
                                iface.reexports.insert(origin, "*".to_string());
                            }
                        }
                    }
                }
                bhc_ast::Export::Var(ident, _) | bhc_ast::Export::QualVar(_, ident, _) => {
                    let name = ident.name.as_str();
                    let qualifier = match exp {
                        bhc_ast::Export::QualVar(module, _, _) => Some(dotted(module)),
                        _ => None,
                    };
                    if !local_values.contains(name) {
                        iface.reexports.insert(
                            name.to_string(),
                            import_origin(name, false, qualifier.as_deref()),
                        );
                    }
                }
                bhc_ast::Export::Type(ident, children, _) => {
                    let name = ident.name.as_str();
                    if !local_types.contains(name) {
                        // `type0:` for a type re-exported without children
                        // (`module Data.Colour (Colour) where import
                        // Data.Colour.Internal`): its constructors stay
                        // hidden, as in GHC. Expanded, `Internal`'s `RGB`
                        // constructor reached every importer and shadowed
                        // `Data.Colour.RGB`'s.
                        let key = if children.is_none() { "type0" } else { "type" };
                        iface
                            .reexports
                            .insert(format!("{key}:{name}"), import_origin(name, true, None));
                    }
                }
                bhc_ast::Export::Pattern(_, _) => {}
            }
        }
    }

    // Record import dependencies
    for import in &ast.imports {
        let dep_name = import
            .module
            .parts
            .iter()
            .map(|s| s.as_str())
            .collect::<Vec<_>>()
            .join(".");
        iface.dependencies.push(crate::InterfaceDependency {
            module: dep_name,
            hash: 0, // Hash not yet available for dependencies
        });
    }

    // Pattern synonyms, right-hand side included. Exporting only the NAME (as
    // an opaque constructor) resolves a use and then matches the wrong thing:
    // pandoc-types' `SimpleFigure` stands for a `Para` holding an `Image`, and
    // its consumers — `Writers.MediaWiki`, `Writers.Texinfo` — need the shape,
    // not a stand-in.
    for decl in &ast.decls {
        if let bhc_ast::Decl::PatternSynonym(ps) = decl {
            if let Some(pattern) = convert_pat(&ps.pattern) {
                iface.pattern_synonyms.push(ExportedPatternSynonym {
                    name: ps.name.name.as_str().to_string(),
                    args: ps.args.iter().map(|a| a.as_str().to_string()).collect(),
                    pattern,
                });
            }
        }
    }

    iface
}

/// Convert an AST pattern to the interface's restricted form.
///
/// `None` for anything the restricted form cannot express, which leaves the
/// synonym unexported rather than exported wrongly.
fn convert_pat(pat: &bhc_ast::Pat) -> Option<InterfacePat> {
    use bhc_ast::Pat;
    Some(match pat {
        Pat::Wildcard(_) => InterfacePat::Wildcard,
        Pat::Var(i, _) => InterfacePat::Var(i.name.as_str().to_string()),
        Pat::Paren(inner, _) | Pat::Bang(inner, _) | Pat::Lazy(inner, _) => convert_pat(inner)?,
        Pat::Ann(inner, _, _) => convert_pat(inner)?,
        Pat::Con(i, args, _) => InterfacePat::Con(
            i.name.as_str().to_string(),
            args.iter().map(convert_pat).collect::<Option<Vec<_>>>()?,
        ),
        Pat::QualCon(_, i, args, _) => InterfacePat::Con(
            i.name.as_str().to_string(),
            args.iter().map(convert_pat).collect::<Option<Vec<_>>>()?,
        ),
        Pat::Infix(l, op, r, _) => InterfacePat::Infix(
            Box::new(convert_pat(l)?),
            op.name.as_str().to_string(),
            Box::new(convert_pat(r)?),
        ),
        Pat::Tuple(ps, _) => {
            InterfacePat::Tuple(ps.iter().map(convert_pat).collect::<Option<Vec<_>>>()?)
        }
        Pat::List(ps, _) => {
            InterfacePat::List(ps.iter().map(convert_pat).collect::<Option<Vec<_>>>()?)
        }
        Pat::Lit(lit, _) => match lit {
            // A literal beyond 64 bits is not representable in an interface.
            bhc_ast::Lit::Int(n) => InterfacePat::Int(i64::try_from(*n).ok()?),
            bhc_ast::Lit::String(t) => InterfacePat::Str(t.to_string()),
            _ => return None,
        },
        // Only a bare function name as the view: anything else would need an
        // expression language in the interface.
        Pat::View(expr, inner, _) => {
            let name = match expr.as_ref() {
                bhc_ast::Expr::Var(i, _) => i.name.as_str().to_string(),
                _ => return None,
            };
            InterfacePat::View(name, Box::new(convert_pat(inner)?))
        }
        Pat::Record(..) | Pat::QualRecord(..) | Pat::As(..) => return None,
    })
}

/// A GADT constructor's fields, the argument types of its signature under any
/// `forall`, and its context.
fn convert_gadt_con_decl(con: &bhc_ast::GadtConDecl) -> DataConstructor {
    let mut ty = &con.ty;
    let mut existential_context = Vec::new();
    loop {
        ty = match ty {
            bhc_ast::Type::Forall(_, inner, _) | bhc_ast::Type::Paren(inner, _) => inner,
            bhc_ast::Type::Constrained(constraints, inner, _) => {
                existential_context.extend(constraints.iter().map(|c| Constraint {
                    class: c.class.name.as_str().to_string(),
                    args: c.args.iter().map(convert_ast_type).collect(),
                }));
                inner
            }
            _ => break,
        };
    }
    let mut fields = Vec::new();
    while let bhc_ast::Type::Fun(arg, rest, _) = ty {
        fields.push(convert_quantified_type(arg));
        ty = rest;
    }
    DataConstructor {
        name: con.name.name.as_str().to_string(),
        fields,
        field_names: None,
        existential_context,
    }
}

/// Convert an AST constructor declaration to an interface `DataConstructor`.
fn convert_con_decl(con: &bhc_ast::ConDecl) -> DataConstructor {
    let existential_context: Vec<Constraint> = con
        .existential_context
        .iter()
        .map(|c| Constraint {
            class: c.class.name.as_str().to_string(),
            args: c.args.iter().map(convert_ast_type).collect(),
        })
        .collect();
    match &con.fields {
        bhc_ast::ConFields::Positional(types) => DataConstructor {
            name: con.name.name.as_str().to_string(),
            fields: types.iter().map(convert_quantified_type).collect(),
            field_names: None,
            existential_context,
        },
        bhc_ast::ConFields::Record(fields) => DataConstructor {
            name: con.name.name.as_str().to_string(),
            fields: fields
                .iter()
                .map(|f| convert_quantified_type(&f.ty))
                .collect(),
            field_names: Some(
                fields
                    .iter()
                    .map(|f| f.name.name.as_str().to_string())
                    .collect(),
            ),
            existential_context,
        },
    }
}

/// Convert an AST type expression to an interface Type.
/// Type synonyms that bhc's typeck registers UNCONDITIONALLY for every module
/// (see the "standard Haskell type aliases" block in bhc-typeck). Every consumer
/// already has these in scope and can unfold them, so we must NOT expand them
/// into exported signatures — several (`Attr`, `Markup`, `Parsec`, …) also serve
/// as codegen dispatch keys by name. Only user/imported synonyms a consumer
/// might lack (e.g. parsec's `SourceName`) get expanded.
const UNCONDITIONAL_SYNONYMS: &[&str] = &[
    "String",
    "ShowS",
    "ReadS",
    "FilePath",
    "Attr",
    "Target",
    "Attribute",
    "Markup",
    "MarkupM",
    "Html",
    "NonEmpty",
    "Seq",
    "Parsec",
    "SyntaxMap",
    "Token",
    "SourceLine",
    "ColSpec",
    "ListAttributes",
    "ShortCaption",
    "Blocks",
    "Inlines",
    "Many",
];

/// Build a synonym map for expansion from the module's typeck aliases, EXCLUDING
/// the unconditional builtins (which every consumer already has).
fn build_alias_map(typed: &bhc_typeck::TypedModule) -> AliasMap {
    let mut map = HashMap::new();
    for (name, (params, rhs)) in &typed.type_aliases {
        let n = name.as_str();
        if UNCONDITIONAL_SYNONYMS.contains(&n) {
            continue;
        }
        if let Some(rhs_iface) = ty_to_iface(rhs) {
            let param_ids = params.iter().map(|p| format!("v{}", p.id)).collect();
            map.insert(n.to_string(), (param_ids, rhs_iface));
        }
    }
    map
}

/// Convert a typeck `Ty` to an interface `Type` (best-effort; returns `None` for
/// types with no interface representation, e.g. unboxed primitives or `Error`).
fn ty_to_iface(ty: &TyckTy) -> Option<Type> {
    Some(match ty {
        TyckTy::Var(tv) => Type::Var(format!("v{}", tv.id)),
        TyckTy::Con(tc) => Type::Con(tc.name.as_str().to_string()),
        TyckTy::App(f, x) => Type::App(Box::new(ty_to_iface(f)?), Box::new(ty_to_iface(x)?)),
        TyckTy::Fun(a, b) => Type::Fun(Box::new(ty_to_iface(a)?), Box::new(ty_to_iface(b)?)),
        TyckTy::Tuple(ts) => {
            let mut v = Vec::with_capacity(ts.len());
            for t in ts {
                v.push(ty_to_iface(t)?);
            }
            Type::Tuple(v)
        }
        TyckTy::List(e) => Type::List(Box::new(ty_to_iface(e)?)),
        TyckTy::Forall(vs, t) => Type::Forall(
            vs.iter().map(|v| format!("v{}", v.id)).collect(),
            Vec::new(),
            Box::new(ty_to_iface(t)?),
        ),
        TyckTy::Nat(bhc_types::TyNat::Lit(n)) => Type::Nat(*n),
        _ => return None,
    })
}

/// The instances lowering wrote for `deriving` clauses (`Traversable`, or
/// `Num` of a newtype over a parameter): they are in the typed module and not
/// in the source, and an importer calls their methods like a hand-written
/// one's.
fn record_generated_instances(iface: &mut ModuleInterface, typed: &bhc_typeck::TypedModule) {
    fn head(ty: &Type) -> Option<&str> {
        match ty {
            Type::Con(name) => Some(name),
            Type::App(f, _) => head(f),
            _ => None,
        }
    }
    for item in &typed.hir.items {
        let bhc_hir::Item::Instance(inst) = item else {
            continue;
        };
        let class = inst.class.as_str();
        if !matches!(
            class,
            "Functor"
                | "Foldable"
                | "Traversable"
                | "Semigroup"
                | "Monoid"
                | "Num"
                | "Real"
                | "Integral"
                | "Fractional"
                | "Floating"
                | "RealFrac"
                | "Enum"
        ) {
            continue;
        }
        let Some(types) = inst
            .types
            .iter()
            .map(ty_to_iface)
            .collect::<Option<Vec<_>>>()
        else {
            continue;
        };
        let written = iface.instances.iter().any(|known| {
            known.class == class
                && known.types.first().and_then(head) == types.first().and_then(head)
        });
        if written {
            continue;
        }
        let constraints = inst
            .constraints
            .iter()
            .filter_map(|c| {
                Some(Constraint {
                    class: c.class.as_str().to_string(),
                    args: c.args.iter().map(ty_to_iface).collect::<Option<_>>()?,
                })
            })
            .collect();
        iface.add_instance(ExportedInstance {
            class: class.to_string(),
            types,
            constraints,
            methods: inst
                .methods
                .iter()
                .map(|m| m.name.as_str().to_string())
                .collect(),
            assoc_types: Vec::new(),
        });
    }
}

/// Whether a synonym's right-hand side is an application of a type of the
/// synonym's own name: `type Bundle = M.Bundle Id` (vector's
/// Data.Vector.Fusion.Bundle). Names are bare here, so the expansion is
/// expanded once; expanding it again read the imported type as the synonym
/// and grew `Bundle Id Id Id …` to the depth bound.
fn self_headed(name: &str, rhs: &Type) -> bool {
    let mut head = rhs;
    while let Type::App(f, _) = head {
        head = f;
    }
    let bare = |s: &str| s.rsplit('.').next().unwrap_or(s).to_string();
    matches!(head, Type::Con(h) if bare(h) == bare(name))
}

/// Recursively expand type synonyms in an interface `Type` so the emitted
/// signature is self-contained (references no synonym a consumer might lack).
/// Handles nullary (`type SourceName = String`) and parameterized
/// (`type Parser = Parsec String ()`) synonyms; bounded to avoid a runaway on a
/// (malformed) recursive synonym.
fn expand_synonyms(ty: Type, aliases: &AliasMap, depth: u32) -> Type {
    if depth > 60 || aliases.is_empty() {
        return ty;
    }
    match ty {
        Type::App(_, _) => {
            // Collect the application spine: head applied to args.
            let mut args: Vec<Type> = Vec::new();
            let mut head = ty;
            while let Type::App(f, x) = head {
                args.push(*x);
                head = *f;
            }
            args.reverse();
            let args: Vec<Type> = args
                .into_iter()
                .map(|a| expand_synonyms(a, aliases, depth + 1))
                .collect();
            if let Type::Con(name) = &head {
                if let Some((params, rhs)) = aliases.get(name) {
                    if args.len() >= params.len() {
                        let mut subst: HashMap<String, Type> = HashMap::new();
                        for (p, a) in params.iter().zip(args.iter()) {
                            subst.insert(p.clone(), a.clone());
                        }
                        let mut result = subst_vars(rhs.clone(), &subst);
                        for a in &args[params.len()..] {
                            result = Type::App(Box::new(result), Box::new(a.clone()));
                        }
                        if self_headed(name, rhs) {
                            return result;
                        }
                        return expand_synonyms(result, aliases, depth + 1);
                    }
                }
            }
            let head = expand_synonyms(head, aliases, depth + 1);
            args.into_iter()
                .fold(head, |acc, a| Type::App(Box::new(acc), Box::new(a)))
        }
        Type::Con(ref name) => {
            if let Some((params, rhs)) = aliases.get(name) {
                if params.is_empty() {
                    if self_headed(name, rhs) {
                        return rhs.clone();
                    }
                    return expand_synonyms(rhs.clone(), aliases, depth + 1);
                }
            }
            ty
        }
        Type::Fun(a, b) => Type::Fun(
            Box::new(expand_synonyms(*a, aliases, depth + 1)),
            Box::new(expand_synonyms(*b, aliases, depth + 1)),
        ),
        Type::Tuple(ts) => Type::Tuple(
            ts.into_iter()
                .map(|t| expand_synonyms(t, aliases, depth + 1))
                .collect(),
        ),
        Type::List(e) => Type::List(Box::new(expand_synonyms(*e, aliases, depth + 1))),
        Type::Forall(vars, context, body) => Type::Forall(
            vars,
            context
                .into_iter()
                .map(|c| Constraint {
                    args: c
                        .args
                        .into_iter()
                        .map(|t| expand_synonyms(t, aliases, depth + 1))
                        .collect(),
                    ..c
                })
                .collect(),
            Box::new(expand_synonyms(*body, aliases, depth + 1)),
        ),
        Type::Var(_) | Type::Nat(_) => ty,
    }
}

/// Substitute type variables (by placeholder name) in an interface `Type`.
fn subst_vars(ty: Type, subst: &HashMap<String, Type>) -> Type {
    match ty {
        Type::Var(ref name) => subst.get(name).cloned().unwrap_or(ty),
        Type::Con(_) | Type::Nat(_) => ty,
        Type::App(f, x) => Type::App(
            Box::new(subst_vars(*f, subst)),
            Box::new(subst_vars(*x, subst)),
        ),
        Type::Fun(a, b) => Type::Fun(
            Box::new(subst_vars(*a, subst)),
            Box::new(subst_vars(*b, subst)),
        ),
        Type::Tuple(ts) => Type::Tuple(ts.into_iter().map(|t| subst_vars(t, subst)).collect()),
        Type::List(e) => Type::List(Box::new(subst_vars(*e, subst))),
        // A synonym's definition has variable names of its own (`v12`), so a
        // replacement cannot be captured.
        Type::Forall(vars, context, body) => {
            let mut subst = subst.clone();
            for v in &vars {
                subst.remove(v);
            }
            let context = context
                .into_iter()
                .map(|c| Constraint {
                    args: c.args.into_iter().map(|t| subst_vars(t, &subst)).collect(),
                    ..c
                })
                .collect();
            let body = Box::new(subst_vars(*body, &subst));
            Type::Forall(vars, context, body)
        }
    }
}

/// Split a (possibly multi-parameter) instance head into its component types.
/// The parser represents `instance Stream S Int` as a single App spine
/// `App(Con(S), Con(Int))`; with `param_count == 2` this yields `[S, Int]`.
/// Mirrors `flatten_instance_type` in bhc-lower so the serialized instance types
/// match what the same-module path registers.
fn flatten_instance_head(ty: &bhc_ast::Type, param_count: usize) -> Vec<&bhc_ast::Type> {
    if param_count <= 1 {
        return vec![ty];
    }
    let mut spine = Vec::new();
    let mut current = ty;
    loop {
        if let bhc_ast::Type::App(f, x, _) = current {
            spine.push(x.as_ref());
            current = f.as_ref();
        } else {
            spine.push(current);
            break;
        }
    }
    spine.reverse();
    if spine.len() > param_count {
        spine.split_off(spine.len() - param_count)
    } else {
        spine
    }
}

/// Whether lowering writes out `nt`'s derived instance of a class over types
/// of kind `*` (its `derive_wrapped`): the newtype is over one of its
/// parameters. [`record_generated_instances`] records it.
fn written_out_instance(nt: &bhc_ast::NewtypeDecl, class: &str) -> bool {
    matches!(
        class,
        "Semigroup"
            | "Monoid"
            | "Num"
            | "Real"
            | "Integral"
            | "Fractional"
            | "Floating"
            | "RealFrac"
    ) && {
        let field = match &nt.constr.fields {
            bhc_ast::ConFields::Positional(tys) => tys.first(),
            bhc_ast::ConFields::Record(fields) => fields.first().map(|f| &f.ty),
        };
        matches!(field, Some(bhc_ast::Type::Var(v, _))
            if nt.params.iter().any(|p| p.name.name == v.name.name))
    }
}

/// Under the closure IO model (spec/BHC-BRIEF-0005), every class a newtype
/// derives by newtype deriving becomes an instance an importer can see:
/// `deriving (MonadIO, MonadError String)` on pandoc's `PandocIO` gives
/// `MonadIO PandocIO` and `MonadError [Char] PandocIO`. HIR->Core emits one
/// `$instance_{method}_{head}` per class method (its
/// `derive_newtype_via_wrapped`), so the method list is the class's own: the
/// builtin monad family's as hir-to-core registers it, a local class's from
/// this module, an imported one's from its interface. A `String` argument is
/// written as `[Char]`, the spelling the instance is keyed at.
fn record_newtype_derived_instances(
    iface: &mut ModuleInterface,
    nt: &bhc_ast::NewtypeDecl,
    ast: &AstModule,
    imported_class_methods: &HashMap<String, Vec<String>>,
) {
    const STOCK: &[&str] = &[
        "Eq",
        "Ord",
        "Show",
        "Read",
        "Enum",
        "Bounded",
        "Ix",
        "Generic",
        "NFData",
        "Foldable",
        "Traversable",
        "Typeable",
        "Data",
    ];
    let local_methods = |class: &str| -> Option<Vec<String>> {
        ast.decls.iter().find_map(|d| match d {
            bhc_ast::Decl::ClassDecl(c) if c.name.name.as_str() == class => Some(
                c.methods
                    .iter()
                    .filter_map(|m| match m {
                        bhc_ast::Decl::TypeSig(sig) => Some(
                            sig.names
                                .iter()
                                .map(|n| n.name.as_str().to_string())
                                .collect::<Vec<_>>(),
                        ),
                        _ => None,
                    })
                    .flatten()
                    .collect(),
            ),
            _ => None,
        })
    };
    // Classes over a type of kind `*` (`Num CInt`, `Num (Sum a)`), derived
    // through the wrapped type: the newtype is erased at run time, so there
    // are no methods to carry, but an importer must know the instance exists
    // (Foreign.C.Types' `CInt`, BHC-BRIEF-0010).
    const VALUE_CLASSES: &[&str] = &[
        "Num",
        "Real",
        "Integral",
        "Fractional",
        "Floating",
        "RealFrac",
        "RealFloat",
        "Bits",
        "FiniteBits",
    ];
    let applied = |params: &[bhc_ast::TyVar]| {
        params
            .iter()
            .fold(Type::Con(nt.name.name.as_str().to_string()), |acc, p| {
                Type::App(
                    Box::new(acc),
                    Box::new(Type::Var(p.name.name.as_str().to_string())),
                )
            })
    };
    for clause in &nt.deriving {
        let class = clause.class.name.as_str();
        if written_out_instance(nt, class) {
            continue;
        }
        if VALUE_CLASSES.contains(&class) {
            iface.add_instance(ExportedInstance {
                class: class.to_string(),
                types: vec![applied(&nt.params)],
                methods: Vec::new(),
                constraints: Vec::new(),
                assoc_types: Vec::new(),
            });
            continue;
        }
        if STOCK.contains(&class) || nt.params.is_empty() {
            continue;
        }
        let head = applied(&nt.params[..nt.params.len() - 1]);
        let methods: Vec<String> = match class {
            "Functor" => vec!["fmap".into(), "<$".into()],
            "Applicative" => vec!["pure".into(), "<*>".into(), "*>".into(), "<*".into()],
            "Monad" => vec![">>=".into(), ">>".into()],
            _ => {
                match local_methods(class).or_else(|| imported_class_methods.get(class).cloned()) {
                    Some(m) => m,
                    None => continue,
                }
            }
        };
        let mut types: Vec<Type> = clause
            .args
            .iter()
            .map(|t| match convert_ast_type(t) {
                Type::Con(c) if c == "String" => Type::List(Box::new(Type::Con("Char".into()))),
                other => other,
            })
            .collect();
        types.push(head.clone());
        iface.add_instance(ExportedInstance {
            class: class.to_string(),
            types,
            constraints: Vec::new(),
            methods,
            assoc_types: Vec::new(),
        });
    }
}

/// A parameterless newtype's derived instances of user classes (`newtype
/// StdGen = StdGen SMGen deriving (RandomGen)`): HIR->Core builds each from
/// the wrapped type's dictionary, in either IO model, and emits its methods
/// as `$instance_{method}_{Type}`. An importer that does not see the
/// instance leaves its method calls unresolved.
fn record_parameterless_user_class_instances(
    iface: &mut ModuleInterface,
    nt: &bhc_ast::NewtypeDecl,
    ast: &AstModule,
    imported_class_methods: &HashMap<String, Vec<String>>,
) {
    if !nt.params.is_empty() {
        return;
    }
    // Classes derived some other way (stock, through the wrapped number, or
    // the monad and monoid classes HIR->Core handles itself).
    const NOT_USER: &[&str] = &[
        "Eq",
        "Ord",
        "Show",
        "Read",
        "Enum",
        "Bounded",
        "Ix",
        "Generic",
        "NFData",
        "Foldable",
        "Traversable",
        "Typeable",
        "Data",
        "Num",
        "Real",
        "Integral",
        "Fractional",
        "Floating",
        "RealFrac",
        "RealFloat",
        "Bits",
        "FiniteBits",
        "Functor",
        "Applicative",
        "Monad",
        "Alternative",
        "MonadPlus",
        "MonadFail",
        "MonadIO",
        "Semigroup",
        "Monoid",
        "IsString",
        "Storable",
        "PrintfArg",
    ];
    for clause in &nt.deriving {
        let class = clause.class.name.as_str();
        if !clause.args.is_empty() || NOT_USER.contains(&class) {
            continue;
        }
        let local = ast.decls.iter().find_map(|d| match d {
            bhc_ast::Decl::ClassDecl(c) if c.name.name.as_str() == class => Some(
                c.methods
                    .iter()
                    .filter_map(|m| match m {
                        bhc_ast::Decl::TypeSig(sig) => Some(
                            sig.names
                                .iter()
                                .map(|n| n.name.as_str().to_string())
                                .collect::<Vec<_>>(),
                        ),
                        _ => None,
                    })
                    .flatten()
                    .collect::<Vec<_>>(),
            ),
            _ => None,
        });
        let Some(methods) = local.or_else(|| imported_class_methods.get(class).cloned()) else {
            continue;
        };
        iface.add_instance(ExportedInstance {
            class: class.to_string(),
            types: vec![Type::Con(nt.name.name.as_str().to_string())],
            constraints: Vec::new(),
            methods,
            assoc_types: Vec::new(),
        });
    }
}

thread_local! {
    /// The qualifiers (`TL`, `Data.Text.Lazy`) that name the lazy Text module
    /// in the module whose interface is being generated.
    static LAZY_TEXT_QUALIFIERS: std::cell::RefCell<Vec<String>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

thread_local! {
    /// Likewise for the lazy ByteString modules.
    static LAZY_BYTESTRING_QUALIFIERS: std::cell::RefCell<Vec<String>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

thread_local! {
    static BYPASSED_QUALIFIED_TYPES: std::cell::RefCell<Vec<(String, String)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// The qualified type names (`(qualifier, name)`) of the module about to
/// have its interface generated that name a type other than a same-named
/// synonym in scope, as bhc-lower decided (`qualified_type_bypasses_synonym`).
pub fn set_bypassed_qualified_types(types: Vec<(String, String)>) {
    BYPASSED_QUALIFIED_TYPES.with(|b| *b.borrow_mut() = types);
}

thread_local! {
    /// Whether the module's bare `ByteString` is the lazy one.
    static BARE_BYTESTRING_LAZY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Whether a bare `Text` is the lazy one in the module being converted.
    static BARE_TEXT_LAZY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn convert_ast_type(ty: &bhc_ast::Type) -> Type {
    match ty {
        bhc_ast::Type::QualCon(module, ident, _)
            if ident.name.as_str() == "ByteString"
                && LAZY_BYTESTRING_QUALIFIERS
                    .with(|q| q.borrow().contains(&module.to_string())) =>
        {
            Type::Con("LazyByteString".to_string())
        }
        // Lazy `Text` shares the strict type's name; only its module tells
        // them apart. Written as `Text`, `renderANSI :: … -> TL.Text` reached
        // an importer as strict Text (see the matching case in `bhc-lower`).
        bhc_ast::Type::QualCon(module, ident, _)
            if ident.name.as_str() == "Text"
                && LAZY_TEXT_QUALIFIERS.with(|q| q.borrow().contains(&module.to_string())) =>
        {
            Type::Con("LazyText".to_string())
        }
        bhc_ast::Type::Var(tv, _) => Type::Var(tv.name.name.as_str().to_string()),
        bhc_ast::Type::Con(ident, _)
            if ident.name.as_str() == "ByteString" && BARE_BYTESTRING_LAZY.with(|b| b.get()) =>
        {
            Type::Con("LazyByteString".to_string())
        }
        bhc_ast::Type::Con(ident, _)
            if ident.name.as_str() == "Text" && BARE_TEXT_LAZY.with(|b| b.get()) =>
        {
            Type::Con("LazyText".to_string())
        }
        // bhc's boxed approximation of the unboxed types, as bhc-lower's
        // `lower_type` reads them.
        bhc_ast::Type::Con(ident, _) if ident.name.as_str() == "Addr#" => Type::App(
            Box::new(Type::Con("Ptr".to_string())),
            Box::new(Type::Tuple(Vec::new())),
        ),
        bhc_ast::Type::Con(ident, _) => Type::Con(
            bhc_types::boxed_approximation_type(ident.name.as_str())
                .unwrap_or(ident.name.as_str())
                .to_string(),
        ),
        // A qualified name bhc-lower kept qualified, as it names a type
        // other than a synonym of that bare name in scope (vector's
        // `M.Bundle` beside `type Bundle = M.Bundle Id`): kept here too, so
        // the synonym is not expanded in its place.
        bhc_ast::Type::QualCon(module, ident, _)
            if BYPASSED_QUALIFIED_TYPES.with(|b| {
                b.borrow()
                    .contains(&(module.to_string(), ident.name.as_str().to_string()))
            }) =>
        {
            Type::Con(format!("{module}.{}", ident.name.as_str()))
        }
        bhc_ast::Type::QualCon(_module, ident, _) => Type::Con(ident.name.as_str().to_string()),
        bhc_ast::Type::App(f, x, _) => {
            Type::App(Box::new(convert_ast_type(f)), Box::new(convert_ast_type(x)))
        }
        bhc_ast::Type::Fun(a, b, _) => Type::Fun(
            Box::new(convert_quantified_type(a)),
            Box::new(convert_ast_type(b)),
        ),
        bhc_ast::Type::Tuple(ts, _) => Type::Tuple(ts.iter().map(convert_ast_type).collect()),
        bhc_ast::Type::List(t, _) => Type::List(Box::new(convert_ast_type(t))),
        bhc_ast::Type::Paren(t, _) => convert_ast_type(t),
        bhc_ast::Type::Forall(_, inner, _) => convert_ast_type(inner),
        bhc_ast::Type::Constrained(_, inner, _) => convert_ast_type(inner),
        bhc_ast::Type::Bang(inner, _) | bhc_ast::Type::Lazy(inner, _) => convert_ast_type(inner),
        bhc_ast::Type::InfixOp(lhs, op, rhs, _) => {
            // Desugar `a `Op` b` to `Op a b`
            let op_con = Type::Con(op.name.as_str().to_string());
            let app_l = Type::App(Box::new(op_con), Box::new(convert_ast_type(lhs)));
            Type::App(Box::new(app_l), Box::new(convert_ast_type(rhs)))
        }
        bhc_ast::Type::NatLit(n, _) => Type::Nat(*n),
        bhc_ast::Type::PromotedList(_, _) => Type::Con("Unknown".to_string()),
    }
}

/// Convert the type of an argument or a field, or the definition of a
/// synonym, whose own `forall` and context belong to it.
fn convert_quantified_type(ty: &bhc_ast::Type) -> Type {
    let mut vars = Vec::new();
    let mut context = Vec::new();
    let mut inner = ty;
    loop {
        inner = match inner {
            bhc_ast::Type::Paren(t, _) | bhc_ast::Type::Bang(t, _) | bhc_ast::Type::Lazy(t, _) => t,
            bhc_ast::Type::Forall(vs, t, _) => {
                vars.extend(vs.iter().map(|v| v.name.name.as_str().to_string()));
                t
            }
            bhc_ast::Type::Constrained(cs, t, _) => {
                context.extend(cs.iter().map(convert_ast_constraint));
                t
            }
            _ => break,
        };
    }
    let converted = convert_ast_type(inner);
    if vars.is_empty() {
        converted
    } else {
        Type::Forall(vars, context, Box::new(converted))
    }
}

/// The context written on a class method's own signature (`Monoid c` in
/// `query :: Monoid c => (a -> c) -> b -> c`), under any `forall`/parens.
fn method_own_context(ty: &bhc_ast::Type) -> Vec<Constraint> {
    match ty {
        bhc_ast::Type::Forall(_, inner, _) | bhc_ast::Type::Paren(inner, _) => {
            method_own_context(inner)
        }
        bhc_ast::Type::Constrained(ctx, inner, _) => ctx
            .iter()
            .map(convert_ast_constraint)
            .chain(method_own_context(inner))
            .collect(),
        _ => Vec::new(),
    }
}

/// Convert an AST constraint to an interface Constraint.
fn convert_ast_constraint(constraint: &bhc_ast::Constraint) -> Constraint {
    Constraint {
        class: constraint.class.name.as_str().to_string(),
        args: constraint.args.iter().map(convert_ast_type).collect(),
    }
}

/// Compute a kind for a type constructor with the given number of parameters.
fn params_to_kind(n: usize) -> Kind {
    if n == 0 {
        Kind::Type
    } else {
        Kind::fun(Kind::Type, params_to_kind(n - 1))
    }
}

/// Compute a simple hash for a module name (placeholder for content-based hashing).
fn compute_module_hash(module_name: &str) -> u64 {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};
    let mut hasher = DefaultHasher::new();
    module_name.hash(&mut hasher);
    hasher.finish()
}
