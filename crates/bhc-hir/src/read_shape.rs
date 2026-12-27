//! What a derived `Read` instance reads: the constructors of its type.
//!
//! `read` at a type that derives `Read` is compiled to a description of the
//! type for the runtime's reader (bhc-hir-to-core's `read_desc`). A module
//! that uses the type need not be the one that declares it, so a module's
//! shapes travel with it, within a compilation and in interface files.

use bhc_intern::Symbol;
use bhc_types::Ty;
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};

use crate::{ConDef, ConFields, DataDef, DerivingClause, Item, Module, NewtypeDef};

/// The precedence of an operator with no fixity declaration.
pub const DEFAULT_PRECEDENCE: u8 = 9;

/// A constructor of a data type that derives `Read`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ReadCon {
    /// The constructor's name.
    pub name: Symbol,
    /// Its tag.
    pub tag: u32,
    /// The precedence of a constructor declared infix (`Int :+: Int`).
    pub infix: Option<u8>,
    /// Field names, for a constructor declared with record syntax.
    pub record: Option<Vec<Symbol>>,
    /// The field types.
    pub fields: Vec<Ty>,
}

/// A data type or newtype that derives `Read`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ReadShape {
    /// The type parameters' variable ids, in order.
    pub params: Vec<u32>,
    /// The constructors, in order.
    pub cons: Vec<ReadCon>,
    /// Whether it is a newtype.
    pub newtype: bool,
}

/// Types that derive `Read`, by name.
pub type ReadShapes = FxHashMap<Symbol, ReadShape>;

fn derives_read(deriving: &[DerivingClause]) -> bool {
    deriving.iter().any(|c| c.class.as_str() == "Read")
}

fn read_con(con: &ConDef, tag: u32, fixities: &FxHashMap<Symbol, u8>) -> Option<ReadCon> {
    // A GADT or existential constructor has no derived `Read`.
    if con.gadt_return_ty.is_some() || !con.existential_vars.is_empty() {
        return None;
    }
    let (record, fields) = match &con.fields {
        ConFields::Positional(tys) => (None, tys.clone()),
        ConFields::Named(fs) => (
            Some(fs.iter().map(|f| f.name).collect()),
            fs.iter().map(|f| f.ty.clone()).collect(),
        ),
    };
    let precedence = || {
        fixities
            .get(&con.name)
            .copied()
            .unwrap_or(DEFAULT_PRECEDENCE)
    };
    Some(ReadCon {
        name: con.name,
        tag,
        infix: con.infix.then(precedence),
        record,
        fields,
    })
}

impl ReadShape {
    /// The shape of a data type, if it derives `Read`.
    #[must_use]
    pub fn of_data(def: &DataDef, fixities: &FxHashMap<Symbol, u8>) -> Option<Self> {
        if !derives_read(&def.deriving) || def.is_gadt {
            return None;
        }
        let cons: Option<Vec<ReadCon>> = def
            .cons
            .iter()
            .enumerate()
            .map(|(tag, con)| read_con(con, tag as u32, fixities))
            .collect();
        Some(Self {
            params: def.params.iter().map(|p| p.id).collect(),
            cons: cons?,
            newtype: false,
        })
    }

    /// The shape of a newtype, if it derives `Read`.
    #[must_use]
    pub fn of_newtype(def: &NewtypeDef, fixities: &FxHashMap<Symbol, u8>) -> Option<Self> {
        if !derives_read(&def.deriving) {
            return None;
        }
        let con = read_con(&def.con, 0, fixities)?;
        (con.fields.len() == 1).then(|| Self {
            params: def.params.iter().map(|p| p.id).collect(),
            cons: vec![con],
            newtype: true,
        })
    }

    /// The type constructors the fields mention.
    fn mentioned(&self) -> Vec<Symbol> {
        fn walk(ty: &Ty, out: &mut Vec<Symbol>) {
            match ty {
                Ty::Con(c) => out.push(c.name),
                Ty::App(f, a) | Ty::Fun(f, a) => {
                    walk(f, out);
                    walk(a, out);
                }
                Ty::List(e) => walk(e, out),
                Ty::Tuple(es) => es.iter().for_each(|e| walk(e, out)),
                _ => {}
            }
        }
        let mut out = Vec::new();
        for field in self.cons.iter().flat_map(|c| &c.fields) {
            walk(field, &mut out);
        }
        out
    }
}

impl Module {
    /// The precedences of the operators the module declares a fixity for.
    #[must_use]
    pub fn operator_precedences(&self) -> FxHashMap<Symbol, u8> {
        self.items
            .iter()
            .filter_map(|item| match item {
                Item::Fixity(f) => Some(f),
                _ => None,
            })
            .flat_map(|f| f.ops.iter().map(move |op| (*op, f.precedence)))
            .collect()
    }

    /// The shapes of the module's own types that derive `Read`.
    #[must_use]
    pub fn read_shapes(&self) -> ReadShapes {
        let fixities = self.operator_precedences();
        self.items
            .iter()
            .filter_map(|item| match item {
                Item::Data(d) => Some((d.name, ReadShape::of_data(d, &fixities)?)),
                Item::Newtype(n) => Some((n.name, ReadShape::of_newtype(n, &fixities)?)),
                _ => None,
            })
            .collect()
    }

    /// What an importer of the module needs to read its types: its own
    /// shapes, the imported ones it exports again, and those any of these
    /// refer to. `imported` maps each imported module to its answer.
    #[must_use]
    pub fn exported_read_shapes(&self, imported: &[(Symbol, ReadShapes)]) -> ReadShapes {
        let mut out = self.read_shapes();
        for export in self.exports.iter().flatten() {
            for (module, shapes) in imported {
                if *module == export.name {
                    for (name, shape) in shapes {
                        out.entry(*name).or_insert_with(|| shape.clone());
                    }
                } else if let Some(shape) = shapes.get(&export.name) {
                    out.entry(export.name).or_insert_with(|| shape.clone());
                }
            }
        }
        let mut todo: Vec<Symbol> = out.values().flat_map(ReadShape::mentioned).collect();
        while let Some(name) = todo.pop() {
            if out.contains_key(&name) {
                continue;
            }
            if let Some(shape) = imported.iter().find_map(|(_, s)| s.get(&name)) {
                todo.extend(shape.mentioned());
                out.insert(name, shape.clone());
            }
        }
        out
    }
}
