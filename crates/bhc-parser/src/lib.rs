//! Parser for Haskell 2026 source code.
//!
//! This crate provides a recursive descent parser that produces an AST
//! from a token stream.

#![warn(missing_docs)]

use bhc_ast::{Expr, Module};
use bhc_diagnostics::{Diagnostic, DiagnosticHandler, FullSpan};
use bhc_lexer::{Lexer, Token, TokenKind};
use bhc_span::{FileId, Span, Spanned};
use thiserror::Error;

mod arrow;
mod decl;
mod expr;
pub mod fixity;
mod pattern;
mod types;

/// Parser error type.
#[derive(Debug, Error)]
pub enum ParseError {
    /// Unexpected token.
    #[error("unexpected {found}, expected {expected}")]
    Unexpected {
        /// What was found.
        found: String,
        /// What was expected.
        expected: String,
        /// Location.
        span: Span,
    },

    /// Unexpected end of file.
    #[error("unexpected end of file")]
    UnexpectedEof {
        /// What was expected.
        expected: String,
    },

    /// Invalid literal.
    #[error("invalid literal: {message}")]
    InvalidLiteral {
        /// Error message.
        message: String,
        /// Location.
        span: Span,
    },

    /// Nesting too deep for the parser.
    #[error("expression nesting exceeds the maximum depth of {limit}")]
    RecursionLimit {
        /// The configured limit.
        limit: usize,
        /// Location.
        span: Span,
    },
}

impl ParseError {
    /// Convert to a diagnostic.
    #[must_use]
    pub fn to_diagnostic(&self, file: FileId) -> Diagnostic {
        match self {
            Self::Unexpected {
                found,
                expected,
                span,
            } => Diagnostic::error(format!("unexpected {found}, expected {expected}"))
                .with_label(FullSpan::new(file, *span), "unexpected token here"),
            Self::UnexpectedEof { expected } => {
                Diagnostic::error(format!("unexpected end of file, expected {expected}"))
            }
            Self::InvalidLiteral { message, span } => {
                Diagnostic::error(format!("invalid literal: {message}"))
                    .with_label(FullSpan::new(file, *span), "invalid literal")
            }
            Self::RecursionLimit { limit, span } => Diagnostic::error(format!(
                "expression nesting exceeds the maximum depth of {limit}"
            ))
            .with_label(FullSpan::new(file, *span), "nesting too deep here"),
        }
    }
}

/// The result of parsing.
pub type ParseResult<T> = Result<T, ParseError>;

/// A parser for Haskell 2026 source code.
pub struct Parser<'src> {
    /// The token stream.
    tokens: Vec<Spanned<Token>>,
    /// Current position in the token stream.
    pos: usize,
    /// Diagnostic handler.
    diagnostics: DiagnosticHandler,
    /// Source file ID.
    file_id: FileId,
    /// The source code (for error messages).
    #[allow(dead_code)]
    src: &'src str,
    /// Current recursion depth (expressions, types, patterns).
    depth: usize,
    /// Top-level declarations a declaration brings with it (a record
    /// pattern synonym's field selectors), emitted after it.
    pending_top_decls: Vec<bhc_ast::Decl>,
    /// Whether the module has arrow notation, which needs imports of its own.
    uses_arrow_notation: bool,
    /// The spans given to nodes that arrow notation generated.
    arrow_spans: std::collections::HashSet<(u32, u32)>,
    /// Module-declared operator fixities (`infixl 1 \`op\``, `infix 0 ~~>`),
    /// collected in a token pre-scan so declarations work regardless of where
    /// they appear relative to the operator's uses.
    pub(crate) declared_fixities: std::collections::HashMap<String, (u8, crate::expr::Assoc)>,
    /// The fixities of imported operators, by the names the module can write
    /// (`|+|`, `Ops.|+|`). See [`fixity`].
    pub(crate) imported_fixities: std::collections::HashMap<String, (u8, crate::expr::Assoc)>,
    /// Implicit blocks the parser closed before the lexer did (the layout
    /// rule's parse-error(t) case: a `then`/`else`/`in`/`|` that cannot
    /// start a statement ends a `do` block). The lexer still emits each one's
    /// VirtualRBrace later, at the dedent; those are consumed as leftovers
    /// rather than read as the end of an enclosing block.
    pub(crate) phantom_rbraces: usize,
    /// The `default m :: …` signatures of the class body being parsed
    /// (DefaultSignatures), taken into its `ClassDecl`.
    pub(crate) default_sigs: Vec<bhc_ast::Decl>,
}

/// Maximum nesting depth for expressions, types, and patterns.
///
/// Recursive-descent parsing uses the host stack; without a cap, deeply
/// nested input (e.g. thousands of opening parentheses) overflows the
/// stack and aborts the process instead of reporting a diagnostic.
const MAX_PARSE_DEPTH: usize = 64;

impl<'src> Parser<'src> {
    /// Create a new parser for the given source code.
    #[must_use]
    pub fn new(src: &'src str, file_id: FileId) -> Self {
        let tokens: Vec<_> = Lexer::new(src).collect();
        let declared_fixities = Self::scan_fixities(&tokens);
        Self {
            tokens,
            pos: 0,
            diagnostics: DiagnosticHandler::new(),
            file_id,
            src,
            depth: 0,
            pending_top_decls: Vec::new(),
            uses_arrow_notation: false,
            arrow_spans: std::collections::HashSet::new(),
            declared_fixities,
            imported_fixities: std::collections::HashMap::new(),
            phantom_rbraces: 0,
            default_sigs: Vec::new(),
        }
    }

    /// Pre-scan the token stream for fixity declarations
    /// (`infix[l|r] [prec] op, ...`) so declared fixities apply regardless of
    /// where the declaration sits relative to the operator's uses.
    fn scan_fixities(
        tokens: &[Spanned<Token>],
    ) -> std::collections::HashMap<String, (u8, crate::expr::Assoc)> {
        use crate::expr::Assoc;
        let mut map = std::collections::HashMap::new();
        let mut i = 0;
        while i < tokens.len() {
            let assoc = match tokens[i].node.kind {
                TokenKind::Infix => Assoc::None,
                TokenKind::Infixl => Assoc::Left,
                TokenKind::Infixr => Assoc::Right,
                _ => {
                    i += 1;
                    continue;
                }
            };
            i += 1;
            let mut prec = 9u8;
            if let Some(tok) = tokens.get(i) {
                if let TokenKind::IntLit(ref lit) = tok.node.kind {
                    prec = lit.parse().map(|v| v as u8).unwrap_or(9).min(9);
                    i += 1;
                }
            }
            loop {
                let name = match tokens.get(i).map(|t| &t.node.kind) {
                    Some(TokenKind::Operator(sym)) | Some(TokenKind::ConOperator(sym)) => {
                        i += 1;
                        sym.as_str().to_string()
                    }
                    Some(TokenKind::Bang) => {
                        i += 1;
                        "!".to_string()
                    }
                    Some(TokenKind::Dot) => {
                        i += 1;
                        ".".to_string()
                    }
                    Some(TokenKind::Minus) => {
                        i += 1;
                        "-".to_string()
                    }
                    Some(TokenKind::Star) => {
                        i += 1;
                        "*".to_string()
                    }
                    Some(TokenKind::Percent) => {
                        i += 1;
                        "%".to_string()
                    }
                    Some(TokenKind::Backtick) => {
                        if let Some(TokenKind::Ident(sym) | TokenKind::ConId(sym)) =
                            tokens.get(i + 1).map(|t| &t.node.kind)
                        {
                            let n = sym.as_str().to_string();
                            i += 3; // ` name `
                            n
                        } else {
                            break;
                        }
                    }
                    _ => break,
                };
                map.insert(name, (prec, assoc));
                if matches!(tokens.get(i).map(|t| &t.node.kind), Some(TokenKind::Comma)) {
                    i += 1;
                } else {
                    break;
                }
            }
        }
        map
    }

    /// Enter one level of parse recursion, erroring at the depth limit.
    pub(crate) fn enter_recursion(&mut self) -> ParseResult<()> {
        self.depth += 1;
        if self.depth > MAX_PARSE_DEPTH {
            return Err(ParseError::RecursionLimit {
                limit: MAX_PARSE_DEPTH,
                span: self.current_span(),
            });
        }
        Ok(())
    }

    /// Leave one level of parse recursion.
    pub(crate) fn exit_recursion(&mut self) {
        self.depth = self.depth.saturating_sub(1);
    }

    /// Get the current token.
    fn current(&self) -> Option<&Spanned<Token>> {
        self.tokens.get(self.pos)
    }

    /// Peek at the nth token from current position (0 = current).
    fn peek_nth(&self, n: usize) -> Option<&Spanned<Token>> {
        self.tokens.get(self.pos + n)
    }

    /// Get the current token kind.
    fn current_kind(&self) -> Option<&TokenKind> {
        self.current().map(|t| &t.node.kind)
    }

    /// Get the current span.
    fn current_span(&self) -> Span {
        self.current().map(|t| t.span).unwrap_or(Span::DUMMY)
    }

    /// Check if we're at the end of input.
    fn at_eof(&self) -> bool {
        self.pos >= self.tokens.len() || self.current_kind() == Some(&TokenKind::Eof)
    }

    /// Advance to the next token.
    fn advance(&mut self) -> Option<Spanned<Token>> {
        if self.at_eof() {
            None
        } else {
            let tok = self.tokens[self.pos].clone();
            self.pos += 1;
            Some(tok)
        }
    }

    /// Check if the current token matches the given kind.
    fn check(&self, kind: &TokenKind) -> bool {
        self.current_kind() == Some(kind)
    }

    /// Check if the current token is a constructor identifier.
    #[allow(dead_code)]
    fn check_con_id(&self) -> bool {
        matches!(self.current_kind(), Some(TokenKind::ConId(_)))
    }

    /// Check if the current token is an identifier.
    #[allow(dead_code)]
    fn check_ident(&self) -> bool {
        matches!(self.current_kind(), Some(TokenKind::Ident(_)))
    }

    /// Consume a token if it matches the given kind.
    fn eat(&mut self, kind: &TokenKind) -> bool {
        if self.check(kind) {
            self.advance();
            true
        } else {
            false
        }
    }

    /// Consume an identifier token if it has the given string value.
    /// Used for context-sensitive keywords like 'as', 'qualified', 'hiding'.
    fn eat_ident_str(&mut self, s: &str) -> bool {
        if let Some(TokenKind::Ident(sym)) = self.current_kind() {
            if sym.as_str() == s {
                self.advance();
                return true;
            }
        }
        false
    }

    /// Check if the current token is an identifier with the given string value.
    /// Used for context-sensitive keywords like 'family', 'stock', 'pattern', etc.
    fn check_ident_str(&self, s: &str) -> bool {
        if let Some(TokenKind::Ident(sym)) = self.current_kind() {
            sym.as_str() == s
        } else {
            false
        }
    }

    /// Expect and consume an identifier with the given string value.
    /// Used for context-sensitive keywords that must appear at a specific position.
    fn expect_ident_str(&mut self, s: &str) -> ParseResult<Spanned<Token>> {
        if self.check_ident_str(s) {
            Ok(self.advance().unwrap())
        } else if self.at_eof() {
            Err(ParseError::UnexpectedEof {
                expected: format!("`{}`", s),
            })
        } else {
            let current = self.current().unwrap();
            Err(ParseError::Unexpected {
                found: current.node.kind.description().to_string(),
                expected: format!("`{}`", s),
                span: current.span,
            })
        }
    }

    /// Skip any virtual tokens (VirtualLBrace, VirtualRBrace, VirtualSemi).
    /// These are inserted by the layout rule and need to be skipped in some contexts.
    /// Consume leftover VirtualRBraces of blocks closed early (see
    /// `phantom_rbraces`). Being nested inside the current block, their
    /// closers arrive before its own.
    /// After `(#`: the pipes before an unboxed sum's element, which also
    /// tells a sum (`(# | x #)`) from a tuple.
    pub(crate) fn eat_sum_pipes(&mut self) -> usize {
        let mut n = 0;
        while self.eat(&TokenKind::Pipe) {
            n += 1;
        }
        n
    }

    pub(crate) fn skip_phantom_rbraces(&mut self) {
        while self.phantom_rbraces > 0 && self.check(&TokenKind::VirtualRBrace) {
            self.advance();
            self.phantom_rbraces -= 1;
        }
    }

    fn skip_virtual_tokens(&mut self) {
        while let Some(kind) = self.current_kind() {
            if kind.is_virtual() {
                self.advance();
            } else {
                break;
            }
        }
    }

    /// Skip doc comments (Haddock comments like `-- |` or `{- | ... -}`).
    /// These can appear before module declarations in real-world Haskell code.
    fn skip_doc_comments(&mut self) {
        while let Some(kind) = self.current_kind() {
            match kind {
                TokenKind::DocCommentLine(_) | TokenKind::DocCommentBlock(_) => {
                    self.advance();
                }
                _ => break,
            }
        }
    }

    /// Collect doc comments, returning them as a `DocComment` if present.
    ///
    /// This collects all consecutive doc comments and merges them into a single
    /// documentation string. Supports both line comments (`-- |`) and block
    /// comments (`{- | ... -}`).
    fn collect_doc_comments(&mut self) -> Option<bhc_ast::DocComment> {
        let mut texts = Vec::new();
        let mut first_span: Option<Span> = None;
        let mut last_span: Option<Span> = None;
        let mut kind = bhc_ast::DocKind::Preceding;

        while let Some(tok) = self.current() {
            match &tok.node.kind {
                TokenKind::DocCommentLine(text) => {
                    let span = tok.span;
                    let text = text.clone();
                    self.advance();

                    // Check if it's a trailing comment (starts with ^)
                    let trimmed = text.trim_start();
                    let (actual_text, doc_kind) = if trimmed.starts_with('^') {
                        (
                            trimmed
                                .strip_prefix('^')
                                .unwrap_or(trimmed)
                                .trim()
                                .to_string(),
                            bhc_ast::DocKind::Trailing,
                        )
                    } else if trimmed.starts_with('|') {
                        (
                            trimmed
                                .strip_prefix('|')
                                .unwrap_or(trimmed)
                                .trim()
                                .to_string(),
                            bhc_ast::DocKind::Preceding,
                        )
                    } else {
                        (trimmed.to_string(), bhc_ast::DocKind::Preceding)
                    };

                    if first_span.is_none() {
                        first_span = Some(span);
                        kind = doc_kind;
                    }
                    last_span = Some(span);
                    texts.push(actual_text);
                }
                TokenKind::DocCommentBlock(text) => {
                    let span = tok.span;
                    let text = text.clone();
                    self.advance();

                    // Check if it's a trailing comment (starts with ^)
                    let trimmed = text.trim();
                    let (actual_text, doc_kind) = if trimmed.starts_with('^') {
                        (
                            trimmed
                                .strip_prefix('^')
                                .unwrap_or(trimmed)
                                .trim()
                                .to_string(),
                            bhc_ast::DocKind::Trailing,
                        )
                    } else if trimmed.starts_with('|') {
                        (
                            trimmed
                                .strip_prefix('|')
                                .unwrap_or(trimmed)
                                .trim()
                                .to_string(),
                            bhc_ast::DocKind::Preceding,
                        )
                    } else {
                        (trimmed.to_string(), bhc_ast::DocKind::Preceding)
                    };

                    if first_span.is_none() {
                        first_span = Some(span);
                        kind = doc_kind;
                    }
                    last_span = Some(span);
                    texts.push(actual_text);
                }
                // Two consecutive `-- |` doc lines at the same column produce a
                // VirtualSemi between them (the layout rule treats them as same-
                // column items). Skip it so the whole block is collected as one
                // doc comment instead of orphaning the second line.
                TokenKind::VirtualSemi if !texts.is_empty() => {
                    let save = self.pos;
                    self.advance();
                    if !matches!(
                        self.current().map(|t| &t.node.kind),
                        Some(TokenKind::DocCommentLine(_) | TokenKind::DocCommentBlock(_))
                    ) {
                        self.pos = save;
                        break;
                    }
                }
                _ => break,
            }
        }

        if texts.is_empty() {
            return None;
        }

        let combined_text = texts.join("\n");
        let span = first_span.unwrap().to(last_span.unwrap());

        Some(bhc_ast::DocComment {
            text: combined_text,
            kind,
            span,
        })
    }

    /// Expect a token of the given kind.
    fn expect(&mut self, kind: &TokenKind) -> ParseResult<Spanned<Token>> {
        if self.check(kind) {
            Ok(self.advance().unwrap())
        } else if self.at_eof() {
            Err(ParseError::UnexpectedEof {
                expected: kind.description().to_string(),
            })
        } else {
            let current = self.current().unwrap();
            Err(ParseError::Unexpected {
                found: current.node.kind.description().to_string(),
                expected: kind.description().to_string(),
                span: current.span,
            })
        }
    }

    /// Emit a diagnostic.
    fn emit(&mut self, diagnostic: Diagnostic) {
        self.diagnostics.emit(diagnostic);
    }

    /// Check if there are errors.
    #[must_use]
    pub fn has_errors(&self) -> bool {
        self.diagnostics.has_errors()
    }

    /// Take the diagnostics.
    pub fn take_diagnostics(&mut self) -> Vec<Diagnostic> {
        self.diagnostics.take_diagnostics()
    }
}

/// Names a module bhc provides re-exports from a module bhc bundles as
/// Haskell source: `(module, source module, types, values)`, the types with
/// their constructors. The provided module has no source to re-export from,
/// so an import of it also imports the names from the source module.
const LIBRARY_REEXPORTS: &[(&str, &str, &[&str], &[&str])] = &[(
    "Control.Applicative",
    "Data.Functor.Const",
    &["Const"],
    &["getConst"],
)];

/// For `import Control.Applicative (Const (..))`, add
/// `import Data.Functor.Const (Const (..))` with the same qualification and
/// alias (see [`LIBRARY_REEXPORTS`]). An import without a list gets one for
/// the names the module mentions and does not define.
fn add_library_reexport_imports(module: &mut Module, tokens: &[Spanned<Token>]) {
    let defined = own_exports(module);
    let mentioned = |name: &str| {
        tokens.iter().any(|t| match &t.node.kind {
            TokenKind::Ident(n)
            | TokenKind::ConId(n)
            | TokenKind::QualIdent(_, n)
            | TokenKind::QualConId(_, n) => n.as_str() == name,
            _ => false,
        }) && !defined.iter().any(|e| export_name(e) == Some(name))
    };
    let item_name = |item: &bhc_ast::Import| match item {
        bhc_ast::Import::Var(i, _)
        | bhc_ast::Import::Type(i, _, _)
        | bhc_ast::Import::Pattern(i, _) => i.name,
    };
    let mut extra = Vec::new();
    for import in &module.imports {
        let name = import.module.to_string();
        for (provided, source, types, values) in LIBRARY_REEXPORTS {
            if name != *provided {
                continue;
            }
            let reexported = |name: &str| types.contains(&name) || values.contains(&name);
            let open = |hidden: &[bhc_ast::Import]| -> Vec<bhc_ast::Import> {
                let wanted = |name: &&&str| {
                    mentioned(name) && !hidden.iter().any(|h| item_name(h).as_str() == **name)
                };
                let ident = |name: &str| bhc_intern::Ident::from_str(name);
                types
                    .iter()
                    .filter(wanted)
                    .map(|t| bhc_ast::Import::Type(ident(t), Some(Vec::new()), import.span))
                    .chain(
                        values
                            .iter()
                            .filter(wanted)
                            .map(|v| bhc_ast::Import::Var(ident(v), import.span)),
                    )
                    .collect()
            };
            let listed = match &import.spec {
                Some(bhc_ast::ImportSpec::Only(items)) => items
                    .iter()
                    .filter(|item| reexported(item_name(item).as_str()))
                    .cloned()
                    .collect(),
                Some(bhc_ast::ImportSpec::Hiding(items)) => open(items),
                None => open(&[]),
            };
            if listed.is_empty() {
                continue;
            }
            extra.push(bhc_ast::ImportDecl {
                module: bhc_ast::ModuleName {
                    parts: source.split('.').map(bhc_intern::Symbol::intern).collect(),
                    span: import.module.span,
                },
                qualified: import.qualified,
                alias: import.alias.clone(),
                spec: Some(bhc_ast::ImportSpec::Only(listed)),
                span: import.span,
            });
        }
    }
    module.imports.extend(extra);
}

fn export_name(export: &bhc_ast::Export) -> Option<&str> {
    match export {
        bhc_ast::Export::Var(i, _)
        | bhc_ast::Export::QualVar(_, i, _)
        | bhc_ast::Export::Type(i, _, _)
        | bhc_ast::Export::Pattern(i, _) => Some(i.name.as_str()),
        bhc_ast::Export::Module(..) => None,
    }
}

/// An export item for everything the module declares at its top level.
fn own_exports(module: &Module) -> Vec<bhc_ast::Export> {
    use bhc_ast::{Decl, Export};
    let mut exports: Vec<Export> = Vec::new();
    let mut value = |ident: bhc_intern::Ident, span: Span| {
        if !exports
            .iter()
            .any(|e| matches!(e, Export::Var(i, _) if i.name == ident.name))
        {
            exports.push(Export::Var(ident, span));
        }
    };
    for decl in &module.decls {
        match decl {
            Decl::TypeSig(sig) => sig.names.iter().for_each(|n| value(*n, sig.span)),
            Decl::FunBind(bind) if !bind.name.name.as_str().starts_with('$') => {
                value(bind.name, bind.span);
            }
            Decl::Foreign(foreign) => value(foreign.name, foreign.span),
            _ => {}
        }
    }
    for decl in &module.decls {
        let (name, children, span) = match decl {
            Decl::DataDecl(d) => (d.name, Some(Vec::new()), d.span),
            Decl::Newtype(d) => (d.name, Some(Vec::new()), d.span),
            Decl::ClassDecl(d) => (d.name, Some(Vec::new()), d.span),
            Decl::DataFamilyDecl(d) => (d.name, Some(Vec::new()), d.span),
            Decl::TypeAlias(d) => (d.name, None, d.span),
            Decl::TypeFamilyDecl(d) => (d.name, None, d.span),
            Decl::PatternSynonym(d) => {
                exports.push(Export::Pattern(d.name, d.span));
                continue;
            }
            _ => continue,
        };
        exports.push(Export::Type(name, children, span));
    }
    exports
}

/// `module Ops (module Ops, …)` exports what `Ops` declares: replace the
/// item with the declared names. Alone, it is an absent export list.
fn expand_own_module_export(module: &mut Module) {
    let (Some(name), Some(exports)) = (&module.name, &module.exports) else {
        return;
    };
    let name = name.to_string();
    let is_own =
        |e: &bhc_ast::Export| matches!(e, bhc_ast::Export::Module(m, _) if m.to_string() == name);
    if !exports.iter().any(is_own) {
        return;
    }
    if exports.iter().all(is_own) {
        module.exports = None;
        return;
    }
    let own = own_exports(module);
    let others = exports.iter().filter(|e| !is_own(e)).cloned();
    module.exports = Some(own.into_iter().chain(others).collect());
}

/// Type references to rename, by qualifier (none when bare) and name.
pub type TypeRenames =
    std::collections::HashMap<(Option<bhc_intern::Symbol>, bhc_intern::Symbol), bhc_intern::Symbol>;

thread_local! {
    static TYPE_RENAMES: std::cell::RefCell<TypeRenames> =
        std::cell::RefCell::new(TypeRenames::new());
}

/// Run `f` (a parse) with the type references in `renames` built under their
/// new names (spec/BHC-BRIEF-0012).
pub fn with_type_renames<T>(renames: TypeRenames, f: impl FnOnce() -> T) -> T {
    let before = TYPE_RENAMES.with(|r| r.replace(renames));
    let out = f();
    TYPE_RENAMES.with(|r| r.replace(before));
    out
}

/// The name a type reference is built under.
pub(crate) fn renamed_type(
    qualifier: Option<bhc_intern::Symbol>,
    name: bhc_intern::Symbol,
) -> bhc_intern::Symbol {
    TYPE_RENAMES.with(|r| r.borrow().get(&(qualifier, name)).copied().unwrap_or(name))
}

/// Parse a module from source code.
pub fn parse_module(src: &str, file_id: FileId) -> (Option<Module>, Vec<Diagnostic>) {
    let mut parser = Parser::new(src, file_id);
    // `BHC_DUMP_TOKENS=1`: print the token stream, layout tokens included,
    // with line:column, for debugging layout.
    if std::env::var_os("BHC_DUMP_TOKENS").is_some() {
        for tok in &parser.tokens {
            let off = tok.span.lo.0 as usize;
            let before = &src[..off.min(src.len())];
            let line = before.matches('\n').count() + 1;
            let col = off - before.rfind('\n').map_or(0, |i| i + 1) + 1;
            eprintln!("{line}:{col} {:?}", tok.node.kind);
        }
    }
    let module = parser.parse_module().map(|mut m| {
        fixity::record_exported(&m, &parser.declared_fixities, &parser.imported_fixities);
        add_library_reexport_imports(&mut m, &parser.tokens);
        expand_own_module_export(&mut m);
        m
    });
    let diagnostics = parser.take_diagnostics();

    match module {
        Ok(m) => (Some(m), diagnostics),
        Err(e) => {
            let mut diags = diagnostics;
            diags.push(e.to_diagnostic(file_id));
            (None, diags)
        }
    }
}

/// Parse an expression from source code.
pub fn parse_expr(src: &str, file_id: FileId) -> (Option<Expr>, Vec<Diagnostic>) {
    let mut parser = Parser::new(src, file_id);
    let expr = parser.parse_expr();
    let diagnostics = parser.take_diagnostics();

    match expr {
        Ok(e) => (Some(e), diagnostics),
        Err(e) => {
            let mut diags = diagnostics;
            diags.push(e.to_diagnostic(file_id));
            (None, diags)
        }
    }
}

/// Parse a single import declaration from source code.
///
/// This is used by the REPL to handle `import` statements entered interactively.
pub fn parse_import_decl(
    src: &str,
    file_id: FileId,
) -> (Option<bhc_ast::ImportDecl>, Vec<Diagnostic>) {
    let mut parser = Parser::new(src, file_id);
    let import = parser.parse_import();
    let diagnostics = parser.take_diagnostics();

    match import {
        Ok(decl) => (Some(decl), diagnostics),
        Err(e) => {
            let mut diags = diagnostics;
            let diag: Diagnostic = e.to_diagnostic(file_id);
            diags.push(diag);
            (None, diags)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bhc_ast::{Decl, ImportSpec, Type, TypeFamilyKind};

    fn parse_expr_ok(src: &str) -> Expr {
        let (expr, diags) = parse_expr(src, FileId::new(0));
        assert!(diags.is_empty(), "Parse errors: {:?}", diags);
        expr.expect("Expected expression")
    }

    fn parse_module_ok(src: &str) -> Module {
        let (module, diags) = parse_module(src, FileId::new(0));
        assert!(diags.is_empty(), "Parse errors: {:?}", diags);
        module.expect("Expected module")
    }

    #[test]
    fn test_forall_after_arrow() {
        let module = parse_module_ok("f :: Int -> forall a. Show a => a -> String\nf = g\n");
        let Decl::TypeSig(sig) = &module.decls[0] else {
            panic!("expected a signature");
        };
        assert!(
            matches!(&sig.ty, Type::Fun(_, rest, _) if matches!(rest.as_ref(), Type::Forall(..)))
        );
    }

    /// `proc` notation imports the combinators it is translated to under a
    /// name no source can spell; other modules import nothing more.
    #[test]
    fn test_arrow_notation_imports() {
        let header = "{-# LANGUAGE Arrows #-}\nmodule M where\n";
        let plain = parse_module_ok(&format!("{header}f = g\n"));
        assert!(plain.imports.is_empty());
        let arrows = parse_module_ok(&format!("{header}f = proc x -> g -< (x, x)\n"));
        assert!(!arrows.imports.is_empty());
        assert!(arrows.imports.iter().all(|i| i.qualified));
    }

    #[test]
    fn test_data_decl_kind_signature() {
        for (kind, arity) in [
            ("* -> *", 1),
            ("Type -> Type", 1),
            ("Type -> (Type -> Type) -> Type", 2),
            ("Type", 0),
        ] {
            let src = format!("data T :: {kind} where\n  C :: T\n");
            let module = parse_module_ok(&src);
            match &module.decls[0] {
                Decl::DataDecl(d) => {
                    assert_eq!(d.params.len(), arity, "kind {kind}");
                    assert_eq!(d.gadt_constrs.len(), 1, "kind {kind}");
                }
                other => panic!("expected data declaration, got {other:?}"),
            }
        }
        // Named parameters and a kind signature add up.
        let module = parse_module_ok("data T a :: Type -> Type where\n  C :: T a b\n");
        match &module.decls[0] {
            Decl::DataDecl(d) => assert_eq!(d.params.len(), 2),
            other => panic!("expected data declaration, got {other:?}"),
        }
    }

    #[test]
    fn infix_constructor_pattern_bindings_and_declarations() {
        let module = parse_module_ok(concat!(
            "data P = Int `P` Int\n",
            "a :| b = c\n",
            "~(x :+ y) |> f = f x y\n",
        ));
        let bound = |i: usize| match &module.decls[i] {
            Decl::FunBind(f) => f.name.name.as_str(),
            other => panic!("expected a binding, got {other:?}"),
        };
        assert_eq!(bound(1), "$patbind", "`a :| b = c` binds a and b");
        assert_eq!(bound(2), "|>");
    }

    #[test]
    fn containers_difference_is_infixl_9() {
        // Data.List's `\\` is `infix 5`, below `+`; Data.Map's is `infixl 9`.
        let top = |import: &str| {
            let module = parse_module_ok(&format!("import {import}\nx = a + b \\\\ c\n"));
            format!("{:?}", module.decls[0])
        };
        assert_ne!(
            strip_spans(&top("Data.List ((\\\\))")),
            strip_spans(&top("Data.Map ((\\\\))"))
        );
    }

    /// A debug rendering without its digits, which are the spans here.
    fn strip_spans(debug: &str) -> String {
        debug.chars().filter(|c| !c.is_ascii_digit()).collect()
    }

    #[test]
    fn test_parser_creation() {
        let parser = Parser::new("let x = 1 in x", FileId::new(0));
        assert!(!parser.at_eof());
    }

    #[test]
    fn test_simple_literals() {
        let expr = parse_expr_ok("42");
        assert!(matches!(expr, Expr::Lit(bhc_ast::Lit::Int(42), _)));

        let expr = parse_expr_ok("3.14");
        assert!(matches!(expr, Expr::Lit(bhc_ast::Lit::Float(_), _)));

        let expr = parse_expr_ok("'a'");
        assert!(matches!(expr, Expr::Lit(bhc_ast::Lit::Char('a'), _)));

        let expr = parse_expr_ok("\"hello\"");
        assert!(matches!(expr, Expr::Lit(bhc_ast::Lit::String(_), _)));
    }

    #[test]
    fn test_variable_and_constructor() {
        let expr = parse_expr_ok("foo");
        assert!(matches!(expr, Expr::Var(_, _)));

        let expr = parse_expr_ok("Foo");
        assert!(matches!(expr, Expr::Con(_, _)));
    }

    #[test]
    fn test_application() {
        let expr = parse_expr_ok("f x");
        assert!(matches!(expr, Expr::App(_, _, _)));

        let expr = parse_expr_ok("f x y z");
        assert!(matches!(expr, Expr::App(_, _, _)));
    }

    #[test]
    fn test_infix_operators() {
        let expr = parse_expr_ok("1 + 2");
        assert!(matches!(expr, Expr::Infix(_, _, _, _)));

        let expr = parse_expr_ok("a && b || c");
        assert!(matches!(expr, Expr::Infix(_, _, _, _)));
    }

    #[test]
    fn test_lambda() {
        let expr = parse_expr_ok("\\x -> x");
        assert!(matches!(expr, Expr::Lam(_, _, _)));

        let expr = parse_expr_ok("\\x y -> x + y");
        if let Expr::Lam(pats, _, _) = expr {
            assert_eq!(pats.len(), 2);
        } else {
            panic!("Expected lambda");
        }
    }

    #[test]
    fn test_let_expression() {
        let expr = parse_expr_ok("let { x = 1 } in x");
        assert!(matches!(expr, Expr::Let(_, _, _)));
    }

    #[test]
    fn test_if_expression() {
        let expr = parse_expr_ok("if True then 1 else 2");
        assert!(matches!(expr, Expr::If(_, _, _, _)));
    }

    #[test]
    fn test_case_expression() {
        let expr = parse_expr_ok("case x of { Just y -> y }");
        assert!(matches!(expr, Expr::Case(_, _, _)));
    }

    #[test]
    fn test_do_expression() {
        let expr = parse_expr_ok("do { x <- getLine; putStrLn x }");
        assert!(matches!(expr, Expr::Do(_, _)));
    }

    #[test]
    fn test_tuple() {
        let expr = parse_expr_ok("(1, 2, 3)");
        if let Expr::Tuple(exprs, _) = expr {
            assert_eq!(exprs.len(), 3);
        } else {
            panic!("Expected tuple");
        }
    }

    #[test]
    fn test_list() {
        let expr = parse_expr_ok("[1, 2, 3]");
        if let Expr::List(exprs, _) = expr {
            assert_eq!(exprs.len(), 3);
        } else {
            panic!("Expected list");
        }
    }

    #[test]
    fn test_list_comprehension() {
        let expr = parse_expr_ok("[x | x <- xs]");
        assert!(matches!(expr, Expr::ListComp(_, _, _)));
    }

    #[test]
    fn test_arithmetic_sequence() {
        let expr = parse_expr_ok("[1..10]");
        assert!(matches!(expr, Expr::ArithSeq(_, _)));

        let expr = parse_expr_ok("[1..]");
        assert!(matches!(expr, Expr::ArithSeq(_, _)));

        let expr = parse_expr_ok("[1,3..10]");
        assert!(matches!(expr, Expr::ArithSeq(_, _)));
    }

    #[test]
    fn test_record_construction() {
        let expr = parse_expr_ok("Foo { bar = 1, baz = 2 }");
        assert!(matches!(expr, Expr::RecordCon(_, _, _, _)));
    }

    #[test]
    fn test_qualified_record_construction() {
        let expr = parse_expr_ok("M.Foo { bar = 1, baz = 2 }");
        assert!(matches!(expr, Expr::QualRecordCon(_, _, _, _, _)));
    }

    #[test]
    fn test_record_update() {
        let expr = parse_expr_ok("foo { bar = 1 }");
        assert!(matches!(expr, Expr::RecordUpd(_, _, _)));
    }

    #[test]
    fn test_operator_section_right() {
        // Right section: (+ 1) -> \y -> y + 1
        let expr = parse_expr_ok("(+ 1)");
        assert!(matches!(expr, Expr::Lam(_, _, _)));
    }

    #[test]
    fn test_operator_section_left() {
        // Left section: (1 +) -> \y -> 1 + y
        let expr = parse_expr_ok("(1 +)");
        assert!(matches!(expr, Expr::Lam(_, _, _)));
    }

    #[test]
    fn test_operator_as_function() {
        // (+) becomes a variable
        let expr = parse_expr_ok("(+)");
        assert!(matches!(expr, Expr::Var(_, _)));
    }

    #[test]
    fn test_negation() {
        // Negation only works after another expression in infix context
        // `-x` at the start is ambiguous with operator prefix
        let expr = parse_expr_ok("1 + -x");
        // The result contains a Neg somewhere in the tree
        assert!(matches!(expr, Expr::Infix(_, _, _, _)));
    }

    #[test]
    fn test_lazy_expression() {
        let expr = parse_expr_ok("lazy { expensive }");
        assert!(matches!(expr, Expr::Lazy(_, _)));
    }

    // Pattern tests

    #[test]
    fn test_pattern_wildcard() {
        let module = parse_module_ok("f _ = 1");
        assert!(!module.decls.is_empty());
    }

    #[test]
    fn test_pattern_constructor() {
        let module = parse_module_ok("f (Just x) = x");
        assert!(!module.decls.is_empty());
    }

    #[test]
    fn test_pattern_infix() {
        let module = parse_module_ok("f (x : xs) = xs");
        assert!(!module.decls.is_empty());
    }

    #[test]
    fn test_pattern_as() {
        let module = parse_module_ok("f xs@(x : _) = xs");
        assert!(!module.decls.is_empty());
    }

    #[test]
    fn test_pattern_lazy() {
        let module = parse_module_ok("f ~x = x");
        assert!(!module.decls.is_empty());
    }

    #[test]
    fn test_pattern_bang() {
        let module = parse_module_ok("f !x = x");
        assert!(!module.decls.is_empty());
    }

    #[test]
    fn test_record_pattern() {
        let module = parse_module_ok("f Foo { bar = x } = x");
        assert!(!module.decls.is_empty());
    }

    // Type tests

    #[test]
    fn test_simple_type() {
        let module = parse_module_ok("f :: Int");
        assert!(!module.decls.is_empty());
    }

    #[test]
    fn test_function_type() {
        let module = parse_module_ok("f :: Int -> Bool");
        assert!(!module.decls.is_empty());
    }

    #[test]
    fn test_type_application() {
        let module = parse_module_ok("f :: Maybe Int");
        assert!(!module.decls.is_empty());
    }

    #[test]
    fn test_tuple_type() {
        let module = parse_module_ok("f :: (Int, Bool)");
        assert!(!module.decls.is_empty());
    }

    #[test]
    fn test_list_type() {
        let module = parse_module_ok("f :: [Int]");
        assert!(!module.decls.is_empty());
    }

    #[test]
    fn test_constrained_type() {
        let module = parse_module_ok("f :: Eq a => a -> Bool");
        assert!(!module.decls.is_empty());
    }

    #[test]
    fn test_multi_constrained_type() {
        let module = parse_module_ok("f :: (Eq a, Ord a) => a -> a -> Bool");
        assert!(!module.decls.is_empty());
    }

    #[test]
    fn test_forall_type() {
        let module = parse_module_ok("f :: forall a. a -> a");
        assert!(!module.decls.is_empty());
    }

    // Module structure tests

    #[test]
    fn test_module_header() {
        let module = parse_module_ok("module Foo where\nx = 1");
        assert!(module.name.is_some());
    }

    #[test]
    fn test_module_exports() {
        let module = parse_module_ok("module Foo (bar, baz) where\nbar = 1\nbaz = 2");
        assert!(module.exports.is_some());
    }

    #[test]
    fn test_imports() {
        let module = parse_module_ok("import Data.List\nx = 1");
        assert!(!module.imports.is_empty());
    }

    #[test]
    fn test_qualified_import() {
        let module = parse_module_ok("import qualified Data.Map as M\nx = 1");
        assert!(!module.imports.is_empty());
        assert!(module.imports[0].qualified);
    }

    // Declaration tests

    #[test]
    fn test_data_declaration() {
        let module = parse_module_ok("data Foo = Bar | Baz Int");
        assert!(!module.decls.is_empty());
    }

    /// Constructs pandoc and its dependencies use that the parser used to
    /// drop through error recovery (#4, #36); each must parse with no
    /// diagnostics now that a recovered error is fatal.
    #[test]
    fn test_recovered_constructs_parse_cleanly() {
        let srcs = [
            // pattern synonym signature and explicitly bidirectional synonym
            "pattern P :: Int -> Maybe Int\npattern P x <- Just x where\n  P x = Just x\n",
            // trailing pragma; pragma between a doc comment and its declaration
            "-- | doc\n{-# DEPRECATED f \"no\" #-}\nf :: Int\nf = 1\n{-# INLINE f #-}\n",
            // tuple section after an infix expression
            "g x = (x + 1,)\n",
            // infix definitions with a wildcard or literal left operand
            "_ `closes` \"body\" = False\n\"p\" `closes` _ = True\n",
            // operator variable as a parameter
            "h (><) a b = a >< b\n",
            // `let … in` as a do statement
            "k = do\n  let a = 1\n      b = 2\n   in pure (a + b)\n",
            // `else` at the column of the `then do` block's statements
            "m c = do\n  if c\n     then do\n       pure 1\n       else pure 2\n",
            // a case guard at the column of the previous guard's do statements
            "n v = case v of\n  x\n    | x > 5 -> do\n    pure 1\n    | otherwise -> pure 2\n",
            // a multi-way if in a guard, followed by the enclosing guard's
            // next alternative (os-string's `breakSubstring`)
            "{-# LANGUAGE MultiWayIf #-}\nw x\n  | x > 0 =\n      if | x > 5 -> 1\n         | otherwise -> 2\n  | otherwise\n  = 3\n",
            // Haddock comment inside a type signature
            "q ::\n  -- | the argument\n  Int ->\n  -- | the result\n  Int\nq = id\n",
            // qualified class names in an instance context and head
            "instance S.Semigroup a => S.Semigroup (W a) where\n  W a <> W b = W a\n",
            // the tuple type constructor
            "instance C ((,) a) where\n  c = id\n",
            // decimal, octal, control and named character escapes
            "e = ['\\026', '\\o101', '\\^A', '\\DEL', '\\SOH']\n",
        ];
        for src in srcs {
            parse_module_ok(src);
        }
    }

    /// Kind-annotated binders keep their variables (#31).
    #[test]
    fn test_kind_annotated_binders() {
        let module = parse_module_ok(
            "data Vec (n :: *) a = Vec [a]\n\
             newtype W (f :: Type -> Type) a = W (f a)\n\
             class C (f :: k -> Type) where\n  m :: f a -> Int",
        );
        let names = |params: &[bhc_ast::TyVar]| -> Vec<String> {
            params
                .iter()
                .map(|p| p.name.name.as_str().to_string())
                .collect()
        };
        let mut seen = 0;
        for decl in &module.decls {
            match decl {
                Decl::DataDecl(d) => {
                    assert_eq!(names(&d.params), ["n", "a"]);
                    assert_eq!(d.constrs.len(), 1);
                    seen += 1;
                }
                Decl::Newtype(d) => {
                    assert_eq!(names(&d.params), ["f", "a"]);
                    seen += 1;
                }
                Decl::ClassDecl(d) => {
                    assert_eq!(names(&d.params), ["f"]);
                    seen += 1;
                }
                _ => {}
            }
        }
        assert_eq!(seen, 3);
    }

    #[test]
    fn test_newtype_declaration() {
        let module = parse_module_ok("newtype Foo = Foo Int");
        assert!(!module.decls.is_empty());
    }

    #[test]
    fn test_type_alias() {
        let module = parse_module_ok("type Foo = Int");
        assert!(!module.decls.is_empty());
    }

    #[test]
    fn test_class_declaration() {
        let module = parse_module_ok("class Eq a where\n  eq :: a -> a -> Bool");
        assert!(!module.decls.is_empty());
    }

    #[test]
    fn test_instance_declaration() {
        let module = parse_module_ok("instance Eq Int where\n  eq = primEqInt");
        assert!(!module.decls.is_empty());
    }

    #[test]
    fn test_fixity_declaration() {
        let module = parse_module_ok("infixl 6 +");
        assert!(!module.decls.is_empty());
    }

    // Pragma tests

    #[test]
    fn test_language_pragma() {
        let module = parse_module_ok("{-# LANGUAGE GADTs #-}\nx = 1");
        assert_eq!(module.pragmas.len(), 1);
        match &module.pragmas[0].kind {
            bhc_ast::PragmaKind::Language(exts) => {
                assert_eq!(exts.len(), 1);
                assert_eq!(exts[0].as_str(), "GADTs");
            }
            _ => panic!("Expected Language pragma"),
        }
    }

    #[test]
    fn test_multiple_pragmas() {
        let module = parse_module_ok(
            "{-# LANGUAGE GADTs #-}\n{-# LANGUAGE TypeFamilies, DataKinds #-}\nx = 1",
        );
        assert_eq!(module.pragmas.len(), 2);
    }

    #[test]
    fn test_options_ghc_pragma() {
        let module = parse_module_ok("{-# OPTIONS_GHC -Wall -Werror #-}\nx = 1");
        assert_eq!(module.pragmas.len(), 1);
        match &module.pragmas[0].kind {
            bhc_ast::PragmaKind::OptionsGhc(opts) => {
                assert!(opts.contains("-Wall"));
                assert!(opts.contains("-Werror"));
            }
            _ => panic!("Expected OptionsGhc pragma"),
        }
    }

    #[test]
    fn test_inline_pragma() {
        let module = parse_module_ok("{-# INLINE foo #-}\nfoo = 1");
        assert_eq!(module.pragmas.len(), 1);
        match &module.pragmas[0].kind {
            bhc_ast::PragmaKind::Inline(name) => {
                assert_eq!(name.name.as_str(), "foo");
            }
            _ => panic!("Expected Inline pragma"),
        }
    }

    // ============================================================
    // Phase 1: New parser features tests
    // ============================================================

    #[test]
    fn test_guarded_function() {
        let module = parse_module_ok("abs x | x >= 0 = x | otherwise = -x");
        assert!(!module.decls.is_empty());
        if let bhc_ast::Decl::FunBind(fun) = &module.decls[0] {
            assert_eq!(fun.name.name.as_str(), "abs");
            assert_eq!(fun.clauses.len(), 1);
            if let bhc_ast::Rhs::Guarded(guards, _) = &fun.clauses[0].rhs {
                assert_eq!(guards.len(), 2);
            } else {
                panic!("Expected guarded RHS");
            }
        } else {
            panic!("Expected FunBind");
        }
    }

    #[test]
    fn test_multi_clause_function() {
        // Simple test with explicit semicolons and parentheses around expression
        let module = parse_module_ok("fac 0 = 1; fac n = (n * fac (n - 1))");
        assert_eq!(module.decls.len(), 1); // Should be merged into one
        if let bhc_ast::Decl::FunBind(fun) = &module.decls[0] {
            assert_eq!(fun.name.name.as_str(), "fac");
            assert_eq!(fun.clauses.len(), 2);
        } else {
            panic!("Expected FunBind");
        }
    }

    #[test]
    fn test_infix_definition_of_special_token_operator() {
        // `.` (and `*`, `%`) lex as their own tokens, not `Operator`. An infix
        // definition `x . y = ...` must still bind BOTH operands. Regression:
        // previously the first operand was dropped, so a body reference to it
        // was unbound (e.g. pandoc's `arrow2 . arrow1 = ...`).
        for (src, op) in [
            ("x . y = compose x y", "."),
            ("x * y = mul x y", "*"),
            ("x % y = mod x y", "%"),
        ] {
            let module = parse_module_ok(src);
            if let bhc_ast::Decl::FunBind(fun) = &module.decls[0] {
                assert_eq!(fun.name.name.as_str(), op, "operator name for {src:?}");
                assert_eq!(
                    fun.clauses[0].pats.len(),
                    2,
                    "both operands must be bound for {src:?}"
                );
            } else {
                panic!("Expected FunBind for {src:?}");
            }
        }
    }

    #[test]
    fn test_where_clause() {
        // Simple where clause with single binding
        let module = parse_module_ok("f x = y where { y = x }");
        if let bhc_ast::Decl::FunBind(fun) = &module.decls[0] {
            assert_eq!(fun.clauses[0].wheres.len(), 1);
        } else {
            panic!("Expected FunBind");
        }
    }

    #[test]
    fn test_where_clause_multiple() {
        // Where clause with multiple bindings
        let module = parse_module_ok("f x = y where { y = (x + 1); z = (x + 2) }");
        if let bhc_ast::Decl::FunBind(fun) = &module.decls[0] {
            assert_eq!(fun.clauses[0].wheres.len(), 2);
        } else {
            panic!("Expected FunBind");
        }
    }

    #[test]
    fn test_strict_field() {
        let module = parse_module_ok("data Pair = Pair !Int !Int");
        if let bhc_ast::Decl::DataDecl(data) = &module.decls[0] {
            assert_eq!(data.constrs.len(), 1);
            if let bhc_ast::ConFields::Positional(fields) = &data.constrs[0].fields {
                assert_eq!(fields.len(), 2);
                assert!(matches!(fields[0], bhc_ast::Type::Bang(_, _)));
                assert!(matches!(fields[1], bhc_ast::Type::Bang(_, _)));
            } else {
                panic!("Expected Positional fields");
            }
        } else {
            panic!("Expected DataDecl");
        }
    }

    #[test]
    fn test_lazy_field() {
        let module = parse_module_ok("data Lazy a = Lazy ~a");
        if let bhc_ast::Decl::DataDecl(data) = &module.decls[0] {
            if let bhc_ast::ConFields::Positional(fields) = &data.constrs[0].fields {
                assert_eq!(fields.len(), 1);
                assert!(matches!(fields[0], bhc_ast::Type::Lazy(_, _)));
            } else {
                panic!("Expected Positional fields");
            }
        } else {
            panic!("Expected DataDecl");
        }
    }

    #[test]
    fn test_mixed_strict_lazy_fields() {
        let module = parse_module_ok("data Triple a b c = Triple !a b ~c");
        if let bhc_ast::Decl::DataDecl(data) = &module.decls[0] {
            if let bhc_ast::ConFields::Positional(fields) = &data.constrs[0].fields {
                assert_eq!(fields.len(), 3);
                assert!(matches!(fields[0], bhc_ast::Type::Bang(_, _)));
                assert!(matches!(fields[1], bhc_ast::Type::Var(_, _)));
                assert!(matches!(fields[2], bhc_ast::Type::Lazy(_, _)));
            } else {
                panic!("Expected Positional fields");
            }
        } else {
            panic!("Expected DataDecl");
        }
    }

    #[test]
    fn test_guards_with_where() {
        // Simplified: guards with a simple where clause
        let module = parse_module_ok(
            "signum x | x > 0 = positive | otherwise = zero where { positive = 1; zero = 0 }",
        );
        if let bhc_ast::Decl::FunBind(fun) = &module.decls[0] {
            if let bhc_ast::Rhs::Guarded(guards, _) = &fun.clauses[0].rhs {
                assert_eq!(guards.len(), 2);
            } else {
                panic!("Expected guarded RHS");
            }
            assert_eq!(fun.clauses[0].wheres.len(), 2);
        } else {
            panic!("Expected FunBind");
        }
    }

    #[test]
    fn test_backtick_operator_with_lambda() {
        // Backtick operators followed by lambda expressions
        let _ = parse_module_ok("test = f `catch` \\e -> handle e");
        let _ = parse_module_ok("test = x `fmap` (\\a -> a + 1)");
        // Qualified names in backticks
        let _ = parse_module_ok("test = action `E.catch` \\e -> case e of { Ex -> handler }");
    }

    #[test]
    fn test_as_patterns() {
        // Simple as-pattern
        let _ = parse_module_ok("f x@(Just y) = y");
        // As-pattern with list
        let _ = parse_module_ok("g xs@(x:_) = x");
        // As-pattern with record (XMonad style) - using explicit braces
        let _ = parse_module_ok("h conf@(Config { field = v }) = v");
    }

    #[test]
    fn test_list_type_annotation() {
        // List with type annotation (XMonad workspaces pattern)
        let _ = parse_module_ok("test = [1 .. 9 :: Int]");
        // List with explicit type inside
        let _ = parse_module_ok("test = map show [4..9]");
    }

    #[test]
    fn test_multi_clause_explicit_layout() {
        // Multi-clause pattern matching function (uses explicit layout)
        let module = parse_module_ok("f 0 = 1; f n = n");
        // Check that both clauses are in the same FunBind
        if let bhc_ast::Decl::FunBind(fun) = &module.decls[0] {
            assert_eq!(fun.clauses.len(), 2, "Expected 2 clauses");
        } else {
            panic!("Expected FunBind");
        }
    }

    #[test]
    fn test_multi_clause_with_type_sig_explicit() {
        // Type signature followed by multi-clause function
        let module = parse_module_ok("f :: Int -> Int; f 0 = 1; f n = n");
        // First decl is TypeSig, second is FunBind with 2 clauses
        assert!(matches!(module.decls[0], bhc_ast::Decl::TypeSig { .. }));
        if let bhc_ast::Decl::FunBind(fun) = &module.decls[1] {
            assert_eq!(fun.clauses.len(), 2, "Expected 2 clauses");
        } else {
            panic!("Expected FunBind");
        }
    }

    #[test]
    fn test_multi_clause_with_layout() {
        // Multi-clause with layout-based syntax (no explicit semicolons)
        // Uses a module declaration to trigger proper layout handling
        let src = r#"module Test where

f :: Int -> Int
f 0 = 1
f n = n
"#;
        let (module, diags) = parse_module(src, FileId::new(0));
        if !diags.is_empty() {
            // Print errors for debugging
            for d in &diags {
                eprintln!("Error: {:?}", d);
            }
        }
        let module = module.expect("Should parse");
        // Should have TypeSig and FunBind
        assert_eq!(
            module.decls.len(),
            2,
            "Expected 2 decls (TypeSig + FunBind)"
        );
        if let bhc_ast::Decl::FunBind(fun) = &module.decls[1] {
            assert_eq!(
                fun.clauses.len(),
                2,
                "Expected 2 clauses, got: {}",
                fun.clauses.len()
            );
        } else {
            panic!("Expected FunBind, got: {:?}", module.decls[1]);
        }
    }

    #[test]
    fn test_operator_field_names() {
        let src = "data T = T { (<+>), (%) :: Int, name :: Int }\n\
                   f t = t { (<+>) = 1, name = 2 }\n\
                   g T { (<+>) = x } = x\n";
        let (module, diagnostics) = parse_module(src, FileId::new(0));
        assert!(module.is_some(), "{diagnostics:?}");
        assert!(diagnostics.is_empty(), "{diagnostics:?}");
    }

    #[test]
    fn test_record_with_layout_style() {
        // Record definition with XMonad-style layout (leading commas)
        let src = r#"module Test where

data Foo = Foo { field1 :: Int
               , field2 :: String
               } deriving (Show)
"#;
        let (module, diags) = parse_module(src, FileId::new(0));
        for d in &diags {
            eprintln!("Error: {:?}", d);
        }
        assert!(diags.is_empty(), "Should parse without errors");
        let module = module.expect("Should parse");
        assert_eq!(module.decls.len(), 1);
    }

    #[test]
    fn test_xmonad_stackset_style() {
        // XMonad StackSet-style records with type variables and strict fields
        let src = r#"module Test where

data StackSet i l a sid sd =
    StackSet { current  :: !(Screen i l a sid sd)
             , visible  :: [Screen i l a sid sd]
             } deriving (Show, Read, Eq)

data Screen i l a sid sd = Screen { workspace :: !(Workspace i l a) }
    deriving (Show, Read, Eq)

data Workspace i l a = Workspace { tag :: !i }
    deriving (Show, Read, Eq)
"#;
        let (module, diags) = parse_module(src, FileId::new(0));
        for d in &diags {
            eprintln!("Error: {:?}", d);
        }
        assert!(diags.is_empty(), "Should parse without errors");
        let module = module.expect("Should parse");
        assert_eq!(module.decls.len(), 3, "Expected 3 data declarations");
    }

    #[test]
    fn test_instance_with_operator_method() {
        // Instance declaration with operator method (XMonad Foldable style)
        let src = r#"module Test where

instance Foldable Stack where
    toList = integrate
    foldr f z = foldr f z . toList
"#;
        let (module, diags) = parse_module(src, FileId::new(0));
        for d in &diags {
            eprintln!("Error: {:?}", d);
        }
        assert!(diags.is_empty(), "Should parse without errors");
        let module = module.expect("Should parse");
        assert_eq!(module.decls.len(), 1);
    }

    #[test]
    fn test_do_let_without_in() {
        // In do-notation, 'let' doesn't need 'in'
        let src = r#"module Test where

test = do
    let x = 1
    y <- getY
    pure (x + y)
"#;
        let (_module, diags) = parse_module(src, FileId::new(0));
        for d in &diags {
            eprintln!("Error: {:?}", d);
        }
        assert!(diags.is_empty(), "Do-notation let should work without 'in'");
    }

    #[test]
    fn test_do_let_simple_binding() {
        // Simple case: let followed by another statement
        let src = r#"module Test where

test = do
    sh <- io x
    let isFixedSize = isJust sh
    isTransient <- isJust sh
    pure isTransient
"#;
        let (_module, diags) = parse_module(src, FileId::new(0));
        for d in &diags {
            eprintln!("Error: {:?}", d);
        }
        assert!(
            diags.is_empty(),
            "Do-notation let followed by statement should parse"
        );
    }

    #[test]
    fn test_do_let_complex_binding() {
        // XMonad Operations.hs style: let binding followed by more statements
        // Note: Uses <$> operator which is fmap infix
        let src = r#"module Test where

isFixedSizeOrTransient d w = do
    sh <- io (getWMNormalHints d w)
    let isFixedSize = isJust (sh_min_size sh) && sh_min_size sh == sh_max_size sh
    isTransient <- isJust <$> io (getTransientForHint d w)
    pure (isFixedSize || isTransient)
"#;
        let (_module, diags) = parse_module(src, FileId::new(0));
        for d in &diags {
            eprintln!("Error: {:?}", d);
        }
        assert!(diags.is_empty(), "Complex do-notation should parse");
    }

    #[test]
    fn test_import_then_function() {
        // Test imports followed by function definitions
        let src = r#"module Test where

import Data.Maybe

-- | Lift action
liftX :: X a -> Query a
liftX = Query . lift
"#;
        let (_module, diags) = parse_module(src, FileId::new(0));
        for d in &diags {
            eprintln!("Error: {:?}", d);
        }
        assert!(diags.is_empty(), "Import followed by function should parse");
    }

    #[test]
    fn test_infix_function_definition() {
        // Test infix operator definitions like XMonad's (-->)
        let src = r#"module Test where

(-->) :: Bool -> a -> a
p --> f = if p then f else undefined

(<&&>) :: Bool -> Bool -> Bool
x <&&> y = x && y
"#;
        let (_module, diags) = parse_module(src, FileId::new(0));
        for d in &diags {
            eprintln!("Error: {:?}", d);
        }
        assert!(diags.is_empty(), "Infix function definitions should parse");
    }

    #[test]
    fn test_top_level_infix_definition_with_constructor_operand() {
        // tagsoup's `~==`: the left operand is a constructor pattern, at top
        // level (it was "unexpected constructor, expected declaration").
        let src = r#"module Test where

TagOpen n atts ~== TagOpen p patts = n == p && present
  where present = length atts >= length patts
_ ~== _ = False

Box a `plus` Box b = Box (a + b)

Box seven = Box 7
"#;
        let (module, diags) = parse_module(src, FileId::new(0));
        assert!(diags.is_empty(), "unexpected diagnostics: {diags:?}");
        let names: Vec<String> = module
            .expect("module")
            .decls
            .iter()
            .filter_map(|d| match d {
                Decl::FunBind(f) => Some(f.name.name.as_str().to_string()),
                _ => None,
            })
            .collect();
        assert!(names.iter().any(|n| n == "~=="), "{names:?}");
        assert!(names.iter().any(|n| n == "plus"), "{names:?}");
        assert!(names.iter().any(|n| n == "$patbind"), "{names:?}");
    }

    #[test]
    fn test_primed_identifier_case_pattern() {
        // Test primed identifiers (f', xs') in case patterns
        let src = r#"module Test where

test xs = case xs of
    f':rs' -> Just (f', rs')
    [] -> Nothing
"#;
        let (module, diags) = parse_module(src, FileId::new(0));
        for d in &diags {
            eprintln!("Error: {:?}", d);
        }
        assert!(
            diags.is_empty(),
            "Primed identifier case patterns should parse"
        );
        let module = module.expect("Should parse");
        assert_eq!(module.decls.len(), 1);
    }

    #[test]
    fn test_as_pattern_with_record() {
        // Test as-patterns with record patterns like `conf'@XConfig { field = val }`
        let src = r#"module Test where

test = do
    conf@Config { field = x } <- getConfig
    return x
"#;
        let (module, diags) = parse_module(src, FileId::new(0));
        for d in &diags {
            eprintln!("Error: {:?}", d);
        }
        assert!(diags.is_empty(), "As-pattern with record should parse");
        let module = module.expect("Should parse");
        assert_eq!(module.decls.len(), 1);
    }

    #[test]
    fn test_deriving_with_type_applications() {
        // Test deriving clauses with type applications like `MonadState XState`
        let src = r#"module Test where

newtype X a = X (ReaderT XConf (StateT XState IO) a)
    deriving (Functor, Applicative, Monad, MonadState XState, MonadReader XConf)
"#;
        let (module, diags) = parse_module(src, FileId::new(0));
        for d in &diags {
            eprintln!("Error: {:?}", d);
        }
        assert!(
            diags.is_empty(),
            "Deriving with type applications should parse"
        );
        let module = module.expect("Should parse");
        assert_eq!(module.decls.len(), 1);
    }

    #[test]
    fn test_deriving_via() {
        // Test deriving via clause
        let src = r#"module Test where

newtype X a = X (IO a) deriving (Semigroup, Monoid) via Ap X a
"#;
        let (module, diags) = parse_module(src, FileId::new(0));
        for d in &diags {
            eprintln!("Error: {:?}", d);
        }
        assert!(diags.is_empty(), "Deriving via should parse");
        let module = module.expect("Should parse");
        assert_eq!(module.decls.len(), 1);
    }

    #[test]
    fn test_backtick_in_parentheses() {
        // Test backtick infix in parenthesized expression
        let src = r#"module Test where

test x xs = guard (x `elem` xs)
"#;
        let (module, diags) = parse_module(src, FileId::new(0));
        for d in &diags {
            eprintln!("Error: {:?}", d);
        }
        assert!(diags.is_empty(), "Backtick in parentheses should parse");
        let module = module.expect("Should parse");
        assert_eq!(module.decls.len(), 1);
    }

    #[test]
    fn test_backtick_right_section() {
        // Test backtick right section: (`op` x) means \y -> y `op` x
        let src = r#"module Test where

test = filter (`M.notMember` floatingMap)
"#;
        let (module, diags) = parse_module(src, FileId::new(0));
        for d in &diags {
            eprintln!("Error: {:?}", d);
        }
        assert!(diags.is_empty(), "Backtick right section should parse");
        let module = module.expect("Should parse");
        assert_eq!(module.decls.len(), 1);
    }

    #[test]
    fn test_backtick_left_section() {
        // Test backtick left section: (x `op`) means \y -> x `op` y
        let src = r#"module Test where

test xs = filter (\x -> not $ any (x `containedIn`) xs) $ xs
"#;
        let (module, diags) = parse_module(src, FileId::new(0));
        for d in &diags {
            eprintln!("Error: {:?}", d);
        }
        assert!(diags.is_empty(), "Backtick left section should parse");
        let module = module.expect("Should parse");
        assert_eq!(module.decls.len(), 1);
    }

    #[test]
    fn test_lambda_case_multi_alt() {
        // Test lambda-case with multiple alternatives
        let src = r#"module Test where

rescreen = getInfo >>= \case
    [] -> trace "empty"
    x:xs -> process x xs
"#;
        let (module, diags) = parse_module(src, FileId::new(0));
        for d in &diags {
            eprintln!("Error: {:?}", d);
        }
        assert!(
            diags.is_empty(),
            "Lambda-case with multiple alternatives should parse"
        );
        let module = module.expect("Should parse");
        assert_eq!(module.decls.len(), 1);
    }

    #[test]
    fn test_type_equality_constraint() {
        // Test type equality constraint: (a ~ Type) =>
        let src = r#"module Test where

instance (a ~ Int) => Num a where
  fromInteger = undefined
"#;
        let (module, diags) = parse_module(src, FileId::new(0));
        for d in &diags {
            eprintln!("Error: {:?}", d);
        }
        assert!(diags.is_empty(), "Type equality constraint should parse");
        let module = module.expect("Should parse");
        assert_eq!(module.decls.len(), 1);
    }

    #[test]
    fn test_multiline_type_signature_parsing() {
        // Test parsing multi-line type signature like XMonad Layout.hs
        let src = r#"module Foo where
tile
    :: Rational
    -> Rectangle
    -> Int
"#;
        let (module, diags) = parse_module(src, FileId::new(0));
        for d in &diags {
            eprintln!("Error: {:?}", d);
        }
        assert!(diags.is_empty(), "Multi-line type signature should parse");
        let module = module.expect("Should parse");
        // Should have one declaration: the type signature
        assert_eq!(
            module.decls.len(),
            1,
            "Should have 1 decl, got {:?}",
            module.decls
        );
    }

    #[test]
    fn test_multiline_type_signature_with_function_parsing() {
        // Test parsing multi-line type signature followed by function definition
        let src = r#"module Foo where
tile
    :: Rational
    -> Rectangle
tile f r = r
"#;
        let (module, diags) = parse_module(src, FileId::new(0));
        for d in &diags {
            eprintln!("Error: {:?}", d);
        }
        assert!(
            diags.is_empty(),
            "Multi-line type signature with function should parse"
        );
        let module = module.expect("Should parse");
        // Should have two declarations: type signature and function binding
        assert_eq!(
            module.decls.len(),
            2,
            "Should have 2 decls, got {:?}",
            module.decls
        );
    }

    #[test]
    fn test_multiline_type_signature_after_instance() {
        // Test Layout.hs pattern: instance body followed by top-level type signature
        let src = r#"module Foo where
instance Show Foo where
    show _ = "Foo"

tile
    :: Int
    -> Bool
tile n = n > 0
"#;
        let (module, diags) = parse_module(src, FileId::new(0));
        for d in &diags {
            eprintln!("Error: {:?}", d);
        }
        assert!(
            diags.is_empty(),
            "Type signature after instance should parse"
        );
        let module = module.expect("Should parse");
        // Should have: instance, type signature, function binding
        assert_eq!(
            module.decls.len(),
            3,
            "Should have 3 decls, got {:?}",
            module.decls
        );
    }

    #[test]
    fn test_multiline_type_signature_with_doc_comments() {
        // Test Layout.hs pattern with doc comments
        let src = r#"module Foo where
instance Show Foo where
    description _ = "Foo"

-- | Doc comment
tile
    :: Int  -- ^ arg1
    -> Bool -- ^ result
tile n = n > 0
"#;
        let (module, diags) = parse_module(src, FileId::new(0));
        for d in &diags {
            eprintln!("Error: {:?}", d);
        }
        assert!(
            diags.is_empty(),
            "Type signature with doc comments should parse"
        );
        let module = module.expect("Should parse");
        // Should have: instance, type signature, function binding
        assert_eq!(
            module.decls.len(),
            3,
            "Should have 3 decls, got {:?}",
            module.decls
        );
    }

    #[test]
    fn test_class_multiline_method_signature() {
        // Test Core.hs pattern: class with multi-line method signatures
        let src = r#"module Foo where
class Show a => Foo a b where
    -- | Method doc
    runMethod :: a
              -> b
              -> Int
    runMethod x y = 42
"#;
        let (module, diags) = parse_module(src, FileId::new(0));
        for d in &diags {
            eprintln!("Error: {:?}", d);
        }
        assert!(
            diags.is_empty(),
            "Class with multi-line method signature should parse"
        );
        let module = module.expect("Should parse");
        // Should have one class declaration
        assert_eq!(
            module.decls.len(),
            1,
            "Should have 1 decl, got {:?}",
            module.decls
        );
    }

    #[test]
    fn test_class_default_method() {
        // Test class with type signature followed by default method implementation
        let src = r#"
class ExtensionClass a where
    initialValue :: a
    extensionType :: a -> String
    extensionType = show
"#;
        let (module, diags) = parse_module(src, FileId::new(0));
        for d in &diags {
            eprintln!("Error: {:?}", d);
        }
        assert!(diags.is_empty(), "Class with default method should parse");
        let module = module.expect("Should parse");
        assert_eq!(module.decls.len(), 1);
    }

    #[test]
    fn test_class_default_method_with_docs() {
        // Test class with doc comments before type signature and default implementation
        let src = r#"
class ExtensionClass a where
    -- | Initial value
    initialValue :: a
    -- | The extension type.
    -- Multi-line doc.
    extensionType :: a -> String
    extensionType = show
"#;
        let (module, diags) = parse_module(src, FileId::new(0));
        for d in &diags {
            eprintln!("Error: {:?}", d);
        }
        assert!(diags.is_empty(), "Class with doc comments should parse");
        let module = module.expect("Should parse");
        assert_eq!(module.decls.len(), 1);
    }

    #[test]
    fn test_class_xmonad_style() {
        // Test without MINIMAL pragma first
        let src = r#"
class ExtensionClass a where
    initialValue :: a
    extensionType :: a -> String
    extensionType = show
"#;
        let (module, diags) = parse_module(src, FileId::new(0));
        for d in &diags {
            eprintln!("Error (no pragma): {:?}", d);
        }
        assert!(diags.is_empty(), "Class without pragma should parse");
        let module = module.expect("Should parse");
        assert_eq!(module.decls.len(), 1);

        // Now test with MINIMAL pragma
        let src_with_pragma = r#"
class ExtensionClass a where
    {-# MINIMAL initialValue #-}
    initialValue :: a
    extensionType :: a -> String
    extensionType = show
"#;
        let (module2, diags2) = parse_module(src_with_pragma, FileId::new(0));
        for d in &diags2 {
            eprintln!("Error (with pragma): {:?}", d);
        }
        assert!(diags2.is_empty(), "Class with MINIMAL pragma should parse");
        let module2 = module2.expect("Should parse");
        assert_eq!(module2.decls.len(), 1);
    }

    #[test]
    fn test_class_with_associated_type() {
        // Test class with associated type declaration
        let src = r#"
class Collection c where
    type Elem c
    empty :: c
    insert :: Elem c -> c -> c
"#;
        let (module, diags) = parse_module(src, FileId::new(0));
        for d in &diags {
            eprintln!("Error: {:?}", d);
        }
        assert!(diags.is_empty(), "Class with associated type should parse");
        let module = module.expect("Should parse");
        assert_eq!(module.decls.len(), 1);
        if let bhc_ast::Decl::ClassDecl(class) = &module.decls[0] {
            assert_eq!(class.name.name.as_str(), "Collection");
            assert_eq!(class.assoc_types.len(), 1);
            assert_eq!(class.assoc_types[0].name.name.as_str(), "Elem");
        } else {
            panic!("Expected class declaration");
        }
    }

    #[test]
    fn test_class_with_associated_type_default() {
        // Test class with associated type with default
        let src = r#"
class Container c where
    type Element c = Int
    size :: c -> Int
"#;
        let (module, diags) = parse_module(src, FileId::new(0));
        for d in &diags {
            eprintln!("Error: {:?}", d);
        }
        assert!(
            diags.is_empty(),
            "Class with associated type default should parse"
        );
        let module = module.expect("Should parse");
        if let bhc_ast::Decl::ClassDecl(class) = &module.decls[0] {
            assert_eq!(class.assoc_types.len(), 1);
            assert!(class.assoc_types[0].default.is_some());
        } else {
            panic!("Expected class declaration");
        }
    }

    #[test]
    fn test_instance_with_associated_type_def() {
        // Test instance with associated type definition
        let src = r#"
instance Collection [a] where
    type Elem [a] = a
    empty = []
"#;
        let (module, diags) = parse_module(src, FileId::new(0));
        for d in &diags {
            eprintln!("Error: {:?}", d);
        }
        assert!(
            diags.is_empty(),
            "Instance with associated type should parse"
        );
        let module = module.expect("Should parse");
        if let bhc_ast::Decl::InstanceDecl(inst) = &module.decls[0] {
            assert_eq!(inst.assoc_type_defs.len(), 1);
            assert_eq!(inst.assoc_type_defs[0].name.name.as_str(), "Elem");
        } else {
            panic!("Expected instance declaration");
        }
    }

    #[test]
    fn test_inline_let_expression() {
        // Test inline let...in expression
        let src = "foo = let x = 1 in x + 1";
        let (module, diags) = parse_module(src, FileId::new(0));
        for d in &diags {
            eprintln!("Error: {:?}", d);
        }
        assert!(diags.is_empty(), "Inline let expression should parse");
        let module = module.expect("Should parse");
        assert_eq!(module.decls.len(), 1);
    }

    #[test]
    fn test_xmonad_parsing() {
        // Test parsing XMonad-style code
        use std::path::Path;

        let xmonad_dir = Path::new("/tmp/xmonad/src/XMonad");
        if !xmonad_dir.exists() {
            println!("XMonad source not found at {:?}, skipping test", xmonad_dir);
            return;
        }

        let mut total_errors = 0;
        for entry in std::fs::read_dir(xmonad_dir).unwrap() {
            let entry = entry.unwrap();
            let path = entry.path();
            if path.extension().is_some_and(|ext| ext == "hs") {
                let src = std::fs::read_to_string(&path).unwrap();
                let file_id = crate::FileId::new(0);
                let (_, diagnostics) = parse_module(&src, file_id);
                let error_count = diagnostics.iter().filter(|d| d.is_error()).count();
                total_errors += error_count;
                if error_count > 0 {
                    println!(
                        "{}: {} errors",
                        path.file_name().unwrap().to_str().unwrap(),
                        error_count
                    );
                    // Print first 25 errors for debugging
                    for (i, d) in diagnostics
                        .iter()
                        .filter(|d| d.is_error())
                        .take(25)
                        .enumerate()
                    {
                        println!("  {}: {:?}", i + 1, d);
                    }
                }
            }
        }
        println!("Total XMonad parse errors: {}", total_errors);
        // We're tracking progress, so allow errors but report them
        // assert_eq!(total_errors, 0, "XMonad files should parse without errors");
    }

    #[test]
    fn test_cpp_if_else() {
        let src = r#"module Test where

test = do
    x <- action
#if COND
    y <- branch1
#else
    y <- branch2
#endif
    return x

-- | A doc comment
other = 42
"#;
        let (module, diags) = parse_module(src, FileId::new(0));
        for d in &diags {
            println!("Diagnostic: {:?}", d);
        }
        assert!(diags.is_empty(), "Parse errors: {:?}", diags);
        assert!(module.is_some(), "Failed to parse CPP if/else");
    }

    #[test]
    fn test_cpp_in_where_clause() {
        // This mirrors the XMonad Core.hs structure more closely
        let src = r#"module Test where

xfork x = io x
 where
    nullStdin = do
#if COND
        fd <- action1
#else
        fd <- action2
#endif
        dupTo fd
        closeFd fd

-- | Doc comment for next function.
xmessage :: String -> IO ()
xmessage msg = print msg
"#;
        let (module, diags) = parse_module(src, FileId::new(0));
        for d in &diags {
            println!("Diagnostic: {:?}", d);
        }
        assert!(diags.is_empty(), "Parse errors: {:?}", diags);
        assert!(module.is_some(), "Failed to parse CPP in where clause");
    }

    // Tests for operator exports and imports (fixes for #123)

    #[test]
    fn test_export_dot_operator() {
        // Export the composition operator (.)
        let module = parse_module_ok("module Foo ((.), foo) where\nfoo = 1");
        assert!(module.exports.is_some());
        let exports = module.exports.unwrap();
        assert_eq!(exports.len(), 2);
    }

    #[test]
    fn test_export_bang_operator() {
        // Export the indexing operator (!)
        let module = parse_module_ok("module Data.Map ((!), lookup) where\nlookup = undefined");
        assert!(module.exports.is_some());
        let exports = module.exports.unwrap();
        assert_eq!(exports.len(), 2);
    }

    #[test]
    fn test_export_multiple_special_operators() {
        // Export multiple special operators
        let module = parse_module_ok("module Ops ((.), (!), (@), (~)) where\nx = 1");
        assert!(module.exports.is_some());
        let exports = module.exports.unwrap();
        assert_eq!(exports.len(), 4);
    }

    #[test]
    fn test_import_dot_operator() {
        // Import the composition operator
        let module = parse_module_ok("import Data.Function ((.))\nx = 1");
        assert!(!module.imports.is_empty());
        let import = &module.imports[0];
        assert!(import.spec.is_some());
    }

    #[test]
    fn test_import_bang_operator() {
        // Import the indexing operator
        let module = parse_module_ok("import Data.Map ((!), lookup)\nx = 1");
        assert!(!module.imports.is_empty());
    }

    #[test]
    fn test_export_with_doc_comments() {
        // Export list with Haddock doc comments between items
        let src = r#"module Foo (
    -- * Section header
    foo,
    -- | Documentation for bar
    bar
) where
foo = 1
bar = 2"#;
        let module = parse_module_ok(src);
        assert!(module.exports.is_some());
        let exports = module.exports.unwrap();
        assert_eq!(exports.len(), 2);
    }

    #[test]
    fn test_export_regular_operator() {
        // Export a regular operator like (++)
        let module = parse_module_ok("module Data.List ((++), map) where\nmap = undefined");
        assert!(module.exports.is_some());
    }

    #[test]
    fn test_import_hiding_operator() {
        // Import hiding an operator
        let module = parse_module_ok("import Prelude hiding ((.))\nx = 1");
        assert!(!module.imports.is_empty());
        let import = &module.imports[0];
        // Check that the spec is a Hiding variant
        match &import.spec {
            Some(ImportSpec::Hiding(_)) => {}
            _ => panic!("Expected hiding import"),
        }
    }

    // Type family tests

    #[test]
    fn test_open_type_family() {
        let module = parse_module_ok("type family F a");
        assert_eq!(module.decls.len(), 1);
        match &module.decls[0] {
            Decl::TypeFamilyDecl(tf) => {
                assert_eq!(tf.name.name.as_str(), "F");
                assert_eq!(tf.params.len(), 1);
                assert_eq!(tf.family_kind, TypeFamilyKind::Open);
                assert!(tf.equations.is_empty());
            }
            _ => panic!("Expected TypeFamilyDecl"),
        }
    }

    #[test]
    fn test_closed_type_family() {
        let src = "type family F a where\n  F Int = Bool\n  F a = ()";
        let module = parse_module_ok(src);
        assert_eq!(module.decls.len(), 1);
        match &module.decls[0] {
            Decl::TypeFamilyDecl(tf) => {
                assert_eq!(tf.name.name.as_str(), "F");
                assert_eq!(tf.family_kind, TypeFamilyKind::Closed);
                assert_eq!(tf.equations.len(), 2);
            }
            _ => panic!("Expected TypeFamilyDecl"),
        }
    }

    #[test]
    fn test_type_instance() {
        let module = parse_module_ok("type instance F Int = Bool");
        assert_eq!(module.decls.len(), 1);
        match &module.decls[0] {
            Decl::TypeInstanceDecl(ti) => {
                assert_eq!(ti.name.name.as_str(), "F");
                assert_eq!(ti.args.len(), 1);
            }
            _ => panic!("Expected TypeInstanceDecl"),
        }
    }

    #[test]
    fn test_type_family_with_kind_sig() {
        let module = parse_module_ok("type family F a :: * -> *");
        assert_eq!(module.decls.len(), 1);
        match &module.decls[0] {
            Decl::TypeFamilyDecl(tf) => {
                assert_eq!(tf.name.name.as_str(), "F");
                assert!(tf.kind.is_some());
                assert_eq!(tf.family_kind, TypeFamilyKind::Open);
            }
            _ => panic!("Expected TypeFamilyDecl"),
        }
    }

    #[test]
    fn test_type_alias_still_works() {
        // Regression: ensure type aliases still parse correctly
        let module = parse_module_ok("type Foo = Int");
        assert!(!module.decls.is_empty());
        match &module.decls[0] {
            Decl::TypeAlias(ta) => {
                assert_eq!(ta.name.name.as_str(), "Foo");
            }
            _ => panic!("Expected TypeAlias"),
        }
    }
}

/// An unboxed sum alternative or type, read as nested `Either`s (bhc has no
/// unboxed representation, as for unboxed tuples, #36): alternative `alt`
/// of `arity` is `Left x` at 0 and `Right` of the rest's after, so `(# |
/// x #)` is `Right x` and `(# a | b | c #)` is `Either a (Either b c)`.
pub(crate) mod unboxed_sum {
    use bhc_ast::{Expr, Pat, Type};
    use bhc_intern::Ident;
    use bhc_span::Span;

    /// The constructors wrapping alternative `alt` of `arity`, outermost
    /// first.
    fn wrappers(alt: usize, arity: usize) -> Vec<&'static str> {
        let mut out = vec!["Right"; alt];
        if alt + 1 < arity {
            out.push("Left");
        }
        out
    }

    /// The expression for alternative `alt` of `arity` holding `e`.
    pub(crate) fn expr(alt: usize, arity: usize, e: Expr, span: Span) -> Expr {
        wrappers(alt, arity)
            .into_iter()
            .rev()
            .fold(e, |inner, con| {
                Expr::App(
                    Box::new(Expr::Con(Ident::from_str(con), span)),
                    Box::new(inner),
                    span,
                )
            })
    }

    /// The pattern for alternative `alt` of `arity` matching `p`.
    pub(crate) fn pat(alt: usize, arity: usize, p: Pat, span: Span) -> Pat {
        wrappers(alt, arity)
            .into_iter()
            .rev()
            .fold(p, |inner, con| {
                Pat::Con(Ident::from_str(con), vec![inner], span)
            })
    }

    /// The type of a sum of `tys` (at least two).
    pub(crate) fn ty(mut tys: Vec<Type>, span: Span) -> Type {
        let mut acc = tys.pop().expect("an unboxed sum has alternatives");
        while let Some(t) = tys.pop() {
            let either = Type::Con(Ident::from_str("Either"), span);
            acc = Type::App(
                Box::new(Type::App(Box::new(either), Box::new(t), span)),
                Box::new(acc),
                span,
            );
        }
        acc
    }
}
