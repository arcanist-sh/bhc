//! Expression parsing.

use bhc_ast::{Alt, ArithSeq, Expr, FieldBind, Guard, GuardedRhs, Lit, ModuleName, Pat, Rhs, Stmt};
use bhc_intern::{Ident, Symbol};
use bhc_lexer::TokenKind;
use bhc_span::Span;

use crate::{ParseError, ParseResult, Parser};

impl<'src> Parser<'src> {
    /// Parse an expression, including optional type annotation.
    pub fn parse_expr(&mut self) -> ParseResult<Expr> {
        self.enter_recursion()?;
        let result = self.parse_expr_guarded();
        self.exit_recursion();
        result
    }

    fn parse_expr_guarded(&mut self) -> ParseResult<Expr> {
        let expr = self.parse_infix_expr(0)?;

        // Check for type annotation: expr :: Type
        if self.check(&TokenKind::DoubleColon) {
            self.parse_type_annotation(expr)
        } else {
            Ok(expr)
        }
    }

    /// Parse an infix expression with precedence climbing.
    fn parse_infix_expr(&mut self, min_prec: u8) -> ParseResult<Expr> {
        let lhs = self.parse_prefix_expr()?;
        self.continue_infix_expr(lhs, min_prec)
    }

    /// Continue parsing an infix expression from a pre-parsed LHS.
    pub(crate) fn continue_infix_expr(&mut self, mut lhs: Expr, min_prec: u8) -> ParseResult<Expr> {
        while let Some(tok) = self.current() {
            // Track whether the operator was already consumed (for backtick case)
            let mut op_consumed = false;

            let (op, prec, assoc) = match &tok.node.kind {
                TokenKind::Operator(sym) => {
                    let (prec, assoc) = self.get_operator_info(sym.as_str());
                    if prec < min_prec {
                        break;
                    }
                    (Ident::new(*sym), prec, assoc)
                }
                // Handle * (Star token is lexed separately for kind syntax)
                TokenKind::Star => {
                    let (prec, assoc) = self.get_operator_info("*");
                    if prec < min_prec {
                        break;
                    }
                    (Ident::from_str("*"), prec, assoc)
                }
                // Handle - (Minus token is lexed separately for prefix negation)
                TokenKind::Minus => {
                    let (prec, assoc) = self.get_operator_info("-");
                    if prec < min_prec {
                        break;
                    }
                    (Ident::from_str("-"), prec, assoc)
                }
                // Handle % (Percent token is lexed separately)
                TokenKind::Percent => {
                    let (prec, assoc) = self.get_operator_info("%");
                    if prec < min_prec {
                        break;
                    }
                    (Ident::from_str("%"), prec, assoc)
                }
                TokenKind::Backtick => {
                    // Infix function application: `x `mod` y` or `x `E.catch` y`.
                    // The function's fixity: the module's declaration, else
                    // base's (`div`/`mod` are `infixl 7`), else `infixl 9`.
                    // Always 9, `10 ^ 20 `mod` 7` parsed as `10 ^ (20 `mod`
                    // 7)`. Decided BEFORE consuming any tokens, so a too-low
                    // precedence does not strand the operator and its operand.
                    let (bt_prec, bt_assoc) = self.backtick_operator_info();
                    if bt_prec < min_prec {
                        break;
                    }
                    self.advance(); // `
                    let Some(func_tok) = self.current() else {
                        return Err(ParseError::UnexpectedEof {
                            expected: "identifier".to_string(),
                        });
                    };
                    let func = match &func_tok.node.kind {
                        TokenKind::Ident(sym) => Ident::new(*sym),
                        TokenKind::ConId(sym) => Ident::new(*sym),
                        TokenKind::QualIdent(qual, name) => {
                            // Create qualified name like "E.catch"
                            let full_name = format!("{}.{}", qual.as_str(), name.as_str());
                            Ident::from_str(&full_name)
                        }
                        _ => {
                            return Err(ParseError::Unexpected {
                                found: func_tok.node.kind.description().to_string(),
                                expected: "identifier".to_string(),
                                span: func_tok.span,
                            });
                        }
                    };
                    self.advance();
                    self.expect(&TokenKind::Backtick)?;
                    op_consumed = true; // Already consumed the entire `func` operator
                    (func, bt_prec, bt_assoc)
                }
                // Handle . (Dot token for function composition)
                TokenKind::Dot => {
                    let (prec, assoc) = self.get_operator_info(".");
                    if prec < min_prec {
                        break;
                    }
                    (Ident::from_str("."), prec, assoc)
                }
                // Handle constructor operators like : and :|
                TokenKind::ConOperator(sym) => {
                    let (prec, assoc) = self.get_operator_info(sym.as_str());
                    if prec < min_prec {
                        break;
                    }
                    (Ident::new(*sym), prec, assoc)
                }
                // Handle qualified operators like Seq.|> or M.\\
                TokenKind::QualOperator(qual, sym) => {
                    let (prec, assoc) = self.qualified_operator_info(qual.as_str(), sym.as_str());
                    if prec < min_prec {
                        break;
                    }
                    let full_name = format!("{}.{}", qual.as_str(), sym.as_str());
                    (Ident::from_str(&full_name), prec, assoc)
                }
                // Handle qualified constructor operators like Seq.:> in expressions
                TokenKind::QualConOperator(qual, sym) => {
                    let (prec, assoc) = self.qualified_operator_info(qual.as_str(), sym.as_str());
                    if prec < min_prec {
                        break;
                    }
                    let full_name = format!("{}.{}", qual.as_str(), sym.as_str());
                    (Ident::from_str(&full_name), prec, assoc)
                }
                // Single-char tokens that can also appear as binary operators.
                // The lexer emits them as standalone tokens because they have
                // other meanings (bang patterns, implicit params, magic hash).
                // In infix position they are operators.
                TokenKind::Bang => {
                    let (prec, assoc) = self.get_operator_info("!");
                    if prec < min_prec {
                        break;
                    }
                    (Ident::from_str("!"), prec, assoc)
                }
                TokenKind::Question => {
                    let (prec, assoc) = self.get_operator_info("?");
                    if prec < min_prec {
                        break;
                    }
                    (Ident::from_str("?"), prec, assoc)
                }
                TokenKind::Hash => {
                    let (prec, assoc) = self.get_operator_info("#");
                    if prec < min_prec {
                        break;
                    }
                    (Ident::from_str("#"), prec, assoc)
                }
                _ => break,
            };

            if prec < min_prec {
                break;
            }

            let _op_span = self.current_span();
            if !op_consumed {
                self.advance();
            }

            let next_min_prec = match assoc {
                Assoc::Left => prec + 1,
                Assoc::Right => prec,
                Assoc::None => prec + 1,
            };

            let rhs = self.parse_infix_expr(next_min_prec)?;
            let span = lhs.span().merge(rhs.span());
            lhs = Expr::Infix(Box::new(lhs), op, Box::new(rhs), span);
        }

        Ok(lhs)
    }

    /// Parse a prefix expression (negation, etc.).
    fn parse_prefix_expr(&mut self) -> ParseResult<Expr> {
        // This is the knot every nested expression form recurses through
        // (paren exprs re-enter here without passing parse_expr), so the
        // depth guard lives here as well
        self.enter_recursion()?;
        let result = self.parse_prefix_expr_guarded();
        self.exit_recursion();
        result
    }

    fn parse_prefix_expr_guarded(&mut self) -> ParseResult<Expr> {
        // A cost-centre annotation on an expression, `{-# SCC "f" #-} do …`
        // (base64-bytestring), says nothing to bhc.
        while let Some(TokenKind::Pragma(content)) = self.current_kind() {
            let word = content
                .trim_start_matches("{-#")
                .split_whitespace()
                .next()
                .unwrap_or("");
            if !matches!(
                word.to_ascii_uppercase().as_str(),
                "SCC" | "CORE" | "GENERATED"
            ) {
                break;
            }
            self.advance();
        }
        if let Some(tok) = self.current() {
            // Handle prefix negation - lexer produces TokenKind::Minus for standalone `-`
            let is_minus = matches!(&tok.node.kind, TokenKind::Minus)
                || matches!(&tok.node.kind, TokenKind::Operator(s) if s.as_str() == "-");
            if is_minus {
                let start = tok.span;
                self.advance();
                // Negation has precedence 6 (Haskell 2010 §3.4): its operand
                // takes the operators that bind tighter, so `-7 \`mod\` 3` is
                // `-(7 \`mod\` 3)` and `-2 ^ 2` is `-4`. Parsing only a term
                // gave `(-7) \`mod\` 3`.
                let expr = self.parse_infix_expr(7)?;
                let span = start.to(expr.span());
                return Ok(Expr::Neg(Box::new(expr), span));
            }

            // Arrow notation: `proc pat -> cmd` (Readers.ODT.StyleReader).
            // `proc` lexes as an ordinary identifier, so probe speculatively:
            // only a pattern followed by `->` commits. Desugared permissively
            // to `arr (\pat -> cmd)` — `arr`'s builtin scheme has a free result
            // var, so it unifies with the declared arrow type, and `-<` inside
            // the command is an ordinary permissive infix operator.
            if matches!(&tok.node.kind, TokenKind::Ident(s) if s.as_str() == "proc") {
                let start = tok.span;
                let save_pos = self.pos;
                self.advance();
                if let Ok(pat) = self.parse_atom_pattern() {
                    if self.eat(&TokenKind::Arrow) {
                        let body = self.parse_expr()?;
                        let span = start.to(body.span());
                        let lam = Expr::Lam(vec![pat], Box::new(body), span);
                        let arr = Expr::Var(Ident::from_str("arr"), start);
                        return Ok(Expr::App(Box::new(arr), Box::new(lam), span));
                    }
                }
                self.pos = save_pos;
            }
        }

        // Template Haskell expression splice: `$(embedFile "f")`. A `$` in
        // PREFIX position (nothing to its left) followed by `(` can only be a
        // splice — infix `f $ (x)` consumes the `$` in continue_infix_expr
        // instead. Typed permissively as `$splice inner` (the builtin's
        // placeholder scheme gives every splice a fresh result type).
        let is_splice = matches!(
            self.current_kind(),
            Some(TokenKind::Operator(s)) if s.as_str() == "$"
        ) && self.pos + 1 < self.tokens.len()
            && matches!(self.tokens[self.pos + 1].node.kind, TokenKind::LParen);
        if is_splice {
            let start = self.current_span();
            self.advance(); // `$`
            self.advance(); // `(`
            let inner = self.parse_expr()?;
            let end = self.expect(&TokenKind::RParen)?;
            let span = start.to(end.span);
            let splice = Expr::Var(Ident::from_str("$splice"), start);
            return Ok(Expr::App(Box::new(splice), Box::new(inner), span));
        }

        self.parse_app_expr()
    }

    /// Parse an application expression.
    fn parse_app_expr(&mut self) -> ParseResult<Expr> {
        let mut expr = self.parse_postfix_atom_expr()?;

        loop {
            // Check for type application: `expr @Type`
            if self.check(&TokenKind::At) {
                self.advance(); // consume @
                let ty = self.parse_atype()?;
                let span = expr.span().to(ty.span());
                expr = Expr::TypeApp(Box::new(expr), ty, span);
                continue;
            }

            // Check if this looks like an argument
            if let Some(tok) = self.current() {
                if self.is_atom_start(&tok.node.kind) {
                    let arg = self.parse_postfix_atom_expr()?;
                    let span = expr.span().to(arg.span());
                    expr = Expr::App(Box::new(expr), Box::new(arg), span);
                    continue;
                }
            }

            break;
        }

        Ok(expr)
    }

    /// Parse an atom followed by any postfix record updates.
    ///
    /// Record update binds tighter than application (H2010 grammar:
    /// `aexp -> aexp { fbind ... }`), so `f x r{ a = v }` must parse as
    /// `f x (r{ a = v })` — the braces attach to the argument atom, never
    /// to the accumulated application.
    fn parse_postfix_atom_expr(&mut self) -> ParseResult<Expr> {
        let mut expr = self.parse_atom_expr()?;
        while self.check(&TokenKind::LBrace) && !matches!(expr, Expr::Con(_, _)) {
            let start = expr.span();
            expr = self.parse_record_update(expr, start)?;
        }
        Ok(expr)
    }

    /// Check if a token can start an atom expression.
    fn is_atom_start(&self, kind: &TokenKind) -> bool {
        matches!(
            kind,
            TokenKind::Ident(_)
                | TokenKind::QualIdent(_, _)
                | TokenKind::ConId(_)
                | TokenKind::QualConId(_, _)
                | TokenKind::IntLit(_)
                | TokenKind::FloatLit(_)
                | TokenKind::CharLit(_)
                | TokenKind::StringLit(_)
                | TokenKind::LParen
                | TokenKind::LParenHash
                | TokenKind::LBracketPipe
                | TokenKind::LBracket
                | TokenKind::Backslash
                | TokenKind::Let
                | TokenKind::If
                | TokenKind::Case
                | TokenKind::Do
                | TokenKind::Underscore // For holes/wildcards in patterns that are parsed as expressions first
                | TokenKind::Tick // TH value-name quote `'foo`
                | TokenKind::DoubleTick // TH type-name quote `''T`
        )
    }

    /// Parse an atomic expression.
    fn parse_atom_expr(&mut self) -> ParseResult<Expr> {
        let tok = self.current().ok_or(ParseError::UnexpectedEof {
            expected: "expression".to_string(),
        })?;

        match &tok.node.kind.clone() {
            TokenKind::Ident(sym)
                if sym.as_str() == "lazy"
                    && self.pos + 1 < self.tokens.len()
                    && self.tokens[self.pos + 1].node.kind == TokenKind::LBrace =>
            {
                self.parse_lazy_expr()
            }
            TokenKind::Ident(sym) => {
                let ident = Ident::new(*sym);
                let span = tok.span;
                self.advance();
                Ok(Expr::Var(ident, span))
            }

            TokenKind::QualIdent(qualifier, name) => {
                let module_name = ModuleName {
                    parts: vec![*qualifier],
                    span: tok.span,
                };
                let ident = Ident::new(*name);
                let span = tok.span;
                self.advance();
                Ok(Expr::QualVar(module_name, ident, span))
            }

            TokenKind::ConId(sym) => {
                let ident = Ident::new(*sym);
                let span = tok.span;
                self.advance();

                // Check for record construction: Con { field = value }
                if self.check(&TokenKind::LBrace) {
                    return self.parse_record_con(ident, span);
                }

                Ok(Expr::Con(ident, span))
            }

            TokenKind::QualConId(qualifier, name) => {
                let module_name = ModuleName {
                    parts: vec![*qualifier],
                    span: tok.span,
                };
                let ident = Ident::new(*name);
                let span = tok.span;
                self.advance();

                // Check for record construction: M.Con { field = value }
                if self.check(&TokenKind::LBrace) {
                    return self.parse_qual_record_con(module_name, ident, span);
                }

                Ok(Expr::QualCon(module_name, ident, span))
            }

            TokenKind::IntLit(ref lit) => {
                let span = tok.span;
                let value = self.parse_int_literal(&lit.text, span)?;
                self.advance();
                Ok(Expr::Lit(Lit::Int(value), span))
            }

            TokenKind::FloatLit(ref lit) => {
                let span = tok.span;
                let value = self.parse_float_literal(&lit.text, span)?;
                self.advance();
                Ok(Expr::Lit(Lit::Float(value), span))
            }

            TokenKind::CharLit(c) => {
                let span = tok.span;
                let c = *c;
                self.advance();
                Ok(Expr::Lit(Lit::Char(c), span))
            }

            TokenKind::StringLit(s) => {
                let span = tok.span;
                let s = s.clone();
                self.advance();
                Ok(Expr::Lit(Lit::String(s), span))
            }

            // Template Haskell name quotes: `'foo` / `''T`. The declaration-splice
            // deriver only needs the quoted name, so parse them transparently as
            // the underlying `Var`/`Con` (the marker was emitted by the lexer).
            TokenKind::Tick | TokenKind::DoubleTick => {
                self.advance();
                self.parse_atom_expr()
            }

            TokenKind::LParen => self.parse_paren_expr(),
            // An unboxed tuple `(# a, b #)`, built as a boxed tuple (#36).
            TokenKind::LParenHash => {
                let start = self.current_span();
                self.advance();
                // An unboxed sum alternative, `(# | x #)` or `(# x | #)`.
                let before = self.eat_sum_pipes();
                if before > 0 || {
                    let saved = (self.pos, self.phantom_rbraces);
                    let is_sum = !self.check(&TokenKind::HashRParen)
                        && self.parse_expr().is_ok()
                        && self.check(&TokenKind::Pipe);
                    (self.pos, self.phantom_rbraces) = saved;
                    is_sum
                } {
                    let e = self.parse_expr()?;
                    let after = self.eat_sum_pipes();
                    let end = self.expect(&TokenKind::HashRParen)?;
                    let span = start.to(end.span);
                    return Ok(crate::unboxed_sum::expr(
                        before,
                        before + 1 + after,
                        e,
                        span,
                    ));
                }
                let mut exprs = Vec::new();
                if !self.check(&TokenKind::HashRParen) {
                    exprs.push(self.parse_expr()?);
                    while self.eat(&TokenKind::Comma) {
                        exprs.push(self.parse_expr()?);
                    }
                }
                let end = self.expect(&TokenKind::HashRParen)?;
                let span = start.to(end.span);
                match exprs.len() {
                    0 => Ok(Expr::Con(Ident::from_str("()"), span)),
                    1 => Ok(Expr::Paren(Box::new(exprs.pop().expect("one")), span)),
                    _ => Ok(Expr::Tuple(exprs, span)),
                }
            }

            TokenKind::LBracket => self.parse_list_expr(),

            // A Template Haskell quote (`[| e |]`, a `Lift` instance's body):
            // bhc runs no Template Haskell, so the quote is skipped and stands
            // for a value that fails if it is ever used.
            TokenKind::LBracketPipe => {
                let start = self.current_span();
                self.advance();
                let mut depth = 1usize;
                while let Some(kind) = self.current_kind() {
                    match kind {
                        TokenKind::LBracketPipe => depth += 1,
                        TokenKind::PipeRBracket => {
                            depth -= 1;
                            if depth == 0 {
                                break;
                            }
                        }
                        _ => {}
                    }
                    self.advance();
                }
                let end = self.expect(&TokenKind::PipeRBracket)?;
                let span = start.to(end.span);
                Ok(Expr::App(
                    Box::new(Expr::Var(Ident::from_str("error"), span)),
                    Box::new(Expr::Lit(
                        Lit::String("Template Haskell quotes are not supported by bhc".to_string()),
                        span,
                    )),
                    span,
                ))
            }

            TokenKind::Backslash => self.parse_lambda(),

            TokenKind::Let => self.parse_let_expr(),

            TokenKind::If => self.parse_if_expr(),

            TokenKind::Case => self.parse_case_expr(),

            TokenKind::Do => self.parse_do_expr(),

            TokenKind::Underscore => {
                // Wildcard/hole - used in patterns that are parsed as expressions first
                let span = tok.span;
                self.advance();
                Ok(Expr::Wildcard(span))
            }

            _ => Err(ParseError::Unexpected {
                found: tok.node.kind.description().to_string(),
                expected: "expression".to_string(),
                span: tok.span,
            }),
        }
    }

    /// Parse an integer literal.
    pub(crate) fn parse_int_literal(&self, s: &str, span: Span) -> ParseResult<i128> {
        let s = s.replace('_', "");
        let value = if s.starts_with("0x") || s.starts_with("0X") {
            i128::from_str_radix(&s[2..], 16)
        } else if s.starts_with("0o") || s.starts_with("0O") {
            i128::from_str_radix(&s[2..], 8)
        } else if s.starts_with("0b") || s.starts_with("0B") {
            i128::from_str_radix(&s[2..], 2)
        } else {
            s.parse()
        };

        value.map_err(|e| ParseError::InvalidLiteral {
            message: e.to_string(),
            span,
        })
    }

    /// Parse a float literal.
    pub(crate) fn parse_float_literal(&self, s: &str, span: Span) -> ParseResult<f64> {
        let s = s.replace('_', "");
        s.parse()
            .map_err(|e: std::num::ParseFloatError| ParseError::InvalidLiteral {
                message: e.to_string(),
                span,
            })
    }

    /// The fixity of the backtick operator starting at the current token
    /// (a `` ` ``): by the function's bare name (`E.div` is `div`).
    pub(crate) fn backtick_operator_info(&self) -> (u8, Assoc) {
        let name = match self.tokens.get(self.pos + 1).map(|t| &t.node.kind) {
            Some(TokenKind::Ident(sym) | TokenKind::ConId(sym)) => sym.as_str().to_string(),
            Some(TokenKind::QualIdent(qual, name) | TokenKind::QualConId(qual, name)) => {
                format!("{}.{}", qual.as_str(), name.as_str())
            }
            _ => return (9, Assoc::Left),
        };
        self.backtick_info(&name)
    }

    /// The fixity of `name`, possibly qualified, written in backticks.
    fn backtick_info(&self, name: &str) -> (u8, Assoc) {
        let bare = unqualified(name);
        if bare == name {
            if let Some(&fixity) = self.declared_fixities.get(name) {
                return fixity;
            }
        }
        if let Some(&fixity) = self.imported_fixities.get(name) {
            return fixity;
        }
        // `Main.op`, or a qualifier whose module is not known.
        if let Some(&fixity) = self.declared_fixities.get(bare) {
            return fixity;
        }
        default_operator_info(&format!("`{bare}`"))
    }

    /// The fixity of the operator `qualifier.op`.
    pub(crate) fn qualified_operator_info(&self, qualifier: &str, op: &str) -> (u8, Assoc) {
        self.imported_fixities
            .get(&format!("{qualifier}.{op}"))
            .copied()
            .unwrap_or_else(|| self.get_operator_info(op))
    }

    /// Get operator precedence and associativity.
    pub(crate) fn get_operator_info(&self, op: &str) -> (u8, Assoc) {
        // The module's own declarations, then the imported ones, then the
        // table of the operators bhc provides itself.
        self.declared_fixities
            .get(op)
            .or_else(|| self.imported_fixities.get(op))
            .copied()
            .unwrap_or_else(|| default_operator_info(op))
    }
    /// The position of a left section's operator: the token just before
    /// the `)` closing the parenthesis being parsed (the current token is
    /// its first content), when that is an operator with an operand before
    /// it and no top-level comma (a tuple) comes first. Only for an operand
    /// of more than one token; `(x +)` is parsed below.
    fn left_section_operator_pos(&self) -> Option<usize> {
        let mut depth = 0usize;
        let mut i = self.pos;
        while i < self.tokens.len() {
            match &self.tokens[i].node.kind {
                TokenKind::LParen
                | TokenKind::LBracket
                | TokenKind::LBracketPipe
                | TokenKind::TickLBracket
                | TokenKind::LBrace
                | TokenKind::VirtualLBrace => depth += 1,
                TokenKind::RParen
                | TokenKind::RBracket
                | TokenKind::PipeRBracket
                | TokenKind::RBrace
                | TokenKind::VirtualRBrace => {
                    if depth == 0 {
                        if !matches!(self.tokens[i].node.kind, TokenKind::RParen) {
                            return None;
                        }
                        let op = i.checked_sub(1)?;
                        // At least two operand tokens, the last not itself an
                        // operator or a backtick (`(x `op`)` is handled below).
                        if op < self.pos + 2 {
                            return None;
                        }
                        section_operator_ident(&self.tokens[op].node.kind)?;
                        let before = &self.tokens[op - 1].node.kind;
                        if section_operator_ident(before).is_some()
                            || matches!(before, TokenKind::Backtick)
                        {
                            return None;
                        }
                        return Some(op);
                    }
                    depth -= 1;
                }
                TokenKind::Comma | TokenKind::VirtualSemi if depth == 0 => return None,
                _ => {}
            }
            i += 1;
        }
        None
    }

    /// Parse a parenthesized expression, tuple, or operator section.
    fn parse_paren_expr(&mut self) -> ParseResult<Expr> {
        let start = self.current_span();
        self.expect(&TokenKind::LParen)?;

        if self.eat(&TokenKind::RParen) {
            // Unit: ()
            let span = start.to(self.tokens[self.pos - 1].span);
            return Ok(Expr::Con(Ident::from_str("()"), span));
        }

        // TupleSections: (,x) or (,x,y) or (,,) etc.
        // Detect leading hole: `(` followed by `,`
        if self.check(&TokenKind::Comma) {
            return self.parse_tuple_section(start, vec![None]);
        }

        // Check for operator section starting with operator: `(+)` or `(+ x)` or `(.)` or `(:)`
        // Note: `-` is NOT included here because `(-5)` should be negative 5, not a section.
        // Only `(-)` (minus followed immediately by rparen) should be a section.
        // We handle that case below.
        if matches!(
            self.current_kind(),
            Some(TokenKind::Operator(_))
                | Some(TokenKind::Star)
                | Some(TokenKind::Percent)
                | Some(TokenKind::Dot)
                | Some(TokenKind::ConOperator(_))
                | Some(TokenKind::QualOperator(_, _))
                | Some(TokenKind::QualConOperator(_, _))
        ) {
            return self.parse_operator_section(start);
        }

        // Special case for `-`: only `(-)` is a section, otherwise it's negation
        if matches!(self.current_kind(), Some(TokenKind::Minus)) {
            // Peek at the next token to see if it's immediately followed by `)`
            if self.pos + 1 < self.tokens.len()
                && matches!(self.tokens[self.pos + 1].node.kind, TokenKind::RParen)
            {
                // `(-)` is the subtraction operator as a function
                return self.parse_operator_section(start);
            }
            // Otherwise, fall through to parse as prefix negation
        }

        // Special case for `!`: a bare `!` lexes as Bang (the strictness
        // marker), but after `(` in EXPRESSION context it can only be the
        // indexing/attribute operator — either `(!)` as a function
        // (Writers.HTML's `foldl' (!) h`) or a right section
        // (`map (! A.class_ "fragment") items`).
        if matches!(self.current_kind(), Some(TokenKind::Bang)) {
            return self.parse_operator_section(start);
        }

        // Check for backtick right section: (`op` x) means \y -> y `op` x
        if self.check(&TokenKind::Backtick) {
            self.advance(); // consume opening backtick
            let Some(func_tok) = self.current() else {
                return Err(ParseError::UnexpectedEof {
                    expected: "identifier".to_string(),
                });
            };
            let func = match &func_tok.node.kind {
                TokenKind::Ident(sym) => Ident::new(*sym),
                TokenKind::ConId(sym) => Ident::new(*sym),
                TokenKind::QualIdent(qual, name) => {
                    let full_name = format!("{}.{}", qual.as_str(), name.as_str());
                    Ident::from_str(&full_name)
                }
                _ => {
                    return Err(ParseError::Unexpected {
                        found: func_tok.node.kind.description().to_string(),
                        expected: "identifier".to_string(),
                        span: func_tok.span,
                    });
                }
            };
            self.advance();
            self.expect(&TokenKind::Backtick)?; // closing backtick

            // Parse the RHS of the section
            let rhs = self.parse_app_expr()?;

            let end = self.expect(&TokenKind::RParen)?;
            let span = start.to(end.span);

            // (`op` x) desugars to (\y -> y `op` x)
            let y = Ident::from_str("$section_arg");
            let y_pat = Pat::Var(y, implicit_arg_span(span, 0));
            let y_expr = Expr::Var(y, implicit_arg_span(span, 0));
            let body = Expr::Infix(
                Box::new(y_expr),
                func,
                Box::new(rhs),
                section_body_span(span),
            );
            return Ok(Expr::Lam(vec![y_pat], Box::new(body), span));
        }

        // A left section of a whole infix expression, `(length v - 1 -)`
        // (vector's `findIndexR`): the operator just before this paren's
        // `)`. The expression in front is parsed with that operator standing
        // in for the `)`, so the infix parser stops there.
        if let Some(op_pos) = self.left_section_operator_pos() {
            let op = section_operator_ident(&self.tokens[op_pos].node.kind)
                .expect("checked by left_section_operator_pos");
            let saved = std::mem::replace(&mut self.tokens[op_pos].node.kind, TokenKind::RParen);
            let operand = self.parse_expr();
            let at_op = self.pos == op_pos;
            self.tokens[op_pos].node.kind = saved;
            let operand = operand?;
            if at_op {
                self.advance(); // the operator
                let end = self.expect(&TokenKind::RParen)?;
                let span = start.to(end.span);
                let y = Ident::from_str("$section_arg");
                let body = Expr::Infix(
                    Box::new(operand),
                    op,
                    Box::new(Expr::Var(y, implicit_arg_span(span, 0))),
                    section_body_span(span),
                );
                return Ok(Expr::Lam(
                    vec![Pat::Var(y, implicit_arg_span(span, 0))],
                    Box::new(body),
                    span,
                ));
            }
            return Err(ParseError::Unexpected {
                found: self
                    .current_kind()
                    .map_or("end of input".to_string(), |k| k.description().to_string()),
                expected: "operator section".to_string(),
                span: self.current_span(),
            });
        }

        // For left sections like `(1 +)`, we need to parse without consuming operators
        // Parse prefix expression first (handles negation like `(-5)`)
        let first = self.parse_prefix_expr()?;

        // Check for left operator section: `(x +)` or infix expression in parens
        let op_ident = match self.current_kind().cloned() {
            Some(TokenKind::Operator(sym)) => Some(Ident::new(sym)),
            Some(TokenKind::Star) => Some(Ident::from_str("*")),
            Some(TokenKind::Minus) => Some(Ident::from_str("-")),
            Some(TokenKind::Percent) => Some(Ident::from_str("%")),
            Some(TokenKind::Dot) => Some(Ident::from_str(".")),
            // `!` in infix position inside parens — `(H.ol ! A.start x $ ..)`
            // (Writers.HTML). The lexer emits it as Bang, not Operator.
            Some(TokenKind::Bang) => Some(Ident::from_str("!")),
            Some(TokenKind::ConOperator(sym)) => Some(Ident::new(sym)),
            Some(TokenKind::QualOperator(qual, sym)) => {
                let full_name = format!("{}.{}", qual.as_str(), sym.as_str());
                Some(Ident::from_str(&full_name))
            }
            Some(TokenKind::QualConOperator(qual, sym)) => {
                let full_name = format!("{}.{}", qual.as_str(), sym.as_str());
                Some(Ident::from_str(&full_name))
            }
            _ => None,
        };

        if let Some(op) = op_ident {
            self.advance();

            if self.eat(&TokenKind::RParen) {
                // Left section: `(x +)` desugars to `(\y -> x + y)`
                let span = start.to(self.tokens[self.pos - 1].span);
                let y = Ident::from_str("$section_arg");
                let y_pat = Pat::Var(y, implicit_arg_span(span, 0));
                let y_expr = Expr::Var(y, implicit_arg_span(span, 0));
                let body = Expr::Infix(
                    Box::new(first),
                    op,
                    Box::new(y_expr),
                    section_body_span(span),
                );
                return Ok(Expr::Lam(vec![y_pat], Box::new(body), span));
            }

            // Otherwise, this is an infix expression - could be in parens or part of a tuple
            // Use proper precedence for the consumed operator so that lower-precedence
            // operators don't get absorbed into the RHS.
            let (op_prec, op_assoc) = match unqualified(op.name.as_str()) {
                bare if bare == op.name.as_str() => self.get_operator_info(bare),
                bare => {
                    let qualifier = &op.name.as_str()[..op.name.as_str().len() - bare.len() - 1];
                    self.qualified_operator_info(qualifier, bare)
                }
            };
            let next_min_prec = match op_assoc {
                Assoc::Left => op_prec + 1,
                Assoc::Right => op_prec,
                Assoc::None => op_prec + 1,
            };
            let rhs = self.parse_infix_expr(next_min_prec)?;
            let infix_span = first.span().merge(rhs.span());
            let first_infix = Expr::Infix(Box::new(first), op, Box::new(rhs), infix_span);
            // Continue parsing any remaining infix operators (e.g., `1 % 3 + 1 % 6`)
            let infix_expr = self.continue_infix_expr(first_infix, 0)?;

            // Check for type annotation: (expr $ expr :: Type)
            let infix_expr = if self.check(&TokenKind::DoubleColon) {
                self.parse_type_annotation(infix_expr)?
            } else {
                infix_expr
            };

            // Check if this is a tuple: (a .|. b, c, ...) or a section
            // `(p </> fp,)` (pandoc's PandocMonad, #36)
            if self.eat(&TokenKind::Comma) {
                return self.parse_tuple_rest(start, infix_expr);
            }

            let end = self.expect(&TokenKind::RParen)?;
            let span = start.to(end.span);
            return Ok(Expr::Paren(Box::new(infix_expr), span));
        }

        // Check for backtick infix: (x `elem` xs) or left section: (x `op`)
        if self.check(&TokenKind::Backtick) {
            // Parse the backtick infix expression
            self.advance(); // consume first backtick
            let Some(func_tok) = self.current() else {
                return Err(ParseError::UnexpectedEof {
                    expected: "identifier".to_string(),
                });
            };
            let func = match &func_tok.node.kind {
                TokenKind::Ident(sym) => Ident::new(*sym),
                TokenKind::ConId(sym) => Ident::new(*sym),
                TokenKind::QualIdent(qual, name) => {
                    let full_name = format!("{}.{}", qual.as_str(), name.as_str());
                    Ident::from_str(&full_name)
                }
                _ => {
                    return Err(ParseError::Unexpected {
                        found: func_tok.node.kind.description().to_string(),
                        expected: "identifier".to_string(),
                        span: func_tok.span,
                    });
                }
            };
            self.advance();
            self.expect(&TokenKind::Backtick)?; // closing backtick

            // Check for left section: (x `op`) means \y -> x `op` y
            if self.eat(&TokenKind::RParen) {
                let span = start.to(self.tokens[self.pos - 1].span);
                let y = Ident::from_str("$section_arg");
                let y_pat = Pat::Var(y, implicit_arg_span(span, 0));
                let y_expr = Expr::Var(y, implicit_arg_span(span, 0));
                let body = Expr::Infix(
                    Box::new(first),
                    func,
                    Box::new(y_expr),
                    section_body_span(span),
                );
                return Ok(Expr::Lam(vec![y_pat], Box::new(body), span));
            }

            // Parse RHS for full infix expression with proper precedence
            let (bt_prec, bt_assoc) = self.backtick_info(func.name.as_str());
            let bt_next_min = match bt_assoc {
                Assoc::Left => bt_prec + 1,
                Assoc::Right => bt_prec,
                Assoc::None => bt_prec + 1,
            };
            let rhs = self.parse_infix_expr(bt_next_min)?;
            let infix_span = first.span().merge(rhs.span());
            let first_infix = Expr::Infix(Box::new(first), func, Box::new(rhs), infix_span);
            let infix_expr = self.continue_infix_expr(first_infix, 0)?;

            // Check for type annotation: (expr `op` expr :: Type)
            let infix_expr = if self.check(&TokenKind::DoubleColon) {
                self.parse_type_annotation(infix_expr)?
            } else {
                infix_expr
            };

            // Check for tuple
            if self.eat(&TokenKind::Comma) {
                let mut exprs = vec![infix_expr];
                loop {
                    exprs.push(self.parse_expr()?);
                    if !self.eat(&TokenKind::Comma) {
                        break;
                    }
                }
                let end = self.expect(&TokenKind::RParen)?;
                let span = start.to(end.span);
                return Ok(Expr::Tuple(exprs, span));
            }

            let end = self.expect(&TokenKind::RParen)?;
            let span = start.to(end.span);
            return Ok(Expr::Paren(Box::new(infix_expr), span));
        }

        // Check for type annotation: (expr :: Type)
        if self.check(&TokenKind::DoubleColon) {
            let annotated = self.parse_type_annotation(first)?;
            // Check for tuple with type annotation: (expr :: Type, ...)
            if self.eat(&TokenKind::Comma) {
                return self.parse_tuple_rest(start, annotated);
            }
            let end = self.expect(&TokenKind::RParen)?;
            let span = start.to(end.span);
            return Ok(Expr::Paren(Box::new(annotated), span));
        }

        if self.eat(&TokenKind::Comma) {
            self.parse_tuple_rest(start, first)
        } else {
            // Parenthesized expression
            let end = self.expect(&TokenKind::RParen)?;
            let span = start.to(end.span);
            Ok(Expr::Paren(Box::new(first), span))
        }
    }

    /// The rest of a tuple after its first element and comma: a plain tuple,
    /// or a tuple section when an element is missing (`(x,)`, `(x,,z)`).
    fn parse_tuple_rest(&mut self, start: Span, first: Expr) -> ParseResult<Expr> {
        // If the next token is `,` or `)`, there's a hole after the comma.
        if self.check(&TokenKind::Comma) || self.check(&TokenKind::RParen) {
            return self.parse_tuple_section(start, vec![Some(first), None]);
        }
        let mut exprs = vec![first];
        loop {
            exprs.push(self.parse_expr()?);
            if !self.eat(&TokenKind::Comma) {
                break;
            }
            // A hole after a comma in the middle of the tuple
            if self.check(&TokenKind::Comma) || self.check(&TokenKind::RParen) {
                let mut elements: Vec<Option<Expr>> = exprs.into_iter().map(Some).collect();
                elements.push(None);
                return self.parse_tuple_section(start, elements);
            }
        }
        let end = self.expect(&TokenKind::RParen)?;
        let span = start.to(end.span);
        Ok(Expr::Tuple(exprs, span))
    }

    /// Parse a tuple section (TupleSections extension).
    ///
    /// Called when a hole (missing expression) has been detected in a tuple.
    /// `elements` contains the already-parsed elements (Some = present, None = hole).
    /// Continues parsing remaining elements from the current position.
    ///
    /// Desugars `(,x)` to `\a -> (a, x)`, `(x,,z)` to `\b -> (x, b, z)`, etc.
    fn parse_tuple_section(
        &mut self,
        start: Span,
        mut elements: Vec<Option<Expr>>,
    ) -> ParseResult<Expr> {
        // Continue parsing remaining elements
        loop {
            if self.eat(&TokenKind::RParen) {
                break;
            }
            if self.eat(&TokenKind::Comma) {
                // Check if next is comma or rparen → hole
                if self.check(&TokenKind::Comma) || self.check(&TokenKind::RParen) {
                    elements.push(None);
                } else {
                    elements.push(Some(self.parse_expr()?));
                }
            } else {
                // Should not happen — we expect commas between elements
                elements.push(Some(self.parse_expr()?));
                if !self.eat(&TokenKind::Comma) {
                    self.expect(&TokenKind::RParen)?;
                    break;
                }
                // After comma, check for hole
                if self.check(&TokenKind::Comma) || self.check(&TokenKind::RParen) {
                    elements.push(None);
                }
            }
        }

        let span = start.to(self.tokens[self.pos.saturating_sub(1)].span);

        // Generate fresh parameter names for holes
        let mut params = Vec::new();
        let mut tuple_exprs = Vec::new();
        let mut hole_idx = 0;

        for elem in elements {
            match elem {
                Some(expr) => tuple_exprs.push(expr),
                None => {
                    let name = Ident::from_str(&format!("$tsec_{}", hole_idx));
                    hole_idx += 1;
                    let at = implicit_arg_span(span, params.len() as u32);
                    params.push(Pat::Var(name, at));
                    tuple_exprs.push(Expr::Var(name, at));
                }
            }
        }

        let tuple = Expr::Tuple(tuple_exprs, span);

        if params.is_empty() {
            // No holes — shouldn't happen but return the tuple
            Ok(tuple)
        } else {
            Ok(Expr::Lam(params, Box::new(tuple), span))
        }
    }

    /// Parse a list expression.
    fn parse_list_expr(&mut self) -> ParseResult<Expr> {
        let start = self.current_span();
        self.expect(&TokenKind::LBracket)?;

        if self.eat(&TokenKind::RBracket) {
            // Empty list
            let span = start.to(self.tokens[self.pos - 1].span);
            return Ok(Expr::List(vec![], span));
        }

        let first = self.parse_expr()?;

        // Check for list comprehension: [x | ...]
        if self.eat(&TokenKind::Pipe) {
            let stmts = self.parse_list_comp_stmts()?;
            let end = self.expect(&TokenKind::RBracket)?;
            let span = start.to(end.span);
            return Ok(Expr::ListComp(Box::new(first), stmts, span));
        }

        // Check for arithmetic sequence: [1..] or [1..10] or [1,2..]
        if self.eat(&TokenKind::DotDot) {
            if self.eat(&TokenKind::RBracket) {
                // [from..]
                let span = start.to(self.tokens[self.pos - 1].span);
                return Ok(Expr::ArithSeq(ArithSeq::From(Box::new(first)), span));
            }
            let to = self.parse_expr()?;
            let end = self.expect(&TokenKind::RBracket)?;
            let span = start.to(end.span);
            return Ok(Expr::ArithSeq(
                ArithSeq::FromTo(Box::new(first), Box::new(to)),
                span,
            ));
        }

        if self.eat(&TokenKind::Comma) {
            // Could be tuple-like list or [from, then..]
            let second = self.parse_expr()?;

            if self.eat(&TokenKind::DotDot) {
                if self.eat(&TokenKind::RBracket) {
                    // [from, then..]
                    let span = start.to(self.tokens[self.pos - 1].span);
                    return Ok(Expr::ArithSeq(
                        ArithSeq::FromThen(Box::new(first), Box::new(second)),
                        span,
                    ));
                }
                let to = self.parse_expr()?;
                let end = self.expect(&TokenKind::RBracket)?;
                let span = start.to(end.span);
                return Ok(Expr::ArithSeq(
                    ArithSeq::FromThenTo(Box::new(first), Box::new(second), Box::new(to)),
                    span,
                ));
            }

            // Regular list
            let mut exprs = vec![first, second];
            while self.eat(&TokenKind::Comma) {
                exprs.push(self.parse_expr()?);
            }
            let end = self.expect(&TokenKind::RBracket)?;
            let span = start.to(end.span);
            return Ok(Expr::List(exprs, span));
        }

        // Single-element list
        let end = self.expect(&TokenKind::RBracket)?;
        let span = start.to(end.span);
        Ok(Expr::List(vec![first], span))
    }

    /// Parse list comprehension statements.
    fn parse_list_comp_stmts(&mut self) -> ParseResult<Vec<Stmt>> {
        let mut stmts = vec![self.parse_stmt()?];
        while self.eat(&TokenKind::Comma) {
            stmts.push(self.parse_stmt()?);
        }
        Ok(stmts)
    }

    /// Parse a statement (for do blocks and list comprehensions).
    fn parse_stmt(&mut self) -> ParseResult<Stmt> {
        let start = self.current_span();

        // Try to parse as generator: pat <- expr
        // For simplicity, we first try parsing an expression
        // and check if it's followed by <-
        if self.check(&TokenKind::Let) {
            self.advance();
            let decls = self.parse_local_decls()?;
            // `let … in e` as a statement: a `let` EXPRESSION, not a `let`
            // statement (pandoc's Markdown reader writes the `in` on the next
            // line, indented past the `do` block, #36).
            if self.eat(&TokenKind::In) {
                while self.check(&TokenKind::VirtualRBrace) {
                    self.advance();
                }
                let body = self.parse_expr()?;
                let span = start.to(body.span());
                let expr = Expr::Let(decls, Box::new(body), span);
                return Ok(Stmt::Qualifier(expr, span));
            }
            let span = start.to(self.tokens[self.pos - 1].span);
            return Ok(Stmt::LetStmt(decls, span));
        }

        // First try to parse as a pattern directly if we might have one
        // This is needed because patterns can contain `@` which isn't valid in expressions
        // We try parsing as a pattern and check for `<-`
        let saved_pos = self.pos;

        // Try pattern first - if it fails or isn't followed by `<-`, backtrack
        if self.is_pattern_start() {
            if let Ok(pat) = self.parse_pattern() {
                // A pattern signature: `ar :: MutablePrimArray s a <- new`.
                let pat = if self.check(&TokenKind::DoubleColon) {
                    let sig_start = self.pos;
                    self.advance();
                    match self.parse_type() {
                        Ok(ty) if self.check(&TokenKind::LeftArrow) => {
                            let span = pat.span().to(ty.span());
                            Pat::Ann(Box::new(pat), ty, span)
                        }
                        _ => {
                            self.pos = sig_start;
                            pat
                        }
                    }
                } else {
                    pat
                };
                if self.eat(&TokenKind::LeftArrow) {
                    let expr = self.parse_expr()?;
                    let span = start.to(expr.span());
                    return Ok(Stmt::Generator(pat, expr, span));
                }
            }
            // Backtrack - not a generator
            self.pos = saved_pos;
        }

        // Parse as expression
        let expr = self.parse_expr()?;
        let span = expr.span();
        Ok(Stmt::Qualifier(expr, span))
    }

    /// Convert an expression to a pattern (for generators).
    #[allow(dead_code)]
    fn expr_to_pat(&self, expr: Expr) -> ParseResult<Pat> {
        match expr {
            Expr::Var(id, span) => Ok(Pat::Var(id, span)),
            Expr::Con(id, span) => Ok(Pat::Con(id, vec![], span)),
            Expr::Lit(lit, span) => Ok(Pat::Lit(lit, span)),
            Expr::Tuple(exprs, span) => {
                let pats: ParseResult<Vec<_>> =
                    exprs.into_iter().map(|e| self.expr_to_pat(e)).collect();
                Ok(Pat::Tuple(pats?, span))
            }
            Expr::List(exprs, span) => {
                let pats: ParseResult<Vec<_>> =
                    exprs.into_iter().map(|e| self.expr_to_pat(e)).collect();
                Ok(Pat::List(pats?, span))
            }
            Expr::Paren(e, span) => {
                let p = self.expr_to_pat(*e)?;
                Ok(Pat::Paren(Box::new(p), span))
            }
            Expr::QualCon(module, id, span) => {
                // Qualified constructor - create qualified name for pattern
                let qual_name = format!(
                    "{}.{}",
                    module
                        .parts
                        .iter()
                        .map(|s| s.as_str())
                        .collect::<Vec<_>>()
                        .join("."),
                    id.as_str()
                );
                Ok(Pat::Con(Ident::from_str(&qual_name), vec![], span))
            }
            Expr::App(f, x, span) => {
                // Could be constructor application (Con arg1 arg2 ...)
                // Flatten nested applications
                let mut args = vec![*x];
                let mut cur = *f;
                while let Expr::App(inner_f, inner_x, _) = cur {
                    args.push(*inner_x);
                    cur = *inner_f;
                }
                args.reverse();

                let con_id = match cur {
                    Expr::Con(id, _) => id,
                    Expr::QualCon(module, id, _) => {
                        let qual_name = format!(
                            "{}.{}",
                            module
                                .parts
                                .iter()
                                .map(|s| s.as_str())
                                .collect::<Vec<_>>()
                                .join("."),
                            id.as_str()
                        );
                        Ident::from_str(&qual_name)
                    }
                    _ => {
                        return Err(ParseError::Unexpected {
                            found: "expression".to_string(),
                            expected: "pattern".to_string(),
                            span,
                        });
                    }
                };

                let pats: ParseResult<Vec<_>> =
                    args.into_iter().map(|e| self.expr_to_pat(e)).collect();
                Ok(Pat::Con(con_id, pats?, span))
            }
            Expr::Wildcard(span) => Ok(Pat::Wildcard(span)),
            Expr::RecordCon(con, field_binds, has_wildcard, span) => {
                // Record pattern: Con { field = pat, ... }
                use bhc_ast::FieldPat;
                let mut field_pats = Vec::new();
                for fb in field_binds {
                    let pat = match fb.value {
                        Some(expr) => Some(self.expr_to_pat(expr)?),
                        None => None, // Punning: { x } means { x = x }
                    };
                    field_pats.push(FieldPat {
                        qualifier: fb.qualifier,
                        name: fb.name,
                        pat,
                        span: fb.span,
                    });
                }
                Ok(Pat::Record(con, field_pats, has_wildcard, span))
            }
            Expr::QualRecordCon(module_name, con, field_binds, has_wildcard, span) => {
                // Qualified record pattern: M.Con { field = pat, ... }
                use bhc_ast::FieldPat;
                let mut field_pats = Vec::new();
                for fb in field_binds {
                    let pat = match fb.value {
                        Some(expr) => Some(self.expr_to_pat(expr)?),
                        None => None,
                    };
                    field_pats.push(FieldPat {
                        qualifier: fb.qualifier,
                        name: fb.name,
                        pat,
                        span: fb.span,
                    });
                }
                Ok(Pat::QualRecord(
                    module_name,
                    con,
                    field_pats,
                    has_wildcard,
                    span,
                ))
            }
            _ => Err(ParseError::Unexpected {
                found: "expression".to_string(),
                expected: "pattern".to_string(),
                span: expr.span(),
            }),
        }
    }

    /// Parse a lambda expression or lambda-case.
    fn parse_lambda(&mut self) -> ParseResult<Expr> {
        let start = self.current_span();
        self.expect(&TokenKind::Backslash)?;

        // Check for lambda-case: \case { ... }
        if self.eat(&TokenKind::Case) {
            let alts = self.parse_case_alts()?;
            let span = start.to(alts.last().map(|a| a.span).unwrap_or(start));

            // Lambda-case desugars to \x -> case x of { ... }
            let x = Ident::from_str("$lambdacase_arg");
            let x_pat = Pat::Var(x, implicit_arg_span(span, 0));
            let x_expr = Expr::Var(x, implicit_arg_span(span, 0));
            let case_expr = Expr::Case(Box::new(x_expr), alts, span);
            return Ok(Expr::Lam(vec![x_pat], Box::new(case_expr), span));
        }

        let mut pats = vec![self.parse_pattern()?];
        while !self.check(&TokenKind::Arrow) && !self.at_eof() {
            if self.is_pattern_start() {
                pats.push(self.parse_pattern()?);
            } else {
                break;
            }
        }

        self.expect(&TokenKind::Arrow)?;
        let body = self.parse_expr()?;
        let span = start.to(body.span());

        Ok(Expr::Lam(pats, Box::new(body), span))
    }

    /// Parse a let expression.
    fn parse_let_expr(&mut self) -> ParseResult<Expr> {
        let start = self.current_span();
        self.expect(&TokenKind::Let)?;

        let decls = self.parse_local_decls()?;

        self.expect(&TokenKind::In)?;

        // When `in` appears on the same line as a case alternative (e.g.,
        //   let x = case n of _ -> 0 in body
        // ), the lexer still emits VirtualRBrace tokens for the case-of and
        // let layout contexts when the next line is at a lower column. These
        // are "phantom" closers — the blocks were already semantically
        // terminated by `in`. Skip them so `parse_expr` sees the body.
        while self.check(&TokenKind::VirtualRBrace) {
            self.advance();
        }

        let body = self.parse_expr()?;
        let span = start.to(body.span());

        Ok(Expr::Let(decls, Box::new(body), span))
    }

    /// Parse an if expression.
    fn parse_if_expr(&mut self) -> ParseResult<Expr> {
        let start = self.current_span();
        self.expect(&TokenKind::If)?;

        // MultiWayIf: if | cond1 -> e1 | cond2 -> e2 | otherwise -> e3
        if self.check(&TokenKind::Pipe) {
            return self.parse_multi_way_if(start);
        }

        let cond = self.parse_expr()?;
        // Haskell 2010 allows an optional semicolon before `then`/`else`
        // (`if e [;] then e [;] else e`, the DoAndIfThenElse rule). When
        // `then`/`else` land at the enclosing layout column, the lexer inserts
        // a VirtualSemi before them; accept it (or an explicit `;`) here.
        self.eat(&TokenKind::Semi);
        self.eat(&TokenKind::VirtualSemi);
        self.expect(&TokenKind::Then)?;
        let then_branch = self.parse_expr()?;
        self.eat(&TokenKind::Semi);
        self.eat(&TokenKind::VirtualSemi);
        self.expect(&TokenKind::Else)?;
        let else_branch = self.parse_expr()?;

        let span = start.to(else_branch.span());
        Ok(Expr::If(
            Box::new(cond),
            Box::new(then_branch),
            Box::new(else_branch),
            span,
        ))
    }

    /// Parse a multi-way if expression (MultiWayIf extension).
    ///
    /// Desugars `if | c1 -> e1 | c2 -> e2 | otherwise -> e3` into
    /// nested `if c1 then e1 else if c2 then e2 else e3`.
    fn parse_multi_way_if(&mut self, start: Span) -> ParseResult<Expr> {
        // The alternatives are a layout block (GHC): a `|` left of the first
        // one's column belongs to an enclosing guard, as in os-string's
        // `| c, … = if | … -> … | otherwise -> …` followed by
        // `| otherwise = …` on its own line.
        let first_column = self.column_of(self.current_span());
        let guarded_rhss = self.parse_guarded_rhss_from(Some(first_column))?;

        if guarded_rhss.is_empty() {
            return Err(ParseError::Unexpected {
                found: "end of multi-way if".to_string(),
                expected: "guarded alternative".to_string(),
                span: start,
            });
        }

        // Desugar to nested if-then-else.
        // Build from the last guard backwards.
        let mut result = Expr::App(
            Box::new(Expr::Var(Ident::from_str("error"), start)),
            Box::new(Expr::Lit(
                Lit::String("Non-exhaustive guards in multi-way if".to_string()),
                start,
            )),
            start,
        );

        for grhs in guarded_rhss.into_iter().rev() {
            // For now, handle only single boolean guards (the common case).
            // Multi-guard and pattern guards fall through to the first guard expression.
            let cond = match grhs.guards.into_iter().next() {
                Some(Guard::Expr(cond_expr, _)) => cond_expr,
                Some(Guard::Pattern(_, expr, _)) => expr,
                None => continue,
            };
            let span = start.to(grhs.body.span());
            result = Expr::If(Box::new(cond), Box::new(grhs.body), Box::new(result), span);
        }

        Ok(result)
    }

    /// Parse a case expression.
    fn parse_case_expr(&mut self) -> ParseResult<Expr> {
        let start = self.current_span();
        self.expect(&TokenKind::Case)?;

        let scrutinee = self.parse_expr()?;
        self.expect(&TokenKind::Of)?;

        let alts = self.parse_case_alts()?;
        let span = start.to(self.tokens[self.pos.saturating_sub(1)].span);

        Ok(Expr::Case(Box::new(scrutinee), alts, span))
    }

    /// Parse case alternatives.
    fn parse_case_alts(&mut self) -> ParseResult<Vec<Alt>> {
        let mut alts = Vec::new();

        // Check for explicit or virtual opening brace
        let explicit_braces = self.eat(&TokenKind::LBrace);
        let virtual_braces = !explicit_braces && self.eat(&TokenKind::VirtualLBrace);
        let has_braces = explicit_braces || virtual_braces;

        if has_braces {
            // Parse alternatives separated by semicolons (real or virtual)
            let rbrace = if explicit_braces {
                TokenKind::RBrace
            } else {
                TokenKind::VirtualRBrace
            };

            // `in` terminates case blocks inside `let` (when on the same line
            // as the last alternative, the lexer doesn't insert VirtualRBrace)
            let is_terminated = |s: &Self| {
                s.check(&rbrace)
                    || s.check(&TokenKind::VirtualRBrace)
                    || (!explicit_braces && s.check(&TokenKind::In))
            };

            if !is_terminated(self) {
                alts.push(self.parse_alt()?);
                self.skip_phantom_rbraces();
                // Accept either real or virtual semicolons
                while self.eat(&TokenKind::Semi) || self.eat(&TokenKind::VirtualSemi) {
                    if is_terminated(self) {
                        break;
                    }
                    // Skip any extra semicolons
                    while self.eat(&TokenKind::Semi) || self.eat(&TokenKind::VirtualSemi) {}
                    if is_terminated(self) {
                        break;
                    }
                    alts.push(self.parse_alt()?);
                    self.skip_phantom_rbraces();
                }
            }

            if explicit_braces {
                self.expect(&TokenKind::RBrace)?;
            } else {
                // Virtual braces: consume if present, but don't require.
                // Don't consume `in` — it's consumed by parse_let_expr.
                self.skip_phantom_rbraces();
                self.eat(&TokenKind::VirtualRBrace);
            }
        } else {
            // No braces at all - single alternative
            alts.push(self.parse_alt()?);
        }

        Ok(alts)
    }

    /// Parse a case alternative.
    fn parse_alt(&mut self) -> ParseResult<Alt> {
        let start = self.current_span();
        let pat = self.parse_pattern()?;

        // Check for guards: `| guard -> expr`
        let rhs = if self.check(&TokenKind::Pipe) {
            let guards = self.parse_guarded_rhss()?;
            let end_span = guards.last().map(|g| g.span).unwrap_or(start);
            Rhs::Guarded(guards, start.to(end_span))
        } else {
            self.expect(&TokenKind::Arrow)?;
            let expr = self.parse_expr()?;
            let span = start.to(expr.span());
            Rhs::Simple(expr, span)
        };

        // Parse optional where clause
        let wheres = if self.eat(&TokenKind::Where) {
            self.parse_local_decls()?
        } else {
            vec![]
        };

        let span = start.to(self.tokens[self.pos.saturating_sub(1)].span);
        Ok(Alt {
            pat,
            rhs,
            wheres,
            span,
        })
    }

    /// Parse guarded right-hand sides: `| guard -> expr | guard -> expr ...`
    fn parse_guarded_rhss(&mut self) -> ParseResult<Vec<GuardedRhs>> {
        self.parse_guarded_rhss_from(None)
    }

    /// The column (0-based) where `span` starts in the source.
    fn column_of(&self, span: Span) -> usize {
        let offset = usize::try_from(span.lo.0).unwrap_or(0).min(self.src.len());
        let line_start = self.src[..offset].rfind('\n').map_or(0, |i| i + 1);
        self.src[line_start..offset].chars().count()
    }

    /// Guarded alternatives, each starting at `min_column` or to its right
    /// when one is given.
    fn parse_guarded_rhss_from(
        &mut self,
        min_column: Option<usize>,
    ) -> ParseResult<Vec<GuardedRhs>> {
        let mut guarded_rhss = Vec::new();
        loop {
            // A guard's `let` block closed by the parser leaves the lexer's
            // `}` before the next `|` (or after the last body).
            self.skip_phantom_rbraces();
            if !(self.check(&TokenKind::Pipe)
                && min_column.is_none_or(|c| self.column_of(self.current_span()) >= c))
            {
                break;
            }
            self.advance();
            let start = self.current_span();

            // Parse guards (can be multiple, separated by commas)
            // Each guard is either:
            //   - A pattern guard: `pat <- expr`
            //   - A boolean guard: `expr`
            //   - `let` bindings
            let mut guards = Vec::new();
            loop {
                self.parse_guard_qualifier(&mut guards)?;

                // Multiple guards can be separated by commas
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }

            self.expect(&TokenKind::Arrow)?;
            self.skip_phantom_rbraces();
            let body = self.parse_expr()?;
            let span = start.to(body.span());
            guarded_rhss.push(GuardedRhs { guards, body, span });
        }
        Ok(guarded_rhss)
    }

    /// Parse a do expression.
    fn parse_do_expr(&mut self) -> ParseResult<Expr> {
        let start = self.current_span();
        self.expect(&TokenKind::Do)?;

        let stmts = self.parse_do_stmts()?;
        let span = start.to(self.tokens[self.pos.saturating_sub(1)].span);

        Ok(Expr::Do(stmts, span))
    }

    /// Parse do statements.
    fn parse_do_stmts(&mut self) -> ParseResult<Vec<Stmt>> {
        let mut stmts = Vec::new();

        // Check for explicit or virtual opening brace
        let explicit_braces = self.eat(&TokenKind::LBrace);
        let virtual_braces = !explicit_braces && self.eat(&TokenKind::VirtualLBrace);
        let has_braces = explicit_braces || virtual_braces;

        if has_braces {
            // Parse statements separated by semicolons (real or virtual)
            let rbrace = if explicit_braces {
                TokenKind::RBrace
            } else {
                TokenKind::VirtualRBrace
            };

            if !self.check(&rbrace) {
                stmts.push(self.parse_stmt()?);
                self.skip_phantom_rbraces();
                // Accept either real or virtual semicolons
                while self.eat(&TokenKind::Semi) || self.eat(&TokenKind::VirtualSemi) {
                    if self.check(&rbrace) || self.check(&TokenKind::VirtualRBrace) {
                        break;
                    }
                    // Stop at 'where' - it belongs to the enclosing function binding
                    if self.check(&TokenKind::Where) {
                        break;
                    }
                    // `then`/`else`/`in`/`|` cannot start a statement: the
                    // layout rule's parse-error(t) case closes the implicit
                    // block there. pandoc's LaTeX writer puts an `else` at
                    // the column of the `then do` block's statements, and its
                    // RTF writer a case guard `| otherwise ->` at the column
                    // of the previous guard's `do` statements (#36).
                    if !explicit_braces
                        && (self.check(&TokenKind::Else)
                            || self.check(&TokenKind::Then)
                            || self.check(&TokenKind::In)
                            || self.check(&TokenKind::Pipe))
                    {
                        self.phantom_rbraces += 1;
                        return Ok(stmts);
                    }
                    // Skip any extra semicolons
                    while self.eat(&TokenKind::Semi) || self.eat(&TokenKind::VirtualSemi) {}
                    if self.check(&rbrace) || self.check(&TokenKind::VirtualRBrace) {
                        break;
                    }
                    // Stop at 'where' - it belongs to the enclosing function binding
                    if self.check(&TokenKind::Where) {
                        break;
                    }
                    stmts.push(self.parse_stmt()?);
                    self.skip_phantom_rbraces();
                }
            }

            if explicit_braces {
                self.expect(&TokenKind::RBrace)?;
            } else {
                // Virtual braces: consume if present, but don't require
                self.skip_phantom_rbraces();
                if !self.eat(&TokenKind::VirtualRBrace)
                    && (self.check(&TokenKind::Pipe)
                        || self.check(&TokenKind::Else)
                        || self.check(&TokenKind::Then))
                {
                    // Closed by a token that cannot continue it, on the
                    // block's own column without a separator (a case guard
                    // `| otherwise -> …` under the previous guard's `do`
                    // statements): its VirtualRBrace comes later.
                    self.phantom_rbraces += 1;
                }
            }
        } else {
            // No braces at all - single statement
            stmts.push(self.parse_stmt()?);
        }

        Ok(stmts)
    }

    /// Parse a lazy expression (H26 extension).
    fn parse_lazy_expr(&mut self) -> ParseResult<Expr> {
        let start = self.current_span();
        self.expect_ident_str("lazy")?;
        self.expect(&TokenKind::LBrace)?;
        let expr = self.parse_expr()?;
        let end = self.expect(&TokenKind::RBrace)?;
        let span = start.to(end.span);

        Ok(Expr::Lazy(Box::new(expr), span))
    }

    /// Parse record construction: `Con { field = value, ... }` or `Con { field = value, .. }`
    fn parse_record_con(&mut self, con: Ident, start: Span) -> ParseResult<Expr> {
        self.expect(&TokenKind::LBrace)?;

        let mut fields = Vec::new();
        let mut has_wildcard = false;
        if !self.check(&TokenKind::RBrace) {
            // Check for leading `..`
            if self.eat(&TokenKind::DotDot) {
                has_wildcard = true;
            } else {
                fields.push(self.parse_field_bind()?);
                while self.eat(&TokenKind::Comma) {
                    if self.check(&TokenKind::RBrace) {
                        break;
                    }
                    // Check for trailing `..`
                    if self.eat(&TokenKind::DotDot) {
                        has_wildcard = true;
                        break;
                    }
                    fields.push(self.parse_field_bind()?);
                }
            }
        }

        let end = self.expect(&TokenKind::RBrace)?;
        let span = start.to(end.span);
        Ok(Expr::RecordCon(con, fields, has_wildcard, span))
    }

    /// Parse qualified record construction: `M.Con { field = value, ... }`
    fn parse_qual_record_con(
        &mut self,
        module_name: ModuleName,
        con: Ident,
        start: Span,
    ) -> ParseResult<Expr> {
        self.expect(&TokenKind::LBrace)?;

        let mut fields = Vec::new();
        let mut has_wildcard = false;
        if !self.check(&TokenKind::RBrace) {
            if self.eat(&TokenKind::DotDot) {
                has_wildcard = true;
            } else {
                fields.push(self.parse_field_bind()?);
                while self.eat(&TokenKind::Comma) {
                    if self.check(&TokenKind::RBrace) {
                        break;
                    }
                    if self.eat(&TokenKind::DotDot) {
                        has_wildcard = true;
                        break;
                    }
                    fields.push(self.parse_field_bind()?);
                }
            }
        }

        let end = self.expect(&TokenKind::RBrace)?;
        let span = start.to(end.span);
        Ok(Expr::QualRecordCon(
            module_name,
            con,
            fields,
            has_wildcard,
            span,
        ))
    }

    /// Parse record update: `expr { field = value, ... }`
    fn parse_record_update(&mut self, expr: Expr, start: Span) -> ParseResult<Expr> {
        self.expect(&TokenKind::LBrace)?;

        let mut fields = Vec::new();
        if !self.check(&TokenKind::RBrace) {
            fields.push(self.parse_field_bind()?);
            while self.eat(&TokenKind::Comma) {
                if self.check(&TokenKind::RBrace) {
                    break;
                }
                fields.push(self.parse_field_bind()?);
            }
        }

        let end = self.expect(&TokenKind::RBrace)?;
        let span = start.to(end.span);
        Ok(Expr::RecordUpd(Box::new(expr), fields, span))
    }

    /// Parse a field's name where the field is set or matched: `field`,
    /// `Mod.field`, or an operator in parentheses, `(<+>)`.
    pub(crate) fn parse_field_name(&mut self) -> ParseResult<(Option<ModuleName>, Ident, Span)> {
        let tok = self.current().ok_or(ParseError::UnexpectedEof {
            expected: "field name".to_string(),
        })?;
        let span = tok.span;
        let unqualified = |name: Symbol| (None, Ident::new(name));
        let qualified = |qual: Symbol, name: Symbol| {
            let parts = vec![qual];
            (Some(ModuleName { parts, span }), Ident::new(name))
        };
        let (qualifier, name) = match &tok.node.kind {
            TokenKind::Ident(sym) => unqualified(*sym),
            TokenKind::QualIdent(qual, sym) => qualified(*qual, *sym),
            TokenKind::LParen => {
                let operator = self.tokens.get(self.pos + 1).map(|t| &t.node.kind);
                if let Some(TokenKind::QualOperator(qual, sym)) = operator {
                    let field = qualified(*qual, *sym);
                    self.advance();
                    self.advance();
                    let end = self.expect(&TokenKind::RParen)?;
                    return Ok((field.0, field.1, span.to(end.span)));
                }
                let name = self.parse_var_or_op()?;
                let end = self.tokens[self.pos - 1].span;
                return Ok((None, name, span.to(end)));
            }
            _ => {
                return Err(ParseError::Unexpected {
                    found: tok.node.kind.description().to_string(),
                    expected: "field name".to_string(),
                    span,
                });
            }
        };
        self.advance();
        Ok((qualifier, name, span))
    }

    /// Parse a field binding: `field = expr`, `Mod.field = expr`, or `field` (punning)
    fn parse_field_bind(&mut self) -> ParseResult<FieldBind> {
        let (qualifier, name, span) = self.parse_field_name()?;

        let value = if self.eat(&TokenKind::Eq) {
            Some(self.parse_expr()?)
        } else {
            None // Punning: `Foo { bar }` means `Foo { bar = bar }`
        };

        let end_span = value.as_ref().map(|e| e.span()).unwrap_or(span);
        let full_span = span.to(end_span);
        Ok(FieldBind {
            qualifier,
            name,
            value,
            span: full_span,
        })
    }

    /// Parse an operator section: `(+ 1)` or `(1 +)`
    fn parse_operator_section(&mut self, start: Span) -> ParseResult<Expr> {
        // Already consumed LParen, now at operator
        let tok = self.current().ok_or(ParseError::UnexpectedEof {
            expected: "operator".to_string(),
        })?;

        // Track the qualifier/symbol for a qualified operator so a bare
        // `(M.<>)` section can be emitted as a qualified variable reference.
        let mut qual_op: Option<(Symbol, Symbol)> = None;
        let op = match &tok.node.kind {
            TokenKind::Operator(sym) => Ident::new(*sym),
            TokenKind::Star => Ident::from_str("*"),
            TokenKind::Minus => Ident::from_str("-"),
            TokenKind::Percent => Ident::from_str("%"),
            TokenKind::Dot => Ident::from_str("."),
            TokenKind::Bang => Ident::from_str("!"),
            TokenKind::ConOperator(sym) => Ident::new(*sym),
            TokenKind::QualOperator(qual, sym) => {
                qual_op = Some((*qual, *sym));
                let full_name = format!("{}.{}", qual.as_str(), sym.as_str());
                Ident::from_str(&full_name)
            }
            TokenKind::QualConOperator(qual, sym) => {
                qual_op = Some((*qual, *sym));
                let full_name = format!("{}.{}", qual.as_str(), sym.as_str());
                Ident::from_str(&full_name)
            }
            _ => {
                return Err(ParseError::Unexpected {
                    found: tok.node.kind.description().to_string(),
                    expected: "operator".to_string(),
                    span: tok.span,
                });
            }
        };
        self.advance();

        if self.eat(&TokenKind::RParen) {
            let span = start.to(self.tokens[self.pos - 1].span);
            // A bare `(M.<>)` is a qualified variable reference: route it through
            // QualVar so qualified-name resolution (module alias → member)
            // applies, exactly like `M.foo`. A flat `Expr::Var("M.<>")` would
            // instead be looked up verbatim and never resolve.
            if let Some((qual, sym)) = qual_op {
                let module_name = ModuleName {
                    parts: vec![qual],
                    span,
                };
                return Ok(Expr::QualVar(module_name, Ident::new(sym), span));
            }
            // Just `(+)` - operator as a function
            return Ok(Expr::Var(op, span));
        }

        // Right section: `(+ 1)`
        let arg = self.parse_expr()?;
        let end = self.expect(&TokenKind::RParen)?;
        let span = start.to(end.span);

        // Desugar (+ x) to (\y -> y + x)
        let y = Ident::from_str("$section_arg");
        let y_pat = Pat::Var(y, implicit_arg_span(span, 0));
        let y_expr = Expr::Var(y, implicit_arg_span(span, 0));
        let body = Expr::Infix(Box::new(y_expr), op, Box::new(arg), section_body_span(span));
        Ok(Expr::Lam(vec![y_pat], Box::new(body), span))
    }

    /// Parse type annotation: `expr :: Type`
    fn parse_type_annotation(&mut self, expr: Expr) -> ParseResult<Expr> {
        let start = expr.span();
        self.expect(&TokenKind::DoubleColon)?;
        let ty = self.parse_type()?;
        let span = start.to(ty.span());
        Ok(Expr::Ann(Box::new(expr), ty, span))
    }
}

/// The span given to the infix body of a desugared section: the section's
/// span without its parentheses. Sharing the lambda's span made the two
/// collide in span-keyed type tables, so the operator of `(x <>)` was recorded
/// with the SECTION's type (`F -> F`) instead of its own (`F -> F -> F`), and
/// its class dictionary was resolved at the wrong type.
fn section_body_span(span: Span) -> Span {
    if span.hi.0 > span.lo.0 + 1 {
        Span::from_raw(span.lo.0 + 1, span.hi.0 - 1)
    } else {
        span
    }
}

/// The span of the `index`th argument of a desugared section, tuple section or
/// `\case`: the start of the whole, `span`, and one character more for each
/// argument. No expression has it (one starting there is at least as long as
/// the whole). Types are recorded by span, so with a dummy span the arguments
/// of all sections of a module shared one type: after `map (+ 1) ns`,
/// `(Just 'q' <*)` was compiled for an argument of type `Int`.
fn implicit_arg_span(span: Span, index: u32) -> Span {
    Span::from_raw(span.lo.0, span.lo.0 + 1 + index)
}

/// The name without its qualifier: `Seq.|>` is `|>`, `E.catch` is `catch`.
pub(crate) fn unqualified(name: &str) -> &str {
    let mut rest = name;
    while let Some((module, tail)) = rest.split_once('.') {
        if tail.is_empty() || !module.starts_with(|c: char| c.is_uppercase()) {
            break;
        }
        rest = tail;
    }
    rest
}

/// The fixities of the operators bhc provides itself (base's and those of the
/// libraries built in), a function in backticks written `` `div` ``.
fn default_operator_info(op: &str) -> (u8, Assoc) {
    match op {
        "." => (9, Assoc::Right),
        "^" | "^^" | "**" => (8, Assoc::Right),
        "*" | "/" | "`div`" | "`mod`" | "`quot`" | "`rem`" => (7, Assoc::Left),
        // Data.Bits: `infixl 8 shift, rotate, shiftL, shiftR, rotateL,
        // rotateR`, `infixl 6 xor`.
        "`shift`" | "`rotate`" | "`shiftL`" | "`shiftR`" | "`rotateL`" | "`rotateR`"
        | "`unsafeShiftL`" | "`unsafeShiftR`" => (8, Assoc::Left),
        "`xor`" => (6, Assoc::Left),
        // `infixr 0 seq`, `infixl 0 on` (Data.Function).
        "`seq`" | "`deepseq`" => (0, Assoc::Right),
        "`on`" => (0, Assoc::Left),
        // `infixl 7 .&.`, `infixl 6 .^.`, `infixl 5 .|.`, and the shifts.
        ".&." => (7, Assoc::Left),
        ".^." => (6, Assoc::Left),
        ".|." => (5, Assoc::Left),
        ".<<." | ".>>." | "!<<." | "!>>." => (8, Assoc::Left),
        // Data.Ratio, Data.Complex, Data.List.
        "%" => (7, Assoc::Left),
        ":+" => (6, Assoc::None),
        "\\\\" => (5, Assoc::None),
        // Data.Sequence.
        "<|" | ":<|" | "><" => (5, Assoc::Right),
        "|>" | ":|>" => (5, Assoc::Left),
        // Data.Functor, Data.Functor.Contravariant, Data.Function.
        "$>" | "<$!>" | "<**>" | ">$<" | ">$" | "$<" | ">$$<" => (4, Assoc::Left),
        "<&>" | "&" => (1, Assoc::Left),
        // System.FilePath.
        "</>" => (5, Assoc::Right),
        "<.>" | "-<.>" => (7, Assoc::Right),
        // Control.DeepSeq, Control.Parallel.
        "$!!" | "`par`" | "`pseq`" => (0, Assoc::Right),
        "+" | "-" => (6, Assoc::Left),
        "<>" => (6, Assoc::Right),
        // `:|` is `Data.List.NonEmpty`'s cons — `infixr 5`, like `:`. Without
        // this it defaults to `infixl 9` and `x :| y : z` mis-parses as
        // `(x :| y) : z`, forcing `y :: [a]` (e.g. `Num [Int]`).
        ":" | "++" | ":|" => (5, Assoc::Right),
        "==" | "/=" | "<" | "<=" | ">" | ">=" | "`elem`" | "`notElem`" => (4, Assoc::None),
        "<$>" | "<*>" | "<*" | "*>" => (4, Assoc::Left),
        "<$" => (4, Assoc::Left),
        ">=>" | "<=<" => (1, Assoc::Right),
        "<|>" => (3, Assoc::Left),
        "&&" => (3, Assoc::Right),
        // Control.Arrow: `infixr 3 ***, &&&` and `infixr 2 +++, |||`.
        "***" | "&&&" => (3, Assoc::Right),
        "+++" | "|||" => (2, Assoc::Right),
        "||" => (2, Assoc::Right),
        // Control.Category / Control.Arrow composition & lifting are all
        // `infixr 1`: `>>>`, `<<<`, `^>>`, `>>^`, `<<^`, `^<<`. Without these
        // they default to `infixl 9`, so e.g. `a >>^ f ^|||^ g` mis-groups as
        // `(a >>^ f) ^|||^ g` and feeds `^|||^` an arrow where it wants a
        // function (Text.Pandoc.Readers.ODT.Arrows.Utils).
        ">>>" | "<<<" | "^>>" | ">>^" | "<<^" | "^<<" => (1, Assoc::Right),
        // Arrow notation's feed operators (`f -< e`): bind loosely so the
        // whole RHS expression is the argument.
        "-<" | "-<<" => (1, Assoc::Right),
        ">>=" | ">>" => (1, Assoc::Left),
        "=<<" => (1, Assoc::Right),
        "$" | "$!" => (0, Assoc::Right),
        _ => (9, Assoc::Left), // Default
    }
}

/// Operator associativity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Assoc {
    Left,
    Right,
    None,
}

/// The operator a token stands for in a section, if it is one.
fn section_operator_ident(kind: &TokenKind) -> Option<Ident> {
    Some(match kind {
        TokenKind::Operator(sym) | TokenKind::ConOperator(sym) => Ident::new(*sym),
        TokenKind::Star => Ident::from_str("*"),
        TokenKind::Minus => Ident::from_str("-"),
        TokenKind::Percent => Ident::from_str("%"),
        TokenKind::Dot => Ident::from_str("."),
        TokenKind::Bang => Ident::from_str("!"),
        TokenKind::QualOperator(qual, sym) | TokenKind::QualConOperator(qual, sym) => {
            Ident::from_str(&format!("{}.{}", qual.as_str(), sym.as_str()))
        }
        _ => return None,
    })
}
