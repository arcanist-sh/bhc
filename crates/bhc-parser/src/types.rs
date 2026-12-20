//! Type parsing.

use bhc_ast::{Constraint, ModuleName, TyVar, Type};
use bhc_intern::Ident;
use bhc_lexer::TokenKind;

use crate::{ParseError, ParseResult, Parser};

impl<'src> Parser<'src> {
    /// Parse a type.
    pub fn parse_type(&mut self) -> ParseResult<Type> {
        self.enter_recursion()?;
        let result = self.parse_type_guarded();
        self.exit_recursion();
        result
    }

    fn parse_type_guarded(&mut self) -> ParseResult<Type> {
        // Haddock argument documentation can precede a type: `f ::\n  -- |
        // doc\n  Arg -> …` (pandoc's Powerpoint writer, #36).
        self.skip_doc_comments();
        let start = self.current_span();

        // Check for forall
        if self.check(&TokenKind::Forall) {
            return self.parse_forall_type();
        }

        // Try to parse a constrained type: `Eq a => ...`
        // This is tricky because we need lookahead to distinguish
        // `Class a => ...` from `Type -> ...`
        if let Some(constraints) = self.try_parse_context()? {
            // Parse the remainder as a guarded type too, so a *second* context
            // (`C1 a => C2 a => T`, as in indentWith's
            // `(Stream ..) => HasReaderOptions st => ..`) is recognized rather
            // than swallowed into the function type — otherwise the later
            // constraint is silently dropped from the scheme.
            let ty = self.parse_type_guarded()?;
            let span = start.to(ty.span());
            let (constraints, ty) = resolve_equalities(constraints, ty);
            if constraints.is_empty() {
                return Ok(ty);
            }
            return Ok(Type::Constrained(constraints, Box::new(ty), span));
        }

        self.parse_fun_type()
    }

    /// Try to parse a context (type class constraints).
    /// Returns None if this doesn't look like a context.
    pub(crate) fn try_parse_context(&mut self) -> ParseResult<Option<Vec<Constraint>>> {
        // Save position for backtracking
        let saved_pos = self.pos;

        // A context looks like: `Class arg` or `(Class1 a, Class2 b)` followed by `=>`
        let constraints = if self.check(&TokenKind::LParen) {
            // Try to parse parenthesized context
            self.advance(); // consume (

            if self.check(&TokenKind::RParen) {
                // Empty context `() =>` - unlikely but valid
                self.advance();
                if self.eat(&TokenKind::FatArrow) {
                    return Ok(Some(vec![]));
                }
                // Not a context, backtrack
                self.pos = saved_pos;
                return Ok(None);
            }

            let mut constraints = vec![];
            loop {
                if self.skip_quantified_constraint() || self.skip_type_operator_constraint() {
                    // Dropped; see `skip_quantified_constraint` and
                    // `skip_type_operator_constraint`.
                } else {
                    match self.try_parse_constraint() {
                        Ok(Some(c)) => constraints.push(c),
                        _ => {
                            self.pos = saved_pos;
                            return Ok(None);
                        }
                    }
                }
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }

            if !self.eat(&TokenKind::RParen) {
                self.pos = saved_pos;
                return Ok(None);
            }

            constraints
        } else {
            // Try to parse a single constraint
            match self.try_parse_constraint() {
                Ok(Some(c)) => vec![c],
                _ => {
                    self.pos = saved_pos;
                    return Ok(None);
                }
            }
        };

        // Check for =>
        if self.eat(&TokenKind::FatArrow) {
            Ok(Some(constraints))
        } else {
            // Not a context, backtrack
            self.pos = saved_pos;
            Ok(None)
        }
    }

    /// Skip a quantified constraint (`QuantifiedConstraints`), `forall a. Eq a
    /// => GEq (t a)`, possibly parenthesized, up to the `,` or `)` that ends
    /// it in its context; `false` (consuming nothing) when the next item is
    /// not one. bhc does not reason with quantified constraints, so the item
    /// is dropped: a class keeps its other superclasses and a function its
    /// other constraints. transformers-compat's `class (forall a. Eq a => GEq
    /// (t a)) => GEq1 t` did not parse.
    pub(crate) fn skip_quantified_constraint(&mut self) -> bool {
        let starts = self.check(&TokenKind::Forall)
            || (self.check(&TokenKind::LParen)
                && matches!(
                    self.peek_nth(1).map(|t| &t.node.kind),
                    Some(TokenKind::Forall)
                ));
        if !starts {
            return false;
        }
        let mut depth = 0usize;
        while let Some(kind) = self.current_kind() {
            match kind {
                TokenKind::LParen | TokenKind::LBracket => depth += 1,
                TokenKind::RParen | TokenKind::RBracket => {
                    if depth == 0 {
                        return true;
                    }
                    depth -= 1;
                }
                TokenKind::Comma if depth == 0 => return true,
                _ => {}
            }
            self.advance();
        }
        true
    }

    /// Skip a constraint whose head is a type operator other than `~`, such
    /// as GHC.TypeLits' `1 <= SeedSize g` (random's `class (KnownNat (SeedSize
    /// g), 1 <= SeedSize g, Typeable g) => SeedGen g`), up to the `,`, `)` or
    /// `=>` that ends it; `false` (consuming nothing) when the next item is
    /// not one. bhc does not reason with type-level comparisons, so, like a
    /// quantified constraint, it is dropped.
    pub(crate) fn skip_type_operator_constraint(&mut self) -> bool {
        let saved = self.pos;
        if !self.is_atype_start() {
            return false;
        }
        let parsed = self.parse_infix_type();
        let is_operator =
            matches!(&parsed, Ok(Type::InfixOp(_, op, _, _)) if op.name.as_str() != "~");
        let ends = self.check(&TokenKind::Comma)
            || self.check(&TokenKind::RParen)
            || self.check(&TokenKind::FatArrow);
        if is_operator && ends {
            return true;
        }
        self.pos = saved;
        false
    }

    /// Try to parse a type equality constraint, `a ~ T` or `f a ~ g b`: a
    /// constraint named `~` whose two arguments are the sides. Nothing after
    /// the parser reasons about equalities, so the declaration it belongs to
    /// resolves it with [`resolve_equalities`].
    pub(crate) fn try_parse_equality_constraint(&mut self) -> ParseResult<Option<Constraint>> {
        let saved = self.pos;
        let start = self.current_span();
        if !self.is_atype_start() || self.check(&TokenKind::Tilde) {
            return Ok(None);
        }
        let Ok(lhs) = self.parse_equality_side() else {
            self.pos = saved;
            return Ok(None);
        };
        if !self.eat(&TokenKind::Tilde) {
            self.pos = saved;
            return Ok(None);
        }
        let Ok(rhs) = self.parse_equality_side() else {
            self.pos = saved;
            return Ok(None);
        };
        let span = start.to(rhs.span());
        Ok(Some(Constraint {
            class: Ident::from_str("~"),
            args: vec![lhs, rhs],
            span,
        }))
    }

    /// One side of an equality: a type application that stops at `~`,
    /// which would otherwise be read as a laziness annotation on the next
    /// argument.
    fn parse_equality_side(&mut self) -> ParseResult<Type> {
        let mut ty = self.parse_atype()?;
        while self.is_atype_start() && !self.check(&TokenKind::Tilde) {
            let arg = self.parse_atype()?;
            let span = ty.span().to(arg.span());
            ty = Type::App(Box::new(ty), Box::new(arg), span);
        }
        Ok(ty)
    }

    /// Try to parse a single constraint like `Eq a`, `Functor f` or `a ~ T`.
    pub(crate) fn try_parse_constraint(&mut self) -> ParseResult<Option<Constraint>> {
        if let Some(eq) = self.try_parse_equality_constraint()? {
            return Ok(Some(eq));
        }
        let start = self.current_span();

        // Constraint class must be a ConId, or a qualified constructor
        // (`B.ToMetaValue a =>`). For a qualified class the unqualified name
        // part is what identifies the class — the same `Ident` the unqualified
        // form produces — so the qualifier is dropped here.
        let class = match self.current_kind() {
            Some(TokenKind::ConId(sym)) => {
                let ident = Ident::new(*sym);
                self.advance();
                ident
            }
            Some(TokenKind::QualConId(_qualifier, name)) => {
                let ident = Ident::new(*name);
                self.advance();
                ident
            }
            _ => return Ok(None),
        };

        // Parse type arguments
        let mut args = vec![];
        while self.is_atype_start() {
            args.push(self.parse_atype()?);
        }

        let end_span = args.last().map(|t| t.span()).unwrap_or(start);
        let span = start.to(end_span);

        Ok(Some(Constraint { class, args, span }))
    }

    /// Parse a function type: `a -> b`.
    fn parse_fun_type(&mut self) -> ParseResult<Type> {
        let lhs = self.parse_infix_type()?;

        // Skip any doc comments before checking for ->
        // (Haddock argument documentation like `-- ^`)
        self.skip_doc_comments();

        if self.eat(&TokenKind::Arrow) {
            // …and after the arrow, before the next argument.
            self.skip_doc_comments();
            // `Int -> forall a. Show a => a -> String`: the `forall` takes
            // the rest of the type, without parentheses of its own.
            let rhs = if self.check(&TokenKind::Forall) {
                self.parse_forall_type()?
            } else {
                self.parse_fun_type()?
            };
            let span = lhs.span().to(rhs.span());
            Ok(Type::Fun(Box::new(lhs), Box::new(rhs), span))
        } else {
            Ok(lhs)
        }
    }

    /// Parse an infix type operator: `a :+: b` (right-associative).
    fn parse_infix_type(&mut self) -> ParseResult<Type> {
        let lhs = self.parse_app_type()?;

        // A constructor operator (`:+:`, `:*:`, `:|`), or with TypeOperators a
        // symbol operator: GHC.TypeLits' `<=`, `+`, `-`, `^` (`1 <= SeedSize
        // g` in random's class contexts). `*` is the kind of types, `.`
        // ends a `forall`, `!` marks a strict field and `@` a type
        // application, so those are never infix here.
        let op = match self.current_kind() {
            Some(TokenKind::ConOperator(sym)) => Some(*sym),
            Some(TokenKind::Operator(sym))
                if !matches!(sym.as_str(), "*" | "." | "!" | "@" | "'") =>
            {
                Some(*sym)
            }
            _ => None,
        };
        if let Some(sym) = op {
            let op = Ident::new(sym);
            self.advance();
            // Right-associative: recurse into parse_infix_type for RHS
            let rhs = self.parse_infix_type()?;
            let span = lhs.span().to(rhs.span());
            Ok(Type::InfixOp(Box::new(lhs), op, Box::new(rhs), span))
        } else {
            Ok(lhs)
        }
    }

    /// Parse a type application: `Maybe Int`.
    fn parse_app_type(&mut self) -> ParseResult<Type> {
        let mut ty = self.parse_atype()?;

        while self.is_atype_start() {
            let arg = self.parse_atype()?;
            let span = ty.span().to(arg.span());
            ty = Type::App(Box::new(ty), Box::new(arg), span);
        }

        Ok(ty)
    }

    /// Check if current token can start an atomic type.
    pub fn is_atype_start(&self) -> bool {
        match self.current_kind() {
            Some(TokenKind::Pragma(content)) => is_unpack_pragma(content),
            Some(kind) => matches!(
                kind,
                TokenKind::Ident(_)
                    | TokenKind::ConId(_)
                    | TokenKind::QualConId(_, _)
                    | TokenKind::LParen
                    | TokenKind::LBracket
                    // M9: Type-level naturals and promoted lists
                    | TokenKind::IntLit(_)
                    | TokenKind::TickLBracket
                    // Strictness/laziness annotations for constructor fields
                    | TokenKind::Bang
                    | TokenKind::Tilde
            ),
            None => false,
        }
    }

    /// Parse an atomic type.
    pub fn parse_atype(&mut self) -> ParseResult<Type> {
        let tok = self.current().ok_or(ParseError::UnexpectedEof {
            expected: "type".to_string(),
        })?;

        match &tok.node.kind.clone() {
            // `{-# UNPACK #-} !Int` in a constructor field: the pragma is a
            // representation hint with no effect on the type, so skip it.
            TokenKind::Pragma(content) if is_unpack_pragma(content) => {
                self.advance();
                self.parse_atype()
            }

            TokenKind::Ident(sym) => {
                let ident = Ident::new(*sym);
                let span = tok.span;
                self.advance();
                Ok(Type::Var(TyVar { name: ident, span }, span))
            }

            // A wildcard, `fromIntegral @_ @Int`: a type to infer. Each `_`
            // is a variable of its own, named after its position.
            TokenKind::Underscore => {
                let span = tok.span;
                self.advance();
                let ident = Ident::from_str(&format!("_w{}", span.lo.0));
                Ok(Type::Var(TyVar { name: ident, span }, span))
            }

            TokenKind::ConId(sym) => {
                let ident = Ident::new(crate::renamed_type(None, *sym));
                let span = tok.span;
                self.advance();
                Ok(Type::Con(ident, span))
            }

            TokenKind::QualConId(qualifier, name) => {
                let module_name = ModuleName {
                    parts: vec![*qualifier],
                    span: tok.span,
                };
                let ident = Ident::new(crate::renamed_type(Some(*qualifier), *name));
                let span = tok.span;
                self.advance();
                Ok(Type::QualCon(module_name, ident, span))
            }

            TokenKind::LParen => self.parse_paren_type(),

            // An unboxed tuple type `(# a, b #)`, read as a boxed tuple: bhc
            // has no unboxed representation, and the meaning is the same (#36).
            TokenKind::LParenHash => {
                let start = tok.span;
                self.advance();
                let mut tys = Vec::new();
                if !self.check(&TokenKind::HashRParen) {
                    tys.push(self.parse_type()?);
                    while self.eat(&TokenKind::Comma) {
                        tys.push(self.parse_type()?);
                    }
                }
                // An unboxed sum type `(# a | b #)`.
                if tys.len() == 1 && self.check(&TokenKind::Pipe) {
                    while self.eat(&TokenKind::Pipe) {
                        tys.push(self.parse_type()?);
                    }
                    let end = self.expect(&TokenKind::HashRParen)?;
                    return Ok(crate::unboxed_sum::ty(tys, start.to(end.span)));
                }
                let end = self.expect(&TokenKind::HashRParen)?;
                let span = start.to(end.span);
                if tys.len() == 1 {
                    return Ok(tys.pop().expect("one element"));
                }
                Ok(Type::Tuple(tys, span))
            }

            TokenKind::LBracket => self.parse_list_type(),

            // M9: Type-level natural literal
            TokenKind::IntLit(lit) => {
                let span = tok.span;
                let value = lit.parse().ok_or_else(|| ParseError::Unexpected {
                    found: "invalid integer".to_string(),
                    expected: "type-level natural".to_string(),
                    span,
                })?;
                // Type-level naturals must be non-negative
                if value < 0 {
                    return Err(ParseError::Unexpected {
                        found: "negative integer".to_string(),
                        expected: "type-level natural (non-negative)".to_string(),
                        span,
                    });
                }
                self.advance();
                Ok(Type::NatLit(value as u64, span))
            }

            // M9: Promoted list syntax '[a, b, c]
            TokenKind::TickLBracket => self.parse_promoted_list(),

            // Strict type annotation: !Type
            TokenKind::Bang => {
                let start = tok.span;
                self.advance();
                let inner = self.parse_atype()?;
                let span = start.to(inner.span());
                Ok(Type::Bang(Box::new(inner), span))
            }

            // Lazy type annotation: ~Type
            TokenKind::Tilde => {
                let start = tok.span;
                self.advance();
                let inner = self.parse_atype()?;
                let span = start.to(inner.span());
                Ok(Type::Lazy(Box::new(inner), span))
            }

            _ => Err(ParseError::Unexpected {
                found: tok.node.kind.description().to_string(),
                expected: "type".to_string(),
                span: tok.span,
            }),
        }
    }

    /// Parse a promoted list: `'[a, b, c]`.
    fn parse_promoted_list(&mut self) -> ParseResult<Type> {
        let start = self.current_span();
        self.expect(&TokenKind::TickLBracket)?;

        if self.eat(&TokenKind::RBracket) {
            // Empty promoted list: '[]
            let span = start.to(self.tokens[self.pos - 1].span);
            return Ok(Type::PromotedList(vec![], span));
        }

        let mut elems = vec![self.parse_type()?];
        while self.eat(&TokenKind::Comma) {
            elems.push(self.parse_type()?);
        }

        let end = self.expect(&TokenKind::RBracket)?;
        let span = start.to(end.span);

        Ok(Type::PromotedList(elems, span))
    }

    /// Parse a parenthesized type or tuple type.
    fn parse_paren_type(&mut self) -> ParseResult<Type> {
        let start = self.current_span();
        self.expect(&TokenKind::LParen)?;

        if self.eat(&TokenKind::RParen) {
            // Unit type: ()
            let span = start.to(self.tokens[self.pos - 1].span);
            return Ok(Type::Tuple(vec![], span));
        }

        // The tuple type constructor: `(,)`, `(,,)`, … (pandoc's ODT reader
        // has `instance ChoiceVector ((,) a)`, #36).
        if self.check(&TokenKind::Comma) {
            let mut commas = 0;
            while self.eat(&TokenKind::Comma) {
                commas += 1;
            }
            let end = self.expect(&TokenKind::RParen)?;
            let span = start.to(end.span);
            let name = format!("({})", ",".repeat(commas));
            return Ok(Type::Con(Ident::from_str(&name), span));
        }

        // Check for function type in parens: (->)
        if self.eat(&TokenKind::Arrow) {
            let end = self.expect(&TokenKind::RParen)?;
            let span = start.to(end.span);
            return Ok(Type::Con(Ident::from_str("->"), span));
        }

        // Check for constructor operator in parens: (:+:)
        if let Some(TokenKind::ConOperator(sym)) = self.current_kind().cloned() {
            let saved = self.pos;
            let ident = Ident::new(sym);
            self.advance();
            if self.check(&TokenKind::RParen) {
                let end = self.expect(&TokenKind::RParen)?;
                let span = start.to(end.span);
                return Ok(Type::Con(ident, span));
            }
            // Not just `(:+:)`, backtrack and parse as regular type
            self.pos = saved;
        }

        let first = self.parse_type()?;

        // A kind signature, `(a :: k)` (binary's `instance Typeable a =>
        // Binary (TypeRep (a :: k))`): parsed and dropped, as bhc infers
        // kinds and does not check written ones.
        if self.eat(&TokenKind::DoubleColon) {
            let _kind = self.parse_type()?;
        }

        if self.eat(&TokenKind::Comma) {
            // Tuple type
            let mut types = vec![first];
            loop {
                types.push(self.parse_type()?);
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
            let end = self.expect(&TokenKind::RParen)?;
            let span = start.to(end.span);
            Ok(Type::Tuple(types, span))
        } else {
            // Parenthesized type
            let end = self.expect(&TokenKind::RParen)?;
            let span = start.to(end.span);
            Ok(Type::Paren(Box::new(first), span))
        }
    }

    /// Parse a list type: `[a]`.
    fn parse_list_type(&mut self) -> ParseResult<Type> {
        let start = self.current_span();
        self.expect(&TokenKind::LBracket)?;

        if self.eat(&TokenKind::RBracket) {
            // List type constructor: []
            let span = start.to(self.tokens[self.pos - 1].span);
            return Ok(Type::Con(Ident::from_str("[]"), span));
        }

        let elem = self.parse_type()?;
        let end = self.expect(&TokenKind::RBracket)?;
        let span = start.to(end.span);

        Ok(Type::List(Box::new(elem), span))
    }

    /// Parse a forall type: `forall a b. Type`.
    fn parse_forall_type(&mut self) -> ParseResult<Type> {
        let start = self.current_span();
        self.expect(&TokenKind::Forall)?;

        let mut vars = Vec::new();
        while let Some(tok) = self.current() {
            match &tok.node.kind {
                TokenKind::Ident(sym) => {
                    let name = Ident::new(*sym);
                    let span = tok.span;
                    self.advance();
                    vars.push(TyVar { name, span });
                }
                // The `.` is lexed as TokenKind::Dot, not Operator(".")
                TokenKind::Dot => {
                    self.advance();
                    break;
                }
                // A kinded binder `(m :: Type -> Type)` or an inferred one
                // `{k}`: the variable, its kind skipped (kinds are not
                // tracked).
                TokenKind::LParen | TokenKind::LBrace => {
                    let close = if tok.node.kind == TokenKind::LParen {
                        TokenKind::RParen
                    } else {
                        TokenKind::RBrace
                    };
                    let saved = self.pos;
                    self.advance();
                    let Some(TokenKind::Ident(sym)) = self.current_kind().cloned() else {
                        self.pos = saved;
                        break;
                    };
                    let span = self.current_span();
                    self.advance();
                    let mut depth = 0usize;
                    while let Some(kind) = self.current_kind().cloned() {
                        if kind == close && depth == 0 {
                            break;
                        }
                        match kind {
                            TokenKind::LParen | TokenKind::LBrace => depth += 1,
                            TokenKind::RParen | TokenKind::RBrace => {
                                depth = depth.saturating_sub(1)
                            }
                            _ => {}
                        }
                        self.advance();
                    }
                    self.expect(&close)?;
                    vars.push(TyVar {
                        name: Ident::new(sym),
                        span,
                    });
                }
                _ => break,
            }
        }

        let ty = self.parse_type()?;
        let span = start.to(ty.span());

        Ok(Type::Forall(vars, Box::new(ty), span))
    }
}

/// Whether a pragma's content is a field representation hint
/// (`UNPACK`/`NOUNPACK`), which may precede a constructor field's type.
fn is_unpack_pragma(content: &str) -> bool {
    matches!(
        content.split_whitespace().next(),
        Some("UNPACK" | "NOUNPACK")
    )
}

/// Whether `c` is a type equality constraint, `a ~ T`.
fn is_equality(c: &Constraint) -> bool {
    c.class.name.as_str() == "~"
}

/// Resolve the type equalities of a context against the type it constrains.
///
/// An equality with a type variable on one side, `a ~ T` or `T ~ a`, is
/// applied: `a` becomes `T` in `ty` and in the other constraints, and the
/// equality is dropped. So `a ~ Int => a -> a` is `Int -> Int`, and
/// `instance e ~ SomeException => MonadThrow (Either e)` is an instance for
/// `Either SomeException`. GHC selects that instance for any `Either e` and
/// then requires `e ~ SomeException`; with nothing else for `Either`, the two
/// agree. An equality between two non-variable types is kept as an opaque
/// constraint named `~` with no arguments, which later stages ignore.
pub(crate) fn resolve_equalities(
    constraints: Vec<Constraint>,
    ty: Type,
) -> (Vec<Constraint>, Type) {
    let mut ty = ty;
    let mut pending: Vec<Constraint> = constraints;
    let mut kept: Vec<Constraint> = Vec::new();
    while let Some(i) = pending.iter().position(is_equality) {
        let eq = pending.remove(i);
        let binding = match eq.args.as_slice() {
            [Type::Var(v, _), other] | [other, Type::Var(v, _)] => {
                Some((v.name.name, other.clone()))
            }
            _ => None,
        };
        match binding {
            Some((var, rep)) if !mentions_var(&rep, var) => {
                ty = subst_var(&ty, var, &rep);
                for c in pending.iter_mut().chain(kept.iter_mut()) {
                    c.args = c.args.iter().map(|a| subst_var(a, var, &rep)).collect();
                }
            }
            _ => kept.push(Constraint { args: vec![], ..eq }),
        }
    }
    kept.extend(pending);
    (kept, ty)
}

/// The context with its equalities made opaque (no arguments), for a
/// context that has no single type to resolve them against.
pub(crate) fn opaque_equalities(constraints: Vec<Constraint>) -> Vec<Constraint> {
    constraints
        .into_iter()
        .map(|c| {
            if is_equality(&c) {
                Constraint { args: vec![], ..c }
            } else {
                c
            }
        })
        .collect()
}

fn mentions_var(ty: &Type, var: bhc_intern::Symbol) -> bool {
    let mut found = false;
    let _ = map_type(ty, &mut |t| {
        if let Type::Var(v, _) = t {
            if v.name.name == var {
                found = true;
            }
        }
        None
    });
    found
}

/// `ty` with the type variable `var` replaced by `rep`, except under a
/// `forall` that binds `var` again.
fn subst_var(ty: &Type, var: bhc_intern::Symbol, rep: &Type) -> Type {
    map_type(ty, &mut |t| match t {
        Type::Var(v, _) if v.name.name == var => Some(rep.clone()),
        _ => None,
    })
}

/// Rebuild `ty`, replacing each node for which `f` returns `Some`.
fn map_type(ty: &Type, f: &mut dyn FnMut(&Type) -> Option<Type>) -> Type {
    if let Some(t) = f(ty) {
        return t;
    }
    let mut go = |t: &Type| Box::new(map_type(t, f));
    match ty {
        Type::Var(..) | Type::Con(..) | Type::QualCon(..) | Type::NatLit(..) => ty.clone(),
        Type::App(a, b, s) => {
            let a = go(a);
            Type::App(a, go(b), *s)
        }
        Type::Fun(a, b, s) => {
            let a = go(a);
            Type::Fun(a, go(b), *s)
        }
        Type::InfixOp(a, op, b, s) => {
            let a = go(a);
            Type::InfixOp(a, *op, go(b), *s)
        }
        Type::List(a, s) => Type::List(go(a), *s),
        Type::Paren(a, s) => Type::Paren(go(a), *s),
        Type::Bang(a, s) => Type::Bang(go(a), *s),
        Type::Lazy(a, s) => Type::Lazy(go(a), *s),
        Type::Tuple(ts, s) => Type::Tuple(ts.iter().map(|t| *go(t)).collect(), *s),
        Type::PromotedList(ts, s) => Type::PromotedList(ts.iter().map(|t| *go(t)).collect(), *s),
        Type::Forall(vars, body, s) => Type::Forall(vars.clone(), go(body), *s),
        Type::Constrained(cs, body, s) => Type::Constrained(
            cs.iter()
                .map(|c| Constraint {
                    args: c.args.iter().map(|a| *go(a)).collect(),
                    ..c.clone()
                })
                .collect(),
            go(body),
            *s,
        ),
    }
}
