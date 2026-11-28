-- |
-- Module      : GHC.Read.Prec
-- Description : The ReadPrec half of GHC.Read and Text.Read
-- License     : BSD-3-Clause
--
-- What @GHC.Read@ and @Text.Read@ export beyond @readsPrec@ and friends:
-- the 'ReadPrec' parsers instances are written with ('parens', 'lexP',
-- 'expectP', 'readField', …). bhc builds those two modules into the
-- compiler; an import of either also imports the names it asks for from
-- here (the companion imports of @bhc-lower@).
--
-- = Differences from base
--
-- 'readPrec' and 'readListPrec' are functions, not methods of 'Read':
-- 'readPrec' reads by 'readsPrec', and 'readListPrec' reads a bracketed
-- list of 'readPrec'.
module GHC.Read.Prec
  ( -- * Reading through ReadPrec
    readPrec
  , readListPrec
  , readListDefault
  , readListPrecDefault
    -- * Lexemes
  , Lexeme (..)
  , lexP
  , expectP
    -- * Combinators for instances
  , paren
  , parens
  , list
  , choose
  , readNumber
  , readField
    -- * Text.ParserCombinators.ReadPrec
  , ReadPrec
  , Prec
  , minPrec
  , lift
  , prec
  , step
  , reset
  , get
  , look
  , (+++)
  , (<++)
  , pfail
  , choice
  , readPrec_to_P
  , readP_to_Prec
  , readPrec_to_S
  , readS_to_Prec
  ) where

import Text.ParserCombinators.ReadPrec
import Text.Read.Lex (Lexeme (..))
import qualified Text.Read.Lex as L

-- | A value read at the current precedence, by its 'readsPrec'.
readPrec :: Read a => ReadPrec a
readPrec = readS_to_Prec readsPrec

-- | A bracketed, comma-separated list of 'readPrec'. (bhc's 'Read' has no
-- 'readList' to read a 'String' as a string literal.)
readListPrec :: Read a => ReadPrec [a]
readListPrec = list readPrec

-- | 'readList' for an instance that defines 'readListPrec'.
readListDefault :: Read a => ReadS [a]
readListDefault = readPrec_to_S readListPrec 0

-- | 'readListPrec' as a bracketed, comma-separated list of 'readPrec'.
readListPrecDefault :: Read a => ReadPrec [a]
readListPrecDefault = list readPrec

-- | One lexeme.
lexP :: ReadPrec Lexeme
lexP = lift L.lex

-- | The lexeme; fails on any other.
expectP :: Lexeme -> ReadPrec ()
expectP lexeme = lift (L.expect lexeme)

-- | The parser inside one pair of parentheses, at 'minPrec'.
paren :: ReadPrec a -> ReadPrec a
paren p = do
  expectP (Punc "(")
  x <- reset p
  expectP (Punc ")")
  return x

-- | The parser inside any number of pairs of parentheses, none included.
--
-- The recursion is through a local function: bhc mishandled base's
-- mutually recursive local values (@optional = p +++ mandatory@,
-- @mandatory = paren optional@), and the parser crashed.
parens :: ReadPrec a -> ReadPrec a
parens p = readP_to_Prec optional
  where
    optional n = readPrec_to_P (p +++ paren (readP_to_Prec optional)) n

-- | A bracketed, comma-separated list of the parser's values.
list :: ReadPrec a -> ReadPrec [a]
list readx = parens (expectP (Punc "[") >> (listRest False +++ listNext ()))
  where
    listRest started = do
      token <- lexP
      case token of
        Punc "]" -> return []
        Punc "," | started -> listNext ()
        _ -> pfail
    listNext () = do
      x <- reset readx
      xs <- listRest True
      return (x : xs)

-- | The parser of the first name (an identifier or operator) that matches.
choose :: [(String, ReadPrec a)] -> ReadPrec a
choose sps = foldr ((+++) . tryOne) pfail sps
  where
    tryOne (s, p) = do
      token <- lexP
      case token of
        Ident s' | s == s' -> p
        Symbol s' | s == s' -> p
        _ -> pfail

-- | A number, possibly negated, converted from its lexeme.
readNumber :: Num a => (Lexeme -> ReadPrec a) -> ReadPrec a
readNumber convert = parens $ do
  x <- lexP
  case x of
    Symbol "-" -> do
      y <- lexP
      n <- convert y
      return (negate n)
    _ -> convert x

-- | A record field: its name, @=@ and the parser's value.
readField :: String -> ReadPrec a -> ReadPrec a
readField fieldName readVal = do
  expectP (Ident fieldName)
  expectP (Punc "=")
  readVal
