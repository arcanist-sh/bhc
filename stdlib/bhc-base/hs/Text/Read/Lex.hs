-- |
-- Module      : Text.Read.Lex
-- Description : The lexer of Haskell tokens that Read instances parse with
-- License     : BSD-3-Clause
--
-- base's @Text.Read.Lex@: one Haskell lexeme at a time, as a 'ReadP'
-- parser. 'GHC.Read.lexP' and 'GHC.Read.expectP' lift it to 'ReadPrec'.
--
-- = Differences from base
--
-- 'Number' keeps its digits as a list of 'Int's and has no
-- @numberToFixed@. 'numberToRangedRational' does not check the range.
module Text.Read.Lex
  ( Lexeme (..)
  , Number
  , numberToInteger
  , numberToRational
  , numberToRangedRational
  , lex
  , expect
  , hsLex
  , lexChar
  , readIntP
  , readBinP
  , readOctP
  , readDecP
  , readHexP
  , isSymbolChar
  ) where

import Prelude hiding (lex)

import Data.Char (chr, isAlpha, isAlphaNum, isDigit, isHexDigit, isOctDigit, isSpace, ord)
import Data.Ratio ((%))
import Text.ParserCombinators.ReadP

-- | A Haskell lexeme.
data Lexeme
  = Char Char
    -- ^ A character literal.
  | String String
    -- ^ A string literal, with its escapes decoded.
  | Punc String
    -- ^ Punctuation or a reserved operator: @,@ @;@ @(@ @)@ @[@ @]@ @{@
    -- @}@ @`@ @..@ @::@ @=@ @\\@ @|@ @<-@ @->@ @\@@ @~@ @=>@.
  | Ident String
    -- ^ An identifier, variable or constructor.
  | Symbol String
    -- ^ An operator.
  | Number Number
    -- ^ A numeric literal.
  | EOF
    -- ^ The end of the input.
  deriving (Eq, Show)

-- | A numeric literal: an integer in a base, or a decimal with an optional
-- fraction and exponent.
data Number
  = MkNumber Int [Int]
  | MkDecimal [Int] (Maybe [Int]) (Maybe Integer)
  deriving (Eq, Show)

-- | The value of an integer literal; 'Nothing' for one with a fraction or
-- an exponent.
numberToInteger :: Number -> Maybe Integer
numberToInteger (MkNumber base ds) = Just (digitsValue (toInteger base) ds)
numberToInteger (MkDecimal ds Nothing Nothing) = Just (digitsValue 10 ds)
numberToInteger _ = Nothing

-- | The exact value of a numeric literal.
numberToRational :: Number -> Rational
numberToRational (MkNumber base ds) = digitsValue (toInteger base) ds % 1
numberToRational (MkDecimal whole frac ex) =
  let w = digitsValue 10 whole
      (num, den) = case frac of
        Nothing -> (w, 1)
        Just fs -> let d = 10 ^ length fs in (w * d + digitsValue 10 fs, d)
      e = maybe 0 id ex
  in if e >= 0 then (num * 10 ^ e) % den else num % (den * 10 ^ negate e)

-- | 'numberToRational', for a type whose exponent range is the pair.
numberToRangedRational :: (Int, Int) -> Number -> Maybe Rational
numberToRangedRational _ n = Just (numberToRational n)

digitsValue :: Integer -> [Int] -> Integer
digitsValue base = foldl (\acc d -> acc * base + toInteger d) 0

-- | One lexeme, after any white space.
lex :: ReadP Lexeme
lex = skipSpaces >> lexToken

-- | The lexeme, after any white space; fails on any other.
expect :: Lexeme -> ReadP ()
expect lexeme = do
  skipSpaces
  thing <- lexToken
  if thing == lexeme then return () else pfail

-- | The text of one lexeme, after any white space.
hsLex :: ReadP String
hsLex = do
  skipSpaces
  (s, _) <- gather lexToken
  return s

-- | One character, as in a character or string literal (escapes decoded).
lexChar :: ReadP Lexeme
lexChar = do
  (c, _) <- lexCharE
  return (Char c)

lexToken :: ReadP Lexeme
lexToken =
  lexEOF
    +++ lexLitChar
    +++ lexString
    +++ lexPunc
    +++ lexSymbol
    +++ lexId
    +++ lexNumber

lexEOF :: ReadP Lexeme
lexEOF = do
  s <- look
  if null s then return EOF else pfail

lexPunc :: ReadP Lexeme
lexPunc = do
  c <- satisfy (`elem` ",;()[]{}`")
  return (Punc [c])

-- | Whether the character can be part of an operator.
isSymbolChar :: Char -> Bool
isSymbolChar c = c `elem` "!#$%&*+./<=>?@\\^|-~:"

lexSymbol :: ReadP Lexeme
lexSymbol = do
  s <- munch1 isSymbolChar
  return (if s `elem` reservedOps then Punc s else Symbol s)
  where
    reservedOps = ["..", "::", "=", "\\", "|", "<-", "->", "@", "~", "=>"]

lexId :: ReadP Lexeme
lexId = do
  c <- satisfy (\x -> isAlpha x || x == '_')
  s <- munch (\x -> isAlphaNum x || x == '_' || x == '\'')
  return (Ident (c : s))

lexLitChar :: ReadP Lexeme
lexLitChar = do
  _ <- char '\''
  (c, escaped) <- lexCharE
  if escaped || c /= '\''
    then do
      _ <- char '\''
      return (Char c)
    else pfail

lexString :: ReadP Lexeme
lexString = do
  _ <- char '"'
  body id
  where
    body acc = do
      (c, escaped) <- lexStrItem
      if c /= '"' || escaped
        then body (acc . (c :))
        else return (String (acc []))
    -- `\&` (the empty escape) and a gap (`\` white space `\`) stand for
    -- nothing; anything else is one character.
    lexStrItem = (lexEmpty >> lexStrItem) +++ lexCharE
    lexEmpty = do
      _ <- char '\\'
      c <- get
      case c of
        '&' -> return ()
        _ | isSpace c -> do
              skipSpaces
              _ <- char '\\'
              return ()
        _ -> pfail

-- | One character of a literal and whether it was an escape.
lexCharE :: ReadP (Char, Bool)
lexCharE = do
  c1 <- get
  if c1 == '\\'
    then do
      c2 <- lexEsc
      return (c2, True)
    else return (c1, False)
  where
    lexEsc = lexEscChar +++ lexNumeric +++ lexCntrlChar +++ lexAscii
    lexEscChar = do
      c <- get
      case lookup c simpleEscapes of
        Just e -> return e
        Nothing -> pfail
    simpleEscapes =
      [ ('a', '\a'), ('b', '\b'), ('f', '\f'), ('n', '\n'), ('r', '\r')
      , ('t', '\t'), ('v', '\v'), ('\\', '\\'), ('"', '"'), ('\'', '\'')
      ]
    lexNumeric = do
      base <- (char 'x' >> return 16) +++ (char 'o' >> return 8) +++ return 10
      n <- readIntP' base
      if n <= 0x10FFFF then return (chr (fromInteger n)) else pfail
    lexCntrlChar = do
      _ <- char '^'
      c <- get
      if c >= '@' && c <= '_' then return (chr (ord c - ord '@')) else pfail
    -- Left-biased, so `\SOH` is not also read as `\SO` followed by `H`.
    lexAscii = foldr (\(name, c) rest -> (string name >> return c) <++ rest) pfail asciiNames
    asciiNames =
      [ ("SOH", '\SOH'), ("SO", '\SO'), ("NUL", '\NUL'), ("STX", '\STX')
      , ("ETX", '\ETX'), ("EOT", '\EOT'), ("ENQ", '\ENQ'), ("ACK", '\ACK')
      , ("BEL", '\BEL'), ("BS", '\BS'), ("HT", '\HT'), ("LF", '\LF')
      , ("VT", '\VT'), ("FF", '\FF'), ("CR", '\CR'), ("SI", '\SI')
      , ("DLE", '\DLE'), ("DC1", '\DC1'), ("DC2", '\DC2'), ("DC3", '\DC3')
      , ("DC4", '\DC4'), ("NAK", '\NAK'), ("SYN", '\SYN'), ("ETB", '\ETB')
      , ("CAN", '\CAN'), ("EM", '\EM'), ("SUB", '\SUB'), ("ESC", '\ESC')
      , ("FS", '\FS'), ("GS", '\GS'), ("RS", '\RS'), ("US", '\US')
      , ("SP", '\SP'), ("DEL", '\DEL')
      ]

lexNumber :: ReadP Lexeme
lexNumber = lexHexOct <++ lexDecNumber
  where
    lexHexOct = do
      _ <- char '0'
      base <- (satisfy (`elem` "xX") >> return 16) +++ (satisfy (`elem` "oO") >> return 8)
      ds <- digitsIn base
      return (Number (MkNumber base ds))
    lexDecNumber = do
      whole <- digitsIn 10
      frac <- fmap Just lexFrac <++ return Nothing
      ex <- fmap Just lexExp <++ return Nothing
      return (Number (MkDecimal whole frac ex))
    lexFrac = do
      _ <- char '.'
      digitsIn 10
    lexExp = do
      _ <- satisfy (`elem` "eE")
      sign <- (char '-' >> return negate) +++ (char '+' >> return id) +++ return id
      ds <- digitsIn 10
      return (sign (digitsValue 10 ds))

digitsIn :: Int -> ReadP [Int]
digitsIn base = do
  s <- munch1 (isDigitIn base)
  return (map digitValue s)

isDigitIn :: Int -> Char -> Bool
isDigitIn 16 = isHexDigit
isDigitIn 8 = isOctDigit
isDigitIn 2 = (`elem` "01")
isDigitIn _ = isDigit

digitValue :: Char -> Int
digitValue c
  | isDigit c = ord c - ord '0'
  | c >= 'a' && c <= 'f' = ord c - ord 'a' + 10
  | c >= 'A' && c <= 'F' = ord c - ord 'A' + 10
  | otherwise = 0

readIntP' :: Int -> ReadP Integer
readIntP' base = do
  ds <- digitsIn base
  return (digitsValue (toInteger base) ds)

-- | A natural number in the base, with the digit test and value given.
readIntP :: Num a => a -> (Char -> Bool) -> (Char -> Int) -> ReadP a
readIntP base isDig valDigit = do
  s <- munch1 isDig
  return (foldl (\n d -> n * base + fromIntegral (valDigit d)) 0 s)

-- | A natural number in binary.
readBinP :: (Eq a, Num a) => ReadP a
readBinP = readIntP 2 (isDigitIn 2) digitValue

-- | A natural number in octal.
readOctP :: (Eq a, Num a) => ReadP a
readOctP = readIntP 8 isOctDigit digitValue

-- | A natural number in decimal.
readDecP :: (Eq a, Num a) => ReadP a
readDecP = readIntP 10 isDigit digitValue

-- | A natural number in hexadecimal.
readHexP :: (Eq a, Num a) => ReadP a
readHexP = readIntP 16 isHexDigit digitValue
