-- | Read at type variables (BHC-BRIEF-0011) and the ReadPrec combinators.
module Lib (readAll, Pair (..), readPair, showAll) where

import GHC.Read (expectP)
import Text.Read (Lexeme (..), ReadPrec, parens, prec, readPrec, readPrec_to_S, step)

-- | Every complete parse, by the element type's Read dictionary.
readAll :: Read a => String -> [a]
readAll s = [x | (x, "") <- readPrec_to_S readPrec 0 s]

data Pair a = Pair a Bool
  deriving Show

-- | A reader written as base's derived ones are.
readPair :: Read a => ReadPrec (Pair a)
readPair = parens $ prec 10 $ do
  expectP (Ident "Pair")
  x <- step readPrec
  b <- step readPrec
  return (Pair x b)

-- | 'showList' is a 'ShowS'.
showAll :: Show a => [a] -> String
showAll xs = showList xs "."
