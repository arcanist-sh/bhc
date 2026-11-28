-- |
-- Module      : Text.ParserCombinators.ReadPrec
-- Description : Precedence parsing over ReadP
-- License     : BSD-3-Clause
--
-- Part of BHC's base library (BHC-BRIEF-0006, step 4b): a 'ReadPrec' is a
-- 'ReadP' parser that knows the precedence of its context, as in base.
module Text.ParserCombinators.ReadPrec
  ( ReadPrec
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

import Control.Applicative (Alternative (empty, (<|>)))
import Control.Monad (MonadPlus)
import qualified Text.ParserCombinators.ReadP as P
import Text.ParserCombinators.ReadP (ReadP)

infixr 5 +++, <++

-- | A precedence level, 0 to 11.
type Prec = Int

-- | The lowest precedence.
minPrec :: Prec
minPrec = 0

-- | A parser at a precedence.
newtype ReadPrec a = P (Prec -> ReadP a)

instance Functor ReadPrec where
  fmap f (P p) = P (\n -> fmap f (p n))

instance Applicative ReadPrec where
  pure a = P (\_ -> return a)
  P pf <*> P pa = P (\n -> pf n <*> pa n)

instance Monad ReadPrec where
  P p >>= k = P (\n -> p n >>= \a -> readPrec_to_P (k a) n)

instance MonadFail ReadPrec where
  fail _ = pfail

instance Alternative ReadPrec where
  empty = pfail
  (<|>) = (+++)

instance MonadPlus ReadPrec

-- | A 'ReadP' parser, at any precedence.
lift :: ReadP a -> ReadPrec a
lift p = P (\_ -> p)

-- | @prec n p@ fails when the context's precedence is above @n@, and runs
-- @p@ at @n@.
prec :: Prec -> ReadPrec a -> ReadPrec a
prec n (P f) = P (\c -> if c <= n then f n else P.pfail)

-- | One precedence level higher, for an argument.
step :: ReadPrec a -> ReadPrec a
step (P f) = P (\n -> f (n + 1))

-- | Back to 'minPrec', inside brackets.
reset :: ReadPrec a -> ReadPrec a
reset (P f) = P (\_ -> f minPrec)

get :: ReadPrec Char
get = lift P.get

look :: ReadPrec String
look = lift P.look

(+++) :: ReadPrec a -> ReadPrec a -> ReadPrec a
P f +++ P g = P (\n -> f n P.+++ g n)

(<++) :: ReadPrec a -> ReadPrec a -> ReadPrec a
P f <++ P g = P (\n -> f n P.<++ g n)

pfail :: ReadPrec a
pfail = lift P.pfail

choice :: [ReadPrec a] -> ReadPrec a
choice ps = foldr (+++) pfail ps

readPrec_to_P :: ReadPrec a -> (Int -> ReadP a)
readPrec_to_P (P f) = f

readP_to_Prec :: (Int -> ReadP a) -> ReadPrec a
readP_to_Prec = P

-- | Run a parser at a precedence: every parse with its remaining input.
readPrec_to_S :: ReadPrec a -> (Int -> ReadS a)
readPrec_to_S (P f) n = P.readP_to_S (f n)

readS_to_Prec :: (Int -> ReadS a) -> ReadPrec a
readS_to_Prec f = P (\n -> P.readS_to_P (f n))
