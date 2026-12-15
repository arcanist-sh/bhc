{-# LANGUAGE MagicHash #-}
-- |
-- Module      : GHC.Num.Natural
-- Description : Non-negative integers
-- License     : BSD-3-Clause
--
-- ghc-bignum's 'Natural', with its representation: 'NS' for a value that
-- fits a machine word, 'NB' for a larger one. Arithmetic goes through
-- 'Integer'; a result below zero is an error, as in GHC.
module GHC.Num.Natural
  ( Natural (..)
  , naturalToInteger
  , naturalFromInteger
  ) where

import GHC.Num.BigNat

-- | A non-negative integer.
data Natural
  = -- | Fits a machine word.
    NS Word
  | -- | Does not.
    NB BigNat#

-- | The integer.
naturalToInteger :: Natural -> Integer
naturalToInteger (NS w) = bigNatToInteger# (bigNatFromWords# [w])
naturalToInteger (NB bn) = bigNatToInteger# bn

-- | The natural number; an error below zero.
naturalFromInteger :: Integer -> Natural
naturalFromInteger n
  | n < 0 = errorWithoutStackTrace "arithmetic underflow"
  | n < 18446744073709551616 = NS (fromInteger n)
  | otherwise = NB (bigNatFromInteger# n)

instance Eq Natural where
  a == b = naturalToInteger a == naturalToInteger b

instance Ord Natural where
  compare a b = compare (naturalToInteger a) (naturalToInteger b)

instance Show Natural where
  showsPrec d n = showsPrec d (naturalToInteger n)

instance Num Natural where
  a + b = naturalFromInteger (naturalToInteger a + naturalToInteger b)
  a - b = naturalFromInteger (naturalToInteger a - naturalToInteger b)
  a * b = naturalFromInteger (naturalToInteger a * naturalToInteger b)
  abs n = n
  signum n = naturalFromInteger (signum (naturalToInteger n))
  fromInteger = naturalFromInteger
