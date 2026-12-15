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

instance Real Natural where
  toRational n = toRational (naturalToInteger n)

-- | Enumeration through 'Integer'. A descending 'enumFromThen' stops at
-- zero, as in GHC.
instance Enum Natural where
  succ n = n + 1
  pred n = n - 1
  toEnum i = naturalFromInteger (toInteger i)
  fromEnum n = fromInteger (naturalToInteger n)
  enumFrom a = map naturalFromInteger [naturalToInteger a ..]
  enumFromTo a b = map naturalFromInteger [naturalToInteger a .. naturalToInteger b]
  enumFromThen a b
    | b >= a = map naturalFromInteger [naturalToInteger a, naturalToInteger b ..]
    | otherwise = enumFromThenTo a b 0
  enumFromThenTo a b c =
    map naturalFromInteger [naturalToInteger a, naturalToInteger b .. naturalToInteger c]

-- | Division through 'Integer'; by zero it is 'Integer''s error.
instance Integral Natural where
  toInteger = naturalToInteger
  quot a b = naturalFromInteger (quot (naturalToInteger a) (naturalToInteger b))
  rem a b = naturalFromInteger (rem (naturalToInteger a) (naturalToInteger b))
  div a b = naturalFromInteger (div (naturalToInteger a) (naturalToInteger b))
  mod a b = naturalFromInteger (mod (naturalToInteger a) (naturalToInteger b))
  quotRem a b = (quot a b, rem a b)
  divMod a b = (div a b, mod a b)
