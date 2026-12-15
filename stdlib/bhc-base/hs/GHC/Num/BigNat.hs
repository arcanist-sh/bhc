{-# LANGUAGE MagicHash, UnboxedTuples #-}
-- |
-- Module      : GHC.Num.BigNat
-- Description : Natural numbers as arrays of machine words
-- License     : BSD-3-Clause
--
-- ghc-bignum's 'BigNat': a non-negative number as its 64-bit limbs, least
-- significant first, in a byte array. bhc's 'Integer' is its own runtime
-- bignum; these convert between the two ("GHC.Num.Integer" and
-- "GHC.Num.Natural" build on them).
module GHC.Num.BigNat
  ( BigNat (..)
  , BigNat#
  , bigNatFromInteger#
  , bigNatToInteger#
  , bigNatFromWords#
  , bigNatToWords#
  ) where

import Data.Bits ((.&.), shiftR)
import GHC.PrimState
import System.IO.Unsafe (unsafePerformIO)

-- | The limbs, least significant first.
type BigNat# = ByteArray#

-- | A boxed 'BigNat#'.
data BigNat = BN# {unBigNat :: BigNat#}

-- | The limbs of a non-negative integer (its absolute value is taken).
bigNatFromInteger# :: Integer -> BigNat#
bigNatFromInteger# n = bigNatFromWords# (limbs (abs n))
  where
    base = 18446744073709551616 :: Integer
    limbs 0 = []
    limbs m = fromInteger (m `mod` base) : limbs (m `div` base)

-- | The integer the limbs denote.
bigNatToInteger# :: BigNat# -> Integer
bigNatToInteger# ba = foldr (\w acc -> word w + acc * 18446744073709551616) 0 (bigNatToWords# ba)
  where
    -- In two halves: bhc's 'toInteger' of a Word above 2^63 is signed.
    word :: Word -> Integer
    word w = toInteger (w `shiftR` 32) * 4294967296 + toInteger (w .&. 0xFFFFFFFF)

-- | A byte array holding the words.
bigNatFromWords# :: [Word] -> BigNat#
bigNatFromWords# ws =
  unsafePerformIO
    ( ioFromState#
        ( \s0 -> case newByteArray# (8 * length ws) s0 of
            (# s1, mba #) -> case fill mba 0 ws s1 of
              s2 -> unsafeFreezeByteArray# mba s2
        )
    )
  where
    fill _ _ [] s = s
    fill mba i (w : rest) s = fill mba (i + 1) rest (writeWordArray# mba i w s)
{-# NOINLINE bigNatFromWords# #-}

-- | The words of the byte array.
bigNatToWords# :: BigNat# -> [Word]
bigNatToWords# ba = [indexWordArray# ba i | i <- [0 .. sizeofByteArray# ba `div` 8 - 1]]
