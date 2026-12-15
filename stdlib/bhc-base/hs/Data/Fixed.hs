-- |
-- Module      : Data.Fixed
-- Description : Division and remainder for real fractions
-- License     : BSD-3-Clause
--
-- Part of BHC's base library: 'div'', 'mod'' and 'divMod''. They are
-- constrained to 'RealFrac' (base's are 'Real', which also admits the
-- integral types), the integral result of 'div'' and 'divMod'' is an 'Int'
-- (base's is any 'Integral'; a library function over two numeric type
-- variables is not specialized correctly yet, #187). 'Fixed' is provided
-- as its representation (an 'Integer' count of the resolution's units),
-- without its arithmetic or the 'HasResolution' class.
module Data.Fixed
  ( div'
  , mod'
  , divMod'
  , Fixed (..)
  ) where

-- | A fixed-precision number: an 'Integer' number of units of the
-- resolution @a@ (base's representation).
newtype Fixed a = MkFixed Integer
  deriving (Eq, Ord)

-- | Generalisation of 'div' to real fractions: the floor of the quotient.
--
-- >>> div' 7.5 2 :: Int
-- 3
div' :: RealFrac a => a -> a -> Int
div' n d = floor (n / d)

-- | Generalisation of 'mod' to real fractions: the remainder has the sign
-- of the divisor.
--
-- >>> 7.5 `mod'` 2
-- 1.5
-- >>> (-30) `mod'` 360
-- 330.0
mod' :: RealFrac a => a -> a -> a
mod' n d = n - fromIntegral f * d
  where
    f = div' n d

-- | 'div'' and 'mod'' together.
divMod' :: RealFrac a => a -> a -> (Int, a)
divMod' n d = (f, n - fromIntegral f * d)
  where
    f = div' n d
