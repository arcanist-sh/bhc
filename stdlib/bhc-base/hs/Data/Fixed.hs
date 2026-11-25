-- |
-- Module      : Data.Fixed
-- Description : Division and remainder for real fractions
-- License     : BSD-3-Clause
--
-- Part of BHC's base library: 'div'', 'mod'' and 'divMod''. They are
-- constrained to 'RealFrac' (base's are 'Real', which also admits the
-- integral types), and the fixed-precision 'Fixed' types are not provided.
module Data.Fixed
  ( div'
  , mod'
  , divMod'
  ) where

-- | Generalisation of 'div' to real fractions: the floor of the quotient.
--
-- >>> div' 7.5 2 :: Int
-- 3
div' :: (RealFrac a, Integral b) => a -> a -> b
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
    f = div' n d :: Int

-- | 'div'' and 'mod'' together.
divMod' :: (RealFrac a, Integral b) => a -> a -> (b, a)
divMod' n d = (f, n - fromIntegral f * d)
  where
    f = div' n d
