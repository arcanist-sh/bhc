-- |
-- Module      : Data.Ix
-- Description : Index types for arrays
-- License     : BSD-3-Clause
--
-- The 'Ix' class of types that index arrays, without the unchecked methods
-- "GHC.Ix" exports.
module Data.Ix
  ( Ix (range, index, inRange, rangeSize)
  ) where

import GHC.Ix (Ix (..))
