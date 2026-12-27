-- |
-- Module      : Data.Array
-- Description : Immutable boxed arrays
-- License     : BSD-3-Clause
--
-- base's (the @array@ package's) @Data.Array@, defined in "GHC.Arr".
module Data.Array
  ( -- * Arrays
    Array
  , Ix (..)
    -- * Construction
  , array
  , listArray
  , accumArray
    -- * Access
  , (!)
  , bounds
  , numElements
  , indices
  , elems
  , assocs
    -- * Incremental updates
  , (//)
  , accum
    -- * Derived arrays
  , ixmap
  , amap
  ) where

import Data.Ix (Ix (..))
import GHC.Arr
