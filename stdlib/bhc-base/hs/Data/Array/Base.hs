-- |
-- Module      : Data.Array.Base
-- Description : The overloaded immutable arrays, with access by position
-- License     : BSD-3-Clause
--
-- The immutable half of the @array@ package's @Data.Array.Base@:
-- "Data.Array.IArray" and "Data.Array.Unboxed", and 'unsafeAt'
-- (integer-logarithms reads its lookup tables with it). The mutable arrays
-- are in "Data.Array.MArray" and "Data.Array.ST".
module Data.Array.Base
  ( IArray (..)
  , UArray
  , Array
  , Ix (..)
  , array
  , listArray
  , accumArray
  , (!)
  , unsafeAt
  , bounds
  , numElements
  , indices
  , elems
  , assocs
  , (//)
  , accum
  , amap
  , ixmap
  ) where

import Data.Array.IArray
import Data.Array.Unboxed (UArray)
import qualified GHC.Arr as Arr

-- | The element at a position, counting from 0 in index order. Unlike the
-- @array@ package's this is checked.
--
-- ==== __Complexity__
--
-- * Time: O(log n)
unsafeAt :: (IArray a e, Ix i) => a i e -> Int -> e
unsafeAt a k = Arr.unsafeAt (toBoxed a) k
