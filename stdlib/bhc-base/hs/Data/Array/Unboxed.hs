-- |
-- Module      : Data.Array.Unboxed
-- Description : Immutable arrays with strict elements
-- License     : BSD-3-Clause
--
-- The @array@ package's @Data.Array.Unboxed@. A 'UArray' holds its
-- elements evaluated, as GHC's unboxed arrays do; it is represented as a
-- boxed array whose elements are forced when it is built, not as a flat
-- buffer.
module Data.Array.Unboxed
  ( UArray
  , IArray (..)
  , Array
  , Ix (..)
  , array
  , listArray
  , accumArray
  , (!)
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

import qualified Data.Array as A
import Data.Array (Array)
import Data.Array.IArray
import Data.Ix (Ix (..))

-- | An immutable array with evaluated elements.
newtype UArray i e = UArray (Array i e)

instance IArray UArray e where
  toBoxed (UArray a) = a
  fromBoxed a = foldr seq () (A.elems a) `seq` UArray a

instance (Eq i, Eq e) => Eq (UArray i e) where
  UArray a == UArray b = a == b

instance (Ord i, Ord e) => Ord (UArray i e) where
  compare (UArray a) (UArray b) = compare a b

instance (Show i, Show e) => Show (UArray i e) where
  showsPrec p (UArray a) = showsPrec p a
