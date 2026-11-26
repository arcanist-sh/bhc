-- |
-- Module      : Data.Array.IArray
-- Description : Immutable arrays, overloaded over the array type
-- License     : BSD-3-Clause
--
-- The @array@ package's @Data.Array.IArray@: the array functions over any
-- 'IArray' type, boxed 'Array' or unboxed @UArray@ ("Data.Array.Unboxed").
module Data.Array.IArray
  ( IArray (..)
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
import Data.Ix (Ix (..))

infixl 9 !, //

-- | Immutable array types: each is a boxed 'Array' underneath, converted
-- in and out (an unboxed array forces its elements on the way in).
class IArray a e where
  -- | The boxed array behind the array.
  toBoxed :: a i e -> Array i e
  -- | The array of a boxed array.
  fromBoxed :: Array i e -> a i e

instance IArray Array e where
  toBoxed a = a
  fromBoxed a = a

-- | See 'A.array'.
array :: (IArray a e, Ix i) => (i, i) -> [(i, e)] -> a i e
array b ies = fromBoxed (A.array b ies)

-- | See 'A.listArray'.
listArray :: (IArray a e, Ix i) => (i, i) -> [e] -> a i e
listArray b es = fromBoxed (A.listArray b es)

-- | See 'A.accumArray'.
accumArray :: (IArray a e, Ix i) => (e -> e' -> e) -> e -> (i, i) -> [(i, e')] -> a i e
accumArray f z b ies = fromBoxed (A.accumArray f z b ies)

-- | See 'A.!'.
(!) :: (IArray a e, Ix i) => a i e -> i -> e
(!) a i = toBoxed a A.! i

-- | See 'A.bounds'.
bounds :: (IArray a e, Ix i) => a i e -> (i, i)
bounds a = A.bounds (toBoxed a)

-- | See 'A.numElements'.
numElements :: (IArray a e, Ix i) => a i e -> Int
numElements a = A.numElements (toBoxed a)

-- | See 'A.indices'.
indices :: (IArray a e, Ix i) => a i e -> [i]
indices a = A.indices (toBoxed a)

-- | See 'A.elems'.
elems :: (IArray a e, Ix i) => a i e -> [e]
elems a = A.elems (toBoxed a)

-- | See 'A.assocs'.
assocs :: (IArray a e, Ix i) => a i e -> [(i, e)]
assocs a = A.assocs (toBoxed a)

-- | See 'A.//'.
(//) :: (IArray a e, Ix i) => a i e -> [(i, e)] -> a i e
(//) a ies = fromBoxed (toBoxed a A.// ies)

-- | See 'A.accum'.
accum :: (IArray a e, Ix i) => (e -> e' -> e) -> a i e -> [(i, e')] -> a i e
accum f a ies = fromBoxed (A.accum f (toBoxed a) ies)

-- | Map a function over the elements, into another array type.
amap :: (IArray a e', IArray a e, Ix i) => (e' -> e) -> a i e' -> a i e
amap f a = fromBoxed (A.amap f (toBoxed a))

-- | See 'A.ixmap'.
ixmap :: (IArray a e, Ix i, Ix j) => (i, i) -> (i -> j) -> a j e -> a i e
ixmap b f a = fromBoxed (A.ixmap b f (toBoxed a))
