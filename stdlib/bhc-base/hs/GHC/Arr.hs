-- |
-- Module      : GHC.Arr
-- Description : Immutable boxed arrays
-- License     : BSD-3-Clause
--
-- What "Data.Array" exports, and access by position ('unsafeAt'): immutable
-- arrays indexed by any 'Ix' type. The elements are held in an 'IntMap' keyed by the index's
-- position, so indexing is O(log n) where GHC's is O(1); construction and
-- bulk operations are O(n log n).
module GHC.Arr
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
  , unsafeAt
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

import qualified Data.IntMap as IM
import Data.Ix (Ix (..))

infixl 9 !, //

-- | An immutable array with indices of type @i@ and elements of type @e@.
--
-- Invariants: the map has exactly one entry for each position
-- @0 .. size-1@, @size == rangeSize bounds@, and the index list is
-- @range bounds@ (computed lazily when the array is built, so 'indices',
-- 'assocs' and the instances need no 'Ix' dictionary: bhc's @print@ cannot
-- supply one to a @Show@ instance).
data Array i e = MkArray (i, i) Int [i] (IM.IntMap e)

-- | An array from its bounds and position map.
mkArray :: Ix i => (i, i) -> IM.IntMap e -> Array i e
mkArray b m = MkArray b (rangeSize b) (range b) m

-- | The array with these bounds and the given (index, element) pairs; an
-- index missing from the list is an error when read, as in base.
array :: Ix i => (i, i) -> [(i, e)] -> Array i e
array b ies = mkArray b (IM.fromList [(index b i, e) | (i, e) <- ies])

-- | The array with these bounds whose elements are the list's, in index
-- order; a short list leaves the rest undefined.
listArray :: Ix i => (i, i) -> [e] -> Array i e
listArray b es = mkArray b (IM.fromList (zip [0 .. rangeSize b - 1] es))

-- | Accumulate the pairs' values into each index with the function,
-- starting from the initial value.
accumArray :: Ix i => (e -> a -> e) -> e -> (i, i) -> [(i, a)] -> Array i e
accumArray f z b ies =
  let start = IM.fromList [(k, z) | k <- [0 .. rangeSize b - 1]]
      step m (i, a) = IM.adjust (\e -> f e a) (index b i) m
   in mkArray b (foldl step start ies)

-- | The element at an index; an error outside the bounds.
(!) :: Ix i => Array i e -> i -> e
(!) (MkArray b _ _ m) i = case IM.lookup (index b i) m of
  Just e -> e
  Nothing -> error "(Array.!): undefined array element"

-- | The element at a position, counting from 0 in index order. Unlike GHC's
-- this is checked: a position outside the array is an error.
--
-- ==== __Complexity__
--
-- * Time: O(log n)
unsafeAt :: Array i e -> Int -> e
unsafeAt (MkArray _ _ _ m) k = case IM.lookup k m of
  Just e -> e
  Nothing -> error "unsafeAt: position outside the array"

-- | The bounds the array was built with.
bounds :: Array i e -> (i, i)
bounds (MkArray b _ _ _) = b

-- | The number of elements.
numElements :: Array i e -> Int
numElements (MkArray _ n _ _) = n

-- | The indices, in order.
indices :: Array i e -> [i]
indices (MkArray _ _ is _) = is

-- | The elements, in index order.
elems :: Array i e -> [e]
elems (MkArray _ _ _ m) = IM.elems m

-- | The (index, element) pairs, in index order.
assocs :: Array i e -> [(i, e)]
assocs a = zip (indices a) (elems a)

-- | The array with the pairs' elements replacing those at their indices.
(//) :: Ix i => Array i e -> [(i, e)] -> Array i e
(//) (MkArray b n is m) ies = MkArray b n is (foldl (\acc (i, e) -> IM.insert (index b i) e acc) m ies)

-- | Combine the pairs' values into the elements at their indices.
accum :: Ix i => (e -> a -> e) -> Array i e -> [(i, a)] -> Array i e
accum f (MkArray b n is m) ies =
  MkArray b n is (foldl (\acc (i, a) -> IM.adjust (\e -> f e a) (index b i) acc) m ies)

-- | The array over new bounds, each index mapped to an index of the old.
ixmap :: (Ix i, Ix j) => (i, i) -> (i -> j) -> Array j e -> Array i e
ixmap b f a = listArray b [a ! f i | i <- range b]

-- | Map a function over the elements.
amap :: (a -> b) -> Array i a -> Array i b
amap f (MkArray b n is m) = MkArray b n is (IM.map f m)

instance Functor (Array i) where
  fmap = amap

instance Foldable (Array i) where
  foldr f z a = foldr f z (elems a)
  length = numElements
  null a = numElements a == 0

-- The instances ask for no 'Ix' (base's do): see 'Array'.
instance (Eq i, Eq e) => Eq (Array i e) where
  a == b = bounds a == bounds b && elems a == elems b

instance (Ord i, Ord e) => Ord (Array i e) where
  compare a b = compare (assocs a) (assocs b)

instance (Show i, Show e) => Show (Array i e) where
  showsPrec p a =
    showParen (p > 10) $
      showString "array " . showsPrec 11 (bounds a) . showChar ' ' . showsPrec 11 (assocs a)
