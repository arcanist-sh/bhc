-- |
-- Module      : Data.Foldable1
-- Description : Non-empty data structures that can be folded
-- License     : BSD-3-Clause
--
-- base's class of structures with at least one element, which fold through a
-- 'Semigroup' without needing a 'Monoid' (@since base-4.18@).
module Data.Foldable1
  ( Foldable1 (..)
  , foldr1
  , foldr1'
  , foldl1
  , foldl1'
  , intercalate1
  , foldrM1
  , foldlM1
  , foldrMapM1
  , foldlMapM1
  , maximumBy
  , minimumBy
  ) where

import Data.Complex (Complex (..))
import Data.Functor.Identity (Identity (..))
import Data.List.NonEmpty (NonEmpty (..))
import qualified Data.List.NonEmpty as NE
import Data.Semigroup
  ( Dual (..)
  , First (..)
  , Last (..)
  , Max (..)
  , Min (..)
  , Product (..)
  , Sum (..)
  )
import Prelude hiding (foldl1, foldr1, head, last, maximum, minimum)

-- | Structures with at least one element. Minimal: 'foldMap1' or 'foldrMap1'
-- or 'toNonEmpty'.
class Foldable t => Foldable1 t where
  -- | Combine the elements with their '<>'.
  fold1 :: Semigroup m => t m -> m
  fold1 t = foldMap1 id t

  -- | Map each element into a semigroup and combine the results.
  foldMap1 :: Semigroup m => (a -> m) -> t a -> m
  foldMap1 f t = foldrMap1 f (\a m -> f a <> m) t

  -- | 'foldMap1' from the left, strict in the accumulator.
  foldMap1' :: Semigroup m => (a -> m) -> t a -> m
  foldMap1' f t = foldlMap1' f (\m a -> m <> f a) t

  -- | The elements, in order.
  toNonEmpty :: t a -> NonEmpty a
  toNonEmpty t = foldrMap1 (\a -> a :| []) (\a (b :| bs) -> a :| (b : bs)) t

  maximum :: Ord a => t a -> a
  maximum t = foldl1' max t

  minimum :: Ord a => t a -> a
  minimum t = foldl1' min t

  head :: t a -> a
  head t = case toNonEmpty t of x :| _ -> x

  last :: t a -> a
  last t = foldlMap1 id (\_ x -> x) t

  -- | Right fold, the last element mapped by the first function.
  foldrMap1 :: (a -> b) -> (a -> b -> b) -> t a -> b
  foldrMap1 f g t = case toNonEmpty t of
    x :| xs -> foldrMapList f g x xs

  foldlMap1' :: (a -> b) -> (b -> a -> b) -> t a -> b
  foldlMap1' f g t = case toNonEmpty t of
    x :| xs -> let z = f x in z `seq` foldlList' g z xs

  -- | Left fold, the first element mapped by the first function.
  foldlMap1 :: (a -> b) -> (b -> a -> b) -> t a -> b
  foldlMap1 f g t = case toNonEmpty t of
    x :| xs -> foldl g (f x) xs

  foldrMap1' :: (a -> b) -> (a -> b -> b) -> t a -> b
  foldrMap1' f g t = case NE.reverse (toNonEmpty t) of
    x :| xs -> let z = f x in z `seq` foldlList' (\b a -> g a b) z xs

foldrMapList :: (a -> b) -> (a -> b -> b) -> a -> [a] -> b
foldrMapList f _ x [] = f x
foldrMapList f g x (y : ys) = g x (foldrMapList f g y ys)

foldlList' :: (b -> a -> b) -> b -> [a] -> b
foldlList' _ z [] = z
foldlList' g z (x : xs) = let z' = g z x in z' `seq` foldlList' g z' xs

foldr1 :: Foldable1 t => (a -> a -> a) -> t a -> a
foldr1 f t = foldrMap1 id f t

foldr1' :: Foldable1 t => (a -> a -> a) -> t a -> a
foldr1' f t = foldrMap1' id f t

foldl1 :: Foldable1 t => (a -> a -> a) -> t a -> a
foldl1 f t = foldlMap1 id f t

foldl1' :: Foldable1 t => (a -> a -> a) -> t a -> a
foldl1' f t = foldlMap1' id f t

-- | The elements combined, with a separator between them.
intercalate1 :: (Foldable1 t, Semigroup m) => m -> t m -> m
intercalate1 sep t = foldr1 (\a b -> a <> (sep <> b)) t

foldrM1 :: (Foldable1 t, Monad m) => (a -> a -> m a) -> t a -> m a
foldrM1 f t = foldrMapM1 return f t

foldrMapM1 :: (Foldable1 t, Monad m) => (a -> m b) -> (a -> b -> m b) -> t a -> m b
foldrMapM1 g f t = case toNonEmpty t of
  x :| xs -> go x xs
 where
  go e [] = g e
  go e (y : ys) = go y ys >>= f e

foldlM1 :: (Foldable1 t, Monad m) => (a -> a -> m a) -> t a -> m a
foldlM1 f t = foldlMapM1 return f t

foldlMapM1 :: (Foldable1 t, Monad m) => (a -> m b) -> (b -> a -> m b) -> t a -> m b
foldlMapM1 g f t = case toNonEmpty t of
  x :| xs -> g x >>= \y -> go y xs
 where
  go y [] = return y
  go y (z : zs) = f y z >>= \y' -> go y' zs

-- | The largest element by the comparison; the last of several.
maximumBy :: Foldable1 t => (a -> a -> Ordering) -> t a -> a
maximumBy cmp t = foldl1' (\x y -> case cmp x y of { GT -> x; _ -> y }) t

-- | The smallest element by the comparison; the first of several.
minimumBy :: Foldable1 t => (a -> a -> Ordering) -> t a -> a
minimumBy cmp t = foldl1' (\x y -> case cmp x y of { GT -> y; _ -> x }) t

instance Foldable1 NonEmpty where
  toNonEmpty t = t

instance Foldable1 Identity where
  toNonEmpty (Identity a) = a :| []

instance Foldable1 Complex where
  toNonEmpty (x :+ y) = x :| [y]

instance Foldable1 ((,) a) where
  toNonEmpty (_, y) = y :| []

instance Foldable1 Dual where
  toNonEmpty (Dual a) = a :| []

instance Foldable1 Sum where
  toNonEmpty (Sum a) = a :| []

instance Foldable1 Product where
  toNonEmpty (Product a) = a :| []

instance Foldable1 Min where
  toNonEmpty (Min a) = a :| []

instance Foldable1 Max where
  toNonEmpty (Max a) = a :| []

instance Foldable1 First where
  toNonEmpty (First a) = a :| []

instance Foldable1 Last where
  toNonEmpty (Last a) = a :| []
