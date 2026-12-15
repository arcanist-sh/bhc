-- |
-- Module      : Data.Functor.Product
-- Description : Products of functors
-- License     : BSD-3-Clause
--
-- base's 'Product': a value of both functors.
--
-- = Differences from base
--
-- bhc does not yet pass 'Functor', 'Foldable' or 'Traversable'
-- dictionaries at a type variable, so these instances, which use @f@'s and
-- @g@'s, do not yet work at run time (an @fmap@ over one crashes). The
-- module is here so that code mentioning the type compiles.
module Data.Functor.Product
  ( Product (..)
  ) where

import Data.Functor.Classes

-- | A value of @f a@ and one of @g a@.
data Product f g a = Pair (f a) (g a)

instance (Functor f, Functor g) => Functor (Product f g) where
  fmap h (Pair x y) = Pair (fmap h x) (fmap h y)

instance (Foldable f, Foldable g) => Foldable (Product f g) where
  foldr h z (Pair x y) = foldr h (foldr h z y) x

instance (Traversable f, Traversable g) => Traversable (Product f g) where
  traverse h (Pair x y) = Pair <$> traverse h x <*> traverse h y

instance (Eq1 f, Eq1 g) => Eq1 (Product f g) where
  liftEq eq (Pair x1 y1) (Pair x2 y2) = liftEq eq x1 x2 && liftEq eq y1 y2

instance (Ord1 f, Ord1 g) => Ord1 (Product f g) where
  liftCompare cmp (Pair x1 y1) (Pair x2 y2) = liftCompare cmp x1 x2 <> liftCompare cmp y1 y2

instance (Show1 f, Show1 g) => Show1 (Product f g) where
  liftShowsPrec sp sl d (Pair x y) =
    showsBinaryWith (liftShowsPrec sp sl) (liftShowsPrec sp sl) "Pair" d x y

-- As in base: through the lifted classes, not @Eq (f a)@.
instance (Eq1 f, Eq1 g, Eq a) => Eq (Product f g a) where
  (==) = eq1

instance (Ord1 f, Ord1 g, Ord a) => Ord (Product f g a) where
  compare = compare1

instance (Show1 f, Show1 g, Show a) => Show (Product f g a) where
  showsPrec = showsPrec1
