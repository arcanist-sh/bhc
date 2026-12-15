-- |
-- Module      : Data.Functor.Sum
-- Description : Sums of functors
-- License     : BSD-3-Clause
--
-- base's 'Sum': a value of either functor.
--
-- = Differences from base
--
-- bhc does not yet pass 'Functor', 'Foldable' or 'Traversable'
-- dictionaries at a type variable, so these instances, which use @f@'s and
-- @g@'s, do not yet work at run time (an @fmap@ over one crashes). The
-- module is here so that code mentioning the type compiles.
module Data.Functor.Sum
  ( Sum (..)
  ) where

import Data.Functor.Classes

-- | A value of @f a@ or of @g a@.
data Sum f g a = InL (f a) | InR (g a)

instance (Functor f, Functor g) => Functor (Sum f g) where
  fmap h (InL x) = InL (fmap h x)
  fmap h (InR y) = InR (fmap h y)

instance (Foldable f, Foldable g) => Foldable (Sum f g) where
  foldr h z (InL x) = foldr h z x
  foldr h z (InR y) = foldr h z y

instance (Traversable f, Traversable g) => Traversable (Sum f g) where
  traverse h (InL x) = fmap InL (traverse h x)
  traverse h (InR y) = fmap InR (traverse h y)

instance (Eq1 f, Eq1 g) => Eq1 (Sum f g) where
  liftEq eq (InL x) (InL y) = liftEq eq x y
  liftEq eq (InR x) (InR y) = liftEq eq x y
  liftEq _ _ _ = False

instance (Ord1 f, Ord1 g) => Ord1 (Sum f g) where
  liftCompare cmp (InL x) (InL y) = liftCompare cmp x y
  liftCompare _ (InL _) (InR _) = LT
  liftCompare _ (InR _) (InL _) = GT
  liftCompare cmp (InR x) (InR y) = liftCompare cmp x y

instance (Show1 f, Show1 g) => Show1 (Sum f g) where
  liftShowsPrec sp sl d (InL x) = showsUnaryWith (liftShowsPrec sp sl) "InL" d x
  liftShowsPrec sp sl d (InR y) = showsUnaryWith (liftShowsPrec sp sl) "InR" d y

-- As in base: through the lifted classes, not @Eq (f a)@.
instance (Eq1 f, Eq1 g, Eq a) => Eq (Sum f g a) where
  (==) = eq1

instance (Ord1 f, Ord1 g, Ord a) => Ord (Sum f g a) where
  compare = compare1

instance (Show1 f, Show1 g, Show a) => Show (Sum f g a) where
  showsPrec = showsPrec1
