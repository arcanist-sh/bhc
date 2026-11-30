-- |
-- Module      : Data.Functor.Compose
-- Description : Composition of functors
-- License     : BSD-3-Clause
--
-- base's 'Compose': @f (g a)@ as a functor of @a@.
--
-- = Differences from base
--
-- bhc does not yet pass 'Functor', 'Foldable' or 'Traversable'
-- dictionaries at a type variable, so these instances, which use @f@'s and
-- @g@'s, do not yet work at run time (an @fmap@ over one crashes). The
-- module is here so that code mentioning the type compiles.
module Data.Functor.Compose
  ( Compose (..)
  ) where

import Data.Functor.Classes

-- | The composition of two functors.
newtype Compose f g a = Compose {getCompose :: f (g a)}

instance (Functor f, Functor g) => Functor (Compose f g) where
  fmap h (Compose x) = Compose (fmap (fmap h) x)

instance (Foldable f, Foldable g) => Foldable (Compose f g) where
  foldr h z (Compose x) = foldr (\ga acc -> foldr h acc ga) z x

instance (Traversable f, Traversable g) => Traversable (Compose f g) where
  traverse h (Compose x) = fmap Compose (traverse (traverse h) x)

instance (Applicative f, Applicative g) => Applicative (Compose f g) where
  pure x = Compose (pure (pure x))
  Compose h <*> Compose x = Compose (fmap (<*>) h <*> x)

instance (Eq1 f, Eq1 g) => Eq1 (Compose f g) where
  liftEq eq (Compose x) (Compose y) = liftEq (liftEq eq) x y

instance (Ord1 f, Ord1 g) => Ord1 (Compose f g) where
  liftCompare cmp (Compose x) (Compose y) = liftCompare (liftCompare cmp) x y

instance (Show1 f, Show1 g) => Show1 (Compose f g) where
  liftShowsPrec sp sl d (Compose x) =
    showsUnaryWith (liftShowsPrec (liftShowsPrec sp sl) (liftShowList sp sl)) "Compose" d x

-- As in base: through the lifted classes, not @Eq (f (g a))@.
instance (Eq1 f, Eq1 g, Eq a) => Eq (Compose f g a) where
  (==) = eq1

instance (Ord1 f, Ord1 g, Ord a) => Ord (Compose f g a) where
  compare = compare1

instance (Show1 f, Show1 g, Show a) => Show (Compose f g a) where
  showsPrec = showsPrec1
