-- |
-- Module      : Data.Functor.Constant
-- Description : The constant functor
-- License     : BSD-3-Clause
--
-- Part of BHC's transformers library (spec/BHC-BRIEF-0005): ordinary Haskell,
-- compiled like any user module.
module Data.Functor.Constant
  ( Constant (..)
  ) where

-- | A functor that ignores its argument: @Constant a b@ holds an @a@.
newtype Constant a b = Constant {getConstant :: a}

instance Show a => Show (Constant a b) where
  showsPrec d (Constant a) = showParen (d >= 11) (showString "Constant " . showsPrec 11 a)

instance Eq a => Eq (Constant a b) where
  Constant a == Constant b = a == b

instance Ord a => Ord (Constant a b) where
  compare (Constant a) (Constant b) = compare a b

instance Functor (Constant a) where
  fmap _ (Constant a) = Constant a

instance Foldable (Constant a) where
  foldr _ z _ = z

instance Traversable (Constant a) where
  traverse _ (Constant a) = pure (Constant a)

-- | Combines the held values with their 'Monoid'.
instance Monoid a => Applicative (Constant a) where
  pure _ = Constant mempty
  Constant f <*> Constant x = Constant (f <> x)
