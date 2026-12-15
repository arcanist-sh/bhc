-- |
-- Module      : Data.Functor.Const
-- Description : The constant functor
-- License     : BSD-3-Clause
--
-- Part of BHC's base library. @Control.Applicative@ re-exports 'Const'.
module Data.Functor.Const
  ( Const (..)
  ) where

import Data.Bifunctor (Bifunctor (..))

-- | A functor that holds an @a@ and ignores its second parameter.
newtype Const a b = Const { getConst :: a }

instance Functor (Const m) where
  fmap _ (Const v) = Const v

instance Foldable (Const m) where
  foldr _ z _ = z

instance Traversable (Const m) where
  traverse _ (Const v) = pure (Const v)

instance Monoid m => Applicative (Const m) where
  pure _ = Const mempty
  Const f <*> Const v = Const (f <> v)

instance Bifunctor Const where
  bimap f _ (Const a) = Const (f a)
  first f (Const a) = Const (f a)
  second _ (Const a) = Const a

instance Eq a => Eq (Const a b) where
  Const a == Const b = a == b

instance Ord a => Ord (Const a b) where
  compare (Const a) (Const b) = compare a b

instance Show a => Show (Const a b) where
  show (Const a) = "Const " ++ argument (show a)
    where
      argument s = case s of
        (c : _) | c == '-' || ' ' `elem` s -> "(" ++ s ++ ")"
        _ -> s
