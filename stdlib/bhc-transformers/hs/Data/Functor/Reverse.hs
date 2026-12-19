-- |
-- Module      : Data.Functor.Reverse
-- Description : A functor whose elements are visited in reverse
-- License     : BSD-3-Clause
--
-- Part of BHC's transformers library (spec/BHC-BRIEF-0005): ordinary Haskell,
-- compiled like any user module.
module Data.Functor.Reverse
  ( Reverse (..)
  ) where

import Control.Applicative (Alternative (..))
import Control.Applicative.Backwards (Backwards (..))

-- | The same functor, with 'Foldable' and 'Traversable' instances that
-- process the elements in the reverse order.
newtype Reverse f a = Reverse {getReverse :: f a}

instance Show (f a) => Show (Reverse f a) where
  showsPrec d (Reverse x) = showParen (d >= 11) (showString "Reverse " . showsPrec 11 x)

instance Eq (f a) => Eq (Reverse f a) where
  Reverse x == Reverse y = x == y

instance Ord (f a) => Ord (Reverse f a) where
  compare (Reverse x) (Reverse y) = compare x y

instance Functor f => Functor (Reverse f) where
  fmap f (Reverse a) = Reverse (fmap f a)

instance Applicative f => Applicative (Reverse f) where
  pure a = Reverse (pure a)
  Reverse f <*> Reverse a = Reverse (f <*> a)

instance Alternative f => Alternative (Reverse f) where
  empty = Reverse empty
  Reverse x <|> Reverse y = Reverse (x <|> y)

instance Monad m => Monad (Reverse m) where
  m >>= f = Reverse (getReverse m >>= getReverse . f)

-- | Folds from right to left.
instance Foldable f => Foldable (Reverse f) where
  foldr f z (Reverse t) = foldl (flip f) z t

-- | Traverses from right to left.
instance Traversable f => Traversable (Reverse f) where
  traverse f (Reverse t) = fmap Reverse (forwards (traverse (Backwards . f) t))
