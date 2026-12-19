-- |
-- Module      : Control.Applicative.Backwards
-- Description : An applicative whose effects run in reverse
-- License     : BSD-3-Clause
--
-- Part of BHC's transformers library (spec/BHC-BRIEF-0005): ordinary Haskell,
-- compiled like any user module.
module Control.Applicative.Backwards
  ( Backwards (..)
  ) where

import Control.Applicative (Alternative (..))

-- | The same functor, with an 'Applicative' instance that performs the
-- actions in the reverse order.
newtype Backwards f a = Backwards {forwards :: f a}

instance Show (f a) => Show (Backwards f a) where
  showsPrec d (Backwards x) = showParen (d >= 11) (showString "Backwards " . showsPrec 11 x)

instance Eq (f a) => Eq (Backwards f a) where
  Backwards x == Backwards y = x == y

instance Ord (f a) => Ord (Backwards f a) where
  compare (Backwards x) (Backwards y) = compare x y

instance Functor f => Functor (Backwards f) where
  fmap f (Backwards a) = Backwards (fmap f a)

-- | Runs the argument's effects before the function's.
instance Applicative f => Applicative (Backwards f) where
  pure a = Backwards (pure a)
  Backwards f <*> Backwards a = Backwards (fmap (\x g -> g x) a <*> f)

-- | Tries alternatives in the same order as @f@.
instance Alternative f => Alternative (Backwards f) where
  empty = Backwards empty
  Backwards x <|> Backwards y = Backwards (x <|> y)

instance Foldable f => Foldable (Backwards f) where
  foldr f z (Backwards t) = foldr f z t

instance Traversable f => Traversable (Backwards f) where
  traverse f (Backwards t) = fmap Backwards (traverse f t)
