-- |
-- Module      : Data.Ord.Down
-- Description : Data.Ord's Down
-- License     : BSD-3-Clause
--
-- An import of @Data.Ord@ or @GHC.Exts@ also imports this (the companion
-- imports of @bhc-lower@).
module Data.Ord.Down
  ( Down (..)
  ) where

-- | The dual ordering: @compare (Down x) (Down y) = compare y x@.
newtype Down a = Down {getDown :: a}

instance Eq a => Eq (Down a) where
  Down x == Down y = x == y

instance Ord a => Ord (Down a) where
  compare (Down x) (Down y) = compare y x

instance Show a => Show (Down a) where
  showsPrec d (Down x) = showParen (d >= 11) (showString "Down " . showsPrec 11 x)

instance Functor Down where
  fmap f (Down x) = Down (f x)

instance Applicative Down where
  pure = Down
  Down f <*> Down x = Down (f x)

instance Monad Down where
  Down x >>= f = f x

instance Semigroup a => Semigroup (Down a) where
  Down x <> Down y = Down (x <> y)

instance Monoid a => Monoid (Down a) where
  mempty = Down mempty

instance Bounded a => Bounded (Down a) where
  minBound = Down maxBound
  maxBound = Down minBound
