{-# LANGUAGE GeneralizedNewtypeDeriving #-}
-- |
-- Module      : Data.Functor.Identity
-- Description : The identity functor and monad
-- License     : BSD-3-Clause
--
-- Part of BHC's transformers library (spec/BHC-BRIEF-0005): ordinary Haskell,
-- compiled like any user module.
module Data.Functor.Identity
  ( Identity (..)
  ) where

import Data.String (IsString (..))

-- | The trivial monad: a computation that just yields its value.
newtype Identity a = Identity { runIdentity :: a }
  deriving
    ( Eq, Ord, Enum, Num, Real, Integral, Fractional, Floating, RealFrac
    , Semigroup, Monoid )

-- As in base, as if the constructor had no field name.
instance Show a => Show (Identity a) where
  showsPrec d (Identity a) = showParen (d > 10) (showString "Identity " . showsPrec 11 a)

instance Read a => Read (Identity a) where
  readsPrec d = readParen (d > 10) (\s ->
    [(Identity a, rest') | ("Identity", rest) <- lex s, (a, rest') <- readsPrec 11 rest])

instance IsString a => IsString (Identity a) where
  fromString s = Identity (fromString s)

instance Foldable Identity where
  foldr f z (Identity a) = f a z
  foldMap f (Identity a) = f a

instance Traversable Identity where
  traverse f (Identity a) = fmap Identity (f a)

instance Functor Identity where
  fmap f (Identity a) = Identity (f a)

instance Applicative Identity where
  pure = Identity
  Identity f <*> Identity a = Identity (f a)

instance Monad Identity where
  Identity a >>= k = k a
