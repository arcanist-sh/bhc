-- |
-- Module      : Control.Applicative.Wrapped
-- Description : Control.Applicative's WrappedMonad
-- License     : BSD-3-Clause
--
-- An import of @Control.Applicative@ also imports this (the companion
-- imports of @bhc-lower@).
module Control.Applicative.Wrapped
  ( WrappedMonad (..)
  ) where

-- | A 'Monad' seen as an 'Applicative' (and 'Functor').
newtype WrappedMonad m a = WrapMonad {unwrapMonad :: m a}

instance Monad m => Functor (WrappedMonad m) where
  fmap f (WrapMonad v) = WrapMonad (v >>= \x -> return (f x))

instance Monad m => Applicative (WrappedMonad m) where
  pure = WrapMonad . return
  WrapMonad f <*> WrapMonad v = WrapMonad (f >>= \g -> v >>= \x -> return (g x))

instance Monad m => Monad (WrappedMonad m) where
  WrapMonad a >>= f = WrapMonad (a >>= \x -> unwrapMonad (f x))
