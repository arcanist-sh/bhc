-- |
-- Module      : Data.Bifunctor
-- Description : Functors of two arguments
-- License     : BSD-3-Clause
--
-- base's 'Bifunctor': a type constructor of two arguments mapped over both
-- at once ('bimap') or one at a time ('first', 'second'). An instance
-- defines 'bimap', or 'first' and 'second'.
module Data.Bifunctor
  ( Bifunctor (..)
  ) where

-- | Type constructors of two arguments that can be mapped over.
--
-- ==== __Laws__
--
-- @
-- bimap id id = id
-- first f = bimap f id
-- second g = bimap id g
-- bimap f g = first f . second g
-- @
class Bifunctor p where
  -- | Map over both arguments.
  bimap :: (a -> b) -> (c -> d) -> p a c -> p b d
  bimap f g x = first f (second g x)

  -- | Map over the first argument.
  first :: (a -> b) -> p a c -> p b c
  first f x = bimap f id x

  -- | Map over the second argument.
  second :: (b -> c) -> p a b -> p a c
  second g x = bimap id g x

instance Bifunctor (,) where
  bimap f g (a, b) = (f a, g b)

instance Bifunctor Either where
  bimap f _ (Left a) = Left (f a)
  bimap _ g (Right b) = Right (g b)

instance Bifunctor ((,,) x) where
  bimap f g (x, a, b) = (x, f a, g b)
