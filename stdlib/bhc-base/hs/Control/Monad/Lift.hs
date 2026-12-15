-- |
-- Module      : Control.Monad.Lift
-- Description : liftM3..liftM5 and liftA3, for Control.Monad and Control.Applicative
-- License     : BSD-3-Clause
--
-- The lifting functions of more than two arguments, as base defines them.
-- An @import Control.Monad@ or @import Control.Applicative@ brings these in
-- (the rest of those modules is builtin).
module Control.Monad.Lift
  ( liftM3
  , liftM4
  , liftM5
  , liftA3
  ) where

-- | A function of three arguments lifted into a monad.
liftM3 :: Monad m => (a1 -> a2 -> a3 -> r) -> m a1 -> m a2 -> m a3 -> m r
liftM3 f m1 m2 m3 = do
  x1 <- m1
  x2 <- m2
  x3 <- m3
  return (f x1 x2 x3)

-- | A function of four arguments lifted into a monad.
liftM4 :: Monad m => (a1 -> a2 -> a3 -> a4 -> r) -> m a1 -> m a2 -> m a3 -> m a4 -> m r
liftM4 f m1 m2 m3 m4 = do
  x1 <- m1
  x2 <- m2
  x3 <- m3
  x4 <- m4
  return (f x1 x2 x3 x4)

-- | A function of five arguments lifted into a monad.
liftM5
  :: Monad m
  => (a1 -> a2 -> a3 -> a4 -> a5 -> r) -> m a1 -> m a2 -> m a3 -> m a4 -> m a5 -> m r
liftM5 f m1 m2 m3 m4 m5 = do
  x1 <- m1
  x2 <- m2
  x3 <- m3
  x4 <- m4
  x5 <- m5
  return (f x1 x2 x3 x4 x5)

-- | A function of three arguments lifted into an applicative functor.
liftA3 :: Applicative f => (a -> b -> c -> d) -> f a -> f b -> f c -> f d
liftA3 f a b c = f <$> a <*> b <*> c
