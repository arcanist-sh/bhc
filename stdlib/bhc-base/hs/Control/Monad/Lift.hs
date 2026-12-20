-- |
-- Module      : Control.Monad.Lift
-- Description : Functions of Control.Monad, Control.Applicative, Data.Functor and Data.Foldable
-- License     : BSD-3-Clause
--
-- The lifting functions of several arguments, 'mfilter', 'mapAndUnzipM', the
-- monadic folds and the functor operators, as base defines them.
-- An import of one of the modules they belong to brings these in (the rest of
-- those modules is builtin).
module Control.Monad.Lift
  ( liftM2
  , liftM3
  , liftM4
  , liftM5
  , liftA3
  , mfilter
  , mapAndUnzipM
  , foldrM
  , foldlM
  , (<&>)
  , ($>)
  , (<$!>)
  , (<**>)
  ) where

import Control.Monad (MonadPlus (..))

infixl 1 <&>
infixl 4 $>, <$!>, <**>

-- | A function of two arguments lifted into a monad.
liftM2 :: Monad m => (a1 -> a2 -> r) -> m a1 -> m a2 -> m r
liftM2 f m1 m2 = do
  x1 <- m1
  x2 <- m2
  return (f x1 x2)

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

-- | The results that satisfy the predicate; 'mzero' in place of one that
-- does not.
mfilter :: MonadPlus m => (a -> Bool) -> m a -> m a
mfilter p ma = do
  a <- ma
  if p a then return a else mzero

-- | Run the action for each element, and unzip the results.
mapAndUnzipM :: Monad m => (a -> m (b, c)) -> [a] -> m ([b], [c])
mapAndUnzipM f xs = unzip <$> traverse f xs

-- | A monadic fold from the right.
foldrM :: (Foldable t, Monad m) => (a -> b -> m b) -> b -> t a -> m b
foldrM f z0 xs = foldl c return xs z0
  where
    c k x z = f x z >>= k

-- | A monadic fold from the left.
foldlM :: (Foldable t, Monad m) => (b -> a -> m b) -> b -> t a -> m b
foldlM f z0 xs = foldr c return xs z0
  where
    c x k z = f z x >>= k

-- | 'fmap' with its arguments flipped.
(<&>) :: Functor f => f a -> (a -> b) -> f b
as <&> f = fmap f as

-- | Replace every result with the value.
($>) :: Functor f => f a -> b -> f b
as $> b = fmap (\_ -> b) as

-- | 'fmap' that evaluates the result of the function in the monad.
(<$!>) :: Monad m => (a -> b) -> m a -> m b
f <$!> m = do
  x <- m
  let z = f x
  z `seq` return z

-- | '<*>' with its arguments flipped; the effects keep their order.
(<**>) :: Applicative f => f a -> f (a -> b) -> f b
a <**> f = (\x g -> g x) <$> a <*> f
