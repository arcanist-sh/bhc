-- |
-- Module      : Control.Monad.Trans.Accum
-- Description : The accumulation monad transformer
-- License     : BSD-3-Clause
--
-- Part of BHC's transformers library (spec/BHC-BRIEF-0005). An 'AccumT'
-- computation can read everything accumulated so far ('look') and add to it
-- ('add').
module Control.Monad.Trans.Accum
  ( -- * The Accum monad
    Accum
  , runAccum
  , evalAccum
  , execAccum
    -- * The AccumT transformer
  , AccumT (..)
  , runAccumT
  , evalAccumT
  , execAccumT
  , mapAccumT
    -- * Operations
  , accum
  , look
  , looks
  , add
  ) where

import Control.Monad.IO.Class (MonadIO (..))
import Control.Monad.Trans.Class (MonadTrans (..))
import Data.Functor.Identity (Identity (..))

-- | Given what was accumulated before, an action producing a result and
-- what this computation adds.
newtype AccumT w m a = AccumT (w -> m (a, w))

-- | An accumulation monad over 'Identity'.
type Accum w = AccumT w Identity

instance Functor m => Functor (AccumT w m) where
  fmap f (AccumT g) = AccumT (\w -> fmap (\(a, w') -> (f a, w')) (g w))

instance (Monoid w, Monad m) => Applicative (AccumT w m) where
  pure a = AccumT (\_ -> return (a, mempty))
  mf <*> mx = mf >>= \f -> fmap f mx

instance (Monoid w, Monad m) => Monad (AccumT w m) where
  AccumT m >>= k = AccumT (\w ->
    m w >>= \(a, w1) ->
      runAccumT (k a) (w <> w1) >>= \(b, w2) ->
        return (b, w1 <> w2))

instance Monoid w => MonadTrans (AccumT w) where
  lift m = AccumT (\_ -> m >>= \a -> return (a, mempty))

instance (Monoid w, MonadIO m) => MonadIO (AccumT w m) where
  liftIO io = lift (liftIO io)

-- | Run from what was accumulated before; the result and what was added.
runAccumT :: AccumT w m a -> w -> m (a, w)
runAccumT (AccumT f) = f

-- | The result of an 'AccumT' computation.
evalAccumT :: (Monad m, Monoid w) => AccumT w m a -> w -> m a
evalAccumT m w = runAccumT m w >>= \(a, _) -> return a

-- | What an 'AccumT' computation added.
execAccumT :: (Monad m, Monoid w) => AccumT w m a -> w -> m w
execAccumT m w = runAccumT m w >>= \(_, w') -> return w'

-- | Transform the inner action.
mapAccumT :: (m (a, w) -> n (b, w)) -> AccumT w m a -> AccumT w n b
mapAccumT f m = AccumT (\w -> f (runAccumT m w))

runAccum :: Accum w a -> w -> (a, w)
runAccum m w = runIdentity (runAccumT m w)

evalAccum :: Monoid w => Accum w a -> w -> a
evalAccum m w = fst (runAccum m w)

execAccum :: Accum w a -> w -> w
execAccum m w = snd (runAccum m w)

-- | Embed an accumulation step.
accum :: Monad m => (w -> (a, w)) -> AccumT w m a
accum f = AccumT (\w -> return (f w))

-- | Everything accumulated so far.
look :: (Monoid w, Monad m) => AccumT w m w
look = AccumT (\w -> return (w, mempty))

-- | A projection of everything accumulated so far.
looks :: (Monoid w, Monad m) => (w -> a) -> AccumT w m a
looks f = AccumT (\w -> return (f w, mempty))

-- | Add to the accumulation.
add :: Monad m => w -> AccumT w m ()
add w = AccumT (\_ -> return ((), w))
