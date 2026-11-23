-- |
-- Module      : Control.Monad.Trans.Cont
-- Description : The continuation monad transformer
-- License     : BSD-3-Clause
--
-- Part of BHC's transformers library (spec/BHC-BRIEF-0005).
module Control.Monad.Trans.Cont
  ( -- * The Cont monad
    Cont
  , cont
  , runCont
  , evalCont
  , reset
  , shift
    -- * The ContT transformer
  , ContT (..)
  , evalContT
  , mapContT
  , withContT
  , callCC
  , resetT
  , shiftT
  ) where

import Control.Monad.IO.Class (MonadIO (..))
import Control.Monad.Trans.Class (MonadTrans (..))
import Data.Functor.Identity (Identity (..))

-- | A computation that passes its result to a continuation, an action in
-- the inner monad producing the final answer @r@.
newtype ContT r m a = ContT { runContT :: (a -> m r) -> m r }

-- | A continuation monad over 'Identity'.
type Cont r = ContT r Identity

instance Functor (ContT r m) where
  fmap f (ContT c) = ContT (\k -> c (\a -> k (f a)))

instance Applicative (ContT r m) where
  pure a = ContT (\k -> k a)
  ContT cf <*> ContT cx = ContT (\k -> cf (\f -> cx (\x -> k (f x))))

instance Monad (ContT r m) where
  ContT c >>= f = ContT (\k -> c (\a -> runContT (f a) k))

instance MonadTrans (ContT r) where
  lift m = ContT (\k -> m >>= k)

instance MonadIO m => MonadIO (ContT r m) where
  liftIO io = lift (liftIO io)

-- | Run with 'return' as the final continuation.
evalContT :: Monad m => ContT r m r -> m r
evalContT c = runContT c return

-- | Transform the final answer.
mapContT :: (m r -> m r) -> ContT r m a -> ContT r m a
mapContT f c = ContT (\k -> f (runContT c k))

-- | Transform the continuation passed in.
withContT :: ((b -> m r) -> (a -> m r)) -> ContT r m a -> ContT r m b
withContT f c = ContT (\k -> runContT c (f k))

-- | Call with the current continuation: the function gets an escape that
-- abandons the rest of its computation.
callCC :: ((a -> ContT r m b) -> ContT r m a) -> ContT r m a
callCC f = ContT (\k -> runContT (f (\a -> ContT (\_ -> k a))) k)

-- | Delimit the continuations captured by 'shiftT'.
resetT :: Monad m => ContT r m r -> ContT r' m r
resetT c = lift (evalContT c)

-- | Capture the continuation up to the nearest 'resetT'.
shiftT :: Monad m => ((a -> m r) -> ContT r m r) -> ContT r m a
shiftT f = ContT (\k -> evalContT (f k))

cont :: ((a -> r) -> r) -> Cont r a
cont f = ContT (\k -> Identity (f (\a -> runIdentity (k a))))

runCont :: Cont r a -> (a -> r) -> r
runCont c k = runIdentity (runContT c (\a -> Identity (k a)))

evalCont :: Cont r r -> r
evalCont c = runIdentity (evalContT c)

reset :: Cont r r -> Cont r' r
reset = resetT

shift :: ((a -> r) -> Cont r r) -> Cont r a
shift f = shiftT (\k -> f (\a -> runIdentity (k a)))
