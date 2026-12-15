-- |
-- Module      : Control.Monad.Trans.Select
-- Description : The selection monad transformer
-- License     : BSD-3-Clause
--
-- transformers' selection monad: a computation that chooses a value given
-- a way to rank (score) the candidates.
module Control.Monad.Trans.Select
  ( -- * The Select monad
    Select
  , select
  , runSelect
  , mapSelect
    -- * The SelectT transformer
  , SelectT (..)
  , runSelectT
  , mapSelectT
  ) where

import Control.Monad.IO.Class (MonadIO (..))
import Control.Monad.Trans.Class (MonadTrans (..))
import Data.Functor.Identity (Identity (..))

-- | A selection computation over monad @m@ with rankings of type @r@.
newtype SelectT r m a = SelectT ((a -> m r) -> m a)

-- | Selection over 'Identity'.
type Select r = SelectT r Identity

-- | Run a selection computation with a ranking.
runSelectT :: SelectT r m a -> (a -> m r) -> m a
runSelectT (SelectT g) = g

-- | A selection from a pure ranking function.
select :: ((a -> r) -> a) -> Select r a
select f = SelectT (\k -> Identity (f (runIdentity . k)))

-- | Run a pure selection.
runSelect :: Select r a -> (a -> r) -> a
runSelect m k = runIdentity (runSelectT m (Identity . k))

-- | Apply a function to the result.
mapSelect :: (a -> a) -> Select r a -> Select r a
mapSelect f = mapSelectT (Identity . f . runIdentity)

-- | Apply a function to the computation's result action.
mapSelectT :: (m a -> m a) -> SelectT r m a -> SelectT r m a
mapSelectT f m = SelectT (f . runSelectT m)

instance Functor m => Functor (SelectT r m) where
  fmap f (SelectT g) = SelectT (\k -> fmap f (g (k . f)))

instance Monad m => Applicative (SelectT r m) where
  pure a = SelectT (\_ -> return a)
  mf <*> mx = mf >>= \f -> fmap f mx

instance Monad m => Monad (SelectT r m) where
  SelectT g >>= f = SelectT (\k ->
    let h x = runSelectT (f x) k
    in g (\x -> h x >>= k) >>= h)

instance MonadTrans (SelectT r) where
  lift m = SelectT (\_ -> m)

instance MonadIO m => MonadIO (SelectT r m) where
  liftIO io = lift (liftIO io)
