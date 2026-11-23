-- |
-- Module      : Control.Monad.Trans.Identity
-- Description : The identity monad transformer
-- License     : BSD-3-Clause
--
-- Part of BHC's transformers library (spec/BHC-BRIEF-0005).
module Control.Monad.Trans.Identity
  ( IdentityT (..)
  , mapIdentityT
  , liftCatch
  ) where

import Control.Monad.IO.Class (MonadIO (..))
import Control.Monad.Trans.Class (MonadTrans (..))

-- | The inner monad's computation, unchanged.
newtype IdentityT m a = IdentityT { runIdentityT :: m a }

instance Functor m => Functor (IdentityT m) where
  fmap f (IdentityT m) = IdentityT (fmap f m)

instance Monad m => Applicative (IdentityT m) where
  pure a = IdentityT (return a)
  IdentityT mf <*> IdentityT mx = IdentityT (mf >>= \f -> mx >>= \x -> return (f x))

instance Monad m => Monad (IdentityT m) where
  IdentityT m >>= k = IdentityT (m >>= \a -> runIdentityT (k a))

instance MonadTrans IdentityT where
  lift = IdentityT

instance MonadIO m => MonadIO (IdentityT m) where
  liftIO io = IdentityT (liftIO io)

-- | Transform the inner computation.
mapIdentityT :: (m a -> n b) -> IdentityT m a -> IdentityT n b
mapIdentityT f (IdentityT m) = IdentityT (f m)

-- | Lift a @catchE@-style operation to 'IdentityT'.
liftCatch :: (m a -> (e -> m a) -> m a) -> IdentityT m a -> (e -> IdentityT m a) -> IdentityT m a
liftCatch catchE (IdentityT m) h = IdentityT (catchE m (\e -> runIdentityT (h e)))
