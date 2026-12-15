-- |
-- Module      : Control.Monad.ST.Lazy
-- Description : The lazy state-thread monad
-- License     : BSD-3-Clause
--
-- base's lazy 'ST': a type of its own, converted to and from the strict
-- one by 'strictToLazyST' and 'lazyToStrictST'.
--
-- = Differences from base
--
-- The actions run in order when the result is demanded, as strict 'ST's
-- do; a computation that relies on lazy 'ST' to leave a later action
-- unrun (an infinite loop whose prefix is consumed) does not terminate.
module Control.Monad.ST.Lazy
  ( ST
  , RealWorld
  , runST
  , fixST
  , strictToLazyST
  , lazyToStrictST
  , stToIO
  ) where

import qualified Control.Monad.ST.Internal as S
import Control.Monad.ST.Internal (RealWorld)

-- | A lazy state thread.
newtype ST s a = LazyST (S.ST s a)

instance Functor (ST s) where
  fmap f (LazyST m) = LazyST (fmap f m)

instance Applicative (ST s) where
  pure x = LazyST (pure x)
  LazyST mf <*> LazyST mx = LazyST (mf <*> mx)

instance Monad (ST s) where
  LazyST m >>= k = LazyST (m >>= \a -> lazyToStrictST (k a))

-- | Run a lazy state thread.
runST :: (forall s. ST s a) -> a
runST (LazyST m) = S.runST m

-- | The fixed point of a lazy state-thread computation.
fixST :: (a -> ST s a) -> ST s a
fixST f = LazyST (S.fixST (\x -> lazyToStrictST (f x)))

-- | A strict state thread as a lazy one.
strictToLazyST :: S.ST s a -> ST s a
strictToLazyST = LazyST

-- | A lazy state thread as a strict one.
lazyToStrictST :: ST s a -> S.ST s a
lazyToStrictST (LazyST m) = m

-- | Run a lazy state thread of 'RealWorld' in 'IO'.
stToIO :: ST RealWorld a -> IO a
stToIO (LazyST m) = S.stToIO m
