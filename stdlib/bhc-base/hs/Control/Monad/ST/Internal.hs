-- |
-- Module      : Control.Monad.ST.Internal
-- Description : The strict state-thread monad
-- License     : BSD-3-Clause
--
-- Part of BHC's base library. An 'ST' computation is an 'IO' action that
-- touches only references it created itself, so 'runST' can run it where a
-- pure value is wanted: the @s@ parameter, quantified in 'runST''s type,
-- keeps those references from escaping.
module Control.Monad.ST.Internal
  ( ST (..)
  , RealWorld
  , runST
  , fixST
  , stToIO
  , ioToST
  , unsafeIOToST
  , unsafeSTToIO
  , unsafeInterleaveST
  , STRef (..)
  , newSTRef
  , readSTRef
  , writeSTRef
  , modifySTRef
  , modifySTRef'
  ) where

import Data.IORef
import System.IO.Unsafe (unsafePerformIO)

-- | A state thread: an action on references private to it.
newtype ST s a = ST (IO a)

-- | The state thread of 'IO'.
data RealWorld

unST :: ST s a -> IO a
unST (ST io) = io

instance Functor (ST s) where
  fmap f (ST io) = ST (fmap f io)

instance Applicative (ST s) where
  pure x = ST (return x)
  ST mf <*> ST mx = ST (mf >>= \f -> mx >>= \x -> return (f x))

instance Monad (ST s) where
  ST m >>= k = ST (m >>= \a -> unST (k a))

-- | Run a state thread and return its result.
runST :: (forall s. ST s a) -> a
runST (ST io) = unsafePerformIO io

-- | The fixed point of a state-thread computation.
fixST :: (a -> ST s a) -> ST s a
fixST f = ST (let x = unsafePerformIO (unST (f x)) in x `seq` return x)

-- | Run a state thread of 'RealWorld' in 'IO'.
stToIO :: ST RealWorld a -> IO a
stToIO (ST io) = io

-- | An 'IO' action as a state thread of 'RealWorld'.
ioToST :: IO a -> ST RealWorld a
ioToST = ST

-- | Run an 'IO' action in any state thread. Safe only for an action whose
-- effects the thread does not observe.
unsafeIOToST :: IO a -> ST s a
unsafeIOToST = ST

-- | Run any state thread in 'IO'.
unsafeSTToIO :: ST s a -> IO a
unsafeSTToIO (ST io) = io

-- | Defer a state-thread computation until its result is demanded: the
-- result is a thunk that runs it when forced.
unsafeInterleaveST :: ST s a -> ST s a
unsafeInterleaveST (ST io) = ST (return (unsafePerformIO io))

-- | A mutable reference in state thread @s@.
newtype STRef s a = STRef (IORef a)

newSTRef :: a -> ST s (STRef s a)
newSTRef x = ST (fmap STRef (newIORef x))

readSTRef :: STRef s a -> ST s a
readSTRef (STRef r) = ST (readIORef r)

writeSTRef :: STRef s a -> a -> ST s ()
writeSTRef (STRef r) x = ST (writeIORef r x)

modifySTRef :: STRef s a -> (a -> a) -> ST s ()
modifySTRef (STRef r) f = ST (modifyIORef r f)

modifySTRef' :: STRef s a -> (a -> a) -> ST s ()
modifySTRef' (STRef r) f = ST (modifyIORef' r f)
