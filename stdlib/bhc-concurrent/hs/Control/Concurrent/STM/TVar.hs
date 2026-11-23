-- |
-- Module      : Control.Concurrent.STM.TVar
-- Description : Transactional variables
-- License     : BSD-3-Clause
--
-- Part of BHC's stm library: the stm package's API, BHC's implementation.
-- @mkWeakTVar@ is missing: BHC has no weak pointers.
module Control.Concurrent.STM.TVar
  ( TVar
  , newTVar
  , newTVarIO
  , readTVar
  , readTVarIO
  , writeTVar
  , modifyTVar
  , modifyTVar'
  , stateTVar
  , swapTVar
  , registerDelay
  ) where

import Control.Concurrent (forkIO, threadDelay)
import Control.Monad.STM.Internal

-- | Apply a function to the contents of a 'TVar' (lazily).
modifyTVar :: TVar a -> (a -> a) -> STM ()
modifyTVar var f = do
  x <- readTVar var
  writeTVar var (f x)

-- | Apply a function to the contents of a 'TVar', evaluating the result.
modifyTVar' :: TVar a -> (a -> a) -> STM ()
modifyTVar' var f = do
  x <- readTVar var
  writeTVar var $! f x

-- | Update a 'TVar' with a function that also returns a result.
stateTVar :: TVar s -> (s -> (a, s)) -> STM a
stateTVar var f = do
  s <- readTVar var
  let (a, s') = f s
  writeTVar var s'
  return a

-- | Write a new value and return the old one.
swapTVar :: TVar a -> a -> STM a
swapTVar var new = do
  old <- readTVar var
  writeTVar var new
  return old

-- | A 'TVar' that becomes 'True' after the given number of microseconds.
registerDelay :: Int -> IO (TVar Bool)
registerDelay micros = do
  var <- newTVarIO False
  _ <- forkIO (threadDelay micros >> atomically (writeTVar var True))
  return var
