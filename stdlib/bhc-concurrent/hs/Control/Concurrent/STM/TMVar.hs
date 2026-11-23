-- |
-- Module      : Control.Concurrent.STM.TMVar
-- Description : Transactional MVars
-- License     : BSD-3-Clause
--
-- Part of BHC's stm library: the stm package's API, BHC's implementation.
-- @mkWeakTMVar@ is missing: BHC has no weak pointers.
module Control.Concurrent.STM.TMVar
  ( TMVar
  , newTMVar
  , newEmptyTMVar
  , newTMVarIO
  , newEmptyTMVarIO
  , takeTMVar
  , putTMVar
  , readTMVar
  , writeTMVar
  , tryReadTMVar
  , swapTMVar
  , tryTakeTMVar
  , tryPutTMVar
  , isEmptyTMVar
  ) where

import Control.Monad.STM.Internal

-- | A transactional 'Control.Concurrent.MVar.MVar': a box that is full or
-- empty.
newtype TMVar a = TMVar (TVar (Maybe a))

instance Eq (TMVar a) where
  TMVar a == TMVar b = a == b

newTMVar :: a -> STM (TMVar a)
newTMVar x = fmap TMVar (newTVar (Just x))

newEmptyTMVar :: STM (TMVar a)
newEmptyTMVar = fmap TMVar (newTVar Nothing)

newTMVarIO :: a -> IO (TMVar a)
newTMVarIO x = fmap TMVar (newTVarIO (Just x))

newEmptyTMVarIO :: IO (TMVar a)
newEmptyTMVarIO = fmap TMVar (newTVarIO Nothing)

-- | Take the value, retrying while the box is empty.
takeTMVar :: TMVar a -> STM a
takeTMVar (TMVar t) = do
  m <- readTVar t
  case m of
    Nothing -> retry
    Just x -> do
      writeTVar t Nothing
      return x

-- | Take the value if there is one.
tryTakeTMVar :: TMVar a -> STM (Maybe a)
tryTakeTMVar (TMVar t) = do
  m <- readTVar t
  case m of
    Nothing -> return Nothing
    Just x -> do
      writeTVar t Nothing
      return (Just x)

-- | Put a value, retrying while the box is full.
putTMVar :: TMVar a -> a -> STM ()
putTMVar (TMVar t) x = do
  m <- readTVar t
  case m of
    Nothing -> writeTVar t (Just x)
    Just _ -> retry

-- | Put a value if the box is empty; say whether it was.
tryPutTMVar :: TMVar a -> a -> STM Bool
tryPutTMVar (TMVar t) x = do
  m <- readTVar t
  case m of
    Nothing -> writeTVar t (Just x) >> return True
    Just _ -> return False

-- | Read the value without taking it, retrying while the box is empty.
readTMVar :: TMVar a -> STM a
readTMVar (TMVar t) = do
  m <- readTVar t
  case m of
    Nothing -> retry
    Just x -> return x

-- | Read the value without taking it, if there is one.
tryReadTMVar :: TMVar a -> STM (Maybe a)
tryReadTMVar (TMVar t) = readTVar t

-- | Replace the value, retrying while the box is empty; return the old one.
swapTMVar :: TMVar a -> a -> STM a
swapTMVar (TMVar t) new = do
  m <- readTVar t
  case m of
    Nothing -> retry
    Just old -> do
      writeTVar t (Just new)
      return old

-- | Fill the box, whether or not it was full.
writeTMVar :: TMVar a -> a -> STM ()
writeTMVar (TMVar t) x = writeTVar t (Just x)

isEmptyTMVar :: TMVar a -> STM Bool
isEmptyTMVar (TMVar t) = do
  m <- readTVar t
  case m of
    Nothing -> return True
    Just _ -> return False
