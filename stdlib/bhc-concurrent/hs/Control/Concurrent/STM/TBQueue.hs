-- |
-- Module      : Control.Concurrent.STM.TBQueue
-- Description : Bounded FIFO queues
-- License     : BSD-3-Clause
--
-- Part of BHC's stm library: the stm package's API, BHC's implementation.
-- The stm package takes capacities as @Natural@; BHC has no @Natural@ yet,
-- so they are 'Int' here, which accepts the same literals.
module Control.Concurrent.STM.TBQueue
  ( TBQueue
  , newTBQueue
  , newTBQueueIO
  , readTBQueue
  , tryReadTBQueue
  , flushTBQueue
  , peekTBQueue
  , tryPeekTBQueue
  , writeTBQueue
  , unGetTBQueue
  , lengthTBQueue
  , isEmptyTBQueue
  , isFullTBQueue
  , capacityTBQueue
  ) where

import Control.Monad.STM.Internal

-- | A FIFO queue holding at most its capacity: the values, oldest first
-- in the front list and newest first in the back list, and how many it
-- holds.
data TBQueue a = TBQueue (TVar [a]) (TVar [a]) (TVar Int) Int

instance Eq (TBQueue a) where
  TBQueue a _ _ _ == TBQueue b _ _ _ = a == b

newTBQueue :: Int -> STM (TBQueue a)
newTBQueue cap = do
  front <- newTVar []
  back <- newTVar []
  size <- newTVar 0
  return (TBQueue front back size cap)

newTBQueueIO :: Int -> IO (TBQueue a)
newTBQueueIO cap = do
  front <- newTVarIO []
  back <- newTVarIO []
  size <- newTVarIO 0
  return (TBQueue front back size cap)

-- | Write a value, retrying while the queue is full.
writeTBQueue :: TBQueue a -> a -> STM ()
writeTBQueue (TBQueue _ back size cap) x = do
  n <- readTVar size
  if n >= cap
    then retry
    else do
      writeTVar size (n + 1)
      xs <- readTVar back
      writeTVar back (x : xs)

frontOf :: TBQueue a -> STM [a]
frontOf (TBQueue front back _ _) = do
  xs <- readTVar front
  case xs of
    [] -> do
      ys <- readTVar back
      case ys of
        [] -> return []
        _ -> do
          let zs = reverse ys
          writeTVar back []
          writeTVar front zs
          return zs
    _ -> return xs

-- | Read the next value, retrying while the queue is empty.
readTBQueue :: TBQueue a -> STM a
readTBQueue q@(TBQueue front _ size _) = do
  xs <- frontOf q
  case xs of
    [] -> retry
    (x : rest) -> do
      writeTVar front rest
      n <- readTVar size
      writeTVar size (n - 1)
      return x

tryReadTBQueue :: TBQueue a -> STM (Maybe a)
tryReadTBQueue q = fmap Just (readTBQueue q) `orElse` return Nothing

-- | Take every value in the queue, oldest first, without retrying.
flushTBQueue :: TBQueue a -> STM [a]
flushTBQueue (TBQueue front back size _) = do
  xs <- readTVar front
  ys <- readTVar back
  writeTVar front []
  writeTVar back []
  writeTVar size 0
  return (xs ++ reverse ys)

peekTBQueue :: TBQueue a -> STM a
peekTBQueue q = do
  xs <- frontOf q
  case xs of
    [] -> retry
    (x : _) -> return x

tryPeekTBQueue :: TBQueue a -> STM (Maybe a)
tryPeekTBQueue q = do
  xs <- frontOf q
  case xs of
    [] -> return Nothing
    (x : _) -> return (Just x)

-- | Put a value back at the front, retrying while the queue is full.
unGetTBQueue :: TBQueue a -> a -> STM ()
unGetTBQueue (TBQueue front _ size cap) x = do
  n <- readTVar size
  if n >= cap
    then retry
    else do
      writeTVar size (n + 1)
      xs <- readTVar front
      writeTVar front (x : xs)

lengthTBQueue :: TBQueue a -> STM Int
lengthTBQueue (TBQueue _ _ size _) = readTVar size

isEmptyTBQueue :: TBQueue a -> STM Bool
isEmptyTBQueue (TBQueue _ _ size _) = fmap (== 0) (readTVar size)

isFullTBQueue :: TBQueue a -> STM Bool
isFullTBQueue (TBQueue _ _ size cap) = fmap (>= cap) (readTVar size)

capacityTBQueue :: TBQueue a -> Int
capacityTBQueue (TBQueue _ _ _ cap) = cap
