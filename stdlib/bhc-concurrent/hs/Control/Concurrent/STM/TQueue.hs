-- |
-- Module      : Control.Concurrent.STM.TQueue
-- Description : Unbounded FIFO queues
-- License     : BSD-3-Clause
--
-- Part of BHC's stm library: the stm package's API, BHC's implementation.
-- The queue is two lists: values are read from the front list and written
-- to the back list (newest first), which is reversed when the front runs
-- out.
module Control.Concurrent.STM.TQueue
  ( TQueue
  , newTQueue
  , newTQueueIO
  , readTQueue
  , tryReadTQueue
  , flushTQueue
  , peekTQueue
  , tryPeekTQueue
  , writeTQueue
  , unGetTQueue
  , isEmptyTQueue
  ) where

import Control.Monad.STM.Internal

-- | An unbounded FIFO queue.
data TQueue a = TQueue (TVar [a]) (TVar [a])

instance Eq (TQueue a) where
  TQueue a _ == TQueue b _ = a == b

newTQueue :: STM (TQueue a)
newTQueue = do
  front <- newTVar []
  back <- newTVar []
  return (TQueue front back)

newTQueueIO :: IO (TQueue a)
newTQueueIO = do
  front <- newTVarIO []
  back <- newTVarIO []
  return (TQueue front back)

writeTQueue :: TQueue a -> a -> STM ()
writeTQueue (TQueue _ back) x = do
  xs <- readTVar back
  writeTVar back (x : xs)

-- | The front of the queue, refilled from the back list when it is empty.
frontOf :: TQueue a -> STM [a]
frontOf (TQueue front back) = do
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
readTQueue :: TQueue a -> STM a
readTQueue q@(TQueue front _) = do
  xs <- frontOf q
  case xs of
    [] -> retry
    (x : rest) -> do
      writeTVar front rest
      return x

tryReadTQueue :: TQueue a -> STM (Maybe a)
tryReadTQueue q@(TQueue front _) = do
  xs <- frontOf q
  case xs of
    [] -> return Nothing
    (x : rest) -> do
      writeTVar front rest
      return (Just x)

-- | Take every value in the queue, oldest first, without retrying.
flushTQueue :: TQueue a -> STM [a]
flushTQueue (TQueue front back) = do
  xs <- readTVar front
  ys <- readTVar back
  writeTVar front []
  writeTVar back []
  return (xs ++ reverse ys)

peekTQueue :: TQueue a -> STM a
peekTQueue q = do
  xs <- frontOf q
  case xs of
    [] -> retry
    (x : _) -> return x

tryPeekTQueue :: TQueue a -> STM (Maybe a)
tryPeekTQueue q = do
  xs <- frontOf q
  case xs of
    [] -> return Nothing
    (x : _) -> return (Just x)

-- | Put a value back at the front.
unGetTQueue :: TQueue a -> a -> STM ()
unGetTQueue (TQueue front _) x = do
  xs <- readTVar front
  writeTVar front (x : xs)

isEmptyTQueue :: TQueue a -> STM Bool
isEmptyTQueue (TQueue front back) = do
  xs <- readTVar front
  case xs of
    (_ : _) -> return False
    [] -> do
      ys <- readTVar back
      return (null ys)
