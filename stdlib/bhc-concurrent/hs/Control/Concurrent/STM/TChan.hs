-- |
-- Module      : Control.Concurrent.STM.TChan
-- Description : Unbounded FIFO channels, with broadcast
-- License     : BSD-3-Clause
--
-- Part of BHC's stm library: the stm package's API, BHC's implementation.
--
-- A channel is a linked list of 'TVar' cells. The write end points at the
-- empty cell at the end of the list; each reader has its own read end, so
-- 'dupTChan' gives a second reader that sees every later write.
module Control.Concurrent.STM.TChan
  ( TChan
  , newTChan
  , newTChanIO
  , newBroadcastTChan
  , newBroadcastTChanIO
  , dupTChan
  , cloneTChan
  , readTChan
  , tryReadTChan
  , peekTChan
  , tryPeekTChan
  , writeTChan
  , unGetTChan
  , isEmptyTChan
  ) where

import Control.Monad.STM.Internal

-- | A cell of the list: empty at the end, else a value and the next cell.
data TItem a = TNil | TCons a (TVar (TItem a))

-- | An unbounded FIFO channel: its read end and its write end.
data TChan a = TChan (TVar (TVar (TItem a))) (TVar (TVar (TItem a)))

instance Eq (TChan a) where
  TChan a _ == TChan b _ = a == b

newTChan :: STM (TChan a)
newTChan = do
  hole <- newTVar TNil
  readEnd <- newTVar hole
  writeEnd <- newTVar hole
  return (TChan readEnd writeEnd)

newTChanIO :: IO (TChan a)
newTChanIO = atomically newTChan

-- | A channel nobody reads from directly: readers come from 'dupTChan'.
-- Writes are not kept for readers that do not exist yet.
newBroadcastTChan :: STM (TChan a)
newBroadcastTChan = do
  hole <- newTVar TNil
  readEnd <- newTVar hole
  writeEnd <- newTVar hole
  return (TChan readEnd writeEnd)

newBroadcastTChanIO :: IO (TChan a)
newBroadcastTChanIO = atomically newBroadcastTChan

writeTChan :: TChan a -> a -> STM ()
writeTChan (TChan _ writeEnd) x = do
  hole <- readTVar writeEnd
  newHole <- newTVar TNil
  writeTVar hole (TCons x newHole)
  writeTVar writeEnd newHole

-- | Read the next value, retrying while the channel is empty.
readTChan :: TChan a -> STM a
readTChan (TChan readEnd _) = do
  cell <- readTVar readEnd
  item <- readTVar cell
  case item of
    TNil -> retry
    TCons x next -> do
      writeTVar readEnd next
      return x

tryReadTChan :: TChan a -> STM (Maybe a)
tryReadTChan (TChan readEnd _) = do
  cell <- readTVar readEnd
  item <- readTVar cell
  case item of
    TNil -> return Nothing
    TCons x next -> do
      writeTVar readEnd next
      return (Just x)

peekTChan :: TChan a -> STM a
peekTChan (TChan readEnd _) = do
  cell <- readTVar readEnd
  item <- readTVar cell
  case item of
    TNil -> retry
    TCons x _ -> return x

tryPeekTChan :: TChan a -> STM (Maybe a)
tryPeekTChan (TChan readEnd _) = do
  cell <- readTVar readEnd
  item <- readTVar cell
  case item of
    TNil -> return Nothing
    TCons x _ -> return (Just x)

-- | A new reader of the same channel, starting empty: it sees what is
-- written from now on.
dupTChan :: TChan a -> STM (TChan a)
dupTChan (TChan _ writeEnd) = do
  hole <- readTVar writeEnd
  readEnd <- newTVar hole
  return (TChan readEnd writeEnd)

-- | A new reader of the same channel that starts where this one is: it sees
-- the values not yet read here, and what is written from now on.
cloneTChan :: TChan a -> STM (TChan a)
cloneTChan (TChan readEnd writeEnd) = do
  cell <- readTVar readEnd
  readEnd' <- newTVar cell
  return (TChan readEnd' writeEnd)

-- | Put a value back at the read end.
unGetTChan :: TChan a -> a -> STM ()
unGetTChan (TChan readEnd _) x = do
  cell <- readTVar readEnd
  newCell <- newTVar (TCons x cell)
  writeTVar readEnd newCell

isEmptyTChan :: TChan a -> STM Bool
isEmptyTChan (TChan readEnd _) = do
  cell <- readTVar readEnd
  item <- readTVar cell
  case item of
    TNil -> return True
    TCons _ _ -> return False
