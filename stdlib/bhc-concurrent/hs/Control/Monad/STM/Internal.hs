-- |
-- Module      : Control.Monad.STM.Internal
-- Description : The STM monad and transactional variables
-- License     : BSD-3-Clause
--
-- Part of BHC's stm library. The API is the stm package's; the
-- implementation is BHC's own.
--
-- = How a transaction runs
--
-- BHC runs one Haskell thread at a time, so a transaction is made atomic
-- with one global lock: 'atomically' holds it while the transaction runs.
-- A 'writeTVar' writes in place and records how to undo the write. When the
-- transaction ends normally its writes stand; when it throws, or blocks with
-- 'retry', they are undone in reverse order.
--
-- A transaction that retries registers a wake-up 'MVar' while it still holds
-- the lock, so no commit can slip in between its check and its wait. Every
-- commit that wrote a 'TVar' wakes all waiting transactions, which run
-- again. That wakes more transactions than GHC does (GHC wakes only those
-- that read a 'TVar' the commit wrote), but each one simply checks again.
module Control.Monad.STM.Internal
  ( STM
  , atomically
  , retry
  , orElse
  , check
  , throwSTM
  , catchSTM
  , unsafeIOToSTM
  , TVar
  , newTVar
  , newTVarIO
  , readTVar
  , readTVarIO
  , writeTVar
  ) where

import Control.Applicative (Alternative (..))
import Control.Concurrent.MVar
import Control.Exception
import Control.Monad (MonadPlus (..))
import Data.IORef
import System.IO.Unsafe (unsafePerformIO)

-- ------------------------------------------------------------
-- Transactions
-- ------------------------------------------------------------

-- | The log of a running transaction: the actions that undo its writes,
-- newest first, and whether it has written at all.
data TRec = TRec (IORef [IO ()]) (IORef Bool)

-- | How a transaction step ended: with a value, or blocked by 'retry'.
data Step a = Done a | Blocked

-- | A memory transaction, run with 'atomically'.
newtype STM a = STM (TRec -> IO (Step a))

runSTM :: STM a -> TRec -> IO (Step a)
runSTM (STM m) = m

instance Functor STM where
  fmap f (STM m) = STM (\r -> do
    s <- m r
    case s of
      Done x -> return (Done (f x))
      Blocked -> return Blocked)

instance Applicative STM where
  pure x = STM (\_ -> return (Done x))
  mf <*> mx = mf >>= \f -> fmap f mx

instance Monad STM where
  return = pure
  STM m >>= k = STM (\r -> do
    s <- m r
    case s of
      Done x -> runSTM (k x) r
      Blocked -> return Blocked)

instance Alternative STM where
  empty = retry
  (<|>) = orElse

instance MonadPlus STM where
  mzero = retry
  mplus = orElse

-- | The lock every transaction holds while it runs.
stmLock :: MVar ()
stmLock = unsafePerformIO (newMVar ())
{-# NOINLINE stmLock #-}

-- | The wake-up variables of transactions blocked in 'retry'.
stmWaiters :: IORef [MVar ()]
stmWaiters = unsafePerformIO (newIORef [])
{-# NOINLINE stmWaiters #-}

-- | The source of 'TVar' identities, for 'Eq'.
tvarCounter :: IORef Int
tvarCounter = unsafePerformIO (newIORef 0)
{-# NOINLINE tvarCounter #-}

-- | Undo the writes in a log, newest first, and empty it.
rollback :: IORef [IO ()] -> IO ()
rollback undo = do
  actions <- readIORef undo
  writeIORef undo []
  sequence_ actions

-- | Run a transaction atomically.
--
-- If it calls 'retry', its writes are undone and the thread waits until
-- another transaction commits a write, then runs it again. If it throws, its
-- writes are undone and the exception propagates.
atomically :: STM a -> IO a
atomically stm = do
  outcome <- mask (\restore -> do
    takeMVar stmLock
    undo <- newIORef []
    wrote <- newIORef False
    step <- restore (runSTM stm (TRec undo wrote))
      `onException` (rollback undo >> putMVar stmLock ())
    case step of
      Done x -> do
        written <- readIORef wrote
        waiters <- if written
          then do
            ws <- readIORef stmWaiters
            writeIORef stmWaiters []
            return ws
          else return []
        putMVar stmLock ()
        mapM_ (\w -> tryPutMVar w ()) waiters
        return (Right x)
      Blocked -> do
        rollback undo
        wake <- newEmptyMVar
        modifyIORef stmWaiters (wake :)
        putMVar stmLock ()
        return (Left wake))
  case outcome of
    Right x -> return x
    Left wake -> takeMVar wake >> atomically stm

-- | Abandon the transaction and run it again once a 'TVar' has changed.
retry :: STM a
retry = STM (\_ -> return Blocked)

-- | Run the first transaction; if it retries, undo its writes and run the
-- second instead.
orElse :: STM a -> STM a -> STM a
orElse first second = STM (\r@(TRec undo wrote) -> do
  inner <- newIORef []
  step <- runSTM first (TRec inner wrote) `onException` rollback inner
  case step of
    Done x -> do
      actions <- readIORef inner
      modifyIORef undo (actions ++)
      return (Done x)
    Blocked -> do
      rollback inner
      runSTM second r)

-- | Retry unless the condition holds.
check :: Bool -> STM ()
check b = if b then return () else retry

-- | Throw an exception from a transaction; its writes are undone.
throwSTM :: Exception e => e -> STM a
throwSTM e = STM (\_ -> throwIO e)

-- | Handle an exception thrown inside a transaction. The writes of the
-- failed part are undone before the handler runs.
catchSTM :: Exception e => STM a -> (e -> STM a) -> STM a
catchSTM action handler = STM (\r@(TRec undo wrote) -> do
  inner <- newIORef []
  result <- try (runSTM action (TRec inner wrote))
  case result of
    Right step -> do
      actions <- readIORef inner
      modifyIORef undo (actions ++)
      return step
    Left e -> do
      rollback inner
      runSTM (handler e) r)

-- | Run an IO action inside a transaction. It is not undone by 'retry' or
-- an exception, so it must be safe to repeat.
unsafeIOToSTM :: IO a -> STM a
unsafeIOToSTM io = STM (\_ -> fmap Done io)

-- ------------------------------------------------------------
-- Transactional variables
-- ------------------------------------------------------------

-- | A shared variable read and written in transactions.
data TVar a = TVar Int (IORef a)

instance Eq (TVar a) where
  TVar a _ == TVar b _ = a == b

newTVarWith :: a -> IO (TVar a)
newTVarWith x = do
  n <- readIORef tvarCounter
  writeIORef tvarCounter (n + 1)
  ref <- newIORef x
  return (TVar n ref)

-- | Create a 'TVar' in a transaction.
newTVar :: a -> STM (TVar a)
newTVar x = STM (\_ -> fmap Done (newTVarWith x))

-- | Create a 'TVar' outside a transaction.
newTVarIO :: a -> IO (TVar a)
newTVarIO x = withMVar stmLock (\_ -> newTVarWith x)

-- | Read a 'TVar' in a transaction.
readTVar :: TVar a -> STM a
readTVar (TVar _ ref) = STM (\_ -> fmap Done (readIORef ref))

-- | Read a 'TVar' outside a transaction. It waits for a running
-- transaction, so it never sees a write that is later undone.
readTVarIO :: TVar a -> IO a
readTVarIO (TVar _ ref) = withMVar stmLock (\_ -> readIORef ref)

-- | Write a 'TVar' in a transaction.
writeTVar :: TVar a -> a -> STM ()
writeTVar (TVar _ ref) x = STM (\(TRec undo wrote) -> do
  old <- readIORef ref
  modifyIORef undo (writeIORef ref old :)
  writeIORef wrote True
  writeIORef ref x
  return (Done ()))
