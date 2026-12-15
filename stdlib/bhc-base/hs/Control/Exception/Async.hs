-- |
-- Module      : Control.Exception.Async
-- Description : base's blocked-indefinitely exceptions and async conversions
-- License     : BSD-3-Clause
--
-- An import of @Control.Exception@ also imports these (the companion
-- imports of @bhc-lower@).
module Control.Exception.Async
  ( BlockedIndefinitelyOnMVar (..)
  , BlockedIndefinitelyOnSTM (..)
  , asyncExceptionToException
  , asyncExceptionFromException
  ) where

import Control.Exception (Exception (..), SomeException)

-- | Thrown in GHC to a thread blocked forever on an 'MVar'. bhc detects no
-- such deadlock, so it is never thrown; it exists to be caught.
data BlockedIndefinitelyOnMVar = BlockedIndefinitelyOnMVar

instance Show BlockedIndefinitelyOnMVar where
  show _ = "thread blocked indefinitely in an MVar operation"

instance Exception BlockedIndefinitelyOnMVar

-- | Thrown in GHC to a thread blocked forever in an STM transaction; like
-- 'BlockedIndefinitelyOnMVar', never thrown by bhc.
data BlockedIndefinitelyOnSTM = BlockedIndefinitelyOnSTM

instance Show BlockedIndefinitelyOnSTM where
  show _ = "thread blocked indefinitely in an STM transaction"

instance Exception BlockedIndefinitelyOnSTM

-- | 'toException' for an asynchronous exception. bhc keeps no hierarchy
-- under 'SomeAsyncException', so it is 'toException' itself.
asyncExceptionToException :: Exception e => e -> SomeException
asyncExceptionToException = toException

-- | 'fromException' for an asynchronous exception; see
-- 'asyncExceptionToException'.
asyncExceptionFromException :: Exception e => SomeException -> Maybe e
asyncExceptionFromException = fromException
