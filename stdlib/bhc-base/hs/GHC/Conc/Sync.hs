-- |
-- Module      : GHC.Conc.Sync
-- Description : Thread identifiers as numbers
-- License     : BSD-3-Clause
--
-- base's 'fromThreadId' (base 4.19 and later), and the STM interface GHC
-- defines here (@random@ takes 'TVar' and its operations from this module).
module GHC.Conc.Sync
  ( fromThreadId
  , STM
  , atomically
  , retry
  , orElse
  , throwSTM
  , catchSTM
  , TVar
  , newTVar
  , newTVarIO
  , readTVar
  , readTVarIO
  , writeTVar
  ) where

import Control.Concurrent (ThreadId)
import Control.Monad.STM.Internal
  ( STM, TVar, atomically, catchSTM, newTVar, newTVarIO, orElse, readTVar
  , readTVarIO, retry, throwSTM, writeTVar )
import Data.Char (isDigit)
import Data.Word (Word64)

-- | The thread's number: the digits of its 'show' (@ThreadId 12@).
fromThreadId :: ThreadId -> Word64
fromThreadId t = case filter isDigit (show t) of
  [] -> 0
  ds -> read ds
