-- |
-- Module      : GHC.Conc.Sync
-- Description : Thread identifiers as numbers
-- License     : BSD-3-Clause
--
-- base's 'fromThreadId' (base 4.19 and later).
module GHC.Conc.Sync
  ( fromThreadId
  ) where

import Control.Concurrent (ThreadId)
import Data.Char (isDigit)
import Data.Word (Word64)

-- | The thread's number: the digits of its 'show' (@ThreadId 12@).
fromThreadId :: ThreadId -> Word64
fromThreadId t = case filter isDigit (show t) of
  [] -> 0
  ds -> read ds
