-- |
-- Module      : Control.Concurrent.STM.TSem
-- Description : Transactional semaphores
-- License     : BSD-3-Clause
--
-- Part of BHC's stm library: the stm package's API, BHC's implementation.
-- 'signalTSemN' takes an 'Int' where the stm package takes a @Natural@.
module Control.Concurrent.STM.TSem
  ( TSem
  , newTSem
  , waitTSem
  , signalTSem
  , signalTSemN
  ) where

import Control.Monad.STM.Internal

-- | A semaphore: a count of available units.
newtype TSem = TSem (TVar Integer)

instance Eq TSem where
  TSem a == TSem b = a == b

newTSem :: Integer -> STM TSem
newTSem n = fmap TSem (newTVar n)

-- | Take one unit, retrying while none is available.
waitTSem :: TSem -> STM ()
waitTSem (TSem t) = do
  n <- readTVar t
  if n <= 0 then retry else writeTVar t $! (n - 1)

-- | Give back one unit.
signalTSem :: TSem -> STM ()
signalTSem (TSem t) = do
  n <- readTVar t
  writeTVar t $! (n + 1)

-- | Give back @k@ units.
signalTSemN :: Int -> TSem -> STM ()
signalTSemN k (TSem t) = do
  n <- readTVar t
  writeTVar t $! (n + toInteger k)
