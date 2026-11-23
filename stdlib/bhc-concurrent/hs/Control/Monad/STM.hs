-- |
-- Module      : Control.Monad.STM
-- Description : The STM monad
-- License     : BSD-3-Clause
--
-- Part of BHC's stm library: the stm package's @Control.Monad.STM@. How
-- transactions run is described in "Control.Monad.STM.Internal".
--
-- Known limitation: exception types are resolved where the code names them,
-- so 'throwSTM' (polymorphic in its exception) throws an exception that only
-- a handler for 'SomeException' or for any exception catches, and
-- 'catchSTM' catches every exception. An exception thrown inside a
-- transaction by other means keeps its type.
module Control.Monad.STM
  ( STM
  , atomically
  , retry
  , orElse
  , check
  , throwSTM
  , catchSTM
  ) where

import Control.Monad.STM.Internal
