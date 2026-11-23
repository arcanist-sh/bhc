-- |
-- Module      : Control.Monad.Trans.RWS.Lazy
-- Description : The lazy RWS transformer (re-exports the strict variant)
-- License     : BSD-3-Clause
--
-- Part of BHC's transformers library (spec/BHC-BRIEF-0005). BHC provides one
-- implementation, "Control.Monad.Trans.RWS.Strict"; the lazy and strict
-- transformers are the same type here.
module Control.Monad.Trans.RWS.Lazy
  ( module Control.Monad.Trans.RWS.Strict
  ) where

import Control.Monad.Trans.RWS.Strict
