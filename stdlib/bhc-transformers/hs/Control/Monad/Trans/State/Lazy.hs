-- |
-- Module      : Control.Monad.Trans.State.Lazy
-- Description : The lazy State transformer (re-exports the strict variant)
-- License     : BSD-3-Clause
--
-- Part of BHC's transformers library (spec/BHC-BRIEF-0005). BHC provides one
-- implementation, "Control.Monad.Trans.State.Strict"; the lazy and strict
-- transformers are the same type here.
module Control.Monad.Trans.State.Lazy
  ( module Control.Monad.Trans.State.Strict
  ) where

import Control.Monad.Trans.State.Strict
