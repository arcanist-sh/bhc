-- |
-- Module      : Control.Monad.Trans.Writer.Lazy
-- Description : The lazy Writer transformer (re-exports the strict variant)
-- License     : BSD-3-Clause
--
-- Part of BHC's transformers library (spec/BHC-BRIEF-0005). BHC provides one
-- implementation, "Control.Monad.Trans.Writer.Strict"; the lazy and strict
-- transformers are the same type here.
module Control.Monad.Trans.Writer.Lazy
  ( module Control.Monad.Trans.Writer.Strict
  ) where

import Control.Monad.Trans.Writer.Strict
