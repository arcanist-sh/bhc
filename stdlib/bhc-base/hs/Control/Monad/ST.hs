-- |
-- Module      : Control.Monad.ST
-- Description : The strict state-thread monad
-- License     : BSD-3-Clause
--
-- Part of BHC's base library; see "Control.Monad.ST.Internal".
module Control.Monad.ST
  ( ST
  , RealWorld
  , runST
  , fixST
  , stToIO
  ) where

import Control.Monad.ST.Internal
