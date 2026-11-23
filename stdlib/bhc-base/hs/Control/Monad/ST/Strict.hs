-- |
-- Module      : Control.Monad.ST.Strict
-- Description : The strict state-thread monad
-- License     : BSD-3-Clause
--
-- Part of BHC's base library: the same as "Control.Monad.ST".
module Control.Monad.ST.Strict
  ( ST
  , RealWorld
  , runST
  , fixST
  , stToIO
  ) where

import Control.Monad.ST.Internal
