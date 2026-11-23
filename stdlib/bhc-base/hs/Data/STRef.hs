-- |
-- Module      : Data.STRef
-- Description : Mutable references in state threads
-- License     : BSD-3-Clause
--
-- Part of BHC's base library; see "Control.Monad.ST.Internal".
module Data.STRef
  ( STRef
  , newSTRef
  , readSTRef
  , writeSTRef
  , modifySTRef
  , modifySTRef'
  ) where

import Control.Monad.ST.Internal
