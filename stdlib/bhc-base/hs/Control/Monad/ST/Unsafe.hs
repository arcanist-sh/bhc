-- |
-- Module      : Control.Monad.ST.Unsafe
-- Description : Unsafe operations on state threads
-- License     : BSD-3-Clause
--
-- Part of BHC's base library.
module Control.Monad.ST.Unsafe
  ( unsafeIOToST
  , unsafeSTToIO
  , unsafeInterleaveST
  ) where

import Control.Monad.ST.Internal
