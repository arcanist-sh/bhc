{-# LANGUAGE MagicHash, UnboxedTuples #-}
-- |
-- Module      : GHC.IO
-- Description : The IO monad's representation, as GHC exposes it
-- License     : BSD-3-Clause
--
-- GHC's @IO a@ wraps a state transformer over the real world. bhc's 'IO' is
-- its own; the @IO@ constructor and pattern are the conversions
-- 'ioFromState#' and 'ioToState#' (see "GHC.PrimState").
module GHC.IO
  ( IO
  , unIO
  , ioFromState#
  , ioToState#
  , unsafePerformIO
  , unsafeDupablePerformIO
  , unsafeInterleaveIO
  , unsafeDupableInterleaveIO
  , stToIO
  , ioToST
  , unsafeIOToST
  , unsafeSTToIO
  ) where

import Control.Monad.ST.Internal (ioToST, stToIO, unsafeIOToST, unsafeSTToIO)
import GHC.PrimState
import System.IO.Unsafe (unsafePerformIO)

-- | The action as a state transformer.
unIO :: IO a -> State# RealWorld -> (# State# RealWorld, a #)
unIO = ioToState#

-- | 'unsafePerformIO': bhc does not duplicate thunks.
unsafeDupablePerformIO :: IO a -> a
unsafeDupablePerformIO = unsafePerformIO

-- | Defer an action until its result is demanded: the result is a thunk
-- that runs it when forced.
unsafeInterleaveIO :: IO a -> IO a
unsafeInterleaveIO io = return (unsafePerformIO io)

-- | 'unsafeInterleaveIO'.
unsafeDupableInterleaveIO :: IO a -> IO a
unsafeDupableInterleaveIO = unsafeInterleaveIO
