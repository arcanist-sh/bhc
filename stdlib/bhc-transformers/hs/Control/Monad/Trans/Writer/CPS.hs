-- |
-- Module      : Control.Monad.Trans.Writer.CPS
-- Description : The writer monad transformer, continuation-passing style
-- License     : BSD-3-Clause
--
-- transformers' CPS 'WriterT' accumulates without the lazy pair's space
-- leak. bhc's is the strict 'WriterT', which behaves the same; this module
-- gives the CPS API, where the constructor is the function 'writerT'.
module Control.Monad.Trans.Writer.CPS
  ( -- * The Writer monad
    Writer
  , runWriter
  , execWriter
    -- * The WriterT transformer
  , WriterT
  , writerT
  , runWriterT
  , execWriterT
  , mapWriterT
    -- * Writer operations
  , writer
  , tell
  , listen
  , listens
  , pass
  , censor
  ) where

import Control.Monad.Trans.Writer.Strict

-- | A writer computation from its action producing a result and output.
writerT :: m (a, w) -> WriterT w m a
writerT = WriterT
