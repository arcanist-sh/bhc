-- |
-- Module      : Control.Monad.Trans.RWS.CPS
-- Description : The reader-writer-state transformer, continuation-passing style
-- License     : BSD-3-Clause
--
-- transformers' CPS 'RWST'. bhc's is the strict 'RWST', which behaves the
-- same; this module gives the CPS API, where the constructor is the
-- function 'rwsT'.
module Control.Monad.Trans.RWS.CPS
  ( -- * The RWS monad
    RWS
  , rws
  , runRWS
  , evalRWS
  , execRWS
    -- * The RWST transformer
  , RWST
  , rwsT
  , runRWST
  , evalRWST
  , execRWST
    -- * Reader operations
  , ask
  , local
  , asks
  , reader
    -- * Writer operations
  , tell
  , writer
  , listen
  , pass
    -- * State operations
  , get
  , put
  , modify
  , gets
  , state
  ) where

import Control.Monad.Trans.RWS.Strict

-- | An RWS computation from its function of environment and state.
rwsT :: (r -> s -> m (a, s, w)) -> RWST r w s m a
rwsT = RWST
