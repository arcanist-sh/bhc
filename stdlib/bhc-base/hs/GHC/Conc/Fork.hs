{-# LANGUAGE MagicHash, UnboxedTuples #-}
-- |
-- Module      : GHC.Conc.Fork
-- Description : GHC's thread-forking primops over bhc's threads
-- License     : BSD-3-Clause
--
-- @fork#@ and @forkOn#@ (as async's @rawForkIO@ uses them), and GHC.Conc's
-- @ThreadId@ constructor around a @ThreadId#@. bhc approximates
-- @ThreadId#@ by 'ThreadId' itself, so the constructor is a conversion,
-- 'threadIdFromId#' and 'threadIdToId#', which bhc-lower uses for it. An
-- import of @GHC.Conc@, @GHC.Exts@, @GHC.Base@ or @GHC.Prim@ also imports
-- these (the companion imports of @bhc-lower@).
module GHC.Conc.Fork
  ( ThreadId#
  , fork#
  , forkOn#
  , threadIdFromId#
  , threadIdToId#
  ) where

import Control.Concurrent (ThreadId, forkIO)
import GHC.PrimState (RealWorld, State#, ioFromState#, ioToState#)

-- | A thread's identity, as the primops see it.
type ThreadId# = ThreadId

-- | Run the action, a state transformer, in a new thread.
fork# :: (State# RealWorld -> (# State# RealWorld, a #))
      -> State# RealWorld -> (# State# RealWorld, ThreadId# #)
fork# action = ioToState# (forkIO (ioFromState# action >> return ()))

-- | 'fork#' on a given capability. bhc does not pin threads to
-- capabilities, so the capability is ignored.
forkOn# :: Int -> (State# RealWorld -> (# State# RealWorld, a #))
        -> State# RealWorld -> (# State# RealWorld, ThreadId# #)
forkOn# _ = fork#

-- | GHC.Conc's @ThreadId@ constructor.
threadIdFromId# :: ThreadId# -> ThreadId
threadIdFromId# t = t

-- | The @ThreadId@ pattern.
threadIdToId# :: ThreadId -> ThreadId#
threadIdToId# t = t
