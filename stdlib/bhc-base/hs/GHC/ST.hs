{-# LANGUAGE MagicHash, UnboxedTuples #-}
-- |
-- Module      : GHC.ST
-- Description : The ST monad's representation, as GHC exposes it
-- License     : BSD-3-Clause
--
-- GHC's @ST s a@ wraps a state transformer, @'STRep' s a@. bhc's 'ST' is its
-- own; the @ST@ constructor and pattern are the conversions
-- 'stFromState#' and 'stToState#' (see "GHC.PrimState").
module GHC.ST
  ( ST
  , STRep
  , STret (..)
  , runST
  , fixST
  , stToIO
  , liftST
  , unsafeInterleaveST
  , unsafeDupableInterleaveST
  , unsafeIOToST
  , unsafeSTToIO
  , stFromState#
  , stToState#
  ) where

import Control.Monad.ST.Internal
import GHC.PrimState

-- | A state transformer's result, boxed.
data STret s a = STret (State# s) a

-- | Run a state thread at a token, boxing the result.
liftST :: ST s a -> State# s -> STret s a
liftST m s = case stToState# m s of
  (# s', r #) -> STret s' r

-- | 'unsafeInterleaveST'.
unsafeDupableInterleaveST :: ST s a -> ST s a
unsafeDupableInterleaveST = unsafeInterleaveST
