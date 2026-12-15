-- |
-- Module      : Control.Monad.Cont
-- Description : Continuation monads, overloaded
-- License     : BSD-3-Clause
--
-- Part of BHC's mtl library (spec/BHC-BRIEF-0005). 'MonadCont' has its
-- 'ContT' instance; the lifting instances through the other transformers
-- are not here yet.
module Control.Monad.Cont
  ( MonadCont (..)
  , Cont
  , cont
  , runCont
  , evalCont
  , ContT (ContT)
  , runContT
  , evalContT
  , mapContT
  , withContT
  , module Control.Monad
  , module Control.Monad.Trans
  ) where

import Control.Monad
import Control.Monad.Trans
import Control.Monad.Trans.Cont
  ( Cont, ContT (..), cont, evalCont, evalContT, mapContT, runCont, withContT )
import qualified Control.Monad.Trans.Cont as ContT

-- | Monads with the current continuation in reach.
class Monad m => MonadCont m where
  -- | Call a function with the current continuation as its argument.
  callCC :: ((a -> m b) -> m a) -> m a

instance MonadCont (ContT r m) where
  callCC = ContT.callCC
