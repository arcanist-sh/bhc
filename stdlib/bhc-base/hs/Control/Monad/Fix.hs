-- |
-- Module      : Control.Monad.Fix
-- Description : Monadic fixed points
-- License     : BSD-3-Clause
--
-- Part of BHC's base library. Known limitation (bhc#182): a knot tied
-- through a constructor (@fix (1 :)@, @mfix (\n -> return (Node 1 n))@)
-- fails, because a local recursive binding builds the constructor before
-- the value it refers to exists.
module Control.Monad.Fix
  ( MonadFix (..)
  , fix
  ) where

import Data.IORef
import System.IO.Unsafe (unsafePerformIO)

-- | Monads with a fixed-point operator: @mfix f@ runs @f@ once, on its own
-- (lazily available) result.
class Monad m => MonadFix m where
  mfix :: (a -> m a) -> m a

-- | The least fixed point of a function.
fix :: (a -> a) -> a
fix f = let x = f x in x

instance MonadFix Maybe where
  mfix f = let a = f (unJust a) in a
    where
      unJust (Just x) = x
      unJust Nothing = error "mfix Maybe: Nothing"

instance MonadFix [] where
  mfix f = case fix (f . head) of
    [] -> []
    (x : _) -> x : mfix (tail . f)

-- | The action runs once; its result is read through a reference that is
-- filled when it finishes, as GHC's @fixIO@ does.
instance MonadFix IO where
  mfix f = do
    ref <- newIORef (error "mfix IO: the result was demanded before it was produced")
    let result = unsafePerformIO (readIORef ref)
    r <- f result
    writeIORef ref r
    return r
