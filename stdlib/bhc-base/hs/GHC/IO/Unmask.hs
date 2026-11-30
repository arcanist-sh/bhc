-- |
-- Module      : GHC.IO.Unmask
-- Description : GHC.IO's unsafeUnmask
-- License     : BSD-3-Clause
--
-- An import of @GHC.IO@ also imports this (the companion imports of
-- @bhc-lower@).
module GHC.IO.Unmask
  ( unsafeUnmask
  ) where

import Foreign.Ptr (Ptr)
import System.IO.Unsafe (unsafePerformIO)
import Unsafe.Coerce (unsafeCoerce)

-- The runtime's `restore` maker, as `mask` uses it: the function that runs
-- an action under the given masking state (0 is unmasked) and then returns
-- to the caller's.
foreign import ccall unsafe "bhc_make_restore" c_makeRestore :: Int -> IO (Ptr ())

-- | Run the action with asynchronous exceptions unmasked, whatever the
-- caller's masking state: a thread forked under 'mask' can be interrupted
-- inside it (async's @asyncWithUnmask@).
--
-- __Unsafe__: as in GHC, it breaks the guarantee 'mask' gives its caller.
unsafeUnmask :: IO a -> IO a
unsafeUnmask = unsafeCoerce (unsafePerformIO (c_makeRestore 0))
{-# NOINLINE unsafeUnmask #-}
