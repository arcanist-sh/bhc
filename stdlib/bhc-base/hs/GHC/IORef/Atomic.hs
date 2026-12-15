-- |
-- Module      : GHC.IORef.Atomic
-- Description : GHC.IORef's atomicModifyIORef2Lazy
-- License     : BSD-3-Clause
--
-- Companion of "GHC.IORef": an import of that module brings these in.
module GHC.IORef.Atomic
  ( atomicModifyIORef2Lazy
  ) where

import Data.IORef (IORef, readIORef, writeIORef)

-- | Apply the function to the reference's contents, store the first
-- component of its (lazy) result, and return the old contents with the
-- whole result. Atomic in bhc's runtime, which runs one Haskell thread at a
-- time between these two steps' allocations.
atomicModifyIORef2Lazy :: IORef a -> (a -> (a, b)) -> IO (a, (a, b))
atomicModifyIORef2Lazy ref f = do
  old <- readIORef ref
  let result = f old
  writeIORef ref (fst result)
  return (old, result)
