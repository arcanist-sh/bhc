-- |
-- Module      : Foreign.ForeignPtr
-- Description : Pointers to memory with an owner
-- License     : BSD-3-Clause
--
-- base's @Foreign.ForeignPtr@ over "GHC.ForeignPtr". C finalizers are not
-- run (bhc frees no memory).
module Foreign.ForeignPtr
  ( ForeignPtr
  , FinalizerPtr
  , newForeignPtr
  , newForeignPtr_
  , addForeignPtrFinalizer
  , withForeignPtr
  , finalizeForeignPtr
  , touchForeignPtr
  , castForeignPtr
  , plusForeignPtr
  , mallocForeignPtr
  , mallocForeignPtrBytes
  , mallocForeignPtrArray
  ) where

import Foreign.Ptr
import Foreign.Storable (Storable, sizeOf)
import GHC.ForeignPtr

-- | A foreign pointer with a C finalizer (not run).
newForeignPtr :: FinalizerPtr a -> Ptr a -> IO (ForeignPtr a)
newForeignPtr _ = newForeignPtr_

-- | Add a C finalizer (not run).
addForeignPtrFinalizer :: FinalizerPtr a -> ForeignPtr a -> IO ()
addForeignPtrFinalizer _ _ = return ()

-- | Memory for @n@ values.
mallocForeignPtrArray :: Storable a => Int -> IO (ForeignPtr a)
mallocForeignPtrArray = go undefined
  where
    go :: Storable a => a -> Int -> IO (ForeignPtr a)
    go x n = mallocForeignPtrBytes (n * sizeOf x)
