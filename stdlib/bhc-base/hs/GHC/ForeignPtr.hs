{-# LANGUAGE MagicHash #-}
-- |
-- Module      : GHC.ForeignPtr
-- Description : Pointers to memory with an owner
-- License     : BSD-3-Clause
--
-- base's 'ForeignPtr': an address and what keeps it alive. bhc never moves
-- or frees memory, so a finalizer never runs ('finalizeForeignPtr' runs
-- them explicitly) and 'touchForeignPtr' does nothing.
module GHC.ForeignPtr
  ( ForeignPtr (..)
  , ForeignPtrContents (..)
  , FinalizerPtr
  , newForeignPtr_
  , mallocForeignPtr
  , mallocForeignPtrBytes
  , mallocPlainForeignPtrBytes
  , mallocForeignPtrAlignedBytes
  , mallocPlainForeignPtrAlignedBytes
  , addForeignPtrConcFinalizer
  , withForeignPtr
  , unsafeWithForeignPtr
  , unsafeForeignPtrToPtr
  , touchForeignPtr
  , castForeignPtr
  , plusForeignPtr
  , finalizeForeignPtr
  ) where

import Data.IORef
import Foreign.Marshal.Alloc (mallocBytes)
import Foreign.Ptr
import Foreign.Storable (Storable, sizeOf)
import GHC.PrimState (MutableByteArray#, RealWorld)

-- | A pointer with the contents that own its memory.
data ForeignPtr a = ForeignPtr (Ptr ()) ForeignPtrContents

instance Eq (ForeignPtr a) where
  ForeignPtr a _ == ForeignPtr b _ = a == b

instance Ord (ForeignPtr a) where
  compare (ForeignPtr a _) (ForeignPtr b _) = compare a b

instance Show (ForeignPtr a) where
  showsPrec d (ForeignPtr a _) = showsPrec d a

-- | What owns a 'ForeignPtr''s memory.
data ForeignPtrContents
  = PlainForeignPtr (IORef [IO ()])
  | MallocPtr (MutableByteArray# RealWorld) (IORef [IO ()])
  | PlainPtr (MutableByteArray# RealWorld)
  | FinalPtr

-- | A pointer to a C finalizer.
type FinalizerPtr a = FunPtr (Ptr a -> IO ())

plain :: Ptr a -> IO (ForeignPtr a)
plain p = do
  r <- newIORef []
  return (ForeignPtr (castPtr p) (PlainForeignPtr r))

-- | A foreign pointer with no finalizer.
newForeignPtr_ :: Ptr a -> IO (ForeignPtr a)
newForeignPtr_ = plain

-- | Memory for one value.
mallocForeignPtr :: Storable a => IO (ForeignPtr a)
mallocForeignPtr = mallocOne undefined
  where
    mallocOne :: Storable a => a -> IO (ForeignPtr a)
    mallocOne x = mallocForeignPtrBytes (sizeOf x)

-- | Memory of the given size.
mallocForeignPtrBytes :: Int -> IO (ForeignPtr a)
mallocForeignPtrBytes n = mallocBytes n >>= plain

-- | 'mallocForeignPtrBytes'.
mallocPlainForeignPtrBytes :: Int -> IO (ForeignPtr a)
mallocPlainForeignPtrBytes = mallocForeignPtrBytes

-- | Memory of the given size; it is aligned for every element type.
mallocForeignPtrAlignedBytes :: Int -> Int -> IO (ForeignPtr a)
mallocForeignPtrAlignedBytes n _ = mallocForeignPtrBytes n

-- | 'mallocForeignPtrAlignedBytes'.
mallocPlainForeignPtrAlignedBytes :: Int -> Int -> IO (ForeignPtr a)
mallocPlainForeignPtrAlignedBytes = mallocForeignPtrAlignedBytes

-- | Add a Haskell finalizer (run by 'finalizeForeignPtr').
addForeignPtrConcFinalizer :: ForeignPtr a -> IO () -> IO ()
addForeignPtrConcFinalizer (ForeignPtr _ c) fin = case c of
  PlainForeignPtr r -> modifyIORef r (fin :)
  MallocPtr _ r -> modifyIORef r (fin :)
  _ -> return ()

-- | Use the address.
withForeignPtr :: ForeignPtr a -> (Ptr a -> IO b) -> IO b
withForeignPtr fp f = f (unsafeForeignPtrToPtr fp)

-- | 'withForeignPtr'.
unsafeWithForeignPtr :: ForeignPtr a -> (Ptr a -> IO b) -> IO b
unsafeWithForeignPtr = withForeignPtr

-- | The address.
unsafeForeignPtrToPtr :: ForeignPtr a -> Ptr a
unsafeForeignPtrToPtr (ForeignPtr p _) = castPtr p

-- | Keep the memory alive: nothing to do in bhc.
touchForeignPtr :: ForeignPtr a -> IO ()
touchForeignPtr _ = return ()

-- | The same memory at another element type.
castForeignPtr :: ForeignPtr a -> ForeignPtr b
castForeignPtr (ForeignPtr p c) = ForeignPtr p c

-- | The pointer moved by a byte offset.
plusForeignPtr :: ForeignPtr a -> Int -> ForeignPtr b
plusForeignPtr (ForeignPtr p c) n = ForeignPtr (p `plusPtr` n) c

-- | Run the Haskell finalizers now.
finalizeForeignPtr :: ForeignPtr a -> IO ()
finalizeForeignPtr (ForeignPtr _ c) = case c of
  PlainForeignPtr r -> run r
  MallocPtr _ r -> run r
  _ -> return ()
  where
    run r = do
      fs <- readIORef r
      writeIORef r []
      sequence_ fs
