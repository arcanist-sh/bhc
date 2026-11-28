-- |
-- Module      : Foreign.StablePtr
-- Description : References to Haskell values that foreign code can hold
-- License     : BSD-3-Clause
--
-- A stable pointer is the address of a reference holding the value. Memory
-- never moves in bhc, so the address stays valid; 'freeStablePtr' does
-- nothing, as nothing is collected.
module Foreign.StablePtr
  ( StablePtr
  , newStablePtr
  , deRefStablePtr
  , freeStablePtr
  , castStablePtrToPtr
  , castPtrToStablePtr
  ) where

import Data.IORef
import Foreign.Ptr
import Unsafe.Coerce (unsafeCoerce)

-- | A stable reference to a value of type @a@.
newtype StablePtr a = StablePtr (Ptr ())

instance Eq (StablePtr a) where
  StablePtr a == StablePtr b = a == b

-- | A stable pointer to the value.
newStablePtr :: a -> IO (StablePtr a)
newStablePtr x = do
  r <- newIORef x
  return (StablePtr (unsafeCoerce r))

-- | The value a stable pointer refers to.
deRefStablePtr :: StablePtr a -> IO a
deRefStablePtr (StablePtr p) = readIORef (unsafeCoerce p)

-- | Release a stable pointer: nothing to do in bhc.
freeStablePtr :: StablePtr a -> IO ()
freeStablePtr _ = return ()

-- | The stable pointer as an address.
castStablePtrToPtr :: StablePtr a -> Ptr ()
castStablePtrToPtr (StablePtr p) = p

-- | An address made back into a stable pointer.
castPtrToStablePtr :: Ptr () -> StablePtr a
castPtrToStablePtr = StablePtr
