-- |
-- Module      : Foreign.ForeignPtr.Unsafe
-- Description : The address of a ForeignPtr
-- License     : BSD-3-Clause
module Foreign.ForeignPtr.Unsafe
  ( unsafeForeignPtrToPtr
  ) where

import GHC.ForeignPtr (unsafeForeignPtrToPtr)
