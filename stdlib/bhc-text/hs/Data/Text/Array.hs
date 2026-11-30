{-# LANGUAGE MagicHash #-}
-- |
-- Module      : Data.Text.Array
-- Description : text's immutable byte arrays
-- License     : BSD-3-Clause
--
-- text 2's 'Array': UTF-8 bytes in a byte array. bhc's 'Data.Text.Text' is
-- its own runtime object; @Data.Text.Internal@'s @Text@ constructor views
-- one as an 'Array' with an offset and a length.
module Data.Text.Array
  ( Array (..)
  , unsafeIndex
  , length
  ) where

import Data.Word (Word8)
import GHC.PrimState
import Prelude hiding (length)

-- | An immutable array of bytes.
data Array = ByteArray ByteArray#

-- | The byte at the index (unchecked).
unsafeIndex :: Array -> Int -> Word8
unsafeIndex (ByteArray ba) i = indexWord8Array# ba i

-- | The number of bytes.
length :: Array -> Int
length (ByteArray ba) = sizeofByteArray# ba
