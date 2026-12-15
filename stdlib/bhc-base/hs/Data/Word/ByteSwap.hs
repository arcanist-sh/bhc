-- |
-- Module      : Data.Word.ByteSwap
-- Description : Data.Word's byteSwap16, byteSwap32 and byteSwap64
-- License     : BSD-3-Clause
--
-- An import of @Data.Word@ or @GHC.Word@ also imports this (the companion
-- imports of @bhc-lower@).
module Data.Word.ByteSwap
  ( byteSwap16
  , byteSwap32
  , byteSwap64
  ) where

import Data.Bits ((.&.), (.|.), shiftL, shiftR)
import Data.Word (Word16, Word32, Word64)

-- | Reverse the order of the bytes of a 'Word16'.
byteSwap16 :: Word16 -> Word16
byteSwap16 w = ((w `shiftL` 8) .&. 0xff00) .|. ((w `shiftR` 8) .&. 0x00ff)

-- | Reverse the order of the bytes of a 'Word32'.
byteSwap32 :: Word32 -> Word32
byteSwap32 w =
  ((w `shiftL` 24) .&. 0xff000000)
    .|. ((w `shiftL` 8) .&. 0x00ff0000)
    .|. ((w `shiftR` 8) .&. 0x0000ff00)
    .|. ((w `shiftR` 24) .&. 0x000000ff)

-- | Reverse the order of the bytes of a 'Word64'.
byteSwap64 :: Word64 -> Word64
byteSwap64 w = (lo `shiftL` 32) .|. hi
  where
    lo = fromIntegral (byteSwap32 (fromIntegral (w .&. 0xffffffff))) :: Word64
    hi = fromIntegral (byteSwap32 (fromIntegral (w `shiftR` 32))) :: Word64
