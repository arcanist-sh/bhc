{-# LANGUAGE MagicHash #-}
-- |
-- Module      : Data.ByteString.Internal.Create
-- Description : bytestring's functions for filling a buffer
-- License     : BSD-3-Clause
--
-- An import of @Data.ByteString.Internal@ also imports these (the companion
-- imports of @bhc-lower@). bhc's 'ByteString' is a runtime object of its
-- own, so a buffer is filled through a pointer and then copied into one
-- ("Data.ByteString.Internal.View").
module Data.ByteString.Internal.Create
  ( mallocByteString
  , create
  , createUptoN
  , createAndTrim
  , createAndTrim'
  , unsafeCreate
  , unsafeCreateUptoN
  , toForeignPtr
  , toForeignPtr0
  , fromForeignPtr
  , fromForeignPtr0
  , w2c
  , c2w
  , isSpaceWord8
  , isSpaceChar8
  ) where

import Data.ByteString (ByteString)
import Data.ByteString.Internal.View (bsFromForeignPtr#, bsFromPS#, bsToForeignPtr#)
import Data.Char (chr, ord)
import Data.Word (Word8)
import Foreign.ForeignPtr (ForeignPtr, mallocForeignPtrBytes, withForeignPtr)
import Foreign.Ptr (Ptr)
import System.IO.Unsafe (unsafePerformIO)

-- | A buffer of that many bytes, uninitialised.
mallocByteString :: Int -> IO (ForeignPtr a)
mallocByteString n = mallocForeignPtrBytes (max n 1)

-- | The 'ByteString' of @n@ bytes the action fills in.
--
-- ==== __Complexity__
--
-- * Time: O(n), and the action's
create :: Int -> (Ptr Word8 -> IO ()) -> IO ByteString
create n fill = do
  fp <- mallocByteString n
  withForeignPtr fp fill
  return $! bsFromForeignPtr# fp n

-- | Like 'create', keeping as many bytes as the action returns.
createUptoN :: Int -> (Ptr Word8 -> IO Int) -> IO ByteString
createUptoN n fill = do
  fp <- mallocByteString n
  used <- withForeignPtr fp fill
  return $! bsFromForeignPtr# fp used

-- | The same as 'createUptoN' here: the bytes are copied either way.
createAndTrim :: Int -> (Ptr Word8 -> IO Int) -> IO ByteString
createAndTrim = createUptoN

-- | Like 'createAndTrim', the action returning the offset of the first byte
-- to keep, how many to keep, and a result.
createAndTrim' :: Int -> (Ptr Word8 -> IO (Int, Int, a)) -> IO (ByteString, a)
createAndTrim' n fill = do
  fp <- mallocByteString n
  (off, used, res) <- withForeignPtr fp fill
  let bs = bsFromPS# fp off used
  bs `seq` return (bs, res)

-- | 'create' as a pure value: the action must depend on nothing else.
unsafeCreate :: Int -> (Ptr Word8 -> IO ()) -> ByteString
unsafeCreate n fill = unsafePerformIO (create n fill)
{-# NOINLINE unsafeCreate #-}

-- | 'createUptoN' as a pure value.
unsafeCreateUptoN :: Int -> (Ptr Word8 -> IO Int) -> ByteString
unsafeCreateUptoN n fill = unsafePerformIO (createUptoN n fill)
{-# NOINLINE unsafeCreateUptoN #-}

-- | A buffer holding a copy of the bytes, the offset of the first (0) and
-- their number.
toForeignPtr :: ByteString -> (ForeignPtr Word8, Int, Int)
toForeignPtr bs = case bsToForeignPtr# bs of
  (fp, n) -> (fp, 0, n)

-- | 'toForeignPtr' without the offset.
toForeignPtr0 :: ByteString -> (ForeignPtr Word8, Int)
toForeignPtr0 = bsToForeignPtr#

-- | The bytes at an offset past the pointer, copied.
fromForeignPtr :: ForeignPtr Word8 -> Int -> Int -> ByteString
fromForeignPtr = bsFromPS#

-- | The bytes at the pointer, copied.
fromForeignPtr0 :: ForeignPtr Word8 -> Int -> ByteString
fromForeignPtr0 = bsFromForeignPtr#

-- | The character of a byte (Latin-1).
w2c :: Word8 -> Char
w2c w = chr (fromIntegral w)

-- | The low byte of a character.
c2w :: Char -> Word8
c2w c = fromIntegral (ord c)

-- | Whether a byte is white space in Latin-1.
isSpaceWord8 :: Word8 -> Bool
isSpaceWord8 w = w == 0x20 || (w >= 0x09 && w <= 0x0d) || w == 0xa0

-- | Whether a character below 256 is white space.
isSpaceChar8 :: Char -> Bool
isSpaceChar8 = isSpaceWord8 . c2w
