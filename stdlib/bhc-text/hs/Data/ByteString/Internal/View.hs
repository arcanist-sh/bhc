{-# LANGUAGE MagicHash #-}
-- |
-- Module      : Data.ByteString.Internal.View
-- Description : bytestring's ByteString representation, as conversions
-- License     : BSD-3-Clause
--
-- In bytestring a strict 'ByteString' is @BS (ForeignPtr Word8) Int@, and
-- code such as hashable takes one apart through that constructor. bhc's
-- 'ByteString' is a runtime object of its own, so @BS@ is a view:
-- bhc-lower compiles the constructor to 'bsFromForeignPtr#' and the pattern
-- @BS fp n@ to a view through 'bsToForeignPtr#'. Both copy the bytes,
-- which is sound because a ByteString is immutable.
--
-- An import of @Data.ByteString.Internal@ also imports these (the
-- companion imports of @bhc-lower@).
module Data.ByteString.Internal.View
  ( bsFromForeignPtr#
  , bsToForeignPtr#
  , bsFromPS#
  , bsToPS#
  ) where

import Data.ByteString (ByteString, pack)
import Data.ByteString.Unsafe (unsafeUseAsCStringLen)
import Data.Word (Word8)
import Foreign.ForeignPtr (ForeignPtr, mallocForeignPtrBytes, withForeignPtr)
import Foreign.Marshal.Utils (copyBytes)
import Foreign.Ptr (castPtr)
import Foreign.Storable (peekByteOff)
import System.IO.Unsafe (unsafePerformIO)

-- | @BS fp n@: the @n@ bytes at the pointer, copied.
--
-- ==== __Complexity__
--
-- * Time: O(n)
bsFromForeignPtr# :: ForeignPtr Word8 -> Int -> ByteString
bsFromForeignPtr# fp n = unsafePerformIO (withForeignPtr fp (\p -> fmap pack (go p (n - 1) [])))
  where
    go p i acc
      | i < 0 = return acc
      | otherwise = do
          w <- peekByteOff p i :: IO Word8
          go p (i - 1) (w : acc)
{-# NOINLINE bsFromForeignPtr# #-}

-- | The pattern @BS fp n@: a new buffer holding a copy of the bytes, and
-- their number.
--
-- ==== __Complexity__
--
-- * Time: O(n)
bsToForeignPtr# :: ByteString -> (ForeignPtr Word8, Int)
bsToForeignPtr# bs = unsafePerformIO (unsafeUseAsCStringLen bs (\(src, n) -> do
  fp <- mallocForeignPtrBytes (max n 1)
  withForeignPtr fp (\dst -> copyBytes dst (castPtr src) n)
  return (fp, n)))
{-# NOINLINE bsToForeignPtr# #-}

-- | @PS fp off n@: the @n@ bytes at @off@ past the pointer, copied.
--
-- ==== __Complexity__
--
-- * Time: O(n)
bsFromPS# :: ForeignPtr Word8 -> Int -> Int -> ByteString
bsFromPS# fp off n = unsafePerformIO (withForeignPtr fp (\p -> fmap pack (go p (off + n - 1) [])))
  where
    go p i acc
      | i < off = return acc
      | otherwise = do
          w <- peekByteOff p i :: IO Word8
          go p (i - 1) (w : acc)
{-# NOINLINE bsFromPS# #-}

-- | The pattern @PS fp off n@: a copy of the bytes at offset 0.
--
-- ==== __Complexity__
--
-- * Time: O(n)
bsToPS# :: ByteString -> (ForeignPtr Word8, Int, Int)
bsToPS# bs = case bsToForeignPtr# bs of
  (fp, n) -> (fp, 0, n)
