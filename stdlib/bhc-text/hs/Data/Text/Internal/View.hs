{-# LANGUAGE MagicHash, UnboxedTuples #-}
-- |
-- Module      : Data.Text.Internal.View
-- Description : text's Text representation, as conversions
-- License     : BSD-3-Clause
--
-- In text 2 a 'Text' is @Text Array Int Int@: UTF-8 bytes, an offset and a
-- length in bytes. bhc's 'Text' is its own runtime object, so @Text@ is a
-- view: bhc-lower compiles the constructor to 'textFromArray#' and the
-- pattern to 'textToArray#'. Both copy the bytes.
--
-- An import of @Data.Text.Internal@ also imports these (the companion
-- imports of @bhc-lower@).
module Data.Text.Internal.View
  ( textFromArray#
  , textToArray#
  ) where

import qualified Data.ByteString as B
import Data.Text (Text)
import Data.Text.Array (Array (..))
import Data.Text.Encoding (decodeUtf8, encodeUtf8)
import GHC.PrimState
import System.IO.Unsafe (unsafePerformIO)

-- | @Text arr off len@: the text of those bytes.
textFromArray# :: Array -> Int -> Int -> Text
textFromArray# (ByteArray ba) off len =
  decodeUtf8 (B.pack [indexWord8Array# ba i | i <- [off .. off + len - 1]])

-- | The pattern @Text arr off len@: the UTF-8 bytes in a new array, offset
-- 0, and their number.
textToArray# :: Text -> (Array, Int, Int)
textToArray# t = (ByteArray ba, 0, length bytes)
  where
    bytes = B.unpack (encodeUtf8 t)
    ba =
      unsafePerformIO
        ( ioFromState#
            ( \s0 -> case newByteArray# (length bytes) s0 of
                (# s1, mba #) -> case fill mba 0 bytes s1 of
                  s2 -> unsafeFreezeByteArray# mba s2
            )
        )
    fill _ _ [] s = s
    fill mba i (w : rest) s = fill mba (i + 1) rest (writeWord8Array# mba i w s)
{-# NOINLINE textToArray# #-}
