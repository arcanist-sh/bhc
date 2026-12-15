{-# LANGUAGE MagicHash, UnboxedTuples #-}
-- |
-- Module      : Data.Array.Byte
-- Description : Boxed byte arrays
-- License     : BSD-3-Clause
--
-- base's 'ByteArray' and 'MutableByteArray', boxing the primitive arrays of
-- "GHC.PrimState".
module Data.Array.Byte
  ( ByteArray (..)
  , MutableByteArray (..)
  ) where

import GHC.PrimState
import System.IO.Unsafe (unsafePerformIO)
import Data.List.NonEmpty (NonEmpty (..))
import Data.Word (Word8)
import Numeric (showHex)

-- | An immutable array of bytes.
data ByteArray = ByteArray ByteArray#

-- | A mutable array of bytes of state thread @s@.
data MutableByteArray s = MutableByteArray (MutableByteArray# s)

bytes :: ByteArray -> [Word8]
bytes (ByteArray ba) = [indexWord8Array# ba i | i <- [0 .. sizeofByteArray# ba - 1]]


instance Eq ByteArray where
  a == b = bytes a == bytes b

instance Ord ByteArray where
  compare a b = compare (bytes a) (bytes b)

instance Show ByteArray where
  showsPrec _ ba rest = "[" ++ commaSep (map hex (bytes ba)) ++ "]" ++ rest
    where
      hex x = "0x" ++ (if x < 16 then "0" else "") ++ showHex x ""
      commaSep [] = ""
      commaSep [x] = x
      commaSep (x : xs) = x ++ ", " ++ commaSep xs

instance Semigroup ByteArray where
  a <> b = fromBytes (bytes a ++ bytes b)
  sconcat (a :| as) = fromBytes (concatMap bytes (a : as))
  stimes n a = fromBytes (concat (replicate (fromIntegral n) (bytes a)))

instance Monoid ByteArray where
  mempty = fromBytes []

-- A byte array holding the bytes.
fromBytes :: [Word8] -> ByteArray
fromBytes ws = unsafePerformIO (ioFromState# (\s0 ->
  case newByteArray# (length ws) s0 of
    (# s1, mba #) -> case fill mba 0 ws s1 of
      s2 -> case unsafeFreezeByteArray# mba s2 of
        (# s3, ba #) -> (# s3, ByteArray ba #)))
  where
    fill _ _ [] s = s
    fill mba i (x : xs) s = fill mba (i + 1) xs (writeWord8Array# mba i x s)
