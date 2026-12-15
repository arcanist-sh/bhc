-- |
-- Module      : Data.ByteString.Builder.Prim
-- Description : Primitive encodings for Builders
-- License     : BSD-3-Clause
--
-- Part of BHC's bytestring support. bytestring's primitives write a fixed
-- or bounded number of bytes into a buffer; here a primitive is the
-- 'Builder' it produces for a value, which gives the same bytes. The
-- combinators that build primitives from others (@>$<@, @>*<@,
-- @condB@, …) are the ones packages use with these encodings.
module Data.ByteString.Builder.Prim
  ( -- * Primitives
    FixedPrim
  , BoundedPrim
  , primFixed
  , primBounded
  , primMapListFixed
  , primMapListBounded
  , liftFixedToBounded
  , emptyF
  , emptyB
  , (>$<)
  , (>*<)
  , condB
    -- * Encodings
  , char7
  , char8
  , charUtf8
  , word8
  , int8
  , word16BE
  , word32BE
  , word64BE
  , word16LE
  , word32LE
  , word64LE
  , int16BE
  , int32BE
  , int64BE
  , int16LE
  , int32LE
  , int64LE
  , wordHost
  , word16Host
  , word32Host
  , word64Host
  , intHost
  , int16Host
  , int32Host
  , int64Host
  , floatBE
  , doubleBE
  , floatLE
  , doubleLE
  , floatHost
  , doubleHost
  ) where

import Data.ByteString.Builder (Builder)
import qualified Data.ByteString.Builder as B
import Data.Int
import Data.Word

infixr 5 >*<
infixl 4 >$<

-- | An encoding of a value as a fixed number of bytes.
newtype FixedPrim a = FixedPrim (a -> Builder)

-- | An encoding of a value as at most some number of bytes.
newtype BoundedPrim a = BoundedPrim (a -> Builder)

primFixed :: FixedPrim a -> a -> Builder
primFixed (FixedPrim f) = f

primBounded :: BoundedPrim a -> a -> Builder
primBounded (BoundedPrim f) = f

primMapListFixed :: FixedPrim a -> [a] -> Builder
primMapListFixed (FixedPrim f) xs = foldr (\x acc -> B.append (f x) acc) B.empty xs

primMapListBounded :: BoundedPrim a -> [a] -> Builder
primMapListBounded (BoundedPrim f) xs = foldr (\x acc -> B.append (f x) acc) B.empty xs

liftFixedToBounded :: FixedPrim a -> BoundedPrim a
liftFixedToBounded (FixedPrim f) = BoundedPrim f

emptyF :: FixedPrim a
emptyF = FixedPrim (const B.empty)

emptyB :: BoundedPrim a
emptyB = BoundedPrim (const B.empty)

-- | Encode a value by encoding what the function makes of it.
(>$<) :: (b -> a) -> FixedPrim a -> FixedPrim b
g >$< FixedPrim f = FixedPrim (\x -> f (g x))

-- | Encode a pair by encoding its components one after the other.
(>*<) :: FixedPrim a -> FixedPrim b -> FixedPrim (a, b)
FixedPrim f >*< FixedPrim g = FixedPrim (\(a, b) -> B.append (f a) (g b))

-- | The first encoding when the predicate holds, else the second.
condB :: (a -> Bool) -> BoundedPrim a -> BoundedPrim a -> BoundedPrim a
condB p (BoundedPrim f) (BoundedPrim g) = BoundedPrim (\x -> if p x then f x else g x)

char7, char8 :: FixedPrim Char
char7 = FixedPrim B.char7
char8 = FixedPrim B.char8

charUtf8 :: BoundedPrim Char
charUtf8 = BoundedPrim B.charUtf8

word8 :: FixedPrim Word8
word8 = FixedPrim B.word8

int8 :: FixedPrim Int8
int8 = FixedPrim (\i -> B.word8 (fromIntegral i))

word16BE, word16LE, word16Host :: FixedPrim Word16
word16BE = FixedPrim B.word16BE
word16LE = FixedPrim B.word16LE
word16Host = FixedPrim B.word16Host

word32BE, word32LE, word32Host :: FixedPrim Word32
word32BE = FixedPrim B.word32BE
word32LE = FixedPrim B.word32LE
word32Host = FixedPrim B.word32Host

word64BE, word64LE, word64Host :: FixedPrim Word64
word64BE = FixedPrim B.word64BE
word64LE = FixedPrim B.word64LE
word64Host = FixedPrim B.word64Host

wordHost :: FixedPrim Word
wordHost = FixedPrim (\w -> B.word64Host (fromIntegral w))

int16BE, int16LE, int16Host :: FixedPrim Int16
int16BE = FixedPrim B.int16BE
int16LE = FixedPrim B.int16LE
int16Host = FixedPrim B.int16Host

int32BE, int32LE, int32Host :: FixedPrim Int32
int32BE = FixedPrim B.int32BE
int32LE = FixedPrim B.int32LE
int32Host = FixedPrim B.int32Host

int64BE, int64LE, int64Host :: FixedPrim Int64
int64BE = FixedPrim B.int64BE
int64LE = FixedPrim B.int64LE
int64Host = FixedPrim B.int64Host

intHost :: FixedPrim Int
intHost = FixedPrim (\i -> B.int64Host (fromIntegral i))

floatBE, floatLE, floatHost :: FixedPrim Float
floatBE = FixedPrim B.floatBE
floatLE = FixedPrim B.floatLE
floatHost = FixedPrim B.floatHost

doubleBE, doubleLE, doubleHost :: FixedPrim Double
doubleBE = FixedPrim B.doubleBE
doubleLE = FixedPrim B.doubleLE
doubleHost = FixedPrim B.doubleHost
