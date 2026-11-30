{-# LANGUAGE MagicHash, UnboxedTuples, TypeFamilies #-}
-- GHC's Word#/Int# primops under the boxed approximation, bytestring's BS
-- constructor and pattern, and a newtype instance of a data family.
module Main where

import qualified Data.ByteString as B
import Data.ByteString.Internal (ByteString (..))
import Data.Word (Word8)
import Foreign.ForeignPtr (withForeignPtr)
import Foreign.Storable (peekByteOff)
import GHC.Exts

-- The product's high word and the low word's two 32-bit halves (bhc shows a
-- Word above 2^63 as negative, a known bug, so none is printed whole).
hiLo :: Word -> Word -> (Word, Word, Word)
hiLo a b = case timesWord2# a b of
  (# h, l #) -> (h, uncheckedShiftRL# l 32, and# l 0xFFFFFFFF)

secondByte :: ByteString -> IO (Word8, Int)
secondByte (BS fp n) = withForeignPtr fp (\p -> fmap (\w -> (w, n)) (peekByteOff p 1 :: IO Word8))

data family Box a
newtype instance Box Int = IntBox Int

unbox :: Box Int -> Int
unbox (IntBox n) = n

-- `tagToEnum#` at Bool (unordered-containers' `unsafeSameArray`).
sameInt :: Int -> Int -> Bool
sameInt (I# a) (I# b) = tagToEnum# (a ==# b)

main :: IO ()
main = do
  print (hiLo 0x123456789 0x987654321)
  print (byteSwap# 0x0102030405060708, xor# 12 10, popCnt# 255, clz# 1, ctz# 8)
  print (uncheckedShiftRL# 256 4, narrow8Word# 0x1FF, narrow8Int# 0xFF, narrow16Int# 0x7FFF)
  let b = B.pack [10, 20, 30]
  secondByte b >>= print
  case b of
    BS fp n -> print (B.unpack (BS fp (n - 1)))
  print (unbox (IntBox 7))
  print (sameInt 3 3, sameInt 3 4)
