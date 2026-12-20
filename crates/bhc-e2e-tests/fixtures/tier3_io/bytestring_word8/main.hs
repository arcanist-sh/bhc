module Main where
import qualified Data.ByteString as B
import Data.ByteString (ByteString)
import qualified Data.ByteString.Lazy as L
import Data.Word
import Data.Int
f1 :: [Word8] -> ByteString
f1 = B.pack
f2 :: ByteString -> [Word8]
f2 = B.unpack
f3 :: ByteString -> Word8
f3 = B.head
f4 :: ByteString -> Word8
f4 = B.last
f5 :: ByteString -> Maybe (Word8, ByteString)
f5 = B.uncons
f6 :: ByteString -> Maybe (ByteString, Word8)
f6 = B.unsnoc
f7 :: Word8 -> ByteString -> ByteString
f7 = B.cons
f8 :: ByteString -> Word8 -> ByteString
f8 = B.snoc
f9 :: (Word8 -> Word8) -> ByteString -> ByteString
f9 = B.map
f10 :: (Word8 -> Bool) -> ByteString -> (ByteString, ByteString)
f10 = B.span
f11 :: (Word8 -> a -> a) -> a -> ByteString -> a
f11 = B.foldr
f12 :: (a -> Word8 -> a) -> a -> ByteString -> a
f12 = B.foldl'
f13 :: ByteString -> Int -> Word8
f13 = B.index
f14 :: Word8 -> ByteString -> Maybe Int
f14 = B.elemIndex
f15 :: Word8 -> ByteString
f15 = B.singleton
f16 :: [Word8] -> L.ByteString
f16 = L.pack
f17 :: L.ByteString -> Word8
f17 = L.head
f18 :: L.ByteString -> Int64
f18 = L.length
f19 :: (Word8 -> Bool) -> ByteString -> ByteString
f19 = B.filter
f20 :: Word8 -> ByteString -> Bool
f20 = B.elem
f21 :: Int -> Word8 -> ByteString
f21 = B.replicate
f22 :: (Word8 -> Bool) -> ByteString -> Bool
f22 p b = B.all p b || B.any p b
main :: IO ()
main = do
  let b = f1 [1, 200, 3]
  print (f2 b, f3 b, f4 b, f5 b, f6 b)
  print (f7 9 b, f8 b 9, f9 (+ 100) b, f10 (< 100) b)
  print (f11 (:) [] b, f12 (\a w -> a + fromIntegral w) (0 :: Int) b, f13 b 1, f14 3 b)
  print (f15 255, f16 [1, 2], f17 (f16 [7]), f18 (f16 [7, 8]), f19 even b, f20 3 b, f21 2 65, f22 (> 5) b)
  print (f3 b + 255, sum (B.unpack b), maximum (B.unpack b), B.head b + 100 + 200)
