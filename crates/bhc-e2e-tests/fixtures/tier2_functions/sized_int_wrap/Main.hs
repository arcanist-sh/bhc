-- Sized integers wrap at their width, as in GHC; a bignum Integer
-- converts to Double whole; an annotation on one list element types
-- the whole list.
import Data.Int
import Data.List (isPrefixOf)
import Data.Word

addP :: Num a => a -> a -> a
addP x y = x + y * 2

sumP :: Num a => [a] -> a
sumP = go 0
  where
    go acc [] = acc
    go acc (x : xs) = go (acc + x) xs

powP :: Num a => a -> Int -> a
powP b k = if k == 0 then 1 else b * powP b (k - 1)

main :: IO ()
main = do
  print ((250 :: Word8) + 7, (7 :: Word8) - 250, (7 :: Word8) * 250, negate (7 :: Word8))
  print (fromIntegral ((-3) :: Int) :: Word8, fromIntegral (300 :: Int) :: Int8)
  print (sum [7, 250, 12 :: Word8], product [7, 250 :: Word8], (7 :: Word8) ^ (5 :: Int))
  print (lcm (7 :: Word8) 250, div (250 :: Word8) 7, mod (250 :: Word8) 7)
  print (addP 7 (250 :: Word8), sumP [7, 250, 12 :: Word8], powP (7 :: Word8) 9)
  print (foldl (-) 7 [250, 12 :: Word8], foldr (+) 0 [7, 12 :: Word8])
  print ((100 :: Int8) + 100, (200 :: Word16) * 400, (maxBound :: Word32) + 1)
  let n = (2 ^ 70) :: Integer
  print (fromIntegral n :: Double, fromInteger (negate n) :: Double)
  print (fromIntegral (2 ^ 64 + 5 :: Integer) :: Int)
  print (isPrefixOf [Nothing] [Nothing :: Maybe Int], isPrefixOf [Just 2] [Just 1 :: Maybe Int])
