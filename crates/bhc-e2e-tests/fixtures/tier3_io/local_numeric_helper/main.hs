-- Local functions without signatures, generalized over a number type:
-- each use passes its own type's arithmetic.
import Data.Word

both :: Num a => a -> (a, Int)
both v = (twice v, twice 3)
  where
    twice y = y + y

squares :: Int -> Double -> (Int, Double)
squares n d = (sq n, sq d)
  where
    sq x = x * x

sumP :: Num a => [a] -> a
sumP = go 0
  where
    go acc [] = acc
    go acc (x : xs) = go (acc + x) xs

pw :: Num a => a -> Int -> a
pw b k = go b k
  where
    go c j = if j == 0 then 1 else c * go c (j - 1)

main :: IO ()
main = do
  print (both (2.5 :: Double), both (4 :: Integer))
  print (squares 3 1.5)
  print (sumP [7, 250, 12 :: Word8], sumP [1.5, 2.25 :: Double])
  print (pw (2 :: Integer) 70, pw (1.5 :: Double) 2, pw (3 :: Word8) 6)
