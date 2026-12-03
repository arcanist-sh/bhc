wild :: Integral i => i -> Int
wild n = fromIntegral n

plus :: Integral i => i -> Int
plus n = fromIntegral n + 1

big :: Integral i => i -> Integer
big n = toInteger n

dbl :: Integral i => i -> Double
dbl n = fromIntegral n

half :: Integral i => i -> Double
half n = dbl n / 2

choose :: Integral i => Bool -> i -> Int
choose b n = if b then fromIntegral n else 0

conv :: (Integral i, Num o) => i -> o
conv n = fromIntegral n

real :: Real r => r -> Double
real n = realToFrac n

len :: Num o => [a] -> o
len xs = fromIntegral (length xs)

local :: Integral i => i -> Int
local n = go n
  where
    go x = fromIntegral x * 2

wrap :: Integral j => j -> Int
wrap n = wild (n + 1)

digits :: Integral i => i -> [Int]
digits n
  | n < 10 = [fromIntegral n]
  | otherwise = digits (n `div` 10) ++ [fromIntegral (n `mod` 10)]

main :: IO ()
main = do
  print (wild (5 :: Integer), wild (5 :: Int))
  print (plus (5 :: Integer), plus (5 :: Int))
  print (big (5 :: Integer) * 10 ^ (20 :: Int), big (5 :: Int) * 10 ^ (20 :: Int))
  print (dbl (5 :: Integer), dbl (5 :: Int), half (5 :: Int), half (7 :: Integer))
  print (choose True (5 :: Integer), choose False (5 :: Int))
  print (conv (5 :: Integer) :: Int, conv (5 :: Int) :: Double, conv (5 :: Int) :: Integer)
  print (real (2.5 :: Double), real (2 :: Int))
  print (len "abc" :: Int, len "abc" :: Integer, len "ab" / (4 :: Double))
  print (local (5 :: Integer), local (5 :: Int))
  print (wrap (5 :: Integer), wrap (6 :: Int))
  print (digits (12345678901234567890123 :: Integer), digits (907 :: Int))
