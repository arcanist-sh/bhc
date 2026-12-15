two :: Integral i => i -> (Int, Double)
two n = (go n, go n)
  where
    go :: (Integral a, Num b) => a -> b
    go x = fromIntegral x * 2

mix :: Integral i => i -> (Double, Integer)
mix n = (f n (3 :: Int), f (7 :: Int) n)
  where
    f :: (Integral a, Integral b, Num c) => a -> b -> c
    f a b = fromIntegral a + fromIntegral b

mixed :: Integral i => i -> Double
mixed n = scale (fromIntegral n) + fromIntegral (n `div` 2)
  where
    scale x = x / 4

main :: IO ()
main = do
  print (two (5 :: Integer), two (5 :: Int))
  print (mix (2 :: Integer), mix (2 :: Int))
  print (top (5 :: Integer) :: Int, top (5 :: Int) :: Double)
  print (mixed (10 :: Integer), mixed (10 :: Int))
  where
    top :: (Integral a, Num b) => a -> b
    top x = fromIntegral x * 2
