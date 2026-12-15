sumTo :: Integral i => i -> (Int, Double)
sumTo n = (go n, go n)
  where
    go :: (Integral a, Num b) => a -> b
    go k = if k == 0 then 0 else fromIntegral k + go (k - 1)

powers :: Num a => a -> (a, Int, Integer)
powers n = (pw n 3, pw 2 3, pw 2 70)
  where
    pw :: Num b => b -> Int -> b
    pw b k = if k == 0 then 1 else b * pw b (k - 1)

collatz :: Integral i => i -> Int
collatz n = go n 0
  where
    go k acc
      | k == 1 = acc
      | even k = go (k `div` 2) (acc + 1)
      | otherwise = go (3 * k + 1) (acc + 1)

main :: IO ()
main = do
  print (powers (3 :: Integer), powers (1.5 :: Double), powers (2 :: Int))
  print (collatz (27 :: Integer), collatz (27 :: Int))
  print (sumTo (4 :: Integer), sumTo (4 :: Int))
  print (go (4 :: Integer) :: Int, go (4 :: Int) :: Double)
  where
    go :: (Integral a, Num b) => a -> b
    go k = if k == 0 then 0 else fromIntegral k + go (k - 1)
