-- A function quantified over two numeric type variables gets a specialized
-- copy whose occurrences take their own resolved types (#187): the integral
-- and the fractional variable each get their image, so `fromIntegral f` is
-- `Int -> Double`, not `Double -> Double`.
dm :: (RealFrac a, Integral b) => a -> a -> (b, a)
dm n d = (f, n - fromIntegral f * d)
  where f = floor (n / d)

scale :: (Integral b, Fractional a) => b -> a -> a
scale k x = fromIntegral k * x + 1

conv :: (Integral a, Num b) => a -> b
conv n = fromIntegral n * 2

main :: IO ()
main = do
  print (dm (-7.5 :: Double) 2 :: (Int, Double), dm (7.5 :: Double) 2 :: (Integer, Double))
  print (scale (3 :: Int) (0.5 :: Double), scale (2 :: Integer) (1.5 :: Double))
  print (conv (21 :: Int) :: Double, conv (5 :: Int) :: Int)
