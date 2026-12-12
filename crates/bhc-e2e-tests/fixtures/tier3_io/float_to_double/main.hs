main :: IO ()
main = do
  let f = 0.1 :: Float
  print (realToFrac f :: Double)
  print (realToFrac (0.1 :: Float) :: Double)
  print (float2 0.3)
  print (map realToFrac [0.1, 0.2 :: Float] :: [Double])
  print (f * 3, realToFrac (f * 3) :: Double)
  print (realToFrac (1.1 :: Double) :: Float)
  where float2 :: Float -> Double
        float2 = realToFrac
