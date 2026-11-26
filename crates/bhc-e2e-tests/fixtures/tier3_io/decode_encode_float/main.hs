-- RealFloat's decodeFloat/encodeFloat (binary's Double and Float instances):
-- the IEEE decode, exact for subnormals, Float and Double, and round trips.
roundTrip :: Double -> Double
roundTrip d = let (m, e) = decodeFloat d in encodeFloat m e

roundTripF :: Float -> Float
roundTripF f = let (m, e) = decodeFloat f in encodeFloat m e

main :: IO ()
main = do
  print (decodeFloat (1.0 :: Double), decodeFloat (-0.75 :: Double), decodeFloat (0 :: Double))
  print (decodeFloat (1.0 :: Float), decodeFloat (3.14159 :: Float))
  print (decodeFloat (5.0e-324 :: Double), decodeFloat (1.7976931348623157e308 :: Double))
  print (map roundTrip [1.5, -2.25, 1.0e-310, 6.02e23, 0.1])
  print (map roundTripF [1.5, 0.1, -7.25])
  print (encodeFloat 3 (-1) :: Double, encodeFloat 1 1024 :: Double, encodeFloat 1 (-1075) :: Double)
  print (encodeFloat (2 ^ 70) (-70) :: Double)
