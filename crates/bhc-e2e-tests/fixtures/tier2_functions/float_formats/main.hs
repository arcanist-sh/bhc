import Text.Printf (printf)
import Numeric (showFFloat, showEFloat, showGFloat)

main :: IO ()
main = do
  print [0.1, 1.0, 1.5e-3, 123456.789, 1.0e7, 1.0e-2, 0.1 + 0.2, 1/3, 2/3 :: Double]
  print [1.0e22, 5.0e-324, 1.7976931348623157e308 :: Double]
  print (fromIntegral (3 :: Int) :: Double, realToFrac (1.5 :: Float) :: Double, 1.5 :: Float)
  print (truncate (1e10 :: Double) :: Int, round (-2.5 :: Double) :: Int, round (-3.5 :: Double) :: Integer)
  print (properFraction (3.75 :: Double) :: (Int, Double), properFraction (-3.75 :: Double) :: (Int, Double))
  print (isNaN (0/0 :: Double), isInfinite (1/0 :: Double), 1/0 :: Double, -1/0 :: Double)
  print (floatDigits (1 :: Double), decodeFloat (1.5 :: Double), significand (8 :: Double), exponent (8 :: Double))
  print (showFFloat (Just 2) (3.14159 :: Double) "", showFFloat Nothing (2.5 :: Double) "")
  print (showEFloat (Just 3) (1234.5 :: Double) "", showGFloat (Just 2) (0.05 :: Double) "")
  printf "%.3f %8.2f %-8.2f| %e %g\n" (3.14159 :: Double) (2.5 :: Double) (2.5 :: Double) (1234.5 :: Double) (0.0001 :: Double)
  printf "%d %5d %-5d| %05d %x %o %c %s\n" (42 :: Int) (7 :: Int) (7 :: Int) (42 :: Int) (255 :: Int) (8 :: Int) 'z' "str"
  print (sqrt 16 :: Double, exp 1 :: Double, log 10 :: Double, sin 0 :: Double, atan2 1 1 :: Double, pi :: Double)
  print (2 ** 0.5 :: Double, 10 ^^ (-2) :: Double, logBase 2 1024 :: Double)
  print (minimum [3.5, -1.25, 2 :: Double], sum [0.1, 0.2, 0.3 :: Double], product [1.5, 2 :: Double])
  print (toRational (0.75 :: Double), fromRational (3/4) :: Double)
  print (div (-7) 2 :: Integer, mod (-7) 2 :: Integer, quot (-7) 2 :: Integer, rem (-7) 2 :: Integer, 2^64 `div` 3 :: Integer)
