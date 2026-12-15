-- toRational of an Int, Integer and Double (a Double's exact fraction; it
-- printed an address, or the Double's bits as an integer), and fromRational
-- to Double (it was the identity).
import Data.Ratio (denominator, numerator, (%))

main :: IO ()
main = do
  print (toRational (3 :: Int), toRational (0.75 :: Double), toRational (-2.5 :: Double))
  print (toRational (0.1 :: Double), toRational (2 :: Integer))
  print (numerator (toRational (1.25 :: Double)), denominator (toRational (1.25 :: Double)))
  print (toRational (1.25 :: Double) + 1 % 4)
  print (fromRational (3 % 8) :: Double, fromRational (toRational (0.3 :: Double)) :: Double)
  print (fromRational (1 / 2) :: Double)
