-- `numerator`/`denominator` are `Integer`s: usable at `Integer`, and a
-- tuple holding one keeps the `Double` beside it typed.
import Data.Ratio

half :: Rational -> Integer
half r = numerator r `div` 2

main :: IO ()
main = do
  let r = 3 % 4 + 1 % 6 :: Rational
  print (numerator r, fromRational r :: Double)
  print (r, numerator r, denominator r, fromRational r :: Double)
  let q = 10 % 3 :: Rational
      n = numerator q :: Integer
  print (n * 1000000000000, half q, denominator q + 1)
  print (fromIntegral (numerator q) / 2 :: Double)
  print (map numerator [1 % 2, 3 % 4 :: Rational])
