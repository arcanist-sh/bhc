module Main where
import Data.Ratio
main :: IO ()
main = do
  print ((1 % 2) / (1 % 3))
  print ((1 % 2 :: Rational) / (1 % 3))
  print (recip (1 % 3))
  let r = 1 % 2 :: Rational
  print (r / r)
  print ((1 % 2) * (1 % 3) / (1 % 4))
