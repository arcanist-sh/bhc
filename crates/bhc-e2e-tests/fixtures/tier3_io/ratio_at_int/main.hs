module Main where
import Data.Ratio
import Data.Int
half :: Ratio Int
half = 1 % 2
f :: Integral a => a -> a -> Ratio a
f a b = (a % b) + 1
main :: IO ()
main = do
  print half
  print (half + 1 % 3, numerator half)
  print (f (3 :: Int) 4, f (3 :: Integer) 4)
  print (truncate ((7 % 2) * 2) :: Int)
