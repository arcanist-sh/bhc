-- Rationals shown inside lists, tuples and Maybe, and compared directly:
-- the comparisons failed LLVM verification (pretty's HughesPJClass), and a
-- Rational inside a container was shown as its address.
module Main where

import Data.Ratio

main :: IO ()
main = do
  let a = 3 % 4 :: Rational
      b = 1 % 2 :: Rational
  print (a > b, a < b, a >= a, b <= a, a == a, a /= b)
  print (compare a b, negate b < 0)
  print [a, b]
  print (a, b)
  print (Just a)
  print (negate b)
  print (Just (negate b))
