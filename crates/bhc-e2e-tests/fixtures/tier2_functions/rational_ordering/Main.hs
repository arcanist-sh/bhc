-- Rational orders by value (#163): min/max, maximum/minimum, a comparison
-- in a section or lambda, and a bare integer literal in a [Rational].
import Data.Ratio

main :: IO ()
main = do
  let a = 3 % 4 :: Rational
      b = 1 % 2 :: Rational
  print (max a b, min a b)
  print (maximum [b, a, 1 % 3], minimum [b, a, 1 % 3])
  print (filter (> 0) [a, negate b, 0, 1 % 3])
  print (filter (\x -> x < 1 % 2) [a, b, 1 % 3, 2])
