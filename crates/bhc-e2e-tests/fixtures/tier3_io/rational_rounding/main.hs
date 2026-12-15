-- `floor`, `ceiling`, `round`, `truncate` and `properFraction` of a
-- `Rational`, exactly (they read the ratio as a Double and answered 0).
import Data.Ratio

main :: IO ()
main = do
  let rs = [10 / 3, -10 / 3, 5 % 2, 7 % 2, -5 % 2, 4 % 1] :: [Rational]
  print (map floor rs :: [Int])
  print (map ceiling rs :: [Int])
  print (map round rs :: [Int])
  print (map truncate rs :: [Int])
  print (map floor rs :: [Integer], map round rs :: [Integer])
  print (properFraction (10 / 3 :: Rational) :: (Int, Rational))
  print (properFraction (-7 % 2 :: Rational) :: (Int, Rational))
