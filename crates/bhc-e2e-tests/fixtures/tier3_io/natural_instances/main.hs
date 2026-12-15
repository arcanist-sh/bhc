-- base's Natural: literals through its `fromInteger`, and its Real, Enum
-- and Integral instances (closure IO model: the eager model does not load
-- GHC.Num.Natural).
import Numeric.Natural

main :: IO ()
main = do
  let n = 18446744073709551620 :: Natural
  print (n, toInteger n, n + 1)
  print (n `div` 7, n `mod` 7, quotRem n 1000, divMod (17 :: Natural) 5)
  print (fromIntegral (12 :: Natural) :: Int, fromIntegral (5 :: Int) :: Natural)
  print [3 :: Natural .. 6]
  print (take 4 [10 :: Natural, 7 ..], [1 :: Natural, 4 .. 12])
  print (toRational (6 :: Natural), even (4 :: Natural), gcd (12 :: Natural) 18)
  print (succ (9 :: Natural), pred (9 :: Natural), fromEnum (41 :: Natural))
  print (realToFrac (3 :: Natural) :: Double)
