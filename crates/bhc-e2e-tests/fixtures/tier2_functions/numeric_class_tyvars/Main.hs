-- Class-polymorphic numeric and enumeration code at Double, Float, Integer
-- and enumerations, through numeric specialization: library functions
-- (sum, /, fromIntegral, divMod at a type variable) and local ones.
import Lib

data Color = Red | Green | Blue deriving (Show, Enum, Bounded)

enumAll :: (Enum a, Bounded a) => [a]
enumAll = [minBound .. maxBound]

sumL :: Num a => [a] -> a
sumL xs = sum xs

fromLen :: Num a => [b] -> a
fromLen xs = fromIntegral (length xs)

main :: IO ()
main = do
  print (sumSq [1, 2, 3 :: Int], sumSq [0.5, 1.5 :: Double], sumSq [10 :: Integer, 20])
  print (avg [1, 2, 4 :: Double], avg [1, 2 :: Float])
  print (halve (7 :: Int), halve (-7 :: Integer))
  print (scale 3 [1, 2 :: Int], scale 0.5 [4, 6 :: Double])
  print (poly (2 :: Int), poly (0.5 :: Double), poly (100000 :: Integer))
  print (norm1 (Vec (-3) (4 :: Int)), norm1 (Vec 1.5 (-2.5 :: Double)))
  print (scaleBy 3 (Vec 1 (2 :: Int)), scaleBy 2 (Vec 0.25 (1.5 :: Double)))
  print (sumL [0.5, 1.5 :: Double], sumL [10 ^ 20, 1 :: Integer])
  print (fromLen "abc" :: Double)
  print (enumAll :: [Color])
  print (enumAll :: [Bool])
  print (enumAll :: [Ordering])
