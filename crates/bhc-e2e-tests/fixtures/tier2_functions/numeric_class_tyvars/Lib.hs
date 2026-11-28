module Lib (sumSq, avg, halve, scale, Vec (..), norm1, poly, Scaled (..)) where

sumSq :: Num a => [a] -> a
sumSq xs = sum (map (\x -> x * x) xs)

avg :: Fractional a => [a] -> a
avg xs = sum xs / fromIntegral (length xs)

halve :: Integral a => a -> (a, a)
halve n = n `divMod` 2

scale :: Num a => a -> [a] -> [a]
scale k = map (k *)

poly :: Num a => a -> a
poly x = 3 * x * x - 2 * x + 1

data Vec a = Vec a a deriving Show

norm1 :: (Num a, Ord a) => Vec a -> a
norm1 (Vec x y) = abs x + abs y

class Scaled f where
  scaleBy :: Int -> f -> f

instance Num a => Scaled (Vec a) where
  scaleBy k (Vec x y) = Vec (fromIntegral k * x) (fromIntegral k * y)

