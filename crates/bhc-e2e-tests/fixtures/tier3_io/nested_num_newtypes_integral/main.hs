{-# LANGUAGE GeneralizedNewtypeDeriving #-}
module Main where
import Data.Int
newtype A = A Int8 deriving (Eq, Ord, Num, Enum, Real, Integral, Show)
newtype B = B A deriving (Eq, Ord, Num, Enum, Real, Integral, Show)
main :: IO ()
main = do
  print (toInteger (A 5), fromIntegral (A 9) * (2 :: Int), A 9 `div` 2, [A 1 .. 3])
  print (A 9 `div` 2)
  print (B 9 `div` 2)
  print [B 1 .. 3]
  print (fromIntegral (B 9) * (2 :: Int))
  print (toInteger (B 5))
  print (fromIntegral (300 :: Int) :: A, fromIntegral (300 :: Integer) :: B, fromInteger 200 :: A)
  print (realToFrac (A 3) + (0.5 :: Double), toRational (B 3), fromIntegral (A 3) / (2 :: Double))
  print (map toInteger [A 1, A 2], quotRem (A 7) 2, divMod (B (-7)) 2)
