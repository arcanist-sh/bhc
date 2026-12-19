{-# LANGUAGE GeneralizedNewtypeDeriving #-}
module Main where
import Data.Int
newtype A = A Int8 deriving (Eq, Ord, Num, Enum, Real, Integral, Show)
newtype B = B A deriving (Eq, Ord, Num, Enum, Real, Integral, Show)
poly :: Num a => a -> a
poly x = x * 2 + 1
main :: IO ()
main = do
  print (A 100 + 100, B 100 + 100, poly (B 3), poly (A 70))
  print (toInteger (B (A 5)), fromIntegral (B 9) * (2 :: Int), B 9 `div` 2, [B 1 .. 3])
