{-# LANGUAGE OverloadedStrings #-}
module Main where
import Prelude hiding (concatMap)
import Data.String
newtype N = N String deriving Show
instance IsString N where fromString = N
concatMap :: Int -> Int
concatMap = (+ 1)
main :: IO ()
main = do
  print [c | c <- "pq"]
  print [(x, y) | x <- [1 .. 3 :: Int], y <- "ab", odd x]
  print (concatMap 3, N "a")
