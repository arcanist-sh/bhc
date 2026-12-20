{-# LANGUAGE Arrows #-}
module Main where

import Control.Arrow

applied :: Int -> Int
applied = proc x -> (\y -> returnA -< x + y) (x * 2)

main :: IO ()
main = print (applied 3)
