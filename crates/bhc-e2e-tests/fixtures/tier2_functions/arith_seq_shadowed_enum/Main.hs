-- `[x .. y]` is the Prelude's Enum method even in a module that defines
-- its own `enumFromTo` (vector-stream's Data.Stream.Monadic).
module Main where

import Prelude hiding (enumFromTo)

newtype Bag = Bag [Int] deriving Show

-- A function of the Prelude method's name, as vector-stream's Stream one.
enumFromTo :: Int -> Int -> Bag
enumFromTo x y = Bag [x .. y]

main :: IO ()
main = do
  print (enumFromTo 1 4)
  print [2, 4 .. 10 :: Int]
  print (take 3 [7 :: Int ..], ['a' .. 'e'])
