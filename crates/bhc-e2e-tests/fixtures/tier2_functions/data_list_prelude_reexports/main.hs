-- `Data.List` re-exports the Prelude's list functions: `Data.List.sum` and
-- `L.maximum` resolve to them, also in a module that defines its own `sum`
-- (colour's Data.Colour.Chan). A `default` declaration is accepted.
module Main where

import qualified Data.List
import qualified Data.List as L

default (Integer, Double)

newtype Chan a = Chan a

sum :: Num a => [Chan a] -> Chan a
sum l = Chan (Data.List.sum [x | Chan x <- l])

main :: IO ()
main = do
  case Main.sum [Chan 1, Chan 2, Chan 3 :: Chan Int] of Chan n -> print n
  print (L.product [2, 3, 4 :: Int], L.maximum "hello", Data.List.length [True, False])
  print (L.map (* 2) [1, 2, 3 :: Int], L.filter even [1 .. 10 :: Int])
  print (L.foldr (:) [] "abc", L.reverse [1, 2, 3 :: Int], L.zip [1, 2 :: Int] "xy")
  print (2 ^ (10 :: Int))
