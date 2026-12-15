-- Data.Foldable's `fold`, qualified and unqualified, at a user Monoid and at
-- a list Monoid (async's `replicateConcurrently_`), beside a program's own
-- function named `fold`.
module Main where

import Data.Foldable (fold)
import qualified Data.Foldable as F

newtype Acc = Acc [Int] deriving Show

instance Semigroup Acc where
  Acc a <> Acc b = Acc (a ++ b)

instance Monoid Acc where
  mempty = Acc []

foldTwice :: Int -> Int
foldTwice = (* 2)

main :: IO ()
main = do
  print (F.fold [Acc [1], Acc [2, 3]])
  print (fold [Acc [4], Acc []])
  putStrLn (fold ["ab", "cd"])
  print (F.fold [[1, 2], [3 :: Int]])
  print (foldTwice 21)
