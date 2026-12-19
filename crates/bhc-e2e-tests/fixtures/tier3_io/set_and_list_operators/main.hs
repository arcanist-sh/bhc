module Main where

import qualified Data.Set as S
import Data.Set (Set, insert, union, (\\))
import qualified Data.List as L
import qualified Data.Map as M

setDiff :: Set Int -> Set Int -> Set Int
setDiff xs ys = xs \\ ys

listDiff :: [Int] -> [Int] -> [Int]
listDiff xs ys = xs L.\\ ys

main :: IO ()
main = do
  print (setDiff (S.fromList [1, 2, 3]) (S.fromList [2]))
  print (listDiff [1, 2, 3, 2] [2])
  print (insert 2 (S.fromList [1, 3 :: Int]))
  print (L.insert 2 [1, 3 :: Int])
  print (union (S.fromList "ab") (S.fromList "bc"))
  print (L.union "ab" "bc")
  print (M.fromList [(1 :: Int, 'a'), (2, 'b')] M.\\ M.fromList [(1, ())])
