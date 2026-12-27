module Main where
import qualified Data.Map as M
import qualified Data.Set as S
import Data.List
class (Ord k, Show k) => Key k where { tag :: k -> Int; tag _ = 0 }
instance Key Char
instance Key a => Key [a]
main :: IO ()
main = do
  print (a1 "b" ["a", "b", "b"])
  print (a2 "b" [("a", 1), ("b", 2)])
  print (a3 ["b", "a", "b"])
  print (a4 ["b", "a", "b"])
  print (a5 ["b", "a", "b"])
  print (a6 "b" ["b", "a", "b"])
  print (a7 ["b", "a", "b"] ["a"])
  print (a8 ["b", "a", "b"])
a1 :: Key k => k -> [k] -> (Bool, Bool, Maybe Int)
a1 k xs = (k `elem` xs, k `notElem` xs, elemIndex k xs)
a2 :: Key k => k -> [(k, Int)] -> Maybe Int
a2 k xs = lookup k xs
a3 :: Key k => [k] -> ([k], [k], [[k]])
a3 xs = (nub xs, sort xs, group (sort xs))
a4 :: Key k => [k] -> (k, k)
a4 xs = (maximum xs, minimum xs)
a5 :: Key k => [k] -> ([k], Int)
a5 xs = (S.toList (S.fromList xs), M.size (M.fromListWith (+) [(x, 1 :: Int) | x <- xs]))
a6 :: Key k => k -> [k] -> (Maybe Int, Bool)
a6 k xs = (M.lookup k (M.fromList (zip xs [0 ..])), S.member k (S.fromList xs))
a7 :: Key k => [k] -> [k] -> ([k], [k], Bool)
a7 xs ys = (xs \\ ys, union xs ys, ys `isPrefixOf` xs)
a8 :: Key k => [k] -> ([k], [(k, k)])
a8 xs = (sortOn id xs, sort (zip xs (reverse xs)))
