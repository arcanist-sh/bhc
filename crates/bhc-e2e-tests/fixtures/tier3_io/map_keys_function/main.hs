module Main where
import qualified Data.Map as M
import qualified Data.Set as S
import Data.Char (toUpper)
main :: IO ()
main = do
  let m = M.fromList [("a", 1 :: Int), ("A", 2), ("b", 3)]
  print (M.mapKeys (map toUpper) m)
  print (M.mapKeys length m)
  print (M.mapKeys show (M.fromList [(1 :: Int, 'a'), (2, 'b')]))
  print (M.lookup "A" (M.mapKeys (map toUpper) m))
  print (S.map (map toUpper) (S.fromList ["a", "A", "c"]))
