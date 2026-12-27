module Main where
import Data.Foldable
g1, g2 :: Foldable t => t Int -> Int
g1 ds = foldr1 (+) ds
g2 ds = foldl1 (-) ds
g3 :: Foldable t => t Int -> (Int, Int, Int, Int, Bool, Bool, [Int], Maybe Int)
g3 t = (maximum t, minimum t, sum t, length t, null t, elem 3 t, toList t, find (> 1) t)
g4 :: Foldable t => t Int -> (Int, Int, Int, Bool, Bool, Int)
g4 t = (foldr' (+) 0 t, foldl' (+) 0 t, product t, any even t, all even t, maximumBy compare t)
main :: IO ()
main = do
  print (g1 [1, 2], g2 [5, 2])
  print (g3 (Just 3), g4 (Just 4))
  print (g1 (Just 3))
  print (g2 (Just 3))
