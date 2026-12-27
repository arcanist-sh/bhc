module Main where

import Control.Monad (foldM)
import Data.Function (on)
import Data.List
import qualified Data.Map as M

-- Builtins used as values, or partially applied, with a function that takes
-- one argument and returns a function (a composition).
pair :: a -> b -> (a, b)
pair = (,) . id

apply :: (a -> b) -> a -> b
apply f x = f x

main :: IO ()
main = do
  print (flip <$> Just ((,) . id) <*> Just 'x' <*> Just (1 :: Int))
  print (map (\f -> f 'x' (1 :: Int)) (map flip [(,) . id, pair]))
  print (map (\f -> f (1 :: Int, 'x')) (map uncurry [(,) . id]))
  print (foldl (flip ((:) . (+ 1))) [] [1 :: Int, 2])
  print (map (\g -> g (3 :: Int) (4 :: Int)) (map (\h -> h `on` (* 2)) [(+) . (+ 1)]))
  print (map (\f -> f [1 :: Int, 2] "ab") (map zipWith [(,) . (* 2)]))
  print (map (\f -> f [] [1 :: Int, 2]) (map foldr [(:) . (+ 1)]))
  print (map (\f -> f 0 [1 :: Int, 2, 3]) (map foldl [(-) . (* 2)]))
  print (map (\f -> f 0 [1 :: Int, 2, 3]) (map scanl [(+) . (+ 1)]))
  print (map (\f -> f [3, 1, 2 :: Int]) (map sortBy [compare . id, flip compare . id]))
  print (map (\f -> f [1, 2, 3 :: Int]) (map foldr1 [(-) . (* 2)]))
  print (map (\f -> f [1, 1, 2 :: Int]) (map groupBy [(==) . id]))
  print (map (\f -> f [1] [2] [3 :: Int]) (map zipWith3 [((\a b c -> a + b + c) . (* 2))]))
  print (map (\f -> f 0 [1, 2 :: Int]) (map mapAccumL [((,) . (+ 1))]))
  print (foldM ((\a b -> Just (a + b)) . (+ 1)) 0 [1, 2 :: Int])
  print (map (\f -> f (M.fromList [(1 :: Int, 2 :: Int)]) (M.fromList [(1, 3)])) (map M.unionWith [(+) . (* 2)]))
  print (map (\f -> f 0 (M.fromList [(1 :: Int, 2 :: Int), (2, 5)])) (map M.foldr [(+) . (* 2)]))
  print (apply (flip ((,) . not) 'c') True)
