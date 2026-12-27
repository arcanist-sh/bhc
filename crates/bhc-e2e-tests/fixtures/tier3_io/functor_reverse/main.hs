module Main where
import Data.Functor.Reverse
import Data.Foldable (toList)
main :: IO ()
main = do
  print (toList (Reverse [1 :: Int, 2, 3]))
  print (sum (Reverse [1 :: Int, 2]))
