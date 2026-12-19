module Main where
import Ops
import qualified Ops as O
f :: T -> Int
f (a :+: _ :+: L n) = n
f _ = 0
main :: IO ()
main = do
  print (2 |+| 3 |*| 4)
  print (2 |+| 3 O.|*| 4)
  print (1 : [2] `cat` [3])
  putStrLn (sh (L 1 :+: L 2 :+: L 3))
  print (f (L 1 :+: L 2 :+: L 3))
  print ((1 :: Int) |+| 2 |>> (* 2))
