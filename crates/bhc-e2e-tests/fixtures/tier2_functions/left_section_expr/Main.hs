-- A left section of a whole infix expression: `(length v - 1 -)`.
module Main where

main :: IO ()
main = do
  let v = [1, 2, 3 :: Int]
  print (map (length v - 1 -) [0, 1])
  print (map (2 * 3 +) [1 :: Int])
  print (map (x `div`) [3], (x, 1 + 2))
  print ((+ 1) (1 :: Int), (- 1) :: Int, (10 -) (4 :: Int))
  print (map (fst (5, 'a') *) [2 :: Int])
  where
    x = 9 :: Int
