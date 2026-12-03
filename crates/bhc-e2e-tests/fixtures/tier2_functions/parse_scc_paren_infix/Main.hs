module Main where

mkQ :: Maybe Int -> (Int -> Int) -> Int -> Int
(r `mkQ` br) a = case r of
  Just d -> d + br a
  Nothing -> br a

main :: IO ()
main = do
  let f x | x > 0 = {-# SCC "pos" #-} do
              x + 1
          | otherwise = {-# SCC other #-} 0
  print (f 3, f (-1))
  print ((Just 10 `mkQ` (+ 1)) 4, (Nothing `mkQ` (* 2)) 4)
