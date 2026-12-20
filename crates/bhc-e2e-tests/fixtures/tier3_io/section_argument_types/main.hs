{-# LANGUAGE LambdaCase, TupleSections #-}
module Main where

-- Sections, tuple sections and `\case` at different types in one module: each
-- argument has its own type.
main :: IO ()
main = do
  print (map (Just 'q' <*) [Just (1 :: Int), Nothing])
  print (map (+ 1) [2 :: Int], map (subtract 1 <$>) [("a", 2 :: Int)])
  print (map (<* [1, 2 :: Int]) ["ab"], map (<> "!") ["x"])
  print (map (`div` 2) [7 :: Int], map (7 `div`) [2 :: Integer])
  print (map (,'c') [1 :: Int], map ("s",) [Just 2.5], map (,True,) "z" <*> [LT])
  print (map (\case { Just x -> x; Nothing -> 'n' }) [Just 'a', Nothing])
  print (map (\case { (a, b) -> a + b }) [(1, 2 :: Int)])
  print (map (\case { [] -> 0; (x : _) -> x }) [[1.5 :: Double], []])
