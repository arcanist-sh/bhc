-- `let` qualifiers in guards: closed by the guard's `=`/`->`/`,` (the
-- layout rule's parse-error(t)), in equations and case alternatives,
-- with one or several bindings.
module Main where

sumBy :: (Int -> Int) -> [Int] -> Int
sumBy f xs = go xs
  where
    go (y : ys) | let fy = f y = fy + go ys
    go [] = 0

pick :: Int -> String
pick n
  | let m = n * 2, m > 10 = "big " ++ show m
  | otherwise = "small"

classify :: Int -> String
classify n = case n of
  k | let d = k * 3, d > 10 -> "large " ++ show d
    | otherwise -> "small"

twoLets :: Int -> Int
twoLets n
  | let a = n + 1
        b = a * 2
  , b > 4 = b
  | otherwise = 0

-- The body on the next line (unordered-containers' `foldMap`).
total :: [Int] -> Int
total = go
  where
    go (y : ys) | let dy = y * 10 =
      if dy > 100 then dy else dy + go ys
    go [] = 0

main :: IO ()
main = do
  print (sumBy (* 2) [1, 2, 3])
  putStrLn (pick 3)
  putStrLn (pick 9)
  putStrLn (classify 2)
  putStrLn (classify 5)
  print (twoLets 1)
  print (twoLets 5)
  print (total [1, 2, 30, 4])
