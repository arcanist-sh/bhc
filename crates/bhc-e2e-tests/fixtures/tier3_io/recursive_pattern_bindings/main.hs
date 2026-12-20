module Main where
f3 :: Int -> ([Int], [Int])
f3 n = let (xs, ys) = (1 : ys, 2 : xs) in (take n xs, take n ys)
f4 :: Int -> [Int]
f4 n = take n xs where
  Just xs = Just (0 : ys)
  (ys, _) = (map (+ 1) xs, ())
f5 :: Int -> [Int]
f5 n = let (c, d) = (n : take 2 d, c) in c
f6 :: Int -> (Int, [Int])
f6 n = (total, scaled) where
  (total, scaled) = (sum (map (* 2) base), map (+ total) base)
  base = [1 .. n]
main :: IO ()
main = do
  print (f3 3, f4 4)
  print (f5 1)
  print (f6 3)
  let (evens, odds) = (0 : map (+ 1) odds, map (+ 1) evens) :: ([Int], [Int])
  print (take 4 evens, take 4 odds)
