{-# OPTIONS_GHC -Wno-x-partial -Wno-unrecognised-warning-flags #-}
module Main where
main :: IO ()
main = do
  print (take 3 ([1 ..] ++ [0 :: Int]))
  print (take 5 ([1, 2] ++ [3 ..] ++ [0 :: Int]))
  let primes = 2 : filter isP [3 ..]
      isP n = all (\p -> n `mod` p /= 0) (takeWhile (\p -> p * p <= n) primes)
  print (take 10 (primes ++ [1 :: Int]))
  print (length ([1 .. 100000] ++ [1 .. 100000 :: Int]))
  print (head ([1] ++ undefined) :: Int)
  print (take 2 ((1 : 2 : undefined) ++ [3]) :: [Int])
  print (foldr (\x acc -> [x] ++ acc) [] "hello")
  print (take 7 (concat (repeat "abc")))
  print ("" ++ "", "a" ++ "", "" ++ "b")
  print (take 4 (concat [[1 ..], [0 :: Int]]))
  print (take 4 (concatMap (\n -> [n ..]) [5 :: Int ..]))
  print (take 6 [(x, y) | x <- [1 :: Int ..], y <- "ab"], take 3 [(x, y) | x <- "ab", y <- [1 :: Int ..]])
  print (concat [[1, 2], [], [3 :: Int]], concat ([] :: [[Int]]), concat [[], [], "z"])
  print (length (concat (replicate 1000 (replicate 1000 'x'))))
  print (take 5 (mconcat (repeat [True, False])))
