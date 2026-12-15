{-# LANGUAGE MagicHash, UnboxedTuples, UnboxedSums #-}
-- Unboxed sums in expressions, patterns (also as function arguments) and
-- types, read as nested Either (unordered-containers' `lookup#`).
module Main where

lookup# :: Int -> [(Int, String)] -> (# (# #) | String #)
lookup# _ [] = (# (# #) | #)
lookup# k ((k', v) : rest)
  | k == k' = (# | v #)
  | otherwise = lookup# k rest

lookupM :: Int -> [(Int, String)] -> Maybe String
lookupM k xs = case lookup# k xs of
  (# (# #) | #) -> Nothing
  (# | v #) -> Just v

three :: Int -> (# Int | Bool | String #)
three 0 = (# 7 | | #)
three 1 = (# | True | #)
three _ = (# | | "z" #)

showThree :: (# Int | Bool | String #) -> String
showThree (# n | | #) = "int " ++ show n
showThree (# | b | #) = "bool " ++ show b
showThree (# | | s #) = "str " ++ s

pairOf :: Int -> (# Int, Int #)
pairOf n = (# n, n + 1 #)

main :: IO ()
main = do
  let table = [(1, "one"), (2, "two")]
  print (lookupM 2 table, lookupM 3 table)
  mapM_ (putStrLn . showThree . three) [0, 1, 2]
  case pairOf 4 of
    (# a, b #) -> print (a + b)
