-- Local bindings named like builtins (Data.Bits' shift/rotate/complement,
-- sum, filter, lookup) are the local definitions.
import Data.Bits (shift)
import Data.Char (ord, chr, isLower)

caesar :: Int -> String -> String
caesar n = map shift
  where
    shift c
      | isLower c = chr (ord 'a' + (ord c - ord 'a' + n) `mod` 26)
      | otherwise = c

g :: [Int] -> [Int]
g = map rotate
  where rotate x = x * 10

s1 :: [Int] -> Int
s1 xs = let sum = foldr (+) 100 in sum xs

f1 :: [Int] -> [Int]
f1 xs = filter (> 1) xs where filter p = map (\x -> if p x then x else 0)

l1 :: Int
l1 = let lookup k = k * 3 in lookup 4

m1 :: Int -> Int
m1 = \complement -> complement + 1

c1 :: Maybe Int -> Int
c1 m = case m of
  Just shift -> shift + 1
  Nothing -> 0

main :: IO ()
main = do
  putStrLn (caesar 3 "hello, world")
  print (g [1, 2], s1 [1, 2], f1 [1, 2, 3], l1, m1 4, c1 (Just 9), shift (1 :: Int) 3)
