module Main where
import Data.List (delete, find, elemIndex, findIndex, isPrefixOf, sortBy)
main :: IO ()
main = do
  print (zip ([] :: [Int]) (undefined :: [Char]))
  print (zipWith (+) [1, 2] (10 : 20 : error "tail") :: [Int])
  print (zipWith (+) [] (undefined) :: [Int])
  print (find (> 1) (1 : 2 : error "tail") :: Maybe Int)
  print (elemIndex 2 (1 : 2 : error "tail" :: [Int]), findIndex (> 1) (1 : 2 : error "t" :: [Int]))
  print (notElem 2 (1 : 2 : error "tail" :: [Int]), all even (2 : 3 : error "t" :: [Int]), or [False, True, error "x"])
  print (take 3 (delete 2 (1 : 2 : 3 : 4 : [])) :: [Int])
  print (fst (span (< 3) (1 : 2 : 3 : error "t")) :: [Int], fst (break (> 1) (1 : 2 : error "t")) :: [Int])
  print (head' (dropWhile (< 2) (1 : 2 : error "t")) :: Int)
  let (a, b) = splitAt 2 [1 .. 6 :: Int]
  print (a, b, length b, sum b)
  let (c, d) = splitAt 3 [x * x | x <- [1 ..]] :: ([Int], [Int])
  print (c, take 2 d)
  print (splitAt 0 [1, 2 :: Int], splitAt 5 [1, 2 :: Int], splitAt (-1) "ab")
  print (case splitAt 1 (map (+ 1) [1, 2, 3 :: Int]) of (p, q) -> (reverse p, reverse q))
  print (take 5 (takeWhile (< 100) (iterate (* 3) 1)) :: [Int])
  print (chunks 2 [1 .. 7 :: Int])
  print (take (length (take 3 [1 :: Int ..])) "abcdef", take (-2) "abc", take 10 "abc")
  print (isPrefixOf "ab" (take 4 (cycle "ab")), isPrefixOf [1, 2] (1 : 2 : error "t" :: [Int]))
  let fibs = 0 : 1 : zipWith (+) fibs (tail' fibs) :: [Integer]
  print (take 12 fibs, takeWhile (< 50) fibs)
  let primes = sieve [2 ..] ; sieve (p : xs) = p : sieve [x | x <- xs, x `mod` p /= 0] ; sieve [] = []
  print (take 10 primes :: [Int])
  print (map snd (zip "abc" (drop 2 [1 :: Int ..])))
 where
  head' (x : _) = x
  head' [] = 0
  tail' (_ : xs) = xs
  tail' [] = []
  chunks _ [] = []
  chunks n xs = let (p, q) = splitAt n xs in p : chunks n q
