module Main where
primes :: [Int]
primes = 2 : filter isP [3 ..]
isP :: Int -> Bool
isP n = all (\p -> n `mod` p /= 0) (takeWhile (\p -> p * p <= n) primes)
main :: IO ()
main = do
  print (take 10 primes)
  print (take 10 (primes ++ [1 :: Int]))
