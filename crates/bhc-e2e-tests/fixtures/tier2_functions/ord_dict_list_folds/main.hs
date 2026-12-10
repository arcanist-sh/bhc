import Data.List (sort)

data Size = S | M | L deriving (Show, Eq, Ord)

class Ord a => Ranked a where
  rank :: a -> Int
  biggest :: [a] -> a
  biggest = maximum
  smallest :: [a] -> a
  smallest xs = minimum xs

instance Ranked Size where
  rank S = 1
  rank M = 2
  rank L = 3

instance Ranked Int where
  rank = id

big :: Ord a => [a] -> a
big = maximum

srt :: Ord a => [a] -> [a]
srt = sort

top :: (Ord a, Show a) => [a] -> String
top xs = show (maximum xs) ++ "/" ++ show (minimum xs)

main :: IO ()
main = do
  print (biggest [M, L, S])
  print (smallest [M, L, S])
  print (biggest [3, 9, 2 :: Int])
  print (smallest [3, 9, 2 :: Int])
  print (big [M, L, S])
  print (srt [M, L, S, M])
  print (srt [3, 1, 2 :: Int])
  print (srt ["b", "a"])
  putStrLn (top [M, L, S])
  putStrLn (top [2.5, 1.5 :: Double])
  putStrLn (top "hello")
