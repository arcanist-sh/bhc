module Main where
import Data.Semigroup
import Data.List (genericReplicate)
newtype P a = P [a] deriving Show
instance Semigroup (P a) where
  P a <> P b = P (a ++ b)
  stimes n (P x) = P (concat (replicate (fromIntegral n) x))
newtype Q = Q String deriving Show
instance Semigroup Q where
  Q a <> Q b = Q (a ++ b)
  stimes b = foldr1 (<>) . genericReplicate b
newtype R = R Integer deriving Show
instance Semigroup R where
  R a <> R b = R (a + b)
  stimes n (R a) = R (toInteger n * a)
newtype T a = T a deriving Show
instance Semigroup a => Semigroup (T a) where
  T a <> T b = T (a <> b)
  stimes n (T a) = T (stimes n a)
newtype U = U Int deriving Show
instance Semigroup U where
  U a <> U b = U (a + b)
  stimes n (U a)
    | n <= 0 = U 0
    | even n = U (2 * fromIntegral n * a)
    | otherwise = U (fromIntegral n * a)
twice :: Semigroup a => a -> a
twice = stimes (2 :: Int)
many' :: (Integral n, Semigroup a) => n -> a -> a
many' n = stimes (n + 1)
main :: IO ()
main = do
  print (stimes (3 :: Int) (P "ab"), stimes (2 :: Integer) (P [1 :: Int]))
  print (stimes (3 :: Int) (Q "x"), stimes (2 :: Integer) (Q "y"))
  print (stimes (3 :: Int) (R 5), stimes (2 ^ 70 :: Integer) (R 1))
  print (stimes (3 :: Int) (T "ab"), stimes (2 :: Integer) (T (Q "z")))
  print (stimes (3 :: Int) (U 5), stimes (4 :: Integer) (U 5), stimes (-1 :: Int) (U 5))
  print (twice (Q "w"), twice "ab")
  print (many' (2 :: Int) (Q "v"), many' (2 :: Integer) (Q "u"), many' (1 :: Integer) "s")
  print (stimes 3 "ab", stimes 2 (Sum 4), stimes 5 (Max 'c'), stimes 2 (Just "k"))
