-- `fold :: (Foldable t, Monoid m) => t m -> m` over any container: it was
-- typed `[m] -> m`, so `fold (Just "abc")` and `fold` of a Map, Set, pair
-- or user `Foldable` were rejected.
import Data.Foldable (fold)
import qualified Data.Map as M
import Data.Monoid (Sum (..))
import qualified Data.Set as S

data Tree a = Leaf | Node (Tree a) a (Tree a)

instance Foldable Tree where
  foldr _ z Leaf = z
  foldr f z (Node l x r) = foldr f (f x (foldr f z r)) l

newtype MaxI = MaxI Int deriving (Show)

instance Semigroup MaxI where MaxI a <> MaxI b = MaxI (max a b)

instance Monoid MaxI where mempty = MaxI minBound

main :: IO ()
main = do
  print (fold (Just "abc"))
  print (fold (Nothing :: Maybe String))
  print (fold (M.fromList [(1 :: Int, "x"), (2, "y")]))
  print (fold (S.fromList ["b", "a"]))
  print (fold (Node Leaf "l" (Node Leaf "r" Leaf)))
  print (fold ("k", [1, 2 :: Int]))
  print (fold [[1], [2, 3 :: Int]])
  print (getSum (fold (Just (Sum (5 :: Int)))))
  print (map fold [Just "a", Nothing, Just "bc"])
  print (fold (M.fromList [(1 :: Int, MaxI 3), (2, MaxI 9)]))
  print (fold (Just (MaxI 4)))
  print (fold [MaxI 1, MaxI 7])
  print (fold (Right "r" :: Either Int String))
