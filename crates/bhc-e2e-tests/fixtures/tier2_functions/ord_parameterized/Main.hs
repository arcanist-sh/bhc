-- Ordering of parameterized user types (`P a b`, `T a`) at known arguments:
-- `max`, `min`, `sort`, `maximum` and `compare` inside other types.
-- Expected output from GHC.
import Data.List (sort, sortBy, maximumBy)
import Data.Ord (comparing)
data P a b = P a b | Q deriving (Show, Eq, Ord)
data T a = L | N (T a) a (T a) deriving (Show, Eq, Ord)
data E = E1 | E2 deriving (Show, Eq, Ord)
main :: IO ()
main = do
  let ps = [P 1 'b', Q, P (-2) 'a', P 1 'a'] :: [P Integer Char]
  print (max (P 1 1 :: P Integer Int) (P (-2) 2), min (P 1 1 :: P Integer Int) Q, compare (P "a" E2) (P "a" E1))
  print (sort ps, maximum ps, minimum ps)
  print (sort [N L E2 L, L, N (N L E1 L) E1 L], maximum [Just (P 'x' E1), Nothing, Just (P 'a' E2)])
  print ([P 1 'b' < P 1 'c', P 2 'a' > (Q :: P Int Char)], sort [(P 'b' E1, 2 :: Int), (P 'a' E2, 1)])
