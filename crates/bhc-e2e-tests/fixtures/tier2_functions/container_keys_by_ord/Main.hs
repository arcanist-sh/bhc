-- Map keys and set elements ordered by their type's Ord: Integer, Bool,
-- tuples, lists, Maybe, derived and hand-written user types. Expected output
-- from GHC.
import qualified Data.Map as M
import qualified Data.Set as S
data C = Red | Green | Blue deriving (Show, Eq, Ord)
data U = UA Int | UB Char String deriving (Show, Eq, Ord)
data H = H Int String deriving Show
instance Eq H where
  H a _ == H b _ = a == b
instance Ord H where
  compare (H a _) (H b _) = compare b a
data T a = L | N (T a) a (T a) deriving (Show, Eq, Ord)
main :: IO ()
main = do
  print (S.fromList [10 ^ (20 :: Int), -3, 7 :: Integer], S.member (10 ^ (20 :: Int)) (S.fromList [10 ^ (20 :: Int) :: Integer]))
  print (S.fromList [True, False, True], S.toList (S.fromList [GT, LT, EQ, LT]))
  print (S.fromList [(2 :: Int, 'b'), (1, 'z'), (2, 'a')], S.fromList [[3, 1], [], [2 :: Int]])
  print (S.fromList [Just 'x', Nothing, Just 'a'], S.fromList [UB 'c' "s", UA 5, UA (-1)])
  print (S.fromList [H 1 "a", H 1 "b", H 2 "z"], S.fromList [N L 'b' L, L, N L 'a' L])
  let m = M.fromList [(UA 2, "two"), (UB 'x' "y", "b"), (UA 1, "one")]
  print (m, M.lookup (UA 1) m, M.member (UB 'x' "y") m, M.lookup (UA 9) m)
  print (M.toList (M.insertWith (++) (Just Red) "!" (M.fromList [(Just Red, "r"), (Nothing, "n")])))
  print (M.fromListWith (+) [((1 :: Int, Blue), 1 :: Int), ((1, Red), 2), ((1, Blue), 3)])
  print (S.size (S.fromList [10 ^ (20 :: Int), 10 ^ (20 :: Int) :: Integer]), S.union (S.fromList [UA 3]) (S.fromList [UA 1, UA 3]))
  print (M.fromList [("b", 1 :: Int), ("a", 2)], S.fromList [Blue, Red, Green], M.keys (M.fromList [(3 :: Int, 'c'), (1, 'a')]))
  print (S.toList (S.map (\x -> x `div` 2) (S.fromList [4, 5, 9 :: Integer])), S.elems (S.delete (UA 5) (S.fromList [UA 5, UA 6])))
  let ma = M.fromList [(1 :: Int, 1 :: Int)]
      mb = M.fromList [(1 :: Int, -2), (2, 30)]
  print (M.toList (M.fromListWith (+) (zip [ma, M.empty, mb, ma] [1 :: Int ..])))
  print (S.fromList [S.fromList "ba", S.empty, S.fromList "a"], S.member (S.fromList [2, 1 :: Int]) (S.fromList [S.fromList [1, 2]]))
