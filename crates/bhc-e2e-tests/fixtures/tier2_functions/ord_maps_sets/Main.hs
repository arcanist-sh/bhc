-- Ordering of maps and sets: ascending (key, value) and element lists,
-- compared lexicographically, as base orders them. Expected output from GHC.
import Data.List (sort)
import qualified Data.Map as M
import qualified Data.Set as S
data C = Red | Green deriving (Show, Eq, Ord)
main :: IO ()
main = do
  let a = M.fromList [(1 :: Int, 'b')]
      b = M.fromList [(1 :: Int, 'a'), (2, 'z')]
  print (compare a b, compare b a, compare a a, a < M.empty, M.empty < a, max a b == a)
  print (compare (S.fromList [()]) S.empty, S.fromList "ab" < S.fromList "b", sort [S.fromList [3, 1 :: Int], S.empty, S.fromList [2]])
  print (sort [M.fromList [("k", [2 :: Int])], M.fromList [("k", [1, 5])], M.empty])
  print (compare (M.fromList [(Red, Just 'x')]) (M.fromList [(Red, Nothing)]), maximum [M.fromList [(1 :: Int, Green)], M.fromList [(1, Red)]])
  print (compare (Just (S.fromList "x")) (Just S.empty), sort [(S.fromList [Green], 1 :: Int), (S.fromList [Red], 2)])
