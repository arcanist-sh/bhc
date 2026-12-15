-- `==` reaching maps, sets, `Ordering` and `Bool` inside other types, and
-- `nub`/`elem`/`lookup` over structured elements. Expected output from GHC.
import Data.List (nub)
import qualified Data.Map as M
import qualified Data.Set as S

data Color = Red | Green deriving (Show, Eq, Ord)

main :: IO ()
main = do
  let m1 = M.fromList [(1 :: Int, [1, 2 :: Int])]
      m2 = M.fromList [(1 :: Int, [1, 2 :: Int])]
      m3 = M.fromList [(1 :: Int, [3 :: Int])]
  print (m1 == m2, m1 == m3, Just m1 == Just m2, [m1] == [m3], (m1, 'x') == (m2, 'x'))
  print (Just (S.fromList [Red]) == Just (S.fromList [Red]), [S.fromList "ab"] == [S.fromList "ba"])
  print (M.fromList [('k', Just Red)] == M.fromList [('k', Just Red)], M.fromList [(0 :: Int, (1 :: Int, Green))] == M.fromList [(0, (1, Red))])
  print ([LT, GT] == [LT, GT], [x == y | x <- [LT, EQ], y <- [LT, EQ]], [x == y | x <- [True, False], y <- [True, False]])
  print (nub [[1, 2], [], [1, 2 :: Int]], nub [Just "a", Nothing, Just "a"], nub [(Red, 1 :: Int), (Red, 1), (Green, 1)])
  print ([1, 2 :: Int] `elem` [[], [1, 2]], lookup (Just 'x') [(Nothing, 0 :: Int), (Just 'x', 1)], nub [m1, m2, m3] == [m1, m3])
  print (length (nub [M.fromList [(1 :: Int, "a")], M.empty, M.fromList [(1, "a")]]), nub [LT, GT, LT])
