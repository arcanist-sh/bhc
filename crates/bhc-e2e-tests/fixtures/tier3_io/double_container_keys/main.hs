-- Double keys in Set and Map order as numbers (#157): as machine words,
-- negative doubles sorted in reverse. 0.0 and -0.0 are one key, and
-- Set.findMin/findMax, which never compiled, work.
import qualified Data.Set as S
import qualified Data.Map as M
main :: IO ()
main = do
  print (S.toList (S.fromList [1.5, -2.5, 0, -0.5 :: Double]))
  print (M.toList (M.fromList [(-1.5 :: Double, 'a'), (2.5, 'b'), (-3.5, 'c')]))
  let s = S.fromList [3, -1, 0, -0.0, 2.5, -7.25 :: Double]
  print (S.toList s, S.size s, S.member 0 s, S.member (-7.25) s, S.member 9 s)
  print (S.findMin s, S.findMax s, S.toList (S.insert (-100) s))
  print (M.lookup (-3.5) (M.fromList [(-1.5 :: Double, 'a'), (-3.5, 'c')]), M.keys (M.fromList [(0.0 :: Double, 1 :: Int), (-1, 2), (1, 3)]))
  print (M.toList (M.fromList [(0 :: Int, 'z'), (-1, 'n'), (1, 'p')]))
