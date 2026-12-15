-- `m ! k` on Data.Map and Data.IntMap: the value at a present key, and
-- GHC's error for an absent one.
import Control.Exception (ErrorCall, evaluate, try)
import qualified Data.IntMap as IM
import qualified Data.Map as M

main :: IO ()
main = do
  let m = M.fromList [("a", 1), ("b", 2 :: Int)]
      m2 = M.fromList [("a", 10), ("c", 3 :: Int)]
  print (m M.! "a")
  print (M.unionWith (+) m m2 M.! "a")
  let grid = M.fromList [((x, y), x * y) | x <- [0 .. 2 :: Int], y <- [0 .. 2 :: Int]]
  print (grid M.! (2, 2))
  let names = M.fromList [(1 :: Int, "one"), (2, "two")]
  putStrLn (names M.! 2)
  let im = IM.fromList [(3, "c"), (1, "a")]
  putStrLn (im IM.! 3)
  r <- try (evaluate (m M.! "z")) :: IO (Either ErrorCall Int)
  putStrLn (either (const "missing") show r)
