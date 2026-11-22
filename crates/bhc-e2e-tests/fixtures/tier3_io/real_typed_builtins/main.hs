-- Correct uses of the functions whose types the checker now enforces (#97):
-- the IORef operations at their real types (`IORef a`, not the contents'
-- type), `mempty` at a Monoid, `realToFrac` at Real types, and Map and Set
-- functions at Map and Set arguments.
import Data.IORef
import qualified Data.Map as M
import qualified Data.Set as S

bump :: IORef Int -> IO ()
bump r = modifyIORef' r (+ 1)

main :: IO ()
main = do
  r <- newIORef (1 :: Int)
  bump r
  writeIORef r 5
  modifyIORef r (* 2)
  readIORef r >>= print
  s <- newIORef "ab"
  n <- atomicModifyIORef' s (\x -> (x ++ "c", length x))
  t <- readIORef s
  print (n, t)
  m <- atomicModifyIORef r (\x -> (x + 1, x > 3))
  print m
  print (mempty :: String, mempty :: [Int])
  print (realToFrac (3 :: Int) :: Double, realToFrac (2.5 :: Float) :: Double)
  print (M.lookup 1 (M.fromList [(1 :: Int, "a")]), S.member 'b' (S.fromList "abc"))
