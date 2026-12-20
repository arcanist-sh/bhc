module Main where
import qualified Data.Map as M
import qualified Data.IntMap as IM
import Control.Monad.State
import Data.Traversable (for)
m :: M.Map String Int
m = M.fromList [("b", 2), ("a", 1), ("c", 3)]
half :: Int -> Maybe Int
half n = if n > 0 then Just (n * 10) else Nothing
label :: Int -> State Int (Int, Int)
label x = do { n <- get; put (n + 1); pure (n, x) }
check :: Int -> Either String Int
check n | n < 3 = Right n
        | otherwise = Left ("too big: " ++ show n)
generic :: Monad m => (Int -> m Int) -> M.Map String Int -> m (M.Map String Int)
generic f = mapM f
main :: IO ()
main = do
  print (traverse half m, traverse half (M.insert "z" 0 m))
  print (runState (traverse label m) 100)
  print (traverse check m, mapM check (M.delete "c" m))
  r <- traverse (\x -> do { print x; pure (show x) }) m
  print r
  print =<< sequence (M.map pure m)
  print =<< for (IM.fromList [(5, 'a'), (2, 'b')]) (\c -> putStrLn [c] >> pure (c, c))
  print (sequenceA (M.fromList [(1 :: Int, Just 'a'), (2, Nothing)]))
  print (traverse (\x -> [x, x + 10]) (M.fromList [(1 :: Int, 1 :: Int), (2, 2)]))
  print (generic half m)
  generic (\x -> print x >> pure (x * 2)) m >>= print
  mapM_ print m
