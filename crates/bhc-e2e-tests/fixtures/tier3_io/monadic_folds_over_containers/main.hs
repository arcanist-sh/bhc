module Main where
import Control.Monad
import Data.Foldable
import qualified Data.Map as M
import qualified Data.Foldable as F
-- The monadic folds and friends at several monads and containers.
half :: Int -> Either String Int
half n = if even n then Right (n `div` 2) else Left ("odd " ++ show n)
main :: IO ()
main = do
  print (foldrM (\a b -> (+ b) <$> half a) 0 [2, 4], foldrM (\a b -> (+ b) <$> half a) 0 [2, 3, 5])
  print (F.foldlM (\b a -> (b -) <$> half a) 0 [2, 4], foldlM (\b a -> (b +) <$> half a) 0 [3, 5])
  print (foldlM (\b a -> Just (b + a)) 1 (Just 2), foldrM (\a b -> [a, b]) 0 (M.fromList [('a', 1), ('b', 2 :: Int)]))
  r <- foldrM (\a b -> print a >> pure (a + b)) 0 [1, 2, 3 :: Int]
  s <- foldlM (\b a -> print a >> pure (a + b)) 0 [1, 2, 3 :: Int]
  print (r, s)
  mapAndUnzipM (\x -> print x >> pure (x, show x)) [1, 2 :: Int] >>= print
  print (when True (Just ()), when False Nothing, unless False (Left 'e'), when True [(), ()])
  print (sequenceA_ [Just 'a', Nothing], sequenceA_ [Right 1, Left "e" :: Either String Int], sequenceA_ [[1, 2], [3 :: Int]])
  sequenceA_ [print 'a', print 'b']
  print (foldM_ (\n x -> if x > n then Just x else Nothing) 0 [1, 2 :: Int])
  foldM_ (\n x -> print (n + x) >> pure (n + x)) 0 (M.fromList [('a', 1), ('b', 2 :: Int)])
