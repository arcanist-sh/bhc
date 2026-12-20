module Main where
import Control.Monad
import qualified Data.Map as M
import qualified Data.Set as S
main :: IO ()
main = do
  print (foldM (\b a -> Just (b + a)) 1 (Just 2))
  print (foldM (\b a -> [b, b + a]) 0 (M.fromList [('a', 1), ('b', 2 :: Int)]))
  print (foldM (\b a -> Right (b + a) :: Either String Int) 0 (S.fromList [3, 4]))
  foldM_ (\n x -> print (n + x) >> pure (n + x)) 0 (M.fromList [('a', 1), ('b', 2 :: Int)])
  foldM (\n x -> print (n + x) >> pure (n + x)) 0 (Just 5) >>= print
