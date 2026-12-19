module Main where
import Control.Monad
concatM :: Monad m => [a -> m a] -> (a -> m a)
concatM fs = foldr (>=>) return fs
main :: IO ()
main = do
  print (concatM [\x -> Just (x + 1), \x -> Just (x * 2)] (3 :: Int))
  concatM [\x -> print x >> return (x + 1), \x -> print x >> return x] (3 :: Int) >>= print
