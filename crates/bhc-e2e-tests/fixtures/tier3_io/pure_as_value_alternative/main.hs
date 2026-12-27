module Main where
import Control.Applicative
g0 :: Applicative m => Maybe a -> m a -> m a
g0 v e = maybe e pure v
g1 :: Alternative m => Maybe a -> m a
g1 v = maybe empty pure v
g2 :: Alternative m => a -> m a
g2 v = pure v
g3 :: Monad m => Maybe a -> m a -> m a
g3 v e = maybe e return v
g4 :: Alternative m => [a] -> [m a]
g4 = map pure
main :: IO ()
main = do
  print (g0 (Just 'a') Nothing, g0 (Just 'a') "")
  print (g2 'a' :: Maybe Char)
  print (g3 (Just 'a') Nothing)
  print (g1 (Just 'a') :: Maybe Char, g1 (Just 'b') :: String)
  print (g4 "ab" :: [Maybe Char])
