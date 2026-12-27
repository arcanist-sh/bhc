module Main where
import Control.Monad
import Data.Functor
v1 :: Functor f => [f a] -> [f ()]
v1 = map void
v2 :: Monad m => m (m a) -> m a
v2 = join
v3 :: Monad m => (a -> m b) -> m a -> m b
v3 = (=<<)
v4 :: Monad m => [m (a -> b)] -> [m a] -> [m b]
v4 = zipWith ap
v5 :: Monad m => (a -> b) -> [m a] -> [m b]
v5 f = map (liftM f)
v6 :: Monad m => [m (m a)] -> [m a]
v6 = map join
main :: IO ()
main = do
  print (v1 [Just 'a', Nothing], v1 ["ab"], v1 [Left 'x', Right 'y'])
  print (v2 [[1, 2], [3 :: Int]], v2 (Just (Just 'a')), v3 (\x -> [x, x]) "ab")
  print (v4 [Just (+ 1), Nothing] [Just 1, Just (2 :: Int)], v5 (+ 1) [[1, 2], [3 :: Int]])
  print (v6 [Just (Just 'a'), Nothing])
  v2 (print 1 >> pure (print 2))
  v3 print (pure 'c')
  sequence_ (v5 (+ 1) [pure 1 >>= \x -> print x >> pure x])
