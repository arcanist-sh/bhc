module Main where
import Control.Monad
whileP :: (Monad m, MonadPlus f) => m Bool -> m a -> m (f a)
whileP p f = go
  where
    go = do
      x <- p
      if x
        then do
          y <- f
          ys <- go
          return (return y `mplus` ys)
        else return mzero
unfoldrM' :: (Monad m, MonadPlus f) => (a -> m (Maybe (b, a))) -> a -> m (f b)
unfoldrM' f = go
  where
    go z = do
      x <- f z
      case x of
        Nothing -> return mzero
        Just (b, z') -> do
          xs <- go z'
          return (return b `mplus` xs)
loopM :: (Monad m, MonadPlus f) => (a -> Bool) -> [a] -> m (f a)
loopM p = loop mzero
  where
    loop xs [] = return xs
    loop xs (y : ys) = if p y then loop (xs `mplus` return y) ys else return xs
main :: IO ()
main = do
  xs <- unfoldrM' (\n -> return (if n > 3 then Nothing else Just (n, n + 1))) (1 :: Int)
  print (xs :: [Int])
  ys <- unfoldrM' (\n -> return (if n > 3 then Nothing else Just (n, n + 1))) (1 :: Int)
  print (ys :: Maybe Int)
  zs <- whileP (return False) (return 'c')
  print (zs :: [Char])
  ws <- loopM (< 3) [1 :: Int ..]
  print (ws :: [Int])
