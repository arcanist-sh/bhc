{-# LANGUAGE ExistentialQuantification #-}
-- A module's own top-level `toList` and `mapM_` are called as written, not
-- taken for Foldable's (vector's stream `toList :: Stream m a -> m [a]`).
module Main where

data Step s a = Yield a s | Skip s | Done

data Stream m a = forall s. Stream (s -> m (Step s a)) s

fromLists :: Monad m => [[a]] -> Stream m a
fromLists us = Stream pstep (Left us)
  where
    pstep (Left []) = return Done
    pstep (Left (v:vs)) = return (Skip (Right (v, 0, vs)))
    pstep (Right (v, i, vs))
      | i >= length v = return $ Skip (Left vs)
      | otherwise     = return $ Yield (v !! i) (Right (v, i + 1, vs))

toList :: Monad m => Stream m a -> m [a]
toList (Stream step s0) = go s0
  where
    go s = do
      r <- step s
      case r of
        Yield x s' -> fmap (x:) (go s')
        Skip s' -> go s'
        Done -> return []

mapM_ :: Monad m => (a -> m ()) -> Stream m a -> m ()
mapM_ f (Stream step s0) = go s0
  where
    go s = do
      r <- step s
      case r of
        Yield x s' -> f x >> go s'
        Skip s' -> go s'
        Done -> return ()

main :: IO ()
main = do
  xs <- toList (fromLists [[1, 2], [], [3 :: Int]])
  print xs
  Main.mapM_ print (fromLists [[10, 20 :: Int]])
