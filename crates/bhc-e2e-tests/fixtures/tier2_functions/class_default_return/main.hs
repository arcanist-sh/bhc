-- A class default method that returns through its Monad superclass
-- (`return` in a multi-parameter class's default, as mtl's MonadState.state).
{-# LANGUAGE FunctionalDependencies, FlexibleInstances #-}
import Control.Monad.State (StateT (..), runStateT)
import qualified Control.Monad.State as S

class Monad m => MS s m | m -> s where
  getx :: m s
  putx :: s -> m ()
  stx :: (s -> (a, s)) -> m a
  stx f = getx >>= \s -> let (a, s') = f s in putx s' >> return a

instance Monad m => MS s (StateT s m) where
  getx = S.get
  putx = S.put

main :: IO ()
main = do
  r <- runStateT (stx (\s -> (s + 1, s * 2))) (5 :: Int)
  print r
  r2 <- runStateT (do { a <- stx (\s -> (s, s + 1)); b <- stx (\s -> (s, s + 1)); return (a, b) }) (0 :: Int)
  print r2
