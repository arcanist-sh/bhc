-- `state` from Control.Monad.State, a MonadState method imported under its
-- module-qualified name: the StateT instance's own, not the class default.
import Control.Monad (void, when)
import Control.Monad.State

counter :: State Int Int
counter = do
  modify (+ 1)
  n <- get
  when (n < 3) (void counter)
  gets (* 10)

main :: IO ()
main = do
  print (runState (state (\s -> (s + 1, s * 2))) (5 :: Int))
  print (evalState (state (\s -> (s + 1, s))) (5 :: Int))
  print (execState (state (\s -> ((), s * 3))) (5 :: Int))
  print (evalState (mapM (\x -> state (\s -> (x + s, s + 1))) [10, 20, 30]) (0 :: Int))
  print (runState counter 0)
  r <- runStateT (state (\s -> (s * 3, s + 1))) (4 :: Int)
  print r
  print (evalState (do { a <- state (\s -> (s, s + 1)); b <- state (\s -> (s, s + 1)); return (a, b) }) (0 :: Int))
  print (runState (modify (+ 1) >> state (\s -> (s * 2, s))) (5 :: Int))
