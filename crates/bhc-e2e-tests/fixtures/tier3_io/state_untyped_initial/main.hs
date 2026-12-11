import Control.Monad
import Control.Monad.State

main :: IO ()
main = do
  print (execState (modify (++ [1 :: Int])) [])
  print (execState (forM_ [1 .. 5 :: Int] (\i -> when (even i) (modify (++ [i])))) [])
  print (execState (mapM_ (\i -> modify (i :)) [1, 2 :: Int]) [])
  print (runState (forM [1, 2 :: Int] (\i -> modify (i :) >> gets length)) [])
  print (evalState (mapM (\x -> state (\s -> (x + s, s + 1))) [10, 20, 30]) (0 :: Int))
