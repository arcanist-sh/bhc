import Control.Monad.State

-- MonadState's `state`.
newtype Stack = Stack [Int] deriving Show

pop :: State Stack (Maybe Int)
pop = state $ \(Stack s) -> case s of
  [] -> (Nothing, Stack [])
  (y : ys) -> (Just y, Stack ys)

main :: IO ()
main = do
  print (runState (state (\s -> (s * 2, s + 1))) (5 :: Int))
  print (evalState pop (Stack [7, 8]))
  print (runState (pop >> pop >> pop) (Stack [1, 2]))
