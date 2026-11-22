-- expect: error[E0001]: type mismatch: expected `Int`, found `[Char]`
import Data.IORef
main :: IO ()
main = do
  r <- newIORef (1 :: Int)
  writeIORef r "x"
