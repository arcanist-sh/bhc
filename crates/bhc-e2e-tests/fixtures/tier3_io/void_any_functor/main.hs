-- `void` at a functor other than the enclosing `main`'s IO.
import Control.Monad
import Data.IORef

main :: IO ()
main = do
  print (void (Just (3 :: Int)))
  print (void [1, 2 :: Int])
  print (void (Right 'x' :: Either String Char), void (Left "no" :: Either String Char))
  let v = void (Just True)
  print (v == Just ())
  r <- newIORef (0 :: Int)
  void (atomicModifyIORef r (\x -> (x + 1, x)))
  readIORef r >>= print
  x <- void (return (3 :: Int))
  print x
