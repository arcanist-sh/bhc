module Main where
class Monad m => ML m where
  (>>-) :: m a -> (a -> m b) -> m b
  (>>-) = (>>=)
  thenn :: m a -> m b -> m b
  thenn = (>>)
  th2 :: m a -> m b -> m b
  th2 a b = a >> b
  rr :: a -> m a
  rr = return
instance ML Maybe
main :: IO ()
main = do
  print (th2 (Just 'a') (Just 'b'))
  print (rr 'x' :: Maybe Char)
  print (Just 'a' `thenn` Just 'b')
  print (Just 1 >>- (Just . (+ (1 :: Int))))
