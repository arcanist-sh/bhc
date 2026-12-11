-- The function instances of Functor, Applicative and Monad ((->) r).
main :: IO ()
main = do
  print (zip <*> tail $ [1, 2, 3, 4 :: Int])
  print (((+) <$> (*2) <*> (+10)) (3 :: Int))
  print (fmap (+1) (*2) (5 :: Int))
  print ((pure 5 :: Int -> Int) 3)
  print (((*2) >>= \a -> (+ a)) (3 :: Int))
  print ((do { a <- (*2); b <- (+10); return (a + b) }) (3 :: Int))
  print (((*2) *> (+1)) (4 :: Int), ((*2) <* (+1)) (4 :: Int))
