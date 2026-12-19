module Main where
f1 :: Functor f => (a -> b) -> f a -> f b
f1 g x = fmap g x
f2 :: Functor f => f a -> (a -> b) -> f b
f2 x g = fmap g x
f3 :: Functor f => f Int -> f Int
f3 x = fmap (+ 1) x
f4 :: Functor f => f a -> (a -> b) -> f b
f4 x g = g <$> x
main :: IO ()
main = do
  print (f1 (+ 1) (Just (3 :: Int)))
  print (f2 (Just (3 :: Int)) (+ 1))
  print (f3 (Just 3))
  print (f4 (Just (3 :: Int)) (+ 1))
  f1 (+ 1) (pure 3) >>= print
