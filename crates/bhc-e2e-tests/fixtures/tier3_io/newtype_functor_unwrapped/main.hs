module Main where
newtype K a b = K { unK :: a }
instance Functor (K a) where
  fmap _ (K v) = K v
step :: Functor f => Int -> f Int -> f Int
step 0 x = x
step n x = fmap (+ 1) (step (n - 1) x)
two :: Functor f => Int -> (Int -> f Int) -> f Int
two 0 f = fmap (+ 1) (f 5)
two n f = fmap (+ 1) (two (n - 1) f)
rew :: K a b -> K a c
rew (K v) = K v
main :: IO ()
main = do
  print (unK (rew (rew (K (7 :: Int)))))
  print (unK (step 1 (K 7)) + 0)
  print (unK (two 0 K))
  print (unK (two 1 K))
  print (unK (two 2 K) + 1)
