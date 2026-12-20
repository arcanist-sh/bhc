module Main where
newtype I a = I { unI :: a }
instance Functor I where
  fmap f (I v) = I (f v)
instance Applicative I where
  pure = I
  I f <*> I v = I (f v)
instance Monad I where
  I v >>= k = k v
newtype C a = C Int deriving Show
instance Functor C where
  fmap _ (C v) = C (v + 1)
data P a = P a a
stepF :: Functor f => Int -> f Int -> f Int
stepF 0 x = x
stepF n x = fmap (+ 1) (stepF (n - 1) x)
sumA :: Applicative f => Int -> f Int
sumA 0 = pure 0
sumA n = (+) <$> pure n <*> sumA (n - 1)
goC :: Int -> C ()
goC 0 = C 5
goC n = bump (goC (n - 1))
bump :: C a -> C a
bump (C v) = C (v * 2)
goI :: Int -> I Double
goI 0 = I 0.5
goI n = twice (goI (n - 1))
twice :: I Double -> I Double
twice (I v) = I (v * 2)
swapI :: Int -> I Int -> I Int
swapI 0 x = x
swapI n x = keep (swapI (n - 1) x)
keep :: I a -> I a
keep x = x
main :: IO ()
main = do
  print (unI (stepF 3 (I 4)))
  print (unI (sumA 4))
  print (stepF 3 (C 4))
  print (goC 3)
  print (unI (goI 3))
  print (unI (swapI 3 (I 9)))
  print (unI (fmap (+ 1) (swapI 3 (I 9))))
