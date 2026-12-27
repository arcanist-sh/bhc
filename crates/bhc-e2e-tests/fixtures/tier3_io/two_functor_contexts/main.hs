module Main where
newtype Comp f g a = Comp { getComp :: f (g a) }
instance (Functor f, Functor g) => Functor (Comp f g) where
  fmap h (Comp x) = Comp (fmap (fmap h) x)
instance (Applicative f, Applicative g) => Applicative (Comp f g) where
  pure x = Comp (pure (pure x))
  Comp h <*> Comp x = Comp ((<*>) <$> h <*> x)
data Prod f g a = Prod (f a) (g a)
instance (Functor f, Functor g) => Functor (Prod f g) where
  fmap h (Prod x y) = Prod (h <$> x) (h <$> y)
instance (Applicative f, Applicative g) => Applicative (Prod f g) where
  pure x = Prod (pure x) (pure x)
  Prod h k <*> Prod x y = Prod (h <*> x) (k <*> y)
instance (Monad f, Monad g) => Monad (Prod f g) where
  Prod x y >>= k = Prod (x >>= \a -> case k a of Prod l _ -> l) (y >>= \a -> case k a of Prod _ r -> r)
instance (Show (f a), Show (g a)) => Show (Prod f g a) where
  show (Prod x y) = "Prod " ++ show x ++ " " ++ show y
main :: IO ()
main = do
  print (getComp (fmap (+ 1) (Comp [Just 1, Nothing, Just (3 :: Int)])))
  print (getComp (Comp (Just [(+ 1), (* 2)]) <*> Comp (Just [10, 20 :: Int])))
  print (getComp (pure 'x' :: Comp [] Maybe Char))
  print (fmap (+ 1) (Prod (Just 1) [1, 2 :: Int]))
  print ((+) <$> Prod (Just 1) [1, 2] <*> Prod (Just 10) [10, 20 :: Int])
  print (Prod (Just 3) [1, 2 :: Int] >>= \x -> Prod (Just (x * 2)) [x, x])
