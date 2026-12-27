module Main where
h :: Functor f => f a -> (a -> b) -> f b
h x g = fmap g x
pairUp :: (Functor f, Monad m) => f a -> m b -> m (f (a, b))
pairUp fa mb = h mb (\b -> h fa (\a -> (a, b)))
main :: IO ()
main = print (pairUp "ab" (Just True))
