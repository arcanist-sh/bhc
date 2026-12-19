module Main where
import Control.Monad
import Control.Applicative
two :: (Monad m, Monad n) => m a -> n b -> m (n (a, b))
two p q = do
  a <- p
  return (do { b <- q; return (a, b) })
two' :: (Monad n, Monad m) => m a -> n b -> m (n (a, b))
two' p q = p >>= \a -> pure (fmap ((,) a) q)
app2 :: (Applicative f, Applicative g) => f (a -> b) -> g a -> f (g b)
app2 f g = fmap (\h -> h <$> g) f
seqq :: (Applicative f, Alternative g) => f a -> f (g a)
seqq x = pure <$> x
alt2 :: (Applicative f, Alternative g) => f a -> f (g a)
alt2 x = (\a -> empty <|> pure a) <$> x
tr :: (Monad m, Monad n) => (a -> m b) -> n a -> n (m b)
tr f xs = xs >>= return . f
nest :: (Applicative f, Applicative g) => a -> f (g a)
nest = pure . pure
main :: IO ()
main = do
  print (two [1, 2 :: Int] (Just 'x'))
  print (two (Just 'x') [1, 2 :: Int])
  print (two' [1, 2 :: Int] (Just 'x'))
  print (two' (Just 'x') [1, 2 :: Int])
  print (app2 [(+ 1), (* 2)] (Just (5 :: Int)))
  print (seqq (Just 'a') :: Maybe [Char])
  print (seqq "ab" :: [Maybe Char])
  print (alt2 "ab" :: [Maybe Char])
  print (tr (\x -> [x, x]) (Just 'q'))
  print (nest 'z' :: Maybe [Char])
  print (nest 'z' :: [Maybe Char])
  r <- two (return 'i') (Just True)
  print r
