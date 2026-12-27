module Main where
import Control.Monad
newtype K m a b = K { runK :: a -> m b }
class Z a where
  z :: a b c
  (<+>) :: a b c -> a b c -> a b c
instance MonadPlus m => Z (K m) where
  z = K (\_ -> mzero)
  K f <+> K g = K (\x -> f x `mplus` g x)
e :: MonadPlus m => K m a b
e = K (\_ -> mzero)
e2 :: MonadPlus m => a -> m b
e2 _ = mzero
e3 :: MonadPlus m => K m a b
e3 = K (const mzero)
main :: IO ()
main = do
  print (runK (z <+> K Just) 'a', runK (z :: K [] Int Int) 1)
  print (runK e 'a' :: Maybe Int, e2 'a' :: [Int], runK e3 'a' :: [Int])
