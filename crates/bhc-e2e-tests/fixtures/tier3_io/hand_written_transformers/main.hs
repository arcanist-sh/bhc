module Main where

import Control.Monad

-- A hand-written MaybeT and StateT, in the styles they are usually written:
-- `pure` and `return` composed with a constructor, at the inner monad.
newtype MA m a = MA { runMA :: m (Maybe a) }
instance Functor m => Functor (MA m) where fmap f = MA . fmap (fmap f) . runMA
instance Applicative m => Applicative (MA m) where
  pure = MA . pure . Just
  MA f <*> MA a = MA ((<*>) <$> f <*> a)

newtype MB m a = MB { runMB :: m (Maybe a) }
instance Monad m => Functor (MB m) where fmap = liftM
instance Monad m => Applicative (MB m) where { pure = MB . pure . Just; (<*>) = ap }
instance Monad m => Monad (MB m) where
  m >>= f = MB (runMB m >>= maybe (pure Nothing) (runMB . f))

newtype MC m a = MC { runMC :: m (Either String a) }
instance Monad m => Functor (MC m) where fmap = liftM
instance Monad m => Applicative (MC m) where { pure = MC . return . Right; (<*>) = ap }
instance Monad m => Monad (MC m) where
  m >>= f = MC (runMC m >>= either (return . Left) (runMC . f))

failC :: Monad m => String -> MC m a
failC = MC . return . Left

newtype S s m a = S { runS :: s -> m (a, s) }
instance Monad m => Functor (S s m) where fmap = liftM
instance Monad m => Applicative (S s m) where { pure a = S (\s -> pure (a, s)); (<*>) = ap }
instance Monad m => Monad (S s m) where m >>= f = S (\s -> runS m s >>= \(a, t) -> runS (f a) t)

tick :: Monad m => S Int m Int
tick = S (return . \n -> (n, n + 1))

main :: IO ()
main = do
  print (runMA ((+) <$> pure 1 <*> MA [Just 2, Nothing]))
  print (runMB (pure 'a') :: [Maybe Char])
  print (runMB (MB [Just 1, Nothing, Just 2] >>= pure . (* 10)))
  print (runMB (MB (Just (Just 3)) >>= \x -> pure (x, x)))
  print (runMC (mapM (\x -> if x > 2 then failC (show x) else pure x) [1, 2]) :: [Either String [Int]])
  print (runMC (mapM (\x -> if x > 2 then failC (show x) else pure x) [1, 3, 4]) :: Maybe (Either String [Int]))
  runMC (failC "no" :: MC IO ()) >>= print
  print (runS (replicateM 3 tick) 5 :: Maybe ([Int], Int))
  print (runS ((,) <$> tick <*> tick) 0 :: [((Int, Int), Int)])
