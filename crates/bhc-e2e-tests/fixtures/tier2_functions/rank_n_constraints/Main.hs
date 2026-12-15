-- Higher-rank constrained arguments: a constructor field and a function
-- parameter of type `forall vs. C => t` take their dictionaries.
{-# LANGUAGE RankNTypes #-}
module Main where

import Data.IORef

class Monad m => Store m where
  store :: IORef [String] -> String -> m ()

instance Store IO where
  store r s = modifyIORef r (s :)

class Sink s where
  put :: s -> Int -> String

instance Sink Bool where
  put b n = show b ++ ":" ++ show n

instance Sink Char where
  put c n = c : show n

-- A field over a monad and an element, both constrained.
data Chunk a = Chunk Int (forall m s. (Store m, Sink s) => IORef [String] -> s -> a -> m ())

mk :: Show a => Int -> Chunk a
mk n = Chunk n (\r s x -> store r (put s n ++ "=" ++ show x))

runChunk :: Chunk a -> IORef [String] -> a -> IO ()
runChunk (Chunk _ f) r x = do
  f r True x
  f r 'c' x

-- Passing a bound value on to another constrained argument.
relabel :: Chunk a -> Chunk a
relabel (Chunk n f) = Chunk (n + 1) f

twice :: (forall s. Sink s => s -> String) -> String
twice g = g False ++ "," ++ g 'z'

main :: IO ()
main = do
  r <- newIORef []
  runChunk (mk 3 :: Chunk Int) r 42
  runChunk (relabel (mk 5)) r "x"
  readIORef r >>= mapM_ putStrLn . reverse
  putStrLn (twice (\s -> put s 7))
