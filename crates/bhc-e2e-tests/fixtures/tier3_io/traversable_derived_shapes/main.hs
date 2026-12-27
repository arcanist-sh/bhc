{-# LANGUAGE DeriveTraversable, StandaloneDeriving, UndecidableInstances #-}
module Main where
import qualified Data.Map as M
import Data.Functor.Identity
import Data.Functor.Const
import Control.Monad.State

data Shape a = Shape (Maybe a) (Either Int a) (String, a) (M.Map Int a) [a]
  deriving (Show, Functor, Foldable, Traversable)
data Nest f a = Nest (f a) (f (Maybe a)) deriving (Functor, Foldable, Traversable)
deriving instance (Show (f a), Show (f (Maybe a))) => Show (Nest f a)
data Phantom a = P0 | P1 Int deriving (Show, Functor, Foldable, Traversable)
type Pairs a = [(Int, a)]
data Al a = Al (Pairs a) deriving (Show, Functor, Foldable, Traversable)
data Op a = a :+: Op a | End { val :: a, name :: String } deriving (Show, Functor, Foldable)
deriving instance Traversable Op
infixr 5 :+:

data H a = H (Maybe a) (Either String a) (Int, a) (M.Map String a) deriving Show
instance Functor H where fmap f (H a b c d) = H (fmap f a) (fmap f b) (fmap f c) (fmap f d)
instance Foldable H where foldMap f (H a b c d) = foldMap f a <> foldMap f b <> foldMap f c <> foldMap f d
instance Traversable H where
  traverse f (H a b c d) = H <$> traverse f a <*> traverse f b <*> traverse f c <*> traverse f d

tick :: a -> State Int (Int, a)
tick x = do { n <- get; put (n + 1); return (n, x) }

pos :: Int -> Either String Int
pos n | n > 0 = Right (n * 2) | otherwise = Left ("bad " ++ show n)

main :: IO ()
main = do
  let s = Shape (Just 1) (Right 2) ("k", 3) (M.fromList [(9, 4), (7, 5)]) [6, 7 :: Int]
  print (traverse pos s)
  print (runState (traverse tick s) 10)
  print (traverse pos (fmap (subtract 4) s))
  print (runIdentity (traverse (Identity . show) s))
  print (getConst (traverse (\x -> Const [x]) s))
  _ <- traverse print s
  let n = Nest [1, 2] [Just 3, Nothing] :: Nest [] Int
  print (traverse pos n)
  print (runState (traverse tick (Nest (Just 'a') (Just (Just 'b')))) 0)
  print (traverse pos (P1 3 :: Phantom Int), traverse pos P0)
  print (traverse pos (Al [(1, 2), (3, 4)]))
  print (traverse pos (1 :+: 2 :+: End 3 "z"))
  print (sequenceA (Just 1 :+: End (Just 2) "q"))
  let h = H (Just 1) (Right 2) (0, 3) (M.fromList [("b", 4), ("a", 5)])
  print (traverse pos h)
  print (runState (traverse tick h) 1)
  print (traverse pos (H Nothing (Left "no") (0, 1) M.empty))
  mapM_ print =<< mapM (return . (+ 1)) h
