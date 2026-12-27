{-# LANGUAGE DeriveTraversable #-}
module Main where
import Data.Traversable (mapAccumL, mapAccumR)
import qualified Data.Map as M
import qualified Data.IntMap as IM
data R a = R a [R a] deriving (Show, Functor, Foldable, Traversable)
data T a = L | N (T a) a (T a) deriving Show
instance Functor T where
  fmap _ L = L
  fmap f (N l x r) = N (fmap f l) (f x) (fmap f r)
instance Foldable T where
  foldMap _ L = mempty
  foldMap f (N l x r) = foldMap f l <> f x <> foldMap f r
instance Traversable T where
  traverse _ L = pure L
  traverse f (N l x r) = N <$> traverse f l <*> f x <*> traverse f r
num :: Int -> Char -> (Int, String)
num n c = (n + 1, c : show n)
label :: T Char -> T String
label = snd . mapAccumL num 0
t :: T Char
t = N (N L 'a' L) 'b' (N L 'c' L)
r :: R Char
r = R 'x' [R 'y' [], R 'z' [R 'w' []]]
main :: IO ()
main = do
  print (mapAccumL num 0 t)
  print (mapAccumR num 0 t)
  print (mapAccumL num 0 r)
  print (mapAccumR num 0 r)
  print (mapAccumL num 5 (Just 'q'), mapAccumL num 5 Nothing)
  print (mapAccumL num 0 (M.fromList [(3 :: Int, 'c'), (1, 'a')]))
  print (mapAccumR num 0 (IM.fromList [(3, 'c'), (1, 'a')]))
  print (mapAccumL num 0 "abc", mapAccumR num 0 "abc")
  print (label t)
  print (map (mapAccumL num 1) [t, L])
  print (map (uncurry (mapAccumR num)) [(1, r)])
  print (concatMap show (M.fromList [(1 :: Int, 2.5 :: Double)]), concatMap (\c -> [c, c]) t)
  print (sequence (Just [1 :: Int, 2]), sequence (fmap Just t), sequence [Just 1, Nothing :: Maybe Int])
  sequence_ (fmap print t)
  _ <- sequence (fmap print r)
  print =<< sequence (M.fromList [(1 :: Int, pure 'a')])
