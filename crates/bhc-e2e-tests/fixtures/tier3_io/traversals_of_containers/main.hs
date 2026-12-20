module Main where
import qualified Data.Foldable as F
import Data.Traversable
import qualified Data.Map as M
data T a = L | N (T a) a (T a) deriving Show
instance Functor T where
  fmap _ L = L
  fmap f (N l x r) = N (fmap f l) (f x) (fmap f r)
instance Foldable T where
  foldr _ z L = z
  foldr f z (N l x r) = foldr f (f x (foldr f z r)) l
instance Traversable T where
  traverse _ L = pure L
  traverse f (N l x r) = N <$> traverse f l <*> f x <*> traverse f r
t :: T Int
t = N (N L 1 L) 2 (N L 3 L)
main :: IO ()
main = do
  print (F.toList t)
  print (sequence (fmap Just t))
  print (sequence (N L Nothing L :: T (Maybe Int)))
  r <- sequence (fmap (\x -> print x >> pure (x + 1)) t)
  print r
  print (mapAccumL (\a x -> (a + x, a * x)) 0 t)
  print (mapAccumR (\a x -> (a + x, a * x)) 0 t)
  print (concatMap show t)
  print (F.concatMap (\x -> [x, x]) t)
  print (concat (fmap show t))
  print (concatMap show (Just 3), concat (Just "ab"))
  print (mapAccumL (\a x -> (a + x, show x)) 0 (Just 4))
  print (mapAccumL (\a x -> (a + x, show x)) 0 (M.fromList [(1, 4), (2, 5)]))
  print (mapM (\x -> if x > 0 then Right x else Left x) t)
  print (sequence [Just 1, Just 2], sequence (Just [1, 2]))
  sequence_ (fmap print t)
  print (and (fmap (> 0) t), or (fmap (> 2) t), F.find (> 1) t, F.maximumBy compare t, F.foldrM (\a b -> Just (a + b)) 0 t)
