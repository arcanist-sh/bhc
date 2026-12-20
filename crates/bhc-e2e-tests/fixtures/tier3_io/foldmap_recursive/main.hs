module Main where
import qualified Data.Map as M
import Data.Foldable (toList)
data T a = L | N (T a) a (T a) deriving Show
instance Functor T where
  fmap _ L = L
  fmap f (N l x r) = N (fmap f l) (f x) (fmap f r)
instance Foldable T where
  foldMap _ L = mempty
  foldMap f (N l x r) = foldMap f l <> f x <> foldMap f r
t :: T Char
t = N (N L 'a' L) 'b' (N L 'c' L)
main :: IO ()
main = do
  print (toList t)
  print (length t)
  print (concatMap (\c -> [c, c]) t)
  mapM_ print t
  sequence_ (fmap print t)
  print (foldr (:) [] t)
  print =<< sequence (M.fromList [(1 :: Int, pure 'a')])
  print =<< mapM pure (M.fromList [(1 :: Int, 'a')])
  print =<< traverse (pure . succ) (M.fromList [(1 :: Int, 'a')])
