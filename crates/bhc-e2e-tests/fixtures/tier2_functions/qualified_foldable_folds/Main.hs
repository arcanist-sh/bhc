-- The Prelude's folds under a qualified Data.Foldable import, over a
-- list and over a user Foldable instance.
import qualified Data.Foldable as F
data T a = L | N (T a) a (T a)
instance Foldable T where
  foldr _ z L = z
  foldr f z (N l x r) = foldr f (f x (foldr f z r)) l
t :: T Int
t = N (N L 1 L) 5 (N L 3 L)
main :: IO ()
main = do
  print (F.sum t, F.product t, F.maximum t, F.minimum t, F.elem 3 t, F.elem 4 t)
  print (F.sum [1.5, 2.5 :: Double], F.product [1, 2, 3, 4 :: Int], F.maximum "hello")
