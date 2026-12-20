module Main where
import qualified Data.Foldable1 as F1
import Data.Foldable1 (Foldable1 (..), foldlM1, foldrM1, intercalate1)
import Data.List.NonEmpty (NonEmpty (..))
import qualified Data.List.NonEmpty as NE
import Data.Semigroup
import Data.Complex
import Data.Functor.Identity
import Data.Ord (comparing)
data T a = L a | B (T a) (T a)
instance Foldable T where
  foldMap f (L a) = f a
  foldMap f (B a b) = foldMap f a <> foldMap f b
instance Foldable1 T where
  foldMap1 f (L a) = f a
  foldMap1 f (B a b) = foldMap1 f a <> foldMap1 f b
  toNonEmpty t = foldMap1 (\a -> a :| []) t
t :: T Int
t = B (L 3) (B (L 1) (L 2))
biggest :: (Foldable1 t, Ord a) => t a -> a
biggest = getMax . foldMap1 Max
main :: IO ()
main = do
  print (F1.foldr1 (-) (10 :| [3, 2 :: Int]), F1.foldl1 (-) (10 :| [3, 2 :: Int]))
  print (F1.foldr1 (-) t, F1.foldl1' (-) t, toNonEmpty t)
  print (biggest t, biggest ('a' :| "zb"), F1.maximum t, F1.minimum t)
  print (F1.head t, F1.last t)
  print (fold1 ("a" :| ["b", "c"]), intercalate1 ", " ("a" :| ["b", "c"]))
  print (foldrMap1 show (\a b -> show a ++ "," ++ b) t, foldlMap1 show (\b a -> b ++ "," ++ show a) t)
  print (F1.maximumBy (comparing snd) ((1 :: Int, 'a') :| [(2, 'c'), (3, 'c')]))
  print (F1.minimumBy (comparing snd) ((1 :: Int, 'a') :| [(2, 'a'), (3, 'c')]))
  print (toNonEmpty (1 :+ (2 :: Double)), F1.head (Identity 'x'), F1.last ('q', True))
  r <- foldlM1 (\a b -> print (a, b) >> pure (a + b)) t
  s <- foldrM1 (\a b -> print (a, b) >> pure (a * b)) t
  print (r, s)
