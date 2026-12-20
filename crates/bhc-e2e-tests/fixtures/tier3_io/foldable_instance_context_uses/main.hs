module Main where
import Data.Foldable (toList, foldl', foldrM)
newtype R f a = R { getR :: f a }
instance Foldable f => Foldable (R f) where
  foldr f z (R t) = foldl (flip f) z t
data M f a = M (f a) (f a)
instance Foldable f => Foldable (M f) where
  foldMap g (M a b) = foldMap g b <> foldMap g a
data L f a = L (f a) a
instance Foldable f => Foldable (L f) where
  foldMap g (L a b) = g b <> foldMap g a
main :: IO ()
main = do
  let r = R [1 :: Int, 2, 3]; m = M (Just 4) (Just (5 :: Int)); n = L (M [1, 2] [3 :: Int]) 9; q = M (R [1, 2]) (R [3 :: Int])
  print (toList r, sum (R (Just 2)), length r, maximum r, elem 3 r, null r)
  print (toList m, sum m, product m, foldr (:) [] m, foldMap show m, length m, null m, elem 4 m)
  print (toList n, sum n, foldr (-) 0 n, foldMap (\x -> [x, x]) n, foldl' (flip (:)) [] n)
  print (toList q, concatMap show q, any even q, foldr1 (-) q, minimum q)
  mapM_ print r
  mapM_ print q
  foldrM (\a b -> print a >> return (a + b)) 0 n >>= print
