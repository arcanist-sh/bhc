-- Foldable instances that define only foldMap: foldMap gets its Monoid
-- dictionary (also inside local helpers), and the other folds go through
-- a foldr derived from it, for a data type and for a newtype.
import Data.Monoid

data Pair a = Pair a a

instance Foldable Pair where
  foldMap f (Pair x y) = f x <> f y

newtype Box a = Box [Either String a]

instance Foldable Box where
  foldMap f (Box xs) = foldMap (pick f) xs
    where
      pick g (Right a) = g a
      pick _ (Left _) = mempty

main :: IO ()
main = do
  print (getSum (foldMap Sum (Pair 3 (4 :: Int))))
  print (sum (Pair 3 (4 :: Int)), length (Pair 'a' 'b'), maximum (Pair 2 (9 :: Int)))
  print (foldr (:) [] (Pair 1 (2 :: Int)))
  let b = Box [Right 1, Left "x", Right (2 :: Int)]
  print (getProduct (foldMap Product b))
  print (foldMap (\x -> [x, x]) b)
  print (sum b, length b, elem 2 b, null (Box [Left "only" :: Either String Int]))
