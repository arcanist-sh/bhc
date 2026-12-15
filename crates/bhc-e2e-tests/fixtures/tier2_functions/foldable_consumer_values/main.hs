import Data.Foldable (toList, foldl')
import qualified Data.Map as M

data Tree a = Leaf | Node (Tree a) a (Tree a)
instance Foldable Tree where
  foldr _ z Leaf = z
  foldr f z (Node l x r) = foldr f (f x (foldr f z r)) l

data Rose a = Rose a [Rose a] deriving Show
instance Foldable Rose where
  foldMap f (Rose a rs) = f a <> foldMap (foldMap f) rs

t1, t2 :: Tree Int
t1 = Node (Node Leaf 1 Leaf) 2 (Node Leaf 3 Leaf)
t2 = Node Leaf 10 Leaf

main :: IO ()
main = do
  print (fmap toList (Just t1))
  print (fmap sum (Just t1))
  print (map sum [t1, t2], map length [t1, t2], map maximum [t1, t2])
  print (map (elem 2) [t1, t2], map (any even) [t1, t2], map (all (> 0)) [t1, t2])
  print (map (foldl (-) 0) [t1, t2], map (foldl' (+) 1) [t1, t2])
  print (map toList [Rose 1 [Rose 2 [], Rose (3::Int) [Rose 4 []]]])
  let r = Rose 1 [Rose 2 [], Rose 3 [Rose (4::Int) []]]
  print (toList r, sum r, length r, foldMap (\x -> [x, x]) r)
  print (map sum [Just 3, Nothing :: Maybe Int], map toList [Just 'x'])
  print (map length [M.fromList [(1,'a'),(2,'b')]], map sum [M.fromList [(1,5),(2,6::Int)]])
  print (map sum [[1,2],[3::Int]], map toList ["ab"], map null [t1, Leaf])
  let total = sum . map sum
  print (total [t1, t2])
