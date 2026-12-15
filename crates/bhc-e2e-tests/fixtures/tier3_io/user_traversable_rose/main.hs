-- User Traversable instances whose traverse recurses through a list.
data Rose a = Rose a [Rose a] deriving Show
instance Functor Rose where fmap f (Rose a rs) = Rose (f a) (map (fmap f) rs)
instance Foldable Rose where foldMap f (Rose a rs) = f a <> foldMap (foldMap f) rs
instance Traversable Rose where traverse f (Rose a rs) = Rose <$> f a <*> traverse (traverse f) rs

data Pair a = Pair a a deriving Show
instance Functor Pair where fmap f (Pair a b) = Pair (f a) (f b)
instance Foldable Pair where foldr f z (Pair a b) = f a (f b z)
instance Traversable Pair where traverse f (Pair a b) = Pair <$> f a <*> f b

main :: IO ()
main = do
  print (traverse Just [1,2,3::Int])
  print (traverse (traverse Just) [[1,2],[3::Int]])
  print (traverse Just (Pair 1 (2::Int)))
  print (traverse (traverse Just) [Pair 1 2, Pair 3 (4::Int)])
  print (traverse Just (Rose 1 [] :: Rose Int))
  print (traverse Just (Rose 1 [Rose 2 []] :: Rose Int))
  print (traverse Just (Rose 1 [Rose 2 [], Rose 3 []] :: Rose Int))
  print (traverse (\x -> [x]) (Rose 1 [Rose 2 [], Rose 3 []] :: Rose Int))
