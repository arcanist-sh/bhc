import Data.Foldable (toList)
newtype State s a = State { runState :: s -> (a, s) }
instance Functor (State s) where fmap f (State g) = State $ \s -> let (a, s') = g s in (f a, s')
instance Applicative (State s) where
  pure a = State $ \s -> (a, s)
  State f <*> State g = State $ \s -> let (h, s1) = f s; (a, s2) = g s1 in (h a, s2)
instance Monad (State s) where
  State g >>= k = State $ \s -> let (a, s') = g s in runState (k a) s'
tick :: State Int Int
tick = State $ \n -> (n, n + 1)
data Tree a = Leaf | Node (Tree a) a (Tree a) deriving Show
instance Functor Tree where
  fmap _ Leaf = Leaf
  fmap f (Node l x r) = Node (fmap f l) (f x) (fmap f r)
instance Foldable Tree where
  foldr _ z Leaf = z
  foldr f z (Node l x r) = foldr f (f x (foldr f z r)) l
instance Traversable Tree where
  traverse _ Leaf = pure Leaf
  traverse f (Node l x r) = Node <$> traverse f l <*> f x <*> traverse f r
number :: Tree a -> State Int (Tree (Int, a))
number = traverse (\x -> do { n <- tick; return (n, x) })
numberM :: Tree a -> State Int (Tree (Int, a))
numberM = mapM (\x -> fmap (\n -> (n, x)) tick)
allPos :: Tree Int -> Maybe (Tree Int)
allPos = traverse (\x -> if x > 0 then Just x else Nothing)
seqT :: Tree (Maybe Int) -> Maybe (Tree Int)
seqT = sequenceA
t :: Tree Char
t = Node (Node Leaf 'a' Leaf) 'b' (Node Leaf 'c' Leaf)
main :: IO ()
main = do
  print (toList (fst (runState (number t) 0)))
  print (snd (runState (numberM t) 10))
  print (fmap toList (allPos (fmap fromEnum t)), allPos (Node Leaf 0 Leaf))
  print (fmap toList (seqT (fmap (Just . fromEnum) t)))
  print (map (fmap sum . allPos) [Node Leaf 3 Leaf, Leaf])
