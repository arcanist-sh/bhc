module Main where
import Data.Foldable
import qualified Data.Map as M
import Data.List.NonEmpty (NonEmpty (..))
import Data.Functor.Compose
data Tree a = Leaf | Node (Tree a) a (Tree a) deriving (Show, Functor, Foldable, Traversable)
newtype W f a = W (f a)
instance Foldable f => Foldable (W f) where foldr f z (W x) = foldr f z x
newtype N a = N [a] deriving (Show, Foldable)
newtype I a = I a deriving (Show, Foldable)
data Two f a = Two (f a) (f a)
instance Foldable f => Foldable (Two f) where foldMap f (Two a b) = foldMap f a <> foldMap f b
class Foldable t => Box t where { name :: t a -> String; size :: t a -> Int; size = length }
instance Box Tree where name _ = "tree"
instance Box Maybe where name _ = "maybe"
instance Box [] where name _ = "list"
t1 :: Tree Int
t1 = Node (Node Leaf 1 Leaf) 2 (Node Leaf 5 Leaf)
total :: (Foldable t, Num a) => t a -> a
total = sum
viaB :: (Box t, Show a) => t a -> String
viaB t = name t ++ show (size t) ++ concatMap show t
many :: (Foldable t, Foldable u) => t Int -> u Int -> (Int, [Int])
many a b = (sum a * length b, toList a ++ toList b)
nested :: (Foldable t, Foldable u) => t (u Int) -> Int
nested = foldr (\u acc -> sum u + acc) 0
act :: (Foldable t, Monad m) => (a -> m ()) -> t a -> m ()
act f t = forM_ t f >> mapM_ f t >> traverse_ f t
srt :: (Foldable t, Ord a) => t a -> (Bool, a, a)
srt t = (elem (maximum t) t, maximum t, minimumBy compare t)
tr :: (Traversable t) => t Int -> (Int, [Int])
tr t = (sum t, foldr (:) [] t)
asL :: (a -> Bool) -> (forall t. Foldable t => t a -> Bool)
asL p = any p
inner :: Foldable t => t Int -> Int
inner t = go 3 where { go 0 = 0; go n = sum t + go (n - 1 :: Int) }
main :: IO ()
main = print (total (Two t1 Leaf))
