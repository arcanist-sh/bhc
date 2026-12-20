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
asL :: Foldable t => (a -> Bool) -> t a -> Bool
asL p = any p
inner :: Foldable t => t Int -> Int
inner t = go 3 where { go 0 = 0; go n = sum t + go (n - 1 :: Int) }
main :: IO ()
main = do
  print (total t1, total (W (Just 3)), total (N [1, 2]), total (I 4), total (Two [1, 2] [3]), total (Two t1 Leaf))
  print (total (1 :| [2, 3]), total (Compose [Just 1, Nothing, Just 5]), total (Right 3 :: Either Int Int), total ("k", 2.5))
  putStrLn (viaB t1 ++ viaB (Just 'c') ++ viaB [True])
  print (many t1 (Just 2), many [1] (M.fromList [(1, 2), (3, 4)]), many (Just 1) (N [4]))
  print (nested [Just 1, Just 2], nested (Just t1), nested (Node Leaf [1, 2] Leaf))
  act print (Node Leaf 'x' Leaf)
  act print (Just 1.5)
  print (srt t1, srt "hello", srt (Just "z"))
  print (asL even t1, asL (> 3) (Just 2), inner t1, inner [1])
