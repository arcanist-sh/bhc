module Main where
import Data.Foldable (toList, for_)
import Data.Traversable (for, forM, mapAccumL, mapAccumR, fmapDefault, foldMapDefault)
import qualified Data.Map as M
import Control.Monad.State
import Data.Functor.Identity

data Tree a = Leaf | Node (Tree a) a (Tree a) deriving (Show, Functor, Foldable, Traversable)
newtype Wrap f a = Wrap (f a)
instance Show (f a) => Show (Wrap f a) where show (Wrap x) = "Wrap " ++ show x
instance Functor f => Functor (Wrap f) where fmap g (Wrap x) = Wrap (fmap g x)
instance Foldable f => Foldable (Wrap f) where foldr g z (Wrap x) = foldr g z x
instance Traversable f => Traversable (Wrap f) where traverse g (Wrap x) = Wrap <$> traverse g x

tree :: Tree Int
tree = Node (Node Leaf 1 Leaf) 2 (Node Leaf 3 Leaf)

label :: Traversable t => t a -> t (Int, a)
label t = evalState (traverse step t) 0
  where step x = do { n <- get; put (n + 1); return (n, x) }

check :: Traversable t => t Int -> Either String (t Int)
check = traverse (\x -> if x > 0 then Right (x * 2) else Left ("bad " ++ show x))

both :: (Traversable t, Applicative f) => (a -> f b) -> t a -> f (t b, Int)
both f t = (\r -> (r, length t)) <$> traverse f t

viaM :: (Traversable t, Monad m) => (a -> m b) -> t a -> m (t b)
viaM f t = do { r <- mapM f t; r' <- forM t f; _ <- for t f; return (const r r') }

sq :: (Traversable t) => t (Maybe a) -> Maybe (t a)
sq = sequenceA

sq2 :: Traversable t => t [a] -> [t a]
sq2 t = sequence t

mapped :: Traversable t => t Int -> t String
mapped t = fmap show t

summed :: Traversable t => t Int -> (Int, [Int], Bool)
summed t = (sum t, toList t, elem 2 t)

acc :: Traversable t => t Int -> (Int, t Int)
acc = mapAccumL (\a x -> (a + x, a * x)) 0

nested :: (Traversable t, Traversable u) => t (u Int) -> Maybe (t (u Int))
nested = traverse (traverse (\x -> if x > 0 then Just (x + 1) else Nothing))

class Traversable t => Box t where
  name :: t a -> String
  relabel :: t a -> t (Int, a)
  relabel = label
instance Box Tree where name _ = "tree"
instance Box Maybe where name _ = "maybe"

useBox :: (Box t, Show (t (Int, Int))) => t Int -> String
useBox b = name b ++ show (relabel b) ++ show (sum b) ++ show (maybe 0 sum (traverse Just b))

rot :: Traversable t => t a -> t a
rot t = evalState (traverse (\_ -> state (\(y:ys) -> (y, ys))) t) (drop 1 xs ++ take 1 xs)
  where xs = toList t

main :: IO ()
main = do
  print (label tree)
  print (label "abc", label (Just 'x'), label (Nothing :: Maybe Int))
  print (label (M.fromList [("b", 'q'), ("a", 'r')]))
  print (label ('k', 'v'), label (Right 'r' :: Either Int Char))
  print (label (Wrap tree), label (Wrap [True, False]))
  print (check tree, check [1, 0, -1], check (Just 4), check (M.fromList [(1 :: Int, 5)]))
  r <- both (\x -> print x >> return (x + 1)) tree
  print r
  print (both (\x -> [x, x * 10]) (Just 3))
  print (runIdentity (viaM (Identity . succ) [1, 2, 3 :: Int]))
  _ <- viaM print (Node Leaf 'z' Leaf)
  print (sq [Just 1, Just 2], sq (Node Leaf (Just 'a') Leaf), sq [Just 1, Nothing])
  print (sq2 (Just [1, 2]), sq2 [[1, 2], [3]], sq2 (Node Leaf "xy" Leaf))
  print (mapped tree, mapped [1, 2], mapped (Just 3), mapped (M.fromList [('a', 1)]))
  print (summed tree, summed (Just 2), summed [4, 5])
  print (acc tree, acc [1, 2, 3], acc (Just 9))
  print (nested [tree, tree], nested (Just [1, 0]), nested (Node Leaf (Just 5) Leaf))
  putStrLn (useBox tree)
  putStrLn (useBox (Just 7))
  print (rot tree, rot "hello")
