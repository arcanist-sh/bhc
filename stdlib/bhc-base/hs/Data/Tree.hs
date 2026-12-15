-- |
-- Module      : Data.Tree
-- Description : Multi-way (rose) trees and forests
-- License     : BSD-3-Clause
--
-- The containers package's @Data.Tree@: a tree is a value and a list of
-- subtrees.
module Data.Tree
  ( Tree (..)
  , Forest
    -- * Construction
  , unfoldTree
  , unfoldForest
    -- * Elimination
  , foldTree
  , flatten
  , levels
    -- * Drawing
  , drawTree
  , drawForest
  ) where

-- | A rose tree: a label and the subtrees below it.
data Tree a = Node
  { rootLabel :: a
    -- ^ The label at the root.
  , subForest :: [Tree a]
    -- ^ The subtrees, possibly none.
  }
  deriving (Eq, Ord, Show)

-- | A list of trees.
type Forest a = [Tree a]

instance Functor Tree where
  fmap f (Node x ts) = Node (f x) (map (fmap f) ts)

instance Foldable Tree where
  foldr f z t = foldr f z (flatten t)

instance Traversable Tree where
  traverse f (Node x ts) = Node <$> f x <*> traverse (traverse f) ts

-- | Build a tree from a seed: the function gives a label and the seeds of
-- the subtrees.
unfoldTree :: (b -> (a, [b])) -> b -> Tree a
unfoldTree f b = let (a, bs) = f b in Node a (unfoldForest f bs)

-- | Build a forest from a list of seeds.
unfoldForest :: (b -> (a, [b])) -> [b] -> [Tree a]
unfoldForest f = map (unfoldTree f)

-- | Fold a tree: the function combines a label with its subtrees' results.
foldTree :: (a -> [b] -> b) -> Tree a -> b
foldTree f = go
  where
    go (Node x ts) = f x (map go ts)

-- | The labels in pre-order.
flatten :: Tree a -> [a]
flatten t = squish t []
  where
    squish (Node x ts) xs = x : foldr squish xs ts

-- | The labels by level, from the root.
levels :: Tree a -> [[a]]
levels t = go [t]
  where
    go [] = []
    go ts = map rootLabel ts : go (concatMap subForest ts)

-- | A drawing of the tree, one label per line.
drawTree :: Tree String -> String
drawTree = unlines . draw

-- | A drawing of a forest.
drawForest :: [Tree String] -> String
drawForest = unlines . map drawTree

-- The prefixes are written out in each case: a recursive local function
-- calling a sibling local function of the same `where` lost the result in
-- bhc (an empty drawing).
draw :: Tree String -> [String]
draw (Node x ts0) = lines x ++ drawSubTrees ts0
  where
    drawSubTrees [] = []
    drawSubTrees [t] = "|" : zipWith (++) ("`- " : repeat "   ") (draw t)
    drawSubTrees (t : ts) =
      "|" : zipWith (++) ("+- " : repeat "|  ") (draw t) ++ drawSubTrees ts
