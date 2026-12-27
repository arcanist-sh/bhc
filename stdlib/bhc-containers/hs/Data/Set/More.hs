-- |
-- Module      : Data.Set.More
-- Description : The functions of Data.Set the builtin table lacks
-- License     : BSD-3-Clause
--
-- Written over the builtin operations. An import of "Data.Set" that uses one
-- of these names brings this module in.
module Data.Set.More
  ( alterF, deleteFindMin, deleteFindMax, disjointUnion, fold, foldr'
  , fromDescList, fromDistinctDescList, powerSet, splitRoot, valid
  ) where

import qualified Data.List
import Data.Set (Set)
import qualified Data.Set as Set

-- | Insert or delete an element, in a functor.
alterF :: (Ord a, Functor f) => (Bool -> f Bool) -> a -> Set a -> f (Set a)
alterF f a s = fmap store (f (Set.member a s))
  where
    store keep = if keep then Set.insert a s else Set.delete a s

deleteFindMin :: Set a -> (a, Set a)
deleteFindMin s = case Set.minView s of
  Just r -> r
  Nothing ->
    (error "Set.deleteFindMin: can not return the minimal element of an empty set", Set.empty)

deleteFindMax :: Set a -> (a, Set a)
deleteFindMax s = case Set.maxView s of
  Just r -> r
  Nothing ->
    (error "Set.deleteFindMax: can not return the maximal element of an empty set", Set.empty)

disjointUnion :: Set a -> Set b -> Set (Either a b)
disjointUnion a b =
  Set.fromDistinctAscList (map Left (Set.toAscList a) ++ map Right (Set.toAscList b))

fold :: (a -> b -> b) -> b -> Set a -> b
fold f z s = Prelude.foldr f z (Set.toAscList s)

foldr' :: (a -> b -> b) -> b -> Set a -> b
foldr' f z s = Data.List.foldl' (flip f) z (Set.toDescList s)

fromDescList :: Eq a => [a] -> Set a
fromDescList as = Set.fromAscList (reverse as)

fromDistinctDescList :: [a] -> Set a
fromDistinctDescList as = Set.fromDistinctAscList (reverse as)

-- | The set of all subsets.
-- The constraint is bhc's: without it nothing here could order the subsets,
-- and they were kept in the order of their addresses.
powerSet :: Ord a => Set a -> Set (Set a)
powerSet s = Set.fromDistinctAscList (map Set.fromDistinctAscList (subsets (Set.toAscList s)))
  where
    subsets [] = [[]]
    subsets (a : as) = [] : map (a :) (subsets as) ++ drop 1 (subsets as)

-- | Pieces of the set in ascending order, for splitting work.
splitRoot :: Set a -> [Set a]
splitRoot s = case Set.toAscList s of
  [] -> []
  as -> case splitAt (length as `div` 2) as of
    (below, above) -> map Set.fromDistinctAscList [below, take 1 above, drop 1 above]

-- | Whether the elements are in ascending order.
valid :: Ord a => Set a -> Bool
valid s = ascending (Set.toAscList s)
  where
    ascending (a : b : rest) = a < b && ascending (b : rest)
    ascending _ = True
