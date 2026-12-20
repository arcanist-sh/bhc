-- |
-- Module      : Data.IntSet.More
-- Description : The functions of Data.IntSet the builtin table lacks
-- License     : BSD-3-Clause
--
-- Written over the builtin operations. An import of "Data.IntSet" that uses
-- one of these names brings this module in.
module Data.IntSet.More
  ( lookupLT, lookupLE, lookupGT, lookupGE
  , alterF, minView, maxView, findMin, findMax, deleteMin, deleteMax
  , deleteFindMin, deleteFindMax, disjoint, notMember, isProperSubsetOf, elems
  , toDescList, fold, foldr', map, mapMonotonic, partition, split, splitMember
  , spanAntitone, takeWhileAntitone, dropWhileAntitone, unions, splitRoot
  ) where

import Prelude hiding
  ( map
  )
import Data.IntSet (IntSet)
import qualified Data.IntSet as IntSet
import qualified Data.List
import qualified Prelude

alterF :: Functor f => (Bool -> f Bool) -> Int -> IntSet -> f IntSet
alterF f a s = fmap store (f (IntSet.member a s))
  where
    store keep = if keep then IntSet.insert a s else IntSet.delete a s

minView :: IntSet -> Maybe (Int, IntSet)
minView s = case IntSet.toAscList s of
  [] -> Nothing
  a : _ -> Just (a, IntSet.delete a s)

maxView :: IntSet -> Maybe (Int, IntSet)
maxView s
  | IntSet.null s = Nothing
  | otherwise = let a = IntSet.foldl (\_ x -> x) 0 s in Just (a, IntSet.delete a s)

findMin :: IntSet -> Int
findMin s = maybe (error "findMin: empty set has no minimal element") fst (minView s)

findMax :: IntSet -> Int
findMax s = maybe (error "findMax: empty set has no maximal element") fst (maxView s)

deleteMin :: IntSet -> IntSet
deleteMin s = maybe s snd (minView s)

deleteMax :: IntSet -> IntSet
deleteMax s = maybe s snd (maxView s)

deleteFindMin :: IntSet -> (Int, IntSet)
deleteFindMin s = case minView s of
  Just r -> r
  Nothing -> (error "deleteFindMin: empty set has no minimal element", s)

deleteFindMax :: IntSet -> (Int, IntSet)
deleteFindMax s = case maxView s of
  Just r -> r
  Nothing -> (error "deleteFindMax: empty set has no maximal element", s)

disjoint :: IntSet -> IntSet -> Bool
disjoint a b = IntSet.null (IntSet.intersection a b)

notMember :: Int -> IntSet -> Bool
notMember a s = not (IntSet.member a s)

isProperSubsetOf :: IntSet -> IntSet -> Bool
isProperSubsetOf a b = IntSet.size a < IntSet.size b && IntSet.isSubsetOf a b

elems :: IntSet -> [Int]
elems = IntSet.toAscList

toDescList :: IntSet -> [Int]
toDescList = IntSet.foldl (flip (:)) []

fold :: (Int -> b -> b) -> b -> IntSet -> b
fold = IntSet.foldr

foldr' :: (Int -> b -> b) -> b -> IntSet -> b
foldr' f z s = Data.List.foldl' (flip f) z (toDescList s)

map :: (Int -> Int) -> IntSet -> IntSet
map f s = IntSet.fromList (Prelude.map f (IntSet.toAscList s))

mapMonotonic :: (Int -> Int) -> IntSet -> IntSet
mapMonotonic f s = IntSet.fromDistinctAscList (Prelude.map f (IntSet.toAscList s))

partition :: (Int -> Bool) -> IntSet -> (IntSet, IntSet)
partition p s = (IntSet.filter p s, IntSet.filter (not . p) s)

-- | The elements below and above one.
split :: Int -> IntSet -> (IntSet, IntSet)
split a s = (IntSet.filter (< a) s, IntSet.filter (> a) s)

splitMember :: Int -> IntSet -> (IntSet, Bool, IntSet)
splitMember a s = case split a s of
  (below, above) -> (below, IntSet.member a s, above)

lookupLT, lookupLE, lookupGT, lookupGE :: Int -> IntSet -> Maybe Int
lookupLT a s = fmap fst (maxView (IntSet.filter (< a) s))
lookupLE a s = fmap fst (maxView (IntSet.filter (<= a) s))
lookupGT a s = fmap fst (minView (IntSet.filter (> a) s))
lookupGE a s = fmap fst (minView (IntSet.filter (>= a) s))

-- | The elements while a predicate holds, and the others.
spanAntitone :: (Int -> Bool) -> IntSet -> (IntSet, IntSet)
spanAntitone p s = case span p (IntSet.toAscList s) of
  (as, bs) -> (IntSet.fromDistinctAscList as, IntSet.fromDistinctAscList bs)

takeWhileAntitone :: (Int -> Bool) -> IntSet -> IntSet
takeWhileAntitone p s = fst (spanAntitone p s)

dropWhileAntitone :: (Int -> Bool) -> IntSet -> IntSet
dropWhileAntitone p s = snd (spanAntitone p s)

unions :: Foldable f => f IntSet -> IntSet
unions = Data.List.foldl' IntSet.union IntSet.empty

-- | Pieces of the set in ascending order, for splitting work.
splitRoot :: IntSet -> [IntSet]
splitRoot s = case IntSet.toAscList s of
  [] -> []
  as -> case splitAt (length as `div` 2) as of
    (below, above) -> Prelude.map IntSet.fromDistinctAscList [below, take 1 above, drop 1 above]
