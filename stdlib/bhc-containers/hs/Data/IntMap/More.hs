-- |
-- Module      : Data.IntMap.More
-- Description : The functions of Data.IntMap the builtin table lacks
-- License     : BSD-3-Clause
--
-- Written over the builtin operations. An import of "Data.IntMap" or
-- "Data.IntMap.Strict" that uses one of these names brings this module in.
module Data.IntMap.More
  ( (!?), alterF, assocs, compose, deleteFindMax, deleteFindMin
  , differenceWithKey, disjoint, dropWhileAntitone, foldMapWithKey, foldl
  , foldl', foldr', foldrWithKey', fromAscListWith, fromAscListWithKey, fromSet
  , intersectionWithKey, isProperSubmapOf, isProperSubmapOfBy, isSubmapOf
  , isSubmapOfBy, keysSet, mapAccumRWithKey, mapEitherWithKey, mapKeys
  , mapKeysMonotonic, mapKeysWith, mergeWithKey, restrictKeys, spanAntitone
  , splitRoot, takeWhileAntitone, traverseMaybeWithKey, traverseWithKey, update
  , updateMax, updateMaxWithKey, updateMin, updateMinWithKey, updateWithKey
  , withoutKeys
  ) where

import Prelude hiding (foldl)

import qualified Data.Foldable as Foldable
import Data.IntMap (IntMap)
import qualified Data.IntMap as IntMap
import Data.IntSet (IntSet)
import qualified Data.IntSet as IntSet
import qualified Data.Traversable as Traversable

infixl 9 !, !?

-- | The value at a key, if any.
(!?) :: IntMap a -> Int -> Maybe a
m !? k = IntMap.lookup k m

-- | Change, insert or delete the value at a key, in a functor.
alterF :: Functor f => (Maybe a -> f (Maybe a)) -> Int -> IntMap a -> f (IntMap a)
alterF f k m = fmap store (f (IntMap.lookup k m))
  where
    store Nothing = IntMap.delete k m
    store (Just v) = IntMap.insert k v m

-- | @compose bc ab@ looks each value of @ab@ up in @bc@.
compose :: IntMap c -> IntMap Int -> IntMap c
compose bc = mapMaybe (\b -> IntMap.lookup b bc)

-- | The least binding, and the map without it.
deleteFindMin :: IntMap a -> ((Int, a), IntMap a)
deleteFindMin m = case IntMap.minViewWithKey m of
  Just r -> r
  Nothing ->
    (error "IntMap.deleteFindMin: can not return the minimal element of an empty map", IntMap.empty)

-- | The greatest binding, and the map without it.
deleteFindMax :: IntMap a -> ((Int, a), IntMap a)
deleteFindMax m = case IntMap.maxViewWithKey m of
  Just r -> r
  Nothing ->
    (error "IntMap.deleteFindMax: can not return the maximal element of an empty map", IntMap.empty)

-- | The first map's bindings, those also in the second changed or dropped.
differenceWithKey :: (Int -> a -> b -> Maybe a) -> IntMap a -> IntMap b -> IntMap a
differenceWithKey f a b = mapMaybeWithKey keep a
  where
    keep k x = case IntMap.lookup k b of
      Nothing -> Just x
      Just y -> f k x y

-- | Whether no key is in both maps.
disjoint :: IntMap a -> IntMap b -> Bool
disjoint a b = all (\k -> not (IntMap.member k b)) (IntMap.keys a)

-- | A strict left fold of the values.
foldl' :: (a -> b -> a) -> a -> IntMap b -> a
foldl' f z m = Foldable.foldl' f z (IntMap.elems m)

-- | A strict right fold of the bindings.
foldrWithKey' :: (Int -> a -> b -> b) -> b -> IntMap a -> b
foldrWithKey' f z m = Foldable.foldl' (\b (k, a) -> f k a b) z (IntMap.toDescList m)

fromAscListWith :: (a -> a -> a) -> [(Int, a)] -> IntMap a
fromAscListWith f = fromAscListWithKey (\_ x y -> f x y)

fromAscListWithKey :: (Int -> a -> a -> a) -> [(Int, a)] -> IntMap a
fromAscListWithKey f xs = IntMap.fromDistinctAscList (combineEq f xs)

fromDistinctDescList :: [(Int, a)] -> IntMap a
fromDistinctDescList xs = IntMap.fromDistinctAscList (reverse xs)

-- Adjacent bindings of one key combined, the later value first.
combineEq :: (Int -> a -> a -> a) -> [(Int, a)] -> [(Int, a)]
combineEq f ((k1, a) : (k2, b) : rest)
  | k1 == k2 = combineEq f ((k1, f k1 b a) : rest)
  | otherwise = (k1, a) : combineEq f ((k2, b) : rest)
combineEq _ xs = xs

-- | The keys in both maps, with their values combined.
intersectionWithKey :: (Int -> a -> b -> c) -> IntMap a -> IntMap b -> IntMap c
intersectionWithKey f a b = mapMaybeWithKey pick a
  where
    pick k x = fmap (f k x) (IntMap.lookup k b)

isSubmapOfBy :: (a -> b -> Bool) -> IntMap a -> IntMap b -> Bool
isSubmapOfBy f a b = all included (IntMap.toAscList a)
  where
    included (k, x) = maybe False (f x) (IntMap.lookup k b)

isProperSubmapOf :: Eq a => IntMap a -> IntMap a -> Bool
isProperSubmapOf = isProperSubmapOfBy (==)

isProperSubmapOfBy :: (a -> b -> Bool) -> IntMap a -> IntMap b -> Bool
isProperSubmapOfBy f a b = IntMap.size a < IntMap.size b && isSubmapOfBy f a b

-- | An accumulator threaded through the bindings from the greatest key.
mapAccumRWithKey :: (a -> Int -> b -> (a, c)) -> a -> IntMap b -> (a, IntMap c)
mapAccumRWithKey f z m = go z [] (IntMap.toDescList m)
  where
    go acc done [] = (acc, IntMap.fromDistinctAscList done)
    go acc done ((k, b) : rest) = case f acc k b of
      (acc', c) -> go acc' ((k, c) : done) rest

mapEitherWithKey :: (Int -> a -> Either b c) -> IntMap a -> (IntMap b, IntMap c)
mapEitherWithKey f m =
  ( IntMap.fromDistinctAscList [(k, b) | (k, Left b) <- both]
  , IntMap.fromDistinctAscList [(k, c) | (k, Right c) <- both]
  )
  where
    both = [(k, f k a) | (k, a) <- IntMap.toAscList m]

-- | Change the keys by a function that keeps their order.
mapKeysMonotonic :: (Int -> Int) -> IntMap a -> IntMap a
mapKeysMonotonic f m = IntMap.fromDistinctAscList [(f k, a) | (k, a) <- IntMap.toAscList m]

mapMaybe :: (a -> Maybe b) -> IntMap a -> IntMap b
mapMaybe f = mapMaybeWithKey (\_ a -> f a)

mapMaybeWithKey :: (Int -> a -> Maybe b) -> IntMap a -> IntMap b
mapMaybeWithKey f m = IntMap.fromDistinctAscList (go (IntMap.toAscList m))
  where
    go [] = []
    go ((k, a) : rest) = case f k a of
      Nothing -> go rest
      Just b -> (k, b) : go rest

-- | Combine two maps: the keys of both, of the first only, of the second only.
mergeWithKey
  :: (Int -> a -> b -> Maybe c)
  -> (IntMap a -> IntMap c)
  -> (IntMap b -> IntMap c)
  -> IntMap a
  -> IntMap b
  -> IntMap c
mergeWithKey both onlyA onlyB a b =
  IntMap.unions
    [ mapMaybeWithKey pick a
    , onlyA (IntMap.filterWithKey (\k _ -> not (IntMap.member k b)) a)
    , onlyB (IntMap.filterWithKey (\k _ -> not (IntMap.member k a)) b)
    ]
  where
    pick k x = IntMap.lookup k b >>= both k x

-- | Pieces of the map in ascending order, for splitting work.
splitRoot :: IntMap a -> [IntMap a]
splitRoot m = case IntMap.toAscList m of
  [] -> []
  xs -> case splitAt (length xs `div` 2) xs of
    (below, above) ->
      [ IntMap.fromDistinctAscList below
      , IntMap.fromDistinctAscList (take 1 above)
      , IntMap.fromDistinctAscList (drop 1 above)
      ]

traverseWithKey :: Applicative t => (Int -> a -> t b) -> IntMap a -> t (IntMap b)
traverseWithKey f m =
  fmap IntMap.fromDistinctAscList (Traversable.traverse step (IntMap.toAscList m))
  where
    step (k, a) = fmap (\b -> (k, b)) (f k a)

traverseMaybeWithKey :: Applicative f => (Int -> a -> f (Maybe b)) -> IntMap a -> f (IntMap b)
traverseMaybeWithKey f m = fmap (mapMaybe id) (traverseWithKey f m)

kept :: Int -> Maybe a -> [(Int, a)]
kept _ Nothing = []
kept k (Just a) = [(k, a)]

updateMin :: (a -> Maybe a) -> IntMap a -> IntMap a
updateMin f = updateMinWithKey (\_ a -> f a)

updateMinWithKey :: (Int -> a -> Maybe a) -> IntMap a -> IntMap a
updateMinWithKey f m = case IntMap.toAscList m of
  [] -> m
  (k, a) : rest -> IntMap.fromDistinctAscList (kept k (f k a) ++ rest)

updateMax :: (a -> Maybe a) -> IntMap a -> IntMap a
updateMax f = updateMaxWithKey (\_ a -> f a)

updateMaxWithKey :: (Int -> a -> Maybe a) -> IntMap a -> IntMap a
updateMaxWithKey f m = case IntMap.toDescList m of
  [] -> m
  (k, a) : rest -> fromDistinctDescList (kept k (f k a) ++ rest)

updateWithKey :: (Int -> a -> Maybe a) -> Int -> IntMap a -> IntMap a
updateWithKey f k m = case IntMap.lookup k m of
  Nothing -> m
  Just a -> case f k a of
    Nothing -> IntMap.delete k m
    Just b -> IntMap.insert k b m

assocs :: IntMap a -> [(Int, a)]
assocs = IntMap.toAscList

foldMapWithKey :: Monoid m => (Int -> a -> m) -> IntMap a -> m
foldMapWithKey f m = mconcat [f k a | (k, a) <- IntMap.toAscList m]

foldl :: (a -> b -> a) -> a -> IntMap b -> a
foldl f z m = Foldable.foldl f z (IntMap.elems m)

foldr' :: (a -> b -> b) -> b -> IntMap a -> b
foldr' f z m = Foldable.foldr' f z (IntMap.elems m)

fromSet :: (Int -> a) -> IntSet -> IntMap a
fromSet f s = IntMap.fromDistinctAscList [(k, f k) | k <- IntSet.toAscList s]

keysSet :: IntMap a -> IntSet
keysSet m = IntSet.fromDistinctAscList (IntMap.keys m)

restrictKeys :: IntMap a -> IntSet -> IntMap a
restrictKeys m s = IntMap.filterWithKey (\k _ -> IntSet.member k s) m

withoutKeys :: IntMap a -> IntSet -> IntMap a
withoutKeys m s = IntMap.filterWithKey (\k _ -> not (IntSet.member k s)) m

isSubmapOf :: Eq a => IntMap a -> IntMap a -> Bool
isSubmapOf = isSubmapOfBy (==)

-- | Change the keys; of keys that become equal, the greatest one's value stays.
mapKeys :: (Int -> Int) -> IntMap a -> IntMap a
mapKeys f m = IntMap.fromList [(f k, a) | (k, a) <- IntMap.toAscList m]

mapKeysWith :: (a -> a -> a) -> (Int -> Int) -> IntMap a -> IntMap a
mapKeysWith c f m = IntMap.fromListWith c [(f k, a) | (k, a) <- IntMap.toAscList m]

-- | The bindings while a predicate on the keys holds, and the others.
spanAntitone :: (Int -> Bool) -> IntMap a -> (IntMap a, IntMap a)
spanAntitone p m = case span (p . fst) (IntMap.toAscList m) of
  (xs, ys) -> (IntMap.fromDistinctAscList xs, IntMap.fromDistinctAscList ys)

takeWhileAntitone :: (Int -> Bool) -> IntMap a -> IntMap a
takeWhileAntitone p m = fst (spanAntitone p m)

dropWhileAntitone :: (Int -> Bool) -> IntMap a -> IntMap a
dropWhileAntitone p m = snd (spanAntitone p m)

update :: (a -> Maybe a) -> Int -> IntMap a -> IntMap a
update f = updateWithKey (\_ a -> f a)
