-- |
-- Module      : Data.Map.More
-- Description : The functions of Data.Map the builtin table lacks
-- License     : BSD-3-Clause
--
-- Written over the builtin operations. An import of "Data.Map" or
-- "Data.Map.Strict" that uses one of these names brings this module in.
module Data.Map.More
  ( (!?), alterF, argSet, compose, deleteFindMax, deleteFindMin
  , differenceWithKey, disjoint, foldl', foldrWithKey', fromArgSet
  , fromAscList, fromAscListWith, fromAscListWithKey, fromDescList
  , fromDescListWith, fromDescListWithKey, fromDistinctDescList
  , intersectionWithKey, isProperSubmapOf, isProperSubmapOfBy, isSubmapOfBy
  , mapAccumRWithKey, mapEitherWithKey, mapKeysMonotonic, mapMaybe
  , mapMaybeWithKey, mergeWithKey, splitRoot, traverseMaybeWithKey
  , traverseWithKey, updateAt, updateMax, updateMaxWithKey, updateMin
  , updateMinWithKey, updateWithKey, valid
  ) where

import qualified Data.Foldable as Foldable
import Data.Map (Map)
import qualified Data.Map as Map
import Data.Semigroup (Arg (..))
import Data.Set (Set)
import qualified Data.Set as Set
import qualified Data.Traversable as Traversable

infixl 9 !?

-- | The value at a key, if any.
(!?) :: Ord k => Map k a -> k -> Maybe a
m !? k = Map.lookup k m

-- | Change, insert or delete the value at a key, in a functor.
alterF :: (Ord k, Functor f) => (Maybe a -> f (Maybe a)) -> k -> Map k a -> f (Map k a)
alterF f k m = fmap store (f (Map.lookup k m))
  where
    store Nothing = Map.delete k m
    store (Just v) = Map.insert k v m

-- | The keys, each with its value.
argSet :: Map k a -> Set (Arg k a)
argSet m = Set.fromDistinctAscList [Arg k a | (k, a) <- Map.toAscList m]

-- | The map of a set of keys with values.
fromArgSet :: Set (Arg k a) -> Map k a
fromArgSet s = Map.fromDistinctAscList [(k, a) | Arg k a <- Set.toAscList s]

-- | @compose bc ab@ looks each value of @ab@ up in @bc@.
compose :: Ord b => Map b c -> Map a b -> Map a c
compose bc = mapMaybe (\b -> Map.lookup b bc)

-- | The least binding, and the map without it.
deleteFindMin :: Map k a -> ((k, a), Map k a)
deleteFindMin m = case Map.minViewWithKey m of
  Just r -> r
  Nothing ->
    (error "Map.deleteFindMin: can not return the minimal element of an empty map", Map.empty)

-- | The greatest binding, and the map without it.
deleteFindMax :: Map k a -> ((k, a), Map k a)
deleteFindMax m = case Map.maxViewWithKey m of
  Just r -> r
  Nothing ->
    (error "Map.deleteFindMax: can not return the maximal element of an empty map", Map.empty)

-- | The first map's bindings, those also in the second changed or dropped.
differenceWithKey :: Ord k => (k -> a -> b -> Maybe a) -> Map k a -> Map k b -> Map k a
differenceWithKey f a b = mapMaybeWithKey keep a
  where
    keep k x = case Map.lookup k b of
      Nothing -> Just x
      Just y -> f k x y

-- | Whether no key is in both maps.
disjoint :: Ord k => Map k a -> Map k b -> Bool
disjoint a b = all (\k -> not (Map.member k b)) (Map.keys a)

-- | A strict left fold of the values.
foldl' :: (a -> b -> a) -> a -> Map k b -> a
foldl' f z m = Foldable.foldl' f z (Map.elems m)

-- | A strict right fold of the bindings.
foldrWithKey' :: (k -> a -> b -> b) -> b -> Map k a -> b
foldrWithKey' f z m = Foldable.foldl' (\b (k, a) -> f k a b) z (Map.toDescList m)

-- | A map from a list in ascending order of keys.
fromAscList :: Eq k => [(k, a)] -> Map k a
fromAscList = fromAscListWithKey (\_ x _ -> x)

fromAscListWith :: Eq k => (a -> a -> a) -> [(k, a)] -> Map k a
fromAscListWith f = fromAscListWithKey (\_ x y -> f x y)

fromAscListWithKey :: Eq k => (k -> a -> a -> a) -> [(k, a)] -> Map k a
fromAscListWithKey f xs = Map.fromDistinctAscList (combineEq f xs)

-- | A map from a list in descending order of keys.
fromDescList :: Eq k => [(k, a)] -> Map k a
fromDescList = fromDescListWithKey (\_ x _ -> x)

fromDescListWith :: Eq k => (a -> a -> a) -> [(k, a)] -> Map k a
fromDescListWith f = fromDescListWithKey (\_ x y -> f x y)

fromDescListWithKey :: Eq k => (k -> a -> a -> a) -> [(k, a)] -> Map k a
fromDescListWithKey f xs = fromDistinctDescList (combineEq f xs)

fromDistinctDescList :: [(k, a)] -> Map k a
fromDistinctDescList xs = Map.fromDistinctAscList (reverse xs)

-- Adjacent bindings of one key combined, the later value first.
combineEq :: Eq k => (k -> a -> a -> a) -> [(k, a)] -> [(k, a)]
combineEq f ((k1, a) : (k2, b) : rest)
  | k1 == k2 = combineEq f ((k1, f k1 b a) : rest)
  | otherwise = (k1, a) : combineEq f ((k2, b) : rest)
combineEq _ xs = xs

-- | The keys in both maps, with their values combined.
intersectionWithKey :: Ord k => (k -> a -> b -> c) -> Map k a -> Map k b -> Map k c
intersectionWithKey f a b = mapMaybeWithKey pick a
  where
    pick k x = fmap (f k x) (Map.lookup k b)

isSubmapOfBy :: Ord k => (a -> b -> Bool) -> Map k a -> Map k b -> Bool
isSubmapOfBy f a b = all included (Map.toAscList a)
  where
    included (k, x) = maybe False (f x) (Map.lookup k b)

isProperSubmapOf :: (Ord k, Eq a) => Map k a -> Map k a -> Bool
isProperSubmapOf = isProperSubmapOfBy (==)

isProperSubmapOfBy :: Ord k => (a -> b -> Bool) -> Map k a -> Map k b -> Bool
isProperSubmapOfBy f a b = Map.size a < Map.size b && isSubmapOfBy f a b

-- | An accumulator threaded through the bindings from the greatest key.
mapAccumRWithKey :: (a -> k -> b -> (a, c)) -> a -> Map k b -> (a, Map k c)
mapAccumRWithKey f z m = go z [] (Map.toDescList m)
  where
    go acc done [] = (acc, Map.fromDistinctAscList done)
    go acc done ((k, b) : rest) = case f acc k b of
      (acc', c) -> go acc' ((k, c) : done) rest

mapEitherWithKey :: (k -> a -> Either b c) -> Map k a -> (Map k b, Map k c)
mapEitherWithKey f m =
  ( Map.fromDistinctAscList [(k, b) | (k, Left b) <- both]
  , Map.fromDistinctAscList [(k, c) | (k, Right c) <- both]
  )
  where
    both = [(k, f k a) | (k, a) <- Map.toAscList m]

-- | Change the keys by a function that keeps their order.
mapKeysMonotonic :: (k1 -> k2) -> Map k1 a -> Map k2 a
mapKeysMonotonic f m = Map.fromDistinctAscList [(f k, a) | (k, a) <- Map.toAscList m]

mapMaybe :: (a -> Maybe b) -> Map k a -> Map k b
mapMaybe f = mapMaybeWithKey (\_ a -> f a)

mapMaybeWithKey :: (k -> a -> Maybe b) -> Map k a -> Map k b
mapMaybeWithKey f m = Map.fromDistinctAscList (go (Map.toAscList m))
  where
    go [] = []
    go ((k, a) : rest) = case f k a of
      Nothing -> go rest
      Just b -> (k, b) : go rest

-- | Combine two maps: the keys of both, of the first only, of the second only.
mergeWithKey
  :: Ord k
  => (k -> a -> b -> Maybe c)
  -> (Map k a -> Map k c)
  -> (Map k b -> Map k c)
  -> Map k a
  -> Map k b
  -> Map k c
mergeWithKey both onlyA onlyB a b =
  Map.unions
    [ mapMaybeWithKey pick a
    , onlyA (Map.filterWithKey (\k _ -> not (Map.member k b)) a)
    , onlyB (Map.filterWithKey (\k _ -> not (Map.member k a)) b)
    ]
  where
    pick k x = Map.lookup k b >>= both k x

-- | Pieces of the map in ascending order, for splitting work.
splitRoot :: Map k a -> [Map k a]
splitRoot m = case Map.toAscList m of
  [] -> []
  xs -> case splitAt (length xs `div` 2) xs of
    (below, above) ->
      [ Map.fromDistinctAscList below
      , Map.fromDistinctAscList (take 1 above)
      , Map.fromDistinctAscList (drop 1 above)
      ]

traverseWithKey :: Applicative t => (k -> a -> t b) -> Map k a -> t (Map k b)
traverseWithKey f m =
  fmap Map.fromDistinctAscList (Traversable.traverse step (Map.toAscList m))
  where
    step (k, a) = fmap (\b -> (k, b)) (f k a)

traverseMaybeWithKey :: Applicative f => (k -> a -> f (Maybe b)) -> Map k a -> f (Map k b)
traverseMaybeWithKey f m = fmap (mapMaybe id) (traverseWithKey f m)

-- | Change or delete the binding at an index.
updateAt :: (k -> a -> Maybe a) -> Int -> Map k a -> Map k a
updateAt f i m
  | i < 0 || i >= Map.size m = error "Map.updateAt: index out of range"
  | otherwise = case splitAt i (Map.toAscList m) of
      (before, (k, a) : after) -> Map.fromDistinctAscList (before ++ kept k (f k a) ++ after)
      _ -> m

kept :: k -> Maybe a -> [(k, a)]
kept _ Nothing = []
kept k (Just a) = [(k, a)]

updateMin :: (a -> Maybe a) -> Map k a -> Map k a
updateMin f = updateMinWithKey (\_ a -> f a)

updateMinWithKey :: (k -> a -> Maybe a) -> Map k a -> Map k a
updateMinWithKey f m = case Map.toAscList m of
  [] -> m
  (k, a) : rest -> Map.fromDistinctAscList (kept k (f k a) ++ rest)

updateMax :: (a -> Maybe a) -> Map k a -> Map k a
updateMax f = updateMaxWithKey (\_ a -> f a)

updateMaxWithKey :: (k -> a -> Maybe a) -> Map k a -> Map k a
updateMaxWithKey f m = case Map.toDescList m of
  [] -> m
  (k, a) : rest -> fromDistinctDescList (kept k (f k a) ++ rest)

updateWithKey :: Ord k => (k -> a -> Maybe a) -> k -> Map k a -> Map k a
updateWithKey f k m = case Map.lookup k m of
  Nothing -> m
  Just a -> case f k a of
    Nothing -> Map.delete k m
    Just b -> Map.insert k b m

-- | Whether the keys are in ascending order.
valid :: Ord k => Map k a -> Bool
valid m = ascending (Map.keys m)
  where
    ascending (a : b : rest) = a < b && ascending (b : rest)
    ascending _ = True
