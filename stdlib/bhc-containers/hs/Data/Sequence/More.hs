-- |
-- Module      : Data.Sequence.More
-- Description : The functions of Data.Sequence the builtin table lacks
-- License     : BSD-3-Clause
--
-- Written over the builtin operations. An import of "Data.Sequence" that uses
-- one of these names brings this module in.
module Data.Sequence.More
  ( (!?), adjust, adjust', splitAt, chunksOf, cycleTaking, foldlWithIndex
  , foldrWithIndex, foldMapWithIndex, mapWithIndex, traverseWithIndex
  , fromFunction, iterateN, unfoldr, unfoldl, replicateA, replicateM
  , elemIndexL, elemIndexR, elemIndicesL, elemIndicesR, findIndexL, findIndexR
  , findIndicesL, findIndicesR, spanl, spanr, breakl, breakr, takeWhileL
  , takeWhileR, partition, inits, tails, intersperse, scanl, scanl1, scanr
  , scanr1, sort, sortBy, sortOn, unstableSort, unstableSortBy, unstableSortOn
  , zip, zipWith, zip3, zipWith3, zip4, zipWith4, unzip, unzipWith
  ) where

import Prelude hiding
  ( splitAt, scanl, scanl1, scanr, scanr1, zip, zipWith, zip3, zipWith3, unzip
  )
import Data.Foldable (toList)
import qualified Data.List
import Data.Sequence (Seq)
import qualified Data.Sequence as Seq
import qualified Prelude

infixl 9 !?

(!?) :: Seq a -> Int -> Maybe a
s !? i = Seq.lookup i s

adjust :: (a -> a) -> Int -> Seq a -> Seq a
adjust f i s = case Seq.lookup i s of
  Nothing -> s
  Just a -> Seq.update i (f a) s

-- | 'adjust', with the new element evaluated.
adjust' :: (a -> a) -> Int -> Seq a -> Seq a
adjust' f i s = case Seq.lookup i s of
  Nothing -> s
  Just a -> let b = f a in b `seq` Seq.update i b s

splitAt :: Int -> Seq a -> (Seq a, Seq a)
splitAt i s = (Seq.take i s, Seq.drop i s)

chunksOf :: Int -> Seq a -> Seq (Seq a)
chunksOf n s
  | n > 0 = Seq.fromList (go s)
  | Seq.null s = Seq.empty
  | otherwise =
      error
        "chunksOf: A non-empty sequence can only be broken up into positively-sized chunks."
  where
    go rest
      | Seq.null rest = []
      | otherwise = Seq.take n rest : go (Seq.drop n rest)

-- | The sequence repeated until it has so many elements.
cycleTaking :: Int -> Seq a -> Seq a
cycleTaking n s
  | n <= 0 = Seq.empty
  | Seq.null s = error "cycleTaking cannot take a positive number of elements from an empty cycle."
  | otherwise = Seq.fromList (Prelude.take n (cycle (toList s)))

foldlWithIndex :: (b -> Int -> a -> b) -> b -> Seq a -> b
foldlWithIndex f z s = Data.List.foldl (\b (i, a) -> f b i a) z (indexed s)

foldrWithIndex :: (Int -> a -> b -> b) -> b -> Seq a -> b
foldrWithIndex f z s = Prelude.foldr (\(i, a) b -> f i a b) z (indexed s)

foldMapWithIndex :: Monoid m => (Int -> a -> m) -> Seq a -> m
foldMapWithIndex f s = mconcat [f i a | (i, a) <- indexed s]

mapWithIndex :: (Int -> a -> b) -> Seq a -> Seq b
mapWithIndex f s = Seq.fromList [f i a | (i, a) <- indexed s]

traverseWithIndex :: Applicative f => (Int -> a -> f b) -> Seq a -> f (Seq b)
traverseWithIndex f s = fmap Seq.fromList (traverse (\(i, a) -> f i a) (indexed s))

indexed :: Seq a -> [(Int, a)]
indexed s = Prelude.zip [0 ..] (toList s)

fromFunction :: Int -> (Int -> a) -> Seq a
fromFunction n f
  | n < 0 = error "Data.Sequence.fromFunction called with negative len"
  | otherwise = Seq.fromList [f i | i <- [0 .. n - 1]]

iterateN :: Int -> (a -> a) -> a -> Seq a
iterateN n f a = Seq.fromList (Prelude.take n (iterate f a))

unfoldr :: (b -> Maybe (a, b)) -> b -> Seq a
unfoldr f b = Seq.fromList (Data.List.unfoldr f b)

unfoldl :: (b -> Maybe (b, a)) -> b -> Seq a
unfoldl f = go []
  where
    go done b = case f b of
      Nothing -> Seq.fromList done
      Just (b', a) -> go (a : done) b'

replicateA :: Applicative f => Int -> f a -> f (Seq a)
replicateA n x = fmap Seq.fromList (sequenceA (Prelude.replicate n x))

replicateM :: Applicative m => Int -> m a -> m (Seq a)
replicateM = replicateA

elemIndexL :: Eq a => a -> Seq a -> Maybe Int
elemIndexL a = findIndexL (== a)

elemIndexR :: Eq a => a -> Seq a -> Maybe Int
elemIndexR a = findIndexR (== a)

elemIndicesL :: Eq a => a -> Seq a -> [Int]
elemIndicesL a = findIndicesL (== a)

elemIndicesR :: Eq a => a -> Seq a -> [Int]
elemIndicesR a = findIndicesR (== a)

findIndexL :: (a -> Bool) -> Seq a -> Maybe Int
findIndexL p s = first (findIndicesL p s)

findIndexR :: (a -> Bool) -> Seq a -> Maybe Int
findIndexR p s = first (findIndicesR p s)

first :: [a] -> Maybe a
first [] = Nothing
first (a : _) = Just a

findIndicesL :: (a -> Bool) -> Seq a -> [Int]
findIndicesL p s = [i | (i, a) <- indexed s, p a]

findIndicesR :: (a -> Bool) -> Seq a -> [Int]
findIndicesR p s = Prelude.reverse (findIndicesL p s)

-- | The longest prefix that satisfies a predicate, and the rest.
spanl :: (a -> Bool) -> Seq a -> (Seq a, Seq a)
spanl p = breakl (not . p)

-- | The longest suffix that satisfies a predicate, and the rest.
spanr :: (a -> Bool) -> Seq a -> (Seq a, Seq a)
spanr p = breakr (not . p)

breakl :: (a -> Bool) -> Seq a -> (Seq a, Seq a)
breakl p s = case findIndexL p s of
  Nothing -> (s, Seq.empty)
  Just i -> splitAt i s

breakr :: (a -> Bool) -> Seq a -> (Seq a, Seq a)
breakr p s = case findIndexR p s of
  Nothing -> (s, Seq.empty)
  Just i -> (Seq.drop (i + 1) s, Seq.take (i + 1) s)

takeWhileL :: (a -> Bool) -> Seq a -> Seq a
takeWhileL p s = fst (spanl p s)

takeWhileR :: (a -> Bool) -> Seq a -> Seq a
takeWhileR p s = Seq.reverse (fst (spanr p s))

partition :: (a -> Bool) -> Seq a -> (Seq a, Seq a)
partition p s = (Seq.filter p s, Seq.filter (not . p) s)

inits :: Seq a -> Seq (Seq a)
inits s = Seq.fromList [Seq.take n s | n <- [0 .. Seq.length s]]

tails :: Seq a -> Seq (Seq a)
tails s = Seq.fromList [Seq.drop n s | n <- [0 .. Seq.length s]]

intersperse :: a -> Seq a -> Seq a
intersperse a = viaList (Data.List.intersperse a)

scanl :: (b -> a -> b) -> b -> Seq a -> Seq b
scanl f z = viaList (Prelude.scanl f z)

scanl1 :: (a -> a -> a) -> Seq a -> Seq a
scanl1 f = viaList (Prelude.scanl1 f)

scanr :: (a -> b -> b) -> b -> Seq a -> Seq b
scanr f z = viaList (Prelude.scanr f z)

scanr1 :: (a -> a -> a) -> Seq a -> Seq a
scanr1 f = viaList (Prelude.scanr1 f)

viaList :: ([a] -> [b]) -> Seq a -> Seq b
viaList f s = Seq.fromList (f (toList s))

sort :: Ord a => Seq a -> Seq a
sort = viaList Data.List.sort

sortBy :: (a -> a -> Ordering) -> Seq a -> Seq a
sortBy f = viaList (Data.List.sortBy f)

sortOn :: Ord b => (a -> b) -> Seq a -> Seq a
sortOn f = viaList (Data.List.sortOn f)

unstableSort :: Ord a => Seq a -> Seq a
unstableSort = sort

unstableSortBy :: (a -> a -> Ordering) -> Seq a -> Seq a
unstableSortBy = sortBy

unstableSortOn :: Ord b => (a -> b) -> Seq a -> Seq a
unstableSortOn = sortOn

zip :: Seq a -> Seq b -> Seq (a, b)
zip = zipWith (,)

zipWith :: (a -> b -> c) -> Seq a -> Seq b -> Seq c
zipWith f a b = Seq.fromList (Prelude.zipWith f (toList a) (toList b))

zip3 :: Seq a -> Seq b -> Seq c -> Seq (a, b, c)
zip3 = zipWith3 (,,)

zipWith3 :: (a -> b -> c -> d) -> Seq a -> Seq b -> Seq c -> Seq d
zipWith3 f a b c = Seq.fromList (Prelude.zipWith3 f (toList a) (toList b) (toList c))

zip4 :: Seq a -> Seq b -> Seq c -> Seq d -> Seq (a, b, c, d)
zip4 = zipWith4 (,,,)

zipWith4 :: (a -> b -> c -> d -> e) -> Seq a -> Seq b -> Seq c -> Seq d -> Seq e
zipWith4 f a b c d = zipWith ($) (zipWith3 f a b c) d

unzip :: Seq (a, b) -> (Seq a, Seq b)
unzip = unzipWith id

unzipWith :: (a -> (b, c)) -> Seq a -> (Seq b, Seq c)
unzipWith f s = (Seq.fromList (map fst pairs), Seq.fromList (map snd pairs))
  where
    pairs = map f (toList s)
