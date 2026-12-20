-- |
-- Module      : Data.List.NonEmpty
-- Description : Lists with at least one element
-- License     : BSD-3-Clause
--
-- base's 'NonEmpty' with its instances and functions. Meant to be imported
-- qualified: most names clash with the "Prelude"'s.
module Data.List.NonEmpty
  ( -- * The type
    NonEmpty (..)
    -- * Transformations
  , map
  , intersperse
  , scanl
  , scanr
  , scanl1
  , scanr1
  , transpose
  , sortBy
  , sortWith
    -- * Basic functions
  , length
  , compareLength
  , head
  , tail
  , last
  , init
  , singleton
  , (<|)
  , cons
  , uncons
  , unfoldr
  , sort
  , reverse
  , inits
  , inits1
  , tails
  , tails1
  , append
  , appendList
  , prependList
    -- * Building streams
  , iterate
  , repeat
  , cycle
  , unfold
  , insert
  , some1
    -- * Sublists
  , take
  , drop
  , splitAt
  , takeWhile
  , dropWhile
  , span
  , break
  , filter
  , partition
  , group
  , groupBy
  , groupWith
  , groupAllWith
  , group1
  , groupBy1
  , groupWith1
  , groupAllWith1
  , isPrefixOf
  , nub
  , nubBy
    -- * Indexing and zipping
  , (!!)
  , zip
  , zipWith
  , unzip
    -- * Conversions
  , fromList
  , toList
  , nonEmpty
  , xor
  ) where

import Control.Applicative (Alternative (..))
import qualified Data.Foldable as Foldable
import qualified Data.List as List
import Data.Ord (comparing)
import Prelude hiding
  ( break
  , cycle
  , drop
  , dropWhile
  , filter
  , head
  , init
  , iterate
  , last
  , length
  , map
  , repeat
  , reverse
  , scanl
  , scanl1
  , scanr
  , scanr1
  , span
  , splitAt
  , tail
  , take
  , takeWhile
  , unzip
  , zip
  , zipWith
  , (!!)
  )

infixr 5 :|
infixr 5 <|
infixl 9 !!

-- | A list with at least one element.
data NonEmpty a = a :| [a]
  deriving (Eq, Ord, Show, Read)

instance Functor NonEmpty where
  fmap f (a :| as) = f a :| List.map f as

instance Applicative NonEmpty where
  pure a = a :| []
  fs <*> xs = fs >>= \f -> fmap f xs

instance Monad NonEmpty where
  (a :| as) >>= f = case f a of
    b :| bs -> b :| (bs ++ List.concatMap (\x -> toList (f x)) as)

instance Foldable NonEmpty where
  foldr f z (a :| as) = f a (List.foldr f z as)
  foldMap f (a :| as) = f a `mappend` Foldable.foldMap f as
  length (_ :| as) = 1 + List.length as
  toList (a :| as) = a : as

instance Traversable NonEmpty where
  traverse f (a :| as) = liftA2 (:|) (f a) (traverse f as)

instance Semigroup (NonEmpty a) where
  (a :| as) <> bs = a :| (as ++ toList bs)

-- | Apply a list function that keeps at least one element.
lift :: ([a] -> [b]) -> NonEmpty a -> NonEmpty b
lift f xs = fromList (f (toList xs))

length :: NonEmpty a -> Int
length (_ :| xs) = 1 + List.length xs

compareLength :: NonEmpty a -> Int -> Ordering
compareLength xs n
  | n < 1 = GT
  | otherwise = case List.drop (n - 1) (toList xs) of
      [] -> LT
      [_] -> EQ
      _ -> GT

-- | Exclusive or of all the elements.
xor :: NonEmpty Bool -> Bool
xor (x :| xs) = List.foldr (/=) x xs

-- | Build from a seed, stopping at 'Nothing'.
unfold :: (a -> (b, Maybe a)) -> a -> NonEmpty b
unfold f a = case f a of
  (b, Nothing) -> b :| []
  (b, Just c) -> b <| unfold f c

unfoldr :: (a -> (b, Maybe a)) -> a -> NonEmpty b
unfoldr f a = case f a of
  (b, mc) -> b :| go mc
 where
  go Nothing = []
  go (Just c) = case f c of
    (d, me) -> d : go me

-- | The list as a 'NonEmpty', if it has an element.
nonEmpty :: [a] -> Maybe (NonEmpty a)
nonEmpty [] = Nothing
nonEmpty (a : as) = Just (a :| as)

uncons :: NonEmpty a -> (a, Maybe (NonEmpty a))
uncons (a :| as) = (a, nonEmpty as)

head :: NonEmpty a -> a
head (a :| _) = a

tail :: NonEmpty a -> [a]
tail (_ :| as) = as

last :: NonEmpty a -> a
last (a :| as) = List.last (a : as)

init :: NonEmpty a -> [a]
init (a :| as) = List.init (a : as)

singleton :: a -> NonEmpty a
singleton a = a :| []

(<|) :: a -> NonEmpty a -> NonEmpty a
a <| (b :| bs) = a :| (b : bs)

cons :: a -> NonEmpty a -> NonEmpty a
cons a bs = a <| bs

sort :: Ord a => NonEmpty a -> NonEmpty a
sort xs = lift List.sort xs

-- | The list as a 'NonEmpty'; an error for @[]@.
fromList :: [a] -> NonEmpty a
fromList (a : as) = a :| as
fromList [] = errorWithoutStackTrace "NonEmpty.fromList: empty list"

toList :: NonEmpty a -> [a]
toList (a :| as) = a : as

map :: (a -> b) -> NonEmpty a -> NonEmpty b
map f (a :| as) = f a :| List.map f as

inits :: Foldable f => f a -> NonEmpty [a]
inits xs = fromList (List.inits (Foldable.toList xs))

inits1 :: NonEmpty a -> NonEmpty (NonEmpty a)
inits1 xs = fromList (List.map fromList (List.drop 1 (List.inits (toList xs))))

tails :: Foldable f => f a -> NonEmpty [a]
tails xs = fromList (List.tails (Foldable.toList xs))

tails1 :: NonEmpty a -> NonEmpty (NonEmpty a)
tails1 xs = fromList (List.map fromList (List.init (List.tails (toList xs))))

-- | Insert before the first element that is not smaller.
insert :: (Foldable f, Ord a) => a -> f a -> NonEmpty a
insert a xs = fromList (List.insert a (Foldable.toList xs))

-- | One or more results of an action.
some1 :: Alternative f => f a -> f (NonEmpty a)
some1 x = liftA2 (:|) x (many x)

scanl :: Foldable f => (b -> a -> b) -> b -> f a -> NonEmpty b
scanl f z xs = fromList (List.scanl f z (Foldable.toList xs))

scanr :: Foldable f => (a -> b -> b) -> b -> f a -> NonEmpty b
scanr f z xs = fromList (List.scanr f z (Foldable.toList xs))

scanl1 :: (a -> a -> a) -> NonEmpty a -> NonEmpty a
scanl1 f (a :| as) = fromList (List.scanl f a as)

scanr1 :: (a -> a -> a) -> NonEmpty a -> NonEmpty a
scanr1 f (a :| as) = fromList (List.scanr1 f (a : as))

intersperse :: a -> NonEmpty a -> NonEmpty a
intersperse sep (b :| bs) = b :| go bs
 where
  go [] = []
  go (x : xs) = sep : x : go xs

iterate :: (a -> a) -> a -> NonEmpty a
iterate f a = a :| List.iterate f (f a)

cycle :: NonEmpty a -> NonEmpty a
cycle xs = fromList (List.cycle (toList xs))

reverse :: NonEmpty a -> NonEmpty a
reverse xs = lift List.reverse xs

repeat :: a -> NonEmpty a
repeat a = a :| List.repeat a

take :: Int -> NonEmpty a -> [a]
take n xs = List.take n (toList xs)

drop :: Int -> NonEmpty a -> [a]
drop n xs = List.drop n (toList xs)

splitAt :: Int -> NonEmpty a -> ([a], [a])
splitAt n xs = List.splitAt n (toList xs)

takeWhile :: (a -> Bool) -> NonEmpty a -> [a]
takeWhile p xs = List.takeWhile p (toList xs)

dropWhile :: (a -> Bool) -> NonEmpty a -> [a]
dropWhile p xs = List.dropWhile p (toList xs)

span :: (a -> Bool) -> NonEmpty a -> ([a], [a])
span p xs = List.span p (toList xs)

break :: (a -> Bool) -> NonEmpty a -> ([a], [a])
break p xs = span (\x -> not (p x)) xs

filter :: (a -> Bool) -> NonEmpty a -> [a]
filter p xs = List.filter p (toList xs)

partition :: (a -> Bool) -> NonEmpty a -> ([a], [a])
partition p xs = List.partition p (toList xs)

group :: (Foldable f, Eq a) => f a -> [NonEmpty a]
group xs = groupBy (==) xs

groupBy :: Foldable f => (a -> a -> Bool) -> f a -> [NonEmpty a]
groupBy eq xs = go (Foldable.toList xs)
 where
  go [] = []
  go (y : ys) = case List.span (eq y) ys of
    (same, rest) -> (y :| same) : go rest

groupWith :: Eq b => (a -> b) -> [a] -> [NonEmpty a]
groupWith f xs = groupBy (\x y -> f x == f y) xs

groupAllWith :: Ord b => (a -> b) -> [a] -> [NonEmpty a]
groupAllWith f xs = groupWith f (List.sortBy (comparing f) xs)

group1 :: Eq a => NonEmpty a -> NonEmpty (NonEmpty a)
group1 xs = groupBy1 (==) xs

groupBy1 :: (a -> a -> Bool) -> NonEmpty a -> NonEmpty (NonEmpty a)
groupBy1 eq (x :| xs) = case List.span (eq x) xs of
  (same, rest) -> (x :| same) :| groupBy eq rest

groupWith1 :: Eq b => (a -> b) -> NonEmpty a -> NonEmpty (NonEmpty a)
groupWith1 f xs = groupBy1 (\x y -> f x == f y) xs

groupAllWith1 :: Ord b => (a -> b) -> NonEmpty a -> NonEmpty (NonEmpty a)
groupAllWith1 f xs = groupWith1 f (sortWith f xs)

isPrefixOf :: Eq a => [a] -> NonEmpty a -> Bool
isPrefixOf xs ys = List.isPrefixOf xs (toList ys)

(!!) :: NonEmpty a -> Int -> a
(x :| xs) !! n
  | n == 0 = x
  | n > 0 = xs List.!! (n - 1)
  | otherwise = errorWithoutStackTrace "NonEmpty.!! negative index"

zip :: NonEmpty a -> NonEmpty b -> NonEmpty (a, b)
zip (x :| xs) (y :| ys) = (x, y) :| List.zip xs ys

zipWith :: (a -> b -> c) -> NonEmpty a -> NonEmpty b -> NonEmpty c
zipWith f (x :| xs) (y :| ys) = f x y :| List.zipWith f xs ys

unzip :: Functor f => f (a, b) -> (f a, f b)
unzip xs = (fmap fst xs, fmap snd xs)

nub :: Eq a => NonEmpty a -> NonEmpty a
nub xs = nubBy (==) xs

nubBy :: (a -> a -> Bool) -> NonEmpty a -> NonEmpty a
nubBy eq (a :| as) = a :| List.nubBy eq (List.filter (\b -> not (eq a b)) as)

transpose :: NonEmpty (NonEmpty a) -> NonEmpty (NonEmpty a)
transpose xss = fromList (List.map fromList (List.transpose (List.map toList (toList xss))))

sortBy :: (a -> a -> Ordering) -> NonEmpty a -> NonEmpty a
sortBy f xs = lift (List.sortBy f) xs

sortWith :: Ord b => (a -> b) -> NonEmpty a -> NonEmpty a
sortWith f xs = sortBy (comparing f) xs

append :: NonEmpty a -> NonEmpty a -> NonEmpty a
append xs ys = xs <> ys

appendList :: NonEmpty a -> [a] -> NonEmpty a
appendList (x :| xs) ys = x :| (xs ++ ys)

prependList :: [a] -> NonEmpty a -> NonEmpty a
prependList ls ne = case ls of
  [] -> ne
  x : xs -> x :| (xs ++ toList ne)
