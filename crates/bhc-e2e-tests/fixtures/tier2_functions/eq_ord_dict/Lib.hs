module Lib (member', maxOf, sortPair, cmpLists, GEq (..), Wrap (..), insertSorted) where

member' :: Eq a => a -> [a] -> Bool
member' _ [] = False
member' x (y : ys) = x == y || member' x ys

maxOf :: Ord a => a -> [a] -> a
maxOf = foldr max

sortPair :: Ord a => (a, a) -> (a, a)
sortPair (a, b) = if a <= b then (a, b) else (b, a)

cmpLists :: Ord a => [Maybe a] -> [Maybe a] -> Ordering
cmpLists xs ys = compare xs ys

insertSorted :: Ord a => a -> [a] -> [a]
insertSorted x [] = [x]
insertSorted x (y : ys)
  | x <= y = x : y : ys
  | otherwise = y : insertSorted x ys

class GEq f where
  geq :: f -> f -> Bool

newtype Wrap c = Wrap c

instance Eq c => GEq (Wrap c) where
  geq (Wrap a) (Wrap b) = a == b
