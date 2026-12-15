-- |
-- Module      : Control.Applicative.ZipList
-- Description : Control.Applicative's ZipList
-- License     : BSD-3-Clause
--
-- An import of @Control.Applicative@ also imports this (the companion
-- imports of @bhc-lower@).
module Control.Applicative.ZipList
  ( ZipList (..)
  ) where

-- | Lists whose 'Applicative' instance zips: @f '<$>' ZipList xs '<*>'
-- ZipList ys@ is @ZipList (zipWith f xs ys)@.
newtype ZipList a = ZipList {getZipList :: [a]}

instance Show a => Show (ZipList a) where
  showsPrec d (ZipList xs) =
    showParen (d >= 11) (showString "ZipList {getZipList = " . shows xs . showString "}")

instance Eq a => Eq (ZipList a) where
  ZipList xs == ZipList ys = xs == ys

instance Ord a => Ord (ZipList a) where
  compare (ZipList xs) (ZipList ys) = compare xs ys

instance Functor ZipList where
  fmap f (ZipList xs) = ZipList (map f xs)

-- | 'pure' is the infinite list of its value, so that it zips with any
-- other list (the 'Applicative' identity law).
instance Applicative ZipList where
  pure x = ZipList (repeat x)
  ZipList fs <*> ZipList xs = ZipList (zipWith id fs xs)

instance Foldable ZipList where
  foldr f z (ZipList xs) = foldr f z xs

instance Traversable ZipList where
  traverse f (ZipList xs) = fmap ZipList (traverse f xs)
