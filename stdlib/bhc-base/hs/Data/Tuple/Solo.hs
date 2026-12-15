{-# LANGUAGE PatternSynonyms #-}
-- |
-- Module      : Data.Tuple.Solo
-- Description : The one-element tuple
-- License     : BSD-3-Clause
--
-- base's 'Solo' (GHC 9.6 and later: the constructor 'MkSolo', with 'Solo'
-- as a pattern synonym for it). An import of @Data.Tuple@ also imports
-- these (the companion imports of @bhc-lower@).
module Data.Tuple.Solo
  ( Solo (MkSolo, Solo)
  , getSolo
  ) where

-- | A tuple of one element.
data Solo a = MkSolo a

-- | 'MkSolo' by its older name.
pattern Solo :: a -> Solo a
pattern Solo x = MkSolo x

-- | The element.
getSolo :: Solo a -> a
getSolo (MkSolo x) = x

instance Eq a => Eq (Solo a) where
  MkSolo x == MkSolo y = x == y

instance Ord a => Ord (Solo a) where
  compare (MkSolo x) (MkSolo y) = compare x y

instance Show a => Show (Solo a) where
  showsPrec d (MkSolo x) = showParen (d > 10) (showString "MkSolo " . showsPrec 11 x)

instance Functor Solo where
  fmap f (MkSolo x) = MkSolo (f x)
