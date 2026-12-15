{-# LANGUAGE TypeFamilies #-}
-- |
-- Module      : GHC.IsList
-- Description : Types that can be built from and turned into lists
-- License     : BSD-3-Clause
--
-- base's 'IsList'. An import of @GHC.Exts@ also imports it (the companion
-- imports of @bhc-lower@). @OverloadedLists@ literals do not go through
-- this class in bhc: they build lists.
module GHC.IsList
  ( IsList (..)
  ) where

import Data.List.NonEmpty (NonEmpty (..))

-- | A type with a list of 'Item's as its representation.
class IsList l where
  -- | The element type.
  type Item l
  -- | Build from a list.
  fromList :: [Item l] -> l
  -- | Build from a list of the given length.
  fromListN :: Int -> [Item l] -> l
  fromListN _ = fromList
  -- | The elements as a list.
  toList :: l -> [Item l]

instance IsList [a] where
  type Item [a] = a
  fromList xs = xs
  toList xs = xs

instance IsList (NonEmpty a) where
  type Item (NonEmpty a) = a
  fromList (x : xs) = x :| xs
  fromList [] = errorWithoutStackTrace "NonEmpty.fromList: empty list"
  toList (x :| xs) = x : xs
