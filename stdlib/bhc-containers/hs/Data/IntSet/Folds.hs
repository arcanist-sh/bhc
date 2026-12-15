-- |
-- Module      : Data.IntSet.Folds
-- Description : Left folds over an IntSet
-- License     : BSD-3-Clause
--
-- containers' 'foldl' and 'foldl'' for "Data.IntSet", which bhc's builtin
-- IntSet lacks. An import of @Data.IntSet@ also imports these (the
-- companion imports of @bhc-lower@).
module Data.IntSet.Folds
  ( foldl
  , foldl'
  ) where

import Data.IntSet (IntSet, toList)
import qualified Data.List as List
import Prelude hiding (foldl)

-- | The elements in ascending order, folded from the left.
--
-- ==== __Complexity__
--
-- * Time: O(n)
foldl :: (a -> Int -> a) -> a -> IntSet -> a
foldl f z s = List.foldl f z (toList s)

-- | 'foldl' with the accumulator forced at each step.
foldl' :: (a -> Int -> a) -> a -> IntSet -> a
foldl' f z s = List.foldl' f z (toList s)
