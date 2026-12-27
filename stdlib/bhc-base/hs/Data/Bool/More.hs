-- |
-- Module      : Data.Bool.More
-- Description : The functions of Data.Bool the builtin table lacks
-- License     : BSD-3-Clause
--
-- An import of "Data.Bool" that uses one of these names brings this module
-- in.
module Data.Bool.More
  ( bool
  ) where

-- | Case analysis: @bool f t b@ is @f@ when @b@ is 'False' and @t@ when it
-- is 'True'.
--
-- >>> bool "no" "yes" True
-- "yes"
bool :: a -> a -> Bool -> a
bool f _ False = f
bool _ t True = t
