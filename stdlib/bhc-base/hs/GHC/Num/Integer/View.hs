{-# LANGUAGE MagicHash #-}
-- |
-- Module      : GHC.Num.Integer.View
-- Description : ghc-bignum's Integer constructors, as conversions
-- License     : BSD-3-Clause
--
-- In ghc-bignum an 'Integer' is @IS Int#@ (fits a machine word), @IP
-- BigNat#@ (larger and positive) or @IN BigNat#@ (smaller and negative).
-- bhc's 'Integer' is its own runtime bignum, so these constructors are
-- views: bhc-lower compiles @IS n@ to 'integerFromIS#' and the pattern
-- @IS n@ to @(integerIS# -> Just n)@, and so on.
--
-- An import of @GHC.Num.Integer@ also imports these (the companion
-- imports of @bhc-lower@).
module GHC.Num.Integer.View
  ( integerFromIS#
  , integerFromIP#
  , integerFromIN#
  , integerIS#
  , integerIP#
  , integerIN#
  ) where

import GHC.Num.BigNat

-- | @IS n@.
integerFromIS# :: Int -> Integer
integerFromIS# = toInteger

-- | @IP bn@.
integerFromIP# :: BigNat# -> Integer
integerFromIP# = bigNatToInteger#

-- | @IN bn@.
integerFromIN# :: BigNat# -> Integer
integerFromIN# bn = negate (bigNatToInteger# bn)

-- | The pattern @IS n@: an integer that fits an 'Int'.
integerIS# :: Integer -> Maybe Int
integerIS# n
  | n >= toInteger (minBound :: Int) && n <= toInteger (maxBound :: Int) = Just (fromInteger n)
  | otherwise = Nothing

-- | The pattern @IP bn@: a positive integer above 'maxBound'.
integerIP# :: Integer -> Maybe BigNat#
integerIP# n
  | n > toInteger (maxBound :: Int) = Just (bigNatFromInteger# n)
  | otherwise = Nothing

-- | The pattern @IN bn@: a negative integer below 'minBound' (the
-- magnitude's limbs).
integerIN# :: Integer -> Maybe BigNat#
integerIN# n
  | n < toInteger (minBound :: Int) = Just (bigNatFromInteger# n)
  | otherwise = Nothing
