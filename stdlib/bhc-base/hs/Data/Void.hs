{-# LANGUAGE EmptyDataDecls #-}
-- |
-- Module      : Data.Void
-- Description : The uninhabited type
-- License     : BSD-3-Clause
--
-- base's 'Void': a type with no values, and 'absurd', the function out of
-- it.
module Data.Void
  ( Void
  , absurd
  , vacuous
  ) where

-- | The type with no values.
data Void

instance Eq Void where
  _ == _ = True

instance Ord Void where
  compare _ _ = EQ

instance Show Void where
  show = absurd

-- | Anything follows from a value of 'Void', which cannot exist; forcing
-- one is an error.
absurd :: Void -> a
absurd v = v `seq` error "Data.Void.absurd: a value of Void"

-- | A structure holding no values, at any element type.
vacuous :: Functor f => f Void -> f a
vacuous = fmap absurd
