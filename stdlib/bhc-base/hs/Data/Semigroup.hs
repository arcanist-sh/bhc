-- |
-- Module      : Data.Semigroup
-- Description : Semigroup newtype wrappers
-- License     : BSD-3-Clause
-- Stability   : experimental
--
-- 'Min', 'Max' and the plain 'First'/'Last' semigroups, plus the wrappers
-- shared with "Data.Monoid".
--
-- Bundled with the compiler and compiled with the program (#52).
module Data.Semigroup
  ( Semigroup(..), Monoid(..)
    -- The builtin classes' methods by name too, for `-c` importers (parsec's
    -- `Semigroup.<>`, `Semigroup.sconcat`): see Data.Monoid.
  , (<>), sconcat, stimes, mempty, mappend, mconcat
  , stimesMonoid, stimesIdempotent, stimesIdempotentMonoid
  , Sum(..), Product(..), All(..), Any(..), Dual(..), Endo(..)
  , Min(..), Max(..), First(..), Last(..)
  , Arg(..), ArgMin, ArgMax
  , WrappedMonoid(..)
  ) where

import Data.Semigroup.Internal (Sum(..), Product(..), All(..), Any(..), Dual(..), Endo(..))

-- | The smaller of two values.
newtype Min a = Min { getMin :: a } deriving (Eq, Ord, Show)

instance Ord a => Semigroup (Min a) where
  Min a <> Min b = Min (min a b)

-- | The larger of two values.
newtype Max a = Max { getMax :: a } deriving (Eq, Ord, Show)

instance Ord a => Semigroup (Max a) where
  Max a <> Max b = Max (max a b)

-- | The leftmost value.
newtype First a = First { getFirst :: a } deriving (Eq, Ord, Show)

instance Semigroup (First a) where
  a <> _ = a

-- | The rightmost value.
newtype Last a = Last { getLast :: a } deriving (Eq, Ord, Show)

instance Semigroup (Last a) where
  _ <> b = b

-- | A value with a payload, compared by the value alone ('Min'/'Max' of an
-- 'Arg' finds the payload of the least or greatest).
data Arg a b = Arg a b
  deriving (Show)

instance Eq a => Eq (Arg a b) where
  Arg a _ == Arg b _ = a == b

instance Ord a => Ord (Arg a b) where
  compare (Arg a _) (Arg b _) = compare a b

-- | The least value's 'Arg'.
type ArgMin a b = Min (Arg a b)

-- | The greatest value's 'Arg'.
type ArgMax a b = Max (Arg a b)

-- | A 'Monoid' used as a 'Semigroup' (base's adapter).
newtype WrappedMonoid m = WrapMonoid { unwrapMonoid :: m } deriving (Eq, Ord, Show)

instance Monoid m => Semigroup (WrappedMonoid m) where
  WrapMonoid a <> WrapMonoid b = WrapMonoid (a `mappend` b)

instance Monoid m => Monoid (WrappedMonoid m) where
  mempty = WrapMonoid mempty

-- | 'stimes' for a 'Monoid': @n@ copies combined, 'mempty' for zero.
stimesMonoid :: (Integral b, Monoid a) => b -> a -> a
stimesMonoid n x
  | n < 0 = error "stimesMonoid: negative multiplier"
  | otherwise = foldr mappend mempty (replicate (fromIntegral n) x)

-- | 'stimes' for an idempotent 'Semigroup': the value itself.
stimesIdempotent :: Integral b => b -> a -> a
stimesIdempotent n x
  | n <= 0 = error "stimesIdempotent: positive multiplier expected"
  | otherwise = x

-- | 'stimes' for an idempotent 'Monoid': 'mempty' for zero, else the value.
stimesIdempotentMonoid :: (Integral b, Monoid a) => b -> a -> a
stimesIdempotentMonoid n x = case compare n 0 of
  LT -> error "stimesIdempotentMonoid: negative multiplier"
  EQ -> mempty
  GT -> x
