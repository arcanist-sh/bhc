-- |
-- Module      : Data.Semigroup.Idempotent
-- Description : base's stimes helpers for idempotent semigroups
-- License     : BSD-3-Clause
--
-- An import of @Data.Semigroup@ also imports these (the companion imports
-- of @bhc-lower@).
module Data.Semigroup.Idempotent
  ( stimesIdempotent
  , stimesIdempotentMonoid
  ) where

-- | 'stimes' for an idempotent semigroup (@x <> x = x@): the value itself
-- for a positive count.
stimesIdempotent :: Integral b => b -> a -> a
stimesIdempotent n x
  | n <= 0 = error "stimesIdempotent: positive multiplier expected"
  | otherwise = x

-- | 'stimes' for an idempotent monoid: 'mempty' for zero, the value itself
-- for a positive count.
stimesIdempotentMonoid :: (Integral b, Monoid a) => b -> a -> a
stimesIdempotentMonoid n x
  | n < 0 = error "stimesIdempotentMonoid: negative multiplier"
  | n == 0 = mempty
  | otherwise = x
