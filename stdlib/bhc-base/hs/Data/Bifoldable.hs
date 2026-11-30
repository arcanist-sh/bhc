-- |
-- Module      : Data.Bifoldable
-- Description : Folds over binary type constructors
-- License     : BSD-3-Clause
--
-- base's 'Bifoldable': a structure with two kinds of element, folded with
-- one function for each. An instance defines 'bifoldMap' or 'bifoldr'.
module Data.Bifoldable
  ( Bifoldable (..)
  , bifoldr'
  , bifoldl'
  , bitraverse_
  , bifor_
  , bisequence_
  , biconcat
  , biconcatMap
  , biList
  , binull
  , bilength
  , bielem
  , biany
  , biall
  , bisum
  , biproduct
  , bifind
  ) where

import Data.Monoid (Endo (..))

-- | Structures with two kinds of element that can be folded.
--
-- ==== __Laws__
--
-- @
-- bifoldMap f g = bifoldr (mappend . f) (mappend . g) mempty
-- bifoldr f g z t = appEndo (bifoldMap (Endo . f) (Endo . g) t) z
-- @
class Bifoldable p where
  -- | Combine the elements, both kinds already monoidal.
  bifold :: Monoid m => p m m -> m
  bifold = bifoldMap id id

  -- | Map both kinds of element into a monoid and combine them.
  bifoldMap :: Monoid m => (a -> m) -> (b -> m) -> p a b -> m
  bifoldMap f g = bifoldr (mappend . f) (mappend . g) mempty

  -- | Right-associative fold.
  bifoldr :: (a -> c -> c) -> (b -> c -> c) -> c -> p a b -> c
  bifoldr f g z t = appEndo (bifoldMap (Endo . f) (Endo . g) t) z

  -- | Left-associative fold.
  bifoldl :: (c -> a -> c) -> (c -> b -> c) -> c -> p a b -> c
  bifoldl f g z t =
    bifoldr (\a k acc -> k (f acc a)) (\b k acc -> k (g acc b)) id t z

instance Bifoldable Either where
  bifoldMap f _ (Left a) = f a
  bifoldMap _ g (Right b) = g b
  bifoldr f _ z (Left a) = f a z
  bifoldr _ g z (Right b) = g b z

instance Bifoldable (,) where
  bifoldMap f g (a, b) = f a `mappend` g b
  bifoldr f g z (a, b) = f a (g b z)

-- | 'bifoldr' with a strict accumulator.
bifoldr' :: Bifoldable p => (a -> c -> c) -> (b -> c -> c) -> c -> p a b -> c
bifoldr' f g z t = bifoldl (\k a acc -> k $! f a acc) (\k b acc -> k $! g b acc) id t z

-- | 'bifoldl' with a strict accumulator.
bifoldl' :: Bifoldable p => (c -> a -> c) -> (c -> b -> c) -> c -> p a b -> c
bifoldl' f g z t = bifoldr (\a k acc -> k $! f acc a) (\b k acc -> k $! g acc b) id t z

-- | Run an action for each element, discarding the results.
bitraverse_ :: (Bifoldable p, Applicative f) => (a -> f c) -> (b -> f d) -> p a b -> f ()
bitraverse_ f g = bifoldr (\a rest -> f a *> rest) (\b rest -> g b *> rest) (pure ())

-- | 'bitraverse_' with the structure first.
bifor_ :: (Bifoldable p, Applicative f) => p a b -> (a -> f c) -> (b -> f d) -> f ()
bifor_ t f g = bitraverse_ f g t

-- | Run each action, discarding the results.
bisequence_ :: (Bifoldable p, Applicative f) => p (f a) (f b) -> f ()
bisequence_ = bitraverse_ id id

-- | Concatenate lists of both kinds.
biconcat :: Bifoldable p => p [a] [a] -> [a]
biconcat = bifoldr (++) (++) []

-- | Map both kinds into lists and concatenate.
biconcatMap :: Bifoldable p => (a -> [c]) -> (b -> [c]) -> p a b -> [c]
biconcatMap f g = bifoldr (\a acc -> f a ++ acc) (\b acc -> g b ++ acc) []

-- | All the elements, when both kinds are the same type.
biList :: Bifoldable p => p a a -> [a]
biList = bifoldr (:) (:) []

-- | Whether there are no elements.
binull :: Bifoldable p => p a b -> Bool
binull = bifoldr (\_ _ -> False) (\_ _ -> False) True

-- | The number of elements.
bilength :: Bifoldable p => p a b -> Int
bilength = bifoldl' (\n _ -> n + 1) (\n _ -> n + 1) 0

-- | Whether an element equals the given one.
bielem :: (Bifoldable p, Eq a) => a -> p a a -> Bool
bielem x = biany (== x) (== x)

-- | Whether some element satisfies its predicate.
biany :: Bifoldable p => (a -> Bool) -> (b -> Bool) -> p a b -> Bool
biany f g = bifoldr (\a acc -> f a || acc) (\b acc -> g b || acc) False

-- | Whether every element satisfies its predicate.
biall :: Bifoldable p => (a -> Bool) -> (b -> Bool) -> p a b -> Bool
biall f g = bifoldr (\a acc -> f a && acc) (\b acc -> g b && acc) True

-- | The sum of the elements.
bisum :: (Bifoldable p, Num a) => p a a -> a
bisum = bifoldl' (+) (+) 0

-- | The product of the elements.
biproduct :: (Bifoldable p, Num a) => p a a -> a
biproduct = bifoldl' (*) (*) 1

-- | The first element satisfying the predicate.
bifind :: Bifoldable p => (a -> Bool) -> p a a -> Maybe a
bifind p = bifoldr step step Nothing
  where
    step x rest = if p x then Just x else rest
