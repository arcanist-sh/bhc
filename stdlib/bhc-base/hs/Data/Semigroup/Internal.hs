-- |
-- Module      : Data.Semigroup.Internal
-- Description : Newtype wrappers shared by Data.Monoid and Data.Semigroup
-- License     : BSD-3-Clause
-- Stability   : experimental
--
-- The 'Semigroup'/'Monoid' newtypes that "Data.Monoid" and "Data.Semigroup"
-- both export. They live here so that neither public module has to import
-- the other: each defines its own 'First'/'Last' (a 'Maybe' wrapper in
-- "Data.Monoid", a plain one in "Data.Semigroup"), and a program importing
-- one of them never compiles the other's.
--
-- Bundled with the compiler and compiled with the program (#52).
module Data.Semigroup.Internal
  ( Sum(..), Product(..), All(..), Any(..), Dual(..), Endo(..)
  ) where

-- | Monoid under addition.
newtype Sum a = Sum { getSum :: a } deriving (Eq, Ord, Show)

instance Num a => Semigroup (Sum a) where
  Sum a <> Sum b = Sum (a + b)

instance Num a => Monoid (Sum a) where
  mempty = Sum 0

-- | Monoid under multiplication.
-- | Arithmetic on the wrapped numbers, as base's derived instance: @'Sum' 1
-- + 2@ is @'Sum' 3@, and a literal is a 'Sum'.
instance Num a => Num (Sum a) where
  Sum a + Sum b = Sum (a + b)
  Sum a - Sum b = Sum (a - b)
  Sum a * Sum b = Sum (a * b)
  negate (Sum a) = Sum (negate a)
  abs (Sum a) = Sum (abs a)
  signum (Sum a) = Sum (signum a)
  fromInteger n = Sum (fromInteger n)

newtype Product a = Product { getProduct :: a } deriving (Eq, Ord, Show)

instance Num a => Semigroup (Product a) where
  Product a <> Product b = Product (a * b)

instance Num a => Monoid (Product a) where
  mempty = Product 1

-- | Boolean monoid under conjunction ('&&').
-- | Arithmetic on the wrapped numbers, as base's derived instance: @'Product' 1
-- + 2@ is @'Product' 3@, and a literal is a 'Product'.
instance Num a => Num (Product a) where
  Product a + Product b = Product (a + b)
  Product a - Product b = Product (a - b)
  Product a * Product b = Product (a * b)
  negate (Product a) = Product (negate a)
  abs (Product a) = Product (abs a)
  signum (Product a) = Product (signum a)
  fromInteger n = Product (fromInteger n)

newtype All = All { getAll :: Bool } deriving (Eq, Ord, Show)

instance Semigroup All where
  All a <> All b = All (a && b)

instance Monoid All where
  mempty = All True

-- | Boolean monoid under disjunction ('||').
newtype Any = Any { getAny :: Bool } deriving (Eq, Ord, Show)

instance Semigroup Any where
  Any a <> Any b = Any (a || b)

instance Monoid Any where
  mempty = Any False

-- | The dual of a monoid: '<>' with its arguments flipped.
newtype Dual a = Dual { getDual :: a } deriving (Eq, Ord, Show)

instance Semigroup a => Semigroup (Dual a) where
  Dual a <> Dual b = Dual (b <> a)

instance Monoid a => Monoid (Dual a) where
  mempty = Dual mempty

-- | The monoid of endomorphisms under composition.
newtype Endo a = Endo { appEndo :: a -> a }

instance Semigroup (Endo a) where
  Endo f <> Endo g = Endo (f . g)

instance Monoid (Endo a) where
  mempty = Endo id
