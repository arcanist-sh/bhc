{-# LANGUAGE CPP #-}
{-# LANGUAGE FlexibleInstances #-}
-- |
-- Module      : Data.Monoid
-- Description : Monoid newtype wrappers
-- License     : BSD-3-Clause
-- Stability   : experimental
--
-- 'Sum', 'Product', 'All', 'Any', 'Dual' and the 'Maybe'-wrapping 'First'/'Last',
-- with their 'Semigroup' and 'Monoid' instances, and 'Endo'.
--
-- Bundled with the compiler and compiled with the program (#52).
module Data.Monoid
  ( Semigroup(..), Monoid(..)
    -- The builtin classes' methods by name too: a `-c` importer reads the
    -- interface, where `Monoid(..)` of a builtin class names none
    -- (parsec's `Mon.mappend`).
  , (<>), mempty, mappend, mconcat
  , Sum(..), Product(..), All(..), Any(..), Dual(..), Endo(..)
  , First(..), Last(..)
  , Alt(..)
  ) where

#ifdef __BHC_IO_CLOSURE__
import Control.Applicative (Alternative(..))
#endif
import Data.Semigroup.Internal (Sum(..), Product(..), All(..), Any(..), Dual(..), Endo(..))

-- | The leftmost 'Just'.
newtype First a = First { getFirst :: Maybe a } deriving (Eq, Ord, Show)

instance Semigroup (First a) where
  First Nothing <> b = b
  a <> _ = a

instance Monoid (First a) where
  mempty = First Nothing

-- | The rightmost 'Just'.
newtype Last a = Last { getLast :: Maybe a } deriving (Eq, Ord, Show)

instance Semigroup (Last a) where
  a <> Last Nothing = a
  _ <> b = b

instance Monoid (Last a) where
  mempty = Last Nothing

-- | The monoid of an 'Alternative' under '<|>' (pandoc's ODT reader:
-- @FirstMatch . Alt . Just@).
newtype Alt f a = Alt { getAlt :: f a }

#ifdef __BHC_IO_CLOSURE__
instance Alternative f => Semigroup (Alt f a) where
  Alt a <> Alt b = Alt (a <|> b)

instance Alternative f => Monoid (Alt f a) where
  mempty = Alt empty
#else
-- The eager IO model passes no dictionary for an Alternative context.
instance Semigroup (Alt Maybe a) where
  Alt Nothing <> b = b
  a <> _ = a

instance Monoid (Alt Maybe a) where
  mempty = Alt Nothing

instance Semigroup (Alt [] a) where
  Alt a <> Alt b = Alt (a ++ b)

instance Monoid (Alt [] a) where
  mempty = Alt []
#endif
