-- |
-- Module      : Control.Category
-- Description : Categories: things that compose
-- License     : BSD-3-Clause
--
-- The 'Category' class, with functions as its first instance, as base
-- defines it. It was a table of names without definitions: code over any
-- category (contravariant's @instance Category Op@) did not compile.
module Control.Category
  ( Category (..)
  , (<<<)
  , (>>>)
  ) where

import Prelude hiding (id, (.))

infixr 9 .
infixr 1 >>>, <<<

-- | Arrows with an identity and an associative composition.
class Category cat where
  -- | The identity arrow.
  id :: cat a a

  -- | Composition, right to left.
  (.) :: cat b c -> cat a b -> cat a c

instance Category (->) where
  id = \x -> x
  f . g = \x -> f (g x)

-- | Composition, right to left.
(<<<) :: Category cat => cat b c -> cat a b -> cat a c
f <<< g = f . g

-- | Composition, left to right.
(>>>) :: Category cat => cat a b -> cat b c -> cat a c
f >>> g = g . f
