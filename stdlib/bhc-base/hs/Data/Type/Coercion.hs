-- |
-- Module      : Data.Type.Coercion
-- Description : Witnesses that two types have the same representation
-- License     : BSD-3-Clause
--
-- base's 'Coercion'.
--
-- = Differences from base
--
-- In base 'Coercion' is a GADT whose constructor carries a @Coercible a b@
-- constraint. bhc's 'coerce' needs no such evidence, so the constructor
-- carries none, and nothing checks that @a@ and @b@ share a
-- representation.
module Data.Type.Coercion
  ( Coercion (..)
  , coerceWith
  , gcoerceWith
  , sym
  , trans
  ) where

import Data.Coerce (coerce)

-- | A witness that @a@ and @b@ have the same representation.
data Coercion a b = Coercion

instance Show (Coercion a b) where
  show Coercion = "Coercion"

instance Eq (Coercion a b) where
  _ == _ = True

-- | Convert a value by the witness.
coerceWith :: Coercion a b -> a -> b
coerceWith Coercion x = coerce x

-- | Run a computation under the witness.
gcoerceWith :: Coercion a b -> r -> r
gcoerceWith Coercion x = x

-- | The witness the other way round.
sym :: Coercion a b -> Coercion b a
sym Coercion = Coercion

-- | Chain two witnesses.
trans :: Coercion a b -> Coercion b c -> Coercion a c
trans Coercion Coercion = Coercion
