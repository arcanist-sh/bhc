-- |
-- Module      : GHC.Types.Spec
-- Description : GHC.Types' SPEC
-- License     : BSD-3-Clause
--
-- An import of @GHC.Types@ or @GHC.Exts@ also imports this (the companion
-- imports of @bhc-lower@). In GHC, a 'SPEC' argument asks the specialiser to
-- keep specialising a recursive loop (vector's stream fusion passes one);
-- bhc does no such specialisation, so it is an ordinary value.
module GHC.Types.Spec
  ( SPEC (..)
  ) where

-- | A marker argument for loops that should be specialised.
data SPEC = SPEC | SPEC2
