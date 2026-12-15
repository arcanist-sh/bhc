-- |
-- Module      : GHC.Fingerprint
-- Description : 128-bit fingerprints
-- License     : BSD-3-Clause
--
-- The 'Fingerprint' type of base, shown as GHC shows it (32 hex digits).
--
-- = Differences from base
--
-- No @fingerprintString@, @fingerprintFingerprints@ or @getFileHash@: base
-- computes them with MD5, which bhc does not implement, and a different
-- hash would give silently different fingerprints.
module GHC.Fingerprint
  ( Fingerprint (..)
  , fingerprint0
  ) where

import Data.Word (Word64)
import Numeric (showHex)

-- | A 128-bit fingerprint, as two 64-bit halves.
data Fingerprint = Fingerprint !Word64 !Word64
  deriving (Eq, Ord)

instance Show Fingerprint where
  show (Fingerprint w1 w2) = hex16 w1 ++ hex16 w2
    where
      hex16 w = let h = showHex w "" in replicate (16 - length h) '0' ++ h

-- | The fingerprint with both halves zero.
fingerprint0 :: Fingerprint
fingerprint0 = Fingerprint 0 0
