-- |
-- Module      : GHC.Ix
-- Description : Index types for arrays, with their unchecked methods
-- License     : BSD-3-Clause
--
-- The 'Ix' class of types that index arrays (base's @GHC.Ix@), with the
-- instances for the integral types, 'Char', 'Bool', '()' and pairs and
-- triples, which index in row-major order as in base.
module GHC.Ix
  ( Ix (..)
  ) where

import Data.Char (chr, ord)
import Data.Int (Int16, Int32, Int64, Int8)
import Data.Word (Word16, Word32, Word64, Word8)

-- | Types that map a contiguous range onto the integers @0 .. n-1@.
--
-- Laws (as in base): @inRange (l, u) i == elem i (range (l, u))@,
-- @range (l, u) !! index (l, u) i == i@ when @inRange (l, u) i@, and
-- @rangeSize (l, u) == length (range (l, u))@.
class Ord a => Ix a where
  -- | The elements of the range, in index order.
  range :: (a, a) -> [a]
  -- | The position of an element in the range; an error outside it.
  index :: (a, a) -> a -> Int
  index b i = if inRange b i then unsafeIndex b i else error indexError
  -- | The position of an element that is known to be in the range.
  unsafeIndex :: (a, a) -> a -> Int
  unsafeIndex b i = index b i
  -- | Whether an element is in the range.
  inRange :: (a, a) -> a -> Bool
  -- | The number of elements in the range.
  rangeSize :: (a, a) -> Int
  rangeSize b@(_, u) = if inRange b u then unsafeIndex b u + 1 else 0
  -- | The number of elements in a range that is known not to be empty.
  unsafeRangeSize :: (a, a) -> Int
  unsafeRangeSize b@(_, u) = unsafeIndex b u + 1

indexError :: String
indexError = "Ix.index: index out of range"

-- The integral instances: the range is enumFromTo, the index the offset.
instance Ix Int where
  range (l, u) = [l .. u]
  index (l, u) i = if l <= i && i <= u then i - l else error indexError
  inRange (l, u) i = l <= i && i <= u
  rangeSize (l, u) = if l <= u then u - l + 1 else 0

instance Ix Integer where
  range (l, u) = [l .. u]
  index (l, u) i = if l <= i && i <= u then fromInteger (i - l) else error indexError
  inRange (l, u) i = l <= i && i <= u

instance Ix Word where
  range (l, u) = [l .. u]
  index (l, u) i = if l <= i && i <= u then fromIntegral (i - l) else error indexError
  inRange (l, u) i = l <= i && i <= u

instance Ix Word8 where
  range (l, u) = [l .. u]
  index (l, u) i = if l <= i && i <= u then fromIntegral (i - l) else error indexError
  inRange (l, u) i = l <= i && i <= u

instance Ix Word16 where
  range (l, u) = [l .. u]
  index (l, u) i = if l <= i && i <= u then fromIntegral (i - l) else error indexError
  inRange (l, u) i = l <= i && i <= u

instance Ix Word32 where
  range (l, u) = [l .. u]
  index (l, u) i = if l <= i && i <= u then fromIntegral (i - l) else error indexError
  inRange (l, u) i = l <= i && i <= u

instance Ix Word64 where
  range (l, u) = [l .. u]
  index (l, u) i = if l <= i && i <= u then fromIntegral (i - l) else error indexError
  inRange (l, u) i = l <= i && i <= u

instance Ix Int8 where
  range (l, u) = [l .. u]
  index (l, u) i = if l <= i && i <= u then fromIntegral i - fromIntegral l else error indexError
  inRange (l, u) i = l <= i && i <= u

instance Ix Int16 where
  range (l, u) = [l .. u]
  index (l, u) i = if l <= i && i <= u then fromIntegral i - fromIntegral l else error indexError
  inRange (l, u) i = l <= i && i <= u

instance Ix Int32 where
  range (l, u) = [l .. u]
  index (l, u) i = if l <= i && i <= u then fromIntegral i - fromIntegral l else error indexError
  inRange (l, u) i = l <= i && i <= u

instance Ix Int64 where
  range (l, u) = [l .. u]
  index (l, u) i = if l <= i && i <= u then fromIntegral i - fromIntegral l else error indexError
  inRange (l, u) i = l <= i && i <= u

-- Over the code points ('ord'/'chr'): a 'Char' is unboxed narrower than
-- a word, and bhc's generic arithmetic expects words.
instance Ix Char where
  range (l, u) = map chr [ord l .. ord u]
  index (l, u) i = if l <= i && i <= u then ord i - ord l else error indexError
  inRange (l, u) i = l <= i && i <= u

instance Ix Bool where
  range (l, u) = [l .. u]
  index (l, u) i = if l <= i && i <= u then fromEnum i - fromEnum l else error indexError
  inRange (l, u) i = l <= i && i <= u

instance Ix Ordering where
  range (l, u) = [l .. u]
  index (l, u) i = if l <= i && i <= u then fromEnum i - fromEnum l else error indexError
  inRange (l, u) i = l <= i && i <= u

instance Ix () where
  range _ = [()]
  index _ _ = 0
  inRange _ _ = True
  rangeSize _ = 1

-- Pairs and triples index in row-major order (the last component fastest).
instance (Ix a, Ix b) => Ix (a, b) where
  range ((l1, l2), (u1, u2)) = [(i1, i2) | i1 <- range (l1, u1), i2 <- range (l2, u2)]
  index ((l1, l2), (u1, u2)) (i1, i2) =
    index (l1, u1) i1 * rangeSize (l2, u2) + index (l2, u2) i2
  inRange ((l1, l2), (u1, u2)) (i1, i2) = inRange (l1, u1) i1 && inRange (l2, u2) i2
  rangeSize ((l1, l2), (u1, u2)) = rangeSize (l1, u1) * rangeSize (l2, u2)

instance (Ix a, Ix b, Ix c) => Ix (a, b, c) where
  range ((l1, l2, l3), (u1, u2, u3)) =
    [(i1, i2, i3) | i1 <- range (l1, u1), i2 <- range (l2, u2), i3 <- range (l3, u3)]
  index ((l1, l2, l3), (u1, u2, u3)) (i1, i2, i3) =
    (index (l1, u1) i1 * rangeSize (l2, u2) + index (l2, u2) i2) * rangeSize (l3, u3)
      + index (l3, u3) i3
  inRange ((l1, l2, l3), (u1, u2, u3)) (i1, i2, i3) =
    inRange (l1, u1) i1 && inRange (l2, u2) i2 && inRange (l3, u3) i3
  rangeSize ((l1, l2, l3), (u1, u2, u3)) =
    rangeSize (l1, u1) * rangeSize (l2, u2) * rangeSize (l3, u3)
