-- |
-- Module      : Data.Bits.Sized
-- Description : toIntegralSized, for Data.Bits
-- License     : BSD-3-Clause
--
-- An @import Data.Bits@ brings this in (the rest of Data.Bits is builtin).
-- base's 'toIntegralSized' also asks for 'Bits' on both types, to compare
-- the bounds without going through 'Integer'; converting there and back
-- gives the same answer for every pair of integral types.
module Data.Bits.Sized
  ( toIntegralSized
  ) where

-- | The value at another integral type, when it fits there.
--
-- >>> toIntegralSized (300 :: Int) :: Maybe Word8
-- Nothing
-- >>> toIntegralSized (200 :: Int) :: Maybe Word8
-- Just 200
toIntegralSized :: (Integral a, Integral b) => a -> Maybe b
toIntegralSized x
  | toInteger y == toInteger x = Just y
  | otherwise = Nothing
  where
    y = fromIntegral x
