{-# LANGUAGE ScopedTypeVariables #-}
-- An instance method written as a use of a function with a `Num`
-- constraint (random's `uniformRM = unsignedBitmaskWithRejectionRM`): the
-- constrained variable is the instance's type, not defaulted to `Int`.
import Data.Bits
import Data.Word

class Monad m => Gen g m where
  nextWord :: g -> m Word64

class Draw a where
  draw :: Gen g m => g -> m a

instance Draw Word64 where
  draw = nextWord

instance Draw Word8 where
  draw g = fromIntegral <$> nextWord g

class Ranged a where
  inRange :: Gen g m => (a, a) -> g -> m a
  offset :: (a, a) -> a

masked :: forall a g m. (Ord a, FiniteBits a, Num a, Gen g m) => (g -> m a) -> a -> g -> m a
masked next range g = go
  where
    mask :: a
    mask = complement zeroBits `shiftR` countLeadingZeros (range .|. 1)
    go = do
      x <- next g
      let x' = x .&. mask
      if x' > range then go else pure x'

ranged :: forall a g m. (FiniteBits a, Num a, Ord a, Draw a, Gen g m) => (a, a) -> g -> m a
ranged (bottom, top) gen
  | bottom == top = pure top
  | otherwise = (b +) <$> masked draw r gen
  where
    (b, r) = if bottom > top then (top, bottom - top) else (bottom, top - bottom)

spanOf :: (Num a, Ord a) => (a, a) -> a
spanOf (l, h) = if l > h then l - h else h - l

instance Ranged Word64 where
  inRange = ranged
  offset = spanOf

instance Ranged Word8 where
  inRange = ranged
  offset = spanOf

data Fixed = Fixed

instance Gen Fixed IO where
  nextWord _ = pure 12345

main :: IO ()
main = do
  inRange (3 :: Word64, 10) Fixed >>= print
  inRange (250 :: Word8, 3) Fixed >>= print
  print (offset (2 :: Word64, 300))
  print (offset (250 :: Word8, 3))
