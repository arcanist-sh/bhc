{-# LANGUAGE ScopedTypeVariables #-}
-- A call at a fixed-width type (`Word64`) inside a function specialized at
-- `Integer`: the `Num Word64` dictionary passed keeps its own operations
-- (random's `uniformIntegralM` drawing through
-- `unsignedBitmaskWithRejectionM` at `Word64`).
import Data.Bits
import Data.Word (Word64)

pairM :: forall a m. (Num a, Monad m) => a -> m (a, Int)
pairM range = pure (range + 1, 60)

maskM :: forall a m. (FiniteBits a, Num a, Monad m) => a -> m a
maskM range = pure (complement zeroBits `shiftR` countLeadingZeros (range .|. 1))

drawn :: forall a m. (Integral a, Monad m) => a -> m a
drawn l = do
  (w, z) <- pairM (10 :: Word64)
  return (l + fromIntegral w + fromIntegral z)

masked :: forall a m. (Integral a, Monad m) => a -> m a
masked l = do
  m <- maskM (10 :: Word64)
  return (l + fromIntegral m)

main :: IO ()
main = do
  drawn (0 :: Int) >>= print
  drawn (0 :: Integer) >>= print
  drawn (2 ^ 70 :: Integer) >>= print
  masked (0 :: Int) >>= print
  masked (0 :: Integer) >>= print
