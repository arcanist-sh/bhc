-- Data.Bits at fixed-width types: sizes, counts, logical shiftR for the
-- Word types, bit/testBit/setBit/clearBit/complementBit, narrow Word bounds.
import Data.Bits
import Data.Word
import Data.Int

main :: IO ()
main = do
  print (bit 3 :: Int, testBit (5 :: Int) 2, testBit (5 :: Int) 1, setBit (0 :: Word8) 7, clearBit (15 :: Int) 0, complementBit (5 :: Int) 0)
  print ((5 :: Int) .&. 3, (5 :: Int) .|. 3, xor (5 :: Int) 3, shiftL 1 10 :: Int, shiftR (-16 :: Int) 2)
  print (maxBound :: Word32, maxBound :: Word8, minBound :: Word16, maxBound :: Int32)
  print (finiteBitSize (0 :: Int), countLeadingZeros (1 :: Word32), countTrailingZeros (0 :: Word8), popCount (-1 :: Int8))
  print (shiftR (complement 0 :: Word32) 28, unsafeShiftR (200 :: Word8) 3, complement zeroBits `shiftR` countLeadingZeros (100 :: Word64) :: Word64)
  print (asTypeOf 3 (0 :: Int) + 1)
