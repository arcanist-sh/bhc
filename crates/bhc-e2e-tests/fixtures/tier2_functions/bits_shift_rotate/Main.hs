-- shift and rotate, isSigned and bitSizeMaybe, and Bits methods at a type
-- with its own instance.
import Data.Bits
import Data.Word

newtype T a = T a deriving Show

instance Bits a => Bits (T a) where
  T a .&. T b = T (a .&. b)
  T a .|. T b = T (a .|. b)
  xor (T a) (T b) = T (xor a b)
  complement (T a) = T (complement a)
  shift (T a) i = T (shift a i)
  rotate (T a) i = T (rotate a i)
  bit i = T (bit i)
  testBit (T a) i = testBit a i
  bitSizeMaybe (T a) = bitSizeMaybe a
  bitSize (T a) = bitSize a
  isSigned (T a) = isSigned a
  popCount (T a) = popCount a

main :: IO ()
main = do
  print (shift (1 :: Int) 4, shift (256 :: Int) (-3), shift (-16 :: Int) (-2))
  print (shift (0x80 :: Word8) (-7))
  print (rotate (0x81 :: Word8) 1, rotateL (0x81 :: Word8) 4, rotateR (0x81 :: Word8) 1)
  print (rotate (1 :: Int) (-1) == minBound, rotateL (minBound :: Int) 1)
  print (rotateR (1 :: Word16) 1, rotate (5 :: Word32) 0)
  print (shift (1 :: Int) 63 == minBound)
  print (isSigned (3 :: Int), isSigned (3 :: Word8), isSigned (3 :: Integer))
  print (bitSizeMaybe (3 :: Int), bitSizeMaybe (3 :: Word16), bitSizeMaybe (3 :: Integer))
  print (T (6 :: Int) .&. T 3, complement (T (0 :: Int)))
  print (shift (T (3 :: Int)) 2 :: T Int, rotate (T (1 :: Int)) 3 :: T Int)
  print (testBit (T (5 :: Int)) 2, popCount (T (7 :: Int)))
