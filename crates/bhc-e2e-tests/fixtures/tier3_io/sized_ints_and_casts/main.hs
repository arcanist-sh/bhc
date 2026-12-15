{-# LANGUAGE TypeApplications #-}
-- Data.Int's sized integers, GHC.Float's bit casts, and a pragma block
-- followed by a documented declaration.
import Data.Int
import Data.Word
import GHC.Float (castDoubleToWord64, castFloatToWord32, castWord32ToFloat, castWord64ToDouble)

double :: Int -> Int
double n = n * 2
{-# INLINE [0] double #-}

{-# RULES

"double/double" forall n.
  double (double n) = n * 4 #-}

-- | Bits of a Double and back.
roundTrip :: Double -> Double
roundTrip = castWord64ToDouble . castDoubleToWord64

toFloat :: Word32 -> Float
toFloat = castWord32ToFloat

main :: IO ()
main = do
  let a = 5 :: Int64
      b = 7 :: Int16
      c = maxBound :: Int32
  print (a + 1, b * 2, c, fromIntegral a + fromIntegral b :: Int)
  print (castDoubleToWord64 1.5, roundTrip (-2.25))
  print (castFloatToWord32 1.5, toFloat 1069547520)
  print (double (double 3))
