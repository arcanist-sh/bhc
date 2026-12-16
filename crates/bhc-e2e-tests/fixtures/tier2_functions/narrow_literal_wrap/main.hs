-- An integer literal out of a narrow type's range wraps to its width, as
-- GHC's `fromInteger` does: `300 :: Word8` printed `300`, not `44`, and the
-- pattern `f 300` at `Word8` never matched `44`.
{-# OPTIONS_GHC -Wno-overflowed-literals #-}
import Data.Int
import Data.Word

f :: Word8 -> String
f 300 = "matched 300"
f _ = "other"

g :: Int8 -> String
g 200 = "matched 200"
g _ = "other"

main :: IO ()
main = do
  print (300 :: Word8)
  print (70000 :: Word16)
  print (5000000000 :: Word32)
  print (200 :: Int8)
  print (40000 :: Int16)
  print (3000000000 :: Int32)
  print (-1 :: Word8)
  print (fromIntegral (300 :: Int) :: Word8)
  print (300 + 0 :: Word8, maxBound - 300 :: Word16)
  print ([250 .. 260] :: [Word8])
  putStrLn (f 44)
  putStrLn (g (-56))
  print (case (44 :: Word8) of { 300 -> True; _ -> False })
