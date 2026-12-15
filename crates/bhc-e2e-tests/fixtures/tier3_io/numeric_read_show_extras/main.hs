-- readHex/readOct/readDec at machine-word types, showHex/showOct at Word8
-- and Word16, Data.Fixed's mod'/div'/divMod' at concrete types, and pi at
-- any Floating type.
import Data.Fixed (div', divMod', mod')
import Data.Word (Word16, Word8)
import Numeric (readDec, readHex, readOct, showHex, showOct)

pair :: String -> [(Word8, String)]
pair a = [(v, a1) | (v, "") <- readHex a0]
  where (a0, a1) = splitAt 2 a

deg :: Floating a => a -> a
deg d = d * pi / 180

main :: IO ()
main = do
  print (pair "ff00aa", readHex "1aG" :: [(Int, String)])
  print (readOct "777 x" :: [(Int, String)], readDec "42abc" :: [(Int, String)])
  print (readHex "zz" :: [(Int, String)])
  putStrLn (showHex (255 :: Word8) (showOct (8 :: Word16) ""))
  print (7.5 `mod'` (2 :: Double), (-30) `mod'` (360 :: Double))
  print (div' (7.5 :: Double) 2 :: Int, divMod' (-7.5 :: Double) 2 :: (Int, Double))
  print (deg (180 :: Double), deg (90 :: Float))
