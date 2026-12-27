module Main where
import qualified Data.ByteString.Char8 as C
import qualified Data.ByteString.Lazy.Char8 as L
main :: IO ()
main = do
  print (map (C.readInt . C.pack) ["12x", "-7", "+3 ", "", "x", "-", "9223372036854775807", "9223372036854775808", "-9223372036854775808", "007"])
  print (map (C.readInteger . C.pack) ["123456789012345678901234567890z", "-5", "+", "0"])
  print (map (L.readInt . L.pack) ["12x", "-7", "q"])
  print (map (L.readInteger . L.pack) ["99999999999999999999 1", ""])
