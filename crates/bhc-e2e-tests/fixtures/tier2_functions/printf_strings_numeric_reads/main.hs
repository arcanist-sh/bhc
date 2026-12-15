{-# LANGUAGE OverloadedStrings #-}
import qualified Data.Text as T
import Numeric (readHex, readOct, readDec)
import System.IO (hSetBuffering, stdout, BufferMode (..))
import Text.Printf (printf)

main :: IO ()
main = do
  hSetBuffering stdout NoBuffering
  printf "%s|%5s|%-4s|\n" ("ok" :: String) ("ab" :: String) ("x" :: String)
  printf "[%s] %d\n" (T.pack "text") (3 :: Int)
  let s = printf "%s-%s" ("a" :: String) (T.pack "b") :: String
  putStrLn s
  print (readHex "1Fz" :: [(Int, String)])
  print (readOct "17" :: [(Int, String)])
  print (readDec "42x" :: [(Integer, String)])
  print (readHex "ffffffffffffffffffff!" :: [(Integer, String)])
  print (readOct "777" :: [(Integer, String)], readHex "zz" :: [(Integer, String)])
