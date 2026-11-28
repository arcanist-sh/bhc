-- Strict ByteString handle input (hGet, hGetContents) and the binary-mode
-- openings (openBinaryFile, withBinaryFile).
import qualified Data.ByteString as B
import qualified Data.ByteString.Char8 as BC
import System.IO

main :: IO ()
main = do
  writeFile "bytestring_hget.tmp" "abcdefghij"
  h <- openBinaryFile "bytestring_hget.tmp" ReadMode
  a <- B.hGet h 4
  b <- B.hGet h 100
  c <- B.hGet h 3
  print (B.length a, B.length b, B.length c, B.unpack a)
  hClose h
  n <- withBinaryFile "bytestring_hget.tmp" ReadMode (\h2 -> fmap B.length (B.hGetContents h2))
  print n
