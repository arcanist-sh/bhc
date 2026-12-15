-- uncons and unsnoc of the strict ByteString (Word8 and Char8) and of Text.
import qualified Data.ByteString.Char8 as B
import qualified Data.ByteString as BS
import qualified Data.Text as T
main :: IO ()
main = do
  print (B.uncons (B.pack "xy"))
  print (B.unsnoc (B.pack "xyz"))
  print (B.uncons B.empty, B.unsnoc B.empty)
  print (BS.uncons (BS.pack [1, 2, 3]))
  print (BS.unsnoc (BS.pack [7, 8]))
  case B.uncons (B.pack "hello") of
    Just (c, rest) -> putStrLn (c : '|' : B.unpack rest)
    Nothing -> putStrLn "empty"
  print (map B.uncons [B.pack "ab", B.empty])
  print (T.unsnoc (T.pack "abc"), T.unsnoc T.empty)
