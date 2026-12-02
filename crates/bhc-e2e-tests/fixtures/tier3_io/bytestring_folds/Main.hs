-- Data.ByteString's folds (integer-conversion).
import qualified Data.ByteString as B
import qualified Data.ByteString.Char8 as C
main :: IO ()
main = do
  print (B.foldl' (\acc w -> acc * 10 + fromIntegral (w - 48)) (0 :: Integer) (C.pack "12345"))
  print (B.foldr (:) [] (B.pack [1,2,3]))
