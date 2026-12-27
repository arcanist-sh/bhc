module Main where
import qualified Data.ByteString.Lazy as B
import qualified Data.ByteString as S
import qualified Data.ByteString.Char8 as C
import qualified Data.Map as M
main :: IO ()
main = do
  let k = B.pack [107, 200]
  print k
  print [Just k]
  print (M.fromList [(k, 1)])
  print (S.pack [200, 34, 10, 49], [C.pack "a\200"])
  print (k == B.pack [107, 200], k < B.pack [108], [k] == [k], compare [k] [B.empty])
  print (M.lookup k (M.fromList [(k, 1)]), k `elem` [k], k == B.append (B.pack [107]) (B.pack [200]))
