module Main where
import qualified Data.ByteString.Lazy as L
import qualified Data.ByteString as B
import qualified Data.Text.Lazy as T
main :: IO ()
main = do
  let k = L.pack [107, 200]
  print (k == L.pack [107, 200])
  print (k /= L.pack [107, 200])
  print (compare k (L.pack [107, 200]))
  print (compare [k] [L.empty])
  print (k == L.append (L.pack [107]) (L.pack [200]))
  print (B.pack [1] == B.pack [1], compare (B.pack [1]) (B.pack [2]), B.pack [1] < B.pack [1])
  let t = T.pack "ab"
  print (t == T.append (T.pack "a") (T.pack "b"), compare t (T.pack "b"), t < t, max t (T.pack "c"))
