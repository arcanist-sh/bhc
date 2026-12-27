module Main where
import qualified Data.Text.Lazy as L
import qualified Data.ByteString.Lazy.Char8 as B
import qualified Data.Map as M
main :: IO ()
main = do
  print (B.pack "ab")
  print [Just (B.pack "q")]
  print (M.fromList [(B.pack "k", 1)])
  print (B.pack "a" == B.pack "a", B.pack "a" < B.pack "b", [B.pack "a"] == [B.pack "a"])
  print (L.pack "a" == L.pack "a", L.pack "a" < L.pack "b", [L.pack "a"] == [L.pack "a"], compare (L.pack "b") (L.pack "a"))
  print (M.lookup (L.pack "k") (M.fromList [(L.pack "k", 1)]), L.pack "k" `elem` [L.pack "k"])
  -- Lazy Text keys that differ do not meet, and a key that is not in the map
  -- is not found: `lookup` and `member` read a lazy key as a strict Text.
  let m = M.fromList [(L.pack "k", 1), (L.pack "a", 2)]
  print (M.lookup (L.pack "z") m, M.lookup (L.pack "a") m, M.member (L.pack "k") m, M.member (L.pack "q") m)
  print (M.insert (L.pack "b") 3 m)
