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
