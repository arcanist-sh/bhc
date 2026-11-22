-- A backticked constructor in a pattern (``l `U` r``) and an UNPACK pragma
-- before a positional constructor field, as in pretty's HughesPJ.
module Main where

data D = E | T {-# UNPACK #-} !Int D | U D D

size :: D -> Int
size E = 0
size (T n d) = n + size d
size (l `U` r) = size l + size r

main :: IO ()
main = do
  print (size (T 1 E `U` (T 2 E `U` T 3 E)))
  case T 4 E `U` E of
    x `U` _ -> print (size x)
    _ -> putStrLn "no"
