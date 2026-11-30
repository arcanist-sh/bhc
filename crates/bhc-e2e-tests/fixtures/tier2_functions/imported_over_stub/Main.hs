-- An imported constructor replaces a same-named placeholder: matched and
-- built through the import, `Full` was the stub's and nothing type-checked
-- (unordered-containers' `HashMap`).
module Main where

import Tree (Mode (..), Tree (..), size)

mapTree :: (v -> w) -> Tree k v -> Tree k w
mapTree f = go
  where
    go Empty = Empty
    go (Leaf k v) = Leaf k (f v)
    go (Full ts) = Full $ map go ts

modeValue :: Mode -> Int
modeValue Default = 0
modeValue (Custom n) = n

main :: IO ()
main = do
  let t = Full [Leaf 'a' (1 :: Int), Empty, Full [Leaf 'b' 2, Leaf 'c' 3]]
  print (size (mapTree (* 10) t))
  case mapTree show t of
    Full (Leaf k v : _) -> putStrLn (k : ' ' : v)
    _ -> putStrLn "other"
  print (map modeValue [Default, Custom 7])
