-- Constructors named like bhc's external-package placeholders (X11's
-- `Full`, System.Posix's `Default`).
module Tree (Tree (..), Mode (..), size) where

data Tree k v = Empty | Leaf k v | Full [Tree k v]

data Mode = Default | Custom Int

size :: Tree k v -> Int
size Empty = 0
size (Leaf _ _) = 1
size (Full ts) = sum (map size ts)
