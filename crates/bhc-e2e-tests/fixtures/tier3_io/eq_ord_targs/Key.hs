module Key (Key, key, Pair (..)) where
data Key a = Key a
key :: a -> Key a
key = Key
instance Eq a => Eq (Key a) where
  Key x == Key y = x == y
instance Ord a => Ord (Key a) where
  compare (Key x) (Key y) = compare y x
data Pair a b = Pair a b deriving (Eq, Ord, Show)
