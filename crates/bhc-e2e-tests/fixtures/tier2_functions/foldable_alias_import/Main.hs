-- `import Data.Foldable as Foldable` (unqualified, with an alias) keeps the
-- Prelude's `foldr` and folds: it renamed them to Data.Foldable names no
-- code implements (primitive's SmallArray).
import Data.Foldable as Foldable

newtype Box a = Box [a]

instance Foldable Box where
  foldr f z (Box xs) = foldr f z xs

listOf :: Box a -> [a]
listOf = Foldable.toList

main :: IO ()
main = do
  print (listOf (Box [1, 2, 3 :: Int]))
  print (Foldable.toList (Box "ab"), length (Box "abc"))
