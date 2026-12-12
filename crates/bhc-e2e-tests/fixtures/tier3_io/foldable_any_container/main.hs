{-# LANGUAGE DeriveFoldable #-}
-- concat, and and or at a derived Foldable, Maybe and Either.
import Data.Foldable

data Tree a = Leaf | Node (Tree a) a (Tree a) deriving (Show, Foldable)

t :: Tree Int
t = Node (Node Leaf 1 Leaf) 2 (Node Leaf 3 Leaf)

ts :: Tree [Int]
ts = Node Leaf [1, 2] (Node Leaf [3] Leaf)

bs :: Tree Bool
bs = Node Leaf True (Node Leaf False Leaf)

main :: IO ()
main = do
  print (concat ts, and bs, or bs, foldr1 (-) t, foldl1 (-) t)
  print (find even t, any odd t, all (< 5) t, notElem 9 t)
  print (foldMap show t)
  for_ t print
  print (sum (Just 3), length (Just 'x'), concat (Just [1, 2 :: Int]))
  print (maximum (Right 4 :: Either String Int), length (Left 1 :: Either Int Int))
  print (and (Just False), or (Nothing :: Maybe Bool))
  print (minimumBy (\a b -> compare (negate a) (negate b)) t, maximumBy compare t)
  print (foldr' (+) 0 t, foldl (flip (:)) [] t, null (Nothing :: Maybe Int))
