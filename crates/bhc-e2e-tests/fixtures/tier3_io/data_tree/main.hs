-- Data.Tree as bundled Haskell: construction, folds, levels, drawTree,
-- unfoldTree, Functor/Foldable, derived Show and Eq.
import Data.Tree

t :: Tree Int
t = Node 1 [Node 2 [Node 4 []], Node 3 []]

main :: IO ()
main = do
  print t
  print (flatten t, levels t, sum t, length t, maximum t)
  print (fmap (* 10) t == Node 10 [Node 20 [Node 40 []], Node 30 []])
  print (foldTree (\x xs -> x + sum xs) t)
  putStr (drawTree (fmap show t))
  print (unfoldTree (\n -> (n, [m | m <- [2 * n, 2 * n + 1], m < 6])) 1)
  print (rootLabel t, map rootLabel (subForest t))
