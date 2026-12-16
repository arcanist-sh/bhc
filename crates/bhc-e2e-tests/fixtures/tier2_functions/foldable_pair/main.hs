-- `Foldable ((,) a)` and `Functor ((,) a)`: a pair holds one element, its
-- second component. Through the list builtins `elem 2 (1, 2)` was False,
-- `sum ((), 5)` was 0, `maximum (3, 9)` crashed and `fmap` over a pair
-- segfaulted.
import Data.Foldable (foldl', for_, toList)

main :: IO ()
main = do
  print (elem 2 (1 :: Int, 2 :: Int))
  print (elem 1 (1 :: Int, 2 :: Int))
  print (sum ((), 5 :: Int))
  print (product ("x", 7 :: Int))
  print (length ('a', True))
  print (null ('a', True))
  print (maximum (3 :: Int, 9 :: Int))
  print (minimum ('a', 8 :: Int), notElem 3 ((), 3 :: Int))
  print (toList ("k", 4 :: Int))
  print (foldr (:) [] (1 :: Int, 'c'))
  print (foldr (\x acc -> x + acc) 0 ("z", 6 :: Int))
  print (foldl (flip (:)) [] (0 :: Int, 'z'))
  print (foldl' (+) 1 ((), 41 :: Int))
  print (concat ("a", "bc"))
  print (any even (1 :: Int, 3 :: Int))
  print (map length [(1 :: Int, 'a'), (2, 'b')])
  print (map sum [("x", 2 :: Int), ("y", 5)])
  mapM_ print ("ignored", 3 :: Int)
  for_ (True, 'q') print
  print (fmap (+1) ("k", 4 :: Int))
  print (fmap show (1 :: Int, 2 :: Int))
  print ((+1) <$> ('w', 9 :: Int))
