module Main where
import Data.List
class (Ord k, Show k) => Key k
instance Key Char
instance Key a => Key [a]
f :: (Eq a, Eq b) => [(a, b)] -> [(a, b)]
f = nub
g :: Key a => a -> [(Maybe a, Int)] -> (Maybe Int, Bool, Maybe Int, [[(Maybe a, Int)]])
g a xs = (lookup (Just a) xs, (Just a, 1) `elem` xs, elemIndex (Just a, 2) xs, group xs)
h :: (Eq a, Eq b) => b -> a -> [(a, b)] -> (Maybe b, Bool, [(a, b)])
h b a xs = (lookup a xs, (a, b) `notElem` xs, delete (a, b) xs)
main :: IO ()
main = do
  print (f [("a", 'x'), ("a", 'x'), ("b", 'x')])
  print (g "q" [(Just "p", 1), (Just "q", 2), (Just "q", 2), (Nothing, 3)])
  print (h "y" "b" [("a", "x"), ("b", "y"), ("b", "z")])
  print (map (\k -> lookup k [("a", 1 :: Int), ("b", 2)]) ["b", "c"])
