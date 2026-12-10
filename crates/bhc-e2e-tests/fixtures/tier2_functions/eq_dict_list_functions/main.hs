import Data.List (nub, group, delete, union, intersect, elemIndex)
import Text.Read (readMaybe)

data C = R | G | B deriving (Show, Eq, Ord)

uniq :: Eq a => [a] -> [a]
uniq = nub

has :: Eq a => a -> [a] -> Bool
has x xs = x `elem` xs

lacks :: Eq a => a -> [a] -> Bool
lacks x xs = notElem x xs

pos :: Eq a => a -> [a] -> Maybe Int
pos = elemIndex

runs :: Eq a => [a] -> [Int]
runs = map length . group

setOps :: Ord a => [a] -> [a] -> ([a], [a], [a])
setOps xs ys = (union xs ys, intersect xs ys, delete (head ys) xs)

main :: IO ()
main = do
  print (uniq [R, G, R, B, G])
  print (has G [R, B], has B [R, B])
  print (lacks G [R, B], lacks B [R, B])
  print (pos B [R, G, B], pos G [R])
  print (elemIndex B [R, G, B])
  print (runs [R, R, G, R])
  print (setOps [R, G] [G, B])
  print (uniq "mississippi", has 3 [1, 2, 3 :: Int])
  print (readMaybe "2.5" :: Maybe Float, readMaybe "x" :: Maybe Float)
