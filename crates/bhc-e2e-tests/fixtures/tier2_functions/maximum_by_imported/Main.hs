-- maximumBy/minimumBy imported by name from Data.List: their results
-- printed directly, through a let, and as an operand. Also sortOn by a
-- tuple key over structured elements, and isPrefixOf whose first list is
-- unannotated.
import Data.List (isPrefixOf, isSuffixOf, maximumBy, minimumBy, sortBy, sortOn)
import Data.Ord (comparing)

main :: IO ()
main = do
  let xs = [[3,1],[1,2],[2,0]] :: [[Int]]
      ps = [(2,'b'),(1,'z'),(2,'a')] :: [(Int,Char)]
      ms = [Just 3, Nothing, Just 1] :: [Maybe Int]
  print (sortBy (comparing id) xs)
  print (maximumBy (comparing id) xs)
  print (minimumBy (comparing id) ps)
  print (sortOn (\x -> x) ms)
  print (sortOn (\(a,b) -> (b,a)) ps)
  let m = maximumBy (comparing snd) ps
  print m
  print (maximumBy (comparing snd) ps)
  print (minimumBy (comparing negate) [3,1,2 :: Int])
  print (fst (maximumBy (comparing fst) ps) + 1)
  let is = [1, (-2), (10^25), 1] :: [Integer]
  print (sortOn (\x -> (x, x)) xs)
  print (sortOn (\x -> (x, 0 :: Int)) xs)
  print (sortOn (\x -> (x, x)) is)
  print (isPrefixOf [Just 1] ms, isSuffixOf [Just 1] ms)
  print (isPrefixOf [Nothing] ms)
  print (sortOn (\x -> (x, x)) ([Just 1, Nothing, Just (-2)] :: [Maybe Int]))
  print (isPrefixOf [Just 1] ([Just 1, Nothing] :: [(Maybe Int)]))
