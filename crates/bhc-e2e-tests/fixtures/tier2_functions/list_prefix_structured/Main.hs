-- isPrefixOf, isSuffixOf, isInfixOf and stripPrefix over structured elements,
-- and delete/union/intersect. Expected output from GHC.
import Data.List

main :: IO ()
main = do
  let xs = [[1, -2], [], [1, 30], [1, -2]] :: [[Int]]
  print (sortOn id xs, sortOn length xs)
  print (delete [1, -2] xs, union xs [[]], intersect xs [[1, 30]], isPrefixOf [[1, -2]] xs)
  print (delete (Just 1) [Just 1, Nothing, Just (1 :: Int)], [Just 'a'] `isPrefixOf` [Just 'a', Nothing], isSuffixOf [(1 :: Int, 'b')] [(0, 'a'), (1, 'b')])
  print (isInfixOf [[2 :: Int]] [[1], [2], [3]], stripPrefix [Just 'x'] [Just 'x', Nothing], partition (== Just 'a') [Just 'a', Nothing])
  print (minimumBy (\a b -> compare (length a) (length b)) xs, 'k')
