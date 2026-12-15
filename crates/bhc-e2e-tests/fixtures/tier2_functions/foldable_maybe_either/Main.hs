-- Foldable over Maybe and Either: foldr, minimum/maximum, length,
-- maximumBy, find, foldr1/foldl1 and toList treat them as zero-or-one
-- element containers (they segfaulted, read as cons cells).
import Data.Foldable (foldl', toList)
import Data.List (find, maximumBy, minimumBy)

total :: Maybe Int -> Int
total m = foldr (+) 10 m

pick :: Either String Int -> [Int]
pick e = foldr (:) [] e

main :: IO ()
main = do
  print (foldr (:) [] (Just 'a'), foldr (+) 0 (Left 'e' :: Either Char Int))
  print (minimum (Right 4 :: Either String Int), maximum (Just (3 :: Int)))
  print (length (Right 'x' :: Either Int Char), length (Left 1 :: Either Int Char))
  print (elem 3 (Just (3 :: Int)), sum (Right 2 :: Either () Int), null (Left 'a' :: Either Char Int))
  print (maximumBy compare (Just "only"), minimumBy compare (Right 'q' :: Either () Char))
  print (total (Just 5), total Nothing, pick (Right 7), pick (Left "no"))
  print (toList (Just 'k'), toList (Left 3 :: Either Int Char), foldl' (+) 1 (Just (2 :: Int)))
  print (foldr1 (+) (Just (3 :: Int)), foldl1 max (Right 9 :: Either () Int))
  print (find even (Just (4 :: Int)), find even (Right 3 :: Either () Int))
  print (find (> 1) [1, 2, 3 :: Int], foldr1 (-) [10, 3, 2 :: Int], foldl1 (-) [10, 3, 2 :: Int])
  mapM_ print (Just "side")
  mapM_ print (Left 1 :: Either Int String)
