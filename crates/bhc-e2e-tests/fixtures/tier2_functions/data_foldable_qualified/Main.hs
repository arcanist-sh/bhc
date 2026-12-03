import qualified Data.Foldable as F

main :: IO ()
main = do
  print (F.foldr1 (-) [10, 3, 2 :: Int], F.foldl1 (-) [10, 3, 2 :: Int])
  print (F.maximumBy compare [3, 1, 2 :: Int], F.minimumBy compare [3, 1, 2 :: Int])
  print (F.notElem 3 [1, 2 :: Int], F.and [True], F.or [False])
  print (F.any even [1 :: Int], F.all odd (Just (1 :: Int)), F.any even (Just (2 :: Int)))
  print (F.find (> 1) [1, 2, 3 :: Int], F.concat ["a", "b"], F.concatMap show [1, 2 :: Int])
