-- Data.List functions defined over the list builtins: insertBy,
-- deleteFirstsBy, dropWhileEnd, findIndices, elemIndices,
-- isSubsequenceOf, uncons, subsequences, zip4, zipWith4, unsnoc,
-- singleton, iterate' and permutations, saturated and partially applied,
-- at Int, Char and tuple elements, plain and through a qualified import.
import Data.List
import qualified Data.List as L
import Data.Ord (comparing)

data Job = Job { jobName :: String, jobPriority :: Int } deriving Show

main :: IO ()
main = do
  print (insertBy compare 3 [1, 2, 4, 5 :: Int])
  print (insertBy (comparing snd) (9, 'c') [(1, 'a'), (2, 'd')])
  print (foldr (insertBy (flip compare)) [] [3, 1, 4, 1, 5, 9, 2, 6 :: Int])
  putStrLn (insertBy compare 'm' "aksz")
  print (map jobName (foldr (insertBy (comparing jobPriority)) []
           [Job "build" 2, Job "lint" 1, Job "ship" 3]))
  print (deleteFirstsBy (==) [1, 2, 3, 2 :: Int] [2])
  putStrLn (deleteFirstsBy (\a b -> a == b) "mississippi" "ssi")
  print (dropWhileEnd (== ' ') "trailing   ")
  putStrLn (map (\l -> if null l then '.' else head l) (map (dropWhileEnd (== '!')) ["a!!", "!!", "b"]))
  print (dropWhileEnd even [1, 2, 3, 4, 6 :: Int])
  print (findIndices (> 2) [1, 3, 5, 0, 7 :: Int])
  print (elemIndices 'a' "banana")
  print (elemIndices (2 :: Int) [])
  print (isSubsequenceOf "ace" "abcde", isSubsequenceOf "aec" "abcde")
  print (isSubsequenceOf [] [1 :: Int])
  print (uncons "abc")
  print (uncons ([] :: [Int]))
  print (map uncons ["xy", ""])
  print (subsequences [1, 2, 3 :: Int])
  print (subsequences "ab")
  print (length (subsequences [1 .. 10 :: Int]))
  print (zip4 [1, 2 :: Int] "ab" [True, False] [(), ()])
  case uncons "hello" of
    Just (c, rest) -> putStrLn (c : '-' : rest)
    Nothing -> putStrLn "empty"
  print (permutations [1, 2, 3 :: Int])
  print (permutations "abc")
  print (length (permutations [1 .. 6 :: Int]), permutations ([] :: [Int]))
  print (maximum (permutations [3, 1, 2 :: Int]))
  print (unsnoc "hello", unsnoc ([] :: [Int]))
  print (L.singleton (3 :: Int), map L.singleton "hey")
  print (take 4 (L.iterate' (* 2) (1 :: Int)))
  print (zipWith4 (\a b c d -> a + b + c + d) [1, 2] [3, 4] [5, 6] [7, 8 :: Int])
  print (map (zipWith4 (,,,) [1 :: Int] "a" [True]) [[()], []])
  print (L.zip4 [1 :: Int] "z" [False] "q")
