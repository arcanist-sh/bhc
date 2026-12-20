module Main where
import Data.List.NonEmpty (NonEmpty (..), (<|), nonEmpty)
import qualified Data.List.NonEmpty as NE
import qualified Data.Foldable as F
import Data.Semigroup
import Data.Char (toUpper)
import qualified Data.Map as M
import Data.Traversable (mapAccumL)
n :: NonEmpty Int
n = 10 :| [3, 2, 3]
data S = S { items :: NonEmpty String, k :: Int } deriving (Show, Eq, Ord)
main :: IO ()
main = do
  print (n, NE.head n, NE.tail n, NE.last n, NE.init n, NE.length n)
  print (NE.map (+ 1) n, fmap show n, NE.toList n, F.toList n)
  print (NE.sort n, NE.reverse n, NE.nub n, 1 <| n, NE.cons 5 n)
  print (nonEmpty ([] :: [Int]), nonEmpty "ab", NE.fromList "xyz")
  print (NE.group "aabbbc", NE.groupBy (\a b -> even a == even b) [2, 4, 1, 3, 6 :: Int])
  print (NE.groupWith (`div` 10) [1, 5, 12, 13, 2 :: Int], NE.groupAllWith (`div` 10) [1, 5, 12, 13, 2 :: Int])
  print (NE.group1 n, NE.groupAllWith1 even n)
  print (NE.zip n ('a' :| "bcd"), NE.zipWith (+) n n, NE.unzip (fmap (\x -> (x, show x)) n))
  print (sum n, product n, maximum n, minimum n, length n, elem 3 n, foldr (:) [] n, foldl (-) 0 n)
  print (sconcat ("a" :| ["b", "c"]), n <> n, sconcat (n :| [n]), stimes (2 :: Int) n)
  print (n == n, n < (10 :| [4]), compare n n, n /= NE.reverse n)
  print (do { x <- n; y <- 'a' :| "b"; return (x, y) })
  print ((,) <$> (1 :| [2 :: Int]) <*> ('x' :| "y"), pure 'q' :: NonEmpty Char)
  r <- traverse (\x -> print x >> return (x * 2)) n
  print r
  mapM_ print n
  F.for_ n print
  print (sequenceA (Just 1 :| [Just (2 :: Int)]), sequence (Just 'a' :| [Nothing]))
  print (mapAccumL (\a x -> (a + x, a * x)) 0 n)
  print (S { items = "a" :| ["b"], k = 3 })
  print (Just n, [n], M.fromList [(1 :: Int, n)], showsPrec 6 n "")
  print (NE.inits [1, 2 :: Int], NE.tails "ab", NE.scanl (+) 0 [1, 2, 3 :: Int], NE.insert 4 [1, 3, 5, 7 :: Int])
  print (NE.take 2 n, NE.drop 2 n, NE.splitAt 1 n, NE.takeWhile (> 2) n, NE.span (> 2) n, NE.filter odd n, NE.partition odd n)
  print (n NE.!! 0, n NE.!! 2, NE.take 4 (NE.iterate (* 2) 1), NE.take 3 (NE.cycle n), NE.take 2 (NE.repeat 'c'))
  print (NE.sortBy (flip compare) n, NE.sortWith negate n, NE.transpose ((1 :| [2]) :| [3 :| [4 :: Int]]))
  print (NE.intersperse 0 n, NE.uncons n, NE.xor (True :| [True, True]), NE.singleton 'a')
  print (concatMap show n, any even n, all (> 1) n, null n, F.foldl' (+) 0 n, foldr1 (-) n, foldMap (\x -> [x, x]) n)
  print (NE.unfoldr (\x -> (x, if x > 3 then Nothing else Just (x + 1))) (1 :: Int), NE.some1 (Nothing :: Maybe Int))
  print (read "1 :| [2,3]" :: NonEmpty Int)
  print (NE.appendList n [7], NE.prependList [8, 9] n, NE.isPrefixOf [10, 3] n)
  case n of
    a :| (b : _) | a > b -> print (a, b)
    _ -> putStrLn "no"
  let x :| xs = NE.map toUpper ('h' :| "i")
  putStrLn (x : xs)
