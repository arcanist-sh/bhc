import Data.Foldable (traverse_, for_, sequenceA_)
import qualified Data.Map as M
import qualified Data.Set as S

data Tree a = Leaf | Node (Tree a) a (Tree a)
instance Foldable Tree where
  foldr _ z Leaf = z
  foldr f z (Node l x r) = foldr f (f x (foldr f z r)) l

check :: Int -> Maybe ()
check x = if x > 0 then Just () else Nothing

main :: IO ()
main = do
  traverse_ print (M.fromList [(1::Int, "a"), (2, "b")])
  for_ (S.fromList "cab") print
  traverse_ print (Just True)
  for_ (Node Leaf 'x' (Node Leaf 'y' Leaf)) print
  print (traverse_ check [1, 2, 3], traverse_ check [1, -2])
  for_ (zip [1 :: Int ..] "ab") $ \(i, c) -> putStrLn (show i ++ [c])
  traverse_ (\(k, v) -> putStrLn (k ++ "=" ++ show v)) [("a", 1 :: Int)]
  sequenceA_ [putStr "s", putStrLn "!"]
  for_ [1 :: Int .. 3] $ \i -> do
    let sq = i * i
    print sq
  traverse_ putStrLn (words "p q")
  traverse_ print "ab"
  for_ "cd" print
