module Main where
import Data.Foldable as F
import Data.List (genericReplicate, genericSplitAt, genericTake, genericLength, genericDrop, genericIndex)
import qualified Data.Monoid as Monoid
import Data.Monoid
import Prelude

foldl1Safe :: (Monoid m, Foldable t) => (m -> m -> m) -> t m -> m
foldl1Safe fun = F.foldl fun mempty
foldr1Safe :: (Monoid m, Foldable t) => (m -> m -> m) -> t m -> m
foldr1Safe fun = F.foldr fun mempty

newtype DL a = DL ([a] -> [a])
instance Foldable DL where
  foldr f z (DL g) = Prelude.foldr f z (g [])
  fold = Monoid.mconcat . F.toList

rep :: Integral b => b -> a -> [a]
rep b = genericReplicate b

chunks :: Integral i => i -> [e] -> [[e]]
chunks _ [] = []
chunks l xs = let (a, b) = genericSplitAt l xs in a : chunks l b

len :: Num n => [a] -> n
len = genericLength

main :: IO ()
main = do
  putStrLn (foldl1Safe (<>) ["a", "b"])
  putStrLn (foldr1Safe (<>) ["q", "r"])
  print (F.length (DL (7 :)))
  putStrLn (F.fold (DL (["x", "yz"] ++)))
  print (rep (3 :: Int) 'a', rep (2 :: Integer) True)
  print (chunks (2 :: Integer) [1 :: Int .. 5], chunks (3 :: Int) "abcdefg")
  print (len "abc" + 0.5 :: Double, len [(), ()] :: Integer)
  print (genericTake (2 :: Integer) "hello", genericDrop (2 :: Integer) "hello", genericIndex "hello" (1 :: Integer))
