module Main where
import Data.List (genericReplicate, genericTake, genericLength, genericDrop, genericSplitAt, genericIndex)
import qualified Data.List.NonEmpty as NE
import qualified Data.Semigroup as S
newtype P a = P [a] deriving Show
instance S.Semigroup (P a) where
  P a <> P b = P (a ++ b)
  sconcat = foldr1 (S.<>) . NE.toList
  stimes b = S.sconcat . NE.fromList . genericReplicate b
rep :: Integral b => b -> a -> [a]
rep b = genericReplicate b
rep2 :: Integral b => b -> a -> [a]
rep2 = genericReplicate
tk :: Integral b => b -> [a] -> [a]
tk n = genericTake n . reverse
main :: IO ()
main = do
  print (rep (3 :: Int) 'x', rep2 (2 :: Integer) 'y')
  print (tk (2 :: Integer) "abc")
  print (S.stimes (3 :: Int) (P "ab"))
  print (S.stimes (2 :: Integer) (P [1 :: Int]))
  print (zipWith genericTake [1 :: Integer, 2] ["abc", "def"])
  print (map genericLength ["abc", "de"] :: [Integer])
