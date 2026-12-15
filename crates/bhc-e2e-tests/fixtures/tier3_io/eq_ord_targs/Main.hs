-- Eq and Ord at type parameters (spec/BHC-BRIEF-0009): derived and
-- hand-written instances compare their parameters through descriptors,
-- local, imported and bundled (Complex, Array), nested in lists and Maybe.
import Data.Array
import Data.Complex
import Key

data C a = C a
instance Eq a => Eq (C a) where
  C x == C y = x == y
instance Ord a => Ord (C a) where
  compare (C x) (C y) = compare x y

data Tree a = Leaf | Node (Tree a) a (Tree a) deriving (Eq, Ord, Show)

data Two a b = Two a b
instance (Eq a, Eq b) => Eq (Two a b) where
  Two a b == Two c d = a == c && b == d

main :: IO ()
main = do
  print (C "ab" == C "ab", C "ab" /= C "ac", compare (C "b") (C "a"), C (2.5 :: Double) < C 3.0)
  print (C (1 :: Int, "x") == C (1, "x"), [C (Just "q")] == [C (Just "q")], Just (C 'z') == Just (C 'z'))
  print (Node Leaf "m" Leaf == Node Leaf "m" Leaf, compare (Node Leaf "a" Leaf) (Node Leaf "b" Leaf))
  print (Two "x" [1.5 :: Double] == Two "x" [1.5], Two 'a' "b" == Two 'a' "c")
  print (key "b" < key "a", key "same" == key "same", compare (key (3 :: Int)) (key 4))
  print (Pair "k" (Just 'v') == Pair "k" (Just 'v'), Pair "k" "a" < Pair "k" "b")
  print ((1.5 :: Double) :+ 2 == 1.5 :+ 2, (1 :: Double) :+ 2 == 1 :+ 3)
  let a1 = listArray (0, 1) ["p", "q"] :: Array Int String
  print (a1 == a1, a1 == listArray (0, 1) ["p", "r"], compare a1 (listArray (0, 1) ["p", "r"]))
