-- Eq and Ord at type parameters, one module (both IO models;
-- spec/BHC-BRIEF-0009).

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
  print (Two "x" [1.5 :: Double] == Two "x" [1.5], Two 'a' "b" == Two 'a' "c")
