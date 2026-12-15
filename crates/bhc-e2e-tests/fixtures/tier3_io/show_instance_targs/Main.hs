-- Hand-written Show instances over parameterized types show their
-- parameters through descriptors (spec/BHC-BRIEF-0008): show and
-- showsPrec, a recursive type, local, imported and bundled (Complex, Array).
-- An imported constructor keeps its field types (Complex Double literals).
import Box
import Data.Array
import Data.Complex

data C a = C a
instance Show a => Show (C a) where
  show (C x) = "C " ++ show x

data Tree a = Leaf | Node (Tree a) a (Tree a)
instance Show a => Show (Tree a) where
  showsPrec _ Leaf = showString "Leaf"
  showsPrec d (Node l x r) =
    showParen (d > 10) $ showString "Node " . showsPrec 11 l . showChar ' ' . showsPrec 11 x . showChar ' ' . showsPrec 11 r

data Two a b = Two a b
instance (Show a, Show b) => Show (Two a b) where
  show (Two a b) = "Two<" ++ show a ++ "," ++ show b ++ ">"

main :: IO ()
main = do
  print (C (1.5 :: Double), C 'z', C (1 :: Int, "s"))
  print [C (Just True)]
  print (Node Leaf (2.5 :: Double) (Node Leaf 3.5 Leaf))
  print (Node Leaf "hi" Leaf)
  print (Two 'q' [1.25 :: Double])
  print ((1 :: Double) :+ 2, (-1.5 :: Double) :+ (-2))
  print (listArray ((0, 0), (1, 1)) "abcd" :: Array (Int, Int) Char)
  print (listArray ('a', 'b') ["x", "y"] :: Array Char String)
  print (box (0.5 :: Double) [1, 2])
  print (Just (box 'c' "de"))
