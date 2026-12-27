{-# LANGUAGE FunctionalDependencies, FlexibleInstances, FlexibleContexts, UndecidableInstances #-}
module Main where
class Monoid v => Meas v a | a -> v where
  ms :: a -> v
newtype E a = E a deriving Show
instance Meas [Int] (E Int) where ms (E a) = [a]
instance Meas v a => Meas v [a] where ms = mconcat . map ms
instance Meas v a => Meas v (Maybe a) where ms = maybe mempty ms
data N v a = N v a a deriving Show
node :: Meas v a => a -> a -> N v a
node a b = N (ms a `mappend` ms b) a b
(<+>) :: Meas v a => a -> v -> v
a <+> v = ms a `mappend` v
three :: Monoid v => v -> v -> v -> v
three a b c = a `mappend` b `mappend` c
four :: Monoid v => v -> v -> v
four = mappend
newtype D a = D (a, a) deriving Show
instance Monoid a => Semigroup (D a) where D (a, b) <> D (c, d) = D (mappend a c, mappend b d)
instance Monoid a => Monoid (D a) where { mempty = D (mempty, mempty); mappend = (<>) }
main :: IO ()
main = do
  print (node (E 1) (E (2 :: Int)))
  print (E (1 :: Int) <+> [3], three "a" "b" "c", four [1] [2 :: Int], foldr mappend mempty ["x", "y"])
  print (ms [E 1, E (2 :: Int)], mappend (D ("a", "b")) (D ("c", "d")), mconcat [D ("a", "b"), mempty])
