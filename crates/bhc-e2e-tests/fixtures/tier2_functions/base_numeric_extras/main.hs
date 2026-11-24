-- properFraction, polymorphic recip, unzip3, foldl1', mappend defaulting to
-- a Semigroup's <>, a list pattern binding in where, and an infix
-- definition whose left operand is an as-pattern.
import qualified Data.List

data C = C Int deriving Show
instance Semigroup C where
  C a <> C b = C (a + b)
instance Monoid C where
  mempty = C 0

mod1 :: Double -> Double
mod1 x | pf < 0 = pf + 1
       | otherwise = pf
  where
    (_, pf) = properFraction x

rc :: Fractional a => a -> a
rc a = recip a

f :: Int -> (Int, Int, Int)
f n = (x, y, z)
  where
    [x, y, z] = take 3 [n ..]

data P = P Int Int
over :: P -> P -> Int
c0@(P a _) `over` (P b _) = a + b + (case c0 of P _ q -> q)

main :: IO ()
main = do
  print (mod1 3.25, mod1 (-0.75), mod1 2)
  print (properFraction (-2.25 :: Double) :: (Int, Double))
  print (rc (4 :: Double), rc (0.5 :: Float), recip (8 :: Double))
  print (unzip3 [(1 :: Int, "x", True), (2, "y", False)])
  print (Data.List.foldl1' (+) [1, 2, 3 :: Int])
  print (C 1 `mappend` C 2, foldl1 mappend [C 1, C 2, C 3], mconcat [C 4, C 5])
  print (f 5)
  print (P 1 2 `over` P 3 4)
