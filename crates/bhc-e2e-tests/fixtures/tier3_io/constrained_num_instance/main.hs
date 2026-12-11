import Data.Complex

-- User Num instances whose context is numeric (`Num a =>`, `RealFloat a =>`),
-- and base's Complex, which is one.
data V a = V !a !a deriving Show

instance Num a => Num (V a) where
  V a b + V c d = V (a + c) (b + d)
  V a b * V c d = V (a * c) (b * d)
  abs (V a b) = V (abs a) (abs b)
  signum (V a b) = V (signum a) (signum b)
  fromInteger n = V (fromInteger n) (fromInteger n)
  negate (V a b) = V (negate a) (negate b)

data W a = W a a deriving Show

instance RealFloat a => Num (W a) where
  W a b + W c d = W (a + c) (b + d)
  W a b * W c d = W (a * c) (b * d)
  abs (W a b) = W (abs a) (abs b)
  signum (W a b) = W (signum a) (signum b)
  fromInteger n = W (fromInteger n) (fromInteger n)
  negate (W a b) = W (negate a) (negate b)

main :: IO ()
main = do
  print (V 1 2 + V 3 4 :: V Int)
  print (V 1.5 2 * V 3 4 :: V Double)
  print (V 1 2 - 5 :: V Int)
  print (W 1 2 + W 3 4 :: W Double)
  let z = (1 :+ 2) * (3 :+ 4) :: Complex Double
  print (z, realPart z, imagPart z, magnitude (3 :+ 4 :: Complex Double))
  print ((1 :+ 2) + (3 :+ 4) :: Complex Double, negate (1 :+ (-1)) :: Complex Double)
