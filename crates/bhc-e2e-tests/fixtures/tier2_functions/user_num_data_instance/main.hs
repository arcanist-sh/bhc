-- Num and Fractional instances on a data type: the methods, literals at the
-- type (fromInteger / fromRational), the class defaults for `-` and `recip`,
-- and sum/product. The builtin arithmetic ran on the constructors before.
data V = V { vx :: Double, vy :: Double } deriving (Show, Eq)

instance Num V where
  V a b + V c d = V (a + c) (b + d)
  V a b * V c d = V (a * c) (b * d)
  abs (V a b) = V (abs a) (abs b)
  signum (V a b) = V (signum a) (signum b)
  fromInteger n = V (fromInteger n) (fromInteger n)
  negate (V a b) = V (negate a) (negate b)

instance Fractional V where
  V a b / V c d = V (a / c) (b / d)
  fromRational r = V (fromRational r) (fromRational r)

data P = P Int Int deriving Show

instance Num P where
  P a b + P c d = P (a + c) (b + d)
  P a b * P c d = P (a * c) (b * d)
  abs (P a b) = P (abs a) (abs b)
  signum (P a b) = P (signum a) (signum b)
  fromInteger n = P (fromInteger n) (fromInteger n)
  P a b - P c d = P (a - c) (b - d)

norm1 :: V -> Double
norm1 (V a b) = abs a + abs b

main :: IO ()
main = do
  print (V 1 2 + V 3 4, V 1 2 * 2, negate (V 1 1), V 1 2 - V 0 1)
  print (abs (V (-1) 2), signum (V (-3) 0), 3 + V 1 1)
  print (sum [V 1 2, V 3 4], product [V 1 2, V 3 4])
  print (V 1 2 / V 2 4, V 3 3 / 2, recip (V 2 4))
  print (V 1 1 * 0.5, 1.5 + V 1 1, norm1 (V 1 2 - 5))
  print (P 1 2 + 3, negate (P 1 (-2)), P 5 5 - P 1 2, sum [P 1 1, P 2 2])
  print (V 1 2 + V 3 4 == V 4 6, sum [1, 2, 3 :: Int], product [1.5, 2 :: Double])
