-- (^) at a type the program gives its own Num instance, the class default
-- for (-), fromInteger at each builtin number, and (^) at Double and Float
-- rounding as GHC's repeated squaring does.

data V2 = V2 Int Int deriving Show

instance Num V2 where
  V2 a b + V2 c d = V2 (a + c) (b + d)
  V2 a b * V2 c d = V2 (a * c) (b * d)
  abs = id
  signum = id
  negate (V2 a b) = V2 (negate a) (negate b)
  fromInteger n = V2 (fromInteger n) (fromInteger n)

newtype Poly = Poly [Integer] deriving Show

instance Num Poly where
  Poly xs + Poly ys = Poly (zipLong xs ys)
    where
      zipLong (a:as) (b:bs) = (a + b) : zipLong as bs
      zipLong as [] = as
      zipLong [] bs = bs
  Poly xs * Poly ys = foldr (+) (Poly []) [Poly (replicate i 0 ++ map (x *) ys) | (i, x) <- zip [0 ..] xs]
  negate (Poly xs) = Poly (map negate xs)
  abs = id
  signum = id
  fromInteger n = Poly [n]

main :: IO ()
main = do
  print (V2 2 3 ^ (4 :: Int), V2 1 2 ^ (0 :: Integer), V2 3 4 - V2 1 1)
  print (Poly [1, 2] ^ (3 :: Int), Poly [1, 1] ^ (10 :: Integer))
  print (fromInteger 7 :: Double, fromInteger 7 :: Integer, fromInteger 7 :: Float, fromInteger (2 ^ 70) :: Double)
  print (1.1 ^ (5 :: Int) :: Double, 1.1 ^ (7 :: Int) :: Double, 0.9 ^ (0 :: Int) :: Double)
  print (1.1 ^ (5 :: Int) :: Float, 1.3 ^ (11 :: Integer) :: Float, 3 ^ (40 :: Int) :: Integer)
