-- Fractional at a type variable takes the caller's dictionary
-- (spec/BHC-BRIEF-0011): its own methods, its Num superclass, literals,
-- sum and fromIntegral all use the caller's number type, for builtin and
-- user instances alike.

-- A user instance that defines only `recip` (`/` is the class default).
newtype Q = Q (Integer, Integer)

instance Show Q where
  show (Q (a, b)) = show a ++ "/" ++ show b

norm :: Integer -> Integer -> Q
norm a b = let g = gcd a b in Q (a `div` g, b `div` g)

instance Num Q where
  Q (a, b) + Q (c, d) = norm (a * d + c * b) (b * d)
  Q (a, b) * Q (c, d) = norm (a * c) (b * d)
  negate (Q (a, b)) = Q (negate a, b)
  abs (Q (a, b)) = Q (abs a, b)
  signum (Q (a, _)) = Q (signum a, 1)
  fromInteger n = Q (n, 1)

instance Fractional Q where
  recip (Q (a, b)) = norm b a
  fromRational _ = Q (0, 1)

-- An instance whose context takes a dictionary.
data V a = V a a deriving Show

instance Num a => Num (V a) where
  V a b + V c d = V (a + c) (b + d)
  V a b * V c d = V (a * c) (b * d)
  negate (V a b) = V (negate a) (negate b)
  abs (V a b) = V (abs a) (abs b)
  signum (V a b) = V (signum a) (signum b)
  fromInteger n = V (fromInteger n) (fromInteger n)

instance Fractional a => Fractional (V a) where
  V a b / V c d = V (a / c) (b / d)
  fromRational r = V (fromRational r) (fromRational r)

-- A class method with its own Fractional constraint.
class Container f where
  mean :: Fractional a => f a -> a

newtype Box a = Box [a]

instance Container Box where
  mean (Box xs) = sum xs / fromIntegral (length xs)

avg :: Fractional a => [a] -> a
avg xs = sum xs / fromIntegral (length xs)

halve :: Fractional a => a -> a
halve x = x / 2

lerp :: Fractional a => a -> a -> a -> a
lerp t x y = x + t * (y - x)

third :: Fractional a => a -> a
third x = x * 0.5 / 1.5

scaled :: Fractional a => a -> [a] -> [a]
scaled k xs = map step xs
  where
    step y = y / k + 0.25

main :: IO ()
main = do
  print (avg [1, 2, 3, 4 :: Double], avg [Q (1, 2), Q (1, 3)], halve (Q (3, 4)))
  print (V 1 2 / V 4 8 :: V Double, recip (V 2 4 :: V Double))
  print (mean (Box [1, 2, 3, 4 :: Double]), mean (Box [V 1 2, V 3 4 :: V Double]))
  print (lerp 0.5 (V 0 10) (V 10 20 :: V Double), lerp 0.25 2 (6 :: Double))
  print (third (V 3 6 :: V Double), third (9 :: Double))
  print (scaled 2 [1, 3 :: Double], scaled (V 2 4) [V 2 4 :: V Double])
