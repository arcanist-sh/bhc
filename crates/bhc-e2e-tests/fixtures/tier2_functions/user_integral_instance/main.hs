-- A user Integral instance's methods are used at its type, with the class
-- defaults for those it leaves out, and so are the conversions and the
-- Prelude functions defined through Integral (even, odd, gcd, lcm).
data M = M Int deriving (Eq, Ord, Show)

instance Num M where
  M a + M b = M (a + b)
  M a * M b = M (a * b)
  negate (M a) = M (negate a)
  abs (M a) = M (abs a)
  signum (M a) = M (signum a)
  fromInteger n = M (fromInteger n)

instance Real M where
  toRational (M a) = toRational a

instance Enum M where
  toEnum = M
  fromEnum (M a) = a

instance Integral M where
  quotRem (M a) (M b) = (M (a `quot` b), M (a `rem` b))
  toInteger (M a) = toInteger a


newtype Small = Small Int deriving (Eq, Ord, Show)

instance Num Small where
  Small a + Small b = Small ((a + b) `mod` 100)
  Small a * Small b = Small ((a * b) `mod` 100)
  negate (Small a) = Small ((100 - a) `mod` 100)
  abs = id
  signum _ = Small 1
  fromInteger n = Small (fromInteger (n `mod` 100))

instance Real Small where
  toRational (Small a) = toRational a

instance Enum Small where
  toEnum = Small
  fromEnum (Small a) = a

instance Integral Small where
  quotRem (Small a) (Small b) = (Small (a `quot` b), Small (a `rem` b))
  toInteger (Small a) = toInteger a

main :: IO ()
main = do
  print (toInteger (M 7), M 47 `quot` M 10, M 47 `rem` M 10)
  print (M (-7) `div` M 2, M (-7) `mod` M 2, M (-7) `divMod` M 2, M (-7) `quotRem` M 2)
  print (toRational (M 3), fromIntegral (M 42) :: Double, realToFrac (M 3) :: Double)
  print (toInteger (Small 99 + Small 5), fromIntegral (Small 42) :: Integer, Small 47 `div` Small 10)
  print (even (M 4), odd (M 4), gcd (M 12) (M 18), lcm (M 4) (M 6))
