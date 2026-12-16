-- `fromIntegral`/`realToFrac` from a builtin number to a type with its own
-- `Num`/`Fractional` instance go through that instance's
-- `fromInteger`/`fromRational`.
newtype Cents = Cents Integer deriving Show

instance Num Cents where
  Cents a + Cents b = Cents (a + b)
  Cents a * Cents b = Cents (a * b)
  abs (Cents a) = Cents (abs a)
  signum (Cents a) = Cents (signum a)
  negate (Cents a) = Cents (negate a)
  fromInteger = Cents

data Frac = Frac Rational deriving Show

instance Num Frac where
  Frac a + Frac b = Frac (a + b)
  Frac a * Frac b = Frac (a * b)
  abs (Frac a) = Frac (abs a)
  signum (Frac a) = Frac (signum a)
  negate (Frac a) = Frac (negate a)
  fromInteger = Frac . fromInteger

instance Fractional Frac where
  fromRational = Frac
  recip (Frac a) = Frac (recip a)

main :: IO ()
main = do
  print (fromIntegral (42 :: Int) :: Cents)
  print (fromIntegral (7 :: Integer) + (1 :: Cents))
  print (realToFrac (0.5 :: Double) :: Frac)
  print (realToFrac (0.25 :: Float) :: Frac)
  print (fromIntegral (5 :: Int) :: Double, realToFrac (1.5 :: Float) :: Double)
