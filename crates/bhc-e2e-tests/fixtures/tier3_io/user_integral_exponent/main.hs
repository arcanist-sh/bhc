-- `(^)` and `(^^)` whose exponent has the program's own `Integral`
-- instance (or base's `Natural`): the exponent is converted by its
-- `toInteger`. Codegen's `^` took the constructor for a machine word, and
-- `3 ^ D 4` crashed.
import Data.Word
import Numeric.Natural

newtype N = N Int deriving (Show, Eq, Ord)
instance Num N where
  N a + N b = N (a + b)
  N a * N b = N (a * b)
  N a - N b = N (a - b)
  abs (N a) = N (abs a)
  signum (N a) = N (signum a)
  fromInteger = N . fromInteger
instance Real N where toRational (N a) = toRational a
instance Enum N where
  toEnum = N
  fromEnum (N a) = a
instance Integral N where
  toInteger (N a) = toInteger a
  quotRem (N a) (N b) = let (q, r) = quotRem a b in (N q, N r)

data D = D Integer deriving (Show, Eq, Ord)
instance Num D where
  D a + D b = D (a + b)
  D a * D b = D (a * b)
  D a - D b = D (a - b)
  abs (D a) = D (abs a)
  signum (D a) = D (signum a)
  fromInteger = D
instance Real D where toRational (D a) = toRational a
instance Enum D where
  toEnum = D . toInteger
  fromEnum (D a) = fromInteger a
instance Integral D where
  toInteger (D a) = a
  quotRem (D a) (D b) = let (q, r) = quotRem a b in (D q, D r)

main :: IO ()
main = do
  print (2 ^ N 10 :: Int)
  print (3 ^ D 4 :: Integer)
  print (2.5 ^ D 2 :: Double)
  print (N 3 ^ D 3)
  print (D 2 ^ N 5)
  print (2 ^ (5 :: Natural) :: Int)
  print (2 ^ (7 :: Word8) :: Int)
  print (2 ^^ D 3 :: Double, 2 ^^ negate (D 2) :: Double)
