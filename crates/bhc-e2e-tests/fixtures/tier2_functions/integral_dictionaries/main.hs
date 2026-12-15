-- Real and Integral constraints on a type variable are dictionary-passed
-- (BHC-BRIEF-0011): their methods, the Prelude functions defined through
-- them, comparisons through their Ord, and integer literal patterns all use
-- the dictionary, at a user type as at the builtin ones.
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

-- Only quotRem and toInteger: the rest are the class defaults.
instance Integral M where
  quotRem (M a) (M b) = (M (a `quot` b), M (a `rem` b))
  toInteger (M a) = toInteger a

half :: Integral a => a -> a
half x = x `div` 2

avgI :: Integral a => [a] -> a
avgI xs = sum xs `div` fromIntegral (length xs)

ratio :: Real a => a -> a -> Double
ratio x y = realToFrac x / realToFrac y

myGcd :: Integral a => a -> a -> a
myGcd a b = if b == 0 then abs a else myGcd b (a `mod` b)

digits :: Integral a => a -> [a]
digits n
  | n < 10 = [n]
  | otherwise = digits (n `div` 10) ++ [n `mod` 10]

sumTo :: Integral a => a -> a
sumTo n = go 0 n
  where
    go acc 0 = acc
    go acc k = go (acc + k) (k - 1)

collatz :: Integral a => a -> Int
collatz 1 = 0
collatz n = 1 + collatz (if even n then n `div` 2 else 3 * n + 1)

both :: Integral a => a -> (a, Int)
both n = (cnt n, cnt 3)
  where
    cnt 0 = 0
    cnt k = 1 + cnt (k - 1)

classify :: Integral a => a -> String
classify n = case n `mod` 3 of
  0 -> "fizz"
  1 -> "one"
  _ -> "other"

showDiv :: (Show a, Integral a) => a -> a -> String
showDiv x y = show q ++ " r " ++ show r where (q, r) = x `divMod` y

main :: IO ()
main = do
  print (half (7 :: Int), half (M 7), avgI [M 2, M 4, M 9], ratio (M 1) (M 4))
  print (myGcd (M 12) (M 18), myGcd (48 :: Integer) 36, digits (M 507), digits (1234 :: Int))
  print (sumTo (M 4), sumTo (10 :: Int), collatz (M 6), collatz (27 :: Int))
  print (both (M 4), both (5 :: Integer), map classify [M 3, M 4, M 5])
  print (showDiv (M 17) (M 5), showDiv (-17 :: Int) 5, gcd (M 12) (M 8), odd (M 3))
