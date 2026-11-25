-- A function without a signature that uses numeric literals is generalized
-- over its class-constrained type, as in Haskell (#187): it works, with the
-- right values, at Int, Double and Integer alike. A pattern binding keeps
-- the monomorphism restriction and defaults.
g a = a + 1

h a y = (a - 1) * y

f a = 1 - a

neg a = a < 0

lerp a x y = x + (1 - a) * y

mod1 x | pf < 0 = pf + 1
       | otherwise = pf
  where
    (_, pf) = properFraction x

x = 1 + 2

main :: IO ()
main = do
  print (g (0.5 :: Double), g (2 :: Int), g (10 ^ 20 :: Integer))
  print (h 0.5 (4 :: Double), f (0.25 :: Double))
  print (neg (0.25 :: Double), neg (-1 :: Int))
  print (lerp 0.5 1 (4 :: Double), lerp 2 3 (4 :: Int))
  print (mod1 (-0.25 :: Double), mod1 (3.75 :: Double))
  print x
