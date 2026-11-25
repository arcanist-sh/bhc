-- `^` in a class-polymorphic function: its exponent stays integral in the
-- function's Double copy (it counted down from 3.0 and never stopped), and a
-- fractional constant in the generic body compiles (colour's
-- Data.Colour.CIE).
p :: Floating a => a -> a
p x = x ^ 3

lightness :: (Ord a, Floating a) => a -> a
lightness y | (6/29)^3 < y = 116*y**(1/3) - 16
            | otherwise = (29/3)^3*y

transform :: (Ord a, Floating a) => a -> a
transform fa | fa > delta = fa^3
             | otherwise = (fa - 16/116)*3*delta^2
  where delta = 6/29

sq :: Num a => a -> a
sq v = v ^ 2

main :: IO ()
main = do
  print (p (1.5 :: Double), p (2 :: Float))
  print (lightness (0.5 :: Double), lightness (0.001 :: Double))
  print (transform (0.5 :: Double), transform (0.1 :: Double))
  print (sq (3 :: Integer) * 10 ^ 20, sq (2.5 :: Double), sq (7 :: Int))
