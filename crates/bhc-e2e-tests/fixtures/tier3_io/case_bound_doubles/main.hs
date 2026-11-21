-- Arithmetic and comparison on Double fields bound by a `case` alternative
-- or a lambda pattern. The variables carry no type in Core, so `w * h`
-- multiplied the bits as integers (0.0) and two negative doubles compared
-- in reverse.
{-# LANGUAGE LambdaCase #-}
data S = C Double | R Double Double | T Double Double Double

area :: S -> Double
area s = case s of
  C r -> 3 * r * r
  R w h -> w * h
  T a b c -> let p = (a + b + c) / 2 in sqrt (p * (p - a) * (p - b) * (p - c))

area' :: S -> Double
area' = \case
  C r -> r
  R w h -> w + h - w / h
  T a b c -> negate a + abs b - c

cmp :: S -> (Bool, Bool, Bool, Ordering, Double, Double)
cmp s = case s of
  R w h -> (w < h, w == h, w >= h, compare w h, max w h, min w h)
  _ -> (False, False, False, EQ, 0, 0)

swap :: (Double, Double) -> Double
swap = \(w, h) -> h - w

main :: IO ()
main = do
  print (area (R 2 3), area (C 1), area (T 3 4 5))
  print (area' (R 2 4), area' (T 1 (-2) 3))
  print (cmp (R (-2) (-1)), cmp (R 1.5 1.5), cmp (R 2 (-3)))
  print (swap (2, 5.5))
