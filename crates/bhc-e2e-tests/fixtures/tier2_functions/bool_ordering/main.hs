data E = Lit Int deriving Eq
main :: IO ()
main = do
  print (max (1 == (1::Int)) False, min (3 > (2::Int)) True, compare (1 == (1::Int)) False)
  print (maximum [Lit 1 == Lit 1, False], maximum [Lit 1 == Lit 2, True], minimum [2 < (1::Int), True])
  print (max (Lit 1 == Lit 2) (2 > (1::Int)))
