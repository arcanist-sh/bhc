module Main where
data P = P Int Int
~(P a b) = P 1 2
!(P c d) |+| n = P (c + n) (d + n)
~(x, y) |> f = f x y
P e _ |- k = e - k
[z, y2] = [7, 8 :: Int]
main :: IO ()
main = do
  print (a, b, z + y2)
  case P 1 2 |+| 3 of P p q -> print (p, q)
  print ((1 :: Int, 2) |> (+))
  print (P 9 1 |- 2)
