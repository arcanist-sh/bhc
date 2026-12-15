-- compare, min, max, gcd and divMod of lambda-bound Integers (a
-- comprehension's generators), and min/max passed as values, go
-- through the Integer operations, not the bignums' addresses.
main :: IO ()
main = do
  let xs = [1, -2, 10 ^ 25, 1] :: [Integer]
  print [compare x y | x <- xs, y <- xs]
  print [compare x y | x <- ([1, (-2), (10 ^ 25)] :: [Integer]), y <- ([1, (-2)] :: [Integer])]
  print (map (\x -> compare x (-2)) xs, [max x y | x <- xs, y <- take 2 xs])
  let ys = [12, -18, 10 ^ 25] :: [Integer]
  print [gcd x y | x <- ys, y <- ys]
  print [divMod x y | x <- ys, y <- take 2 ys]
  print (foldr min 0 ys, foldr max 0 ys, foldl1 min ys, foldr1 max ys)
  print (foldr min "zz" ["b", "a"], foldl1 max [(2, 'a'), (2, 'b'), (1, 'z')])
