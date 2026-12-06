-- Recursive local functions (where- and let-bound): self-recursive,
-- mutually recursive, multi-clause with an accumulator, and called from a
-- closure; plus init and last.
main :: IO ()
main = do
  print (triangle (5 :: Int))
  print (sumTo 10 (0 :: Int))
  print (bump [1, 2, 3 :: Int])
  print (sum (bump [10, 20 :: Int]))
  print (sum (shifted 1 [1, 2, 3]))
  print (countdown 4)
  let twice [] = []
      twice (y:ys) = y : y : twice ys
  print (twice [7, 8 :: Int])
  print (last [1, 2, 3 :: Int], init [1, 2, 3 :: Int])
  print (sum (init [5, 6, 7 :: Int]) + last [10, 20 :: Int])
  where
    triangle :: Int -> Int
    triangle 0 = 0
    triangle n = n + triangle (n - 1)
    sumTo :: Int -> Int -> Int
    sumTo 0 acc = acc
    sumTo n acc = sumTo (n - 1) (acc + n)
    bump :: [Int] -> [Int]
    bump [] = []
    bump (y:ys) = (y + 1) : bump ys
    shifted :: Int -> [Int] -> [Int]
    shifted t ys = foldr (\x r -> step t x r) [] ys
    step :: Int -> Int -> [Int] -> [Int]
    step 0 x r = x : r
    step t x r = step (t - 1) (x * 10) r
    countdown :: Int -> [Int]
    countdown 0 = []
    countdown n = n : more n
    more :: Int -> [Int]
    more n = countdown (n - 1)
