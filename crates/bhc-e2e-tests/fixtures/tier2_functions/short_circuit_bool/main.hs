-- `||` and `&&` evaluate their right operand only when needed, and `and`/
-- `or` read comparison results (not only `True`/`False` constructors).
isEven', isOdd' :: Int -> Bool
isEven' n = n == 0 || isOdd' (n - 1)
isOdd' n = n /= 0 && isEven' (n - 1)

reaches :: Int -> Bool
reaches n = n == 0 || (n > 0 && reaches (n - 1))

main :: IO ()
main = do
  print (True || undefined, False && undefined)
  print (map isEven' [0, 3, 10], filter isOdd' [1 .. 6])
  print (reaches 5, reaches (-1))
  print (filter (\x -> x > 2 && even x || x == 1) [1 .. 8 :: Int])
  print (and [1 == (1 :: Int)], or [False, 2 > (1 :: Int)], and (map (> (0 :: Int)) [1, 2, -3]))
  print (or (map even [1, 3, 5 :: Int]), and [] || or [False], all even [2, 4 :: Int] && any odd [1 :: Int])
