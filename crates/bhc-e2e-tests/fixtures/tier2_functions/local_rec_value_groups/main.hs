newtype Box = Box (Int -> [Int])

alt :: Box -> Box -> Box
alt (Box f) (Box g) = Box (\n -> if n <= 0 then [] else f n ++ g (n - 1))

run :: Box -> Int -> [Int]
run (Box h) = h

main :: IO ()
main = do
  print (take 5 xs)
  let p = 'a' : q
      q = 'b' : p
  putStrLn (take 7 q)
  print (run b1 3, run b2 4)
  where
    xs = 1 : ys
    ys = 2 : xs :: [Int]
    b1 = alt (Box (\n -> [n])) b2
    b2 = alt (Box (\n -> [n * 10])) b1
