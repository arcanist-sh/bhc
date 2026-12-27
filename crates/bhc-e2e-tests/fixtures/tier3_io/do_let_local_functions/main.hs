module Main where
-- local functions of a do-block let, with clauses, guards and wheres
main :: IO ()
main = do
  let classify :: Int -> String
      classify n
        | small n = "small"
        | even' n = "even"
        where
          small 0 = True
          small 1 = True
          small _ = False
          even' k = k `mod` 2 == 0
      classify n = "odd " ++ show n
      pairs = [(a, b) | a <- [1 .. 3 :: Int], let { twice 1 = 10; twice k = k * 2 }, let b = twice a]
      (lo, hi) = (pick 0, pick 5)
        where
          pick 0 = 'l'
          pick _ = 'h'
      total xs | null xs = 0 | big = 100 | otherwise = s
        where
          s = sum xs
          big = s > 50
  mapM_ (putStrLn . classify) [0, 1, 2, 3, 4]
  print pairs
  print (lo, hi)
  print (map total [[], [1, 2], [30, 40 :: Int]])
