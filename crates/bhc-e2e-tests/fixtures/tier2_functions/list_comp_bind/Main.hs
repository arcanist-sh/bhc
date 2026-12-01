-- A list comprehension with a refutable pattern, bound through `return`
-- (#180): its element type was never inferred and the list printed as an
-- address.
main :: IO ()
main = do
  print [x | Just x <- [Just 1, Nothing, Just (3 :: Int)]]
  xs <- return [x | Just x <- [Just 1, Nothing, Just (3 :: Int)]]
  print xs
  ps <- return [(k, v) | (k, Just v) <- [(1 :: Int, Just 'a'), (2, Nothing), (3, Just 'c')]]
  print ps
