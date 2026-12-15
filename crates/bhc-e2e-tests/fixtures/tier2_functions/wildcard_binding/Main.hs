-- A wildcard binding `_ = e` in a do-block let, a let expression and a
-- where clause.
main :: IO ()
main = do
  let _ = 3 :: Int
  print (let _ = 4 :: Int in 5 :: Int)
  print f
  where
    _ = 9 :: Int
    f = 6 :: Int
