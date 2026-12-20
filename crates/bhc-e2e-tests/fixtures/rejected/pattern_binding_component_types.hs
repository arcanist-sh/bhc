-- `d` is the rest of a list of `Bool` and an `Int`. The variables of a pattern
-- binding were not held to the types of the right-hand side, so this compiled
-- and crashed.
f :: Int -> Int
f n = length c
 where
  (c, d) = (True : d, 3 :: Int)

main :: IO ()
main = print (f 1)
