-- A local recursive group of one value and functions that refer back to it:
-- the value is the value, not a producer of it.
tops :: Int -> Int
tops n = length a
  where
    a = map f [0 .. n]
    f i = i + 1

consts :: Int -> [Int]
consts n = a
  where
    a = map f [0 .. n]
    f _ = length (take 0 a)

table :: Int -> (Int, [Int])
table n = (look 2, a)
  where
    a = [i * i | i <- [0 .. n]]
    look k = a !! k + size
    size = length a

main :: IO ()
main = do
  print (tops 3)
  print (consts 2)
  print (table 4)
