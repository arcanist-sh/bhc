-- `fromInteger` in a Num-polymorphic body, used at Int and at Double.
conv :: Num a => Integer -> a
conv n = fromInteger n + 1

twice :: Num a => Integer -> (a, a)
twice n = (fromInteger n, fromInteger (n * 2))

main :: IO ()
main = do
  print (conv 5 :: Int)
  print (twice 7 :: (Int, Int))
  print (conv 5 :: Double)
  print (twice (2 ^ 40) :: (Integer, Integer))
