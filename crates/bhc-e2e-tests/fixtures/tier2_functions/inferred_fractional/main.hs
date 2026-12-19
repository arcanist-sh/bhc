-- Functions with no signature that use `/` or `recip` are `Fractional`:
-- the constraint was dropped, so `avg [1,2,3,4]` defaulted to `Integer`
-- and printed `2`, `half 5` printed a Double's bits, and `recipPlus 4`
-- crashed.
avg xs = sum xs / fromIntegral (length xs)

half x = x / 2

recipPlus x = recip x + 1

scaled x = x / 2 + 1

ratio x y = (x + y) / (x - y)

main :: IO ()
main = do
  print (avg [1, 2, 3, 4])
  print (avg [1.5, 2 :: Double])
  print (half 5)
  print (half (3 :: Float))
  print (recipPlus 4)
  print (scaled 4)
  print (ratio 3 1)
  print (map half [1, 2, 3])
