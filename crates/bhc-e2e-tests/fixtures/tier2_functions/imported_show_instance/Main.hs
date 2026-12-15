-- Show instances written by hand in another module: print and show used
-- them (a blank line, or the value's address, before).
import Shape

main :: IO ()
main = do
  print (box 3 4)
  putStrLn (show (box 1 2))
  print (label (0 :: Int, 2 :: Int) 7)
  print (Just (label (1 :: Int, 1 :: Int) 0))
  print [box 5 6]
