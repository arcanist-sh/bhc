-- expect: error[E0040]: No instance for `Num (IO a)`
main :: IO ()
main = do
  x <- 3
  print x
