-- expect: error[E0040]: No instance for `RealFrac Int`
main :: IO ()
main = print (truncate (1 :: Int))
