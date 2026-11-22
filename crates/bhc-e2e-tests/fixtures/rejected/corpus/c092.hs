-- expect: error[E0040]: No instance for `RealFrac [Char]`
main :: IO ()
main = print (round "x")
