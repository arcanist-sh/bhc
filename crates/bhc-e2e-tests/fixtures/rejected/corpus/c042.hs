-- expect: error[E0040]: No instance for `Integral Double`
main :: IO ()
main = print (mod 3.0 2.0)
