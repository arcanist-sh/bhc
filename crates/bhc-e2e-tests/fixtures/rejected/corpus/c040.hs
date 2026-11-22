-- expect: error[E0040]: No instance for `Integral Double`
main :: IO ()
main = print (div 1.5 2)
