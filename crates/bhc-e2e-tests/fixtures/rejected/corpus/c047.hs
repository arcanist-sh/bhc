-- expect: error[E0040]: No instance for `Num (Int, a)`
main :: IO ()
main = print (lookup 1 [1,2])
