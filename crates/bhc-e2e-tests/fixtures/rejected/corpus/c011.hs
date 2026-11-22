-- expect: error[E0040]: No instance for `Num (a -> b)`
main :: IO ()
main = print (map 1 [1,2])
