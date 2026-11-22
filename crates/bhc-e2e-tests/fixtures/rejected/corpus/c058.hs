-- expect: error[E0040]: No instance for `Num (a, b)`
main :: IO ()
main = print ((\(x, y) -> x) 1)
