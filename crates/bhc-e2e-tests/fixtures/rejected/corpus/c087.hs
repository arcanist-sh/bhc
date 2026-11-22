-- expect: error[E0040]: No instance for `Num (a, b)`
main :: IO ()
main = print (let (a, b) = 1 in a)
