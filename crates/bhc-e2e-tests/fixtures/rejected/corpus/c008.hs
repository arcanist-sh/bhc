-- expect: error[E0040]: No instance for `Num [Char]`
main :: IO ()
main = print (if True then 2 else "x")
