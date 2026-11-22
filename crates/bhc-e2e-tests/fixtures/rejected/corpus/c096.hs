-- expect: error[E0040]: No instance for `Num Bool`
main :: IO ()
main = print (negate True)
