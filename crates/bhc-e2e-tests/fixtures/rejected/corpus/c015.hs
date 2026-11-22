-- expect: error[E0040]: No instance for `Num Bool`
f :: Bool -> Int
f True = 1
f 0 = 2
main :: IO ()
main = print (f True)
