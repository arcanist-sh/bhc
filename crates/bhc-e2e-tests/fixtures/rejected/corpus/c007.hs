-- expect: error[E0040]: No instance for `Num Bool`
main :: IO ()
main = print (if 1 then 2 else 3)
