-- expect: error[E0040]: No instance for `Num Bool`
main :: IO ()
main = print (case 1 of { True -> 1; _ -> 2 })
