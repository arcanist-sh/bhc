-- expect: error[E0040]: No instance for `Num Bool`
main :: IO ()
main = print [x | x <- [1,2], x]
