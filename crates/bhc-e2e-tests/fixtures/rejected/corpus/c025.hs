-- expect: error[E0002]: infinite type: type variable `a` occurs in `[a]`
g :: [a] -> a
g xs = xs
main :: IO ()
main = print (g [1::Int])
