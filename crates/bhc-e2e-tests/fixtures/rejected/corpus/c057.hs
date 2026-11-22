-- expect: error[E0002]: infinite type: type variable `a` occurs in `a -> b`
main :: IO ()
main = print (let f x = x x in 1)
