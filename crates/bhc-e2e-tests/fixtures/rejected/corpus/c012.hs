-- expect: error[E0001]: type mismatch: expected `a b`, found `Bool`
main :: IO ()
main = print (foldr (+) 0 True)
