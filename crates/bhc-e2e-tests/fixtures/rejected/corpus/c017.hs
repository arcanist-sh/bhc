-- expect: error[E0001]: type mismatch: expected `(Int, Int)`, found `(a, b, c)`
f :: (Int, Int) -> Int
f (a, b, c) = a
main :: IO ()
main = print (f (1,2))
