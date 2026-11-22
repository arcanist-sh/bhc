-- expect: error[E0001]: type mismatch: expected `Int`, found `a -> Int`
f :: Int -> Int
f = \x y -> x
main :: IO ()
main = print (f 1)
