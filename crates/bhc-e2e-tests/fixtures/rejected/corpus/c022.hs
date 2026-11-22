-- expect: error[E0001]: type mismatch: expected `Int`, found `()`
main :: IO Int
main = putStrLn "x"
