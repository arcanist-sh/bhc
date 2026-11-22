-- expect: error[E0001]: type mismatch: expected `Int`, found `Char`
main :: IO ()
main = print (replicate 'a' 3)
