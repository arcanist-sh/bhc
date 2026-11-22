-- expect: error[E0001]: type mismatch: expected `Int`, found `Bool`
main :: IO ()
main = print (either id id (Left 1 :: Either Int Bool))
