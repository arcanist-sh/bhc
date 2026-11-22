-- expect: error[E0001]: type mismatch: expected `[Char]`, found `Char`
main :: IO ()
main = print ("a" ++ 'b')
