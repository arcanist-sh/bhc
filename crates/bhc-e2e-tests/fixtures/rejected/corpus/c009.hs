-- expect: error[E0001]: type mismatch: expected `Char`, found `Bool`
main :: IO ()
main = print [True, 'c']
