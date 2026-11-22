-- expect: error[E0001]: type mismatch: expected `Int`, found `Bool`
data R = R { a :: Int }
main :: IO ()
main = print (a (R True))
