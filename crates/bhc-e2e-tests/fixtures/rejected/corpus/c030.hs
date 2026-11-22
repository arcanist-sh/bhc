-- expect: error[E0001]: type mismatch: expected `[Char]`, found `Int`
data R = R { a :: Int }
r :: R
r = R { a = "x" }
main :: IO ()
main = print (a r)
