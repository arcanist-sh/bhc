-- expect: error[E0001]: type mismatch: expected `T`, found `Bool`
data T = A | B
f :: T -> Int
f A = 1
f True = 2
main :: IO ()
main = print (f A)
