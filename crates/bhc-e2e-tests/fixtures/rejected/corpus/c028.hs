-- expect: error[E0001]: type mismatch: expected `Int`, found `Char`
data T = A Int
x :: T
x = A 'c'
main :: IO ()
main = print 1
