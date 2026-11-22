-- expect: error[E0005]: too many arguments in pattern
data T = A Int
main :: IO ()
main = case A 1 of A x y -> print x
