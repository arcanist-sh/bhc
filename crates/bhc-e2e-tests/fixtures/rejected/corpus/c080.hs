-- expect: error[E0006]: No instance for `Num (t (a b))` in `main`
main :: IO ()
main = print (sequence 1)
