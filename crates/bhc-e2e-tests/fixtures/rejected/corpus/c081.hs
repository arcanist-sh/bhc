-- expect: error[E0006]: No instance for `Num (t a)` in `main`
main :: IO ()
main = print (traverse Just 1)
