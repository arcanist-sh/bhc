-- expect: error[E0006]: No instance for `Num (t Int)` in `main`
main :: IO ()
main = print (fmap (+1) 1)
