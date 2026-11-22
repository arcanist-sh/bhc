-- expect: error[E0001]: type mismatch: expected `a b`, found `Int`
main :: IO ()
main = print (pure 1 :: Int)
