-- expect: error[E0001]: type mismatch: expected `Bool`, found `Int`
f :: Int -> Bool
f x = x
main :: IO ()
main = print (f 1)
