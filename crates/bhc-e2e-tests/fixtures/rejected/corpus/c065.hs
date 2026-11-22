-- expect: error[E0001]: type mismatch: expected `a -> Maybe a`, found `Int`
main :: IO ()
main = print (Just :: Int)
