-- expect: error[E0001]: type mismatch: expected `[Char]`, found `Int`
main :: IO ()
main = print ("x" :: Int)
