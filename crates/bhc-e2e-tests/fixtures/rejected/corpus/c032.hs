-- expect: error[E0001]: type mismatch: expected `[Char]`, found `Int`
newtype N = N Int
main :: IO ()
main = case N 1 of N s -> putStrLn s
