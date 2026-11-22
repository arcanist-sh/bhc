-- expect: error[E0001]: type mismatch: expected `Int`, found `[Char]`
f :: Int -> Int
f x | x > 0 = "pos"
    | otherwise = 0
main :: IO ()
main = print (f 1)
