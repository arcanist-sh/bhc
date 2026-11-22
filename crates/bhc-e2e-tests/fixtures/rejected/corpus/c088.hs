-- expect: error[E0001]: type mismatch: expected `Int`, found `Bool`
f :: Int -> Int
f x | x = 1
    | otherwise = 2
main :: IO ()
main = print (f 1)
