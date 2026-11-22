-- expect: error[E0001]: type mismatch: expected `Maybe`, found `[]`
f :: Maybe Int -> Int
f (Just x) = x
f [] = 0
main :: IO ()
main = print (f Nothing)
