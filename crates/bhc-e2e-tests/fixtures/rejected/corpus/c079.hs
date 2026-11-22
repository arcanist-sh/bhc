-- expect: error[E0040]: No instance for `Num (Maybe a)`
main :: IO ()
main = print (Just 1 >>= \x -> x)
