-- expect: error[E0040]: No instance for `Num (Maybe Int)`
main :: IO ()
main = print (Just 1 == 1)
