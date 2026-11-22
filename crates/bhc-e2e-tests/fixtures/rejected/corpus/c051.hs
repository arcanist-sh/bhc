-- expect: error[E0040]: No instance for `Num [Char]`
main :: IO ()
main = print (read 3 :: Int)
