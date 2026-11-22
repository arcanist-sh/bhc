-- expect: error[E0040]: No instance for `Num [a]`
main :: IO ()
main = print (zip [1] 2)
