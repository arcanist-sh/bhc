-- expect: error[E0040]: No instance for `Num [Char]`
main :: IO ()
main = print (words 3)
