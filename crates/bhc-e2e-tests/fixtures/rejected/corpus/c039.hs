-- expect: error[E0040]: No instance for `Enum [Char]`
main :: IO ()
main = print (succ "x")
