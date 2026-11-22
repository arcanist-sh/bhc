-- expect: error[E0040]: No instance for `Show (a -> [Char])`
main :: IO ()
main = print (show)
