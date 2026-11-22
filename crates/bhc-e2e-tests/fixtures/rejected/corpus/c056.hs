-- expect: error[E0040]: No instance for `Show (a -> Int)`
main :: IO ()
main = print (fromEnum)
