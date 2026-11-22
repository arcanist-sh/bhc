-- expect: error[E0040]: No instance for `Num Bool`
main :: IO ()
main = print (max True 1)
