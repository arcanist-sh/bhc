-- expect: error[E0040]: No instance for `Num ()`
main :: IO ()
main = print (() == 1)
