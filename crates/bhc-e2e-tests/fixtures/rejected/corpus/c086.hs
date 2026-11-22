-- expect: error[E0003]: cannot find `x` in this scope
main :: IO ()
main = print x where y = 1
