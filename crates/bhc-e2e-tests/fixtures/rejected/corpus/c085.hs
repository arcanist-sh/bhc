-- expect: error[E0012]: conflicting definitions for `f`
f :: Int
f = 1
f = 2
main :: IO ()
main = print f
