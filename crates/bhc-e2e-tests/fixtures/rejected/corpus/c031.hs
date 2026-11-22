-- expect: error[E0003]: cannot find `b` in this scope
data R = R { a :: Int }
main :: IO ()
main = print (b (R 1))
