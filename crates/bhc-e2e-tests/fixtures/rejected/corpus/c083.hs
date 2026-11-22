-- expect: error[E0040]: No instance for `Semigroup Bool`
main :: IO ()
main = print (True <> False)
