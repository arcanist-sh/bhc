-- expect: error[E0040]: No instance for `Num [(a b)]`
main :: IO ()
main = print (sequence 1)
