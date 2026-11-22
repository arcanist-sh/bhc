-- expect: error[E0040]: No instance for `Floating Int`
main :: IO ()
main = print (sqrt (2 :: Int))
