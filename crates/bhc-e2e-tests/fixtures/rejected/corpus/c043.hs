-- expect: error[E0040]: No instance for `Fractional Int`
main :: IO ()
main = print ((2 :: Int) / 3)
