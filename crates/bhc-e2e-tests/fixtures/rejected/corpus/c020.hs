-- expect: error[E0040]: No instance for `Num [Char]`
main :: IO ()
main = return 1 >>= putStrLn
