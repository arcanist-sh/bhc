-- expect: error[E0040]: No instance for `Num [Char]`
main :: IO ()
main = mapM_ putStrLn [1,2]
