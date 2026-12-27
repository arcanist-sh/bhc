module Main where
f :: Int -> String
f n = max (show n) ++ sum ++ negate 'c'
  where
    max s = s ++ "!"
    sum = "sum"
    negate c = [c, c]
    show k = replicate k 'x'
g :: Int -> (Int, String)
g n = let { truncate s = take n s; lookup a = a + n; length = 5 } in (lookup length, truncate "abcdef")
main :: IO ()
main = putStrLn (f 3) >> print (g 2)
