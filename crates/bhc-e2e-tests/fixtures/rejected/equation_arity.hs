-- Equations of one function with different numbers of arguments are an
-- error, as in GHC: `f = id` was accepted after `f 0 = 1` (#97).
f :: Int -> Int
f 0 = 1
f = id

main :: IO ()
main = print (f 2)
