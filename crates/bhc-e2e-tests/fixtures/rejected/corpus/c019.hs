-- expect: error[E0001]: type mismatch: expected `[Char]`, found `Int`
main :: IO ()
main = do
  let x = 1 :: Int
  putStrLn x
