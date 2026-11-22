-- Function composition, including in the WASM backend, which had no (.)
-- (the browser playground compiles with it).
module Main where
main :: IO ()
main = do
  mapM_ (print . (* 2)) [1, 2, 3 :: Int]
  print ((negate . (+ 1)) (41 :: Int))
  putStrLn ((reverse . map succ) "abc")
  print (map (length . words) ["a b", "c d e"])
