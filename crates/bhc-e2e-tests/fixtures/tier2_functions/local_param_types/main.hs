-- A local function's later parameters get their own types: `sc d x` is
-- `\d -> \x -> …` under one span, and `x` was typed as `d`'s `Int`, so
-- `showsPrec` showed a `Char` as its code.
module Main where

main :: IO ()
main = do
  let sc d x = showsPrec d (x :: Char)
  putStrLn (sc 0 'a' "")
  let sc2 :: Int -> Char -> ShowS
      sc2 d x = showsPrec d x
  putStrLn (sc2 0 'b' "")
  let label :: Int -> Double -> String
      label n v = show n ++ ":" ++ show v
  putStrLn (label 3 2.5)
  putStrLn (showsPrec 0 'c' "")
