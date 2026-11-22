-- An as-pattern on a guarded equation of a multi-argument function: a value
-- the inner pattern does not match falls through to the next equation
-- (pretty's `beside`), and an empty record pattern on a positional
-- constructor keeps the constructor's real arity.
module Main where

data D = E | T Int D | U D D | B D Int D | A D Int D | N D

f :: D -> Int -> D -> String
f E _ _ = "E"
f (p1 `U` p2) g q = "U"
f p@(B p1 g1 q1) g2 q2
  | g1 == g2  = "B same"
  | otherwise = "B diff"
f p@(A{}) g q = "A"
f (N p) g q = "N"
f (T n p) g q = "T " ++ show n

g :: D -> Int -> String
g _ k | k < 0 = "negative"
g (B {}) _ = "B"
g _ _ = "other"

main :: IO ()
main = do
  putStrLn (f (T 1 E) 0 E)
  putStrLn (f (B E 1 E) 0 E)
  putStrLn (f (B E 0 E) 0 E)
  putStrLn (f (A E 1 E) 0 E)
  putStrLn (f (N E) 0 E)
  putStrLn (g (B E 1 E) 1)
  case B (T 5 E) 1 E of
    B (T n _) flag _ -> print (n, flag)
    _ -> putStrLn "lost fields"
