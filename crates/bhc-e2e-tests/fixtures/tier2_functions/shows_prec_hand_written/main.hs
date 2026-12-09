-- A hand-written showsPrec with showParen: the precedence reaches the
-- instance's own method (it was dropped, so parentheses never appeared).
data E = N Int | A E E | M E E

instance Show E where
  showsPrec _ (N n) = shows n
  showsPrec p (A a b) = showParen (p > 6) (showsPrec 6 a . showString " + " . showsPrec 7 b)
  showsPrec p (M a b) = showParen (p > 7) (showsPrec 7 a . showString " * " . showsPrec 8 b)

data T a = L a | P (T a) (T a)

instance Show a => Show (T a) where
  showsPrec d (L x) = showParen (d > 10) (showString "L " . showsPrec 11 x)
  showsPrec d (P a b) = showParen (d > 5) (showsPrec 6 a . showString " :+ " . showsPrec 6 b)

main :: IO ()
main = do
  putStrLn (showsPrec 7 (A (N 1) (N 2)) "")
  print (M (A (N 1) (N 2)) (N 3), A (N 1) (M (N 2) (N 3)))
  putStrLn (show (M (M (N 1) (A (N 2) (N 3))) (N 4)))
  print [Just (A (N (-1)) (N 2))]
  putStrLn (showsPrec 0 (P (L (1 :: Int)) (P (L 2) (L 3))) "")
  putStrLn (showsPrec 11 (L (5 :: Int)) "")
