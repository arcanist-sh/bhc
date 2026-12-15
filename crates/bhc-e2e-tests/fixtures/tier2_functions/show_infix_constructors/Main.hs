-- Derived Show of infix constructors, with declared and default fixities,
-- and lookup at Bool and Integer keys. Expected output from GHC.
infixr 5 :+:
data O = OP Int | O :+: O deriving (Show, Eq)
data I = Int :* I | Z deriving (Show, Eq)
data N = P :^ Maybe Int | NZ deriving Show
data P = P Int deriving Show
infixl 6 :-
data L = L :- Int | LZ deriving Show
main :: IO ()
main = do
  print (OP 1 :+: OP 2, OP 1 :+: (OP (-2) :+: OP 3), (OP 1 :+: OP 2) :+: OP 3)
  print (1 :* Z, (-1) :* (2 :* Z), Just (3 :* Z), [Z, 4 :* Z])
  print (P 1 :^ Just 2, P (-1) :^ Nothing, Just (NZ :: N))
  print (LZ :- 1 :- 2, (LZ :- (-3), 'c'), showsPrec 11 (1 :* Z) "")
  print (lookup True [(True, 0 :: Int), (False, 1)], lookup (10 ^ (25 :: Int) :: Integer) [(1, 9 :: Int), (10 ^ (25 :: Int), 2)])
