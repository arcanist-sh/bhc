module X2 where
data Tok = Num Int | Sym Char deriving (Show, Eq)
t2 :: Tok
t2 = Sym 'x'
sh2 :: String
sh2 = show [t2, Num 3]
