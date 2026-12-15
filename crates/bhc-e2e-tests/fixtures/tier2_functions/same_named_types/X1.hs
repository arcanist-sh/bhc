module X1 where
data Tok = TA Int | TB deriving (Show, Eq)
t1 :: Tok
t1 = TA 5
sh1 :: String
sh1 = show [t1, TB]
