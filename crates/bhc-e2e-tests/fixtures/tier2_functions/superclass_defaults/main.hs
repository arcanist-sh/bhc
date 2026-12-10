class (Show a, Ord a) => Key a where
  label :: a -> String
  label = show
  same :: a -> a -> Bool
  same x y = x == y
  order :: a -> a -> Ordering
  order = compare
  bracketed :: a -> String
  bracketed x = "[" ++ show x ++ "]"

data Color = Red | Green | Blue deriving (Show, Eq, Ord)
data P = P Int String deriving (Show, Eq, Ord)

instance Key Color
instance Key Int
instance Key P
instance Key Bool where
  label b = if b then "T" else "F"
instance Key Char

main :: IO ()
main = do
  putStrLn (label Green ++ label (42 :: Int) ++ label (P 1 "x") ++ label True ++ label 'c')
  print (same Red Red, same (3 :: Int) 4, same (P 1 "a") (P 1 "a"), same 'a' 'b')
  print (order Red Blue, order (5 :: Int) 2, order (P 1 "b") (P 1 "a"), order False True)
  putStrLn (bracketed Blue ++ bracketed (7 :: Int) ++ bracketed (P 2 "y") ++ bracketed False ++ bracketed 'q')
