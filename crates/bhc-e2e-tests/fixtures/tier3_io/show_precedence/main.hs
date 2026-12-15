-- Show with precedence (BHC-BRIEF-0006): an instance that defines only
-- `showsPrec` prints through it, nested in `Just` and lists; `showsPrec`,
-- `shows`, `showParen`, `showString` and `showChar` work as in base, and
-- builtin types parenthesize negatives at precedence 11.
data V = V Int Int
instance Show V where
  showsPrec d (V a b) = showParen (d > 10) (showString "V " . shows a . showChar ' ' . showsPrec 11 b)

data W = W Int
instance Show W where
  show (W n) = "W" ++ show n

newtype N = N Int deriving Show

data T a = Leaf | Node (T a) a (T a)
instance Show a => Show (T a) where
  showsPrec _ Leaf = showString "Leaf"
  showsPrec d (Node l x r) = showParen (d > 10) $
    showString "Node " . showsPrec 11 l . showChar ' ' . showsPrec 11 x . showChar ' ' . showsPrec 11 r

main :: IO ()
main = do
  print (V 1 (-2))
  print (Just (V 3 4))
  print [V 5 6, V 7 8]
  print [W 5]
  print (Just (N (-1)))
  putStrLn (shows (W 6) "!")
  putStrLn (showsPrec 11 (-5 :: Int) "")
  putStrLn (showsPrec 11 (2.5 :: Double) "")
  putStrLn (showsPrec 11 (Just 'c') "")
  putStrLn (shows [1, 2, 3 :: Int] " end")
  putStrLn (showParen True (showString "x") "")
  putStrLn (showChar 'a' (showString "bc" ""))
  print (Node Leaf (-1 :: Int) (Node Leaf 2 Leaf))
