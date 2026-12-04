data U = Nm Int | Sy Char deriving (Show, Eq)
data Color = Red | Green deriving (Show, Eq, Ord)
data Hand = Hand Int String
instance Eq Hand where
  Hand a _ == Hand b _ = a == b
data Tree a = Leaf | Node (Tree a) a (Tree a) deriving (Show, Eq)
newtype N = N U deriving (Show, Eq)

same :: Eq a => a -> a -> Bool
same a b = a == b

main :: IO ()
main = do
  print ([Nm 1] == [Nm 1], [Nm 1] /= [Nm 1], [Nm 1] == [Nm 2], [Nm 1] == [Nm 1, Sy 'a'])
  print ((1 :: Int, Nm 3) == (1, Nm 3), (1 :: Int, Nm 3) /= (1, Nm 4), ((Red, Nm 1), "x") == ((Red, Nm 1), "x"))
  print (Just (Nm 1) == Just (Nm 1), Just (Nm 1) == Nothing, Just (Nm 1) == Just (Nm 2), Nothing == Just Red)
  print ((Left (Nm 1) :: Either U Int) == Left (Nm 1), (Right 2 :: Either U Int) == Right 2, (Right 2 :: Either U Int) == Left (Nm 2))
  print ([Just Red, Nothing] == [Just Red, Nothing], [[Nm 1], []] == [[Nm 1], []], Just [Nm 1] == Just [Nm 1])
  print ([Hand 1 "a"] == [Hand 1 "b"], (Hand 1 "a", 'c') == (Hand 1 "b", 'c'), Just (Hand 1 "a") == Just (Hand 2 "a"))
  print ([Node Leaf 1 Leaf] == [Node Leaf (1 :: Int) Leaf], (Node Leaf Red Leaf, 1 :: Int) == (Node Leaf Red Leaf, 1))
  print ([N (Nm 1)] == [N (Nm 1)], (N (Sy 'c'), N (Nm 2)) == (N (Sy 'c'), N (Nm 2)))
  print ([1.5, 0.0] == [1.5, -0.0 :: Double], (0 / 0 :: Double, 'a') == (0 / 0, 'a'), [True, False] == [True, False])
  print (same [Nm 1] [Nm 1], same (Just (Nm 1)) (Just (Nm 1)), same (Red, Nm 1) (Red, Nm 1))
  print (Just "a" == Just "a", Just (3 :: Integer) == Just 3, [Just 'x'] == [Just 'x'], Just () == Just ())
  print (lookup (Nm 2) [(Nm 1, 'a'), (Nm 2, 'b')], Nm 1 `elem` [Nm 2, Nm 1], (Nm 1, 'c') `elem` [(Nm 1, 'c')])
