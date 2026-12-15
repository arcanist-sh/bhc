-- A Show instance that defines only `show` is shown as it is inside another
-- value (base's default `showsPrec _ x s = show x ++ s` adds no parentheses);
-- one that defines `showsPrec` keeps its own parenthesization.
newtype Box = Box Int

instance Show Box where
  showsPrec d (Box n) = showParen (d > 10) (showString "Box " . shows n)

data C = C Int

instance Show C where
  show (C n) = "C " ++ show n

main :: IO ()
main = do
  print (Just (Box 3))
  print (Just (C 4))
  print [C 1, C 2]
  print (C 5, Just (C 6))
  print (Right (C 7) :: Either Int C)
  print (C 8 == C 8)

instance Eq C where
  C a == C b = a == b
