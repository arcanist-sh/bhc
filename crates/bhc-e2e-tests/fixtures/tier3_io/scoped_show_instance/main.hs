{-# LANGUAGE ScopedTypeVariables #-}

newtype Wrap a = Wrap a

instance Show a => Show (Wrap a) where
  showsPrec d (Wrap x) = showParen (d > 10) $ showString "Wrap " . showsPrec 11 x

data Pair a b = Pair a b

instance (Show a, Show b) => Show (Pair a b) where
  showsPrec d (Pair x y) =
    showParen (d > 10) $ showString "Pair " . showsPrec 11 x . showString " " . showsPrec 11 y

main :: IO ()
main = do
  print (Wrap (3 :: Int))
  print (Wrap "s")
  print (Just (Wrap (Just (-1 :: Int))))
  print [Wrap (Left 'c' :: Either Char Int)]
  print (Pair (Wrap 2.5) [True, False])
  print (Pair (Just 'q') (Pair "x" (-4 :: Int)))
