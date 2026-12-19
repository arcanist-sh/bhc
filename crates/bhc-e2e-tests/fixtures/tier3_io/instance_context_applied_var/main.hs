{-# LANGUAGE FlexibleContexts, UndecidableInstances, StandaloneDeriving #-}
module Main where
newtype Rv f a = Rv { getRv :: f a }
instance Show (f a) => Show (Rv f a) where
  showsPrec d (Rv x) = showParen (d >= 11) (showString "Rv " . showsPrec 11 x)
instance Eq (f a) => Eq (Rv f a) where
  Rv a == Rv b = a == b
instance Ord (f a) => Ord (Rv f a) where
  compare (Rv a) (Rv b) = compare a b
data P f a = P (f a) (Maybe (f Int)) a
deriving instance (Show (f a), Show (f Int), Show a) => Show (P f a)
deriving instance (Eq (f a), Eq (f Int), Eq a) => Eq (P f a)
newtype Cmp f g a = Cmp (f (g a))
instance Show (f (g a)) => Show (Cmp f g a) where
  show (Cmp x) = "Cmp " ++ show x
data T a = L | N (T a) a (T a) deriving (Show, Eq, Ord)
newtype Fix f = Fix (f (Fix f))
instance Show (f (Fix f)) => Show (Fix f) where
  showsPrec d (Fix x) = showParen (d > 10) (showString "Fix " . showsPrec 11 x)
main :: IO ()
main = do
  print (Rv (Just (1 :: Int)))
  print (Rv "ab", Rv [Just 'x'], Just (Rv (Left 3 :: Either Int Bool)))
  print (Rv (Rv (Just 2.5)))
  print (Rv (N L 'c' L))
  print (P [1.5 :: Double] (Just [2]) 3)
  print (P (Right "x" :: Either Int String) Nothing "y")
  print (Cmp [Just 1, Nothing :: Maybe Int])
  print (Cmp (Just (Rv "q")))
  print (Rv (Just "a") == Rv (Just "a"), Rv [1 :: Int, 2] == Rv [1, 3], compare (Rv "a") (Rv "b"))
  print (P "a" (Just [1]) 'c' == P "a" (Just [1]) 'c', Rv (N L "x" L) < Rv (N L "y" L))
  print (Fix (Just (Fix (Just (Fix Nothing)))))
  print (Rv (True, 'c'))
