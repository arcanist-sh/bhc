{-# LANGUAGE ExistentialQuantification #-}
module Main where
data P = forall a b. (Show a, Show b) => P a b
data Q = forall a b. (Eq a, Show a, Ord b, Show b) => Q a a b b | Z
data U = forall a. Show a => U a
class Nm a where nm :: a -> String
instance Nm Int where nm n = "int" ++ show n
instance Nm Bool where nm b = "bool" ++ show b
data N2 = forall a b. (Nm a, Nm b) => N2 a b
f :: P -> String
f (P a b) = show a ++ show b
g :: Q -> String
g (Q a b c d) = show (a == b, c < d) ++ show a ++ show d
g Z = "z"
h :: U -> U -> String
h (U a) (U b) = show a ++ show b
k :: U -> U -> String
k u v = case u of { U a -> case v of { U b -> show a ++ "/" ++ show b } }
n :: N2 -> String
n (N2 a b) = nm a ++ nm b
main :: IO ()
main = do
  putStrLn (f (P 'x' [1 :: Int, 2]))
  putStrLn (g (Q 'x' 'x' "a" "b"))
  putStrLn (h (U 'c') (U True))
  putStrLn (k (U (Just 'c')) (U "s"))
  putStrLn (n (N2 (3 :: Int) True))
  putStrLn ((\(P a b) -> show b ++ show a) (P 'x' ()))
  mapM_ (\(U a) -> print a) [U 'a', U "b", U (3 :: Int)]
