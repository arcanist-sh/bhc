module Main where
import Prel
data U = U { _n :: String, _age :: Int } deriving Show
instance HasName U where
  name f u = fmap (\n -> u { _n = n }) (f (_n u))
age :: Lens' U Int
age f u = (\a -> u { _age = a }) <$> f (_age u)
data Grp = Grp U [U] deriving Show
leader :: Lens' Grp U
leader f (Grp l us) = (\l' -> Grp l' us) <$> f l
members :: Traversal Grp U
members f (Grp l us) = Grp <$> f l <*> traverse f us
main :: IO ()
main = do
  let u = U "ada" 36
      g = Grp u [U "bob" 5, U "cy" 7]
  putStrLn (name' u)
  print (shout u)
  print (over age (+ 1) u, view nameLens u)
  print (over (leader . name) reverse g)
  print (toListOf (members . name) g, sum (toListOf (members . age) g))
  print (sq (subtract 1) (4, 0.5))
