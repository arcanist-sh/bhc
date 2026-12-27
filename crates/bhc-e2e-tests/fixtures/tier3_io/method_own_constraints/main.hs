module Main where
import Data.Maybe (fromMaybe)
class P f where
  two :: (Show a, Show b) => f a -> b -> a -> String
  two _ b a = show a ++ "/" ++ show b
  eqs :: (Eq a, Eq b) => f a -> a -> a -> b -> b -> (Bool, Bool)
  eqs _ a a' b b' = (a == a', b /= b')
  rd :: Read a => f a -> String -> a
  srt :: Ord a => f a -> [a] -> a
  srt _ = foldr1 min
data X a = X
data Y a = Y a
instance P X where
  rd _ s = read s
instance P Y where
  two (Y c) b a = show [c, a] ++ show (Just b)
  rd (Y _) s = read s
  srt (Y a) xs = maximum (a : xs)
  eqs (Y c) a b x y = (c == a && a == b, x == y)
useP :: (P f, Ord a, Show a) => f a -> a -> a -> String
useP f a b = two f b a ++ show (srt f [a, b]) ++ show (eqs f a b a b)
class Q a where
  enc :: Show b => b -> a -> String
  enc b _ = enc2 b
  enc2' :: a -> String
enc2 :: Show b => b -> String
enc2 b = "<" ++ show b ++ ">"
instance Q Int where enc2' = show
main :: IO ()
main = do
  putStrLn (two (X :: X Char) (Just "s") 'c')
  putStrLn (two (Y 'q') (Just "s") 'c')
  print (eqs X "a" "a" (Just 1) (Just (2 :: Int)), eqs (Y "a") "a" "a" 'x' 'x')
  print (rd X "Just 3" :: Maybe Int, rd (Y 'a') "'z'")
  print (srt X [Just 2, Nothing], srt (Y (Just 1)) [Just 2, Nothing])
  putStrLn (useP X "b" "a")
  putStrLn (useP (Y (Just 'x')) Nothing (Just 'y'))
  putStrLn (enc (Just 'a') (3 :: Int))
