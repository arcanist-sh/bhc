module Ops (module Ops) where
infixl 6 |+|
infixr 7 |*|
infixr 5 `cat`
infixr 4 :+:
data T = L Int | T :+: T
(|+|), (|*|) :: Int -> Int -> Int
a |+| b = a + b
a |*| b = a * b
cat :: [a] -> [a] -> [a]
cat = (++)
sh :: T -> String
sh (L n) = show n
sh (a :+: b) = "(" ++ sh a ++ "+" ++ sh b ++ ")"
class C a where
  infixl 1 |>>
  (|>>) :: a -> (a -> a) -> a
instance C Int where x |>> f = f x
