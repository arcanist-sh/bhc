{-# LANGUAGE TypeFamilies #-}
-- Type equality constraints, with and without parentheses, in instance
-- heads and in signatures. An equality with a type variable on one side
-- fixes that variable.
class Describe f where
  describe :: f -> String

instance e ~ Int => Describe (Maybe e) where
  describe m = "maybe " ++ maybe "none" show m

instance (a ~ Char, Show a) => Describe [a] where
  describe xs = "string " ++ xs

succInt :: a ~ Int => a -> a
succInt x = x + 1

doubled :: (a ~ Int, Show a) => a -> String
doubled x = show (x * 2)

same :: (f a ~ Maybe Int) => f a -> f a
same m = m

main :: IO ()
main = do
  putStrLn (describe (Just (7 :: Int)))
  putStrLn (describe "abc")
  print (succInt 41)
  putStrLn (doubled 21)
  print (same (Just (3 :: Int)))
