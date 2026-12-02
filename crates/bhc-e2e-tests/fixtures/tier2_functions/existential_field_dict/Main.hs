{-# LANGUAGE ExistentialQuantification #-}
-- An existential constructor whose variable sits inside a field's type
-- (`forall e. Describe e => Handler (e -> String) e`): the dictionary is
-- found from the variable's type at the construction, not the field's.
module Main where

class Describe a where
  describe :: a -> String

data Cat = Cat
data Dog = Dog String

instance Describe Cat where
  describe Cat = "cat"

instance Describe Dog where
  describe (Dog n) = "dog " ++ n

data Handler = forall e. Describe e => Handler (e -> String) e

run :: Handler -> String
run (Handler f x) = f x ++ " / " ++ describe x

main :: IO ()
main = mapM_ (putStrLn . run)
  [ Handler (\Cat -> "a cat") Cat
  , Handler (\(Dog n) -> "the dog " ++ n) (Dog "rex")
  ]
