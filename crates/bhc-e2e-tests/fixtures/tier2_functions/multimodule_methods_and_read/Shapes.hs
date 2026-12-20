module Shapes where

import Prelude hiding (maximum)

infixr 5 :+:
infixl 6 `Beside`

data Expr = Lit Int | Expr :+: Expr | Expr `Beside` Expr
  deriving (Show, Read, Eq, Ord)

data Tagged a = Tagged { tag :: String, (<+>) :: a }
  deriving (Show, Eq)

newtype Wrap a = Wrap { unWrap :: Maybe a }
  deriving (Show, Read, Eq)

-- A class with a method named like a builtin, and methods with their own
-- constraints.
class Container t where
  toL :: t a -> [a]
  maximum :: Ord a => t a -> a
  maximum t = foldr1 max (toL t)
  render :: Show a => t a -> String
  render t = show (length (toL t)) ++ ":" ++ show (toL t)
  same :: Eq a => t a -> t a -> Bool
  same a b = toL a == toL b
  parse :: Read a => t b -> String -> a
  parse _ s = read s

instance Container [] where
  toL = id

data Two a = Two a a

instance Container Two where
  toL (Two a b) = [a, b]
  render (Two a b) = show a ++ " and " ++ show b
