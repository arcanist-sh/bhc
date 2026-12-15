module Lib (angle, viaShowsPrec, showsNested, GShow (..), Box (..)) where

angle :: Show a => a -> String
angle x = "<" ++ show x ++ ">"

viaShowsPrec :: Show a => Int -> a -> ShowS
viaShowsPrec = showsPrec

showsNested :: Show a => [Maybe a] -> String
showsNested xs = show xs

class GShow f where
  gshow :: f -> String

newtype Box c = Box c

instance Show c => GShow (Box c) where
  gshow (Box c) = "Box:" ++ show c
