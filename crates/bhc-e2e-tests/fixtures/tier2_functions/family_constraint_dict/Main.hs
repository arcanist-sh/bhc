-- A method-level constraint on a type family application (`C (Mut v)`)
-- is resolved at what the family reduces to: `Mut Box` = `MBox`.
{-# LANGUAGE TypeFamilies #-}
module Main where

import C (C (..))

type family Mut v

newtype Box = Box Int
newtype MBox = MBox Int

instance C MBox where
  put (MBox n) k = show (n + k)
  size (MBox n) = n

type instance Mut Box = MBox

class V v where
  toMut :: v -> Mut v
  describe :: C (Mut v) => v -> String
  describe v = put (toMut v) (size (toMut v))

instance V Box where
  toMut (Box n) = MBox n

main :: IO ()
main = putStrLn (describe (Box 20))
