-- An associated type instance with a parenthesized head, and with
-- `type instance` (text-short).
{-# LANGUAGE TypeFamilies #-}
import GHC.Exts (IsList(..))

newtype Bag = Bag [Char] deriving Show

instance IsList Bag where
  type (Item Bag) = Char
  fromList = Bag
  toList (Bag s) = s

class Box f where
  type Elem f
  unbox :: f -> [Elem f]

instance Box Bag where
  type instance Elem Bag = Char
  unbox (Bag s) = s

main :: IO ()
main = print (fromList "ab" :: Bag) >> print (unbox (Bag "xy"))
