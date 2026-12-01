-- An injective type family (TypeFamilyDependencies): a named, kinded
-- result and an injectivity annotation, as vector's `Mutable`.
{-# LANGUAGE TypeFamilies, TypeFamilyDependencies, KindSignatures #-}
module Main where

import Data.Kind (Type)

type family Elem (c :: Type) = (r :: Type) | r -> c

type instance Elem [Char] = Char

type family Box a = r | r -> a where
  Box Int = Maybe Int

first :: [Char] -> Elem [Char]
first = head

boxed :: Int -> Box Int
boxed = Just

main :: IO ()
main = do
  print (first "hello")
  print (boxed 3)
