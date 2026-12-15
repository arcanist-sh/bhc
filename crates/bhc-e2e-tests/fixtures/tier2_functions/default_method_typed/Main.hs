-- A default method is checked at its method's declared type: a superclass
-- method it calls on an argument of a concrete type (`Sink Box a`) then has
-- an instance to dispatch to (vector's `basicUnsafeCopy`, #189).
{-# LANGUAGE MultiParamTypeClasses, FlexibleContexts #-}
module Main where

class Sink v a where
  put1 :: v a -> a -> [a]

newtype Box a = Box [a]

instance Sink Box a where
  put1 (Box xs) x = x : xs

class Sink Box a => Holder h a where
  fill :: h a -> Box a -> a -> [a]
  fill _ b x = put1 b x

newtype H a = H a
instance Holder H Int

main :: IO ()
main = do
  print (fill (H 0) (Box [1, 2]) (9 :: Int))
  print (fill (H 1) (Box []) (5 :: Int))
